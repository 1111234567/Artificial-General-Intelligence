"""Pure-FP32 zero-dependency NVRTC CUDA C++ kernel backend for Celltype Graph V1 (06-celltype-graph).

Implements strict Dale E/I separation (`Exc >= 0` additive, `Inhib >= 0` subtractive),
full plastic local `Mod` cells (zero `W_mod_in` global shortcut), locked 4-port direct
readout (`ro4_direct`, `A_PORTS = 4`), three activation platforms (`BiTanh`, `PosTanh`,
`LIF` with hard reset & presynaptic STDP trace `p_src`), and two eligibility traces
(`state` vs `diff`).

Zero external runtime dependencies (uses PyTorch's bundled NVRTC + system CUDA driver via `ctypes`,
atomic SHA-256 `.cubin`/`.ptx` disk cache, PyTorch zero-copy stream interop).

Hard numerical & hardware invariants:
  - Strict IEEE-754 FP32: `allow_tf32=False`, NVRTC `--fmad=false`, zero `--use_fast_math`.
  - Binary buffer pointers (`nvrtcGetCUBIN`, `nvrtcGetPTX`, `cuModuleLoadData`) strictly `c_void_p`.
  - Zero `#pragma unroll` inside `#define` macros.
  - Mandatory `cuFuncGetAttribute` check asserting `local_spill_bytes == 0`,
    `0 < num_regs <= 255`, and `active_blks_per_sm >= 1` (`MIN_BLOCKS_PER_SM = 2` for `bt <= 448`).
  - Adaptive multi-scale execution supporting arbitrary `n_mid` (e.g., `192 / 384 / 768 / 1152`):
      * `REG_MODE=1` (`n_tis <= 1024`, 1 node/thread, `w[12]+e[12]+pk6[6]` register-resident).
      * `REG_MODE=2` (`n_tis <= 1024`, fallback if `REG_MODE=1` exceeds reg budget: `nb_pk_t` via `__ldg`).
      * `REG_MODE=0` (`n_tis > 1024`, coalesced `[B, 12, N_tis]` L2-resident stride kernel).
  - Exact chunking & `state_bufs` invariance (including full `p_src[N_SRC]` persistence in `LIF`).
"""

from __future__ import annotations

import ctypes
import ctypes.util
import glob
import hashlib
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import torch

# ---------------------------------------------------------------------------
# Public Constants (strictly aligned 1:1 with celltype_v1_model.py)
# ---------------------------------------------------------------------------

P_DIM: int = 16
A_PORTS: int = 4
K_IN: int = 12

TYPE_EXC: int = 0
TYPE_INHIB: int = 1
TYPE_MUL: int = 2
TYPE_GATE: int = 3
TYPE_MOD: int = 4
EDGE_KIND_SENS_MOT: int = 5
N_CELL_TYPES: int = 5

ACT_BITANH: int = 0
ACT_POSTANH: int = 1
ACT_LIF: int = 2
ACT_MAP: dict[str, int] = {
    "bitanh": ACT_BITANH,
    "postanh": ACT_POSTANH,
    "lif": ACT_LIF,
}

TRACE_STATE: int = 0
TRACE_DIFF: int = 1
TRACE_MAP: dict[str, int] = {
    "state": TRACE_STATE,
    "diff": TRACE_DIFF,
}

PHASE_CUE1: int = 0
PHASE_DIST: int = 1
PHASE_CUE2: int = 2
PHASE_READY: int = 3
PHASE_CTX: int = 4

# Ablation 10-bit flags (`ablate_flags = 0` is standard plastic pulse run)
ABL_NO_PLAST: int = 1 << 0
ABL_OMIT_SENSORY: int = 1 << 1
ABL_OMIT_CTX: int = 1 << 2
ABL_OMIT_CUE1: int = 1 << 3
ABL_FREEZE_MID_PLAST: int = 1 << 4
ABL_INHIB: int = 1 << 5
ABL_MUL: int = 1 << 6
ABL_GATE: int = 1 << 7
ABL_MOD: int = 1 << 8
ABL_HOLD_INPUT: int = 1 << 9

ALL_V1_GPU_PROFILES: tuple[str, ...] = ("auto", "sm89", "4060ti", "l4", "sm120", "g4", "generic")

CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK: int = 0
CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES: int = 1
CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES: int = 3
CU_FUNC_ATTRIBUTE_NUM_REGS: int = 4
CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: int = 8

_NVRTC_DLL: ctypes.CDLL | None = None
_CUDA_DLL: ctypes.CDLL | None = None
_NVRTC_NAME: str = ""
_KERNEL_CACHE: dict[tuple[Any, ...], tuple[ctypes.c_void_p, ctypes.c_void_p, dict[str, Any]]] = {}
_DEV_WIRE_KERNEL_CACHE: dict[tuple[int, int], tuple[ctypes.c_void_p, ctypes.c_void_p, dict[str, Any]]] = {}

_KERNEL_VERSION_TAG: str = "v1_celltypes_k12_fp32_v3"
_DEV_WIRE_VERSION_TAG: str = "v1_dev_wire_k32_k12_fp32_v2"
K_CAND: int = 32
DEV_WIRE_MAX_N_SRC: int = 1920  # (6 * 1920 + 262) * 4 = 47,128 B < 48 KB static SMEM cap


# ---------------------------------------------------------------------------
# Pure IEEE-754 FP32 Enforcement & Normalization Helpers
# ---------------------------------------------------------------------------

def enforce_pure_fp32() -> None:
    """Disable TF32 globally across PyTorch CUDA matmul & cuDNN for strict IEEE-754 FP32 parity."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")


def normalize_act_mode(act_mode: int | str) -> int:
    if isinstance(act_mode, int):
        if act_mode not in (ACT_BITANH, ACT_POSTANH, ACT_LIF):
            raise ValueError(f"Unsupported act_mode int: {act_mode} (expected 0, 1, or 2)")
        return int(act_mode)
    key = str(act_mode).strip().lower()
    if key not in ACT_MAP:
        raise ValueError(f"Unsupported act_mode: {act_mode!r} (expected one of {tuple(ACT_MAP)})")
    return ACT_MAP[key]


def normalize_trace_mode(trace_mode: int | str) -> int:
    if isinstance(trace_mode, int):
        if trace_mode not in (TRACE_STATE, TRACE_DIFF):
            raise ValueError(f"Unsupported trace_mode int: {trace_mode} (expected 0 or 1)")
        return int(trace_mode)
    key = str(trace_mode).strip().lower()
    if key not in TRACE_MAP:
        raise ValueError(f"Unsupported trace_mode: {trace_mode!r} (expected one of {tuple(TRACE_MAP)})")
    return TRACE_MAP[key]


def pack_ablate_flags(
    ablate_flags: int = 0,
    *,
    plastic: bool | None = None,
    omit_sensory: bool = False,
    omit_ctx: bool = False,
    omit_cue1: bool = False,
    freeze_mid_plast: bool = False,
    ablate_inhib: bool = False,
    ablate_mul: bool = False,
    ablate_gate: bool = False,
    ablate_mod: bool = False,
    input_mode: str | None = None,
) -> int:
    """Merge integer `ablate_flags` bitmask with explicit keyword ablation booleans."""
    flags = int(ablate_flags)
    if plastic is not None:
        if plastic:
            flags &= ~ABL_NO_PLAST
        else:
            flags |= ABL_NO_PLAST
    if omit_sensory:
        flags |= ABL_OMIT_SENSORY
    if omit_ctx:
        flags |= ABL_OMIT_CTX
    if omit_cue1:
        flags |= ABL_OMIT_CUE1
    if freeze_mid_plast:
        flags |= ABL_FREEZE_MID_PLAST
    if ablate_inhib:
        flags |= ABL_INHIB
    if ablate_mul:
        flags |= ABL_MUL
    if ablate_gate:
        flags |= ABL_GATE
    if ablate_mod:
        flags |= ABL_MOD
    if input_mode is not None:
        im = str(input_mode).strip().lower()
        if im in ("hold", "clamped"):
            flags |= ABL_HOLD_INPUT
        elif im == "pulse":
            flags &= ~ABL_HOLD_INPUT
        else:
            raise ValueError(f"Unsupported input_mode: {input_mode!r} (expected 'pulse', 'hold', or 'clamped')")
    return flags


# ---------------------------------------------------------------------------
# Dual-GPU Profile Resolution & WDDM TDR-Safe Chunking
# ---------------------------------------------------------------------------

def resolve_v1_gpu_profile(gpu_profile: str = "auto", props: Any | None = None) -> str:
    """Resolve requested GPU profile ('sm89', 'sm120', 'l4', or generic 'sm{maj}{min}')."""
    req = str(gpu_profile).strip().lower()
    if req in ("sm89", "4060ti"):
        return "sm89"
    if req in ("sm120", "g4"):
        return "sm120"
    if req == "l4":
        return "l4"
    if req == "generic":
        return "generic"
    if req != "auto":
        raise ValueError(f"Unsupported gpu_profile: {gpu_profile!r} (expected one of {ALL_V1_GPU_PROFILES})")
    if props is None:
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(torch.cuda.current_device())
        else:
            return "sm89" if sys.platform == "win32" else "generic"
    maj = int(getattr(props, "major", 0))
    min_ = int(getattr(props, "minor", 0))
    sms = int(getattr(props, "multi_processor_count", 0))
    name = str(getattr(props, "name", "")).lower()
    if maj >= 12 or sms >= 100:
        return "sm120"
    if "l4" in name or (maj == 8 and min_ == 9 and sms >= 50):
        return "l4"
    if maj == 8 and min_ == 9:
        return "sm89"
    return f"sm{maj}{min_}"


def suggest_v1_chunk_trials(
    max_d_ticks: int,
    *,
    gpu_profile: str = "auto",
    total_ticks: int = 2400,
    b_size: int = 768,
    n_mid: int = 768,
    act_mode: int = ACT_POSTANH,
    platform: str | None = None,
) -> int:
    """Select ticks per kernel launch: full-horizon on headless Linux/G4, WDDM TDR-safe chunks on Windows.

    On Windows (`win32`), keeps every single kernel launch well under ~0.5 s even at worst-case
    `max_d_ticks = 48`, `B = 768..1536`, and `n_mid = 1152` (far below the 2.0 s WDDM TDR timeout).
    """
    tot = max(1, int(total_ticks))
    plat = sys.platform if platform is None else str(platform)
    prof = resolve_v1_gpu_profile(gpu_profile)
    if plat != "win32" or prof == "sm120":
        return tot

    d_m = max(1, int(max_d_ticks))
    b_eff = max(1, int(b_size))
    n_scale = max(1.0, float(n_mid) / 768.0)
    stride_pen = 3.0 if int(n_mid) > 1020 else 1.0
    lif_pen = 1.25 if int(act_mode) == ACT_LIF else 1.0
    work_budget = 3_000_000.0 / (n_scale * stride_pen * lif_pen)
    chunk = int(work_budget // float(b_eff * d_m))
    chunk = max(8, min(tot, chunk))
    return chunk


def suggest_v1_max_eval_b(
    *,
    gpu_profile: str = "auto",
    n_dev: int = 4,
    n_reps: int = 1,
    n_mid: int = 768,
    platform: str | None = None,
) -> int:
    """Return hardware-aligned batch size capacity for candidate rollout evaluation."""
    plat = sys.platform if platform is None else str(platform)
    prof = resolve_v1_gpu_profile(gpu_profile)
    per_cand = max(1, int(n_dev) * int(n_reps))
    if prof == "sm120":
        cap = 3072 if int(n_mid) <= 768 else 1536
    elif prof == "l4":
        cap = 1536 if int(n_mid) <= 768 else 768
    elif prof == "sm89" or plat == "win32":
        cap = 768 if int(n_mid) <= 768 else 384
    else:
        cap = 768
    if per_cand >= cap:
        return per_cand
    return max(per_cand, (cap // per_cand) * per_cand)


# ---------------------------------------------------------------------------
# Zero-Dependency Cross-Platform NVRTC + CUDA Driver (`ctypes`) Loader
# ---------------------------------------------------------------------------

def _init_nvrtc() -> tuple[ctypes.CDLL, ctypes.CDLL, str]:
    global _NVRTC_DLL, _CUDA_DLL, _NVRTC_NAME
    if _NVRTC_DLL is not None and _CUDA_DLL is not None:
        return _NVRTC_DLL, _CUDA_DLL, _NVRTC_NAME

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; cannot initialize Celltype V1 NVRTC kernel backend.")
    # Ensure CUDA primary context is initialized by PyTorch before Driver API calls
    torch.zeros(1, device="cuda").item()

    if sys.platform == "win32":
        lib_dir = Path(torch.__file__).resolve().parent / "lib"
        if hasattr(os, "add_dll_directory") and lib_dir.is_dir():
            os.add_dll_directory(str(lib_dir))
        nvrtc_cands = sorted(p for p in glob.glob(str(lib_dir / "nvrtc64_*.dll")) if ".alt." not in p)
        if not nvrtc_cands:
            cuda_path = os.environ.get("CUDA_PATH", "").strip()
            if cuda_path:
                bin_dir = Path(cuda_path) / "bin"
                if hasattr(os, "add_dll_directory") and bin_dir.is_dir():
                    os.add_dll_directory(str(bin_dir))
                nvrtc_cands = sorted(p for p in glob.glob(str(bin_dir / "nvrtc64_*.dll")) if ".alt." not in p)
        if not nvrtc_cands:
            raise RuntimeError(f"nvrtc64_*.dll not found in {lib_dir} or CUDA_PATH\\bin")
        nvrtc_path = Path(nvrtc_cands[-1])
        nvrtc = ctypes.CDLL(str(nvrtc_path))
        nvcuda = ctypes.CDLL("nvcuda.dll")
        nvrtc_name = nvrtc_path.name
    else:
        torch_pkg_dir = Path(torch.__file__).resolve().parent
        site_dir = torch_pkg_dir.parent
        search_dirs: list[Path] = [
            site_dir / "nvidia" / "cuda_nvrtc" / "lib",
            torch_pkg_dir / "lib",
        ]
        for env_key in ("CUDA_HOME", "CUDA_PATH"):
            env_val = os.environ.get(env_key, "").strip()
            if env_val:
                search_dirs.append(Path(env_val) / "lib64")
        search_dirs.append(Path("/usr/local/cuda/lib64"))
        search_dirs.extend(sorted(Path("/usr/local").glob("cuda-*/lib64"), reverse=True))
        search_dirs.extend([Path("/usr/lib/x86_64-linux-gnu"), Path("/usr/lib64")])

        cuda_major = str(torch.version.cuda or "").split(".")[0]
        all_nvrtc: list[Path] = []
        seen_dirs: set[Path] = set()
        for d in search_dirs:
            if not d.is_dir():
                continue
            rd = d.resolve()
            if rd in seen_dirs:
                continue
            seen_dirs.add(rd)
            cands = sorted(
                (
                    p
                    for p in d.glob("libnvrtc.so*")
                    if p.is_file() and "builtins" not in p.name and ".alt." not in p.name
                ),
                key=lambda p: (len(p.name), p.name),
                reverse=True,
            )
            all_nvrtc.extend(cands)

        matched = [p for p in all_nvrtc if f"libnvrtc.so.{cuda_major}" in p.name] if cuda_major else []
        ordered_paths = matched + [p for p in all_nvrtc if p not in matched]

        nvrtc = None
        nvrtc_name = ""
        load_errors: list[str] = []
        rtld_global = getattr(ctypes, "RTLD_GLOBAL", ctypes.DEFAULT_MODE)
        for nvrtc_path in ordered_paths:
            try:
                for bp in sorted(
                    (b for b in nvrtc_path.parent.glob("libnvrtc-builtins.so*") if b.is_file()),
                    key=lambda b: len(b.name),
                ):
                    try:
                        ctypes.CDLL(str(bp), mode=rtld_global)
                    except OSError:
                        pass
                nvrtc = ctypes.CDLL(str(nvrtc_path), mode=rtld_global)
                nvrtc_name = nvrtc_path.resolve().name
                break
            except OSError as exc:
                load_errors.append(f"{nvrtc_path}: {exc}")

        if nvrtc is None:
            fallback_names: list[str] = []
            util_nvrtc = ctypes.util.find_library("nvrtc")
            if util_nvrtc:
                fallback_names.append(util_nvrtc)
            for name in ("libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so"):
                if name not in fallback_names:
                    fallback_names.append(name)
            for name in fallback_names:
                try:
                    nvrtc = ctypes.CDLL(name, mode=rtld_global)
                    nvrtc_name = Path(name).name
                    break
                except OSError as exc:
                    load_errors.append(f"{name}: {exc}")

        if nvrtc is None:
            raise RuntimeError(f"libnvrtc.so* not found or failed to load ({'; '.join(load_errors)})")

        nvcuda = None
        cuda_errs: list[str] = []
        for cuda_cand in (
            "libcuda.so.1",
            "libcuda.so",
            "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
            "/usr/lib64/libcuda.so.1",
        ):
            try:
                nvcuda = ctypes.CDLL(cuda_cand)
                break
            except OSError as exc:
                cuda_errs.append(f"{cuda_cand}: {exc}")
        if nvcuda is None:
            raise RuntimeError(f"CUDA driver library libcuda.so* not found ({'; '.join(cuda_errs)})")

    # Strict c_void_p prototypes for all binary image buffers (prevents \x00 truncation)
    nvrtc.nvrtcCreateProgram.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    nvrtc.nvrtcCreateProgram.restype = ctypes.c_int
    nvrtc.nvrtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
    nvrtc.nvrtcCompileProgram.restype = ctypes.c_int
    nvrtc.nvrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    nvrtc.nvrtcGetProgramLogSize.restype = ctypes.c_int
    nvrtc.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    nvrtc.nvrtcGetProgramLog.restype = ctypes.c_int
    nvrtc.nvrtcGetCUBINSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    nvrtc.nvrtcGetCUBINSize.restype = ctypes.c_int
    nvrtc.nvrtcGetCUBIN.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    nvrtc.nvrtcGetCUBIN.restype = ctypes.c_int
    nvrtc.nvrtcGetPTXSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    nvrtc.nvrtcGetPTXSize.restype = ctypes.c_int
    nvrtc.nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    nvrtc.nvrtcGetPTX.restype = ctypes.c_int
    nvrtc.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    nvrtc.nvrtcDestroyProgram.restype = ctypes.c_int

    nvcuda.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
    nvcuda.cuModuleLoadData.restype = ctypes.c_int
    nvcuda.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
    nvcuda.cuModuleGetFunction.restype = ctypes.c_int
    nvcuda.cuFuncGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_void_p]
    nvcuda.cuFuncGetAttribute.restype = ctypes.c_int
    nvcuda.cuFuncSetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    nvcuda.cuFuncSetAttribute.restype = ctypes.c_int
    nvcuda.cuOccupancyMaxActiveBlocksPerMultiprocessor.argtypes = [
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_size_t,
    ]
    nvcuda.cuOccupancyMaxActiveBlocksPerMultiprocessor.restype = ctypes.c_int
    nvcuda.cuLaunchKernel.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
        ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
        ctypes.c_uint, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
    ]
    nvcuda.cuLaunchKernel.restype = ctypes.c_int

    _NVRTC_DLL = nvrtc
    _CUDA_DLL = nvcuda
    _NVRTC_NAME = nvrtc_name
    return nvrtc, nvcuda, _NVRTC_NAME


def _get_cache_dir() -> Path:
    env_dir = os.environ.get("AGI_NVRTC_CACHE_DIR", "").strip() or os.environ.get("NVRTC_CACHE_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    return Path(tempfile.gettempdir()) / "agi_nvrtc_cache"


# ---------------------------------------------------------------------------
# CUDA C++ Source Generator (Pure FP32, Zero Spill, Dynamic n_mid)
# ---------------------------------------------------------------------------

def build_v1_cuda_source(
    *,
    n_mid: int,
    act_mode: int,
    trace_mode: int,
    plastic: bool,
    reg_mode: int,
    block_threads: int,
    min_blks_per_sm: int = 1,
    max_iters: int = 1,
    no_abl: bool = False,
    two_type: bool = False,
) -> str:
    """Build specialized pure-FP32 CUDA C++ source for Celltype Graph V1 rollout.

    Compile-time template parameters:
      `(n_mid, act_mode, trace_mode, plastic, reg_mode, block_threads, min_blks_per_sm, no_abl, two_type)`
      plus `max_iters` (derived from `n_tis` and `block_threads` when `reg_mode == 0`).

    reg_mode:
      - 1: 1 node/thread (`n_tis <= BLOCK_THREADS`), `w[12] + e[12] + pk6[6]` all register-resident.
      - 2: 1 node/thread (`n_tis <= BLOCK_THREADS`), `w[12] + e[12]` in regs, `nb_pk_t` via `__ldg`.
      - 0: multi-node stride (`n_tis > 1024`), coalesced `[B, 12, N_tis]` L2-resident `W_t, e_t, nb_pk_t`.

    Zero-drift specializations:
      - Double-buffered SMEM `s_h[2][N_SRC]` (+ `s_p[2][N_SRC]` & `s_p_sens[16]` in LIF) -> 1 `__syncthreads()`/microstep.
      - `NO_ABL=1` (`flags == 0` training hot path): strips all 10-bit runtime ablation checks & branches.
      - `TWO_TYPE=1` (`allowed_types <= {Exc, Inhib}`): strips `Mul/Gate/Mod` branches, `tanhf(z_mul)`,
        `v1_sigmoidf(lu + z_gate)`, and `z_mod` scan completely (zero warp divergence!).
    """
    nm = int(n_mid)
    am = normalize_act_mode(act_mode)
    tm = normalize_trace_mode(trace_mode)
    pl = 1 if plastic else 0
    rm = int(reg_mode)
    bt = int(block_threads)
    mb = max(1, int(min_blks_per_sm))
    mi = max(1, int(max_iters))
    na = 1 if no_abl else 0
    tt = 1 if two_type else 0

    defs = f"""
#define N_MID {nm}
#define A_PORTS {A_PORTS}
#define P_DIM {P_DIM}
#define K_IN {K_IN}
#define N_TIS (N_MID + A_PORTS)
#define N_SRC (P_DIM + N_TIS)

#define ACT_MODE {am}
#define TRACE_MODE {tm}
#define PLASTIC {pl}
#define REG_MODE {rm}
#define BLOCK_THREADS {bt}
#define MIN_BLOCKS_PER_SM {mb}
#define MAX_ITERS {mi}
#define NO_ABL {na}
#define TWO_TYPE {tt}

#define TYPE_EXC           {TYPE_EXC}
#define TYPE_INHIB         {TYPE_INHIB}
#define TYPE_MUL           {TYPE_MUL}
#define TYPE_GATE          {TYPE_GATE}
#define TYPE_MOD           {TYPE_MOD}
#define EDGE_KIND_SENS_MOT {EDGE_KIND_SENS_MOT}

#define ACT_BITANH         {ACT_BITANH}
#define ACT_POSTANH        {ACT_POSTANH}
#define ACT_LIF            {ACT_LIF}

#define TRACE_STATE        {TRACE_STATE}
#define TRACE_DIFF         {TRACE_DIFF}

#define PHASE_CUE1         {PHASE_CUE1}
#define PHASE_CTX          {PHASE_CTX}

#define ABL_NO_PLAST         {ABL_NO_PLAST}
#define ABL_OMIT_SENSORY     {ABL_OMIT_SENSORY}
#define ABL_OMIT_CTX         {ABL_OMIT_CTX}
#define ABL_OMIT_CUE1        {ABL_OMIT_CUE1}
#define ABL_FREEZE_MID_PLAST {ABL_FREEZE_MID_PLAST}
#define ABL_INHIB            {ABL_INHIB}
#define ABL_MUL              {ABL_MUL}
#define ABL_GATE             {ABL_GATE}
#define ABL_MOD              {ABL_MOD}
#define ABL_HOLD_INPUT       {ABL_HOLD_INPUT}
"""

    helpers = r"""
__device__ __forceinline__ float v1_sigmoidf(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ void v1_commit_readout_t0(
    int b, int B, int k, int rec_k_base, int ww, int b_unit,
    float r_hit, float r_miss, float r_off,
    float lam_r, float kappa_delta,
    int score_k_offset, int shuf_k_offset, int shuf_b_stride,
    const int* __restrict__ tgt_unit,
    const unsigned char* __restrict__ rdy_unit,
    const unsigned char* __restrict__ score_mask,
    const float* __restrict__ shuf_r,
    const float* s_u_m,
    float* s_d_m,
    float& s_r_bar,
    float& s_r_sum,
    float& s_score_sum,
    int& s_dead_sum,
    int& s_act_sum,
    float& s_delta,
    int& s_do_plast,
    float* __restrict__ rec_rew,
    unsigned char* __restrict__ rec_cm,
    unsigned char* __restrict__ rec_ht
) {
    int kb_u = k * b_unit + ww;
    int rdy = (int)__ldg(&rdy_unit[kb_u]);
    float u0 = s_u_m[0], u1 = s_u_m[1], u2 = s_u_m[2], u3 = s_u_m[3];
    bool fin = isfinite(u0) && isfinite(u1) && isfinite(u2) && isfinite(u3);
    float mx_abs = fmaxf(fmaxf(fabsf(u0), fabsf(u1)), fmaxf(fabsf(u2), fabsf(u3)));
    bool valid = fin && (mx_abs > 0.0f);
    int act = -1;

    if (valid) {
        float best_u = u0;
        act = 0;
        if (u1 > best_u) { best_u = u1; act = 1; }
        if (u2 > best_u) { best_u = u2; act = 2; }
        if (u3 > best_u) { best_u = u3; act = 3; }
        int tie_cnt = (u0 == best_u ? 1 : 0) + (u1 == best_u ? 1 : 0) + (u2 == best_u ? 1 : 0) + (u3 == best_u ? 1 : 0);
        if (tie_cnt != 1) {
            valid = false;
            act = -1;
        }
    }
    if (valid) {
        s_d_m[0] = (act == 0 ? 1.0f : 0.0f) - 0.25f;
        s_d_m[1] = (act == 1 ? 1.0f : 0.0f) - 0.25f;
        s_d_m[2] = (act == 2 ? 1.0f : 0.0f) - 0.25f;
        s_d_m[3] = (act == 3 ? 1.0f : 0.0f) - 0.25f;
    } else {
        s_d_m[0] = 0.0f; s_d_m[1] = 0.0f; s_d_m[2] = 0.0f; s_d_m[3] = 0.0f;
    }

    int hit = (rdy && valid && (act == __ldg(&tgt_unit[kb_u]))) ? 1 : 0;
    float r_true = rdy ? (hit ? r_hit : r_miss) : r_off;
    s_r_sum += r_true;
    if (rdy) {
        if (score_mask != nullptr && __ldg(&score_mask[k - score_k_offset])) {
            s_score_sum += r_true;
        }
        ++s_act_sum;
        if (!valid) {
            ++s_dead_sum;
        }
    }

    int rec_idx = (k - rec_k_base) * B + b;
    if (rec_rew != nullptr) rec_rew[rec_idx] = r_true;
    if (rec_cm != nullptr) rec_cm[rec_idx] = (unsigned char)(rdy ? 1 : 0);
    if (rec_ht != nullptr) rec_ht[rec_idx] = (unsigned char)hit;

    s_do_plast = 0;
    s_delta = 0.0f;
#if PLASTIC
    if (rdy && valid) {
        float r_eff = r_true;
        if (shuf_r != nullptr) {
            int bs = (shuf_b_stride == B) ? b : (b % shuf_b_stride);
            r_eff = __ldg(&shuf_r[(k - shuf_k_offset) * shuf_b_stride + bs]);
        }
        s_delta = tanhf(kappa_delta * (r_eff - s_r_bar));
        s_r_bar = (1.0f - lam_r) * s_r_bar + lam_r * r_eff;
        s_do_plast = 1;
    }
#endif
}
"""

    kernel = r"""
extern "C" __global__ void __launch_bounds__(BLOCK_THREADS, MIN_BLOCKS_PER_SM) v1_rollout_chunk(
    int k_start,
    int k_end,
    int rec_k_base,
    int B,
    int b_unit,
    int flags,
    float r_hit,
    float r_miss,
    float r_off,
    int score_k_offset,
    int shuf_k_offset,
    int shuf_b_stride,
    const int* __restrict__ d_ticks_b,
    const float* __restrict__ lam_r_b,
    const float* __restrict__ kappa_delta_b,
    const float* __restrict__ beta_glob_b,
    const float* __restrict__ lam_pre_b,
    const float* __restrict__ obs_unit,
    const int* __restrict__ tgt_unit,
    const unsigned char* __restrict__ rdy_unit,
    const signed char* __restrict__ phase_unit,
    const unsigned char* __restrict__ score_mask,
    const float* __restrict__ shuf_r,
#if REG_MODE == 1
    const int* __restrict__ nb_pk,
    float* __restrict__ g_W,
    float* __restrict__ g_e,
#elif REG_MODE == 2
    const unsigned short* __restrict__ nb_pk_t,
    float* __restrict__ g_W,
    float* __restrict__ g_e,
#else
    const unsigned short* __restrict__ nb_pk_t,
    float* __restrict__ g_W_t,
    float* __restrict__ g_e_t,
#endif
    const float* __restrict__ a_act_b,
    const float* __restrict__ lam_u_logit_b,
    const float* __restrict__ eta_w_b,
    const float* __restrict__ lam_e_tick_b,
    const float* __restrict__ lam_w_b,
    float* __restrict__ g_h,
    float* __restrict__ g_u,
    float* __restrict__ g_p_src,
    float* __restrict__ g_r_bar,
    float* __restrict__ g_reward_sum,
    float* __restrict__ g_score_sum,
    float* __restrict__ g_dead_cnt,
    float* __restrict__ g_act_cnt,
    float* __restrict__ rec_rew,
    unsigned char* __restrict__ rec_cm,
    unsigned char* __restrict__ rec_ht
) {
    int b = (int)blockIdx.x;
    if (b >= B || k_start >= k_end) return;
    int tid = (int)threadIdx.x;

    // Double-buffered SMEM layout (cuts __syncthreads() per microstep from 2 -> 1):
    //   - s_h[2][N_SRC] always allocated (~6.3 KB for n_mid=768).
    //   - s_p[2][N_SRC] + s_p_sens[P_DIM] allocated ONLY when ACT_MODE == ACT_LIF (~6.4 KB extra).
    //   - Fixed small arrays s_obs[16], s_u_m[4], s_d_m[4], and block scalars.
    __shared__ float s_h[2][N_SRC];
#if ACT_MODE == ACT_LIF
    __shared__ float s_p[2][N_SRC];
    __shared__ float s_p_sens[P_DIM];
#endif
    __shared__ float s_obs[P_DIM];
    __shared__ float s_u_m[A_PORTS];
    __shared__ float s_d_m[A_PORTS];
    __shared__ float s_lam_r, s_kappa_delta, s_beta_glob;
#if ACT_MODE == ACT_LIF
    __shared__ float s_om_lam_pre;
#endif
    __shared__ float s_inv_d, s_r_bar, s_r_sum, s_score_sum, s_delta;
    __shared__ int s_dticks, s_ww, s_dead_sum, s_act_sum, s_do_plast;

    if (tid == 0) {
        int dt_i = d_ticks_b[b];
        if (dt_i < 1) dt_i = 1;
        s_dticks = dt_i;
        s_inv_d = 1.0f / (float)dt_i;
        s_ww = b % b_unit;
        s_lam_r = lam_r_b[b];
        s_kappa_delta = kappa_delta_b[b];
        s_beta_glob = beta_glob_b[b];
#if ACT_MODE == ACT_LIF
        s_om_lam_pre = 1.0f - lam_pre_b[b];
#endif
        s_r_bar = g_r_bar[b];
        s_r_sum = g_reward_sum[b];
        s_score_sum = g_score_sum[b];
        s_dead_sum = 0;
        s_act_sum = 0;
        s_delta = 0.0f;
        s_do_plast = 0;
    }

    if (tid < P_DIM) {
        s_h[0][tid] = 0.0f;
        s_h[1][tid] = 0.0f;
    }
    for (int j = tid; j < N_TIS; j += BLOCK_THREADS) {
        s_h[0][P_DIM + j] = g_h[b * N_TIS + j];
    }
#if ACT_MODE == ACT_LIF
    if (tid < P_DIM) {
        float ps0 = g_p_src[b * N_SRC + tid];
        s_p_sens[tid] = ps0;
        s_p[0][tid] = ps0;
        s_p[1][tid] = ps0;
    }
    for (int j = tid; j < N_TIS; j += BLOCK_THREADS) {
        s_p[0][P_DIM + j] = g_p_src[b * N_SRC + P_DIM + j];
    }
#endif
    __syncthreads();
    int buf = 0;

#if REG_MODE >= 1
    // 1 thread == 1 tissue node (`tid < N_TIS`), weights & traces 100% register-resident across chunk.
    bool active = (tid < N_TIS);
    int bj = b * N_TIS + tid;
    float u_reg = active ? g_u[bj] : 0.0f;
    float a_act_j = active ? __ldg(&a_act_b[bj]) : 0.0f;
    float lu_logit_j = active ? __ldg(&lam_u_logit_b[bj]) : 0.0f;
    float alpha_base_j = active ? v1_sigmoidf(lu_logit_j) : 0.0f;
    float om_alpha_base_j = 1.0f - alpha_base_j;

    float w[K_IN];
  #if PLASTIC
    float e[K_IN];
  #endif
  #if REG_MODE == 1
    unsigned int pk6[K_IN / 2];
    #if !TWO_TYPE
    unsigned int kind_mask = 0u;
    #endif
  #endif

    if (active) {
        int base_e = bj * K_IN;
        #pragma unroll
        for (int r = 0; r < K_IN; ++r) {
            w[r] = g_W[base_e + r];
  #if PLASTIC
            e[r] = g_e[base_e + r];
  #endif
        }
  #if REG_MODE == 1
        #pragma unroll
        for (int p = 0; p < K_IN / 2; ++p) {
            unsigned int lo = (unsigned int)__ldg(&nb_pk[base_e + 2 * p]) & 0xFFFFu;
            unsigned int hi = (unsigned int)__ldg(&nb_pk[base_e + 2 * p + 1]) & 0xFFFFu;
            pk6[p] = lo | (hi << 16);
    #if !TWO_TYPE
            kind_mask |= (1u << ((lo >> 12) & 0x7u));
            kind_mask |= (1u << ((hi >> 12) & 0x7u));
    #endif
        }
  #endif
    } else {
        #pragma unroll
        for (int r = 0; r < K_IN; ++r) {
            w[r] = 0.0f;
  #if PLASTIC
            e[r] = 0.0f;
  #endif
        }
  #if REG_MODE == 1
        #pragma unroll
        for (int p = 0; p < K_IN / 2; ++p) pk6[p] = 0u;
  #endif
    }

    int dticks = s_dticks;
    float inv_d_reg = s_inv_d;

    #pragma unroll 1
    for (int k = k_start; k < k_end; ++k) {
        if (tid < P_DIM) {
  #if NO_ABL
            float sv0 = __ldg(&obs_unit[(k * b_unit + s_ww) * P_DIM + tid]);
  #else
            bool zero_s = (flags & ABL_OMIT_SENSORY) != 0;
            if (!zero_s && phase_unit != nullptr && (flags & (ABL_OMIT_CTX | ABL_OMIT_CUE1))) {
                int ph = (int)__ldg(&phase_unit[k * b_unit + s_ww]);
                if (((flags & ABL_OMIT_CTX) && ph == PHASE_CTX) || ((flags & ABL_OMIT_CUE1) && ph == PHASE_CUE1)) {
                    zero_s = true;
                }
            }
            float sv0 = zero_s ? 0.0f : __ldg(&obs_unit[(k * b_unit + s_ww) * P_DIM + tid]);
  #endif
            s_obs[tid] = sv0;
            s_h[buf][tid] = sv0;
  #if ACT_MODE == ACT_LIF
            float ps0 = s_om_lam_pre * s_p_sens[tid] + sv0;
            s_p_sens[tid] = ps0;
            s_p[buf][tid] = ps0;
  #endif
        }
        __syncthreads();

        #pragma unroll 1
        for (int tau = 0; tau < dticks; ++tau) {
            int nxt = buf ^ 1;
            const float* s_h_cur = s_h[buf];
  #if ACT_MODE == ACT_LIF
            const float* s_p_cur = s_p[buf];
  #endif
            if (active) {
                float h_prev_j = s_h_cur[P_DIM + tid];
  #if ACT_MODE == ACT_LIF
                float p_prev_j = s_p_cur[P_DIM + tid];
  #endif
  #if REG_MODE == 2
                int b_tbase = b * K_IN * N_TIS + tid;
  #endif

  #if TWO_TYPE
                float z_drv = 0.0f;
                #pragma unroll
                for (int r = 0; r < K_IN; ++r) {
    #if REG_MODE == 1
                    unsigned int pk = (r & 1) ? (pk6[r >> 1] >> 16) : (pk6[r >> 1] & 0xFFFFu);
    #else
                    unsigned int pk = (unsigned int)__ldg(&nb_pk_t[b_tbase + r * N_TIS]);
    #endif
                    int src = (int)(pk & 0xFFFu);
                    float m_wh = w[r] * s_h_cur[src];
    #if NO_ABL
                    z_drv += ((pk & 0x7000u) == (TYPE_INHIB << 12)) ? -m_wh : m_wh;
    #else
                    if ((pk & 0x7000u) == (TYPE_INHIB << 12)) {
                        if ((flags & ABL_INHIB) == 0) z_drv -= m_wh;
                    } else {
                        z_drv += m_wh;
                    }
    #endif
                }
                float u_pre = om_alpha_base_j * u_reg + alpha_base_j * z_drv;
  #else
                float z_drv = 0.0f, z_mul = 0.0f, z_gate = 0.0f;
                #pragma unroll
                for (int r = 0; r < K_IN; ++r) {
    #if REG_MODE == 1
                    unsigned int pk = (r & 1) ? (pk6[r >> 1] >> 16) : (pk6[r >> 1] & 0xFFFFu);
    #else
                    unsigned int pk = (unsigned int)__ldg(&nb_pk_t[b_tbase + r * N_TIS]);
    #endif
    #if NO_ABL
                    unsigned int knd = (pk >> 12) & 0x7u;
                    float m_wh = w[r] * s_h_cur[(int)(pk & 0xFFFu)];
                    float d_term = (knd == TYPE_INHIB) ? -m_wh : ((knd == TYPE_EXC || knd == EDGE_KIND_SENS_MOT) ? m_wh : 0.0f);
                    z_drv  += d_term;
                    z_mul  += (knd == TYPE_MUL)  ? m_wh : 0.0f;
                    z_gate += (knd == TYPE_GATE) ? m_wh : 0.0f;
    #else
                    int kind = (int)((pk >> 12) & 0x7u);
                    if (kind != TYPE_MOD) {
                        int src = (int)(pk & 0xFFFu);
                        float m_wh = w[r] * s_h_cur[src];
                        if (kind == EDGE_KIND_SENS_MOT || kind == TYPE_EXC) {
                            z_drv += m_wh;
                        } else if (kind == TYPE_INHIB) {
                            if ((flags & ABL_INHIB) == 0) z_drv -= m_wh;
                        } else if (kind == TYPE_MUL) {
                            if ((flags & ABL_MUL) == 0) z_mul += m_wh;
                        } else if (kind == TYPE_GATE) {
                            if ((flags & ABL_GATE) == 0) z_gate += m_wh;
                        }
                    }
    #endif
                }
                float mul_gain = (z_mul != 0.0f) ? (1.0f + tanhf(z_mul)) : 1.0f;
                float z_eff = mul_gain * z_drv;
                float alpha = (z_gate != 0.0f) ? v1_sigmoidf(lu_logit_j + z_gate) : alpha_base_j;
                float u_pre = (z_gate != 0.0f) ? ((1.0f - alpha) * u_reg + alpha * z_eff) : (om_alpha_base_j * u_reg + alpha_base_j * z_eff);
  #endif

                float u_next;
                float h_next;
  #if ACT_MODE == ACT_BITANH
                u_next = u_pre;
                h_next = tanhf(a_act_j * u_next);
  #elif ACT_MODE == ACT_POSTANH
                u_next = u_pre;
                float au = a_act_j * u_next;
                h_next = (au > 0.0f) ? tanhf(au) : 0.0f;
  #else
                float p_next;
                if (tid < N_MID) {
                    h_next = (a_act_j * u_pre > 1.0f) ? 1.0f : 0.0f;
                    u_next = (h_next > 0.5f) ? 0.0f : u_pre;
                    p_next = s_om_lam_pre * p_prev_j + h_next;
                } else {
                    u_next = u_pre;
                    float au = a_act_j * u_next;
                    h_next = (au > 0.0f) ? tanhf(au) : 0.0f;
                    p_next = h_next;
                }
                s_p[nxt][P_DIM + tid] = p_next;
  #endif
                u_reg = u_next;
                s_h[nxt][P_DIM + tid] = h_next;

  #if PLASTIC
                float psi;
                if (tid < N_MID) {
    #if TRACE_MODE == TRACE_STATE
                    psi = h_next;
    #else
                    psi = h_next - h_prev_j;
    #endif
                } else {
                    psi = 1.0f;
                }
                if (tau == 0) {
                    float om_lam_e = 1.0f - __ldg(&lam_e_tick_b[bj]);
                    float psi_d = psi * inv_d_reg;
                    if (psi_d != 0.0f) {
                        #pragma unroll
                        for (int r = 0; r < K_IN; ++r) {
    #if REG_MODE == 1
                            unsigned int pk = (r & 1) ? (pk6[r >> 1] >> 16) : (pk6[r >> 1] & 0xFFFFu);
    #else
                            unsigned int pk = (unsigned int)__ldg(&nb_pk_t[b_tbase + r * N_TIS]);
    #endif
                            int src = (int)(pk & 0xFFFu);
    #if ACT_MODE == ACT_LIF
                            float pi = s_p_cur[src];
    #else
                            float pi = s_h_cur[src];
    #endif
                            e[r] = e[r] * om_lam_e + psi_d * pi;
                        }
                    } else {
                        #pragma unroll
                        for (int r = 0; r < K_IN; ++r) {
                            e[r] = e[r] * om_lam_e;
                        }
                    }
                } else if (psi != 0.0f) {
                    float psi_d = psi * inv_d_reg;
                    #pragma unroll
                    for (int r = 0; r < K_IN; ++r) {
    #if REG_MODE == 1
                        unsigned int pk = (r & 1) ? (pk6[r >> 1] >> 16) : (pk6[r >> 1] & 0xFFFFu);
    #else
                        unsigned int pk = (unsigned int)__ldg(&nb_pk_t[b_tbase + r * N_TIS]);
    #endif
                        int src = (int)(pk & 0xFFFu);
    #if ACT_MODE == ACT_LIF
                        float pi = s_p_cur[src];
    #else
                        float pi = s_h_cur[src];
    #endif
                        e[r] = e[r] + psi_d * pi;
                    }
                }
  #endif
                if (tau == dticks - 1 && tid >= N_MID) {
                    s_u_m[tid - N_MID] = u_reg;
                }
            }

            if (tau + 1 < dticks && tid < P_DIM) {
  #if NO_ABL
                float sv_n = 0.0f;
  #else
                float sv_n = ((flags & ABL_HOLD_INPUT) != 0) ? s_obs[tid] : 0.0f;
  #endif
                s_h[nxt][tid] = sv_n;
  #if ACT_MODE == ACT_LIF
                float ps_n = s_om_lam_pre * s_p_sens[tid] + sv_n;
                s_p_sens[tid] = ps_n;
                s_p[nxt][tid] = ps_n;
  #endif
            }
            __syncthreads();
            buf = nxt;
        }

        if (tid == 0) {
            v1_commit_readout_t0(
                b, B, k, rec_k_base, s_ww, b_unit,
                r_hit, r_miss, r_off,
                s_lam_r, s_kappa_delta,
                score_k_offset, shuf_k_offset, shuf_b_stride,
                tgt_unit, rdy_unit, score_mask, shuf_r,
                s_u_m, s_d_m,
                s_r_bar, s_r_sum, s_score_sum,
                s_dead_sum, s_act_sum, s_delta, s_do_plast,
                rec_rew, rec_cm, rec_ht
            );
        }
        __syncthreads();

  #if PLASTIC
        if (s_do_plast) {
            if (active) {
                bool is_mot = (tid >= N_MID);
    #if NO_ABL
                bool do_upd = true;
    #else
                bool do_upd = is_mot || ((flags & ABL_FREEZE_MID_PLAST) == 0);
    #endif
                if (do_upd) {
                    float L_j;
                    float rho_j;
    #if REG_MODE == 2
                    int b_tbase = b * K_IN * N_TIS + tid;
    #endif
                    if (is_mot) {
                        L_j = s_delta * s_d_m[tid - N_MID];
                        rho_j = tanhf(a_act_j * u_reg);
                    } else {
    #if TWO_TYPE
                        L_j = s_delta * s_beta_glob;
    #else
                        float z_mod = 0.0f;
      #if REG_MODE == 1
                        bool run_mod = ((kind_mask & (1u << TYPE_MOD)) != 0u);
      #else
                        bool run_mod = true;
      #endif
      #if !NO_ABL
                        run_mod = run_mod && ((flags & ABL_MOD) == 0);
      #endif
                        if (run_mod) {
                            #pragma unroll
                            for (int r = 0; r < K_IN; ++r) {
      #if REG_MODE == 1
                                unsigned int pk = (r & 1) ? (pk6[r >> 1] >> 16) : (pk6[r >> 1] & 0xFFFFu);
      #else
                                unsigned int pk = (unsigned int)__ldg(&nb_pk_t[b_tbase + r * N_TIS]);
      #endif
                                if ((int)((pk >> 12) & 0x7u) == TYPE_MOD) {
                                    int src = (int)(pk & 0xFFFu);
      #if ACT_MODE == ACT_LIF
                                    z_mod += w[r] * s_p[buf][src];
      #else
                                    z_mod += w[r] * s_h[buf][src];
      #endif
                                }
                            }
                        }
                        L_j = s_delta * ((z_mod != 0.0f) ? (s_beta_glob + tanhf(z_mod)) : s_beta_glob);
    #endif
                        rho_j = s_h[buf][P_DIM + tid];
                    }

                    float w_dec = 1.0f - __ldg(&lam_w_b[bj]) * (rho_j * rho_j);
                    float eta_j = __ldg(&eta_w_b[bj]);
                    #pragma unroll
                    for (int r = 0; r < K_IN; ++r) {
    #if REG_MODE == 1
                        unsigned int pk = (r & 1) ? (pk6[r >> 1] >> 16) : (pk6[r >> 1] & 0xFFFFu);
    #else
                        unsigned int pk = (unsigned int)__ldg(&nb_pk_t[b_tbase + r * N_TIS]);
    #endif
                        int kind = (int)((pk >> 12) & 0x7u);
                        float le = L_j * e[r];
                        float w_new = (le != 0.0f) ? (w_dec * w[r] + eta_j * tanhf(le)) : (w_dec * w[r]);
                        if (kind == TYPE_EXC || kind == TYPE_INHIB) {
                            w_new = (w_new > 0.0f) ? w_new : 0.0f;
                        }
                        w[r] = w_new;
                    }
                }
            }
            __syncthreads();
        }
  #endif
    }

    if (active) {
        g_u[bj] = u_reg;
        g_h[bj] = s_h[buf][P_DIM + tid];
        int base_e = bj * K_IN;
        #pragma unroll
        for (int r = 0; r < K_IN; ++r) {
            g_W[base_e + r] = w[r];
  #if PLASTIC
            g_e[base_e + r] = e[r];
  #endif
        }
    }
  #if ACT_MODE == ACT_LIF
    if (tid < P_DIM) {
        g_p_src[b * N_SRC + tid] = s_p_sens[tid];
    }
    if (active) {
        g_p_src[b * N_SRC + P_DIM + tid] = s_p[buf][P_DIM + tid];
    }
  #else
    if (g_p_src != nullptr) {
        if (tid < P_DIM) g_p_src[b * N_SRC + tid] = 0.0f;
        if (active) g_p_src[b * N_SRC + P_DIM + tid] = s_h[buf][P_DIM + tid];
    }
  #endif

#else
    // REG_MODE == 0: Dynamic large-brain stride path (`N_TIS > 1024`, up to `MAX_ITERS * BLOCK_THREADS`),
    // coalesced `[B, K_IN, N_TIS]` L2-resident weights & traces + double-buffered SMEM (1 sync/microstep).
    int b_edge_base = b * K_IN * N_TIS;
    int dticks = s_dticks;
    float inv_d_reg = s_inv_d;

    #pragma unroll 1
    for (int k = k_start; k < k_end; ++k) {
        if (tid < P_DIM) {
  #if NO_ABL
            float sv0 = __ldg(&obs_unit[(k * b_unit + s_ww) * P_DIM + tid]);
  #else
            bool zero_s = (flags & ABL_OMIT_SENSORY) != 0;
            if (!zero_s && phase_unit != nullptr && (flags & (ABL_OMIT_CTX | ABL_OMIT_CUE1))) {
                int ph = (int)__ldg(&phase_unit[k * b_unit + s_ww]);
                if (((flags & ABL_OMIT_CTX) && ph == PHASE_CTX) || ((flags & ABL_OMIT_CUE1) && ph == PHASE_CUE1)) {
                    zero_s = true;
                }
            }
            float sv0 = zero_s ? 0.0f : __ldg(&obs_unit[(k * b_unit + s_ww) * P_DIM + tid]);
  #endif
            s_obs[tid] = sv0;
            s_h[buf][tid] = sv0;
  #if ACT_MODE == ACT_LIF
            float ps0 = s_om_lam_pre * s_p_sens[tid] + sv0;
            s_p_sens[tid] = ps0;
            s_p[buf][tid] = ps0;
  #endif
        }
        __syncthreads();

        #pragma unroll 1
        for (int tau = 0; tau < dticks; ++tau) {
            int nxt = buf ^ 1;
            const float* s_h_cur = s_h[buf];
  #if ACT_MODE == ACT_LIF
            const float* s_p_cur = s_p[buf];
  #endif

            #pragma unroll
            for (int it = 0; it < MAX_ITERS; ++it) {
                int j = tid + it * BLOCK_THREADS;
                if (j < N_TIS) {
                    int bj = b * N_TIS + j;
                    float h_prev_j = s_h_cur[P_DIM + j];
  #if ACT_MODE == ACT_LIF
                    float p_prev_j = s_p_cur[P_DIM + j];
  #endif
  #if TWO_TYPE
                    float z_drv = 0.0f;
                    #pragma unroll
                    for (int r = 0; r < K_IN; ++r) {
                        int eo = b_edge_base + r * N_TIS + j;
                        unsigned int pk = (unsigned int)__ldg(&nb_pk_t[eo]);
                        int src = (int)(pk & 0xFFFu);
                        float m_wh = g_W_t[eo] * s_h_cur[src];
    #if NO_ABL
                        z_drv += ((pk & 0x7000u) == (TYPE_INHIB << 12)) ? -m_wh : m_wh;
    #else
                        if ((pk & 0x7000u) == (TYPE_INHIB << 12)) {
                            if ((flags & ABL_INHIB) == 0) z_drv -= m_wh;
                        } else {
                            z_drv += m_wh;
                        }
    #endif
                    }
                    float alpha = v1_sigmoidf(__ldg(&lam_u_logit_b[bj]));
                    float u_pre = (1.0f - alpha) * g_u[bj] + alpha * z_drv;
  #else
                    float z_drv = 0.0f, z_mul = 0.0f, z_gate = 0.0f;
                    #pragma unroll
                    for (int r = 0; r < K_IN; ++r) {
                        int eo = b_edge_base + r * N_TIS + j;
                        unsigned int pk = (unsigned int)__ldg(&nb_pk_t[eo]);
    #if NO_ABL
                        unsigned int knd = (pk >> 12) & 0x7u;
                        float m_wh = g_W_t[eo] * s_h_cur[(int)(pk & 0xFFFu)];
                        float d_term = (knd == TYPE_INHIB) ? -m_wh : ((knd == TYPE_EXC || knd == EDGE_KIND_SENS_MOT) ? m_wh : 0.0f);
                        z_drv  += d_term;
                        z_mul  += (knd == TYPE_MUL)  ? m_wh : 0.0f;
                        z_gate += (knd == TYPE_GATE) ? m_wh : 0.0f;
    #else
                        int kind = (int)((pk >> 12) & 0x7u);
                        if (kind != TYPE_MOD) {
                            int src = (int)(pk & 0xFFFu);
                            float m_wh = g_W_t[eo] * s_h_cur[src];
                            if (kind == EDGE_KIND_SENS_MOT || kind == TYPE_EXC) {
                                z_drv += m_wh;
                            } else if (kind == TYPE_INHIB) {
                                if ((flags & ABL_INHIB) == 0) z_drv -= m_wh;
                            } else if (kind == TYPE_MUL) {
                                if ((flags & ABL_MUL) == 0) z_mul += m_wh;
                            } else if (kind == TYPE_GATE) {
                                if ((flags & ABL_GATE) == 0) z_gate += m_wh;
                            }
                        }
    #endif
                    }

                    float mul_gain = (z_mul != 0.0f) ? (1.0f + tanhf(z_mul)) : 1.0f;
                    float z_eff = mul_gain * z_drv;
                    float alpha = v1_sigmoidf(__ldg(&lam_u_logit_b[bj]) + z_gate);
                    float u_pre = (1.0f - alpha) * g_u[bj] + alpha * z_eff;
  #endif
                    float a_act_j = __ldg(&a_act_b[bj]);

                    float u_next;
                    float h_next;
  #if ACT_MODE == ACT_BITANH
                    u_next = u_pre;
                    h_next = tanhf(a_act_j * u_next);
  #elif ACT_MODE == ACT_POSTANH
                    u_next = u_pre;
                    float au = a_act_j * u_next;
                    h_next = (au > 0.0f) ? tanhf(au) : 0.0f;
  #else
                    float p_next;
                    if (j < N_MID) {
                        h_next = (a_act_j * u_pre > 1.0f) ? 1.0f : 0.0f;
                        u_next = (h_next > 0.5f) ? 0.0f : u_pre;
                        p_next = s_om_lam_pre * p_prev_j + h_next;
                    } else {
                        u_next = u_pre;
                        float au = a_act_j * u_next;
                        h_next = (au > 0.0f) ? tanhf(au) : 0.0f;
                        p_next = h_next;
                    }
                    s_p[nxt][P_DIM + j] = p_next;
  #endif
                    g_u[bj] = u_next;
                    s_h[nxt][P_DIM + j] = h_next;

  #if PLASTIC
                    float psi;
                    if (j < N_MID) {
    #if TRACE_MODE == TRACE_STATE
                        psi = h_next;
    #else
                        psi = h_next - h_prev_j;
    #endif
                    } else {
                        psi = 1.0f;
                    }
                    if (tau == 0) {
                        float om_lam_e = 1.0f - __ldg(&lam_e_tick_b[bj]);
                        float psi_d = psi * inv_d_reg;
                        if (psi_d != 0.0f) {
                            #pragma unroll
                            for (int r = 0; r < K_IN; ++r) {
                                int eo = b_edge_base + r * N_TIS + j;
                                unsigned int pk = (unsigned int)__ldg(&nb_pk_t[eo]);
                                int src = (int)(pk & 0xFFFu);
    #if ACT_MODE == ACT_LIF
                                float pi = s_p_cur[src];
    #else
                                float pi = s_h_cur[src];
    #endif
                                g_e_t[eo] = g_e_t[eo] * om_lam_e + psi_d * pi;
                            }
                        } else {
                            #pragma unroll
                            for (int r = 0; r < K_IN; ++r) {
                                int eo = b_edge_base + r * N_TIS + j;
                                g_e_t[eo] = g_e_t[eo] * om_lam_e;
                            }
                        }
                    } else if (psi != 0.0f) {
                        float psi_d = psi * inv_d_reg;
                        #pragma unroll
                        for (int r = 0; r < K_IN; ++r) {
                            int eo = b_edge_base + r * N_TIS + j;
                            unsigned int pk = (unsigned int)__ldg(&nb_pk_t[eo]);
                            int src = (int)(pk & 0xFFFu);
    #if ACT_MODE == ACT_LIF
                            float pi = s_p_cur[src];
    #else
                            float pi = s_h_cur[src];
    #endif
                            g_e_t[eo] = g_e_t[eo] + psi_d * pi;
                        }
                    }
  #endif
                    if (tau == dticks - 1 && j >= N_MID) {
                        s_u_m[j - N_MID] = u_next;
                    }
                }
            }

            if (tau + 1 < dticks && tid < P_DIM) {
  #if NO_ABL
                float sv_n = 0.0f;
  #else
                float sv_n = ((flags & ABL_HOLD_INPUT) != 0) ? s_obs[tid] : 0.0f;
  #endif
                s_h[nxt][tid] = sv_n;
  #if ACT_MODE == ACT_LIF
                float ps_n = s_om_lam_pre * s_p_sens[tid] + sv_n;
                s_p_sens[tid] = ps_n;
                s_p[nxt][tid] = ps_n;
  #endif
            }
            __syncthreads();
            buf = nxt;
        }

        if (tid == 0) {
            v1_commit_readout_t0(
                b, B, k, rec_k_base, s_ww, b_unit,
                r_hit, r_miss, r_off,
                s_lam_r, s_kappa_delta,
                score_k_offset, shuf_k_offset, shuf_b_stride,
                tgt_unit, rdy_unit, score_mask, shuf_r,
                s_u_m, s_d_m,
                s_r_bar, s_r_sum, s_score_sum,
                s_dead_sum, s_act_sum, s_delta, s_do_plast,
                rec_rew, rec_cm, rec_ht
            );
        }
        __syncthreads();

  #if PLASTIC
        if (s_do_plast) {
            #pragma unroll
            for (int it = 0; it < MAX_ITERS; ++it) {
                int j = tid + it * BLOCK_THREADS;
                if (j < N_TIS) {
                    bool is_mot = (j >= N_MID);
    #if NO_ABL
                    bool do_upd = true;
    #else
                    bool do_upd = is_mot || ((flags & ABL_FREEZE_MID_PLAST) == 0);
    #endif
                    if (do_upd) {
                        int bj = b * N_TIS + j;
                        float L_j;
                        float rho_j;
                        if (is_mot) {
                            L_j = s_delta * s_d_m[j - N_MID];
                            rho_j = tanhf(__ldg(&a_act_b[bj]) * g_u[bj]);
                        } else {
    #if TWO_TYPE
                            L_j = s_delta * s_beta_glob;
    #else
                            float z_mod = 0.0f;
      #if NO_ABL
                            bool run_mod = true;
      #else
                            bool run_mod = ((flags & ABL_MOD) == 0);
      #endif
                            if (run_mod) {
                                #pragma unroll
                                for (int r = 0; r < K_IN; ++r) {
                                    int eo = b_edge_base + r * N_TIS + j;
                                    unsigned int pk = (unsigned int)__ldg(&nb_pk_t[eo]);
                                    if ((int)((pk >> 12) & 0x7u) == TYPE_MOD) {
                                        int src = (int)(pk & 0xFFFu);
      #if ACT_MODE == ACT_LIF
                                        z_mod += g_W_t[eo] * s_p[buf][src];
      #else
                                        z_mod += g_W_t[eo] * s_h[buf][src];
      #endif
                                    }
                                }
                            }
                            L_j = s_delta * ((z_mod != 0.0f) ? (s_beta_glob + tanhf(z_mod)) : s_beta_glob);
    #endif
                            rho_j = s_h[buf][P_DIM + j];
                        }

                        float w_dec = 1.0f - __ldg(&lam_w_b[bj]) * (rho_j * rho_j);
                        float eta_j = __ldg(&eta_w_b[bj]);
                        #pragma unroll
                        for (int r = 0; r < K_IN; ++r) {
                            int eo = b_edge_base + r * N_TIS + j;
                            unsigned int pk = (unsigned int)__ldg(&nb_pk_t[eo]);
                            int kind = (int)((pk >> 12) & 0x7u);
                            float le = L_j * g_e_t[eo];
                            float w_new = (le != 0.0f) ? (w_dec * g_W_t[eo] + eta_j * tanhf(le)) : (w_dec * g_W_t[eo]);
                            if (kind == TYPE_EXC || kind == TYPE_INHIB) {
                                w_new = (w_new > 0.0f) ? w_new : 0.0f;
                            }
                            g_W_t[eo] = w_new;
                        }
                    }
                }
            }
            __syncthreads();
        }
  #endif
    }

    for (int j = tid; j < N_TIS; j += BLOCK_THREADS) {
        g_h[b * N_TIS + j] = s_h[buf][P_DIM + j];
    }
  #if ACT_MODE == ACT_LIF
    if (tid < P_DIM) {
        g_p_src[b * N_SRC + tid] = s_p_sens[tid];
    }
    for (int j = tid; j < N_TIS; j += BLOCK_THREADS) {
        g_p_src[b * N_SRC + P_DIM + j] = s_p[buf][P_DIM + j];
    }
  #else
    if (g_p_src != nullptr) {
        if (tid < P_DIM) g_p_src[b * N_SRC + tid] = 0.0f;
        for (int j = tid; j < N_TIS; j += BLOCK_THREADS) {
            g_p_src[b * N_SRC + P_DIM + j] = s_h[buf][P_DIM + j];
        }
    }
  #endif
#endif

    if (tid == 0) {
        g_r_bar[b] = s_r_bar;
        g_reward_sum[b] = s_r_sum;
        g_score_sum[b] = s_score_sum;
        g_dead_cnt[b] += (float)s_dead_sum;
        g_act_cnt[b] += (float)s_act_sum;
    }
}
"""
    return defs + "\n" + helpers + "\n" + kernel


# ---------------------------------------------------------------------------
# Compilation, Atomic Disk Cache & Zero-Spill Enforcement
# ---------------------------------------------------------------------------

def _select_launch_plan(n_mid: int) -> list[tuple[int, int, int, int]]:
    """Return ordered `(block_threads, reg_mode, max_iters, min_blks_per_sm)` attempts for any `n_mid`."""
    nm = int(n_mid)
    nt = nm + A_PORTS
    if nm < 1 or nt + P_DIM > 4096:
        raise ValueError(f"n_mid={nm} (n_tis={nt}) out of 12-bit src_idx range (expected 1 <= n_mid <= {4096 - P_DIM - A_PORTS})")
    if nt <= 1024:
        bt = max(32, ((nt + 31) // 32) * 32)
        if bt <= 448:
            return [
                (bt, 1, 1, 2),   # 2 blk/SM high occupancy full reg residency
                (bt, 2, 1, 2),   # 2 blk/SM reg-lean (__ldg nb_pk_t)
                (bt, 1, 1, 1),   # 1 blk/SM full reg residency
                (bt, 2, 1, 1),   # 1 blk/SM reg-lean
                (min(768, bt), 0, max(2, (nt + min(768, bt) - 1) // min(768, bt)), 1),
            ]
        return [
            (bt, 1, 1, 1),   # Full register residency: w[12] + e[12] + pk6[6]
            (bt, 2, 1, 1),   # Register-lean fallback: w[12] + e[12], nb_pk_t via __ldg
            (min(768, bt), 0, max(2, (nt + min(768, bt) - 1) // min(768, bt)), 1),
        ]
    # Expanded brain (`n_tis > 1024`, e.g. n_mid=1152 -> n_tis=1156): coalesced L2 stride mode
    bt = 768
    max_iters = max(2, (nt + bt - 1) // bt)
    if max_iters > 6:
        bt = 1024
        max_iters = max(2, (nt + bt - 1) // bt)
    return [(bt, 0, max_iters, 1)]


def _compile_single_variant(
    *,
    n_mid: int,
    act_mode: int,
    trace_mode: int,
    plastic: bool,
    reg_mode: int,
    block_threads: int,
    min_blks_per_sm: int,
    max_iters: int,
    no_abl: bool = False,
    two_type: bool = False,
    props: Any,
    nvrtc: ctypes.CDLL,
    nvcuda: ctypes.CDLL,
    nvrtc_name: str,
) -> tuple[ctypes.c_void_p, ctypes.c_void_p, dict[str, Any]]:
    maj, min_ = int(props.major), int(props.minor)
    src = build_v1_cuda_source(
        n_mid=n_mid,
        act_mode=act_mode,
        trace_mode=trace_mode,
        plastic=plastic,
        reg_mode=reg_mode,
        block_threads=block_threads,
        min_blks_per_sm=min_blks_per_sm,
        max_iters=max_iters,
        no_abl=no_abl,
        two_type=two_type,
    )
    cuda_ver = str(torch.version.cuda or "unknown")
    # Strict IEEE-754 FP32 compile flags: --fmad=false, ZERO --use_fast_math
    common_flags = ("--fmad=false",)
    flags_tag = ",".join(common_flags)
    digest = hashlib.sha256(
        f"{_KERNEL_VERSION_TAG}|{nvrtc_name}|{cuda_ver}|sm_{maj}{min_}|flags={flags_tag}|"
        f"nm={n_mid}|am={act_mode}|tm={trace_mode}|pl={int(plastic)}|"
        f"na={int(no_abl)}|tt={int(two_type)}|"
        f"rm={reg_mode}|bt={block_threads}|mb={min_blks_per_sm}|mi={max_iters}|{src}".encode("utf-8")
    ).hexdigest()[:32]

    disable_cache = os.environ.get("NVRTC_DISABLE_CACHE", "").strip() == "1"
    cache_dir = _get_cache_dir()
    raw_bytes: bytes | None = None
    used_ext = ".cubin"
    if not disable_cache:
        for ext in (".cubin", ".ptx"):
            cpath = cache_dir / f"v1ct_{digest}{ext}"
            if cpath.is_file():
                raw_bytes = cpath.read_bytes()
                used_ext = ext
                break

    if not raw_bytes:
        prog = ctypes.c_void_p()
        rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode("utf-8"), b"celltype_v1.cu", 0, None, None)
        if rc != 0:
            raise RuntimeError(f"nvrtcCreateProgram failed with rc={rc}")
        opts_list = [f"--gpu-architecture=sm_{maj}{min_}".encode("utf-8"), *(f.encode("utf-8") for f in common_flags)]
        opts = (ctypes.c_char_p * len(opts_list))(*opts_list)
        if nvrtc.nvrtcCompileProgram(prog, len(opts_list), opts) == 0:
            sz = ctypes.c_size_t()
            if nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(sz)) == 0 and sz.value > 0:
                buf = ctypes.create_string_buffer(sz.value)
                if nvrtc.nvrtcGetCUBIN(prog, ctypes.cast(buf, ctypes.c_void_p)) != 0:
                    nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
                    raise RuntimeError("nvrtcGetCUBIN failed")
                raw_bytes = buf.raw
                used_ext = ".cubin"

        if not raw_bytes:
            nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
            prog = ctypes.c_void_p()
            rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode("utf-8"), b"celltype_v1.cu", 0, None, None)
            if rc != 0:
                raise RuntimeError(f"nvrtcCreateProgram (PTX fallback) failed with rc={rc}")
            opts_p_list = [
                f"--gpu-architecture=compute_{maj}{min_}".encode("utf-8"),
                *(f.encode("utf-8") for f in common_flags),
            ]
            opts_p = (ctypes.c_char_p * len(opts_p_list))(*opts_p_list)
            if nvrtc.nvrtcCompileProgram(prog, len(opts_p_list), opts_p) != 0:
                lsz = ctypes.c_size_t()
                nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(lsz))
                lbuf = ctypes.create_string_buffer(max(1, lsz.value))
                nvrtc.nvrtcGetProgramLog(prog, ctypes.cast(lbuf, ctypes.c_void_p))
                nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
                raise RuntimeError(
                    f"NVRTC compile failed for Celltype V1 (sm_{maj}{min_}, nm={n_mid}, am={act_mode}, "
                    f"tm={trace_mode}, pl={int(plastic)}, bt={block_threads}, rm={reg_mode}):\n"
                    f"{lbuf.value.decode('utf-8', errors='replace')}"
                )
            sz = ctypes.c_size_t()
            if nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(sz)) != 0 or sz.value == 0:
                nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
                raise RuntimeError("nvrtcGetPTXSize failed")
            buf = ctypes.create_string_buffer(sz.value)
            if nvrtc.nvrtcGetPTX(prog, ctypes.cast(buf, ctypes.c_void_p)) != 0:
                nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
                raise RuntimeError("nvrtcGetPTX failed")
            raw_bytes = buf.raw
            used_ext = ".ptx"

        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
        if not disable_cache:
            cache_dir.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(prefix=f".tmp_v1ct_{digest}_", dir=str(cache_dir))
            try:
                with os.fdopen(fd, "wb") as f:
                    f.write(raw_bytes)
                os.replace(tmp_name, cache_dir / f"v1ct_{digest}{used_ext}")
            except Exception:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise

    img = ctypes.create_string_buffer(raw_bytes, len(raw_bytes))
    mod = ctypes.c_void_p()
    fn = ctypes.c_void_p()
    rc = nvcuda.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(img, ctypes.c_void_p))
    if rc != 0:
        raise RuntimeError(f"cuModuleLoadData failed with rc={rc}")
    rc = nvcuda.cuModuleGetFunction(ctypes.byref(fn), mod, b"v1_rollout_chunk")
    if rc != 0:
        raise RuntimeError(f"cuModuleGetFunction(v1_rollout_chunk) failed with rc={rc}")

    shm, loc, regs, max_thr = ctypes.c_int(), ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    assert nvcuda.cuFuncGetAttribute(ctypes.byref(max_thr), CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, fn) == 0
    assert nvcuda.cuFuncGetAttribute(ctypes.byref(shm), CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, fn) == 0
    assert nvcuda.cuFuncGetAttribute(ctypes.byref(loc), CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, fn) == 0
    assert nvcuda.cuFuncGetAttribute(ctypes.byref(regs), CU_FUNC_ATTRIBUTE_NUM_REGS, fn) == 0

    blks_sm = ctypes.c_int(0)
    if int(max_thr.value) >= int(block_threads):
        nvcuda.cuOccupancyMaxActiveBlocksPerMultiprocessor(
            ctypes.byref(blks_sm), fn, int(block_threads), ctypes.c_size_t(0)
        )

    attrs: dict[str, Any] = {
        "arch": f"sm_{maj}{min_}",
        "image_kind": used_ext.lstrip("."),
        "n_mid": int(n_mid),
        "n_tis": int(n_mid) + A_PORTS,
        "n_src": P_DIM + int(n_mid) + A_PORTS,
        "act_mode": int(act_mode),
        "trace_mode": int(trace_mode),
        "plastic": bool(plastic),
        "no_abl": bool(no_abl),
        "two_type": bool(two_type),
        "reg_mode": int(reg_mode),
        "block_threads": int(block_threads),
        "min_blks_per_sm": int(min_blks_per_sm),
        "max_iters": int(max_iters),
        "static_shm_bytes": int(shm.value),
        "dyn_smem_bytes": 0,
        "shared_bytes": int(shm.value),
        "local_spill_bytes": int(loc.value),
        "num_regs": int(regs.value),
        "max_threads_per_block": int(max_thr.value),
        "active_blks_per_sm": int(blks_sm.value),
        "fmad_disabled": True,
    }
    return mod, fn, attrs


def _get_or_compile_v1_kernel(
    *,
    n_mid: int,
    act_mode: int,
    trace_mode: int,
    plastic: bool,
    no_abl: bool = False,
    two_type: bool = False,
    device: torch.device,
) -> tuple[ctypes.c_void_p, ctypes.c_void_p, dict[str, Any]]:
    dev_idx = 0 if device.index is None else int(device.index)
    props = torch.cuda.get_device_properties(dev_idx)
    maj, min_ = int(props.major), int(props.minor)
    nm = int(n_mid)
    am = normalize_act_mode(act_mode)
    tm = normalize_trace_mode(trace_mode)
    pl = bool(plastic)
    na = bool(no_abl)
    tt = bool(two_type)

    cache_key = (maj, min_, nm, am, tm, int(pl), int(na), int(tt))
    if cache_key in _KERNEL_CACHE:
        return _KERNEL_CACHE[cache_key]

    plan = _select_launch_plan(nm)
    nvrtc, nvcuda, nvrtc_name = _init_nvrtc()
    last_attrs: dict[str, Any] | None = None
    chosen: tuple[ctypes.c_void_p, ctypes.c_void_p, dict[str, Any]] | None = None

    for bt_try, rm_try, mi_try, mb_try in plan:
        mod, fn, attrs = _compile_single_variant(
            n_mid=nm,
            act_mode=am,
            trace_mode=tm,
            plastic=pl,
            reg_mode=rm_try,
            block_threads=bt_try,
            min_blks_per_sm=mb_try,
            max_iters=mi_try,
            no_abl=na,
            two_type=tt,
            props=props,
            nvrtc=nvrtc,
            nvcuda=nvcuda,
            nvrtc_name=nvrtc_name,
        )
        last_attrs = attrs
        ok_spill = attrs["local_spill_bytes"] == 0
        ok_regs = 0 < attrs["num_regs"] <= 255
        ok_occ = attrs["active_blks_per_sm"] >= 1
        if ok_spill and ok_regs and ok_occ and attrs["active_blks_per_sm"] >= mb_try:
            chosen = (mod, fn, attrs)
            break
        if chosen is None and ok_spill and ok_regs and ok_occ:
            chosen = (mod, fn, attrs)

    if chosen is None:
        raise RuntimeError(
            f"Celltype V1 NVRTC kernel failed hard constraints (0 B spill, 0<regs<=255, >=1 blk/SM): {last_attrs}"
        )
    mod, fn, attrs = chosen
    if attrs["local_spill_bytes"] != 0:
        raise RuntimeError(f"Celltype V1 NVRTC local register spill forbidden: {attrs}")
    if not (0 < attrs["num_regs"] <= 255):
        raise RuntimeError(f"Celltype V1 NVRTC invalid num_regs: {attrs}")
    if attrs["active_blks_per_sm"] < 1:
        raise RuntimeError(f"Celltype V1 NVRTC zero active blocks/SM: {attrs}")

    _KERNEL_CACHE[cache_key] = (mod, fn, attrs)
    return mod, fn, attrs


def probe_v1_kernel_attrs(
    *,
    n_mid: int = 768,
    act_mode: int | str = 1,
    trace_mode: int | str = 0,
    plastic: bool = True,
    no_abl: bool = False,
    two_type: bool = False,
    gpu_profile: str = "auto",
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Compile (or fetch cached) Celltype V1 CUDA kernel and return exact hardware attributes."""
    enforce_pure_fp32()
    am = normalize_act_mode(act_mode)
    tm = normalize_trace_mode(trace_mode)
    dev = torch.device(device)
    _, _, attrs = _get_or_compile_v1_kernel(
        n_mid=int(n_mid),
        act_mode=am,
        trace_mode=tm,
        plastic=bool(plastic),
        no_abl=bool(no_abl),
        two_type=bool(two_type),
        device=dev,
    )
    out = dict(attrs)
    out["gpu_profile"] = resolve_v1_gpu_profile(gpu_profile)
    return out


# Convenience alias matching V0 naming style
get_v1_kernel_attrs = probe_v1_kernel_attrs


# ---------------------------------------------------------------------------
# Main CUDA Rollout Entry Point
# ---------------------------------------------------------------------------

def _as_batch_vec_f32(x: torch.Tensor | float, B: int, device: torch.device, name: str) -> torch.Tensor:
    if isinstance(x, (int, float)):
        return torch.full((B,), float(x), dtype=torch.float32, device=device)
    t = x.to(device=device, dtype=torch.float32)
    if t.ndim == 0:
        return t.expand(B).contiguous()
    if t.ndim != 1 or int(t.shape[0]) != B:
        raise ValueError(f"Expected {name} shape ({B},), got {tuple(t.shape)}")
    return t.contiguous()


def run_v1_rollout_cuda(
    *,
    nb_pk: torch.Tensor,
    W0: torch.Tensor,
    a_act: torch.Tensor,
    lam_u_logit: torch.Tensor,
    eta_w: torch.Tensor,
    lam_e_tick: torch.Tensor,
    lam_w: torch.Tensor,
    d_ticks: torch.Tensor,
    lam_r: torch.Tensor,
    kappa_delta: torch.Tensor,
    beta_glob: torch.Tensor,
    lam_pre: torch.Tensor,
    obs_unit: torch.Tensor,
    target_unit: torch.Tensor,
    ready_unit: torch.Tensor,
    phase_unit: torch.Tensor | None = None,
    score_mask: torch.Tensor | None = None,
    r_hit: float = 1.0,
    r_miss: float = -1.0,
    r_off: float = 0.0,
    act_mode: int | str = 1,
    trace_mode: int | str = 0,
    ablate_flags: int = 0,
    two_type: bool = False,
    shuffled_rewards: torch.Tensor | None = None,
    k_start: int = 0,
    k_end: int | None = None,
    chunk_trials: int | None = 0,
    gpu_profile: str = "auto",
    record_traces: bool = False,
    return_state: bool = False,
    state_bufs: dict[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Execute pure-FP32 Celltype Graph V1 rollout on CUDA via zero-spill NVRTC kernel.

    `W0` is never mutated in-place (unless explicitly aliased inside `state_bufs`).
    Supports dynamic `n_mid` (e.g. `192/384/768/1152`), all 3 activation modes
    (`BiTanh`, `PosTanh`, `LIF`), both eligibility traces (`state`, `diff`),
    chunked rollouts with exact `p_src` persistence, `k_start`/`k_end` slicing,
    `state_bufs` continuation, and all 10-bit ablation flags.
    """
    enforce_pure_fp32()
    am = normalize_act_mode(act_mode)
    tm = normalize_trace_mode(trace_mode)
    flags = int(ablate_flags)
    eff_plastic = (flags & ABL_NO_PLAST) == 0

    if not W0.is_cuda:
        raise ValueError("run_v1_rollout_cuda requires CUDA tensors.")
    dev = W0.device

    if nb_pk.ndim != 3 or int(nb_pk.shape[2]) != K_IN:
        raise ValueError(f"Expected nb_pk [B, N_tis, {K_IN}], got {tuple(nb_pk.shape)}")
    B, n_tis, _ = int(nb_pk.shape[0]), int(nb_pk.shape[1]), int(nb_pk.shape[2])
    n_mid = n_tis - A_PORTS
    if n_mid <= 0:
        raise ValueError(f"Invalid n_tis={n_tis} for A_PORTS={A_PORTS}")
    n_src = P_DIM + n_tis
    if tuple(W0.shape) != (B, n_tis, K_IN):
        raise ValueError(f"Expected W0 {(B, n_tis, K_IN)}, got {tuple(W0.shape)}")
    if obs_unit.ndim != 3 or int(obs_unit.shape[2]) != P_DIM:
        raise ValueError(f"Expected obs_unit [K, B_unit, {P_DIM}], got {tuple(obs_unit.shape)}")

    k_tot, b_unit = int(obs_unit.shape[0]), int(obs_unit.shape[1])
    ks = int(k_start)
    ke = k_tot if k_end is None else int(k_end)
    if ks < 0 or ke < ks or ke > k_tot:
        raise ValueError(f"Invalid tick slice k_start={ks}, k_end={ke} for k_tot={k_tot}")
    k_len = ke - ks

    # Prepare state buffers (preserving & updating `state_bufs` in-place when provided)
    def _state_or_zero(key: str, shape: tuple[int, ...], fill: float = 0.0) -> torch.Tensor:
        if state_bufs is not None and key in state_bufs:
            return state_bufs[key].to(device=dev, dtype=torch.float32).contiguous()
        if fill == 0.0:
            return torch.zeros(shape, dtype=torch.float32, device=dev)
        return torch.full(shape, float(fill), dtype=torch.float32, device=dev)

    g_h = _state_or_zero("h", (B, n_tis))
    g_u = _state_or_zero("u", (B, n_tis))
    g_r_bar = _state_or_zero("r_bar", (B,), fill=float(r_off))
    g_reward_sum = _state_or_zero("reward_sum", (B,))
    g_score_sum = _state_or_zero("score_sum", (B,))
    g_dead_cnt = _state_or_zero("dead_cnt", (B,))
    g_act_cnt = _state_or_zero("act_cnt", (B,))

    need_p_buf = (am == ACT_LIF) or bool(return_state) or (state_bufs is not None and "p_src" in state_bufs)
    if need_p_buf:
        if state_bufs is not None and "p_src" in state_bufs:
            g_p_src: torch.Tensor | None = state_bufs["p_src"].to(device=dev, dtype=torch.float32).contiguous()
        else:
            g_p_src = torch.zeros((B, n_src), dtype=torch.float32, device=dev)
            if state_bufs is not None and "h" in state_bufs:
                g_p_src[:, P_DIM:].copy_(g_h)
    else:
        g_p_src = None

    rec_rew = torch.empty((k_len, B), dtype=torch.float32, device=dev) if record_traces else None
    rec_cm = torch.empty((k_len, B), dtype=torch.bool, device=dev) if record_traces else None
    rec_ht = torch.empty((k_len, B), dtype=torch.bool, device=dev) if record_traces else None

    if B == 0 or k_len == 0:
        W_src = state_bufs["W"].to(device=dev, dtype=torch.float32) if (state_bufs is not None and "W" in state_bufs) else W0.to(device=dev, dtype=torch.float32).clone()
        e_src = state_bufs["e"].to(device=dev, dtype=torch.float32) if (state_bufs is not None and "e" in state_bufs) else torch.zeros((B, n_tis, K_IN), dtype=torch.float32, device=dev)
        if g_p_src is not None and am != ACT_LIF:
            g_p_src[:, :P_DIM].zero_()
            g_p_src[:, P_DIM:].copy_(g_h)
        out: dict[str, Any] = {
            "reward_sum": g_reward_sum,
            "score_sum": g_score_sum,
            "dead_cnt": g_dead_cnt,
            "act_cnt": g_act_cnt,
            "rec_rew": rec_rew,
            "rec_cm": rec_cm,
            "rec_ht": rec_ht,
            "backend": "cuda",
        }
        if return_state:
            out.update({
                "W": W_src,
                "e": e_src,
                "u": g_u,
                "h": g_h,
                "p_src": g_p_src if g_p_src is not None else torch.cat([torch.zeros((B, P_DIM), dtype=torch.float32, device=dev), g_h], dim=1),
                "r_bar": g_r_bar,
            })
        return out

    # Prepare contiguous typed inputs
    nb_pk_i32 = nb_pk.to(device=dev, dtype=torch.int32).contiguous()
    a_act_c = a_act.to(device=dev, dtype=torch.float32).contiguous()
    lu_logit_c = lam_u_logit.to(device=dev, dtype=torch.float32).contiguous()
    eta_w_c = eta_w.to(device=dev, dtype=torch.float32).contiguous()
    lam_e_c = lam_e_tick.to(device=dev, dtype=torch.float32).contiguous()
    lam_w_c = lam_w.to(device=dev, dtype=torch.float32).contiguous()

    d_ticks_c = d_ticks.to(device=dev, dtype=torch.int32).contiguous()
    lam_r_c = _as_batch_vec_f32(lam_r, B, dev, "lam_r")
    kappa_c = _as_batch_vec_f32(kappa_delta, B, dev, "kappa_delta")
    beta_c = _as_batch_vec_f32(beta_glob, B, dev, "beta_glob")
    lam_pre_c = _as_batch_vec_f32(lam_pre, B, dev, "lam_pre")

    obs_c = obs_unit.to(device=dev, dtype=torch.float32).contiguous()
    tgt_c = target_unit.to(device=dev, dtype=torch.int32).contiguous()
    rdy_c = ready_unit.to(device=dev, dtype=torch.uint8).contiguous()
    ph_c = phase_unit.to(device=dev, dtype=torch.int8).contiguous() if phase_unit is not None else None

    mask_c = None
    score_k_offset = 0
    if score_mask is not None:
        mask_c = score_mask.to(device=dev, dtype=torch.uint8).contiguous()
        if int(mask_c.shape[0]) == k_tot:
            score_k_offset = 0
        elif int(mask_c.shape[0]) == k_len:
            score_k_offset = ks
        else:
            raise ValueError(f"score_mask length {int(mask_c.shape[0])} matches neither k_tot={k_tot} nor k_len={k_len}")

    shuf_c = None
    shuf_k_offset = 0
    shuf_b_stride = 1
    if shuffled_rewards is not None:
        shuf_t = shuffled_rewards.to(device=dev, dtype=torch.float32)
        if shuf_t.ndim == 1:
            shuf_t = shuf_t[:, None]
        shuf_c = shuf_t.contiguous()
        if int(shuf_c.shape[0]) == k_tot:
            shuf_k_offset = 0
        elif int(shuf_c.shape[0]) == k_len:
            shuf_k_offset = ks
        else:
            raise ValueError(
                f"shuffled_rewards length {int(shuf_c.shape[0])} matches neither k_tot={k_tot} nor k_len={k_len}"
            )
        shuf_b_stride = int(shuf_c.shape[1])

    eff_no_abl = (flags == 0)
    eff_two_type = bool(two_type)
    _, fn, attrs = _get_or_compile_v1_kernel(
        n_mid=n_mid,
        act_mode=am,
        trace_mode=tm,
        plastic=eff_plastic,
        no_abl=eff_no_abl,
        two_type=eff_two_type,
        device=dev,
    )
    reg_mode = int(attrs["reg_mode"])
    bt = int(attrs["block_threads"])

    W_init = state_bufs["W"] if (state_bufs is not None and "W" in state_bufs) else W0
    e_init = state_bufs["e"] if (state_bufs is not None and "e" in state_bufs) else None

    # Layout selection matching compiled reg_mode
    if reg_mode == 1:
        nb_arg = nb_pk_i32
        W_work = W_init.to(device=dev, dtype=torch.float32).clone().contiguous()
        if eff_plastic:
            e_work = (
                e_init.to(device=dev, dtype=torch.float32).clone().contiguous()
                if e_init is not None
                else torch.zeros((B, n_tis, K_IN), dtype=torch.float32, device=dev)
            )
        else:
            e_work = None
    elif reg_mode == 2:
        nb_arg = nb_pk_i32.transpose(1, 2).contiguous().to(torch.uint16)
        W_work = W_init.to(device=dev, dtype=torch.float32).clone().contiguous()
        if eff_plastic:
            e_work = (
                e_init.to(device=dev, dtype=torch.float32).clone().contiguous()
                if e_init is not None
                else torch.zeros((B, n_tis, K_IN), dtype=torch.float32, device=dev)
            )
        else:
            e_work = None
    else:
        nb_arg = nb_pk_i32.transpose(1, 2).contiguous().to(torch.uint16)
        W_work = W_init.to(device=dev, dtype=torch.float32).transpose(1, 2).contiguous()
        if eff_plastic:
            e_work = (
                e_init.to(device=dev, dtype=torch.float32).transpose(1, 2).contiguous()
                if e_init is not None
                else torch.zeros((B, K_IN, n_tis), dtype=torch.float32, device=dev)
            )
        else:
            e_work = None

    if chunk_trials is None or int(chunk_trials) <= 0:
        max_d = int(d_ticks_c.max().item())
        c_trials = suggest_v1_chunk_trials(
            max_d, gpu_profile=gpu_profile, total_ticks=k_len, b_size=B, n_mid=n_mid, act_mode=am
        )
    else:
        c_trials = max(1, min(k_len, int(chunk_trials)))

    _, nvcuda, _ = _init_nvrtc()
    stream_h = ctypes.c_void_p(int(torch.cuda.current_stream(dev).cuda_stream))

    def _ptr(t: torch.Tensor | None) -> ctypes.c_void_p:
        return ctypes.c_void_p(int(t.data_ptr()) if t is not None else 0)

    c_rec_base = ctypes.c_int(ks)
    c_B = ctypes.c_int(B)
    c_b_unit = ctypes.c_int(b_unit)
    c_flags = ctypes.c_int(flags)
    c_rhit = ctypes.c_float(float(r_hit))
    c_rmiss = ctypes.c_float(float(r_miss))
    c_roff = ctypes.c_float(float(r_off))
    c_sc_off = ctypes.c_int(score_k_offset)
    c_sh_off = ctypes.c_int(shuf_k_offset)
    c_sstride = ctypes.c_int(shuf_b_stride)

    p_dt = _ptr(d_ticks_c)
    p_lr = _ptr(lam_r_c)
    p_kd = _ptr(kappa_c)
    p_bg = _ptr(beta_c)
    p_lp = _ptr(lam_pre_c)
    p_obs = _ptr(obs_c)
    p_tgt = _ptr(tgt_c)
    p_rdy = _ptr(rdy_c)
    p_ph = _ptr(ph_c)
    p_msk = _ptr(mask_c)
    p_shuf = _ptr(shuf_c)
    p_nb = _ptr(nb_arg)
    p_W = _ptr(W_work)
    p_e = _ptr(e_work)
    p_aact = _ptr(a_act_c)
    p_lu = _ptr(lu_logit_c)
    p_eta = _ptr(eta_w_c)
    p_le = _ptr(lam_e_c)
    p_lw = _ptr(lam_w_c)
    p_h = _ptr(g_h)
    p_u = _ptr(g_u)
    p_psrc = _ptr(g_p_src)
    p_rbar = _ptr(g_r_bar)
    p_rsum = _ptr(g_reward_sum)
    p_ssum = _ptr(g_score_sum)
    p_dead = _ptr(g_dead_cnt)
    p_act = _ptr(g_act_cnt)
    p_rrew = _ptr(rec_rew)
    p_rcm = _ptr(rec_cm)
    p_rht = _ptr(rec_ht)

    for k0 in range(ks, ke, c_trials):
        k1 = min(ke, k0 + c_trials)
        c_k0 = ctypes.c_int(k0)
        c_k1 = ctypes.c_int(k1)
        args = (
            c_k0, c_k1, c_rec_base, c_B, c_b_unit, c_flags,
            c_rhit, c_rmiss, c_roff,
            c_sc_off, c_sh_off, c_sstride,
            p_dt, p_lr, p_kd, p_bg, p_lp,
            p_obs, p_tgt, p_rdy, p_ph, p_msk, p_shuf,
            p_nb, p_W, p_e,
            p_aact, p_lu, p_eta, p_le, p_lw,
            p_h, p_u, p_psrc,
            p_rbar, p_rsum, p_ssum, p_dead, p_act,
            p_rrew, p_rcm, p_rht,
        )
        params = (ctypes.c_void_p * len(args))(*(ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args))
        rc = nvcuda.cuLaunchKernel(
            fn,
            B, 1, 1,
            bt, 1, 1,
            0,
            stream_h,
            params,
            None,
        )
        if rc != 0:
            raise RuntimeError(
                f"cuLaunchKernel(v1_rollout_chunk) failed with rc={rc} "
                f"(k={k0}..{k1}, B={B}, n_mid={n_mid}, act={am}, trace={tm}, bt={bt})"
            )

    W_ret: torch.Tensor | None = None
    e_ret: torch.Tensor | None = None
    if return_state or state_bufs is not None:
        if reg_mode == 0:
            W_ret = W_work.transpose(1, 2).contiguous()
            if e_work is not None:
                e_ret = e_work.transpose(1, 2).contiguous()
            elif e_init is not None:
                e_ret = e_init.to(device=dev, dtype=torch.float32).clone()
            else:
                e_ret = torch.zeros((B, n_tis, K_IN), dtype=torch.float32, device=dev)
        else:
            W_ret = W_work
            if e_work is not None:
                e_ret = e_work
            elif e_init is not None:
                e_ret = e_init.to(device=dev, dtype=torch.float32).clone()
            else:
                e_ret = torch.zeros((B, n_tis, K_IN), dtype=torch.float32, device=dev)

    if state_bufs is not None:
        assert W_ret is not None and e_ret is not None
        if "W" in state_bufs:
            state_bufs["W"].copy_(W_ret)
        if "e" in state_bufs:
            state_bufs["e"].copy_(e_ret)
        if "u" in state_bufs and state_bufs["u"].data_ptr() != g_u.data_ptr():
            state_bufs["u"].copy_(g_u)
        if "h" in state_bufs and state_bufs["h"].data_ptr() != g_h.data_ptr():
            state_bufs["h"].copy_(g_h)
        if "p_src" in state_bufs and g_p_src is not None and state_bufs["p_src"].data_ptr() != g_p_src.data_ptr():
            state_bufs["p_src"].copy_(g_p_src)
        if "r_bar" in state_bufs and state_bufs["r_bar"].data_ptr() != g_r_bar.data_ptr():
            state_bufs["r_bar"].copy_(g_r_bar)
        if "reward_sum" in state_bufs and state_bufs["reward_sum"].data_ptr() != g_reward_sum.data_ptr():
            state_bufs["reward_sum"].copy_(g_reward_sum)
        if "score_sum" in state_bufs and state_bufs["score_sum"].data_ptr() != g_score_sum.data_ptr():
            state_bufs["score_sum"].copy_(g_score_sum)
        if "dead_cnt" in state_bufs and state_bufs["dead_cnt"].data_ptr() != g_dead_cnt.data_ptr():
            state_bufs["dead_cnt"].copy_(g_dead_cnt)
        if "act_cnt" in state_bufs and state_bufs["act_cnt"].data_ptr() != g_act_cnt.data_ptr():
            state_bufs["act_cnt"].copy_(g_act_cnt)

    out = {
        "reward_sum": g_reward_sum,
        "score_sum": g_score_sum,
        "dead_cnt": g_dead_cnt,
        "act_cnt": g_act_cnt,
        "rec_rew": rec_rew,
        "rec_cm": rec_cm,
        "rec_ht": rec_ht,
        "backend": "cuda",
    }
    if return_state:
        assert W_ret is not None and e_ret is not None and g_p_src is not None
        out.update({
            "W": W_ret,
            "e": e_ret,
            "u": g_u,
            "h": g_h,
            "p_src": g_p_src,
            "r_bar": g_r_bar,
        })
    return out


# ---------------------------------------------------------------------------
# Zero-Spill Fused NVRTC Development Kernel (32-NN + 4-Branch f_wire + Top-12)
# ---------------------------------------------------------------------------

def build_v1_dev_wire_cuda_source(*, block_threads: int = 256, min_blks_per_sm: int = 2) -> str:
    """Build pure-FP32 warp-per-node fused development kernel:
    exact 32-NN (bitonic warp merge, 0 self-loops, 0 S->M shortcuts) +
    4-branch `f_wire (10 -> 5(tanh) -> 2)` + exact Top-12 selection.
    Supports dynamic `n_mid` (any `n_src <= DEV_WIRE_MAX_N_SRC`) in one compiled binary.
    """
    bt = int(block_threads)
    mb = max(1, int(min_blks_per_sm))
    assert bt >= 32 and (bt % 32) == 0
    return f"""
#define DEV_BLOCK_THREADS {bt}
#define DEV_MIN_BLKS_SM   {mb}
#define DEV_NUM_WARPS     ({bt} / 32)
#define DEV_P_DIM         {P_DIM}
#define DEV_A_PORTS       {A_PORTS}
#define DEV_K_IN          {K_IN}
#define DEV_K_CAND        {K_CAND}
#define DEV_WIRE_HID_TOT  20
#define DEV_WIRE_IN       10

__device__ __forceinline__ bool v1_pair_lt(float d_a, int i_a, float d_b, int i_b) {{
    return (d_a < d_b) || (d_a == d_b && i_a < i_b);
}}

__device__ __forceinline__ void v1_warp_cmp_dist(float& d, int& idx, int stride, bool want_min) {{
    float od = __shfl_xor_sync(0xFFFFFFFFu, d, stride);
    int oi = __shfl_xor_sync(0xFFFFFFFFu, idx, stride);
    bool take_other = want_min ? v1_pair_lt(od, oi, d, idx) : v1_pair_lt(d, idx, od, oi);
    if (take_other) {{
        d = od;
        idx = oi;
    }}
}}

__device__ __forceinline__ void v1_warp_bitonic_sort_dist32(float& d, int& idx, int lane, bool desc_all) {{
    // Stage k=2
    {{
        bool asc = ((lane & 2) == 0) ^ desc_all;
        v1_warp_cmp_dist(d, idx, 1, ((lane & 1) == 0) == asc);
    }}
    // Stage k=4
    {{
        bool asc = ((lane & 4) == 0) ^ desc_all;
        v1_warp_cmp_dist(d, idx, 2, ((lane & 2) == 0) == asc);
        v1_warp_cmp_dist(d, idx, 1, ((lane & 1) == 0) == asc);
    }}
    // Stage k=8
    {{
        bool asc = ((lane & 8) == 0) ^ desc_all;
        v1_warp_cmp_dist(d, idx, 4, ((lane & 4) == 0) == asc);
        v1_warp_cmp_dist(d, idx, 2, ((lane & 2) == 0) == asc);
        v1_warp_cmp_dist(d, idx, 1, ((lane & 1) == 0) == asc);
    }}
    // Stage k=16
    {{
        bool asc = ((lane & 16) == 0) ^ desc_all;
        v1_warp_cmp_dist(d, idx, 8, ((lane & 8) == 0) == asc);
        v1_warp_cmp_dist(d, idx, 4, ((lane & 4) == 0) == asc);
        v1_warp_cmp_dist(d, idx, 2, ((lane & 2) == 0) == asc);
        v1_warp_cmp_dist(d, idx, 1, ((lane & 1) == 0) == asc);
    }}
    // Stage k=32
    {{
        bool asc = !desc_all;
        v1_warp_cmp_dist(d, idx, 16, ((lane & 16) == 0) == asc);
        v1_warp_cmp_dist(d, idx, 8,  ((lane & 8)  == 0) == asc);
        v1_warp_cmp_dist(d, idx, 4,  ((lane & 4)  == 0) == asc);
        v1_warp_cmp_dist(d, idx, 2,  ((lane & 2)  == 0) == asc);
        v1_warp_cmp_dist(d, idx, 1,  ((lane & 1)  == 0) == asc);
    }}
}}

__device__ __forceinline__ void v1_warp_bitonic_merge_dist32_asc(float& d, int& idx, int lane) {{
    v1_warp_cmp_dist(d, idx, 16, (lane & 16) == 0);
    v1_warp_cmp_dist(d, idx, 8,  (lane & 8)  == 0);
    v1_warp_cmp_dist(d, idx, 4,  (lane & 4)  == 0);
    v1_warp_cmp_dist(d, idx, 2,  (lane & 2)  == 0);
    v1_warp_cmp_dist(d, idx, 1,  (lane & 1)  == 0);
}}

__device__ __forceinline__ bool v1_score_better(float s_a, int l_a, float s_b, int l_b) {{
    return (s_a > s_b) || (s_a == s_b && l_a < l_b);
}}

__device__ __forceinline__ void v1_warp_cmp_score(float& sc, int& ln, int stride, bool want_better) {{
    float os = __shfl_xor_sync(0xFFFFFFFFu, sc, stride);
    int ol = __shfl_xor_sync(0xFFFFFFFFu, ln, stride);
    bool take_other = want_better ? v1_score_better(os, ol, sc, ln) : v1_score_better(sc, ln, os, ol);
    if (take_other) {{
        sc = os;
        ln = ol;
    }}
}}

__device__ __forceinline__ void v1_warp_bitonic_sort_score32(float& sc, int& ln, int lane) {{
    // Sort so lane 0 has BEST (largest score_a, tie broken by smallest original lane)
    {{
        bool asc = ((lane & 2) == 0);
        v1_warp_cmp_score(sc, ln, 1, ((lane & 1) == 0) == asc);
    }}
    {{
        bool asc = ((lane & 4) == 0);
        v1_warp_cmp_score(sc, ln, 2, ((lane & 2) == 0) == asc);
        v1_warp_cmp_score(sc, ln, 1, ((lane & 1) == 0) == asc);
    }}
    {{
        bool asc = ((lane & 8) == 0);
        v1_warp_cmp_score(sc, ln, 4, ((lane & 4) == 0) == asc);
        v1_warp_cmp_score(sc, ln, 2, ((lane & 2) == 0) == asc);
        v1_warp_cmp_score(sc, ln, 1, ((lane & 1) == 0) == asc);
    }}
    {{
        bool asc = ((lane & 16) == 0);
        v1_warp_cmp_score(sc, ln, 8, ((lane & 8) == 0) == asc);
        v1_warp_cmp_score(sc, ln, 4, ((lane & 4) == 0) == asc);
        v1_warp_cmp_score(sc, ln, 2, ((lane & 2) == 0) == asc);
        v1_warp_cmp_score(sc, ln, 1, ((lane & 1) == 0) == asc);
    }}
    {{
        v1_warp_cmp_score(sc, ln, 16, (lane & 16) == 0);
        v1_warp_cmp_score(sc, ln, 8,  (lane & 8)  == 0);
        v1_warp_cmp_score(sc, ln, 4,  (lane & 4)  == 0);
        v1_warp_cmp_score(sc, ln, 2,  (lane & 2)  == 0);
        v1_warp_cmp_score(sc, ln, 1,  (lane & 1)  == 0);
    }}
}}

extern "C" __global__ void __launch_bounds__(DEV_BLOCK_THREADS, DEV_MIN_BLKS_SM) v1_develop_wire_fused(
    int B,
    int n_mid,
    int dev_flags,
    const float* __restrict__ pos_src,
    const float* __restrict__ z_cell,
    const float* __restrict__ wire_w1,
    const float* __restrict__ wire_b1,
    const float* __restrict__ wire_w2,
    const float* __restrict__ wire_b2,
    const float* __restrict__ gamma_d_b,
    int* __restrict__ nb_src_out,
    float* __restrict__ mu_syn_out
) {{
    int b = (int)blockIdx.x;
    if (b >= B) return;
    int tid = (int)threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    int n_tis = n_mid + DEV_A_PORTS;
    int n_src = DEV_P_DIM + n_tis;

    extern __shared__ float smem[];
    float* s_px = smem;
    float* s_py = s_px + n_src;
    float* s_pz = s_py + n_src;
    float* s_zx = s_pz + n_src;
    float* s_zy = s_zx + n_src;
    float* s_zz = s_zy + n_src;
    float* s_w1 = s_zz + n_src;     // 200 floats
    float* s_b1 = s_w1 + 200;       // 20 floats
    float* s_w2 = s_b1 + 20;        // 40 floats ([20, 2])
    float* s_b2 = s_w2 + 40;        // 2 floats (sum_m b2[m, 0..1])

    const float* bp = pos_src + (size_t)b * (size_t)n_src * 3u;
    const float* bz = z_cell  + (size_t)b * (size_t)n_src * 3u;
    for (int i = tid; i < n_src; i += DEV_BLOCK_THREADS) {{
        s_px[i] = __ldg(&bp[i * 3 + 0]);
        s_py[i] = __ldg(&bp[i * 3 + 1]);
        s_pz[i] = __ldg(&bp[i * 3 + 2]);
        s_zx[i] = __ldg(&bz[i * 3 + 0]);
        s_zy[i] = __ldg(&bz[i * 3 + 1]);
        s_zz[i] = __ldg(&bz[i * 3 + 2]);
    }}

    bool euclid_topo = (dev_flags & 1) != 0;
    bool zero_birth_mu = (dev_flags & 2) != 0;
    if (!(euclid_topo && zero_birth_mu)) {{
        const float* bw1 = wire_w1 + (size_t)b * 200u;
        const float* bb1 = wire_b1 + (size_t)b * 20u;
        const float* bw2 = wire_w2 + (size_t)b * 40u;
        const float* bb2 = wire_b2 + (size_t)b * 8u;
        if (tid < 200) {{
            s_w1[tid] = __ldg(&bw1[tid]);
        }}
        if (tid < 20) {{
            s_b1[tid] = __ldg(&bb1[tid]);
            int m = tid / 5;
            int hi = tid - m * 5;
            s_w2[tid * 2 + 0] = __ldg(&bw2[m * 10 + hi]);
            s_w2[tid * 2 + 1] = __ldg(&bw2[m * 10 + 5 + hi]);
        }}
        if (tid == 0) {{
            s_b2[0] = (__ldg(&bb2[0]) + __ldg(&bb2[2])) + (__ldg(&bb2[4]) + __ldg(&bb2[6]));
            s_b2[1] = (__ldg(&bb2[1]) + __ldg(&bb2[3])) + (__ldg(&bb2[5]) + __ldg(&bb2[7]));
        }}
    }}
    __syncthreads();

    float gamma_d = __ldg(&gamma_d_b[b]);
    int ty = (int)blockIdx.y;
    int ny = (int)gridDim.y;
    int j_start = (ty * n_tis) / ny;
    int j_end = ((ty + 1) * n_tis) / ny;

    const float pos_inf = __int_as_float(0x7f800000);
    const int sentinel_i = 0x7fffffff;

    for (int j = j_start + warp_id; j < j_end; j += DEV_NUM_WARPS) {{
        int self_src = DEV_P_DIM + j;
        bool is_mot = (j >= n_mid);
        float px_j = s_px[self_src];
        float py_j = s_py[self_src];
        float pz_j = s_pz[self_src];

        float best_d2 = pos_inf;
        int best_i = sentinel_i;

        for (int base = 0; base < n_src; base += 32) {{
            int src = base + lane;
            float cand_d2 = pos_inf;
            int cand_i = sentinel_i;
            if (src < n_src && src != self_src && !(is_mot && src < DEV_P_DIM)) {{
                float dx = px_j - s_px[src];
                float dy = py_j - s_py[src];
                float dz = pz_j - s_pz[src];
                cand_d2 = dx * dx + dy * dy + dz * dz;
                cand_i = src;
            }}
            if (base == 0) {{
                v1_warp_bitonic_sort_dist32(cand_d2, cand_i, lane, false);
                best_d2 = cand_d2;
                best_i = cand_i;
            }} else {{
                float cut_d2 = __shfl_sync(0xFFFFFFFFu, best_d2, 31);
                int cut_i = __shfl_sync(0xFFFFFFFFu, best_i, 31);
                bool beats = v1_pair_lt(cand_d2, cand_i, cut_d2, cut_i);
                unsigned int bmask = __ballot_sync(0xFFFFFFFFu, beats);
                if (bmask != 0u) {{
                    int k_new = __popc(bmask);
                    if (k_new <= 6) {{
                        while (bmask != 0u) {{
                            int sl = __ffs((int)bmask) - 1;
                            bmask &= (bmask - 1u);
                            float wd = __shfl_sync(0xFFFFFFFFu, cand_d2, sl);
                            int wi = __shfl_sync(0xFFFFFFFFu, cand_i, sl);
                            unsigned int gt_m = __ballot_sync(0xFFFFFFFFu, v1_pair_lt(wd, wi, best_d2, best_i));
                            if (gt_m != 0u) {{
                                int pos = __ffs((int)gt_m) - 1;
                                float pd = __shfl_up_sync(0xFFFFFFFFu, best_d2, 1);
                                int pi = __shfl_up_sync(0xFFFFFFFFu, best_i, 1);
                                if (lane == pos) {{
                                    best_d2 = wd;
                                    best_i = wi;
                                }} else if (lane > pos) {{
                                    best_d2 = pd;
                                    best_i = pi;
                                }}
                            }}
                        }}
                    }} else {{
                        v1_warp_bitonic_sort_dist32(cand_d2, cand_i, lane, true);
                        if (v1_pair_lt(cand_d2, cand_i, best_d2, best_i)) {{
                            best_d2 = cand_d2;
                            best_i = cand_i;
                        }}
                        v1_warp_bitonic_merge_dist32_asc(best_d2, best_i, lane);
                    }}
                }}
            }}
        }}

        size_t out_base = ((size_t)b * (size_t)n_tis + (size_t)j) * (size_t)DEV_K_IN;
        if (euclid_topo && zero_birth_mu) {{
            if (lane < DEV_K_IN) {{
                nb_src_out[out_base + (size_t)lane] = best_i;
                mu_syn_out[out_base + (size_t)lane] = 0.0f;
            }}
            continue;
        }}

        float dist = sqrtf(best_d2);
        float sum_d = dist;
        sum_d += __shfl_xor_sync(0xFFFFFFFFu, sum_d, 16);
        sum_d += __shfl_xor_sync(0xFFFFFFFFu, sum_d, 8);
        sum_d += __shfl_xor_sync(0xFFFFFFFFu, sum_d, 4);
        sum_d += __shfl_xor_sync(0xFFFFFFFFu, sum_d, 2);
        sum_d += __shfl_xor_sync(0xFFFFFFFFu, sum_d, 1);
        float d_bar = fmaxf(sum_d * (1.0f / 32.0f), 1e-8f);
        float d_tilde = dist / d_bar;

        float dx = px_j - s_px[best_i];
        float dy = py_j - s_py[best_i];
        float dz = pz_j - s_pz[best_i];
        float inv_d = (best_d2 > 1e-12f) ? rsqrtf(best_d2) : 0.0f;

        float e0 = s_zx[best_i];
        float e1 = s_zy[best_i];
        float e2 = s_zz[best_i];
        float e3 = s_zx[self_src];
        float e4 = s_zy[self_src];
        float e5 = s_zz[self_src];
        float e6 = dx * inv_d;
        float e7 = dy * inv_d;
        float e8 = dz * inv_d;
        float e9 = d_tilde;

        float delta_a = s_b2[0];
        float delta_mu = s_b2[1];
        #pragma unroll 4
        for (int h = 0; h < DEV_WIRE_HID_TOT; ++h) {{
            const float* wrow = s_w1 + h * DEV_WIRE_IN;
            float acc = s_b1[h];
            acc += e0 * wrow[0];
            acc += e1 * wrow[1];
            acc += e2 * wrow[2];
            acc += e3 * wrow[3];
            acc += e4 * wrow[4];
            acc += e5 * wrow[5];
            acc += e6 * wrow[6];
            acc += e7 * wrow[7];
            acc += e8 * wrow[8];
            acc += e9 * wrow[9];
            float q = tanhf(acc);
            delta_a  += q * s_w2[h * 2 + 0];
            delta_mu += q * s_w2[h * 2 + 1];
        }}

        if (euclid_topo) {{
            if (lane < DEV_K_IN) {{
                nb_src_out[out_base + (size_t)lane] = best_i;
                mu_syn_out[out_base + (size_t)lane] = delta_mu;
            }}
        }} else {{
            float sc = -gamma_d * d_tilde + delta_a - (float)lane * (1e-5f / 32.0f);
            int ln = lane;
            v1_warp_bitonic_sort_score32(sc, ln, lane);
            int win_src = __shfl_sync(0xFFFFFFFFu, best_i, ln);
            float win_mu = __shfl_sync(0xFFFFFFFFu, delta_mu, ln);
            if (lane < DEV_K_IN) {{
                nb_src_out[out_base + (size_t)lane] = win_src;
                mu_syn_out[out_base + (size_t)lane] = zero_birth_mu ? 0.0f : win_mu;
            }}
        }}
    }}
}}
"""


def _get_or_compile_v1_dev_wire_kernel(
    device: torch.device,
    *,
    block_threads: int = 256,
    min_blks_per_sm: int = 2,
) -> tuple[ctypes.c_void_p, ctypes.c_void_p, dict[str, Any]]:
    dev_idx = 0 if device.index is None else int(device.index)
    props = torch.cuda.get_device_properties(dev_idx)
    maj, min_ = int(props.major), int(props.minor)
    cache_key = (maj, min_)
    if cache_key in _DEV_WIRE_KERNEL_CACHE:
        return _DEV_WIRE_KERNEL_CACHE[cache_key]

    nvrtc, nvcuda, nvrtc_name = _init_nvrtc()
    bt = int(block_threads)
    mb = int(min_blks_per_sm)
    src = build_v1_dev_wire_cuda_source(block_threads=bt, min_blks_per_sm=mb)
    cuda_ver = str(torch.version.cuda or "unknown")
    common_flags = ("--fmad=false",)
    digest = hashlib.sha256(
        f"{_DEV_WIRE_VERSION_TAG}|{nvrtc_name}|{cuda_ver}|sm_{maj}{min_}|flags={','.join(common_flags)}|"
        f"bt={bt}|mb={mb}|{src}".encode("utf-8")
    ).hexdigest()[:32]

    disable_cache = os.environ.get("NVRTC_DISABLE_CACHE", "").strip() == "1"
    cache_dir = _get_cache_dir()
    raw_bytes: bytes | None = None
    used_ext = ".cubin"
    if not disable_cache:
        for ext in (".cubin", ".ptx"):
            cpath = cache_dir / f"v1devw_{digest}{ext}"
            if cpath.is_file():
                raw_bytes = cpath.read_bytes()
                used_ext = ext
                break

    if not raw_bytes:
        prog = ctypes.c_void_p()
        rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode("utf-8"), b"celltype_v1_dev_wire.cu", 0, None, None)
        if rc != 0:
            raise RuntimeError(f"nvrtcCreateProgram(dev_wire) failed with rc={rc}")
        opts_list = [f"--gpu-architecture=sm_{maj}{min_}".encode("utf-8"), *(f.encode("utf-8") for f in common_flags)]
        opts = (ctypes.c_char_p * len(opts_list))(*opts_list)
        if nvrtc.nvrtcCompileProgram(prog, len(opts_list), opts) == 0:
            sz = ctypes.c_size_t()
            if nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(sz)) == 0 and sz.value > 0:
                buf = ctypes.create_string_buffer(sz.value)
                if nvrtc.nvrtcGetCUBIN(prog, ctypes.cast(buf, ctypes.c_void_p)) != 0:
                    nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
                    raise RuntimeError("nvrtcGetCUBIN(dev_wire) failed")
                raw_bytes = buf.raw
                used_ext = ".cubin"

        if not raw_bytes:
            nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
            prog = ctypes.c_void_p()
            rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode("utf-8"), b"celltype_v1_dev_wire.cu", 0, None, None)
            if rc != 0:
                raise RuntimeError(f"nvrtcCreateProgram(dev_wire PTX) failed with rc={rc}")
            opts_p_list = [
                f"--gpu-architecture=compute_{maj}{min_}".encode("utf-8"),
                *(f.encode("utf-8") for f in common_flags),
            ]
            opts_p = (ctypes.c_char_p * len(opts_p_list))(*opts_p_list)
            if nvrtc.nvrtcCompileProgram(prog, len(opts_p_list), opts_p) != 0:
                lsz = ctypes.c_size_t()
                nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(lsz))
                lbuf = ctypes.create_string_buffer(max(1, lsz.value))
                nvrtc.nvrtcGetProgramLog(prog, ctypes.cast(lbuf, ctypes.c_void_p))
                nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
                raise RuntimeError(
                    f"NVRTC compile failed for v1_develop_wire_fused (sm_{maj}{min_}):\n"
                    f"{lbuf.value.decode('utf-8', errors='replace')}"
                )
            sz = ctypes.c_size_t()
            if nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(sz)) != 0 or sz.value == 0:
                nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
                raise RuntimeError("nvrtcGetPTXSize(dev_wire) failed")
            buf = ctypes.create_string_buffer(sz.value)
            if nvrtc.nvrtcGetPTX(prog, ctypes.cast(buf, ctypes.c_void_p)) != 0:
                nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
                raise RuntimeError("nvrtcGetPTX(dev_wire) failed")
            raw_bytes = buf.raw
            used_ext = ".ptx"

        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
        if not disable_cache:
            cache_dir.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(prefix=f".tmp_v1devw_{digest}_", dir=str(cache_dir))
            try:
                with os.fdopen(fd, "wb") as f:
                    f.write(raw_bytes)
                os.replace(tmp_name, cache_dir / f"v1devw_{digest}{used_ext}")
            except Exception:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise

    img = ctypes.create_string_buffer(raw_bytes, len(raw_bytes))
    mod = ctypes.c_void_p()
    fn = ctypes.c_void_p()
    rc = nvcuda.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(img, ctypes.c_void_p))
    if rc != 0:
        raise RuntimeError(f"cuModuleLoadData(dev_wire) failed with rc={rc}")
    rc = nvcuda.cuModuleGetFunction(ctypes.byref(fn), mod, b"v1_develop_wire_fused")
    if rc != 0:
        raise RuntimeError(f"cuModuleGetFunction(v1_develop_wire_fused) failed with rc={rc}")

    shm, loc, regs, max_thr = ctypes.c_int(), ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    assert nvcuda.cuFuncGetAttribute(ctypes.byref(max_thr), CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, fn) == 0
    assert nvcuda.cuFuncGetAttribute(ctypes.byref(shm), CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, fn) == 0
    assert nvcuda.cuFuncGetAttribute(ctypes.byref(loc), CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, fn) == 0
    assert nvcuda.cuFuncGetAttribute(ctypes.byref(regs), CU_FUNC_ATTRIBUTE_NUM_REGS, fn) == 0

    # Measure occupancy at standard n_mid=768 dynamic SMEM size ((6*788 + 262)*4 = 19,960 B)
    ref_dyn_smem = (6 * (P_DIM + 768 + A_PORTS) + 262) * 4
    blks_sm = ctypes.c_int(0)
    if int(max_thr.value) >= bt:
        nvcuda.cuOccupancyMaxActiveBlocksPerMultiprocessor(
            ctypes.byref(blks_sm), fn, bt, ctypes.c_size_t(ref_dyn_smem)
        )

    attrs: dict[str, Any] = {
        "kernel": "v1_develop_wire_fused",
        "arch": f"sm_{maj}{min_}",
        "image_kind": used_ext.lstrip("."),
        "block_threads": bt,
        "min_blks_per_sm": mb,
        "static_shm_bytes": int(shm.value),
        "ref_n768_dyn_smem_bytes": int(ref_dyn_smem),
        "local_spill_bytes": int(loc.value),
        "num_regs": int(regs.value),
        "max_threads_per_block": int(max_thr.value),
        "active_blks_per_sm_n768": int(blks_sm.value),
        "sm_count": int(props.multi_processor_count),
        "fmad_disabled": True,
    }
    if attrs["local_spill_bytes"] != 0:
        raise RuntimeError(f"v1_develop_wire_fused local register spill forbidden: {attrs}")
    if not (0 < attrs["num_regs"] <= 255):
        raise RuntimeError(f"v1_develop_wire_fused invalid num_regs: {attrs}")
    if attrs["active_blks_per_sm_n768"] < 1:
        raise RuntimeError(f"v1_develop_wire_fused zero occupancy at n_mid=768: {attrs}")

    _DEV_WIRE_KERNEL_CACHE[cache_key] = (mod, fn, attrs)
    return mod, fn, attrs


def probe_v1_dev_wire_kernel_attrs(*, device: torch.device | str = "cuda") -> dict[str, Any]:
    """Compile (or fetch cached) fused development kernel and return exact hardware attributes."""
    enforce_pure_fp32()
    dev = torch.device(device)
    _, _, attrs = _get_or_compile_v1_dev_wire_kernel(dev)
    return dict(attrs)


def run_v1_develop_wire_cuda(
    *,
    pos_src: torch.Tensor,   # (B, N_src, 3) float32 CUDA
    z_cell: torch.Tensor,    # (B, N_src, 3) float32 CUDA
    wire_w1: torch.Tensor,   # (B, 4, 5, 10) float32 CUDA
    wire_b1: torch.Tensor,   # (B, 4, 5) float32 CUDA
    wire_w2: torch.Tensor,   # (B, 4, 2, 5) float32 CUDA
    wire_b2: torch.Tensor,   # (B, 4, 2) float32 CUDA
    gamma_d: torch.Tensor,   # (B,) float32 CUDA
    n_mid: int,
    euclid_topo: bool = False,
    zero_birth_mu: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-spill NVRTC fused 32-NN + 4-branch `f_wire` + Top-12 wiring kernel.

    Returns `(nb_src [B, N_tis, 12] int32, mu_syn [B, N_tis, 12] float32)` with zero
    intermediate `(B, N_tis, N_src)` distance matrix allocation.
    """
    enforce_pure_fp32()
    if not pos_src.is_cuda:
        raise ValueError("run_v1_develop_wire_cuda requires CUDA tensors.")
    dev = pos_src.device
    B = int(pos_src.shape[0])
    nm = int(n_mid)
    n_tis = nm + A_PORTS
    n_src = P_DIM + n_tis
    if int(pos_src.shape[1]) != n_src or int(pos_src.shape[2]) != 3:
        raise ValueError(f"Expected pos_src {(B, n_src, 3)}, got {tuple(pos_src.shape)}")
    if n_src > DEV_WIRE_MAX_N_SRC:
        raise ValueError(f"n_src={n_src} exceeds DEV_WIRE_MAX_N_SRC={DEV_WIRE_MAX_N_SRC}")

    nb_src_out = torch.empty((B, n_tis, K_IN), dtype=torch.int32, device=dev)
    mu_syn_out = torch.empty((B, n_tis, K_IN), dtype=torch.float32, device=dev)
    if B == 0:
        return nb_src_out, mu_syn_out

    pos_c = pos_src.to(device=dev, dtype=torch.float32).contiguous()
    z_c = z_cell.to(device=dev, dtype=torch.float32).contiguous()
    w1_c = wire_w1.to(device=dev, dtype=torch.float32).contiguous()
    b1_c = wire_b1.to(device=dev, dtype=torch.float32).contiguous()
    w2_c = wire_w2.to(device=dev, dtype=torch.float32).contiguous()
    b2_c = wire_b2.to(device=dev, dtype=torch.float32).contiguous()
    gd_c = _as_batch_vec_f32(gamma_d, B, dev, "gamma_d")

    _, fn, attrs = _get_or_compile_v1_dev_wire_kernel(dev)
    bt = int(attrs["block_threads"])
    sm_count = max(1, int(attrs["sm_count"]))
    dyn_smem = (6 * n_src + 262) * 4

    # Split receiver nodes across Y-tiles when B is smaller than 2*SMs so small batches saturate the GPU too
    if B >= 2 * sm_count:
        tiles_y = 1
    else:
        tiles_y = min(4, max(1, (2 * sm_count + B - 1) // B))
        tiles_y = min(tiles_y, max(1, n_tis // 32))

    dev_flags = (1 if euclid_topo else 0) | (2 if zero_birth_mu else 0)

    _, nvcuda, _ = _init_nvrtc()
    stream_h = ctypes.c_void_p(int(torch.cuda.current_stream(dev).cuda_stream))

    c_B = ctypes.c_int(B)
    c_nm = ctypes.c_int(nm)
    c_df = ctypes.c_int(dev_flags)
    p_pos = ctypes.c_void_p(int(pos_c.data_ptr()))
    p_z = ctypes.c_void_p(int(z_c.data_ptr()))
    p_w1 = ctypes.c_void_p(int(w1_c.data_ptr()))
    p_b1 = ctypes.c_void_p(int(b1_c.data_ptr()))
    p_w2 = ctypes.c_void_p(int(w2_c.data_ptr()))
    p_b2 = ctypes.c_void_p(int(b2_c.data_ptr()))
    p_gd = ctypes.c_void_p(int(gd_c.data_ptr()))
    p_nb = ctypes.c_void_p(int(nb_src_out.data_ptr()))
    p_mu = ctypes.c_void_p(int(mu_syn_out.data_ptr()))

    args = (c_B, c_nm, c_df, p_pos, p_z, p_w1, p_b1, p_w2, p_b2, p_gd, p_nb, p_mu)
    params = (ctypes.c_void_p * len(args))(*(ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args))
    rc = nvcuda.cuLaunchKernel(
        fn,
        B, tiles_y, 1,
        bt, 1, 1,
        dyn_smem,
        stream_h,
        params,
        None,
    )
    if rc != 0:
        raise RuntimeError(
            f"cuLaunchKernel(v1_develop_wire_fused) failed with rc={rc} "
            f"(B={B}, tiles_y={tiles_y}, n_mid={nm}, dyn_smem={dyn_smem})"
        )
    return nb_src_out, mu_syn_out


# ---------------------------------------------------------------------------
# Comprehensive Verification & Benchmark Suite (`verify_v1_cuda_parity`)
# ---------------------------------------------------------------------------

def _make_synthetic_v1_problem(
    *,
    B: int,
    n_mid: int,
    K: int,
    seed: int,
    device: torch.device,
    act_mode: int = ACT_POSTANH,
) -> dict[str, Any]:
    """Generate a deterministic strict-Dale full-5-type synthetic V1 batch for parity tests."""
    n_tis = int(n_mid) + A_PORTS
    n_src = P_DIM + n_tis
    g = torch.Generator(device="cpu").manual_seed(int(seed))

    # Sensory & Motor carry EDGE_KIND_SENS_MOT (5); Middle neurons carry balanced types 0..4
    edge_kind_src = torch.full((B, n_src), EDGE_KIND_SENS_MOT, dtype=torch.int32)
    edge_kind_src[:, P_DIM : P_DIM + n_mid] = torch.randint(0, N_CELL_TYPES, (B, n_mid), generator=g, dtype=torch.int32)

    # Random valid incoming edges (no self-loop, no S->M shortcut).
    # Guarantee a local sensory-receiving band and motor-feeding band so even sparse LIF
    # propagates spikes across all brain scales (192..1152) and thoroughly exercises plasticity.
    src_idx = torch.randint(0, n_src, (B, n_tis, K_IN), generator=g, dtype=torch.int32)
    n_band = min(64, max(16, n_mid // 4))
    # First `n_band` middle nodes each receive 3 sensory inputs (strictly 0..P_DIM-1)
    src_idx[:, :n_band, :3] = torch.randint(0, P_DIM, (B, n_band, 3), generator=g, dtype=torch.int32)
    # Next `n_band` middle nodes each receive 4 inputs from the sensory-receiving band
    n_band2 = min(n_band, max(0, n_mid - n_band))
    if n_band2 > 0:
        src_idx[:, n_band : n_band + n_band2, :4] = torch.randint(
            P_DIM, P_DIM + n_band, (B, n_band2, 4), generator=g, dtype=torch.int32
        )
    # Motor nodes connect strictly to middle/motor (>= P_DIM, zero S->M shortcut), with 6 edges from active bands
    src_idx[:, n_mid:, :] = torch.randint(P_DIM, n_src, (B, A_PORTS, K_IN), generator=g, dtype=torch.int32)
    active_hi = P_DIM + min(n_mid, n_band + n_band2)
    src_idx[:, n_mid:, :6] = torch.randint(P_DIM, active_hi, (B, A_PORTS, 6), generator=g, dtype=torch.int32)
    # Remove any accidental self-loops
    self_ids = (torch.arange(n_tis, dtype=torch.int32) + P_DIM)[None, :, None]
    src_idx = torch.where(src_idx == self_ids, (src_idx + 1) % n_src, src_idx)
    src_idx[:, n_mid:, :] = torch.where(
        src_idx[:, n_mid:, :] < P_DIM,
        torch.full_like(src_idx[:, n_mid:, :], P_DIM),
        src_idx[:, n_mid:, :],
    )

    b_g = torch.arange(B, dtype=torch.long)[:, None, None].expand(B, n_tis, K_IN)
    edge_kind = edge_kind_src[b_g, src_idx.to(torch.long)]
    nb_pk = ((edge_kind << 12) | src_idx).to(device=device, dtype=torch.int32)

    # Strict Dale initialization: Exc & Inhib edges strictly >= 0; others signed
    W0 = torch.randn((B, n_tis, K_IN), generator=g, dtype=torch.float32) * (1.3 / math.sqrt(float(K_IN)))
    is_dale = (edge_kind == TYPE_EXC) | (edge_kind == TYPE_INHIB)
    W0 = torch.where(is_dale, W0.abs(), W0).to(device=device)

    # Edge-of-chaos gain for BiTanh/PosTanh (avoids chaotic Lyapunov blowup of 1-ULP FP32 sum order),
    # higher gain for LIF so threshold=1.0 produces lively multi-hop spikes across all brain scales.
    if int(act_mode) == ACT_LIF:
        a_act = (2.2 + 1.4 * torch.rand((B, n_tis), generator=g, dtype=torch.float32)).to(device=device)
    else:
        a_act = (0.95 + 0.55 * torch.rand((B, n_tis), generator=g, dtype=torch.float32)).to(device=device)
    lam_u_logit = (torch.randn((B, n_tis), generator=g, dtype=torch.float32) * 0.8).to(device=device)
    eta_w = (0.04 + 0.08 * torch.rand((B, n_tis), generator=g, dtype=torch.float32)).to(device=device)
    lam_e_tick = (0.1 + 0.4 * torch.rand((B, n_tis), generator=g, dtype=torch.float32)).to(device=device)
    lam_w = (0.01 + 0.05 * torch.rand((B, n_tis), generator=g, dtype=torch.float32)).to(device=device)

    d_ticks = torch.randint(3, 10, (B,), generator=g, dtype=torch.int32).to(device=device)
    lam_r = (0.05 + 0.15 * torch.rand((B,), generator=g, dtype=torch.float32)).to(device=device)
    kappa_delta = (0.8 + 1.2 * torch.rand((B,), generator=g, dtype=torch.float32)).to(device=device)
    beta_glob = (0.5 + 0.6 * torch.rand((B,), generator=g, dtype=torch.float32)).to(device=device)
    lam_pre = (0.15 + 0.40 * torch.rand((B,), generator=g, dtype=torch.float32)).to(device=device)

    b_unit = max(1, B // 2) if (B % 2 == 0 and B >= 2) else B
    obs_unit = (torch.randn((K, b_unit, P_DIM), generator=g, dtype=torch.float32) * 1.1).to(device=device)
    target_unit = torch.randint(0, A_PORTS, (K, b_unit), generator=g, dtype=torch.int32).to(device=device)
    phase_cycle = torch.tensor([PHASE_CTX, PHASE_CUE1, PHASE_DIST, PHASE_CUE2, PHASE_READY], dtype=torch.int8)
    phase_unit = phase_cycle[torch.arange(K) % 5][:, None].expand(K, b_unit).contiguous().to(device=device)
    ready_unit = phase_unit == PHASE_READY
    score_mask = torch.arange(K, device=device) >= (K // 2)
    shuf_r = (torch.randint(0, 2, (K, B), generator=g, dtype=torch.int32).to(torch.float32) * 2.0 - 1.0).to(device=device)

    return {
        "nb_pk": nb_pk,
        "W0": W0,
        "a_act": a_act,
        "lam_u_logit": lam_u_logit,
        "eta_w": eta_w,
        "lam_e_tick": lam_e_tick,
        "lam_w": lam_w,
        "d_ticks": d_ticks,
        "lam_r": lam_r,
        "kappa_delta": kappa_delta,
        "beta_glob": beta_glob,
        "lam_pre": lam_pre,
        "obs_unit": obs_unit,
        "target_unit": target_unit,
        "ready_unit": ready_unit,
        "phase_unit": phase_unit,
        "score_mask": score_mask,
        "shuffled_rewards": shuf_r,
    }


def verify_v1_cuda_parity(
    *,
    gpu_profile: str = "auto",
    verbose: bool = True,
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Verify 0 B spill, register/SMEM bounds, bit-aligned PyTorch<->CUDA parity across all
    3 `act_mode` x 2 `trace_mode` x `n_mid in {192, 384, 768, 1152}` x `chunk_trials` x
    `state_bufs` split-horizon x all 10-bit ablations x `tax_neg005` x `dual_perm`.

    Lazily imports `celltype_v1_model` inside this function to avoid circular imports at module load.
    """
    enforce_pure_fp32()
    dev = torch.device(device)
    if not torch.cuda.is_available():
        raise RuntimeError("verify_v1_cuda_parity requires a CUDA GPU.")

    from experiments.celltype_graph import celltype_v1_model as v1m

    n_mids: tuple[int, ...] = (192, 384, 768, 1152)
    atol: float = 2e-5
    report: dict[str, Any] = {"kernel_attrs": {}, "cases": [], "max_diff": 0.0, "max_hit_diff": 0}

    # 1) Compile & inspect hardware attributes across all (n_mid, act_mode, trace_mode, plastic)
    for nm in n_mids:
        for am_name, am_id in ACT_MAP.items():
            for tm_name, tm_id in TRACE_MAP.items():
                for pl in (True, False):
                    attrs = probe_v1_kernel_attrs(
                        n_mid=nm,
                        act_mode=am_id,
                        trace_mode=tm_id,
                        plastic=pl,
                        gpu_profile=gpu_profile,
                        device=dev,
                    )
                    assert attrs["local_spill_bytes"] == 0, f"Spill detected: {attrs}"
                    assert 0 < attrs["num_regs"] <= 255, f"Invalid regs: {attrs}"
                    assert attrs["active_blks_per_sm"] >= 1, f"Zero occupancy: {attrs}"
                    if nm <= 384:
                        assert attrs["active_blks_per_sm"] >= 2, f"Expected >=2 blk/SM for n_mid={nm}: {attrs}"
                    if nm <= 768:
                        max_shm = 16384 if am_id == ACT_LIF else 8192
                        assert attrs["shared_bytes"] <= max_shm, f"SMEM > {max_shm}B for n_mid={nm}: {attrs}"
                    report["kernel_attrs"][f"n{nm}_{am_name}_{tm_name}_pl{int(pl)}"] = attrs

    # 1b) Probe fused development kernel (`v1_develop_wire_fused`) & specialized `NO_ABL`/`TWO_TYPE` rollout kernels
    dev_wire_attrs = probe_v1_dev_wire_kernel_attrs(device=dev)
    assert dev_wire_attrs["local_spill_bytes"] == 0, f"dev_wire spill detected: {dev_wire_attrs}"
    assert 0 < dev_wire_attrs["num_regs"] <= 255, f"dev_wire invalid regs: {dev_wire_attrs}"
    assert dev_wire_attrs["active_blks_per_sm_n768"] >= 1, f"dev_wire zero occupancy: {dev_wire_attrs}"
    report["dev_wire_attrs"] = dev_wire_attrs

    for nm in (384, 768, 1152):
        for am_name, am_id in ACT_MAP.items():
            for tt in (False, True):
                a_sp = probe_v1_kernel_attrs(
                    n_mid=nm, act_mode=am_id, trace_mode=TRACE_STATE, plastic=True,
                    no_abl=True, two_type=tt, gpu_profile=gpu_profile, device=dev,
                )
                assert a_sp["local_spill_bytes"] == 0, f"Specialized spill detected: {a_sp}"
                assert 0 < a_sp["num_regs"] <= 255, f"Specialized invalid regs: {a_sp}"
                assert a_sp["active_blks_per_sm"] >= 1, f"Specialized zero occ: {a_sp}"
                report["kernel_attrs"][f"n{nm}_{am_name}_state_pl1_na1_tt{int(tt)}"] = a_sp

    # 1c) Exact bit-for-bit 32-NN + f_wire parity of `run_v1_develop_wire_cuda` vs pure non-FMA CPU stable reference
    g_dw = torch.Generator(device="cpu").manual_seed(20261213)
    for nm_dw in (192, 384, 768, 1152):
        b_dw = 2
        n_tis_dw = nm_dw + A_PORTS
        n_src_dw = P_DIM + n_tis_dw
        pos_cpu = torch.rand((b_dw, n_src_dw, 3), generator=g_dw, dtype=torch.float32)
        z_cpu = torch.tanh(torch.randn((b_dw, n_src_dw, 3), generator=g_dw, dtype=torch.float32))
        w1_cpu = torch.randn((b_dw, 4, 5, 10), generator=g_dw, dtype=torch.float32) * 0.5
        b1_cpu = torch.randn((b_dw, 4, 5), generator=g_dw, dtype=torch.float32) * 0.2
        w2_cpu = torch.randn((b_dw, 4, 2, 5), generator=g_dw, dtype=torch.float32) * 0.3
        b2_cpu = torch.randn((b_dw, 4, 2), generator=g_dw, dtype=torch.float32) * 0.1
        gd_cpu = torch.full((b_dw,), 1.25, dtype=torch.float32)

        ti_ar = torch.arange(n_tis_dw, dtype=torch.long)
        d_raw = pos_cpu[:, P_DIM:, None, :] - pos_cpu[:, None, :, :]
        d2_cpu = (d_raw[..., 0] * d_raw[..., 0] + d_raw[..., 1] * d_raw[..., 1]) + d_raw[..., 2] * d_raw[..., 2]
        d2_cpu[:, ti_ar, P_DIM + ti_ar] = float("inf")
        d2_cpu[:, nm_dw:, :P_DIM] = float("inf")
        cand_src_ref = torch.argsort(d2_cpu, dim=-1, stable=True)[:, :, :K_CAND]
        nb_cu_eu, mu_cu_eu = run_v1_develop_wire_cuda(
            pos_src=pos_cpu.to(dev), z_cell=z_cpu.to(dev),
            wire_w1=w1_cpu.to(dev), wire_b1=b1_cpu.to(dev),
            wire_w2=w2_cpu.to(dev), wire_b2=b2_cpu.to(dev),
            gamma_d=gd_cpu.to(dev), n_mid=nm_dw, euclid_topo=True, zero_birth_mu=True,
        )
        assert torch.equal(nb_cu_eu.cpu(), cand_src_ref[:, :, :K_IN].to(torch.int32)), (
            f"dev_wire euclid_topo 32-NN mismatch at n_mid={nm_dw}"
        )
        assert float(mu_cu_eu.abs().max().item()) == 0.0

        c_ar = torch.arange(b_dw, dtype=torch.long)[:, None, None]
        cand_d2 = torch.gather(d2_cpu, 2, cand_src_ref)
        cand_dist = torch.sqrt(cand_d2)
        d_vec = pos_cpu[:, P_DIM:, None, :] - pos_cpu[c_ar, cand_src_ref]
        inv_d = torch.where(cand_d2 > 1e-12, torch.rsqrt(cand_d2.clamp_min(1e-12)), 0.0)
        u_cand = d_vec * inv_d[..., None]
        d_bar = cand_dist.mean(dim=-1, keepdim=True).clamp_min(1e-8)
        d_tilde = cand_dist / d_bar
        e_cand = torch.cat(
            [z_cpu[c_ar, cand_src_ref], z_cpu[:, P_DIM:, None, :].expand(b_dw, n_tis_dw, K_CAND, 3), u_cand, d_tilde[..., None]],
            dim=-1,
        ).reshape(b_dw, n_tis_dw * K_CAND, 10)
        out_wire = v1m._eval_parallel_wire_fused(e_cand, w1_cpu, b1_cpu, w2_cpu, b2_cpu).reshape(b_dw, n_tis_dw, K_CAND, 2)
        rb = torch.arange(K_CAND, dtype=torch.float32) * (1e-5 / float(K_CAND))
        sc_ref = -gd_cpu[:, None, None] * d_tilde + out_wire[..., 0] - rb[None, None, :]
        _, sel_ref = torch.topk(sc_ref, K_IN, dim=-1, largest=True, sorted=True)
        nb_ref = torch.gather(cand_src_ref, 2, sel_ref).to(torch.int32)
        mu_ref = torch.gather(out_wire[..., 1], 2, sel_ref)
        nb_cu, mu_cu = run_v1_develop_wire_cuda(
            pos_src=pos_cpu.to(dev), z_cell=z_cpu.to(dev),
            wire_w1=w1_cpu.to(dev), wire_b1=b1_cpu.to(dev),
            wire_w2=w2_cpu.to(dev), wire_b2=b2_cpu.to(dev),
            gamma_d=gd_cpu.to(dev), n_mid=nm_dw, euclid_topo=False, zero_birth_mu=False,
        )
        assert torch.equal(nb_cu.cpu(), nb_ref), f"dev_wire f_wire nb_src mismatch at n_mid={nm_dw}"
        mu_d = float((mu_cu.cpu() - mu_ref).abs().max().item())
        assert mu_d < atol, f"dev_wire mu_syn diff={mu_d:.3e} at n_mid={nm_dw}"
        report["max_diff"] = max(report["max_diff"], mu_d)

    # 1d) Exact 0.0 bit-for-bit parity of `two_type=True` vs `two_type=False` on 2-type graphs
    for am_name, am_id in ACT_MAP.items():
        prob_2t = _make_synthetic_v1_problem(B=2, n_mid=384, K=20, seed=1700 + am_id, device=dev, act_mode=am_id)
        prob_2t.pop("shuffled_rewards")
        pk_2t = prob_2t["nb_pk"]
        src_2t = pk_2t & 0xFFF
        knd_2t = (pk_2t >> 12) & 0x7
        knd_2t = torch.where((src_2t >= P_DIM) & (src_2t < P_DIM + 384), knd_2t % 2, knd_2t)
        prob_2t["nb_pk"] = ((knd_2t << 12) | src_2t).to(torch.int32).contiguous()
        prob_2t["W0"] = torch.where((knd_2t == TYPE_EXC) | (knd_2t == TYPE_INHIB), prob_2t["W0"].abs(), prob_2t["W0"]).contiguous()
        o_tt1 = run_v1_rollout_cuda(**prob_2t, act_mode=am_id, trace_mode=TRACE_STATE, two_type=True, gpu_profile=gpu_profile, return_state=True)
        o_tt0 = run_v1_rollout_cuda(**prob_2t, act_mode=am_id, trace_mode=TRACE_STATE, two_type=False, gpu_profile=gpu_profile, return_state=True)
        tt_d = max(float((o_tt1[k_n] - o_tt0[k_n]).abs().max().item()) for k_n in ("reward_sum", "h", "u", "p_src", "W", "e"))
        assert tt_d == 0.0, f"two_type=True drift {tt_d} on {am_name}"

    # 2) Parity across all 3 act_mode x 2 trace_mode x ablations on n_mid=768
    ablation_matrix: list[tuple[str, int, bool]] = [
        ("full", 0, False),
        ("no_plast", ABL_NO_PLAST, False),
        ("omit_sensory", ABL_OMIT_SENSORY, False),
        ("omit_ctx", ABL_OMIT_CTX, False),
        ("omit_cue1", ABL_OMIT_CUE1, False),
        ("freeze_mid_plast", ABL_FREEZE_MID_PLAST, False),
        ("ablate_inhib", ABL_INHIB, False),
        ("ablate_mul", ABL_MUL, False),
        ("ablate_gate", ABL_GATE, False),
        ("ablate_mod", ABL_MOD, False),
        ("hold_input", ABL_HOLD_INPUT, False),
        ("shuffled_rewards", 0, True),
    ]

    for am_name, am_id in ACT_MAP.items():
        prob = _make_synthetic_v1_problem(B=6, n_mid=768, K=30, seed=100 + am_id, device=dev, act_mode=am_id)
        shuf_t = prob.pop("shuffled_rewards")
        for tm_name, tm_id in TRACE_MAP.items():
            cases_for_tm = (
                ablation_matrix
                if tm_id == TRACE_STATE
                else [c for c in ablation_matrix if c[0] in ("full", "no_plast", "omit_sensory", "ablate_mod", "hold_input")]
            )
            for case_name, ab_flags, use_shuf in cases_for_tm:
                base_kw = dict(
                    **prob,
                    act_mode=am_id,
                    trace_mode=tm_id,
                    ablate_flags=ab_flags,
                    shuffled_rewards=(shuf_t if use_shuf else None),
                    record_traces=True,
                    return_state=True,
                )
                out_cuda = run_v1_rollout_cuda(**base_kw, chunk_trials=11, gpu_profile=gpu_profile)
                out_ref = v1m.run_v1_rollout_torch(**base_kw)

                hit_diff = int((out_cuda["rec_ht"].to(torch.int32) - out_ref["rec_ht"].to(torch.int32)).abs().max().item())
                diffs = {
                    k_name: float((out_cuda[k_name] - out_ref[k_name]).abs().max().item())
                    for k_name in (
                        "reward_sum", "score_sum", "dead_cnt", "act_cnt", "rec_rew",
                        "h", "u", "p_src", "W", "e", "r_bar",
                    )
                }
                max_d = max(diffs.values())
                report["max_diff"] = max(report["max_diff"], max_d)
                report["max_hit_diff"] = max(report["max_hit_diff"], hit_diff)
                report["cases"].append({
                    "case": f"n768_{am_name}_{tm_name}_{case_name}",
                    "hit_diff": hit_diff,
                    "max_diff": max_d,
                })
                assert hit_diff == 0, f"hit_diff={hit_diff} on n768_{am_name}_{tm_name}_{case_name}: {diffs}"
                assert max_d < atol, f"max_diff={max_d:.3e} >= {atol} on n768_{am_name}_{tm_name}_{case_name}: {diffs}"

                # Extra structural / physical invariant checks
                if case_name == "omit_sensory":
                    assert float(out_cuda["u"].abs().max().item()) == 0.0
                    assert float(out_cuda["h"].abs().max().item()) == 0.0
                    assert float(out_cuda["p_src"].abs().max().item()) == 0.0
                    assert float((out_cuda["W"] - prob["W0"]).abs().max().item()) == 0.0
                    assert int(out_cuda["rec_ht"].sum().item()) == 0
                if case_name == "freeze_mid_plast":
                    assert float((out_cuda["W"][:, :768, :] - prob["W0"][:, :768, :]).abs().max().item()) == 0.0
                if case_name == "no_plast":
                    assert float((out_cuda["W"] - prob["W0"]).abs().max().item()) == 0.0
                if case_name == "full":
                    kind = (prob["nb_pk"] >> 12) & 0x7
                    dale_mask = (kind == TYPE_EXC) | (kind == TYPE_INHIB)
                    assert float(out_cuda["W"][dale_mask].min().item()) >= 0.0, "Dale non-negativity violated"
                    if am_id == ACT_LIF:
                        assert float(out_cuda["p_src"][:, :P_DIM].abs().max().item()) > 0.0, "LIF sensory p_src inactive"

    # 3) Multi-scale parity (192 / 384 / 768 / 1152) x all 3 act_mode x 2 trace_mode
    #    + exact chunk_trials invariance + exact state_bufs split-horizon invariance
    for nm in n_mids:
        for am_name, am_id in ACT_MAP.items():
            for tm_name, tm_id in TRACE_MAP.items():
                prob = _make_synthetic_v1_problem(
                    B=4, n_mid=nm, K=25, seed=500 + nm + am_id * 17 + tm_id * 3, device=dev, act_mode=am_id
                )
                prob.pop("shuffled_rewards")
                common_kw = dict(**prob, act_mode=am_id, trace_mode=tm_id, record_traces=True, return_state=True)

                out_single = run_v1_rollout_cuda(**common_kw, chunk_trials=25, gpu_profile=gpu_profile)
                out_chunk = run_v1_rollout_cuda(**common_kw, chunk_trials=7, gpu_profile=gpu_profile)
                out_ref = v1m.run_v1_rollout_torch(**common_kw)

                # Exact bit-for-bit chunk invariance
                chunk_d = max(
                    float((out_single[k_n] - out_chunk[k_n]).abs().max().item())
                    for k_n in ("reward_sum", "score_sum", "dead_cnt", "act_cnt", "rec_rew", "h", "u", "p_src", "W", "e", "r_bar")
                )
                assert chunk_d == 0.0, f"Chunk invariance drift {chunk_d} on n{nm}_{am_name}_{tm_name}"

                # Exact bit-for-bit state_bufs split-horizon invariance ([0..12] + [12..25])
                out_h1 = run_v1_rollout_cuda(**common_kw, k_start=0, k_end=12, chunk_trials=5, gpu_profile=gpu_profile)
                sb = {
                    "W": out_h1["W"].clone(),
                    "e": out_h1["e"].clone(),
                    "u": out_h1["u"].clone(),
                    "h": out_h1["h"].clone(),
                    "p_src": out_h1["p_src"].clone(),
                    "r_bar": out_h1["r_bar"].clone(),
                    "reward_sum": out_h1["reward_sum"].clone(),
                    "score_sum": out_h1["score_sum"].clone(),
                    "dead_cnt": out_h1["dead_cnt"].clone(),
                    "act_cnt": out_h1["act_cnt"].clone(),
                }
                out_h2 = run_v1_rollout_cuda(
                    **common_kw, k_start=12, k_end=25, chunk_trials=6, gpu_profile=gpu_profile, state_bufs=sb
                )
                split_d = max(
                    float((out_single[k_n] - out_h2[k_n]).abs().max().item())
                    for k_n in ("reward_sum", "score_sum", "dead_cnt", "act_cnt", "h", "u", "p_src", "W", "e", "r_bar")
                )
                rec_rew_split = torch.cat([out_h1["rec_rew"], out_h2["rec_rew"]], dim=0)
                split_d = max(split_d, float((out_single["rec_rew"] - rec_rew_split).abs().max().item()))
                assert split_d == 0.0, f"Split state_bufs drift {split_d} on n{nm}_{am_name}_{tm_name}"

                # Parity vs PyTorch reference
                hit_diff = int((out_single["rec_ht"].to(torch.int32) - out_ref["rec_ht"].to(torch.int32)).abs().max().item())
                max_d = max(
                    float((out_single[k_n] - out_ref[k_n]).abs().max().item())
                    for k_n in ("reward_sum", "score_sum", "h", "u", "p_src", "W", "e", "r_bar")
                )
                report["max_diff"] = max(report["max_diff"], max_d)
                report["max_hit_diff"] = max(report["max_hit_diff"], hit_diff)
                report["cases"].append({
                    "case": f"n{nm}_{am_name}_{tm_name}",
                    "hit_diff": hit_diff,
                    "max_diff": max_d,
                    "chunk_diff": chunk_d,
                    "split_diff": split_d,
                })
                assert hit_diff == 0 and max_d < atol, (nm, am_name, tm_name, hit_diff, max_d)

    # 4) Exact tax_neg005 reward-shift invariance across all 3 activation modes
    tax_res: dict[str, Any] = {}
    for am_name, am_id in ACT_MAP.items():
        prob_tax = _make_synthetic_v1_problem(B=4, n_mid=384, K=30, seed=901 + am_id, device=dev, act_mode=am_id)
        prob_tax.pop("shuffled_rewards")
        o_base = run_v1_rollout_cuda(
            **prob_tax, act_mode=am_id, trace_mode=TRACE_STATE,
            r_hit=1.0, r_miss=-1.0, r_off=0.0, gpu_profile=gpu_profile, record_traces=True, return_state=True,
        )
        o_tax = run_v1_rollout_cuda(
            **prob_tax, act_mode=am_id, trace_mode=TRACE_STATE,
            r_hit=0.95, r_miss=-1.05, r_off=-0.05, gpu_profile=gpu_profile, record_traces=True, return_state=True,
        )
        tax_hit_diff = int((o_base["rec_ht"].to(torch.int32) - o_tax["rec_ht"].to(torch.int32)).abs().max().item())
        tax_w_diff = float((o_base["W"] - o_tax["W"]).abs().max().item())
        assert tax_hit_diff == 0 and tax_w_diff < 5e-5, (am_name, tax_hit_diff, tax_w_diff)
        tax_res[am_name] = {"hit_diff": tax_hit_diff, "w_diff": tax_w_diff}
    report["tax_neg005"] = tax_res

    # 5) Pure FP32 dual_perm (S_16 + M_4) exact 0.0 equivariance across all 3 act_mode x 2 trace_mode
    dp_res: dict[str, Any] = {}
    for am_name, am_id in ACT_MAP.items():
        for tm_name, tm_id in TRACE_MAP.items():
            n_mid_dp = 384
            n_tis_dp = n_mid_dp + A_PORTS
            prob_dp = _make_synthetic_v1_problem(
                B=2, n_mid=n_mid_dp, K=30, seed=1200 + am_id * 11 + tm_id, device=dev, act_mode=am_id
            )
            prob_dp.pop("shuffled_rewards")
            g_p = torch.Generator(device="cpu").manual_seed(77 + am_id * 5 + tm_id)
            s_perm = torch.randperm(P_DIM, generator=g_p).to(dev)
            m_perm = torch.randperm(A_PORTS, generator=g_p).to(dev)
            inv_s = torch.argsort(s_perm)
            inv_m = torch.argsort(m_perm)

            tis_perm = torch.cat([torch.arange(n_mid_dp, device=dev), n_mid_dp + m_perm], dim=0)
            src_perm = torch.cat([s_perm, P_DIM + tis_perm], dim=0)
            old_to_new_src = torch.empty((P_DIM + n_tis_dp,), dtype=torch.int32, device=dev)
            old_to_new_src[:P_DIM] = inv_s.to(torch.int32)
            old_to_new_src[P_DIM : P_DIM + n_mid_dp] = torch.arange(P_DIM, P_DIM + n_mid_dp, dtype=torch.int32, device=dev)
            old_to_new_src[P_DIM + n_mid_dp :] = (P_DIM + n_mid_dp + inv_m).to(torch.int32)

            pk_old = prob_dp["nb_pk"][:, tis_perm, :]
            pk_new = ((pk_old >> 12) << 12) | old_to_new_src[(pk_old & 0xFFF).to(torch.long)]
            obs_new = prob_dp["obs_unit"][:, :, s_perm].contiguous()
            tgt_new = inv_m[prob_dp["target_unit"].to(torch.long)].to(torch.int32)

            o_orig = run_v1_rollout_cuda(
                **prob_dp, act_mode=am_id, trace_mode=tm_id, gpu_profile=gpu_profile, record_traces=True, return_state=True
            )
            o_perm = run_v1_rollout_cuda(
                nb_pk=pk_new,
                W0=prob_dp["W0"][:, tis_perm, :].contiguous(),
                a_act=prob_dp["a_act"][:, tis_perm].contiguous(),
                lam_u_logit=prob_dp["lam_u_logit"][:, tis_perm].contiguous(),
                eta_w=prob_dp["eta_w"][:, tis_perm].contiguous(),
                lam_e_tick=prob_dp["lam_e_tick"][:, tis_perm].contiguous(),
                lam_w=prob_dp["lam_w"][:, tis_perm].contiguous(),
                d_ticks=prob_dp["d_ticks"],
                lam_r=prob_dp["lam_r"],
                kappa_delta=prob_dp["kappa_delta"],
                beta_glob=prob_dp["beta_glob"],
                lam_pre=prob_dp["lam_pre"],
                obs_unit=obs_new,
                target_unit=tgt_new,
                ready_unit=prob_dp["ready_unit"],
                phase_unit=prob_dp["phase_unit"],
                score_mask=prob_dp["score_mask"],
                act_mode=am_id,
                trace_mode=tm_id,
                gpu_profile=gpu_profile,
                record_traces=True,
                return_state=True,
            )
            dp_hit = int((o_orig["rec_ht"].to(torch.int32) - o_perm["rec_ht"].to(torch.int32)).abs().max().item())
            dp_u = float((o_orig["u"][:, tis_perm] - o_perm["u"]).abs().max().item())
            dp_p = float((o_orig["p_src"][:, src_perm] - o_perm["p_src"]).abs().max().item())
            dp_w = float((o_orig["W"][:, tis_perm, :] - o_perm["W"]).abs().max().item())
            assert dp_hit == 0 and dp_u == 0.0 and dp_p == 0.0 and dp_w == 0.0, (
                f"dual_perm drift on {am_name}_{tm_name}: hit={dp_hit}, u={dp_u}, p={dp_p}, w={dp_w}"
            )
            dp_res[f"{am_name}_{tm_name}"] = {"hit_diff": dp_hit, "u_diff": dp_u, "p_diff": dp_p, "w_diff": dp_w}
    report["dual_perm"] = dp_res

    if verbose:
        a_pos = report["kernel_attrs"]["n768_postanh_state_pl1"]
        a_lif = report["kernel_attrs"]["n768_lif_state_pl1"]
        print(
            f"[Celltype V1 CUDA Parity PASS] arch={a_pos['arch']} "
            f"n768_postanh(regs={a_pos['num_regs']} spill={a_pos['local_spill_bytes']}B smem={a_pos['shared_bytes']}B blk/sm={a_pos['active_blks_per_sm']}) "
            f"n768_lif(regs={a_lif['num_regs']} spill={a_lif['local_spill_bytes']}B smem={a_lif['shared_bytes']}B blk/sm={a_lif['active_blks_per_sm']}) | "
            f"cases={len(report['cases'])} max_hit_diff={report['max_hit_diff']} "
            f"max_diff={report['max_diff']:.3e} | dual_perm=0.0",
            flush=True,
        )
    return report


def benchmark_v1_cuda_throughput(
    *,
    device: torch.device | str = "cuda",
    b_size: int = 768,
    n_mid: int = 768,
    k_ticks: int = 2400,
    d_ticks_val: int = 12,
    act_mode: int | str = "postanh",
    trace_mode: int | str = "state",
    chunk_trials: int = 0,
    gpu_profile: str = "auto",
) -> dict[str, Any]:
    """Measure real warm-state GPU rollout wall time (equivalent to 1 full generation eval `B=192x4`)."""
    enforce_pure_fp32()
    dev = torch.device(device)
    am = normalize_act_mode(act_mode)
    tm = normalize_trace_mode(trace_mode)
    prob = _make_synthetic_v1_problem(B=b_size, n_mid=n_mid, K=k_ticks, seed=4242, device=dev)
    prob.pop("shuffled_rewards")
    prob["d_ticks"] = torch.full((b_size,), int(d_ticks_val), dtype=torch.int32, device=dev)

    # Warmup
    run_v1_rollout_cuda(**prob, act_mode=am, trace_mode=tm, chunk_trials=chunk_trials, gpu_profile=gpu_profile)
    torch.cuda.synchronize(dev)

    t0 = time.perf_counter()
    run_v1_rollout_cuda(**prob, act_mode=am, trace_mode=tm, chunk_trials=chunk_trials, gpu_profile=gpu_profile)
    torch.cuda.synchronize(dev)
    dt_s = time.perf_counter() - t0

    attrs = probe_v1_kernel_attrs(n_mid=n_mid, act_mode=am, trace_mode=tm, plastic=True, gpu_profile=gpu_profile, device=dev)
    eff_chunk = (
        chunk_trials
        if (chunk_trials and chunk_trials > 0)
        else suggest_v1_chunk_trials(
            d_ticks_val, gpu_profile=gpu_profile, total_ticks=k_ticks, b_size=b_size, n_mid=n_mid, act_mode=am
        )
    )
    return {
        "gpu": torch.cuda.get_device_name(dev),
        "b_size": int(b_size),
        "n_mid": int(n_mid),
        "k_ticks": int(k_ticks),
        "d_ticks": int(d_ticks_val),
        "act_mode": am,
        "trace_mode": tm,
        "chunk_trials": int(eff_chunk),
        "wall_s": float(dt_s),
        "microsteps_per_sec": float(b_size * k_ticks * d_ticks_val) / max(dt_s, 1e-9),
        "attrs": attrs,
    }


__all__ = [
    "P_DIM",
    "A_PORTS",
    "K_IN",
    "TYPE_EXC",
    "TYPE_INHIB",
    "TYPE_MUL",
    "TYPE_GATE",
    "TYPE_MOD",
    "EDGE_KIND_SENS_MOT",
    "N_CELL_TYPES",
    "ACT_BITANH",
    "ACT_POSTANH",
    "ACT_LIF",
    "ACT_MAP",
    "TRACE_STATE",
    "TRACE_DIFF",
    "TRACE_MAP",
    "PHASE_CUE1",
    "PHASE_DIST",
    "PHASE_CUE2",
    "PHASE_READY",
    "PHASE_CTX",
    "ABL_NO_PLAST",
    "ABL_OMIT_SENSORY",
    "ABL_OMIT_CTX",
    "ABL_OMIT_CUE1",
    "ABL_FREEZE_MID_PLAST",
    "ABL_INHIB",
    "ABL_MUL",
    "ABL_GATE",
    "ABL_MOD",
    "ABL_HOLD_INPUT",
    "ALL_V1_GPU_PROFILES",
    "enforce_pure_fp32",
    "normalize_act_mode",
    "normalize_trace_mode",
    "pack_ablate_flags",
    "resolve_v1_gpu_profile",
    "suggest_v1_chunk_trials",
    "suggest_v1_max_eval_b",
    "build_v1_cuda_source",
    "build_v1_dev_wire_cuda_source",
    "probe_v1_kernel_attrs",
    "probe_v1_dev_wire_kernel_attrs",
    "get_v1_kernel_attrs",
    "run_v1_develop_wire_cuda",
    "run_v1_rollout_cuda",
    "verify_v1_cuda_parity",
    "benchmark_v1_cuda_throughput",
]


if __name__ == "__main__":
    rep = verify_v1_cuda_parity(verbose=True)
    for k_name, a in sorted(rep["kernel_attrs"].items()):
        print(
            f"  {k_name:28s}: rm={a['reg_mode']} bt={a['block_threads']:4d} "
            f"regs={a['num_regs']:2d} spill={a['local_spill_bytes']}B "
            f"smem={a['shared_bytes']:4d}B blk/sm={a['active_blks_per_sm']}"
        )
