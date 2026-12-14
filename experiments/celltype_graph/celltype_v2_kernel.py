"""Pure-FP32 zero-dependency NVRTC CUDA C++ kernel backend for Celltype Graph V2 (06-celltype-graph).

Implements the final 12-arm (`3 act x 2 trace x 2 plast`) V2 pure 2-type Dale E/I architecture:
  - Pure 2 cell types (`edge_kind in {0: Exc, 1: Inhib, 2: Sens/Mot}`): zero `Mul / Gate / Mod`,
    zero `kappa_delta`, zero `beta_glob`, zero `a_act` (`a_act === 1.0`), zero pre-input `* lam_u`.
  - Unified RC leaky integrator across all 3 activations (`BiTanh`, `PosTanh`, `LIF`):
      `z_drv = sum_{kind != 1} W * h - sum_{kind == 1} W * h`
      `u_pre = (1 - lam_u) * u + z_drv`
    differing only in the 1-line activation nonlinearity (fixed threshold `1.0` + EMA `p` for LIF middle).
  - Single fused `f_wire (10 -> 5(tanh) -> 2)` development kernel (`v2_develop_wire_fused`)
    with warp-per-node exact 32-NN bitonic sort + fast ordered insertion and Top-12 selection.
  - Single 16-byte aligned `float4` node parameter buffer `n_p4 (B, N_tis, 4) = [lam_u, eta_w, lam_e_tick, lam_w]`
    with loop-invariant `decay_u = 1 - lam_u` & `decay_e = 1 - lam_e_tick` precomputed outside the tick loop,
    pure 12-bit `6 x uint32_t` (`ushort2`) `pk6[6]` source indices, and a single `uint32_t edge_flags` bitmask
    (`bits 0..11 = inh_mask`, `bits 16..27 = dale_mask`) eliminating per-microstep `edge_kind` unpacking.
  - Two plasticity modes (`PLAST_HAND = 0`, `PLAST_MLP = 1`):
      * `PLAST_HAND (0)`: settlement-tick Oja + bounded linear RPE update (`ready & valid_act & plastic`)
        with zero-trace `tanhf` skip.
      * `PLAST_MLP (1)`: every-outer-tick 3-type independent bias-free `4 -> 4(tanh) -> 1`
        `f_plast` (`0=Exc, 1=Inhib, 2=Motor`, `3 x 20D = 60D`) loaded once into `240 B` SMEM
        (`s_w1_pl[48]`, `s_w2_pl[12]`), input `x = [L*e, e, |e|*W, rho_bar^2*W]`,
        with bit-exact zero-drift pruning (`e == 0 && (rho_sq == 0 || W == 0)` full-edge skip, block-uniform
        `L == 0` `x0`-branch skip, and single unified unrolled 4-`tanhf` evaluation eliminating warp divergence).
  - Double-buffered SMEM (`1 __syncthreads()` per microstep) + compile-time `NO_ABL=1` specialization.

Zero external runtime dependencies (PyTorch's bundled NVRTC + system CUDA driver via `ctypes`,
atomic SHA-256 `.cubin`/`.ptx` disk cache, PyTorch zero-copy stream interop).

Hard numerical & hardware invariants:
  - Strict IEEE-754 FP32: `allow_tf32=False`, NVRTC `--fmad=false`, zero `--use_fast_math`.
  - Binary buffer pointers (`nvrtcGetCUBIN`, `nvrtcGetPTX`, `cuModuleLoadData`) strictly `c_void_p`.
  - Zero `#pragma unroll` inside `#define` macros.
  - Mandatory `cuFuncGetAttribute` check asserting `local_spill_bytes == 0`,
    `0 < num_regs <= 255`, and `active_blks_per_sm >= 1`.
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
# Public Constants (strictly aligned 1:1 with celltype_v2_model.py)
# ---------------------------------------------------------------------------

P_DIM: int = 16
A_PORTS: int = 4
K_IN: int = 12
K_CAND: int = 32

TYPE_EXC: int = 0
TYPE_INHIB: int = 1
EDGE_KIND_SENS_MOT: int = 2
N_CELL_TYPES: int = 2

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

PLAST_HAND: int = 0
PLAST_MLP: int = 1
PLAST_MAP: dict[str, int] = {
    "hand": PLAST_HAND,
    "mlp": PLAST_MLP,
}
N_PLAST_TYPES: int = 3  # 0=Exc, 1=Inhib, 2=Motor

PHASE_CUE1: int = 0
PHASE_DIST: int = 1
PHASE_CUE2: int = 2
PHASE_READY: int = 3
PHASE_CTX: int = 4

# 7-bit ablation & runtime control flags (`ablate_flags = 0` is standard plastic pulse run)
ABL_NO_PLAST: int = 1 << 0
ABL_OMIT_SENSORY: int = 1 << 1
ABL_OMIT_CTX: int = 1 << 2
ABL_OMIT_CUE1: int = 1 << 3
ABL_FREEZE_MID_PLAST: int = 1 << 4
ABL_INHIB: int = 1 << 5
ABL_HOLD_INPUT: int = 1 << 6

ALL_V2_GPU_PROFILES: tuple[str, ...] = ("auto", "sm89", "4060ti", "l4", "sm120", "g4", "generic")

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

_KERNEL_VERSION_TAG: str = "v2_celltypes_k12_fp32_v2"
_DEV_WIRE_VERSION_TAG: str = "v2_dev_wire_k32_k12_fp32_v1"
DEV_WIRE_SMEM_WEIGHT_FLOATS: int = 67  # 50 (w1) + 5 (b1) + 5 (w2_a) + 5 (w2_mu) + 2 (b2)
DEV_WIRE_MAX_N_SRC: int = 1920  # (6 * 1920 + 67) * 4 = 46,348 B < 48 KB static SMEM cap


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


def normalize_plast_mode(plast_mode: int | str) -> int:
    if isinstance(plast_mode, int):
        if plast_mode not in (PLAST_HAND, PLAST_MLP):
            raise ValueError(f"Unsupported plast_mode int: {plast_mode} (expected 0 or 1)")
        return int(plast_mode)
    key = str(plast_mode).strip().lower()
    if key not in PLAST_MAP:
        raise ValueError(f"Unsupported plast_mode: {plast_mode!r} (expected one of {tuple(PLAST_MAP)})")
    return PLAST_MAP[key]


def pack_ablate_flags(
    ablate_flags: int = 0,
    *,
    plastic: bool | None = None,
    omit_sensory: bool = False,
    omit_ctx: bool = False,
    omit_cue1: bool = False,
    freeze_mid_plast: bool = False,
    ablate_inhib: bool = False,
    input_mode: str | None = None,
    input_mode_id: int | None = None,
) -> int:
    """Merge 7-bit integer `ablate_flags` bitmask with explicit keyword ablation controls."""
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
    if input_mode is not None:
        im = str(input_mode).strip().lower()
        if im in ("hold", "clamped"):
            flags |= ABL_HOLD_INPUT
        elif im == "pulse":
            flags &= ~ABL_HOLD_INPUT
        else:
            raise ValueError(f"Unsupported input_mode: {input_mode!r} (expected 'pulse', 'hold', or 'clamped')")
    if input_mode_id is not None:
        imid = int(input_mode_id)
        if imid == 1:
            flags |= ABL_HOLD_INPUT
        elif imid == 0:
            flags &= ~ABL_HOLD_INPUT
        else:
            raise ValueError(f"Unsupported input_mode_id: {input_mode_id} (expected 0='pulse' or 1='hold')")
    return flags


# ---------------------------------------------------------------------------
# Dual-GPU Profile Detection & WDDM TDR-Safe Chunking
# ---------------------------------------------------------------------------

def v2_detect_gpu_profile(gpu_profile: str = "auto", props: Any | None = None) -> str:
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
        raise ValueError(f"Unsupported gpu_profile: {gpu_profile!r} (expected one of {ALL_V2_GPU_PROFILES})")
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


resolve_v2_gpu_profile = v2_detect_gpu_profile


def suggest_v2_chunk_trials(
    max_d_ticks: int,
    *,
    gpu_profile: str = "auto",
    total_ticks: int = 2400,
    b_size: int = 768,
    n_mid: int = 768,
    act_mode: int = ACT_POSTANH,
    plast_mode: int = PLAST_HAND,
    platform: str | None = None,
) -> int:
    """Select ticks per kernel launch: full-horizon on headless Linux/G4, WDDM TDR-safe chunks on Windows.

    On Windows (`win32`), keeps every single kernel launch well under ~0.5 s even at worst-case
    `max_d_ticks = 48`, `B = 768..1536`, `n_mid = 1152`, and `plast_mode = PLAST_MLP`
    (far below the 2.0 s WDDM TDR timeout).
    """
    tot = max(1, int(total_ticks))
    plat = sys.platform if platform is None else str(platform)
    prof = v2_detect_gpu_profile(gpu_profile)
    if plat != "win32" or prof == "sm120":
        return tot

    d_m = max(1, int(max_d_ticks))
    b_eff = max(1, int(b_size))
    n_scale = max(1.0, float(n_mid) / 768.0)
    stride_pen = 2.8 if int(n_mid) > 1020 else 1.0
    lif_pen = 1.15 if int(act_mode) == ACT_LIF else 1.0
    mlp_pen = 1.35 if int(plast_mode) == PLAST_MLP else 1.0
    work_budget = 3_500_000.0 / (n_scale * stride_pen * lif_pen * mlp_pen)
    chunk = int(work_budget // float(b_eff * d_m))
    chunk = max(8, min(tot, chunk))
    return chunk


def suggest_v2_max_eval_b(
    *,
    gpu_profile: str = "auto",
    n_dev: int = 4,
    n_reps: int = 1,
    n_mid: int = 768,
    platform: str | None = None,
) -> int:
    """Return hardware-aligned batch size capacity for candidate rollout evaluation."""
    plat = sys.platform if platform is None else str(platform)
    prof = v2_detect_gpu_profile(gpu_profile)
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
        raise RuntimeError("CUDA is not available; cannot initialize Celltype V2 NVRTC kernel backend.")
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


def _compile_nvrtc_image(
    *,
    src: str,
    cu_name: bytes,
    cache_prefix: str,
    digest: str,
    maj: int,
    min_: int,
    nvrtc: ctypes.CDLL,
    err_ctx: str,
) -> tuple[bytes, str]:
    """Compile CUDA C++ source via NVRTC with strict `--fmad=false` and atomic disk cache."""
    disable_cache = os.environ.get("NVRTC_DISABLE_CACHE", "").strip() == "1"
    cache_dir = _get_cache_dir()
    if not disable_cache:
        for ext in (".cubin", ".ptx"):
            cpath = cache_dir / f"{cache_prefix}_{digest}{ext}"
            if cpath.is_file():
                return cpath.read_bytes(), ext

    common_flags = ("--fmad=false",)
    raw_bytes: bytes | None = None
    used_ext = ".cubin"

    prog = ctypes.c_void_p()
    rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode("utf-8"), cu_name, 0, None, None)
    if rc != 0:
        raise RuntimeError(f"nvrtcCreateProgram({err_ctx}) failed with rc={rc}")
    opts_list = [f"--gpu-architecture=sm_{maj}{min_}".encode("utf-8"), *(f.encode("utf-8") for f in common_flags)]
    opts = (ctypes.c_char_p * len(opts_list))(*opts_list)
    if nvrtc.nvrtcCompileProgram(prog, len(opts_list), opts) == 0:
        sz = ctypes.c_size_t()
        if nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(sz)) == 0 and sz.value > 0:
            buf = ctypes.create_string_buffer(sz.value)
            if nvrtc.nvrtcGetCUBIN(prog, ctypes.cast(buf, ctypes.c_void_p)) != 0:
                nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
                raise RuntimeError(f"nvrtcGetCUBIN({err_ctx}) failed")
            raw_bytes = buf.raw
            used_ext = ".cubin"

    if not raw_bytes:
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
        prog = ctypes.c_void_p()
        rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode("utf-8"), cu_name, 0, None, None)
        if rc != 0:
            raise RuntimeError(f"nvrtcCreateProgram({err_ctx} PTX fallback) failed with rc={rc}")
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
                f"NVRTC compile failed for {err_ctx} (sm_{maj}{min_}):\n"
                f"{lbuf.value.decode('utf-8', errors='replace')}"
            )
        sz = ctypes.c_size_t()
        if nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(sz)) != 0 or sz.value == 0:
            nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
            raise RuntimeError(f"nvrtcGetPTXSize({err_ctx}) failed")
        buf = ctypes.create_string_buffer(sz.value)
        if nvrtc.nvrtcGetPTX(prog, ctypes.cast(buf, ctypes.c_void_p)) != 0:
            nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
            raise RuntimeError(f"nvrtcGetPTX({err_ctx}) failed")
        raw_bytes = buf.raw
        used_ext = ".ptx"

    nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
    if not disable_cache:
        cache_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".tmp_{cache_prefix}_{digest}_", dir=str(cache_dir))
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(raw_bytes)
            os.replace(tmp_name, cache_dir / f"{cache_prefix}_{digest}{used_ext}")
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
    return raw_bytes, used_ext


# ---------------------------------------------------------------------------
# CUDA C++ Source Generator — Rollout Kernel (Pure 2-Type, n_p4, HAND & MLP)
# ---------------------------------------------------------------------------

def build_v2_cuda_source(
    *,
    n_mid: int,
    act_mode: int,
    trace_mode: int,
    plast_mode: int = PLAST_HAND,
    plastic: bool = True,
    reg_mode: int = 1,
    block_threads: int = 800,
    min_blks_per_sm: int = 1,
    max_iters: int = 1,
    no_abl: bool = False,
) -> str:
    """Build specialized pure-FP32 CUDA C++ source for Celltype Graph V2 rollout.

    Pure 2-type (`Exc / Inhib / Sens-Mot`), unified RC leaky integrator (`a_act === 1.0`,
    zero pre-input `* lam_u`), double-buffered SMEM (`1 __syncthreads()`/microstep),
    Dale-sign eligibility trace, tick-averaged `rho_bar`, unbiased linear RPE,
    single `float4 n_p4 = [lam_u, eta_w, lam_e_tick, lam_w]`, and `PLAST_HAND` / `PLAST_MLP`.

    reg_mode:
      - 1: 1 node/thread (`n_tis <= BLOCK_THREADS`), `w[12] + e[12] + pk6[6] + edge_flags` register-resident.
      - 2: 1 node/thread (`n_tis <= BLOCK_THREADS`), `w[12] + e[12]` in regs, `nb_pk_t` via `__ldg`.
      - 0: multi-node stride (`n_tis > 1024`), coalesced `[B, 12, N_tis]` L2-resident `W_t, e_t, nb_pk_t`.
    """
    nm = int(n_mid)
    am = normalize_act_mode(act_mode)
    tm = normalize_trace_mode(trace_mode)
    pm = normalize_plast_mode(plast_mode)
    pl = 1 if plastic else 0
    rm = int(reg_mode)
    bt = int(block_threads)
    mb = max(1, int(min_blks_per_sm))
    mi = max(1, int(max_iters))
    na = 1 if no_abl else 0

    defs = f"""
#define N_MID {nm}
#define A_PORTS {A_PORTS}
#define P_DIM {P_DIM}
#define K_IN {K_IN}
#define N_TIS (N_MID + A_PORTS)
#define N_SRC (P_DIM + N_TIS)

#define ACT_MODE {am}
#define TRACE_MODE {tm}
#define PLAST_MODE {pm}
#define PLASTIC {pl}
#define REG_MODE {rm}
#define BLOCK_THREADS {bt}
#define MIN_BLOCKS_PER_SM {mb}
#define MAX_ITERS {mi}
#define NO_ABL {na}

#define TYPE_EXC           {TYPE_EXC}
#define TYPE_INHIB         {TYPE_INHIB}
#define EDGE_KIND_SENS_MOT {EDGE_KIND_SENS_MOT}

#define ACT_BITANH         {ACT_BITANH}
#define ACT_POSTANH        {ACT_POSTANH}
#define ACT_LIF            {ACT_LIF}

#define TRACE_STATE        {TRACE_STATE}
#define TRACE_DIFF         {TRACE_DIFF}

#define PLAST_HAND         {PLAST_HAND}
#define PLAST_MLP          {PLAST_MLP}

#define PHASE_CUE1         {PHASE_CUE1}
#define PHASE_CTX          {PHASE_CTX}

#define ABL_NO_PLAST         {ABL_NO_PLAST}
#define ABL_OMIT_SENSORY     {ABL_OMIT_SENSORY}
#define ABL_OMIT_CTX         {ABL_OMIT_CTX}
#define ABL_OMIT_CUE1        {ABL_OMIT_CUE1}
#define ABL_FREEZE_MID_PLAST {ABL_FREEZE_MID_PLAST}
#define ABL_INHIB            {ABL_INHIB}
#define ABL_HOLD_INPUT       {ABL_HOLD_INPUT}
"""

    helpers = r"""
__device__ __forceinline__ float v2_eval_fplast(
    float er,
    float wr,
    float L_j,
    float rho_sq,
    bool has_L,
    const float* __restrict__ s_w1_pl,
    const float* __restrict__ s_w2_pl
) {
    float x3 = rho_sq * wr;
    float z0, z1, z2, z3;
    if (er == 0.0f) {
        if (x3 == 0.0f) return 0.0f;
        z0 = s_w1_pl[3] * x3;
        z1 = s_w1_pl[7] * x3;
        z2 = s_w1_pl[11] * x3;
        z3 = s_w1_pl[15] * x3;
    } else if (has_L) {
        float x0 = L_j * er;
        float x2 = fabsf(er) * wr;
        z0 = ((s_w1_pl[0] * x0 + s_w1_pl[1] * er) + s_w1_pl[2] * x2) + s_w1_pl[3] * x3;
        z1 = ((s_w1_pl[4] * x0 + s_w1_pl[5] * er) + s_w1_pl[6] * x2) + s_w1_pl[7] * x3;
        z2 = ((s_w1_pl[8] * x0 + s_w1_pl[9] * er) + s_w1_pl[10] * x2) + s_w1_pl[11] * x3;
        z3 = ((s_w1_pl[12] * x0 + s_w1_pl[13] * er) + s_w1_pl[14] * x2) + s_w1_pl[15] * x3;
    } else {
        float x2 = fabsf(er) * wr;
        z0 = (s_w1_pl[1] * er + s_w1_pl[2] * x2) + s_w1_pl[3] * x3;
        z1 = (s_w1_pl[5] * er + s_w1_pl[6] * x2) + s_w1_pl[7] * x3;
        z2 = (s_w1_pl[9] * er + s_w1_pl[10] * x2) + s_w1_pl[11] * x3;
        z3 = (s_w1_pl[13] * er + s_w1_pl[14] * x2) + s_w1_pl[15] * x3;
    }
    return ((s_w2_pl[0] * tanhf(z0) + s_w2_pl[1] * tanhf(z1)) + s_w2_pl[2] * tanhf(z2)) + s_w2_pl[3] * tanhf(z3);
}

__device__ __forceinline__ void v2_commit_readout_t0(
    int b, int B, int k, int rec_k_base, int ww, int b_unit,
    float r_hit, float r_miss, float r_off,
    float lam_r,
    int score_k_offset, int score_is_2d,
    int shuf_k_offset, int shuf_b_stride,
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
        if (score_mask != nullptr) {
            int sc_idx = score_is_2d ? ((k - score_k_offset) * b_unit + ww) : (k - score_k_offset);
            if (__ldg(&score_mask[sc_idx])) {
                s_score_sum += r_true;
            }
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
        float delta = r_eff - s_r_bar;
        s_delta = delta;
        s_r_bar = s_r_bar + lam_r * delta;
        s_do_plast = 1;
    }
#endif
}
"""

    kernel = r"""
extern "C" __global__ void __launch_bounds__(BLOCK_THREADS, MIN_BLOCKS_PER_SM) v2_rollout_chunk(
    int k_start,
    int k_end,
    int rec_k_base,
    int B,
    int b_unit,
    int flags,
    float r_hit,
    float r_miss,
    float r_off_scalar,
    int score_k_offset,
    int score_is_2d,
    int shuf_k_offset,
    int shuf_b_stride,
    const int* __restrict__ world_idx_b,
    const float* __restrict__ r_off_b,
    const int* __restrict__ g_d_ticks,
    const float* __restrict__ g_lam_r,
    const float* __restrict__ g_lam_pre,
    const float* __restrict__ g_w1_pl,
    const float* __restrict__ g_w2_pl,
    const unsigned char* __restrict__ g_node_type,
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
    const float* __restrict__ n_p4,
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

    // Double-buffered SMEM layout (1 __syncthreads() per microstep):
    //   - s_h[2][N_SRC] always allocated (~6.3 KB at n_mid=768).
    //   - s_p[2][N_SRC] + s_p_sens[16] allocated ONLY when ACT_MODE == ACT_LIF.
    //   - s_w1_pl[48] + s_w2_pl[12] (240 B) allocated ONLY when PLASTIC && PLAST_MODE == PLAST_MLP
    //     for 3 independent per-type f_plast nets (0=Exc, 1=Inhib, 2=Motor).
    __shared__ float s_h[2][N_SRC];
#if ACT_MODE == ACT_LIF
    __shared__ float s_p[2][N_SRC];
    __shared__ float s_p_sens[P_DIM];
#endif
#if PLASTIC && (PLAST_MODE == PLAST_MLP)
    __shared__ float s_w1_pl[48];
    __shared__ float s_w2_pl[12];
#endif
    __shared__ float s_obs[P_DIM];
    __shared__ float s_u_m[A_PORTS];
    __shared__ float s_d_m[A_PORTS];
    __shared__ float s_lam_r, s_r_off;
#if ACT_MODE == ACT_LIF
    __shared__ float s_lam_pre, s_om_lam_pre;
#endif
    __shared__ float s_inv_d, s_r_bar, s_r_sum, s_score_sum, s_delta;
    __shared__ int s_dticks, s_ww, s_dead_sum, s_act_sum, s_do_plast;

    if (tid == 0) {
        int dt_i = g_d_ticks[b];
        if (dt_i < 1) dt_i = 1;
        s_dticks = dt_i;
        s_inv_d = 1.0f / (float)dt_i;
        s_ww = (world_idx_b != nullptr) ? __ldg(&world_idx_b[b]) : (b % b_unit);
        s_r_off = (r_off_b != nullptr) ? __ldg(&r_off_b[b]) : r_off_scalar;
        s_lam_r = g_lam_r[b];
#if ACT_MODE == ACT_LIF
        float lp = g_lam_pre[b];
        s_lam_pre = lp;
        s_om_lam_pre = 1.0f - lp;
#endif
        s_r_bar = g_r_bar[b];
        s_r_sum = g_reward_sum[b];
        s_score_sum = g_score_sum[b];
        s_dead_sum = 0;
        s_act_sum = 0;
        s_delta = 0.0f;
        s_do_plast = 0;
    }

#if PLASTIC && (PLAST_MODE == PLAST_MLP)
    if (tid < 48) {
        s_w1_pl[tid] = __ldg(&g_w1_pl[b * 48 + tid]);
    }
    if (tid < 12) {
        s_w2_pl[tid] = __ldg(&g_w2_pl[b * 12 + tid]);
    }
#endif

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
    const float4* n_p4_f4 = reinterpret_cast<const float4*>(n_p4);

#if REG_MODE >= 1
    // 1 thread == 1 tissue node (`tid < N_TIS`), weights, traces & node params 100% register-resident.
    bool active = (tid < N_TIS);
    int bj = b * N_TIS + tid;
    float u_reg = active ? g_u[bj] : 0.0f;
    float decay_u_j = 1.0f;
  #if PLASTIC
    float eta_w_j = 0.0f;
    float decay_e_j = 1.0f;
    #if PLAST_MODE == PLAST_HAND
    float lam_w_j = 0.0f;
    #else
    int pl_id_j = 0;
    #endif
  #endif
    if (active) {
        float4 p4 = __ldg(&n_p4_f4[bj]);
        decay_u_j = 1.0f - p4.x;
  #if PLASTIC
        eta_w_j = p4.y;
        decay_e_j = 1.0f - p4.z;
    #if PLAST_MODE == PLAST_HAND
        lam_w_j = p4.w;
    #else
        pl_id_j = (tid >= N_MID) ? 2 : ((g_node_type != nullptr && __ldg(&g_node_type[bj]) == TYPE_INHIB) ? 1 : 0);
    #endif
  #endif
    }

    float w[K_IN];
  #if PLASTIC
    float e[K_IN];
  #endif
  #if REG_MODE == 1
    unsigned int pk6[K_IN / 2];
    unsigned int edge_flags = 0u;  // bits [0..11]: TYPE_INHIB, bits [16..27]: TYPE_EXC | TYPE_INHIB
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
            unsigned int pk0 = (unsigned int)__ldg(&nb_pk[base_e + 2 * p]);
            unsigned int pk1 = (unsigned int)__ldg(&nb_pk[base_e + 2 * p + 1]);
            unsigned int k0 = (pk0 >> 12) & 0x7u;
            unsigned int k1 = (pk1 >> 12) & 0x7u;
            if (k0 == TYPE_INHIB) edge_flags |= (1u << (2 * p));
            if (k1 == TYPE_INHIB) edge_flags |= (1u << (2 * p + 1));
            if (k0 == TYPE_EXC || k0 == TYPE_INHIB) edge_flags |= (1u << (16 + 2 * p));
            if (k1 == TYPE_EXC || k1 == TYPE_INHIB) edge_flags |= (1u << (16 + 2 * p + 1));
            pk6[p] = (pk0 & 0xFFFu) | ((pk1 & 0xFFFu) << 16);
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
            float ps0 = s_om_lam_pre * s_p_sens[tid] + s_lam_pre * sv0;
            s_p_sens[tid] = ps0;
            s_p[buf][tid] = ps0;
  #endif
        }
        __syncthreads();

  #if PLASTIC
        float rho_acc = 0.0f;
  #endif

        #pragma unroll 1
        for (int tau = 0; tau < dticks; ++tau) {
            int nxt = buf ^ 1;
            const float* s_h_cur = s_h[buf];
  #if ACT_MODE == ACT_LIF
            const float* s_p_cur = s_p[buf];
  #endif
            if (active) {
  #if PLASTIC && (TRACE_MODE == TRACE_DIFF)
                float h_prev_j = s_h_cur[P_DIM + tid];
  #endif
  #if ACT_MODE == ACT_LIF
                float p_prev_j = s_p_cur[P_DIM + tid];
  #endif
  #if REG_MODE == 2
                int b_tbase = b * K_IN * N_TIS + tid;
  #endif
                float z_pos = 0.0f;
                float z_inh = 0.0f;
                #pragma unroll
                for (int r = 0; r < K_IN; ++r) {
  #if REG_MODE == 1
                    int src = (r & 1) ? (int)(pk6[r >> 1] >> 16) : (int)(pk6[r >> 1] & 0xFFFFu);
                    float m_wh = w[r] * s_h_cur[src];
                    if (edge_flags & (1u << r)) {
                        z_inh += m_wh;
                    } else {
                        z_pos += m_wh;
                    }
  #else
                    unsigned int pk = (unsigned int)__ldg(&nb_pk_t[b_tbase + r * N_TIS]);
                    int src = (int)(pk & 0xFFFu);
                    float m_wh = w[r] * s_h_cur[src];
                    if ((pk & 0x7000u) == (TYPE_INHIB << 12)) {
                        z_inh += m_wh;
                    } else {
                        z_pos += m_wh;
                    }
  #endif
                }
  #if NO_ABL
                float z_drv = z_pos - z_inh;
  #else
                float z_drv = ((flags & ABL_INHIB) == 0) ? (z_pos - z_inh) : z_pos;
  #endif

                // Unified RC leaky integrator (zero a_act, zero pre-input * lam_u)
                float u_pre = decay_u_j * u_reg + z_drv;
                float u_next;
                float h_next;
  #if ACT_MODE == ACT_BITANH
                u_next = u_pre;
                h_next = tanhf(u_next);
  #elif ACT_MODE == ACT_POSTANH
                u_next = u_pre;
                h_next = (u_next > 0.0f) ? tanhf(u_next) : 0.0f;
  #else
                float p_next;
                if (tid < N_MID) {
                    h_next = (u_pre > 1.0f) ? 1.0f : 0.0f;
                    u_next = (h_next > 0.5f) ? 0.0f : u_pre;
                    p_next = s_om_lam_pre * p_prev_j + s_lam_pre * h_next;
                } else {
                    u_next = u_pre;
                    h_next = (u_next > 0.0f) ? tanhf(u_next) : 0.0f;
                    p_next = h_next;
                }
                s_p[nxt][P_DIM + tid] = p_next;
  #endif
                u_reg = u_next;
                s_h[nxt][P_DIM + tid] = h_next;

  #if PLASTIC
                float psi;
                float rho_step;
                if (tid < N_MID) {
    #if TRACE_MODE == TRACE_STATE
                    psi = h_next;
    #else
                    psi = h_next - h_prev_j;
    #endif
                    rho_step = h_next;
                } else {
                    psi = 1.0f;
    #if ACT_MODE == ACT_BITANH
                    rho_step = h_next;
    #else
                    rho_step = (u_next > 0.0f) ? h_next : tanhf(u_next);
    #endif
                }
                if (tau == 0) {
                    rho_acc = rho_step;
                    float psi_d = psi * inv_d_reg;
                    if (psi_d != 0.0f) {
                        #pragma unroll
                        for (int r = 0; r < K_IN; ++r) {
    #if REG_MODE == 1
                            int src = (r & 1) ? (int)(pk6[r >> 1] >> 16) : (int)(pk6[r >> 1] & 0xFFFFu);
                            bool is_inh = (edge_flags & (1u << r)) != 0u;
    #else
                            unsigned int pk = (unsigned int)__ldg(&nb_pk_t[b_tbase + r * N_TIS]);
                            int src = (int)(pk & 0xFFFu);
                            bool is_inh = ((pk & 0x7000u) == (TYPE_INHIB << 12));
    #endif
    #if ACT_MODE == ACT_LIF
                            float pi = s_p_cur[src];
    #else
                            float pi = s_h_cur[src];
    #endif
                            float term = psi_d * pi;
                            if (is_inh) term = -term;
                            e[r] = e[r] * decay_e_j + term;
                        }
                    } else {
                        #pragma unroll
                        for (int r = 0; r < K_IN; ++r) {
                            e[r] = e[r] * decay_e_j;
                        }
                    }
                } else {
                    rho_acc += rho_step;
                    if (psi != 0.0f) {
                        float psi_d = psi * inv_d_reg;
                        #pragma unroll
                        for (int r = 0; r < K_IN; ++r) {
    #if REG_MODE == 1
                            int src = (r & 1) ? (int)(pk6[r >> 1] >> 16) : (int)(pk6[r >> 1] & 0xFFFFu);
                            bool is_inh = (edge_flags & (1u << r)) != 0u;
    #else
                            unsigned int pk = (unsigned int)__ldg(&nb_pk_t[b_tbase + r * N_TIS]);
                            int src = (int)(pk & 0xFFFu);
                            bool is_inh = ((pk & 0x7000u) == (TYPE_INHIB << 12));
    #endif
    #if ACT_MODE == ACT_LIF
                            float pi = s_p_cur[src];
    #else
                            float pi = s_h_cur[src];
    #endif
                            float term = psi_d * pi;
                            if (is_inh) term = -term;
                            e[r] = e[r] + term;
                        }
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
                float ps_n = s_om_lam_pre * s_p_sens[tid] + s_lam_pre * sv_n;
                s_p_sens[tid] = ps_n;
                s_p[nxt][tid] = ps_n;
  #endif
            }
            __syncthreads();
            buf = nxt;
        }

        if (tid == 0) {
            v2_commit_readout_t0(
                b, B, k, rec_k_base, s_ww, b_unit,
                r_hit, r_miss, s_r_off,
                s_lam_r,
                score_k_offset, score_is_2d,
                shuf_k_offset, shuf_b_stride,
                tgt_unit, rdy_unit, score_mask, shuf_r,
                s_u_m, s_d_m,
                s_r_bar, s_r_sum, s_score_sum,
                s_dead_sum, s_act_sum, s_delta, s_do_plast,
                rec_rew, rec_cm, rec_ht
            );
        }
        __syncthreads();

  #if PLASTIC
    #if PLAST_MODE == PLAST_HAND
        if (s_do_plast) {
            if (active) {
                bool is_mot = (tid >= N_MID);
      #if NO_ABL
                bool do_upd = true;
      #else
                bool do_upd = is_mot || ((flags & ABL_FREEZE_MID_PLAST) == 0);
      #endif
                if (do_upd) {
                    float L_j = is_mot ? (s_delta * s_d_m[tid - N_MID]) : s_delta;
                    float rho_bar = rho_acc * inv_d_reg;
                    float w_dec = 1.0f - lam_w_j * (rho_bar * rho_bar);
      #if REG_MODE == 2
                    int b_tbase = b * K_IN * N_TIS + tid;
      #endif
                    #pragma unroll
                    for (int r = 0; r < K_IN; ++r) {
                        float er = e[r];
                        float w_new = (L_j != 0.0f && er != 0.0f)
                            ? (w_dec * w[r] + eta_w_j * tanhf(L_j * er))
                            : (w_dec * w[r]);
      #if REG_MODE == 1
                        if (edge_flags & (1u << (16 + r))) {
                            w_new = fmaxf(0.0f, w_new);
                        }
      #else
                        unsigned int pk = (unsigned int)__ldg(&nb_pk_t[b_tbase + r * N_TIS]);
                        unsigned int knd = (pk >> 12) & 0x7u;
                        if (knd == TYPE_EXC || knd == TYPE_INHIB) {
                            w_new = fmaxf(0.0f, w_new);
                        }
      #endif
                        w[r] = w_new;
                    }
                }
            }
        }
    #else
        // PLAST_MLP: runs on EVERY outer tick `k` (L=0 on non-ready/dead-motor ticks)
        if (active) {
            bool is_mot = (tid >= N_MID);
      #if NO_ABL
            bool do_upd = true;
      #else
            bool do_upd = is_mot || ((flags & ABL_FREEZE_MID_PLAST) == 0);
      #endif
            if (do_upd) {
                bool has_L = (s_delta != 0.0f);
                float L_j = has_L ? (is_mot ? (s_delta * s_d_m[tid - N_MID]) : s_delta) : 0.0f;
                float rho_bar = rho_acc * inv_d_reg;
                float rho_sq = rho_bar * rho_bar;
                const float* my_w1_pl = s_w1_pl + pl_id_j * 16;
                const float* my_w2_pl = s_w2_pl + pl_id_j * 4;
      #if REG_MODE == 2
                int b_tbase = b * K_IN * N_TIS + tid;
      #endif
                #pragma unroll
                for (int r = 0; r < K_IN; ++r) {
                    float er = e[r];
                    float wr = w[r];
                    if (er == 0.0f && (rho_sq == 0.0f || wr == 0.0f)) continue;
                    float y = v2_eval_fplast(er, wr, L_j, rho_sq, has_L, my_w1_pl, my_w2_pl);
                    float w_new = (y != 0.0f) ? (wr + eta_w_j * tanhf(y)) : wr;
      #if REG_MODE == 1
                    if (edge_flags & (1u << (16 + r))) {
                        w_new = fmaxf(0.0f, w_new);
                    }
      #else
                    unsigned int pk = (unsigned int)__ldg(&nb_pk_t[b_tbase + r * N_TIS]);
                    unsigned int knd = (pk >> 12) & 0x7u;
                    if (knd == TYPE_EXC || knd == TYPE_INHIB) {
                        w_new = fmaxf(0.0f, w_new);
                    }
      #endif
                    w[r] = w_new;
                }
            }
        }
    #endif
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
    // REG_MODE == 0: Dynamic large-brain stride path (`N_TIS > 1024`),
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
            float ps0 = s_om_lam_pre * s_p_sens[tid] + s_lam_pre * sv0;
            s_p_sens[tid] = ps0;
            s_p[buf][tid] = ps0;
  #endif
        }
        __syncthreads();

  #if PLASTIC
        float rho_acc_arr[MAX_ITERS];
        #pragma unroll
        for (int it = 0; it < MAX_ITERS; ++it) rho_acc_arr[it] = 0.0f;
  #endif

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
  #if PLASTIC && (TRACE_MODE == TRACE_DIFF)
                    float h_prev_j = s_h_cur[P_DIM + j];
  #endif
  #if ACT_MODE == ACT_LIF
                    float p_prev_j = s_p_cur[P_DIM + j];
  #endif
                    float z_pos = 0.0f;
                    float z_inh = 0.0f;
                    #pragma unroll
                    for (int r = 0; r < K_IN; ++r) {
                        int eo = b_edge_base + r * N_TIS + j;
                        unsigned int pk = (unsigned int)__ldg(&nb_pk_t[eo]);
                        int src = (int)(pk & 0xFFFu);
                        float m_wh = g_W_t[eo] * s_h_cur[src];
                        if ((pk & 0x7000u) == (TYPE_INHIB << 12)) {
                            z_inh += m_wh;
                        } else {
                            z_pos += m_wh;
                        }
                    }
  #if NO_ABL
                    float z_drv = z_pos - z_inh;
  #else
                    float z_drv = ((flags & ABL_INHIB) == 0) ? (z_pos - z_inh) : z_pos;
  #endif

                    float4 p4 = __ldg(&n_p4_f4[bj]);
                    float decay_u_j = 1.0f - p4.x;
                    float u_pre = decay_u_j * g_u[bj] + z_drv;
                    float u_next;
                    float h_next;
  #if ACT_MODE == ACT_BITANH
                    u_next = u_pre;
                    h_next = tanhf(u_next);
  #elif ACT_MODE == ACT_POSTANH
                    u_next = u_pre;
                    h_next = (u_next > 0.0f) ? tanhf(u_next) : 0.0f;
  #else
                    float p_next;
                    if (j < N_MID) {
                        h_next = (u_pre > 1.0f) ? 1.0f : 0.0f;
                        u_next = (h_next > 0.5f) ? 0.0f : u_pre;
                        p_next = s_om_lam_pre * p_prev_j + s_lam_pre * h_next;
                    } else {
                        u_next = u_pre;
                        h_next = (u_next > 0.0f) ? tanhf(u_next) : 0.0f;
                        p_next = h_next;
                    }
                    s_p[nxt][P_DIM + j] = p_next;
  #endif
                    g_u[bj] = u_next;
                    s_h[nxt][P_DIM + j] = h_next;

  #if PLASTIC
                    float psi;
                    float rho_step;
                    if (j < N_MID) {
    #if TRACE_MODE == TRACE_STATE
                        psi = h_next;
    #else
                        psi = h_next - h_prev_j;
    #endif
                        rho_step = h_next;
                    } else {
                        psi = 1.0f;
    #if ACT_MODE == ACT_BITANH
                        rho_step = h_next;
    #else
                        rho_step = (u_next > 0.0f) ? h_next : tanhf(u_next);
    #endif
                    }
                    if (tau == 0) {
                        rho_acc_arr[it] = rho_step;
                        float decay_e_j = 1.0f - p4.z;
                        float psi_d = psi * inv_d_reg;
                        if (psi_d != 0.0f) {
                            #pragma unroll
                            for (int r = 0; r < K_IN; ++r) {
                                int eo = b_edge_base + r * N_TIS + j;
                                unsigned int pk = (unsigned int)__ldg(&nb_pk_t[eo]);
                                int src = (int)(pk & 0xFFFu);
                                bool is_inh = ((pk & 0x7000u) == (TYPE_INHIB << 12));
    #if ACT_MODE == ACT_LIF
                                float pi = s_p_cur[src];
    #else
                                float pi = s_h_cur[src];
    #endif
                                float term = psi_d * pi;
                                if (is_inh) term = -term;
                                g_e_t[eo] = g_e_t[eo] * decay_e_j + term;
                            }
                        } else {
                            #pragma unroll
                            for (int r = 0; r < K_IN; ++r) {
                                int eo = b_edge_base + r * N_TIS + j;
                                g_e_t[eo] = g_e_t[eo] * decay_e_j;
                            }
                        }
                    } else {
                        rho_acc_arr[it] += rho_step;
                        if (psi != 0.0f) {
                            float psi_d = psi * inv_d_reg;
                            #pragma unroll
                            for (int r = 0; r < K_IN; ++r) {
                                int eo = b_edge_base + r * N_TIS + j;
                                unsigned int pk = (unsigned int)__ldg(&nb_pk_t[eo]);
                                int src = (int)(pk & 0xFFFu);
                                bool is_inh = ((pk & 0x7000u) == (TYPE_INHIB << 12));
    #if ACT_MODE == ACT_LIF
                                float pi = s_p_cur[src];
    #else
                                float pi = s_h_cur[src];
    #endif
                                float term = psi_d * pi;
                                if (is_inh) term = -term;
                                g_e_t[eo] = g_e_t[eo] + term;
                            }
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
                float ps_n = s_om_lam_pre * s_p_sens[tid] + s_lam_pre * sv_n;
                s_p_sens[tid] = ps_n;
                s_p[nxt][tid] = ps_n;
  #endif
            }
            __syncthreads();
            buf = nxt;
        }

        if (tid == 0) {
            v2_commit_readout_t0(
                b, B, k, rec_k_base, s_ww, b_unit,
                r_hit, r_miss, s_r_off,
                s_lam_r,
                score_k_offset, score_is_2d,
                shuf_k_offset, shuf_b_stride,
                tgt_unit, rdy_unit, score_mask, shuf_r,
                s_u_m, s_d_m,
                s_r_bar, s_r_sum, s_score_sum,
                s_dead_sum, s_act_sum, s_delta, s_do_plast,
                rec_rew, rec_cm, rec_ht
            );
        }
        __syncthreads();

  #if PLASTIC
    #if PLAST_MODE == PLAST_HAND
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
                        float4 p4 = __ldg(&n_p4_f4[bj]);
                        float L_j = is_mot ? (s_delta * s_d_m[j - N_MID]) : s_delta;
                        float rho_bar = rho_acc_arr[it] * inv_d_reg;
                        float w_dec = 1.0f - p4.w * (rho_bar * rho_bar);
                        float eta_j = p4.y;
                        #pragma unroll
                        for (int r = 0; r < K_IN; ++r) {
                            int eo = b_edge_base + r * N_TIS + j;
                            unsigned int pk = (unsigned int)__ldg(&nb_pk_t[eo]);
                            unsigned int knd = (pk >> 12) & 0x7u;
                            float er = g_e_t[eo];
                            float wr = g_W_t[eo];
                            float w_new = (L_j != 0.0f && er != 0.0f)
                                ? (w_dec * wr + eta_j * tanhf(L_j * er))
                                : (w_dec * wr);
                            if (knd == TYPE_EXC || knd == TYPE_INHIB) {
                                w_new = fmaxf(0.0f, w_new);
                            }
                            g_W_t[eo] = w_new;
                        }
                    }
                }
            }
        }
    #else
        // PLAST_MLP: runs on EVERY outer tick `k`
        {
            bool has_L = (s_delta != 0.0f);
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
                        float eta_j = __ldg(&n_p4[bj * 4 + 1]);
                        float L_j = has_L ? (is_mot ? (s_delta * s_d_m[j - N_MID]) : s_delta) : 0.0f;
                        float rho_bar = rho_acc_arr[it] * inv_d_reg;
                        float rho_sq = rho_bar * rho_bar;
                        int pl_id = is_mot ? 2 : ((g_node_type != nullptr && __ldg(&g_node_type[bj]) == TYPE_INHIB) ? 1 : 0);
                        const float* my_w1_pl = s_w1_pl + pl_id * 16;
                        const float* my_w2_pl = s_w2_pl + pl_id * 4;
                        #pragma unroll
                        for (int r = 0; r < K_IN; ++r) {
                            int eo = b_edge_base + r * N_TIS + j;
                            float er = g_e_t[eo];
                            if (er == 0.0f && rho_sq == 0.0f) continue;
                            float wr = g_W_t[eo];
                            if (er == 0.0f && wr == 0.0f) continue;
                            float y = v2_eval_fplast(er, wr, L_j, rho_sq, has_L, my_w1_pl, my_w2_pl);
                            float w_new = (y != 0.0f) ? (wr + eta_j * tanhf(y)) : wr;
                            unsigned int pk = (unsigned int)__ldg(&nb_pk_t[eo]);
                            unsigned int knd = (pk >> 12) & 0x7u;
                            if (knd == TYPE_EXC || knd == TYPE_INHIB) {
                                w_new = fmaxf(0.0f, w_new);
                            }
                            g_W_t[eo] = w_new;
                        }
                    }
                }
            }
        }
    #endif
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
# Compilation, Atomic Disk Cache & Zero-Spill Enforcement (Rollout)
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
    # Ordered fallbacks ensure 0 B spill across both sm_89 (CUDA 12) and sm_120 (Blackwell CUDA 13),
    # keeping `max_iters=2` at `bt=640` (96 reg budget vs 80 at `bt=768`) whenever `nt <= 1280`.
    attempts: list[tuple[int, int, int, int]] = []
    for bt in (768, 640, 512, 384):
        max_iters = max(2, (nt + bt - 1) // bt)
        if max_iters <= 6:
            attempts.append((bt, 0, max_iters, 1))
    if not attempts:
        bt = 1024
        attempts.append((bt, 0, max(2, (nt + bt - 1) // bt), 1))
    return attempts


def _compile_single_variant(
    *,
    n_mid: int,
    act_mode: int,
    trace_mode: int,
    plast_mode: int,
    plastic: bool,
    reg_mode: int,
    block_threads: int,
    min_blks_per_sm: int,
    max_iters: int,
    no_abl: bool = False,
    props: Any,
    nvrtc: ctypes.CDLL,
    nvcuda: ctypes.CDLL,
    nvrtc_name: str,
) -> tuple[ctypes.c_void_p, ctypes.c_void_p, dict[str, Any]]:
    maj, min_ = int(props.major), int(props.minor)
    src = build_v2_cuda_source(
        n_mid=n_mid,
        act_mode=act_mode,
        trace_mode=trace_mode,
        plast_mode=plast_mode,
        plastic=plastic,
        reg_mode=reg_mode,
        block_threads=block_threads,
        min_blks_per_sm=min_blks_per_sm,
        max_iters=max_iters,
        no_abl=no_abl,
    )
    cuda_ver = str(torch.version.cuda or "unknown")
    digest = hashlib.sha256(
        f"{_KERNEL_VERSION_TAG}|{nvrtc_name}|{cuda_ver}|sm_{maj}{min_}|flags=--fmad=false|"
        f"nm={n_mid}|am={act_mode}|tm={trace_mode}|pm={plast_mode}|pl={int(plastic)}|"
        f"na={int(no_abl)}|rm={reg_mode}|bt={block_threads}|mb={min_blks_per_sm}|mi={max_iters}|{src}".encode("utf-8")
    ).hexdigest()[:32]

    raw_bytes, used_ext = _compile_nvrtc_image(
        src=src,
        cu_name=b"celltype_v2.cu",
        cache_prefix="v2ct",
        digest=digest,
        maj=maj,
        min_=min_,
        nvrtc=nvrtc,
        err_ctx=(
            f"v2_rollout_chunk(nm={n_mid},am={act_mode},tm={trace_mode},pm={plast_mode},"
            f"pl={int(plastic)},na={int(no_abl)},rm={reg_mode},bt={block_threads})"
        ),
    )

    img = ctypes.create_string_buffer(raw_bytes, len(raw_bytes))
    mod = ctypes.c_void_p()
    fn = ctypes.c_void_p()
    rc = nvcuda.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(img, ctypes.c_void_p))
    if rc != 0:
        raise RuntimeError(f"cuModuleLoadData(v2_rollout_chunk) failed with rc={rc}")
    rc = nvcuda.cuModuleGetFunction(ctypes.byref(fn), mod, b"v2_rollout_chunk")
    if rc != 0:
        raise RuntimeError(f"cuModuleGetFunction(v2_rollout_chunk) failed with rc={rc}")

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
        "kernel": "v2_rollout_chunk",
        "arch": f"sm_{maj}{min_}",
        "image_kind": used_ext.lstrip("."),
        "n_mid": int(n_mid),
        "n_tis": int(n_mid) + A_PORTS,
        "n_src": P_DIM + int(n_mid) + A_PORTS,
        "act_mode": int(act_mode),
        "trace_mode": int(trace_mode),
        "plast_mode": int(plast_mode),
        "plastic": bool(plastic),
        "no_abl": bool(no_abl),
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


def _get_or_compile_v2_kernel(
    *,
    n_mid: int,
    act_mode: int,
    trace_mode: int,
    plast_mode: int,
    plastic: bool,
    no_abl: bool = False,
    device: torch.device,
) -> tuple[ctypes.c_void_p, ctypes.c_void_p, dict[str, Any]]:
    dev_idx = 0 if device.index is None else int(device.index)
    props = torch.cuda.get_device_properties(dev_idx)
    maj, min_ = int(props.major), int(props.minor)
    nm = int(n_mid)
    am = normalize_act_mode(act_mode)
    pl = bool(plastic)
    # When plastic=False, both trace_mode and plast_mode are dead code; fold to canonical (0, 0)
    tm = normalize_trace_mode(trace_mode) if pl else TRACE_STATE
    pm = normalize_plast_mode(plast_mode) if pl else PLAST_HAND
    na = bool(no_abl)

    cache_key = (maj, min_, nm, am, tm, pm, int(pl), int(na))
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
            plast_mode=pm,
            plastic=pl,
            reg_mode=rm_try,
            block_threads=bt_try,
            min_blks_per_sm=mb_try,
            max_iters=mi_try,
            no_abl=na,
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
            f"Celltype V2 NVRTC kernel failed hard constraints (0 B spill, 0<regs<=255, >=1 blk/SM): {last_attrs}"
        )
    mod, fn, attrs = chosen
    if attrs["local_spill_bytes"] != 0:
        raise RuntimeError(f"Celltype V2 NVRTC local register spill forbidden: {attrs}")
    if not (0 < attrs["num_regs"] <= 255):
        raise RuntimeError(f"Celltype V2 NVRTC invalid num_regs: {attrs}")
    if attrs["active_blks_per_sm"] < 1:
        raise RuntimeError(f"Celltype V2 NVRTC zero active blocks/SM: {attrs}")

    _KERNEL_CACHE[cache_key] = (mod, fn, attrs)
    return mod, fn, attrs


def probe_v2_kernel_attrs(
    *,
    n_mid: int = 768,
    act_mode: int | str = ACT_POSTANH,
    trace_mode: int | str = TRACE_DIFF,
    plast_mode: int | str = PLAST_HAND,
    plastic: bool = True,
    no_abl: bool = False,
    gpu_profile: str = "auto",
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Compile (or fetch cached) Celltype V2 CUDA rollout kernel and return exact hardware attributes."""
    enforce_pure_fp32()
    am = normalize_act_mode(act_mode)
    tm = normalize_trace_mode(trace_mode)
    pm = normalize_plast_mode(plast_mode)
    dev = torch.device(device)
    _, _, attrs = _get_or_compile_v2_kernel(
        n_mid=int(n_mid),
        act_mode=am,
        trace_mode=tm,
        plast_mode=pm,
        plastic=bool(plastic),
        no_abl=bool(no_abl),
        device=dev,
    )
    out = dict(attrs)
    out["trace_mode_requested"] = int(tm)
    out["plast_mode_requested"] = int(pm)
    out["gpu_profile"] = v2_detect_gpu_profile(gpu_profile)
    return out


get_v2_kernel_attrs = probe_v2_kernel_attrs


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


def run_v2_rollout_cuda(
    *,
    nb_pk: torch.Tensor,
    W0: torch.Tensor | None = None,
    n_p4: torch.Tensor | None = None,
    g_d_ticks: torch.Tensor | None = None,
    g_lam_r: torch.Tensor | float = 0.05,
    g_lam_pre: torch.Tensor | float = 0.25,
    w1_pl: torch.Tensor | None = None,
    w2_pl: torch.Tensor | None = None,
    node_type: torch.Tensor | None = None,
    obs_unit: torch.Tensor | None = None,
    target_unit: torch.Tensor | None = None,
    ready_unit: torch.Tensor | None = None,
    phase_unit: torch.Tensor | None = None,
    score_mask: torch.Tensor | None = None,
    r_hit: float = 1.0,
    r_miss: float = -1.0,
    r_off: float | torch.Tensor = 0.0,
    act_mode: int | str = ACT_POSTANH,
    trace_mode: int | str = TRACE_DIFF,
    plast_mode: int | str = PLAST_HAND,
    ablate_flags: int = 0,
    shuffled_rewards: torch.Tensor | None = None,
    k_start: int = 0,
    k_end: int | None = None,
    chunk_trials: int | None = 0,
    gpu_profile: str = "auto",
    record_traces: bool = False,
    return_state: bool = False,
    state_bufs: dict[str, torch.Tensor] | None = None,
    # Optional compatibility aliases (W / x_seq / reward_tbl / ready_mask / phase_seq / world_idx / bool flags)
    W: torch.Tensor | None = None,
    x_seq: torch.Tensor | None = None,
    reward_tbl: torch.Tensor | None = None,
    ready_mask: torch.Tensor | None = None,
    phase_seq: torch.Tensor | None = None,
    world_idx: torch.Tensor | None = None,
    plastic: bool | None = None,
    omit_sensory: bool = False,
    omit_ctx: bool = False,
    omit_cue1: bool = False,
    freeze_mid_plast: bool = False,
    ablate_inhib: bool = False,
    input_mode: str | None = None,
    input_mode_id: int | None = None,
) -> dict[str, Any]:
    """Execute pure-FP32 Celltype Graph V2 rollout on CUDA via zero-spill NVRTC kernel.

    `W0` is never mutated in-place (unless explicitly aliased inside `state_bufs`).
    Supports dynamic `n_mid` (`192 / 384 / 768 / 1152`), all 3 activation modes
    (`BiTanh`, `PosTanh`, `LIF`), both eligibility traces (`state`, `diff`), both
    plasticity modes (`hand`, `mlp`), chunked rollouts with exact `p_src` persistence,
    `k_start`/`k_end` slicing, `state_bufs` continuation, and all 7-bit ablation flags.
    """
    enforce_pure_fp32()
    am = normalize_act_mode(act_mode)
    tm = normalize_trace_mode(trace_mode)
    pm = normalize_plast_mode(plast_mode)
    flags = pack_ablate_flags(
        ablate_flags,
        plastic=plastic,
        omit_sensory=omit_sensory,
        omit_ctx=omit_ctx,
        omit_cue1=omit_cue1,
        freeze_mid_plast=freeze_mid_plast,
        ablate_inhib=ablate_inhib,
        input_mode=input_mode,
        input_mode_id=input_mode_id,
    )
    eff_plastic = (flags & ABL_NO_PLAST) == 0

    w_in = W0 if W0 is not None else W
    if w_in is None:
        raise ValueError("run_v2_rollout_cuda requires W0 (or W).")
    if not w_in.is_cuda:
        raise ValueError("run_v2_rollout_cuda requires CUDA tensors.")
    dev = w_in.device

    if n_p4 is None or g_d_ticks is None:
        raise ValueError("run_v2_rollout_cuda requires n_p4 and g_d_ticks.")

    if nb_pk.ndim != 3 or int(nb_pk.shape[2]) != K_IN:
        raise ValueError(f"Expected nb_pk [B, N_tis, {K_IN}], got {tuple(nb_pk.shape)}")
    B, n_tis, _ = int(nb_pk.shape[0]), int(nb_pk.shape[1]), int(nb_pk.shape[2])
    n_mid = n_tis - A_PORTS
    if n_mid <= 0:
        raise ValueError(f"Invalid n_tis={n_tis} for A_PORTS={A_PORTS}")
    n_src = P_DIM + n_tis
    if tuple(w_in.shape) != (B, n_tis, K_IN):
        raise ValueError(f"Expected W0 {(B, n_tis, K_IN)}, got {tuple(w_in.shape)}")
    if tuple(n_p4.shape) != (B, n_tis, 4):
        raise ValueError(f"Expected n_p4 {(B, n_tis, 4)}, got {tuple(n_p4.shape)}")

    # Validate 3-type plasticity MLP tensors when PLAST_MLP & eff_plastic
    w1_pl_c: torch.Tensor | None = None
    w2_pl_c: torch.Tensor | None = None
    node_type_c: torch.Tensor | None = None
    if pm == PLAST_MLP and eff_plastic:
        if w1_pl is None or w2_pl is None or node_type is None:
            raise ValueError(
                "run_v2_rollout_cuda with plast_mode=PLAST_MLP requires "
                "w1_pl (B,3,4,4)|(B,48), w2_pl (B,3,4)|(B,12), and node_type (B,N_tis)."
            )
        w1_t = w1_pl.to(device=dev, dtype=torch.float32)
        if tuple(w1_t.shape) == (B, N_PLAST_TYPES, 4, 4):
            w1_t = w1_t.reshape(B, N_PLAST_TYPES * 16)
        elif tuple(w1_t.shape) != (B, N_PLAST_TYPES * 16):
            raise ValueError(
                f"Expected w1_pl shape {(B, N_PLAST_TYPES, 4, 4)} or {(B, N_PLAST_TYPES * 16)}, got {tuple(w1_pl.shape)}"
            )
        w2_t = w2_pl.to(device=dev, dtype=torch.float32)
        if tuple(w2_t.shape) == (B, N_PLAST_TYPES, 4):
            w2_t = w2_t.reshape(B, N_PLAST_TYPES * 4)
        elif tuple(w2_t.shape) != (B, N_PLAST_TYPES * 4):
            raise ValueError(
                f"Expected w2_pl shape {(B, N_PLAST_TYPES, 4)} or {(B, N_PLAST_TYPES * 4)}, got {tuple(w2_pl.shape)}"
            )
        if tuple(node_type.shape) != (B, n_tis):
            raise ValueError(f"Expected node_type shape {(B, n_tis)}, got {tuple(node_type.shape)}")
        w1_pl_c = w1_t.contiguous()
        w2_pl_c = w2_t.contiguous()
        node_type_c = node_type.to(device=dev, dtype=torch.uint8).contiguous()

    # Stream tensor resolution: zero-copy V10BStream canonical layout OR (W, K, ...) adapter
    used_wk_layout = False
    if obs_unit is None:
        if x_seq is None or reward_tbl is None or ready_mask is None:
            raise ValueError("Provide either (obs_unit, target_unit, ready_unit) or (x_seq, reward_tbl, ready_mask).")
        used_wk_layout = True
        obs_unit = x_seq.transpose(0, 1).contiguous()           # (K, W, 16)
        ready_unit = ready_mask.transpose(0, 1).contiguous()    # (K, W)
        target_unit = reward_tbl.argmax(dim=-1).transpose(0, 1).contiguous().to(torch.int32)
        if phase_unit is None and phase_seq is not None:
            phase_unit = phase_seq.transpose(0, 1).contiguous()
        rdy_b = ready_mask.to(dtype=torch.bool)
        if bool(rdy_b.any().item()):
            rt_rdy = reward_tbl[rdy_b]
            r_hit = float(rt_rdy.max().item())
            r_miss = float(rt_rdy.min().item())
    if target_unit is None or ready_unit is None:
        raise ValueError("run_v2_rollout_cuda requires target_unit and ready_unit.")
    if obs_unit.ndim != 3 or int(obs_unit.shape[2]) != P_DIM:
        raise ValueError(f"Expected obs_unit [K, B_unit, {P_DIM}], got {tuple(obs_unit.shape)}")

    k_tot, b_unit = int(obs_unit.shape[0]), int(obs_unit.shape[1])
    ks = int(k_start)
    ke = k_tot if k_end is None else int(k_end)
    if ks < 0 or ke < ks or ke > k_tot:
        raise ValueError(f"Invalid tick slice k_start={ks}, k_end={ke} for k_tot={k_tot}")
    k_len = ke - ks

    r_off_vec: torch.Tensor | None = None
    r_off_scalar: float = 0.0
    if isinstance(r_off, torch.Tensor):
        r_off_vec = _as_batch_vec_f32(r_off, B, dev, "r_off")
    else:
        r_off_scalar = float(r_off)

    # Prepare state buffers (preserving & updating `state_bufs` in-place when provided)
    def _state_or_zero(key: str, shape: tuple[int, ...], fill: float = 0.0) -> torch.Tensor:
        if state_bufs is not None and key in state_bufs:
            return state_bufs[key].to(device=dev, dtype=torch.float32).contiguous()
        if fill == 0.0:
            return torch.zeros(shape, dtype=torch.float32, device=dev)
        return torch.full(shape, float(fill), dtype=torch.float32, device=dev)

    g_h = _state_or_zero("h", (B, n_tis))
    g_u = _state_or_zero("u", (B, n_tis))
    if state_bufs is not None and "r_bar" in state_bufs:
        g_r_bar = state_bufs["r_bar"].to(device=dev, dtype=torch.float32).contiguous()
    elif r_off_vec is not None:
        g_r_bar = r_off_vec.clone()
    else:
        g_r_bar = torch.full((B,), r_off_scalar, dtype=torch.float32, device=dev)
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
        W_src = (
            state_bufs["W"].to(device=dev, dtype=torch.float32)
            if (state_bufs is not None and "W" in state_bufs)
            else w_in.to(device=dev, dtype=torch.float32).clone()
        )
        e_src = (
            state_bufs["e"].to(device=dev, dtype=torch.float32)
            if (state_bufs is not None and "e" in state_bufs)
            else torch.zeros((B, n_tis, K_IN), dtype=torch.float32, device=dev)
        )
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
                "p_src": (
                    g_p_src
                    if g_p_src is not None
                    else torch.cat([torch.zeros((B, P_DIM), dtype=torch.float32, device=dev), g_h], dim=1)
                ),
                "r_bar": g_r_bar,
            })
        return out

    # Prepare contiguous typed inputs
    nb_pk_i32 = nb_pk.to(device=dev, dtype=torch.int32).contiguous()
    n_p4_c = n_p4.to(device=dev, dtype=torch.float32).contiguous()
    d_ticks_c = g_d_ticks.to(device=dev, dtype=torch.int32).contiguous()
    lam_r_c = _as_batch_vec_f32(g_lam_r, B, dev, "g_lam_r")
    lam_pre_c = _as_batch_vec_f32(g_lam_pre, B, dev, "g_lam_pre")
    world_idx_c = world_idx.to(device=dev, dtype=torch.int32).contiguous() if world_idx is not None else None

    obs_c = obs_unit.to(device=dev, dtype=torch.float32).contiguous()
    tgt_c = target_unit.to(device=dev, dtype=torch.int32).contiguous()
    rdy_c = ready_unit.to(device=dev, dtype=torch.uint8).contiguous()
    ph_c = phase_unit.to(device=dev, dtype=torch.int8).contiguous() if phase_unit is not None else None

    mask_c = None
    score_k_offset = 0
    score_is_2d = 0
    if score_mask is not None:
        sm_t = score_mask.to(device=dev, dtype=torch.uint8)
        if sm_t.ndim == 2:
            if used_wk_layout and int(sm_t.shape[0]) == b_unit and int(sm_t.shape[1]) in (k_tot, k_len):
                sm_t = sm_t.transpose(0, 1).contiguous()
            else:
                sm_t = sm_t.contiguous()
            if int(sm_t.shape[1]) != b_unit:
                raise ValueError(f"2D score_mask shape {tuple(sm_t.shape)} incompatible with b_unit={b_unit}")
            score_is_2d = 1
            mask_c = sm_t
        elif sm_t.ndim == 1:
            mask_c = sm_t.contiguous()
        else:
            raise ValueError(f"Unsupported score_mask ndim={sm_t.ndim}")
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
    _, fn, attrs = _get_or_compile_v2_kernel(
        n_mid=n_mid,
        act_mode=am,
        trace_mode=tm,
        plast_mode=pm,
        plastic=eff_plastic,
        no_abl=eff_no_abl,
        device=dev,
    )
    reg_mode = int(attrs["reg_mode"])
    bt = int(attrs["block_threads"])

    W_init = state_bufs["W"] if (state_bufs is not None and "W" in state_bufs) else w_in
    e_init = state_bufs["e"] if (state_bufs is not None and "e" in state_bufs) else None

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
        c_trials = suggest_v2_chunk_trials(
            max_d, gpu_profile=gpu_profile, total_ticks=k_len, b_size=B, n_mid=n_mid, act_mode=am, plast_mode=pm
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
    c_roff = ctypes.c_float(float(r_off_scalar))
    c_sc_off = ctypes.c_int(score_k_offset)
    c_sc_2d = ctypes.c_int(score_is_2d)
    c_sh_off = ctypes.c_int(shuf_k_offset)
    c_sstride = ctypes.c_int(shuf_b_stride)

    p_widx = _ptr(world_idx_c)
    p_roff = _ptr(r_off_vec)
    p_dt = _ptr(d_ticks_c)
    p_lr = _ptr(lam_r_c)
    p_lp = _ptr(lam_pre_c)
    p_w1pl = _ptr(w1_pl_c)
    p_w2pl = _ptr(w2_pl_c)
    p_nt = _ptr(node_type_c)
    p_obs = _ptr(obs_c)
    p_tgt = _ptr(tgt_c)
    p_rdy = _ptr(rdy_c)
    p_ph = _ptr(ph_c)
    p_msk = _ptr(mask_c)
    p_shuf = _ptr(shuf_c)
    p_nb = _ptr(nb_arg)
    p_W = _ptr(W_work)
    p_e = _ptr(e_work)
    p_np4 = _ptr(n_p4_c)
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
            c_sc_off, c_sc_2d, c_sh_off, c_sstride,
            p_widx, p_roff,
            p_dt, p_lr, p_lp,
            p_w1pl, p_w2pl, p_nt,
            p_obs, p_tgt, p_rdy, p_ph, p_msk, p_shuf,
            p_nb, p_W, p_e,
            p_np4,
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
                f"cuLaunchKernel(v2_rollout_chunk) failed with rc={rc} "
                f"(k={k0}..{k1}, B={B}, n_mid={n_mid}, act={am}, trace={tm}, plast={pm}, bt={bt})"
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
# Zero-Spill Fused NVRTC Development Kernel (32-NN + Single f_wire + Top-12)
# ---------------------------------------------------------------------------

def build_v2_dev_wire_cuda_source(*, block_threads: int = 256, min_blks_per_sm: int = 2) -> str:
    """Build pure-FP32 warp-per-node fused development kernel:
    exact 32-NN (bitonic warp merge + fast ordered insertion, 0 self-loops, 0 S->M shortcuts) +
    single `f_wire (10 -> 5(tanh) -> 2)` + exact Top-12 selection.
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
#define DEV_WIRE_HID      5
#define DEV_WIRE_IN       10

__device__ __forceinline__ bool v2_pair_lt(float d_a, int i_a, float d_b, int i_b) {{
    return (d_a < d_b) || (d_a == d_b && i_a < i_b);
}}

__device__ __forceinline__ void v2_warp_cmp_dist(float& d, int& idx, int stride, bool want_min) {{
    float od = __shfl_xor_sync(0xFFFFFFFFu, d, stride);
    int oi = __shfl_xor_sync(0xFFFFFFFFu, idx, stride);
    bool take_other = want_min ? v2_pair_lt(od, oi, d, idx) : v2_pair_lt(d, idx, od, oi);
    if (take_other) {{
        d = od;
        idx = oi;
    }}
}}

__device__ __forceinline__ void v2_warp_bitonic_sort_dist32(float& d, int& idx, int lane, bool desc_all) {{
    {{
        bool asc = ((lane & 2) == 0) ^ desc_all;
        v2_warp_cmp_dist(d, idx, 1, ((lane & 1) == 0) == asc);
    }}
    {{
        bool asc = ((lane & 4) == 0) ^ desc_all;
        v2_warp_cmp_dist(d, idx, 2, ((lane & 2) == 0) == asc);
        v2_warp_cmp_dist(d, idx, 1, ((lane & 1) == 0) == asc);
    }}
    {{
        bool asc = ((lane & 8) == 0) ^ desc_all;
        v2_warp_cmp_dist(d, idx, 4, ((lane & 4) == 0) == asc);
        v2_warp_cmp_dist(d, idx, 2, ((lane & 2) == 0) == asc);
        v2_warp_cmp_dist(d, idx, 1, ((lane & 1) == 0) == asc);
    }}
    {{
        bool asc = ((lane & 16) == 0) ^ desc_all;
        v2_warp_cmp_dist(d, idx, 8, ((lane & 8) == 0) == asc);
        v2_warp_cmp_dist(d, idx, 4, ((lane & 4) == 0) == asc);
        v2_warp_cmp_dist(d, idx, 2, ((lane & 2) == 0) == asc);
        v2_warp_cmp_dist(d, idx, 1, ((lane & 1) == 0) == asc);
    }}
    {{
        bool asc = !desc_all;
        v2_warp_cmp_dist(d, idx, 16, ((lane & 16) == 0) == asc);
        v2_warp_cmp_dist(d, idx, 8,  ((lane & 8)  == 0) == asc);
        v2_warp_cmp_dist(d, idx, 4,  ((lane & 4)  == 0) == asc);
        v2_warp_cmp_dist(d, idx, 2,  ((lane & 2)  == 0) == asc);
        v2_warp_cmp_dist(d, idx, 1,  ((lane & 1)  == 0) == asc);
    }}
}}

__device__ __forceinline__ void v2_warp_bitonic_merge_dist32_asc(float& d, int& idx, int lane) {{
    v2_warp_cmp_dist(d, idx, 16, (lane & 16) == 0);
    v2_warp_cmp_dist(d, idx, 8,  (lane & 8)  == 0);
    v2_warp_cmp_dist(d, idx, 4,  (lane & 4)  == 0);
    v2_warp_cmp_dist(d, idx, 2,  (lane & 2)  == 0);
    v2_warp_cmp_dist(d, idx, 1,  (lane & 1)  == 0);
}}

__device__ __forceinline__ bool v2_score_better(float s_a, int l_a, float s_b, int l_b) {{
    return (s_a > s_b) || (s_a == s_b && l_a < l_b);
}}

__device__ __forceinline__ void v2_warp_cmp_score(float& sc, int& ln, int stride, bool want_better) {{
    float os = __shfl_xor_sync(0xFFFFFFFFu, sc, stride);
    int ol = __shfl_xor_sync(0xFFFFFFFFu, ln, stride);
    bool take_other = want_better ? v2_score_better(os, ol, sc, ln) : v2_score_better(sc, ln, os, ol);
    if (take_other) {{
        sc = os;
        ln = ol;
    }}
}}

__device__ __forceinline__ void v2_warp_bitonic_sort_score32(float& sc, int& ln, int lane) {{
    {{
        bool asc = ((lane & 2) == 0);
        v2_warp_cmp_score(sc, ln, 1, ((lane & 1) == 0) == asc);
    }}
    {{
        bool asc = ((lane & 4) == 0);
        v2_warp_cmp_score(sc, ln, 2, ((lane & 2) == 0) == asc);
        v2_warp_cmp_score(sc, ln, 1, ((lane & 1) == 0) == asc);
    }}
    {{
        bool asc = ((lane & 8) == 0);
        v2_warp_cmp_score(sc, ln, 4, ((lane & 4) == 0) == asc);
        v2_warp_cmp_score(sc, ln, 2, ((lane & 2) == 0) == asc);
        v2_warp_cmp_score(sc, ln, 1, ((lane & 1) == 0) == asc);
    }}
    {{
        bool asc = ((lane & 16) == 0);
        v2_warp_cmp_score(sc, ln, 8, ((lane & 8) == 0) == asc);
        v2_warp_cmp_score(sc, ln, 4, ((lane & 4) == 0) == asc);
        v2_warp_cmp_score(sc, ln, 2, ((lane & 2) == 0) == asc);
        v2_warp_cmp_score(sc, ln, 1, ((lane & 1) == 0) == asc);
    }}
    {{
        v2_warp_cmp_score(sc, ln, 16, (lane & 16) == 0);
        v2_warp_cmp_score(sc, ln, 8,  (lane & 8)  == 0);
        v2_warp_cmp_score(sc, ln, 4,  (lane & 4)  == 0);
        v2_warp_cmp_score(sc, ln, 2,  (lane & 2)  == 0);
        v2_warp_cmp_score(sc, ln, 1,  (lane & 1)  == 0);
    }}
}}

extern "C" __global__ void __launch_bounds__(DEV_BLOCK_THREADS, DEV_MIN_BLKS_SM) v2_develop_wire_fused(
    int B,
    int n_mid,
    int dev_flags,
    const float* __restrict__ pos_src,
    const float* __restrict__ z_emb,
    const float* __restrict__ gamma_d_b,
    const float* __restrict__ wire_w1,
    const float* __restrict__ wire_b1,
    const float* __restrict__ wire_w2_a,
    const float* __restrict__ wire_w2_mu,
    const float* __restrict__ wire_b2,
    int* __restrict__ top_src_out,
    float* __restrict__ top_mu_out
) {{
    int b = (int)blockIdx.x;
    if (b >= B) return;
    int tid = (int)threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    int n_tis = n_mid + DEV_A_PORTS;
    int n_src = DEV_P_DIM + n_tis;

    extern __shared__ float smem[];
    float* s_px    = smem;
    float* s_py    = s_px + n_src;
    float* s_pz    = s_py + n_src;
    float* s_zx    = s_pz + n_src;
    float* s_zy    = s_zx + n_src;
    float* s_zz    = s_zy + n_src;
    float* s_w1    = s_zz + n_src;  // 50 floats [5, 10]
    float* s_b1    = s_w1 + 50;     // 5 floats
    float* s_w2_a  = s_b1 + 5;      // 5 floats
    float* s_w2_mu = s_w2_a + 5;    // 5 floats
    float* s_b2    = s_w2_mu + 5;   // 2 floats

    const float* bp = pos_src + (size_t)b * (size_t)n_src * 3u;
    const float* bz = z_emb   + (size_t)b * (size_t)n_src * 3u;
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
        const float* bw1   = wire_w1    + (size_t)b * 50u;
        const float* bb1   = wire_b1    + (size_t)b * 5u;
        const float* bw2a  = wire_w2_a  + (size_t)b * 5u;
        const float* bw2mu = wire_w2_mu + (size_t)b * 5u;
        const float* bb2   = wire_b2    + (size_t)b * 2u;
        if (tid < 50) {{
            s_w1[tid] = __ldg(&bw1[tid]);
        }}
        if (tid < 5) {{
            s_b1[tid] = __ldg(&bb1[tid]);
            s_w2_a[tid] = __ldg(&bw2a[tid]);
            s_w2_mu[tid] = __ldg(&bw2mu[tid]);
        }}
        if (tid < 2) {{
            s_b2[tid] = __ldg(&bb2[tid]);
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
                cand_d2 = (dx * dx + dy * dy) + dz * dz;
                cand_i = src;
            }}
            if (base == 0) {{
                v2_warp_bitonic_sort_dist32(cand_d2, cand_i, lane, false);
                best_d2 = cand_d2;
                best_i = cand_i;
            }} else {{
                float cut_d2 = __shfl_sync(0xFFFFFFFFu, best_d2, 31);
                int cut_i = __shfl_sync(0xFFFFFFFFu, best_i, 31);
                bool beats = v2_pair_lt(cand_d2, cand_i, cut_d2, cut_i);
                unsigned int bmask = __ballot_sync(0xFFFFFFFFu, beats);
                if (bmask != 0u) {{
                    int k_new = __popc(bmask);
                    if (k_new <= 6) {{
                        while (bmask != 0u) {{
                            int sl = __ffs((int)bmask) - 1;
                            bmask &= (bmask - 1u);
                            float wd = __shfl_sync(0xFFFFFFFFu, cand_d2, sl);
                            int wi = __shfl_sync(0xFFFFFFFFu, cand_i, sl);
                            unsigned int gt_m = __ballot_sync(0xFFFFFFFFu, v2_pair_lt(wd, wi, best_d2, best_i));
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
                        v2_warp_bitonic_sort_dist32(cand_d2, cand_i, lane, true);
                        if (v2_pair_lt(cand_d2, cand_i, best_d2, best_i)) {{
                            best_d2 = cand_d2;
                            best_i = cand_i;
                        }}
                        v2_warp_bitonic_merge_dist32_asc(best_d2, best_i, lane);
                    }}
                }}
            }}
        }}

        size_t out_base = ((size_t)b * (size_t)n_tis + (size_t)j) * (size_t)DEV_K_IN;
        if (euclid_topo && zero_birth_mu) {{
            if (lane < DEV_K_IN) {{
                top_src_out[out_base + (size_t)lane] = best_i;
                top_mu_out[out_base + (size_t)lane] = 0.0f;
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
        #pragma unroll
        for (int h = 0; h < DEV_WIRE_HID; ++h) {{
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
            delta_a  += q * s_w2_a[h];
            delta_mu += q * s_w2_mu[h];
        }}

        if (euclid_topo) {{
            if (lane < DEV_K_IN) {{
                top_src_out[out_base + (size_t)lane] = best_i;
                top_mu_out[out_base + (size_t)lane] = delta_mu;
            }}
        }} else {{
            float sc = -gamma_d * d_tilde + delta_a - (float)lane * (1e-5f / 32.0f);
            int ln = lane;
            v2_warp_bitonic_sort_score32(sc, ln, lane);
            int win_src = __shfl_sync(0xFFFFFFFFu, best_i, ln);
            float win_mu = __shfl_sync(0xFFFFFFFFu, delta_mu, ln);
            if (lane < DEV_K_IN) {{
                top_src_out[out_base + (size_t)lane] = win_src;
                top_mu_out[out_base + (size_t)lane] = zero_birth_mu ? 0.0f : win_mu;
            }}
        }}
    }}
}}
"""


def _get_or_compile_v2_dev_wire_kernel(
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
    src = build_v2_dev_wire_cuda_source(block_threads=bt, min_blks_per_sm=mb)
    cuda_ver = str(torch.version.cuda or "unknown")
    digest = hashlib.sha256(
        f"{_DEV_WIRE_VERSION_TAG}|{nvrtc_name}|{cuda_ver}|sm_{maj}{min_}|flags=--fmad=false|"
        f"bt={bt}|mb={mb}|{src}".encode("utf-8")
    ).hexdigest()[:32]

    raw_bytes, used_ext = _compile_nvrtc_image(
        src=src,
        cu_name=b"celltype_v2_dev_wire.cu",
        cache_prefix="v2devw",
        digest=digest,
        maj=maj,
        min_=min_,
        nvrtc=nvrtc,
        err_ctx="v2_develop_wire_fused",
    )

    img = ctypes.create_string_buffer(raw_bytes, len(raw_bytes))
    mod = ctypes.c_void_p()
    fn = ctypes.c_void_p()
    rc = nvcuda.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(img, ctypes.c_void_p))
    if rc != 0:
        raise RuntimeError(f"cuModuleLoadData(v2_develop_wire_fused) failed with rc={rc}")
    rc = nvcuda.cuModuleGetFunction(ctypes.byref(fn), mod, b"v2_develop_wire_fused")
    if rc != 0:
        raise RuntimeError(f"cuModuleGetFunction(v2_develop_wire_fused) failed with rc={rc}")

    shm, loc, regs, max_thr = ctypes.c_int(), ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    assert nvcuda.cuFuncGetAttribute(ctypes.byref(max_thr), CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, fn) == 0
    assert nvcuda.cuFuncGetAttribute(ctypes.byref(shm), CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, fn) == 0
    assert nvcuda.cuFuncGetAttribute(ctypes.byref(loc), CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, fn) == 0
    assert nvcuda.cuFuncGetAttribute(ctypes.byref(regs), CU_FUNC_ATTRIBUTE_NUM_REGS, fn) == 0

    ref_dyn_smem = (6 * (P_DIM + 768 + A_PORTS) + DEV_WIRE_SMEM_WEIGHT_FLOATS) * 4
    blks_sm = ctypes.c_int(0)
    if int(max_thr.value) >= bt:
        nvcuda.cuOccupancyMaxActiveBlocksPerMultiprocessor(
            ctypes.byref(blks_sm), fn, bt, ctypes.c_size_t(ref_dyn_smem)
        )

    attrs: dict[str, Any] = {
        "kernel": "v2_develop_wire_fused",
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
        raise RuntimeError(f"v2_develop_wire_fused local register spill forbidden: {attrs}")
    if not (0 < attrs["num_regs"] <= 255):
        raise RuntimeError(f"v2_develop_wire_fused invalid num_regs: {attrs}")
    if attrs["active_blks_per_sm_n768"] < 1:
        raise RuntimeError(f"v2_develop_wire_fused zero occupancy at n_mid=768: {attrs}")

    _DEV_WIRE_KERNEL_CACHE[cache_key] = (mod, fn, attrs)
    return mod, fn, attrs


def get_v2_dev_wire_attrs(n_mid: int = 768, *, device: torch.device | str = "cuda") -> dict[str, Any]:
    """Compile (or fetch cached) V2 fused development kernel and return hardware attributes for `n_mid`."""
    enforce_pure_fp32()
    dev = torch.device(device)
    nm = int(n_mid)
    n_tis = nm + A_PORTS
    n_src = P_DIM + n_tis
    if n_src > DEV_WIRE_MAX_N_SRC:
        raise ValueError(f"n_src={n_src} exceeds DEV_WIRE_MAX_N_SRC={DEV_WIRE_MAX_N_SRC}")
    _, fn, base_attrs = _get_or_compile_v2_dev_wire_kernel(dev)
    _, nvcuda, _ = _init_nvrtc()
    dyn_smem = (6 * n_src + DEV_WIRE_SMEM_WEIGHT_FLOATS) * 4
    blks_sm = ctypes.c_int(0)
    if int(base_attrs["max_threads_per_block"]) >= int(base_attrs["block_threads"]):
        nvcuda.cuOccupancyMaxActiveBlocksPerMultiprocessor(
            ctypes.byref(blks_sm), fn, int(base_attrs["block_threads"]), ctypes.c_size_t(dyn_smem)
        )
    out = dict(base_attrs)
    out["n_mid"] = nm
    out["n_tis"] = n_tis
    out["n_src"] = n_src
    out["dyn_smem_bytes"] = int(dyn_smem)
    out["shared_bytes"] = int(base_attrs["static_shm_bytes"]) + int(dyn_smem)
    out["active_blks_per_sm"] = int(blks_sm.value)
    return out


probe_v2_dev_wire_kernel_attrs = get_v2_dev_wire_attrs


def run_v2_develop_wire_cuda(
    pos: torch.Tensor,       # (B, N_src, 3) float32 CUDA
    z_emb: torch.Tensor,     # (B, N_src, 3) float32 CUDA
    gamma_d: torch.Tensor,   # (B,) float32 CUDA
    w1: torch.Tensor,        # (B, 5, 10) float32 CUDA
    b1: torch.Tensor,        # (B, 5) float32 CUDA
    w2_a: torch.Tensor,      # (B, 5) float32 CUDA
    w2_mu: torch.Tensor,     # (B, 5) float32 CUDA
    b2: torch.Tensor,        # (B, 2) float32 CUDA
    *,
    n_mid: int,
    k_cand: int = 32,
    k_in: int = 12,
    euclid_topo: bool = False,
    zero_birth_mu: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-spill NVRTC fused 32-NN + single `f_wire (10->5->2)` + Top-12 wiring kernel.

    Returns `(top_src [B, N_tis, 12] int32, top_mu [B, N_tis, 12] float32)` with zero
    intermediate `(B, N_tis, N_src)` distance matrix allocation.
    """
    enforce_pure_fp32()
    if int(k_cand) != K_CAND or int(k_in) != K_IN:
        raise ValueError(f"run_v2_develop_wire_cuda requires k_cand={K_CAND}, k_in={K_IN}; got ({k_cand}, {k_in})")
    if not pos.is_cuda:
        raise ValueError("run_v2_develop_wire_cuda requires CUDA tensors.")
    dev = pos.device
    B = int(pos.shape[0])
    nm = int(n_mid)
    n_tis = nm + A_PORTS
    n_src = P_DIM + n_tis
    if tuple(pos.shape) != (B, n_src, 3):
        raise ValueError(f"Expected pos {(B, n_src, 3)}, got {tuple(pos.shape)}")
    if tuple(z_emb.shape) != (B, n_src, 3):
        raise ValueError(f"Expected z_emb {(B, n_src, 3)}, got {tuple(z_emb.shape)}")
    if tuple(w1.shape) != (B, 5, 10) or tuple(b1.shape) != (B, 5):
        raise ValueError(f"Expected w1 {(B, 5, 10)} & b1 {(B, 5)}, got {tuple(w1.shape)} & {tuple(b1.shape)}")
    if tuple(w2_a.shape) != (B, 5) or tuple(w2_mu.shape) != (B, 5) or tuple(b2.shape) != (B, 2):
        raise ValueError(
            f"Expected w2_a {(B, 5)}, w2_mu {(B, 5)}, b2 {(B, 2)}, "
            f"got {tuple(w2_a.shape)}, {tuple(w2_mu.shape)}, {tuple(b2.shape)}"
        )
    if n_src > DEV_WIRE_MAX_N_SRC:
        raise ValueError(f"n_src={n_src} exceeds DEV_WIRE_MAX_N_SRC={DEV_WIRE_MAX_N_SRC}")
    if nm < K_CAND:
        raise ValueError(f"n_mid={nm} must be >= k_cand={K_CAND} so motor nodes have >= {K_CAND} valid non-sensory sources")

    top_src_out = torch.empty((B, n_tis, K_IN), dtype=torch.int32, device=dev)
    top_mu_out = torch.empty((B, n_tis, K_IN), dtype=torch.float32, device=dev)
    if B == 0:
        return top_src_out, top_mu_out

    pos_c = pos.to(device=dev, dtype=torch.float32).contiguous()
    z_c = z_emb.to(device=dev, dtype=torch.float32).contiguous()
    gd_c = _as_batch_vec_f32(gamma_d, B, dev, "gamma_d")
    w1_c = w1.to(device=dev, dtype=torch.float32).contiguous()
    b1_c = b1.to(device=dev, dtype=torch.float32).contiguous()
    w2a_c = w2_a.to(device=dev, dtype=torch.float32).contiguous()
    w2mu_c = w2_mu.to(device=dev, dtype=torch.float32).contiguous()
    b2_c = b2.to(device=dev, dtype=torch.float32).contiguous()

    _, fn, attrs = _get_or_compile_v2_dev_wire_kernel(dev)
    bt = int(attrs["block_threads"])
    sm_count = max(1, int(attrs["sm_count"]))
    dyn_smem = (6 * n_src + DEV_WIRE_SMEM_WEIGHT_FLOATS) * 4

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
    p_gd = ctypes.c_void_p(int(gd_c.data_ptr()))
    p_w1 = ctypes.c_void_p(int(w1_c.data_ptr()))
    p_b1 = ctypes.c_void_p(int(b1_c.data_ptr()))
    p_w2a = ctypes.c_void_p(int(w2a_c.data_ptr()))
    p_w2mu = ctypes.c_void_p(int(w2mu_c.data_ptr()))
    p_b2 = ctypes.c_void_p(int(b2_c.data_ptr()))
    p_nb = ctypes.c_void_p(int(top_src_out.data_ptr()))
    p_mu = ctypes.c_void_p(int(top_mu_out.data_ptr()))

    args = (c_B, c_nm, c_df, p_pos, p_z, p_gd, p_w1, p_b1, p_w2a, p_w2mu, p_b2, p_nb, p_mu)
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
            f"cuLaunchKernel(v2_develop_wire_fused) failed with rc={rc} "
            f"(B={B}, tiles_y={tiles_y}, n_mid={nm}, dyn_smem={dyn_smem})"
        )
    return top_src_out, top_mu_out


# ---------------------------------------------------------------------------
# Pure-FP32 Fallback Torch Reference (used ONLY if celltype_v2_model unavailable)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _run_v2_rollout_torch_standalone_ref(
    *,
    nb_pk: torch.Tensor,
    W0: torch.Tensor,
    n_p4: torch.Tensor,
    g_d_ticks: torch.Tensor,
    g_lam_r: torch.Tensor,
    g_lam_pre: torch.Tensor,
    w1_pl: torch.Tensor | None = None,
    w2_pl: torch.Tensor | None = None,
    node_type: torch.Tensor | None = None,
    obs_unit: torch.Tensor,
    target_unit: torch.Tensor,
    ready_unit: torch.Tensor,
    phase_unit: torch.Tensor | None = None,
    score_mask: torch.Tensor | None = None,
    r_hit: float = 1.0,
    r_miss: float = -1.0,
    r_off: float = 0.0,
    act_mode: int = ACT_POSTANH,
    trace_mode: int = TRACE_DIFF,
    plast_mode: int = PLAST_HAND,
    ablate_flags: int = 0,
    shuffled_rewards: torch.Tensor | None = None,
    k_start: int = 0,
    k_end: int | None = None,
    record_traces: bool = False,
    return_state: bool = False,
) -> dict[str, Any]:
    """Standalone exact pure-FP32 PyTorch reference implementing the final locked V2 equations."""
    enforce_pure_fp32()
    dev = nb_pk.device
    B, n_tis, _ = int(nb_pk.shape[0]), int(nb_pk.shape[1]), int(nb_pk.shape[2])
    n_mid = n_tis - A_PORTS
    n_src = P_DIM + n_tis
    k_tot, b_unit = int(obs_unit.shape[0]), int(obs_unit.shape[1])
    ks = int(k_start)
    ke = k_tot if k_end is None else int(k_end)
    k_len = ke - ks

    plastic = (ablate_flags & ABL_NO_PLAST) == 0
    omit_sensory = (ablate_flags & ABL_OMIT_SENSORY) != 0
    omit_ctx = (ablate_flags & ABL_OMIT_CTX) != 0
    omit_cue1 = (ablate_flags & ABL_OMIT_CUE1) != 0
    freeze_mid_plast = (ablate_flags & ABL_FREEZE_MID_PLAST) != 0
    abl_inhib = (ablate_flags & ABL_INHIB) != 0
    hold_input = (ablate_flags & ABL_HOLD_INPUT) != 0

    W = W0.clone()
    e = torch.zeros((B, n_tis, K_IN), dtype=torch.float32, device=dev)
    u = torch.zeros((B, n_tis), dtype=torch.float32, device=dev)
    h = torch.zeros((B, n_tis), dtype=torch.float32, device=dev)
    p_src = torch.zeros((B, n_src), dtype=torch.float32, device=dev)
    r_bar = torch.full((B,), float(r_off), dtype=torch.float32, device=dev)
    reward_sum = torch.zeros((B,), dtype=torch.float32, device=dev)
    score_sum = torch.zeros((B,), dtype=torch.float32, device=dev)
    dead_cnt = torch.zeros((B,), dtype=torch.float32, device=dev)
    act_cnt = torch.zeros((B,), dtype=torch.float32, device=dev)

    rec_rew = torch.zeros((k_len, B), dtype=torch.float32, device=dev) if record_traces else None
    rec_cm = torch.zeros((k_len, B), dtype=torch.bool, device=dev) if record_traces else None
    rec_ht = torch.zeros((k_len, B), dtype=torch.bool, device=dev) if record_traces else None

    lam_u = n_p4[:, :, 0]
    eta_w = n_p4[:, :, 1]
    lam_e_tick = n_p4[:, :, 2]
    lam_w = n_p4[:, :, 3]
    decay_u = 1.0 - lam_u

    w1_pl_r = w1_pl.reshape(B, N_PLAST_TYPES, 4, 4).to(device=dev, dtype=torch.float32) if w1_pl is not None else None
    w2_pl_r = w2_pl.reshape(B, N_PLAST_TYPES, 4).to(device=dev, dtype=torch.float32) if w2_pl is not None else None
    if node_type is not None:
        nt_long = node_type.to(device=dev, dtype=torch.long).clone()
        nt_long[:, :n_mid] = torch.where(nt_long[:, :n_mid] == TYPE_INHIB, 1, 0)
        nt_long[:, n_mid:] = 2
    else:
        nt_long = None

    nb_src = (nb_pk & 0xFFF).to(torch.long)
    nb_src_flat = nb_src.reshape(B, n_tis * K_IN)
    nb_kind = (nb_pk >> 12) & 0x7
    is_inh = nb_kind == TYPE_INHIB
    is_dale = (nb_kind == TYPE_EXC) | (nb_kind == TYPE_INHIB)
    sgn_e = torch.where(is_inh, -1.0, 1.0)

    b_ar = torch.arange(B, dtype=torch.long, device=dev)
    w_idx = b_ar % b_unit
    d_ticks_i = g_d_ticks.to(device=dev, dtype=torch.int32).clamp_min(1)
    max_d = int(d_ticks_i.max().item()) if B > 0 else 0
    inv_d = (1.0 / d_ticks_i.to(torch.float32))[:, None, None]
    inv_d2 = (1.0 / d_ticks_i.to(torch.float32))[:, None]
    decay_e = (1.0 - lam_e_tick)[:, :, None]
    lam_pre2 = g_lam_pre[:, None]
    om_lam_pre2 = 1.0 - lam_pre2

    zeros_obs = torch.zeros((B, P_DIM), dtype=torch.float32, device=dev)
    ones_mot = torch.ones((B, A_PORTS), dtype=torch.float32, device=dev)
    neg_one = torch.full((B,), -1, dtype=torch.long, device=dev)

    mot_only_mask = None
    if freeze_mid_plast:
        mot_only_mask = torch.zeros((1, n_tis, 1), dtype=torch.bool, device=dev)
        mot_only_mask[:, n_mid:, :] = True

    shuf_full = shuffled_rewards.to(device=dev, dtype=torch.float32) if shuffled_rewards is not None else None
    sc_mask_b = score_mask.to(device=dev, dtype=torch.bool) if score_mask is not None else None
    rdy_u = ready_unit.to(device=dev, dtype=torch.bool)
    tgt_u = target_unit.to(device=dev, dtype=torch.long)
    ph_u = phase_unit.to(device=dev, dtype=torch.int8) if phase_unit is not None else None

    for k in range(ks, ke):
        k_loc = k - ks
        if omit_sensory:
            obs_k = zeros_obs
        else:
            obs_k = obs_unit[k].index_select(0, w_idx)
            if ph_u is not None and (omit_ctx or omit_cue1):
                ph_k = ph_u[k].index_select(0, w_idx)
                zf = torch.zeros((B,), dtype=torch.bool, device=dev)
                if omit_ctx:
                    zf = zf | (ph_k == PHASE_CTX)
                if omit_cue1:
                    zf = zf | (ph_k == PHASE_CUE1)
                if bool(zf.any().item()):
                    obs_k = torch.where(zf[:, None], zeros_obs, obs_k)

        rho_acc = torch.zeros((B, n_tis), dtype=torch.float32, device=dev)
        for tau in range(max_d):
            active = tau < d_ticks_i
            all_active = (max_d == 1) or bool(active.all().item())
            s_cur = obs_k if (tau == 0 or hold_input) else zeros_obs
            h_src = torch.cat([s_cur, h], dim=1)

            if act_mode == ACT_LIF:
                p_s_new = om_lam_pre2 * p_src[:, :P_DIM] + lam_pre2 * s_cur
                p_pre = torch.cat([p_s_new, p_src[:, P_DIM:]], dim=1)
            else:
                p_s_new = None
                p_pre = h_src

            h_i = torch.gather(h_src, 1, nb_src_flat).view(B, n_tis, K_IN)
            p_i = torch.gather(p_pre, 1, nb_src_flat).view(B, n_tis, K_IN) if act_mode == ACT_LIF else h_i

            wh = W * h_i
            z_pos = torch.where(~is_inh, wh, 0.0).sum(dim=-1)
            z_drv = z_pos if abl_inhib else (z_pos - torch.where(is_inh, wh, 0.0).sum(dim=-1))

            u_pre = decay_u * u + z_drv
            if act_mode == ACT_BITANH:
                u_next = u_pre
                h_next = torch.tanh(u_next)
                p_tis_next = h_next
            elif act_mode == ACT_POSTANH:
                u_next = u_pre
                h_next = torch.tanh(u_next).clamp_min(0.0)
                p_tis_next = h_next
            else:
                u_pre_mid = u_pre[:, :n_mid]
                spk = (u_pre_mid > 1.0).to(torch.float32)
                u_mid = (1.0 - spk) * u_pre_mid
                p_mid = om_lam_pre2 * p_src[:, P_DIM : P_DIM + n_mid] + lam_pre2 * spk
                u_mot = u_pre[:, n_mid:]
                h_mot = torch.tanh(u_mot).clamp_min(0.0)
                u_next = torch.cat([u_mid, u_mot], dim=1)
                h_next = torch.cat([spk, h_mot], dim=1)
                p_tis_next = torch.cat([p_mid, h_mot], dim=1)

            if plastic:
                e_base = e * decay_e if tau == 0 else e
                psi_mid = h_next[:, :n_mid] if trace_mode == TRACE_STATE else (h_next[:, :n_mid] - h[:, :n_mid])
                psi = torch.cat([psi_mid, ones_mot], dim=1)
                e_next = e_base + (inv_d * psi[:, :, None]) * (sgn_e * p_i)
                rho_step = torch.cat([h_next[:, :n_mid], torch.tanh(u_next[:, n_mid:])], dim=1)
                rho_next = rho_step if tau == 0 else (rho_acc + rho_step)
            else:
                e_next = e
                rho_next = rho_acc

            if all_active:
                u, h, e, rho_acc = u_next, h_next, e_next, rho_next
                if act_mode == ACT_LIF:
                    assert p_s_new is not None
                    p_src = torch.cat([p_s_new, p_tis_next], dim=1)
                else:
                    p_src = torch.cat([p_src[:, :P_DIM], p_tis_next], dim=1)
            else:
                a2 = active[:, None]
                a3 = active[:, None, None]
                u = torch.where(a2, u_next, u)
                h = torch.where(a2, h_next, h)
                e = torch.where(a3, e_next, e)
                rho_acc = torch.where(a2, rho_next, rho_acc)
                p_tis_upd = torch.where(a2, p_tis_next, p_src[:, P_DIM:])
                if act_mode == ACT_LIF:
                    assert p_s_new is not None
                    p_src = torch.cat([torch.where(a2, p_s_new, p_src[:, :P_DIM]), p_tis_upd], dim=1)
                else:
                    p_src = torch.cat([p_src[:, :P_DIM], p_tis_upd], dim=1)

        u_m = u[:, n_mid : n_mid + A_PORTS]
        u_max = u_m.amax(dim=-1, keepdim=True)
        tie_cnt = (u_m == u_max).sum(dim=-1)
        valid_act = torch.isfinite(u_m).all(dim=-1) & (u_m.abs().amax(dim=-1) > 0.0) & (tie_cnt == 1)
        act = torch.where(valid_act, torch.argmax(u_m, dim=-1), neg_one)
        one_hot = torch.nn.functional.one_hot(act.clamp_min(0), num_classes=A_PORTS).to(torch.float32)
        d_m = torch.where(valid_act[:, None], one_hot - 0.25, 0.0)

        rdy_k = rdy_u[k].index_select(0, w_idx)
        tgt_k = tgt_u[k].index_select(0, w_idx)
        is_hit = rdy_k & valid_act & (act == tgt_k)
        r_true = torch.full((B,), float(r_off), dtype=torch.float32, device=dev)
        r_true = torch.where(rdy_k & is_hit, float(r_hit), r_true)
        r_true = torch.where(rdy_k & (~is_hit), float(r_miss), r_true)

        reward_sum = reward_sum + r_true
        if sc_mask_b is not None:
            sc_idx = k if int(sc_mask_b.shape[0]) == k_tot else k_loc
            if bool(sc_mask_b[sc_idx].item()):
                score_sum = score_sum + torch.where(rdy_k, r_true, 0.0)
        act_cnt = act_cnt + rdy_k.to(torch.float32)
        dead_cnt = dead_cnt + (rdy_k & (~valid_act)).to(torch.float32)

        if record_traces:
            assert rec_rew is not None and rec_cm is not None and rec_ht is not None
            rec_rew[k_loc] = r_true
            rec_cm[k_loc] = rdy_k
            rec_ht[k_loc] = is_hit

        if plastic:
            do_up = rdy_k & valid_act
            if bool(do_up.any().item()):
                if shuf_full is not None:
                    sk_idx = k if int(shuf_full.shape[0]) == k_tot else k_loc
                    r_eff = (
                        shuf_full[sk_idx]
                        if int(shuf_full.shape[1]) == B
                        else shuf_full[sk_idx, b_ar % int(shuf_full.shape[1])]
                    )
                else:
                    r_eff = r_true
                delta_raw = r_eff - r_bar
                delta = torch.where(do_up, delta_raw, 0.0)
                r_bar = torch.where(do_up, r_bar + g_lam_r * delta_raw, r_bar)
            else:
                delta = torch.zeros((B,), dtype=torch.float32, device=dev)

            rho_bar = rho_acc * inv_d2
            rho_sq = rho_bar * rho_bar
            l_mid = delta[:, None].expand(B, n_mid)
            l_mot = delta[:, None] * d_m
            l_tis = torch.cat([l_mid, l_mot], dim=1)

            if plast_mode == PLAST_HAND:
                if bool(do_up.any().item()):
                    decay = 1.0 - lam_w * rho_sq
                    w_cand = decay[:, :, None] * W + eta_w[:, :, None] * torch.tanh(l_tis[:, :, None] * e)
                    w_cand = torch.where(is_dale, w_cand.clamp_min(0.0), w_cand)
                    up_mask = do_up[:, None, None]
                    if freeze_mid_plast:
                        assert mot_only_mask is not None
                        up_mask = up_mask & mot_only_mask
                    W = torch.where(up_mask, w_cand, W)
            else:
                assert w1_pl_r is not None and w2_pl_r is not None and nt_long is not None
                b_pl_ar = b_ar[:, None].expand(B, n_tis)
                w1_node = w1_pl_r[b_pl_ar, nt_long]  # (B, N_tis, 4, 4)
                w2_node = w2_pl_r[b_pl_ar, nt_long]  # (B, N_tis, 4)
                x0 = l_tis[:, :, None] * e
                x1 = e
                x2 = e.abs() * W
                x3 = rho_sq[:, :, None] * W
                x4 = torch.stack([x0, x1, x2, x3], dim=-1)  # (B, N_tis, 12, 4)
                hid = torch.tanh(torch.einsum("bnkc,bnhc->bnkh", x4, w1_node))
                y = torch.einsum("bnkh,bnh->bnk", hid, w2_node)
                w_cand = W + eta_w[:, :, None] * torch.tanh(y)
                w_cand = torch.where(is_dale, w_cand.clamp_min(0.0), w_cand)
                active_edge = (e != 0.0) | (rho_sq[:, :, None] != 0.0)
                if freeze_mid_plast:
                    assert mot_only_mask is not None
                    active_edge = active_edge & mot_only_mask
                W = torch.where(active_edge, w_cand, W)

    out: dict[str, Any] = {
        "reward_sum": reward_sum,
        "score_sum": score_sum,
        "dead_cnt": dead_cnt,
        "act_cnt": act_cnt,
        "rec_rew": rec_rew,
        "rec_cm": rec_cm,
        "rec_ht": rec_ht,
        "backend": "torch",
    }
    if return_state:
        out.update({"W": W, "e": e, "u": u, "h": h, "p_src": p_src, "r_bar": r_bar})
    return out


# ---------------------------------------------------------------------------
# Comprehensive Verification & Benchmark Suite (`verify_v2_cuda_parity`)
# ---------------------------------------------------------------------------

def _make_synthetic_v2_problem(
    *,
    B: int,
    n_mid: int,
    K: int,
    seed: int,
    device: torch.device,
    act_mode: int = ACT_POSTANH,
) -> dict[str, Any]:
    """Generate a deterministic strict-Dale pure 2-type synthetic V2 batch for parity tests."""
    n_tis = int(n_mid) + A_PORTS
    n_src = P_DIM + n_tis
    g = torch.Generator(device="cpu").manual_seed(int(seed))

    edge_kind_src = torch.full((B, n_src), EDGE_KIND_SENS_MOT, dtype=torch.int32)
    edge_kind_src[:, P_DIM : P_DIM + n_mid] = torch.randint(0, N_CELL_TYPES, (B, n_mid), generator=g, dtype=torch.int32)

    src_idx = torch.randint(0, n_src, (B, n_tis, K_IN), generator=g, dtype=torch.int32)
    n_band = min(64, max(16, n_mid // 4))
    src_idx[:, :n_band, :3] = torch.randint(0, P_DIM, (B, n_band, 3), generator=g, dtype=torch.int32)
    n_band2 = min(n_band, max(0, n_mid - n_band))
    if n_band2 > 0:
        src_idx[:, n_band : n_band + n_band2, :4] = torch.randint(
            P_DIM, P_DIM + n_band, (B, n_band2, 4), generator=g, dtype=torch.int32
        )
    src_idx[:, n_mid:, :] = torch.randint(P_DIM, n_src, (B, A_PORTS, K_IN), generator=g, dtype=torch.int32)
    active_hi = P_DIM + min(n_mid, n_band + n_band2)
    src_idx[:, n_mid:, :6] = torch.randint(P_DIM, active_hi, (B, A_PORTS, 6), generator=g, dtype=torch.int32)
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

    # Strict Dale initialization: edge-of-chaos drive scale for unified RC integrator (no * lam_u)
    w_scale = (2.1 / math.sqrt(float(K_IN))) if int(act_mode) == ACT_LIF else (0.42 / math.sqrt(float(K_IN)))
    W0 = torch.randn((B, n_tis, K_IN), generator=g, dtype=torch.float32) * w_scale
    is_dale = (edge_kind == TYPE_EXC) | (edge_kind == TYPE_INHIB)
    W0 = torch.where(is_dale, W0.abs(), W0).to(device=device)

    lam_u = torch.sigmoid(torch.randn((B, n_tis), generator=g, dtype=torch.float32) * 0.8)
    eta_w = 0.008 + 0.015 * torch.rand((B, n_tis), generator=g, dtype=torch.float32)
    lam_e_tick = 0.10 + 0.40 * torch.rand((B, n_tis), generator=g, dtype=torch.float32)
    lam_w = 0.01 + 0.05 * torch.rand((B, n_tis), generator=g, dtype=torch.float32)
    n_p4 = torch.stack([lam_u, eta_w, lam_e_tick, lam_w], dim=-1).to(device=device, dtype=torch.float32).contiguous()

    g_d_ticks = torch.randint(3, 10, (B,), generator=g, dtype=torch.int32).to(device=device)
    g_lam_r = (0.05 + 0.15 * torch.rand((B,), generator=g, dtype=torch.float32)).to(device=device)
    g_lam_pre = (0.15 + 0.40 * torch.rand((B,), generator=g, dtype=torch.float32)).to(device=device)

    node_type = torch.empty((B, n_tis), dtype=torch.uint8)
    node_type[:, :n_mid] = edge_kind_src[:, P_DIM : P_DIM + n_mid].to(torch.uint8)
    node_type[:, n_mid:] = 2
    node_type = node_type.to(device=device).contiguous()

    w1_pl = (torch.randn((B, N_PLAST_TYPES, 4, 4), generator=g, dtype=torch.float32) * 0.6).to(device=device).contiguous()
    w2_pl = (torch.randn((B, N_PLAST_TYPES, 4), generator=g, dtype=torch.float32) * 0.5).to(device=device).contiguous()

    b_unit = max(1, B // 2) if (B % 2 == 0 and B >= 2) else B
    obs_unit = (torch.randn((K, b_unit, P_DIM), generator=g, dtype=torch.float32) * 1.1).to(device=device)
    if int(act_mode) == ACT_LIF:
        obs_unit = torch.tanh(obs_unit)
    target_unit = torch.randint(0, A_PORTS, (K, b_unit), generator=g, dtype=torch.int32).to(device=device)
    phase_cycle = torch.tensor([PHASE_CTX, PHASE_CUE1, PHASE_DIST, PHASE_CUE2, PHASE_READY], dtype=torch.int8)
    phase_unit = phase_cycle[torch.arange(K) % 5][:, None].expand(K, b_unit).contiguous().to(device=device)
    ready_unit = phase_unit == PHASE_READY
    score_mask = torch.arange(K, device=device) >= (K // 2)
    shuf_r = (torch.randint(0, 2, (K, B), generator=g, dtype=torch.int32).to(torch.float32) * 2.0 - 1.0).to(device=device)

    return {
        "nb_pk": nb_pk,
        "W0": W0,
        "n_p4": n_p4,
        "g_d_ticks": g_d_ticks,
        "g_lam_r": g_lam_r,
        "g_lam_pre": g_lam_pre,
        "w1_pl": w1_pl,
        "w2_pl": w2_pl,
        "node_type": node_type,
        "obs_unit": obs_unit,
        "target_unit": target_unit,
        "ready_unit": ready_unit,
        "phase_unit": phase_unit,
        "score_mask": score_mask,
        "shuffled_rewards": shuf_r,
    }


def verify_v2_cuda_parity(
    *,
    gpu_profile: str = "auto",
    verbose: bool = True,
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Verify 0 B spill across all 144+ rollout variants + `dev_wire_fused`, register/SMEM bounds,
    and bit-aligned PyTorch<->CUDA parity across all `3 act x 2 trace x 2 plast_mode (hand & mlp)`
    x `n_mid in {192, 384, 768, 1152}` x `chunk_trials` x `state_bufs` split-horizon x all 7-bit
    ablations x `PLAST_MLP` non-ready update / silent skip / `W2_pl==0` degeneracy x `tax_neg005`
    x pure-FP32 `dual_perm == 0.0`.
    """
    enforce_pure_fp32()
    dev = torch.device(device)
    if not torch.cuda.is_available():
        raise RuntimeError("verify_v2_cuda_parity requires a CUDA GPU.")

    ref_source = "celltype_v2_model"
    try:
        from experiments.celltype_graph import celltype_v2_model as v2m  # type: ignore[import-not-found]
        import inspect
        params = inspect.signature(v2m.run_v2_rollout_torch).parameters
        if "n_p4" in params and "node_type" in params:
            run_torch_ref = v2m.run_v2_rollout_torch
        else:
            ref_source = "standalone_ref"
            run_torch_ref = _run_v2_rollout_torch_standalone_ref
    except ImportError:
        ref_source = "standalone_ref"
        run_torch_ref = _run_v2_rollout_torch_standalone_ref

    n_mids: tuple[int, ...] = (192, 384, 768, 1152)
    atol: float = 2e-5
    report: dict[str, Any] = {
        "ref_source": ref_source,
        "kernel_attrs": {},
        "dev_wire_attrs": {},
        "cases": [],
        "max_diff": 0.0,
        "max_hit_diff": 0,
    }

    # 1) Compile & assert 0 B spill across ALL (n_mid x 3 act x 2 trace x 2 plast x pl0/1 x no_abl0/1)
    for nm in n_mids:
        for am_name, am_id in ACT_MAP.items():
            for pm_name, pm_id in PLAST_MAP.items():
                for tm_name, tm_id in TRACE_MAP.items():
                    for pl in (True, False):
                        if not pl and (tm_id != TRACE_STATE or pm_id != PLAST_HAND):
                            a_fold = probe_v2_kernel_attrs(
                                n_mid=nm, act_mode=am_id, trace_mode=tm_id, plast_mode=pm_id,
                                plastic=False, no_abl=False, gpu_profile=gpu_profile, device=dev,
                            )
                            assert a_fold["local_spill_bytes"] == 0, f"Spill detected: {a_fold}"
                            continue
                        for na in (False, True):
                            attrs = probe_v2_kernel_attrs(
                                n_mid=nm,
                                act_mode=am_id,
                                trace_mode=tm_id,
                                plast_mode=pm_id,
                                plastic=pl,
                                no_abl=na,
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
                            report["kernel_attrs"][f"n{nm}_{am_name}_{tm_name}_{pm_name}_pl{int(pl)}_na{int(na)}"] = attrs

    # 1b) Probe fused development kernel (`v2_develop_wire_fused`) across all 4 scales
    for nm in n_mids:
        dw_a = get_v2_dev_wire_attrs(n_mid=nm, device=dev)
        assert dw_a["local_spill_bytes"] == 0, f"dev_wire spill detected: {dw_a}"
        assert 0 < dw_a["num_regs"] <= 255, f"dev_wire invalid regs: {dw_a}"
        assert dw_a["active_blks_per_sm"] >= 1, f"dev_wire zero occupancy at n_mid={nm}: {dw_a}"
        report["dev_wire_attrs"][f"n{nm}"] = dw_a

    # 1c) Exact 32-NN + single f_wire (10->5->2) parity vs pure non-FMA CPU reference
    g_dw = torch.Generator(device="cpu").manual_seed(20261214)
    for nm_dw in n_mids:
        b_dw = 2
        n_tis_dw = nm_dw + A_PORTS
        n_src_dw = P_DIM + n_tis_dw
        pos_cpu = torch.rand((b_dw, n_src_dw, 3), generator=g_dw, dtype=torch.float32)
        z_cpu = torch.tanh(torch.randn((b_dw, n_src_dw, 3), generator=g_dw, dtype=torch.float32))
        gd_cpu = torch.full((b_dw,), 1.25, dtype=torch.float32)
        w1_cpu = torch.randn((b_dw, 5, 10), generator=g_dw, dtype=torch.float32) * 0.5
        b1_cpu = torch.randn((b_dw, 5), generator=g_dw, dtype=torch.float32) * 0.2
        w2a_cpu = torch.randn((b_dw, 5), generator=g_dw, dtype=torch.float32) * 0.3
        w2mu_cpu = torch.randn((b_dw, 5), generator=g_dw, dtype=torch.float32) * 0.3
        b2_cpu = torch.randn((b_dw, 2), generator=g_dw, dtype=torch.float32) * 0.1

        ti_ar = torch.arange(n_tis_dw, dtype=torch.long)
        d_raw = pos_cpu[:, P_DIM:, None, :] - pos_cpu[:, None, :, :]
        d2_cpu = (d_raw[..., 0] * d_raw[..., 0] + d_raw[..., 1] * d_raw[..., 1]) + d_raw[..., 2] * d_raw[..., 2]
        d2_cpu[:, ti_ar, P_DIM + ti_ar] = float("inf")
        d2_cpu[:, nm_dw:, :P_DIM] = float("inf")
        cand_src_ref = torch.argsort(d2_cpu, dim=-1, stable=True)[:, :, :K_CAND]

        nb_cu_eu0, mu_cu_eu0 = run_v2_develop_wire_cuda(
            pos_cpu.to(dev), z_cpu.to(dev), gd_cpu.to(dev),
            w1_cpu.to(dev), b1_cpu.to(dev), w2a_cpu.to(dev), w2mu_cpu.to(dev), b2_cpu.to(dev),
            n_mid=nm_dw, euclid_topo=True, zero_birth_mu=True,
        )
        assert torch.equal(nb_cu_eu0.cpu(), cand_src_ref[:, :, :K_IN].to(torch.int32))
        assert float(mu_cu_eu0.abs().max().item()) == 0.0

        c_ar = torch.arange(b_dw, dtype=torch.long)[:, None, None]
        cand_d2 = torch.gather(d2_cpu, 2, cand_src_ref)
        cand_dist = torch.sqrt(cand_d2)
        d_vec = pos_cpu[:, P_DIM:, None, :] - pos_cpu[c_ar, cand_src_ref]
        inv_d = torch.where(cand_d2 > 1e-12, torch.rsqrt(cand_d2.clamp_min(1e-12)), 0.0)
        u_cand = d_vec * inv_d[..., None]
        d_bar = cand_dist.mean(dim=-1, keepdim=True).clamp_min(1e-8)
        d_tilde = cand_dist / d_bar
        e_cand = torch.cat(
            [
                z_cpu[c_ar, cand_src_ref],
                z_cpu[:, P_DIM:, None, :].expand(b_dw, n_tis_dw, K_CAND, 3),
                u_cand,
                d_tilde[..., None],
            ],
            dim=-1,
        )
        hid = torch.tanh(torch.einsum("bnki,bhi->bnkh", e_cand, w1_cpu) + b1_cpu[:, None, None, :])
        da_ref = torch.einsum("bnkh,bh->bnk", hid, w2a_cpu) + b2_cpu[:, 0][:, None, None]
        dmu_ref = torch.einsum("bnkh,bh->bnk", hid, w2mu_cpu) + b2_cpu[:, 1][:, None, None]

        nb_cu_eu1, mu_cu_eu1 = run_v2_develop_wire_cuda(
            pos_cpu.to(dev), z_cpu.to(dev), gd_cpu.to(dev),
            w1_cpu.to(dev), b1_cpu.to(dev), w2a_cpu.to(dev), w2mu_cpu.to(dev), b2_cpu.to(dev),
            n_mid=nm_dw, euclid_topo=True, zero_birth_mu=False,
        )
        assert torch.equal(nb_cu_eu1.cpu(), cand_src_ref[:, :, :K_IN].to(torch.int32))
        mu_eu_d = float((mu_cu_eu1.cpu() - dmu_ref[:, :, :K_IN]).abs().max().item())
        assert mu_eu_d < atol, f"dev_wire euclid mu diff={mu_eu_d:.3e} at n_mid={nm_dw}"

        rb = torch.arange(K_CAND, dtype=torch.float32) * (1e-5 / float(K_CAND))
        sc_ref = -gd_cpu[:, None, None] * d_tilde + da_ref - rb[None, None, :]
        _, sel_ref = torch.topk(sc_ref, K_IN, dim=-1, largest=True, sorted=True)
        nb_ref = torch.gather(cand_src_ref, 2, sel_ref).to(torch.int32)
        mu_ref = torch.gather(dmu_ref, 2, sel_ref)

        nb_cu, mu_cu = run_v2_develop_wire_cuda(
            pos_cpu.to(dev), z_cpu.to(dev), gd_cpu.to(dev),
            w1_cpu.to(dev), b1_cpu.to(dev), w2a_cpu.to(dev), w2mu_cpu.to(dev), b2_cpu.to(dev),
            n_mid=nm_dw, euclid_topo=False, zero_birth_mu=False,
        )
        assert torch.equal(nb_cu.cpu(), nb_ref), f"dev_wire f_wire top_src mismatch at n_mid={nm_dw}"
        mu_d = float((mu_cu.cpu() - mu_ref).abs().max().item())
        assert mu_d < atol, f"dev_wire top_mu diff={mu_d:.3e} at n_mid={nm_dw}"
        report["max_diff"] = max(report["max_diff"], mu_d, mu_eu_d)

        nb_cu_z0, mu_cu_z0 = run_v2_develop_wire_cuda(
            pos_cpu.to(dev), z_cpu.to(dev), gd_cpu.to(dev),
            w1_cpu.to(dev), b1_cpu.to(dev), w2a_cpu.to(dev), w2mu_cpu.to(dev), b2_cpu.to(dev),
            n_mid=nm_dw, euclid_topo=False, zero_birth_mu=True,
        )
        assert torch.equal(nb_cu_z0.cpu(), nb_ref)
        assert float(mu_cu_z0.abs().max().item()) == 0.0

    # 2) Parity across all 3 act_mode x 2 trace_mode x 2 plast_mode x all 7-bit ablations on n_mid=768
    ablation_matrix: list[tuple[str, int, bool]] = [
        ("full", 0, False),
        ("no_plast", ABL_NO_PLAST, False),
        ("omit_sensory", ABL_OMIT_SENSORY, False),
        ("omit_ctx", ABL_OMIT_CTX, False),
        ("omit_cue1", ABL_OMIT_CUE1, False),
        ("freeze_mid_plast", ABL_FREEZE_MID_PLAST, False),
        ("ablate_inhib", ABL_INHIB, False),
        ("hold_input", ABL_HOLD_INPUT, False),
        ("shuffled_rewards", 0, True),
    ]

    for am_name, am_id in ACT_MAP.items():
        prob = _make_synthetic_v2_problem(B=6, n_mid=768, K=30, seed=100 + am_id, device=dev, act_mode=am_id)
        shuf_t = prob.pop("shuffled_rewards")
        for pm_name, pm_id in PLAST_MAP.items():
            for tm_name, tm_id in TRACE_MAP.items():
                cases_for_tm = (
                    ablation_matrix
                    if tm_id == TRACE_DIFF
                    else [c for c in ablation_matrix if c[0] in ("full", "no_plast", "omit_sensory", "freeze_mid_plast", "ablate_inhib")]
                )
                for case_name, ab_flags, use_shuf in cases_for_tm:
                    base_kw = dict(
                        **prob,
                        act_mode=am_id,
                        trace_mode=tm_id,
                        plast_mode=pm_id,
                        ablate_flags=ab_flags,
                        shuffled_rewards=(shuf_t if use_shuf else None),
                        record_traces=True,
                        return_state=True,
                    )
                    out_cuda = run_v2_rollout_cuda(**base_kw, chunk_trials=11, gpu_profile=gpu_profile)
                    out_ref = run_torch_ref(**base_kw)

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
                        "case": f"n768_{am_name}_{tm_name}_{pm_name}_{case_name}",
                        "hit_diff": hit_diff,
                        "max_diff": max_d,
                    })
                    assert hit_diff == 0, f"hit_diff={hit_diff} on n768_{am_name}_{tm_name}_{pm_name}_{case_name}: {diffs}"
                    assert max_d < atol, f"max_diff={max_d:.3e} >= {atol} on n768_{am_name}_{tm_name}_{pm_name}_{case_name}: {diffs}"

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
                            p_max = float(out_cuda["p_src"].abs().max().item())
                            assert 0.0 < p_max <= 1.0001, f"LIF EMA p_src out of (0, 1] bounds: max={p_max}"
                        if am_id in (ACT_POSTANH, ACT_LIF) and tm_id == TRACE_STATE:
                            inh_m = kind == TYPE_INHIB
                            exc_m = kind == TYPE_EXC
                            assert float(out_cuda["e"][inh_m].max().item()) <= 1e-6, "Inhib Dale trace sign violated"
                            assert float(out_cuda["e"][exc_m].min().item()) >= -1e-6, "Exc Dale trace sign violated"

    # 2b) PLAST_MLP specific invariants: W2_pl==0 exact zero-degeneracy & non-ready tick update vs HAND
    for am_name, am_id in ACT_MAP.items():
        prob_mlp = _make_synthetic_v2_problem(B=4, n_mid=384, K=15, seed=3100 + am_id, device=dev, act_mode=am_id)
        prob_mlp.pop("shuffled_rewards")
        # W2_pl == 0 -> exact 0.0 match with no_plast
        prob_z = dict(prob_mlp)
        prob_z["w2_pl"] = torch.zeros_like(prob_mlp["w2_pl"])
        o_z = run_v2_rollout_cuda(**prob_z, act_mode=am_id, trace_mode=TRACE_DIFF, plast_mode=PLAST_MLP, return_state=True)
        o_np = run_v2_rollout_cuda(
            **prob_mlp, act_mode=am_id, trace_mode=TRACE_DIFF, plast_mode=PLAST_MLP, ablate_flags=ABL_NO_PLAST, return_state=True
        )
        assert float((o_z["W"] - prob_mlp["W0"]).abs().max().item()) == 0.0, f"W2_pl==0 drift on {am_name}"
        assert float((o_z["W"] - o_np["W"]).abs().max().item()) == 0.0, f"W2_pl==0 != no_plast on {am_name}"

        # Non-ready ticks only (`ready_unit` all False): MLP still updates active edges, HAND keeps W==W0
        prob_nr = dict(prob_mlp)
        prob_nr["ready_unit"] = torch.zeros_like(prob_mlp["ready_unit"])
        o_nr_hand = run_v2_rollout_cuda(**prob_nr, act_mode=am_id, trace_mode=TRACE_DIFF, plast_mode=PLAST_HAND, return_state=True)
        o_nr_mlp = run_v2_rollout_cuda(**prob_nr, act_mode=am_id, trace_mode=TRACE_DIFF, plast_mode=PLAST_MLP, return_state=True)
        o_nr_ref = run_torch_ref(**prob_nr, act_mode=am_id, trace_mode=TRACE_DIFF, plast_mode=PLAST_MLP, return_state=True)
        assert float((o_nr_hand["W"] - prob_nr["W0"]).abs().max().item()) == 0.0
        assert float((o_nr_mlp["W"] - prob_nr["W0"]).abs().max().item()) > 1e-4, f"PLAST_MLP failed non-ready update on {am_name}"
        nr_diff = float((o_nr_mlp["W"] - o_nr_ref["W"]).abs().max().item())
        assert nr_diff < atol, f"PLAST_MLP non-ready parity diff={nr_diff:.3e} on {am_name}"
        report["max_diff"] = max(report["max_diff"], nr_diff)

        # 3-type Exc/Inhib/Motor f_plast independence (zero cross-talk) check
        nt_t = prob_mlp["node_type"]
        for only_t in (0, 1, 2):
            prob_iso = dict(prob_mlp)
            w2_iso = torch.zeros_like(prob_mlp["w2_pl"])
            w2_iso[:, only_t, :] = prob_mlp["w2_pl"][:, only_t, :]
            prob_iso["w2_pl"] = w2_iso
            o_iso = run_v2_rollout_cuda(
                **prob_iso, act_mode=am_id, trace_mode=TRACE_DIFF, plast_mode=PLAST_MLP, return_state=True
            )
            dw_abs = (o_iso["W"] - prob_mlp["W0"]).abs()
            for chk_t in (0, 1, 2):
                mask_t = nt_t == chk_t
                max_dw_t = float(dw_abs[mask_t].max().item())
                if chk_t == only_t:
                    assert max_dw_t > 1e-5, f"PLAST_MLP type {only_t} failed to update on {am_name}"
                else:
                    assert max_dw_t == 0.0, f"PLAST_MLP cross-talk from type {only_t} to {chk_t}: {max_dw_t}"

    # 3) Multi-scale parity (192 / 384 / 768 / 1152) x 3 act_mode x 2 trace_mode x 2 plast_mode
    #    + exact 0.0 chunk_trials invariance + exact 0.0 state_bufs split-horizon invariance
    for nm in n_mids:
        for am_name, am_id in ACT_MAP.items():
            for pm_name, pm_id in PLAST_MAP.items():
                for tm_name, tm_id in TRACE_MAP.items():
                    prob = _make_synthetic_v2_problem(
                        B=4, n_mid=nm, K=25, seed=500 + nm + am_id * 17 + tm_id * 3 + pm_id * 101, device=dev, act_mode=am_id
                    )
                    prob.pop("shuffled_rewards")
                    common_kw = dict(**prob, act_mode=am_id, trace_mode=tm_id, plast_mode=pm_id, record_traces=True, return_state=True)

                    out_single = run_v2_rollout_cuda(**common_kw, chunk_trials=25, gpu_profile=gpu_profile)
                    out_chunk = run_v2_rollout_cuda(**common_kw, chunk_trials=7, gpu_profile=gpu_profile)
                    out_ref = run_torch_ref(**common_kw)

                    chunk_d = max(
                        float((out_single[k_n] - out_chunk[k_n]).abs().max().item())
                        for k_n in ("reward_sum", "score_sum", "dead_cnt", "act_cnt", "rec_rew", "h", "u", "p_src", "W", "e", "r_bar")
                    )
                    assert chunk_d == 0.0, f"Chunk invariance drift {chunk_d} on n{nm}_{am_name}_{tm_name}_{pm_name}"

                    out_h1 = run_v2_rollout_cuda(**common_kw, k_start=0, k_end=12, chunk_trials=5, gpu_profile=gpu_profile)
                    sb = {
                        k_n: out_h1[k_n].clone()
                        for k_n in ("W", "e", "u", "h", "p_src", "r_bar", "reward_sum", "score_sum", "dead_cnt", "act_cnt")
                    }
                    out_h2 = run_v2_rollout_cuda(
                        **common_kw, k_start=12, k_end=25, chunk_trials=6, gpu_profile=gpu_profile, state_bufs=sb
                    )
                    split_d = max(
                        float((out_single[k_n] - out_h2[k_n]).abs().max().item())
                        for k_n in ("reward_sum", "score_sum", "dead_cnt", "act_cnt", "h", "u", "p_src", "W", "e", "r_bar")
                    )
                    rec_rew_split = torch.cat([out_h1["rec_rew"], out_h2["rec_rew"]], dim=0)
                    split_d = max(split_d, float((out_single["rec_rew"] - rec_rew_split).abs().max().item()))
                    assert split_d == 0.0, f"Split state_bufs drift {split_d} on n{nm}_{am_name}_{tm_name}_{pm_name}"

                    hit_diff = int((out_single["rec_ht"].to(torch.int32) - out_ref["rec_ht"].to(torch.int32)).abs().max().item())
                    max_d = max(
                        float((out_single[k_n] - out_ref[k_n]).abs().max().item())
                        for k_n in ("reward_sum", "score_sum", "h", "u", "p_src", "W", "e", "r_bar")
                    )
                    report["max_diff"] = max(report["max_diff"], max_d)
                    report["max_hit_diff"] = max(report["max_hit_diff"], hit_diff)
                    report["cases"].append({
                        "case": f"n{nm}_{am_name}_{tm_name}_{pm_name}",
                        "hit_diff": hit_diff,
                        "max_diff": max_d,
                        "chunk_diff": chunk_d,
                        "split_diff": split_d,
                    })
                    assert hit_diff == 0 and max_d < atol, (nm, am_name, tm_name, pm_name, hit_diff, max_d)

    # 4) Exact tax_neg005 reward-shift invariance across all 3 activation modes x 2 plast modes
    tax_res: dict[str, Any] = {}
    for am_name, am_id in ACT_MAP.items():
        for pm_name, pm_id in PLAST_MAP.items():
            prob_tax = _make_synthetic_v2_problem(B=4, n_mid=384, K=30, seed=901 + am_id * 7 + pm_id, device=dev, act_mode=am_id)
            prob_tax.pop("shuffled_rewards")
            o_base = run_v2_rollout_cuda(
                **prob_tax, act_mode=am_id, trace_mode=TRACE_DIFF, plast_mode=pm_id,
                r_hit=1.0, r_miss=-1.0, r_off=0.0, gpu_profile=gpu_profile, record_traces=True, return_state=True,
            )
            o_tax = run_v2_rollout_cuda(
                **prob_tax, act_mode=am_id, trace_mode=TRACE_DIFF, plast_mode=pm_id,
                r_hit=0.95, r_miss=-1.05, r_off=-0.05, gpu_profile=gpu_profile, record_traces=True, return_state=True,
            )
            tax_hit_diff = int((o_base["rec_ht"].to(torch.int32) - o_tax["rec_ht"].to(torch.int32)).abs().max().item())
            tax_w_diff = float((o_base["W"] - o_tax["W"]).abs().max().item())
            assert tax_hit_diff == 0 and tax_w_diff < 5e-5, (am_name, pm_name, tax_hit_diff, tax_w_diff)
            tax_res[f"{am_name}_{pm_name}"] = {"hit_diff": tax_hit_diff, "w_diff": tax_w_diff}
    report["tax_neg005"] = tax_res

    # 5) Pure FP32 dual_perm (S_16 + M_4) exact 0.0 equivariance across all 3 act x 2 trace x 2 plast
    dp_res: dict[str, Any] = {}
    for am_name, am_id in ACT_MAP.items():
        for pm_name, pm_id in PLAST_MAP.items():
            for tm_name, tm_id in TRACE_MAP.items():
                n_mid_dp = 384
                n_tis_dp = n_mid_dp + A_PORTS
                prob_dp = _make_synthetic_v2_problem(
                    B=2, n_mid=n_mid_dp, K=30, seed=1200 + am_id * 11 + tm_id * 3 + pm_id * 29, device=dev, act_mode=am_id
                )
                prob_dp.pop("shuffled_rewards")
                g_p = torch.Generator(device="cpu").manual_seed(77 + am_id * 5 + tm_id + pm_id * 13)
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

                o_orig = run_v2_rollout_cuda(
                    **prob_dp, act_mode=am_id, trace_mode=tm_id, plast_mode=pm_id,
                    gpu_profile=gpu_profile, record_traces=True, return_state=True,
                )
                o_perm = run_v2_rollout_cuda(
                    nb_pk=pk_new,
                    W0=prob_dp["W0"][:, tis_perm, :].contiguous(),
                    n_p4=prob_dp["n_p4"][:, tis_perm, :].contiguous(),
                    g_d_ticks=prob_dp["g_d_ticks"],
                    g_lam_r=prob_dp["g_lam_r"],
                    g_lam_pre=prob_dp["g_lam_pre"],
                    w1_pl=prob_dp["w1_pl"],
                    w2_pl=prob_dp["w2_pl"],
                    node_type=prob_dp["node_type"][:, tis_perm].contiguous(),
                    obs_unit=obs_new,
                    target_unit=tgt_new,
                    ready_unit=prob_dp["ready_unit"],
                    phase_unit=prob_dp["phase_unit"],
                    score_mask=prob_dp["score_mask"],
                    act_mode=am_id,
                    trace_mode=tm_id,
                    plast_mode=pm_id,
                    gpu_profile=gpu_profile,
                    record_traces=True,
                    return_state=True,
                )
                dp_hit = int((o_orig["rec_ht"].to(torch.int32) - o_perm["rec_ht"].to(torch.int32)).abs().max().item())
                dp_u = float((o_orig["u"][:, tis_perm] - o_perm["u"]).abs().max().item())
                dp_p = float((o_orig["p_src"][:, src_perm] - o_perm["p_src"]).abs().max().item())
                dp_w = float((o_orig["W"][:, tis_perm, :] - o_perm["W"]).abs().max().item())
                assert dp_hit == 0 and dp_u == 0.0 and dp_p == 0.0 and dp_w == 0.0, (
                    f"dual_perm drift on {am_name}_{tm_name}_{pm_name}: hit={dp_hit}, u={dp_u}, p={dp_p}, w={dp_w}"
                )
                dp_res[f"{am_name}_{tm_name}_{pm_name}"] = {"hit_diff": dp_hit, "u_diff": dp_u, "p_diff": dp_p, "w_diff": dp_w}
    report["dual_perm"] = dp_res

    if verbose:
        a_h = report["kernel_attrs"]["n768_postanh_diff_hand_pl1_na1"]
        a_m = report["kernel_attrs"]["n768_postanh_diff_mlp_pl1_na1"]
        a_lm = report["kernel_attrs"]["n768_lif_diff_mlp_pl1_na1"]
        a_dw = report["dev_wire_attrs"]["n768"]
        print(
            f"[Celltype V2 CUDA Parity PASS ({ref_source})] arch={a_h['arch']} "
            f"n768_hand(regs={a_h['num_regs']} spill={a_h['local_spill_bytes']}B smem={a_h['shared_bytes']}B) "
            f"n768_mlp(regs={a_m['num_regs']} spill={a_m['local_spill_bytes']}B smem={a_m['shared_bytes']}B) "
            f"n768_lif_mlp(regs={a_lm['num_regs']} spill={a_lm['local_spill_bytes']}B smem={a_lm['shared_bytes']}B) "
            f"dev_wire(regs={a_dw['num_regs']} spill={a_dw['local_spill_bytes']}B) | "
            f"kernels={len(report['kernel_attrs'])} cases={len(report['cases'])} "
            f"max_hit_diff={report['max_hit_diff']} max_diff={report['max_diff']:.3e} | dual_perm=0.0",
            flush=True,
        )
    return report


def benchmark_v2_cuda_throughput(
    *,
    device: torch.device | str = "cuda",
    b_size: int = 768,
    n_mid: int = 768,
    k_ticks: int = 2400,
    d_ticks_val: int = 12,
    act_mode: int | str = "postanh",
    trace_mode: int | str = "diff",
    plast_mode: int | str = "hand",
    chunk_trials: int = 0,
    gpu_profile: str = "auto",
) -> dict[str, Any]:
    """Measure real warm-state GPU rollout wall time (equivalent to 1 full generation eval `B=192x4`)."""
    enforce_pure_fp32()
    dev = torch.device(device)
    am = normalize_act_mode(act_mode)
    tm = normalize_trace_mode(trace_mode)
    pm = normalize_plast_mode(plast_mode)
    prob = _make_synthetic_v2_problem(B=b_size, n_mid=n_mid, K=k_ticks, seed=4242, device=dev, act_mode=am)
    prob.pop("shuffled_rewards")
    prob["g_d_ticks"] = torch.full((b_size,), int(d_ticks_val), dtype=torch.int32, device=dev)

    run_v2_rollout_cuda(
        **prob, act_mode=am, trace_mode=tm, plast_mode=pm, chunk_trials=chunk_trials, gpu_profile=gpu_profile
    )
    torch.cuda.synchronize(dev)

    t0 = time.perf_counter()
    run_v2_rollout_cuda(
        **prob, act_mode=am, trace_mode=tm, plast_mode=pm, chunk_trials=chunk_trials, gpu_profile=gpu_profile
    )
    torch.cuda.synchronize(dev)
    dt_s = time.perf_counter() - t0

    attrs = probe_v2_kernel_attrs(
        n_mid=n_mid, act_mode=am, trace_mode=tm, plast_mode=pm, plastic=True, no_abl=True,
        gpu_profile=gpu_profile, device=dev,
    )
    eff_chunk = (
        chunk_trials
        if (chunk_trials and chunk_trials > 0)
        else suggest_v2_chunk_trials(
            d_ticks_val, gpu_profile=gpu_profile, total_ticks=k_ticks, b_size=b_size,
            n_mid=n_mid, act_mode=am, plast_mode=pm,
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
        "plast_mode": pm,
        "chunk_trials": int(eff_chunk),
        "wall_s": float(dt_s),
        "microsteps_per_sec": float(b_size * k_ticks * d_ticks_val) / max(dt_s, 1e-9),
        "attrs": attrs,
    }


__all__ = [
    "P_DIM",
    "A_PORTS",
    "K_IN",
    "K_CAND",
    "TYPE_EXC",
    "TYPE_INHIB",
    "EDGE_KIND_SENS_MOT",
    "N_CELL_TYPES",
    "ACT_BITANH",
    "ACT_POSTANH",
    "ACT_LIF",
    "ACT_MAP",
    "TRACE_STATE",
    "TRACE_DIFF",
    "TRACE_MAP",
    "PLAST_HAND",
    "PLAST_MLP",
    "PLAST_MAP",
    "N_PLAST_TYPES",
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
    "ABL_HOLD_INPUT",
    "ALL_V2_GPU_PROFILES",
    "DEV_WIRE_MAX_N_SRC",
    "enforce_pure_fp32",
    "normalize_act_mode",
    "normalize_trace_mode",
    "normalize_plast_mode",
    "pack_ablate_flags",
    "v2_detect_gpu_profile",
    "resolve_v2_gpu_profile",
    "suggest_v2_chunk_trials",
    "suggest_v2_max_eval_b",
    "build_v2_cuda_source",
    "build_v2_dev_wire_cuda_source",
    "probe_v2_kernel_attrs",
    "get_v2_kernel_attrs",
    "get_v2_dev_wire_attrs",
    "probe_v2_dev_wire_kernel_attrs",
    "run_v2_develop_wire_cuda",
    "run_v2_rollout_cuda",
    "verify_v2_cuda_parity",
    "benchmark_v2_cuda_throughput",
]


if __name__ == "__main__":
    rep = verify_v2_cuda_parity(verbose=True)
    for k_name, a in sorted(rep["kernel_attrs"].items()):
        print(
            f"  {k_name:38s}: rm={a['reg_mode']} bt={a['block_threads']:4d} "
            f"regs={a['num_regs']:2d} spill={a['local_spill_bytes']}B "
            f"smem={a['shared_bytes']:5d}B blk/sm={a['active_blks_per_sm']}"
        )
    for k_name, a in sorted(rep["dev_wire_attrs"].items()):
        print(
            f"  dev_wire_{k_name:29s}: bt={a['block_threads']:4d} "
            f"regs={a['num_regs']:2d} spill={a['local_spill_bytes']}B "
            f"smem={a['shared_bytes']:5d}B blk/sm={a['active_blks_per_sm']}"
        )
