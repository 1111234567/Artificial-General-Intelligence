"""Pure-FP32 zero-dependency NVRTC CUDA C++ kernel backend for Celltype Graph V0 (06-celltype-graph) 5-Cell-Type Neural Dynamics.

Zero external runtime dependencies (uses PyTorch's bundled NVRTC + system CUDA driver via `ctypes`,
atomic SHA-256 `.cubin`/`.ptx` disk cache, PyTorch zero-copy stream interop).

Hard numerical & hardware invariants:
  - Strict IEEE-754 FP32: `allow_tf32=False`, NVRTC `--fmad=false`, zero `--use_fast_math`.
  - Binary buffer pointers (`nvrtcGetCUBIN`, `nvrtcGetPTX`, `cuModuleLoadData`) strictly `c_void_p`.
  - Zero `#pragma unroll` inside `#define` macros.
  - Mandatory `cuFuncGetAttribute` check asserting `local_spill_bytes == 0` and `0 < num_regs <= 255`
    (targeting `<= 68 regs/thread`, `SMEM <= 8 KB` on standard & expanded brains).
  - Adaptive multi-scale execution supporting arbitrary `n_mid` (e.g., `192 / 384 / 768 / 1152`):
      * `REG_MODE=1` (`n_tis <= 1024`, 1 node/thread, `w[12]+e[12]+pk6[6]` register-resident).
      * `REG_MODE=2` (`n_tis <= 1024`, fallback if `REG_MODE=1` exceeds reg budget: `pk` via `__ldg`).
      * `REG_MODE=0` (`n_tis > 1024`, coalesced `[B, 12, N_tis]` L2-resident stride kernel with
        `h_reg[4]` register buffering, keeping `SMEM <= 5 KB` and `0 B spill` up to `n_tis <= 3072`).
  - Dual-GPU adaptation: Windows WDDM TDR-safe chunking on `sm_89` (RTX 4060 Ti) vs single-launch
    full-horizon execution on headless Linux `sm_120` (Colab G4 RTX PRO 6000 Blackwell).
  - Bit-aligned 5-type forward + decoupled trace + 3 readouts (`ro4_direct`, `ro2_sign`, `ro4_wta`
    with deterministic 23-bit `pcg_u01` Gumbel sampling & `sorted_sum4`) + `Mod` credit plasticity.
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
# Public Constants (strictly aligned with celltype_v0_model.py)
# ---------------------------------------------------------------------------

P_DIM: int = 16
K_IN: int = 12

TYPE_DRIVE: int = 0
TYPE_MUL: int = 1
TYPE_GATE: int = 2
TYPE_INHIB: int = 3
TYPE_MOD: int = 4
N_CELL_TYPES: int = 5

READOUT_RO4_DIRECT: int = 0
READOUT_RO2_SIGN: int = 1
READOUT_RO4_WTA: int = 2
READOUT_MAP: dict[str, int] = {
    "ro4_direct": READOUT_RO4_DIRECT,
    "ro2_sign": READOUT_RO2_SIGN,
    "ro4_wta": READOUT_RO4_WTA,
}

PHASE_CUE1: int = 0
PHASE_DIST: int = 1
PHASE_CUE2: int = 2
PHASE_READY: int = 3
PHASE_CTX: int = 4

# Ablation & runtime control bitmask (`ablate_flags = 0` is standard plastic pulse run)
ABL_NO_PLAST: int = 1 << 0
ABL_OMIT_SENSORY: int = 1 << 1
ABL_OMIT_CTX: int = 1 << 2
ABL_OMIT_CUE1: int = 1 << 3
ABL_FREEZE_MID_PLAST: int = 1 << 4
ABL_MUL: int = 1 << 5
ABL_GATE: int = 1 << 6
ABL_INHIB: int = 1 << 7
ABL_MOD: int = 1 << 8
ABL_PAIRED_HALVES: int = 1 << 9
ABL_HOLD_INPUT: int = 1 << 10

ALL_V10B_GPU_PROFILES: tuple[str, ...] = ("auto", "sm89", "4060ti", "l4", "sm120", "g4", "generic")

CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK: int = 0
CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES: int = 1
CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES: int = 3
CU_FUNC_ATTRIBUTE_NUM_REGS: int = 4
CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: int = 8

_NVRTC_DLL: ctypes.CDLL | None = None
_CUDA_DLL: ctypes.CDLL | None = None
_NVRTC_NAME: str = ""
_KERNEL_CACHE: dict[tuple[Any, ...], tuple[ctypes.c_void_p, ctypes.c_void_p, dict[str, Any]]] = {}

_KERNEL_VERSION_TAG: str = "v10b_celltypes_k12_fp32_v4"


# ---------------------------------------------------------------------------
# Pure IEEE-754 FP32 Enforcement & Bitmask Helpers
# ---------------------------------------------------------------------------

def enforce_pure_fp32() -> None:
    """Disable TF32 globally across PyTorch CUDA matmul & cuDNN for strict IEEE-754 FP32 parity."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")


def normalize_readout_mode(readout_mode: int | str) -> int:
    if isinstance(readout_mode, int):
        if readout_mode not in (0, 1, 2):
            raise ValueError(f"Unsupported readout_mode int: {readout_mode} (expected 0, 1, or 2)")
        return int(readout_mode)
    key = str(readout_mode).strip().lower()
    if key not in READOUT_MAP:
        raise ValueError(f"Unsupported readout_mode: {readout_mode!r} (expected one of {tuple(READOUT_MAP)})")
    return READOUT_MAP[key]


def pack_ablate_flags(
    ablate_flags: int = 0,
    *,
    plastic: bool | None = None,
    omit_sensory: bool = False,
    omit_ctx: bool = False,
    omit_cue1: bool = False,
    freeze_mid_plast: bool = False,
    ablate_mul: bool = False,
    ablate_gate: bool = False,
    ablate_inhib: bool = False,
    ablate_mod: bool = False,
    paired_halves: bool = False,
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
    if ablate_mul:
        flags |= ABL_MUL
    if ablate_gate:
        flags |= ABL_GATE
    if ablate_inhib:
        flags |= ABL_INHIB
    if ablate_mod:
        flags |= ABL_MOD
    if paired_halves:
        flags |= ABL_PAIRED_HALVES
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
# Bit-Identical PyTorch Deterministic Helpers (`pcg_u01` & `sorted_sum4`)
# ---------------------------------------------------------------------------

def pcg_u01_torch(
    gumbel_seed: int,
    b_eff: torch.Tensor,
    k: int | torch.Tensor,
    m: int | torch.Tensor,
) -> torch.Tensor:
    """Stateless 32-bit unsigned hash -> strict open-interval U(0, 1) matching CUDA `pcg_u01` bit-for-bit.

    All multipliers are `< 2^31` so intermediate int64 products stay strictly non-negative `< 2^63`,
    preventing signed overflow differences between PyTorch int64 and CUDA uint32.
    Output uses 23-bit mantissa `(x >> 9) + 0.5` divided by `2^23`, strictly inside `[2^-24, 1 - 2^-24]`.
    """
    mask = 0xFFFFFFFF
    seed_u = int(gumbel_seed) & mask
    b_u = b_eff.to(torch.int64) & mask
    k_u = (int(k) & mask) if isinstance(k, int) else (k.to(torch.int64) & mask)
    m_u = (int(m) & mask) if isinstance(m, int) else (m.to(torch.int64) & mask)

    x = (seed_u * 747796405 + 1274126177) & mask
    x = (x ^ ((b_u * 374761393) & mask)) & mask
    x = (((x >> 16) ^ x) * 0x45D9F3B) & mask
    km = ((k_u * 668265263) + (m_u * 1597334677)) & mask
    x = (x ^ km) & mask
    x = (((x >> 16) ^ x) * 0x45D9F3B) & mask
    x = ((x >> 16) ^ x) & mask
    return ((x >> 9).to(torch.float32) + 0.5) * (1.0 / 8388608.0)


def sorted_sum4_torch(x4: torch.Tensor) -> torch.Tensor:
    """Exact 5-comparator sorting network sum along last dim (size 4) for bit-exact S_4 invariance."""
    a = x4[..., 0]
    b = x4[..., 1]
    c = x4[..., 2]
    d = x4[..., 3]
    a1, b1 = torch.minimum(a, b), torch.maximum(a, b)
    c1, d1 = torch.minimum(c, d), torch.maximum(c, d)
    a2, c2 = torch.minimum(a1, c1), torch.maximum(a1, c1)
    b2, d2 = torch.minimum(b1, d1), torch.maximum(b1, d1)
    b3, c3 = torch.minimum(b2, c2), torch.maximum(b2, c2)
    return (a2 + b3) + (c3 + d2)


# ---------------------------------------------------------------------------
# Dual-GPU Profile Resolution & WDDM TDR-Safe Chunking
# ---------------------------------------------------------------------------

def resolve_v10b_gpu_profile(gpu_profile: str = "auto", props: Any | None = None) -> str:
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
        raise ValueError(f"Unsupported gpu_profile: {gpu_profile!r} (expected one of {ALL_V10B_GPU_PROFILES})")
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


def suggest_v10b_chunk_trials(
    max_d_ticks: int,
    *,
    gpu_profile: str = "auto",
    total_ticks: int = 2400,
    b_size: int = 768,
    n_mid: int = 768,
    platform: str | None = None,
) -> int:
    """Select ticks per kernel launch: full-horizon on headless Linux/G4, WDDM TDR-safe chunks on Windows.

    On Windows (`win32`), keeps every single kernel launch well under ~0.5 s even at worst-case
    `max_d_ticks = 48..64`, `B = 768..1536`, and `n_mid = 1152` (far below the 2.0 s WDDM TDR timeout).
    """
    tot = max(1, int(total_ticks))
    plat = sys.platform if platform is None else str(platform)
    prof = resolve_v10b_gpu_profile(gpu_profile)
    if plat != "win32" or prof == "sm120":
        return tot

    # Conservative work budget per Windows WDDM launch (empirically calibrated on RTX 4060 Ti sm_89)
    d_m = max(1, int(max_d_ticks))
    b_eff = max(1, int(b_size))
    n_scale = max(1.0, float(n_mid) / 768.0)
    # Extra margin for L2 stride mode when n_mid > 1020
    stride_pen = 3.0 if int(n_mid) > 1020 else 1.0
    # Budget in (blocks * outer_ticks * d_ticks) units calibrated for <= ~0.5 s/launch on RTX 4060 Ti WDDM
    work_budget = 3_000_000.0 / (n_scale * stride_pen)
    chunk = int(work_budget // float(b_eff * d_m))
    chunk = max(8, min(tot, chunk))
    return chunk


def suggest_v10b_max_eval_b(
    *,
    gpu_profile: str = "auto",
    n_dev: int = 4,
    n_reps: int = 1,
    n_mid: int = 768,
    platform: str | None = None,
) -> int:
    """Return hardware-aligned batch size capacity for candidate rollout evaluation."""
    plat = sys.platform if platform is None else str(platform)
    prof = resolve_v10b_gpu_profile(gpu_profile)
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
        raise RuntimeError("CUDA is not available; cannot initialize V10-B NVRTC kernel backend.")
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

def build_v10b_cuda_source(
    *,
    block_threads: int,
    reg_mode: int,
    plastic: bool,
    readout_mode: int,
    max_iters: int = 4,
    min_blks: int = 1,
) -> str:
    """Build specialized pure-FP32 CUDA C++ source for V10-B 5-cell-type rollout.

    reg_mode:
      - 1: 1 node/thread (`n_tis <= BLOCK_THREADS`), `w[12] + e[12] + pk6[6]` all register-resident.
      - 2: 1 node/thread (`n_tis <= BLOCK_THREADS`), `w[12] + e[12]` in regs, `nb_pk_t` via `__ldg`.
      - 0: multi-node stride (`n_tis > 1024`), coalesced `[B, 12, N_tis]` L2-resident `W_t, e_t, nb_pk_t`
           with `h_reg[MAX_ITERS]` avoiding `sh_h_next` SMEM allocation.
    """
    bt = int(block_threads)
    rm = int(reg_mode)
    pl = 1 if plastic else 0
    ro = int(readout_mode)
    a_ports = 2 if ro == READOUT_RO2_SIGN else 4
    mi = max(1, int(max_iters))

    defs = f"""
#define BLOCK_THREADS {bt}
#define MIN_BLOCKS_PER_SM {max(1, int(min_blks))}
#define REG_MODE {rm}
#define PLASTIC {pl}
#define READOUT_MODE {ro}
#define A_PORTS {a_ports}
#define P_DIM {P_DIM}
#define K_IN {K_IN}
#define MAX_ITERS {mi}

#define TYPE_DRIVE {TYPE_DRIVE}
#define TYPE_MUL   {TYPE_MUL}
#define TYPE_GATE  {TYPE_GATE}
#define TYPE_INHIB {TYPE_INHIB}
#define TYPE_MOD   {TYPE_MOD}

#define PHASE_CUE1  {PHASE_CUE1}
#define PHASE_CTX   {PHASE_CTX}

#define ABL_NO_PLAST         {ABL_NO_PLAST}
#define ABL_OMIT_SENSORY     {ABL_OMIT_SENSORY}
#define ABL_OMIT_CTX         {ABL_OMIT_CTX}
#define ABL_OMIT_CUE1        {ABL_OMIT_CUE1}
#define ABL_FREEZE_MID_PLAST {ABL_FREEZE_MID_PLAST}
#define ABL_MUL              {ABL_MUL}
#define ABL_GATE             {ABL_GATE}
#define ABL_INHIB            {ABL_INHIB}
#define ABL_MOD              {ABL_MOD}
#define ABL_PAIRED_HALVES    {ABL_PAIRED_HALVES}
#define ABL_HOLD_INPUT       {ABL_HOLD_INPUT}
"""

    helpers = r"""
__device__ __forceinline__ float v10b_sigmoidf(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float sorted_sum4(float a, float b, float c, float d) {
    float t;
    if (a > b) { t = a; a = b; b = t; }
    if (c > d) { t = c; c = d; d = t; }
    if (a > c) { t = a; a = c; c = t; }
    if (b > d) { t = b; b = d; d = t; }
    if (b > c) { t = b; b = c; c = t; }
    return (a + b) + (c + d);
}

#if READOUT_MODE == 2
__device__ __forceinline__ float pcg_u01(unsigned int seed, int b_eff, int k, int m) {
    unsigned int x = seed * 747796405u + 1274126177u;
    x ^= (unsigned int)b_eff * 374761393u;
    x = ((x >> 16) ^ x) * 0x45d9f3bu;
    x ^= (unsigned int)k * 668265263u + (unsigned int)m * 1597334677u;
    x = ((x >> 16) ^ x) * 0x45d9f3bu;
    x = (x >> 16) ^ x;
    return ((float)(x >> 9) + 0.5f) * (1.0f / 8388608.0f);
}
#endif

__device__ __forceinline__ void v10b_commit_readout_t0(
    int b, int B, int k, int ww, int b_unit, int flags,
    float r_hit, float r_miss, float r_off,
    float lam_r, float kappa_delta, float temp_wta,
    unsigned int gumbel_seed, int gumbel_b_stride, int shuf_b_stride,
    const int* __restrict__ tgt_unit,
    const unsigned char* __restrict__ rdy_unit,
    const unsigned char* __restrict__ score_mask,
    const float* __restrict__ shuf_r,
    const float* __restrict__ gumbel_u,
    const float* sh_u_mot,
    float* sh_d_mot,
    float& sh_r_bar,
    float& sh_r_sum,
    float& sh_score_sum,
    int& sh_dead_sum,
    int& sh_act_sum,
    float& sh_delta,
    int& sh_do_plast,
    float* __restrict__ rec_rew,
    unsigned char* __restrict__ rec_cm,
    unsigned char* __restrict__ rec_ht
) {
    int kb_u = k * b_unit + ww;
    int rdy = (int)__ldg(&rdy_unit[kb_u]);
    int act = -1;
    bool valid = false;

#if READOUT_MODE == 0
    float u0 = sh_u_mot[0], u1 = sh_u_mot[1], u2 = sh_u_mot[2], u3 = sh_u_mot[3];
    bool fin = isfinite(u0) && isfinite(u1) && isfinite(u2) && isfinite(u3);
    float mx_abs = fmaxf(fmaxf(fabsf(u0), fabsf(u1)), fmaxf(fabsf(u2), fabsf(u3)));
    valid = fin && (mx_abs > 0.0f);
    if (valid) {
        float best_u = u0;
        act = 0;
        if (u1 > best_u) { best_u = u1; act = 1; }
        if (u2 > best_u) { best_u = u2; act = 2; }
        if (u3 > best_u) { best_u = u3; act = 3; }
        sh_d_mot[0] = (act == 0 ? 1.0f : 0.0f) - 0.25f;
        sh_d_mot[1] = (act == 1 ? 1.0f : 0.0f) - 0.25f;
        sh_d_mot[2] = (act == 2 ? 1.0f : 0.0f) - 0.25f;
        sh_d_mot[3] = (act == 3 ? 1.0f : 0.0f) - 0.25f;
    } else {
        sh_d_mot[0] = 0.0f; sh_d_mot[1] = 0.0f; sh_d_mot[2] = 0.0f; sh_d_mot[3] = 0.0f;
    }
#elif READOUT_MODE == 1
    float u0 = sh_u_mot[0], u1 = sh_u_mot[1];
    bool fin = isfinite(u0) && isfinite(u1);
    float mx_abs = fmaxf(fabsf(u0), fabsf(u1));
    valid = fin && (mx_abs > 0.0f);
    if (valid) {
        int b0 = (u0 > 0.0f) ? 1 : 0;
        int b1 = (u1 > 0.0f) ? 1 : 0;
        act = (b0 << 1) | b1;
        sh_d_mot[0] = b0 ? 1.0f : -1.0f;
        sh_d_mot[1] = b1 ? 1.0f : -1.0f;
    } else {
        sh_d_mot[0] = 0.0f; sh_d_mot[1] = 0.0f;
    }
#else
    bool fin = isfinite(sh_u_mot[0]) && isfinite(sh_u_mot[1]) && isfinite(sh_u_mot[2]) && isfinite(sh_u_mot[3]);
    float mx_abs = fmaxf(
        fmaxf(fabsf(sh_u_mot[0]), fabsf(sh_u_mot[1])),
        fmaxf(fabsf(sh_u_mot[2]), fabsf(sh_u_mot[3]))
    );
    valid = fin && (mx_abs > 0.0f);
    if (valid) {
        float mean_u = sorted_sum4(sh_u_mot[0], sh_u_mot[1], sh_u_mot[2], sh_u_mot[3]) * 0.25f;
        float inv_t = 1.0f / fmaxf(temp_wta, 1e-6f);
        #pragma unroll 1
        for (int m = 0; m < 4; ++m) {
            float sm = (sh_u_mot[m] - mean_u) * inv_t;
            float qm = 1.0f + sm * rsqrtf(1.0f + sm * sm);
            sh_d_mot[m] = qm * qm;
        }
        float inv_sum = 1.0f / sorted_sum4(sh_d_mot[0], sh_d_mot[1], sh_d_mot[2], sh_d_mot[3]);
        int b_eff = ((flags & ABL_PAIRED_HALVES) && (B >= 2)) ? (b % (B >> 1)) : b;
        int bg = (gumbel_u != nullptr) ? ((gumbel_b_stride == B) ? b : (b % gumbel_b_stride)) : 0;
        float best_s = -1e38f;
        act = 0;
        #pragma unroll 1
        for (int m = 0; m < 4; ++m) {
            float pm = sh_d_mot[m] * inv_sum;
            sh_d_mot[m] = -pm;
            float ur;
            if (gumbel_u != nullptr) {
                ur = __ldg(&gumbel_u[(k * gumbel_b_stride + bg) * 4 + m]);
                ur = fminf(fmaxf(ur, 1e-7f), 1.0f - 1e-7f);
            } else {
                ur = pcg_u01(gumbel_seed, b_eff, k, m);
            }
            float sc = logf(fmaxf(pm, 1e-20f)) - logf(-logf(ur));
            if (m == 0 || sc > best_s) {
                best_s = sc;
                act = m;
            }
        }
        sh_d_mot[act] += 1.0f;
    } else {
        sh_d_mot[0] = 0.0f; sh_d_mot[1] = 0.0f; sh_d_mot[2] = 0.0f; sh_d_mot[3] = 0.0f;
    }
#endif

    int hit = (rdy && valid && (act == __ldg(&tgt_unit[kb_u]))) ? 1 : 0;
    float r_env = rdy ? (hit ? r_hit : r_miss) : r_off;
    sh_r_sum += r_env;
    if (rdy) {
        if (score_mask != nullptr && __ldg(&score_mask[k])) {
            sh_score_sum += r_env;
        }
        ++sh_act_sum;
        if (!valid) {
            ++sh_dead_sum;
        }
    }
    if (rec_rew != nullptr) rec_rew[k * B + b] = r_env;
    if (rec_cm != nullptr) rec_cm[k * B + b] = (unsigned char)(rdy ? 1 : 0);
    if (rec_ht != nullptr) rec_ht[k * B + b] = (unsigned char)hit;

    sh_do_plast = 0;
    sh_delta = 0.0f;
#if PLASTIC
    if (rdy && valid) {
        float r_eff = r_env;
        if (shuf_r != nullptr) {
            int bs = (shuf_b_stride == B) ? b : (b % shuf_b_stride);
            r_eff = __ldg(&shuf_r[k * shuf_b_stride + bs]);
        }
        sh_delta = tanhf(kappa_delta * (r_eff - sh_r_bar));
        sh_r_bar = (1.0f - lam_r) * sh_r_bar + lam_r * r_eff;
        sh_do_plast = 1;
    }
#endif
}
"""

    kernel = r"""
extern "C" __global__ void __launch_bounds__(BLOCK_THREADS, MIN_BLOCKS_PER_SM) v10b_rollout_chunk(
    int k_start,
    int k_end,
    int B,
    int n_mid,
    int n_tis,
    int b_unit,
    int flags,
    float r_hit,
    float r_miss,
    float r_off,
    unsigned int gumbel_seed,
    int gumbel_b_stride,
    int shuf_b_stride,
    const int* __restrict__ d_ticks_b,
    const float* __restrict__ lam_r_b,
    const float* __restrict__ kappa_delta_b,
    const float* __restrict__ beta_glob_b,
    const float* __restrict__ temp_wta_b,
    const float* __restrict__ obs_unit,
    const int* __restrict__ tgt_unit,
    const unsigned char* __restrict__ rdy_unit,
    const signed char* __restrict__ phase_unit,
    const unsigned char* __restrict__ score_mask,
    const float* __restrict__ shuf_r,
    const float* __restrict__ gumbel_u,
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
    const float4* __restrict__ W_mod_in_f4,
    const float* __restrict__ a_act_b,
    const float* __restrict__ lam_u_logit_b,
    const float* __restrict__ eta_w_b,
    const float* __restrict__ lam_e_tick_b,
    const float* __restrict__ lam_w_b,
    float* __restrict__ g_h,
    float* __restrict__ g_u,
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

    // Dynamic SMEM:
    //   - REG_MODE >= 1: ping-pong double buffer `2 * (P_DIM + n_tis)` floats (1 barrier/microstep,
    //     dead buffer reused for `sh_mod` at commit plasticity, <= 6.5 KB for n_mid=768).
    //   - REG_MODE == 0: single buffer `P_DIM + n_tis` floats aliased with `sh_mod` (<= 4.8 KB for n_mid=1152).
    extern __shared__ float sh_dyn[];
    __shared__ float sh_u_mot[4];
    __shared__ float sh_d_mot[4];
    __shared__ float sh_lam_r, sh_kappa_delta, sh_beta_glob, sh_temp_wta;
    __shared__ float sh_inv_D, sh_r_bar, sh_r_sum, sh_score_sum, sh_delta;
    __shared__ int sh_dticks, sh_ww, sh_dead_sum, sh_act_sum, sh_do_plast;

    if (tid == 0) {
        int dt_i = d_ticks_b[b];
        if (dt_i < 1) dt_i = 1;
        sh_dticks = dt_i;
        sh_inv_D = 1.0f / (float)dt_i;
        sh_ww = b % b_unit;
        sh_lam_r = lam_r_b[b];
        sh_kappa_delta = kappa_delta_b[b];
        sh_beta_glob = beta_glob_b[b];
        sh_temp_wta = temp_wta_b[b];
        sh_r_bar = g_r_bar[b];
        sh_r_sum = g_reward_sum[b];
        sh_score_sum = g_score_sum[b];
        sh_dead_sum = 0;
        sh_act_sum = 0;
        sh_delta = 0.0f;
        sh_do_plast = 0;
    }

#if REG_MODE >= 1
    int stride_src = P_DIM + n_tis;
    float* sh_buf0 = sh_dyn;
    float* sh_buf1 = sh_dyn + stride_src;
    for (int j = tid; j < n_tis; j += BLOCK_THREADS) {
        float hj0 = g_h[b * n_tis + j];
        sh_buf0[P_DIM + j] = hj0;
    }
    if (tid < P_DIM) {
        sh_buf0[tid] = 0.0f;
        sh_buf1[tid] = 0.0f;
    }
    __syncthreads();

    // 1 thread == 1 tissue node (`tid < n_tis`), weights & traces 100% register-resident across chunk.
    bool active = (tid < n_tis);
    int bj = b * n_tis + tid;
    float u_reg = active ? g_u[bj] : 0.0f;
    float h_reg = active ? sh_buf0[P_DIM + tid] : 0.0f;
    float a_act_j = active ? __ldg(&a_act_b[bj]) : 0.0f;
    float lu_logit_j = active ? __ldg(&lam_u_logit_b[bj]) : 0.0f;
    float alpha_base_j = active ? v10b_sigmoidf(lu_logit_j) : 0.0f;

    float w[K_IN];
  #if PLASTIC
    float e[K_IN];
  #endif
  #if REG_MODE == 1
    unsigned int pk6[K_IN / 2];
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
    int cur_buf = 0;
    __syncthreads();

    #pragma unroll 1
    for (int k = k_start; k < k_end; ++k) {
        float* sh_cur0 = (cur_buf == 0) ? sh_buf0 : sh_buf1;
        float* sh_nxt0 = (cur_buf == 0) ? sh_buf1 : sh_buf0;
        if (tid < P_DIM) {
            bool zero_s = (flags & ABL_OMIT_SENSORY) != 0;
            if (!zero_s && phase_unit != nullptr && (flags & (ABL_OMIT_CTX | ABL_OMIT_CUE1))) {
                int ph = (int)__ldg(&phase_unit[k * b_unit + sh_ww]);
                if (((flags & ABL_OMIT_CTX) && ph == PHASE_CTX) || ((flags & ABL_OMIT_CUE1) && ph == PHASE_CUE1)) {
                    zero_s = true;
                }
            }
            float sv = zero_s ? 0.0f : __ldg(&obs_unit[(k * b_unit + sh_ww) * P_DIM + tid]);
            sh_cur0[tid] = sv;
            sh_nxt0[tid] = (flags & ABL_HOLD_INPUT) ? sv : 0.0f;
        }
        __syncthreads();

        int dticks = sh_dticks;
        #pragma unroll 1
        for (int tau = 0; tau < dticks; ++tau) {
            float* sh_cur = (cur_buf == 0) ? sh_buf0 : sh_buf1;
            float* sh_nxt = (cur_buf == 0) ? sh_buf1 : sh_buf0;
            if (tau == 1 && ((flags & ABL_HOLD_INPUT) == 0) && tid < P_DIM) {
                sh_nxt[tid] = 0.0f;
            }

            if (active) {
                float z_drv = 0.0f, z_mul = 0.0f, z_gate = 0.0f, z_inh = 0.0f;
  #if REG_MODE == 2
                int b_tbase = b * K_IN * n_tis + tid;
  #endif
                #pragma unroll
                for (int r = 0; r < K_IN; ++r) {
  #if REG_MODE == 1
                    unsigned int pk = (r & 1) ? (pk6[r >> 1] >> 16) : (pk6[r >> 1] & 0xFFFFu);
  #else
                    unsigned int pk = (unsigned int)__ldg(&nb_pk_t[b_tbase + r * n_tis]);
  #endif
                    int stype = (int)(pk >> 12);
                    if (stype != TYPE_MOD) {
                        int sidx = (int)(pk & 0xFFFu);
                        float hi = sh_cur[sidx];
                        float wr = w[r];
                        float m_wh = wr * hi;
                        if (stype == TYPE_DRIVE) z_drv += m_wh;
                        if (stype == TYPE_MUL)   z_mul += m_wh;
                        if (stype == TYPE_GATE)  z_gate += m_wh;
                        if (stype == TYPE_INHIB) z_inh += fmaxf(wr, 0.0f) * (hi * hi);
                    }
                }
                if (flags & ABL_MUL) z_mul = 0.0f;
                if (flags & ABL_GATE) z_gate = 0.0f;
                if (flags & ABL_INHIB) z_inh = 0.0f;

                float mul_gain = (z_mul != 0.0f) ? (1.0f + tanhf(z_mul)) : 1.0f;
                float z_num = mul_gain * z_drv;
                float z_eff = (z_inh != 0.0f) ? (z_num / (1.0f + z_inh)) : z_num;
                float alpha = (z_gate != 0.0f) ? v10b_sigmoidf(lu_logit_j + z_gate) : alpha_base_j;
                u_reg = (1.0f - alpha) * u_reg + alpha * z_eff;
                h_reg = tanhf(a_act_j * u_reg);
                sh_nxt[P_DIM + tid] = h_reg;

  #if PLASTIC
                if (tau == 0) {
                    float decay = 1.0f - __ldg(&lam_e_tick_b[bj]);
                    float sc = sh_inv_D * h_reg;
                    #pragma unroll
                    for (int r = 0; r < K_IN; ++r) {
    #if REG_MODE == 1
                        unsigned int pk = (r & 1) ? (pk6[r >> 1] >> 16) : (pk6[r >> 1] & 0xFFFFu);
    #else
                        unsigned int pk = (unsigned int)__ldg(&nb_pk_t[b_tbase + r * n_tis]);
    #endif
                        int stype = (int)(pk >> 12);
                        if (stype != TYPE_MOD) {
                            int sidx = (int)(pk & 0xFFFu);
                            e[r] = decay * e[r] + sc * sh_cur[sidx];
                        }
                    }
                } else if (h_reg != 0.0f) {
                    float sc = sh_inv_D * h_reg;
                    #pragma unroll
                    for (int r = 0; r < K_IN; ++r) {
    #if REG_MODE == 1
                        unsigned int pk = (r & 1) ? (pk6[r >> 1] >> 16) : (pk6[r >> 1] & 0xFFFFu);
    #else
                        unsigned int pk = (unsigned int)__ldg(&nb_pk_t[b_tbase + r * n_tis]);
    #endif
                        int stype = (int)(pk >> 12);
                        if (stype != TYPE_MOD) {
                            int sidx = (int)(pk & 0xFFFu);
                            e[r] = e[r] + sc * sh_cur[sidx];
                        }
                    }
                }
  #endif
                if (tau == dticks - 1 && tid >= n_mid) {
                    sh_u_mot[tid - n_mid] = u_reg;
                }
            }
            __syncthreads();

            if (tau == dticks - 1) {
                if (tid == 0) {
                    v10b_commit_readout_t0(
                        b, B, k, sh_ww, b_unit, flags,
                        r_hit, r_miss, r_off,
                        sh_lam_r, sh_kappa_delta, sh_temp_wta,
                        gumbel_seed, gumbel_b_stride, shuf_b_stride,
                        tgt_unit, rdy_unit, score_mask, shuf_r, gumbel_u,
                        sh_u_mot, sh_d_mot,
                        sh_r_bar, sh_r_sum, sh_score_sum,
                        sh_dead_sum, sh_act_sum, sh_delta, sh_do_plast,
                        rec_rew, rec_cm, rec_ht
                    );
                }
                __syncthreads();

  #if PLASTIC
                if (sh_do_plast) {
                    bool mod_on = ((flags & ABL_MOD) == 0);
                    if (mod_on) {
                        if (tid < n_mid) {
                            float4 wm = __ldg(&W_mod_in_f4[b * n_mid + tid]);
    #if A_PORTS == 4
                            float smod = sorted_sum4(
                                wm.x * sh_d_mot[0],
                                wm.y * sh_d_mot[1],
                                wm.z * sh_d_mot[2],
                                wm.w * sh_d_mot[3]
                            );
    #else
                            float smod = wm.x * sh_d_mot[0] + wm.y * sh_d_mot[1];
    #endif
                            sh_cur[tid] = tanhf(a_act_j * smod);
                        }
                        __syncthreads();
                    }

                    if (active) {
                        bool is_mot = (tid >= n_mid);
                        bool do_upd = is_mot || ((flags & ABL_FREEZE_MID_PLAST) == 0);
                        if (do_upd) {
                            float L_j;
                            if (is_mot) {
    #if READOUT_MODE == 1
                                L_j = sh_delta;
    #else
                                L_j = sh_delta * sh_d_mot[tid - n_mid];
    #endif
                            } else {
                                float z_mod = 0.0f;
                                if (mod_on) {
    #if REG_MODE == 2
                                    int b_tbase = b * K_IN * n_tis + tid;
    #endif
                                    #pragma unroll
                                    for (int r = 0; r < K_IN; ++r) {
    #if REG_MODE == 1
                                        unsigned int pk = (r & 1) ? (pk6[r >> 1] >> 16) : (pk6[r >> 1] & 0xFFFFu);
    #else
                                        unsigned int pk = (unsigned int)__ldg(&nb_pk_t[b_tbase + r * n_tis]);
    #endif
                                        if ((int)(pk >> 12) == TYPE_MOD) {
                                            int m_idx = (int)(pk & 0xFFFu) - P_DIM;
                                            if (m_idx >= 0 && m_idx < n_mid) {
                                                z_mod += w[r] * sh_cur[m_idx];
                                            }
                                        }
                                    }
                                }
                                L_j = sh_delta * (sh_beta_glob + tanhf(z_mod));
                            }

                            float w_dec = 1.0f - __ldg(&lam_w_b[bj]) * (h_reg * h_reg);
                            float eta_j = __ldg(&eta_w_b[bj]);
    #if REG_MODE == 2
                            int b_tbase = b * K_IN * n_tis + tid;
    #endif
                            #pragma unroll
                            for (int r = 0; r < K_IN; ++r) {
    #if REG_MODE == 1
                                unsigned int pk = (r & 1) ? (pk6[r >> 1] >> 16) : (pk6[r >> 1] & 0xFFFFu);
    #else
                                unsigned int pk = (unsigned int)__ldg(&nb_pk_t[b_tbase + r * n_tis]);
    #endif
                                int stype = (int)(pk >> 12);
                                if (stype != TYPE_MOD) {
                                    float wn = w_dec * w[r] + eta_j * tanhf(L_j * e[r]);
                                    if (stype == TYPE_INHIB) {
                                        wn = fmaxf(wn, 0.0f);
                                    }
                                    w[r] = wn;
                                }
                            }
                        }
                    }
                    if (mod_on) {
                        __syncthreads();
                    }
                }
  #endif
            }
            cur_buf ^= 1;
        }
    }

    if (active) {
        g_u[bj] = u_reg;
        g_h[bj] = h_reg;
        int base_e = bj * K_IN;
        #pragma unroll
        for (int r = 0; r < K_IN; ++r) {
            g_W[base_e + r] = w[r];
  #if PLASTIC
            g_e[base_e + r] = e[r];
  #endif
        }
    }

#else
    float* sh_h = sh_dyn;
    for (int j = tid; j < n_tis; j += BLOCK_THREADS) {
        sh_h[P_DIM + j] = g_h[b * n_tis + j];
    }
    if (tid < P_DIM) {
        sh_h[tid] = 0.0f;
    }
    __syncthreads();
    // REG_MODE == 0: Dynamic large-brain stride path (`n_tis > 1024`, up to `MAX_ITERS * BLOCK_THREADS`),
    // coalesced `[B, K_IN, n_tis]` L2-resident weights & traces, zero `sh_h_next` SMEM via `h_reg[MAX_ITERS]`.
    float h_reg[MAX_ITERS];
    #pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
        int j = tid + it * BLOCK_THREADS;
        h_reg[it] = (j < n_tis) ? sh_h[P_DIM + j] : 0.0f;
    }

    int b_edge_base = b * K_IN * n_tis;
    #pragma unroll 1
    for (int k = k_start; k < k_end; ++k) {
        if (tid < P_DIM) {
            bool zero_s = (flags & ABL_OMIT_SENSORY) != 0;
            if (!zero_s && phase_unit != nullptr && (flags & (ABL_OMIT_CTX | ABL_OMIT_CUE1))) {
                int ph = (int)__ldg(&phase_unit[k * b_unit + sh_ww]);
                if (((flags & ABL_OMIT_CTX) && ph == PHASE_CTX) || ((flags & ABL_OMIT_CUE1) && ph == PHASE_CUE1)) {
                    zero_s = true;
                }
            }
            sh_h[tid] = zero_s ? 0.0f : __ldg(&obs_unit[(k * b_unit + sh_ww) * P_DIM + tid]);
        }
        __syncthreads();

        int dticks = sh_dticks;
        #pragma unroll 1
        for (int tau = 0; tau < dticks; ++tau) {
            if (tau == 1 && ((flags & ABL_HOLD_INPUT) == 0)) {
                if (tid < P_DIM) {
                    sh_h[tid] = 0.0f;
                }
                __syncthreads();
            }

            #pragma unroll
            for (int it = 0; it < MAX_ITERS; ++it) {
                int j = tid + it * BLOCK_THREADS;
                if (j < n_tis) {
                    int bj = b * n_tis + j;
                    float z_drv = 0.0f, z_mul = 0.0f, z_gate = 0.0f, z_inh = 0.0f;
                    #pragma unroll
                    for (int r = 0; r < K_IN; ++r) {
                        int eo = b_edge_base + r * n_tis + j;
                        unsigned int pk = (unsigned int)__ldg(&nb_pk_t[eo]);
                        int stype = (int)(pk >> 12);
                        if (stype != TYPE_MOD) {
                            int sidx = (int)(pk & 0xFFFu);
                            float hi = sh_h[sidx];
                            float wr = g_W_t[eo];
                            if (stype == TYPE_DRIVE) {
                                z_drv += wr * hi;
                            } else if (stype == TYPE_MUL) {
                                z_mul += wr * hi;
                            } else if (stype == TYPE_GATE) {
                                z_gate += wr * hi;
                            } else {
                                float wp = fmaxf(wr, 0.0f);
                                z_inh += wp * (hi * hi);
                            }
                        }
                    }
                    if (flags & ABL_MUL) z_mul = 0.0f;
                    if (flags & ABL_GATE) z_gate = 0.0f;
                    if (flags & ABL_INHIB) z_inh = 0.0f;

                    float z_eff = ((1.0f + tanhf(z_mul)) * z_drv) / (1.0f + z_inh);
                    float alpha = v10b_sigmoidf(__ldg(&lam_u_logit_b[bj]) + z_gate);
                    float u_new = (1.0f - alpha) * g_u[bj] + alpha * z_eff;
                    g_u[bj] = u_new;
                    float h_new = tanhf(__ldg(&a_act_b[bj]) * u_new);
                    h_reg[it] = h_new;

  #if PLASTIC
                    float decay = (tau == 0) ? (1.0f - __ldg(&lam_e_tick_b[bj])) : 1.0f;
                    float sc = sh_inv_D * h_new;
                    #pragma unroll
                    for (int r = 0; r < K_IN; ++r) {
                        int eo = b_edge_base + r * n_tis + j;
                        unsigned int pk = (unsigned int)__ldg(&nb_pk_t[eo]);
                        int stype = (int)(pk >> 12);
                        if (stype != TYPE_MOD) {
                            int sidx = (int)(pk & 0xFFFu);
                            float hi = sh_h[sidx];
                            g_e_t[eo] = decay * g_e_t[eo] + sc * hi;
                        }
                    }
  #endif
                    if (tau == dticks - 1 && j >= n_mid) {
                        sh_u_mot[j - n_mid] = u_new;
                    }
                }
            }
            __syncthreads();

            if (tau == dticks - 1) {
                if (tid == 0) {
                    v10b_commit_readout_t0(
                        b, B, k, sh_ww, b_unit, flags,
                        r_hit, r_miss, r_off,
                        sh_lam_r, sh_kappa_delta, sh_temp_wta,
                        gumbel_seed, gumbel_b_stride, shuf_b_stride,
                        tgt_unit, rdy_unit, score_mask, shuf_r, gumbel_u,
                        sh_u_mot, sh_d_mot,
                        sh_r_bar, sh_r_sum, sh_score_sum,
                        sh_dead_sum, sh_act_sum, sh_delta, sh_do_plast,
                        rec_rew, rec_cm, rec_ht
                    );
                }
                __syncthreads();

  #if PLASTIC
                if (sh_do_plast) {
                    bool mod_on = ((flags & ABL_MOD) == 0);
                    if (mod_on) {
                        #pragma unroll
                        for (int it = 0; it < MAX_ITERS; ++it) {
                            int j = tid + it * BLOCK_THREADS;
                            if (j < n_mid) {
                                float4 wm = __ldg(&W_mod_in_f4[b * n_mid + j]);
    #if A_PORTS == 4
                                float smod = sorted_sum4(
                                    wm.x * sh_d_mot[0],
                                    wm.y * sh_d_mot[1],
                                    wm.z * sh_d_mot[2],
                                    wm.w * sh_d_mot[3]
                                );
    #else
                                float smod = wm.x * sh_d_mot[0] + wm.y * sh_d_mot[1];
    #endif
                                sh_h[j] = tanhf(__ldg(&a_act_b[b * n_tis + j]) * smod);
                            }
                        }
                        __syncthreads();
                    }

                    #pragma unroll
                    for (int it = 0; it < MAX_ITERS; ++it) {
                        int j = tid + it * BLOCK_THREADS;
                        if (j < n_tis) {
                            bool is_mot = (j >= n_mid);
                            bool do_upd = is_mot || ((flags & ABL_FREEZE_MID_PLAST) == 0);
                            if (do_upd) {
                                int bj = b * n_tis + j;
                                float L_j;
                                if (is_mot) {
    #if READOUT_MODE == 1
                                    L_j = sh_delta;
    #else
                                    L_j = sh_delta * sh_d_mot[j - n_mid];
    #endif
                                } else {
                                    float z_mod = 0.0f;
                                    if (mod_on) {
                                        #pragma unroll
                                        for (int r = 0; r < K_IN; ++r) {
                                            int eo = b_edge_base + r * n_tis + j;
                                            unsigned int pk = (unsigned int)__ldg(&nb_pk_t[eo]);
                                            if ((int)(pk >> 12) == TYPE_MOD) {
                                                int m_idx = (int)(pk & 0xFFFu) - P_DIM;
                                                if (m_idx >= 0 && m_idx < n_mid) {
                                                    z_mod += g_W_t[eo] * sh_h[m_idx];
                                                }
                                            }
                                        }
                                    }
                                    L_j = sh_delta * (sh_beta_glob + tanhf(z_mod));
                                }

                                float h_j = h_reg[it];
                                float w_dec = 1.0f - __ldg(&lam_w_b[bj]) * (h_j * h_j);
                                float eta_j = __ldg(&eta_w_b[bj]);
                                #pragma unroll
                                for (int r = 0; r < K_IN; ++r) {
                                    int eo = b_edge_base + r * n_tis + j;
                                    unsigned int pk = (unsigned int)__ldg(&nb_pk_t[eo]);
                                    int stype = (int)(pk >> 12);
                                    if (stype != TYPE_MOD) {
                                        float wn = w_dec * g_W_t[eo] + eta_j * tanhf(L_j * g_e_t[eo]);
                                        if (stype == TYPE_INHIB) {
                                            wn = fmaxf(wn, 0.0f);
                                        }
                                        g_W_t[eo] = wn;
                                    }
                                }
                            }
                        }
                    }
                    if (mod_on) {
                        __syncthreads();
                    }
                }
  #endif
            }

            #pragma unroll
            for (int it = 0; it < MAX_ITERS; ++it) {
                int j = tid + it * BLOCK_THREADS;
                if (j < n_tis) {
                    sh_h[P_DIM + j] = h_reg[it];
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
        int j = tid + it * BLOCK_THREADS;
        if (j < n_tis) {
            g_h[b * n_tis + j] = h_reg[it];
        }
    }
#endif

    if (tid == 0) {
        g_r_bar[b] = sh_r_bar;
        g_reward_sum[b] = sh_r_sum;
        g_score_sum[b] = sh_score_sum;
        g_dead_cnt[b] += (float)sh_dead_sum;
        g_act_cnt[b] += (float)sh_act_sum;
    }
}
"""
    return defs + "\n" + helpers + "\n" + kernel


# ---------------------------------------------------------------------------
# Compilation, Atomic Disk Cache & Zero-Spill Enforcement
# ---------------------------------------------------------------------------

def _select_launch_plan(n_tis: int) -> list[tuple[int, int, int, int]]:
    """Return ordered `(block_threads, reg_mode, max_iters, min_blks)` attempts for any `n_tis`."""
    nt = int(n_tis)
    if nt < 1 or nt + P_DIM > 4096:
        raise ValueError(f"n_tis={nt} out of 12-bit src_idx range (expected 1 <= n_tis <= {4096 - P_DIM})")
    if nt <= 1024:
        bt = max(32, ((nt + 31) // 32) * 32)
        if bt <= 448:
            return [
                (bt, 1, 1, 2),   # 2 blk/SM high occupancy full reg residency
                (bt, 1, 1, 1),   # 1 blk/SM full reg residency
                (bt, 2, 1, 2),   # 2 blk/SM reg-lean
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
    block_threads: int,
    reg_mode: int,
    max_iters: int,
    min_blks: int,
    plastic: bool,
    readout_mode: int,
    n_tis_hint: int,
    props: Any,
    nvrtc: ctypes.CDLL,
    nvcuda: ctypes.CDLL,
    nvrtc_name: str,
) -> tuple[ctypes.c_void_p, ctypes.c_void_p, dict[str, Any]]:
    maj, min_ = int(props.major), int(props.minor)
    src = build_v10b_cuda_source(
        block_threads=block_threads,
        reg_mode=reg_mode,
        plastic=plastic,
        readout_mode=readout_mode,
        max_iters=max_iters,
        min_blks=min_blks,
    )
    cuda_ver = str(torch.version.cuda or "unknown")
    # Strict IEEE-754 FP32 compile flags: --fmad=false, NO --use_fast_math
    common_flags = ("--fmad=false",)
    flags_tag = ",".join(common_flags)
    digest = hashlib.sha256(
        f"{_KERNEL_VERSION_TAG}|{nvrtc_name}|{cuda_ver}|sm_{maj}{min_}|flags={flags_tag}|"
        f"bt={block_threads}|rm={reg_mode}|mi={max_iters}|mb={min_blks}|pl={int(plastic)}|ro={readout_mode}|{src}".encode("utf-8")
    ).hexdigest()[:32]

    disable_cache = os.environ.get("NVRTC_DISABLE_CACHE", "").strip() == "1"
    cache_dir = _get_cache_dir()
    raw_bytes: bytes | None = None
    used_ext = ".cubin"
    if not disable_cache:
        for ext in (".cubin", ".ptx"):
            cpath = cache_dir / f"v10b_{digest}{ext}"
            if cpath.is_file():
                raw_bytes = cpath.read_bytes()
                used_ext = ext
                break

    if not raw_bytes:
        prog = ctypes.c_void_p()
        rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode("utf-8"), b"celltype_v0.cu", 0, None, None)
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
            rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode("utf-8"), b"celltype_v0.cu", 0, None, None)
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
                    f"NVRTC compile failed for V10-B (sm_{maj}{min_}, bt={block_threads}, rm={reg_mode}):\n"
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
            fd, tmp_name = tempfile.mkstemp(prefix=f".tmp_v10b_{digest}_", dir=str(cache_dir))
            try:
                with os.fdopen(fd, "wb") as f:
                    f.write(raw_bytes)
                os.replace(tmp_name, cache_dir / f"v10b_{digest}{used_ext}")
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
    rc = nvcuda.cuModuleGetFunction(ctypes.byref(fn), mod, b"v10b_rollout_chunk")
    if rc != 0:
        raise RuntimeError(f"cuModuleGetFunction(v10b_rollout_chunk) failed with rc={rc}")

    shm, loc, regs, max_thr = ctypes.c_int(), ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    assert nvcuda.cuFuncGetAttribute(ctypes.byref(max_thr), CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, fn) == 0
    assert nvcuda.cuFuncGetAttribute(ctypes.byref(shm), CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, fn) == 0
    assert nvcuda.cuFuncGetAttribute(ctypes.byref(loc), CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, fn) == 0
    assert nvcuda.cuFuncGetAttribute(ctypes.byref(regs), CU_FUNC_ATTRIBUTE_NUM_REGS, fn) == 0

    dyn_smem_bytes = (2 if int(reg_mode) >= 1 else 1) * (P_DIM + int(n_tis_hint)) * 4
    blks_sm = ctypes.c_int(0)
    if int(max_thr.value) >= int(block_threads):
        nvcuda.cuOccupancyMaxActiveBlocksPerMultiprocessor(
            ctypes.byref(blks_sm), fn, int(block_threads), ctypes.c_size_t(dyn_smem_bytes)
        )

    attrs: dict[str, Any] = {
        "arch": f"sm_{maj}{min_}",
        "image_kind": used_ext.lstrip("."),
        "block_threads": int(block_threads),
        "reg_mode": int(reg_mode),
        "max_iters": int(max_iters),
        "plastic": bool(plastic),
        "readout_mode": int(readout_mode),
        "static_shm_bytes": int(shm.value),
        "dyn_smem_bytes": int(dyn_smem_bytes),
        "shared_bytes": int(shm.value) + int(dyn_smem_bytes),
        "local_spill_bytes": int(loc.value),
        "num_regs": int(regs.value),
        "max_threads_per_block": int(max_thr.value),
        "active_blks_per_sm": int(blks_sm.value),
        "fmad_disabled": True,
    }
    return mod, fn, attrs


def _get_or_compile_v10b_kernel(
    *,
    n_tis: int,
    plastic: bool,
    readout_mode: int,
    device: torch.device,
) -> tuple[ctypes.c_void_p, ctypes.c_void_p, dict[str, Any]]:
    dev_idx = 0 if device.index is None else int(device.index)
    props = torch.cuda.get_device_properties(dev_idx)
    maj, min_ = int(props.major), int(props.minor)
    plan = _select_launch_plan(n_tis)
    plan_key = (maj, min_, plan[0][0], plan[0][1], plan[0][2], plan[0][3], int(plastic), int(readout_mode))
    if plan_key in _KERNEL_CACHE:
        mod, fn, cached_attrs = _KERNEL_CACHE[plan_key]
        # Refresh dyn_smem_bytes for the exact n_tis sharing the same block_threads bucket
        dyn_smem = (2 if int(cached_attrs["reg_mode"]) >= 1 else 1) * (P_DIM + int(n_tis)) * 4
        if cached_attrs["dyn_smem_bytes"] == dyn_smem:
            return mod, fn, cached_attrs
        out_attrs = dict(cached_attrs)
        out_attrs["dyn_smem_bytes"] = dyn_smem
        out_attrs["shared_bytes"] = int(cached_attrs["static_shm_bytes"]) + dyn_smem
        return mod, fn, out_attrs

    nvrtc, nvcuda, nvrtc_name = _init_nvrtc()
    last_attrs: dict[str, Any] | None = None
    chosen: tuple[ctypes.c_void_p, ctypes.c_void_p, dict[str, Any]] | None = None
    for bt_try, rm_try, mi_try, mb_try in plan:
        mod, fn, attrs = _compile_single_variant(
            block_threads=bt_try,
            reg_mode=rm_try,
            max_iters=mi_try,
            min_blks=mb_try,
            plastic=plastic,
            readout_mode=readout_mode,
            n_tis_hint=n_tis,
            props=props,
            nvrtc=nvrtc,
            nvcuda=nvcuda,
            nvrtc_name=nvrtc_name,
        )
        last_attrs = attrs
        ok_spill = attrs["local_spill_bytes"] == 0
        ok_occ = attrs["active_blks_per_sm"] >= 1
        # Hardware-accurate zero-spill + occupancy gate (works on both sm_89 and Blackwell sm_120)
        if ok_spill and ok_occ and attrs["active_blks_per_sm"] >= mb_try:
            chosen = (mod, fn, attrs)
            break
        if chosen is None and ok_spill and ok_occ:
            chosen = (mod, fn, attrs)

    if chosen is None:
        raise RuntimeError(
            f"V10-B NVRTC kernel failed hard constraints (0 B spill, >=1 blk/SM): {last_attrs}"
        )
    mod, fn, attrs = chosen
    if attrs["local_spill_bytes"] != 0:
        raise RuntimeError(f"V10-B NVRTC local register spill forbidden: {attrs}")
    if attrs["active_blks_per_sm"] < 1:
        raise RuntimeError(f"V10-B NVRTC zero active blocks/SM: {attrs}")

    _KERNEL_CACHE[plan_key] = (mod, fn, attrs)
    return mod, fn, attrs


def get_v10b_kernel_attrs(
    *,
    n_mid: int = 768,
    readout_mode: int | str = 0,
    plastic: bool = True,
    gpu_profile: str = "auto",
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Compile (or fetch cached) V10-B CUDA kernel and return exact hardware attributes."""
    enforce_pure_fp32()
    ro = normalize_readout_mode(readout_mode)
    a_ports = 2 if ro == READOUT_RO2_SIGN else 4
    n_tis = int(n_mid) + a_ports
    dev = torch.device(device)
    _, _, attrs = _get_or_compile_v10b_kernel(n_tis=n_tis, plastic=bool(plastic), readout_mode=ro, device=dev)
    out = dict(attrs)
    out["gpu_profile"] = resolve_v10b_gpu_profile(gpu_profile)
    return out


# ---------------------------------------------------------------------------
# Main CUDA Rollout Entry Point
# ---------------------------------------------------------------------------

def run_v10b_rollout_cuda(
    *,
    nb_pk: torch.Tensor,
    W0: torch.Tensor,
    W_mod_in: torch.Tensor,
    a_act: torch.Tensor,
    lam_u_logit: torch.Tensor,
    eta_w: torch.Tensor,
    lam_e_tick: torch.Tensor,
    lam_w: torch.Tensor,
    d_ticks: torch.Tensor,
    lam_r: torch.Tensor,
    kappa_delta: torch.Tensor,
    beta_glob: torch.Tensor,
    temp_wta: torch.Tensor,
    obs_unit: torch.Tensor,
    target_unit: torch.Tensor,
    ready_unit: torch.Tensor,
    phase_unit: torch.Tensor | None = None,
    score_mask: torch.Tensor | None = None,
    r_hit: float = 1.0,
    r_miss: float = 0.0,
    r_off: float = 0.0,
    readout_mode: int | str = 0,
    ablate_flags: int = 0,
    plastic: bool | None = None,
    omit_sensory: bool = False,
    omit_ctx: bool = False,
    omit_cue1: bool = False,
    freeze_mid_plast: bool = False,
    ablate_mul: bool = False,
    ablate_gate: bool = False,
    ablate_inhib: bool = False,
    ablate_mod: bool = False,
    paired_halves: bool = False,
    input_mode: str | None = None,
    shuffled_rewards: torch.Tensor | None = None,
    gumbel_seed: int = 0,
    gumbel_u: torch.Tensor | None = None,
    gpu_profile: str = "auto",
    chunk_trials: int | None = None,
    record_traces: bool = False,
    return_state: bool = False,
) -> dict[str, Any]:
    """Execute pure-FP32 V10-B 5-cell-type rollout on CUDA via zero-spill NVRTC kernel.

    `W0` is never mutated in-place. Supports dynamic `n_mid` (e.g. `192/384/768/1152`),
    all 3 readouts (`ro4_direct`, `ro2_sign`, `ro4_wta`), and all ablation flags.
    """
    enforce_pure_fp32()
    ro = normalize_readout_mode(readout_mode)
    a_ports = 2 if ro == READOUT_RO2_SIGN else 4
    flags = pack_ablate_flags(
        ablate_flags,
        plastic=plastic,
        omit_sensory=omit_sensory,
        omit_ctx=omit_ctx,
        omit_cue1=omit_cue1,
        freeze_mid_plast=freeze_mid_plast,
        ablate_mul=ablate_mul,
        ablate_gate=ablate_gate,
        ablate_inhib=ablate_inhib,
        ablate_mod=ablate_mod,
        paired_halves=paired_halves,
        input_mode=input_mode,
    )
    eff_plastic = (flags & ABL_NO_PLAST) == 0

    if not W0.is_cuda:
        raise ValueError("run_v10b_rollout_cuda requires CUDA tensors.")
    dev = W0.device

    if nb_pk.ndim != 3 or int(nb_pk.shape[2]) != K_IN:
        raise ValueError(f"Expected nb_pk [B, N_tis, {K_IN}], got {tuple(nb_pk.shape)}")
    B, n_tis, _ = int(nb_pk.shape[0]), int(nb_pk.shape[1]), int(nb_pk.shape[2])
    n_mid = n_tis - a_ports
    if n_mid <= 0:
        raise ValueError(f"Invalid n_tis={n_tis} for readout_mode={ro} (a_ports={a_ports})")
    if tuple(W0.shape) != (B, n_tis, K_IN):
        raise ValueError(f"Expected W0 {(B, n_tis, K_IN)}, got {tuple(W0.shape)}")
    if tuple(W_mod_in.shape) != (B, n_mid, 4):
        raise ValueError(f"Expected W_mod_in {(B, n_mid, 4)}, got {tuple(W_mod_in.shape)}")
    if obs_unit.ndim != 3 or int(obs_unit.shape[2]) != P_DIM:
        raise ValueError(f"Expected obs_unit [K, B_unit, {P_DIM}], got {tuple(obs_unit.shape)}")
    K, b_unit = int(obs_unit.shape[0]), int(obs_unit.shape[1])

    # Prepare contiguous typed inputs
    nb_pk_i32 = nb_pk.to(device=dev, dtype=torch.int32).contiguous()
    W_mod_c = W_mod_in.to(device=dev, dtype=torch.float32).contiguous()
    a_act_c = a_act.to(device=dev, dtype=torch.float32).contiguous()
    lu_logit_c = lam_u_logit.to(device=dev, dtype=torch.float32).contiguous()
    eta_w_c = eta_w.to(device=dev, dtype=torch.float32).contiguous()
    lam_e_c = lam_e_tick.to(device=dev, dtype=torch.float32).contiguous()
    lam_w_c = lam_w.to(device=dev, dtype=torch.float32).contiguous()

    d_ticks_c = d_ticks.to(device=dev, dtype=torch.int32).contiguous()
    lam_r_c = lam_r.to(device=dev, dtype=torch.float32).contiguous()
    kappa_c = kappa_delta.to(device=dev, dtype=torch.float32).contiguous()
    beta_c = beta_glob.to(device=dev, dtype=torch.float32).contiguous()
    temp_c = temp_wta.to(device=dev, dtype=torch.float32).contiguous()

    obs_c = obs_unit.to(device=dev, dtype=torch.float32).contiguous()
    tgt_c = target_unit.to(device=dev, dtype=torch.int32).contiguous()
    rdy_c = ready_unit.to(device=dev, dtype=torch.uint8).contiguous()
    ph_c = phase_unit.to(device=dev, dtype=torch.int8).contiguous() if phase_unit is not None else None
    mask_c = score_mask.to(device=dev, dtype=torch.uint8).contiguous() if score_mask is not None else None

    shuf_c = None
    shuf_b_stride = 1
    if shuffled_rewards is not None:
        shuf_c = shuffled_rewards.to(device=dev, dtype=torch.float32).contiguous()
        shuf_b_stride = int(shuf_c.shape[1])

    gumb_c = None
    gumb_b_stride = 1
    if gumbel_u is not None:
        gumb_c = gumbel_u.to(device=dev, dtype=torch.float32).contiguous()
        gumb_b_stride = int(gumb_c.shape[1])

    # State buffers (fresh clone so W0 is never mutated)
    g_h = torch.zeros((B, n_tis), dtype=torch.float32, device=dev)
    g_u = torch.zeros((B, n_tis), dtype=torch.float32, device=dev)
    g_r_bar = torch.full((B,), float(r_off), dtype=torch.float32, device=dev)
    g_reward_sum = torch.zeros((B,), dtype=torch.float32, device=dev)
    g_score_sum = torch.zeros((B,), dtype=torch.float32, device=dev)
    g_dead_cnt = torch.zeros((B,), dtype=torch.float32, device=dev)
    g_act_cnt = torch.zeros((B,), dtype=torch.float32, device=dev)

    rec_rew = torch.empty((K, B), dtype=torch.float32, device=dev) if record_traces else None
    rec_cm = torch.empty((K, B), dtype=torch.bool, device=dev) if record_traces else None
    rec_ht = torch.empty((K, B), dtype=torch.bool, device=dev) if record_traces else None

    if B == 0 or K == 0:
        out: dict[str, Any] = {
            "reward_sum": g_reward_sum,
            "score_sum": g_score_sum,
            "dead_cnt": g_dead_cnt,
            "act_cnt": g_act_cnt,
            "rec_rew": rec_rew,
            "rec_cm": rec_cm,
            "rec_ht": rec_ht,
        }
        if return_state:
            out.update({
                "h": g_h,
                "u": g_u,
                "W": W0.to(device=dev, dtype=torch.float32).clone(),
                "e": torch.zeros((B, n_tis, K_IN), dtype=torch.float32, device=dev),
                "r_bar": g_r_bar,
            })
        return out

    _, fn, attrs = _get_or_compile_v10b_kernel(n_tis=n_tis, plastic=eff_plastic, readout_mode=ro, device=dev)
    reg_mode = int(attrs["reg_mode"])
    bt = int(attrs["block_threads"])
    dyn_smem_bytes = int(attrs["dyn_smem_bytes"])

    # Layout selection matching compiled reg_mode
    if reg_mode == 1:
        nb_arg = nb_pk_i32
        W_work = W0.to(device=dev, dtype=torch.float32).clone().contiguous()
        e_work = torch.zeros((B, n_tis, K_IN), dtype=torch.float32, device=dev) if eff_plastic else None
    elif reg_mode == 2:
        nb_arg = nb_pk_i32.transpose(1, 2).contiguous().to(torch.uint16)
        W_work = W0.to(device=dev, dtype=torch.float32).clone().contiguous()
        e_work = torch.zeros((B, n_tis, K_IN), dtype=torch.float32, device=dev) if eff_plastic else None
    else:
        nb_arg = nb_pk_i32.transpose(1, 2).contiguous().to(torch.uint16)
        W_work = W0.to(device=dev, dtype=torch.float32).transpose(1, 2).contiguous()
        e_work = torch.zeros((B, K_IN, n_tis), dtype=torch.float32, device=dev) if eff_plastic else None

    if chunk_trials is None:
        max_d = int(d_ticks_c.max().item())
        c_trials = suggest_v10b_chunk_trials(
            max_d, gpu_profile=gpu_profile, total_ticks=K, b_size=B, n_mid=n_mid
        )
    else:
        c_trials = max(1, min(K, int(chunk_trials)))

    _, nvcuda, _ = _init_nvrtc()
    stream_h = ctypes.c_void_p(int(torch.cuda.current_stream(dev).cuda_stream))

    def _ptr(t: torch.Tensor | None) -> ctypes.c_void_p:
        return ctypes.c_void_p(int(t.data_ptr()) if t is not None else 0)

    c_B = ctypes.c_int(B)
    c_n_mid = ctypes.c_int(n_mid)
    c_n_tis = ctypes.c_int(n_tis)
    c_b_unit = ctypes.c_int(b_unit)
    c_flags = ctypes.c_int(flags)
    c_rhit = ctypes.c_float(float(r_hit))
    c_rmiss = ctypes.c_float(float(r_miss))
    c_roff = ctypes.c_float(float(r_off))
    c_gseed = ctypes.c_uint32(int(gumbel_seed) & 0xFFFFFFFF)
    c_gstride = ctypes.c_int(gumb_b_stride)
    c_sstride = ctypes.c_int(shuf_b_stride)

    p_dt = _ptr(d_ticks_c)
    p_lr = _ptr(lam_r_c)
    p_kd = _ptr(kappa_c)
    p_bg = _ptr(beta_c)
    p_tw = _ptr(temp_c)
    p_obs = _ptr(obs_c)
    p_tgt = _ptr(tgt_c)
    p_rdy = _ptr(rdy_c)
    p_ph = _ptr(ph_c)
    p_msk = _ptr(mask_c)
    p_shuf = _ptr(shuf_c)
    p_gumb = _ptr(gumb_c)
    p_nb = _ptr(nb_arg)
    p_W = _ptr(W_work)
    p_e = _ptr(e_work)
    p_wmod = _ptr(W_mod_c)
    p_aact = _ptr(a_act_c)
    p_lu = _ptr(lu_logit_c)
    p_eta = _ptr(eta_w_c)
    p_le = _ptr(lam_e_c)
    p_lw = _ptr(lam_w_c)
    p_h = _ptr(g_h)
    p_u = _ptr(g_u)
    p_rbar = _ptr(g_r_bar)
    p_rsum = _ptr(g_reward_sum)
    p_ssum = _ptr(g_score_sum)
    p_dead = _ptr(g_dead_cnt)
    p_act = _ptr(g_act_cnt)
    p_rrew = _ptr(rec_rew)
    p_rcm = _ptr(rec_cm)
    p_rht = _ptr(rec_ht)

    for k0 in range(0, K, c_trials):
        k1 = min(K, k0 + c_trials)
        c_k0 = ctypes.c_int(k0)
        c_k1 = ctypes.c_int(k1)
        args = (
            c_k0, c_k1, c_B, c_n_mid, c_n_tis, c_b_unit, c_flags,
            c_rhit, c_rmiss, c_roff, c_gseed, c_gstride, c_sstride,
            p_dt, p_lr, p_kd, p_bg, p_tw,
            p_obs, p_tgt, p_rdy, p_ph, p_msk, p_shuf, p_gumb,
            p_nb, p_W, p_e, p_wmod,
            p_aact, p_lu, p_eta, p_le, p_lw,
            p_h, p_u, p_rbar, p_rsum, p_ssum, p_dead, p_act,
            p_rrew, p_rcm, p_rht,
        )
        params = (ctypes.c_void_p * len(args))(*(ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args))
        rc = nvcuda.cuLaunchKernel(
            fn,
            B, 1, 1,
            bt, 1, 1,
            dyn_smem_bytes,
            stream_h,
            params,
            None,
        )
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel(v10b_rollout_chunk) failed with rc={rc} (k={k0}..{k1}, B={B}, bt={bt})")

    out = {
        "reward_sum": g_reward_sum,
        "score_sum": g_score_sum,
        "dead_cnt": g_dead_cnt,
        "act_cnt": g_act_cnt,
        "rec_rew": rec_rew,
        "rec_cm": rec_cm,
        "rec_ht": rec_ht,
    }
    if return_state:
        if reg_mode == 0:
            W_ret = W_work.transpose(1, 2).contiguous()
            e_ret = (
                e_work.transpose(1, 2).contiguous()
                if e_work is not None
                else torch.zeros((B, n_tis, K_IN), dtype=torch.float32, device=dev)
            )
        else:
            W_ret = W_work
            e_ret = e_work if e_work is not None else torch.zeros((B, n_tis, K_IN), dtype=torch.float32, device=dev)
        out.update({
            "h": g_h,
            "u": g_u,
            "W": W_ret,
            "e": e_ret,
            "r_bar": g_r_bar,
        })
    return out


# ---------------------------------------------------------------------------
# Pure PyTorch Reference Rollout (for Self-Contained Parity Verification)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _run_v10b_rollout_torch_ref(
    *,
    nb_pk: torch.Tensor,
    W0: torch.Tensor,
    W_mod_in: torch.Tensor,
    a_act: torch.Tensor,
    lam_u_logit: torch.Tensor,
    eta_w: torch.Tensor,
    lam_e_tick: torch.Tensor,
    lam_w: torch.Tensor,
    d_ticks: torch.Tensor,
    lam_r: torch.Tensor,
    kappa_delta: torch.Tensor,
    beta_glob: torch.Tensor,
    temp_wta: torch.Tensor,
    obs_unit: torch.Tensor,
    target_unit: torch.Tensor,
    ready_unit: torch.Tensor,
    phase_unit: torch.Tensor | None = None,
    score_mask: torch.Tensor | None = None,
    r_hit: float = 1.0,
    r_miss: float = 0.0,
    r_off: float = 0.0,
    readout_mode: int | str = 0,
    ablate_flags: int = 0,
    plastic: bool | None = None,
    omit_sensory: bool = False,
    omit_ctx: bool = False,
    omit_cue1: bool = False,
    freeze_mid_plast: bool = False,
    ablate_mul: bool = False,
    ablate_gate: bool = False,
    ablate_inhib: bool = False,
    ablate_mod: bool = False,
    paired_halves: bool = False,
    input_mode: str | None = None,
    shuffled_rewards: torch.Tensor | None = None,
    gumbel_seed: int = 0,
    gumbel_u: torch.Tensor | None = None,
    record_traces: bool = False,
    return_state: bool = False,
) -> dict[str, Any]:
    """Exact pure-FP32 PyTorch reference implementation matching the NVRTC CUDA kernel."""
    enforce_pure_fp32()
    ro = normalize_readout_mode(readout_mode)
    a_ports = 2 if ro == READOUT_RO2_SIGN else 4
    flags = pack_ablate_flags(
        ablate_flags,
        plastic=plastic,
        omit_sensory=omit_sensory,
        omit_ctx=omit_ctx,
        omit_cue1=omit_cue1,
        freeze_mid_plast=freeze_mid_plast,
        ablate_mul=ablate_mul,
        ablate_gate=ablate_gate,
        ablate_inhib=ablate_inhib,
        ablate_mod=ablate_mod,
        paired_halves=paired_halves,
        input_mode=input_mode,
    )
    eff_plastic = (flags & ABL_NO_PLAST) == 0
    hold_input = (flags & ABL_HOLD_INPUT) != 0

    dev = W0.device
    B, n_tis, _ = int(nb_pk.shape[0]), int(nb_pk.shape[1]), int(nb_pk.shape[2])
    n_mid = n_tis - a_ports
    n_src = P_DIM + n_tis
    K, b_unit = int(obs_unit.shape[0]), int(obs_unit.shape[1])

    pk_i32 = nb_pk.to(device=dev, dtype=torch.int32)
    src_type = (pk_i32 >> 12) & 0xF
    src_idx = (pk_i32 & 0xFFF).to(torch.long)

    m_drv = (src_type == TYPE_DRIVE).to(torch.float32)
    m_mul = (src_type == TYPE_MUL).to(torch.float32)
    m_gate = (src_type == TYPE_GATE).to(torch.float32)
    m_inh = (src_type == TYPE_INHIB).to(torch.float32)
    m_mod = (src_type == TYPE_MOD).to(torch.float32)
    m_nonmod = (src_type != TYPE_MOD)
    m_inh_b = (src_type == TYPE_INHIB)

    W = W0.to(device=dev, dtype=torch.float32).clone()
    e = torch.zeros((B, n_tis, K_IN), dtype=torch.float32, device=dev)
    W_mod = W_mod_in.to(device=dev, dtype=torch.float32)
    h_src = torch.zeros((B, n_src), dtype=torch.float32, device=dev)
    u = torch.zeros((B, n_tis), dtype=torch.float32, device=dev)

    a_act_f = a_act.to(device=dev, dtype=torch.float32)
    lu_f = lam_u_logit.to(device=dev, dtype=torch.float32)
    eta_f = eta_w.to(device=dev, dtype=torch.float32)
    le_f = lam_e_tick.to(device=dev, dtype=torch.float32)
    lw_f = lam_w.to(device=dev, dtype=torch.float32)

    dt_t = d_ticks.to(device=dev, dtype=torch.int32).clamp_min(1)
    max_d = int(dt_t.max().item()) if B > 0 else 1
    inv_D = 1.0 / dt_t.to(torch.float32)
    lam_r_f = lam_r.to(device=dev, dtype=torch.float32)
    kappa_f = kappa_delta.to(device=dev, dtype=torch.float32)
    beta_f = beta_glob.to(device=dev, dtype=torch.float32)
    temp_f = temp_wta.to(device=dev, dtype=torch.float32)

    b_idx = torch.arange(B, device=dev, dtype=torch.long)
    ww_idx = b_idx % b_unit
    b_eff = (b_idx % (B // 2)) if ((flags & ABL_PAIRED_HALVES) and B >= 2) else b_idx
    mod_src_idx = (src_idx[:, :n_mid, :] - P_DIM).clamp(0, max(0, n_mid - 1))
    mod_in_range = (src_type[:, :n_mid, :] == TYPE_MOD) & ((src_idx[:, :n_mid, :] - P_DIM) >= 0) & ((src_idx[:, :n_mid, :] - P_DIM) < n_mid)

    r_bar = torch.full((B,), float(r_off), dtype=torch.float32, device=dev)
    reward_sum = torch.zeros((B,), dtype=torch.float32, device=dev)
    score_sum = torch.zeros((B,), dtype=torch.float32, device=dev)
    dead_cnt = torch.zeros((B,), dtype=torch.float32, device=dev)
    act_cnt = torch.zeros((B,), dtype=torch.float32, device=dev)

    rec_rew = torch.empty((K, B), dtype=torch.float32, device=dev) if record_traces else None
    rec_cm = torch.empty((K, B), dtype=torch.bool, device=dev) if record_traces else None
    rec_ht = torch.empty((K, B), dtype=torch.bool, device=dev) if record_traces else None

    obs_f = obs_unit.to(device=dev, dtype=torch.float32)
    tgt_i = target_unit.to(device=dev, dtype=torch.int32)
    rdy_b = ready_unit.to(device=dev, dtype=torch.bool)
    ph_i = phase_unit.to(device=dev, dtype=torch.int8) if phase_unit is not None else None
    msk_b = score_mask.to(device=dev, dtype=torch.bool) if score_mask is not None else None
    shuf_f = shuffled_rewards.to(device=dev, dtype=torch.float32) if shuffled_rewards is not None else None
    gumb_f = gumbel_u.to(device=dev, dtype=torch.float32) if gumbel_u is not None else None

    b_gather = b_idx[:, None, None].expand(B, n_tis, K_IN)
    b_gather_mid = b_idx[:, None, None].expand(B, n_mid, K_IN)

    for k in range(K):
        if flags & ABL_OMIT_SENSORY:
            h_src[:, :P_DIM] = 0.0
        else:
            sv = obs_f[k, ww_idx]
            if ph_i is not None and (flags & (ABL_OMIT_CTX | ABL_OMIT_CUE1)):
                ph_k = ph_i[k, ww_idx]
                zero_m = torch.zeros((B,), dtype=torch.bool, device=dev)
                if flags & ABL_OMIT_CTX:
                    zero_m = zero_m | (ph_k == PHASE_CTX)
                if flags & ABL_OMIT_CUE1:
                    zero_m = zero_m | (ph_k == PHASE_CUE1)
                sv = torch.where(zero_m[:, None], torch.zeros_like(sv), sv)
            h_src[:, :P_DIM] = sv

        for tau in range(max_d):
            if tau == 1 and not hold_input:
                h_src[:, :P_DIM] = 0.0
            active_b = tau < dt_t
            act2 = active_b[:, None]
            act3 = active_b[:, None, None]

            h_nb = h_src[b_gather, src_idx]  # (B, n_tis, 12)
            wh = W * h_nb
            z_drv = (wh * m_drv).sum(dim=-1)
            z_mul = torch.zeros_like(z_drv) if (flags & ABL_MUL) else (wh * m_mul).sum(dim=-1)
            z_gate = torch.zeros_like(z_drv) if (flags & ABL_GATE) else (wh * m_gate).sum(dim=-1)
            z_inh = torch.zeros_like(z_drv) if (flags & ABL_INHIB) else (W.clamp_min(0.0) * (h_nb * h_nb) * m_inh).sum(dim=-1)

            z_eff = ((1.0 + torch.tanh(z_mul)) * z_drv) / (1.0 + z_inh)
            alpha = torch.sigmoid(lu_f + z_gate)
            u_new = (1.0 - alpha) * u + alpha * z_eff
            h_new = torch.tanh(a_act_f * u_new)

            u = torch.where(act2, u_new, u)
            h_src_next = torch.where(act2, h_new, h_src[:, P_DIM:])

            if eff_plastic:
                decay = (1.0 - le_f)[:, :, None] if tau == 0 else 1.0
                sc = (inv_D[:, None] * h_new)[:, :, None]
                e_upd = torch.where(m_nonmod, decay * e + sc * h_nb, e)
                e = torch.where(act3, e_upd, e)

            h_src[:, P_DIM:] = h_src_next

            is_commit = tau == (dt_t - 1)
            if bool(is_commit.any().item()):
                u_mot = u[:, n_mid:]
                fin = torch.isfinite(u_mot).all(dim=-1)
                mx_abs = u_mot.abs().amax(dim=-1)
                valid = fin & (mx_abs > 0.0)

                if ro == READOUT_RO4_DIRECT:
                    act = torch.where(valid, u_mot.argmax(dim=-1).to(torch.int32), torch.full((B,), -1, dtype=torch.int32, device=dev))
                    oh = torch.zeros((B, 4), dtype=torch.float32, device=dev)
                    oh.scatter_(1, act.clamp_min(0).to(torch.long)[:, None], 1.0)
                    d_mot = torch.where(valid[:, None], oh - 0.25, torch.zeros_like(oh))
                elif ro == READOUT_RO2_SIGN:
                    b0 = (u_mot[:, 0] > 0.0).to(torch.int32)
                    b1 = (u_mot[:, 1] > 0.0).to(torch.int32)
                    act = torch.where(valid, (b0 << 1) | b1, torch.full((B,), -1, dtype=torch.int32, device=dev))
                    d0 = torch.where(b0 > 0, torch.ones((B,), device=dev), -torch.ones((B,), device=dev))
                    d1 = torch.where(b1 > 0, torch.ones((B,), device=dev), -torch.ones((B,), device=dev))
                    d_mot = torch.where(valid[:, None], torch.stack([d0, d1], dim=-1), torch.zeros((B, 2), device=dev))
                else:
                    mean_u = sorted_sum4_torch(u_mot) * 0.25
                    inv_t = 1.0 / temp_f.clamp_min(1e-6)
                    s_m = (u_mot - mean_u[:, None]) * inv_t[:, None]
                    q_m = 1.0 + s_m * torch.rsqrt(1.0 + s_m * s_m)
                    phi = q_m * q_m
                    p_m = phi / sorted_sum4_torch(phi)[:, None]
                    if gumb_f is not None:
                        ur = gumb_f[k, b_idx % int(gumb_f.shape[1])].clamp(1e-7, 1.0 - 1e-7)
                    else:
                        m_idx = torch.arange(4, device=dev, dtype=torch.int64)[None, :]
                        ur = pcg_u01_torch(gumbel_seed, b_eff[:, None], k, m_idx)
                    sc_wta = torch.log(p_m.clamp_min(1e-20)) - torch.log(-torch.log(ur))
                    act = torch.where(valid, sc_wta.argmax(dim=-1).to(torch.int32), torch.full((B,), -1, dtype=torch.int32, device=dev))
                    oh = torch.zeros((B, 4), dtype=torch.float32, device=dev)
                    oh.scatter_(1, act.clamp_min(0).to(torch.long)[:, None], 1.0)
                    d_mot = torch.where(valid[:, None], oh - p_m, torch.zeros_like(oh))

                rdy_k = rdy_b[k, ww_idx]
                tgt_k = tgt_i[k, ww_idx]
                hit_b = rdy_k & valid & (act == tgt_k)
                r_env = torch.where(rdy_k, torch.where(hit_b, float(r_hit), float(r_miss)), float(r_off))

                reward_sum = torch.where(is_commit, reward_sum + r_env, reward_sum)
                if msk_b is not None and bool(msk_b[k].item()):
                    score_sum = torch.where(is_commit & rdy_k, score_sum + r_env, score_sum)
                dead_cnt = torch.where(is_commit & rdy_k & (~valid), dead_cnt + 1.0, dead_cnt)
                act_cnt = torch.where(is_commit & rdy_k, act_cnt + 1.0, act_cnt)

                if rec_rew is not None:
                    rec_rew[k] = torch.where(is_commit, r_env, rec_rew[k])
                if rec_cm is not None:
                    rec_cm[k] = torch.where(is_commit, rdy_k, rec_cm[k])
                if rec_ht is not None:
                    rec_ht[k] = torch.where(is_commit, hit_b, rec_ht[k])

                if eff_plastic:
                    do_pl = is_commit & rdy_k & valid
                    if bool(do_pl.any().item()):
                        if shuf_f is not None:
                            r_eff = shuf_f[k, b_idx % int(shuf_f.shape[1])]
                        else:
                            r_eff = r_env
                        delta = torch.tanh(kappa_f * (r_eff - r_bar))
                        r_bar = torch.where(do_pl, (1.0 - lam_r_f) * r_bar + lam_r_f * r_eff, r_bar)

                        if flags & ABL_MOD:
                            z_mod = torch.zeros((B, n_mid), dtype=torch.float32, device=dev)
                        else:
                            if a_ports == 4:
                                smod = sorted_sum4_torch(W_mod * d_mot[:, None, :])
                            else:
                                smod = W_mod[:, :, 0] * d_mot[:, None, 0] + W_mod[:, :, 1] * d_mot[:, None, 1]
                            h_mod_eff = torch.tanh(a_act_f[:, :n_mid] * smod)
                            h_mod_nb = h_mod_eff[b_gather_mid, mod_src_idx]
                            z_mod = (W[:, :n_mid, :] * h_mod_nb * mod_in_range.to(torch.float32)).sum(dim=-1)

                        L_mid = delta[:, None] * (beta_f[:, None] + torch.tanh(z_mod))
                        if ro == READOUT_RO2_SIGN:
                            L_mot = delta[:, None].expand(B, a_ports)
                        else:
                            L_mot = delta[:, None] * d_mot
                        L_all = torch.cat([L_mid, L_mot], dim=1)  # (B, n_tis)

                        h_cur = h_src[:, P_DIM:]
                        w_dec = 1.0 - lw_f * (h_cur * h_cur)
                        w_new = w_dec[:, :, None] * W + eta_f[:, :, None] * torch.tanh(L_all[:, :, None] * e)
                        w_new = torch.where(m_inh_b, w_new.clamp_min(0.0), w_new)

                        upd_node = do_pl[:, None] & torch.ones((1, n_tis), dtype=torch.bool, device=dev)
                        if flags & ABL_FREEZE_MID_PLAST:
                            upd_node[:, :n_mid] = False
                        upd_edge = upd_node[:, :, None] & m_nonmod
                        W = torch.where(upd_edge, w_new, W)

    out = {
        "reward_sum": reward_sum,
        "score_sum": score_sum,
        "dead_cnt": dead_cnt,
        "act_cnt": act_cnt,
        "rec_rew": rec_rew,
        "rec_cm": rec_cm,
        "rec_ht": rec_ht,
    }
    if return_state:
        out.update({
            "h": h_src[:, P_DIM:].clone(),
            "u": u,
            "W": W,
            "e": e,
            "r_bar": r_bar,
        })
    return out


# ---------------------------------------------------------------------------
# Comprehensive Verification & Benchmark Suite (`verify_v10b_cuda_parity`)
# ---------------------------------------------------------------------------

def _make_synthetic_v10b_problem(
    *,
    B: int,
    n_mid: int,
    K: int,
    readout_mode: int,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    """Generate a deterministic full-5-type synthetic V10-B batch for parity & benchmark tests."""
    ro = normalize_readout_mode(readout_mode)
    a_ports = 2 if ro == READOUT_RO2_SIGN else 4
    n_tis = n_mid + a_ports
    n_src = P_DIM + n_tis
    g = torch.Generator(device="cpu").manual_seed(int(seed))

    # Assign balanced 5 cell types to middle neurons; S and M fixed TYPE_DRIVE
    cell_type_src = torch.zeros((B, n_src), dtype=torch.int32)
    cell_type_src[:, P_DIM : P_DIM + n_mid] = torch.randint(0, N_CELL_TYPES, (B, n_mid), generator=g, dtype=torch.int32)

    # Random valid incoming edges (no self-loop, no S->M shortcut)
    src_idx = torch.randint(0, n_src, (B, n_tis, K_IN), generator=g, dtype=torch.int32)
    # Ensure no S->M shortcut (motor nodes only connect to middle/motor >= P_DIM)
    src_idx[:, n_mid:, :] = torch.randint(P_DIM, n_src, (B, a_ports, K_IN), generator=g, dtype=torch.int32)
    # Avoid self-loop
    self_ids = (torch.arange(n_tis, dtype=torch.int32) + P_DIM)[None, :, None]
    src_idx = torch.where(src_idx == self_ids, (src_idx + 1) % n_src, src_idx)
    # Guarantee motor nodes never wrap onto S
    src_idx[:, n_mid:, :] = torch.where(
        src_idx[:, n_mid:, :] < P_DIM,
        torch.full_like(src_idx[:, n_mid:, :], P_DIM),
        src_idx[:, n_mid:, :],
    )

    b_g = torch.arange(B, dtype=torch.long)[:, None, None].expand(B, n_tis, K_IN)
    src_t = cell_type_src[b_g, src_idx.to(torch.long)]
    nb_pk = ((src_t << 12) | src_idx).to(device=device, dtype=torch.int32)

    W0 = (torch.randn((B, n_tis, K_IN), generator=g, dtype=torch.float32) * (0.6 / math.sqrt(float(K_IN))))
    W0 = torch.where(src_t == TYPE_INHIB, W0.abs(), W0).to(device=device)

    W_mod_in = torch.randn((B, n_mid, 4), generator=g, dtype=torch.float32) * 0.5
    is_mod_mid = cell_type_src[:, P_DIM : P_DIM + n_mid] == TYPE_MOD
    W_mod_in = torch.where(is_mod_mid[:, :, None], W_mod_in, torch.zeros_like(W_mod_in))
    if a_ports == 2:
        W_mod_in[:, :, 2:] = 0.0
    W_mod_in = W_mod_in.to(device=device)

    a_act = (0.7 + 0.8 * torch.rand((B, n_tis), generator=g, dtype=torch.float32)).to(device=device)
    lam_u_logit = (torch.randn((B, n_tis), generator=g, dtype=torch.float32) * 0.8).to(device=device)
    eta_w = (0.04 + 0.08 * torch.rand((B, n_tis), generator=g, dtype=torch.float32)).to(device=device)
    lam_e_tick = (0.1 + 0.4 * torch.rand((B, n_tis), generator=g, dtype=torch.float32)).to(device=device)
    lam_w = (0.01 + 0.05 * torch.rand((B, n_tis), generator=g, dtype=torch.float32)).to(device=device)

    d_ticks = torch.randint(4, 13, (B,), generator=g, dtype=torch.int32).to(device=device)
    lam_r = (0.05 + 0.15 * torch.rand((B,), generator=g, dtype=torch.float32)).to(device=device)
    kappa_delta = (0.8 + 1.2 * torch.rand((B,), generator=g, dtype=torch.float32)).to(device=device)
    beta_glob = (0.5 + 0.6 * torch.rand((B,), generator=g, dtype=torch.float32)).to(device=device)
    temp_wta = (0.4 + 0.8 * torch.rand((B,), generator=g, dtype=torch.float32)).to(device=device)

    b_unit = max(1, B // 2) if (B % 2 == 0 and B >= 2) else B
    obs_unit = (torch.randn((K, b_unit, P_DIM), generator=g, dtype=torch.float32) * 0.8).to(device=device)
    target_unit = torch.randint(0, 4, (K, b_unit), generator=g, dtype=torch.int32).to(device=device)
    phase_cycle = torch.tensor([PHASE_CTX, PHASE_CUE1, PHASE_DIST, PHASE_CUE2, PHASE_READY], dtype=torch.int8)
    phase_unit = phase_cycle[torch.arange(K) % 5][:, None].expand(K, b_unit).contiguous().to(device=device)
    ready_unit = (phase_unit == PHASE_READY)
    score_mask = (torch.arange(K, device=device) >= (K // 2))
    shuf_r = (torch.randint(0, 2, (K, B), generator=g, dtype=torch.int32).to(torch.float32)).to(device=device)

    return {
        "nb_pk": nb_pk,
        "W0": W0,
        "W_mod_in": W_mod_in,
        "a_act": a_act,
        "lam_u_logit": lam_u_logit,
        "eta_w": eta_w,
        "lam_e_tick": lam_e_tick,
        "lam_w": lam_w,
        "d_ticks": d_ticks,
        "lam_r": lam_r,
        "kappa_delta": kappa_delta,
        "beta_glob": beta_glob,
        "temp_wta": temp_wta,
        "obs_unit": obs_unit,
        "target_unit": target_unit,
        "ready_unit": ready_unit,
        "phase_unit": phase_unit,
        "score_mask": score_mask,
        "shuffled_rewards": shuf_r,
    }


def verify_v10b_cuda_parity(
    *,
    device: torch.device | str = "cuda",
    n_mids: tuple[int, ...] = (192, 384, 768, 1152),
    k_ticks: int = 35,
    b_size: int = 8,
    atol: float = 2e-5,
    verbose: bool = True,
) -> dict[str, Any]:
    """Verify 0 B spill, register/SMEM bounds, bit-aligned PyTorch<->CUDA parity across all 3 readouts,
    all ablation variants, dynamic `n_mid` expansion, chunk invariance, dark-room 0.0, `tax_neg005`,
    and `dual_perm` equivariance.
    """
    enforce_pure_fp32()
    dev = torch.device(device)
    if not torch.cuda.is_available():
        raise RuntimeError("verify_v10b_cuda_parity requires a CUDA GPU.")

    report: dict[str, Any] = {"kernel_attrs": {}, "cases": [], "max_diff": 0.0, "max_hit_diff": 0}

    # 1) Compile & inspect hardware attributes across all (n_mid, readout, plastic)
    for nm in n_mids:
        for ro_name, ro_id in READOUT_MAP.items():
            for pl in (True, False):
                attrs = get_v10b_kernel_attrs(n_mid=nm, readout_mode=ro_id, plastic=pl, device=dev)
                assert attrs["local_spill_bytes"] == 0, f"Spill detected: {attrs}"
                assert 0 < attrs["num_regs"] <= 255, f"Invalid regs: {attrs}"
                assert attrs["active_blks_per_sm"] >= 1, f"Zero occupancy: {attrs}"
                if nm <= 1152:
                    assert attrs["shared_bytes"] <= 8192, f"SMEM > 8 KB for n_mid={nm}: {attrs}"
                report["kernel_attrs"][f"n{nm}_{ro_name}_pl{int(pl)}"] = attrs

    # 2) Parity across all 3 readouts x all ablation variants on standard n_mid=768
    ablation_matrix: list[tuple[str, dict[str, Any]]] = [
        ("full", {}),
        ("no_plast", {"plastic": False}),
        ("omit_sensory", {"omit_sensory": True}),
        ("omit_ctx", {"omit_ctx": True}),
        ("omit_cue1", {"omit_cue1": True}),
        ("freeze_mid_plast", {"freeze_mid_plast": True}),
        ("ablate_mul", {"ablate_mul": True}),
        ("ablate_gate", {"ablate_gate": True}),
        ("ablate_inhib", {"ablate_inhib": True}),
        ("ablate_mod", {"ablate_mod": True}),
        ("paired_halves", {"paired_halves": True}),
        ("hold_input", {"input_mode": "hold"}),
        ("shuffled_rewards", {"use_shuf": True}),
    ]

    for ro_name, ro_id in READOUT_MAP.items():
        prob = _make_synthetic_v10b_problem(
            B=b_size, n_mid=768, K=k_ticks, readout_mode=ro_id, seed=100 + ro_id, device=dev
        )
        shuf_t = prob.pop("shuffled_rewards")
        for case_name, opts in ablation_matrix:
            kw = dict(opts)
            use_shuf = kw.pop("use_shuf", False)
            call_kw = dict(
                **prob,
                readout_mode=ro_id,
                shuffled_rewards=(shuf_t if use_shuf else None),
                gumbel_seed=20261212,
                record_traces=True,
                return_state=True,
                **kw,
            )
            out_cuda = run_v10b_rollout_cuda(**call_kw, chunk_trials=11)
            out_ref = _run_v10b_rollout_torch_ref(**call_kw)

            hit_diff = int((out_cuda["rec_ht"].to(torch.int32) - out_ref["rec_ht"].to(torch.int32)).abs().max().item())
            diffs = {
                k_name: float((out_cuda[k_name] - out_ref[k_name]).abs().max().item())
                for k_name in ("reward_sum", "score_sum", "dead_cnt", "act_cnt", "rec_rew", "h", "u", "W", "e", "r_bar")
            }
            max_d = max(diffs.values())
            report["max_diff"] = max(report["max_diff"], max_d)
            report["max_hit_diff"] = max(report["max_hit_diff"], hit_diff)
            report["cases"].append({"case": f"n768_{ro_name}_{case_name}", "hit_diff": hit_diff, "max_diff": max_d})
            assert hit_diff == 0, f"hit_diff={hit_diff} on n768_{ro_name}_{case_name}: {diffs}"
            assert max_d < atol, f"max_diff={max_d:.3e} >= {atol} on n768_{ro_name}_{case_name}: {diffs}"

            # Extra hard assertions for specific invariants
            if case_name == "omit_sensory":
                assert float(out_cuda["u"].abs().max().item()) == 0.0
                assert float(out_cuda["h"].abs().max().item()) == 0.0
                assert float((out_cuda["W"] - prob["W0"]).abs().max().item()) == 0.0
                assert int(out_cuda["rec_ht"].sum().item()) == 0
            if case_name == "freeze_mid_plast":
                assert float((out_cuda["W"][:, :768, :] - prob["W0"][:, :768, :]).abs().max().item()) == 0.0
            if case_name == "no_plast":
                assert float((out_cuda["W"] - prob["W0"]).abs().max().item()) == 0.0

    # 3) Dynamic brain expansion parity (192 / 384 / 1152) + chunk invariance
    for nm in n_mids:
        if nm == 768:
            continue
        for ro_id in (READOUT_RO4_DIRECT, READOUT_RO4_WTA):
            prob = _make_synthetic_v10b_problem(
                B=4, n_mid=nm, K=25, readout_mode=ro_id, seed=500 + nm + ro_id, device=dev
            )
            prob.pop("shuffled_rewards")
            out_single = run_v10b_rollout_cuda(
                **prob, readout_mode=ro_id, gumbel_seed=777, chunk_trials=25, record_traces=True, return_state=True
            )
            out_chunk = run_v10b_rollout_cuda(
                **prob, readout_mode=ro_id, gumbel_seed=777, chunk_trials=7, record_traces=True, return_state=True
            )
            out_ref = _run_v10b_rollout_torch_ref(
                **prob, readout_mode=ro_id, gumbel_seed=777, record_traces=True, return_state=True
            )
            chunk_d = max(
                float((out_single[k_n] - out_chunk[k_n]).abs().max().item())
                for k_n in ("reward_sum", "h", "u", "W", "e", "r_bar")
            )
            assert chunk_d == 0.0, f"Chunk invariance drift {chunk_d} on n_mid={nm}, ro={ro_id}"
            hit_diff = int((out_single["rec_ht"].to(torch.int32) - out_ref["rec_ht"].to(torch.int32)).abs().max().item())
            max_d = max(
                float((out_single[k_n] - out_ref[k_n]).abs().max().item())
                for k_n in ("reward_sum", "score_sum", "h", "u", "W", "e", "r_bar")
            )
            report["max_diff"] = max(report["max_diff"], max_d)
            report["max_hit_diff"] = max(report["max_hit_diff"], hit_diff)
            report["cases"].append({"case": f"n{nm}_ro{ro_id}", "hit_diff": hit_diff, "max_diff": max_d, "chunk_diff": chunk_d})
            assert hit_diff == 0 and max_d < atol, (nm, ro_id, hit_diff, max_d)

    # 4) Exact tax_neg005 reward-shift invariance
    prob_tax = _make_synthetic_v10b_problem(B=4, n_mid=768, K=30, readout_mode=READOUT_RO4_WTA, seed=901, device=dev)
    prob_tax.pop("shuffled_rewards")
    o_base = run_v10b_rollout_cuda(
        **prob_tax, readout_mode=READOUT_RO4_WTA, r_hit=1.0, r_miss=0.0, r_off=0.0, gumbel_seed=42, record_traces=True, return_state=True
    )
    o_tax = run_v10b_rollout_cuda(
        **prob_tax, readout_mode=READOUT_RO4_WTA, r_hit=0.95, r_miss=-0.05, r_off=-0.05, gumbel_seed=42, record_traces=True, return_state=True
    )
    tax_hit_diff = int((o_base["rec_ht"].to(torch.int32) - o_tax["rec_ht"].to(torch.int32)).abs().max().item())
    tax_w_diff = float((o_base["W"] - o_tax["W"]).abs().max().item())
    assert tax_hit_diff == 0 and tax_w_diff < 5e-6, (tax_hit_diff, tax_w_diff)
    report["tax_neg005"] = {"hit_diff": tax_hit_diff, "w_diff": tax_w_diff}

    # 5) Pure FP32 dual_perm (S_16 + M_4 / M_2) exact equivariance across all 3 readouts
    dp_res: dict[str, Any] = {}
    for ro_name, ro_id in READOUT_MAP.items():
        a_ports = 2 if ro_id == READOUT_RO2_SIGN else 4
        n_mid_dp = 384
        n_tis_dp = n_mid_dp + a_ports
        prob_dp = _make_synthetic_v10b_problem(B=2, n_mid=n_mid_dp, K=30, readout_mode=ro_id, seed=1200 + ro_id, device=dev)
        prob_dp.pop("shuffled_rewards")
        g_p = torch.Generator(device="cpu").manual_seed(77 + ro_id)
        s_perm = torch.randperm(P_DIM, generator=g_p).to(dev)
        m_perm = torch.tensor([1, 0], device=dev) if a_ports == 2 else torch.randperm(4, generator=g_p).to(dev)
        inv_s = torch.argsort(s_perm)
        inv_m = torch.argsort(m_perm)

        # Build permuted graph: new sensory p gets old s_perm[p], new motor m gets old m_perm[m]
        tis_perm = torch.cat([torch.arange(n_mid_dp, device=dev), n_mid_dp + m_perm], dim=0)
        old_to_new_src = torch.empty((P_DIM + n_tis_dp,), dtype=torch.int32, device=dev)
        old_to_new_src[:P_DIM] = inv_s.to(torch.int32)
        old_to_new_src[P_DIM : P_DIM + n_mid_dp] = torch.arange(P_DIM, P_DIM + n_mid_dp, dtype=torch.int32, device=dev)
        old_to_new_src[P_DIM + n_mid_dp :] = (P_DIM + n_mid_dp + inv_m).to(torch.int32)

        pk_old = prob_dp["nb_pk"][:, tis_perm, :]
        pk_new = ((pk_old >> 12) << 12) | old_to_new_src[(pk_old & 0xFFF).to(torch.long)]

        W_mod_new = prob_dp["W_mod_in"].clone()
        W_mod_new[:, :, :a_ports] = prob_dp["W_mod_in"][:, :, m_perm]

        obs_new = prob_dp["obs_unit"][:, :, s_perm].contiguous()
        tgt_old = prob_dp["target_unit"]
        if ro_id == READOUT_RO2_SIGN:
            # m_perm = [1, 0] swaps bit 1 and bit 0 of action in {0,1,2,3}
            b0 = (tgt_old >> 1) & 1
            b1 = tgt_old & 1
            tgt_new = (b1 << 1) | b0
        else:
            tgt_new = inv_m[tgt_old.to(torch.long)].to(torch.int32)

        gumb_orig = None
        gumb_new = None
        if ro_id == READOUT_RO4_WTA:
            b_idx_dp = torch.arange(2, device=dev, dtype=torch.int64)
            k_idx_dp = torch.arange(30, device=dev, dtype=torch.int64)[:, None, None]
            m_idx_dp = torch.arange(4, device=dev, dtype=torch.int64)[None, None, :]
            gumb_orig = pcg_u01_torch(999, b_idx_dp[None, :, None], k_idx_dp, m_idx_dp)
            gumb_new = gumb_orig[:, :, m_perm].contiguous()

        o_orig = run_v10b_rollout_cuda(
            **prob_dp, readout_mode=ro_id, gumbel_u=gumb_orig, record_traces=True, return_state=True
        )
        o_perm = run_v10b_rollout_cuda(
            nb_pk=pk_new,
            W0=prob_dp["W0"][:, tis_perm, :].contiguous(),
            W_mod_in=W_mod_new,
            a_act=prob_dp["a_act"][:, tis_perm].contiguous(),
            lam_u_logit=prob_dp["lam_u_logit"][:, tis_perm].contiguous(),
            eta_w=prob_dp["eta_w"][:, tis_perm].contiguous(),
            lam_e_tick=prob_dp["lam_e_tick"][:, tis_perm].contiguous(),
            lam_w=prob_dp["lam_w"][:, tis_perm].contiguous(),
            d_ticks=prob_dp["d_ticks"],
            lam_r=prob_dp["lam_r"],
            kappa_delta=prob_dp["kappa_delta"],
            beta_glob=prob_dp["beta_glob"],
            temp_wta=prob_dp["temp_wta"],
            obs_unit=obs_new,
            target_unit=tgt_new,
            ready_unit=prob_dp["ready_unit"],
            phase_unit=prob_dp["phase_unit"],
            score_mask=prob_dp["score_mask"],
            readout_mode=ro_id,
            gumbel_u=gumb_new,
            record_traces=True,
            return_state=True,
        )
        dp_hit = int((o_orig["rec_ht"].to(torch.int32) - o_perm["rec_ht"].to(torch.int32)).abs().max().item())
        dp_u = float((o_orig["u"][:, tis_perm] - o_perm["u"]).abs().max().item())
        dp_w = float((o_orig["W"][:, tis_perm, :] - o_perm["W"]).abs().max().item())
        assert dp_hit == 0 and dp_u == 0.0 and dp_w == 0.0, f"dual_perm drift on {ro_name}: hit={dp_hit}, u={dp_u}, w={dp_w}"
        dp_res[ro_name] = {"hit_diff": dp_hit, "u_diff": dp_u, "w_diff": dp_w}
    report["dual_perm"] = dp_res

    if verbose:
        a768 = report["kernel_attrs"]["n768_ro4_wta_pl1"]
        print(
            f"[V10-B CUDA Parity PASS] arch={a768['arch']} n768_wta_pl1: "
            f"regs={a768['num_regs']} spill={a768['local_spill_bytes']}B "
            f"smem={a768['shared_bytes']}B blks/sm={a768['active_blks_per_sm']} | "
            f"cases={len(report['cases'])} max_hit_diff={report['max_hit_diff']} "
            f"max_diff={report['max_diff']:.3e} | dual_perm=0.0 | tax_w={tax_w_diff:.2e}",
            flush=True,
        )
    return report


def benchmark_v10b_cuda_throughput(
    *,
    device: torch.device | str = "cuda",
    b_size: int = 768,
    n_mid: int = 768,
    k_ticks: int = 2400,
    d_ticks_val: int = 12,
    readout_mode: int | str = "ro4_wta",
    chunk_trials: int | None = None,
) -> dict[str, Any]:
    """Measure real warm-state GPU rollout wall time (equivalent to 1 full generation eval `B=192x4`)."""
    enforce_pure_fp32()
    dev = torch.device(device)
    ro = normalize_readout_mode(readout_mode)
    prob = _make_synthetic_v10b_problem(B=b_size, n_mid=n_mid, K=k_ticks, readout_mode=ro, seed=4242, device=dev)
    prob.pop("shuffled_rewards")
    prob["d_ticks"] = torch.full((b_size,), int(d_ticks_val), dtype=torch.int32, device=dev)

    # Warmup
    run_v10b_rollout_cuda(**prob, readout_mode=ro, chunk_trials=chunk_trials, gumbel_seed=1)
    torch.cuda.synchronize(dev)

    t0 = time.perf_counter()
    run_v10b_rollout_cuda(**prob, readout_mode=ro, chunk_trials=chunk_trials, gumbel_seed=2)
    torch.cuda.synchronize(dev)
    dt_s = time.perf_counter() - t0

    attrs = get_v10b_kernel_attrs(n_mid=n_mid, readout_mode=ro, plastic=True, device=dev)
    eff_chunk = chunk_trials or suggest_v10b_chunk_trials(d_ticks_val, total_ticks=k_ticks, b_size=b_size, n_mid=n_mid)
    return {
        "gpu": torch.cuda.get_device_name(dev),
        "b_size": int(b_size),
        "n_mid": int(n_mid),
        "k_ticks": int(k_ticks),
        "d_ticks": int(d_ticks_val),
        "readout_mode": ro,
        "chunk_trials": int(eff_chunk),
        "wall_s": float(dt_s),
        "microsteps_per_sec": float(b_size * k_ticks * d_ticks_val) / max(dt_s, 1e-9),
        "attrs": attrs,
    }


__all__ = [
    "P_DIM",
    "K_IN",
    "TYPE_DRIVE",
    "TYPE_MUL",
    "TYPE_GATE",
    "TYPE_INHIB",
    "TYPE_MOD",
    "N_CELL_TYPES",
    "READOUT_RO4_DIRECT",
    "READOUT_RO2_SIGN",
    "READOUT_RO4_WTA",
    "READOUT_MAP",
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
    "ABL_MUL",
    "ABL_GATE",
    "ABL_INHIB",
    "ABL_MOD",
    "ABL_PAIRED_HALVES",
    "ABL_HOLD_INPUT",
    "ALL_V10B_GPU_PROFILES",
    "enforce_pure_fp32",
    "normalize_readout_mode",
    "pack_ablate_flags",
    "pcg_u01_torch",
    "sorted_sum4_torch",
    "resolve_v10b_gpu_profile",
    "suggest_v10b_chunk_trials",
    "suggest_v10b_max_eval_b",
    "build_v10b_cuda_source",
    "get_v10b_kernel_attrs",
    "run_v10b_rollout_cuda",
    "verify_v10b_cuda_parity",
    "benchmark_v10b_cuda_throughput",
]


if __name__ == "__main__":
    rep = verify_v10b_cuda_parity(verbose=True)
    for k_name, a in sorted(rep["kernel_attrs"].items()):
        print(
            f"  {k_name:22s}: rm={a['reg_mode']} bt={a['block_threads']:4d} "
            f"regs={a['num_regs']:2d} spill={a['local_spill_bytes']}B "
            f"smem={a['shared_bytes']:4d}B blk/sm={a['active_blks_per_sm']}"
        )
    for d_val in (12, 24, 48):
        bm = benchmark_v10b_cuda_throughput(b_size=768, n_mid=768, k_ticks=2400, d_ticks_val=d_val, readout_mode="ro4_wta")
        print(
            f"  bench[B=768, n=768, K=2400, D={d_val:2d}, chunk={bm['chunk_trials']:4d}]: "
            f"{bm['wall_s']:.3f} s/gen ({bm['microsteps_per_sec'] / 1e6:.2f} M-microsteps/s)"
        )
