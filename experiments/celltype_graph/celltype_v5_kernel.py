"""Pure-FP32 zero-dependency NVRTC CUDA C++ kernel backend for Celltype Graph V5 (06-celltype-graph).

Implements the locked V5 architecture (412D Scheme A, 12 arms: `2 body x 3 act x {static, rewire}`):
  - Zero external dependencies (`ctypes` loading `nvrtc` + `nvcuda`, strict `--fmad=false`,
    no `--use_fast_math`, `ctypes.c_void_p` image buffers, atomic `.cubin`/`.ptx` disk cache
    with `v5ct` / `v5devw` prefixes).
  - Fused V5 development wiring kernel `v5_develop_wire_fused`:
      * Adapts `P_DIM = 20`, `N_OUT = 8` (4 fixed motors + 4 global broadcast ports),
        `K_CAND = 32`, `K_IN = 12`.
      * Permanently masks `i < 20` sensory ports for ALL `j >= N_mid` (both 4 motor and 4 global
        ports) and removes self-loops `i == 20 + j`.
      * Warp-per-node 32-NN bitonic sort + `f_wire (10->5->2)` Top-12 selection, directly writing
        `nb_pk[B, N_tis, 12]` (`(edge_kind << 18) | (cand_slot << 12) | src_idx`),
        `cand32_pk[B, N_tis, 32]` (`(edge_kind << 12) | src_idx`), and `mu0[B, N_tis, 12]`.
      * Zero local spill across all scales `n_mid in {192, 384, 768, 1152}`.
  - Ultra-fast 2-barrier true-tick rollout kernel `v5_rollout_chunk` (`REG_MODE >= 1`):
      * Phase A (neural warps): `z_drv = s_W * (z_pos - z_inh)` with `w in [0, 1]`, 3 unified
        activations (`BiTanh=0`, `PosTanh=1`, `LIF=2`), `dh_reg = h_next - h_prev`, and deterministic
        warp-32 `__shfl_down_sync` reduction of `pi_nuc4 * p_next` (`j < N_MID`) into
        `s_warp_semi[num_mid_warps][4]` + `s_glob_p[4]`.
      * Sync #1: commits `s_h[nxt]`, `s_p[nxt]`, `s_warp_semi`, `s_glob_p`.
      * Concurrent Warp + PondWorld Stage 1 & 2 (`tid >= POND_TID`, `BLOCK_THREADS = 832` at
        `N_mid = 768`): executes `PondWorld-V5` Stage 1 (`r_mouth = 0.14` for fish, saves
        `last_food`/`last_poison`, `(g_food - g_poison) - e_eff`) and Stage 2 (`Zone 4`
        interoception written into `(t+1)` sensory, warp-only `__syncwarp`), WHILE neural warps
        perform lock-free deterministic 2-level tree reduction for `p_nuc[0..3]` (zero `atomicAdd`),
        compute `g_0, g_1` from `s_glob_p`, hoist edge-invariant `pre_inv_a[4], pre_inv_b[4]`
        outside `r=0..11`, run dual-type `4-GLU` (`s_plast[2][105]` = 840 B SMEM) + optional
        3-instruction `__ffs` circular O(1) `rewire` (`u_rew > 0`), and apply `zero_h_fog`
        (`j < N_MID || j >= N_MID + 4`).
      * Sync #2: advances double-buffer `buf = nxt`.
  - Register-lean `REG_MODE == 2` and large-brain `REG_MODE == 0` (`n_mid = 1152` with 20-bit
    `int32 nb_pk_t`) automatic fallbacks guarantee `local_spill_bytes == 0` across all variants.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import glob
import hashlib
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import torch

# ---------------------------------------------------------------------------
# Public Constants (strictly aligned with 412D V5 Scheme A spec)
# ---------------------------------------------------------------------------

_KERNEL_VERSION_TAG: str = "v5_pond_k12_fp32_4glu_2sync"
_DEV_WIRE_VERSION_TAG: str = "v5_dev_wire_fused_k32_k12_fp32"

P_DIM: int = 20
A_PORTS: int = 4
G_GLOB: int = 4
N_OUT: int = A_PORTS + G_GLOB  # 8
K_IN: int = 12
K_CAND: int = 32
N_BLOBS: int = 6
T_TOTAL: int = 7200
SEASON_LEN: int = 2400
FOG_PERIOD: int = 120

TYPE_EXC: int = 0
TYPE_INHIB: int = 1
N_CELL_TYPES: int = 2
PLAST_DIM: int = 105
DEFAULT_N_MID: int = 768
DEV_WIRE_MAX_N_SRC: int = 1920
DEV_WIRE_SMEM_WEIGHT_FLOATS: int = 67

BODY_JELLY: int = 0
BODY_FISH: int = 1
BODY_MAP: dict[str, int] = {
    "jelly": BODY_JELLY,
    "fish": BODY_FISH,
}

ACT_BITANH: int = 0
ACT_POSTANH: int = 1
ACT_LIF: int = 2
ACT_MAP: dict[str, int] = {
    "bitanh": ACT_BITANH,
    "postanh": ACT_POSTANH,
    "lif": ACT_LIF,
}

WIRE_STATIC: int = 0
WIRE_REWIRE: int = 1
WIRE_MAP: dict[str, int] = {
    "static": WIRE_STATIC,
    "rewire": WIRE_REWIRE,
}

# Runtime ablation bitmask (compiled away when NO_ABL == 1)
ABL_OMIT_SENS: int = 1 << 0
ABL_OMIT_CTX: int = 1 << 1
ABL_NO_FOG: int = 1 << 2
ABL_ZERO_H_FOG: int = 1 << 3
ABL_FREEZE_MID_PLAST: int = 1 << 4
ABL_INHIB: int = 1 << 5
ABL_OMIT_INTERO: int = 1 << 6
ABL_ZERO_GLOB: int = 1 << 7
ABL_ZERO_SEMI: int = 1 << 8

ALL_V5_GPU_PROFILES: tuple[str, ...] = ("auto", "sm89", "4060ti", "4090", "l4", "sm120", "g4", "generic")

CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK: int = 0
CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES: int = 1
CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES: int = 3
CU_FUNC_ATTRIBUTE_NUM_REGS: int = 4

_POND_ACC_KEYS: tuple[str, ...] = (
    "r_sum",
    "s0_sum",
    "s1_sum",
    "s2_sum",
    "rev_sum",
    "fog_sum",
    "clr_sum",
    "food_sum",
    "pois_sum",
    "eff_sum",
    "wall_cnt",
    "resp_cnt",
    "speed_sum",
    "max_abs_p",
    "mot_sat_cnt",
    "s0_cnt",
    "s1_cnt",
    "s2_cnt",
    "rev_cnt",
    "fog_cnt",
    "clr_cnt",
)
_N_POND_ACC: int = len(_POND_ACC_KEYS)
_TRAJ_PACK_DIM: int = 28

_NVRTC_DLL: ctypes.CDLL | None = None
_CUDA_DLL: ctypes.CDLL | None = None
_NVRTC_NAME: str = ""
_V5_KERNEL_CACHE: dict[tuple[Any, ...], tuple[ctypes.c_void_p, ctypes.c_void_p, dict[str, Any]]] = {}
_V5_DEV_WIRE_CACHE: dict[tuple[int, int], tuple[ctypes.c_void_p, ctypes.c_void_p, dict[str, Any]]] = {}


# ---------------------------------------------------------------------------
# Precision & Mode Normalization Helpers
# ---------------------------------------------------------------------------

def enforce_pure_fp32() -> None:
    """Disable TF32 on PyTorch CUDA/cuDNN backends for strict IEEE-754 binary32 parity."""
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")


def normalize_body_mode(body_mode: int | str) -> int:
    if isinstance(body_mode, int) and not isinstance(body_mode, bool):
        if body_mode not in (BODY_JELLY, BODY_FISH):
            raise ValueError(f"Unsupported body_mode int: {body_mode} (expected 0 or 1)")
        return int(body_mode)
    key = str(body_mode).strip().lower()
    if key not in BODY_MAP:
        raise ValueError(f"Unsupported body_mode: {body_mode!r} (expected one of {tuple(BODY_MAP)})")
    return BODY_MAP[key]


def normalize_act_mode(act_mode: int | str) -> int:
    if isinstance(act_mode, int) and not isinstance(act_mode, bool):
        if act_mode not in (ACT_BITANH, ACT_POSTANH, ACT_LIF):
            raise ValueError(f"Unsupported act_mode int: {act_mode} (expected 0, 1, or 2)")
        return int(act_mode)
    key = str(act_mode).strip().lower()
    if key not in ACT_MAP:
        raise ValueError(f"Unsupported act_mode: {act_mode!r} (expected one of {tuple(ACT_MAP)})")
    return ACT_MAP[key]


def normalize_rewire_mode(rewire_mode: bool | int | str) -> bool:
    if isinstance(rewire_mode, bool):
        return rewire_mode
    if isinstance(rewire_mode, int):
        if rewire_mode not in (0, 1):
            raise ValueError(f"Unsupported rewire_mode int: {rewire_mode} (expected 0 or 1)")
        return bool(rewire_mode)
    key = str(rewire_mode).strip().lower()
    if key in ("static", "0", "false", "no"):
        return False
    if key in ("rewire", "1", "true", "yes"):
        return True
    raise ValueError(f"Unsupported rewire_mode: {rewire_mode!r}")


def v5_detect_gpu_profile(gpu_profile: str = "auto", props: Any | None = None) -> str:
    """Resolve requested GPU profile ('sm89', '4090', 'l4', 'sm120', 'generic', or 'sm{maj}{min}')."""
    req = str(gpu_profile).strip().lower()
    if req == "4090":
        return "4090"
    if req in ("sm120", "g4"):
        return "sm120"
    if req == "l4":
        return "l4"
    if req in ("sm89", "4060ti"):
        return "sm89"
    if req == "generic":
        return "generic"
    if req != "auto":
        raise ValueError(f"Unsupported gpu_profile: {gpu_profile!r} (expected one of {ALL_V5_GPU_PROFILES})")
    if props is None:
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(torch.cuda.current_device())
        else:
            return "sm89" if sys.platform == "win32" else "generic"
    maj = int(getattr(props, "major", 0))
    min_ = int(getattr(props, "minor", 0))
    sms = int(getattr(props, "multi_processor_count", 0))
    if maj >= 12:
        return "sm120"
    if maj == 8 and min_ == 9:
        if sms >= 100:
            return "4090"
        if sms >= 50:
            return "l4"
        return "sm89"
    return f"sm{maj}{min_}"


resolve_v5_gpu_profile = v5_detect_gpu_profile


def suggest_v5_chunk_trials(
    *,
    gpu_profile: str = "auto",
    total_ticks: int = T_TOTAL,
    b_size: int = 768,
    n_mid: int = DEFAULT_N_MID,
    body_mode: int | str = BODY_JELLY,
    act_mode: int | str = ACT_BITANH,
    rewire_mode: bool | int | str = True,
    platform: str | None = None,
) -> int:
    """Select ticks per kernel launch: full-horizon (7200) on Linux/G4/4090, WDDM <1.0s safe on Windows."""
    tot = max(1, int(total_ticks))
    plat = sys.platform if platform is None else str(platform)
    prof = v5_detect_gpu_profile(gpu_profile)
    if plat != "win32" or prof in ("sm120", "4090"):
        return tot

    am = normalize_act_mode(act_mode)
    _ = normalize_body_mode(body_mode)
    rw = normalize_rewire_mode(rewire_mode)
    b_eff = max(1, int(b_size))
    n_scale = max(1.0, float(n_mid) / float(DEFAULT_N_MID))
    stride_pen = 2.6 if int(n_mid) > 984 else 1.0
    lif_pen = 1.15 if am == ACT_LIF else 1.0
    rw_pen = 1.15 if rw else 1.0
    # Keep each Windows WDDM launch well below 1.0 s (TDR limit is 2.0 s)
    work_budget = 950_000.0 / (n_scale * stride_pen * lif_pen * rw_pen)
    chunk = int(work_budget // float(b_eff))
    return max(60, min(tot, chunk))


def suggest_v5_max_eval_b(
    *,
    gpu_profile: str = "auto",
    n_dev: int = 4,
    n_reps: int = 1,
    n_mid: int = DEFAULT_N_MID,
    platform: str | None = None,
) -> int:
    """Return hardware-aligned organism batch size capacity for V5 candidate rollout evaluation."""
    plat = sys.platform if platform is None else str(platform)
    prof = v5_detect_gpu_profile(gpu_profile)
    per_cand = max(1, int(n_dev) * int(n_reps))
    if prof in ("sm120", "4090"):
        cap = 3072 if int(n_mid) <= DEFAULT_N_MID else 1536
    elif prof == "l4":
        cap = 1536 if int(n_mid) <= DEFAULT_N_MID else 768
    elif prof == "sm89" or plat == "win32":
        cap = 768 if int(n_mid) <= DEFAULT_N_MID else 384
    else:
        cap = 768
    if per_cand >= cap:
        return per_cand
    return max(per_cand, (cap // per_cand) * per_cand)


def get_v5_gpu_profile_info(
    gpu_profile: str = "auto",
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Return structured GPU profile & hardware capacity summary for V5 logging and preflight."""
    cuda_ok = torch.cuda.is_available()
    props = None
    if cuda_ok:
        dev = torch.device(device)
        dev_idx = 0 if (dev.type != "cuda" or dev.index is None) else int(dev.index)
        props = torch.cuda.get_device_properties(dev_idx)
    prof = v5_detect_gpu_profile(gpu_profile, props=props)
    info: dict[str, Any] = {
        "profile": prof,
        "platform": sys.platform,
        "cuda_available": bool(cuda_ok),
        "kernel_version_tag": _KERNEL_VERSION_TAG,
        "dev_wire_max_n_src": DEV_WIRE_MAX_N_SRC,
        "max_eval_b_n768": suggest_v5_max_eval_b(gpu_profile=prof, n_dev=4, n_reps=1, n_mid=768),
        "max_eval_b_n1152": suggest_v5_max_eval_b(gpu_profile=prof, n_dev=4, n_reps=1, n_mid=1152),
        "chunk_trials_n768": suggest_v5_chunk_trials(
            gpu_profile=prof, total_ticks=T_TOTAL, b_size=768, n_mid=768
        ),
    }
    if props is not None:
        info.update({
            "device_name": str(props.name),
            "arch": f"sm_{int(props.major)}{int(props.minor)}",
            "major": int(props.major),
            "minor": int(props.minor),
            "sm_count": int(props.multi_processor_count),
            "total_memory_gb": round(float(props.total_memory) / float(1024 ** 3), 2),
        })
    else:
        info.update({
            "device_name": "cpu",
            "arch": "cpu",
            "major": 0,
            "minor": 0,
            "sm_count": 0,
            "total_memory_gb": 0.0,
        })
    return info


# ---------------------------------------------------------------------------
# Zero-Dependency NVRTC & CUDA Driver Loader + Atomic Disk Cache
# ---------------------------------------------------------------------------

def _init_nvrtc() -> tuple[ctypes.CDLL, ctypes.CDLL, str]:
    global _NVRTC_DLL, _CUDA_DLL, _NVRTC_NAME
    if _NVRTC_DLL is not None and _CUDA_DLL is not None:
        return _NVRTC_DLL, _CUDA_DLL, _NVRTC_NAME

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; cannot initialize Celltype V5 NVRTC kernel backend.")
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

    # Strict c_void_p prototypes for all binary image buffers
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
# Fused V5 Development Kernel (`v5_develop_wire_fused`)
# ---------------------------------------------------------------------------

def build_v5_dev_wire_cuda_source(*, block_threads: int = 256, min_blks_per_sm: int = 2) -> str:
    """Build pure-FP32 warp-per-node V5 fused development wiring kernel.

    Exports `cand32_pk [B, N_tis, 32]` (`(edge_kind << 12) | src_idx`),
    `nb_pk [B, N_tis, 12]` (`(edge_kind << 18) | (cand_slot << 12) | src_idx`),
    and `mu0 [B, N_tis, 12]`. Masks `src < 20` for ALL `j >= n_mid` (4 motors + 4 global ports)
    and excludes self-loops `src == 20 + j`.
    """
    bt = int(block_threads)
    mb = max(1, int(min_blks_per_sm))
    assert bt >= 32 and (bt % 32) == 0
    return f"""
#define DEV_BLOCK_THREADS {bt}
#define DEV_MIN_BLKS_SM   {mb}
#define DEV_NUM_WARPS     ({bt} / 32)
#define DEV_P_DIM         {P_DIM}
#define DEV_N_OUT         {N_OUT}
#define DEV_K_IN          {K_IN}
#define DEV_K_CAND        {K_CAND}
#define DEV_WIRE_HID      5
#define DEV_WIRE_IN       10

__device__ __forceinline__ bool v5_pair_lt(float d_a, int i_a, float d_b, int i_b) {{
    return (d_a < d_b) || (d_a == d_b && i_a < i_b);
}}

__device__ __forceinline__ void v5_warp_cmp_dist(float& d, int& idx, int stride, bool want_min) {{
    float od = __shfl_xor_sync(0xFFFFFFFFu, d, stride);
    int oi = __shfl_xor_sync(0xFFFFFFFFu, idx, stride);
    bool take_other = want_min ? v5_pair_lt(od, oi, d, idx) : v5_pair_lt(d, idx, od, oi);
    if (take_other) {{
        d = od;
        idx = oi;
    }}
}}

__device__ __forceinline__ void v5_warp_bitonic_sort_dist32(float& d, int& idx, int lane, bool desc_all) {{
    {{
        bool asc = ((lane & 2) == 0) ^ desc_all;
        v5_warp_cmp_dist(d, idx, 1, ((lane & 1) == 0) == asc);
    }}
    {{
        bool asc = ((lane & 4) == 0) ^ desc_all;
        v5_warp_cmp_dist(d, idx, 2, ((lane & 2) == 0) == asc);
        v5_warp_cmp_dist(d, idx, 1, ((lane & 1) == 0) == asc);
    }}
    {{
        bool asc = ((lane & 8) == 0) ^ desc_all;
        v5_warp_cmp_dist(d, idx, 4, ((lane & 4) == 0) == asc);
        v5_warp_cmp_dist(d, idx, 2, ((lane & 2) == 0) == asc);
        v5_warp_cmp_dist(d, idx, 1, ((lane & 1) == 0) == asc);
    }}
    {{
        bool asc = ((lane & 16) == 0) ^ desc_all;
        v5_warp_cmp_dist(d, idx, 8, ((lane & 8) == 0) == asc);
        v5_warp_cmp_dist(d, idx, 4, ((lane & 4) == 0) == asc);
        v5_warp_cmp_dist(d, idx, 2, ((lane & 2) == 0) == asc);
        v5_warp_cmp_dist(d, idx, 1, ((lane & 1) == 0) == asc);
    }}
    {{
        bool asc = !desc_all;
        v5_warp_cmp_dist(d, idx, 16, ((lane & 16) == 0) == asc);
        v5_warp_cmp_dist(d, idx, 8,  ((lane & 8)  == 0) == asc);
        v5_warp_cmp_dist(d, idx, 4,  ((lane & 4)  == 0) == asc);
        v5_warp_cmp_dist(d, idx, 2,  ((lane & 2)  == 0) == asc);
        v5_warp_cmp_dist(d, idx, 1,  ((lane & 1)  == 0) == asc);
    }}
}}

__device__ __forceinline__ void v5_warp_bitonic_merge_dist32_asc(float& d, int& idx, int lane) {{
    v5_warp_cmp_dist(d, idx, 16, (lane & 16) == 0);
    v5_warp_cmp_dist(d, idx, 8,  (lane & 8)  == 0);
    v5_warp_cmp_dist(d, idx, 4,  (lane & 4)  == 0);
    v5_warp_cmp_dist(d, idx, 2,  (lane & 2)  == 0);
    v5_warp_cmp_dist(d, idx, 1,  (lane & 1)  == 0);
}}

__device__ __forceinline__ bool v5_score_better(float s_a, int l_a, float s_b, int l_b) {{
    return (s_a > s_b) || (s_a == s_b && l_a < l_b);
}}

__device__ __forceinline__ void v5_warp_cmp_score(float& sc, int& ln, int stride, bool want_better) {{
    float os = __shfl_xor_sync(0xFFFFFFFFu, sc, stride);
    int ol = __shfl_xor_sync(0xFFFFFFFFu, ln, stride);
    bool take_other = want_better ? v5_score_better(os, ol, sc, ln) : v5_score_better(sc, ln, os, ol);
    if (take_other) {{
        sc = os;
        ln = ol;
    }}
}}

__device__ __forceinline__ void v5_warp_bitonic_sort_score32(float& sc, int& ln, int lane) {{
    {{
        bool asc = ((lane & 2) == 0);
        v5_warp_cmp_score(sc, ln, 1, ((lane & 1) == 0) == asc);
    }}
    {{
        bool asc = ((lane & 4) == 0);
        v5_warp_cmp_score(sc, ln, 2, ((lane & 2) == 0) == asc);
        v5_warp_cmp_score(sc, ln, 1, ((lane & 1) == 0) == asc);
    }}
    {{
        bool asc = ((lane & 8) == 0);
        v5_warp_cmp_score(sc, ln, 4, ((lane & 4) == 0) == asc);
        v5_warp_cmp_score(sc, ln, 2, ((lane & 2) == 0) == asc);
        v5_warp_cmp_score(sc, ln, 1, ((lane & 1) == 0) == asc);
    }}
    {{
        bool asc = ((lane & 16) == 0);
        v5_warp_cmp_score(sc, ln, 8, ((lane & 8) == 0) == asc);
        v5_warp_cmp_score(sc, ln, 4, ((lane & 4) == 0) == asc);
        v5_warp_cmp_score(sc, ln, 2, ((lane & 2) == 0) == asc);
        v5_warp_cmp_score(sc, ln, 1, ((lane & 1) == 0) == asc);
    }}
    {{
        v5_warp_cmp_score(sc, ln, 16, (lane & 16) == 0);
        v5_warp_cmp_score(sc, ln, 8,  (lane & 8)  == 0);
        v5_warp_cmp_score(sc, ln, 4,  (lane & 4)  == 0);
        v5_warp_cmp_score(sc, ln, 2,  (lane & 2)  == 0);
        v5_warp_cmp_score(sc, ln, 1,  (lane & 1)  == 0);
    }}
}}

extern "C" __global__ void __launch_bounds__(DEV_BLOCK_THREADS, DEV_MIN_BLKS_SM) v5_develop_wire_fused(
    int B,
    int n_mid,
    int dev_flags,
    int kind_is_tis,
    const float* __restrict__ pos_src,
    const float* __restrict__ z_emb,
    const float* __restrict__ gamma_d_b,
    const float* __restrict__ wire_w1,
    const float* __restrict__ wire_b1,
    const float* __restrict__ wire_w2_a,
    const float* __restrict__ wire_w2_mu,
    const float* __restrict__ wire_b2,
    const int* __restrict__ kind_ptr,
    int* __restrict__ nb_pk_out,
    int* __restrict__ cand32_pk_out,
    float* __restrict__ top_mu_out
) {{
    int b = (int)blockIdx.x;
    if (b >= B) return;
    int tid = (int)threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    int n_tis = n_mid + DEV_N_OUT;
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
        bool is_out = (j >= n_mid);
        float px_j = s_px[self_src];
        float py_j = s_py[self_src];
        float pz_j = s_pz[self_src];

        float best_d2 = pos_inf;
        int best_i = sentinel_i;

        for (int base = 0; base < n_src; base += 32) {{
            int src = base + lane;
            float cand_d2 = pos_inf;
            int cand_i = sentinel_i;
            if (src < n_src && src != self_src && !(is_out && src < DEV_P_DIM)) {{
                float dx = px_j - s_px[src];
                float dy = py_j - s_py[src];
                float dz = pz_j - s_pz[src];
                cand_d2 = (dx * dx + dy * dy) + dz * dz;
                cand_i = src;
            }}
            if (base == 0) {{
                v5_warp_bitonic_sort_dist32(cand_d2, cand_i, lane, false);
                best_d2 = cand_d2;
                best_i = cand_i;
            }} else {{
                float cut_d2 = __shfl_sync(0xFFFFFFFFu, best_d2, 31);
                int cut_i = __shfl_sync(0xFFFFFFFFu, best_i, 31);
                bool beats = v5_pair_lt(cand_d2, cand_i, cut_d2, cut_i);
                unsigned int bmask = __ballot_sync(0xFFFFFFFFu, beats);
                if (bmask != 0u) {{
                    int k_new = __popc(bmask);
                    if (k_new <= 6) {{
                        while (bmask != 0u) {{
                            int sl = __ffs((int)bmask) - 1;
                            bmask &= (bmask - 1u);
                            float wd = __shfl_sync(0xFFFFFFFFu, cand_d2, sl);
                            int wi = __shfl_sync(0xFFFFFFFFu, cand_i, sl);
                            unsigned int gt_m = __ballot_sync(0xFFFFFFFFu, v5_pair_lt(wd, wi, best_d2, best_i));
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
                        v5_warp_bitonic_sort_dist32(cand_d2, cand_i, lane, true);
                        if (v5_pair_lt(cand_d2, cand_i, best_d2, best_i)) {{
                            best_d2 = cand_d2;
                            best_i = cand_i;
                        }}
                        v5_warp_bitonic_merge_dist32_asc(best_d2, best_i, lane);
                    }}
                }}
            }}
        }}

        int knd = 0;
        if (kind_ptr != nullptr && best_i < n_src) {{
            if (kind_is_tis == 0) {{
                knd = __ldg(&kind_ptr[(size_t)b * (size_t)n_src + (size_t)best_i]) & 1;
            }} else if (best_i >= DEV_P_DIM) {{
                knd = __ldg(&kind_ptr[(size_t)b * (size_t)n_tis + (size_t)(best_i - DEV_P_DIM)]) & 1;
            }}
        }}

        size_t cand_base = ((size_t)b * (size_t)n_tis + (size_t)j) * (size_t)DEV_K_CAND;
        cand32_pk_out[cand_base + (size_t)lane] = (knd << 12) | best_i;

        size_t out_base = ((size_t)b * (size_t)n_tis + (size_t)j) * (size_t)DEV_K_IN;
        if (euclid_topo && zero_birth_mu) {{
            if (lane < DEV_K_IN) {{
                nb_pk_out[out_base + (size_t)lane] = (knd << 18) | (lane << 12) | best_i;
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
                nb_pk_out[out_base + (size_t)lane] = (knd << 18) | (lane << 12) | best_i;
                top_mu_out[out_base + (size_t)lane] = zero_birth_mu ? 0.0f : delta_mu;
            }}
        }} else {{
            float sc = -gamma_d * d_tilde + delta_a - (float)lane * (1e-5f / 32.0f);
            int ln = lane;
            v5_warp_bitonic_sort_score32(sc, ln, lane);
            int win_src = __shfl_sync(0xFFFFFFFFu, best_i, ln);
            int win_knd = __shfl_sync(0xFFFFFFFFu, knd, ln);
            float win_mu = __shfl_sync(0xFFFFFFFFu, delta_mu, ln);
            if (lane < DEV_K_IN) {{
                nb_pk_out[out_base + (size_t)lane] = (win_knd << 18) | (ln << 12) | win_src;
                top_mu_out[out_base + (size_t)lane] = zero_birth_mu ? 0.0f : win_mu;
            }}
        }}
    }}
}}
"""


def _get_or_compile_v5_dev_wire_kernel(
    device: torch.device,
    *,
    block_threads: int = 256,
    min_blks_per_sm: int = 2,
) -> tuple[ctypes.c_void_p, ctypes.c_void_p, dict[str, Any]]:
    dev_idx = 0 if device.index is None else int(device.index)
    props = torch.cuda.get_device_properties(dev_idx)
    maj, min_ = int(props.major), int(props.minor)
    cache_key = (maj, min_)
    if cache_key in _V5_DEV_WIRE_CACHE:
        return _V5_DEV_WIRE_CACHE[cache_key]

    nvrtc, nvcuda, nvrtc_name = _init_nvrtc()
    bt = int(block_threads)
    mb = int(min_blks_per_sm)
    src = build_v5_dev_wire_cuda_source(block_threads=bt, min_blks_per_sm=mb)
    cuda_ver = str(torch.version.cuda or "unknown")
    digest = hashlib.sha256(
        f"{_DEV_WIRE_VERSION_TAG}|{nvrtc_name}|{cuda_ver}|sm_{maj}{min_}|flags=--fmad=false|"
        f"bt={bt}|mb={mb}|{src}".encode("utf-8")
    ).hexdigest()[:32]

    raw_bytes, used_ext = _compile_nvrtc_image(
        src=src,
        cu_name=b"celltype_v5_dev_wire.cu",
        cache_prefix="v5devw",
        digest=digest,
        maj=maj,
        min_=min_,
        nvrtc=nvrtc,
        err_ctx="v5_develop_wire_fused",
    )

    img = ctypes.create_string_buffer(raw_bytes, len(raw_bytes))
    mod = ctypes.c_void_p()
    fn = ctypes.c_void_p()
    rc = nvcuda.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(img, ctypes.c_void_p))
    if rc != 0:
        raise RuntimeError(f"cuModuleLoadData(v5_develop_wire_fused) failed with rc={rc}")
    rc = nvcuda.cuModuleGetFunction(ctypes.byref(fn), mod, b"v5_develop_wire_fused")
    if rc != 0:
        raise RuntimeError(f"cuModuleGetFunction(v5_develop_wire_fused) failed with rc={rc}")

    shm, loc, regs, max_thr = ctypes.c_int(), ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    assert nvcuda.cuFuncGetAttribute(ctypes.byref(max_thr), CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, fn) == 0
    assert nvcuda.cuFuncGetAttribute(ctypes.byref(shm), CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, fn) == 0
    assert nvcuda.cuFuncGetAttribute(ctypes.byref(loc), CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, fn) == 0
    assert nvcuda.cuFuncGetAttribute(ctypes.byref(regs), CU_FUNC_ATTRIBUTE_NUM_REGS, fn) == 0

    ref_dyn_smem = (6 * (P_DIM + DEFAULT_N_MID + N_OUT) + DEV_WIRE_SMEM_WEIGHT_FLOATS) * 4
    blks_sm = ctypes.c_int(0)
    if int(max_thr.value) >= bt:
        nvcuda.cuOccupancyMaxActiveBlocksPerMultiprocessor(
            ctypes.byref(blks_sm), fn, bt, ctypes.c_size_t(ref_dyn_smem)
        )

    attrs: dict[str, Any] = {
        "kernel": "v5_develop_wire_fused",
        "version_tag": _DEV_WIRE_VERSION_TAG,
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
        raise RuntimeError(f"v5_develop_wire_fused local register spill forbidden: {attrs}")
    if not (0 < attrs["num_regs"] <= 255):
        raise RuntimeError(f"v5_develop_wire_fused invalid num_regs: {attrs}")
    if attrs["active_blks_per_sm_n768"] < 1:
        raise RuntimeError(f"v5_develop_wire_fused zero occupancy at n_mid=768: {attrs}")

    _V5_DEV_WIRE_CACHE[cache_key] = (mod, fn, attrs)
    return mod, fn, attrs


def get_v5_dev_wire_attrs(n_mid: int = DEFAULT_N_MID, *, device: torch.device | str = "cuda") -> dict[str, Any]:
    """Compile (or fetch cached) V5 fused development kernel and return hardware attributes for `n_mid`."""
    enforce_pure_fp32()
    dev = torch.device(device)
    nm = int(n_mid)
    n_tis = nm + N_OUT
    n_src = P_DIM + n_tis
    if n_src > DEV_WIRE_MAX_N_SRC:
        raise ValueError(f"n_src={n_src} exceeds DEV_WIRE_MAX_N_SRC={DEV_WIRE_MAX_N_SRC}")
    _, fn, base_attrs = _get_or_compile_v5_dev_wire_kernel(dev)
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


probe_v5_dev_wire_attrs = get_v5_dev_wire_attrs


def _as_batch_vec_f32(x: torch.Tensor | float, B: int, device: torch.device, name: str) -> torch.Tensor:
    if isinstance(x, (int, float)):
        return torch.full((B,), float(x), dtype=torch.float32, device=device)
    t = x.to(device=device, dtype=torch.float32)
    if t.ndim == 0:
        return t.expand(B).contiguous()
    if t.ndim != 1 or int(t.shape[0]) != B:
        raise ValueError(f"Expected {name} shape ({B},), got {tuple(t.shape)}")
    return t.contiguous()


def run_v5_develop_wire_cuda(
    pos: torch.Tensor,                      # float32[B, N_src, 3]
    z_emb: torch.Tensor,                    # float32[B, N_src, 3]
    gamma_d: torch.Tensor | float,          # float32[B] or scalar
    w1: torch.Tensor,                       # float32[B, 5, 10]
    b1: torch.Tensor,                       # float32[B, 5]
    w2_a: torch.Tensor,                     # float32[B, 5]
    w2_mu: torch.Tensor,                    # float32[B, 5]
    b2: torch.Tensor,                       # float32[B, 2]
    edge_kind_src: torch.Tensor | None = None,  # int32[B, N_src] in {0, 1}
    *,
    node_type: torch.Tensor | None = None,      # int32[B, N_tis] in {0, 1} fallback
    n_mid: int,
    k_cand: int = K_CAND,
    k_in: int = K_IN,
    euclid_topo: bool = False,
    zero_birth_mu: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-spill NVRTC fused 32-NN + `f_wire (10->5->2)` + Top-12 V5 wiring kernel.

    Returns `(nb_pk [B, N_tis, 12] int32, cand32_pk [B, N_tis, 32] int32, mu0 [B, N_tis, 12] float32)`.
    """
    enforce_pure_fp32()
    if int(k_cand) != K_CAND or int(k_in) != K_IN:
        raise ValueError(f"run_v5_develop_wire_cuda requires k_cand={K_CAND}, k_in={K_IN}; got ({k_cand}, {k_in})")
    if not pos.is_cuda:
        raise ValueError("run_v5_develop_wire_cuda requires CUDA tensors.")
    dev = pos.device
    B = int(pos.shape[0])
    nm = int(n_mid)
    n_tis = nm + N_OUT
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
        raise ValueError(f"n_mid={nm} must be >= k_cand={K_CAND} so output ports have >= {K_CAND} non-sensory sources")

    nb_pk_out = torch.empty((B, n_tis, K_IN), dtype=torch.int32, device=dev)
    cand32_pk_out = torch.empty((B, n_tis, K_CAND), dtype=torch.int32, device=dev)
    mu0_out = torch.empty((B, n_tis, K_IN), dtype=torch.float32, device=dev)
    if B == 0:
        return nb_pk_out, cand32_pk_out, mu0_out

    kind_c: torch.Tensor | None = None
    kind_is_tis = 0
    if edge_kind_src is not None:
        if tuple(edge_kind_src.shape) != (B, n_src):
            raise ValueError(f"Expected edge_kind_src {(B, n_src)}, got {tuple(edge_kind_src.shape)}")
        kind_c = edge_kind_src.to(device=dev, dtype=torch.int32).contiguous()
        kind_is_tis = 0
    elif node_type is not None:
        if tuple(node_type.shape) != (B, n_tis):
            raise ValueError(f"Expected node_type {(B, n_tis)}, got {tuple(node_type.shape)}")
        kind_c = node_type.to(device=dev, dtype=torch.int32).contiguous()
        kind_is_tis = 1

    pos_c = pos.to(device=dev, dtype=torch.float32).contiguous()
    z_c = z_emb.to(device=dev, dtype=torch.float32).contiguous()
    gd_c = _as_batch_vec_f32(gamma_d, B, dev, "gamma_d")
    w1_c = w1.to(device=dev, dtype=torch.float32).contiguous()
    b1_c = b1.to(device=dev, dtype=torch.float32).contiguous()
    w2a_c = w2_a.to(device=dev, dtype=torch.float32).contiguous()
    w2mu_c = w2_mu.to(device=dev, dtype=torch.float32).contiguous()
    b2_c = b2.to(device=dev, dtype=torch.float32).contiguous()

    _, fn, attrs = _get_or_compile_v5_dev_wire_kernel(dev)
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
    c_kit = ctypes.c_int(kind_is_tis)
    p_pos = ctypes.c_void_p(int(pos_c.data_ptr()))
    p_z = ctypes.c_void_p(int(z_c.data_ptr()))
    p_gd = ctypes.c_void_p(int(gd_c.data_ptr()))
    p_w1 = ctypes.c_void_p(int(w1_c.data_ptr()))
    p_b1 = ctypes.c_void_p(int(b1_c.data_ptr()))
    p_w2a = ctypes.c_void_p(int(w2a_c.data_ptr()))
    p_w2mu = ctypes.c_void_p(int(w2mu_c.data_ptr()))
    p_b2 = ctypes.c_void_p(int(b2_c.data_ptr()))
    p_knd = ctypes.c_void_p(int(kind_c.data_ptr()) if kind_c is not None else 0)
    p_nb = ctypes.c_void_p(int(nb_pk_out.data_ptr()))
    p_c32 = ctypes.c_void_p(int(cand32_pk_out.data_ptr()))
    p_mu = ctypes.c_void_p(int(mu0_out.data_ptr()))

    args = (
        c_B, c_nm, c_df, c_kit,
        p_pos, p_z, p_gd, p_w1, p_b1, p_w2a, p_w2mu, p_b2, p_knd,
        p_nb, p_c32, p_mu,
    )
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
            f"cuLaunchKernel(v5_develop_wire_fused) failed with rc={rc} "
            f"(B={B}, tiles_y={tiles_y}, n_mid={nm}, dyn_smem={dyn_smem})"
        )
    return nb_pk_out, cand32_pk_out, mu0_out


# ---------------------------------------------------------------------------
# CUDA C++ Source Generator — V5 2-Sync Fused PondWorld-V5 + 4-GLU Rollout
# ---------------------------------------------------------------------------

def build_v5_cuda_source(
    *,
    n_mid: int,
    body_mode: int | str,
    act_mode: int | str,
    rewire_mode: bool | int | str = False,
    plastic: bool = True,
    reg_mode: int = 1,
    block_threads: int = 832,
    min_blks_per_sm: int = 1,
    max_iters: int = 1,
    no_abl: bool = False,
) -> str:
    """Build specialized pure-FP32 CUDA C++ source for Celltype Graph V5 rollout."""
    nm = int(n_mid)
    bm = normalize_body_mode(body_mode)
    am = normalize_act_mode(act_mode)
    pl = 1 if plastic else 0
    rw = 1 if (pl and normalize_rewire_mode(rewire_mode)) else 0
    rm = int(reg_mode)
    bt = int(block_threads)
    mb = max(1, int(min_blks_per_sm))
    mi = max(1, int(max_iters))
    na = 1 if no_abl else 0
    num_mid_warps = (nm + 31) // 32

    defs = f"""
#define N_MID {nm}
#define A_PORTS {A_PORTS}
#define G_GLOB {G_GLOB}
#define N_OUT {N_OUT}
#define P_DIM {P_DIM}
#define K_IN {K_IN}
#define K_CAND {K_CAND}
#define N_BLOBS {N_BLOBS}
#define N_TIS (N_MID + N_OUT)
#define N_SRC (P_DIM + N_TIS)
#define PLAST_DIM {PLAST_DIM}
#define NUM_MID_WARPS {num_mid_warps}

#define BODY_MODE {bm}
#define ACT_MODE {am}
#define PLASTIC {pl}
#define REWIRE_MODE {rw}
#define REG_MODE {rm}
#define BLOCK_THREADS {bt}
#define POND_TID ((REG_MODE >= 1) ? (BLOCK_THREADS - 32) : 0)
#define MIN_BLOCKS_PER_SM {mb}
#define MAX_ITERS {mi}
#define NO_ABL {na}

#define BODY_JELLY {BODY_JELLY}
#define BODY_FISH  {BODY_FISH}

#define TYPE_EXC   {TYPE_EXC}
#define TYPE_INHIB {TYPE_INHIB}

#define ACT_BITANH  {ACT_BITANH}
#define ACT_POSTANH {ACT_POSTANH}
#define ACT_LIF     {ACT_LIF}

#define ABL_OMIT_SENS        {ABL_OMIT_SENS}
#define ABL_OMIT_CTX         {ABL_OMIT_CTX}
#define ABL_NO_FOG           {ABL_NO_FOG}
#define ABL_ZERO_H_FOG       {ABL_ZERO_H_FOG}
#define ABL_FREEZE_MID_PLAST {ABL_FREEZE_MID_PLAST}
#define ABL_INHIB            {ABL_INHIB}
#define ABL_OMIT_INTERO      {ABL_OMIT_INTERO}
#define ABL_ZERO_GLOB        {ABL_ZERO_GLOB}
#define ABL_ZERO_SEMI        {ABL_ZERO_SEMI}

#define POND_ACC_DIM  {_N_POND_ACC}
#define TRAJ_PACK_DIM {_TRAJ_PACK_DIM}

#define V5_PI_F      3.14159265358979323846f
#define V5_TWO_PI_F  6.28318530717958647692f
"""

    helpers = r"""
struct PondSmem {
    float x, y, vx, vy, th, om;
    float last_food, last_poison;
    float cx[N_BLOBS];
    float cy[N_BLOBS];
    float E[N_BLOBS];
    unsigned int grow_mask;
    unsigned int rng_cnt;
    float cos_th_w, sin_th_w, cos_psi_w, sin_psi_w, s0_val;
    int phi_fog;
    unsigned int world_seed;
    int inv_mot_perm[A_PORTS];
    int sens_perm[P_DIM];
    int s2_bounds[11];
#if ACT_MODE == ACT_LIF
    float lam_pre;
    float om_lam_pre;
#endif
    float us_cur;
    float vf_cur;
    float r_true_cur;
    float s_val_cur;
    float e_eff_cur;
    float g_food_cur;
    float g_poison_cur;
    float eat_x_cur;
    float eat_y_cur;
    float us_stage1;
    int s2_cursor;
#if BODY_MODE == BODY_FISH
    float sin_th_cur;
    float cos_th_cur;
#endif
    float r_sum;
    float s0_sum;
    float s1_sum;
    float s2_sum;
    float rev_sum;
    float fog_sum;
    float clr_sum;
    float food_sum;
    float pois_sum;
    float eff_sum;
    float speed_sum;
    float max_abs_p;
    int wall_cnt;
    int resp_cnt;
    int fog_cnt;
    int clr_cnt;
    int s0_cnt;
    int s1_cnt;
    int s2_cnt;
    int rev_cnt;
    int mot_sat_cnt;
#if !NO_ABL
    float mot_max_abs[A_PORTS];
#endif
};

#if PLASTIC
__device__ __forceinline__ float v5_fast_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ void v5_compute_pre_inv(
    float h_t,
    float dh,
    float m_semi,
    float g0,
    float g1,
    float4 beta4,
    const float* __restrict__ s_pl,
    float& pa0, float& pa1, float& pa2, float& pa3,
    float& pb0, float& pb1, float& pb2, float& pb3
) {
    const float* W_a = s_pl;
    const float* b_a = s_pl + 32;
    const float* W_b = s_pl + 36;
    const float* b_b = s_pl + 68;

    pa0 = ((W_a[1]  * h_t + W_a[2]  * dh) + (W_a[3]  * m_semi + (W_a[4]  * g0 + W_a[5]  * g1))) + (b_a[0] + beta4.x);
    pa1 = ((W_a[9]  * h_t + W_a[10] * dh) + (W_a[11] * m_semi + (W_a[12] * g0 + W_a[13] * g1))) + (b_a[1] + beta4.y);
    pa2 = ((W_a[17] * h_t + W_a[18] * dh) + (W_a[19] * m_semi + (W_a[20] * g0 + W_a[21] * g1))) + (b_a[2] + beta4.z);
    pa3 = ((W_a[25] * h_t + W_a[26] * dh) + (W_a[27] * m_semi + (W_a[28] * g0 + W_a[29] * g1))) + (b_a[3] + beta4.w);

    pb0 = ((W_b[1]  * h_t + W_b[2]  * dh) + (W_b[3]  * m_semi + (W_b[4]  * g0 + W_b[5]  * g1))) + b_b[0];
    pb1 = ((W_b[9]  * h_t + W_b[10] * dh) + (W_b[11] * m_semi + (W_b[12] * g0 + W_b[13] * g1))) + b_b[1];
    pb2 = ((W_b[17] * h_t + W_b[18] * dh) + (W_b[19] * m_semi + (W_b[20] * g0 + W_b[21] * g1))) + b_b[2];
    pb3 = ((W_b[25] * h_t + W_b[26] * dh) + (W_b[27] * m_semi + (W_b[28] * g0 + W_b[29] * g1))) + b_b[3];
}

__device__ __forceinline__ void v5_eval_4glu_edge(
    float v0,
    float e_cur,
    float w_cur,
    float b_fe_j,
    float b_fW_j,
    float pa0, float pa1, float pa2, float pa3,
    float pb0, float pb1, float pb2, float pb3,
    const float* __restrict__ s_pl,
    float& f0_out,
    float& f1_out,
    float& i0_out,
    float& i1_out,
    float& s0_out,
    float& s1_out
#if REWIRE_MODE
    , float& u_rew_out
#endif
) {
    const float* W_a = s_pl;
    const float* W_b = s_pl + 36;

    float q0 = tanhf(pa0 + ((W_a[0]  * v0 + W_a[6]  * e_cur) + W_a[7]  * w_cur))
             * tanhf(pb0 + ((W_b[0]  * v0 + W_b[6]  * e_cur) + W_b[7]  * w_cur));
    float q1 = tanhf(pa1 + ((W_a[8]  * v0 + W_a[14] * e_cur) + W_a[15] * w_cur))
             * tanhf(pb1 + ((W_b[8]  * v0 + W_b[14] * e_cur) + W_b[15] * w_cur));
    float q2 = tanhf(pa2 + ((W_a[16] * v0 + W_a[22] * e_cur) + W_a[23] * w_cur))
             * tanhf(pb2 + ((W_b[16] * v0 + W_b[22] * e_cur) + W_b[23] * w_cur));
    float q3 = tanhf(pa3 + ((W_a[24] * v0 + W_a[30] * e_cur) + W_a[31] * w_cur))
             * tanhf(pb3 + ((W_b[24] * v0 + W_b[30] * e_cur) + W_b[31] * w_cur));

    const float* W_f = s_pl + 72;
    const float* W_i = s_pl + 80;
    const float* b_i = s_pl + 88;
    const float* W_h = s_pl + 90;
    const float* b_h = s_pl + 98;

    float pf0 = ((W_f[0] * q0 + W_f[1] * q1) + (W_f[2] * q2 + W_f[3] * q3)) + b_fe_j;
    float pf1 = ((W_f[4] * q0 + W_f[5] * q1) + (W_f[6] * q2 + W_f[7] * q3)) + b_fW_j;
    f0_out = v5_fast_sigmoid(pf0);
    f1_out = v5_fast_sigmoid(pf1);

    float pi0 = ((W_i[0] * q0 + W_i[1] * q1) + (W_i[2] * q2 + W_i[3] * q3)) + b_i[0];
    float pi1 = ((W_i[4] * q0 + W_i[5] * q1) + (W_i[6] * q2 + W_i[7] * q3)) + b_i[1];
    i0_out = v5_fast_sigmoid(pi0);
    i1_out = v5_fast_sigmoid(pi1);

    float ph0 = ((W_h[0] * q0 + W_h[1] * q1) + (W_h[2] * q2 + W_h[3] * q3)) + b_h[0];
    float ph1 = ((W_h[4] * q0 + W_h[5] * q1) + (W_h[6] * q2 + W_h[7] * q3)) + b_h[1];
    s0_out = tanhf(ph0);
    s1_out = tanhf(ph1);

#if REWIRE_MODE
    const float* w_rew = s_pl + 100;
    u_rew_out = ((w_rew[0] * q0 + w_rew[1] * q1) + (w_rew[2] * q2 + w_rew[3] * q3)) + s_pl[104];
#endif
}

__device__ __forceinline__ void v5_reduce_pnuc_warp(
    int lane,
    const float s_warp_semi[NUM_MID_WARPS][4],
    const float s_inv_pi_sum[4],
    float& pn0,
    float& pn1,
    float& pn2,
    float& pn3
) {
    float v0 = (lane < NUM_MID_WARPS) ? s_warp_semi[lane][0] : 0.0f;
    float v1 = (lane < NUM_MID_WARPS) ? s_warp_semi[lane][1] : 0.0f;
    float v2 = (lane < NUM_MID_WARPS) ? s_warp_semi[lane][2] : 0.0f;
    float v3 = (lane < NUM_MID_WARPS) ? s_warp_semi[lane][3] : 0.0f;
#if NUM_MID_WARPS > 32
    if (lane + 32 < NUM_MID_WARPS) {
        v0 += s_warp_semi[lane + 32][0];
        v1 += s_warp_semi[lane + 32][1];
        v2 += s_warp_semi[lane + 32][2];
        v3 += s_warp_semi[lane + 32][3];
    }
#endif
    v0 += __shfl_down_sync(0xFFFFFFFFu, v0, 16);
    v1 += __shfl_down_sync(0xFFFFFFFFu, v1, 16);
    v2 += __shfl_down_sync(0xFFFFFFFFu, v2, 16);
    v3 += __shfl_down_sync(0xFFFFFFFFu, v3, 16);
    v0 += __shfl_down_sync(0xFFFFFFFFu, v0, 8);
    v1 += __shfl_down_sync(0xFFFFFFFFu, v1, 8);
    v2 += __shfl_down_sync(0xFFFFFFFFu, v2, 8);
    v3 += __shfl_down_sync(0xFFFFFFFFu, v3, 8);
    v0 += __shfl_down_sync(0xFFFFFFFFu, v0, 4);
    v1 += __shfl_down_sync(0xFFFFFFFFu, v1, 4);
    v2 += __shfl_down_sync(0xFFFFFFFFu, v2, 4);
    v3 += __shfl_down_sync(0xFFFFFFFFu, v3, 4);
    v0 += __shfl_down_sync(0xFFFFFFFFu, v0, 2);
    v1 += __shfl_down_sync(0xFFFFFFFFu, v1, 2);
    v2 += __shfl_down_sync(0xFFFFFFFFu, v2, 2);
    v3 += __shfl_down_sync(0xFFFFFFFFu, v3, 2);
    v0 += __shfl_down_sync(0xFFFFFFFFu, v0, 1);
    v1 += __shfl_down_sync(0xFFFFFFFFu, v1, 1);
    v2 += __shfl_down_sync(0xFFFFFFFFu, v2, 1);
    v3 += __shfl_down_sync(0xFFFFFFFFu, v3, 1);
    if (lane == 0) {
        v0 *= s_inv_pi_sum[0];
        v1 *= s_inv_pi_sum[1];
        v2 *= s_inv_pi_sum[2];
        v3 *= s_inv_pi_sum[3];
    }
    pn0 = __shfl_sync(0xFFFFFFFFu, v0, 0);
    pn1 = __shfl_sync(0xFFFFFFFFu, v1, 0);
    pn2 = __shfl_sync(0xFFFFFFFFu, v2, 0);
    pn3 = __shfl_sync(0xFFFFFFFFu, v3, 0);
}
#endif

__device__ __forceinline__ float v5_splitmix32_next(unsigned int world_seed, unsigned int& rng_cnt) {
    unsigned int c = rng_cnt;
    rng_cnt = c + 1u;
    unsigned int z = world_seed * 0x9E3779B9u + c * 0x7F4A7C15u;
    z = (z ^ (z >> 16)) * 0x85EBCA6Bu;
    z = (z ^ (z >> 13)) * 0xC2B2AE35u;
    z = z ^ (z >> 16);
    return (float)(z >> 8) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ void v5_sincos_pi(float x, float& s_out, float& c_out) {
    float qf = rintf(x * 0.63661977236758134308f);
    int q = (int)qf;
    float r = (x - qf * 1.57079637050628662109375f) - qf * (-4.37113900018624283e-8f);
    float r2 = r * r;
    float sr = r + (r * r2) * (-1.6666654611e-1f + r2 * (8.3321608736e-3f + r2 * (-1.9515295891e-4f)));
    float cr = (1.0f - 0.5f * r2) + (r2 * r2) * (4.166664568298827e-2f + r2 * (-1.388731625493765e-3f + r2 * 2.443315711809948e-5f));
    float s = (q & 1) ? cr : sr;
    float c = (q & 1) ? -sr : cr;
    if (q & 2) { s = -s; c = -c; }
    s_out = s;
    c_out = c;
}

__device__ __forceinline__ float v5_cos_pi(float x) {
    float s_unused, c_out;
    v5_sincos_pi(x, s_unused, c_out);
    return c_out;
}

__device__ __forceinline__ float v5_u_season_fast(int ts, const int* bnd, int& cursor) {
    if (ts == 0 || cursor < 1 || ts < bnd[cursor] - 15) cursor = 1;
    if (ts < bnd[1] - 15) return 1.0f;
    #pragma unroll 1
    while (cursor <= 9 && ts >= bnd[cursor] + 15) {
        ++cursor;
    }
    if (cursor > 9) return -1.0f;
    int bk = bnd[cursor];
    if (ts >= bk - 15) {
        float hit_sgn = (cursor & 1) ? 1.0f : -1.0f;
        return hit_sgn * v5_cos_pi(V5_PI_F * ((float)(ts - (bk - 15)) + 0.5f) / 30.0f);
    }
    return ((cursor - 1) & 1) ? -1.0f : 1.0f;
}

__device__ __forceinline__ float v5_v_fog_at(int phi, bool no_fog) {
    if (no_fog || phi < 72) return 1.0f;
    if (phi < 80) {
        return 0.5f * (1.0f + v5_cos_pi(V5_PI_F * ((float)(phi - 72) + 0.5f) / 8.0f));
    }
    if (phi < 112) return 0.0f;
    return 0.5f * (1.0f - v5_cos_pi(V5_PI_F * ((float)(phi - 112) + 0.5f) / 8.0f));
}

__device__ __forceinline__ void v5_compute_sensory_warp(
    int lane,
    int b,
    int t,
    int flags,
    int shuf_B,
    int shuf_t_base,
    int shuf_T,
    const float* __restrict__ shuf_intero_ext,
    PondSmem& sp,
    float* s_xraw,
    float* s_h_dst
#if ACT_MODE == ACT_LIF
    , float* s_p_dst,
    const float* s_p_prev
#endif
) {
#if !NO_ABL
    if ((flags & ABL_OMIT_SENS) != 0) {
        if (lane < P_DIM) {
            s_h_dst[lane] = 0.0f;
#if ACT_MODE == ACT_LIF
            s_p_dst[lane] = sp.om_lam_pre * s_p_prev[lane];
#endif
        }
        __syncwarp(0xFFFFFFFFu);
        return;
    }
#endif
    float vf = 0.0f, us = 0.0f, px = 0.0f, py = 0.0f, ca = 0.0f, sa = 0.0f;
    if (lane == 0) {
        int phi = (t + sp.phi_fog) % 120;
#if NO_ABL
        vf = v5_v_fog_at(phi, false);
#else
        vf = v5_v_fog_at(phi, (flags & ABL_NO_FOG) != 0);
#endif
        int ts = t % 7200;
        us = v5_u_season_fast(ts, sp.s2_bounds, sp.s2_cursor);
        sp.vf_cur = vf;
        sp.us_cur = us;
        px = sp.x;
        py = sp.y;
#if BODY_MODE == BODY_JELLY
        ca = sp.cos_psi_w;
        sa = sp.sin_psi_w;
#else
        v5_sincos_pi(sp.th, sa, ca);
        sp.sin_th_cur = sa;
        sp.cos_th_cur = ca;
#endif
    }
    vf = __shfl_sync(0xFFFFFFFFu, vf, 0);
    us = __shfl_sync(0xFFFFFFFFu, us, 0);
    px = __shfl_sync(0xFFFFFFFFu, px, 0);
    py = __shfl_sync(0xFFFFFFFFu, py, 0);
    ca = __shfl_sync(0xFFFFFFFFu, ca, 0);
    sa = __shfl_sync(0xFFFFFFFFu, sa, 0);

    // Lanes 0..23: Zones 0 & 1 (odor A/B across 4 antennas x 3 patches)
    float term = 0.0f;
    int q_o = lane / 6;
    int m_o = lane - q_o * 6;
    if (lane < 24) {
        float sx = (q_o == 0) ? ca : ((q_o == 1) ? -ca : ((q_o == 2) ? -sa : sa));
        float sy = (q_o == 0) ? sa : ((q_o == 1) ? -sa : ((q_o == 2) ? ca : -ca));
        float qx = px + 0.18f * sx;
        float qy = py + 0.18f * sy;
        float dx = qx - sp.cx[m_o];
        float dy = qy - sp.cy[m_o];
        float d2 = dx * dx + dy * dy;
        term = sp.E[m_o] * expf(-d2 / 0.605f);
    }
    float t1 = __shfl_down_sync(0xFFFFFFFFu, term, 1);
    float t2 = __shfl_down_sync(0xFFFFFFFFu, term, 2);
    if (lane < 24 && (m_o == 0 || m_o == 3)) {
        float o_sum = (term + t1) + t2;
        int dst_q = (m_o == 0) ? q_o : (4 + q_o);
        s_xraw[dst_q] = vf * tanhf(0.60f * o_sum);
    }

    // Lanes 24..27: Zone 2 (wall whiskers)
    if (lane >= 24 && lane < 28) {
        int q_w = lane - 24;
        float sx = (q_w == 0) ? ca : ((q_w == 1) ? -ca : ((q_w == 2) ? -sa : sa));
        float sy = (q_w == 0) ? sa : ((q_w == 1) ? -sa : ((q_w == 2) ? ca : -ca));
        float dx_w = 1e9f;
        if (sx > 1e-6f) dx_w = (1.0f - px) / sx;
        else if (sx < -1e-6f) dx_w = (1.0f + px) / (-sx);
        float dy_w = 1e9f;
        if (sy > 1e-6f) dy_w = (1.0f - py) / sy;
        else if (sy < -1e-6f) dy_w = (1.0f + py) / (-sy);
        float d_wall = fmaxf(0.0f, fminf(dx_w, dy_w));
        s_xraw[8 + q_w] = expf(-(d_wall * d_wall) * 8.0f);
    }

    // Lane 28: Zone 3 (season context 12..15)
    if (lane == 28) {
#if NO_ABL
        float p_a = 0.5f * (1.0f + us);
        float p_b = 1.0f - p_a;
        s_xraw[12] = p_a;
        s_xraw[13] = p_a;
        s_xraw[14] = p_b;
        s_xraw[15] = p_b;
#else
        if ((flags & ABL_OMIT_CTX) != 0) {
            s_xraw[12] = 0.0f;
            s_xraw[13] = 0.0f;
            s_xraw[14] = 0.0f;
            s_xraw[15] = 0.0f;
        } else {
            float p_a = 0.5f * (1.0f + us);
            float p_b = 1.0f - p_a;
            s_xraw[12] = p_a;
            s_xraw[13] = p_a;
            s_xraw[14] = p_b;
            s_xraw[15] = p_b;
        }
#endif
    }

    // Lane 29: Zone 4 (raw interoception [G_food, G_food, G_poison, G_poison])
    if (lane == 29) {
#if NO_ABL
        s_xraw[16] = sp.last_food;
        s_xraw[17] = sp.last_food;
        s_xraw[18] = sp.last_poison;
        s_xraw[19] = sp.last_poison;
#else
        if ((flags & ABL_OMIT_INTERO) != 0) {
            s_xraw[16] = 0.0f;
            s_xraw[17] = 0.0f;
            s_xraw[18] = 0.0f;
            s_xraw[19] = 0.0f;
        } else if (shuf_intero_ext != nullptr) {
            int sb = (shuf_B == 1) ? 0 : (b % shuf_B);
            size_t off = ((size_t)sb * (size_t)shuf_T + (size_t)(t - shuf_t_base)) * 4u;
            s_xraw[16] = __ldg(&shuf_intero_ext[off + 0u]);
            s_xraw[17] = __ldg(&shuf_intero_ext[off + 1u]);
            s_xraw[18] = __ldg(&shuf_intero_ext[off + 2u]);
            s_xraw[19] = __ldg(&shuf_intero_ext[off + 3u]);
        } else {
            s_xraw[16] = sp.last_food;
            s_xraw[17] = sp.last_food;
            s_xraw[18] = sp.last_poison;
            s_xraw[19] = sp.last_poison;
        }
#endif
    }
    __syncwarp(0xFFFFFFFFu);

    // Lanes 0..19: permute sensory ports into s_h_dst (and LIF s_p_dst)
    if (lane < P_DIM) {
        float sv = s_xraw[sp.sens_perm[lane]];
        s_h_dst[lane] = sv;
#if ACT_MODE == ACT_LIF
        s_p_dst[lane] = sp.om_lam_pre * s_p_prev[lane] + sp.lam_pre * sv;
#endif
    }
}

__device__ __forceinline__ void v5_step_pond_stage1_warp(
    int lane,
    int b,
    int t,
    int t_rec_base,
    int rec_T,
    int flags,
    int shuf_B,
    int shuf_t_base,
    int shuf_T,
    const float* __restrict__ shuf_intero_ext,
    float* __restrict__ rec_intero,
    PondSmem& sp,
    float* s_xraw,
    const float* s_h_nxt
) {
    float ex_b = 0.0f, ey_b = 0.0f;
    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
    float e_eff = 0.0f, s_val = 0.0f, us_cur = 0.0f;

    if (lane == 0) {
#if !NO_ABL
        if (rec_intero != nullptr) {
            size_t dst_off = ((size_t)b * (size_t)rec_T + (size_t)(t - t_rec_base)) * 4u;
            if ((flags & (ABL_OMIT_SENS | ABL_OMIT_INTERO)) != 0) {
                rec_intero[dst_off + 0u] = 0.0f;
                rec_intero[dst_off + 1u] = 0.0f;
                rec_intero[dst_off + 2u] = 0.0f;
                rec_intero[dst_off + 3u] = 0.0f;
            } else if (shuf_intero_ext != nullptr) {
                int sb = (shuf_B == 1) ? 0 : (b % shuf_B);
                size_t src_off = ((size_t)sb * (size_t)shuf_T + (size_t)(t - shuf_t_base)) * 4u;
                rec_intero[dst_off + 0u] = __ldg(&shuf_intero_ext[src_off + 0u]);
                rec_intero[dst_off + 1u] = __ldg(&shuf_intero_ext[src_off + 1u]);
                rec_intero[dst_off + 2u] = __ldg(&shuf_intero_ext[src_off + 2u]);
                rec_intero[dst_off + 3u] = __ldg(&shuf_intero_ext[src_off + 3u]);
            } else {
                rec_intero[dst_off + 0u] = sp.last_food;
                rec_intero[dst_off + 1u] = sp.last_food;
                rec_intero[dst_off + 2u] = sp.last_poison;
                rec_intero[dst_off + 3u] = sp.last_poison;
            }
        }
        #pragma unroll
        for (int k = 0; k < A_PORTS; ++k) {
            float mp = fabsf(s_h_nxt[P_DIM + N_MID + k]);
            if (mp > sp.mot_max_abs[k]) sp.mot_max_abs[k] = mp;
        }
#endif
        m0 = s_h_nxt[P_DIM + N_MID + sp.inv_mot_perm[0]];
        m1 = s_h_nxt[P_DIM + N_MID + sp.inv_mot_perm[1]];
        m2 = s_h_nxt[P_DIM + N_MID + sp.inv_mot_perm[2]];
        m3 = s_h_nxt[P_DIM + N_MID + sp.inv_mot_perm[3]];

        int sat_c = (fabsf(m0) > 0.95f ? 1 : 0)
                  + (fabsf(m1) > 0.95f ? 1 : 0)
                  + (fabsf(m2) > 0.95f ? 1 : 0)
                  + (fabsf(m3) > 0.95f ? 1 : 0);
        sp.mot_sat_cnt += sat_c;

        e_eff = 0.010f * ((m0 * m0 + m1 * m1) + (m2 * m2 + m3 * m3));

        float px = sp.x;
        float py = sp.y;
        float vx = sp.vx;
        float vy = sp.vy;
        float fw_x = -0.25f * (fmaxf(0.0f, px - 0.85f) - fmaxf(0.0f, -0.85f - px));
        float fw_y = -0.25f * (fmaxf(0.0f, py - 0.85f) - fmaxf(0.0f, -0.85f - py));

#if NO_ABL
        us_cur = sp.us_cur;
  #if BODY_MODE == BODY_FISH
        float st = sp.sin_th_cur;
        float ct = sp.cos_th_cur;
  #endif
#else
        us_cur = ((flags & ABL_OMIT_SENS) == 0)
            ? sp.us_cur
            : v5_u_season_fast(t % 7200, sp.s2_bounds, sp.s2_cursor);
  #if BODY_MODE == BODY_FISH
        float st, ct;
        if ((flags & ABL_OMIT_SENS) == 0) {
            st = sp.sin_th_cur;
            ct = sp.cos_th_cur;
        } else {
            v5_sincos_pi(sp.th, st, ct);
        }
  #endif
#endif
        sp.us_stage1 = us_cur;
        s_val = sp.s0_val * us_cur;

#if BODY_MODE == BODY_JELLY
        float f_par = 0.0080f * (m0 - m1);
        float f_perp = 0.0080f * (m2 - m3);
        float fx = f_par * sp.cos_th_w - f_perp * sp.sin_th_w;
        float fy = f_par * sp.sin_th_w + f_perp * sp.cos_th_w;
        vx = (1.0f - 0.12f) * vx + fx + fw_x;
        vy = (1.0f - 0.12f) * vy + fy + fw_y;
        px = px + vx;
        py = py + vy;
#else
        float th = sp.th;
        float om = sp.om;
        float v_par = vx * ct + vy * st;
        float v_perp = -vx * st + vy * ct;
        float f_fwd = 0.0080f * (m0 - m1);
        float tau_yaw = 0.055f * (m2 - m3);
        float v_par_n = (1.0f - 0.12f) * v_par + f_fwd;
        float v_perp_n = (1.0f - 0.48f) * v_perp;
        vx = (v_par_n * ct - v_perp_n * st) + fw_x;
        vy = (v_par_n * st + v_perp_n * ct) + fw_y;
        px = px + vx;
        py = py + vy;
        om = (1.0f - 0.25f) * om + tau_yaw;
        th = th + om;
        while (th > V5_PI_F) th -= V5_TWO_PI_F;
        while (th <= -V5_PI_F) th += V5_TWO_PI_F;
        sp.th = th;
        sp.om = om;
#endif
        if (px > 1.0f) { px = 1.0f; vx = -0.5f * vx; }
        else if (px < -1.0f) { px = -1.0f; vx = -0.5f * vx; }
        if (py > 1.0f) { py = 1.0f; vy = -0.5f * vy; }
        else if (py < -1.0f) { py = -1.0f; vy = -0.5f * vy; }
        sp.x = px;
        sp.y = py;
        sp.vx = vx;
        sp.vy = vy;

#if BODY_MODE == BODY_JELLY
        ex_b = px;
        ey_b = py;
#else
        float st_new, ct_new;
        v5_sincos_pi(th, st_new, ct_new);
        ex_b = px + 0.14f * ct_new;
        ey_b = py + 0.14f * st_new;
#endif
        sp.eat_x_cur = ex_b;
        sp.eat_y_cur = ey_b;
    }
    ex_b = __shfl_sync(0xFFFFFFFFu, ex_b, 0);
    ey_b = __shfl_sync(0xFFFFFFFFu, ey_b, 0);

    if (lane < N_BLOBS) {
        float dx = ex_b - sp.cx[lane];
        float dy = ey_b - sp.cy[lane];
        float d2 = dx * dx + dy * dy;
        float q = fmaxf(0.0f, 1.0f - d2 / 0.2304f);
        s_xraw[lane] = sp.E[lane] * (q * q);
    }
    __syncwarp(0xFFFFFFFFu);

    if (lane == 0) {
        float r_a = (s_xraw[0] + s_xraw[1]) + s_xraw[2];
        float r_b = (s_xraw[3] + s_xraw[4]) + s_xraw[5];
        float pos_s = fmaxf(0.0f, s_val);
        float neg_s = fmaxf(0.0f, -s_val);
        float g_food = pos_s * r_a + neg_s * r_b;
        float g_poison = neg_s * r_a + pos_s * r_b;
        float r_true = (g_food - g_poison) - e_eff;
        sp.r_true_cur = r_true;
        sp.s_val_cur = s_val;
        sp.e_eff_cur = e_eff;
        sp.g_food_cur = g_food;
        sp.g_poison_cur = g_poison;
        sp.last_food = g_food;
        sp.last_poison = g_poison;
    }
}

__device__ __forceinline__ void v5_step_pond_stage2_warp(
    int lane,
    int b,
    int t,
    int t_end,
    int t_rec_base,
    int rec_T,
    int t_traj_first,
    int traj_stride,
    int traj_S,
    int flags,
    int shuf_B,
    int shuf_t_base,
    int shuf_T,
    const float* __restrict__ shuf_intero_ext,
    float* __restrict__ rec_rew,
    float* __restrict__ traj_buf,
    PondSmem& sp,
    float* s_xraw,
    float* s_h_nxt
#if ACT_MODE == ACT_LIF
    , float* s_p_nxt,
    const float* s_p_cur
#endif
) {
    int phi = (t + sp.phi_fog) % 120;
    if (lane == 0) {
        int ts = t % 7200;
        float r_true = sp.r_true_cur;

        sp.r_sum += r_true;
        if (ts < 2400) {
            sp.s0_sum += r_true;
            sp.s0_cnt += 1;
        } else if (ts < 4800) {
            sp.s1_sum += r_true;
            sp.s1_cnt += 1;
        } else {
            sp.s2_sum += r_true;
            sp.s2_cnt += 1;
            if (ts < 5040) {
                sp.rev_sum += r_true;
                sp.rev_cnt += 1;
            }
        }
        if (phi < 72) {
            sp.clr_sum += r_true;
            sp.clr_cnt += 1;
        } else if (phi >= 80 && phi < 112) {
            sp.fog_sum += r_true;
            sp.fog_cnt += 1;
        }

        sp.food_sum += sp.g_food_cur;
        sp.pois_sum += sp.g_poison_cur;
        sp.eff_sum += sp.e_eff_cur;

        float abs_p = fmaxf(fabsf(sp.x), fabsf(sp.y));
        if (abs_p > 0.85f) sp.wall_cnt += 1;
        if (abs_p > sp.max_abs_p) sp.max_abs_p = abs_p;
        sp.speed_sum += sqrtf(sp.vx * sp.vx + sp.vy * sp.vy);

        if (rec_rew != nullptr) {
            rec_rew[(size_t)b * (size_t)rec_T + (size_t)(t - t_rec_base)] = r_true;
        }
    }
    __syncwarp(0xFFFFFFFFu);

    bool is_blob = (lane < N_BLOBS);
    bool is_grow = false;
    bool need_resp = false;
    bool grow_done = false;
    float e_upd = 0.0f;
    if (is_blob) {
        unsigned int bit = 1u << lane;
        is_grow = (sp.grow_mask & bit) != 0u;
        if (is_grow) {
            float e_n = sp.E[lane] + 0.05f;
            if (e_n >= 1.0f) {
                e_upd = 1.0f;
                grow_done = true;
            } else {
                e_upd = e_n;
            }
        } else {
            float e_n = sp.E[lane] - 0.030f * s_xraw[lane];
            if (e_n < 0.15f) {
                need_resp = true;
            } else {
                e_upd = e_n;
            }
        }
    }
    unsigned int resp_mask = __ballot_sync(0xFFFFFFFFu, is_blob && need_resp);
    unsigned int clear_grow_mask = __ballot_sync(0xFFFFFFFFu, is_blob && grow_done);

    if (resp_mask == 0u) {
        if (is_blob) {
            sp.E[lane] = e_upd;
        }
        if (lane == 0 && clear_grow_mask != 0u) {
            sp.grow_mask &= ~clear_grow_mask;
        }
    } else if (lane == 0) {
        float ex = sp.eat_x_cur;
        float ey = sp.eat_y_cur;
        for (int m = 0; m < N_BLOBS; ++m) {
            unsigned int bit = 1u << m;
            if (sp.grow_mask & bit) {
                float e_new = sp.E[m] + 0.05f;
                if (e_new >= 1.0f) {
                    sp.E[m] = 1.0f;
                    sp.grow_mask &= ~bit;
                } else {
                    sp.E[m] = e_new;
                }
            } else {
                float e_new = sp.E[m] - 0.030f * s_xraw[m];
                if (e_new < 0.15f) {
                    sp.resp_cnt += 1;
                    float best_x = 0.0f;
                    float best_y = 0.0f;
                    float best_margin = -1e9f;
                    for (int cand = 0; cand < 16; ++cand) {
                        float ux = v5_splitmix32_next(sp.world_seed, sp.rng_cnt);
                        float uy = v5_splitmix32_next(sp.world_seed, sp.rng_cnt);
                        float cx_c = -0.74f + 1.48f * ux;
                        float cy_c = -0.74f + 1.48f * uy;
                        float dx_s = cx_c - ex;
                        float dy_s = cy_c - ey;
                        float d_self = sqrtf(dx_s * dx_s + dy_s * dy_s);
                        float min_other = 1e9f;
                        for (int o = 0; o < N_BLOBS; ++o) {
                            if (o == m) continue;
                            float dx_o = cx_c - sp.cx[o];
                            float dy_o = cy_c - sp.cy[o];
                            float d_o = sqrtf(dx_o * dx_o + dy_o * dy_o);
                            if (d_o < min_other) min_other = d_o;
                        }
                        if (d_self >= 0.75f && min_other >= 0.36f) {
                            best_x = cx_c;
                            best_y = cy_c;
                            break;
                        }
                        float margin = fminf(d_self - 0.75f, min_other - 0.36f);
                        if (cand == 0 || margin > best_margin) {
                            best_margin = margin;
                            best_x = cx_c;
                            best_y = cy_c;
                        }
                    }
                    sp.cx[m] = best_x;
                    sp.cy[m] = best_y;
                    sp.E[m] = 0.15f;
                    sp.grow_mask |= bit;
                } else {
                    sp.E[m] = e_new;
                }
            }
        }
    }
    __syncwarp(0xFFFFFFFFu);

    if (lane == 0 && traj_buf != nullptr && traj_stride > 0 && t >= t_traj_first && ((t - t_traj_first) % traj_stride) == 0) {
        int s_idx = (t - t_traj_first) / traj_stride;
        if (s_idx < traj_S) {
#if NO_ABL
            float vf_t = sp.vf_cur;
#else
            float vf_t = ((flags & ABL_OMIT_SENS) == 0)
                ? sp.vf_cur
                : v5_v_fog_at(phi, (flags & ABL_NO_FOG) != 0);
#endif
            float* dst = traj_buf + (((size_t)b * (size_t)traj_S + (size_t)s_idx) * (size_t)TRAJ_PACK_DIM);
            dst[0] = sp.x;
            dst[1] = sp.y;
            dst[2] = sp.th;
            #pragma unroll
            for (int m = 0; m < N_BLOBS; ++m) {
                dst[3 + m] = sp.cx[m];
                dst[9 + m] = sp.cy[m];
                dst[15 + m] = sp.E[m];
            }
            dst[21] = vf_t;
            dst[22] = sp.us_stage1;
            dst[23] = s_h_nxt[P_DIM + N_MID + sp.inv_mot_perm[0]];
            dst[24] = s_h_nxt[P_DIM + N_MID + sp.inv_mot_perm[1]];
            dst[25] = s_h_nxt[P_DIM + N_MID + sp.inv_mot_perm[2]];
            dst[26] = s_h_nxt[P_DIM + N_MID + sp.inv_mot_perm[3]];
            dst[27] = sp.r_true_cur;
        }
    }

    if (t + 1 < t_end) {
        v5_compute_sensory_warp(
            lane, b, t + 1, flags, shuf_B, shuf_t_base, shuf_T,
            shuf_intero_ext, sp, s_xraw, s_h_nxt
#if ACT_MODE == ACT_LIF
            , s_p_nxt, s_p_cur
#endif
        );
    } else {
#if ACT_MODE == ACT_LIF
        if (lane < P_DIM) {
            s_p_nxt[lane] = s_p_cur[lane];
        }
#endif
    }
}
"""

    kernel = r"""
extern "C" __global__ void __launch_bounds__(BLOCK_THREADS, MIN_BLOCKS_PER_SM) v5_rollout_chunk(
    int t_start,
    int t_end,
    int t_rec_base,
    int rec_T,
    int t_traj_first,
    int traj_stride,
    int traj_S,
    int B,
    int B_pond,
    int flags,
    int shuf_B,
    int shuf_t_base,
    int shuf_T,
    int live_a1_use_t0,
    // PondBatch read-only world constants
    const float* __restrict__ g_cos_th_w,
    const float* __restrict__ g_sin_th_w,
    const float* __restrict__ g_cos_psi_w,
    const float* __restrict__ g_sin_psi_w,
    const float* __restrict__ g_s0_val,
    const int* __restrict__ g_phi_fog,
    const int* __restrict__ g_world_seed,
    const int* __restrict__ g_inv_mot_perm,
    const int* __restrict__ g_sens_perm,
    const int* __restrict__ g_s2_bounds,
    // PondWorld dynamic state & accumulators (g_pond_pose has 8 floats: x,y,vx,vy,th,om,last_food,last_poison)
    float* __restrict__ g_pond_pose,
    float* __restrict__ g_pond_blobs,
    int* __restrict__ g_pond_i32,
    float* __restrict__ g_pond_acc,
    // Neural parameters, graph & plasticity weights
    const float* __restrict__ g_lam_pre,
    const float* __restrict__ g_plast_w,
    const int* __restrict__ g_node_type,
    const float* __restrict__ g_inv_pi_sum,
    const float* __restrict__ n_dyn4,
    const float* __restrict__ n_film4,
    const float* __restrict__ pi_nuc4,
#if REG_MODE == 1
    int* __restrict__ nb_pk,
    const int* __restrict__ cand32_pk,
    float* __restrict__ g_W,
    float* __restrict__ g_e,
#elif REG_MODE == 2
    int* __restrict__ nb_pk_t,
    const int* __restrict__ cand32_pk,
    float* __restrict__ g_W,
    float* __restrict__ g_e,
#else
    int* __restrict__ nb_pk_t,
    const int* __restrict__ cand32_pk,
    float* __restrict__ g_W_t,
    float* __restrict__ g_e_t,
#endif
    float* __restrict__ g_h,
    float* __restrict__ g_u,
    float* __restrict__ g_p_src,
    // Optional ablations, traces & audit buffers
    const float* __restrict__ shuf_intero_ext,
    const unsigned char* __restrict__ g_lesion,
    float* __restrict__ rec_rew,
    float* __restrict__ rec_intero,
    float* __restrict__ rec_g0,
    float* __restrict__ rec_g1,
    float* __restrict__ rec_pnuc,
    float* __restrict__ traj_buf,
    unsigned long long* __restrict__ g_live_acc,
    unsigned char* __restrict__ g_live_ever,
    int* __restrict__ g_live_a1_cnt,
    float* __restrict__ g_mot_max_abs,
    int* __restrict__ g_rew_tick
) {
    int b = (int)blockIdx.x;
    if (b >= B || t_start >= t_end) return;
    int tid = (int)threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    __shared__ float s_h[2][N_SRC];
#if ACT_MODE == ACT_LIF
    __shared__ float s_p[2][N_SRC];
#endif
#if PLASTIC
    __shared__ float s_plast[2][PLAST_DIM];
    __shared__ float s_warp_semi[NUM_MID_WARPS][4];
    __shared__ float s_inv_pi_sum[4];
    __shared__ float s_glob_p[G_GLOB];
#endif
    __shared__ PondSmem s_pond;
    __shared__ float s_xraw[P_DIM];
#if !NO_ABL
    __shared__ unsigned int s_live_acc[8];
#endif

#if PLASTIC
    if (tid < 2 * PLAST_DIM) {
        int c = (tid < PLAST_DIM) ? 0 : 1;
        int k = (tid < PLAST_DIM) ? tid : (tid - PLAST_DIM);
        s_plast[c][k] = __ldg(&g_plast_w[((size_t)b * 2u + (size_t)c) * (size_t)PLAST_DIM + (size_t)k]);
    }
    if (tid < 4) {
        s_inv_pi_sum[tid] = __ldg(&g_inv_pi_sum[(size_t)b * 4u + (size_t)tid]);
    }
#endif
#if !NO_ABL
    if (tid < 8) {
        s_live_acc[tid] = 0u;
    }
#endif

    if (tid == POND_TID) {
        int wp = (B_pond == B) ? b : (b % B_pond);
        s_pond.s2_cursor = 1;
        s_pond.cos_th_w = __ldg(&g_cos_th_w[wp]);
        s_pond.sin_th_w = __ldg(&g_sin_th_w[wp]);
        s_pond.cos_psi_w = __ldg(&g_cos_psi_w[wp]);
        s_pond.sin_psi_w = __ldg(&g_sin_psi_w[wp]);
        s_pond.s0_val = __ldg(&g_s0_val[wp]);
        s_pond.phi_fog = __ldg(&g_phi_fog[wp]);
        s_pond.world_seed = (unsigned int)__ldg(&g_world_seed[wp]);
        #pragma unroll
        for (int a = 0; a < A_PORTS; ++a) {
            s_pond.inv_mot_perm[a] = __ldg(&g_inv_mot_perm[wp * A_PORTS + a]);
        }
        #pragma unroll
        for (int s = 0; s < P_DIM; ++s) {
            s_pond.sens_perm[s] = __ldg(&g_sens_perm[wp * P_DIM + s]);
        }
        #pragma unroll
        for (int k = 0; k < 11; ++k) {
            s_pond.s2_bounds[k] = __ldg(&g_s2_bounds[wp * 11 + k]);
        }

        const float* bp = g_pond_pose + (size_t)b * 8u;
        s_pond.x = bp[0];
        s_pond.y = bp[1];
        s_pond.vx = bp[2];
        s_pond.vy = bp[3];
        s_pond.th = bp[4];
        s_pond.om = bp[5];
        s_pond.last_food = bp[6];
        s_pond.last_poison = bp[7];

        const float* bb = g_pond_blobs + (size_t)b * 18u;
        #pragma unroll
        for (int m = 0; m < N_BLOBS; ++m) {
            s_pond.cx[m] = bb[m];
            s_pond.cy[m] = bb[6 + m];
            s_pond.E[m] = bb[12 + m];
        }
        s_pond.grow_mask = (unsigned int)g_pond_i32[b * 2 + 0];
        s_pond.rng_cnt = (unsigned int)g_pond_i32[b * 2 + 1];

#if ACT_MODE == ACT_LIF
        float lp = __ldg(&g_lam_pre[b]);
        s_pond.lam_pre = lp;
        s_pond.om_lam_pre = 1.0f - lp;
#endif
        const float* ba = g_pond_acc + (size_t)b * (size_t)POND_ACC_DIM;
        s_pond.r_sum = ba[0];
        s_pond.s0_sum = ba[1];
        s_pond.s1_sum = ba[2];
        s_pond.s2_sum = ba[3];
        s_pond.rev_sum = ba[4];
        s_pond.fog_sum = ba[5];
        s_pond.clr_sum = ba[6];
        s_pond.food_sum = ba[7];
        s_pond.pois_sum = ba[8];
        s_pond.eff_sum = ba[9];
        s_pond.wall_cnt = (int)ba[10];
        s_pond.resp_cnt = (int)ba[11];
        s_pond.speed_sum = ba[12];
        s_pond.max_abs_p = ba[13];
        s_pond.mot_sat_cnt = (int)ba[14];
        s_pond.s0_cnt = (int)ba[15];
        s_pond.s1_cnt = (int)ba[16];
        s_pond.s2_cnt = (int)ba[17];
        s_pond.rev_cnt = (int)ba[18];
        s_pond.fog_cnt = (int)ba[19];
        s_pond.clr_cnt = (int)ba[20];

#if !NO_ABL
        if (g_mot_max_abs != nullptr) {
            #pragma unroll
            for (int k = 0; k < A_PORTS; ++k) {
                s_pond.mot_max_abs[k] = g_mot_max_abs[b * A_PORTS + k];
            }
        } else {
            #pragma unroll
            for (int k = 0; k < A_PORTS; ++k) {
                s_pond.mot_max_abs[k] = 0.0f;
            }
        }
#endif
    }

#if REG_MODE >= 1
  #if ACT_MODE == ACT_LIF
    if (tid >= POND_TID) {
        int pond_lane = tid - POND_TID;
        if (pond_lane < P_DIM) {
            s_p[1][pond_lane] = g_p_src[(size_t)b * (size_t)N_SRC + (size_t)pond_lane];
        }
    }
  #endif
    // Note: in REG_MODE >= 1, tid == POND_TID populates s_pond before initial __syncthreads(),
    // so compute sensory(t_start) right after initial barrier? No, s_pond is populated by tid == POND_TID!
    // Wait: other lanes of warp 25 need s_pond fields (x, y, cx, cy, E, etc.) loaded by lane 0!
    // __syncwarp inside if (tid >= POND_TID) synchronizes all 32 lanes of warp 25 AFTER tid == POND_TID loaded s_pond!
    if (tid >= POND_TID) {
        int pond_lane = tid - POND_TID;
        __syncwarp(0xFFFFFFFFu);
  #if ACT_MODE == ACT_LIF
        v5_compute_sensory_warp(
            pond_lane, b, t_start, flags, shuf_B, shuf_t_base, shuf_T,
            shuf_intero_ext, s_pond, s_xraw, s_h[0], s_p[0], s_p[1]
        );
  #else
        v5_compute_sensory_warp(
            pond_lane, b, t_start, flags, shuf_B, shuf_t_base, shuf_T,
            shuf_intero_ext, s_pond, s_xraw, s_h[0]
        );
  #endif
    }
#else
    if (tid < 32) {
  #if ACT_MODE == ACT_LIF
        if (tid < P_DIM) {
            s_p[1][tid] = g_p_src[(size_t)b * (size_t)N_SRC + (size_t)tid];
        }
  #endif
        __syncwarp(0xFFFFFFFFu);
  #if ACT_MODE == ACT_LIF
        v5_compute_sensory_warp(
            tid, b, t_start, flags, shuf_B, shuf_t_base, shuf_T,
            shuf_intero_ext, s_pond, s_xraw, s_h[0], s_p[0], s_p[1]
        );
  #else
        v5_compute_sensory_warp(
            tid, b, t_start, flags, shuf_B, shuf_t_base, shuf_T,
            shuf_intero_ext, s_pond, s_xraw, s_h[0]
        );
  #endif
    }
#endif

#if !NO_ABL
    int wp_init = (B_pond == B) ? b : (b % B_pond);
    bool zero_h_start = (t_start == 0)
                     && ((flags & ABL_ZERO_H_FOG) != 0)
                     && ((flags & ABL_NO_FOG) == 0)
                     && ((__ldg(&g_phi_fog[wp_init]) % 120) == 80);
#endif
#if REG_MODE >= 1
    if (tid < N_TIS) {
        int j = tid;
        float hv = g_h[b * N_TIS + j];
  #if ACT_MODE == ACT_LIF
        float pv = g_p_src[(size_t)b * (size_t)N_SRC + (size_t)(P_DIM + j)];
  #endif
  #if !NO_ABL
        bool les_j = (j < N_MID) && (g_lesion != nullptr) && (__ldg(&g_lesion[b * N_MID + j]) != 0u);
        if (les_j || (zero_h_start && (j < N_MID || j >= N_MID + A_PORTS))) {
            hv = 0.0f;
    #if ACT_MODE == ACT_LIF
            pv = 0.0f;
    #endif
        }
  #endif
        s_h[0][P_DIM + j] = hv;
  #if ACT_MODE == ACT_LIF
        s_p[0][P_DIM + j] = pv;
  #endif
    }
#else
    for (int j = tid; j < N_TIS; j += BLOCK_THREADS) {
        float hv = g_h[b * N_TIS + j];
  #if ACT_MODE == ACT_LIF
        float pv = g_p_src[(size_t)b * (size_t)N_SRC + (size_t)(P_DIM + j)];
  #endif
  #if !NO_ABL
        bool les_j = (j < N_MID) && (g_lesion != nullptr) && (__ldg(&g_lesion[b * N_MID + j]) != 0u);
        if (les_j || (zero_h_start && (j < N_MID || j >= N_MID + A_PORTS))) {
            hv = 0.0f;
    #if ACT_MODE == ACT_LIF
            pv = 0.0f;
    #endif
        }
  #endif
        s_h[0][P_DIM + j] = hv;
  #if ACT_MODE == ACT_LIF
        s_p[0][P_DIM + j] = pv;
  #endif
    }
#endif
    __syncthreads();

    int buf = 0;
    const float4* n_dyn4_f4 = reinterpret_cast<const float4*>(n_dyn4);
    const float4* n_film4_f4 = reinterpret_cast<const float4*>(n_film4);
    const float4* pi_nuc4_f4 = reinterpret_cast<const float4*>(pi_nuc4);

#if REG_MODE >= 1
    // 2-barrier warp-specialized pipeline:
    //   Warps [0 .. POND_TID/32 - 1]: neural tissue nodes ONLY.
    //   Last warp [POND_TID .. BLOCK_THREADS - 1]: PondWorld Stage 1 & Stage 2 ONLY.
    if (tid < POND_TID) {
        bool active = (tid < N_TIS);
        int bj = b * N_TIS + tid;
        float u_reg = active ? g_u[bj] : 0.0f;
        float decay_u_j = 1.0f;
        float s_W_j = 1.0f;
        // node_flags: bit 0 = node_type (0=Exc, 1=Inhib), bit 1 = is_lesioned
        unsigned int node_flags = 0u;
        if (active) {
            float4 d4 = __ldg(&n_dyn4_f4[bj]);
            decay_u_j = 1.0f - d4.x;
            s_W_j = d4.y;
  #if PLASTIC
            if ((__ldg(&g_node_type[bj]) & 1) != 0) node_flags |= 1u;
  #endif
  #if !NO_ABL
            bool les_t = (tid < N_MID) && (g_lesion != nullptr) && (__ldg(&g_lesion[b * N_MID + tid]) != 0u);
            if (les_t) {
                node_flags |= 2u;
                u_reg = 0.0f;
            } else if (zero_h_start && (tid < N_MID || tid >= N_MID + A_PORTS)) {
                u_reg = 0.0f;
            }
  #endif
        }

        float w[K_IN];
  #if PLASTIC
        float e[K_IN];
  #endif
  #if REG_MODE == 1
        unsigned int pk6[K_IN / 2];
    #if REWIRE_MODE
        unsigned int occ_mask = 0u;
    #endif
  #else
    #if REWIRE_MODE
        unsigned int occ_mask = 0u;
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
                unsigned int pk0 = (unsigned int)__ldg(&nb_pk[base_e + 2 * p]);
                unsigned int pk1 = (unsigned int)__ldg(&nb_pk[base_e + 2 * p + 1]);
                unsigned int s0 = pk0 & 0x3FFu;
                unsigned int c0 = (pk0 >> 12) & 0x1Fu;
                unsigned int k0 = (pk0 >> 18) & 0x1u;
                unsigned int s1 = pk1 & 0x3FFu;
                unsigned int c1 = (pk1 >> 12) & 0x1Fu;
                unsigned int k1 = (pk1 >> 18) & 0x1u;
    #if REWIRE_MODE
                occ_mask |= (1u << c0) | (1u << c1);
    #endif
                pk6[p] = (s0 | (c0 << 10) | (k0 << 15)) | ((s1 | (c1 << 10) | (k1 << 15)) << 16);
            }
  #else
    #if REWIRE_MODE
            int b_tbase_init = b * K_IN * N_TIS + tid;
            #pragma unroll
            for (int r = 0; r < K_IN; ++r) {
                unsigned int pk = (unsigned int)__ldg(&nb_pk_t[b_tbase_init + r * N_TIS]);
                occ_mask |= (1u << ((pk >> 12) & 0x1Fu));
            }
    #endif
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

        #pragma unroll 1
        for (int t = t_start; t < t_end; ++t) {
            int nxt = buf ^ 1;
            const float* s_h_cur = s_h[buf];
  #if ACT_MODE == ACT_LIF
            const float* s_p_cur = s_p[buf];
  #endif
  #if !NO_ABL
            float rho_reg = 0.0f;
  #endif
  #if PLASTIC
            float semi0 = 0.0f, semi1 = 0.0f, semi2 = 0.0f, semi3 = 0.0f;
  #endif

            // Phase A: Forward RC + activation + semi-local warp reduction
            if (active) {
  #if !NO_ABL
                if ((node_flags & 2u) != 0u) {
                    u_reg = 0.0f;
                    s_h[nxt][P_DIM + tid] = 0.0f;
    #if ACT_MODE == ACT_LIF
                    s_p[nxt][P_DIM + tid] = 0.0f;
    #endif
    #if PLASTIC
                    #pragma unroll
                    for (int r = 0; r < K_IN; ++r) e[r] = 0.0f;
                    if (tid >= N_MID + A_PORTS) {
                        s_glob_p[tid - (N_MID + A_PORTS)] = 0.0f;
                    }
    #endif
                } else
  #endif
                {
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
                        unsigned int h16 = (r & 1) ? (pk6[r >> 1] >> 16) : (pk6[r >> 1] & 0xFFFFu);
                        int src = (int)(h16 & 0x3FFu);
                        float m_wh = w[r] * s_h_cur[src];
                        if ((h16 & 0x8000u) != 0u) {
                            z_inh += m_wh;
                        } else {
                            z_pos += m_wh;
                        }
  #else
                        unsigned int pk = (unsigned int)__ldg(&nb_pk_t[b_tbase + r * N_TIS]);
                        int src = (int)(pk & 0xFFFu);
                        float m_wh = w[r] * s_h_cur[src];
                        if ((pk & (1u << 18)) != 0u) {
                            z_inh += m_wh;
                        } else {
                            z_pos += m_wh;
                        }
  #endif
                    }
  #if NO_ABL
                    float z_drv = s_W_j * (z_pos - z_inh);
  #else
                    float z_drv = s_W_j * (((flags & ABL_INHIB) == 0) ? (z_pos - z_inh) : z_pos);
  #endif

                    float u_pre = decay_u_j * u_reg + z_drv;
                    float u_next;
                    float h_next;
                    float p_next;
  #if ACT_MODE == ACT_BITANH
                    u_next = u_pre;
                    h_next = tanhf(u_next);
                    p_next = h_next;
  #elif ACT_MODE == ACT_POSTANH
                    u_next = u_pre;
                    h_next = (u_next > 0.0f) ? tanhf(u_next) : 0.0f;
                    p_next = h_next;
  #else
                    h_next = (u_pre > 1.0f) ? 1.0f : 0.0f;
                    u_next = (h_next > 0.5f) ? 0.0f : u_pre;
                    p_next = s_pond.om_lam_pre * p_prev_j + s_pond.lam_pre * h_next;
                    s_p[nxt][P_DIM + tid] = p_next;
  #endif
                    u_reg = u_next;
                    s_h[nxt][P_DIM + tid] = h_next;
  #if !NO_ABL
                    rho_reg = h_next;
  #endif
  #if PLASTIC
                    if (tid < N_MID) {
                        float4 pi4 = __ldg(&pi_nuc4_f4[bj]);
                        semi0 = pi4.x * p_next;
                        semi1 = pi4.y * p_next;
                        semi2 = pi4.z * p_next;
                        semi3 = pi4.w * p_next;
                    } else if (tid >= N_MID + A_PORTS) {
                        s_glob_p[tid - (N_MID + A_PORTS)] = p_next;
                    }
  #endif
                }
            }

  #if PLASTIC
            if (warp_id < NUM_MID_WARPS) {
                semi0 += __shfl_down_sync(0xFFFFFFFFu, semi0, 16);
                semi1 += __shfl_down_sync(0xFFFFFFFFu, semi1, 16);
                semi2 += __shfl_down_sync(0xFFFFFFFFu, semi2, 16);
                semi3 += __shfl_down_sync(0xFFFFFFFFu, semi3, 16);
                semi0 += __shfl_down_sync(0xFFFFFFFFu, semi0, 8);
                semi1 += __shfl_down_sync(0xFFFFFFFFu, semi1, 8);
                semi2 += __shfl_down_sync(0xFFFFFFFFu, semi2, 8);
                semi3 += __shfl_down_sync(0xFFFFFFFFu, semi3, 8);
                semi0 += __shfl_down_sync(0xFFFFFFFFu, semi0, 4);
                semi1 += __shfl_down_sync(0xFFFFFFFFu, semi1, 4);
                semi2 += __shfl_down_sync(0xFFFFFFFFu, semi2, 4);
                semi3 += __shfl_down_sync(0xFFFFFFFFu, semi3, 4);
                semi0 += __shfl_down_sync(0xFFFFFFFFu, semi0, 2);
                semi1 += __shfl_down_sync(0xFFFFFFFFu, semi1, 2);
                semi2 += __shfl_down_sync(0xFFFFFFFFu, semi2, 2);
                semi3 += __shfl_down_sync(0xFFFFFFFFu, semi3, 2);
                semi0 += __shfl_down_sync(0xFFFFFFFFu, semi0, 1);
                semi1 += __shfl_down_sync(0xFFFFFFFFu, semi1, 1);
                semi2 += __shfl_down_sync(0xFFFFFFFFu, semi2, 1);
                semi3 += __shfl_down_sync(0xFFFFFFFFu, semi3, 1);
                if (lane == 0) {
                    s_warp_semi[warp_id][0] = semi0;
                    s_warp_semi[warp_id][1] = semi1;
                    s_warp_semi[warp_id][2] = semi2;
                    s_warp_semi[warp_id][3] = semi3;
                }
            }
  #endif

  #if !NO_ABL
            if (g_live_acc != nullptr) {
                bool is_mid_live = (tid < N_MID);
                float hm = is_mid_live ? rho_reg : 0.0f;
                float hma = fabsf(hm);
                if (is_mid_live) {
                    if (hma > 1e-4f) g_live_ever[b * N_MID + tid] = 1u;
                    if ((live_a1_use_t0 || t >= 1) && (hm > 0.99f)) {
                        g_live_a1_cnt[b * N_MID + tid] += 1;
                    }
                }
                unsigned int fm = __ballot_sync(0xFFFFFFFFu, is_mid_live && (hma > 1e-3f));
                unsigned int sm = __ballot_sync(0xFFFFFFFFu, is_mid_live && (hma > 0.95f));
                int nn_l = 0;
                int ap_l = 0;
                if (is_mid_live && (hma > 1e-3f)) {
                    bool post_neg = (hm < -1e-3f);
    #if REG_MODE == 2
                    int b_tbase_l = b * K_IN * N_TIS + tid;
    #endif
                    #pragma unroll
                    for (int r = 0; r < K_IN; ++r) {
    #if REG_MODE == 1
                        int src = (r & 1) ? (int)((pk6[r >> 1] >> 16) & 0x3FFu) : (int)(pk6[r >> 1] & 0x3FFu);
    #else
                        unsigned int pk = (unsigned int)__ldg(&nb_pk_t[b_tbase_l + r * N_TIS]);
                        int src = (int)(pk & 0xFFFu);
    #endif
                        float h_pre = s_h_cur[src];
                        if (fabsf(h_pre) > 1e-3f) {
                            ++ap_l;
                            if (post_neg && (h_pre < -1e-3f)) ++nn_l;
                        }
                    }
                }
                nn_l += __shfl_xor_sync(0xFFFFFFFFu, nn_l, 16);
                nn_l += __shfl_xor_sync(0xFFFFFFFFu, nn_l, 8);
                nn_l += __shfl_xor_sync(0xFFFFFFFFu, nn_l, 4);
                nn_l += __shfl_xor_sync(0xFFFFFFFFu, nn_l, 2);
                nn_l += __shfl_xor_sync(0xFFFFFFFFu, nn_l, 1);
                ap_l += __shfl_xor_sync(0xFFFFFFFFu, ap_l, 16);
                ap_l += __shfl_xor_sync(0xFFFFFFFFu, ap_l, 8);
                ap_l += __shfl_xor_sync(0xFFFFFFFFu, ap_l, 4);
                ap_l += __shfl_xor_sync(0xFFFFFFFFu, ap_l, 2);
                ap_l += __shfl_xor_sync(0xFFFFFFFFu, ap_l, 1);
                if (lane == 0) {
                    atomicAdd(&s_live_acc[0], (unsigned int)__popc(fm));
                    atomicAdd(&s_live_acc[1], (unsigned int)__popc(sm));
                    atomicAdd(&s_live_acc[2], (unsigned int)nn_l);
                    atomicAdd(&s_live_acc[3], (unsigned int)ap_l);
                }
            }
  #endif

            // Sync #1: Commit s_h[nxt], s_p[nxt], s_warp_semi, s_glob_p
            __syncthreads();

            // Phase C (concurrent with PondWorld Stage 1 & Stage 2 in Warp 25)
  #if PLASTIC
            float pn0, pn1, pn2, pn3;
            v5_reduce_pnuc_warp(lane, s_warp_semi, s_inv_pi_sum, pn0, pn1, pn2, pn3);
            float g0 = 0.5f * (s_glob_p[0] + s_glob_p[1]);
            float g1 = 0.5f * (s_glob_p[2] + s_glob_p[3]);
    #if !NO_ABL
            if ((flags & ABL_ZERO_SEMI) != 0) {
                pn0 = 0.0f; pn1 = 0.0f; pn2 = 0.0f; pn3 = 0.0f;
            }
            if ((flags & ABL_ZERO_GLOB) != 0) {
                g0 = 0.0f; g1 = 0.0f;
            }
            if (tid == 0) {
                if (rec_g0 != nullptr) rec_g0[(size_t)b * (size_t)rec_T + (size_t)(t - t_rec_base)] = g0;
                if (rec_g1 != nullptr) rec_g1[(size_t)b * (size_t)rec_T + (size_t)(t - t_rec_base)] = g1;
                if (rec_pnuc != nullptr) {
                    size_t po = ((size_t)b * (size_t)rec_T + (size_t)(t - t_rec_base)) * 4u;
                    rec_pnuc[po + 0u] = pn0;
                    rec_pnuc[po + 1u] = pn1;
                    rec_pnuc[po + 2u] = pn2;
                    rec_pnuc[po + 3u] = pn3;
                }
            }
    #endif
            if (active) {
    #if NO_ABL
                bool do_upd = true;
    #else
                bool do_upd = ((node_flags & 2u) == 0u)
                           && (((tid >= N_MID) && (tid < N_MID + A_PORTS)) || ((flags & ABL_FREEZE_MID_PLAST) == 0));
    #endif
                if (do_upd) {
                    float h_t_val = s_h[nxt][P_DIM + tid];
                    float dh_val = h_t_val - s_h_cur[P_DIM + tid];
                    float4 d4_p = __ldg(&n_dyn4_f4[bj]);
                    float b_fe_j = d4_p.z;
                    float b_fW_j = d4_p.w;
                    float4 pi4 = __ldg(&pi_nuc4_f4[bj]);
                    float m_semi = (pi4.x * pn0 + pi4.y * pn1) + (pi4.z * pn2 + pi4.w * pn3);
                    float4 beta4 = __ldg(&n_film4_f4[bj]);
                    const float* s_pl = s_plast[node_flags & 1u];
                    float pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3;
                    v5_compute_pre_inv(h_t_val, dh_val, m_semi, g0, g1, beta4, s_pl, pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3);

    #if REG_MODE == 2
                    int b_tbase = b * K_IN * N_TIS + tid;
    #endif
                    #pragma unroll
                    for (int r = 0; r < K_IN; ++r) {
    #if REG_MODE == 1
                        unsigned int h16 = (r & 1) ? (pk6[r >> 1] >> 16) : (pk6[r >> 1] & 0xFFFFu);
                        int src = (int)(h16 & 0x3FFu);
                        bool is_inh = (h16 & 0x8000u) != 0u;
    #else
                        unsigned int pk = (unsigned int)__ldg(&nb_pk_t[b_tbase + r * N_TIS]);
                        int src = (int)(pk & 0xFFFu);
                        bool is_inh = (pk & (1u << 18)) != 0u;
    #endif
    #if ACT_MODE == ACT_LIF
                        float pi_raw = s_p_cur[src];
    #else
                        float pi_raw = s_h_cur[src];
    #endif
                        float v0 = is_inh ? -pi_raw : pi_raw;
                        float f0, f1, i0, i1, s0, s1;
    #if REWIRE_MODE
                        float u_rew = 0.0f;
                        v5_eval_4glu_edge(
                            v0, e[r], w[r], b_fe_j, b_fW_j, pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3, s_pl,
                            f0, f1, i0, i1, s0, s1, u_rew
                        );
                        if (u_rew > 0.0f) {
      #if REG_MODE == 1
                            unsigned int c_old = (h16 >> 10) & 0x1Fu;
      #else
                            unsigned int c_old = (pk >> 12) & 0x1Fu;
      #endif
                            unsigned int rot = (c_old + 1u) & 31u;
                            unsigned int unocc = ~occ_mask;
                            unsigned int rotated = (rot == 0u) ? unocc : ((unocc >> rot) | (unocc << (32u - rot)));
                            int off = __ffs((int)rotated) - 1;
                            unsigned int c_new = (rot + (unsigned int)off) & 31u;
                            occ_mask = (occ_mask & ~(1u << c_old)) | (1u << c_new);
                            unsigned int cpk = (unsigned int)__ldg(&cand32_pk[(size_t)bj * 32u + (size_t)c_new]);
      #if REG_MODE == 1
                            unsigned int new_h16 = (cpk & 0x3FFu) | (c_new << 10) | (((cpk >> 12) & 0x1u) << 15);
                            if (r & 1) {
                                pk6[r >> 1] = (pk6[r >> 1] & 0x0000FFFFu) | (new_h16 << 16);
                            } else {
                                pk6[r >> 1] = (pk6[r >> 1] & 0xFFFF0000u) | new_h16;
                            }
      #else
                            nb_pk_t[b_tbase + r * N_TIS] = (int)((cpk & 0xFFFu) | (c_new << 12) | (((cpk >> 12) & 0x1u) << 18));
      #endif
                            e[r] = 0.0f;
                            w[r] = 0.0f;
      #if !NO_ABL
                            if (g_rew_tick != nullptr) {
                                g_rew_tick[bj * K_IN + r] = t;
                            }
      #endif
                        } else {
                            float e_new = fminf(1.0f, fmaxf(-1.0f, f0 * e[r] + i0 * s0));
                            float w_new = fminf(1.0f, fmaxf(0.0f, f1 * w[r] + i1 * s1));
                            e[r] = e_new;
                            w[r] = w_new;
                        }
    #else
                        v5_eval_4glu_edge(
                            v0, e[r], w[r], b_fe_j, b_fW_j, pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3, s_pl,
                            f0, f1, i0, i1, s0, s1
                        );
                        e[r] = fminf(1.0f, fmaxf(-1.0f, f0 * e[r] + i0 * s0));
                        w[r] = fminf(1.0f, fmaxf(0.0f, f1 * w[r] + i1 * s1));
    #endif
                        asm volatile("");
                    }
                }
            }
  #endif

  #if !NO_ABL
            if (g_live_acc != nullptr) {
                int rew_c_l = 0;
                int rew_a_l = 0;
                int pos_l = 0;
                int sil_l = 0;
                if (active) {
                    #pragma unroll
                    for (int r = 0; r < K_IN; ++r) {
                        float wr = w[r];
                        if (wr > 0.0f) {
                            ++pos_l;
                        } else {
                            ++sil_l;
                        }
    #if PLASTIC && REWIRE_MODE
                        if (g_rew_tick != nullptr) {
                            int rtk = g_rew_tick[bj * K_IN + r];
                            if (rtk == t) {
                                ++rew_c_l;
                            } else if (rtk >= 0) {
                                if ((t - rtk) <= 200) {
                                    if (wr > 0.0f) {
                                        ++rew_a_l;
                                        g_rew_tick[bj * K_IN + r] = -1;
                                    }
                                } else {
                                    g_rew_tick[bj * K_IN + r] = -1;
                                }
                            }
                        }
    #endif
                    }
                }
                rew_c_l += __shfl_xor_sync(0xFFFFFFFFu, rew_c_l, 16);
                rew_c_l += __shfl_xor_sync(0xFFFFFFFFu, rew_c_l, 8);
                rew_c_l += __shfl_xor_sync(0xFFFFFFFFu, rew_c_l, 4);
                rew_c_l += __shfl_xor_sync(0xFFFFFFFFu, rew_c_l, 2);
                rew_c_l += __shfl_xor_sync(0xFFFFFFFFu, rew_c_l, 1);
                rew_a_l += __shfl_xor_sync(0xFFFFFFFFu, rew_a_l, 16);
                rew_a_l += __shfl_xor_sync(0xFFFFFFFFu, rew_a_l, 8);
                rew_a_l += __shfl_xor_sync(0xFFFFFFFFu, rew_a_l, 4);
                rew_a_l += __shfl_xor_sync(0xFFFFFFFFu, rew_a_l, 2);
                rew_a_l += __shfl_xor_sync(0xFFFFFFFFu, rew_a_l, 1);
                pos_l += __shfl_xor_sync(0xFFFFFFFFu, pos_l, 16);
                pos_l += __shfl_xor_sync(0xFFFFFFFFu, pos_l, 8);
                pos_l += __shfl_xor_sync(0xFFFFFFFFu, pos_l, 4);
                pos_l += __shfl_xor_sync(0xFFFFFFFFu, pos_l, 2);
                pos_l += __shfl_xor_sync(0xFFFFFFFFu, pos_l, 1);
                sil_l += __shfl_xor_sync(0xFFFFFFFFu, sil_l, 16);
                sil_l += __shfl_xor_sync(0xFFFFFFFFu, sil_l, 8);
                sil_l += __shfl_xor_sync(0xFFFFFFFFu, sil_l, 4);
                sil_l += __shfl_xor_sync(0xFFFFFFFFu, sil_l, 2);
                sil_l += __shfl_xor_sync(0xFFFFFFFFu, sil_l, 1);
                if (lane == 0) {
                    atomicAdd(&s_live_acc[4], (unsigned int)rew_c_l);
                    atomicAdd(&s_live_acc[5], (unsigned int)rew_a_l);
                    atomicAdd(&s_live_acc[6], (unsigned int)pos_l);
                    atomicAdd(&s_live_acc[7], (unsigned int)sil_l);
                }
            }
            if (((flags & ABL_ZERO_H_FOG) != 0) && ((flags & ABL_NO_FOG) == 0)) {
                if (((t + 1 + s_pond.phi_fog) % 120) == 80) {
                    if (active && (tid < N_MID || tid >= N_MID + A_PORTS)) {
                        u_reg = 0.0f;
                        s_h[nxt][P_DIM + tid] = 0.0f;
    #if ACT_MODE == ACT_LIF
                        s_p[nxt][P_DIM + tid] = 0.0f;
    #endif
                    }
                }
            }
  #endif

            // Sync #2: Wait for PondWorld Stage 1 & 2 (sensory(t+1)) + Phase C + zero_h_fog
            __syncthreads();
            buf = nxt;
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
  #if REG_MODE == 1 && REWIRE_MODE
            #pragma unroll
            for (int p = 0; p < K_IN / 2; ++p) {
                unsigned int packed = pk6[p];
                unsigned int h0 = packed & 0xFFFFu;
                unsigned int h1 = packed >> 16;
                nb_pk[base_e + 2 * p]     = (int)((h0 & 0x3FFu) | (((h0 >> 10) & 0x1Fu) << 12) | (((h0 >> 15) & 0x1u) << 18));
                nb_pk[base_e + 2 * p + 1] = (int)((h1 & 0x3FFu) | (((h1 >> 10) & 0x1Fu) << 12) | (((h1 >> 15) & 0x1u) << 18));
            }
  #endif
  #if ACT_MODE == ACT_LIF
            g_p_src[(size_t)b * (size_t)N_SRC + (size_t)(P_DIM + tid)] = s_p[buf][P_DIM + tid];
  #else
            if (g_p_src != nullptr) {
                g_p_src[(size_t)b * (size_t)N_SRC + (size_t)(P_DIM + tid)] = s_h[buf][P_DIM + tid];
            }
  #endif
        }
    } else {
        // Dedicated 32-lane PondWorld-V5 warp (`tid >= POND_TID`)
        int pond_lane = tid - POND_TID;
        #pragma unroll 1
        for (int t = t_start; t < t_end; ++t) {
            int nxt = buf ^ 1;
            // Sync #1: Wait for neural Phase A
            __syncthreads();

            v5_step_pond_stage1_warp(
                pond_lane, b, t, t_rec_base, rec_T, flags,
                shuf_B, shuf_t_base, shuf_T, shuf_intero_ext, rec_intero,
                s_pond, s_xraw, s_h[nxt]
            );
            v5_step_pond_stage2_warp(
                pond_lane, b, t, t_end, t_rec_base, rec_T, t_traj_first, traj_stride, traj_S,
                flags, shuf_B, shuf_t_base, shuf_T, shuf_intero_ext,
                rec_rew, traj_buf, s_pond, s_xraw, s_h[nxt]
  #if ACT_MODE == ACT_LIF
                , s_p[nxt], s_p[buf]
  #endif
            );

            // Sync #2: Commit sensory(t+1) alongside neural Phase C
            __syncthreads();
            buf = nxt;
        }

        if (pond_lane == 0) {
  #if ACT_MODE == ACT_LIF
            #pragma unroll
            for (int s = 0; s < P_DIM; ++s) {
                g_p_src[(size_t)b * (size_t)N_SRC + (size_t)s] = s_p[buf][s];
            }
  #else
            if (g_p_src != nullptr) {
                int last_sens_buf = buf ^ 1;
                #pragma unroll
                for (int s = 0; s < P_DIM; ++s) {
                    g_p_src[(size_t)b * (size_t)N_SRC + (size_t)s] = s_h[last_sens_buf][s];
                }
            }
  #endif
        }
    }

#else
    // REG_MODE == 0: Large-brain stride path (`N_TIS > 992`, e.g. n_mid=1152),
    // 3 barriers (Phase A -> Sync #1 -> Warp-0 PondWorld -> Sync #2 -> Phase C + zero_h_fog -> Sync #3).
    int b_edge_base = b * K_IN * N_TIS;

  #if !NO_ABL
    #pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
        int j = tid + it * BLOCK_THREADS;
        if (j < N_TIS) {
            bool les_j = (j < N_MID) && (g_lesion != nullptr) && (__ldg(&g_lesion[b * N_MID + j]) != 0u);
            if (les_j || (zero_h_start && (j < N_MID || j >= N_MID + A_PORTS))) {
                g_u[b * N_TIS + j] = 0.0f;
            }
        }
    }
  #endif

    #pragma unroll 1
    for (int t = t_start; t < t_end; ++t) {
        int nxt = buf ^ 1;
        const float* s_h_cur = s_h[buf];
  #if ACT_MODE == ACT_LIF
        const float* s_p_cur = s_p[buf];
  #endif

        // Phase A
        #pragma unroll
        for (int it = 0; it < MAX_ITERS; ++it) {
            int j = tid + it * BLOCK_THREADS;
  #if PLASTIC
            float semi0 = 0.0f, semi1 = 0.0f, semi2 = 0.0f, semi3 = 0.0f;
  #endif
            if (j < N_TIS) {
                int bj = b * N_TIS + j;
  #if !NO_ABL
                bool is_les = (j < N_MID) && (g_lesion != nullptr) && (__ldg(&g_lesion[b * N_MID + j]) != 0u);
                if (is_les) {
                    g_u[bj] = 0.0f;
                    s_h[nxt][P_DIM + j] = 0.0f;
    #if ACT_MODE == ACT_LIF
                    s_p[nxt][P_DIM + j] = 0.0f;
    #endif
    #if PLASTIC
                    #pragma unroll
                    for (int r = 0; r < K_IN; ++r) {
                        g_e_t[b_edge_base + r * N_TIS + j] = 0.0f;
                    }
                    if (j >= N_MID + A_PORTS) {
                        s_glob_p[j - (N_MID + A_PORTS)] = 0.0f;
                    }
    #endif
                } else
  #endif
                {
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
                        if ((pk & (1u << 18)) != 0u) {
                            z_inh += m_wh;
                        } else {
                            z_pos += m_wh;
                        }
                    }
                    float4 d4 = __ldg(&n_dyn4_f4[bj]);
  #if NO_ABL
                    float z_drv = d4.y * (z_pos - z_inh);
  #else
                    float z_drv = d4.y * (((flags & ABL_INHIB) == 0) ? (z_pos - z_inh) : z_pos);
  #endif
                    float u_pre = (1.0f - d4.x) * g_u[bj] + z_drv;
                    float u_next;
                    float h_next;
                    float p_next;
  #if ACT_MODE == ACT_BITANH
                    u_next = u_pre;
                    h_next = tanhf(u_next);
                    p_next = h_next;
  #elif ACT_MODE == ACT_POSTANH
                    u_next = u_pre;
                    h_next = (u_next > 0.0f) ? tanhf(u_next) : 0.0f;
                    p_next = h_next;
  #else
                    h_next = (u_pre > 1.0f) ? 1.0f : 0.0f;
                    u_next = (h_next > 0.5f) ? 0.0f : u_pre;
                    p_next = s_pond.om_lam_pre * p_prev_j + s_pond.lam_pre * h_next;
                    s_p[nxt][P_DIM + j] = p_next;
  #endif
                    g_u[bj] = u_next;
                    s_h[nxt][P_DIM + j] = h_next;
  #if PLASTIC
                    if (j < N_MID) {
                        float4 pi4 = __ldg(&pi_nuc4_f4[bj]);
                        semi0 = pi4.x * p_next;
                        semi1 = pi4.y * p_next;
                        semi2 = pi4.z * p_next;
                        semi3 = pi4.w * p_next;
                    } else if (j >= N_MID + A_PORTS) {
                        s_glob_p[j - (N_MID + A_PORTS)] = p_next;
                    }
  #endif
                }
            }
  #if PLASTIC
            int chunk_idx = j >> 5;
            if ((j - lane) < N_MID && chunk_idx < NUM_MID_WARPS) {
                semi0 += __shfl_down_sync(0xFFFFFFFFu, semi0, 16);
                semi1 += __shfl_down_sync(0xFFFFFFFFu, semi1, 16);
                semi2 += __shfl_down_sync(0xFFFFFFFFu, semi2, 16);
                semi3 += __shfl_down_sync(0xFFFFFFFFu, semi3, 16);
                semi0 += __shfl_down_sync(0xFFFFFFFFu, semi0, 8);
                semi1 += __shfl_down_sync(0xFFFFFFFFu, semi1, 8);
                semi2 += __shfl_down_sync(0xFFFFFFFFu, semi2, 8);
                semi3 += __shfl_down_sync(0xFFFFFFFFu, semi3, 8);
                semi0 += __shfl_down_sync(0xFFFFFFFFu, semi0, 4);
                semi1 += __shfl_down_sync(0xFFFFFFFFu, semi1, 4);
                semi2 += __shfl_down_sync(0xFFFFFFFFu, semi2, 4);
                semi3 += __shfl_down_sync(0xFFFFFFFFu, semi3, 4);
                semi0 += __shfl_down_sync(0xFFFFFFFFu, semi0, 2);
                semi1 += __shfl_down_sync(0xFFFFFFFFu, semi1, 2);
                semi2 += __shfl_down_sync(0xFFFFFFFFu, semi2, 2);
                semi3 += __shfl_down_sync(0xFFFFFFFFu, semi3, 2);
                semi0 += __shfl_down_sync(0xFFFFFFFFu, semi0, 1);
                semi1 += __shfl_down_sync(0xFFFFFFFFu, semi1, 1);
                semi2 += __shfl_down_sync(0xFFFFFFFFu, semi2, 1);
                semi3 += __shfl_down_sync(0xFFFFFFFFu, semi3, 1);
                if (lane == 0) {
                    s_warp_semi[chunk_idx][0] = semi0;
                    s_warp_semi[chunk_idx][1] = semi1;
                    s_warp_semi[chunk_idx][2] = semi2;
                    s_warp_semi[chunk_idx][3] = semi3;
                }
            }
  #endif
        }

  #if !NO_ABL
        if (g_live_acc != nullptr) {
            #pragma unroll
            for (int it = 0; it < MAX_ITERS; ++it) {
                int j = tid + it * BLOCK_THREADS;
                bool is_mid_live = (j < N_MID);
                float hm = is_mid_live ? s_h[nxt][P_DIM + j] : 0.0f;
                float hma = fabsf(hm);
                if (is_mid_live) {
                    if (hma > 1e-4f) g_live_ever[b * N_MID + j] = 1u;
                    if ((live_a1_use_t0 || t >= 1) && (hm > 0.99f)) {
                        g_live_a1_cnt[b * N_MID + j] += 1;
                    }
                }
                unsigned int fm = __ballot_sync(0xFFFFFFFFu, is_mid_live && (hma > 1e-3f));
                unsigned int sm = __ballot_sync(0xFFFFFFFFu, is_mid_live && (hma > 0.95f));
                int nn_l = 0;
                int ap_l = 0;
                if (is_mid_live && (hma > 1e-3f)) {
                    bool post_neg = (hm < -1e-3f);
                    #pragma unroll
                    for (int r = 0; r < K_IN; ++r) {
                        int eo = b_edge_base + r * N_TIS + j;
                        unsigned int pk = (unsigned int)__ldg(&nb_pk_t[eo]);
                        int src = (int)(pk & 0xFFFu);
                        float h_pre = s_h_cur[src];
                        if (fabsf(h_pre) > 1e-3f) {
                            ++ap_l;
                            if (post_neg && (h_pre < -1e-3f)) ++nn_l;
                        }
                    }
                }
                nn_l += __shfl_xor_sync(0xFFFFFFFFu, nn_l, 16);
                nn_l += __shfl_xor_sync(0xFFFFFFFFu, nn_l, 8);
                nn_l += __shfl_xor_sync(0xFFFFFFFFu, nn_l, 4);
                nn_l += __shfl_xor_sync(0xFFFFFFFFu, nn_l, 2);
                nn_l += __shfl_xor_sync(0xFFFFFFFFu, nn_l, 1);
                ap_l += __shfl_xor_sync(0xFFFFFFFFu, ap_l, 16);
                ap_l += __shfl_xor_sync(0xFFFFFFFFu, ap_l, 8);
                ap_l += __shfl_xor_sync(0xFFFFFFFFu, ap_l, 4);
                ap_l += __shfl_xor_sync(0xFFFFFFFFu, ap_l, 2);
                ap_l += __shfl_xor_sync(0xFFFFFFFFu, ap_l, 1);
                if (lane == 0) {
                    atomicAdd(&s_live_acc[0], (unsigned int)__popc(fm));
                    atomicAdd(&s_live_acc[1], (unsigned int)__popc(sm));
                    atomicAdd(&s_live_acc[2], (unsigned int)nn_l);
                    atomicAdd(&s_live_acc[3], (unsigned int)ap_l);
                }
            }
        }
  #endif

        // Sync #1
        __syncthreads();

        // Phase B: Warp 0 runs PondWorld-V5 Stage 1 & Stage 2
        if (warp_id == 0) {
            v5_step_pond_stage1_warp(
                lane, b, t, t_rec_base, rec_T, flags,
                shuf_B, shuf_t_base, shuf_T, shuf_intero_ext, rec_intero,
                s_pond, s_xraw, s_h[nxt]
            );
            v5_step_pond_stage2_warp(
                lane, b, t, t_end, t_rec_base, rec_T, t_traj_first, traj_stride, traj_S,
                flags, shuf_B, shuf_t_base, shuf_T, shuf_intero_ext,
                rec_rew, traj_buf, s_pond, s_xraw, s_h[nxt]
  #if ACT_MODE == ACT_LIF
                , s_p[nxt], s_p[buf]
  #endif
            );
        }

        // Sync #2
        __syncthreads();

        // Phase C: All warps converged -> p_nuc + 4-GLU + rewire + zero_h_fog
  #if PLASTIC
        {
            float pn0, pn1, pn2, pn3;
            v5_reduce_pnuc_warp(lane, s_warp_semi, s_inv_pi_sum, pn0, pn1, pn2, pn3);
            float g0 = 0.5f * (s_glob_p[0] + s_glob_p[1]);
            float g1 = 0.5f * (s_glob_p[2] + s_glob_p[3]);
    #if !NO_ABL
            if ((flags & ABL_ZERO_SEMI) != 0) {
                pn0 = 0.0f; pn1 = 0.0f; pn2 = 0.0f; pn3 = 0.0f;
            }
            if ((flags & ABL_ZERO_GLOB) != 0) {
                g0 = 0.0f; g1 = 0.0f;
            }
            if (tid == 0) {
                if (rec_g0 != nullptr) rec_g0[(size_t)b * (size_t)rec_T + (size_t)(t - t_rec_base)] = g0;
                if (rec_g1 != nullptr) rec_g1[(size_t)b * (size_t)rec_T + (size_t)(t - t_rec_base)] = g1;
                if (rec_pnuc != nullptr) {
                    size_t po = ((size_t)b * (size_t)rec_T + (size_t)(t - t_rec_base)) * 4u;
                    rec_pnuc[po + 0u] = pn0;
                    rec_pnuc[po + 1u] = pn1;
                    rec_pnuc[po + 2u] = pn2;
                    rec_pnuc[po + 3u] = pn3;
                }
            }
    #endif
            #pragma unroll
            for (int it = 0; it < MAX_ITERS; ++it) {
                int j = tid + it * BLOCK_THREADS;
                if (j < N_TIS) {
    #if NO_ABL
                    bool do_upd = true;
    #else
                    bool is_les = (j < N_MID) && (g_lesion != nullptr) && (__ldg(&g_lesion[b * N_MID + j]) != 0u);
                    bool do_upd = (!is_les) && (((j >= N_MID) && (j < N_MID + A_PORTS)) || ((flags & ABL_FREEZE_MID_PLAST) == 0));
    #endif
                    if (do_upd) {
                        int bj = b * N_TIS + j;
                        float h_t_val = s_h[nxt][P_DIM + j];
                        float dh_val = h_t_val - s_h_cur[P_DIM + j];
                        float4 d4 = __ldg(&n_dyn4_f4[bj]);
                        float b_fe_j = d4.z;
                        float b_fW_j = d4.w;
                        float4 pi4 = __ldg(&pi_nuc4_f4[bj]);
                        float m_semi = (pi4.x * pn0 + pi4.y * pn1) + (pi4.z * pn2 + pi4.w * pn3);
                        float4 beta4 = __ldg(&n_film4_f4[bj]);
                        int nt_j = __ldg(&g_node_type[bj]) & 1;
                        const float* s_pl = s_plast[nt_j];
                        float pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3;
                        v5_compute_pre_inv(h_t_val, dh_val, m_semi, g0, g1, beta4, s_pl, pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3);

    #if REWIRE_MODE
                        unsigned int occ_mask = 0u;
                        #pragma unroll
                        for (int rr = 0; rr < K_IN; ++rr) {
                            unsigned int pk_o = (unsigned int)nb_pk_t[b_edge_base + rr * N_TIS + j];
                            occ_mask |= (1u << ((pk_o >> 12) & 0x1Fu));
                        }
    #endif
                        #pragma unroll
                        for (int r = 0; r < K_IN; ++r) {
                            int eo = b_edge_base + r * N_TIS + j;
                            unsigned int pk = (unsigned int)nb_pk_t[eo];
                            int src = (int)(pk & 0xFFFu);
                            bool is_inh = (pk & (1u << 18)) != 0u;
    #if ACT_MODE == ACT_LIF
                            float pi_raw = s_p_cur[src];
    #else
                            float pi_raw = s_h_cur[src];
    #endif
                            float v0 = is_inh ? -pi_raw : pi_raw;
                            float er = g_e_t[eo];
                            float wr = g_W_t[eo];
                            float f0, f1, i0, i1, s0, s1;
    #if REWIRE_MODE
                            float u_rew = 0.0f;
                            v5_eval_4glu_edge(
                                v0, er, wr, b_fe_j, b_fW_j, pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3, s_pl,
                                f0, f1, i0, i1, s0, s1, u_rew
                            );
                            if (u_rew > 0.0f) {
                                unsigned int c_old = (pk >> 12) & 0x1Fu;
                                unsigned int rot = (c_old + 1u) & 31u;
                                unsigned int unocc = ~occ_mask;
                                unsigned int rotated = (rot == 0u) ? unocc : ((unocc >> rot) | (unocc << (32u - rot)));
                                int off = __ffs((int)rotated) - 1;
                                unsigned int c_new = (rot + (unsigned int)off) & 31u;
                                occ_mask = (occ_mask & ~(1u << c_old)) | (1u << c_new);
                                unsigned int cpk = (unsigned int)__ldg(&cand32_pk[(size_t)bj * 32u + (size_t)c_new]);
                                nb_pk_t[eo] = (int)((cpk & 0xFFFu) | (c_new << 12) | (((cpk >> 12) & 0x1u) << 18));
                                g_e_t[eo] = 0.0f;
                                g_W_t[eo] = 0.0f;
      #if !NO_ABL
                                if (g_rew_tick != nullptr) {
                                    g_rew_tick[bj * K_IN + r] = t;
                                }
      #endif
                            } else {
                                g_e_t[eo] = fminf(1.0f, fmaxf(-1.0f, f0 * er + i0 * s0));
                                g_W_t[eo] = fminf(1.0f, fmaxf(0.0f, f1 * wr + i1 * s1));
                            }
    #else
                            v5_eval_4glu_edge(
                                v0, er, wr, b_fe_j, b_fW_j, pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3, s_pl,
                                f0, f1, i0, i1, s0, s1
                            );
                            g_e_t[eo] = fminf(1.0f, fmaxf(-1.0f, f0 * er + i0 * s0));
                            g_W_t[eo] = fminf(1.0f, fmaxf(0.0f, f1 * wr + i1 * s1));
    #endif
                            asm volatile("");
                        }
                    }
                }
            }
        }
  #endif

  #if !NO_ABL
        if (g_live_acc != nullptr) {
            #pragma unroll
            for (int it = 0; it < MAX_ITERS; ++it) {
                int j = tid + it * BLOCK_THREADS;
                int rew_c_l = 0;
                int rew_a_l = 0;
                int pos_l = 0;
                int sil_l = 0;
                if (j < N_TIS) {
                    int bj = b * N_TIS + j;
                    #pragma unroll 1
                    for (int r = 0; r < K_IN; ++r) {
                        int eo = b_edge_base + r * N_TIS + j;
                        float wr = g_W_t[eo];
                        if (wr > 0.0f) {
                            ++pos_l;
                        } else {
                            ++sil_l;
                        }
    #if PLASTIC && REWIRE_MODE
                        if (g_rew_tick != nullptr) {
                            int rtk = g_rew_tick[bj * K_IN + r];
                            if (rtk == t) {
                                ++rew_c_l;
                            } else if (rtk >= 0) {
                                if ((t - rtk) <= 200) {
                                    if (wr > 0.0f) {
                                        ++rew_a_l;
                                        g_rew_tick[bj * K_IN + r] = -1;
                                    }
                                } else {
                                    g_rew_tick[bj * K_IN + r] = -1;
                                }
                            }
                        }
    #endif
                    }
                }
                rew_c_l += __shfl_xor_sync(0xFFFFFFFFu, rew_c_l, 16);
                rew_c_l += __shfl_xor_sync(0xFFFFFFFFu, rew_c_l, 8);
                rew_c_l += __shfl_xor_sync(0xFFFFFFFFu, rew_c_l, 4);
                rew_c_l += __shfl_xor_sync(0xFFFFFFFFu, rew_c_l, 2);
                rew_c_l += __shfl_xor_sync(0xFFFFFFFFu, rew_c_l, 1);
                rew_a_l += __shfl_xor_sync(0xFFFFFFFFu, rew_a_l, 16);
                rew_a_l += __shfl_xor_sync(0xFFFFFFFFu, rew_a_l, 8);
                rew_a_l += __shfl_xor_sync(0xFFFFFFFFu, rew_a_l, 4);
                rew_a_l += __shfl_xor_sync(0xFFFFFFFFu, rew_a_l, 2);
                rew_a_l += __shfl_xor_sync(0xFFFFFFFFu, rew_a_l, 1);
                pos_l += __shfl_xor_sync(0xFFFFFFFFu, pos_l, 16);
                pos_l += __shfl_xor_sync(0xFFFFFFFFu, pos_l, 8);
                pos_l += __shfl_xor_sync(0xFFFFFFFFu, pos_l, 4);
                pos_l += __shfl_xor_sync(0xFFFFFFFFu, pos_l, 2);
                pos_l += __shfl_xor_sync(0xFFFFFFFFu, pos_l, 1);
                sil_l += __shfl_xor_sync(0xFFFFFFFFu, sil_l, 16);
                sil_l += __shfl_xor_sync(0xFFFFFFFFu, sil_l, 8);
                sil_l += __shfl_xor_sync(0xFFFFFFFFu, sil_l, 4);
                sil_l += __shfl_xor_sync(0xFFFFFFFFu, sil_l, 2);
                sil_l += __shfl_xor_sync(0xFFFFFFFFu, sil_l, 1);
                if (lane == 0) {
                    atomicAdd(&s_live_acc[4], (unsigned int)rew_c_l);
                    atomicAdd(&s_live_acc[5], (unsigned int)rew_a_l);
                    atomicAdd(&s_live_acc[6], (unsigned int)pos_l);
                    atomicAdd(&s_live_acc[7], (unsigned int)sil_l);
                }
            }
        }
        if (((flags & ABL_ZERO_H_FOG) != 0) && ((flags & ABL_NO_FOG) == 0)) {
            if (((t + 1 + s_pond.phi_fog) % 120) == 80) {
                #pragma unroll
                for (int it = 0; it < MAX_ITERS; ++it) {
                    int j = tid + it * BLOCK_THREADS;
                    if (j < N_TIS && (j < N_MID || j >= N_MID + A_PORTS)) {
                        g_u[b * N_TIS + j] = 0.0f;
                        s_h[nxt][P_DIM + j] = 0.0f;
    #if ACT_MODE == ACT_LIF
                        s_p[nxt][P_DIM + j] = 0.0f;
    #endif
                    }
                }
            }
        }
  #endif

        // Sync #3
        __syncthreads();
        buf = nxt;
    }

    for (int j = tid; j < N_TIS; j += BLOCK_THREADS) {
        g_h[b * N_TIS + j] = s_h[buf][P_DIM + j];
    }
  #if ACT_MODE == ACT_LIF
    if (tid < P_DIM) {
        g_p_src[(size_t)b * (size_t)N_SRC + (size_t)tid] = s_p[buf][tid];
    }
    for (int j = tid; j < N_TIS; j += BLOCK_THREADS) {
        g_p_src[(size_t)b * (size_t)N_SRC + (size_t)(P_DIM + j)] = s_p[buf][P_DIM + j];
    }
  #else
    if (g_p_src != nullptr) {
        int last_sens_buf = buf ^ 1;
        if (tid < P_DIM) g_p_src[(size_t)b * (size_t)N_SRC + (size_t)tid] = s_h[last_sens_buf][tid];
        for (int j = tid; j < N_TIS; j += BLOCK_THREADS) {
            g_p_src[(size_t)b * (size_t)N_SRC + (size_t)(P_DIM + j)] = s_h[buf][P_DIM + j];
        }
    }
  #endif
#endif

    // Writeback PondWorld-V5 state, accumulators & live counters
    if (tid == POND_TID) {
        float* bp = g_pond_pose + (size_t)b * 8u;
        bp[0] = s_pond.x;
        bp[1] = s_pond.y;
        bp[2] = s_pond.vx;
        bp[3] = s_pond.vy;
        bp[4] = s_pond.th;
        bp[5] = s_pond.om;
        bp[6] = s_pond.last_food;
        bp[7] = s_pond.last_poison;

        float* bb = g_pond_blobs + (size_t)b * 18u;
        #pragma unroll
        for (int m = 0; m < N_BLOBS; ++m) {
            bb[m] = s_pond.cx[m];
            bb[6 + m] = s_pond.cy[m];
            bb[12 + m] = s_pond.E[m];
        }
        g_pond_i32[b * 2 + 0] = (int)s_pond.grow_mask;
        g_pond_i32[b * 2 + 1] = (int)s_pond.rng_cnt;

        float* ba = g_pond_acc + (size_t)b * (size_t)POND_ACC_DIM;
        ba[0] = s_pond.r_sum;
        ba[1] = s_pond.s0_sum;
        ba[2] = s_pond.s1_sum;
        ba[3] = s_pond.s2_sum;
        ba[4] = s_pond.rev_sum;
        ba[5] = s_pond.fog_sum;
        ba[6] = s_pond.clr_sum;
        ba[7] = s_pond.food_sum;
        ba[8] = s_pond.pois_sum;
        ba[9] = s_pond.eff_sum;
        ba[10] = (float)s_pond.wall_cnt;
        ba[11] = (float)s_pond.resp_cnt;
        ba[12] = s_pond.speed_sum;
        ba[13] = s_pond.max_abs_p;
        ba[14] = (float)s_pond.mot_sat_cnt;
        ba[15] = (float)s_pond.s0_cnt;
        ba[16] = (float)s_pond.s1_cnt;
        ba[17] = (float)s_pond.s2_cnt;
        ba[18] = (float)s_pond.rev_cnt;
        ba[19] = (float)s_pond.fog_cnt;
        ba[20] = (float)s_pond.clr_cnt;

#if !NO_ABL
        if (g_live_acc != nullptr) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                g_live_acc[(size_t)b * 8u + (size_t)i] += (unsigned long long)s_live_acc[i];
            }
        }
        if (g_mot_max_abs != nullptr) {
            #pragma unroll
            for (int k = 0; k < A_PORTS; ++k) {
                g_mot_max_abs[b * A_PORTS + k] = s_pond.mot_max_abs[k];
            }
        }
#endif
    }
}
"""
    return defs + "\n" + helpers + "\n" + kernel


# ---------------------------------------------------------------------------
# Launch Plan, Compilation & Zero-Spill Gate
# ---------------------------------------------------------------------------

def _select_launch_plan(n_mid: int) -> list[tuple[int, int, int, int]]:
    """Return ordered `(block_threads, reg_mode, max_iters, min_blks_per_sm)` attempts for any `n_mid`."""
    nm = int(n_mid)
    nt = nm + N_OUT
    if nm < 1 or nt + P_DIM > 4096:
        raise ValueError(
            f"n_mid={nm} (n_tis={nt}) out of 12-bit src_idx range (expected 1 <= n_mid <= {4096 - P_DIM - N_OUT})"
        )
    n_src = P_DIM + nt
    if nt <= 992 and n_src <= 1024:
        bt_neural = max(64, ((nt + 31) // 32) * 32)
        bt = bt_neural + 32
        if bt <= 448:
            return [
                (bt, 1, 1, 2),   # 2 blk/SM pk6[6] full reg residency (2-sync warp-specialized)
                (bt, 2, 1, 2),   # 2 blk/SM reg-lean (__ldg nb_pk_t)
                (bt, 1, 1, 1),   # 1 blk/SM pk6[6] full reg residency
                (bt, 2, 1, 1),   # 1 blk/SM reg-lean
                (min(768, bt_neural), 0, max(2, (nt + min(768, bt_neural) - 1) // min(768, bt_neural)), 1),
            ]
        attempts_mid: list[tuple[int, int, int, int]] = [
            (bt, 1, 1, 1),       # 1 blk/SM pk6[6] full reg residency (832 threads at n_mid=768)
            (bt, 2, 1, 1),       # 1 blk/SM reg-lean (__ldg nb_pk_t)
        ]
        for bt_fb in (768, 640, 512, 384):
            if bt_fb <= bt_neural:
                attempts_mid.append((bt_fb, 0, max(2, (nt + bt_fb - 1) // bt_fb), 1))
        return attempts_mid
    # Expanded brain (`N_src > 1024` or `N_tis > 992`, e.g. n_mid=1152 -> n_tis=1160):
    attempts: list[tuple[int, int, int, int]] = []
    for bt in (768, 640, 512, 384):
        max_iters = max(2, (nt + bt - 1) // bt)
        if max_iters <= 6:
            attempts.append((bt, 0, max_iters, 1))
    if not attempts:
        bt = 1024
        attempts.append((bt, 0, max(2, (nt + bt - 1) // bt), 1))
    return attempts


def _compile_single_v5_variant(
    *,
    n_mid: int,
    body_mode: int,
    act_mode: int,
    rewire_mode: bool,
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
    eff_rw = bool(plastic) and bool(rewire_mode)
    src = build_v5_cuda_source(
        n_mid=n_mid,
        body_mode=body_mode,
        act_mode=act_mode,
        rewire_mode=eff_rw,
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
        f"nm={n_mid}|bm={body_mode}|am={act_mode}|rw={int(eff_rw)}|pl={int(plastic)}|"
        f"na={int(no_abl)}|rm={reg_mode}|bt={block_threads}|mb={min_blks_per_sm}|mi={max_iters}|{src}".encode("utf-8")
    ).hexdigest()[:32]

    raw_bytes, used_ext = _compile_nvrtc_image(
        src=src,
        cu_name=b"celltype_v5.cu",
        cache_prefix="v5ct",
        digest=digest,
        maj=maj,
        min_=min_,
        nvrtc=nvrtc,
        err_ctx=(
            f"v5_rollout_chunk(nm={n_mid},bm={body_mode},am={act_mode},rw={int(eff_rw)},"
            f"pl={int(plastic)},na={int(no_abl)},rm={reg_mode},bt={block_threads})"
        ),
    )

    img = ctypes.create_string_buffer(raw_bytes, len(raw_bytes))
    mod = ctypes.c_void_p()
    fn = ctypes.c_void_p()
    rc = nvcuda.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(img, ctypes.c_void_p))
    if rc != 0:
        raise RuntimeError(f"cuModuleLoadData(v5_rollout_chunk) failed with rc={rc}")
    rc = nvcuda.cuModuleGetFunction(ctypes.byref(fn), mod, b"v5_rollout_chunk")
    if rc != 0:
        raise RuntimeError(f"cuModuleGetFunction(v5_rollout_chunk) failed with rc={rc}")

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
        "kernel": "v5_rollout_chunk",
        "version_tag": _KERNEL_VERSION_TAG,
        "arch": f"sm_{maj}{min_}",
        "image_kind": used_ext.lstrip("."),
        "n_mid": int(n_mid),
        "n_tis": int(n_mid) + N_OUT,
        "n_src": P_DIM + int(n_mid) + N_OUT,
        "body_mode": int(body_mode),
        "act_mode": int(act_mode),
        "rewire_mode": bool(eff_rw),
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


def _get_or_compile_v5_kernel(
    *,
    n_mid: int,
    body_mode: int | str,
    act_mode: int | str,
    rewire_mode: bool | int | str,
    plastic: bool,
    no_abl: bool = False,
    device: torch.device,
) -> tuple[ctypes.c_void_p, ctypes.c_void_p, dict[str, Any]]:
    dev_idx = 0 if device.index is None else int(device.index)
    props = torch.cuda.get_device_properties(dev_idx)
    maj, min_ = int(props.major), int(props.minor)
    nm = int(n_mid)
    bm = normalize_body_mode(body_mode)
    am = normalize_act_mode(act_mode)
    pl = bool(plastic)
    rw = bool(pl and normalize_rewire_mode(rewire_mode))
    na = bool(no_abl)

    cache_key = (maj, min_, nm, bm, am, int(rw), int(pl), int(na))
    if cache_key in _V5_KERNEL_CACHE:
        return _V5_KERNEL_CACHE[cache_key]

    plan = _select_launch_plan(nm)
    nvrtc, nvcuda, nvrtc_name = _init_nvrtc()
    last_attrs: dict[str, Any] | None = None
    chosen: tuple[ctypes.c_void_p, ctypes.c_void_p, dict[str, Any]] | None = None

    for bt_try, rm_try, mi_try, mb_try in plan:
        mod, fn, attrs = _compile_single_v5_variant(
            n_mid=nm,
            body_mode=bm,
            act_mode=am,
            rewire_mode=rw,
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
            f"Celltype V5 NVRTC kernel failed hard constraints (0 B spill, 0<regs<=255, >=1 blk/SM): {last_attrs}"
        )
    mod, fn, attrs = chosen
    if attrs["local_spill_bytes"] != 0:
        raise RuntimeError(f"Celltype V5 NVRTC local register spill forbidden: {attrs}")
    if not (0 < attrs["num_regs"] <= 255):
        raise RuntimeError(f"Celltype V5 NVRTC invalid num_regs: {attrs}")
    if attrs["active_blks_per_sm"] < 1:
        raise RuntimeError(f"Celltype V5 NVRTC zero active blocks/SM: {attrs}")

    _V5_KERNEL_CACHE[cache_key] = (mod, fn, attrs)
    return mod, fn, attrs


def probe_v5_kernel_attrs(
    *,
    n_mid: int = DEFAULT_N_MID,
    body_mode: int | str = BODY_JELLY,
    act_mode: int | str = ACT_BITANH,
    rewire_mode: bool | int | str = True,
    plastic: bool = True,
    no_abl: bool = False,
    gpu_profile: str = "auto",
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Compile (or fetch cached) Celltype V5 CUDA rollout kernel and return hardware attributes."""
    enforce_pure_fp32()
    bm = normalize_body_mode(body_mode)
    am = normalize_act_mode(act_mode)
    rw = normalize_rewire_mode(rewire_mode)
    dev = torch.device(device)
    _, _, attrs = _get_or_compile_v5_kernel(
        n_mid=int(n_mid),
        body_mode=bm,
        act_mode=am,
        rewire_mode=rw,
        plastic=bool(plastic),
        no_abl=bool(no_abl),
        device=dev,
    )
    out = dict(attrs)
    out["rewire_mode_requested"] = bool(rw)
    out["gpu_profile"] = v5_detect_gpu_profile(gpu_profile)
    return out


get_v5_kernel_attrs = probe_v5_kernel_attrs


def probe_all_v5_kernels(
    *,
    n_mids: tuple[int, ...] = (192, 384, 768, 1152),
    gpu_profile: str = "auto",
    device: torch.device | str = "cuda",
    verbose: bool = True,
) -> dict[str, Any]:
    """Probe all 192 rollout combinations (144 unique .cubins) + 4 dev_wire kernels and enforce 0 B spill."""
    enforce_pure_fp32()
    dev = torch.device(device)
    t0 = time.perf_counter()

    rollout_variants: dict[str, dict[str, Any]] = {}
    unique_cubins: dict[tuple[Any, ...], dict[str, Any]] = {}
    dev_wire_attrs: dict[str, dict[str, Any]] = {}

    max_regs = 0
    max_regs_n768 = 0
    max_smem_n768_noplast = 0
    max_smem_n768_static = 0
    max_smem_n768_rewire = 0
    max_smem_n768_lif_rewire = 0
    zero_spill_count = 0

    for nm in n_mids:
        for bm_name, bm_id in BODY_MAP.items():
            for am_name, am_id in ACT_MAP.items():
                for rw_name, rw_id in WIRE_MAP.items():
                    rw_bool = bool(rw_id)
                    for pl in (True, False):
                        for na in (False, True):
                            attrs = probe_v5_kernel_attrs(
                                n_mid=nm,
                                body_mode=bm_id,
                                act_mode=am_id,
                                rewire_mode=rw_bool,
                                plastic=pl,
                                no_abl=na,
                                gpu_profile=gpu_profile,
                                device=dev,
                            )
                            assert attrs["local_spill_bytes"] == 0, f"Spill detected: {attrs}"
                            assert 0 < attrs["num_regs"] <= 255, f"Invalid regs: {attrs}"
                            assert attrs["active_blks_per_sm"] >= 1, f"Zero occupancy: {attrs}"
                            zero_spill_count += 1

                            vkey = f"n{nm}_{bm_name}_{am_name}_{rw_name}_pl{int(pl)}_na{int(na)}"
                            rollout_variants[vkey] = attrs

                            ckey = (
                                attrs["n_mid"],
                                attrs["body_mode"],
                                attrs["act_mode"],
                                attrs["rewire_mode"],
                                attrs["plastic"],
                                attrs["no_abl"],
                            )
                            unique_cubins[ckey] = attrs

                            nr = int(attrs["num_regs"])
                            max_regs = max(max_regs, nr)
                            if nm == DEFAULT_N_MID:
                                max_regs_n768 = max(max_regs_n768, nr)
                                shm = int(attrs["shared_bytes"])
                                if am_id == ACT_LIF and pl and rw_bool:
                                    max_smem_n768_lif_rewire = max(max_smem_n768_lif_rewire, shm)
                                elif pl and rw_bool:
                                    max_smem_n768_rewire = max(max_smem_n768_rewire, shm)
                                elif am_id != ACT_LIF and pl and not rw_bool:
                                    max_smem_n768_static = max(max_smem_n768_static, shm)
                                elif am_id != ACT_LIF and not pl:
                                    max_smem_n768_noplast = max(max_smem_n768_noplast, shm)

    for nm in n_mids:
        dw_a = get_v5_dev_wire_attrs(n_mid=nm, device=dev)
        assert dw_a["local_spill_bytes"] == 0, f"dev_wire spill detected: {dw_a}"
        assert 0 < dw_a["num_regs"] <= 255, f"dev_wire invalid regs: {dw_a}"
        assert dw_a["active_blks_per_sm"] >= 1, f"dev_wire zero occupancy at n_mid={nm}: {dw_a}"
        zero_spill_count += 1
        max_regs = max(max_regs, int(dw_a["num_regs"]))
        dev_wire_attrs[f"n{nm}"] = dw_a

    total_checked = len(rollout_variants) + len(dev_wire_attrs)
    wall_s = time.perf_counter() - t0
    arch = next(iter(unique_cubins.values()))["arch"] if unique_cubins else "unknown"
    rep: dict[str, Any] = {
        "arch": arch,
        "version_tag": _KERNEL_VERSION_TAG,
        "total_variants_checked": total_checked,
        "rollout_variants_checked": len(rollout_variants),
        "unique_rollout_cubins": len(unique_cubins),
        "dev_wire_checked": len(dev_wire_attrs),
        "zero_spill_count": zero_spill_count,
        "all_zero_spill": zero_spill_count == total_checked,
        "max_regs": max_regs,
        "max_regs_n768": max_regs_n768,
        "smem_n768_noplast_bytes": max_smem_n768_noplast,
        "smem_n768_static_bytes": max_smem_n768_static,
        "smem_n768_rewire_bytes": max_smem_n768_rewire,
        "smem_n768_lif_rewire_bytes": max_smem_n768_lif_rewire,
        "wall_s": round(wall_s, 3),
        "rollout_variants": rollout_variants,
        "dev_wire_attrs": dev_wire_attrs,
    }
    if verbose:
        print(
            f"[Celltype V5 Kernel Gate PASS] arch={arch} "
            f"zero_spill={zero_spill_count}/{total_checked} "
            f"(rollout={len(rollout_variants)} -> {len(unique_cubins)} cubins, dev_wire={len(dev_wire_attrs)}) | "
            f"max_regs={max_regs} (n768={max_regs_n768}) | "
            f"smem_n768: noplast={max_smem_n768_noplast}B static={max_smem_n768_static}B "
            f"rewire={max_smem_n768_rewire}B lif_rewire={max_smem_n768_lif_rewire}B | "
            f"wall={wall_s:.2f}s",
            flush=True,
        )
    return rep


# ---------------------------------------------------------------------------
# Main CUDA Rollout Entry Point (`run_v5_rollout_cuda`)
# ---------------------------------------------------------------------------

def _pack_v5_ablate_flags(
    *,
    omit_sens: bool,
    omit_ctx: bool,
    no_fog: bool,
    zero_h_fog: bool,
    freeze_mid_plast: bool,
    ablate_inhib: bool,
    omit_intero: bool,
    zero_glob: bool,
    zero_semi: bool,
) -> int:
    flags = 0
    if omit_sens:
        flags |= ABL_OMIT_SENS
    if omit_ctx:
        flags |= ABL_OMIT_CTX
    if no_fog:
        flags |= ABL_NO_FOG
    if zero_h_fog:
        flags |= ABL_ZERO_H_FOG
    if freeze_mid_plast:
        flags |= ABL_FREEZE_MID_PLAST
    if ablate_inhib:
        flags |= ABL_INHIB
    if omit_intero:
        flags |= ABL_OMIT_INTERO
    if zero_glob:
        flags |= ABL_ZERO_GLOB
    if zero_semi:
        flags |= ABL_ZERO_SEMI
    return flags


def run_v5_rollout_cuda(
    pond_batch: Any,
    *,
    nb_pk: torch.Tensor,                      # int32[B, N_tis, 12]
    cand32_pk: torch.Tensor | None = None,    # int32[B, N_tis, 32]
    node_type: torch.Tensor,                  # int32[B, N_tis] in {0, 1}
    W_init: torch.Tensor,                     # float32[B, N_tis, 12]
    n_dyn4: torch.Tensor,                     # float32[B, N_tis, 4] = [lam_u, s_W, b_fe, b_fW]
    n_film4: torch.Tensor,                    # float32[B, N_tis, 4]
    pi_nuc4: torch.Tensor,                    # float32[B, N_tis, 4]
    inv_pi_sum: torch.Tensor,                 # float32[B, 4]
    plast_w: torch.Tensor | None = None,      # float32[B, 2, 105] or [B, 210]
    g_lam_pre: torch.Tensor | float,          # float32[B] or scalar
    n_mid: int,
    body_mode: int | str,                     # 0=jelly, 1=fish
    act_mode: int | str,                      # 0=bitanh, 1=postanh, 2=lif
    rewire_mode: bool | int | str = False,    # False/static=0, True/rewire=1
    plastic: bool = True,
    omit_sens: bool = False,
    omit_ctx: bool = False,
    omit_intero: bool = False,
    no_fog: bool = False,
    zero_h_fog: bool = False,
    freeze_mid_plast: bool = False,
    ablate_inhib: bool = False,
    zero_glob: bool = False,
    zero_semi: bool = False,
    no_rewire: bool = False,
    shuf_intero_ext: torch.Tensor | None = None,  # float32[B_or_Bpond, T, 4]
    lesion_mask: torch.Tensor | None = None,      # uint8/bool[B, N_mid]
    total_ticks: int | None = None,
    chunk_trials: int | None = None,
    return_rew_trace: bool = False,
    return_intero_trace: bool = False,
    return_mod_trace: bool = False,
    return_traj_stride: int = 0,
    return_final_state: bool = False,
    return_live_stats: bool = False,
    init_state: dict[str, Any] | None = None,
    gpu_profile: str = "auto",
) -> dict[str, Any]:
    """Execute pure-FP32 Celltype Graph V5 PondWorld-V5 on-chip 2-sync fused rollout on CUDA."""
    enforce_pure_fp32()
    bm = normalize_body_mode(body_mode)
    am = normalize_act_mode(act_mode)
    rw_req = normalize_rewire_mode(rewire_mode)
    eff_plastic = bool(plastic)
    eff_rewire = bool(eff_plastic and rw_req and (not bool(no_rewire)))

    if not W_init.is_cuda:
        raise ValueError("run_v5_rollout_cuda requires CUDA tensors.")
    dev = W_init.device

    if nb_pk.ndim != 3 or int(nb_pk.shape[2]) != K_IN:
        raise ValueError(f"Expected nb_pk [B, N_tis, {K_IN}], got {tuple(nb_pk.shape)}")
    B = int(nb_pk.shape[0])
    n_tis = int(nb_pk.shape[1])
    nm = int(n_mid)
    if n_tis != nm + N_OUT:
        raise ValueError(f"Expected nb_pk.shape[1]={nm + N_OUT} for n_mid={nm}, got {n_tis}")
    n_src = P_DIM + n_tis
    if tuple(W_init.shape) != (B, n_tis, K_IN):
        raise ValueError(f"Expected W_init {(B, n_tis, K_IN)}, got {tuple(W_init.shape)}")
    if tuple(node_type.shape) != (B, n_tis):
        raise ValueError(f"Expected node_type {(B, n_tis)}, got {tuple(node_type.shape)}")
    if tuple(n_dyn4.shape) != (B, n_tis, 4):
        raise ValueError(f"Expected n_dyn4 {(B, n_tis, 4)}, got {tuple(n_dyn4.shape)}")
    if tuple(n_film4.shape) != (B, n_tis, 4):
        raise ValueError(f"Expected n_film4 {(B, n_tis, 4)}, got {tuple(n_film4.shape)}")
    if tuple(pi_nuc4.shape) != (B, n_tis, 4):
        raise ValueError(f"Expected pi_nuc4 {(B, n_tis, 4)}, got {tuple(pi_nuc4.shape)}")
    if tuple(inv_pi_sum.shape) != (B, 4):
        raise ValueError(f"Expected inv_pi_sum {(B, 4)}, got {tuple(inv_pi_sum.shape)}")

    cand32_c: torch.Tensor | None = None
    if eff_rewire:
        if cand32_pk is None:
            raise ValueError("run_v5_rollout_cuda with rewire_mode=True requires cand32_pk [B, N_tis, 32].")
        if tuple(cand32_pk.shape) != (B, n_tis, K_CAND):
            raise ValueError(f"Expected cand32_pk {(B, n_tis, K_CAND)}, got {tuple(cand32_pk.shape)}")
        cand32_c = cand32_pk.to(device=dev, dtype=torch.int32).contiguous()

    pb_init_cx = pond_batch.init_cx.to(device=dev, dtype=torch.float32).contiguous()
    pb_init_cy = pond_batch.init_cy.to(device=dev, dtype=torch.float32).contiguous()
    pb_init_E = pond_batch.init_E.to(device=dev, dtype=torch.float32).contiguous()
    pb_cos_th_w = pond_batch.cos_th_w.to(device=dev, dtype=torch.float32).contiguous()
    pb_sin_th_w = pond_batch.sin_th_w.to(device=dev, dtype=torch.float32).contiguous()
    pb_cos_psi_w = pond_batch.cos_psi_w.to(device=dev, dtype=torch.float32).contiguous()
    pb_sin_psi_w = pond_batch.sin_psi_w.to(device=dev, dtype=torch.float32).contiguous()
    pb_init_theta = pond_batch.init_theta.to(device=dev, dtype=torch.float32).contiguous()
    pb_s0_val = pond_batch.s0_val.to(device=dev, dtype=torch.float32).contiguous()
    pb_phi_fog = pond_batch.phi_fog.to(device=dev, dtype=torch.int32).contiguous()
    pb_world_seed = pond_batch.world_seed.to(device=dev, dtype=torch.int32).contiguous()
    pb_inv_mot_perm = pond_batch.inv_mot_perm.to(device=dev, dtype=torch.int32).contiguous()
    pb_sens_perm = pond_batch.sens_perm.to(device=dev, dtype=torch.int32).contiguous()
    pb_s2_bounds = pond_batch.s2_bounds.to(device=dev, dtype=torch.int32).contiguous()

    B_pond = int(pb_init_cx.shape[0])
    if B > 0 and (B_pond <= 0 or (B != B_pond and (B % B_pond) != 0)):
        raise ValueError(f"Incompatible PondBatch size B_pond={B_pond} for organism batch B={B}")

    plast_w_c: torch.Tensor | None = None
    if eff_plastic:
        if plast_w is None:
            raise ValueError("run_v5_rollout_cuda with plastic=True requires plast_w [B, 2, 105].")
        pw_t = plast_w.to(device=dev, dtype=torch.float32)
        if pw_t.ndim == 2 and int(pw_t.shape[1]) == 2 * PLAST_DIM:
            pw_t = pw_t.view(B, 2, PLAST_DIM)
        if tuple(pw_t.shape) != (B, 2, PLAST_DIM):
            raise ValueError(f"Expected plast_w {(B, 2, PLAST_DIM)}, got {tuple(plast_w.shape)}")
        plast_w_c = pw_t.contiguous()

    t_start = 0
    if init_state is not None:
        ps_in = init_state.get("pond_state", {})
        t_start = int(ps_in.get("t_done", 0))
    if total_ticks is None:
        pb_tot = int(getattr(pond_batch, "total_ticks", T_TOTAL))
        run_ticks = max(0, pb_tot - t_start)
    else:
        run_ticks = max(0, int(total_ticks))
    t_end = t_start + run_ticks

    if init_state is not None:
        ps_in = init_state["pond_state"]
        g_u = init_state["u"].to(device=dev, dtype=torch.float32).clone().contiguous()
        g_h = init_state["h"].to(device=dev, dtype=torch.float32).clone().contiguous()
        g_p_src: torch.Tensor | None = init_state["p"].to(device=dev, dtype=torch.float32).clone().contiguous()
        w_start_t = init_state["W"].to(device=dev, dtype=torch.float32)
        e_start_t: torch.Tensor | None = init_state["e"].to(device=dev, dtype=torch.float32)
        nb_start_t = init_state.get("nb_pk", nb_pk).to(device=dev, dtype=torch.int32)
        rew_tick_in = init_state.get("rew_last_tick")

        last_food_t = ps_in.get("last_food")
        last_pois_t = ps_in.get("last_poison")
        zeros_b = torch.zeros((B,), dtype=torch.float32, device=dev)
        g_pond_pose = torch.stack(
            [
                ps_in["x"].to(device=dev, dtype=torch.float32),
                ps_in["y"].to(device=dev, dtype=torch.float32),
                ps_in["vx"].to(device=dev, dtype=torch.float32),
                ps_in["vy"].to(device=dev, dtype=torch.float32),
                ps_in["th"].to(device=dev, dtype=torch.float32),
                ps_in["om"].to(device=dev, dtype=torch.float32),
                last_food_t.to(device=dev, dtype=torch.float32) if last_food_t is not None else zeros_b,
                last_pois_t.to(device=dev, dtype=torch.float32) if last_pois_t is not None else zeros_b,
            ],
            dim=-1,
        ).contiguous()
        g_pond_blobs = torch.cat(
            [
                ps_in["cx"].to(device=dev, dtype=torch.float32),
                ps_in["cy"].to(device=dev, dtype=torch.float32),
                ps_in["E"].to(device=dev, dtype=torch.float32),
            ],
            dim=-1,
        ).contiguous()
        g_pond_i32 = torch.stack(
            [
                ps_in["grow_mask"].to(device=dev, dtype=torch.int32),
                ps_in["rng_cnt"].to(device=dev, dtype=torch.int32),
            ],
            dim=-1,
        ).contiguous()
        acc_in = ps_in.get("accum")
        if acc_in is not None:
            g_pond_acc = torch.stack(
                [acc_in[k].to(device=dev, dtype=torch.float32) for k in _POND_ACC_KEYS],
                dim=-1,
            ).contiguous()
        else:
            g_pond_acc = torch.zeros((B, _N_POND_ACC), dtype=torch.float32, device=dev)
    else:
        g_u = torch.zeros((B, n_tis), dtype=torch.float32, device=dev)
        g_h = torch.zeros((B, n_tis), dtype=torch.float32, device=dev)
        need_p_buf = (am == ACT_LIF) or bool(return_final_state)
        g_p_src = torch.zeros((B, n_src), dtype=torch.float32, device=dev) if need_p_buf else None
        w_start_t = W_init.to(device=dev, dtype=torch.float32)
        e_start_t = None
        nb_start_t = nb_pk.to(device=dev, dtype=torch.int32)
        rew_tick_in = None

        g_pond_pose = torch.zeros((B, 8), dtype=torch.float32, device=dev)
        if B > 0:
            if B == B_pond:
                if bm == BODY_FISH:
                    g_pond_pose[:, 4].copy_(pb_init_theta)
                g_pond_blobs = torch.cat([pb_init_cx, pb_init_cy, pb_init_E], dim=-1).contiguous()
            else:
                w_idx = torch.arange(B, dtype=torch.long, device=dev) % B_pond
                if bm == BODY_FISH:
                    g_pond_pose[:, 4].copy_(pb_init_theta.index_select(0, w_idx))
                g_pond_blobs = torch.cat(
                    [
                        pb_init_cx.index_select(0, w_idx),
                        pb_init_cy.index_select(0, w_idx),
                        pb_init_E.index_select(0, w_idx),
                    ],
                    dim=-1,
                ).contiguous()
        else:
            g_pond_blobs = torch.zeros((0, 18), dtype=torch.float32, device=dev)
        g_pond_i32 = torch.zeros((B, 2), dtype=torch.int32, device=dev)
        g_pond_acc = torch.zeros((B, _N_POND_ACC), dtype=torch.float32, device=dev)

    rec_rew = torch.empty((B, run_ticks), dtype=torch.float32, device=dev) if return_rew_trace else None
    rec_intero = torch.empty((B, run_ticks, 4), dtype=torch.float32, device=dev) if return_intero_trace else None
    rec_g0 = torch.empty((B, run_ticks), dtype=torch.float32, device=dev) if return_mod_trace else None
    rec_g1 = torch.empty((B, run_ticks), dtype=torch.float32, device=dev) if return_mod_trace else None
    rec_pnuc = torch.empty((B, run_ticks, 4), dtype=torch.float32, device=dev) if return_mod_trace else None

    traj_stride = max(0, int(return_traj_stride))
    if traj_stride > 0 and run_ticks > 0:
        t_traj_first = ((t_start + traj_stride - 1) // traj_stride) * traj_stride
        traj_S = 0 if t_traj_first >= t_end else ((t_end - 1 - t_traj_first) // traj_stride + 1)
    else:
        t_traj_first = 0
        traj_S = 0
    traj_buf = (
        torch.empty((B, traj_S, _TRAJ_PACK_DIM), dtype=torch.float32, device=dev)
        if (traj_stride > 0 and traj_S > 0)
        else None
    )

    g_live_acc: torch.Tensor | None = None
    g_live_ever: torch.Tensor | None = None
    g_live_a1_cnt: torch.Tensor | None = None
    g_mot_max_abs: torch.Tensor | None = None
    g_rew_tick: torch.Tensor | None = None
    if return_live_stats:
        g_live_acc = torch.zeros((B, 8), dtype=torch.int64, device=dev)
        g_live_ever = torch.zeros((B, nm), dtype=torch.uint8, device=dev)
        g_live_a1_cnt = torch.zeros((B, nm), dtype=torch.int32, device=dev)
        g_mot_max_abs = torch.zeros((B, A_PORTS), dtype=torch.float32, device=dev)
        if eff_rewire:
            if rew_tick_in is not None:
                g_rew_tick = rew_tick_in.to(device=dev, dtype=torch.int32).clone().contiguous()
            else:
                g_rew_tick = torch.full((B, n_tis, K_IN), -1, dtype=torch.int32, device=dev)

    shuf_c: torch.Tensor | None = None
    shuf_B = 0
    shuf_t_base = 0
    shuf_T = 0
    if shuf_intero_ext is not None:
        shuf_c = shuf_intero_ext.to(device=dev, dtype=torch.float32).contiguous()
        if shuf_c.ndim != 3 or int(shuf_c.shape[2]) != 4:
            raise ValueError(f"Expected shuf_intero_ext shape (B_or_Bpond, T, 4), got {tuple(shuf_c.shape)}")
        shuf_B = int(shuf_c.shape[0])
        if shuf_B not in (1, B, B_pond) and (B % shuf_B) != 0:
            raise ValueError(f"Incompatible shuf_intero_ext batch {shuf_B} for B={B}, B_pond={B_pond}")
        shuf_T = int(shuf_c.shape[1])
        if shuf_T >= t_end:
            shuf_t_base = 0
        elif shuf_T == run_ticks:
            shuf_t_base = t_start
        else:
            raise ValueError(
                f"shuf_intero_ext length {shuf_T} insufficient for t_start={t_start}, t_end={t_end} (run_ticks={run_ticks})"
            )

    lesion_c: torch.Tensor | None = None
    if lesion_mask is not None:
        if tuple(lesion_mask.shape) != (B, nm):
            raise ValueError(f"Expected lesion_mask shape ({B}, {nm}), got {tuple(lesion_mask.shape)}")
        lesion_c = (lesion_mask.to(device=dev) != 0).to(torch.uint8).contiguous()

    if B == 0 or run_ticks == 0:
        W_ret = w_start_t.clone().contiguous()
        e_ret = (
            e_start_t.clone().contiguous()
            if e_start_t is not None
            else torch.zeros((B, n_tis, K_IN), dtype=torch.float32, device=dev)
        )
        nb_ret = nb_start_t.clone().contiguous()
        if return_mod_trace and not eff_plastic:
            rec_g0 = torch.zeros((B, run_ticks), dtype=torch.float32, device=dev)
            rec_g1 = torch.zeros((B, run_ticks), dtype=torch.float32, device=dev)
            rec_pnuc = torch.zeros((B, run_ticks, 4), dtype=torch.float32, device=dev)
        return _assemble_v5_output(
            B=B,
            nm=nm,
            t_done=t_end,
            run_ticks=run_ticks,
            g_pond_pose=g_pond_pose,
            g_pond_blobs=g_pond_blobs,
            g_pond_i32=g_pond_i32,
            g_pond_acc=g_pond_acc,
            g_u=g_u,
            g_h=g_h,
            g_p_src=g_p_src,
            W_init_orig=W_init,
            W_final=W_ret,
            e_final=e_ret,
            nb_final=nb_ret,
            rew_last_tick=g_rew_tick,
            rec_rew=rec_rew,
            rec_intero=rec_intero,
            rec_g0=rec_g0,
            rec_g1=rec_g1,
            rec_pnuc=rec_pnuc,
            traj_stride=traj_stride,
            traj_S=traj_S,
            traj_buf=traj_buf,
            return_final_state=return_final_state,
            return_live_stats=return_live_stats,
            g_live_acc=g_live_acc,
            g_live_ever=g_live_ever,
            g_live_a1_cnt=g_live_a1_cnt,
            g_mot_max_abs=g_mot_max_abs,
            dev=dev,
        )

    flags = _pack_v5_ablate_flags(
        omit_sens=bool(omit_sens),
        omit_ctx=bool(omit_ctx),
        no_fog=bool(no_fog),
        zero_h_fog=bool(zero_h_fog),
        freeze_mid_plast=bool(freeze_mid_plast),
        ablate_inhib=bool(ablate_inhib),
        omit_intero=bool(omit_intero),
        zero_glob=bool(zero_glob),
        zero_semi=bool(zero_semi),
    )
    eff_no_abl = (
        (flags == 0)
        and (shuf_c is None)
        and (lesion_c is None)
        and (not return_live_stats)
        and (not return_intero_trace)
        and (not return_mod_trace)
    )

    _, fn, attrs = _get_or_compile_v5_kernel(
        n_mid=nm,
        body_mode=bm,
        act_mode=am,
        rewire_mode=eff_rewire,
        plastic=eff_plastic,
        no_abl=eff_no_abl,
        device=dev,
    )
    reg_mode = int(attrs["reg_mode"])
    bt = int(attrs["block_threads"])

    nb_i32 = nb_start_t.to(device=dev, dtype=torch.int32).contiguous()
    nt_c = node_type.to(device=dev, dtype=torch.int32).contiguous()
    dyn4_c = n_dyn4.to(device=dev, dtype=torch.float32).contiguous()
    film4_c = n_film4.to(device=dev, dtype=torch.float32).contiguous()
    pi4_c = pi_nuc4.to(device=dev, dtype=torch.float32).contiguous()
    inv_pi_c = inv_pi_sum.to(device=dev, dtype=torch.float32).contiguous()
    lam_pre_c = _as_batch_vec_f32(g_lam_pre, B, dev, "g_lam_pre")

    if reg_mode == 1:
        nb_arg = nb_i32.clone() if eff_rewire else nb_i32
        W_work = w_start_t.clone().contiguous()
        if eff_plastic:
            e_work: torch.Tensor | None = (
                e_start_t.clone().contiguous()
                if e_start_t is not None
                else torch.zeros((B, n_tis, K_IN), dtype=torch.float32, device=dev)
            )
        else:
            e_work = None
    elif reg_mode == 2:
        nb_arg = nb_i32.transpose(1, 2).contiguous()
        W_work = w_start_t.clone().contiguous()
        if eff_plastic:
            e_work = (
                e_start_t.clone().contiguous()
                if e_start_t is not None
                else torch.zeros((B, n_tis, K_IN), dtype=torch.float32, device=dev)
            )
        else:
            e_work = None
    else:
        nb_arg = nb_i32.transpose(1, 2).contiguous()
        W_work = w_start_t.transpose(1, 2).contiguous()
        if eff_plastic:
            e_work = (
                e_start_t.transpose(1, 2).contiguous()
                if e_start_t is not None
                else torch.zeros((B, K_IN, n_tis), dtype=torch.float32, device=dev)
            )
        else:
            e_work = None

    if chunk_trials is None or int(chunk_trials) <= 0:
        c_trials = suggest_v5_chunk_trials(
            gpu_profile=gpu_profile,
            total_ticks=run_ticks,
            b_size=B,
            n_mid=nm,
            body_mode=bm,
            act_mode=am,
            rewire_mode=eff_rewire,
        )
    else:
        c_trials = max(1, min(run_ticks, int(chunk_trials)))

    _, nvcuda, _ = _init_nvrtc()
    stream_h = ctypes.c_void_p(int(torch.cuda.current_stream(dev).cuda_stream))

    def _ptr(t: torch.Tensor | None) -> ctypes.c_void_p:
        return ctypes.c_void_p(int(t.data_ptr()) if t is not None else 0)

    c_t_rec_base = ctypes.c_int(t_start)
    c_rec_T = ctypes.c_int(run_ticks)
    c_t_traj_first = ctypes.c_int(t_traj_first)
    c_traj_stride = ctypes.c_int(traj_stride)
    c_traj_S = ctypes.c_int(traj_S)
    c_B = ctypes.c_int(B)
    c_B_pond = ctypes.c_int(B_pond)
    c_flags = ctypes.c_int(flags)
    c_shuf_B = ctypes.c_int(shuf_B)
    c_shuf_base = ctypes.c_int(shuf_t_base)
    c_shuf_T = ctypes.c_int(shuf_T)
    c_live_t0 = ctypes.c_int(1 if (t_start == 0 and run_ticks == 1) else 0)

    p_ctw = _ptr(pb_cos_th_w)
    p_stw = _ptr(pb_sin_th_w)
    p_cpw = _ptr(pb_cos_psi_w)
    p_spw = _ptr(pb_sin_psi_w)
    p_s0 = _ptr(pb_s0_val)
    p_pfog = _ptr(pb_phi_fog)
    p_wseed = _ptr(pb_world_seed)
    p_imp = _ptr(pb_inv_mot_perm)
    p_sp = _ptr(pb_sens_perm)
    p_s2b = _ptr(pb_s2_bounds)

    p_pose = _ptr(g_pond_pose)
    p_blobs = _ptr(g_pond_blobs)
    p_pi32 = _ptr(g_pond_i32)
    p_pacc = _ptr(g_pond_acc)

    p_lp = _ptr(lam_pre_c)
    p_plw = _ptr(plast_w_c)
    p_nt = _ptr(nt_c)
    p_invpi = _ptr(inv_pi_c)
    p_dyn4 = _ptr(dyn4_c)
    p_film4 = _ptr(film4_c)
    p_pi4 = _ptr(pi4_c)
    p_nb = _ptr(nb_arg)
    p_c32 = _ptr(cand32_c)
    p_W = _ptr(W_work)
    p_e = _ptr(e_work)
    p_h = _ptr(g_h)
    p_u = _ptr(g_u)
    p_psrc = _ptr(g_p_src)

    p_shuf = _ptr(shuf_c)
    p_les = _ptr(lesion_c)
    p_rrew = _ptr(rec_rew)
    p_rint = _ptr(rec_intero)
    p_rg0 = _ptr(rec_g0)
    p_rg1 = _ptr(rec_g1)
    p_rpn = _ptr(rec_pnuc)
    p_traj = _ptr(traj_buf)
    p_lacc = _ptr(g_live_acc)
    p_lever = _ptr(g_live_ever)
    p_la1 = _ptr(g_live_a1_cnt)
    p_mmax = _ptr(g_mot_max_abs)
    p_rtk = _ptr(g_rew_tick)

    for t0 in range(t_start, t_end, c_trials):
        t1 = min(t_end, t0 + c_trials)
        c_t0 = ctypes.c_int(t0)
        c_t1 = ctypes.c_int(t1)
        args = (
            c_t0, c_t1, c_t_rec_base, c_rec_T, c_t_traj_first, c_traj_stride, c_traj_S,
            c_B, c_B_pond, c_flags, c_shuf_B, c_shuf_base, c_shuf_T, c_live_t0,
            p_ctw, p_stw, p_cpw, p_spw, p_s0, p_pfog, p_wseed, p_imp, p_sp, p_s2b,
            p_pose, p_blobs, p_pi32, p_pacc,
            p_lp, p_plw, p_nt, p_invpi, p_dyn4, p_film4, p_pi4,
            p_nb, p_c32, p_W, p_e,
            p_h, p_u, p_psrc,
            p_shuf, p_les, p_rrew, p_rint, p_rg0, p_rg1, p_rpn, p_traj,
            p_lacc, p_lever, p_la1, p_mmax, p_rtk,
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
                f"cuLaunchKernel(v5_rollout_chunk) failed with rc={rc} "
                f"(t={t0}..{t1}, B={B}, n_mid={nm}, body={bm}, act={am}, rw={int(eff_rewire)}, bt={bt})"
            )

    W_final: torch.Tensor | None = None
    e_final: torch.Tensor | None = None
    nb_final: torch.Tensor | None = None
    if return_final_state or return_live_stats:
        W_final = W_work.transpose(1, 2).contiguous() if reg_mode == 0 else W_work
    if return_final_state:
        if e_work is not None:
            e_final = e_work.transpose(1, 2).contiguous() if reg_mode == 0 else e_work
        elif e_start_t is not None:
            e_final = e_start_t.clone().contiguous()
        else:
            e_final = torch.zeros((B, n_tis, K_IN), dtype=torch.float32, device=dev)
        if eff_rewire:
            nb_final = nb_arg if reg_mode == 1 else nb_arg.transpose(1, 2).contiguous()
        else:
            nb_final = nb_i32.clone().contiguous()

    if return_mod_trace and not eff_plastic:
        rec_g0 = torch.zeros((B, run_ticks), dtype=torch.float32, device=dev)
        rec_g1 = torch.zeros((B, run_ticks), dtype=torch.float32, device=dev)
        rec_pnuc = torch.zeros((B, run_ticks, 4), dtype=torch.float32, device=dev)

    return _assemble_v5_output(
        B=B,
        nm=nm,
        t_done=t_end,
        run_ticks=run_ticks,
        g_pond_pose=g_pond_pose,
        g_pond_blobs=g_pond_blobs,
        g_pond_i32=g_pond_i32,
        g_pond_acc=g_pond_acc,
        g_u=g_u,
        g_h=g_h,
        g_p_src=g_p_src,
        W_init_orig=W_init,
        W_final=W_final,
        e_final=e_final,
        nb_final=nb_final,
        rew_last_tick=g_rew_tick,
        rec_rew=rec_rew,
        rec_intero=rec_intero,
        rec_g0=rec_g0,
        rec_g1=rec_g1,
        rec_pnuc=rec_pnuc,
        traj_stride=traj_stride,
        traj_S=traj_S,
        traj_buf=traj_buf,
        return_final_state=return_final_state,
        return_live_stats=return_live_stats,
        g_live_acc=g_live_acc,
        g_live_ever=g_live_ever,
        g_live_a1_cnt=g_live_a1_cnt,
        g_mot_max_abs=g_mot_max_abs,
        dev=dev,
    )


def _assemble_v5_output(
    *,
    B: int,
    nm: int,
    t_done: int,
    run_ticks: int,
    g_pond_pose: torch.Tensor,
    g_pond_blobs: torch.Tensor,
    g_pond_i32: torch.Tensor,
    g_pond_acc: torch.Tensor,
    g_u: torch.Tensor,
    g_h: torch.Tensor,
    g_p_src: torch.Tensor | None,
    W_init_orig: torch.Tensor,
    W_final: torch.Tensor | None,
    e_final: torch.Tensor | None,
    nb_final: torch.Tensor | None,
    rew_last_tick: torch.Tensor | None,
    rec_rew: torch.Tensor | None,
    rec_intero: torch.Tensor | None,
    rec_g0: torch.Tensor | None,
    rec_g1: torch.Tensor | None,
    rec_pnuc: torch.Tensor | None,
    traj_stride: int,
    traj_S: int,
    traj_buf: torch.Tensor | None,
    return_final_state: bool,
    return_live_stats: bool,
    g_live_acc: torch.Tensor | None,
    g_live_ever: torch.Tensor | None,
    g_live_a1_cnt: torch.Tensor | None,
    g_mot_max_abs: torch.Tensor | None,
    dev: torch.device,
) -> dict[str, Any]:
    denom_t = float(max(1, int(t_done)))
    zero_b = torch.zeros((B,), dtype=torch.float32, device=dev)

    def _safe_mean(s: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return torch.where(c > 0.0, s / c.clamp_min(1.0), zero_b)

    r_sum = g_pond_acc[:, 0]
    s0_sum = g_pond_acc[:, 1]
    s1_sum = g_pond_acc[:, 2]
    s2_sum = g_pond_acc[:, 3]
    rev_sum = g_pond_acc[:, 4]
    fog_sum = g_pond_acc[:, 5]
    clr_sum = g_pond_acc[:, 6]
    food_sum = g_pond_acc[:, 7]
    pois_sum = g_pond_acc[:, 8]
    eff_sum = g_pond_acc[:, 9]
    wall_cnt = g_pond_acc[:, 10]
    resp_cnt = g_pond_acc[:, 11]
    speed_sum = g_pond_acc[:, 12]
    max_abs_p = g_pond_acc[:, 13]
    mot_sat_cnt = g_pond_acc[:, 14]
    s0_cnt = g_pond_acc[:, 15]
    s1_cnt = g_pond_acc[:, 16]
    s2_cnt = g_pond_acc[:, 17]
    rev_cnt = g_pond_acc[:, 18]
    fog_cnt = g_pond_acc[:, 19]
    clr_cnt = g_pond_acc[:, 20]

    out: dict[str, Any] = {
        "j_life": (r_sum / denom_t) if t_done > 0 else zero_b.clone(),
        "s0_score": _safe_mean(s0_sum, s0_cnt),
        "s1_score": _safe_mean(s1_sum, s1_cnt),
        "s2_score": _safe_mean(s2_sum, s2_cnt),
        "revisit_240": _safe_mean(rev_sum, rev_cnt),
        "fog_score": _safe_mean(fog_sum, fog_cnt),
        "clear_score": _safe_mean(clr_sum, clr_cnt),
        "food_sum": food_sum.clone(),
        "pois_sum": pois_sum.clone(),
        "eff_mean": (eff_sum / denom_t) if t_done > 0 else zero_b.clone(),
        "wall_frac": (wall_cnt / denom_t) if t_done > 0 else zero_b.clone(),
        "patches_depleted": resp_cnt.clone(),
        "mean_speed": (speed_sum / denom_t) if t_done > 0 else zero_b.clone(),
        "max_abs_p": max_abs_p.clone(),
        "mot_sat_frac": (mot_sat_cnt / (4.0 * denom_t)) if t_done > 0 else zero_b.clone(),
        "backend": "cuda",
    }

    if rec_rew is not None:
        out["rew_trace"] = rec_rew
    if rec_intero is not None:
        out["intero_trace"] = rec_intero
    if rec_g0 is not None:
        out["g0_trace"] = rec_g0
    if rec_g1 is not None:
        out["g1_trace"] = rec_g1
    if rec_pnuc is not None:
        out["p_nuc_trace"] = rec_pnuc

    if traj_stride > 0:
        if traj_buf is not None and traj_S > 0:
            out["traj"] = {
                "x": traj_buf[:, :, 0].contiguous(),
                "y": traj_buf[:, :, 1].contiguous(),
                "th": traj_buf[:, :, 2].contiguous(),
                "cx": traj_buf[:, :, 3:9].contiguous(),
                "cy": traj_buf[:, :, 9:15].contiguous(),
                "E": traj_buf[:, :, 15:21].contiguous(),
                "v_fog": traj_buf[:, :, 21].contiguous(),
                "u_season": traj_buf[:, :, 22].contiguous(),
                "m_log": traj_buf[:, :, 23:27].contiguous(),
                "r": traj_buf[:, :, 27].contiguous(),
            }
        else:
            out["traj"] = {
                "x": torch.empty((B, 0), dtype=torch.float32, device=dev),
                "y": torch.empty((B, 0), dtype=torch.float32, device=dev),
                "th": torch.empty((B, 0), dtype=torch.float32, device=dev),
                "cx": torch.empty((B, 0, N_BLOBS), dtype=torch.float32, device=dev),
                "cy": torch.empty((B, 0, N_BLOBS), dtype=torch.float32, device=dev),
                "E": torch.empty((B, 0, N_BLOBS), dtype=torch.float32, device=dev),
                "v_fog": torch.empty((B, 0), dtype=torch.float32, device=dev),
                "u_season": torch.empty((B, 0), dtype=torch.float32, device=dev),
                "m_log": torch.empty((B, 0, A_PORTS), dtype=torch.float32, device=dev),
                "r": torch.empty((B, 0), dtype=torch.float32, device=dev),
            }

    if return_final_state:
        assert W_final is not None and e_final is not None and nb_final is not None
        p_out = (
            g_p_src
            if g_p_src is not None
            else torch.cat([torch.zeros((B, P_DIM), dtype=torch.float32, device=dev), g_h], dim=1)
        )
        accum_dict = {k: g_pond_acc[:, i].clone() for i, k in enumerate(_POND_ACC_KEYS)}
        fs: dict[str, Any] = {
            "u": g_u,
            "h": g_h,
            "p": p_out,
            "e": e_final,
            "W": W_final,
            "nb_pk": nb_final,
            "pond_state": {
                "x": g_pond_pose[:, 0].clone(),
                "y": g_pond_pose[:, 1].clone(),
                "vx": g_pond_pose[:, 2].clone(),
                "vy": g_pond_pose[:, 3].clone(),
                "th": g_pond_pose[:, 4].clone(),
                "om": g_pond_pose[:, 5].clone(),
                "last_food": g_pond_pose[:, 6].clone(),
                "last_poison": g_pond_pose[:, 7].clone(),
                "cx": g_pond_blobs[:, 0:6].clone(),
                "cy": g_pond_blobs[:, 6:12].clone(),
                "E": g_pond_blobs[:, 12:18].clone(),
                "grow_mask": g_pond_i32[:, 0].clone(),
                "rng_cnt": g_pond_i32[:, 1].clone(),
                "t_done": int(t_done),
                "accum": accum_dict,
            },
        }
        if rew_last_tick is not None:
            fs["rew_last_tick"] = rew_last_tick
        out["final_state"] = fs

    if return_live_stats:
        assert (
            g_live_acc is not None
            and g_live_ever is not None
            and g_live_a1_cnt is not None
            and g_mot_max_abs is not None
            and W_final is not None
        )
        n_tis = nm + N_OUT
        denom_tn = float(max(1, run_ticks * nm))
        denom_edges_t = float(max(1, run_ticks * n_tis * K_IN))
        a1_ticks = 1 if (t_done == 1 and run_ticks == 1) else max(1, run_ticks - (1 if t_done == run_ticks else 0))
        fire_f = g_live_acc[:, 0].to(torch.float32) / denom_tn
        sat_f = g_live_acc[:, 1].to(torch.float32) / denom_tn
        nn_f = g_live_acc[:, 2].to(torch.float32) / g_live_acc[:, 3].to(torch.float32).clamp_min(1.0)
        rew_cnt = g_live_acc[:, 4].to(torch.float32)
        rew_act = g_live_acc[:, 5].to(torch.float32)
        rew_rate = torch.where(rew_cnt > 0.0, rew_act / rew_cnt.clamp_min(1.0), zero_b)
        act_pos = g_live_acc[:, 6].to(torch.float32) / denom_edges_t
        sil_zero = g_live_acc[:, 7].to(torch.float32) / denom_edges_t
        alive_f = g_live_ever.to(torch.float32).mean(dim=1)
        a1_f = ((g_live_a1_cnt.to(torch.float32) / float(a1_ticks)) > 0.95).to(torch.float32).mean(dim=1)
        dw_f = ((W_final - W_init_orig.to(device=dev, dtype=torch.float32)).abs() > 1e-4).to(torch.float32).mean(dim=(1, 2))
        mot_dead_f = (g_mot_max_abs <= 1e-4).to(torch.float32).mean(dim=1)
        mot_alive_f = (g_mot_max_abs.amax(dim=1) > 1e-4).to(torch.float32)
        out["live_stats"] = {
            "alive_frac": alive_f,
            "firing_density": fire_f,
            "always_1_frac": a1_f,
            "sat_frac": sat_f,
            "neg_neg_frac": nn_f,
            "dw_active_frac": dw_f,
            "mot_dead_port_frac": mot_dead_f,
            "mot_alive_frac": mot_alive_f,
            "rewire_cnt": rew_cnt,
            "rewire_to_active": rew_act,
            "rewire_to_active_rate": rew_rate,
            "active_pos": act_pos,
            "silent_zero": sil_zero,
            "final_active_pos": (W_final > 0.0).to(torch.float32).mean(dim=(1, 2)),
            "final_silent_zero": (W_final == 0.0).to(torch.float32).mean(dim=(1, 2)),
        }

    return out


# ---------------------------------------------------------------------------
# Standalone Pure-FP32 PyTorch Reference + Parity & Throughput Benchmarks
# ---------------------------------------------------------------------------

def _reduce_pnuc_tree_torch(
    pi_nuc4_mid: torch.Tensor,   # float32[B, N_mid, 4]
    p_mid: torch.Tensor,         # float32[B, N_mid]
    inv_pi_sum: torch.Tensor,    # float32[B, 4]
) -> torch.Tensor:
    """Bit-aligned 2-level binary tree reduction matching CUDA `s_warp_semi` + `v5_reduce_pnuc_warp`."""
    b_size, n_mid, _ = pi_nuc4_mid.shape
    prod = pi_nuc4_mid * p_mid[:, :, None]
    num_w = (n_mid + 31) // 32
    pad_n = num_w * 32 - n_mid
    if pad_n > 0:
        prod = torch.nn.functional.pad(prod, (0, 0, 0, pad_n))
    t = prod.view(b_size, num_w, 32, 4)
    t = t[:, :, :16] + t[:, :, 16:]
    t = t[:, :, :8] + t[:, :, 8:]
    t = t[:, :, :4] + t[:, :, 4:]
    t = t[:, :, :2] + t[:, :, 2:]
    warp_semi = t[:, :, 0] + t[:, :, 1]  # (B, num_w, 4)

    if num_w > 32:
        w32 = warp_semi[:, :32, :].clone()
        extra = num_w - 32
        w32[:, :extra, :] = w32[:, :extra, :] + warp_semi[:, 32:, :]
    elif num_w < 32:
        w32 = torch.nn.functional.pad(warp_semi, (0, 0, 0, 32 - num_w))
    else:
        w32 = warp_semi

    w32 = w32[:, :16] + w32[:, 16:]
    w32 = w32[:, :8] + w32[:, 8:]
    w32 = w32[:, :4] + w32[:, 4:]
    w32 = w32[:, :2] + w32[:, 2:]
    semi_sum = w32[:, 0] + w32[:, 1]
    return semi_sum * inv_pi_sum


@torch.no_grad()
def _run_v5_rollout_torch_standalone_ref(
    pond_batch: Any,
    *,
    nb_pk: torch.Tensor,
    cand32_pk: torch.Tensor | None = None,
    node_type: torch.Tensor,
    W_init: torch.Tensor,
    n_dyn4: torch.Tensor,
    n_film4: torch.Tensor,
    pi_nuc4: torch.Tensor,
    inv_pi_sum: torch.Tensor,
    plast_w: torch.Tensor | None = None,
    g_lam_pre: torch.Tensor | float,
    n_mid: int,
    body_mode: int | str,
    act_mode: int | str,
    rewire_mode: bool | int | str = False,
    plastic: bool = True,
    omit_sens: bool = False,
    omit_ctx: bool = False,
    omit_intero: bool = False,
    no_fog: bool = False,
    zero_h_fog: bool = False,
    freeze_mid_plast: bool = False,
    ablate_inhib: bool = False,
    zero_glob: bool = False,
    zero_semi: bool = False,
    no_rewire: bool = False,
    shuf_intero_ext: torch.Tensor | None = None,
    lesion_mask: torch.Tensor | None = None,
    total_ticks: int | None = None,
    return_rew_trace: bool = False,
    return_intero_trace: bool = False,
    return_mod_trace: bool = False,
    return_final_state: bool = False,
    return_live_stats: bool = False,
    init_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Standalone pure-FP32 PyTorch reference for `run_v5_rollout_cuda` parity checks."""
    from experiments.celltype_graph import celltype_v3_pond as v3p

    enforce_pure_fp32()
    dev = nb_pk.device
    B, n_tis, k_in = int(nb_pk.shape[0]), int(nb_pk.shape[1]), int(nb_pk.shape[2])
    nm = int(n_mid)
    n_src = P_DIM + n_tis
    bm = normalize_body_mode(body_mode)
    am = normalize_act_mode(act_mode)
    eff_plastic = bool(plastic)
    eff_rewire = bool(eff_plastic and normalize_rewire_mode(rewire_mode) and (not bool(no_rewire)))

    if init_state is not None:
        ps_in = init_state["pond_state"]
        t_done0 = int(ps_in["t_done"])
        u = init_state["u"].to(device=dev, dtype=torch.float32).clone()
        h = init_state["h"].to(device=dev, dtype=torch.float32).clone()
        p_src = init_state["p"].to(device=dev, dtype=torch.float32).clone()
        W = init_state["W"].to(device=dev, dtype=torch.float32).clone()
        e = init_state["e"].to(device=dev, dtype=torch.float32).clone()
        nb_cur = init_state.get("nb_pk", nb_pk).to(device=dev, dtype=torch.int32).clone()
        x = ps_in["x"].to(device=dev, dtype=torch.float32).clone()
        y = ps_in["y"].to(device=dev, dtype=torch.float32).clone()
        vx = ps_in["vx"].to(device=dev, dtype=torch.float32).clone()
        vy = ps_in["vy"].to(device=dev, dtype=torch.float32).clone()
        th = ps_in["th"].to(device=dev, dtype=torch.float32).clone()
        om = ps_in["om"].to(device=dev, dtype=torch.float32).clone()
        cx = ps_in["cx"].to(device=dev, dtype=torch.float32).clone()
        cy = ps_in["cy"].to(device=dev, dtype=torch.float32).clone()
        E = ps_in["E"].to(device=dev, dtype=torch.float32).clone()
        grow_mask = ps_in["grow_mask"].to(device=dev, dtype=torch.int32).clone()
        rng_cnt = ps_in["rng_cnt"].to(device=dev, dtype=torch.int32).clone()
        last_food = ps_in["last_food"].to(device=dev, dtype=torch.float32).clone()
        last_poison = ps_in["last_poison"].to(device=dev, dtype=torch.float32).clone()
        r_sum = ps_in["accum"]["r_sum"].to(device=dev, dtype=torch.float32).clone()
        resp_cnt = ps_in["accum"]["resp_cnt"].to(device=dev, dtype=torch.float32).clone()
    else:
        t_done0 = 0
        u = torch.zeros((B, n_tis), dtype=torch.float32, device=dev)
        h = torch.zeros((B, n_tis), dtype=torch.float32, device=dev)
        p_src = torch.zeros((B, n_src), dtype=torch.float32, device=dev)
        W = W_init.to(device=dev, dtype=torch.float32).clone()
        e = torch.zeros((B, n_tis, k_in), dtype=torch.float32, device=dev)
        nb_cur = nb_pk.to(device=dev, dtype=torch.int32).clone()
        x = torch.zeros((B,), dtype=torch.float32, device=dev)
        y = torch.zeros((B,), dtype=torch.float32, device=dev)
        vx = torch.zeros((B,), dtype=torch.float32, device=dev)
        vy = torch.zeros((B,), dtype=torch.float32, device=dev)
        B_pond = int(pond_batch.init_cx.shape[0])
        idx_p = torch.arange(B, dtype=torch.long, device=dev) % B_pond
        th = pond_batch.init_theta[idx_p].clone() if bm == BODY_FISH else torch.zeros((B,), dtype=torch.float32, device=dev)
        om = torch.zeros((B,), dtype=torch.float32, device=dev)
        cx = pond_batch.init_cx[idx_p].clone()
        cy = pond_batch.init_cy[idx_p].clone()
        E = pond_batch.init_E[idx_p].clone()
        grow_mask = torch.zeros((B,), dtype=torch.int32, device=dev)
        rng_cnt = torch.zeros((B,), dtype=torch.int32, device=dev)
        last_food = torch.zeros((B,), dtype=torch.float32, device=dev)
        last_poison = torch.zeros((B,), dtype=torch.float32, device=dev)
        r_sum = torch.zeros((B,), dtype=torch.float32, device=dev)
        resp_cnt = torch.zeros((B,), dtype=torch.float32, device=dev)

    run_ticks = int(total_ticks) if total_ticks is not None else max(0, int(pond_batch.total_ticks) - t_done0)
    t_end = t_done0 + run_ticks

    B_pond = int(pond_batch.init_cx.shape[0])
    idx_p = torch.arange(B, dtype=torch.long, device=dev) % B_pond
    cos_th_w = pond_batch.cos_th_w[idx_p]
    sin_th_w = pond_batch.sin_th_w[idx_p]
    cos_psi_w = pond_batch.cos_psi_w[idx_p]
    sin_psi_w = pond_batch.sin_psi_w[idx_p]
    s0_val = pond_batch.s0_val[idx_p]
    phi_fog = pond_batch.phi_fog[idx_p].to(torch.int64)
    world_seed = pond_batch.world_seed[idx_p]
    inv_mot_perm = pond_batch.inv_mot_perm[idx_p].to(torch.long)
    sens_perm = pond_batch.sens_perm[idx_p].to(torch.long)
    s2_bounds = pond_batch.s2_bounds[idx_p]

    lam_u = n_dyn4[..., 0]
    decay_u = 1.0 - lam_u
    s_W = n_dyn4[..., 1]
    b_fe = n_dyn4[..., 2][:, :, None]
    b_fW = n_dyn4[..., 3][:, :, None]
    beta_node = n_film4  # (B, N_tis, 4)
    lam_pre_c = _as_batch_vec_f32(g_lam_pre, B, dev, "g_lam_pre")[:, None]
    om_lam_pre = 1.0 - lam_pre_c

    nt_l = node_type.to(torch.long)
    if eff_plastic:
        assert plast_w is not None
        pw = plast_w.view(B, 2, PLAST_DIM)
        # Gather per-node plasticity weights: (B, N_tis, 105)
        pl_node = torch.gather(pw, 1, nt_l[:, :, None].expand(B, n_tis, PLAST_DIM))
        W_a = pl_node[..., 0:32].view(B, n_tis, 4, 8)
        b_a = pl_node[..., 32:36]
        W_b = pl_node[..., 36:68].view(B, n_tis, 4, 8)
        b_b = pl_node[..., 68:72]
        W_f = pl_node[..., 72:80].view(B, n_tis, 2, 4)
        W_i = pl_node[..., 80:88].view(B, n_tis, 2, 4)
        b_i = pl_node[..., 88:90]
        W_h = pl_node[..., 90:98].view(B, n_tis, 2, 4)
        b_h = pl_node[..., 98:100]
        w_rew = pl_node[..., 100:104]
        b_rew = pl_node[..., 104]

    les_tis: torch.Tensor | None = None
    if lesion_mask is not None:
        lm_b = lesion_mask.to(device=dev, dtype=torch.bool)
        les_tis = torch.cat([lm_b, torch.zeros((B, N_OUT), dtype=torch.bool, device=dev)], dim=1)
        u = torch.where(les_tis, 0.0, u)
        h = torch.where(les_tis, 0.0, h)
        p_src[:, P_DIM:] = torch.where(les_tis, 0.0, p_src[:, P_DIM:])
        e = torch.where(les_tis[:, :, None], 0.0, e)

    if t_done0 == 0 and zero_h_fog and (not no_fog):
        hit0 = (phi_fog % 120) == 80
        if bool(hit0.any().item()):
            m_fog = torch.ones((n_tis,), dtype=torch.bool, device=dev)
            m_fog[nm : nm + A_PORTS] = False
            mask2 = hit0[:, None] & m_fog[None, :]
            u = torch.where(mask2, 0.0, u)
            h = torch.where(mask2, 0.0, h)
            p_src[:, P_DIM:] = torch.where(mask2, 0.0, p_src[:, P_DIM:])

    upd_node_mask = torch.ones((B, n_tis), dtype=torch.bool, device=dev)
    if freeze_mid_plast:
        upd_node_mask[:, :nm] = False
        upd_node_mask[:, nm + A_PORTS :] = False
    if les_tis is not None:
        upd_node_mask = upd_node_mask & (~les_tis)

    shuf_c = shuf_intero_ext.to(device=dev, dtype=torch.float32) if shuf_intero_ext is not None else None
    shuf_B = int(shuf_c.shape[0]) if shuf_c is not None else 0
    shuf_base = 0 if (shuf_c is not None and int(shuf_c.shape[1]) >= t_end) else t_done0

    rew_trace = torch.empty((B, run_ticks), dtype=torch.float32, device=dev) if return_rew_trace else None
    intero_trace = torch.empty((B, run_ticks, 4), dtype=torch.float32, device=dev) if return_intero_trace else None
    g0_trace = torch.empty((B, run_ticks), dtype=torch.float32, device=dev) if return_mod_trace else None
    g1_trace = torch.empty((B, run_ticks), dtype=torch.float32, device=dev) if return_mod_trace else None
    pnuc_trace = torch.empty((B, run_ticks, 4), dtype=torch.float32, device=dev) if return_mod_trace else None

    if return_live_stats:
        w_ref_init = W_init.to(device=dev, dtype=torch.float32)
        ever_active = torch.zeros((B, nm), dtype=torch.bool, device=dev)
        fire_cnt = torch.zeros((B, nm), dtype=torch.float32, device=dev)
        sat_cnt = torch.zeros((B, nm), dtype=torch.float32, device=dev)
        hi99_cnt = torch.zeros((B, nm), dtype=torch.float32, device=dev)
        hi99_ticks = 0
        act_pair_cnt = torch.zeros((B,), dtype=torch.float32, device=dev)
        nn_pair_cnt = torch.zeros((B,), dtype=torch.float32, device=dev)
        mot_max_abs = torch.zeros((B, A_PORTS), dtype=torch.float32, device=dev)
        rewire_cnt = torch.zeros((B,), dtype=torch.float32, device=dev)
        rewire_to_active = torch.zeros((B,), dtype=torch.float32, device=dev)
        pos_edge_sum = torch.zeros((B,), dtype=torch.float32, device=dev)
        sil_edge_sum = torch.zeros((B,), dtype=torch.float32, device=dev)
        rew_last_tick = (
            init_state["rew_last_tick"].to(device=dev, dtype=torch.int32).clone()
            if (init_state is not None and "rew_last_tick" in init_state)
            else torch.full((B, n_tis, k_in), -1, dtype=torch.int32, device=dev)
        )

    occ_mask: torch.Tensor | None = None
    if eff_rewire:
        slots = ((nb_cur >> 12) & 0x1F).to(torch.int64)
        occ_mask = (1 << slots).sum(dim=-1).to(torch.int64)

    for step_i in range(run_ticks):
        t = t_done0 + step_i
        # 1) Obs(t)
        u_s = v3p.u_season_at(t, s2_bounds)
        v_f = v3p.v_fog_at(t, phi_fog, no_fog=no_fog)
        if omit_sens:
            x_t = torch.zeros((B, P_DIM), dtype=torch.float32, device=dev)
            z4_raw = torch.zeros((B, 4), dtype=torch.float32, device=dev)
        else:
            ca = cos_psi_w if bm == BODY_JELLY else torch.cos(th)
            sa = sin_psi_w if bm == BODY_JELLY else torch.sin(th)
            sx = torch.stack([ca, -ca, -sa, sa], dim=1)
            sy = torch.stack([sa, -sa, ca, -ca], dim=1)
            qx = x[:, None] + 0.18 * sx
            qy = y[:, None] + 0.18 * sy
            dx = qx[:, :, None] - cx[:, None, :]
            dy = qy[:, :, None] - cy[:, None, :]
            kern = E[:, None, :] * torch.exp(-(dx * dx + dy * dy) / 0.605)
            z0 = v_f[:, None] * torch.tanh(0.60 * ((kern[:, :, 0] + kern[:, :, 1]) + kern[:, :, 2]))
            z1 = v_f[:, None] * torch.tanh(0.60 * ((kern[:, :, 3] + kern[:, :, 4]) + kern[:, :, 5]))
            sx_safe = torch.where(sx.abs() > 1e-6, sx, torch.ones_like(sx))
            sy_safe = torch.where(sy.abs() > 1e-6, sy, torch.ones_like(sy))
            dx_r = torch.where(sx > 1e-6, (1.0 - x[:, None]) / sx_safe, torch.where(sx < -1e-6, (1.0 + x[:, None]) / (-sx_safe), 1e9))
            dy_r = torch.where(sy > 1e-6, (1.0 - y[:, None]) / sy_safe, torch.where(sy < -1e-6, (1.0 + y[:, None]) / (-sy_safe), 1e9))
            dw = torch.minimum(dx_r, dy_r).clamp_min(0.0)
            z2 = torch.exp(-(dw * dw) * 8.0)
            if omit_ctx:
                z3 = torch.zeros((B, 4), dtype=torch.float32, device=dev)
            else:
                pa = 0.5 * (1.0 + u_s)
                pb = 1.0 - pa
                z3 = torch.stack([pa, pa, pb, pb], dim=1)
            if omit_intero:
                z4_raw = torch.zeros((B, 4), dtype=torch.float32, device=dev)
            elif shuf_c is not None:
                if shuf_B == 1:
                    z4_raw = shuf_c[0, t - shuf_base].unsqueeze(0).expand(B, 4)
                elif shuf_B == B:
                    z4_raw = shuf_c[:, t - shuf_base]
                else:
                    z4_raw = shuf_c[torch.arange(B, device=dev) % shuf_B, t - shuf_base]
            else:
                z4_raw = torch.stack([last_food, last_food, last_poison, last_poison], dim=1)
            x_raw = torch.cat([z0, z1, z2, z3, z4_raw], dim=1)
            x_t = torch.gather(x_raw, 1, sens_perm)
        if intero_trace is not None:
            intero_trace[:, step_i] = z4_raw

        # 2) Forward
        h_in = torch.cat([x_t, h], dim=1)
        if am == ACT_LIF:
            p_s_new = om_lam_pre * p_src[:, :P_DIM] + lam_pre_c * x_t
            p_in = torch.cat([p_s_new, p_src[:, P_DIM:]], dim=1)
        else:
            p_s_new = None
            p_in = h_in

        nb_src = (nb_cur & 0xFFF).to(torch.long)
        nb_src_flat = nb_src.reshape(B, n_tis * k_in)
        is_inh = (nb_cur & (1 << 18)) != 0
        h_i = torch.gather(h_in, 1, nb_src_flat).view(B, n_tis, k_in)
        p_i = torch.gather(p_in, 1, nb_src_flat).view(B, n_tis, k_in) if am == ACT_LIF else h_i

        wh = W * h_i
        z_pos = torch.zeros((B, n_tis), dtype=torch.float32, device=dev)
        z_inh = torch.zeros((B, n_tis), dtype=torch.float32, device=dev)
        for r_i in range(k_in):
            wh_r = wh[:, :, r_i]
            z_pos = z_pos + torch.where(~is_inh[:, :, r_i], wh_r, 0.0)
            z_inh = z_inh + torch.where(is_inh[:, :, r_i], wh_r, 0.0)
        z_drv = s_W * (z_pos if ablate_inhib else (z_pos - z_inh))
        u_pre = decay_u * u + z_drv

        if am == ACT_BITANH:
            u_next = u_pre
            h_next = torch.tanh(u_next)
            p_tis_next = h_next
        elif am == ACT_POSTANH:
            u_next = u_pre
            h_next = torch.where(u_next > 0.0, torch.tanh(u_next), 0.0)
            p_tis_next = h_next
        else:
            h_next = (u_pre > 1.0).to(torch.float32)
            u_next = (1.0 - h_next) * u_pre
            p_tis_next = om_lam_pre * p_src[:, P_DIM:] + lam_pre_c * h_next

        if les_tis is not None:
            u_next = torch.where(les_tis, 0.0, u_next)
            h_next = torch.where(les_tis, 0.0, h_next)
            p_tis_next = torch.where(les_tis, 0.0, p_tis_next)

        dh = h_next - h
        u = u_next
        h = h_next
        p_src = torch.cat([p_s_new if p_s_new is not None else x_t, p_tis_next], dim=1)

        if return_live_stats:
            h_m = h[:, :nm]
            h_ma = h_m.abs()
            ever_active |= h_ma > 1e-4
            fire_cnt += (h_ma > 1e-3).to(torch.float32)
            sat_cnt += (h_ma > 0.95).to(torch.float32)
            if t >= 1 or (t_done0 == 0 and run_ticks == 1):
                hi99_cnt += (h_m > 0.99).to(torch.float32)
                hi99_ticks += 1
            h_pre_m = h_i[:, :nm, :]
            act_pair_cnt += ((h_ma[:, :, None] > 1e-3) & (h_pre_m.abs() > 1e-3)).to(torch.float32).sum(dim=(1, 2))
            nn_pair_cnt += ((h_m[:, :, None] < -1e-3) & (h_pre_m < -1e-3)).to(torch.float32).sum(dim=(1, 2))
            mot_max_abs = torch.maximum(mot_max_abs, h[:, nm : nm + A_PORTS].abs())

        # 3) Pond step
        m_phys = h[:, nm : nm + A_PORTS]
        m_log = torch.gather(m_phys, 1, inv_mot_perm)
        m0, m1, m2, m3 = m_log[:, 0], m_log[:, 1], m_log[:, 2], m_log[:, 3]
        e_eff = 0.010 * ((m0 * m0 + m1 * m1) + (m2 * m2 + m3 * m3))
        fw_x = -0.25 * ((x - 0.85).clamp_min(0.0) - (-0.85 - x).clamp_min(0.0))
        fw_y = -0.25 * ((y - 0.85).clamp_min(0.0) - (-0.85 - y).clamp_min(0.0))
        if bm == BODY_JELLY:
            f_par = 0.0080 * (m0 - m1)
            f_perp = 0.0080 * (m2 - m3)
            vx = (1.0 - 0.12) * vx + (f_par * cos_th_w - f_perp * sin_th_w) + fw_x
            vy = (1.0 - 0.12) * vy + (f_par * sin_th_w + f_perp * cos_th_w) + fw_y
            x = x + vx
            y = y + vy
        else:
            ct, st = torch.cos(th), torch.sin(th)
            v_par = vx * ct + vy * st
            v_perp = -vx * st + vy * ct
            v_par_n = (1.0 - 0.12) * v_par + 0.0080 * (m0 - m1)
            v_perp_n = (1.0 - 0.48) * v_perp
            vx = (v_par_n * ct - v_perp_n * st) + fw_x
            vy = (v_par_n * st + v_perp_n * ct) + fw_y
            x = x + vx
            y = y + vy
            om = (1.0 - 0.25) * om + 0.055 * (m2 - m3)
            th = v3p._wrap_pi_tensor(th + om)

        oob_x = x.abs() > 1.0
        if bool(oob_x.any().item()):
            x = torch.where(oob_x, x.sign(), x)
            vx = torch.where(oob_x, -0.5 * vx, vx)
        oob_y = y.abs() > 1.0
        if bool(oob_y.any().item()):
            y = torch.where(oob_y, y.sign(), y)
            vy = torch.where(oob_y, -0.5 * vy, vy)

        if bm == BODY_JELLY:
            eat_x, eat_y = x, y
        else:
            eat_x = x + 0.14 * torch.cos(th)
            eat_y = y + 0.14 * torch.sin(th)

        dx_b = eat_x[:, None] - cx
        dy_b = eat_y[:, None] - cy
        q_b = (1.0 - (dx_b * dx_b + dy_b * dy_b) / 0.2304).clamp_min(0.0)
        R_m = E * (q_b * q_b)
        s_val = s0_val * u_s
        r_a = (R_m[:, 0] + R_m[:, 1]) + R_m[:, 2]
        r_b = (R_m[:, 3] + R_m[:, 4]) + R_m[:, 5]
        pos_s = s_val.clamp_min(0.0)
        neg_s = (-s_val).clamp_min(0.0)
        g_food = pos_s * r_a + neg_s * r_b
        g_poison = neg_s * r_a + pos_s * r_b
        r_true = (g_food - g_poison) - e_eff
        last_food = g_food
        last_poison = g_poison
        r_sum = r_sum + r_true
        if rew_trace is not None:
            rew_trace[:, step_i] = r_true

        # Blobs consumption / respawn
        e_mature = E - 0.030 * R_m
        bit_masks = (1 << torch.arange(N_BLOBS, dtype=torch.int32, device=dev))[None, :]
        is_grow = (grow_mask[:, None] & bit_masks) != 0
        e_grow = (E + 0.05).clamp_max(1.0)
        done_grow = is_grow & (e_grow >= 1.0)
        depleted = (~is_grow) & (e_mature < 0.15)
        E = torch.where(is_grow, e_grow, e_mature)
        if bool(done_grow.any().item()):
            grow_mask = grow_mask & (~(done_grow.to(torch.int32) * bit_masks).sum(dim=1, dtype=torch.int32))
        if bool(depleted.any().item()):
            b_idxs = torch.nonzero(depleted.any(dim=1), as_tuple=False).reshape(-1).tolist()
            for bi in b_idxs:
                ws = int(world_seed[bi].item()) & 0xFFFFFFFF
                rc = int(rng_cnt[bi].item()) & 0xFFFFFFFF
                ex_v = float(eat_x[bi].item())
                ey_v = float(eat_y[bi].item())
                cxs = cx[bi].tolist()
                cys = cy[bi].tolist()
                es = E[bi].tolist()
                gm = int(grow_mask[bi].item())
                for m in range(N_BLOBS):
                    if not bool(depleted[bi, m].item()):
                        continue
                    resp_cnt[bi] += 1.0
                    best_x, best_y, best_m = 0.0, 0.0, -1e9
                    for cand in range(16):
                        rc, ux = v3p.splitmix32_step_u32(ws, rc)
                        rc, uy = v3p.splitmix32_step_u32(ws, rc)
                        cx_c = -0.74 + 1.48 * ux
                        cy_c = -0.74 + 1.48 * uy
                        d_self = math.sqrt((cx_c - ex_v) ** 2 + (cy_c - ey_v) ** 2)
                        min_o = min(math.sqrt((cx_c - cxs[o]) ** 2 + (cy_c - cys[o]) ** 2) for o in range(N_BLOBS) if o != m)
                        if d_self >= 0.75 and min_o >= 0.36:
                            best_x, best_y = cx_c, cy_c
                            break
                        marg = min(d_self - 0.75, min_o - 0.36)
                        if cand == 0 or marg > best_m:
                            best_m = marg
                            best_x, best_y = cx_c, cy_c
                    cxs[m], cys[m], es[m] = best_x, best_y, 0.15
                    gm |= 1 << m
                cx[bi] = torch.tensor(cxs, dtype=torch.float32, device=dev)
                cy[bi] = torch.tensor(cys, dtype=torch.float32, device=dev)
                E[bi] = torch.tensor(es, dtype=torch.float32, device=dev)
                grow_mask[bi] = gm
                rng_cnt[bi] = v3p._u32_to_i32(rc)

        # 4) Plasticity
        if eff_plastic:
            p_nuc = _reduce_pnuc_tree_torch(pi_nuc4[:, :nm, :], p_tis_next[:, :nm], inv_pi_sum)
            g0 = 0.5 * (p_tis_next[:, nm + 4] + p_tis_next[:, nm + 5])
            g1 = 0.5 * (p_tis_next[:, nm + 6] + p_tis_next[:, nm + 7])
            if zero_semi:
                p_nuc = torch.zeros_like(p_nuc)
            if zero_glob:
                g0 = torch.zeros_like(g0)
                g1 = torch.zeros_like(g1)
            if g0_trace is not None:
                g0_trace[:, step_i] = g0
                g1_trace[:, step_i] = g1
                pnuc_trace[:, step_i] = p_nuc

            m_semi = (
                pi_nuc4[..., 0] * p_nuc[:, 0:1] + pi_nuc4[..., 1] * p_nuc[:, 1:2]
            ) + (
                pi_nuc4[..., 2] * p_nuc[:, 2:3] + pi_nuc4[..., 3] * p_nuc[:, 3:4]
            )
            t12a = W_a[..., 1] * h_next[:, :, None] + W_a[..., 2] * dh[:, :, None]
            t45a = W_a[..., 4] * g0[:, None, None] + W_a[..., 5] * g1[:, None, None]
            pre_inv_a = (t12a + (W_a[..., 3] * m_semi[:, :, None] + t45a)) + (b_a + beta_node)

            t12b = W_b[..., 1] * h_next[:, :, None] + W_b[..., 2] * dh[:, :, None]
            t45b = W_b[..., 4] * g0[:, None, None] + W_b[..., 5] * g1[:, None, None]
            pre_inv_b = (t12b + (W_b[..., 3] * m_semi[:, :, None] + t45b)) + b_b

            for r in range(k_in):
                pk_r = nb_cur[:, :, r]
                src_r = (pk_r & 0xFFF).to(torch.long)
                inh_r = (pk_r & (1 << 18)) != 0
                pi_r = torch.gather(p_in, 1, src_r)
                v0 = torch.where(inh_r, -pi_r, pi_r)
                er = e[:, :, r]
                wr = W[:, :, r]

                pea = (W_a[..., 0] * v0[:, :, None] + W_a[..., 6] * er[:, :, None]) + W_a[..., 7] * wr[:, :, None]
                peb = (W_b[..., 0] * v0[:, :, None] + W_b[..., 6] * er[:, :, None]) + W_b[..., 7] * wr[:, :, None]
                q = torch.tanh(pre_inv_a + pea) * torch.tanh(pre_inv_b + peb)

                pf0 = ((W_f[..., 0, 0] * q[..., 0] + W_f[..., 0, 1] * q[..., 1]) + (W_f[..., 0, 2] * q[..., 2] + W_f[..., 0, 3] * q[..., 3])) + b_fe[:, :, 0]
                pf1 = ((W_f[..., 1, 0] * q[..., 0] + W_f[..., 1, 1] * q[..., 1]) + (W_f[..., 1, 2] * q[..., 2] + W_f[..., 1, 3] * q[..., 3])) + b_fW[:, :, 0]
                f0 = torch.sigmoid(pf0)
                f1 = torch.sigmoid(pf1)

                pi0 = ((W_i[..., 0, 0] * q[..., 0] + W_i[..., 0, 1] * q[..., 1]) + (W_i[..., 0, 2] * q[..., 2] + W_i[..., 0, 3] * q[..., 3])) + b_i[..., 0]
                pi1 = ((W_i[..., 1, 0] * q[..., 0] + W_i[..., 1, 1] * q[..., 1]) + (W_i[..., 1, 2] * q[..., 2] + W_i[..., 1, 3] * q[..., 3])) + b_i[..., 1]
                i0 = torch.sigmoid(pi0)
                i1 = torch.sigmoid(pi1)

                ph0 = ((W_h[..., 0, 0] * q[..., 0] + W_h[..., 0, 1] * q[..., 1]) + (W_h[..., 0, 2] * q[..., 2] + W_h[..., 0, 3] * q[..., 3])) + b_h[..., 0]
                ph1 = ((W_h[..., 1, 0] * q[..., 0] + W_h[..., 1, 1] * q[..., 1]) + (W_h[..., 1, 2] * q[..., 2] + W_h[..., 1, 3] * q[..., 3])) + b_h[..., 1]
                s0 = torch.tanh(ph0)
                s1 = torch.tanh(ph1)

                e_upd = (f0 * er + i0 * s0).clamp(-1.0, 1.0)
                w_upd = (f1 * wr + i1 * s1).clamp(0.0, 1.0)

                if eff_rewire:
                    assert cand32_pk is not None and occ_mask is not None
                    u_rew = ((w_rew[..., 0] * q[..., 0] + w_rew[..., 1] * q[..., 1]) + (w_rew[..., 2] * q[..., 2] + w_rew[..., 3] * q[..., 3])) + b_rew
                    do_rew = upd_node_mask & (u_rew > 0.0)
                    if bool(do_rew.any().item()):
                        b_l, j_l = torch.nonzero(do_rew, as_tuple=True)
                        c_old = ((pk_r[b_l, j_l] >> 12) & 0x1F).to(torch.int64)
                        occ_v = occ_mask[b_l, j_l]
                        # Vectorized circular search k = 1..31
                        ks = torch.arange(1, 32, dtype=torch.int64, device=dev)[None, :]
                        c_cands = (c_old[:, None] + ks) & 31
                        is_free = ((occ_v[:, None] >> c_cands) & 1) == 0
                        first_idx = torch.argmax(is_free.to(torch.int64), dim=1)
                        c_new = c_cands[torch.arange(len(b_l), device=dev), first_idx]
                        occ_mask[b_l, j_l] = (occ_v & (~(1 << c_old))) | (1 << c_new)
                        cpk = cand32_pk[b_l, j_l, c_new]
                        nb_cur[b_l, j_l, r] = (cpk & 0xFFF) | (c_new.to(torch.int32) << 12) | (((cpk >> 12) & 0x1) << 18)
                        e_upd = torch.where(do_rew, 0.0, e_upd)
                        w_upd = torch.where(do_rew, 0.0, w_upd)
                        if return_live_stats:
                            rew_last_tick[b_l, j_l, r] = t

                e[:, :, r] = torch.where(upd_node_mask, e_upd, er)
                W[:, :, r] = torch.where(upd_node_mask, w_upd, wr)

                if return_live_stats and eff_rewire:
                    rtk = rew_last_tick[:, :, r]
                    is_now = rtk == t
                    rewire_cnt += is_now.to(torch.float32).sum(dim=1)
                    in_win = (rtk >= 0) & (~is_now) & ((t - rtk) <= 200)
                    turned = in_win & (W[:, :, r] > 0.0)
                    rewire_to_active += turned.to(torch.float32).sum(dim=1)
                    rew_last_tick[:, :, r] = torch.where(
                        turned | ((rtk >= 0) & (~is_now) & ((t - rtk) > 200)),
                        -1,
                        rtk,
                    )
        else:
            if g0_trace is not None:
                g0_trace[:, step_i] = 0.0
                g1_trace[:, step_i] = 0.0
                pnuc_trace[:, step_i] = 0.0

        if return_live_stats:
            pos_edge_sum += (W > 0.0).to(torch.float32).sum(dim=(1, 2))
            sil_edge_sum += (W == 0.0).to(torch.float32).sum(dim=(1, 2))

        if zero_h_fog and (not no_fog):
            hit_fog_next = ((t + 1 + phi_fog) % 120) == 80
            if bool(hit_fog_next.any().item()):
                m_fog = torch.ones((n_tis,), dtype=torch.bool, device=dev)
                m_fog[nm : nm + A_PORTS] = False
                mask2 = hit_fog_next[:, None] & m_fog[None, :]
                u = torch.where(mask2, 0.0, u)
                h = torch.where(mask2, 0.0, h)
                p_src[:, P_DIM:] = torch.where(mask2, 0.0, p_src[:, P_DIM:])

    denom_t = float(max(1, t_end))
    out: dict[str, Any] = {
        "j_life": r_sum / denom_t,
        "patches_depleted": resp_cnt,
        "backend": "torch",
    }
    if rew_trace is not None:
        out["rew_trace"] = rew_trace
    if intero_trace is not None:
        out["intero_trace"] = intero_trace
    if g0_trace is not None:
        out["g0_trace"] = g0_trace
        out["g1_trace"] = g1_trace
        out["p_nuc_trace"] = pnuc_trace
    if return_final_state:
        fs: dict[str, Any] = {
            "u": u,
            "h": h,
            "p": p_src,
            "e": e,
            "W": W,
            "nb_pk": nb_cur,
            "pond_state": {
                "x": x, "y": y, "vx": vx, "vy": vy, "th": th, "om": om,
                "last_food": last_food, "last_poison": last_poison,
                "cx": cx, "cy": cy, "E": E,
                "grow_mask": grow_mask, "rng_cnt": rng_cnt, "t_done": t_end,
            },
        }
        if return_live_stats and eff_rewire:
            fs["rew_last_tick"] = rew_last_tick
        out["final_state"] = fs
    if return_live_stats:
        denom_tn = float(max(1, run_ticks * nm))
        denom_et = float(max(1, run_ticks * n_tis * k_in))
        denom_h99 = float(max(1, hi99_ticks))
        out["live_stats"] = {
            "alive_frac": ever_active.to(torch.float32).mean(dim=1),
            "firing_density": fire_cnt.sum(dim=1) / denom_tn,
            "always_1_frac": ((hi99_cnt / denom_h99) > 0.95).to(torch.float32).mean(dim=1),
            "sat_frac": sat_cnt.sum(dim=1) / denom_tn,
            "neg_neg_frac": nn_pair_cnt / act_pair_cnt.clamp_min(1.0),
            "dw_active_frac": ((W - w_ref_init).abs() > 1e-4).to(torch.float32).mean(dim=(1, 2)),
            "mot_dead_port_frac": (mot_max_abs <= 1e-4).to(torch.float32).mean(dim=1),
            "mot_alive_frac": (mot_max_abs.amax(dim=1) > 1e-4).to(torch.float32),
            "rewire_cnt": rewire_cnt,
            "rewire_to_active": rewire_to_active,
            "rewire_to_active_rate": torch.where(rewire_cnt > 0.0, rewire_to_active / rewire_cnt.clamp_min(1.0), torch.zeros_like(rewire_cnt)),
            "active_pos": pos_edge_sum / denom_et,
            "silent_zero": sil_edge_sum / denom_et,
            "final_active_pos": (W > 0.0).to(torch.float32).mean(dim=(1, 2)),
            "final_silent_zero": (W == 0.0).to(torch.float32).mean(dim=(1, 2)),
        }
    return out


def _make_synthetic_v5_problem(
    *,
    B: int = 4,
    n_mid: int = 192,
    T: int = 96,
    body_mode: int = BODY_JELLY,
    act_mode: int = ACT_BITANH,
    rewire_mode: bool = True,
    seed: int = 20261216,
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Generate a complete self-contained V5 synthetic test problem (for standalone CUDA parity & bench)."""
    from types import SimpleNamespace

    dev = torch.device(device)
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    n_tis = int(n_mid) + N_OUT
    n_src = P_DIM + n_tis

    # Simple synthetic PondV5Batch (identity sens_perm / inv_mot_perm)
    ang = torch.rand((B,), generator=g) * (2.0 * math.pi) - math.pi
    r_m = 0.64 + 0.10 * torch.rand((B, N_BLOBS), generator=g)
    a_m = torch.rand((B, N_BLOBS), generator=g) * (2.0 * math.pi)
    init_cx = (r_m * torch.cos(a_m)).to(torch.float32)
    init_cy = (r_m * torch.sin(a_m)).to(torch.float32)
    # Place blob 0 close to origin with low E so respawn triggers reliably during rollout
    init_cx[0, 0] = 0.0
    init_cy[0, 0] = 0.0
    init_E = torch.ones((B, N_BLOBS), dtype=torch.float32)
    init_E[0, 0] = 0.152
    s2_b = torch.tensor([0, 2400, 4800, 5040, 5320, 5640, 6000, 6240, 6520, 6840, 7200], dtype=torch.int32)
    pb = SimpleNamespace(
        body_mode=int(body_mode),
        total_ticks=int(T),
        init_cx=init_cx.to(dev),
        init_cy=init_cy.to(dev),
        init_E=init_E.to(dev),
        cos_th_w=torch.cos(ang).to(dev),
        sin_th_w=torch.sin(ang).to(dev),
        cos_psi_w=torch.cos(ang).to(dev),
        sin_psi_w=torch.sin(ang).to(dev),
        init_theta=ang.to(dev),
        s0_val=torch.tensor([1.0 if i % 2 == 0 else -1.0 for i in range(B)], dtype=torch.float32, device=dev),
        phi_fog=torch.randint(0, 40, (B,), generator=g, dtype=torch.int32).to(dev),
        world_seed=torch.arange(5101, 5101 + B, dtype=torch.int32, device=dev),
        inv_mot_perm=torch.arange(A_PORTS, dtype=torch.int32, device=dev)[None, :].expand(B, A_PORTS).contiguous(),
        sens_perm=torch.arange(P_DIM, dtype=torch.int32, device=dev)[None, :].expand(B, P_DIM).contiguous(),
        s2_bounds=s2_b[None, :].expand(B, 11).contiguous().to(dev),
    )

    pos = (torch.rand((B, n_src, 3), generator=g, dtype=torch.float32) * 0.96 + 0.02).to(dev)
    z_emb = torch.tanh(torch.randn((B, n_src, 3), generator=g, dtype=torch.float32)).to(dev)
    node_type = (torch.rand((B, n_tis), generator=g) < 0.40).to(device=dev, dtype=torch.int32)
    edge_kind_src = torch.zeros((B, n_src), dtype=torch.int32, device=dev)
    edge_kind_src[:, P_DIM:] = node_type
    gd = torch.full((B,), 1.0, dtype=torch.float32, device=dev)
    w1 = (torch.randn((B, 5, 10), generator=g, dtype=torch.float32) * 0.3).to(dev)
    b1 = (torch.randn((B, 5), generator=g, dtype=torch.float32) * 0.1).to(dev)
    w2a = (torch.randn((B, 5), generator=g, dtype=torch.float32) * 0.2).to(dev)
    w2mu = (torch.randn((B, 5), generator=g, dtype=torch.float32) * 0.2).to(dev)
    b2 = (torch.randn((B, 2), generator=g, dtype=torch.float32) * 0.05).to(dev)

    nb_pk, cand32_pk, mu0 = run_v5_develop_wire_cuda(
        pos, z_emb, gd, w1, b1, w2a, w2mu, b2, edge_kind_src, n_mid=n_mid
    )
    W0 = (torch.tanh((mu0 * 0.35 + (0.25 * torch.randn((B, n_tis, K_IN), generator=g, dtype=torch.float32)).to(dev)).abs()) * 0.65).to(torch.float32)

    lam_u = torch.full((B, n_tis, 1), 0.62, dtype=torch.float32, device=dev)
    sw_val = 0.50 if act_mode == ACT_BITANH else (0.85 if act_mode == ACT_POSTANH else 1.40)
    s_W = torch.full((B, n_tis, 1), sw_val, dtype=torch.float32, device=dev)
    b_fe = torch.full((B, n_tis, 1), 1.5, dtype=torch.float32, device=dev)
    b_fW = torch.full((B, n_tis, 1), 2.2, dtype=torch.float32, device=dev)
    n_dyn4 = torch.cat([lam_u, s_W, b_fe, b_fW], dim=-1).contiguous()
    n_film4 = (torch.randn((B, n_tis, 4), generator=g, dtype=torch.float32) * 0.2).to(dev)
    pi_raw = (torch.rand((B, n_tis, 4), generator=g, dtype=torch.float32) * 0.22 + 0.01).to(dev)
    pi_nuc4 = pi_raw / pi_raw.sum(dim=-1, keepdim=True).clamp_min(1.0)
    inv_pi_sum = pi_nuc4[:, :n_mid, :].sum(dim=1).clamp_min(1e-6).reciprocal().contiguous()

    plast_cpu = torch.randn((B, 2, PLAST_DIM), generator=g, dtype=torch.float32) * 0.35
    plast_cpu[:, 1, :] *= -0.8
    plast_cpu[:, :, 32:36] = 0.15 * torch.randn((B, 2, 4), generator=g, dtype=torch.float32)
    plast_cpu[:, :, 68:72] = 0.15 * torch.randn((B, 2, 4), generator=g, dtype=torch.float32)
    plast_cpu[:, :, 88] = -1.2
    plast_cpu[:, :, 89] = -1.5
    plast_cpu[:, :, 98] = 0.08
    plast_cpu[:, :, 99] = 0.12
    plast_cpu[:, :, 100:104] = 0.45 * torch.randn((B, 2, 4), generator=g, dtype=torch.float32)
    # Bias b_rew around -0.10 on rewire arms so rewiring activates reliably during short parity tests
    plast_cpu[:, :, 104] = -0.10 if rewire_mode else -1.5
    plast_w = plast_cpu.to(dev)
    g_lam_pre = torch.full((B,), 0.35, dtype=torch.float32, device=dev)

    return {
        "pond_batch": pb,
        "nb_pk": nb_pk,
        "cand32_pk": cand32_pk,
        "node_type": node_type,
        "W_init": W0,
        "n_dyn4": n_dyn4,
        "n_film4": n_film4,
        "pi_nuc4": pi_nuc4,
        "inv_pi_sum": inv_pi_sum,
        "plast_w": plast_w,
        "g_lam_pre": g_lam_pre,
        "n_mid": int(n_mid),
        "body_mode": int(body_mode),
        "act_mode": int(act_mode),
        "rewire_mode": bool(rewire_mode),
    }


def verify_v5_cuda_parity(
    *,
    device: torch.device | str = "cuda",
    n_mid: int = 192,
    n_ticks: int = 96,
    gpu_profile: str = "auto",
    verbose: bool = True,
) -> dict[str, Any]:
    """Verify V5 CUDA kernels: 0 B spill across all 148 kernels, `v5_develop_wire_fused` parity,
    all 12 arm variants (`2 body x 3 act x {static, rewire}`), chunk continuation (`== 0.0`),
    multi-scale (`192/384/768/1152`), and all V5 ablations (`< 1e-5`).
    """
    enforce_pure_fp32()
    dev = torch.device(device)
    assert dev.type == "cuda" and torch.cuda.is_available(), "verify_v5_cuda_parity requires CUDA"
    t0 = time.perf_counter()

    # 1) Exhaustive 0 B spill probe across all 192 rollout combinations + 4 dev_wire = 196 checks
    probe_rep = probe_all_v5_kernels(n_mids=(192, 384, 768, 1152), gpu_profile=gpu_profile, device=dev, verbose=verbose)
    assert probe_rep["all_zero_spill"], "Zero-spill gate failed"

    # 2) Exact `v5_develop_wire_fused` parity across all 4 scales
    g_dw = torch.Generator(device="cpu").manual_seed(20261216)
    atol_dw = 1e-5
    max_dw_mu_diff = 0.0
    for nm_dw in (192, 384, 768, 1152):
        b_dw = 2
        n_tis_dw = nm_dw + N_OUT
        n_src_dw = P_DIM + n_tis_dw
        pos_cpu = torch.rand((b_dw, n_src_dw, 3), generator=g_dw, dtype=torch.float32)
        z_cpu = torch.tanh(torch.randn((b_dw, n_src_dw, 3), generator=g_dw, dtype=torch.float32))
        gd_cpu = torch.full((b_dw,), 1.25, dtype=torch.float32)
        w1_cpu = torch.randn((b_dw, 5, 10), generator=g_dw, dtype=torch.float32) * 0.5
        b1_cpu = torch.randn((b_dw, 5), generator=g_dw, dtype=torch.float32) * 0.2
        w2a_cpu = torch.randn((b_dw, 5), generator=g_dw, dtype=torch.float32) * 0.3
        w2mu_cpu = torch.randn((b_dw, 5), generator=g_dw, dtype=torch.float32) * 0.3
        b2_cpu = torch.randn((b_dw, 2), generator=g_dw, dtype=torch.float32) * 0.1
        ek_cpu = torch.zeros((b_dw, n_src_dw), dtype=torch.int32)
        ek_cpu[:, P_DIM:] = (torch.rand((b_dw, n_tis_dw), generator=g_dw) < 0.35).to(torch.int32)

        ti_ar = torch.arange(n_tis_dw, dtype=torch.long)
        d_raw = pos_cpu[:, P_DIM:, None, :] - pos_cpu[:, None, :, :]
        d2_cpu = (d_raw[..., 0] * d_raw[..., 0] + d_raw[..., 1] * d_raw[..., 1]) + d_raw[..., 2] * d_raw[..., 2]
        d2_cpu[:, ti_ar, P_DIM + ti_ar] = float("inf")
        d2_cpu[:, nm_dw:, :P_DIM] = float("inf")  # Mask i < 20 for ALL j >= N_mid (motor + global)
        cand_src_ref = torch.argsort(d2_cpu, dim=-1, stable=True)[:, :, :K_CAND]
        c_ar = torch.arange(b_dw, dtype=torch.long)[:, None, None]
        cand_kind_ref = ek_cpu[c_ar[:, :, 0][..., None], cand_src_ref]
        cand32_ref = (cand_kind_ref << 12) | cand_src_ref.to(torch.int32)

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
        )
        hid = torch.tanh(torch.einsum("bnki,bhi->bnkh", e_cand, w1_cpu) + b1_cpu[:, None, None, :])
        da_ref = torch.einsum("bnkh,bh->bnk", hid, w2a_cpu) + b2_cpu[:, 0][:, None, None]
        dmu_ref = torch.einsum("bnkh,bh->bnk", hid, w2mu_cpu) + b2_cpu[:, 1][:, None, None]
        rb = torch.arange(K_CAND, dtype=torch.float32) * (1e-5 / float(K_CAND))
        sc_ref = -gd_cpu[:, None, None] * d_tilde + da_ref - rb[None, None, :]
        _, sel_ref = torch.topk(sc_ref, K_IN, dim=-1, largest=True, sorted=True)
        win_src_ref = torch.gather(cand_src_ref, 2, sel_ref).to(torch.int32)
        win_kind_ref = torch.gather(cand_kind_ref, 2, sel_ref).to(torch.int32)
        nb_ref = (win_kind_ref << 18) | (sel_ref.to(torch.int32) << 12) | win_src_ref
        mu_ref = torch.gather(dmu_ref, 2, sel_ref)

        nb_cu, c32_cu, mu_cu = run_v5_develop_wire_cuda(
            pos_cpu.to(dev), z_cpu.to(dev), gd_cpu.to(dev),
            w1_cpu.to(dev), b1_cpu.to(dev), w2a_cpu.to(dev), w2mu_cpu.to(dev), b2_cpu.to(dev),
            ek_cpu.to(dev), n_mid=nm_dw,
        )
        assert torch.equal(c32_cu.cpu(), cand32_ref), f"cand32_pk mismatch at n_mid={nm_dw}"
        assert torch.equal(nb_cu.cpu(), nb_ref), f"nb_pk mismatch at n_mid={nm_dw}"
        mu_d = float((mu_cu.cpu() - mu_ref).abs().max().item())
        assert mu_d < atol_dw, f"dev_wire mu diff={mu_d:.3e} at n_mid={nm_dw}"
        max_dw_mu_diff = max(max_dw_mu_diff, mu_d)

    # 3) Standalone pure-FP32 PyTorch reference vs On-Chip CUDA parity
    ref_source = "standalone_ref"

    # 4) 12-arm parity (`2 body x 3 act x {static, rewire}`) + chunk continuation (`== 0.0`)
    max_pos_diff = 0.0
    max_rew_diff = 0.0
    max_w_diff = 0.0
    max_e_diff = 0.0
    max_chunk_diff = 0.0
    max_mod_diff = 0.0
    arm_reports: dict[str, dict[str, float]] = {}

    for bm_name, bm_id in BODY_MAP.items():
        for am_name, am_id in ACT_MAP.items():
            for rw_name, rw_id in WIRE_MAP.items():
                arm_name = f"v5_{bm_name}_{am_name}_{rw_name}"
                prob = _make_synthetic_v5_problem(
                    B=4, n_mid=n_mid, T=n_ticks, body_mode=bm_id, act_mode=am_id,
                    rewire_mode=bool(rw_id), seed=1000 + bm_id * 31 + am_id * 7 + rw_id, device=dev,
                )
                r_pt = _run_v5_rollout_torch_standalone_ref(
                    **prob, total_ticks=n_ticks, plastic=True,
                    return_rew_trace=True, return_intero_trace=True, return_mod_trace=True,
                    return_final_state=True, return_live_stats=True,
                )
                r_cu = run_v5_rollout_cuda(
                    **prob, total_ticks=n_ticks, plastic=True,
                    return_rew_trace=True, return_intero_trace=True, return_mod_trace=True,
                    return_final_state=True, return_live_stats=True, gpu_profile=gpu_profile,
                )

                fs_pt, fs_cu = r_pt["final_state"], r_cu["final_state"]
                ps_pt, ps_cu = fs_pt["pond_state"], fs_cu["pond_state"]
                d_pos = max(
                    float((ps_pt["x"] - ps_cu["x"]).abs().max().item()),
                    float((ps_pt["y"] - ps_cu["y"]).abs().max().item()),
                )
                d_rew = float((r_pt["rew_trace"] - r_cu["rew_trace"]).abs().max().item())
                d_w = float((fs_pt["W"] - fs_cu["W"]).abs().max().item())
                d_e = float((fs_pt["e"] - fs_cu["e"]).abs().max().item())
                d_int = float((r_pt["intero_trace"] - r_cu["intero_trace"]).abs().max().item())
                d_mod = max(
                    float((r_pt["g0_trace"] - r_cu["g0_trace"]).abs().max().item()),
                    float((r_pt["g1_trace"] - r_cu["g1_trace"]).abs().max().item()),
                    float((r_pt["p_nuc_trace"] - r_cu["p_nuc_trace"]).abs().max().item()),
                )
                d_live = max(
                    float((r_pt["live_stats"][lk] - r_cu["live_stats"][lk]).abs().max().item())
                    for lk in r_pt["live_stats"]
                )
                assert torch.equal(fs_pt["nb_pk"], fs_cu["nb_pk"]), f"nb_pk mismatch on {arm_name}"
                if rw_id:
                    assert float(r_cu["live_stats"]["rewire_cnt"].sum().item()) > 0.0, (
                        f"Expected active rewiring (>0) on {arm_name}"
                    )

                # Chunk continuation invariance (`chunk_state_diff == 0.0`)
                k_half = n_ticks // 2
                c1 = run_v5_rollout_cuda(
                    **prob, total_ticks=k_half, plastic=True,
                    return_final_state=True, return_live_stats=True, gpu_profile=gpu_profile,
                )
                c2 = run_v5_rollout_cuda(
                    **prob, total_ticks=n_ticks - k_half, plastic=True,
                    init_state=c1["final_state"], return_final_state=True, return_live_stats=True,
                    gpu_profile=gpu_profile,
                )
                d_chk = max(
                    float((c2["j_life"] - r_cu["j_life"]).abs().max().item()),
                    float((c2["final_state"]["W"] - fs_cu["W"]).abs().max().item()),
                    float((c2["final_state"]["e"] - fs_cu["e"]).abs().max().item()),
                    float((c2["final_state"]["pond_state"]["x"] - ps_cu["x"]).abs().max().item()),
                    float((c2["final_state"]["pond_state"]["last_food"] - ps_cu["last_food"]).abs().max().item()),
                    float((c2["final_state"]["pond_state"]["last_poison"] - ps_cu["last_poison"]).abs().max().item()),
                    float((c2["final_state"]["nb_pk"] - fs_cu["nb_pk"]).abs().max().item()),
                )

                assert d_pos < 1e-5, f"PARITY FAIL {arm_name}: pos={d_pos}"
                assert d_rew < 1e-5, f"PARITY FAIL {arm_name}: rew={d_rew}"
                assert d_w < 1e-5, f"PARITY FAIL {arm_name}: W={d_w}"
                assert d_e < 1e-5, f"PARITY FAIL {arm_name}: e={d_e}"
                assert d_int < 1e-5, f"PARITY FAIL {arm_name}: intero={d_int}"
                assert d_mod < 1e-5, f"PARITY FAIL {arm_name}: mod={d_mod}"
                assert d_live < 1e-5, f"PARITY FAIL {arm_name}: live={d_live}"
                assert d_chk == 0.0, f"CHUNK FAIL {arm_name}: chk={d_chk}"

                max_pos_diff = max(max_pos_diff, d_pos)
                max_rew_diff = max(max_rew_diff, d_rew)
                max_w_diff = max(max_w_diff, d_w)
                max_e_diff = max(max_e_diff, d_e)
                max_mod_diff = max(max_mod_diff, d_mod)
                max_chunk_diff = max(max_chunk_diff, d_chk)
                arm_reports[arm_name] = {
                    "pos_diff": d_pos, "rew_diff": d_rew, "w_diff": d_w,
                    "e_diff": d_e, "mod_diff": d_mod, "live_diff": d_live, "chunk_diff": d_chk,
                }
                if verbose:
                    print(
                        f"  [V5 PARITY {arm_name:24s}] pos={d_pos:.1e} rew={d_rew:.1e} "
                        f"W={d_w:.1e} e={d_e:.1e} mod={d_mod:.1e} live={d_live:.1e} chk={d_chk:.1e}",
                        flush=True,
                    )

    # 5) Multi-scale parity across {192, 384, 768, 1152} (tests REG_MODE=1, 2, 0!)
    scale_max_diff = 0.0
    for nm_sc in (192, 384, 768, 1152):
        prob_sc = _make_synthetic_v5_problem(
            B=2, n_mid=nm_sc, T=40, body_mode=BODY_FISH, act_mode=ACT_LIF,
            rewire_mode=True, seed=3300 + nm_sc, device=dev,
        )
        rp_sc = _run_v5_rollout_torch_standalone_ref(
            **prob_sc, total_ticks=40, plastic=True, return_rew_trace=True, return_mod_trace=True, return_final_state=True,
        )
        rc_sc = run_v5_rollout_cuda(
            **prob_sc, total_ticks=40, plastic=True, return_rew_trace=True, return_mod_trace=True,
            return_final_state=True, chunk_trials=17, gpu_profile=gpu_profile,
        )
        d_sc = max(
            float((rp_sc["rew_trace"] - rc_sc["rew_trace"]).abs().max().item()),
            float((rp_sc["final_state"]["W"] - rc_sc["final_state"]["W"]).abs().max().item()),
            float((rp_sc["final_state"]["e"] - rc_sc["final_state"]["e"]).abs().max().item()),
            float((rp_sc["p_nuc_trace"] - rc_sc["p_nuc_trace"]).abs().max().item()),
        )
        assert torch.equal(rp_sc["final_state"]["nb_pk"], rc_sc["final_state"]["nb_pk"]), f"scale n={nm_sc} nb_pk mismatch"
        assert not torch.equal(prob_sc["nb_pk"], rc_sc["final_state"]["nb_pk"]), f"scale n={nm_sc} expected active rewiring"
        assert d_sc < 1e-5, f"Multi-scale parity FAIL n_mid={nm_sc}: diff={d_sc}"
        scale_max_diff = max(scale_max_diff, d_sc)

    # 6) Exhaustive ablation switches parity (including omit_intero, shuf_intero, zero_glob, zero_semi, no_rewire, zero_h_fog, lesion_mask)
    abl_max_diff = 0.0
    rng_ab = torch.Generator(device="cpu").manual_seed(20261216)
    for am_id in (ACT_BITANH, ACT_LIF):
        prob_ab = _make_synthetic_v5_problem(
            B=4, n_mid=n_mid, T=n_ticks, body_mode=BODY_FISH, act_mode=am_id,
            rewire_mode=True, seed=700 + am_id, device=dev,
        )
        shuf_ext = torch.rand((4, n_ticks, 4), generator=rng_ab, dtype=torch.float32).to(dev) * 0.3
        les_m = (torch.rand((4, n_mid), generator=rng_ab) < 0.25).to(dev)
        for sw_kw in (
            dict(plastic=False),
            dict(omit_sens=True),
            dict(omit_ctx=True),
            dict(omit_intero=True),
            dict(no_fog=True),
            dict(zero_h_fog=True),
            dict(freeze_mid_plast=True),
            dict(ablate_inhib=True),
            dict(zero_glob=True),
            dict(zero_semi=True),
            dict(no_rewire=True),
            dict(shuf_intero_ext=shuf_ext),
            dict(lesion_mask=les_m),
        ):
            rp = _run_v5_rollout_torch_standalone_ref(
                **prob_ab, total_ticks=n_ticks, return_rew_trace=True, return_final_state=True, **sw_kw
            )
            rc = run_v5_rollout_cuda(
                **prob_ab, total_ticks=n_ticks, return_rew_trace=True, return_final_state=True,
                gpu_profile=gpu_profile, **sw_kw
            )
            d_ab = max(
                float((rp["rew_trace"] - rc["rew_trace"]).abs().max().item()),
                float((rp["final_state"]["W"] - rc["final_state"]["W"]).abs().max().item()),
                float((rp["final_state"]["e"] - rc["final_state"]["e"]).abs().max().item()),
                float((rp["final_state"]["pond_state"]["x"] - rc["final_state"]["pond_state"]["x"]).abs().max().item()),
            )
            assert torch.equal(rp["final_state"]["nb_pk"], rc["final_state"]["nb_pk"]), f"abl {sw_kw.keys()} nb_pk mismatch"
            assert d_ab < 1e-5, f"Ablation parity FAIL ({list(sw_kw.keys())}): diff={d_ab}"
            abl_max_diff = max(abl_max_diff, d_ab)

    return {
        "passed": True,
        "ref_source": ref_source,
        "n_arms": 12,
        "dev_wire_mu_diff": max_dw_mu_diff,
        "max_pos_diff": max_pos_diff,
        "max_rew_diff": max_rew_diff,
        "max_W_diff": max_w_diff,
        "max_e_diff": max_e_diff,
        "max_mod_diff": max_mod_diff,
        "scale_max_diff": scale_max_diff,
        "max_ablation_diff": abl_max_diff,
        "chunk_state_diff": max_chunk_diff,
        "max_diff": max(max_dw_mu_diff, max_pos_diff, max_rew_diff, max_w_diff, max_e_diff, max_mod_diff, scale_max_diff, abl_max_diff),
        "wall_sec": round(time.perf_counter() - t0, 2),
        "arms": arm_reports,
        "probe_summary": {k: v for k, v in probe_rep.items() if k not in ("rollout_variants", "dev_wire_attrs")},
    }


def benchmark_v5_throughput(
    *,
    device: torch.device | str = "cuda",
    b_size: int = 768,
    n_mid: int = DEFAULT_N_MID,
    n_ticks: int = 240,
    body_mode: int | str = BODY_JELLY,
    act_mode: int | str = ACT_BITANH,
    rewire_mode: bool | int | str = True,
    plastic: bool = True,
    no_abl: bool = True,
    chunk_trials: int = 0,
    gpu_profile: str = "auto",
) -> dict[str, Any]:
    """Measure warm-state V5 GPU rollout throughput & project `sec/gen` on current GPU and RTX 4090."""
    enforce_pure_fp32()
    dev = torch.device(device)
    bm = normalize_body_mode(body_mode)
    am = normalize_act_mode(act_mode)
    rw = normalize_rewire_mode(rewire_mode)
    prob = _make_synthetic_v5_problem(
        B=b_size, n_mid=n_mid, T=n_ticks, body_mode=bm, act_mode=am, rewire_mode=rw, seed=4242, device=dev,
    )

    for _ in range(2):
        run_v5_rollout_cuda(
            **prob, plastic=bool(plastic), total_ticks=n_ticks,
            chunk_trials=(chunk_trials if chunk_trials > 0 else None), gpu_profile=gpu_profile,
        )
    torch.cuda.synchronize(dev)

    n_reps = 5
    stream = torch.cuda.current_stream(dev)
    rep_times_ms: list[float] = []
    for _ in range(n_reps):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record(stream)
        run_v5_rollout_cuda(
            **prob, plastic=bool(plastic), total_ticks=n_ticks,
            chunk_trials=(chunk_trials if chunk_trials > 0 else None), gpu_profile=gpu_profile,
        )
        ev1.record(stream)
        torch.cuda.synchronize(dev)
        rep_times_ms.append(float(ev0.elapsed_time(ev1)))
    rep_times_ms.sort()
    wall_s = (rep_times_ms[n_reps // 2]) / 1000.0

    attrs = probe_v5_kernel_attrs(
        n_mid=n_mid, body_mode=bm, act_mode=am, rewire_mode=rw,
        plastic=bool(plastic), no_abl=bool(no_abl), gpu_profile=gpu_profile, device=dev,
    )
    props = torch.cuda.get_device_properties(0 if dev.index is None else int(dev.index))
    sm_cnt = max(1, int(props.multi_processor_count))
    # 192 pop * 4 dev = 768 organisms/gen; 2*768 = 1536 organisms per DE gen (2 waves of 768)
    b_per_gen = 1536
    waves_per_gen = float(b_per_gen) / float(b_size)
    rollout_7200_s = wall_s * (float(T_TOTAL) / float(n_ticks)) * waves_per_gen
    est_s_cur = rollout_7200_s * 1.12
    sm_scale_4090 = 1.0 if ("4090" in str(props.name).lower() and sm_cnt == 128) else (float(sm_cnt) / 128.0)
    est_s_4090 = est_s_cur * sm_scale_4090
    gpu_h_4090 = (est_s_4090 * 2560.0 * 12.0) / 3600.0

    return {
        "gpu": str(props.name),
        "sm_count": sm_cnt,
        "b_size": int(b_size),
        "n_mid": int(n_mid),
        "n_ticks": int(n_ticks),
        "body_mode": bm,
        "act_mode": am,
        "rewire_mode": bool(rw),
        "wall_s": round(wall_s, 5),
        "est_s_per_gen_current_gpu": round(est_s_cur, 3),
        "est_s_per_gen_4090": round(est_s_4090, 3),
        "proj_12x2560_gpu_hours_4090": round(gpu_h_4090, 2),
        "proj_12x2560_wall_hours_2x4090": round(gpu_h_4090 / 2.0, 2),
        "attrs": attrs,
    }


__all__ = [
    "_KERNEL_VERSION_TAG",
    "_DEV_WIRE_VERSION_TAG",
    "P_DIM",
    "A_PORTS",
    "G_GLOB",
    "N_OUT",
    "K_IN",
    "K_CAND",
    "N_BLOBS",
    "T_TOTAL",
    "SEASON_LEN",
    "FOG_PERIOD",
    "TYPE_EXC",
    "TYPE_INHIB",
    "N_CELL_TYPES",
    "PLAST_DIM",
    "DEFAULT_N_MID",
    "DEV_WIRE_MAX_N_SRC",
    "BODY_JELLY",
    "BODY_FISH",
    "BODY_MAP",
    "ACT_BITANH",
    "ACT_POSTANH",
    "ACT_LIF",
    "ACT_MAP",
    "WIRE_STATIC",
    "WIRE_REWIRE",
    "WIRE_MAP",
    "ABL_OMIT_SENS",
    "ABL_OMIT_CTX",
    "ABL_NO_FOG",
    "ABL_ZERO_H_FOG",
    "ABL_FREEZE_MID_PLAST",
    "ABL_INHIB",
    "ABL_OMIT_INTERO",
    "ABL_ZERO_GLOB",
    "ABL_ZERO_SEMI",
    "ALL_V5_GPU_PROFILES",
    "enforce_pure_fp32",
    "normalize_body_mode",
    "normalize_act_mode",
    "normalize_rewire_mode",
    "v5_detect_gpu_profile",
    "resolve_v5_gpu_profile",
    "get_v5_gpu_profile_info",
    "suggest_v5_chunk_trials",
    "suggest_v5_max_eval_b",
    "build_v5_dev_wire_cuda_source",
    "build_v5_cuda_source",
    "get_v5_dev_wire_attrs",
    "probe_v5_dev_wire_attrs",
    "probe_v5_kernel_attrs",
    "get_v5_kernel_attrs",
    "probe_all_v5_kernels",
    "run_v5_develop_wire_cuda",
    "run_v5_rollout_cuda",
    "verify_v5_cuda_parity",
    "benchmark_v5_throughput",
]


if __name__ == "__main__":
    rep = verify_v5_cuda_parity(verbose=True)
    for k_name, a in sorted(probe_all_v5_kernels(verbose=False)["rollout_variants"].items()):
        if k_name.startswith("n768_") and k_name.endswith("_pl1_na1"):
            print(
                f"  {k_name:36s}: rm={a['reg_mode']} bt={a['block_threads']:4d} "
                f"regs={a['num_regs']:2d} spill={a['local_spill_bytes']}B "
                f"smem={a['shared_bytes']:5d}B blk/sm={a['active_blks_per_sm']}"
            )
    b_res = benchmark_v5_throughput()
    print(f"Benchmark n768 rewire: {b_res}")
