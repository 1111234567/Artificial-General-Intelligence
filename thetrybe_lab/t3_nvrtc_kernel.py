"""Pure-FP32 NVRTC CUDA kernel & Colab G4 (RTX PRO 6000 / sm_120) backend for T3.

Bit-faithful IEEE-754 FP32 implementation of `t3_slow_vortex.run_t3_rollout`:
  - Strict pure FP32 (`allow_tf32=False`, `--fmad=false`, zero `--use_fast_math`, IEEE `tanhf`/`expf`/`logf`/`rsqrtf`).
  - LPT-sorted single-launch block-per-organism rollout on Linux/Colab (zero per-trial host sync) and
    WDDM-2s-safe adaptive chunking on Windows (`win32`).
  - Deduplicated L2-resident geometry (`syn_u4_mL`, `syn_u4_aL`, `pos_tis_u`) indexed by `geom_id_b[b]`.
  - Auto-selected register/SMEM tiling with zero local spill guard (`local_spill_bytes == 0`).
  - Hardware-aware multi-seed concurrency advice (`3` concurrent seeds on 188-SM PRO 6000, `2` on A100/L4, `1` on 4060 Ti/T4).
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

import numpy as np
import torch

_LAB_DIR = Path(__file__).resolve().parent
if str(_LAB_DIR) not in sys.path:
    sys.path.insert(0, str(_LAB_DIR))


MAC_N: int = 8
MAC_CELLS: int = 512
PORT_DIM: int = 16
ACTION_DIM: int = 4

CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES: int = 1
CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES: int = 3
CU_FUNC_ATTRIBUTE_NUM_REGS: int = 4
CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: int = 8
CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT: int = 9
CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK: int = 8
CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: int = 97

ALL_T3_GPU_PROFILES: tuple[str, ...] = ("auto", "sm120", "4090", "a100", "l4", "4060ti", "t4", "generic")

_NVRTC_DLL: ctypes.CDLL | None = None
_CUDA_DLL: ctypes.CDLL | None = None
_NVRTC_NAME: str = "unknown"
_T3_KERNEL_CACHE: dict[tuple[Any, ...], tuple[ctypes.c_void_p, ctypes.c_void_p, dict[str, Any]]] = {}


# ---------------------------------------------------------------------------
# Pure-FP32 Controls & Hardware Profile Helpers
# ---------------------------------------------------------------------------

def enforce_pure_fp32() -> None:
    """Disable TF32 on CUDA matmul/cuDNN so PyTorch & CUDA follow IEEE-754 FP32."""
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = False


def resolve_t3_gpu_profile(gpu_profile: str = "auto", props: Any | None = None) -> str:
    """Resolve GPU profile (`sm120` for Colab G4 PRO 6000, `4090`, `a100`, `l4`, `4060ti`, `t4`, `generic`)."""
    req = str(gpu_profile).strip().lower()
    if req in ("sm120", "4090", "a100", "l4", "4060ti", "t4", "generic"):
        return req
    if req != "auto":
        raise ValueError(f"Unsupported gpu_profile={gpu_profile!r}; expected one of {ALL_T3_GPU_PROFILES}")
    if props is None:
        return "4060ti" if sys.platform == "win32" else "generic"

    maj = int(getattr(props, "major", 0))
    min_ = int(getattr(props, "minor", 0))
    sms = int(getattr(props, "multi_processor_count", 0))
    name = str(getattr(props, "name", "")).lower()

    if maj >= 12 or "pro 6000" in name or ("6000" in name and maj >= 10):
        return "sm120"
    if maj == 8 and min_ == 0:
        return "a100"
    if "4090" in name or (maj == 8 and min_ == 9 and sms >= 100):
        return "4090"
    if "l4" in name or (maj == 8 and min_ == 9 and sms >= 50):
        return "l4"
    if maj == 8 and min_ == 9:
        return "4060ti"
    if maj == 7 and min_ == 5:
        return "t4"
    if sms >= 120:
        return "sm120"
    return "generic"


def suggest_t3_chunk_trials(
    max_d_ticks: int,
    *,
    b_size: int,
    total_ticks: int,
    gpu_profile: str = "auto",
    platform: str | None = None,
    sm_count: int | None = None,
) -> int:
    """Return full-horizon single launch on Linux/Colab, or WDDM-safe chunk size on Windows."""
    tot = max(1, int(total_ticks))
    plat = sys.platform if platform is None else str(platform)
    if plat != "win32":
        return tot
    prof = resolve_t3_gpu_profile(gpu_profile, None) if gpu_profile != "auto" else "4060ti"
    if sm_count is not None:
        sms = int(sm_count)
    elif prof == "sm120":
        sms = 188
    elif prof == "4090":
        sms = 128
    elif prof == "l4":
        sms = 58
    else:
        sms = 34
    waves = max(1, math.ceil(max(1, int(b_size)) / max(1, sms)))
    d_m = max(1, int(max_d_ticks))
    return max(32, min(tot, 96_000 // max(1, waves * d_m)))


def recommended_parallel_seeds(
    props: Any | None = None,
    *,
    gpu_profile: str = "auto",
) -> int:
    """Recommend concurrent training seed count by SM count and VRAM capacity."""
    if props is None and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
    prof = resolve_t3_gpu_profile(gpu_profile, props)
    sms = int(getattr(props, "multi_processor_count", 0)) if props is not None else 0
    vram_gb = float(getattr(props, "total_memory", 0)) / float(1024 ** 3) if props is not None else 0.0

    if prof == "sm120" or sms >= 140 or vram_gb >= 64.0:
        return 3
    if prof in ("4090", "a100", "l4") or (sms >= 50 and vram_gb >= 20.0):
        return 2
    return 1


def query_max_shared_optin(nvcuda: Any, props: Any, dev_idx: int | None = None) -> int:
    """Query per-block opt-in shared memory limit, falling back to CUDA Driver API for PyTorch < 2.6."""
    optin = getattr(props, "shared_memory_per_block_optin", None)
    if optin is not None and int(optin) > 0:
        return int(optin)

    if nvcuda is not None and hasattr(nvcuda, "cuDeviceGetAttribute"):
        cu_dev = ctypes.c_int(-1)
        got_dev = False
        if hasattr(nvcuda, "cuCtxGetDevice"):
            if int(nvcuda.cuCtxGetDevice(ctypes.byref(cu_dev))) == 0 and int(cu_dev.value) >= 0:
                got_dev = True
        if (not got_dev) and hasattr(nvcuda, "cuDeviceGet"):
            ord_idx = int(
                torch.cuda.current_device()
                if (dev_idx is None and torch.cuda.is_available())
                else (0 if dev_idx is None else dev_idx)
            )
            if int(nvcuda.cuDeviceGet(ctypes.byref(cu_dev), ctypes.c_int(ord_idx))) == 0 and int(cu_dev.value) >= 0:
                got_dev = True
        if got_dev:
            val = ctypes.c_int(0)
            for attr in (
                CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
                CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK,
            ):
                if int(nvcuda.cuDeviceGetAttribute(ctypes.byref(val), ctypes.c_int(attr), cu_dev)) == 0 and int(val.value) > 0:
                    return int(val.value)
    return 49152


# ---------------------------------------------------------------------------
# Cross-Platform NVRTC + CUDA Driver Loader
# ---------------------------------------------------------------------------

def _init_nvrtc() -> tuple[ctypes.CDLL, ctypes.CDLL, str]:
    global _NVRTC_DLL, _CUDA_DLL, _NVRTC_NAME
    if _NVRTC_DLL is not None and _CUDA_DLL is not None:
        return _NVRTC_DLL, _CUDA_DLL, _NVRTC_NAME

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device is not available for T3 NVRTC backend.")
    torch.zeros(1, device="cuda").item()

    if sys.platform == "win32":
        lib_dir = Path(torch.__file__).parent / "lib"
        if hasattr(os, "add_dll_directory") and lib_dir.is_dir():
            os.add_dll_directory(str(lib_dir))
        nvrtc_cands = sorted(p for p in glob.glob(str(lib_dir / "nvrtc64_*.dll")) if ".alt." not in p)
        if not nvrtc_cands:
            raise RuntimeError(f"nvrtc64_*.dll not found in {lib_dir}")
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
    if hasattr(nvcuda, "cuCtxGetDevice"):
        nvcuda.cuCtxGetDevice.argtypes = [ctypes.POINTER(ctypes.c_int)]
        nvcuda.cuCtxGetDevice.restype = ctypes.c_int
    if hasattr(nvcuda, "cuDeviceGet"):
        nvcuda.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        nvcuda.cuDeviceGet.restype = ctypes.c_int
    if hasattr(nvcuda, "cuDeviceGetAttribute"):
        nvcuda.cuDeviceGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
        nvcuda.cuDeviceGetAttribute.restype = ctypes.c_int

    _NVRTC_DLL = nvrtc
    _CUDA_DLL = nvcuda
    _NVRTC_NAME = nvrtc_name
    return nvrtc, nvcuda, _NVRTC_NAME


# ---------------------------------------------------------------------------
# Exact Spectral Constants & Offline-Testable Butterfly Reference
# ---------------------------------------------------------------------------

_ISQ8: float = 1.0 / math.sqrt(8.0)
_C8_1: float = math.cos(math.pi / 8.0) * 0.5
_C8_3: float = math.sin(math.pi / 8.0) * 0.5
_C16_1: float = math.cos(math.pi / 16.0) * 0.5
_C16_3: float = math.cos(3.0 * math.pi / 16.0) * 0.5
_C16_5: float = math.cos(5.0 * math.pi / 16.0) * 0.5
_C16_7: float = math.cos(7.0 * math.pi / 16.0) * 0.5


def _spectral_tables_np() -> dict[str, np.ndarray]:
    n = MAC_N
    inv_h2 = float(n * n)
    lam_n = (4.0 * inv_h2 * (np.sin(math.pi * np.arange(n, dtype=np.float64) / (2.0 * n)) ** 2)).astype(np.float32)
    lam_d = (4.0 * inv_h2 * (np.sin(math.pi * np.arange(1, n, dtype=np.float64) / (2.0 * n)) ** 2)).astype(np.float32)
    dx_eig = (16.0 * np.sin(math.pi * np.arange(1, n, dtype=np.float64) / 16.0)).astype(np.float32)
    return {"lam_n": lam_n, "lam_d": lam_d, "dx_eig": dx_eig}


def _format_c_1d(arr: np.ndarray, name: str) -> str:
    vals = ", ".join(f"{float(x):.9e}f" for x in arr.reshape(-1))
    return f"__constant__ float {name}[{arr.size}] = {{{vals}}};"


def _py_dct2_fwd8(r: list[float]) -> list[float]:
    """Pure-Python exact counterpart of device `dct2_fwd8` (matches `q_dct2 @ r`)."""
    p0 = r[0] + r[7]
    p1 = r[1] + r[6]
    p2 = r[2] + r[5]
    p3 = r[3] + r[4]
    m0 = r[0] - r[7]
    m1 = r[1] - r[6]
    m2 = r[2] - r[5]
    m3 = r[3] - r[4]
    ep0 = p0 + p3
    ep1 = p1 + p2
    em0 = p0 - p3
    em1 = p1 - p2
    out = [0.0] * 8
    out[0] = (ep0 + ep1) * _ISQ8
    out[4] = (ep0 - ep1) * _ISQ8
    out[2] = _C8_1 * em0 + _C8_3 * em1
    out[6] = _C8_3 * em0 - _C8_1 * em1
    out[1] = _C16_1 * m0 + _C16_3 * m1 + _C16_5 * m2 + _C16_7 * m3
    out[3] = _C16_3 * m0 - _C16_7 * m1 - _C16_1 * m2 - _C16_5 * m3
    out[5] = _C16_5 * m0 - _C16_1 * m1 + _C16_7 * m2 + _C16_3 * m3
    out[7] = _C16_7 * m0 - _C16_5 * m1 + _C16_3 * m2 - _C16_1 * m3
    return out


def _py_dct2_inv8(r: list[float]) -> list[float]:
    """Pure-Python exact counterpart of device `dct2_inv8` (matches `q_dct2.T @ r`)."""
    ep0 = (r[0] + r[4]) * _ISQ8
    ep1 = (r[0] - r[4]) * _ISQ8
    em0 = _C8_1 * r[2] + _C8_3 * r[6]
    em1 = _C8_3 * r[2] - _C8_1 * r[6]
    p0 = ep0 + em0
    p3 = ep0 - em0
    p1 = ep1 + em1
    p2 = ep1 - em1
    r1, r3, r5, r7 = r[1], r[3], r[5], r[7]
    m0 = _C16_1 * r1 + _C16_3 * r3 + _C16_5 * r5 + _C16_7 * r7
    m1 = _C16_3 * r1 - _C16_7 * r3 - _C16_1 * r5 - _C16_5 * r7
    m2 = _C16_5 * r1 - _C16_1 * r3 + _C16_7 * r5 + _C16_3 * r7
    m3 = _C16_7 * r1 - _C16_5 * r3 + _C16_3 * r5 - _C16_1 * r7
    return [
        p0 + m0,
        p1 + m1,
        p2 + m2,
        p3 + m3,
        p3 - m3,
        p2 - m2,
        p1 - m1,
        p0 - m0,
    ]


def _py_dst1_sym8(r: list[float]) -> list[float]:
    """Pure-Python exact counterpart of device `dst1_sym8` (r[1..7] matches `q_dst1 @ r[1..7]`)."""
    p1 = r[1] + r[7]
    p2 = r[2] + r[6]
    p3 = r[3] + r[5]
    d1 = r[1] - r[7]
    d2 = r[2] - r[6]
    d3 = r[3] - r[5]
    x4 = r[4]
    t0 = _C8_3 * p1 + _C8_1 * p3
    t1 = _C8_1 * p1 - _C8_3 * p3
    sp = _ISQ8 * p2 + 0.5 * x4
    sm = _ISQ8 * p2 - 0.5 * x4
    ds = _ISQ8 * (d1 + d3)
    d2h = 0.5 * d2
    return [
        0.0,
        t0 + sp,
        ds + d2h,
        t1 + sm,
        0.5 * (d1 - d3),
        t1 - sm,
        ds - d2h,
        t0 - sp,
    ]


# ---------------------------------------------------------------------------
# CUDA Source Builder (Pure FP32, Dual-Role T3 Closed-Box 8x8x8)
# ---------------------------------------------------------------------------

def _t3_layout_candidates(n_mid: int, k_syn: int) -> list[tuple[int, int, int, int]]:
    """Return ordered `(tpn, reg_wek, block_threads, min_blks)` candidates for `(n_mid, k_syn)`."""
    if k_syn not in (8, 16, 32):
        raise ValueError(f"Unsupported k_syn={k_syn} for T3 CUDA kernel (expected 8, 16, or 32)")
    cands: list[tuple[int, int, int, int]] = []
    if k_syn in (32, 16):
        if (n_mid * 4) % 32 == 0 and n_mid * 4 <= 1024:
            cands.append((4, 1, max(256, n_mid * 4), 1))
        if (n_mid * 2) % 32 == 0 and n_mid * 2 <= 1024:
            cands.append((2, 1, max(256, n_mid * 2), 1))
            cands.append((2, 0, max(256, n_mid * 2), 2))
            cands.append((2, 0, max(256, n_mid * 2), 1))
        if n_mid % 32 == 0 and n_mid <= 1024:
            cands.append((1, 0, max(256, n_mid), 1))
    else:  # k_syn == 8
        if n_mid % 32 == 0 and n_mid <= 1024:
            # Prefer 2-block/SM register-resident layout (bt=256, 126 regs, 0B spill, ~1.25x faster on sm_89)
            cands.append((1, 1, max(256, n_mid), 2))
        if (n_mid * 2) % 32 == 0 and n_mid * 2 <= 1024:
            cands.append((2, 1, max(256, n_mid * 2), 1))
        if n_mid % 32 == 0 and n_mid <= 1024:
            cands.append((1, 0, max(256, n_mid), 2))
            cands.append((1, 0, max(256, n_mid), 1))
    if not cands:
        raise ValueError(f"Cannot tile n_mid={n_mid}, k_syn={k_syn} cleanly into 32-thread warps")
    return cands


def build_t3_cuda_source(
    *,
    max_mid: int = 192,
    k_syn: int = 32,
    tpn: int = 4,
    reg_wek: int = 1,
    block_threads: int = 768,
    min_blks: int = 1,
    plastic: int = 1,
    frozen_fluid: int = 0,
) -> str:
    """Build pure-FP32 CUDA C++ source for `t3_rollout_chunk`."""
    assert k_syn % tpn == 0
    assert (max_mid * tpn) % 32 == 0
    assert (ACTION_DIM * k_syn) % 32 == 0
    assert block_threads >= max(256, max_mid * tpn, ACTION_DIM * k_syn)
    edges_per_t = k_syn // tpn
    max_tis = max_mid + ACTION_DIM
    max_src = PORT_DIM + max_tis

    sp = _spectral_tables_np()
    spec_consts = "\n".join(
        [
            _format_c_1d(sp["lam_n"], "c_lam_N"),
            _format_c_1d(sp["lam_d"], "c_lam_D"),
            _format_c_1d(sp["dx_eig"], "c_dx_eig"),
        ]
    )

    defs = f"""
#define PLASTIC {int(bool(plastic))}
#define FROZEN_FLUID {int(bool(frozen_fluid))}
#define REG_WEK {int(bool(reg_wek))}
#define MAX_MID {int(max_mid)}
#define K_SYN {int(k_syn)}
#define TPN {int(tpn)}
#define EDGES_PER_T {int(edges_per_t)}
#define BLOCK_THREADS {int(block_threads)}
#define MIN_BLKS {int(min_blks)}
#define NUM_WARPS (BLOCK_THREADS >> 5)
#define PORT_DIM 16
#define ACTION_DIM 4
#define MAX_TIS {int(max_tis)}
#define MAX_SRC {int(max_src)}
#define MAC_N 8
#define MAC_CELLS 512

#define FIXED_C_S 1.0f
#define FIXED_GAMMA_P 0.05f
#define FIXED_J_SAT 0.1f
#define FIXED_V_SAT 0.05f
#define FIXED_V_SAT_FB 0.01f
#define FIXED_NU_ECHO 0.05f

#define ISQ8 0.35355339059327376f
#define C8_1 0.46193976625564338f
#define C8_3 0.19134171618254489f
#define C16_1 0.49039264020161522f
#define C16_3 0.41573480615127262f
#define C16_5 0.27778511650980111f
#define C16_7 0.09754516100806413f
"""

    helpers = r"""
__device__ __forceinline__ int mac_idx(int ix, int iy, int iz) {
    return (ix << 6) | (iy << 3) | iz;
}

__device__ __forceinline__ float get_vx(const float* sh_vx, int ix, int iy, int iz) {
    if (ix <= 0 || ix >= 8) return 0.0f;
    iy = min(7, max(0, iy));
    iz = min(7, max(0, iz));
    return sh_vx[mac_idx(ix, iy, iz)];
}

__device__ __forceinline__ float get_vy(const float* sh_vy, int ix, int iy, int iz) {
    if (iy <= 0 || iy >= 8) return 0.0f;
    ix = min(7, max(0, ix));
    iz = min(7, max(0, iz));
    return sh_vy[mac_idx(ix, iy, iz)];
}

__device__ __forceinline__ float get_vz(const float* sh_vz, int ix, int iy, int iz) {
    if (iz <= 0 || iz >= 8) return 0.0f;
    ix = min(7, max(0, ix));
    iy = min(7, max(0, iy));
    return sh_vz[mac_idx(ix, iy, iz)];
}

__device__ __forceinline__ float sample_vx(const float* sh_vx, float x, float y, float z) {
    float sx = fminf(8.0f, fmaxf(0.0f, x * 8.0f));
    int i0 = min(7, max(0, (int)floorf(sx)));
    float tx = sx - (float)i0;
    int i1 = i0 + 1;

    float sy = fminf(7.0f, fmaxf(0.0f, y * 8.0f - 0.5f));
    int j0 = min(6, max(0, (int)floorf(sy)));
    float ty = sy - (float)j0;
    int j1 = j0 + 1;

    float sz = fminf(7.0f, fmaxf(0.0f, z * 8.0f - 0.5f));
    int k0 = min(6, max(0, (int)floorf(sz)));
    float tz = sz - (float)k0;
    int k1 = k0 + 1;

    float wx0 = 1.0f - tx, wy0 = 1.0f - ty, wz0 = 1.0f - tz;
    float v00 = wz0 * get_vx(sh_vx, i0, j0, k0) + tz * get_vx(sh_vx, i0, j0, k1);
    float v01 = wz0 * get_vx(sh_vx, i0, j1, k0) + tz * get_vx(sh_vx, i0, j1, k1);
    float v10 = wz0 * get_vx(sh_vx, i1, j0, k0) + tz * get_vx(sh_vx, i1, j0, k1);
    float v11 = wz0 * get_vx(sh_vx, i1, j1, k0) + tz * get_vx(sh_vx, i1, j1, k1);
    return wx0 * (wy0 * v00 + ty * v01) + tx * (wy0 * v10 + ty * v11);
}

__device__ __forceinline__ float sample_vy(const float* sh_vy, float x, float y, float z) {
    float sx = fminf(7.0f, fmaxf(0.0f, x * 8.0f - 0.5f));
    int i0 = min(6, max(0, (int)floorf(sx)));
    float tx = sx - (float)i0;
    int i1 = i0 + 1;

    float sy = fminf(8.0f, fmaxf(0.0f, y * 8.0f));
    int j0 = min(7, max(0, (int)floorf(sy)));
    float ty = sy - (float)j0;
    int j1 = j0 + 1;

    float sz = fminf(7.0f, fmaxf(0.0f, z * 8.0f - 0.5f));
    int k0 = min(6, max(0, (int)floorf(sz)));
    float tz = sz - (float)k0;
    int k1 = k0 + 1;

    float wx0 = 1.0f - tx, wy0 = 1.0f - ty, wz0 = 1.0f - tz;
    float v00 = wz0 * get_vy(sh_vy, i0, j0, k0) + tz * get_vy(sh_vy, i0, j0, k1);
    float v01 = wz0 * get_vy(sh_vy, i0, j1, k0) + tz * get_vy(sh_vy, i0, j1, k1);
    float v10 = wz0 * get_vy(sh_vy, i1, j0, k0) + tz * get_vy(sh_vy, i1, j0, k1);
    float v11 = wz0 * get_vy(sh_vy, i1, j1, k0) + tz * get_vy(sh_vy, i1, j1, k1);
    return wx0 * (wy0 * v00 + ty * v01) + tx * (wy0 * v10 + ty * v11);
}

__device__ __forceinline__ float sample_vz(const float* sh_vz, float x, float y, float z) {
    float sx = fminf(7.0f, fmaxf(0.0f, x * 8.0f - 0.5f));
    int i0 = min(6, max(0, (int)floorf(sx)));
    float tx = sx - (float)i0;
    int i1 = i0 + 1;

    float sy = fminf(7.0f, fmaxf(0.0f, y * 8.0f - 0.5f));
    int j0 = min(6, max(0, (int)floorf(sy)));
    float ty = sy - (float)j0;
    int j1 = j0 + 1;

    float sz = fminf(8.0f, fmaxf(0.0f, z * 8.0f));
    int k0 = min(7, max(0, (int)floorf(sz)));
    float tz = sz - (float)k0;
    int k1 = k0 + 1;

    float wx0 = 1.0f - tx, wy0 = 1.0f - ty, wz0 = 1.0f - tz;
    float v00 = wz0 * get_vz(sh_vz, i0, j0, k0) + tz * get_vz(sh_vz, i0, j0, k1);
    float v01 = wz0 * get_vz(sh_vz, i0, j1, k0) + tz * get_vz(sh_vz, i0, j1, k1);
    float v10 = wz0 * get_vz(sh_vz, i1, j0, k0) + tz * get_vz(sh_vz, i1, j0, k1);
    float v11 = wz0 * get_vz(sh_vz, i1, j1, k0) + tz * get_vz(sh_vz, i1, j1, k1);
    return wx0 * (wy0 * v00 + ty * v01) + tx * (wy0 * v10 + ty * v11);
}

__device__ __forceinline__ void p2g_force_cell(
    float px, float py, float pz,
    float fx, float fy, float fz,
    float* sh_fc_x, float* sh_fc_y, float* sh_fc_z
) {
    float sx = fminf(7.0f, fmaxf(0.0f, px * 8.0f - 0.5f));
    int i0 = min(6, max(0, (int)floorf(sx)));
    float tx = sx - (float)i0;
    int i1 = i0 + 1;

    float sy = fminf(7.0f, fmaxf(0.0f, py * 8.0f - 0.5f));
    int j0 = min(6, max(0, (int)floorf(sy)));
    float ty = sy - (float)j0;
    int j1 = j0 + 1;

    float sz = fminf(7.0f, fmaxf(0.0f, pz * 8.0f - 0.5f));
    int k0 = min(6, max(0, (int)floorf(sz)));
    float tz = sz - (float)k0;
    int k1 = k0 + 1;

    float wx0 = 1.0f - tx, wy0 = 1.0f - ty, wz0 = 1.0f - tz;
    float w00 = wx0 * wy0, w01 = wx0 * ty, w10 = tx * wy0, w11 = tx * ty;
    float ws[8] = {
        w00 * wz0, w00 * tz, w01 * wz0, w01 * tz,
        w10 * wz0, w10 * tz, w11 * wz0, w11 * tz
    };
    int idxs[8] = {
        mac_idx(i0, j0, k0), mac_idx(i0, j0, k1),
        mac_idx(i0, j1, k0), mac_idx(i0, j1, k1),
        mac_idx(i1, j0, k0), mac_idx(i1, j0, k1),
        mac_idx(i1, j1, k0), mac_idx(i1, j1, k1)
    };
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        float w = ws[c];
        int id = idxs[c];
        atomicAdd(&sh_fc_x[id], w * fx);
        atomicAdd(&sh_fc_y[id], w * fy);
        atomicAdd(&sh_fc_z[id], w * fz);
    }
}

__device__ __forceinline__ void dct2_fwd(float r[8]) {
    float p0 = r[0] + r[7], p1 = r[1] + r[6], p2 = r[2] + r[5], p3 = r[3] + r[4];
    float m0 = r[0] - r[7], m1 = r[1] - r[6], m2 = r[2] - r[5], m3 = r[3] - r[4];
    float ep0 = p0 + p3, ep1 = p1 + p2, em0 = p0 - p3, em1 = p1 - p2;
    r[0] = (ep0 + ep1) * ISQ8;
    r[4] = (ep0 - ep1) * ISQ8;
    r[2] = C8_1 * em0 + C8_3 * em1;
    r[6] = C8_3 * em0 - C8_1 * em1;
    r[1] = C16_1 * m0 + C16_3 * m1 + C16_5 * m2 + C16_7 * m3;
    r[3] = C16_3 * m0 - C16_7 * m1 - C16_1 * m2 - C16_5 * m3;
    r[5] = C16_5 * m0 - C16_1 * m1 + C16_7 * m2 + C16_3 * m3;
    r[7] = C16_7 * m0 - C16_5 * m1 + C16_3 * m2 - C16_1 * m3;
}

__device__ __forceinline__ void dct2_inv(float r[8]) {
    float ep0 = (r[0] + r[4]) * ISQ8;
    float ep1 = (r[0] - r[4]) * ISQ8;
    float em0 = C8_1 * r[2] + C8_3 * r[6];
    float em1 = C8_3 * r[2] - C8_1 * r[6];
    float p0 = ep0 + em0, p3 = ep0 - em0;
    float p1 = ep1 + em1, p2 = ep1 - em1;
    float r1 = r[1], r3 = r[3], r5 = r[5], r7 = r[7];
    float m0 = C16_1 * r1 + C16_3 * r3 + C16_5 * r5 + C16_7 * r7;
    float m1 = C16_3 * r1 - C16_7 * r3 - C16_1 * r5 - C16_5 * r7;
    float m2 = C16_5 * r1 - C16_1 * r3 + C16_7 * r5 + C16_3 * r7;
    float m3 = C16_7 * r1 - C16_5 * r3 + C16_3 * r5 - C16_1 * r7;
    r[0] = p0 + m0; r[1] = p1 + m1; r[2] = p2 + m2; r[3] = p3 + m3;
    r[4] = p3 - m3; r[5] = p2 - m2; r[6] = p1 - m1; r[7] = p0 - m0;
}

__device__ __forceinline__ void dst1_sym(float r[8]) {
    float p1 = r[1] + r[7], p2 = r[2] + r[6], p3 = r[3] + r[5];
    float d1 = r[1] - r[7], d2 = r[2] - r[6], d3 = r[3] - r[5];
    float x4 = r[4];
    float t0 = C8_3 * p1 + C8_1 * p3;
    float t1 = C8_1 * p1 - C8_3 * p3;
    float sp = ISQ8 * p2 + 0.5f * x4;
    float sm = ISQ8 * p2 - 0.5f * x4;
    float ds = ISQ8 * (d1 + d3);
    float d2h = 0.5f * d2;
    r[1] = t0 + sp;
    r[2] = ds + d2h;
    r[3] = t1 + sm;
    r[4] = 0.5f * (d1 - d3);
    r[5] = t1 - sm;
    r[6] = ds - d2h;
    r[7] = t0 - sp;
}

__device__ __noinline__ void mac_box_spectral_solve(
    int tid,
    float mv,
    float* sh_tmp_x,
    float* sh_tmp_y,
    float* sh_tmp_z,
    float* sh_vx,
    float* sh_vy,
    float* sh_vz,
    float* sh_p,
    bool skip_p_fwd,
    bool skip_p_inv
) {
    // 1) z_fwd (f==2 vz uses DST-I; others use DCT-II)
    if (tid < 256) {
        int f = tid >> 6;
        int line = tid & 63;
        if (!(skip_p_fwd && f == 3)) {
            int base = line << 3;
            const float* src_ptr = (f == 0) ? sh_tmp_x : ((f == 1) ? sh_tmp_y : ((f == 2) ? sh_tmp_z : sh_p));
            float*       dst_ptr = (f == 0) ? sh_vx    : ((f == 1) ? sh_vy    : ((f == 2) ? sh_vz    : sh_p));
            float r[8];
            #pragma unroll
            for (int t = 0; t < 8; ++t) r[t] = src_ptr[base | t];
            if (f == 2) {
                r[0] = 0.0f;
                dst1_sym(r);
            } else {
                dct2_fwd(r);
            }
            #pragma unroll
            for (int t = 0; t < 8; ++t) dst_ptr[base | t] = r[t];
        }
    }
    __syncthreads();

    // 2) y_fwd (f==1 vy uses DST-I; others use DCT-II)
    if (tid < 256) {
        int f = tid >> 6;
        int line = tid & 63;
        if (!(skip_p_fwd && f == 3)) {
            int base = ((line >> 3) << 6) | (line & 7);
            float* ptr = (f == 0) ? sh_vx : ((f == 1) ? sh_vy : ((f == 2) ? sh_vz : sh_p));
            float r[8];
            #pragma unroll
            for (int t = 0; t < 8; ++t) r[t] = ptr[base | (t << 3)];
            if (f == 1) {
                r[0] = 0.0f;
                dst1_sym(r);
            } else {
                dct2_fwd(r);
            }
            #pragma unroll
            for (int t = 0; t < 8; ++t) ptr[base | (t << 3)] = r[t];
        }
    }
    __syncthreads();

    // 3) x_fwd + viscous damping
    if (tid < 256) {
        int f = tid >> 6;
        int line = tid & 63;
        if (!(skip_p_fwd && f == 3)) {
            int ky = line >> 3, kz = line & 7;
            float* ptr = (f == 0) ? sh_vx : ((f == 1) ? sh_vy : ((f == 2) ? sh_vz : sh_p));
            float r[8];
            #pragma unroll
            for (int t = 0; t < 8; ++t) r[t] = ptr[(t << 6) | line];
            if (f == 0) {
                r[0] = 0.0f;
                dst1_sym(r);
                float base_l = c_lam_N[ky] + c_lam_N[kz];
                #pragma unroll
                for (int m = 1; m < 8; ++m) {
                    r[m] = r[m] / (1.0f + mv * (c_lam_D[m - 1] + base_l));
                }
            } else if (f == 1) {
                dct2_fwd(r);
                if (ky == 0) {
                    #pragma unroll
                    for (int m = 0; m < 8; ++m) r[m] = 0.0f;
                } else {
                    float base_l = c_lam_D[ky - 1] + c_lam_N[kz];
                    #pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        r[m] = r[m] / (1.0f + mv * (c_lam_N[m] + base_l));
                    }
                }
            } else if (f == 2) {
                dct2_fwd(r);
                if (kz == 0) {
                    #pragma unroll
                    for (int m = 0; m < 8; ++m) r[m] = 0.0f;
                } else {
                    float base_l = c_lam_N[ky] + c_lam_D[kz - 1];
                    #pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        r[m] = r[m] / (1.0f + mv * (c_lam_N[m] + base_l));
                    }
                }
            } else {
                dct2_fwd(r);
            }
            #pragma unroll
            for (int t = 0; t < 8; ++t) ptr[(t << 6) | line] = r[t];
        }
    }
    __syncthreads();

    // 4) Spectral divergence + exact pressure Helmholtz solve (c_s = 1.0f)
    for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
        int kx = c >> 6, ky = (c >> 3) & 7, kz = c & 7;
        float dv = (kx >= 1 ? c_dx_eig[kx - 1] * sh_vx[c] : 0.0f)
                 + (ky >= 1 ? c_dx_eig[ky - 1] * sh_vy[c] : 0.0f)
                 + (kz >= 1 ? c_dx_eig[kz - 1] * sh_vz[c] : 0.0f);
        float ap = skip_p_fwd ? 0.0f : sh_p[c];
        float q_h;
        if (c == 0) {
            q_h = ap;
        } else {
            float lam = c_lam_N[kx] + c_lam_N[ky] + c_lam_N[kz];
            q_h = (ap - FIXED_C_S * dv) / (1.0f + (FIXED_C_S * FIXED_C_S) * lam);
        }
        sh_tmp_x[c] = q_h;
    }
    __syncthreads();

    // 5) Spectral gradient + x_inv
    if (tid < 256) {
        int f = tid >> 6;
        int line = tid & 63;
        if (!(skip_p_inv && f == 3)) {
            int ky = line >> 3, kz = line & 7;
            float* ptr = (f == 0) ? sh_vx : ((f == 1) ? sh_vy : ((f == 2) ? sh_vz : sh_p));
            float r[8];
            if (f == 0) {
                r[0] = 0.0f;
                #pragma unroll
                for (int m = 1; m < 8; ++m) {
                    int idx = (m << 6) | line;
                    r[m] = ptr[idx] + FIXED_C_S * c_dx_eig[m - 1] * sh_tmp_x[idx];
                }
                dst1_sym(r);
            } else if (f == 1) {
                if (ky == 0) {
                    #pragma unroll
                    for (int m = 0; m < 8; ++m) r[m] = 0.0f;
                } else {
                    float gky = FIXED_C_S * c_dx_eig[ky - 1];
                    #pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        int idx = (m << 6) | line;
                        r[m] = ptr[idx] + gky * sh_tmp_x[idx];
                    }
                    dct2_inv(r);
                }
            } else if (f == 2) {
                if (kz == 0) {
                    #pragma unroll
                    for (int m = 0; m < 8; ++m) r[m] = 0.0f;
                } else {
                    float gkz = FIXED_C_S * c_dx_eig[kz - 1];
                    #pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        int idx = (m << 6) | line;
                        r[m] = ptr[idx] + gkz * sh_tmp_x[idx];
                    }
                    dct2_inv(r);
                }
            } else {
                #pragma unroll
                for (int m = 0; m < 8; ++m) r[m] = sh_tmp_x[(m << 6) | line];
                dct2_inv(r);
            }
            #pragma unroll
            for (int t = 0; t < 8; ++t) ptr[(t << 6) | line] = r[t];
        }
    }
    __syncthreads();

    // 6) y_inv
    if (tid < 256) {
        int f = tid >> 6;
        int line = tid & 63;
        if (!(skip_p_inv && f == 3)) {
            int base = ((line >> 3) << 6) | (line & 7);
            float* ptr = (f == 0) ? sh_vx : ((f == 1) ? sh_vy : ((f == 2) ? sh_vz : sh_p));
            float r[8];
            #pragma unroll
            for (int t = 0; t < 8; ++t) r[t] = ptr[base | (t << 3)];
            if (f == 1) {
                r[0] = 0.0f;
                dst1_sym(r);
                r[0] = 0.0f;
            } else {
                dct2_inv(r);
                if ((f == 0 && (line >> 3) == 0) || (f == 2 && (line & 7) == 0)) {
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) r[t] = 0.0f;
                }
            }
            #pragma unroll
            for (int t = 0; t < 8; ++t) ptr[base | (t << 3)] = r[t];
        }
    }
    __syncthreads();

    // 7) z_inv
    if (tid < 256) {
        int f = tid >> 6;
        int line = tid & 63;
        if (!(skip_p_inv && f == 3)) {
            int base = line << 3;
            float* ptr = (f == 0) ? sh_vx : ((f == 1) ? sh_vy : ((f == 2) ? sh_vz : sh_p));
            float r[8];
            #pragma unroll
            for (int t = 0; t < 8; ++t) r[t] = ptr[base | t];
            if (f == 2) {
                r[0] = 0.0f;
                dst1_sym(r);
                r[0] = 0.0f;
            } else {
                dct2_inv(r);
                if ((f == 0 && (line >> 3) == 0) || (f == 1 && (line & 7) == 0)) {
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) r[t] = 0.0f;
                }
            }
            #pragma unroll
            for (int t = 0; t < 8; ++t) ptr[base | t] = r[t];
        }
    }
    __syncthreads();
}
"""

    kernel = r"""
extern "C" __global__ void __launch_bounds__(BLOCK_THREADS, MIN_BLKS) t3_rollout_chunk(
    int k_start,
    int k_end,
    int k_offset,
    int B,
    int n_mid,
    int n_tis,
    int b_unit,
    int omit_sensory,
    int zero_force,
    int no_fwd_flow,
    int zero_echo,
    int use_gumbel,
    int g_b,
    int paired_halves,
    int has_shuf,
    int fluid_substeps,
    int echo_steps,
    float r_hit,
    float r_miss,
    float r_off,
    float mid_glob_weight,
    const int* __restrict__ blk_order,
    const int* __restrict__ geom_id_b,
    const int* __restrict__ d_ticks_b,
    const float* __restrict__ obs_eff,
    const int* __restrict__ tgt_unit,
    const unsigned char* __restrict__ rdy_unit,
    const unsigned char* __restrict__ rdy_any_k,
    const float* __restrict__ gumbel_all,
    const float* __restrict__ shuf_r,
    const float* __restrict__ pos_tis_u,
    const float4* __restrict__ syn_u4_mL,
    const float* __restrict__ k_syn_mL,
    const float4* __restrict__ syn_u4_aL,
    const float* __restrict__ k_syn_aL,
    const float* __restrict__ a_act_b,
    const float* __restrict__ lam_u_b,
    const float* __restrict__ temp_act_b,
    const float* __restrict__ eta_w_b,
    const float* __restrict__ lam_w_b,
    const float* __restrict__ lam_e_trial_b,
    const float* __restrict__ lam_ubar_b,
    const float* __restrict__ lam_r_b,
    const float* __restrict__ nu_b,
    const float* __restrict__ mu_visc_b,
    const float* __restrict__ mu_adv_b,
    const float* __restrict__ c_f_b,
    const float* __restrict__ c_v2u_b,
    const float* __restrict__ c_fb_b,
    const float* __restrict__ beta_echo_b,
    float* __restrict__ W_mL,
    float* __restrict__ e_mL,
    float* __restrict__ W_aL,
    float* __restrict__ e_aL,
    float* __restrict__ g_u,
    float* __restrict__ g_h,
    float* __restrict__ g_u_bar,
    float* __restrict__ g_v_rms,
    float* __restrict__ g_vel_x,
    float* __restrict__ g_vel_y,
    float* __restrict__ g_vel_z,
    float* __restrict__ g_vel_fb_x,
    float* __restrict__ g_vel_fb_y,
    float* __restrict__ g_vel_fb_z,
    float* __restrict__ g_grid_p,
    float* __restrict__ g_grid_vx,
    float* __restrict__ g_grid_vy,
    float* __restrict__ g_grid_vz,
    float* __restrict__ g_r_bar,
    float* __restrict__ g_r_sum,
    float* __restrict__ g_rdy_cnt,
    float* __restrict__ g_dead_cnt,
    double* __restrict__ g_echo_v_sum,
    float* __restrict__ rec_rew,
    unsigned char* __restrict__ rec_cm,
    unsigned char* __restrict__ rec_ht
) {
    int blk = (int)blockIdx.x;
    if (blk >= B) return;
    int b = blk_order ? blk_order[blk] : blk;
    int tid = (int)threadIdx.x;

    __shared__ float sh_src[2][MAX_SRC];
    __shared__ float sh_u[MAX_TIS];
    __shared__ float sh_h[MAX_TIS];
    __shared__ float sh_u_bar[MAX_TIS];
    __shared__ float sh_v_rms[MAX_TIS];
    __shared__ float sh_vel_x[MAX_TIS];
    __shared__ float sh_vel_y[MAX_TIS];
    __shared__ float sh_vel_z[MAX_TIS];
    __shared__ float sh_vel_fb_x[MAX_TIS];
    __shared__ float sh_vel_fb_y[MAX_TIS];
    __shared__ float sh_vel_fb_z[MAX_TIS];
    __shared__ float sh_u_flow[MAX_TIS];
    __shared__ float sh_m_vec_x[ACTION_DIM];
    __shared__ float sh_m_vec_y[ACTION_DIM];
    __shared__ float sh_m_vec_z[ACTION_DIM];
    __shared__ float sh_f_acc_x[MAX_TIS];
    __shared__ float sh_f_acc_y[MAX_TIS];
    __shared__ float sh_f_acc_z[MAX_TIS];
    __shared__ float sh_j_acc_m[ACTION_DIM * 3];

    __shared__ float sh_mw[ACTION_DIM * K_SYN];
    __shared__ float sh_mk[ACTION_DIM * K_SYN];
    __shared__ float sh_me[ACTION_DIM * K_SYN];
    __shared__ float sh_mc[ACTION_DIM * K_SYN];

#if !FROZEN_FLUID
    __shared__ float sh_grid_p[MAC_CELLS];
    __shared__ float sh_grid_vx[MAC_CELLS];
    __shared__ float sh_grid_vy[MAC_CELLS];
    __shared__ float sh_grid_vz[MAC_CELLS];
    __shared__ float sh_pe[MAC_CELLS];
    __shared__ float sh_vxe[MAC_CELLS];
    __shared__ float sh_vye[MAC_CELLS];
    __shared__ float sh_vze[MAC_CELLS];
    __shared__ float sh_tmp_pool[3 * MAC_CELLS];
    #define sh_tmp_x (sh_tmp_pool)
    #define sh_tmp_y (sh_tmp_pool + MAC_CELLS)
    #define sh_tmp_z (sh_tmp_pool + 2 * MAC_CELLS)
#endif

    __shared__ float sh_a_act, sh_lam_u, sh_temp_act, sh_eta_w, sh_lam_w;
    __shared__ float sh_lam_e_trial, sh_lam_ubar, sh_lam_r;
    __shared__ float sh_nu, sh_mu_visc, sh_mu_adv, sh_c_f, sh_c_v2u, sh_c_fb, sh_beta_echo;
    __shared__ float sh_inv_dticks;
    __shared__ float sh_r_bar, sh_r_sum, sh_rdy_cnt, sh_dead_cnt;
    __shared__ float sh_delta;
    __shared__ float sh_dm[ACTION_DIM];
    __shared__ int sh_g, sh_ww, sh_dticks, sh_act;
    __shared__ int sh_valid_rdy, sh_do_upd;
    __shared__ double sh_echo_v_sum;
    __shared__ float sh_red_w[NUM_WARPS];
    __shared__ float sh_ms_i[MAX_TIS];
    __shared__ int sh_has_drive[MAX_TIS];

    if (tid == 0) {
        sh_g = geom_id_b[b];
        sh_ww = b % b_unit;
        sh_dticks = d_ticks_b[b];
        sh_inv_dticks = 1.0f / (float)sh_dticks;
        sh_a_act = a_act_b[b];
        sh_lam_u = lam_u_b[b];
        sh_temp_act = temp_act_b[b];
        sh_eta_w = eta_w_b[b];
        sh_lam_w = lam_w_b[b];
        sh_lam_e_trial = lam_e_trial_b[b];
        sh_lam_ubar = lam_ubar_b[b];
        sh_lam_r = lam_r_b[b];
        sh_nu = nu_b[b];
        sh_mu_visc = mu_visc_b[b];
        sh_mu_adv = mu_adv_b[b];
        sh_c_f = c_f_b[b];
        sh_c_v2u = c_v2u_b[b];
        sh_c_fb = c_fb_b[b];
        sh_beta_echo = beta_echo_b[b];
        sh_r_bar = g_r_bar[b];
        sh_r_sum = 0.0f;
        sh_rdy_cnt = 0.0f;
        sh_dead_cnt = 0.0f;
        sh_echo_v_sum = 0.0;
    }
    __syncthreads();

    int g = sh_g;
    int ww = sh_ww;
    int my_d_ticks = sh_dticks;
    int n_mid_t = n_mid * TPN;
    int a_edges = ACTION_DIM * K_SYN;
    int g_mbase = g * (EDGES_PER_T * n_mid_t);
    int b_mbase = b * (EDGES_PER_T * n_mid_t);
    int g_abase = g * a_edges;
    int b_abase = b * a_edges;

    if (tid < n_tis) {
        int bt = b * n_tis + tid;
        sh_u[tid] = g_u[bt];
        float h0 = g_h[bt];
        sh_h[tid] = h0;
        sh_src[0][PORT_DIM + tid] = h0;
        sh_src[1][PORT_DIM + tid] = h0;
        sh_u_bar[tid] = g_u_bar[bt];
        sh_v_rms[tid] = g_v_rms[bt];
        sh_vel_x[tid] = g_vel_x[bt];
        sh_vel_y[tid] = g_vel_y[bt];
        sh_vel_z[tid] = g_vel_z[bt];
        sh_vel_fb_x[tid] = g_vel_fb_x[bt];
        sh_vel_fb_y[tid] = g_vel_fb_y[bt];
        sh_vel_fb_z[tid] = g_vel_fb_z[bt];
        sh_u_flow[tid] = 0.0f;
    }
    if (tid < a_edges) {
        int ai = b_abase + tid;
        sh_mw[tid] = W_aL[ai];
        sh_mk[tid] = __ldg(&k_syn_aL[ai]);
#if PLASTIC
        sh_me[tid] = e_aL[ai];
#else
        sh_me[tid] = 0.0f;
#endif
        sh_mc[tid] = 0.0f;
    }

#if !FROZEN_FLUID
    for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
        int bg = b * MAC_CELLS + c;
        int ix = c >> 6, iy = (c >> 3) & 7, iz = c & 7;
        sh_grid_p[c] = g_grid_p[bg];
        sh_grid_vx[c] = (ix >= 1) ? g_grid_vx[bg] : 0.0f;
        sh_grid_vy[c] = (iy >= 1) ? g_grid_vy[bg] : 0.0f;
        sh_grid_vz[c] = (iz >= 1) ? g_grid_vz[bg] : 0.0f;
    }
#endif

#if REG_WEK
    float w_r[EDGES_PER_T];
    float k_r[EDGES_PER_T];
#if PLASTIC
    float e_r[EDGES_PER_T];
#endif
#else
    float kw_r[EDGES_PER_T];
#endif
#if PLASTIC
    float c_r[EDGES_PER_T];
#endif

    if (tid < n_mid_t) {
        #pragma unroll
        for (int r = 0; r < EDGES_PER_T; ++r) {
            int bo = b_mbase + r * n_mid_t + tid;
            int go = g_mbase + r * n_mid_t + tid;
#if REG_WEK
            w_r[r] = W_mL[bo];
            k_r[r] = __ldg(&k_syn_mL[bo]);
#if PLASTIC
            e_r[r] = e_mL[bo];
#endif
#else
            kw_r[r] = __ldg(&k_syn_mL[bo]) * W_mL[bo];
#endif
#if PLASTIC
            c_r[r] = 0.0f;
#endif
        }
    }
    __syncthreads();

    float jsat2 = FIXED_J_SAT * FIXED_J_SAT;
    float vsat2 = FIXED_V_SAT * FIXED_V_SAT;
    float vsat_fb2 = FIXED_V_SAT_FB * FIXED_V_SAT_FB;
    bool need_fwd_force = (!FROZEN_FLUID) && (!zero_force);
    bool allow_echo = (PLASTIC != 0) && (!FROZEN_FLUID) && (!zero_echo);

    int cur = 0;

    #pragma unroll 1
    for (int k = k_start; k < k_end; ++k) {
        bool is_rdy_tick = (rdy_any_k[k] != 0);
        bool run_echo_k = allow_echo && is_rdy_tick;

        if (tid < PORT_DIM) {
            float sv = omit_sensory ? 0.0f : obs_eff[(k * b_unit + ww) * PORT_DIM + tid];
            sh_src[0][tid] = sv;
            sh_src[1][tid] = sv;
        }
        if (tid < n_tis) {
            sh_f_acc_x[tid] = 0.0f;
            sh_f_acc_y[tid] = 0.0f;
            sh_f_acc_z[tid] = 0.0f;
            sh_ms_i[tid] = 0.0f;
            sh_has_drive[tid] = 0;
        }
        if (tid < ACTION_DIM * 3) {
            sh_j_acc_m[tid] = 0.0f;
        }

        // 1. Trial-start m_vec & additive slow-vortex memory readout + e_mat decay
        if (tid < n_mid_t) {
            int i = tid / TPN;
            int lane_m = tid & (TPN - 1);
            float mx = 0.0f, my = 0.0f, mz = 0.0f;
            float om_le = 1.0f - sh_lam_e_trial;
            #pragma unroll
            for (int r = 0; r < EDGES_PER_T; ++r) {
                int go = g_mbase + r * n_mid_t + tid;
#if REG_WEK
                float kw_v = k_r[r] * w_r[r];
#if PLASTIC
                e_r[r] *= om_le;
#endif
#else
                int bo = b_mbase + r * n_mid_t + tid;
                float kw_v = __ldg(&k_syn_mL[bo]) * W_mL[bo];
                kw_r[r] = kw_v;
#if PLASTIC
                e_mL[bo] *= om_le;
#endif
#endif
#if PLASTIC
                c_r[r] = 0.0f;
#endif
                if (!FROZEN_FLUID && !no_fwd_flow) {
                    float4 u4 = __ldg(&syn_u4_mL[go]);
                    mx += kw_v * u4.x;
                    my += kw_v * u4.y;
                    mz += kw_v * u4.z;
                }
            }
            if (!FROZEN_FLUID && !no_fwd_flow) {
                #pragma unroll
                for (int off = (TPN >> 1); off > 0; off >>= 1) {
                    mx += __shfl_xor_sync(0xffffffffu, mx, off);
                    my += __shfl_xor_sync(0xffffffffu, my, off);
                    mz += __shfl_xor_sync(0xffffffffu, mz, off);
                }
                if (lane_m == 0) {
                    float m_inv = rsqrtf(mx * mx + my * my + mz * mz + jsat2);
                    float vx = sh_vel_x[i], vy = sh_vel_y[i], vz = sh_vel_z[i];
                    float v_inv = rsqrtf(vx * vx + vy * vy + vz * vz + vsat2);
                    sh_u_flow[i] = sh_c_v2u * (vx * mx + vy * my + vz * mz) * (v_inv * m_inv);
                }
            }
        }
        __syncthreads();

        if (tid < a_edges) {
            int am = tid / K_SYN;
            int ni = n_mid + am;
            int lane_a = tid & (K_SYN - 1);
            float kw_v = sh_mk[tid] * sh_mw[tid];
#if PLASTIC
            sh_me[tid] *= (1.0f - sh_lam_e_trial);
            sh_mc[tid] = 0.0f;
#endif
            float4 u4 = __ldg(&syn_u4_aL[g_abase + tid]);
            float mx = kw_v * u4.x;
            float my = kw_v * u4.y;
            float mz = kw_v * u4.z;
            #pragma unroll
            for (int off = (K_SYN >> 1); off > 0; off >>= 1) {
                mx += __shfl_xor_sync(0xffffffffu, mx, off);
                my += __shfl_xor_sync(0xffffffffu, my, off);
                mz += __shfl_xor_sync(0xffffffffu, mz, off);
            }
            if (lane_a == 0) {
                sh_m_vec_x[am] = mx;
                sh_m_vec_y[am] = my;
                sh_m_vec_z[am] = mz;
                if (!FROZEN_FLUID && !no_fwd_flow) {
                    float m_inv = rsqrtf(mx * mx + my * my + mz * mz + jsat2);
                    float vx = sh_vel_x[ni], vy = sh_vel_y[ni], vz = sh_vel_z[ni];
                    float v_inv = rsqrtf(vx * vx + vy * vy + vz * vz + vsat2);
                    sh_u_flow[ni] = sh_c_v2u * (vx * mx + vy * my + vz * mz) * (v_inv * m_inv);
                }
            }
        }
        __syncthreads();

        // 2. Fast bipolar neural settling loop (`my_d_ticks` micro-steps)
        #pragma unroll 1
        for (int tau = 0; tau < my_d_ticks; ++tau) {
            int nxt = cur ^ 1;
            if (tid < n_mid_t) {
                int i = tid / TPN;
                int lane_m = tid & (TPN - 1);
                float z_sum = 0.0f;
                float jx = 0.0f, jy = 0.0f, jz = 0.0f;
                #pragma unroll
                for (int r = 0; r < EDGES_PER_T; ++r) {
                    int go = g_mbase + r * n_mid_t + tid;
                    float4 u4 = __ldg(&syn_u4_mL[go]);
                    int nb = __float_as_int(u4.w);
#if REG_WEK
                    float kw_v = k_r[r] * w_r[r];
#else
                    float kw_v = kw_r[r];
#endif
                    float wke = kw_v * sh_src[cur][nb];
                    z_sum += wke;
                    if (need_fwd_force) {
                        jx += wke * u4.x;
                        jy += wke * u4.y;
                        jz += wke * u4.z;
                    }
                }
                #pragma unroll
                for (int off = (TPN >> 1); off > 0; off >>= 1) {
                    z_sum += __shfl_xor_sync(0xffffffffu, z_sum, off);
                    if (need_fwd_force) {
                        jx += __shfl_xor_sync(0xffffffffu, jx, off);
                        jy += __shfl_xor_sync(0xffffffffu, jy, off);
                        jz += __shfl_xor_sync(0xffffffffu, jz, off);
                    }
                }
                float u_new = sh_u[i];
                if (lane_m == 0) {
                    float z_tot = (!FROZEN_FLUID && !no_fwd_flow) ? (z_sum + sh_u_flow[i]) : z_sum;
                    u_new = (1.0f - sh_lam_u) * u_new + sh_lam_u * z_tot;
                    float hp = tanhf(sh_a_act * u_new);
                    sh_u[i] = u_new;
                    sh_h[i] = hp;
                    sh_src[nxt][PORT_DIM + i] = hp;
                    if (need_fwd_force) {
                        float j_ninv = rsqrtf(jx * jx + jy * jy + jz * jz + jsat2);
                        float fs = sh_c_f * hp * j_ninv;
                        sh_f_acc_x[i] += jx * fs;
                        sh_f_acc_y[i] += jy * fs;
                        sh_f_acc_z[i] += jz * fs;
                    }
                }
#if PLASTIC
                u_new = __shfl_sync(0xffffffffu, u_new, tid & ~(TPN - 1));
                float psi_m = tanhf(sh_a_act * (u_new - sh_u_bar[i]));
                #pragma unroll
                for (int r = 0; r < EDGES_PER_T; ++r) {
                    int go = g_mbase + r * n_mid_t + tid;
                    float4 u4 = __ldg(&syn_u4_mL[go]);
                    int nb = __float_as_int(u4.w);
                    c_r[r] += psi_m * sh_src[cur][nb];
                }
#endif
            }

            if (tid < a_edges) {
                int am = tid / K_SYN;
                int ni = n_mid + am;
                int lane_a = tid & (K_SYN - 1);
                float4 u4 = __ldg(&syn_u4_aL[g_abase + tid]);
                int nb = __float_as_int(u4.w);
                float s_val = sh_src[cur][nb];
                float wke = (sh_mk[tid] * sh_mw[tid]) * s_val;
                float z_sum = wke;
                float jx = (need_fwd_force || run_echo_k) ? (wke * u4.x) : 0.0f;
                float jy = (need_fwd_force || run_echo_k) ? (wke * u4.y) : 0.0f;
                float jz = (need_fwd_force || run_echo_k) ? (wke * u4.z) : 0.0f;
                #pragma unroll
                for (int off = (K_SYN >> 1); off > 0; off >>= 1) {
                    z_sum += __shfl_xor_sync(0xffffffffu, z_sum, off);
                    if (need_fwd_force || run_echo_k) {
                        jx += __shfl_xor_sync(0xffffffffu, jx, off);
                        jy += __shfl_xor_sync(0xffffffffu, jy, off);
                        jz += __shfl_xor_sync(0xffffffffu, jz, off);
                    }
                }
                if (lane_a == 0) {
                    float z_tot = (!FROZEN_FLUID && !no_fwd_flow) ? (z_sum + sh_u_flow[ni]) : z_sum;
                    float u_new = (1.0f - sh_lam_u) * sh_u[ni] + sh_lam_u * z_tot;
                    float hp = tanhf(sh_a_act * u_new);
                    sh_u[ni] = u_new;
                    sh_h[ni] = hp;
                    sh_src[nxt][PORT_DIM + ni] = hp;
                    if (need_fwd_force) {
                        float j_ninv = rsqrtf(jx * jx + jy * jy + jz * jz + jsat2);
                        float fs = sh_c_f * hp * j_ninv;
                        sh_f_acc_x[ni] += jx * fs;
                        sh_f_acc_y[ni] += jy * fs;
                        sh_f_acc_z[ni] += jz * fs;
                    }
                    if (run_echo_k) {
                        sh_j_acc_m[am * 3 + 0] += jx;
                        sh_j_acc_m[am * 3 + 1] += jy;
                        sh_j_acc_m[am * 3 + 2] += jz;
                    }
                }
#if PLASTIC
                sh_mc[tid] += s_val;
#endif
            }
            __syncthreads();
            cur = nxt;
        }

        // 3. Trial-end slow traces, zero-dark-protected Softmax/Gumbel commit
        if (tid < n_tis) {
            sh_u_bar[tid] = (1.0f - sh_lam_ubar) * sh_u_bar[tid] + sh_u[tid] * sh_lam_ubar;
        }
#if PLASTIC
        if (tid < n_mid_t) {
            float sc = sh_inv_dticks * sh_lam_e_trial;
            #pragma unroll
            for (int r = 0; r < EDGES_PER_T; ++r) {
#if REG_WEK
                e_r[r] += (c_r[r] * sc);
#else
                e_mL[b_mbase + r * n_mid_t + tid] += (c_r[r] * sc);
#endif
            }
        }
        if (tid < a_edges) {
            sh_me[tid] += (sh_mc[tid] * sh_inv_dticks) * sh_lam_e_trial;
        }
#endif
        __syncthreads();

        if (tid == 0) {
            float ml[ACTION_DIM];
            float amax = 0.0f;
            #pragma unroll
            for (int m = 0; m < ACTION_DIM; ++m) {
                float v = sh_u[n_mid + m];
                ml[m] = v;
                amax = fmaxf(amax, fabsf(v));
            }
            bool is_dead = (amax < 1e-12f);

            float s[ACTION_DIM];
            float s_max = -1e30f;
            #pragma unroll
            for (int m = 0; m < ACTION_DIM; ++m) {
                s[m] = ml[m] / sh_temp_act;
                if (s[m] > s_max) s_max = s[m];
            }
            float ex[ACTION_DIM];
            float ex_sum = 0.0f;
            #pragma unroll
            for (int m = 0; m < ACTION_DIM; ++m) {
                ex[m] = expf(s[m] - s_max);
                ex_sum += ex[m];
            }
            float denom = fmaxf(ex_sum, 1e-12f);
            float pi[ACTION_DIM];
            #pragma unroll
            for (int m = 0; m < ACTION_DIM; ++m) {
                pi[m] = ex[m] / denom;
            }

            int act = 0;
            if (use_gumbel) {
                int idx_k = k - k_offset;
                int g_idx = (paired_halves && b >= g_b) ? (b - g_b) : b;
                int g_base = (idx_k * g_b + g_idx) * ACTION_DIM;
                float best_q = -1e30f;
                #pragma unroll
                for (int m = 0; m < ACTION_DIM; ++m) {
                    float qv = logf(fmaxf(pi[m], 1e-12f)) + gumbel_all[g_base + m];
                    if (m == 0 || qv > best_q) {
                        best_q = qv;
                        act = m;
                    }
                }
            } else {
                float best_m = ml[0];
                act = 0;
                #pragma unroll
                for (int m = 1; m < ACTION_DIM; ++m) {
                    if (ml[m] > best_m) {
                        best_m = ml[m];
                        act = m;
                    }
                }
            }

            int kb = k * b_unit + ww;
            bool rdy = (rdy_unit[kb] != 0);
            int tgt = tgt_unit[kb];
            bool hit = rdy && (!is_dead) && (act == tgt);
            float r_env = rdy ? (hit ? r_hit : r_miss) : r_off;

            sh_r_sum += r_env;
            if (rdy) {
                sh_rdy_cnt += 1.0f;
                if (is_dead) sh_dead_cnt += 1.0f;
            }
            if (rec_rew) {
                int r_off_idx = (k - k_offset) * B + b;
                rec_rew[r_off_idx] = r_env;
                rec_cm[r_off_idx] = rdy ? (unsigned char)1 : (unsigned char)0;
                rec_ht[r_off_idx] = hit ? (unsigned char)1 : (unsigned char)0;
            }

            sh_act = act;
            sh_valid_rdy = 0;
            sh_do_upd = 0;
            sh_delta = 0.0f;
            #pragma unroll
            for (int m = 0; m < ACTION_DIM; ++m) sh_dm[m] = 0.0f;

            if (PLASTIC && is_rdy_tick) {
                bool valid_rdy = rdy && (!is_dead);
                sh_valid_rdy = valid_rdy ? 1 : 0;
                float r_eff = has_shuf ? shuf_r[kb] : r_env;
                float delta = valid_rdy ? (r_eff - sh_r_bar) : 0.0f;
                if (rdy) {
                    sh_r_bar = (1.0f - sh_lam_r) * sh_r_bar + sh_lam_r * r_eff;
                }
                sh_delta = delta;
                sh_do_upd = (valid_rdy && (delta != 0.0f)) ? 1 : 0;
                if (valid_rdy) {
                    #pragma unroll
                    for (int m = 0; m < ACTION_DIM; ++m) {
                        sh_dm[m] = (m == act ? 1.0f : 0.0f) - pi[m];
                    }
                }
            }
        }
        __syncthreads();

        // 4. Role B: Volumetric Advected Reward Echo + Per-Node RMS & Oja Plasticity
#if PLASTIC
        if (is_rdy_tick) {
#if !FROZEN_FLUID
            if (!zero_echo) {
                bool has_echo_force = (sh_valid_rdy != 0) && (sh_delta != 0.0f) && (sh_c_fb != 0.0f);
                if (has_echo_force) {
                    for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
                        sh_vxe[c] = 0.0f;
                        sh_vye[c] = 0.0f;
                        sh_vze[c] = 0.0f;
                    }
                    __syncthreads();

                    if (tid < ACTION_DIM) {
                        int am = tid;
                        int ni = n_mid + am;
                        float scale = sh_c_fb * sh_delta * sh_dm[am];
                        if (scale != 0.0f) {
                            float jmx = sh_j_acc_m[am * 3 + 0] * sh_inv_dticks;
                            float jmy = sh_j_acc_m[am * 3 + 1] * sh_inv_dticks;
                            float jmz = sh_j_acc_m[am * 3 + 2] * sh_inv_dticks;
                            float dx = -(jmx + 0.1f * sh_m_vec_x[am]);
                            float dy = -(jmy + 0.1f * sh_m_vec_y[am]);
                            float dz = -(jmz + 0.1f * sh_m_vec_z[am]);
                            float d_inv = rsqrtf(dx * dx + dy * dy + dz * dz + jsat2);
                            float fx = scale * (dx * d_inv);
                            float fy = scale * (dy * d_inv);
                            float fz = scale * (dz * d_inv);
                            int p_off = (g * n_tis + ni) * 3;
                            p2g_force_cell(
                                __ldg(&pos_tis_u[p_off + 0]),
                                __ldg(&pos_tis_u[p_off + 1]),
                                __ldg(&pos_tis_u[p_off + 2]),
                                fx, fy, fz,
                                sh_vxe, sh_vye, sh_vze
                            );
                        }
                    }
                    __syncthreads();

                    // es == 0: p_e=0, vx_e=0, vy_e=0, vz_e=0 -> adv_v = face_avg(ef)
                    for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
                        int ix = c >> 6, iy = (c >> 3) & 7, iz = c & 7;
                        sh_tmp_x[c] = (ix >= 1) ? 0.5f * (sh_vxe[mac_idx(ix - 1, iy, iz)] + sh_vxe[c]) : 0.0f;
                        sh_tmp_y[c] = (iy >= 1) ? 0.5f * (sh_vye[mac_idx(ix, iy - 1, iz)] + sh_vye[c]) : 0.0f;
                        sh_tmp_z[c] = (iz >= 1) ? 0.5f * (sh_vze[mac_idx(ix, iy, iz - 1)] + sh_vze[c]) : 0.0f;
                        sh_pe[c] = 0.0f;
                    }
                    __syncthreads();

                    mac_box_spectral_solve(
                        tid, sh_mu_visc,
                        sh_tmp_x, sh_tmp_y, sh_tmp_z,
                        sh_vxe, sh_vye, sh_vze, sh_pe,
                        true, (echo_steps == 1)
                    );

                    for (int es = 1; es < echo_steps; ++es) {
                        float ma = sh_mu_adv;
                        float om_nu_e = 1.0f - FIXED_NU_ECHO;
                        for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
                            int ix = c >> 6, iy = (c >> 3) & 7, iz = c & 7;
                            float xc = ((float)ix + 0.5f) * 0.125f;
                            float yc = ((float)iy + 0.5f) * 0.125f;
                            float zc = ((float)iz + 0.5f) * 0.125f;

                            float vx_out = 0.0f;
                            if (ix >= 1) {
                                float ux = sh_grid_vx[c];
                                float uy = 0.25f * (get_vy(sh_grid_vy, ix - 1, iy, iz)     + get_vy(sh_grid_vy, ix, iy, iz)
                                                  + get_vy(sh_grid_vy, ix - 1, iy + 1, iz) + get_vy(sh_grid_vy, ix, iy + 1, iz));
                                float uz = 0.25f * (get_vz(sh_grid_vz, ix - 1, iy, iz)     + get_vz(sh_grid_vz, ix, iy, iz)
                                                  + get_vz(sh_grid_vz, ix - 1, iy, iz + 1) + get_vz(sh_grid_vz, ix, iy, iz + 1));
                                float avx = sample_vx(
                                    sh_vxe,
                                    fminf(1.0f, fmaxf(0.0f, (float)ix * 0.125f - ma * ux)),
                                    fminf(1.0f, fmaxf(0.0f, yc - ma * uy)),
                                    fminf(1.0f, fmaxf(0.0f, zc - ma * uz))
                                );
                                vx_out = om_nu_e * avx;
                            }
                            sh_tmp_x[c] = vx_out;

                            float vy_out = 0.0f;
                            if (iy >= 1) {
                                float ux = 0.25f * (get_vx(sh_grid_vx, ix, iy - 1, iz) + get_vx(sh_grid_vx, ix + 1, iy - 1, iz)
                                                  + get_vx(sh_grid_vx, ix, iy, iz)     + get_vx(sh_grid_vx, ix + 1, iy, iz));
                                float uy = sh_grid_vy[c];
                                float uz = 0.25f * (get_vz(sh_grid_vz, ix, iy - 1, iz)     + get_vz(sh_grid_vz, ix, iy, iz)
                                                  + get_vz(sh_grid_vz, ix, iy - 1, iz + 1) + get_vz(sh_grid_vz, ix, iy, iz + 1));
                                float avy = sample_vy(
                                    sh_vye,
                                    fminf(1.0f, fmaxf(0.0f, xc - ma * ux)),
                                    fminf(1.0f, fmaxf(0.0f, (float)iy * 0.125f - ma * uy)),
                                    fminf(1.0f, fmaxf(0.0f, zc - ma * uz))
                                );
                                vy_out = om_nu_e * avy;
                            }
                            sh_tmp_y[c] = vy_out;

                            float vz_out = 0.0f;
                            if (iz >= 1) {
                                float ux = 0.25f * (get_vx(sh_grid_vx, ix, iy, iz - 1) + get_vx(sh_grid_vx, ix + 1, iy, iz - 1)
                                                  + get_vx(sh_grid_vx, ix, iy, iz)     + get_vx(sh_grid_vx, ix + 1, iy, iz));
                                float uy = 0.25f * (get_vy(sh_grid_vy, ix, iy, iz - 1) + get_vy(sh_grid_vy, ix, iy + 1, iz - 1)
                                                  + get_vy(sh_grid_vy, ix, iy, iz)     + get_vy(sh_grid_vy, ix, iy + 1, iz));
                                float uz = sh_grid_vz[c];
                                float avz = sample_vz(
                                    sh_vze,
                                    fminf(1.0f, fmaxf(0.0f, xc - ma * ux)),
                                    fminf(1.0f, fmaxf(0.0f, yc - ma * uy)),
                                    fminf(1.0f, fmaxf(0.0f, (float)iz * 0.125f - ma * uz))
                                );
                                vz_out = om_nu_e * avz;
                            }
                            sh_tmp_z[c] = vz_out;

                            sh_pe[c] = (1.0f - FIXED_GAMMA_P) * sh_pe[c];
                        }
                        __syncthreads();

                        mac_box_spectral_solve(
                            tid, sh_mu_visc,
                            sh_tmp_x, sh_tmp_y, sh_tmp_z,
                            sh_vxe, sh_vye, sh_vze, sh_pe,
                            false, (es == echo_steps - 1)
                        );
                    }

                    // Sample vel_fb at tissue positions & accumulate echo_v_sum
                    float vnorm_i = 0.0f;
                    if (tid < n_tis) {
                        int p_off = (g * n_tis + tid) * 3;
                        float px = __ldg(&pos_tis_u[p_off + 0]);
                        float py = __ldg(&pos_tis_u[p_off + 1]);
                        float pz = __ldg(&pos_tis_u[p_off + 2]);
                        float pxc = fminf(0.9375f, fmaxf(0.0625f, px));
                        float pyc = fminf(0.9375f, fmaxf(0.0625f, py));
                        float pzc = fminf(0.9375f, fmaxf(0.0625f, pz));
                        float vfx = sample_vx(sh_vxe, pxc, py, pz);
                        float vfy = sample_vy(sh_vye, px, pyc, pz);
                        float vfz = sample_vz(sh_vze, px, py, pzc);
                        sh_vel_fb_x[tid] = vfx;
                        sh_vel_fb_y[tid] = vfy;
                        sh_vel_fb_z[tid] = vfz;
                        vnorm_i = sqrtf(vfx * vfx + vfy * vfy + vfz * vfz);
                    }
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        vnorm_i += __shfl_down_sync(0xffffffffu, vnorm_i, off);
                    }
                    if ((tid & 31) == 0) sh_red_w[tid >> 5] = vnorm_i;
                    __syncthreads();
                    if (tid == 0) {
                        float tot_vn = 0.0f;
                        for (int w = 0; w < NUM_WARPS; ++w) tot_vn += sh_red_w[w];
                        sh_echo_v_sum += (double)tot_vn;
                    }
                    __syncthreads();
                } else {
                    if (tid < n_tis) {
                        sh_vel_fb_x[tid] = 0.0f;
                        sh_vel_fb_y[tid] = 0.0f;
                        sh_vel_fb_z[tid] = 0.0f;
                    }
                    __syncthreads();
                }
            } else {
                if (tid < n_tis) {
                    sh_vel_fb_x[tid] = 0.0f;
                    sh_vel_fb_y[tid] = 0.0f;
                    sh_vel_fb_z[tid] = 0.0f;
                }
                __syncthreads();
            }
#else
            if (tid < n_tis) {
                sh_vel_fb_x[tid] = 0.0f;
                sh_vel_fb_y[tid] = 0.0f;
                sh_vel_fb_z[tid] = 0.0f;
            }
            __syncthreads();
#endif

            // Per-node RMS self-calibration & Oja weight update
            if (sh_do_upd != 0) {
                if (tid < n_mid_t) {
                    int i = tid / TPN;
                    int lane_m = tid & (TPN - 1);
                    float ss = 0.0f;
                    #pragma unroll
                    for (int r = 0; r < EDGES_PER_T; ++r) {
#if REG_WEK
                        float ev = e_r[r];
#else
                        float ev = e_mL[b_mbase + r * n_mid_t + tid];
#endif
                        ss += ev * ev;
                    }
                    #pragma unroll
                    for (int off = (TPN >> 1); off > 0; off >>= 1) {
                        ss += __shfl_xor_sync(0xffffffffu, ss, off);
                    }
                    if (lane_m == 0) {
                        sh_ms_i[i] = ss * (1.0f / (float)K_SYN);
                    }
                }
                if (tid < a_edges) {
                    int am = tid / K_SYN;
                    int ni = n_mid + am;
                    int lane_a = tid & (K_SYN - 1);
                    float et = sh_dm[am] * sh_me[tid];
                    float ss = et * et;
                    #pragma unroll
                    for (int off = (K_SYN >> 1); off > 0; off >>= 1) {
                        ss += __shfl_xor_sync(0xffffffffu, ss, off);
                    }
                    if (lane_a == 0) {
                        sh_ms_i[ni] = ss * (1.0f / (float)K_SYN);
                    }
                }
                __syncthreads();

                if (tid < n_tis) {
                    sh_v_rms[tid] = (1.0f - sh_lam_r) * sh_v_rms[tid] + sh_lam_r * sh_ms_i[tid];
                }
                __syncthreads();

                if (tid < n_mid_t) {
                    int i = tid / TPN;
                    int lane_m = tid & (TPN - 1);
                    float inv_rms = rsqrtf(sh_v_rms[i] + 1e-8f);
                    float vfx = sh_vel_fb_x[i], vfy = sh_vel_fb_y[i], vfz = sh_vel_fb_z[i];
                    float vfb_inv = rsqrtf(vfx * vfx + vfy * vfy + vfz * vfz + vsat_fb2);
                    float vh_x = vfx * vfb_inv, vh_y = vfy * vfb_inv, vh_z = vfz * vfb_inv;
                    float mg_term = (mid_glob_weight != 0.0f) ? (mid_glob_weight * sh_delta) : 0.0f;

                    float drv_r[EDGES_PER_T];
                    float max_a = 0.0f;
                    #pragma unroll
                    for (int r = 0; r < EDGES_PER_T; ++r) {
                        int go = g_mbase + r * n_mid_t + tid;
                        float4 u4 = __ldg(&syn_u4_mL[go]);
                        float alpha_fb = vh_x * u4.x + vh_y * u4.y + vh_z * u4.z;
                        float mid_sig = sh_beta_echo * alpha_fb + mg_term;
#if REG_WEK
                        float e_hat = e_r[r] * inv_rms;
#else
                        float e_hat = e_mL[b_mbase + r * n_mid_t + tid] * inv_rms;
#endif
                        float dv = mid_sig * e_hat;
                        drv_r[r] = dv;
                        max_a = fmaxf(max_a, fabsf(dv));
                    }
                    #pragma unroll
                    for (int off = (TPN >> 1); off > 0; off >>= 1) {
                        max_a = fmaxf(max_a, __shfl_xor_sync(0xffffffffu, max_a, off));
                    }
                    if (max_a > 0.0f) {
                        float hi = sh_h[i];
                        float decay = 1.0f - sh_lam_w * (hi * hi);
                        #pragma unroll
                        for (int r = 0; r < EDGES_PER_T; ++r) {
#if REG_WEK
                            w_r[r] = decay * w_r[r] + sh_eta_w * tanhf(drv_r[r]);
#else
                            int bo = b_mbase + r * n_mid_t + tid;
                            W_mL[bo] = decay * W_mL[bo] + sh_eta_w * tanhf(drv_r[r]);
#endif
                        }
                    }
                }

                if (tid < a_edges) {
                    int am = tid / K_SYN;
                    int ni = n_mid + am;
                    int lane_a = tid & (K_SYN - 1);
                    float inv_rms = rsqrtf(sh_v_rms[ni] + 1e-8f);
                    float drv = sh_delta * (sh_dm[am] * sh_me[tid] * inv_rms);
                    float max_a = fabsf(drv);
                    #pragma unroll
                    for (int off = (K_SYN >> 1); off > 0; off >>= 1) {
                        max_a = fmaxf(max_a, __shfl_xor_sync(0xffffffffu, max_a, off));
                    }
                    if (max_a > 0.0f) {
                        float hi = sh_h[ni];
                        float decay = 1.0f - sh_lam_w * (hi * hi);
                        sh_mw[tid] = decay * sh_mw[tid] + sh_eta_w * tanhf(drv);
                    }
                }
                __syncthreads();
            }
        }
#endif

        // 5. Role A: Slow Closed-Box Forward Fluid Macro-Step
#if !FROZEN_FLUID
        {
            for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
                sh_vxe[c] = 0.0f;
                sh_vye[c] = 0.0f;
                sh_vze[c] = 0.0f;
            }
            __syncthreads();

            if (!zero_force && tid < n_tis) {
                float fx = sh_f_acc_x[tid] * sh_inv_dticks;
                float fy = sh_f_acc_y[tid] * sh_inv_dticks;
                float fz = sh_f_acc_z[tid] * sh_inv_dticks;
                int p_off = (g * n_tis + tid) * 3;
                p2g_force_cell(
                    __ldg(&pos_tis_u[p_off + 0]),
                    __ldg(&pos_tis_u[p_off + 1]),
                    __ldg(&pos_tis_u[p_off + 2]),
                    fx, fy, fz,
                    sh_vxe, sh_vye, sh_vze
                );
            }
            __syncthreads();

            float om_nu = 1.0f - sh_nu;
            float ma = sh_mu_adv;
            for (int ss = 0; ss < fluid_substeps; ++ss) {
                for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
                    int ix = c >> 6, iy = (c >> 3) & 7, iz = c & 7;
                    float xc = ((float)ix + 0.5f) * 0.125f;
                    float yc = ((float)iy + 0.5f) * 0.125f;
                    float zc = ((float)iz + 0.5f) * 0.125f;

                    float vx_out = 0.0f;
                    if (ix >= 1) {
                        float ux = sh_grid_vx[c];
                        float uy = 0.25f * (get_vy(sh_grid_vy, ix - 1, iy, iz)     + get_vy(sh_grid_vy, ix, iy, iz)
                                          + get_vy(sh_grid_vy, ix - 1, iy + 1, iz) + get_vy(sh_grid_vy, ix, iy + 1, iz));
                        float uz = 0.25f * (get_vz(sh_grid_vz, ix - 1, iy, iz)     + get_vz(sh_grid_vz, ix, iy, iz)
                                          + get_vz(sh_grid_vz, ix - 1, iy, iz + 1) + get_vz(sh_grid_vz, ix, iy, iz + 1));
                        float avx = sample_vx(
                            sh_grid_vx,
                            fminf(1.0f, fmaxf(0.0f, (float)ix * 0.125f - ma * ux)),
                            fminf(1.0f, fmaxf(0.0f, yc - ma * uy)),
                            fminf(1.0f, fmaxf(0.0f, zc - ma * uz))
                        );
                        int c_xm = mac_idx(ix - 1, iy, iz);
                        vx_out = om_nu * avx + 0.5f * (sh_vxe[c_xm] + sh_vxe[c]);
                    }
                    sh_tmp_x[c] = vx_out;

                    float vy_out = 0.0f;
                    if (iy >= 1) {
                        float ux = 0.25f * (get_vx(sh_grid_vx, ix, iy - 1, iz) + get_vx(sh_grid_vx, ix + 1, iy - 1, iz)
                                          + get_vx(sh_grid_vx, ix, iy, iz)     + get_vx(sh_grid_vx, ix + 1, iy, iz));
                        float uy = sh_grid_vy[c];
                        float uz = 0.25f * (get_vz(sh_grid_vz, ix, iy - 1, iz)     + get_vz(sh_grid_vz, ix, iy, iz)
                                          + get_vz(sh_grid_vz, ix, iy - 1, iz + 1) + get_vz(sh_grid_vz, ix, iy, iz + 1));
                        float avy = sample_vy(
                            sh_grid_vy,
                            fminf(1.0f, fmaxf(0.0f, xc - ma * ux)),
                            fminf(1.0f, fmaxf(0.0f, (float)iy * 0.125f - ma * uy)),
                            fminf(1.0f, fmaxf(0.0f, zc - ma * uz))
                        );
                        int c_ym = mac_idx(ix, iy - 1, iz);
                        vy_out = om_nu * avy + 0.5f * (sh_vye[c_ym] + sh_vye[c]);
                    }
                    sh_tmp_y[c] = vy_out;

                    float vz_out = 0.0f;
                    if (iz >= 1) {
                        float ux = 0.25f * (get_vx(sh_grid_vx, ix, iy, iz - 1) + get_vx(sh_grid_vx, ix + 1, iy, iz - 1)
                                          + get_vx(sh_grid_vx, ix, iy, iz)     + get_vx(sh_grid_vx, ix + 1, iy, iz));
                        float uy = 0.25f * (get_vy(sh_grid_vy, ix, iy, iz - 1) + get_vy(sh_grid_vy, ix, iy + 1, iz - 1)
                                          + get_vy(sh_grid_vy, ix, iy, iz)     + get_vy(sh_grid_vy, ix, iy + 1, iz));
                        float uz = sh_grid_vz[c];
                        float avz = sample_vz(
                            sh_grid_vz,
                            fminf(1.0f, fmaxf(0.0f, xc - ma * ux)),
                            fminf(1.0f, fmaxf(0.0f, yc - ma * uy)),
                            fminf(1.0f, fmaxf(0.0f, (float)iz * 0.125f - ma * uz))
                        );
                        int c_zm = mac_idx(ix, iy, iz - 1);
                        vz_out = om_nu * avz + 0.5f * (sh_vze[c_zm] + sh_vze[c]);
                    }
                    sh_tmp_z[c] = vz_out;

                    sh_grid_p[c] = (1.0f - FIXED_GAMMA_P) * sh_grid_p[c];
                }
                __syncthreads();

                mac_box_spectral_solve(
                    tid, sh_mu_visc,
                    sh_tmp_x, sh_tmp_y, sh_tmp_z,
                    sh_grid_vx, sh_grid_vy, sh_grid_vz, sh_grid_p,
                    false, false
                );
            }

            if (tid < n_tis) {
                int p_off = (g * n_tis + tid) * 3;
                float px = __ldg(&pos_tis_u[p_off + 0]);
                float py = __ldg(&pos_tis_u[p_off + 1]);
                float pz = __ldg(&pos_tis_u[p_off + 2]);
                float pxc = fminf(0.9375f, fmaxf(0.0625f, px));
                float pyc = fminf(0.9375f, fmaxf(0.0625f, py));
                float pzc = fminf(0.9375f, fmaxf(0.0625f, pz));
                sh_vel_x[tid] = sample_vx(sh_grid_vx, pxc, py, pz);
                sh_vel_y[tid] = sample_vy(sh_grid_vy, px, pyc, pz);
                sh_vel_z[tid] = sample_vz(sh_grid_vz, px, py, pzc);
            }
            __syncthreads();
        }
#endif
    }

    // Write back persistent state
    if (tid < n_tis) {
        int bt = b * n_tis + tid;
        g_u[bt] = sh_u[tid];
        g_h[bt] = sh_h[tid];
        g_u_bar[bt] = sh_u_bar[tid];
        g_v_rms[bt] = sh_v_rms[tid];
        g_vel_x[bt] = sh_vel_x[tid];
        g_vel_y[bt] = sh_vel_y[tid];
        g_vel_z[bt] = sh_vel_z[tid];
        g_vel_fb_x[bt] = sh_vel_fb_x[tid];
        g_vel_fb_y[bt] = sh_vel_fb_y[tid];
        g_vel_fb_z[bt] = sh_vel_fb_z[tid];
    }
#if PLASTIC
    if (tid < n_mid_t) {
        #pragma unroll
        for (int r = 0; r < EDGES_PER_T; ++r) {
            int bo = b_mbase + r * n_mid_t + tid;
#if REG_WEK
            W_mL[bo] = w_r[r];
            e_mL[bo] = e_r[r];
#endif
        }
    }
    if (tid < a_edges) {
        int ai = b_abase + tid;
        W_aL[ai] = sh_mw[tid];
        e_aL[ai] = sh_me[tid];
    }
#endif
#if !FROZEN_FLUID
    for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
        int bg = b * MAC_CELLS + c;
        int ix = c >> 6, iy = (c >> 3) & 7, iz = c & 7;
        g_grid_p[bg] = sh_grid_p[c];
        g_grid_vx[bg] = (ix >= 1) ? sh_grid_vx[c] : 0.0f;
        g_grid_vy[bg] = (iy >= 1) ? sh_grid_vy[c] : 0.0f;
        g_grid_vz[bg] = (iz >= 1) ? sh_grid_vz[c] : 0.0f;
    }
#endif
    if (tid == 0) {
        g_r_bar[b] = sh_r_bar;
        g_r_sum[b] += sh_r_sum;
        g_rdy_cnt[b] += sh_rdy_cnt;
        g_dead_cnt[b] += sh_dead_cnt;
        if (g_echo_v_sum) g_echo_v_sum[b] += sh_echo_v_sum;
    }
}
"""
    return spec_consts + "\n" + defs + "\n" + helpers + "\n" + kernel


# ---------------------------------------------------------------------------
# NVRTC Compiler + Disk Cache + Zero-Spill Selector
# ---------------------------------------------------------------------------

def compile_t3_nvrtc_kernel(
    *,
    n_mid: int,
    k_syn: int,
    plastic: bool,
    frozen_fluid: bool,
    gpu_profile: str = "auto",
    strict_fp32: bool = True,
) -> tuple[ctypes.CDLL, ctypes.c_void_p, dict[str, Any]]:
    """Compile and cache zero-spill pure-FP32 NVRTC kernel for `(n_mid, k_syn, plastic, frozen_fluid)`."""
    nvrtc, nvcuda, nvrtc_name = _init_nvrtc()
    dev_idx = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(dev_idx)
    maj, min_ = int(props.major), int(props.minor)
    prof = resolve_t3_gpu_profile(gpu_profile, props)
    pl = int(bool(plastic))
    fr = int(bool(frozen_fluid))
    sf = int(bool(strict_fp32))

    key = (maj, min_, prof, int(n_mid), int(k_syn), pl, fr, sf)
    if key in _T3_KERNEL_CACHE:
        _, fn, attrs = _T3_KERNEL_CACHE[key]
        return nvcuda, fn, attrs

    cuda_ver = str(torch.version.cuda or "unknown")
    cache_dir_str = os.environ.get("AGI_NVRTC_CACHE_DIR", "").strip()
    cache_dir: Path | None = None
    if os.environ.get("AGI_NVRTC_DISABLE_CACHE", "").strip() != "1":
        cache_dir = Path(cache_dir_str) if cache_dir_str else (Path(tempfile.gettempdir()) / "agi_nvrtc_cache")

    cands = _t3_layout_candidates(int(n_mid), int(k_syn))
    max_optin = query_max_shared_optin(nvcuda, props, dev_idx=dev_idx)
    base_opts = ("--fmad=false",) if strict_fp32 else ()

    arch_attempts: list[tuple[str, str]] = [
        (f"--gpu-architecture=sm_{maj}{min_}", ".cubin"),
        (f"--gpu-architecture=compute_{maj}{min_}", ".ptx"),
    ]
    if maj >= 10:
        for fallback_sm in ("90", "89", "80"):
            arch_attempts.append((f"--gpu-architecture=compute_{fallback_sm}", ".ptx"))

    best_tuple: tuple[ctypes.c_void_p, ctypes.c_void_p, dict[str, Any]] | None = None

    for tpn, reg_wek, bt, min_blks in cands:
        src = build_t3_cuda_source(
            max_mid=int(n_mid),
            k_syn=int(k_syn),
            tpn=tpn,
            reg_wek=reg_wek,
            block_threads=bt,
            min_blks=min_blks,
            plastic=pl,
            frozen_fluid=fr,
        )
        digest = hashlib.sha256(
            f"t3_nvrtc_v1|{prof}|{nvrtc_name}|{cuda_ver}|sm_{maj}{min_}|"
            f"nm={n_mid}|k={k_syn}|tpn={tpn}|rw={reg_wek}|bt={bt}|mb={min_blks}|pl={pl}|fr={fr}|sf={sf}|{src}".encode("utf-8")
        ).hexdigest()[:32]

        raw_bytes: bytes | None = None
        if cache_dir is not None:
            for ext in (".cubin", ".ptx"):
                cpath = cache_dir / f"t3_nvrtc_{prof}_{digest}{ext}"
                if cpath.is_file():
                    raw_bytes = cpath.read_bytes()
                    break

        if not raw_bytes:
            last_err = ""
            chosen_ext = ".ptx"
            for arch_flag, ext in arch_attempts:
                prog = ctypes.c_void_p()
                rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode("utf-8"), b"t3_rollout.cu", 0, None, None)
                if rc != 0:
                    raise RuntimeError(f"nvrtcCreateProgram failed: rc={rc}")
                opts_l = [arch_flag.encode("utf-8"), *(o.encode("utf-8") for o in base_opts)]
                opts_arr = (ctypes.c_char_p * len(opts_l))(*opts_l)
                if nvrtc.nvrtcCompileProgram(prog, len(opts_l), opts_arr) == 0:
                    sz = ctypes.c_size_t()
                    if ext == ".cubin":
                        if nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(sz)) == 0 and sz.value > 0:
                            buf = ctypes.create_string_buffer(sz.value)
                            if nvrtc.nvrtcGetCUBIN(prog, ctypes.cast(buf, ctypes.c_void_p)) == 0:
                                raw_bytes = buf.raw
                                chosen_ext = ".cubin"
                    else:
                        if nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(sz)) == 0 and sz.value > 0:
                            buf = ctypes.create_string_buffer(sz.value)
                            if nvrtc.nvrtcGetPTX(prog, ctypes.cast(buf, ctypes.c_void_p)) == 0:
                                raw_bytes = buf.raw
                                chosen_ext = ".ptx"
                    nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
                    if raw_bytes:
                        break
                else:
                    lsz = ctypes.c_size_t()
                    nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(lsz))
                    lbuf = ctypes.create_string_buffer(max(1, lsz.value))
                    nvrtc.nvrtcGetProgramLog(prog, ctypes.cast(lbuf, ctypes.c_void_p))
                    last_err = lbuf.value.decode("utf-8", errors="replace")
                    nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

            if not raw_bytes:
                raise RuntimeError(f"NVRTC compile failed for T3 {prof} (tpn={tpn}, rw={reg_wek}):\n{last_err}")

            if cache_dir is not None:
                cache_dir.mkdir(parents=True, exist_ok=True)
                fd, tmp_name = tempfile.mkstemp(prefix=f".tmp_t3nv_{prof}_{digest}_", dir=str(cache_dir))
                with os.fdopen(fd, "wb") as f:
                    f.write(raw_bytes)
                os.replace(tmp_name, cache_dir / f"t3_nvrtc_{prof}_{digest}{chosen_ext}")

        img = ctypes.create_string_buffer(raw_bytes, len(raw_bytes))
        mod, fn = ctypes.c_void_p(), ctypes.c_void_p()
        rc_load = nvcuda.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(img, ctypes.c_void_p))
        if rc_load != 0:
            raise RuntimeError(f"cuModuleLoadData failed: rc={rc_load}")
        rc_fn = nvcuda.cuModuleGetFunction(ctypes.byref(fn), mod, b"t3_rollout_chunk")
        if rc_fn != 0:
            raise RuntimeError(f"cuModuleGetFunction failed: rc={rc_fn}")

        shm, loc, regs = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        nvcuda.cuFuncGetAttribute(ctypes.byref(shm), CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, fn)
        nvcuda.cuFuncGetAttribute(ctypes.byref(loc), CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, fn)
        nvcuda.cuFuncGetAttribute(ctypes.byref(regs), CU_FUNC_ATTRIBUTE_NUM_REGS, fn)
        nvcuda.cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100)

        blks_sm = ctypes.c_int()
        nvcuda.cuOccupancyMaxActiveBlocksPerMultiprocessor(
            ctypes.byref(blks_sm), fn, int(bt), ctypes.c_size_t(0)
        )

        attrs = {
            "profile": prof,
            "sm": f"sm_{maj}{min_}",
            "sm_count": int(props.multi_processor_count),
            "tpn": int(tpn),
            "reg_wek": int(reg_wek),
            "block_threads": int(bt),
            "shared_bytes": int(shm.value),
            "local_spill_bytes": int(loc.value),
            "num_regs": int(regs.value),
            "active_blks_per_sm": int(blks_sm.value),
            "strict_fp32": bool(strict_fp32),
            "plastic": bool(plastic),
            "frozen_fluid": bool(frozen_fluid),
        }
        best_tuple = (mod, fn, attrs)
        if int(shm.value) <= max_optin and int(loc.value) == 0 and int(blks_sm.value) >= 1:
            break

    assert best_tuple is not None
    _, _, final_attrs = best_tuple
    assert final_attrs["shared_bytes"] <= max_optin, f"T3 SMEM {final_attrs['shared_bytes']} > {max_optin}: {final_attrs}"
    assert final_attrs["local_spill_bytes"] == 0, f"T3 register spill detected: {final_attrs}"
    assert final_attrs["active_blks_per_sm"] >= 1, f"T3 zero active blocks/SM: {final_attrs}"

    _T3_KERNEL_CACHE[key] = best_tuple
    return nvcuda, best_tuple[1], final_attrs


# ---------------------------------------------------------------------------
# Exact Gumbel Stream & Coalesced Geometry Packing
# ---------------------------------------------------------------------------

def build_t3_gumbel_stream(
    *,
    n_k: int,
    b_size: int,
    action_dim: int = ACTION_DIM,
    gumbel_seed: int,
    paired_halves: bool,
    device: torch.device,
) -> torch.Tensor:
    """Pre-generate exact `(n_k, g_b, action_dim)` Gumbel noise matching `run_t3_rollout` tick-by-tick."""
    if paired_halves and b_size % 2 != 0:
        raise ValueError(f"paired_halves=True requires even batch size, got {b_size}")
    g_b = (b_size // 2) if paired_halves else int(b_size)
    g_act = torch.Generator(device=device).manual_seed(int(gumbel_seed))
    u_all = torch.empty((int(n_k), g_b, int(action_dim)), dtype=torch.float32, device=device)
    for idx_k in range(int(n_k)):
        u_all[idx_k].copy_(torch.rand((g_b, int(action_dim)), generator=g_act, device=device, dtype=torch.float32))
    return -torch.log(-torch.log(u_all.clamp(1e-6, 1.0 - 1e-6)))


def _pack_t3_coalesced_geometry(
    *,
    geom: dict[str, Any],
    n_mid: int,
    k_syn: int,
    tpn: int,
) -> dict[str, Any]:
    """Pack `(U, ...)` geometry into coalesced float4/float buffers cached on `geom`."""
    cache: dict[int, dict[str, Any]] = geom.setdefault("_nvrtc_packed", {})
    if tpn in cache:
        return cache[tpn]

    if geom.get("_t3_geom_dedup_valid", False):
        geom_id_b = geom["_geom_id_b"]
        pos_tis_u = geom["_pos_tis_u"].contiguous()
        syn_nb_u = geom["_syn_nb_u"]
        u_ji_u = geom["_u_ji_u"]
    else:
        b_size = int(geom["pos_tis"].shape[0])
        dev = geom["pos_tis"].device
        geom_id_b = torch.arange(b_size, dtype=torch.int32, device=dev)
        pos_tis_u = geom["pos_tis"].contiguous()
        syn_nb_u = geom["syn_nb"]
        u_ji_u = geom["u_ji"]

    u_cnt = int(pos_tis_u.shape[0])
    edges_per_t = k_syn // tpn
    n_mid_t = n_mid * tpn

    # Mid synapses: (U, n_mid, k_syn, 3/1) -> (U, edges, n_mid * tpn, 4)
    u_mid = u_ji_u[:, :n_mid, :, :].reshape(u_cnt, n_mid, tpn, edges_per_t, 3).permute(0, 3, 1, 2, 4)
    nb_mid = syn_nb_u[:, :n_mid, :].to(torch.int32).reshape(u_cnt, n_mid, tpn, edges_per_t).permute(0, 3, 1, 2)
    nb_mid_f = nb_mid.view(torch.float32).unsqueeze(-1)
    syn_u4_mL = torch.cat([u_mid, nb_mid_f], dim=-1).reshape(u_cnt, edges_per_t, n_mid_t, 4).contiguous()

    # k_syn_hat depends on per-genome l_syn, so pack per-organism (B, ...)
    k_syn_mL, k_syn_aL = _pack_state_mL_aL(geom["k_syn_hat"], n_mid=n_mid, k_syn=k_syn, tpn=tpn)

    # Motor synapses: (U, ACTION_DIM * k_syn, 4)
    u_a = u_ji_u[:, n_mid:, :, :]
    nb_a_f = syn_nb_u[:, n_mid:, :].to(torch.int32).view(torch.float32).unsqueeze(-1)
    syn_u4_aL = torch.cat([u_a, nb_a_f], dim=-1).reshape(u_cnt, ACTION_DIM * k_syn, 4).contiguous()

    packed = {
        "geom_id_b": geom_id_b.to(torch.int32).contiguous(),
        "pos_tis_u": pos_tis_u.to(torch.float32).contiguous(),
        "syn_u4_mL": syn_u4_mL,
        "k_syn_mL": k_syn_mL.to(torch.float32).contiguous(),
        "syn_u4_aL": syn_u4_aL,
        "k_syn_aL": k_syn_aL.to(torch.float32).contiguous(),
    }
    cache[tpn] = packed
    return packed


def _pack_state_mL_aL(
    t: torch.Tensor,
    *,
    n_mid: int,
    k_syn: int,
    tpn: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack `(B, n_tis, k_syn)` tensor into coalesced `(B, edges_per_t, n_mid*tpn)` and `(B, 4*k_syn)`."""
    b_size = int(t.shape[0])
    edges_per_t = k_syn // tpn
    t_mL = (
        t[:, :n_mid, :]
        .reshape(b_size, n_mid, tpn, edges_per_t)
        .permute(0, 3, 1, 2)
        .reshape(b_size, edges_per_t, n_mid * tpn)
        .contiguous()
    )
    t_aL = t[:, n_mid:, :].reshape(b_size, ACTION_DIM * k_syn).contiguous()
    return t_mL, t_aL


def _unpack_state_mL_aL(
    t_mL: torch.Tensor,
    t_aL: torch.Tensor,
    *,
    n_mid: int,
    k_syn: int,
    tpn: int,
) -> torch.Tensor:
    """Inverse of `_pack_state_mL_aL`, returning `(B, n_tis, k_syn)`."""
    b_size = int(t_mL.shape[0])
    edges_per_t = k_syn // tpn
    m = t_mL.reshape(b_size, edges_per_t, n_mid, tpn).permute(0, 2, 3, 1).reshape(b_size, n_mid, k_syn)
    a = t_aL.reshape(b_size, ACTION_DIM, k_syn)
    return torch.cat([m, a], dim=1).contiguous()


# ---------------------------------------------------------------------------
# CUDA Rollout Launcher (Exact Match with `t3_slow_vortex.run_t3_rollout`)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_t3_rollout_cuda(
    *,
    state: dict[str, torch.Tensor],
    geom: dict[str, Any],
    stream: Any,
    k_start: int = 0,
    k_end: int | None = None,
    plastic: bool = True,
    frozen_fluid: bool = False,
    zero_force: bool = False,
    no_fwd_flow: bool = False,
    zero_echo: bool = False,
    omit_cue1: bool = False,
    omit_sensory: bool = False,
    use_gumbel: bool = True,
    gumbel_seed: int = 12345,
    paired_halves: bool = False,
    shuffled_rewards: torch.Tensor | None = None,
    fluid_substeps: int = 1,
    echo_steps: int = 2,
    mid_glob_weight: float = 0.0,
    record_traces: bool = False,
    gpu_profile: str = "auto",
) -> dict[str, Any]:
    """Execute T3 rollout via pure-FP32 NVRTC CUDA kernel and update `state` in-place."""
    from experiments.genomic_agent.litmus_worlds import PHASE_CUE1
    from t1_slow_vortex import compute_box_flow_diagnostics

    enforce_pure_fp32()
    dev = state["W"].device
    if dev.type != "cuda":
        raise RuntimeError(f"run_t3_rollout_cuda requires CUDA device, got {dev}")

    b_size = int(state["W"].shape[0])
    n_mid = int(geom["n_mid"])
    n_tis = int(geom["n_tis"])
    k_syn = int(geom["k_syn"])
    t_end = int(stream.total_ticks if k_end is None else k_end)
    n_k = t_end - int(k_start)

    if paired_halves and b_size % 2 != 0:
        raise ValueError(f"paired_halves=True requires even batch size, got {b_size}")

    nvcuda, fn, attrs = compile_t3_nvrtc_kernel(
        n_mid=n_mid,
        k_syn=k_syn,
        plastic=plastic,
        frozen_fluid=frozen_fluid,
        gpu_profile=gpu_profile,
        strict_fp32=True,
    )
    tpn = int(attrs["tpn"])
    bt = int(attrs["block_threads"])
    packed_g = _pack_t3_coalesced_geometry(geom=geom, n_mid=n_mid, k_syn=k_syn, tpn=tpn)

    W_mL, W_aL = _pack_state_mL_aL(state["W"], n_mid=n_mid, k_syn=k_syn, tpn=tpn)
    e_mL, e_aL = _pack_state_mL_aL(state["e_mat"], n_mid=n_mid, k_syn=k_syn, tpn=tpn)

    u = state["u"].to(torch.float32).contiguous().clone()
    h = state["h"].to(torch.float32).contiguous().clone()
    u_bar = state["u_bar"].to(torch.float32).contiguous().clone()
    v_rms = state["v_rms"].to(torch.float32).contiguous().clone()
    vel_x = state["vel"][..., 0].to(torch.float32).contiguous().clone()
    vel_y = state["vel"][..., 1].to(torch.float32).contiguous().clone()
    vel_z = state["vel"][..., 2].to(torch.float32).contiguous().clone()
    vel_fb_x = state["vel_fb"][..., 0].to(torch.float32).contiguous().clone()
    vel_fb_y = state["vel_fb"][..., 1].to(torch.float32).contiguous().clone()
    vel_fb_z = state["vel_fb"][..., 2].to(torch.float32).contiguous().clone()
    grid_p = state["grid_p"].to(torch.float32).contiguous().clone()
    grid_vx = state["grid_vx"].to(torch.float32).contiguous().clone()
    grid_vy = state["grid_vy"].to(torch.float32).contiguous().clone()
    grid_vz = state["grid_vz"].to(torch.float32).contiguous().clone()
    r_bar = state["r_bar"].to(torch.float32).contiguous().clone()

    d_ticks_i = geom["d_ticks"].reshape(b_size).to(device=dev, dtype=torch.int32).contiguous()
    max_d = int(d_ticks_i.max().item())
    # LPT ordering (longest d_ticks first) for SM wave tail balance
    blk_order = torch.argsort(d_ticks_i, descending=True).to(torch.int32).contiguous()

    obs_eff = stream.obs_unit.to(device=dev, dtype=torch.float32)
    if (not omit_sensory) and omit_cue1 and stream.phase_unit is not None:
        is_cue1 = (stream.phase_unit == PHASE_CUE1)[..., None]
        obs_eff = torch.where(is_cue1, torch.zeros_like(obs_eff), obs_eff)
    obs_eff = obs_eff.contiguous()
    tgt_unit_i = stream.target_unit.to(device=dev, dtype=torch.int32).contiguous()
    rdy_unit_u8 = stream.ready_unit.to(device=dev, dtype=torch.uint8).contiguous()
    rdy_any_k_u8 = stream.ready_unit.any(dim=1).to(device=dev, dtype=torch.uint8).contiguous()

    if use_gumbel and n_k > 0:
        gumbel_all = build_t3_gumbel_stream(
            n_k=n_k, b_size=b_size, gumbel_seed=gumbel_seed, paired_halves=paired_halves, device=dev
        ).contiguous()
    else:
        gumbel_all = torch.zeros((1,), dtype=torch.float32, device=dev)
    g_b = (b_size // 2) if paired_halves else b_size

    has_shuf = shuffled_rewards is not None
    shuf_r = (
        shuffled_rewards.to(device=dev, dtype=torch.float32).contiguous()
        if has_shuf
        else torch.zeros((1,), dtype=torch.float32, device=dev)
    )

    a_act_b = geom["a_act"].reshape(b_size).to(device=dev, dtype=torch.float32).contiguous()
    lam_u_b = geom["lam_u"].reshape(b_size).to(device=dev, dtype=torch.float32).contiguous()
    temp_act_b = geom["temp_act"].reshape(b_size).to(device=dev, dtype=torch.float32).contiguous()
    eta_w_b = geom["eta_w"].reshape(b_size).to(device=dev, dtype=torch.float32).contiguous()
    lam_w_b = geom["lam_w"].reshape(b_size).to(device=dev, dtype=torch.float32).contiguous()
    lam_e_trial_b = geom["lam_e_trial"].reshape(b_size).to(device=dev, dtype=torch.float32).contiguous()
    lam_ubar_b = geom["lam_ubar"].reshape(b_size).to(device=dev, dtype=torch.float32).contiguous()
    lam_r_b = geom["lam_r"].reshape(b_size).to(device=dev, dtype=torch.float32).contiguous()
    nu_b = geom["nu"].reshape(b_size).to(device=dev, dtype=torch.float32).contiguous()
    mu_visc_b = geom["mu_visc"].reshape(b_size).to(device=dev, dtype=torch.float32).contiguous()
    mu_adv_b = geom["mu_adv"].reshape(b_size).to(device=dev, dtype=torch.float32).contiguous()
    c_f_b = geom["c_f"].reshape(b_size).to(device=dev, dtype=torch.float32).contiguous()
    c_v2u_b = geom["c_v2u"].reshape(b_size).to(device=dev, dtype=torch.float32).contiguous()
    c_fb_b = geom["c_fb"].reshape(b_size).to(device=dev, dtype=torch.float32).contiguous()
    beta_echo_b = geom["beta_echo"].reshape(b_size).to(device=dev, dtype=torch.float32).contiguous()

    r_sum = torch.zeros((b_size,), dtype=torch.float32, device=dev)
    rdy_cnt = torch.zeros((b_size,), dtype=torch.float32, device=dev)
    dead_cnt = torch.zeros((b_size,), dtype=torch.float32, device=dev)
    echo_v_sum = torch.zeros((b_size,), dtype=torch.float64, device=dev)

    rec_rew = torch.empty((max(1, n_k), b_size), dtype=torch.float32, device=dev) if record_traces else None
    rec_cm = torch.empty((max(1, n_k), b_size), dtype=torch.uint8, device=dev) if record_traces else None
    rec_ht = torch.empty((max(1, n_k), b_size), dtype=torch.uint8, device=dev) if record_traces else None

    chunk_trials = suggest_t3_chunk_trials(
        max_d,
        b_size=b_size,
        total_ticks=max(1, n_k),
        gpu_profile=gpu_profile,
        sm_count=int(attrs["sm_count"]),
    )
    stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)

    def _p_i(val: int) -> ctypes.c_int:
        return ctypes.c_int(int(val))

    def _p_f(val: float) -> ctypes.c_float:
        return ctypes.c_float(float(val))

    def _p_ptr(t: torch.Tensor | None) -> ctypes.c_void_p:
        return ctypes.c_void_p(0 if t is None else t.data_ptr())

    allow_echo = plastic and (not frozen_fluid) and (not zero_echo)
    echo_cnt = int(rdy_any_k_u8[int(k_start) : t_end].sum().item()) if (allow_echo and n_k > 0) else 0

    for ck_start in range(int(k_start), t_end, chunk_trials):
        ck_end = min(t_end, ck_start + chunk_trials)
        args = [
            _p_i(ck_start),
            _p_i(ck_end),
            _p_i(int(k_start)),
            _p_i(b_size),
            _p_i(n_mid),
            _p_i(n_tis),
            _p_i(int(stream.b_unit)),
            _p_i(int(omit_sensory)),
            _p_i(int(zero_force)),
            _p_i(int(no_fwd_flow)),
            _p_i(int(zero_echo)),
            _p_i(int(use_gumbel)),
            _p_i(g_b),
            _p_i(int(paired_halves)),
            _p_i(int(has_shuf)),
            _p_i(max(1, int(fluid_substeps))),
            _p_i(max(1, int(echo_steps))),
            _p_f(float(stream.r_hit)),
            _p_f(float(stream.r_miss)),
            _p_f(float(stream.r_off)),
            _p_f(float(mid_glob_weight)),
            _p_ptr(blk_order),
            _p_ptr(packed_g["geom_id_b"]),
            _p_ptr(d_ticks_i),
            _p_ptr(obs_eff),
            _p_ptr(tgt_unit_i),
            _p_ptr(rdy_unit_u8),
            _p_ptr(rdy_any_k_u8),
            _p_ptr(gumbel_all),
            _p_ptr(shuf_r),
            _p_ptr(packed_g["pos_tis_u"]),
            _p_ptr(packed_g["syn_u4_mL"]),
            _p_ptr(packed_g["k_syn_mL"]),
            _p_ptr(packed_g["syn_u4_aL"]),
            _p_ptr(packed_g["k_syn_aL"]),
            _p_ptr(a_act_b),
            _p_ptr(lam_u_b),
            _p_ptr(temp_act_b),
            _p_ptr(eta_w_b),
            _p_ptr(lam_w_b),
            _p_ptr(lam_e_trial_b),
            _p_ptr(lam_ubar_b),
            _p_ptr(lam_r_b),
            _p_ptr(nu_b),
            _p_ptr(mu_visc_b),
            _p_ptr(mu_adv_b),
            _p_ptr(c_f_b),
            _p_ptr(c_v2u_b),
            _p_ptr(c_fb_b),
            _p_ptr(beta_echo_b),
            _p_ptr(W_mL),
            _p_ptr(e_mL),
            _p_ptr(W_aL),
            _p_ptr(e_aL),
            _p_ptr(u),
            _p_ptr(h),
            _p_ptr(u_bar),
            _p_ptr(v_rms),
            _p_ptr(vel_x),
            _p_ptr(vel_y),
            _p_ptr(vel_z),
            _p_ptr(vel_fb_x),
            _p_ptr(vel_fb_y),
            _p_ptr(vel_fb_z),
            _p_ptr(grid_p),
            _p_ptr(grid_vx),
            _p_ptr(grid_vy),
            _p_ptr(grid_vz),
            _p_ptr(r_bar),
            _p_ptr(r_sum),
            _p_ptr(rdy_cnt),
            _p_ptr(dead_cnt),
            _p_ptr(echo_v_sum),
            _p_ptr(rec_rew),
            _p_ptr(rec_cm),
            _p_ptr(rec_ht),
        ]
        kparams = (ctypes.c_void_p * len(args))(*(ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args))
        rc = nvcuda.cuLaunchKernel(
            fn,
            b_size, 1, 1,
            bt, 1, 1,
            0, stream_ptr,
            kparams, None,
        )
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel failed for T3 chunk [{ck_start}, {ck_end}): rc={rc}")

    W_out = _unpack_state_mL_aL(W_mL, W_aL, n_mid=n_mid, k_syn=k_syn, tpn=tpn)
    e_out = _unpack_state_mL_aL(e_mL, e_aL, n_mid=n_mid, k_syn=k_syn, tpn=tpn)

    state["W"].copy_(W_out)
    state["e_mat"].copy_(e_out)
    state["u"].copy_(u)
    state["h"].copy_(h)
    state["u_bar"].copy_(u_bar)
    state["v_rms"].copy_(v_rms)
    state["vel"].copy_(torch.stack([vel_x, vel_y, vel_z], dim=-1))
    state["vel_fb"].copy_(torch.stack([vel_fb_x, vel_fb_y, vel_fb_z], dim=-1))
    state["grid_p"].copy_(grid_p)
    state["grid_vx"].copy_(grid_vx)
    state["grid_vy"].copy_(grid_vy)
    state["grid_vz"].copy_(grid_vz)
    state["r_bar"].copy_(r_bar)

    flow_diag = compute_box_flow_diagnostics(state["grid_vx"], state["grid_vy"], state["grid_vz"], state["vel"])
    if echo_cnt > 0:
        flow_diag["echo_v_rms"] = float((echo_v_sum.sum().item()) / float(b_size * n_tis * echo_cnt))
    else:
        flow_diag["echo_v_rms"] = 0.0

    out: dict[str, Any] = {
        "mean_return_per_ready": (r_sum / rdy_cnt.clamp_min(1.0)),
        "dead_motor_frac": float((dead_cnt / rdy_cnt.clamp_min(1.0)).mean().item()),
        "flow_diag": flow_diag,
        "cuda_attrs": attrs,
    }
    if record_traces:
        out["rec_rew"] = rec_rew
        out["rec_cm"] = rec_cm.bool()
        out["rec_ht"] = rec_ht.bool()
    return out


# ---------------------------------------------------------------------------
# 15-Variant Pure-FP32 CUDA vs PyTorch Parity Audit + 1-Gen Benchmark
# ---------------------------------------------------------------------------

def verify_t3_cuda_parity(
    *,
    era_len: int = 80,
    n_mid: int = 192,
    k_syn: int = 32,
    max_d: int = 24,
    tol: float = 1e-5,
    gpu_profile: str = "auto",
) -> dict[str, Any]:
    """Verify bit-faithful FP32 parity across 15 world/ablation variants + extra edge cases."""
    import t3_slow_vortex as t3

    enforce_pure_fp32()
    if not torch.cuda.is_available():
        raise RuntimeError("verify_t3_cuda_parity requires a CUDA GPU.")
    dev = torch.device("cuda")

    base = t3.make_t3_init_center()
    rng = torch.Generator(device="cpu").manual_seed(20261209)
    raw = (base[None, :] + 0.45 * torch.randn((4, t3.T3_DIM), generator=rng, dtype=torch.float32)).to(dev)
    raw[0] = base.to(dev)
    raw[1, 14] = 0.0   # c_f = 0 edge case
    raw[2, 16] = 0.0   # c_fb = 0 edge case
    b_seeds = [5101, 5102, 5101, 5103]

    variants_by_world: dict[str, list[tuple[str, dict[str, Any]]]] = {
        "mirror_a": [
            ("full", {}),
            ("frozen_fluid", {"frozen_fluid": True}),
            ("no_fwd_flow", {"no_fwd_flow": True}),
            ("no_echo", {"zero_echo": True}),
            ("zero_force", {"zero_force": True}),
            ("no_plasticity", {"plastic": False}),
            ("shuffled_reward", {"shuffled": True}),
            ("omit_cue1", {"omit_cue1": True}),
            ("omit_sensory", {"omit_sensory": True}),
            ("paired_halves_gumbel", {"paired_halves": True, "gumbel_seed": 777}),
            ("mid_glob_substeps2", {"mid_glob_weight": 0.25, "fluid_substeps": 2, "use_gumbel": False}),
        ],
        "mirror_s_long": [
            ("full", {}),
            ("frozen_fluid", {"frozen_fluid": True}),
            ("no_fwd_flow", {"no_fwd_flow": True}),
            ("no_echo", {"zero_echo": True}),
            ("zero_force", {"zero_force": True}),
            ("no_plasticity", {"plastic": False}),
            ("shuffled_reward", {"shuffled": True}),
        ],
    }

    report: dict[str, Any] = {}
    state_keys = (
        "W", "e_mat", "u", "h", "u_bar", "v_rms", "vel", "vel_fb",
        "grid_p", "grid_vx", "grid_vy", "grid_vz", "r_bar",
    )

    for w_tag, cases in variants_by_world.items():
        stream = t3.build_t1_stream(w_tag, [101, 202], split="eval", era_len=era_len, device=dev)
        shuf_t = torch.full((stream.total_ticks, stream.b_unit), stream.r_miss, dtype=torch.float32, device=dev)
        for cname, kw in cases:
            kw_run = dict(kw)
            if kw_run.pop("shuffled", False):
                kw_run["shuffled_rewards"] = shuf_t

            st_py, gm_py = t3.init_t3_batch(
                raw_genomes=raw, birth_seeds=b_seeds, n_mid=n_mid, k_syn=k_syn, max_d=max_d, device=dev
            )
            st_cu, gm_cu = t3.init_t3_batch(
                raw_genomes=raw, birth_seeds=b_seeds, n_mid=n_mid, k_syn=k_syn, max_d=max_d, device=dev
            )

            res_py = t3.run_t3_rollout(
                state=st_py, geom=gm_py, stream=stream, record_traces=True, backend="pytorch", **kw_run
            )
            res_cu = run_t3_rollout_cuda(
                state=st_cu, geom=gm_cu, stream=stream, record_traces=True, gpu_profile=gpu_profile, **kw_run
            )

            hit_diff = int((res_py["rec_ht"] != res_cu["rec_ht"]).sum().item())
            cm_diff = int((res_py["rec_cm"] != res_cu["rec_cm"]).sum().item())
            rew_diff = float((res_py["rec_rew"] - res_cu["rec_rew"]).abs().max().item())
            echo_diff = abs(float(res_py["flow_diag"]["echo_v_rms"]) - float(res_cu["flow_diag"]["echo_v_rms"]))
            diffs = {k: float((st_py[k] - st_cu[k]).abs().max().item()) for k in state_keys}
            max_diff = max(rew_diff, echo_diff, *diffs.values())

            assert hit_diff == 0 and cm_diff == 0, f"{w_tag}/{cname}: hit_diff={hit_diff}, cm_diff={cm_diff}"
            assert max_diff <= tol, f"{w_tag}/{cname}: max_diff={max_diff:.3e} > tol={tol:.3e} | diffs={diffs}"

            key = f"{w_tag}/{cname}"
            report[key] = {
                "hit_diff": hit_diff,
                "max_diff": round(max_diff, 10),
                "spill_bytes": int(res_cu["cuda_attrs"]["local_spill_bytes"]),
            }
            print(
                f"  [PARITY] {key:32s} | hit_diff={hit_diff} | max_diff={max_diff:.3e} "
                f"| spill={res_cu['cuda_attrs']['local_spill_bytes']}B PASS",
                flush=True,
            )

    return report


def bench_t3_cuda_gen(
    *,
    world_tag: str = "mirror_a",
    n_pop: int = 48,
    n_dev: int = 4,
    era_len: int = 1200,
    n_mid: int = 192,
    k_syn: int = 32,
    max_d: int = 24,
    gpu_profile: str = "auto",
) -> dict[str, Any]:
    """Benchmark 1 full paired SHADE generation (`B = 2 * n_pop * n_dev = 384`, `3600` ticks)."""
    import t3_slow_vortex as t3

    enforce_pure_fp32()
    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    prof = resolve_t3_gpu_profile(gpu_profile, props)
    par_seeds = recommended_parallel_seeds(props, gpu_profile=prof)

    rng = torch.Generator(device="cpu").manual_seed(123)
    center = t3.make_t3_init_center()
    pop = (center[None, :] + 0.55 * torch.randn((2 * n_pop, t3.T3_DIM), generator=rng, dtype=torch.float32)).to(dev)
    rep_pop = pop.repeat_interleave(n_dev, dim=0)
    dev_seeds = list(t3.dynamic_dev_seeds(0, 1, n_dev))
    b_half = [1009 + i * 37 + w for i in range(n_pop) for w in range(n_dev)]
    b_seeds = b_half + b_half

    # Warmup compile + stream build
    stream = t3.build_t1_stream(world_tag, dev_seeds, split="dev", era_len=era_len, device=dev)
    st0, gm0 = t3.init_t3_batch(raw_genomes=rep_pop, birth_seeds=b_seeds, n_mid=n_mid, k_syn=k_syn, max_d=max_d, device=dev)
    res0 = run_t3_rollout_cuda(
        state=st0, geom=gm0, stream=stream, paired_halves=True, record_traces=True, gpu_profile=gpu_profile
    )
    torch.cuda.synchronize()

    # Timed 1 generation (including init + rollout)
    t0 = time.perf_counter()
    st, gm = t3.init_t3_batch(raw_genomes=rep_pop, birth_seeds=b_seeds, n_mid=n_mid, k_syn=k_syn, max_d=max_d, device=dev)
    res = run_t3_rollout_cuda(
        state=st, geom=gm, stream=stream, paired_halves=True, record_traces=True, gpu_profile=gpu_profile
    )
    torch.cuda.synchronize()
    gen_sec = time.perf_counter() - t0

    attrs = res["cuda_attrs"]
    est_train_min = (60.0 * gen_sec) / 60.0
    est_6seed_min = (6.0 / float(par_seeds)) * est_train_min
    print(
        f"[BENCH] GPU={props.name} (prof={prof}, SMs={props.multi_processor_count}) "
        f"| B={rep_pop.shape[0]} ticks={stream.total_ticks} max_d={max_d} "
        f"| bt={attrs['block_threads']} tpn={attrs['tpn']} rw={attrs['reg_wek']} "
        f"regs={attrs['num_regs']} shm={attrs['shared_bytes']}B spill={attrs['local_spill_bytes']}B "
        f"blks/sm={attrs['active_blks_per_sm']} "
        f"| 1-gen={gen_sec:.2f}s | est train(1seed)~{est_train_min:.1f}m | est 6seed({par_seeds}x)~{est_6seed_min:.1f}m",
        flush=True,
    )
    return {
        "gpu": props.name,
        "profile": prof,
        "sm_count": int(props.multi_processor_count),
        "recommended_parallel_seeds": par_seeds,
        "gen_sec": round(gen_sec, 3),
        "est_train_1seed_min": round(est_train_min, 2),
        "est_6seed_suite_min": round(est_6seed_min, 2),
        "cuda_attrs": attrs,
    }
