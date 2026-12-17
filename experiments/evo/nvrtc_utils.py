"""Zero-dependency ctypes NVRTC + CUDA driver compiler, disk cache, and module pool."""

from __future__ import annotations

import ctypes
import ctypes.util
import glob
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import threading
from typing import Any

import torch


CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK: int = 0
CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES: int = 1
CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES: int = 2
CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES: int = 3
CU_FUNC_ATTRIBUTE_NUM_REGS: int = 4
CU_FUNC_ATTRIBUTE_PTX_VERSION: int = 5
CU_FUNC_ATTRIBUTE_BINARY_VERSION: int = 6

ALL_GPU_PROFILES: tuple[str, ...] = (
    "auto",
    "sm89",
    "4060ti",
    "4090",
    "l4",
    "sm120",
    "g4",
    "generic",
)

_INIT_LOCK = threading.RLock()
_NVRTC_DLL: ctypes.CDLL | None = None
_CUDA_DLL: ctypes.CDLL | None = None
_NVRTC_DLL_NAME: str = ""


def enforce_pure_fp32() -> None:
    """Disable TF32 on PyTorch CUDA/cuDNN backends for strict IEEE-754 binary32 parity."""
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")


def detect_gpu_profile(
    gpu_profile: str = "auto",
    props: Any | None = None,
    *,
    device: torch.device | str | int | None = None,
) -> str:
    """Resolve hardware profile tag (`'sm89'`, `'4090'`, `'l4'`, `'sm120'`, `'generic'`, or `'sm{maj}{min}'`)."""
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
        raise ValueError(f"Unsupported gpu_profile: {gpu_profile!r} (expected one of {ALL_GPU_PROFILES})")

    if props is None:
        if torch.cuda.is_available():
            if device is None:
                dev_idx = torch.cuda.current_device()
            elif isinstance(device, int):
                dev_idx = int(device)
            else:
                dev = torch.device(device)
                dev_idx = torch.cuda.current_device() if dev.index is None else int(dev.index)
            props = torch.cuda.get_device_properties(dev_idx)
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


def _resolve_device_arch(device: torch.device | str | int | None = None) -> tuple[int, int, str]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; cannot resolve CUDA device architecture.")
    if device is None:
        dev_idx = torch.cuda.current_device()
    elif isinstance(device, int):
        dev_idx = int(device)
    else:
        dev = torch.device(device)
        dev_idx = torch.cuda.current_device() if dev.index is None else int(dev.index)
    props = torch.cuda.get_device_properties(dev_idx)
    maj, min_ = int(props.major), int(props.minor)
    return maj, min_, f"sm_{maj}{min_}"


def get_nvrtc_dll_name() -> str:
    """Return the loaded NVRTC shared-library filename (initializing NVRTC if needed)."""
    init_nvrtc()
    return _NVRTC_DLL_NAME


def get_nvrtc_cache_dir(default_subdir: str = "_nvrtc_cache") -> Path:
    """Resolve the active NVRTC disk cache directory (honoring `AGI_NVRTC_CACHE_DIR` / `NVRTC_CACHE_DIR`)."""
    env_dir = os.environ.get("AGI_NVRTC_CACHE_DIR", "").strip() or os.environ.get("NVRTC_CACHE_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    repo_root = Path(__file__).resolve().parents[2]
    if (repo_root / "experiments").is_dir():
        return repo_root / "data" / "evo" / default_subdir
    return Path(tempfile.gettempdir()) / "agi_evo_nvrtc_cache"


def init_nvrtc(device: torch.device | str | int | None = None) -> tuple[ctypes.CDLL, ctypes.CDLL, str]:
    """Load NVRTC and CUDA driver (`nvcuda.dll` / `libcuda.so`) and return `(nvrtc_dll, cuda_dll, arch_tag)`."""
    global _NVRTC_DLL, _CUDA_DLL, _NVRTC_DLL_NAME
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; cannot initialize NVRTC kernel backend.")

    with _INIT_LOCK:
        if _NVRTC_DLL is not None and _CUDA_DLL is not None:
            _, _, arch_tag = _resolve_device_arch(device)
            return _NVRTC_DLL, _CUDA_DLL, arch_tag

        # Ensure primary CUDA context is initialized before loading/calling driver APIs.
        if device is None:
            torch.zeros(1, device="cuda").item()
        elif isinstance(device, int):
            torch.zeros(1, device=torch.device("cuda", device)).item()
        else:
            dev = torch.device(device)
            torch.zeros(1, device=dev if dev.type == "cuda" else "cuda").item()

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

        # Strict c_void_p prototypes for all binary image & log buffers (never c_char_p for cuModuleLoadData).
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
        if hasattr(nvrtc, "nvrtcGetCUBINSize") and hasattr(nvrtc, "nvrtcGetCUBIN"):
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
        nvcuda.cuModuleUnload.argtypes = [ctypes.c_void_p]
        nvcuda.cuModuleUnload.restype = ctypes.c_int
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
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
        ]
        nvcuda.cuLaunchKernel.restype = ctypes.c_int

        _NVRTC_DLL = nvrtc
        _CUDA_DLL = nvcuda
        _NVRTC_DLL_NAME = nvrtc_name
        _, _, arch_tag = _resolve_device_arch(device)
        return nvrtc, nvcuda, arch_tag


def _cache_disabled() -> bool:
    return (
        os.environ.get("NVRTC_DISABLE_CACHE", "").strip() == "1"
        or os.environ.get("AGI_NVRTC_DISABLE_CACHE", "").strip() == "1"
    )


def compile_nvrtc_image(
    src: str,
    *,
    cache_dir: Path | str | None = None,
    prefix: str = "evo",
    extra_opts: tuple[str, ...] = (),
    use_fast_math: bool = False,
    cu_name: str | bytes = "evo_kernel.cu",
    device: torch.device | str | int | None = None,
) -> tuple[bytes, bool, str]:
    """Compile CUDA C++ source via NVRTC with atomic SHA-256 disk caching.

    Tries `sm_{major}{minor}` `.cubin` compilation first and falls back to
    `compute_{major}{minor}` `.ptx`. Defaults to `--fmad=false` when
    `use_fast_math` is `False`.

    Returns:
        `(image_bytes, cache_hit, image_kind)` where `cache_hit` is `True` when
        loaded from disk cache and `image_kind` is `"cubin"` or `"ptx"`.
    """
    nvrtc, _, arch_tag = init_nvrtc(device=device)
    maj, min_, _ = _resolve_device_arch(device)
    cuda_ver = str(torch.version.cuda or "unknown")

    opts_base: list[str] = []
    if use_fast_math:
        opts_base.append("--use_fast_math")
    elif not any(str(o).startswith("--fmad") for o in extra_opts):
        opts_base.append("--fmad=false")
    opts_base.extend(str(o) for o in extra_opts)

    digest_input = (
        f"{_NVRTC_DLL_NAME}|{cuda_ver}|{arch_tag}|"
        f"fast_math={int(bool(use_fast_math))}|opts={' '.join(opts_base)}|{src}"
    ).encode("utf-8")
    digest = hashlib.sha256(digest_input).hexdigest()[:32]

    disable_cache = _cache_disabled()
    cdir = get_nvrtc_cache_dir() if cache_dir is None else Path(cache_dir)
    if not disable_cache:
        for ext in (".cubin", ".ptx"):
            cpath = cdir / f"{prefix}_{digest}{ext}"
            if cpath.is_file():
                cached = cpath.read_bytes()
                if cached:
                    return cached, True, ext.lstrip(".")

    cu_bytes = cu_name.encode("utf-8") if isinstance(cu_name, str) else bytes(cu_name)
    raw_bytes: bytes | None = None
    used_ext = ".cubin"

    has_cubin = hasattr(nvrtc, "nvrtcGetCUBINSize") and hasattr(nvrtc, "nvrtcGetCUBIN")
    if has_cubin:
        prog = ctypes.c_void_p()
        rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode("utf-8"), cu_bytes, 0, None, None)
        if rc != 0:
            raise RuntimeError(f"nvrtcCreateProgram({prefix}) failed with rc={rc}")
        try:
            sm_opts = [f"--gpu-architecture=sm_{maj}{min_}".encode("utf-8"), *(o.encode("utf-8") for o in opts_base)]
            opts_arr = (ctypes.c_char_p * len(sm_opts))(*sm_opts)
            if nvrtc.nvrtcCompileProgram(prog, len(sm_opts), opts_arr) == 0:
                sz = ctypes.c_size_t()
                if nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(sz)) == 0 and sz.value > 0:
                    buf = ctypes.create_string_buffer(sz.value)
                    if nvrtc.nvrtcGetCUBIN(prog, ctypes.cast(buf, ctypes.c_void_p)) != 0:
                        raise RuntimeError(f"nvrtcGetCUBIN({prefix}) failed")
                    raw_bytes = buf.raw
                    used_ext = ".cubin"
        finally:
            nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

    if not raw_bytes:
        prog = ctypes.c_void_p()
        rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode("utf-8"), cu_bytes, 0, None, None)
        if rc != 0:
            raise RuntimeError(f"nvrtcCreateProgram({prefix} PTX fallback) failed with rc={rc}")
        try:
            ptx_opts = [
                f"--gpu-architecture=compute_{maj}{min_}".encode("utf-8"),
                *(o.encode("utf-8") for o in opts_base),
            ]
            opts_p = (ctypes.c_char_p * len(ptx_opts))(*ptx_opts)
            if nvrtc.nvrtcCompileProgram(prog, len(ptx_opts), opts_p) != 0:
                lsz = ctypes.c_size_t()
                nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(lsz))
                lbuf = ctypes.create_string_buffer(max(1, lsz.value))
                nvrtc.nvrtcGetProgramLog(prog, ctypes.cast(lbuf, ctypes.c_void_p))
                raise RuntimeError(
                    f"NVRTC compile failed for {prefix} ({arch_tag}):\n"
                    f"{lbuf.value.decode('utf-8', errors='replace')}"
                )
            sz = ctypes.c_size_t()
            if nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(sz)) != 0 or sz.value == 0:
                raise RuntimeError(f"nvrtcGetPTXSize({prefix}) failed")
            buf = ctypes.create_string_buffer(sz.value)
            if nvrtc.nvrtcGetPTX(prog, ctypes.cast(buf, ctypes.c_void_p)) != 0:
                raise RuntimeError(f"nvrtcGetPTX({prefix}) failed")
            raw_bytes = buf.raw
            used_ext = ".ptx"
        finally:
            nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

    if not disable_cache:
        cdir.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".tmp_{prefix}_{digest}_", dir=str(cdir))
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(raw_bytes)
            os.replace(tmp_name, cdir / f"{prefix}_{digest}{used_ext}")
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    return raw_bytes, False, used_ext.lstrip(".")


def load_cuda_function(image: bytes, func_name: str | bytes) -> tuple[ctypes.c_void_p, ctypes.c_void_p]:
    """Load compiled CUBIN/PTX image via `c_void_p` and resolve `(mod_handle, func_handle)`."""
    _, nvcuda, _ = init_nvrtc()
    buf = ctypes.create_string_buffer(image, len(image))
    mod = ctypes.c_void_p()
    rc = nvcuda.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(buf, ctypes.c_void_p))
    if rc != 0:
        raise RuntimeError(f"cuModuleLoadData failed with rc={rc}")
    fn = ctypes.c_void_p()
    fn_bytes = func_name.encode("utf-8") if isinstance(func_name, str) else bytes(func_name)
    rc = nvcuda.cuModuleGetFunction(ctypes.byref(fn), mod, fn_bytes)
    if rc != 0:
        nvcuda.cuModuleUnload(mod)
        raise RuntimeError(f"cuModuleGetFunction({fn_bytes!r}) failed with rc={rc}")
    return mod, fn


def get_cuda_func_attrs(func_handle: ctypes.c_void_p) -> dict[str, int]:
    """Query CUDA driver function resource attributes for `func_handle`."""
    _, nvcuda, _ = init_nvrtc()
    loc = ctypes.c_int()
    regs = ctypes.c_int()
    shm = ctypes.c_int()
    cst = ctypes.c_int()
    max_thr = ctypes.c_int()

    checks = (
        (CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, loc, "CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES"),
        (CU_FUNC_ATTRIBUTE_NUM_REGS, regs, "CU_FUNC_ATTRIBUTE_NUM_REGS"),
        (CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, shm, "CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES"),
        (CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES, cst, "CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES"),
        (CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, max_thr, "CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK"),
    )
    for attr_id, out_var, label in checks:
        rc = nvcuda.cuFuncGetAttribute(ctypes.byref(out_var), attr_id, func_handle)
        if rc != 0:
            raise RuntimeError(f"cuFuncGetAttribute({label}) failed with rc={rc}")

    return {
        "local_spill_bytes": int(loc.value),
        "num_regs": int(regs.value),
        "shared_size_bytes": int(shm.value),
        "const_size_bytes": int(cst.value),
        "max_threads_per_block": int(max_thr.value),
    }


def get_cuda_occupancy(
    func_handle: ctypes.c_void_p,
    block_threads: int,
    dynamic_smem_bytes: int = 0,
) -> int:
    """Return `cuOccupancyMaxActiveBlocksPerMultiprocessor` for the compiled kernel function."""
    _, nvcuda, _ = init_nvrtc()
    blks = ctypes.c_int(0)
    rc = nvcuda.cuOccupancyMaxActiveBlocksPerMultiprocessor(
        ctypes.byref(blks),
        func_handle,
        int(block_threads),
        ctypes.c_size_t(max(0, int(dynamic_smem_bytes))),
    )
    if rc != 0:
        raise RuntimeError(f"cuOccupancyMaxActiveBlocksPerMultiprocessor failed with rc={rc}")
    return int(blks.value)


def set_cuda_func_attr(func_handle: ctypes.c_void_p, attr: int, value: int) -> None:
    """Invoke `cuFuncSetAttribute` on `func_handle`."""
    _, nvcuda, _ = init_nvrtc()
    rc = nvcuda.cuFuncSetAttribute(func_handle, int(attr), int(value))
    if rc != 0:
        raise RuntimeError(f"cuFuncSetAttribute(attr={attr}, value={value}) failed with rc={rc}")


def launch_cuda_kernel(
    func_handle: ctypes.c_void_p,
    *,
    grid: tuple[int, int, int],
    block: tuple[int, int, int],
    kernel_params: Any,
    shared_mem_bytes: int = 0,
    stream: int | ctypes.c_void_p | None = None,
) -> None:
    """Launch a loaded CUDA driver function via `cuLaunchKernel`."""
    _, nvcuda, _ = init_nvrtc()
    if stream is None:
        stream_ptr = ctypes.c_void_p(int(torch.cuda.current_stream().cuda_stream))
    elif isinstance(stream, ctypes.c_void_p):
        stream_ptr = stream
    else:
        stream_ptr = ctypes.c_void_p(int(stream))

    rc = nvcuda.cuLaunchKernel(
        func_handle,
        int(grid[0]),
        int(grid[1]),
        int(grid[2]),
        int(block[0]),
        int(block[1]),
        int(block[2]),
        int(shared_mem_bytes),
        stream_ptr,
        kernel_params,
        None,
    )
    if rc != 0:
        raise RuntimeError(f"cuLaunchKernel failed with rc={rc}")


class CudaModulePool:
    """Thread-safe in-memory cache of compiled CUDA modules, functions, and hardware attributes."""

    def __init__(self, cache_dir: Path | str | None = None) -> None:
        self._lock = threading.RLock()
        self._cache_dir = None if cache_dir is None else Path(cache_dir)
        self._entries: dict[tuple[Any, ...], tuple[ctypes.c_void_p, ctypes.c_void_p, dict[str, Any]]] = {}

    @property
    def cache_dir(self) -> Path:
        return get_nvrtc_cache_dir() if self._cache_dir is None else self._cache_dir

    def get_or_compile(
        self,
        *,
        key: Any,
        src: str,
        func_name: str,
        prefix: str = "evo",
        extra_opts: tuple[str, ...] = (),
        use_fast_math: bool = False,
        cu_name: str | bytes = "evo_kernel.cu",
        device: torch.device | str | int | None = None,
    ) -> tuple[ctypes.c_void_p, ctypes.c_void_p, dict[str, Any]]:
        """Return `(mod_handle, func_handle, attrs_dict)` for `(device_arch, key)`."""
        _, _, arch_tag = init_nvrtc(device=device)
        full_key = (arch_tag, key, str(func_name))
        with self._lock:
            cached = self._entries.get(full_key)
            if cached is not None:
                return cached

            image, cache_hit, image_kind = compile_nvrtc_image(
                src,
                cache_dir=self.cache_dir,
                prefix=prefix,
                extra_opts=extra_opts,
                use_fast_math=use_fast_math,
                cu_name=cu_name,
                device=device,
            )
            mod, fn = load_cuda_function(image, func_name)
            attrs = dict(get_cuda_func_attrs(fn))
            attrs["arch"] = arch_tag
            attrs["image_kind"] = image_kind
            attrs["cache_hit"] = bool(cache_hit)
            attrs["fmad_disabled"] = not bool(use_fast_math)
            entry = (mod, fn, attrs)
            self._entries[full_key] = entry
            return entry

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def clear(self, *, unload: bool = False) -> None:
        """Clear cached module handles (optionally calling `cuModuleUnload`)."""
        with self._lock:
            if unload and _CUDA_DLL is not None:
                for mod, _, _ in self._entries.values():
                    try:
                        _CUDA_DLL.cuModuleUnload(mod)
                    except Exception:
                        pass
            self._entries.clear()


__all__ = [
    "CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK",
    "CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES",
    "CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES",
    "CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES",
    "CU_FUNC_ATTRIBUTE_NUM_REGS",
    "CU_FUNC_ATTRIBUTE_PTX_VERSION",
    "CU_FUNC_ATTRIBUTE_BINARY_VERSION",
    "ALL_GPU_PROFILES",
    "enforce_pure_fp32",
    "detect_gpu_profile",
    "get_nvrtc_dll_name",
    "get_nvrtc_cache_dir",
    "init_nvrtc",
    "compile_nvrtc_image",
    "load_cuda_function",
    "get_cuda_func_attrs",
    "get_cuda_occupancy",
    "set_cuda_func_attr",
    "launch_cuda_kernel",
    "CudaModulePool",
]
