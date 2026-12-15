"""AutoDL RTX 4090 pack, Stage 0 preflight, multi-GPU runner & offline summary tool for T4.

Provides 4 CLI modes (`--mode {pack,preflight,run,summary}`):
1. `--mode pack`:
   AST-walks transitive intra-repo Python imports starting from `t4_autodl_4090.py`,
   `run_t4_suite.py`, `t4_vascular_router.py`, `t4_nvrtc_kernel.py`, and `t4_meta_ga.py`
   (resolving both `experiments.*` packages with `__init__.py`s and bare `thetrybe_lab`
   imports while excluding `tests/`, `runs*/`, `.git/`, `__pycache__/`, and secrets),
   then writes deterministic `<pack_dir>/thetrybe_t4_4090_pack.tar.gz`, sibling
   `manifest.json`, and `AUTODL_4090_LAUNCH_COMMANDS.md`.
2. `--mode preflight`:
   Runs 4 CUDA hard gates on the active GPU (`k_syn=16` x 4 + `k_syn=8` zero-spill NVRTC
   compilation, IEEE-754 FP32 parity <= 2e-3, 1-gen 360-gen RMB @ 2.10 RMB/GPU-hr
   projection benchmark, and T4 causal smoke checks) and atomically writes
   `<out_dir>/stage0_preflight.json`.
3. `--mode run`:
   Optionally runs Stage 0 preflight on `gpu_slots[0]` to warm `.cubin` cache, then
   dispatches `(world, seed)` subprocesses calling `t4_vascular_router.py --mode train`
   via a `ThreadPoolExecutor` + thread-safe `queue.Queue(gpu_slots)` with per-job
   `CUDA_VISIBLE_DEVICES`, `AGI_NVRTC_CACHE_DIR`, and `PYTHONUNBUFFERED=1`, followed by
   `build_summary(out_dir)`.
4. `--mode summary`:
   Pure-CPU aggregator reading `<tag_prefix>_train_*.json` (or `t4_train_*.json`) and
   optional `stage0_preflight.json` in `--out-dir`, formatting Markdown tables for both
   `ablations_1200` and `ablations_2400` (including across-seed mean/std), and atomically
   writing `t4_suite_summary.json` and `README.md`.
"""

from __future__ import annotations

import argparse
import ast
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
import gzip
import hashlib
import inspect
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import queue as queue_mod
import re
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from typing import Any


_LAB_DIR: Path = Path(__file__).resolve().parent


def _resolve_repo_root() -> Path:
    """Locate repo root containing `experiments/genomic_agent/world.py` and `thetrybe_lab/`."""
    candidates: list[str] = [
        os.environ.get("AGI_REPO_ROOT", "").strip(),
        str(_LAB_DIR.parent),
        str(_LAB_DIR.parent / "Artificial-General-Intelegence"),
        str(_LAB_DIR.parent / "Artificial-General-Intelligence"),
        "/root/autodl-tmp/t4_work",
    ]
    for raw in candidates:
        if not raw:
            continue
        cand = Path(raw).resolve()
        if (cand / "experiments" / "genomic_agent" / "world.py").is_file() and (
            cand / "thetrybe_lab" / "t4_vascular_router.py"
        ).is_file():
            return cand
    return _LAB_DIR.parent


def _ensure_sys_paths(repo_root: Path | None = None) -> Path:
    """Prepend `thetrybe_lab/` and repo root to `sys.path` for bare and package imports."""
    root = _resolve_repo_root() if repo_root is None else repo_root.resolve()
    lab_dir = root / "thetrybe_lab"
    for p in (str(lab_dir), str(root)):
        if p not in sys.path:
            sys.path.insert(0, p)
    return root


AGI_REPO_ROOT: Path = _ensure_sys_paths()

T4_PACK_SEEDS: tuple[str, ...] = (
    "thetrybe_lab/t4_autodl_4090.py",
    "thetrybe_lab/run_t4_suite.py",
    "thetrybe_lab/t4_vascular_router.py",
    "thetrybe_lab/t4_nvrtc_kernel.py",
    "thetrybe_lab/t4_meta_ga.py",
)

ALL_T4_GPU_PROFILES: tuple[str, ...] = (
    "auto",
    "sm120",
    "4090",
    "a100",
    "l4",
    "4060ti",
    "t4",
    "generic",
)

AUTODL_4090_PRICE_RMB_PER_HR: float = 2.10
PACK_TAR_NAME: str = "thetrybe_t4_4090_pack.tar.gz"
PACK_GUIDE_NAME: str = "AUTODL_4090_LAUNCH_COMMANDS.md"
PACK_MANIFEST_NAME: str = "manifest.json"
DEFAULT_NVRTC_CACHE_AUTODL: str = "/root/autodl-tmp/nvrtc_cache"

_ALLOWED_PACK_ROOTS: tuple[str, ...] = ("thetrybe_lab", "experiments")
_PAIRED_ABLATIONS: tuple[tuple[str, str], ...] = (
    ("frozen_fluid", "frozen"),
    ("no_read_gate", "no_rd"),
    ("no_write_gate", "no_wr"),
    ("no_fwd_flow", "no_fwd"),
    ("no_modulator", "no_mod"),
    ("no_advect_c", "no_adv"),
    ("zero_force", "zero_f"),
    ("omit_ctx", "omit_ctx"),
    ("omit_cue1", "omit_cue1"),
)
_CTRL_ABLATIONS: tuple[tuple[str, str], ...] = (
    ("no_plasticity", "no_plast"),
    ("shuffled_reward", "shuf_rew"),
    ("omit_sensory", "omit_sens"),
)

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9]{24,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_\-]{30,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
)


@dataclass(frozen=True)
class RunJob:
    """Descriptor for a single `(world, seed)` T4 training subprocess."""

    world: str
    seed: int
    tag: str
    cmd: list[str]
    log_path: Path
    json_path: Path


# ---------------------------------------------------------------------------
# Generic Helpers: Atomic I/O, JSON Sanitization, Path/GPU Resolution
# ---------------------------------------------------------------------------

def _json_sanitize(obj: Any) -> Any:
    """Recursively convert non-finite floats, Tensors, NumPy scalars, and Paths into JSON-safe values."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "detach"):
        return _json_sanitize(obj.detach().cpu().tolist())
    if isinstance(obj, dict):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(x) for x in obj]
    if hasattr(obj, "tolist"):
        return _json_sanitize(obj.tolist())
    if hasattr(obj, "item"):
        return _json_sanitize(obj.item())
    return obj


def _atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text via sibling temporary file + `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = path.parent / f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    tmp_p.write_text(text, encoding="utf-8")
    os.replace(tmp_p, path)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write sanitized JSON payload with UTF-8 encoding."""
    _atomic_write_text(path, json.dumps(_json_sanitize(payload), indent=2, ensure_ascii=False))


def _call_with_supported_kwargs(fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Invoke `fn` passing only keyword arguments accepted by its signature."""
    sig = inspect.signature(fn)
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return fn(*args, **kwargs)
    filtered = {k: v for k, v in kwargs.items() if k in params}
    return fn(*args, **filtered)


def _parse_csv(raw: str) -> list[str]:
    return [tok.strip() for tok in str(raw).split(",") if tok.strip()]


def _default_out_dir() -> str:
    if sys.platform != "win32" and Path("/root/autodl-tmp").is_dir():
        return "/root/autodl-tmp/t4_runs"
    return str(_LAB_DIR / "runs_t4")


def _default_cache_dir() -> str:
    env_cache = os.environ.get("AGI_NVRTC_CACHE_DIR", "").strip()
    if env_cache:
        return env_cache
    if sys.platform != "win32" and Path("/root/autodl-tmp").is_dir():
        return DEFAULT_NVRTC_CACHE_AUTODL
    return str(Path(tempfile.gettempdir()) / "agi_nvrtc_cache")


def resolve_gpu_slots(gpus_arg: str = "auto") -> list[str]:
    """Resolve physical/visible GPU IDs for single-GPU or multi-GPU worker scheduling."""
    raw = str(gpus_arg or "").strip()
    if raw.lower() in ("", "auto"):
        env_present = "CUDA_VISIBLE_DEVICES" in os.environ
        env_vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if env_vis:
            slots = [
                t.strip()
                for t in env_vis.split(",")
                if t.strip() and t.strip().lower() not in ("none", "-1", "nodevfiles")
            ]
            if slots:
                return slots
        if env_present:
            return ["0"]
        try:
            import torch

            if torch.cuda.is_available():
                cnt = int(torch.cuda.device_count())
                if cnt > 0:
                    return [str(i) for i in range(cnt)]
        except Exception:
            pass
        return ["0"]

    slots = [t.strip() for t in raw.split(",") if t.strip()]
    if not slots:
        raise ValueError(f"Empty GPU specification: {gpus_arg!r}")
    return slots


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Minimal Deterministic Self-Contained Bundle Packer (`--mode pack`)
# ---------------------------------------------------------------------------

def _collect_minimal_t4_files(repo_root: Path) -> list[str]:
    """Compute sorted transitive closure of intra-repo Python imports for T4."""
    root_resolved = repo_root.resolve()
    missing = [
        p
        for p in T4_PACK_SEEDS
        if not (repo_root / p).is_file() or (repo_root / p).stat().st_size == 0
    ]
    if missing:
        raise FileNotFoundError(f"Cannot pack T4 bundle; missing or empty seed files: {missing}")

    def _allowed_rel(rel: str) -> bool:
        rel_n = rel.replace("\\", "/").lstrip("/")
        if not rel_n.endswith(".py") or ".." in PurePosixPath(rel_n).parts:
            return False
        parts = PurePosixPath(rel_n).parts
        if len(parts) < 2 or parts[0] not in _ALLOWED_PACK_ROOTS:
            return False
        for part in parts[:-1]:
            if part in ("tests", "__pycache__", ".git") or part.startswith("runs") or part.startswith("."):
                return False
        fname = parts[-1]
        if fname.startswith("test_") or fname.endswith("_test.py") or fname.startswith("."):
            return False
        cand = repo_root / rel_n
        if not cand.is_file():
            return False
        try:
            cand.resolve().relative_to(root_resolved)
        except ValueError:
            return False
        return True

    def _queue_pkg_inits(rel: str, queue: deque[str], seen: set[str]) -> None:
        parts = PurePosixPath(rel).parts[:-1]
        for i in range(1, len(parts) + 1):
            init_rel = "/".join(parts[:i]) + "/__init__.py"
            if _allowed_rel(init_rel) and init_rel not in seen:
                queue.append(init_rel)

    def _expand_module_candidates(base_parts: list[str], names: list[str] | None, *, allow_bare_lab: bool) -> list[str]:
        if not base_parts:
            return []
        base = "/".join(base_parts)
        cands: list[str] = []
        if names:
            for nm in names:
                cands.append(f"{base}/{nm}.py")
                cands.append(f"{base}/{nm}/__init__.py")
        cands.append(f"{base}.py")
        cands.append(f"{base}/__init__.py")
        if allow_bare_lab and base_parts[0] not in _ALLOWED_PACK_ROOTS:
            if names:
                for nm in names:
                    cands.append(f"thetrybe_lab/{base}/{nm}.py")
                    cands.append(f"thetrybe_lab/{base}/{nm}/__init__.py")
            cands.append(f"thetrybe_lab/{base}.py")
            cands.append(f"thetrybe_lab/{base}/__init__.py")
        return cands

    seen: set[str] = set()
    queue: deque[str] = deque(p for p in T4_PACK_SEEDS if _allowed_rel(p))
    for seed_rel in list(queue):
        _queue_pkg_inits(seed_rel, queue, seen)

    while queue:
        rel = queue.popleft()
        if rel in seen or not _allowed_rel(rel):
            continue
        seen.add(rel)
        _queue_pkg_inits(rel, queue, seen)
        src_text = (repo_root / rel).read_text(encoding="utf-8-sig")
        tree = ast.parse(src_text, filename=rel)
        pkg_parts = list(PurePosixPath(rel).parts[:-1])
        for node in ast.walk(tree):
            cands: list[str] = []
            if isinstance(node, ast.ImportFrom):
                if node.level and node.level > 0:
                    cut = max(0, len(pkg_parts) - (node.level - 1))
                    base_parts = pkg_parts[:cut] + (node.module.split(".") if node.module else [])
                elif node.module:
                    base_parts = node.module.split(".")
                else:
                    continue
                alias_names = [a.name for a in node.names if a.name != "*"]
                cands.extend(
                    _expand_module_candidates(
                        base_parts,
                        alias_names,
                        allow_bare_lab=(not node.level),
                    )
                )
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    base_parts = alias.name.split(".")
                    cands.extend(
                        _expand_module_candidates(base_parts, None, allow_bare_lab=True)
                    )
            for cand in cands:
                if _allowed_rel(cand) and cand not in seen:
                    queue.append(cand)

    return sorted(seen)


def _assert_no_secrets_in_files(repo_root: Path, rel_files: list[str]) -> None:
    """Abort pack if any included file contains credential or private-key markers."""
    for rel in rel_files:
        text = (repo_root / rel).read_text(encoding="utf-8-sig")
        for pat in _SECRET_PATTERNS:
            if pat.search(text):
                raise ValueError(f"Secret-like pattern matched in {rel}; aborting pack!")


def _add_deterministic_tar_bytes(tf: tarfile.TarFile, arcname: str, data: bytes, *, mode: int = 0o644) -> None:
    """Add deterministic POSIX TarInfo entry (`mtime=0`, zeroed owner metadata)."""
    info = tarfile.TarInfo(name=arcname.replace("\\", "/"))
    info.size = len(data)
    info.mtime = 0
    info.mode = mode
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    tf.addfile(info, io.BytesIO(data))


def _render_autodl_launch_guide(
    *,
    tar_name: str,
    n_files: int,
    archive_size_bytes: int | None,
    archive_sha256: str | None,
) -> str:
    """Render AutoDL RTX 4090 unpack, preflight, 1-GPU, multi-GPU, multi-node & summary commands."""
    meta_line = (
        f"- **Archive Size / SHA-256**: `{archive_size_bytes:,} B` / `{archive_sha256}`\n"
        if (archive_size_bytes is not None and archive_sha256 is not None)
        else "- **Archive Size / SHA-256**: see sibling `manifest.json`\n"
    )
    return f"""# T4 Vascular-Router (`ep3_a4`, Option 2 `k_syn=16`) AutoDL RTX 4090 Launch Guide

- **Archive**: `{tar_name}`
- **Included Files**: `{n_files}` minimal intra-repo `.py` modules + `AUTODL_4090_LAUNCH_COMMANDS.md` + `manifest.json` (zero tests, zero secrets)
{meta_line}
## 1. Unpack on AutoDL Node

```bash
mkdir -p /root/autodl-tmp/t4_work /root/autodl-tmp/nvrtc_cache /root/autodl-tmp/t4_runs
tar -xzf /root/autodl-tmp/{tar_name} -C /root/autodl-tmp/t4_work
cd /root/autodl-tmp/t4_work
```

## 2. Stage 0 Preflight Gate (Compile Zero-Spill + Parity <= 2e-3 + 1-Gen Bench + Smoke)

```bash
cd /root/autodl-tmp/t4_work
AGI_NVRTC_CACHE_DIR=/root/autodl-tmp/nvrtc_cache python3 -B thetrybe_lab/t4_autodl_4090.py --mode preflight --out-dir /root/autodl-tmp/t4_runs
```

## 3. Single-GPU Run (1x RTX 4090, 3 seeds sequential)

```bash
cd /root/autodl-tmp/t4_work
nohup env AGI_NVRTC_CACHE_DIR=/root/autodl-tmp/nvrtc_cache PYTHONUNBUFFERED=1 \\
  python3 -B thetrybe_lab/t4_autodl_4090.py --mode run --gpus 0 --worlds ep3_a4 --seeds 0,1,2 --resume \\
  --out-dir /root/autodl-tmp/t4_runs > /root/autodl-tmp/t4_launch.log 2>&1 < /dev/null &
```

## 4. Multi-GPU Single-Node Run (e.g. 2x/3x RTX 4090 via `--gpus auto`)

```bash
cd /root/autodl-tmp/t4_work
nohup env AGI_NVRTC_CACHE_DIR=/root/autodl-tmp/nvrtc_cache PYTHONUNBUFFERED=1 \\
  python3 -B thetrybe_lab/t4_autodl_4090.py --mode run --gpus auto --worlds ep3_a4 --seeds 0,1,2 --resume \\
  --out-dir /root/autodl-tmp/t4_runs > /root/autodl-tmp/t4_launch.log 2>&1 < /dev/null &
```

## 5. Multi-Node Distributed Fleet (3x separate 1-GPU 4090 nodes)

- **Node 0** (runs preflight + seed `0`):
```bash
cd /root/autodl-tmp/t4_work
nohup env AGI_NVRTC_CACHE_DIR=/root/autodl-tmp/nvrtc_cache PYTHONUNBUFFERED=1 \\
  python3 -B thetrybe_lab/t4_autodl_4090.py --mode run --gpus auto --worlds ep3_a4 --seeds 0 --resume \\
  --out-dir /root/autodl-tmp/t4_runs > /root/autodl-tmp/t4_launch.log 2>&1 < /dev/null &
```

- **Node 1** (seed `1`):
```bash
cd /root/autodl-tmp/t4_work
nohup env AGI_NVRTC_CACHE_DIR=/root/autodl-tmp/nvrtc_cache PYTHONUNBUFFERED=1 \\
  python3 -B thetrybe_lab/t4_autodl_4090.py --mode run --gpus auto --worlds ep3_a4 --seeds 1 --resume --skip-preflight \\
  --out-dir /root/autodl-tmp/t4_runs > /root/autodl-tmp/t4_launch.log 2>&1 < /dev/null &
```

- **Node 2** (seed `2`):
```bash
cd /root/autodl-tmp/t4_work
nohup env AGI_NVRTC_CACHE_DIR=/root/autodl-tmp/nvrtc_cache PYTHONUNBUFFERED=1 \\
  python3 -B thetrybe_lab/t4_autodl_4090.py --mode run --gpus auto --worlds ep3_a4 --seeds 2 --resume --skip-preflight \\
  --out-dir /root/autodl-tmp/t4_runs > /root/autodl-tmp/t4_launch.log 2>&1 < /dev/null &
```

## 6. Offline Pure-CPU Summary After Pulling Artifacts

```bash
python3 -B thetrybe_lab/t4_autodl_4090.py --mode summary --out-dir thetrybe_lab/runs_t4
```
"""


def pack_t4_bundle(repo_root: Path, pack_dir: Path) -> dict[str, Any]:
    """Create deterministic T4 AutoDL tarball, `manifest.json`, and `AUTODL_4090_LAUNCH_COMMANDS.md`."""
    all_rel = _collect_minimal_t4_files(repo_root)
    _assert_no_secrets_in_files(repo_root, all_rel)

    pack_dir.mkdir(parents=True, exist_ok=True)
    tar_out = pack_dir / PACK_TAR_NAME
    guide_path = pack_dir / PACK_GUIDE_NAME
    manifest_path = pack_dir / PACK_MANIFEST_NAME
    tmp_tar = pack_dir / f".{PACK_TAR_NAME}.{os.getpid()}.{threading.get_ident()}.tmp"

    file_entries: list[dict[str, Any]] = []
    file_bytes_map: dict[str, bytes] = {}
    for rel in all_rel:
        raw = (repo_root / rel).read_bytes()
        file_bytes_map[rel] = raw
        file_entries.append(
            {
                "path": rel,
                "size_bytes": len(raw),
                "sha256": _sha256_bytes(raw),
            }
        )

    inner_guide = _render_autodl_launch_guide(
        tar_name=PACK_TAR_NAME,
        n_files=len(all_rel),
        archive_size_bytes=None,
        archive_sha256=None,
    )
    inner_manifest = {
        "schema": "thetrybe_t4_4090_pack_manifest_v1",
        "n_files": len(all_rel),
        "files": file_entries,
        "file_list": all_rel,
        "included_meta": [PACK_GUIDE_NAME, PACK_MANIFEST_NAME],
    }

    with tmp_tar.open("wb") as raw_fp:
        with gzip.GzipFile(filename="", mode="wb", compresslevel=9, fileobj=raw_fp, mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode="w", format=tarfile.USTAR_FORMAT) as tf:
                for rel in all_rel:
                    _add_deterministic_tar_bytes(tf, rel, file_bytes_map[rel], mode=0o644)
                _add_deterministic_tar_bytes(tf, PACK_GUIDE_NAME, inner_guide.encode("utf-8"), mode=0o644)
                _add_deterministic_tar_bytes(
                    tf,
                    PACK_MANIFEST_NAME,
                    json.dumps(inner_manifest, indent=2, ensure_ascii=False).encode("utf-8"),
                    mode=0o644,
                )
    os.replace(tmp_tar, tar_out)

    archive_sha = _sha256_file(tar_out)
    archive_size = int(tar_out.stat().st_size)
    guide_text = _render_autodl_launch_guide(
        tar_name=PACK_TAR_NAME,
        n_files=len(all_rel),
        archive_size_bytes=archive_size,
        archive_sha256=archive_sha,
    )
    _atomic_write_text(guide_path, guide_text)

    manifest = {
        "schema": "thetrybe_t4_4090_pack_manifest_v1",
        "tar_name": PACK_TAR_NAME,
        "tar_path": str(tar_out),
        "launch_guide": str(guide_path),
        "manifest_path": str(manifest_path),
        "n_files": len(all_rel),
        "archive_size_bytes": archive_size,
        "size_bytes": archive_size,
        "archive_sha256": archive_sha,
        "sha256": archive_sha,
        "files": file_entries,
        "file_list": all_rel,
        "included_meta": [PACK_GUIDE_NAME, PACK_MANIFEST_NAME],
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    _atomic_write_json(manifest_path, manifest)
    return manifest


# ---------------------------------------------------------------------------
# Stage 0 CUDA Hard Gates (`--mode preflight`)
# ---------------------------------------------------------------------------

def run_preflight(
    *,
    out_dir: Path,
    gpu_profile: str = "auto",
    n_mid: int = 192,
    k_syn: int = 16,
    max_d: int = 24,
    mod_steps: int = 3,
    gpus: str = "auto",
    cache_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Execute Stage 0 CUDA hard gates (compile zero-spill, parity, 1-gen bench, smoke)."""
    if str(gpus).strip().lower() not in ("", "auto"):
        os.environ["CUDA_VISIBLE_DEVICES"] = resolve_gpu_slots(gpus)[0]
    if cache_dir is not None and str(cache_dir).strip():
        os.environ["AGI_NVRTC_CACHE_DIR"] = str(cache_dir)

    import torch
    import t4_nvrtc_kernel as t4_cuda
    import t4_vascular_router as t4

    if not torch.cuda.is_available():
        raise RuntimeError("Stage 0 preflight requires a CUDA GPU.")

    t4_cuda.enforce_pure_fp32()
    dev_idx = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(dev_idx)
    resolved_prof = t4_cuda.resolve_t4_gpu_profile(gpu_profile, props)
    t0 = time.perf_counter()

    print(
        f"[T4 STAGE0] GPU={props.name} sm_{props.major}{props.minor} "
        f"SMs={props.multi_processor_count} VRAM={props.total_memory / (1024 ** 3):.1f}GB "
        f"req_profile={gpu_profile} resolved_profile={resolved_prof}",
        flush=True,
    )

    # Gate 1: Compile all 4 k_syn=16 variants + default k_syn=8 kernel (+ args.k_syn if custom)
    compile_specs: list[tuple[int, bool, bool]] = [
        (16, True, False),
        (16, True, True),
        (16, False, False),
        (16, False, True),
        (8, True, False),
    ]
    if int(k_syn) not in (8, 16):
        compile_specs.append((int(k_syn), True, False))

    compiled_kernels: dict[str, Any] = {}
    primary_attrs: dict[str, Any] | None = None
    for ks, pl, fr in compile_specs:
        _, _, attrs = t4_cuda.compile_t4_nvrtc_kernel(
            n_mid=int(n_mid),
            k_syn=int(ks),
            plastic=bool(pl),
            frozen_fluid=bool(fr),
            gpu_profile=gpu_profile,
            strict_fp32=True,
        )
        spill = int(attrs["local_spill_bytes"])
        blks = int(attrs["active_blks_per_sm"])
        regs = int(attrs["num_regs"])
        assert spill == 0, f"Gate 1 FAIL: non-zero local spill ({spill} B) for k_syn={ks}, pl={pl}, fr={fr}"
        assert blks >= 1, f"Gate 1 FAIL: active_blks_per_sm={blks} < 1 for k_syn={ks}, pl={pl}, fr={fr}"
        assert 0 < regs <= 255, f"Gate 1 FAIL: invalid num_regs={regs} for k_syn={ks}, pl={pl}, fr={fr}"

        kkey = f"k{ks}_pl{int(pl)}_fr{int(fr)}"
        rec = {
            "k_syn": int(ks),
            "plastic": bool(pl),
            "frozen_fluid": bool(fr),
            "profile": str(attrs["profile"]),
            "sm": str(attrs.get("sm", f"sm_{props.major}{props.minor}")),
            "sm_count": int(attrs.get("sm_count", props.multi_processor_count)),
            "active_blks_per_sm": blks,
            "num_regs": regs,
            "shared_bytes": int(attrs["shared_bytes"]),
            "local_spill_bytes": spill,
            "tpn": int(attrs["tpn"]),
            "reg_wek": int(attrs["reg_wek"]),
            "block_threads": int(attrs["block_threads"]),
        }
        compiled_kernels[kkey] = rec
        if int(ks) == int(k_syn) and pl and (not fr):
            primary_attrs = rec
        print(
            f"  [GATE 1] {kkey:14s} | profile={rec['profile']} bt={rec['block_threads']} "
            f"tpn={rec['tpn']} rw={rec['reg_wek']} regs={regs} shm={rec['shared_bytes']}B "
            f"spill={spill}B blks/sm={blks} PASS",
            flush=True,
        )

    # Gate 2: PyTorch vs NVRTC CUDA parity (hit_diff == 0, cm_diff == 0, max_diff <= 2e-3; internal <= 1e-5 / 5e-4 gates)
    parity_rep = _call_with_supported_kwargs(
        t4_cuda.verify_t4_cuda_parity,
        worlds=("ep3_a4",),
        n_mid=int(n_mid),
        k_syn=int(k_syn),
        max_d=int(max_d),
        mod_steps=int(mod_steps),
        tol=2e-3,
        gpu_profile=gpu_profile,
    )
    max_parity_diff = 0.0
    for pname, pentry in parity_rep.items():
        hdiff = int(pentry.get("hit_diff", 0))
        cdiff = int(pentry.get("cm_diff", 0))
        mdiff = float(pentry["max_diff"])
        assert hdiff == 0, f"Gate 2 FAIL ({pname}): hit_diff={hdiff} != 0"
        assert cdiff == 0, f"Gate 2 FAIL ({pname}): cm_diff={cdiff} != 0"
        assert mdiff <= 2e-3, f"Gate 2 FAIL ({pname}): max_diff={mdiff:.3e} > 2e-3"
        max_parity_diff = max(max_parity_diff, mdiff)
    print(
        f"  [GATE 2] parity PASS: {len(parity_rep)} variants, max_diff={max_parity_diff:.3e} <= 2e-3",
        flush=True,
    )

    # Gate 3: 1-Gen throughput benchmark & 360-gen cost projection @ 2.10 RMB/GPU-hr
    bench_raw = t4_cuda.bench_t4_cuda_gen(
        world_tag="ep3_a4",
        n_pop=96,
        n_dev=4,
        era_len=2400,
        n_mid=int(n_mid),
        k_syn=int(k_syn),
        max_d=int(max_d),
        mod_steps=int(mod_steps),
        gpu_profile=gpu_profile,
    )
    gen_sec = float(bench_raw["gen_sec"])
    est_360g_1seed_min = float(bench_raw.get("est_360g_1seed_min", (360.0 * gen_sec) / 60.0))
    est_1seed_rmb = (est_360g_1seed_min / 60.0) * AUTODL_4090_PRICE_RMB_PER_HR
    est_3seeds_rmb = 3.0 * est_1seed_rmb
    bench_rep = {
        **bench_raw,
        "price_rmb_per_gpu_hr": AUTODL_4090_PRICE_RMB_PER_HR,
        "est_360g_1seed_rmb": round(est_1seed_rmb, 4),
        "est_360g_3seeds_rmb": round(est_3seeds_rmb, 4),
    }
    print(
        f"  [GATE 3] 1-gen={gen_sec:.3f}s | est_360g_1seed={est_360g_1seed_min:.2f}m "
        f"({est_1seed_rmb:.2f} RMB/seed, {est_3seeds_rmb:.2f} RMB/3-seeds @ {AUTODL_4090_PRICE_RMB_PER_HR:.2f} RMB/hr)",
        flush=True,
    )

    # Gate 4: T4 causal smoke checks
    smoke_rep = t4.run_t4_smoke_checks(
        world_tag="ep3_a4",
        n_mid=int(n_mid),
        k_syn=int(k_syn),
        max_d=int(max_d),
        mod_steps=int(mod_steps),
        device=torch.device("cuda"),
        backend="cuda",
        gpu_profile=gpu_profile,
    )
    assert int(smoke_rep["s_to_m_shortcuts"]) == 0
    assert float(smoke_rep["omit_sensory_max"]) == 0.0
    print(
        f"  [GATE 4] smoke PASS in {smoke_rep['smoke_sec']:.3f}s | "
        f"curl_rms={smoke_rep['flow_diag']['curl_rms']:.5f} perm_h_diff={smoke_rep['perm_h_diff']:.3e}",
        flush=True,
    )

    wall_sec = round(time.perf_counter() - t0, 2)
    report: dict[str, Any] = {
        "schema": "thetrybe_t4_stage0_preflight_v1",
        "status": "passed",
        "gpu": f"{props.name} (sm_{props.major}{props.minor})",
        "gpu_name": str(props.name),
        "sm": f"sm_{props.major}{props.minor}",
        "sm_count": int(props.multi_processor_count),
        "vram_gb": round(float(props.total_memory) / float(1024 ** 3), 2),
        "profile": resolved_prof,
        "gpu_profile_arg": gpu_profile,
        "n_mid": int(n_mid),
        "k_syn": int(k_syn),
        "max_d": int(max_d),
        "mod_steps": int(mod_steps),
        "cuda_attrs": primary_attrs or next(iter(compiled_kernels.values())),
        "bench": bench_rep,
        "gates": {
            "compile_zero_spill": {
                "pass": True,
                "n_compiled": len(compiled_kernels),
                "kernels": compiled_kernels,
            },
            "cuda_parity": {
                "pass": True,
                "n_variants": len(parity_rep),
                "max_diff": round(max_parity_diff, 10),
                "variants": parity_rep,
            },
            "bench": {
                "pass": True,
                **bench_rep,
            },
            "smoke_checks": {
                "pass": True,
                **smoke_rep,
            },
        },
        "wall_sec": wall_sec,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    out_json = out_dir / "stage0_preflight.json"
    _atomic_write_json(out_json, report)
    print(f"[T4 STAGE0] ALL 4 HARD GATES PASSED in {wall_sec:.1f}s -> {out_json}", flush=True)
    return report


# ---------------------------------------------------------------------------
# Multi-GPU Runner (`--mode run`)
# ---------------------------------------------------------------------------

def build_t4_run_jobs(
    *,
    worlds: list[str],
    seeds: list[int],
    input_mode: str,
    out_dir: Path,
    gens: int,
    n_pop: int,
    era_len: int,
    n_mid: int,
    k_syn: int,
    max_d: int,
    max_lsyn: float,
    mod_steps: int,
    mid_glob_weight: float,
    raw_bound: float,
    val_n: int,
    eval_reps: int,
    no_eval_2400: bool,
    log_every: int,
    tag_prefix: str,
    gpu_profile: str,
    python_exe: str | None = None,
) -> list[RunJob]:
    """Build deterministic `(world, seed)` subprocess commands targeting `t4_vascular_router.py --mode train`."""
    py = python_exe or sys.executable
    router_script = str(_LAB_DIR / "t4_vascular_router.py")
    jobs: list[RunJob] = []
    for world in worlds:
        for seed in seeds:
            tag = f"{tag_prefix}_train_{world}_s{seed}"
            cmd = [
                py,
                "-B",
                router_script,
                "--mode", "train",
                "--world", world,
                "--input-mode", input_mode,
                "--seed", str(int(seed)),
                "--gens", str(int(gens)),
                "--n-pop", str(int(n_pop)),
                "--era-len", str(int(era_len)),
                "--n-mid", str(int(n_mid)),
                "--k-syn", str(int(k_syn)),
                "--max-d", str(int(max_d)),
                "--max-lsyn", str(float(max_lsyn)),
                "--mod-steps", str(int(mod_steps)),
                "--mid-glob-weight", str(float(mid_glob_weight)),
                "--raw-bound", str(float(raw_bound)),
                "--val-n", str(int(val_n)),
                "--eval-reps", str(int(eval_reps)),
                "--log-every", str(int(log_every)),
                "--tag-prefix", tag_prefix,
                "--gpu-profile", gpu_profile,
                "--backend", "auto",
                "--device", "auto",
                "--out-dir", str(out_dir),
            ]
            if not no_eval_2400:
                cmd.append("--eval-2400")
            jobs.append(
                RunJob(
                    world=world,
                    seed=int(seed),
                    tag=tag,
                    cmd=cmd,
                    log_path=out_dir / f"{tag}.log",
                    json_path=out_dir / f"{tag}.json",
                )
            )
    return jobs


def is_t4_job_completed(json_path: Path, *, no_eval_2400: bool) -> bool:
    """Return True only when final JSON exists with `ablations_1200` and (unless skipped) `ablations_2400`."""
    if not json_path.is_file() or json_path.stat().st_size <= 0:
        return False
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not isinstance(data, dict):
        return False
    if data.get("ablations_1200") is None:
        return False
    if (not no_eval_2400) and (data.get("ablations_2400") is None):
        return False
    return True


def _run_subprocess_logged(
    *,
    label: str,
    cmd: list[str],
    cwd: Path,
    env: dict[str, str],
    log_path: Path,
    io_lock: threading.Lock,
) -> int:
    """Run a child process streaming merged stdout/stderr to `log_path` and console."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with io_lock:
        print(
            f"[START] {label} | CUDA_VISIBLE_DEVICES={env.get('CUDA_VISIBLE_DEVICES', '')} | {' '.join(cmd)}",
            flush=True,
        )
    with log_path.open("a", encoding="utf-8") as lfp:
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            lfp.write(line)
            lfp.flush()
            with io_lock:
                sys.stdout.write(f"[{label}] {line}")
                sys.stdout.flush()
        rc = int(proc.wait())
    dt = time.perf_counter() - t0
    with io_lock:
        status = "DONE" if rc == 0 else f"FAIL(rc={rc})"
        print(f"[{status}] {label} in {dt:.1f}s", flush=True)
    return rc


def run_suite(args: argparse.Namespace) -> None:
    """Orchestrate Stage 0 preflight + multi-GPU `(world, seed)` training queue + summary."""
    repo_root = AGI_REPO_ROOT
    out_dir = Path(args.out_dir)
    cache_dir = Path(args.cache_dir)
    worlds = _parse_csv(args.worlds)
    seeds = [int(s) for s in _parse_csv(args.seeds)]
    gpu_slots = resolve_gpu_slots(args.gpus)

    jobs = build_t4_run_jobs(
        worlds=worlds,
        seeds=seeds,
        input_mode=args.input_mode,
        out_dir=out_dir,
        gens=args.gens,
        n_pop=args.n_pop,
        era_len=args.era_len,
        n_mid=args.n_mid,
        k_syn=args.k_syn,
        max_d=args.max_d,
        max_lsyn=args.max_lsyn,
        mod_steps=args.mod_steps,
        mid_glob_weight=args.mid_glob_weight,
        raw_bound=args.raw_bound,
        val_n=args.val_n,
        eval_reps=args.eval_reps,
        no_eval_2400=bool(args.no_eval_2400),
        log_every=args.log_every,
        tag_prefix=args.tag_prefix,
        gpu_profile=args.gpu_profile,
    )

    print(
        f"=== T4 AUTODL 4090 RUNNER | gpu_slots={gpu_slots} | worlds={worlds} | seeds={seeds} "
        f"| n_mid={args.n_mid} k_syn={args.k_syn} gens={args.gens} era_len={args.era_len} "
        f"eval_2400={not args.no_eval_2400} | out_dir={out_dir} | cache_dir={cache_dir} ===",
        flush=True,
    )

    if args.dry_run:
        pf_msg = "SKIP (--skip-preflight)" if args.skip_preflight else f"RUN on gpu_slots[0]={gpu_slots[0]}"
        print(f"[DRY-RUN] Stage 0 Preflight: {pf_msg}", flush=True)
        for idx, job in enumerate(jobs, start=1):
            slot_hint = gpu_slots[(idx - 1) % len(gpu_slots)]
            print(f"[DRY-RUN {idx}/{len(jobs)}] {job.tag} [gpu_slot={slot_hint}]: {' '.join(job.cmd)}", flush=True)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    base_env = os.environ.copy()
    base_env["AGI_REPO_ROOT"] = str(repo_root)
    base_env["PYTHONPATH"] = f"{_LAB_DIR}{os.pathsep}{repo_root}"
    base_env["AGI_NVRTC_CACHE_DIR"] = str(cache_dir)
    base_env["PYTHONUNBUFFERED"] = "1"

    io_lock = threading.Lock()
    if not args.skip_preflight:
        pf_env = base_env.copy()
        pf_env["CUDA_VISIBLE_DEVICES"] = gpu_slots[0]
        pf_cmd = [
            sys.executable,
            "-B",
            str(Path(__file__).resolve()),
            "--mode", "preflight",
            "--out-dir", str(out_dir),
            "--gpu-profile", args.gpu_profile,
            "--n-mid", str(int(args.n_mid)),
            "--k-syn", str(int(args.k_syn)),
            "--max-d", str(int(args.max_d)),
            "--mod-steps", str(int(args.mod_steps)),
        ]
        pf_rc = _run_subprocess_logged(
            label="stage0_preflight",
            cmd=pf_cmd,
            cwd=repo_root,
            env=pf_env,
            log_path=out_dir / "stage0_preflight.log",
            io_lock=io_lock,
        )
        if pf_rc != 0:
            raise SystemExit(pf_rc)

    pending: list[RunJob] = []
    for job in jobs:
        if args.resume and is_t4_job_completed(job.json_path, no_eval_2400=bool(args.no_eval_2400)):
            print(f"[SKIP] {job.tag} (completed JSON exists at {job.json_path})", flush=True)
            continue
        pending.append(job)

    gpu_queue: queue_mod.Queue[str] = queue_mod.Queue()
    for gid in gpu_slots:
        gpu_queue.put(gid)

    def _run_job_on_pool(job: RunJob) -> tuple[RunJob, int]:
        gid = gpu_queue.get()
        try:
            child_env = base_env.copy()
            child_env["CUDA_VISIBLE_DEVICES"] = gid
            rc = _run_subprocess_logged(
                label=job.tag,
                cmd=job.cmd,
                cwd=repo_root,
                env=child_env,
                log_path=job.log_path,
                io_lock=io_lock,
            )
            return job, rc
        finally:
            gpu_queue.put(gid)

    failed: list[tuple[str, int]] = []
    if pending:
        with ThreadPoolExecutor(max_workers=len(gpu_slots)) as pool:
            in_flight = {pool.submit(_run_job_on_pool, j): j for j in pending}
            while in_flight:
                done_futs, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
                for fut in done_futs:
                    in_flight.pop(fut)
                    job_done, rc = fut.result()
                    if rc != 0:
                        failed.append((job_done.tag, rc))

    build_summary(out_dir, tag_prefix=args.tag_prefix)
    if failed:
        print(f"T4 RUN FAILED ({len(failed)}/{len(jobs)}): {failed}", flush=True)
        raise SystemExit(1)


# ---------------------------------------------------------------------------
# Pure-CPU Offline Aggregator (`--mode summary`)
# ---------------------------------------------------------------------------

def _as_finite_float(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        return float(val)
    return None


def _mean_std(vals: list[float]) -> dict[str, Any]:
    finite = [float(v) for v in vals if math.isfinite(float(v))]
    n = len(finite)
    if n == 0:
        return {"n": 0, "mean": None, "std": None}
    mean = sum(finite) / float(n)
    if n > 1:
        var = sum((x - mean) ** 2 for x in finite) / float(n - 1)
        std = math.sqrt(max(0.0, var))
    else:
        std = 0.0
    return {"n": n, "mean": round(mean, 5), "std": round(std, 5)}


def _primary_metric_key(world_tag: str) -> str:
    return "mix_exam_acc" if str(world_tag).strip() == "ep3_a4" else "late3_mean_acc"


def _extract_ablation_section(rec: dict[str, Any], abl_key: str) -> dict[str, Any] | None:
    abl = rec.get(abl_key)
    if not isinstance(abl, dict) or not isinstance(abl.get("full"), dict):
        return None
    cfg = rec.get("config", {})
    tr = rec.get("train", {})
    world = str(cfg.get("world") or cfg.get("world_tag") or "ep3_a4")
    seed = int(cfg.get("seed", 0))
    pkey = _primary_metric_key(world)
    full = abl["full"]
    flow = full.get("flow_diag", {}) if isinstance(full.get("flow_diag"), dict) else {}

    def _blk_mean(blk: Any, metric: str) -> float | None:
        if not isinstance(blk, dict):
            return None
        sub = blk.get(metric)
        if isinstance(sub, dict):
            return _as_finite_float(sub.get("mean"))
        return _as_finite_float(sub)

    paired: dict[str, dict[str, Any]] = {}
    for name, _ in _PAIRED_ABLATIONS:
        blk = abl.get(name)
        if not isinstance(blk, dict):
            continue
        dv = blk.get("delta_vs_full", {}) if isinstance(blk.get("delta_vs_full"), dict) else {}
        paired[name] = {
            "score": _blk_mean(blk.get("summary"), pkey),
            "diff_mean": _as_finite_float(dv.get("diff_mean")),
            "p_exact": _as_finite_float(dv.get("p_exact")),
        }

    controls: dict[str, float | None] = {}
    for name, _ in _CTRL_ABLATIONS:
        controls[name] = _blk_mean(abl.get(name), pkey)

    return {
        "world": world,
        "seed": seed,
        "primary_key": pkey,
        "best_val_score": _as_finite_float(tr.get("best_val_score")),
        "train_wall_sec": _as_finite_float(tr.get("train_wall_sec")),
        "full": _blk_mean(full, pkey),
        "min_ep": _blk_mean(full, "mix_exam_min_ep_acc"),
        "ep_switch": _blk_mean(full, "ep_switch_acc"),
        "ep0": _blk_mean(full, "ep0_mix_acc"),
        "ep1": _blk_mean(full, "ep1_mix_acc"),
        "ep2": _blk_mean(full, "ep2_mix_acc"),
        "dead_motor_frac": _as_finite_float(full.get("dead_motor_frac")),
        "curl_rms": _as_finite_float(flow.get("curl_rms")),
        "c_rms_mean": _as_finite_float(flow.get("c_rms_mean")),
        "g_read_std": _as_finite_float(flow.get("g_read_std")),
        "g_write_std": _as_finite_float(flow.get("g_write_std")),
        "paired": paired,
        "controls": controls,
    }


def _aggregate_world_ablation(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute across-seed mean/std summaries grouped by `world` for one ablation horizon."""
    by_world: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_world.setdefault(row["world"], []).append(row)

    agg: dict[str, Any] = {}
    for world, wrows in sorted(by_world.items()):
        wrows_sorted = sorted(wrows, key=lambda r: r["seed"])
        paired_agg: dict[str, Any] = {}
        for name, _ in _PAIRED_ABLATIONS:
            diffs = [r["paired"][name]["diff_mean"] for r in wrows_sorted if name in r["paired"] and r["paired"][name]["diff_mean"] is not None]
            scores = [r["paired"][name]["score"] for r in wrows_sorted if name in r["paired"] and r["paired"][name]["score"] is not None]
            pvals = [r["paired"][name]["p_exact"] for r in wrows_sorted if name in r["paired"] and r["paired"][name]["p_exact"] is not None]
            if diffs or scores:
                paired_agg[name] = {
                    "score": _mean_std(scores),
                    "diff_mean": _mean_std(diffs),
                    "p_exact_values": pvals,
                }

        ctrl_agg: dict[str, Any] = {}
        for name, _ in _CTRL_ABLATIONS:
            vals = [r["controls"][name] for r in wrows_sorted if r["controls"].get(name) is not None]
            if vals:
                ctrl_agg[name] = _mean_std(vals)

        agg[world] = {
            "n_seeds": len(wrows_sorted),
            "seeds": [r["seed"] for r in wrows_sorted],
            "primary_key": wrows_sorted[0]["primary_key"],
            "best_val_score": _mean_std([r["best_val_score"] for r in wrows_sorted if r["best_val_score"] is not None]),
            "train_wall_sec": _mean_std([r["train_wall_sec"] for r in wrows_sorted if r["train_wall_sec"] is not None]),
            "full": _mean_std([r["full"] for r in wrows_sorted if r["full"] is not None]),
            "min_ep": _mean_std([r["min_ep"] for r in wrows_sorted if r["min_ep"] is not None]),
            "ep_switch": _mean_std([r["ep_switch"] for r in wrows_sorted if r["ep_switch"] is not None]),
            "ep0": _mean_std([r["ep0"] for r in wrows_sorted if r["ep0"] is not None]),
            "ep1": _mean_std([r["ep1"] for r in wrows_sorted if r["ep1"] is not None]),
            "ep2": _mean_std([r["ep2"] for r in wrows_sorted if r["ep2"] is not None]),
            "curl_rms": _mean_std([r["curl_rms"] for r in wrows_sorted if r["curl_rms"] is not None]),
            "c_rms_mean": _mean_std([r["c_rms_mean"] for r in wrows_sorted if r["c_rms_mean"] is not None]),
            "paired": paired_agg,
            "controls": ctrl_agg,
        }
    return agg


def _fmt_num(val: float | None, fmt: str = ".4f") -> str:
    return format(val, fmt) if val is not None else "—"


def _fmt_mean_std(stat: dict[str, Any] | None, *, signed: bool = False) -> str:
    if not isinstance(stat, dict) or stat.get("mean") is None:
        return "—"
    m = float(stat["mean"])
    s = float(stat.get("std") or 0.0)
    m_str = f"{m:+.4f}" if signed else f"{m:.4f}"
    return f"{m_str} ± {s:.4f}"


def _format_horizon_markdown(title: str, rows: list[dict[str, Any]], agg_by_world: dict[str, Any]) -> str:
    """Format per-seed and across-seed mean/std Markdown table for `ablations_1200` or `ablations_2400`."""
    if not rows:
        return f"## {title}\n\n_No completed records for `{title}`._"

    paired_cols = [short for _, short in _PAIRED_ABLATIONS]
    ctrl_cols = [short for _, short in _CTRL_ABLATIONS]
    hdr_cols = (
        ["World", "Seed", "`best_val`", "`full`", "`minEp`", "`sw`"]
        + [f"`{c}`" for c in paired_cols]
        + [f"`{c}`" for c in ctrl_cols]
        + ["`curl`", "`c_rms`", "`wall_s`"]
    )
    header = "| " + " | ".join(hdr_cols) + " |"
    sep = "|" + "|".join(["---"] + ["---:"] * (len(hdr_cols) - 1)) + "|"
    lines = [f"## {title}", "", header, sep]

    for r in sorted(rows, key=lambda x: (x["world"], x["seed"])):
        paired_cells: list[str] = []
        for name, _ in _PAIRED_ABLATIONS:
            ent = r["paired"].get(name)
            if ent and ent.get("diff_mean") is not None:
                p_str = f" (p={ent['p_exact']:.3g})" if ent.get("p_exact") is not None else ""
                paired_cells.append(f"{ent['diff_mean']:+.4f}{p_str}")
            else:
                paired_cells.append("—")
        ctrl_cells = [_fmt_num(r["controls"].get(name)) for name, _ in _CTRL_ABLATIONS]
        cells = (
            [
                f"`{r['world']}`",
                str(r["seed"]),
                _fmt_num(r["best_val_score"], ".5f"),
                _fmt_num(r["full"]),
                _fmt_num(r["min_ep"]),
                _fmt_num(r["ep_switch"]),
            ]
            + paired_cells
            + ctrl_cells
            + [
                _fmt_num(r["curl_rms"]),
                _fmt_num(r["c_rms_mean"]),
                _fmt_num(r["train_wall_sec"], ".1f"),
            ]
        )
        lines.append("| " + " | ".join(cells) + " |")

    for world, wagg in sorted(agg_by_world.items()):
        paired_agg_cells = [
            _fmt_mean_std(wagg["paired"].get(name, {}).get("diff_mean"), signed=True)
            for name, _ in _PAIRED_ABLATIONS
        ]
        ctrl_agg_cells = [
            _fmt_mean_std(wagg["controls"].get(name))
            for name, _ in _CTRL_ABLATIONS
        ]
        agg_cells = (
            [
                f"**`{world}` mean±std (n={wagg['n_seeds']})**",
                ",".join(str(s) for s in wagg["seeds"]),
                _fmt_mean_std(wagg["best_val_score"]),
                _fmt_mean_std(wagg["full"]),
                _fmt_mean_std(wagg["min_ep"]),
                _fmt_mean_std(wagg["ep_switch"]),
            ]
            + paired_agg_cells
            + ctrl_agg_cells
            + [
                _fmt_mean_std(wagg["curl_rms"]),
                _fmt_mean_std(wagg["c_rms_mean"]),
                _fmt_mean_std(wagg["train_wall_sec"]),
            ]
        )
        lines.append("| " + " | ".join(agg_cells) + " |")

    return "\n".join(lines)


def _format_preflight_markdown(preflight: dict[str, Any] | None) -> str:
    if not isinstance(preflight, dict):
        return ""
    attrs = preflight.get("cuda_attrs", {}) if isinstance(preflight.get("cuda_attrs"), dict) else {}
    bench = preflight.get("bench", {}) if isinstance(preflight.get("bench"), dict) else {}
    lines = [
        "## Stage 0 Preflight",
        "",
        f"- **Status**: `{preflight.get('status', 'unknown')}` | **GPU**: `{preflight.get('gpu', 'unknown')}` | **Profile**: `{preflight.get('profile', 'unknown')}`",
    ]
    if attrs:
        lines.append(
            f"- **Primary Kernel (`k_syn={attrs.get('k_syn', '?')}`)**: "
            f"`bt={attrs.get('block_threads', '?')}`, `tpn={attrs.get('tpn', '?')}`, "
            f"`reg_wek={attrs.get('reg_wek', '?')}`, `num_regs={attrs.get('num_regs', '?')}`, "
            f"`shared_bytes={attrs.get('shared_bytes', '?')} B`, "
            f"`local_spill_bytes={attrs.get('local_spill_bytes', '?')} B`, "
            f"`active_blks_per_sm={attrs.get('active_blks_per_sm', '?')}`"
        )
    if bench:
        lines.append(
            f"- **Throughput Benchmark**: `1-gen={bench.get('gen_sec', '?')} s`, "
            f"`est_360g_1seed={bench.get('est_360g_1seed_min', '?')} min` "
            f"(`{bench.get('est_360g_1seed_rmb', '?')} RMB/seed`, "
            f"`{bench.get('est_360g_3seeds_rmb', '?')} RMB/3-seeds` @ `2.10 RMB/GPU-hr`)"
        )
    return "\n".join(lines)


def build_summary(out_dir: Path | str, *, tag_prefix: str = "t4") -> dict[str, Any]:
    """Read `<tag_prefix>_train_*.json` (or `t4_train_*.json`) in `out_dir` and write summary JSON + README.md."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    run_files = sorted(out_path.glob(f"{tag_prefix}_train_*.json"))
    if not run_files and tag_prefix != "t4":
        run_files = sorted(out_path.glob("t4_train_*.json"))

    records: list[dict[str, Any]] = []
    for fp in run_files:
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                records.append(data)
        except Exception:
            continue

    records.sort(
        key=lambda r: (
            str(r.get("config", {}).get("world") or r.get("config", {}).get("world_tag") or ""),
            int(r.get("config", {}).get("seed", 0)),
        )
    )

    preflight_p = out_path / "stage0_preflight.json"
    preflight_data: dict[str, Any] | None = None
    if preflight_p.is_file():
        try:
            loaded_pf = json.loads(preflight_p.read_text(encoding="utf-8"))
            if isinstance(loaded_pf, dict):
                preflight_data = loaded_pf
        except Exception:
            preflight_data = None

    rows_1200 = [r for r in (_extract_ablation_section(rec, "ablations_1200") for rec in records) if r is not None]
    rows_2400 = [r for r in (_extract_ablation_section(rec, "ablations_2400") for rec in records) if r is not None]
    agg_1200 = _aggregate_world_ablation(rows_1200)
    agg_2400 = _aggregate_world_ablation(rows_2400)

    md_1200 = _format_horizon_markdown("ablations_1200", rows_1200, agg_1200)
    md_2400 = _format_horizon_markdown("ablations_2400", rows_2400, agg_2400)
    md_pf = _format_preflight_markdown(preflight_data)

    md_parts = ["# T4 Vascular-Router AutoDL 4090 Suite Summary", ""]
    if md_pf:
        md_parts.extend([md_pf, ""])
    md_parts.extend([md_1200, "", md_2400, ""])
    readme_text = "\n".join(md_parts)

    summary_payload: dict[str, Any] = {
        "schema": "thetrybe_t4_suite_summary_v1",
        "tag_prefix": tag_prefix,
        "n_runs": len(records),
        "stage0_preflight": preflight_data,
        "ablations_1200": {
            "per_seed": rows_1200,
            "by_world": agg_1200,
            "markdown": md_1200,
        },
        "ablations_2400": {
            "per_seed": rows_2400,
            "by_world": agg_2400,
            "markdown": md_2400,
        },
        "runs": records,
        "markdown_1200": md_1200,
        "markdown_2400": md_2400,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    sum_path = out_path / "t4_suite_summary.json"
    readme_path = out_path / "README.md"
    _atomic_write_json(sum_path, summary_payload)
    _atomic_write_text(readme_path, readme_text)
    print(readme_text, flush=True)
    print(f"Summary written to: {sum_path} and {readme_path}", flush=True)
    return summary_payload


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for `{pack, preflight, run, summary}` modes."""
    parser = argparse.ArgumentParser(
        description="T4 Vascular-Router AutoDL RTX 4090 Pack, Preflight, Multi-GPU Runner & Summary Tool"
    )
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["pack", "preflight", "run", "summary"],
    )
    parser.add_argument("--pack-dir", type=str, default=str(_LAB_DIR / "t4_4090_pack"))
    parser.add_argument("--out-dir", type=str, default=_default_out_dir())
    parser.add_argument("--cache-dir", type=str, default=_default_cache_dir())
    parser.add_argument("--gpus", type=str, default="auto")
    parser.add_argument("--worlds", type=str, default="ep3_a4")
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--input-mode", choices=["clamped", "pulse"], default="clamped")
    parser.add_argument("--gens", type=int, default=360)
    parser.add_argument("--n-pop", type=int, default=96)
    parser.add_argument("--era-len", type=int, default=2400)
    parser.add_argument("--n-mid", type=int, default=192)
    parser.add_argument("--k-syn", type=int, default=16)
    parser.add_argument("--max-d", type=int, default=24)
    parser.add_argument("--max-lsyn", type=float, default=0.25)
    parser.add_argument("--mod-steps", type=int, default=3)
    parser.add_argument("--mid-glob-weight", type=float, default=0.0)
    parser.add_argument("--raw-bound", type=float, default=5.0)
    parser.add_argument("--val-n", type=int, default=16)
    parser.add_argument("--eval-reps", type=int, default=4)
    parser.add_argument("--no-eval-2400", action="store_true")
    parser.add_argument("--log-every", type=int, default=5)
    parser.add_argument("--tag-prefix", type=str, default="t4")
    parser.add_argument("--gpu-profile", choices=list(ALL_T4_GPU_PROFILES), default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-preflight", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint dispatching `pack`, `preflight`, `run`, or `summary`."""
    args = build_arg_parser().parse_args(argv)
    if args.mode == "pack":
        manifest = pack_t4_bundle(AGI_REPO_ROOT, Path(args.pack_dir))
        print(
            f"Packed T4 AutoDL 4090 bundle: {manifest['tar_path']} "
            f"({manifest['n_files']} .py files, {manifest['archive_size_bytes']:,} B, "
            f"sha256={manifest['archive_sha256']})",
            flush=True,
        )
        print(f"Manifest written to:     {manifest['manifest_path']}", flush=True)
        print(f"Launch guide written to: {manifest['launch_guide']}", flush=True)
        return

    if args.mode == "preflight":
        run_preflight(
            out_dir=Path(args.out_dir),
            gpu_profile=args.gpu_profile,
            n_mid=int(args.n_mid),
            k_syn=int(args.k_syn),
            max_d=int(args.max_d),
            mod_steps=int(args.mod_steps),
            gpus=args.gpus,
            cache_dir=args.cache_dir,
        )
        return

    if args.mode == "run":
        run_suite(args)
        return

    if args.mode == "summary":
        build_summary(Path(args.out_dir), tag_prefix=args.tag_prefix)
        return


if __name__ == "__main__":
    main()
