"""Shared atomic I/O, JSON sanitization, tar/root resolution, secret scanning, and env helpers."""

from __future__ import annotations

from dataclasses import fields, is_dataclass
import inspect
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import tarfile
import threading
from typing import Any, Sequence


CONTENT_AGI_DIR: Path = Path("/content/agi")
CONTENT_TAR_CANDIDATES: tuple[Path, ...] = (
    Path("/content/evo_pack.tar.gz"),
    Path("/content/celltype_v5_g4_pack.tar.gz"),
    Path("/content/celltype_v51_bundle.tar.gz"),
    Path("/content/celltype_v51_autodl.tar.gz"),
    Path("/content/celltype_v52_bundle.tar.gz"),
)

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Private Key PEM", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    ("GitHub PAT", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}")),
    ("GitLab token", re.compile(r"\bglpat-[A-Za-z0-9_-]{16,}")),
    ("OpenAI/Anthropic-style key", re.compile(r"\bsk-[A-Za-z0-9_-]{16,}")),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z_-]{20,}")),
    ("AWS Access Key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("HuggingFace token", re.compile(r"\bhf_[A-Za-z0-9]{20,}")),
    (
        "Hardcoded secret assignment",
        re.compile(
            r"""(?i)\b(?:api_key|secret_key|access_token|password|autodl_token)\s*=\s*["'][^"']{8,}["']"""
        ),
    ),
)


def _tmp_sibling(path: Path) -> Path:
    return path.parent / f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"


def _atomic_write_text(path: Path | str, text: str) -> None:
    """Atomically write UTF-8 text (without BOM) using a same-directory temporary file."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = _tmp_sibling(dst)
    try:
        tmp_p.write_text(text, encoding="utf-8")
        os.replace(tmp_p, dst)
    except Exception:
        try:
            tmp_p.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _json_sanitize(obj: Any) -> Any:
    """Recursively convert tensors, arrays, dataclasses, Paths, and non-finite floats into JSON-safe primitives."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "detach") and callable(obj.detach):
        return _json_sanitize(obj.detach().cpu().tolist())
    if isinstance(obj, dict):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [_json_sanitize(x) for x in obj]
    if is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: _json_sanitize(getattr(obj, f.name)) for f in fields(obj)}
    if hasattr(obj, "tolist") and callable(obj.tolist):
        return _json_sanitize(obj.tolist())
    if hasattr(obj, "item") and callable(obj.item):
        return _json_sanitize(obj.item())
    return str(obj)


def _atomic_write_json(path: Path | str | Any, payload: Any, *, indent: int = 2) -> None:
    """Atomically serialize JSON-sanitized payload; also accepts legacy `(payload, path)` argument order."""
    if not isinstance(path, (Path, str)) and isinstance(payload, (Path, str)):
        dst, data = Path(payload), path
    else:
        dst, data = Path(path), payload
    _atomic_write_text(dst, json.dumps(_json_sanitize(data), indent=indent, ensure_ascii=False))


def _atomic_torch_save(path: Path | str, obj: Any) -> None:
    """Atomically persist a PyTorch checkpoint using `torch.save` + `os.replace`."""
    import torch

    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = _tmp_sibling(dst)
    try:
        torch.save(obj, tmp_p)
        os.replace(tmp_p, dst)
    except Exception:
        try:
            tmp_p.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _safe_extract_tar(tar_path: Path | str, dst_dir: Path | str) -> None:
    """Safely extract a tar archive while guarding against path traversal."""
    dst = Path(dst_dir)
    dst.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:*") as tf:
        if hasattr(tarfile, "data_filter"):
            tf.extractall(dst, filter="data")
        else:
            dst_resolved = dst.resolve()
            for member in tf.getmembers():
                posix = PurePosixPath(member.name)
                if posix.is_absolute() or ".." in posix.parts:
                    raise ValueError(f"Unsafe tar member path: {member.name!r}")
                target = (dst / member.name).resolve()
                if target != dst_resolved and dst_resolved not in target.parents:
                    raise ValueError(f"Escaping tar member path: {member.name!r}")
            tf.extractall(dst)


def _find_content_tar(candidates: Sequence[Path | str] | None = None) -> Path | None:
    """Return the first existing bundle tarball path among Colab/AutoDL candidates."""
    search = CONTENT_TAR_CANDIDATES if candidates is None else tuple(Path(c) for c in candidates)
    for cand in search:
        if cand.is_file():
            return cand
    return None


def _resolve_repo_root(
    *,
    allow_extract: bool = False,
    marker: str | Path = "experiments/evo/spec.py",
    tar_candidates: Sequence[Path | str] | None = None,
    content_dir: Path | str = CONTENT_AGI_DIR,
) -> Path:
    """Resolve the repository root via `AGI_REPO_ROOT`, module ancestry, CWD, or Colab tarball."""
    marker_rel = Path(marker)

    env_root = os.environ.get("AGI_REPO_ROOT", "").strip()
    if env_root:
        cand = Path(env_root).resolve()
        if (cand / marker_rel).exists():
            return cand

    if "__file__" in globals():
        here_root = Path(__file__).resolve().parents[2]
        if (here_root / marker_rel).exists():
            return here_root
    else:
        here_root = Path.cwd().resolve()
        if (here_root / marker_rel).exists():
            return here_root

    cwd_root = Path.cwd().resolve()
    if (cwd_root / marker_rel).exists():
        return cwd_root

    content_p = Path(content_dir)
    if content_p.is_dir() and (content_p / marker_rel).exists() and not allow_extract:
        return content_p

    tar_p = _find_content_tar(tar_candidates)
    if allow_extract and tar_p is not None:
        _safe_extract_tar(tar_p, content_p)
        if (content_p / marker_rel).exists():
            return content_p

    return here_root


def assert_no_secrets_in_files(
    paths_or_root: Path | str | Sequence[Path | str],
    rel_files: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Scan files (or `(repo_root, rel_files)`) and fail closed on secret filenames or patterns."""
    if rel_files is not None:
        root = Path(paths_or_root)  # type: ignore[arg-type]
        targets = [root / rel for rel in rel_files]
    elif isinstance(paths_or_root, (Path, str)):
        targets = [Path(paths_or_root)]
    else:
        targets = [Path(p) for p in paths_or_root]

    checked = 0
    for p in targets:
        name_l = p.name.lower()
        if name_l == ".env" or name_l.startswith(".env.") or name_l.endswith((".pem", ".key", ".p12", ".pfx")):
            raise ValueError(f"Refusing to package sensitive file: {p}")
        if not p.is_file():
            continue
        text = p.read_text(encoding="utf-8-sig", errors="ignore")
        checked += 1
        for label, pat in _SECRET_PATTERNS:
            m = pat.search(text)
            if m is not None:
                raise ValueError(f"Secret pattern ({label}) detected in {p}: {m.group(0)[:12]}...")
    return {"passed": True, "files_scanned": checked}


def _env_str(key: str, default: str) -> str:
    val = os.environ.get(key, "").strip()
    return val if val else default


def _env_int(key: str, default: int) -> int:
    val = os.environ.get(key, "").strip()
    return int(val) if val else default


def _env_float(key: str, default: float) -> float:
    val = os.environ.get(key, "").strip()
    return float(val) if val else default


def _env_bool(key: str, default: bool = False) -> bool:
    val = os.environ.get(key, "").strip().lower()
    if not val:
        return default
    return val in ("1", "true", "yes", "y", "on")


def _call_with_supported_kwargs(fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Invoke `fn`, forwarding only keyword parameters accepted by its signature (unless `**kwargs` is present)."""
    sig = inspect.signature(fn)
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return fn(*args, **kwargs)
    filtered = {k: v for k, v in kwargs.items() if k in params}
    return fn(*args, **filtered)


__all__ = [
    "CONTENT_AGI_DIR",
    "CONTENT_TAR_CANDIDATES",
    "_atomic_write_text",
    "_atomic_write_json",
    "_atomic_torch_save",
    "_json_sanitize",
    "_safe_extract_tar",
    "_find_content_tar",
    "_resolve_repo_root",
    "assert_no_secrets_in_files",
    "_env_str",
    "_env_int",
    "_env_float",
    "_env_bool",
    "_call_with_supported_kwargs",
]
