"""Shared black-box optimizer utilities and registry entry types for `experiments.evo.ops`."""

from __future__ import annotations

from dataclasses import dataclass
import inspect
from pathlib import Path
import shutil
import tempfile
from typing import Any, Callable, Sequence

import numpy as np
import torch

from experiments.evo.spec import OpResult, OpSpec


@dataclass(frozen=True)
class OpEntry:
    """Registered optimization operator pairing an `OpSpec` with its unified runner."""

    spec: OpSpec
    run_fn: Callable[..., OpResult]

    @property
    def op_id(self) -> str:
        return self.spec.op_id

    def __call__(self, *args: Any, **kwargs: Any) -> OpResult:
        return self.run_fn(*args, **kwargs)


def normalize_bounds(
    init_low: torch.Tensor | Sequence[float],
    init_high: torch.Tensor | Sequence[float],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate and normalize `[init_low, init_high]` to CPU float32 1D tensors."""
    low = torch.as_tensor(init_low, dtype=torch.float32, device="cpu").reshape(-1).clone()
    high = torch.as_tensor(init_high, dtype=torch.float32, device="cpu").reshape(-1).clone()
    if low.numel() == 0:
        raise ValueError("init_low must be non-empty")
    if low.shape != high.shape:
        raise ValueError(f"Bound shape mismatch: init_low={tuple(low.shape)} vs init_high={tuple(high.shape)}")
    if not (bool(torch.isfinite(low).all().item()) and bool(torch.isfinite(high).all().item())):
        raise ValueError("init_low and init_high must be finite")
    if not bool((high >= low).all().item()):
        raise ValueError("Every coordinate must satisfy init_high >= init_low")
    return low, high


def normalize_init_center(
    init_center: torch.Tensor | Sequence[float] | None,
    dim: int,
) -> torch.Tensor | None:
    """Validate optional `init_center` as a CPU float32 1D tensor of length `dim`."""
    if init_center is None:
        return None
    vec = torch.as_tensor(init_center, dtype=torch.float32, device="cpu").reshape(-1).clone()
    if int(vec.numel()) != int(dim):
        raise ValueError(f"init_center dim mismatch: expected {dim}, got {int(vec.numel())}")
    if not bool(torch.isfinite(vec).all().item()):
        raise ValueError("init_center contains non-finite values")
    return vec


def make_bounds_scale(low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
    """Dimensionless per-gene step scale `(high - low) / 6.0` (clamped at `1e-3`)."""
    return ((high - low) / 6.0).clamp_min(1e-3).to(dtype=torch.float32)


def sample_wide_lhs(
    n: int,
    low: torch.Tensor,
    high: torch.Tensor,
    *,
    rng: torch.Generator,
) -> torch.Tensor:
    """Stratified Latin Hypercube Sampling across `[low, high]`."""
    n_i = max(1, int(n))
    dim = int(low.numel())
    out = torch.empty((n_i, dim), dtype=torch.float32)
    span = (high - low).to(dtype=torch.float32)
    lo = low.to(dtype=torch.float32)
    for d in range(dim):
        perm = torch.randperm(n_i, generator=rng, dtype=torch.float32)
        u = (perm + torch.rand((n_i,), generator=rng, dtype=torch.float32)) / float(n_i)
        out[:, d] = lo[d] + u * span[d]
    return out


def _robust_score_scale(vals: list[float] | Sequence[float]) -> float:
    """Affine-equivariant robust score dispersion (IQR, falling back to `0.5 * range`)."""
    if len(vals) < 2:
        return 0.0
    arr = np.asarray(vals, dtype=np.float64)
    q25, q75 = np.percentile(arr, [25.0, 75.0])
    iqr = float(q75 - q25)
    if iqr > 0.0:
        return iqr
    return 0.5 * float(arr.max() - arr.min())


def count_positional_params(fn: Callable[..., Any]) -> int:
    """Return positional parameter count (or -1 if `*args` is accepted)."""
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return 2
    cnt = 0
    for p in params:
        if p.kind == inspect.Parameter.VAR_POSITIONAL:
            return -1
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
            cnt += 1
    return cnt


def eval_blackbox_batch(
    eval_batch_fn: Callable[..., Any],
    cand_x: torch.Tensor,
    gen_idx: int,
) -> torch.Tensor:
    """Evaluate `[B, D]` candidates through a 1-arg or 2-arg black-box objective returning CPU float32 `[B]`."""
    n_pos = count_positional_params(eval_batch_fn)
    if n_pos == 1:
        raw = eval_batch_fn(cand_x)
    else:
        raw = eval_batch_fn(cand_x, int(gen_idx))
    if isinstance(raw, tuple):
        raw = raw[0]
    elif isinstance(raw, dict):
        raw = raw["scores"]
    sc = torch.as_tensor(raw, dtype=torch.float32).detach().cpu().reshape(int(cand_x.shape[0]))
    return torch.where(torch.isfinite(sc), sc, torch.full_like(sc, -1e6))


def call_world_eval_batch(
    eval_batch_fn: Callable[..., Any],
    cand_x: torch.Tensor,
    stream: Any,
    b_seeds: Sequence[int],
    gen_idx: int,
    total_ticks_override: int | None = None,
) -> torch.Tensor:
    """Dispatch `[B, D]` candidates to 1/2-arg black-box or 4/5-arg world `eval_batch_fn` and sanitize NaNs."""
    try:
        params = list(inspect.signature(eval_batch_fn).parameters.values())
    except (TypeError, ValueError):
        params = []
    pos_cnt = sum(
        1
        for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    )
    has_varpos = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
    has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
    if not has_varpos and pos_cnt == 1:
        raw = eval_batch_fn(cand_x)
    elif not has_varpos and pos_cnt == 2:
        raw = eval_batch_fn(cand_x, int(gen_idx))
    else:
        b_seeds_arg = b_seeds if isinstance(b_seeds, list) else list(b_seeds)
        has_named_ov = any(
            p.name == "total_ticks_override"
            and p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
            for p in params
        )
        if total_ticks_override is not None and (has_named_ov or has_varkw):
            raw = eval_batch_fn(
                cand_x,
                stream,
                b_seeds_arg,
                int(gen_idx),
                total_ticks_override=int(total_ticks_override),
            )
        elif total_ticks_override is not None and pos_cnt >= 5:
            raw = eval_batch_fn(cand_x, stream, b_seeds_arg, int(gen_idx), int(total_ticks_override))
        else:
            raw = eval_batch_fn(cand_x, stream, b_seeds_arg, int(gen_idx))
    if isinstance(raw, tuple):
        raw = raw[0]
    elif isinstance(raw, dict):
        raw = raw["scores"]
    sc = torch.as_tensor(raw, dtype=torch.float32).detach().cpu().reshape(int(cand_x.shape[0]))
    return torch.where(torch.isfinite(sc), sc, torch.full_like(sc, -1e6))


def sanitize_checkpoint_gens(checkpoint_gens: Sequence[int] | set[int] | None) -> set[int]:
    if not checkpoint_gens:
        return set()
    return {int(g) for g in checkpoint_gens if int(g) > 0}


def prepare_state_paths(
    state_out: Path | str | None,
    resume_from: Path | str | None,
    *,
    resume: bool = True,
) -> tuple[Path | None, Path | None]:
    """Resolve `(load_path, save_path)` without mutating `resume_from` or reloading stale `state_out`."""
    save_path = Path(state_out) if state_out is not None else None
    if (not bool(resume)) or (resume_from is None):
        return None, save_path
    r_path = Path(resume_from)
    return (r_path if r_path.is_file() else None), save_path


def seed_v9_state_file(
    state_out: Path | str | None,
    resume_from: Path | str | None,
    *,
    resume: bool = True,
) -> tuple[Path | None, tempfile.TemporaryDirectory[str] | None]:
    """Prepare a writable state path for wrappers that read and write the same `state_out` file."""
    save_path = Path(state_out) if state_out is not None else None
    if (not bool(resume)) or (resume_from is None):
        if save_path is not None:
            save_path.unlink(missing_ok=True)
        return save_path, None
    r_path = Path(resume_from)
    if save_path is not None:
        if r_path.is_file():
            if r_path.resolve() != save_path.resolve():
                save_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_p = save_path.with_suffix(".seedtmp")
                shutil.copy2(r_path, tmp_p)
                tmp_p.replace(save_path)
        else:
            save_path.unlink(missing_ok=True)
        return save_path, None
    if r_path.is_file():
        tmp_dir = tempfile.TemporaryDirectory(prefix="evo_v9_resume_")
        tmp_state = Path(tmp_dir.name) / "resume_state.pt"
        shutil.copy2(r_path, tmp_state)
        return tmp_state, tmp_dir
    return None, None


__all__ = [
    "OpEntry",
    "normalize_bounds",
    "normalize_init_center",
    "make_bounds_scale",
    "sample_wide_lhs",
    "_robust_score_scale",
    "count_positional_params",
    "eval_blackbox_batch",
    "call_world_eval_batch",
    "sanitize_checkpoint_gens",
    "prepare_state_paths",
    "seed_v9_state_file",
]
