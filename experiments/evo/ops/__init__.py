"""Unified registry and black-box runner for the registered `experiments.evo.ops` optimizers."""

from __future__ import annotations

import importlib
import inspect
from pathlib import Path
from typing import Any, Callable, Sequence

import torch

from experiments.evo.ops.base import OpEntry
from experiments.evo.spec import OpResult, OpSpec

_OPTIONAL_OPS: tuple[tuple[str, str, str, str], ...] = (
    ("ga_natural", "ga_natural", "GA_NATURAL_SPEC", "run_ga_natural_op"),
    ("ga_spatial", "ga_spatial", "GA_SPATIAL_SPEC", "run_ga_spatial_op"),
    ("ga_spatial_v6", "ga_spatial_v6", "GA_SPATIAL_V6_SPEC", "run_ga_spatial_v6_op"),
    ("ga_spatial_v61", "ga_spatial_v61", "GA_SPATIAL_V61_SPEC", "run_ga_spatial_v61_op"),
    ("meta4i_v3", "meta4i_v3", "META4I_V3_SPEC", "run_meta4i_v3_op"),
    ("textbook_ga", "textbook_ga", "TEXTBOOK_GA_SPEC", "run_textbook_ga_op"),
    ("shade", "shade_speciated", "SHADE_SPEC", "run_shade_speciated"),
    ("es_nes", "es_nes", "ES_NES_SPEC", "run_es_nes"),
)

OP_REGISTRY: dict[str, OpEntry] = {}
for _mod_name, _op_id, _spec_attr, _fn_attr in _OPTIONAL_OPS:
    _full_mod = f"experiments.evo.ops.{_mod_name}"
    try:
        _mod_obj = importlib.import_module(_full_mod)
    except ModuleNotFoundError as exc:
        if exc.name in (_full_mod, f"{__name__}.{_mod_name}"):
            continue
        raise
    _spec_obj = getattr(_mod_obj, _spec_attr)
    _fn_obj = getattr(_mod_obj, _fn_attr)
    globals()[_spec_attr] = _spec_obj
    globals()[_fn_attr] = _fn_obj
    OP_REGISTRY[_op_id] = OpEntry(spec=_spec_obj, run_fn=_fn_obj)

_OP_ALIASES: dict[str, str] = {
    "shade": "shade_speciated",
    "nes": "es_nes",
    "es": "es_nes",
}


def _resolve_op_id(op_id: str) -> str:
    key = str(op_id).strip().lower()
    return _OP_ALIASES.get(key, key)


def list_ops() -> tuple[str, ...]:
    """Return registered optimizer IDs in canonical order."""
    return tuple(OP_REGISTRY.keys())


def list_op_specs() -> list[OpSpec]:
    """Return `OpSpec` metadata for all registered optimization operators."""
    return [entry.spec for entry in OP_REGISTRY.values()]


def get_op(op_id: str) -> OpEntry:
    """Look up a registered optimization operator entry by `op_id`."""
    canon = _resolve_op_id(op_id)
    if canon not in OP_REGISTRY:
        raise KeyError(f"Unknown op_id={op_id!r}; expected one of {list_ops()}")
    return OP_REGISTRY[canon]


def run_op(
    op_id: str,
    *,
    init_low: torch.Tensor | Sequence[float] | None = None,
    init_high: torch.Tensor | Sequence[float] | None = None,
    dim: int | None = None,
    eval_batch_fn: Callable[..., Any],
    n_pop: int | None = None,
    n_gens: int = 64,
    train_seed: int = 0,
    canonicalize_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    init_center: torch.Tensor | None = None,
    state_out: Path | str | None = None,
    resume_from: Path | str | None = None,
    checkpoint_gens: Sequence[int] | set[int] | None = None,
    checkpoint_hook: Callable[[int, torch.Tensor, dict[str, Any]], None] | None = None,
    **op_kwargs: Any,
) -> OpResult:
    """Execute any registered black-box evolutionary optimizer with a unified signature."""
    entry = get_op(op_id)
    if (init_low is None) != (init_high is None):
        raise ValueError("init_low and init_high must both be provided or both be None")

    dim_val: int | None = None
    if dim is not None:
        if isinstance(dim, bool) or int(dim) <= 0:
            raise ValueError(f"dim must be a positive integer, got {dim!r}")
        dim_val = int(dim)

    if init_low is None and init_high is None:
        if dim_val is None:
            raise ValueError("Either (init_low, init_high) or a positive dim must be provided")
        eff_low: Any = torch.full((dim_val,), -1.0, dtype=torch.float32)
        eff_high: Any = torch.full((dim_val,), 1.0, dtype=torch.float32)
    else:
        eff_low = init_low
        eff_high = init_high
        if dim_val is not None:
            n_low = int(torch.as_tensor(eff_low).numel())
            if n_low != dim_val:
                raise ValueError(f"dim={dim_val} mismatches init_low length {n_low}")

    eff_n_pop = int(entry.spec.default_n_pop) if n_pop is None else int(n_pop)
    run_kwargs: dict[str, Any] = {
        "init_low": eff_low,
        "init_high": eff_high,
        "eval_batch_fn": eval_batch_fn,
        "n_pop": eff_n_pop,
        "n_gens": n_gens,
        "train_seed": train_seed,
        "canonicalize_fn": canonicalize_fn,
        "init_center": init_center,
        "state_out": state_out,
        "resume_from": resume_from,
        "checkpoint_gens": checkpoint_gens,
        "checkpoint_hook": checkpoint_hook,
        **op_kwargs,
    }
    try:
        sig_params = inspect.signature(entry.run_fn).parameters
    except (TypeError, ValueError):
        sig_params = {}
    if "dim" in sig_params:
        run_kwargs["dim"] = dim_val
    return entry.run_fn(**run_kwargs)


__all__ = [
    "OP_REGISTRY",
    "OpEntry",
    "get_op",
    "list_ops",
    "list_op_specs",
    "run_op",
]
