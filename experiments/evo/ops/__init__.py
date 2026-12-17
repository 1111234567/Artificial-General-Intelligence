"""Unified registry and black-box runner for the registered `experiments.evo.ops` optimizers."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any, Callable, Sequence

import torch

from experiments.evo.ops.base import OpEntry
from experiments.evo.spec import OpResult, OpSpec

_OPTIONAL_OPS: tuple[tuple[str, str, str, str], ...] = (
    ("ga_natural", "ga_natural", "GA_NATURAL_SPEC", "run_ga_natural_op"),
    ("ga_spatial", "ga_spatial", "GA_SPATIAL_SPEC", "run_ga_spatial_op"),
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
    init_low: torch.Tensor,
    init_high: torch.Tensor,
    eval_batch_fn: Callable[[torch.Tensor, int], torch.Tensor],
    n_pop: int = 192,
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
    return entry.run_fn(
        init_low=init_low,
        init_high=init_high,
        eval_batch_fn=eval_batch_fn,
        n_pop=n_pop,
        n_gens=n_gens,
        train_seed=train_seed,
        canonicalize_fn=canonicalize_fn,
        init_center=init_center,
        state_out=state_out,
        resume_from=resume_from,
        checkpoint_gens=checkpoint_gens,
        checkpoint_hook=checkpoint_hook,
        **op_kwargs,
    )


__all__ = [
    "OP_REGISTRY",
    "OpEntry",
    "get_op",
    "list_ops",
    "list_op_specs",
    "run_op",
]
