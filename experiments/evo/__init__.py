"""Orthogonal evolution benchmark package: decoupled brains x worlds x ops + presets & CLI.

Uses lazy ``__getattr__`` exports so invoking ``python -m experiments.evo`` or
``python -m experiments.evo.runner`` never triggers eager ``runpy`` submodule
re-import warnings.
"""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # spec
    "BrainSpec": ("experiments.evo.spec", "BrainSpec"),
    "WorldSpec": ("experiments.evo.spec", "WorldSpec"),
    "OpSpec": ("experiments.evo.spec", "OpSpec"),
    "OpResult": ("experiments.evo.spec", "OpResult"),
    "RunConfig": ("experiments.evo.spec", "RunConfig"),
    "validate_compatibility": ("experiments.evo.spec", "validate_compatibility"),
    # brains
    "BRAIN_REGISTRY": ("experiments.evo.brains", "BRAIN_REGISTRY"),
    "get_brain": ("experiments.evo.brains", "get_brain"),
    "list_brains": ("experiments.evo.brains", "list_brains"),
    "list_brain_ids": ("experiments.evo.brains", "list_brain_ids"),
    "list_brain_specs": ("experiments.evo.brains", "list_brain_specs"),
    # worlds
    "WORLD_REGISTRY": ("experiments.evo.worlds", "WORLD_REGISTRY"),
    "get_world": ("experiments.evo.worlds", "get_world"),
    "list_worlds": ("experiments.evo.worlds", "list_worlds"),
    # ops
    "OP_REGISTRY": ("experiments.evo.ops", "OP_REGISTRY"),
    "get_op": ("experiments.evo.ops", "get_op"),
    "list_ops": ("experiments.evo.ops", "list_ops"),
    "list_op_specs": ("experiments.evo.ops", "list_op_specs"),
    "run_op": ("experiments.evo.ops", "run_op"),
    # presets
    "PresetSpec": ("experiments.evo.presets", "PresetSpec"),
    "PRESETS_REGISTRY": ("experiments.evo.presets", "PRESETS_REGISTRY"),
    "get_preset": ("experiments.evo.presets", "get_preset"),
    "list_presets": ("experiments.evo.presets", "list_presets"),
    "parse_arms_spec": ("experiments.evo.presets", "parse_arms_spec"),
    "parse_arm_body": ("experiments.evo.presets", "parse_arm_body"),
    # runner (strictly lazy)
    "ResolvedTarget": ("experiments.evo.runner", "ResolvedTarget"),
    "build_parser": ("experiments.evo.runner", "build_parser"),
    "build_unified_summary": ("experiments.evo.runner", "build_unified_summary"),
    "build_v51_summary": ("experiments.evo.runner", "build_v51_summary"),
    "main": ("experiments.evo.runner", "main"),
    "pack_bundle": ("experiments.evo.runner", "pack_bundle"),
    "resolve_target": ("experiments.evo.runner", "resolve_target"),
    "run_preflight": ("experiments.evo.runner", "run_preflight"),
    # dashboard
    "build_dashboard_html": ("experiments.evo.dashboard", "build_dashboard_html"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name)
    value = getattr(mod, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY_EXPORTS))


__all__ = sorted(_LAZY_EXPORTS)
