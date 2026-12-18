"""Unified world registry (`Pond` continuous engines & `Pulse` causal/discrete wrappers)."""

from __future__ import annotations

import importlib

from experiments.evo.worlds.base import WorldEntry

WORLD_REGISTRY: dict[str, WorldEntry] = {}

for _mod_name, _is_multi in (
    ("pond_v3", False),
    ("pond_v5", False),
    ("pond_homeostat", False),
    ("pond_satiety", False),
    ("pond_v6", False),
    ("pond_v61", False),
    ("pulse_worlds", True),
):
    _full_mod = f"experiments.evo.worlds.{_mod_name}"
    try:
        _mod = importlib.import_module(_full_mod)
    except ModuleNotFoundError as exc:
        if exc.name == _full_mod:
            continue
        raise
    if _is_multi:
        WORLD_REGISTRY.update(_mod.WORLD_ENTRIES)
    else:
        WORLD_REGISTRY[_mod_name] = _mod.WORLD_ENTRY


def get_world(world_id: str) -> WorldEntry:
    """Return the registered `WorldEntry` for `world_id`."""
    key = str(world_id).strip()
    if key not in WORLD_REGISTRY:
        available = ", ".join(WORLD_REGISTRY.keys())
        raise KeyError(f"Unknown world_id={world_id!r}. Available worlds: {available}")
    return WORLD_REGISTRY[key]


def list_worlds(*, world_kind: str | None = None) -> list[WorldEntry]:
    """Return all registered `WorldEntry` items, optionally filtered by `world_kind`."""
    entries = list(WORLD_REGISTRY.values())
    if world_kind is not None:
        kind_str = str(world_kind).strip().lower()
        entries = [e for e in entries if e.spec.world_kind.lower() == kind_str]
    return entries


__all__ = [
    "WorldEntry",
    "WORLD_REGISTRY",
    "get_world",
    "list_worlds",
]
