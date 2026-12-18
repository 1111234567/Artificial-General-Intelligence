"""Unified brain registry aggregating celltype (V0..V5/V5.1) and legacy fluid/MAC-NS brains."""

from __future__ import annotations

import importlib

from experiments.evo.brains.base import BrainEntry
from experiments.evo.spec import BrainSpec

_BRAIN_MODULES: tuple[str, ...] = (
    "celltype_v0",
    "celltype_v1",
    "celltype_v2",
    "celltype_v3",
    "celltype_v4",
    "celltype_v5",
    "legacy_fluid",
    "celltype_v6",
    "celltype_v61",
)

_loaded_entries: list[BrainEntry] = []
_loaded_module_names: list[str] = []
for _mod_name in _BRAIN_MODULES:
    _full_mod = f"experiments.evo.brains.{_mod_name}"
    try:
        _mod = importlib.import_module(_full_mod)
    except ModuleNotFoundError as exc:
        if exc.name != _full_mod:
            raise
        continue
    globals()[_mod_name] = _mod
    _loaded_module_names.append(_mod_name)
    _loaded_entries.extend(_mod.get_brain_entries())

BRAIN_ENTRIES: tuple[BrainEntry, ...] = tuple(_loaded_entries)

BRAIN_REGISTRY: dict[str, BrainEntry] = {}
for _entry in BRAIN_ENTRIES:
    if _entry.brain_id in BRAIN_REGISTRY:
        raise RuntimeError(f"Duplicate brain_id detected in BRAIN_REGISTRY: {_entry.brain_id!r}")
    BRAIN_REGISTRY[_entry.brain_id] = _entry

_BRAIN_ALIASES: dict[str, str] = {
    "v0": "celltype_v0",
    "v1": "celltype_v1",
    "v2": "celltype_v2",
    "v3": "celltype_v3",
    "v4": "celltype_v4",
    "v5": "celltype_v5",
    "v51": "celltype_v5",
    "celltype_v51": "celltype_v5",
    "celltype_v5_model": "celltype_v5",
    "celltype_v51_model": "celltype_v5",
    "v6": "celltype_v6",
    "celltype_v6_model": "celltype_v6",
    "v61": "celltype_v61",
    "v6.1": "celltype_v61",
    "v6_1": "celltype_v61",
    "celltype_v61_model": "celltype_v61",
}


def get_brain(brain_id: str) -> BrainEntry:
    """Return the registered `BrainEntry` for `brain_id` (supporting canonical aliases)."""
    key = str(brain_id).strip()
    canon = _BRAIN_ALIASES.get(key.lower(), key)
    if canon not in BRAIN_REGISTRY:
        available = ", ".join(BRAIN_REGISTRY.keys())
        raise KeyError(f"Unknown brain_id={brain_id!r}. Available brains: {available}")
    return BRAIN_REGISTRY[canon]


def list_brains(
    *,
    world_kind: str | None = None,
    family: str | None = None,
    world_id: str | None = None,
) -> list[BrainEntry]:
    """Return all registered `BrainEntry` items, optionally filtered by kind, family, or world."""
    entries = list(BRAIN_REGISTRY.values())
    if world_kind is not None:
        kind_s = str(world_kind).strip().lower()
        entries = [e for e in entries if e.spec.world_kind.lower() == kind_s]
    if family is not None:
        fam_s = str(family).strip().lower()
        entries = [e for e in entries if e.spec.family.lower() == fam_s]
    if world_id is not None:
        wid_s = str(world_id).strip()
        entries = [e for e in entries if not e.spec.supported_worlds or wid_s in e.spec.supported_worlds]
    return entries


def list_brain_ids(
    *,
    world_kind: str | None = None,
    family: str | None = None,
    world_id: str | None = None,
) -> tuple[str, ...]:
    """Return registered brain identifiers in canonical registry order."""
    return tuple(e.brain_id for e in list_brains(world_kind=world_kind, family=family, world_id=world_id))


def list_brain_specs(
    *,
    world_kind: str | None = None,
    family: str | None = None,
    world_id: str | None = None,
) -> list[BrainSpec]:
    """Return `BrainSpec` metadata objects for registered brains matching optional filters."""
    return [e.spec for e in list_brains(world_kind=world_kind, family=family, world_id=world_id)]


__all__ = [
    "BrainEntry",
    "BRAIN_ENTRIES",
    "BRAIN_REGISTRY",
    "get_brain",
    "list_brains",
    "list_brain_ids",
    "list_brain_specs",
    *_loaded_module_names,
]
