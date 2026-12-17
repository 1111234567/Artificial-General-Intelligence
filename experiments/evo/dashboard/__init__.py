"""Modular zero-CDN three-domain dashboard package (`Brain` / `Ops` / `World` + `Overview`)."""

from __future__ import annotations

from typing import Any

from experiments.evo.dashboard.interface import (
    CELLTYPE_REGISTRY,
    DATA_ROOT,
    EVO_DATA_ROOT,
    FROZEN_SUMMARY_PATH,
    REPO_ROOT,
    CelltypeArmSpec,
    CelltypeVersionAdapter,
    CelltypeVersionSpec,
    analyze_evolution_trends,
    canonical_82_sha256,
    compute_pond_kinematics_and_compact_traj,
    compute_v2_fplast_audit,
    compute_v51_kinematics_and_compact_traj,
    decode_genome,
    develop_batch,
    dispatch_g4_cli,
    export_frozen_summary,
    extract_canonical_82_baseline,
    get_arm_spec,
    get_version_adapter,
    init_genome,
    list_arms,
    list_versions,
    load_all_versions,
    load_checkpoint,
    load_spec_catalogs,
    load_version_dataset,
    make_zero_degenerate_genome,
    resolve_version_for_arm,
)


def __getattr__(name: str) -> Any:
    if name in ("build_dashboard_html", "generate_dashboard_html", "main"):
        from experiments.evo.dashboard import builder

        return getattr(builder, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "REPO_ROOT",
    "DATA_ROOT",
    "EVO_DATA_ROOT",
    "FROZEN_SUMMARY_PATH",
    "CelltypeVersionSpec",
    "CelltypeArmSpec",
    "CelltypeVersionAdapter",
    "CELLTYPE_REGISTRY",
    "list_versions",
    "get_version_adapter",
    "resolve_version_for_arm",
    "list_arms",
    "get_arm_spec",
    "init_genome",
    "make_zero_degenerate_genome",
    "decode_genome",
    "develop_batch",
    "load_checkpoint",
    "dispatch_g4_cli",
    "compute_v2_fplast_audit",
    "analyze_evolution_trends",
    "compute_pond_kinematics_and_compact_traj",
    "compute_v51_kinematics_and_compact_traj",
    "load_version_dataset",
    "load_all_versions",
    "load_spec_catalogs",
    "extract_canonical_82_baseline",
    "canonical_82_sha256",
    "export_frozen_summary",
    "build_dashboard_html",
    "generate_dashboard_html",
    "main",
]
