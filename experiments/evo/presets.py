"""Declarative preset registry and legacy arm specification parsers for ``experiments.evo``.

This module centralizes all reproducible benchmark presets (``v0``, ``v1``, ``v2``,
``v3``, ``v4``, ``v5``, ``v51``, ``v52``, ``v6``, ``v61``) onto orthogonal
``(brain_id, world_id, op_id)`` bindings, while preserving legacy arm lists, alias
specs, and body parsers so the V0–V6.1 test suites and unified CLI operate against a
single source of truth.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from experiments.evo.io_utils import _resolve_repo_root


# ---------------------------------------------------------------------------
# Shared Defaults & Legacy Arm Tables
# ---------------------------------------------------------------------------

DEFAULT_SCALE_MIDS: tuple[int, ...] = (384, 768, 1152)

V0_DEFAULT_EVO_GENS: int = 360
V1_DEFAULT_EVO_GENS: int = 360
V2_DEFAULT_EVO_GENS: int = 420
V3_DEFAULT_EVO_GENS: int = 1280
V4_DEFAULT_EVO_GENS: int = 2560
V5_DEFAULT_EVO_GENS: int = 2560
V51_DEFAULT_EVO_GENS: int = 5120
V52_DEFAULT_EVO_GENS: int = 5120
V6_DEFAULT_EVO_GENS: int = 5120
V61_DEFAULT_EVO_GENS: int = 20480

V4_DEFAULT_MILESTONES: tuple[int, ...] = (640, 1280, 1920, 2560)
V5_DEFAULT_MILESTONES: tuple[int, ...] = (640, 1280, 1920, 2560)
V51_DEFAULT_MILESTONES: tuple[int, ...] = (640, 1280, 2560, 3840, 5120)
V52_DEFAULT_MILESTONES: tuple[int, ...] = (640, 1280, 2560, 3840, 5120)
V6_DEFAULT_MILESTONES: tuple[int, ...] = (640, 1280, 2560, 3840, 5120)
V61_DEFAULT_MILESTONES: tuple[int, ...] = (640, 1280, 2560, 5120, 10240, 15360, 20480)

# --- V0 / V10B (12 arms) ---
V10B_GROUP_A_ARMS: tuple[str, ...] = (
    "a1_drive_ro4",
    "a2_5type_ro4",
    "a3_drive_ro2",
    "a4_5type_ro2",
    "a5_drive_wta",
    "a6_5type_wta",
)
V10B_GROUP_B_ARMS: tuple[str, ...] = (
    "b1_inhib_ro4",
    "b2_gate_ro4",
    "b3_mul_ro4",
    "b4_mod_ro4",
)
V10B_GROUP_C_ARMS: tuple[str, ...] = (
    "c1_5type_ro4_perm",
    "c2_5type_wta_perm",
)
V10B_ALL_12_ARMS: tuple[str, ...] = V10B_GROUP_A_ARMS + V10B_GROUP_B_ARMS + V10B_GROUP_C_ARMS
V0_GROUP_A_ARMS: tuple[str, ...] = V10B_GROUP_A_ARMS
V0_GROUP_B_ARMS: tuple[str, ...] = V10B_GROUP_B_ARMS
V0_GROUP_C_ARMS: tuple[str, ...] = V10B_GROUP_C_ARMS
V0_ALL_12_ARMS: tuple[str, ...] = V10B_ALL_12_ARMS

V10B_ARM_ALIASES: dict[str, tuple[str, ...]] = {
    "all": V10B_ALL_12_ARMS,
    "12": V10B_ALL_12_ARMS,
    "half1": V10B_GROUP_A_ARMS,
    "g4_1": V10B_GROUP_A_ARMS,
    "group_a": V10B_GROUP_A_ARMS,
    "a": V10B_GROUP_A_ARMS,
    "half2": V10B_GROUP_B_ARMS + V10B_GROUP_C_ARMS,
    "g4_2": V10B_GROUP_B_ARMS + V10B_GROUP_C_ARMS,
    "group_bc": V10B_GROUP_B_ARMS + V10B_GROUP_C_ARMS,
    "bc": V10B_GROUP_B_ARMS + V10B_GROUP_C_ARMS,
    "group_b": V10B_GROUP_B_ARMS,
    "b": V10B_GROUP_B_ARMS,
    "group_c": V10B_GROUP_C_ARMS,
    "c": V10B_GROUP_C_ARMS,
}

# --- V1 (10 arms) ---
V1_GROUP_G1_ARMS: tuple[str, ...] = (
    "v1_bitanh_ei",
    "v1_postanh_ei",
    "v1_lif_ei",
)
V1_GROUP_G2_ARMS: tuple[str, ...] = (
    "v1_bitanh_5type",
    "v1_postanh_5type",
    "v1_lif_5type",
)
V1_GROUP_G3_ARMS: tuple[str, ...] = (
    "v1_postanh_ei_diff",
    "v1_postanh_5type_diff",
    "v1_postanh_5type_perm",
    "v1_lif_5type_perm",
)
V1_ALL_10_ARMS: tuple[str, ...] = V1_GROUP_G1_ARMS + V1_GROUP_G2_ARMS + V1_GROUP_G3_ARMS
V1_HALF1_ARMS: tuple[str, ...] = V1_ALL_10_ARMS[:5]
V1_HALF2_ARMS: tuple[str, ...] = V1_ALL_10_ARMS[5:]

V1_ARM_ALIASES: dict[str, tuple[str, ...]] = {
    "all": V1_ALL_10_ARMS,
    "10": V1_ALL_10_ARMS,
    "half1": V1_HALF1_ARMS,
    "g4_1": V1_HALF1_ARMS,
    "half2": V1_HALF2_ARMS,
    "g4_2": V1_HALF2_ARMS,
    "g1": V1_GROUP_G1_ARMS,
    "g2": V1_GROUP_G2_ARMS,
    "g3": V1_GROUP_G3_ARMS,
}

# --- V2 (12 arms) ---
V2_HAND_6_ARMS: tuple[str, ...] = (
    "v2_bitanh_diff_hand",
    "v2_bitanh_state_hand",
    "v2_postanh_diff_hand",
    "v2_postanh_state_hand",
    "v2_lif_diff_hand",
    "v2_lif_state_hand",
)
V2_MLP_6_ARMS: tuple[str, ...] = (
    "v2_bitanh_diff_mlp",
    "v2_bitanh_state_mlp",
    "v2_postanh_diff_mlp",
    "v2_postanh_state_mlp",
    "v2_lif_diff_mlp",
    "v2_lif_state_mlp",
)
V2_ALL_12_ARMS: tuple[str, ...] = V2_HAND_6_ARMS + V2_MLP_6_ARMS
V2_ALL_ARMS: tuple[str, ...] = V2_ALL_12_ARMS
V2_BITANH_ARMS: tuple[str, ...] = tuple(a for a in V2_ALL_12_ARMS if "_bitanh_" in a)
V2_POSTANH_ARMS: tuple[str, ...] = tuple(a for a in V2_ALL_12_ARMS if "_postanh_" in a)
V2_LIF_ARMS: tuple[str, ...] = tuple(a for a in V2_ALL_12_ARMS if "_lif_" in a)
V2_DIFF_ARMS: tuple[str, ...] = tuple(a for a in V2_ALL_12_ARMS if "_diff_" in a)
V2_STATE_ARMS: tuple[str, ...] = tuple(a for a in V2_ALL_12_ARMS if "_state_" in a)
V2_HALF1_ARMS: tuple[str, ...] = V2_ALL_12_ARMS[:6]
V2_HALF2_ARMS: tuple[str, ...] = V2_ALL_12_ARMS[6:]

V2_ARM_ALIASES: dict[str, tuple[str, ...]] = {
    "all": V2_ALL_12_ARMS,
    "12": V2_ALL_12_ARMS,
    "hand": V2_HAND_6_ARMS,
    "mlp": V2_MLP_6_ARMS,
    "bitanh": V2_BITANH_ARMS,
    "postanh": V2_POSTANH_ARMS,
    "lif": V2_LIF_ARMS,
    "diff": V2_DIFF_ARMS,
    "state": V2_STATE_ARMS,
    "half1": V2_HALF1_ARMS,
    "g4_1": V2_HALF1_ARMS,
    "half2": V2_HALF2_ARMS,
    "g4_2": V2_HALF2_ARMS,
}

# --- V3 (24 arms: 2 bodies x 3 activations x 2 traces x 2 plast) ---
V3_JELLY_HAND_6_ARMS: tuple[str, ...] = (
    "v3_jelly_bitanh_diff_hand",
    "v3_jelly_bitanh_state_hand",
    "v3_jelly_postanh_diff_hand",
    "v3_jelly_postanh_state_hand",
    "v3_jelly_lif_diff_hand",
    "v3_jelly_lif_state_hand",
)
V3_JELLY_MLP_6_ARMS: tuple[str, ...] = (
    "v3_jelly_bitanh_diff_mlp",
    "v3_jelly_bitanh_state_mlp",
    "v3_jelly_postanh_diff_mlp",
    "v3_jelly_postanh_state_mlp",
    "v3_jelly_lif_diff_mlp",
    "v3_jelly_lif_state_mlp",
)
V3_FISH_HAND_6_ARMS: tuple[str, ...] = (
    "v3_fish_bitanh_diff_hand",
    "v3_fish_bitanh_state_hand",
    "v3_fish_postanh_diff_hand",
    "v3_fish_postanh_state_hand",
    "v3_fish_lif_diff_hand",
    "v3_fish_lif_state_hand",
)
V3_FISH_MLP_6_ARMS: tuple[str, ...] = (
    "v3_fish_bitanh_diff_mlp",
    "v3_fish_bitanh_state_mlp",
    "v3_fish_postanh_diff_mlp",
    "v3_fish_postanh_state_mlp",
    "v3_fish_lif_diff_mlp",
    "v3_fish_lif_state_mlp",
)
V3_JELLY_12_ARMS: tuple[str, ...] = V3_JELLY_HAND_6_ARMS + V3_JELLY_MLP_6_ARMS
V3_FISH_12_ARMS: tuple[str, ...] = V3_FISH_HAND_6_ARMS + V3_FISH_MLP_6_ARMS
V3_HAND_12_ARMS: tuple[str, ...] = V3_JELLY_HAND_6_ARMS + V3_FISH_HAND_6_ARMS
V3_MLP_12_ARMS: tuple[str, ...] = V3_JELLY_MLP_6_ARMS + V3_FISH_MLP_6_ARMS
V3_ALL_24_ARMS: tuple[str, ...] = V3_JELLY_12_ARMS + V3_FISH_12_ARMS
V3_ALL_ARMS: tuple[str, ...] = V3_ALL_24_ARMS
V3_BITANH_ARMS: tuple[str, ...] = tuple(a for a in V3_ALL_24_ARMS if "_bitanh_" in a)
V3_POSTANH_ARMS: tuple[str, ...] = tuple(a for a in V3_ALL_24_ARMS if "_postanh_" in a)
V3_LIF_ARMS: tuple[str, ...] = tuple(a for a in V3_ALL_24_ARMS if "_lif_" in a)
V3_DIFF_ARMS: tuple[str, ...] = tuple(a for a in V3_ALL_24_ARMS if "_diff_" in a)
V3_STATE_ARMS: tuple[str, ...] = tuple(a for a in V3_ALL_24_ARMS if "_state_" in a)

V3_ARM_ALIASES: dict[str, tuple[str, ...]] = {
    "all": V3_ALL_24_ARMS,
    "24": V3_ALL_24_ARMS,
    "jelly": V3_JELLY_12_ARMS,
    "fish": V3_FISH_12_ARMS,
    "half1": V3_JELLY_12_ARMS,
    "g4_1": V3_JELLY_12_ARMS,
    "half2": V3_FISH_12_ARMS,
    "g4_2": V3_FISH_12_ARMS,
    "hand": V3_HAND_12_ARMS,
    "mlp": V3_MLP_12_ARMS,
    "jelly_hand": V3_JELLY_HAND_6_ARMS,
    "jelly_mlp": V3_JELLY_MLP_6_ARMS,
    "fish_hand": V3_FISH_HAND_6_ARMS,
    "fish_mlp": V3_FISH_MLP_6_ARMS,
    "bitanh": V3_BITANH_ARMS,
    "postanh": V3_POSTANH_ARMS,
    "lif": V3_LIF_ARMS,
    "diff": V3_DIFF_ARMS,
    "state": V3_STATE_ARMS,
}

# --- V4 (12 arms: 2 bodies x 3 activations x 2 traces x gru2d) ---
V4_JELLY_6_ARMS: tuple[str, ...] = (
    "v4_jelly_bitanh_diff_gru2d",
    "v4_jelly_bitanh_state_gru2d",
    "v4_jelly_postanh_diff_gru2d",
    "v4_jelly_postanh_state_gru2d",
    "v4_jelly_lif_diff_gru2d",
    "v4_jelly_lif_state_gru2d",
)
V4_FISH_6_ARMS: tuple[str, ...] = (
    "v4_fish_bitanh_diff_gru2d",
    "v4_fish_bitanh_state_gru2d",
    "v4_fish_postanh_diff_gru2d",
    "v4_fish_postanh_state_gru2d",
    "v4_fish_lif_diff_gru2d",
    "v4_fish_lif_state_gru2d",
)
V4_ALL_12_ARMS: tuple[str, ...] = V4_JELLY_6_ARMS + V4_FISH_6_ARMS
V4_ALL_ARMS: tuple[str, ...] = V4_ALL_12_ARMS
V4_BITANH_ARMS: tuple[str, ...] = tuple(a for a in V4_ALL_12_ARMS if "_bitanh_" in a)
V4_POSTANH_ARMS: tuple[str, ...] = tuple(a for a in V4_ALL_12_ARMS if "_postanh_" in a)
V4_LIF_ARMS: tuple[str, ...] = tuple(a for a in V4_ALL_12_ARMS if "_lif_" in a)
V4_DIFF_ARMS: tuple[str, ...] = tuple(a for a in V4_ALL_12_ARMS if "_diff_" in a)
V4_STATE_ARMS: tuple[str, ...] = tuple(a for a in V4_ALL_12_ARMS if "_state_" in a)

V4_ARM_ALIASES: dict[str, tuple[str, ...]] = {
    "all": V4_ALL_12_ARMS,
    "12": V4_ALL_12_ARMS,
    "gru2d": V4_ALL_12_ARMS,
    "jelly": V4_JELLY_6_ARMS,
    "fish": V4_FISH_6_ARMS,
    "half1": V4_JELLY_6_ARMS,
    "g4_1": V4_JELLY_6_ARMS,
    "half2": V4_FISH_6_ARMS,
    "g4_2": V4_FISH_6_ARMS,
    "bitanh": V4_BITANH_ARMS,
    "postanh": V4_POSTANH_ARMS,
    "lif": V4_LIF_ARMS,
    "diff": V4_DIFF_ARMS,
    "state": V4_STATE_ARMS,
}

# --- V5 (12 arms: 2 bodies x 3 activations x 2 rewire) ---
V5_JELLY_6_ARMS: tuple[str, ...] = (
    "v5_jelly_bitanh_static",
    "v5_jelly_bitanh_rewire",
    "v5_jelly_postanh_static",
    "v5_jelly_postanh_rewire",
    "v5_jelly_lif_static",
    "v5_jelly_lif_rewire",
)
V5_FISH_6_ARMS: tuple[str, ...] = (
    "v5_fish_bitanh_static",
    "v5_fish_bitanh_rewire",
    "v5_fish_postanh_static",
    "v5_fish_postanh_rewire",
    "v5_fish_lif_static",
    "v5_fish_lif_rewire",
)
V5_ALL_12_ARMS: tuple[str, ...] = V5_JELLY_6_ARMS + V5_FISH_6_ARMS
V5_ALL_ARMS: tuple[str, ...] = V5_ALL_12_ARMS
V5_BITANH_ARMS: tuple[str, ...] = tuple(a for a in V5_ALL_12_ARMS if "_bitanh_" in a)
V5_POSTANH_ARMS: tuple[str, ...] = tuple(a for a in V5_ALL_12_ARMS if "_postanh_" in a)
V5_LIF_ARMS: tuple[str, ...] = tuple(a for a in V5_ALL_12_ARMS if "_lif_" in a)
V5_STATIC_ARMS: tuple[str, ...] = tuple(a for a in V5_ALL_12_ARMS if a.endswith("_static"))
V5_REWIRE_ARMS: tuple[str, ...] = tuple(a for a in V5_ALL_12_ARMS if a.endswith("_rewire"))

V5_ARM_ALIASES: dict[str, tuple[str, ...]] = {
    "all": V5_ALL_12_ARMS,
    "12": V5_ALL_12_ARMS,
    "jelly": V5_JELLY_6_ARMS,
    "fish": V5_FISH_6_ARMS,
    "half1": V5_JELLY_6_ARMS,
    "g4_1": V5_JELLY_6_ARMS,
    "half2": V5_FISH_6_ARMS,
    "g4_2": V5_FISH_6_ARMS,
    "bitanh": V5_BITANH_ARMS,
    "postanh": V5_POSTANH_ARMS,
    "lif": V5_LIF_ARMS,
    "static": V5_STATIC_ARMS,
    "rewire": V5_REWIRE_ARMS,
}

V5_ABLATION_KEYS: tuple[str, ...] = (
    "omit_intero",
    "shuf_intero",
    "zero_glob",
    "zero_semi",
    "no_rewire",
    "no_plast",
    "omit_sens",
    "omit_ctx",
    "no_fog",
    "zero_h_fog",
    "freeze_mid_plast",
    "euclid_topo",
    "ablate_inhib",
)

# --- V5.1 (2 arms: fish + rewire x {postanh, lif} on pond_homeostat + ga_natural) ---
V51_ALL_2_ARMS: tuple[str, ...] = (
    "v51_fish_postanh_rewire",
    "v51_fish_lif_rewire",
)
V51_ALL_ARMS: tuple[str, ...] = V51_ALL_2_ARMS

V51_ARM_ALIASES: dict[str, tuple[str, ...]] = {
    "all": V51_ALL_2_ARMS,
    "2": V51_ALL_2_ARMS,
    "both": V51_ALL_2_ARMS,
    "fish": V51_ALL_2_ARMS,
    "postanh": ("v51_fish_postanh_rewire",),
    "lif": ("v51_fish_lif_rewire",),
}

V51_ABLATION_KEYS: tuple[str, ...] = (
    "no_plast",
    "freeze_mid_plast",
    "shuf_intero",
    "omit_intero",
    "omit_ctx",
    "omit_body",
    "zero_glob",
    "zero_semi",
    "no_rewire",
    "ablate_inhib",
    "omit_sens",
    "euclid_topo",
    "zero_h_mid",
)

# --- V6 (1 arm: v6_fish_lif_4reg on pond_v6 + ga_spatial_v6) ---
V6_ALL_ARMS: tuple[str, ...] = ("v6_fish_lif_4reg",)

V6_ARM_ALIASES: dict[str, tuple[str, ...]] = {
    "all": V6_ALL_ARMS,
    "1": V6_ALL_ARMS,
    "fish": V6_ALL_ARMS,
    "lif": V6_ALL_ARMS,
}

V6_ABLATION_KEYS: tuple[str, ...] = (
    "no_plast",
    "freeze_mid_plast",
    "euclid_topo",
    "ablate_inhib",
    "zero_glob",
    "zero_loc",
    "zero_hidden_regions",
    "zero_h_mid",
    "shuf_intero",
    "omit_satiety",
    "omit_shadow",
)

# --- V5.2 (2 arms: fish + rewire x {postanh, lif} on pond_satiety + ga_spatial) ---
V52_ALL_2_ARMS: tuple[str, ...] = (
    "v52_fish_postanh_rewire",
    "v52_fish_lif_rewire",
)
V52_ALL_ARMS: tuple[str, ...] = V52_ALL_2_ARMS

V52_ARM_ALIASES: dict[str, tuple[str, ...]] = {
    "all": V52_ALL_2_ARMS,
    "2": V52_ALL_2_ARMS,
    "both": V52_ALL_2_ARMS,
    "fish": V52_ALL_2_ARMS,
    "postanh": ("v52_fish_postanh_rewire",),
    "lif": ("v52_fish_lif_rewire",),
}

V52_ABLATION_KEYS: tuple[str, ...] = (
    "no_plast",
    "freeze_mid_plast",
    "shuf_intero",
    "omit_intero",
    "omit_satiety",
    "omit_body",
    "zero_glob",
    "zero_semi",
    "no_rewire",
    "ablate_inhib",
    "omit_sens",
    "euclid_topo",
    "zero_h_mid",
)

# --- V6 (1 arm: v6_fish_lif_4reg on pond_v6 + ga_spatial_v6) ---
V6_ALL_ARMS: tuple[str, ...] = ("v6_fish_lif_4reg",)

V6_ARM_ALIASES: dict[str, tuple[str, ...]] = {
    "all": V6_ALL_ARMS,
    "1": V6_ALL_ARMS,
    "fish": V6_ALL_ARMS,
    "lif": V6_ALL_ARMS,
}

V6_ABLATION_KEYS: tuple[str, ...] = (
    "no_plast",
    "freeze_mid_plast",
    "euclid_topo",
    "ablate_inhib",
    "zero_glob",
    "zero_loc",
    "zero_hidden_regions",
    "zero_h_mid",
    "shuf_intero",
    "omit_satiety",
    "omit_shadow",
)

# --- V6.1 (1 arm: v61_fish_lif_4reg on pond_v61 + ga_spatial_v61) ---
V61_ALL_ARMS: tuple[str, ...] = ("v61_fish_lif_4reg",)

V61_ARM_ALIASES: dict[str, tuple[str, ...]] = {
    "all": V61_ALL_ARMS,
    "1": V61_ALL_ARMS,
    "fish": V61_ALL_ARMS,
    "lif": V61_ALL_ARMS,
}

V61_ABLATION_KEYS: tuple[str, ...] = (
    "no_plast",
    "freeze_mid_plast",
    "euclid_topo",
    "ablate_inhib",
    "zero_glob",
    "zero_loc",
    "zero_hidden_regions",
    "zero_h_mid",
    "shuf_intero",
    "omit_satiety",
    "omit_shadow",
)


# ---------------------------------------------------------------------------
# PresetSpec & Registry
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PresetSpec:
    """Declarative specification for one standard Celltype benchmark preset."""

    preset_id: str
    display_name: str
    brain_id: str
    world_id: str
    op_id: str
    arms: tuple[str, ...]
    arm_aliases: Mapping[str, tuple[str, ...]]
    default_arms: tuple[str, ...]
    evo_gens: int
    n_pop: int
    n_dev: int
    n_mid: int
    total_ticks: int
    era_len: int
    milestone_gens: tuple[int, ...]
    eval_milestones: tuple[int, ...]
    top_k_extra: int
    top_k_per_body: int
    summary_filename: str
    summary_schema: str
    pack_tar_name: str
    pack_include_files: tuple[str, ...]
    default_runs_subdir: str
    ablation_keys: tuple[str, ...] = ()
    eval_reps: int = 12
    abl_reps: int = 2
    extra_reps: int = 2
    long_ticks: int = 14400
    scale_mids: tuple[int, ...] = DEFAULT_SCALE_MIDS
    lesion_frac: float = 0.25
    default_seeds: tuple[int, ...] = (0,)
    extra_top_seeds: int = 1
    default_body: str = ""
    default_act_mode: str = ""
    eval_layout: str = "flat"
    description: str = ""

    def list_arms(self) -> list[str]:
        return list(self.arms)


PRESETS_REGISTRY: dict[str, PresetSpec] = {
    "v0": PresetSpec(
        preset_id="v0",
        display_name="V0 (12-Arm Readout + 5-Type Pulse Benchmark)",
        brain_id="celltype_v0",
        world_id="ep3_a4",
        op_id="meta4i_v3",
        arms=V10B_ALL_12_ARMS,
        arm_aliases=V10B_ARM_ALIASES,
        default_arms=V10B_ALL_12_ARMS,
        evo_gens=V0_DEFAULT_EVO_GENS,
        n_pop=192,
        n_dev=4,
        n_mid=768,
        total_ticks=2400,
        era_len=2400,
        milestone_gens=(),
        eval_milestones=(),
        top_k_extra=3,
        top_k_per_body=0,
        summary_filename="celltype_v0_g4_summary.json",
        summary_schema="v10b_g4_summary_v1",
        pack_tar_name="celltype_v0_g4_pack.tar.gz",
        pack_include_files=(
            "experiments/evo/brains/celltype_v0.py",
            "experiments/evo/brains/celltype_v0_kernel.py",
            "experiments/evo/worlds/pulse_worlds.py",
            "experiments/evo/ops/meta4i_v3.py",
        ),
        default_runs_subdir="v0_g4_runs",
        ablation_keys=("omit_sens", "no_plast", "ablate_inhib", "omit_ctx", "freeze_mid_plast"),
        eval_reps=4,
        long_ticks=2400,
        description="12-arm V10B/V0 pulse benchmark comparing E/I vs 5-type cell circuits and readouts.",
    ),
    "v1": PresetSpec(
        preset_id="v1",
        display_name="V1 (10-Arm BiTanh/PosTanh/LIF + Diff Trace Pulse Benchmark)",
        brain_id="celltype_v1",
        world_id="ep3_a4",
        op_id="meta4i_v3",
        arms=V1_ALL_10_ARMS,
        arm_aliases=V1_ARM_ALIASES,
        default_arms=V1_ALL_10_ARMS,
        evo_gens=V1_DEFAULT_EVO_GENS,
        n_pop=192,
        n_dev=4,
        n_mid=768,
        total_ticks=2400,
        era_len=2400,
        milestone_gens=(),
        eval_milestones=(),
        top_k_extra=3,
        top_k_per_body=0,
        summary_filename="celltype_v1_g4_summary.json",
        summary_schema="celltype_v1_g4_summary_v1",
        pack_tar_name="celltype_v1_g4_pack.tar.gz",
        pack_include_files=(
            "experiments/evo/brains/celltype_v1.py",
            "experiments/evo/brains/celltype_v1_kernel.py",
            "experiments/evo/worlds/pulse_worlds.py",
            "experiments/evo/ops/meta4i_v3.py",
        ),
        default_runs_subdir="v1_g4_runs",
        ablation_keys=("omit_sens", "no_plast", "ablate_inhib", "omit_ctx", "freeze_mid_plast"),
        eval_reps=4,
        long_ticks=2400,
        description="10-arm V1 pulse benchmark adding PosTanh/LIF activation regimes and differential eligibility traces.",
    ),
    "v2": PresetSpec(
        preset_id="v2",
        display_name="V2 (12-Arm Hand vs MLP Plasticity Pulse Benchmark)",
        brain_id="celltype_v2",
        world_id="ep3_a4",
        op_id="meta4i_v3",
        arms=V2_ALL_12_ARMS,
        arm_aliases=V2_ARM_ALIASES,
        default_arms=V2_ALL_12_ARMS,
        evo_gens=V2_DEFAULT_EVO_GENS,
        n_pop=192,
        n_dev=4,
        n_mid=768,
        total_ticks=2400,
        era_len=2400,
        milestone_gens=(),
        eval_milestones=(),
        top_k_extra=3,
        top_k_per_body=0,
        summary_filename="celltype_v2_g4_summary.json",
        summary_schema="celltype_v2_g4_summary_v1",
        pack_tar_name="celltype_v2_g4_pack.tar.gz",
        pack_include_files=(
            "experiments/evo/brains/celltype_v2.py",
            "experiments/evo/brains/celltype_v2_kernel.py",
            "experiments/evo/worlds/pulse_worlds.py",
            "experiments/evo/ops/meta4i_v3.py",
        ),
        default_runs_subdir="v2_g4_runs",
        ablation_keys=("omit_sens", "no_plast", "ablate_inhib", "omit_ctx", "freeze_mid_plast"),
        eval_reps=4,
        long_ticks=2400,
        description="12-arm V2 pulse benchmark crossing 3 activations x 2 traces x 2 plasticity laws (hand vs 2D MLP).",
    ),
    "v3": PresetSpec(
        preset_id="v3",
        display_name="V3 (24-Arm Embodiment Pond Benchmark)",
        brain_id="celltype_v3",
        world_id="pond_v3",
        op_id="meta4i_v3",
        arms=V3_ALL_24_ARMS,
        arm_aliases=V3_ARM_ALIASES,
        default_arms=V3_ALL_24_ARMS,
        evo_gens=V3_DEFAULT_EVO_GENS,
        n_pop=192,
        n_dev=4,
        n_mid=768,
        total_ticks=7200,
        era_len=2400,
        milestone_gens=(),
        eval_milestones=(),
        top_k_extra=4,
        top_k_per_body=2,
        summary_filename="celltype_v3_g4_summary.json",
        summary_schema="celltype_v3_g4_summary_v1",
        pack_tar_name="celltype_v3_g4_pack.tar.gz",
        pack_include_files=(
            "experiments/evo/brains/celltype_v3.py",
            "experiments/evo/brains/celltype_v3_kernel.py",
            "experiments/evo/worlds/pond_v3.py",
            "experiments/evo/ops/meta4i_v3.py",
        ),
        default_runs_subdir="v3_g4_runs",
        ablation_keys=("no_plast", "omit_sens", "omit_ctx", "zero_h_fog", "freeze_mid_plast", "ablate_inhib"),
        eval_reps=12,
        long_ticks=14400,
        description="24-arm V3 2D pond benchmark crossing 2 bodies (jelly/fish) x 3 activations x 2 traces x 2 plast.",
    ),
    "v4": PresetSpec(
        preset_id="v4",
        display_name="V4 (12-Arm GRU-2D Synapse Pond Benchmark)",
        brain_id="celltype_v4",
        world_id="pond_v3",
        op_id="meta4i_v3",
        arms=V4_ALL_12_ARMS,
        arm_aliases=V4_ARM_ALIASES,
        default_arms=V4_ALL_12_ARMS,
        evo_gens=V4_DEFAULT_EVO_GENS,
        n_pop=192,
        n_dev=4,
        n_mid=768,
        total_ticks=7200,
        era_len=2400,
        milestone_gens=V4_DEFAULT_MILESTONES,
        eval_milestones=(1280, 2560),
        top_k_extra=4,
        top_k_per_body=2,
        summary_filename="celltype_v4_g4_summary.json",
        summary_schema="celltype_v4_g4_summary_v1",
        pack_tar_name="celltype_v4_g4_pack.tar.gz",
        pack_include_files=(
            "experiments/evo/brains/celltype_v4.py",
            "experiments/evo/brains/celltype_v4_kernel.py",
            "experiments/evo/worlds/pond_v3.py",
            "experiments/evo/ops/meta4i_v3.py",
        ),
        default_runs_subdir="v4_g4_runs",
        ablation_keys=(
            "no_plast",
            "shuf_rew",
            "omit_sens",
            "omit_ctx",
            "zero_h_fog",
            "freeze_mid_plast",
            "ablate_inhib",
            "tax_neg005",
        ),
        eval_reps=12,
        long_ticks=14400,
        description="12-arm V4 pond benchmark with 183D genome and continuous 2D GRU synaptic updates.",
    ),
    "v5": PresetSpec(
        preset_id="v5",
        display_name="V5 (12-Arm 4-GLU Interoceptive Structural Rewiring Pond Benchmark)",
        brain_id="celltype_v5",
        world_id="pond_v5",
        op_id="meta4i_v3",
        arms=V5_ALL_12_ARMS,
        arm_aliases=V5_ARM_ALIASES,
        default_arms=V5_ALL_12_ARMS,
        evo_gens=V5_DEFAULT_EVO_GENS,
        n_pop=192,
        n_dev=4,
        n_mid=768,
        total_ticks=7200,
        era_len=2400,
        milestone_gens=V5_DEFAULT_MILESTONES,
        eval_milestones=(1280, 2560),
        top_k_extra=4,
        top_k_per_body=2,
        summary_filename="celltype_v5_g4_summary.json",
        summary_schema="celltype_v5_g4_summary_v1",
        pack_tar_name="celltype_v5_g4_pack.tar.gz",
        pack_include_files=(
            "experiments/evo/brains/celltype_v5.py",
            "experiments/evo/brains/celltype_v5_kernel.py",
            "experiments/evo/worlds/pond_v5.py",
            "experiments/evo/ops/meta4i_v3.py",
        ),
        default_runs_subdir="v5_g4_runs",
        ablation_keys=V5_ABLATION_KEYS,
        eval_reps=4,
        abl_reps=2,
        extra_reps=2,
        long_ticks=14400,
        description="12-arm V5 pond benchmark with 412D 4-GLU plasticity, interoception, and runtime wiring.",
    ),
    "v51": PresetSpec(
        preset_id="v51",
        display_name="V5.1 (2-Arm Homeostat Pond + Natural GA Benchmark)",
        brain_id="celltype_v5",
        world_id="pond_homeostat",
        op_id="ga_natural",
        arms=V51_ALL_2_ARMS,
        arm_aliases=V51_ARM_ALIASES,
        default_arms=V51_ALL_2_ARMS,
        evo_gens=V51_DEFAULT_EVO_GENS,
        n_pop=192,
        n_dev=4,
        n_mid=768,
        total_ticks=7200,
        era_len=2400,
        milestone_gens=V51_DEFAULT_MILESTONES,
        eval_milestones=(2560, 5120),
        top_k_extra=2,
        top_k_per_body=2,
        summary_filename="v51_summary.json",
        summary_schema="celltype_v51_g4_summary_v1",
        pack_tar_name="celltype_v51_bundle.tar.gz",
        pack_include_files=(
            "experiments/evo/brains/celltype_v5.py",
            "experiments/evo/brains/celltype_v5_kernel.py",
            "experiments/evo/worlds/pond_homeostat.py",
            "experiments/evo/ops/ga_natural.py",
        ),
        default_runs_subdir="v51_g4_runs",
        ablation_keys=V51_ABLATION_KEYS,
        eval_reps=4,
        abl_reps=2,
        extra_reps=2,
        long_ticks=14400,
        eval_layout="subdir",
        description="2-arm V5.1 homeostatic pond (energy/reserve depletion) evolved with spatial torus GA.",
    ),
    "v52": PresetSpec(
        preset_id="v52",
        display_name="V5.2 (2-Arm Satiety Pond + Spatial GA Benchmark)",
        brain_id="celltype_v5",
        world_id="pond_satiety",
        op_id="ga_spatial",
        arms=V52_ALL_2_ARMS,
        arm_aliases=V52_ARM_ALIASES,
        default_arms=V52_ALL_2_ARMS,
        evo_gens=V52_DEFAULT_EVO_GENS,
        n_pop=192,
        n_dev=4,
        n_mid=768,
        total_ticks=7200,
        era_len=1800,
        milestone_gens=V52_DEFAULT_MILESTONES,
        eval_milestones=(2560, 5120),
        top_k_extra=2,
        top_k_per_body=2,
        summary_filename="v52_summary.json",
        summary_schema="celltype_v52_g4_summary_v1",
        pack_tar_name="celltype_v52_bundle.tar.gz",
        pack_include_files=(
            "experiments/evo/brains/celltype_v5.py",
            "experiments/evo/brains/celltype_v5_kernel.py",
            "experiments/evo/worlds/pond_satiety.py",
            "experiments/evo/ops/ga_spatial.py",
        ),
        default_runs_subdir="v52_g4_runs",
        ablation_keys=V52_ABLATION_KEYS,
        eval_reps=4,
        abl_reps=2,
        extra_reps=2,
        long_ticks=14400,
        eval_layout="subdir",
        description="2-arm V5.2 satiety pond (1D signed satiety homeostasis + continuous flip + age-replacement) evolved with spatial GA.",
    ),
    "v6": PresetSpec(
        preset_id="v6",
        display_name="V6 (4-Region Celltype Brain + PondWorld-V6 + Spatial GA V6)",
        brain_id="celltype_v6",
        world_id="pond_v6",
        op_id="ga_spatial_v6",
        arms=V6_ALL_ARMS,
        arm_aliases=V6_ARM_ALIASES,
        default_arms=V6_ALL_ARMS,
        evo_gens=V6_DEFAULT_EVO_GENS,
        n_pop=384,
        n_dev=4,
        n_mid=768,
        total_ticks=3600,
        era_len=3600,
        milestone_gens=V6_DEFAULT_MILESTONES,
        eval_milestones=V6_DEFAULT_MILESTONES,
        top_k_extra=1,
        top_k_per_body=1,
        summary_filename="v6_summary.json",
        summary_schema="celltype_v6_summary_v1",
        pack_tar_name="celltype_v6_bundle.tar.gz",
        pack_include_files=(
            "experiments/evo/brains/celltype_v6.py",
            "experiments/evo/brains/celltype_v6_kernel.py",
            "experiments/evo/worlds/pond_v6.py",
            "experiments/evo/ops/ga_spatial_v6.py",
        ),
        default_runs_subdir="v6_runs",
        ablation_keys=V6_ABLATION_KEYS,
        eval_reps=4,
        abl_reps=2,
        extra_reps=2,
        long_ticks=14400,
        default_body="fish",
        default_act_mode="lif",
        eval_layout="subdir",
        description="V6 4-region celltype graph brain (Exc+Inhib+S1/S2/Mot/Hidden) on PondWorld-V6 with dimensionless spatial GA.",
    ),
    "v61": PresetSpec(
        preset_id="v61",
        display_name="V6.1 (Diamond 4-Region Celltype Brain + PondWorld-V6.1 + Spatial GA V6.1)",
        brain_id="celltype_v61",
        world_id="pond_v61",
        op_id="ga_spatial_v61",
        arms=V61_ALL_ARMS,
        arm_aliases=V61_ARM_ALIASES,
        default_arms=V61_ALL_ARMS,
        evo_gens=V61_DEFAULT_EVO_GENS,
        n_pop=512,
        n_dev=4,
        n_mid=768,
        total_ticks=3600,
        era_len=3600,
        milestone_gens=V61_DEFAULT_MILESTONES,
        eval_milestones=V61_DEFAULT_MILESTONES,
        top_k_extra=1,
        top_k_per_body=1,
        summary_filename="v61_summary.json",
        summary_schema="celltype_v61_summary_v1",
        pack_tar_name="celltype_v61_bundle.tar.gz",
        pack_include_files=(
            "experiments/evo/brains/celltype_v61.py",
            "experiments/evo/brains/celltype_v61_kernel.py",
            "experiments/evo/worlds/pond_v61.py",
            "experiments/evo/ops/ga_spatial_v61.py",
        ),
        default_runs_subdir="v61_runs",
        ablation_keys=V61_ABLATION_KEYS,
        eval_reps=4,
        abl_reps=2,
        extra_reps=2,
        long_ticks=14400,
        default_body="fish",
        default_act_mode="lif",
        eval_layout="subdir",
        description=(
            "V6.1 diamond 4-region pure LIF + zeroable 1-Gate GRU brain (g_theta=-0.7, K_cand=64) "
            "on PondWorld-V6.1 with CRN majority spatial GA."
        ),
    ),
}

_PRESET_ALIASES: dict[str, str] = {
    "v10b": "v0",
    "v5.1": "v51",
    "v5_1": "v51",
    "v5.2": "v52",
    "v5_2": "v52",
    "v6.0": "v6",
    "v6_0": "v6",
    "v6.1": "v61",
    "v6_1": "v61",
}


def normalize_preset_id(preset_id: str) -> str:
    """Resolve user-provided preset alias (e.g. ``v10b``, ``v5.1``) to canonical key."""
    key = str(preset_id).strip().lower()
    return _PRESET_ALIASES.get(key, key)


def get_preset(preset_id: str) -> PresetSpec:
    """Return registered ``PresetSpec`` for ``preset_id``."""
    key = normalize_preset_id(preset_id)
    if key not in PRESETS_REGISTRY:
        raise KeyError(f"Unknown preset_id={preset_id!r}; expected one of {sorted(PRESETS_REGISTRY)}")
    return PRESETS_REGISTRY[key]


def list_presets() -> list[PresetSpec]:
    """Return all registered ``PresetSpec`` entries in canonical version order."""
    return list(PRESETS_REGISTRY.values())


# ---------------------------------------------------------------------------
# Arm, Body, Integer List & Milestone Parsers
# ---------------------------------------------------------------------------

def parse_arms_spec(preset_id: str, arms_arg: str) -> list[str]:
    """Parse an arm group alias or comma-separated arm list for ``preset_id``.

    Preserves input order while deduplicating repeated entries, and raises
    ``ValueError`` if any token is empty or unknown for the preset.
    """
    preset = get_preset(preset_id)
    raw = str(arms_arg).strip()
    if not raw:
        raise ValueError(f"Empty arms spec for preset {preset.preset_id!r}")

    key = raw.lower()
    if key in preset.arm_aliases:
        return list(preset.arm_aliases[key])

    valid = set(preset.arms)
    selected: list[str] = []
    seen: set[str] = set()
    for tok in (t.strip() for t in raw.split(",")):
        if not tok:
            continue
        t_low = tok.lower()
        if t_low in preset.arm_aliases:
            for item in preset.arm_aliases[t_low]:
                if item not in seen:
                    selected.append(item)
                    seen.add(item)
        elif tok in valid:
            if tok not in seen:
                selected.append(tok)
                seen.add(tok)
        else:
            raise ValueError(
                f"Unknown arm/alias {tok!r} for preset {preset.preset_id!r}; "
                f"valid aliases={sorted(preset.arm_aliases)}, arms={list(preset.arms)}"
            )
    if not selected:
        raise ValueError(f"Empty arms resolved from {arms_arg!r} for preset {preset.preset_id!r}")
    return selected


def parse_arm_body(preset_id: str, arm_name: str) -> str:
    """Infer embodied body type (``'discrete'``, ``'jelly'``, or ``'fish'``) for an arm."""
    preset = get_preset(preset_id)
    arm = str(arm_name).strip()
    if not arm:
        raise ValueError("Empty arm name")
    if preset.preset_id in ("v0", "v1", "v2"):
        if arm not in preset.arms and not (arm.startswith("v0_") or arm.startswith("v1_") or arm.startswith("v2_")):
            raise ValueError(f"Unknown pulse arm {arm_name!r} for preset {preset.preset_id!r}")
        return "discrete"
    if preset.preset_id == "v51":
        if arm == "v51_fish_postanh_rewire" or arm == "v51_fish_lif_rewire" or "_fish_" in arm or arm.startswith("v51_fish_"):
            return "fish"
        raise ValueError(f"Cannot parse body for V5.1 arm {arm_name!r} (only 'fish' supported on pond_homeostat)")
    if preset.preset_id == "v52":
        if arm == "v52_fish_postanh_rewire" or arm == "v52_fish_lif_rewire" or "_fish_" in arm or arm.startswith("v52_fish_"):
            return "fish"
        raise ValueError(f"Cannot parse body for V5.2 arm {arm_name!r} (only 'fish' supported on pond_satiety)")
    if preset.preset_id == "v6":
        if "_jelly_" in arm or arm.startswith("v6_jelly_") or "_discrete_" in arm:
            raise ValueError(f"Cannot parse body for V6 arm {arm_name!r} (only 'fish' supported on pond_v6)")
        return "fish"
    if preset.preset_id == "v61":
        if "_jelly_" in arm or arm.startswith("v61_jelly_") or "_discrete_" in arm:
            raise ValueError(f"Cannot parse body for V6.1 arm {arm_name!r} (only 'fish' supported on pond_v61)")
        return "fish"
    if "_jelly_" in arm or arm.startswith(f"{preset.preset_id}_jelly_"):
        return "jelly"
    if "_fish_" in arm or arm.startswith(f"{preset.preset_id}_fish_"):
        return "fish"
    raise ValueError(f"Cannot parse body ('jelly'/'fish') from arm {arm_name!r} in preset {preset.preset_id!r}")


def parse_int_csv(raw: str) -> list[int]:
    """Parse a comma-separated list of integers into ``list[int]``."""
    out: list[int] = []
    for tok in str(raw).split(","):
        s = tok.strip()
        if s:
            out.append(int(s))
    if not out:
        raise ValueError(f"Expected non-empty comma-separated integers, got {raw!r}")
    return out


def parse_eval_milestones_spec(
    spec: str,
    evo_gens: int,
    default_milestones: Sequence[int] = (1280, 2560),
) -> list[int]:
    """Parse milestone generation spec (``'auto'``, ``'none'``, or CSV) bounded by ``evo_gens``."""
    raw = str(spec).strip().lower()
    if raw in ("none", "final", "off", "0"):
        return [int(evo_gens)] if int(evo_gens) > 0 else []
    if raw in ("", "auto", "default"):
        ms = [int(g) for g in default_milestones if 0 < int(g) <= int(evo_gens)]
        if int(evo_gens) > 0 and int(evo_gens) not in ms:
            ms.append(int(evo_gens))
        return sorted(set(ms))
    ms = [int(x) for x in parse_int_csv(raw) if 0 < int(x) <= int(evo_gens)]
    if int(evo_gens) > 0 and int(evo_gens) not in ms:
        ms.append(int(evo_gens))
    if not ms:
        raise ValueError(f"No valid milestones <= evo_gens={evo_gens} parsed from {spec!r}")
    return sorted(set(ms))


# Legacy per-version wrappers for clean migration from celltype_v*_g4
def parse_v10b_arms_spec(arms_arg: str) -> list[str]:
    return parse_arms_spec("v0", arms_arg)


def parse_v1_arms_spec(arms_arg: str) -> list[str]:
    return parse_arms_spec("v1", arms_arg)


def parse_v2_arms_spec(arms_arg: str) -> list[str]:
    return parse_arms_spec("v2", arms_arg)


def parse_v3_arms_spec(arms_arg: str) -> list[str]:
    return parse_arms_spec("v3", arms_arg)


def parse_v4_arms_spec(arms_arg: str) -> list[str]:
    return parse_arms_spec("v4", arms_arg)


def parse_v5_arms_spec(arms_arg: str) -> list[str]:
    return parse_arms_spec("v5", arms_arg)


def parse_v51_arms_spec(arms_arg: str) -> list[str]:
    return parse_arms_spec("v51", arms_arg)


def parse_v52_arms_spec(arms_arg: str) -> list[str]:
    return parse_arms_spec("v52", arms_arg)


def parse_v6_arms_spec(arms_arg: str) -> list[str]:
    return parse_arms_spec("v6", arms_arg)


def parse_v61_arms_spec(arms_arg: str) -> list[str]:
    return parse_arms_spec("v61", arms_arg)


def parse_v3_arm_body(arm: str) -> str:
    return parse_arm_body("v3", arm)


def parse_v4_arm_body(arm: str) -> str:
    return parse_arm_body("v4", arm)


def parse_v5_arm_body(arm: str) -> str:
    return parse_arm_body("v5", arm)


def parse_v51_arm_body(arm: str) -> str:
    return parse_arm_body("v51", arm)


def parse_v52_arm_body(arm: str) -> str:
    return parse_arm_body("v52", arm)


def parse_v6_arm_body(arm: str) -> str:
    return parse_arm_body("v6", arm)


def parse_v61_arm_body(arm: str) -> str:
    return parse_arm_body("v61", arm)


def _unpack_v1_arm(v1_mod: Any, arm: str) -> dict[str, Any]:
    """Normalize ``celltype_v1.parse_v1_arm(arm)`` or ``V1_ARM_SPECS[arm]`` into a canonical dict."""
    raw: Any = None
    if hasattr(v1_mod, "parse_v1_arm"):
        raw = v1_mod.parse_v1_arm(arm)
    elif hasattr(v1_mod, "V1_ARM_SPECS") and arm in v1_mod.V1_ARM_SPECS:
        raw = v1_mod.V1_ARM_SPECS[arm]
    elif hasattr(v1_mod, "arm_specs") and arm in v1_mod.arm_specs:
        raw = v1_mod.arm_specs[arm]
    if isinstance(raw, dict):
        return {
            "act_mode": str(raw["act_mode"]),
            "trace_mode": str(raw.get("trace_mode", "state")),
            "port_mode": str(raw.get("port_mode", "typed")),
            "allowed_types": tuple(int(t) for t in raw["allowed_types"]),
        }
    if isinstance(raw, tuple) and len(raw) == 4:
        return {
            "act_mode": str(raw[0]),
            "trace_mode": str(raw[1]),
            "port_mode": str(raw[2]),
            "allowed_types": tuple(int(t) for t in raw[3]),
        }
    raise ValueError(f"Unable to unpack V1 arm {arm!r} from {raw!r}")


def _unpack_v2_arm(v2_mod: Any, arm: str) -> dict[str, Any]:
    """Normalize ``celltype_v2.parse_v2_arm(arm)`` or ``V2_ARM_SPECS[arm]`` into a canonical dict."""
    raw: Any = None
    if hasattr(v2_mod, "parse_v2_arm"):
        raw = v2_mod.parse_v2_arm(arm)
    elif hasattr(v2_mod, "V2_ARM_SPECS") and arm in v2_mod.V2_ARM_SPECS:
        raw = v2_mod.V2_ARM_SPECS[arm]
    if isinstance(raw, dict):
        return {
            "act_mode": str(raw["act_mode"]),
            "trace_mode": str(raw["trace_mode"]),
            "plast_mode": str(raw["plast_mode"]),
            "port_mode": str(raw.get("port_mode", "typed")),
            "allowed_types": tuple(int(t) for t in raw["allowed_types"]),
        }
    if isinstance(raw, tuple) and len(raw) == 5:
        return {
            "act_mode": str(raw[0]),
            "trace_mode": str(raw[1]),
            "plast_mode": str(raw[2]),
            "port_mode": str(raw[3]),
            "allowed_types": tuple(int(t) for t in raw[4]),
        }
    raise ValueError(f"Unable to unpack V2 arm {arm!r} from {raw!r}")


def unpack_preset_arm(preset_id: str, arm: str, brain_mod: Any | None = None) -> dict[str, Any]:
    """Resolve arm parameters via ``BRAIN_REGISTRY`` (or an explicit module)."""
    preset = get_preset(preset_id)
    if brain_mod is not None:
        if preset.preset_id == "v1":
            return _unpack_v1_arm(brain_mod, arm)
        if preset.preset_id == "v2":
            return _unpack_v2_arm(brain_mod, arm)
    from experiments.evo.brains import get_brain

    brain = get_brain(preset.brain_id)
    if arm in brain.arm_specs:
        return dict(brain.arm_specs[arm])
    return dict(brain.resolve_arm(arm))


__all__ = [
    "DEFAULT_SCALE_MIDS",
    "PRESETS_REGISTRY",
    "PresetSpec",
    "V0_ALL_12_ARMS",
    "V0_DEFAULT_EVO_GENS",
    "V0_GROUP_A_ARMS",
    "V0_GROUP_B_ARMS",
    "V0_GROUP_C_ARMS",
    "V10B_ALL_12_ARMS",
    "V10B_ARM_ALIASES",
    "V10B_GROUP_A_ARMS",
    "V10B_GROUP_B_ARMS",
    "V10B_GROUP_C_ARMS",
    "V1_ALL_10_ARMS",
    "V1_ARM_ALIASES",
    "V1_DEFAULT_EVO_GENS",
    "V1_GROUP_G1_ARMS",
    "V1_GROUP_G2_ARMS",
    "V1_GROUP_G3_ARMS",
    "V1_HALF1_ARMS",
    "V1_HALF2_ARMS",
    "V2_ALL_12_ARMS",
    "V2_ALL_ARMS",
    "V2_ARM_ALIASES",
    "V2_BITANH_ARMS",
    "V2_DEFAULT_EVO_GENS",
    "V2_DIFF_ARMS",
    "V2_HALF1_ARMS",
    "V2_HALF2_ARMS",
    "V2_HAND_6_ARMS",
    "V2_LIF_ARMS",
    "V2_MLP_6_ARMS",
    "V2_POSTANH_ARMS",
    "V2_STATE_ARMS",
    "V3_ALL_24_ARMS",
    "V3_ALL_ARMS",
    "V3_ARM_ALIASES",
    "V3_BITANH_ARMS",
    "V3_DEFAULT_EVO_GENS",
    "V3_DIFF_ARMS",
    "V3_FISH_12_ARMS",
    "V3_FISH_HAND_6_ARMS",
    "V3_FISH_MLP_6_ARMS",
    "V3_HAND_12_ARMS",
    "V3_JELLY_12_ARMS",
    "V3_JELLY_HAND_6_ARMS",
    "V3_JELLY_MLP_6_ARMS",
    "V3_LIF_ARMS",
    "V3_MLP_12_ARMS",
    "V3_POSTANH_ARMS",
    "V3_STATE_ARMS",
    "V4_ALL_12_ARMS",
    "V4_ALL_ARMS",
    "V4_ARM_ALIASES",
    "V4_BITANH_ARMS",
    "V4_DEFAULT_EVO_GENS",
    "V4_DEFAULT_MILESTONES",
    "V4_DIFF_ARMS",
    "V4_FISH_6_ARMS",
    "V4_JELLY_6_ARMS",
    "V4_LIF_ARMS",
    "V4_POSTANH_ARMS",
    "V4_STATE_ARMS",
    "V51_ABLATION_KEYS",
    "V51_ALL_2_ARMS",
    "V51_ALL_ARMS",
    "V51_ARM_ALIASES",
    "V51_DEFAULT_EVO_GENS",
    "V51_DEFAULT_MILESTONES",
    "V52_ABLATION_KEYS",
    "V52_ALL_2_ARMS",
    "V52_ALL_ARMS",
    "V52_ARM_ALIASES",
    "V52_DEFAULT_EVO_GENS",
    "V52_DEFAULT_MILESTONES",
    "V5_ABLATION_KEYS",
    "V5_ALL_12_ARMS",
    "V5_ALL_ARMS",
    "V5_ARM_ALIASES",
    "V5_BITANH_ARMS",
    "V5_DEFAULT_EVO_GENS",
    "V5_DEFAULT_MILESTONES",
    "V5_FISH_6_ARMS",
    "V5_JELLY_6_ARMS",
    "V5_LIF_ARMS",
    "V5_POSTANH_ARMS",
    "V5_REWIRE_ARMS",
    "V5_STATIC_ARMS",
    "V6_ABLATION_KEYS",
    "V6_ALL_ARMS",
    "V6_ARM_ALIASES",
    "V6_DEFAULT_EVO_GENS",
    "V6_DEFAULT_MILESTONES",
    "V61_ABLATION_KEYS",
    "V61_ALL_ARMS",
    "V61_ARM_ALIASES",
    "V61_DEFAULT_EVO_GENS",
    "V61_DEFAULT_MILESTONES",
    "_resolve_repo_root",
    "_unpack_v1_arm",
    "_unpack_v2_arm",
    "get_preset",
    "list_presets",
    "normalize_preset_id",
    "parse_arm_body",
    "parse_arms_spec",
    "parse_eval_milestones_spec",
    "parse_int_csv",
    "parse_v10b_arms_spec",
    "parse_v1_arms_spec",
    "parse_v2_arms_spec",
    "parse_v3_arm_body",
    "parse_v3_arms_spec",
    "parse_v4_arm_body",
    "parse_v4_arms_spec",
    "parse_v51_arm_body",
    "parse_v51_arms_spec",
    "parse_v52_arm_body",
    "parse_v52_arms_spec",
    "parse_v5_arm_body",
    "parse_v5_arms_spec",
    "parse_v6_arm_body",
    "parse_v6_arms_spec",
    "parse_v61_arm_body",
    "parse_v61_arms_spec",
    "unpack_preset_arm",
]
