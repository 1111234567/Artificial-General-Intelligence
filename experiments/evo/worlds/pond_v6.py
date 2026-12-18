"""PondWorld-V6-Clean (`pond_v6`): Pure-FP32 2-Fin Dual-Nutrient Predator-Shadow Pond & Zero-Spill CUDA Snippet.

Implements the locked `V6-Clean` specification (`docs/experiments/06-celltype-graph/celltype-graph-v6.md`):
- `T = 3,600` ticks, `6` blobs (`0..1 = A`, `2..3 = B`, `4..5 = R` rotten mix), `2` symmetric discrete fins `[m_L, m_R] in {0, 1}^2`
- Single-layer soft wall (`w_margin = 0.85, k_wall = 0.25`) + `[-1.0, 1.0]` position clamp (no hard-bounce velocity reflection)
- Deterministic 6-sector inversion-symmetric initialization (`r in [0.62, 0.75], alpha_jitter = 0.10`) with deterministic
  up-to-16-attempt resampling on the same `rng` stream guaranteeing `min_dist(good 0..3, rot 4..5) >= 2 * R_eat (0.56)`
  (`0.0%` initial overlap for all seeds, `0` resamples on `EVAL 5201..5220`, `DEV 1001..1004`, and `VAL_DEV 10000..10019`)
- Instant full-health (`E = 1.0`) SplitMix32 16-candidate respawn with `safe_rot_fallback` lexicographic tie-breaking
- Smooth unimodal dual-nutrient satiety (`s_init = 0.35, S_OPT = 0.55, f_sat = 1 - 10*(s_raw - 0.55)^2`), static balanced polarity
- Independent SplitMix32 predator shadow stream (`p_warn = 1/140, n_warn = 8, p_end = 1/20, C_pred = 2.5`)
- `17` raw non-negative sensory ports (zero `tanh`, zero scaling, zero engine pre-subtraction)
- Orthogonal `V6_ABL_*` ablation bitmasks, deterministic `shuf_intero` temporal permutation helpers,
  `9` reference controllers + `verify_v6_pond_baselines()`, and NVRTC `--fmad=false` zero-spill CUDA world snippet.
"""

from __future__ import annotations

from collections.abc import Mapping
import copy
from dataclasses import dataclass, fields
import math
import random
from typing import Any, Callable, Sequence

import torch

from experiments.evo.spec import WorldSpec
from experiments.evo.worlds import pond_base as pb
from experiments.evo.worlds.base import WorldEntry

# ---------------------------------------------------------------------------
# Reused Pure-FP32 / SplitMix32 Helpers from pond_base
# ---------------------------------------------------------------------------

_F32_STRUCT = pb._F32_STRUCT
_PI_F32: float = pb._PI_F32
_TWO_PI_F32: float = pb._TWO_PI_F32
_SPLITMIX_INV_2P24: float = pb._SPLITMIX_INV_2P24

_f32 = pb._f32
_u32_to_i32 = pb._u32_to_i32
_validate_bijection = pb._validate_bijection
balanced_polarities = pb.balanced_polarities
splitmix32_hash_u32 = pb.splitmix32_hash_u32
splitmix32_step_u32 = pb.splitmix32_step_u32
splitmix32_step_batch_u32 = pb.splitmix32_step_batch_u32

# ---------------------------------------------------------------------------
# Locked PondWorld-V6-Clean Constants
# ---------------------------------------------------------------------------

V6_WORLD_ID: str = "pond_v6"
V6_BODY_FISH: int = pb.POND_BODY_FISH
V6_BODY_NAMES: tuple[str, ...] = ("fish",)
V6_BODY_MAP: dict[str, int] = {"fish": V6_BODY_FISH}

V6_ACT_LIF: int = pb.POND_ACT_LIF
V6_ACTUATORS: tuple[str, ...] = ("lif",)
V6_ACT_MAP: dict[str, int] = {"lif": V6_ACT_LIF}

V6_P_SENS: int = 17
V6_A_PORTS: int = 2
V6_N_BLOBS: int = 6  # 0..1 = A, 2..3 = B, 4..5 = R
V6_T_TOTAL: int = 3600
V6_ZERO_H_PERIOD: int = 600

# Rigid body & single-layer soft wall
V6_R_HEAD: float = 0.15
V6_R_EAT: float = 0.28
V6_R_EAT_SQ_F32: float = _f32(V6_R_EAT * V6_R_EAT)
V6_KAPPA_EAT: float = 0.030
V6_E_MIN: float = 0.15
V6_SIGMA_ODOR: float = 0.30
V6_TWO_SIGMA_ODOR_SQ_F32: float = _f32(2.0 * V6_SIGMA_ODOR * V6_SIGMA_ODOR)

V6_F_MAX: float = 0.0080
V6_TAU_MAX: float = 0.055
V6_GAMMA_PAR: float = 0.12
V6_GAMMA_PERP: float = 0.48
V6_GAMMA_OM: float = 0.25
V6_WALL_MARGIN: float = 0.85
V6_K_WALL: float = 0.25

_ONE_MINUS_GAMMA_PAR_F32: float = _f32(1.0 - V6_GAMMA_PAR)
_ONE_MINUS_GAMMA_PERP_F32: float = _f32(1.0 - V6_GAMMA_PERP)
_ONE_MINUS_GAMMA_OM_F32: float = _f32(1.0 - V6_GAMMA_OM)
_HALF_F_MAX_F32: float = _f32(0.5 * V6_F_MAX)

# Blob spawn & respawn geometry
V6_INIT_R_MIN: float = 0.62
V6_INIT_R_MAX: float = 0.75
V6_INIT_ALPHA_JITTER: float = 0.10
V6_INIT_MAX_RESAMPLE: int = 16
V6_SAFE_ROT_DIST: float = 2.0 * V6_R_EAT  # 0.56
V6_SAFE_ROT_DIST_F32: float = _f32(2.0 * V6_R_EAT)
V6_SAFE_ROT_DIST_SQ_F32: float = _f32(V6_SAFE_ROT_DIST_F32 * V6_SAFE_ROT_DIST_F32)

V6_BLOB_BOUND: float = 0.74
V6_RESPAWN_CANDS: int = 16
V6_RESPAWN_BODY_DIST: float = 0.75
V6_RESPAWN_BLOB_DIST: float = 0.65

# Dual-nutrient unimodal satiety & predator shadow
V6_S_INIT: float = 0.35
V6_S_OPT: float = 0.55
V6_K_SAT: float = 10.0
V6_DELTA_BMR: float = 0.0014
V6_C_EFF_SAT: float = 0.00045
V6_ALPHA_EAT: float = 0.032
V6_C_ROT: float = 4.0
V6_C_PRED: float = 2.5
V6_BAND_LO: float = V6_S_OPT - math.sqrt(0.1)  # ~0.233772
V6_BAND_HI: float = V6_S_OPT + math.sqrt(0.1)  # ~0.866228
_BAND_LO_F32: float = _f32(V6_BAND_LO)
_BAND_HI_F32: float = _f32(V6_BAND_HI)

V6_SH_P_WARN: float = 1.0 / 140.0
V6_SH_N_WARN: int = 8
V6_SH_P_END: float = 1.0 / 20.0
_SH_P_WARN_F32: float = _f32(V6_SH_P_WARN)
_SH_P_END_F32: float = _f32(V6_SH_P_END)

# Seed suites
EVAL_WORLD_SEEDS: tuple[int, ...] = tuple(range(5201, 5221))
DEV_WORLD_SEEDS: tuple[int, ...] = tuple(range(1001, 1005))
VAL_DEV_SEEDS: tuple[int, ...] = tuple(range(10000, 10020))
V6_EVAL_WORLD_SEEDS: tuple[int, ...] = EVAL_WORLD_SEEDS
V6_DEV_WORLD_SEEDS: tuple[int, ...] = DEV_WORLD_SEEDS
V6_VAL_DEV_SEEDS: tuple[int, ...] = VAL_DEV_SEEDS

V6_PORT_NAMES: tuple[str, ...] = (
    "O_A_fwd",
    "O_A_left",
    "O_A_right",
    "O_B_fwd",
    "O_B_left",
    "O_B_right",
    "s1",
    "s2",
    "g1_prev",
    "g2_prev",
    "u_rot_prev",
    "bite_prev",
    "shadow",
    "F_wall_fwd+",
    "F_wall_back+",
    "F_wall_left+",
    "F_wall_right+",
)

V6_CONTROLLERS: tuple[str, ...] = (
    "still",
    "blind_rand",
    "chase_any",
    "chase_good_nostop",
    "oracle_cap85",
    "oracle_fixed_pol",
    "chase_dual_ign_rot_veto",
    "chase_dual_avoid_rot_noveto",
    "oracle_full",
)

# Accumulators & physiological state layout in `g_pond_acc [B, 24]`
V6_ACCUM_KEYS: tuple[str, ...] = (
    "r_sum",
    "in_band1_cnt",
    "in_band2_cnt",
    "u_rot_sum",
    "bite_sum",
    "p_pred_sum",
    "resp_cnt",
    "good_rot_overlap_ticks",
    "good_rot_overlap_respawns",
    "bloat_eat_events",
    "bloat_honest_events",
    "max_abs_p",
    "g1_sum",
    "g2_sum",
    "eff_sum",
    "shadow_ticks",
    "strike_ticks",
    "wall_cnt",
)

V6_CUDA_ACC_KEYS: tuple[str, ...] = V6_ACCUM_KEYS + (
    "s1",
    "s2",
    "last_u1",
    "last_u2",
    "last_urot",
    "last_bite",
)

V6_CUDA_ACC_DEFAULTS: dict[str, float] = {
    "s1": V6_S_INIT,
    "s2": V6_S_INIT,
}

# Orthogonal runtime ablation bitmasks (11 core ablations + Stage 0 bus gate)
V6_ABL_NO_PLAST: int = 1 << 0
V6_ABL_FREEZE_MID: int = 1 << 1
V6_ABL_FREEZE_MID_PLAST: int = V6_ABL_FREEZE_MID
V6_ABL_OMIT_SENS: int = 1 << 2
V6_ABL_OMIT_SATIETY: int = 1 << 3
V6_ABL_ZERO_H_MID: int = 1 << 4
V6_ABL_INHIB: int = 1 << 5
V6_ABL_SHUF_INTERO: int = 1 << 6
V6_ABL_ZERO_GLOB: int = 1 << 7
V6_ABL_ZERO_LOC: int = 1 << 8
V6_ABL_ZERO_HIDDEN: int = 1 << 9
V6_ABL_ZERO_HIDDEN_REGIONS: int = V6_ABL_ZERO_HIDDEN
V6_ABL_OMIT_SHADOW: int = 1 << 10
V6_ABL_ZERO_INTER_BUS: int = 1 << 11

V6_ABLATE_FLAGS: dict[str, int] = {
    "no_plast": V6_ABL_NO_PLAST,
    "freeze_mid_plast": V6_ABL_FREEZE_MID_PLAST,
    "freeze_mid": V6_ABL_FREEZE_MID,
    "omit_sens": V6_ABL_OMIT_SENS,
    "omit_satiety": V6_ABL_OMIT_SATIETY,
    "zero_h_mid": V6_ABL_ZERO_H_MID,
    "ablate_inhib": V6_ABL_INHIB,
    "shuf_intero": V6_ABL_SHUF_INTERO,
    "zero_glob": V6_ABL_ZERO_GLOB,
    "zero_loc": V6_ABL_ZERO_LOC,
    "zero_hidden_regions": V6_ABL_ZERO_HIDDEN_REGIONS,
    "zero_hidden": V6_ABL_ZERO_HIDDEN,
    "omit_shadow": V6_ABL_OMIT_SHADOW,
    "zero_inter_bus": V6_ABL_ZERO_INTER_BUS,
}

V6_CONST_TENSOR_NAMES: tuple[str, ...] = (
    "s0_val",
    "world_seed",
    "shadow_seed",
    "inv_mot_perm",
    "sens_perm",
)

V6_STATE_SPEC: dict[str, Any] = {
    "endianness": "little",
    "memory_order": "C",
    "const_tensors": {
        "s0_val": {
            "dtype": "float32",
            "shape": ("B_pond",),
            "itemsize": 4,
            "endianness": "little",
        },
        "world_seed": {
            "dtype": "int32",
            "shape": ("B_pond",),
            "itemsize": 4,
            "endianness": "little",
            "bit_interpretation": "uint32",
        },
        "shadow_seed": {
            "dtype": "int32",
            "shape": ("B_pond",),
            "itemsize": 4,
            "endianness": "little",
            "bit_interpretation": "uint32",
        },
        "inv_mot_perm": {
            "dtype": "int32",
            "shape": ("B_pond", V6_A_PORTS),
            "itemsize": 4,
            "endianness": "little",
        },
        "sens_perm": {
            "dtype": "int32",
            "shape": ("B_pond", V6_P_SENS),
            "itemsize": 4,
            "endianness": "little",
        },
    },
    "state_tensors": {
        "pond_pose": {
            "dtype": "float32",
            "shape": ("B", 6),
            "itemsize": 4,
            "bytes_per_env": 24,
            "endianness": "little",
            "fields": ("x", "y", "vx", "vy", "th", "om"),
            "defaults": (0.0, 0.0, 0.0, 0.0, "init_theta", 0.0),
        },
        "pond_blobs": {
            "dtype": "float32",
            "shape": ("B", 18),
            "itemsize": 4,
            "bytes_per_env": 72,
            "endianness": "little",
            "fields": (
                "cx0", "cx1", "cx2", "cx3", "cx4", "cx5",
                "cy0", "cy1", "cy2", "cy3", "cy4", "cy5",
                "E0", "E1", "E2", "E3", "E4", "E5",
            ),
            "defaults": ("init_cx", "init_cy", "init_E"),
        },
        "pond_i32": {
            "dtype": "int32",
            "shape": ("B", 4),
            "itemsize": 4,
            "bytes_per_env": 16,
            "endianness": "little",
            "fields": ("rng_cnt", "shadow_rng_cnt", "shadow", "shadow_tau"),
            "bit_interpretation": ("uint32", "uint32", "int32", "int32"),
            "defaults": (0, 0, 0, 0),
        },
        "pond_acc": {
            "dtype": "float32",
            "shape": ("B", len(V6_CUDA_ACC_KEYS)),
            "itemsize": 4,
            "bytes_per_env": 4 * len(V6_CUDA_ACC_KEYS),
            "endianness": "little",
            "fields": V6_CUDA_ACC_KEYS,
            "defaults": dict(V6_CUDA_ACC_DEFAULTS),
        },
    },
    "pose_dim": 6,
    "blobs_dim": 18,
    "i32_dim": 4,
    "world_acc_dim": len(V6_CUDA_ACC_KEYS),
    "traj_pack_dim": 30,
    "p_sens": V6_P_SENS,
    "a_ports": V6_A_PORTS,
    "n_blobs": V6_N_BLOBS,
    "intero_dim": 4,
    "intero_ports": (8, 9, 10, 11),
    "intero_fields": ("g1_prev", "g2_prev", "u_rot_prev", "bite_prev"),
    "traj_fields": (
        "x", "y", "th",
        "cx0", "cx1", "cx2", "cx3", "cx4", "cx5",
        "cy0", "cy1", "cy2", "cy3", "cy4", "cy5",
        "E0", "E1", "E2", "E3", "E4", "E5",
        "shadow", "shadow_tau",
        "m_L", "m_R",
        "dH", "s1", "s2", "u_rot", "bite",
    ),
}


def normalize_body_mode(body_mode: int | str = V6_BODY_FISH) -> tuple[str, int]:
    """Validate and normalize V6 body mode (`1`, `'1'`, or `'fish'`)."""
    if isinstance(body_mode, int) and not isinstance(body_mode, bool):
        if body_mode != V6_BODY_FISH:
            raise ValueError(f"PondWorld-V6-Clean is fish-only (body_mode={V6_BODY_FISH}), got {body_mode}")
        return "fish", V6_BODY_FISH
    key = str(body_mode).strip().lower()
    if key in ("fish", "1"):
        return "fish", V6_BODY_FISH
    raise ValueError(f"PondWorld-V6-Clean is fish-only ('fish' / 1), got {body_mode!r}")


def normalize_act_mode(act_mode: int | str = V6_ACT_LIF) -> tuple[str, int]:
    """Validate and normalize V6 actuator mode (`2`, `'2'`, or `'lif'`)."""
    if isinstance(act_mode, int) and not isinstance(act_mode, bool):
        if act_mode != V6_ACT_LIF:
            raise ValueError(f"PondWorld-V6-Clean is LIF-only (act_mode={V6_ACT_LIF}), got {act_mode}")
        return "lif", V6_ACT_LIF
    key = str(act_mode).strip().lower()
    if key in ("lif", "2"):
        return "lif", V6_ACT_LIF
    raise ValueError(f"PondWorld-V6-Clean is LIF-only ('lif' / 2), got {act_mode!r}")


def f_sat_v6(s_raw: float | torch.Tensor) -> float | torch.Tensor:
    """Smooth unimodal dual-nutrient health formula `1.0 - 10.0 * (s_raw - 0.55)^2`."""
    if isinstance(s_raw, torch.Tensor):
        diff = s_raw - V6_S_OPT
        return 1.0 - V6_K_SAT * (diff * diff)
    diff_f = float(s_raw) - V6_S_OPT
    return 1.0 - V6_K_SAT * (diff_f * diff_f)


# ---------------------------------------------------------------------------
# PondV6CleanBatch Dataclass & Deterministic Batch Builders / Transforms
# ---------------------------------------------------------------------------

@dataclass
class PondV6CleanBatch:
    """Contiguous GPU/CPU batch descriptor for `B` independent `PondWorldV6Clean` instances."""

    total_ticks: int
    init_cx: torch.Tensor
    init_cy: torch.Tensor
    init_E: torch.Tensor
    init_theta: torch.Tensor
    s0_val: torch.Tensor
    world_seed: torch.Tensor
    shadow_seed: torch.Tensor
    inv_mot_perm: torch.Tensor
    sens_perm: torch.Tensor
    body_mode: int = V6_BODY_FISH
    world_id: str = V6_WORLD_ID

    @property
    def batch_size(self) -> int:
        return int(self.s0_val.shape[0])

    @property
    def device(self) -> torch.device:
        return self.s0_val.device

    def to(self, device: torch.device | str) -> "PondV6CleanBatch":
        dev = torch.device(device)
        return PondV6CleanBatch(
            total_ticks=int(self.total_ticks),
            init_cx=self.init_cx.to(device=dev, dtype=torch.float32).contiguous(),
            init_cy=self.init_cy.to(device=dev, dtype=torch.float32).contiguous(),
            init_E=self.init_E.to(device=dev, dtype=torch.float32).contiguous(),
            init_theta=self.init_theta.to(device=dev, dtype=torch.float32).contiguous(),
            s0_val=self.s0_val.to(device=dev, dtype=torch.float32).contiguous(),
            world_seed=self.world_seed.to(device=dev, dtype=torch.int32).contiguous(),
            shadow_seed=self.shadow_seed.to(device=dev, dtype=torch.int32).contiguous(),
            inv_mot_perm=self.inv_mot_perm.to(device=dev, dtype=torch.int32).contiguous(),
            sens_perm=self.sens_perm.to(device=dev, dtype=torch.int32).contiguous(),
            body_mode=int(self.body_mode),
            world_id=str(self.world_id),
        )

    def clone(self) -> "PondV6CleanBatch":
        return PondV6CleanBatch(
            total_ticks=int(self.total_ticks),
            init_cx=self.init_cx.clone().contiguous(),
            init_cy=self.init_cy.clone().contiguous(),
            init_E=self.init_E.clone().contiguous(),
            init_theta=self.init_theta.clone().contiguous(),
            s0_val=self.s0_val.clone().contiguous(),
            world_seed=self.world_seed.clone().contiguous(),
            shadow_seed=self.shadow_seed.clone().contiguous(),
            inv_mot_perm=self.inv_mot_perm.clone().contiguous(),
            sens_perm=self.sens_perm.clone().contiguous(),
            body_mode=int(self.body_mode),
            world_id=str(self.world_id),
        )


PondV6Batch = PondV6CleanBatch
PondBatch = PondV6CleanBatch


def _sample_v6_sector_blobs(rng: random.Random) -> tuple[list[float], list[float], float]:
    """Sample 6 inversion-symmetric blobs (`2A + 2B + 2R`) and return `(cx, cy, min_good_rot_d2_f32)`."""
    cx = [0.0] * V6_N_BLOBS
    cy = [0.0] * V6_N_BLOBS
    for m in range(3):
        r_m = rng.uniform(V6_INIT_R_MIN, V6_INIT_R_MAX)
        alpha_m = m * (math.pi / 3.0) + rng.uniform(-V6_INIT_ALPHA_JITTER, V6_INIT_ALPHA_JITTER)
        px = _f32(r_m * math.cos(alpha_m))
        py = _f32(r_m * math.sin(alpha_m))
        i0 = 2 * m
        i1 = 2 * m + 1
        if rng.randrange(2) == 0:
            cx[i0], cy[i0] = px, py
            cx[i1], cy[i1] = -px, -py
        else:
            cx[i0], cy[i0] = -px, -py
            cx[i1], cy[i1] = px, py

    min_d2 = float("inf")
    for g in range(4):
        for r in (4, 5):
            dx = _f32(cx[g] - cx[r])
            dy = _f32(cy[g] - cy[r])
            d2 = _f32(_f32(dx * dx) + _f32(dy * dy))
            if d2 < min_d2:
                min_d2 = d2
    return cx, cy, min_d2


def build_v6_pond_batch(
    seeds: Sequence[int] | int,
    *,
    body_mode: int | str = V6_BODY_FISH,
    total_ticks: int = V6_T_TOTAL,
    polarities: Sequence[float] | torch.Tensor | None = None,
    device: torch.device | str = "cpu",
    return_resample_counts: bool = False,
) -> PondV6CleanBatch | tuple[PondV6CleanBatch, list[int]]:
    """Deterministically build a `PondV6CleanBatch` guaranteeing `min_dist(good 0..3, rot 4..5) >= 0.56`."""
    seed_list = [int(seeds)] if isinstance(seeds, int) else [int(s) for s in seeds]
    b_size = len(seed_list)
    if b_size == 0:
        raise ValueError("seeds must be non-empty")
    _, bm_id = normalize_body_mode(body_mode)
    tot = int(total_ticks)
    if tot <= 0:
        raise ValueError(f"total_ticks must be > 0, got {total_ticks}")

    pol_list = pb.normalize_polarities(polarities, b_size)

    init_cx = torch.zeros((b_size, V6_N_BLOBS), dtype=torch.float32)
    init_cy = torch.zeros((b_size, V6_N_BLOBS), dtype=torch.float32)
    init_E = torch.ones((b_size, V6_N_BLOBS), dtype=torch.float32)
    init_theta = torch.zeros((b_size,), dtype=torch.float32)
    s0_val = torch.tensor(pol_list, dtype=torch.float32)
    world_seed = torch.zeros((b_size,), dtype=torch.int32)
    shadow_seed = torch.zeros((b_size,), dtype=torch.int32)
    inv_mot_perm = torch.arange(V6_A_PORTS, dtype=torch.int32).unsqueeze(0).expand(b_size, V6_A_PORTS).clone()
    sens_perm = torch.arange(V6_P_SENS, dtype=torch.int32).unsqueeze(0).expand(b_size, V6_P_SENS).clone()

    min_sep_sq_thresh = max(V6_SAFE_ROT_DIST_SQ_F32, V6_SAFE_ROT_DIST * V6_SAFE_ROT_DIST)
    resample_counts: list[int] = []

    for b, sd in enumerate(seed_list):
        rng = random.Random(((sd * 0x9E3779B1 + 0x517CC1B7) & 0xFFFFFFFFFFFFFFFF))
        best_cx: list[float] | None = None
        best_cy: list[float] | None = None
        best_d2 = -1.0
        resamples_used = 0
        for attempt in range(V6_INIT_MAX_RESAMPLE):
            cand_cx, cand_cy, min_d2 = _sample_v6_sector_blobs(rng)
            if min_d2 > best_d2:
                best_d2 = min_d2
                best_cx = cand_cx
                best_cy = cand_cy
            if min_d2 >= min_sep_sq_thresh and math.sqrt(min_d2) >= V6_SAFE_ROT_DIST:
                resamples_used = attempt
                break
        else:
            resamples_used = V6_INIT_MAX_RESAMPLE - 1
            if best_d2 < min_sep_sq_thresh:
                raise RuntimeError(
                    f"Failed to sample non-overlapping blobs for seed={sd} within {V6_INIT_MAX_RESAMPLE} attempts "
                    f"(best min_dist={math.sqrt(max(0.0, best_d2)):.6f} < {V6_SAFE_ROT_DIST})"
                )

        assert best_cx is not None and best_cy is not None
        for m in range(V6_N_BLOBS):
            init_cx[b, m] = best_cx[m]
            init_cy[b, m] = best_cy[m]
        resample_counts.append(resamples_used)

        init_theta[b] = _f32(rng.uniform(-math.pi, math.pi))

        ws_u32 = (sd * 0x9E3779B1 + 0x6D2B79F5) & 0xFFFFFFFF
        if ws_u32 == 0:
            ws_u32 = 0x6D2B79F5
        world_seed[b] = _u32_to_i32(ws_u32)

        ss_u32 = (ws_u32 ^ 0xA5A5A5A5) & 0xFFFFFFFF
        if ss_u32 == 0:
            ss_u32 = 0x9E3779B9
        shadow_seed[b] = _u32_to_i32(ss_u32)

    batch = PondV6CleanBatch(
        total_ticks=tot,
        init_cx=init_cx,
        init_cy=init_cy,
        init_E=init_E,
        init_theta=init_theta,
        s0_val=s0_val,
        world_seed=world_seed,
        shadow_seed=shadow_seed,
        inv_mot_perm=inv_mot_perm,
        sens_perm=sens_perm,
        body_mode=bm_id,
        world_id=V6_WORLD_ID,
    ).to(device)
    if return_resample_counts:
        return batch, resample_counts
    return batch


def repeat_v6_pond_batch(batch: PondV6CleanBatch, n_copies: int) -> PondV6CleanBatch:
    """Tile a `W`-world `PondV6CleanBatch` `n_copies` times along dim 0."""
    nc = int(n_copies)
    if nc <= 0:
        raise ValueError(f"n_copies must be >= 1, got {n_copies}")
    kwargs: dict[str, Any] = {}
    for f in fields(batch):
        val = getattr(batch, f.name)
        if isinstance(val, torch.Tensor):
            reps = (nc,) + (1,) * (val.ndim - 1)
            kwargs[f.name] = val.repeat(*reps).contiguous()
        elif isinstance(val, str):
            kwargs[f.name] = str(val)
        else:
            kwargs[f.name] = int(val)
    return type(batch)(**kwargs)


def index_select_v6_pond_batch(
    batch: PondV6CleanBatch,
    idx: torch.Tensor | Sequence[int],
) -> PondV6CleanBatch:
    """Select world rows `idx` (`[M]`) from `batch` while keeping tensor layout contiguous."""
    idx_t = (
        idx.to(device=batch.device, dtype=torch.long)
        if isinstance(idx, torch.Tensor)
        else torch.tensor([int(i) for i in idx], dtype=torch.long, device=batch.device)
    )
    if idx_t.ndim != 1:
        raise ValueError(f"idx must be 1D, got shape {tuple(idx_t.shape)}")
    kwargs: dict[str, Any] = {}
    for f in fields(batch):
        val = getattr(batch, f.name)
        if isinstance(val, torch.Tensor):
            kwargs[f.name] = val.index_select(0, idx_t).contiguous()
        elif isinstance(val, str):
            kwargs[f.name] = str(val)
        else:
            kwargs[f.name] = int(val)
    return type(batch)(**kwargs)


def flip_v6_pond_polarities(batch: PondV6CleanBatch) -> PondV6CleanBatch:
    """Return an exact polarity-flipped `PondV6CleanBatch` (`s0_val -> -s0_val`)."""
    out = batch.clone()
    out.s0_val = (-out.s0_val).contiguous()
    return out


flip_v6_pond_polarity = flip_v6_pond_polarities


def permute_v6_pond_ports(
    batch: PondV6CleanBatch,
    tau_s: torch.Tensor | Sequence[int] | None = None,
    tau_m: torch.Tensor | Sequence[int] | None = None,
    *,
    sens_perm: torch.Tensor | Sequence[int] | None = None,
    inv_mot_perm: torch.Tensor | Sequence[int] | None = None,
) -> PondV6CleanBatch:
    """Update world-side port maps (`17` sensory, `2` motor) for exact `dual_perm == 0.0` verification."""
    if tau_s is not None and sens_perm is not None:
        raise ValueError("Specify only one of tau_s or sens_perm")
    if tau_m is not None and inv_mot_perm is not None:
        raise ValueError("Specify only one of tau_m or inv_mot_perm")
    raw_s = sens_perm if tau_s is None else tau_s
    raw_m = inv_mot_perm if tau_m is None else tau_m
    if raw_s is None or raw_m is None:
        raise ValueError("Both sensory permutation (tau_s) and motor permutation (tau_m) are required")

    out = batch.clone()
    out.sens_perm, out.inv_mot_perm = pb.permute_port_tensors(
        batch.sens_perm,
        batch.inv_mot_perm,
        raw_s,
        raw_m,
        p_sens=V6_P_SENS,
        a_ports=V6_A_PORTS,
    )
    return out


def build_v6_shuf_intero_perm(
    seed: int,
    total_ticks: int,
    *,
    batch_size: int | None = None,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Build a deterministic SplitMix32 Fisher-Yates temporal permutation for ports `8..11`.

    Returns:
        `int32[total_ticks]` if `batch_size is None`, else `int32[batch_size, total_ticks]`.
    """
    tot = int(total_ticks)
    if tot <= 0:
        raise ValueError(f"total_ticks must be > 0, got {total_ticks}")
    base_seed = (int(seed) * 0x9E3779B1 + 0x7F4A7C15) & 0xFFFFFFFF
    if base_seed == 0:
        base_seed = 0x9E3779B9

    def _perm_one(ws: int) -> list[int]:
        arr = list(range(tot))
        cnt = 0
        for i in range(tot - 1, 0, -1):
            cnt, u = splitmix32_step_u32(ws, cnt)
            j = min(i, int(u * float(i + 1)))
            arr[i], arr[j] = arr[j], arr[i]
        return arr

    dev = torch.device(device)
    if batch_size is None:
        return torch.tensor(_perm_one(base_seed), dtype=torch.int32, device=dev)

    b_cnt = int(batch_size)
    if b_cnt <= 0:
        raise ValueError(f"batch_size must be >= 1 when provided, got {batch_size}")
    rows = [_perm_one((base_seed + b * 0x85EBCA6B) & 0xFFFFFFFF or 0xC2B2AE35) for b in range(b_cnt)]
    return torch.tensor(rows, dtype=torch.int32, device=dev)


def apply_v6_shuf_intero_perm(
    intero_trace: torch.Tensor,
    perm: torch.Tensor,
) -> torch.Tensor:
    """Gather `[B, T, 4]` (or `[T, 4]`) interoception trace along time using `perm` (`[T]` or `[B, T]`)."""
    tr = intero_trace
    p_l = perm.to(device=tr.device, dtype=torch.long)
    if tr.ndim == 2:
        if p_l.ndim != 1 or int(p_l.shape[0]) != int(tr.shape[0]):
            raise ValueError(f"Expected 1D perm of length {tr.shape[0]}, got {tuple(p_l.shape)}")
        return tr.index_select(0, p_l).contiguous()
    if tr.ndim != 3 or int(tr.shape[2]) != 4:
        raise ValueError(f"Expected intero_trace shape [B, T, 4] or [T, 4], got {tuple(tr.shape)}")
    b_cnt, tot, _ = tr.shape
    if p_l.ndim == 1:
        if int(p_l.shape[0]) != tot:
            raise ValueError(f"perm length {p_l.shape[0]} != trace length {tot}")
        return tr.index_select(1, p_l).contiguous()
    if p_l.ndim == 2:
        if int(p_l.shape[1]) != tot:
            raise ValueError(f"perm length {p_l.shape[1]} != trace length {tot}")
        if int(p_l.shape[0]) == 1 and b_cnt > 1:
            p_l = p_l.expand(b_cnt, tot)
        elif int(p_l.shape[0]) != b_cnt:
            raise ValueError(f"perm batch {p_l.shape[0]} != trace batch {b_cnt}")
        return torch.gather(tr, 1, p_l.unsqueeze(-1).expand(b_cnt, tot, 4)).contiguous()
    raise ValueError(f"perm must be 1D or 2D, got shape {tuple(p_l.shape)}")


# ---------------------------------------------------------------------------
# Shared Summary Unpacker (1:1 PyTorch & CUDA Parity)
# ---------------------------------------------------------------------------

def _summarize_from_acc_cols(acc_col: Mapping[str, torch.Tensor], t_done: int) -> dict[str, torch.Tensor]:
    """Compute all locked per-world V6 scalar metrics (`float32[B]`) from accumulator columns."""
    t_i = int(t_done)
    t_f = float(max(1, t_i))
    r_sum = acc_col["r_sum"]
    zero_b = torch.zeros_like(r_sum)

    if t_i > 0:
        j_life = r_sum / t_f
        in_band_1 = acc_col["in_band1_cnt"] / t_f
        in_band_2 = acc_col["in_band2_cnt"] / t_f
        ov_tick_frac = acc_col["good_rot_overlap_ticks"] / t_f
        eff_mean = acc_col["eff_sum"] / t_f
        wall_frac = acc_col["wall_cnt"] / t_f
        shadow_frac = acc_col["shadow_ticks"] / t_f
    else:
        j_life = zero_b.clone()
        in_band_1 = zero_b.clone()
        in_band_2 = zero_b.clone()
        ov_tick_frac = zero_b.clone()
        eff_mean = zero_b.clone()
        wall_frac = zero_b.clone()
        shadow_frac = zero_b.clone()

    total_resp = acc_col["resp_cnt"].clone()
    ov_resp_frac = torch.where(
        total_resp > 0.0,
        acc_col["good_rot_overlap_respawns"] / total_resp.clamp_min(1.0),
        zero_b,
    )
    bloat_eat = acc_col["bloat_eat_events"].clone()
    bloat_honest = acc_col["bloat_honest_events"].clone()
    bloat_honest_frac = torch.where(
        bloat_eat > 0.0,
        bloat_honest / bloat_eat.clamp_min(1.0),
        torch.ones_like(r_sum),
    )

    return {
        "J_life": j_life,
        "j_life": j_life.clone(),
        "r_sum": r_sum.clone(),
        "in_band_1": in_band_1,
        "in_band_2": in_band_2,
        "in_band_frac": 0.5 * (in_band_1 + in_band_2),
        "u_rot_sum": acc_col["u_rot_sum"].clone(),
        "bite_sum": acc_col["bite_sum"].clone(),
        "p_pred_sum": acc_col["p_pred_sum"].clone(),
        "g1_sum": acc_col["g1_sum"].clone(),
        "g2_sum": acc_col["g2_sum"].clone(),
        "eff_sum": acc_col["eff_sum"].clone(),
        "eff_mean": eff_mean,
        "effort_mean": eff_mean.clone(),
        "patches_depleted": total_resp,
        "total_respawns": total_resp.clone(),
        "good_rot_overlap_ticks": acc_col["good_rot_overlap_ticks"].clone(),
        "good_rot_overlap_respawns": acc_col["good_rot_overlap_respawns"].clone(),
        "ov_tick_frac": ov_tick_frac,
        "ov_resp_frac": ov_resp_frac,
        "bloat_eat_events": bloat_eat,
        "bloat_honest_events": bloat_honest,
        "bloat_honest_frac": bloat_honest_frac,
        "max_abs_p": acc_col["max_abs_p"].clone(),
        "shadow_ticks": acc_col["shadow_ticks"].clone(),
        "strike_ticks": acc_col["strike_ticks"].clone(),
        "shadow_frac": shadow_frac,
        "wall_cnt": acc_col["wall_cnt"].clone(),
        "wall_frac": wall_frac,
    }


def unpack_summary_from_acc(g_pond_acc: torch.Tensor, t_done: int) -> dict[str, torch.Tensor]:
    """Unpack all V6 summary metrics (`float32[B]`) from CUDA `g_pond_acc [B, 24]`."""
    acc_col = {k: g_pond_acc[:, idx] for idx, k in enumerate(V6_CUDA_ACC_KEYS)}
    return _summarize_from_acc_cols(acc_col, int(t_done))


# ---------------------------------------------------------------------------
# Pure-FP32 Reference PondWorldV6Clean Simulator
# ---------------------------------------------------------------------------

class PondWorldV6Clean:
    """Batched pure-FP32 PyTorch reference engine for `PondWorld-V6-Clean` (1:1 parity with CUDA)."""

    world_id: str = V6_WORLD_ID

    def __init__(
        self,
        batch: PondV6CleanBatch,
        *,
        alpha_eat: float = V6_ALPHA_EAT,
        c_rot: float = V6_C_ROT,
        c_pred: float = V6_C_PRED,
        safe_rot_fallback: bool = True,
        init_state: dict[str, Any] | None = None,
    ) -> None:
        self.batch: PondV6CleanBatch = batch
        self.B: int = batch.batch_size
        self.device: torch.device = batch.device
        _, self.body_mode = normalize_body_mode(batch.body_mode)
        self.total_ticks: int = int(batch.total_ticks)

        self.alpha_eat: float = _f32(alpha_eat)
        self.c_rot: float = _f32(c_rot)
        self.c_pred: float = _f32(c_pred)
        self.safe_rot_fallback: bool = bool(safe_rot_fallback)

        self._inv_mot_perm_l: torch.Tensor = batch.inv_mot_perm.to(dtype=torch.long)
        self._sens_perm_l: torch.Tensor = batch.sens_perm.to(dtype=torch.long)

        self.reset()
        if init_state is not None:
            self.load_state(init_state)

    def eat_coords(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return current fish mouth coordinates `(eat_x, eat_y)` (`float32[B]`)."""
        return (
            self.x + V6_R_HEAD * torch.cos(self.th),
            self.y + V6_R_HEAD * torch.sin(self.th),
        )

    def reset(self) -> None:
        """Reset fish pose, blobs, satiety `(s1, s2)`, interoception, predator shadow, and accumulators."""
        dev = self.device
        b = self.B

        self.x = torch.zeros((b,), dtype=torch.float32, device=dev)
        self.y = torch.zeros((b,), dtype=torch.float32, device=dev)
        self.vx = torch.zeros((b,), dtype=torch.float32, device=dev)
        self.vy = torch.zeros((b,), dtype=torch.float32, device=dev)
        self.th = self.batch.init_theta.clone()
        self.om = torch.zeros((b,), dtype=torch.float32, device=dev)

        self.cx = self.batch.init_cx.clone()
        self.cy = self.batch.init_cy.clone()
        self.E = self.batch.init_E.clone()

        self.s1 = torch.full((b,), V6_S_INIT, dtype=torch.float32, device=dev)
        self.s2 = torch.full((b,), V6_S_INIT, dtype=torch.float32, device=dev)
        self.last_u1 = torch.zeros((b,), dtype=torch.float32, device=dev)
        self.last_u2 = torch.zeros((b,), dtype=torch.float32, device=dev)
        self.last_urot = torch.zeros((b,), dtype=torch.float32, device=dev)
        self.last_bite = torch.zeros((b,), dtype=torch.float32, device=dev)

        self.shadow = torch.zeros((b,), dtype=torch.int32, device=dev)
        self.shadow_tau = torch.zeros((b,), dtype=torch.int32, device=dev)

        self.rng_cnt = torch.zeros((b,), dtype=torch.int32, device=dev)
        self.shadow_rng_cnt = torch.zeros((b,), dtype=torch.int32, device=dev)
        self.t: int = 0

        self.accum: dict[str, torch.Tensor] = {
            k: torch.zeros((b,), dtype=torch.float32, device=dev) for k in V6_ACCUM_KEYS
        }
        self._bind_accum_refs()

    def _bind_accum_refs(self) -> None:
        acc = self.accum
        self.r_sum = acc["r_sum"]
        self.in_band1_cnt = acc["in_band1_cnt"]
        self.in_band2_cnt = acc["in_band2_cnt"]
        self.u_rot_sum = acc["u_rot_sum"]
        self.bite_sum = acc["bite_sum"]
        self.p_pred_sum = acc["p_pred_sum"]
        self.resp_cnt = acc["resp_cnt"]
        self.total_respawns = self.resp_cnt
        self.good_rot_overlap_ticks = acc["good_rot_overlap_ticks"]
        self.good_rot_overlap_respawns = acc["good_rot_overlap_respawns"]
        self.bloat_eat_events = acc["bloat_eat_events"]
        self.bloat_honest_events = acc["bloat_honest_events"]
        self.max_abs_p = acc["max_abs_p"]
        self.g1_sum = acc["g1_sum"]
        self.g2_sum = acc["g2_sum"]
        self.eff_sum = acc["eff_sum"]
        self.shadow_ticks = acc["shadow_ticks"]
        self.strike_ticks = acc["strike_ticks"]
        self.wall_cnt = acc["wall_cnt"]

    def get_state(self) -> dict[str, Any]:
        """Return a deep snapshot (`pond_state` contract) for zero-diff chunked resumption."""
        return {
            "x": self.x.clone(),
            "y": self.y.clone(),
            "vx": self.vx.clone(),
            "vy": self.vy.clone(),
            "th": self.th.clone(),
            "om": self.om.clone(),
            "s1": self.s1.clone(),
            "s2": self.s2.clone(),
            "last_u1": self.last_u1.clone(),
            "last_u2": self.last_u2.clone(),
            "last_urot": self.last_urot.clone(),
            "last_bite": self.last_bite.clone(),
            "cx": self.cx.clone(),
            "cy": self.cy.clone(),
            "E": self.E.clone(),
            "shadow": self.shadow.clone(),
            "shadow_tau": self.shadow_tau.clone(),
            "rng_cnt": self.rng_cnt.clone(),
            "shadow_rng_cnt": self.shadow_rng_cnt.clone(),
            "t_done": int(self.t),
            "accum": {k: v.clone() for k, v in self.accum.items()},
        }

    def load_state(self, state: dict[str, Any]) -> None:
        """Restore full physics, physiological satiety, interoception, predator shadow, and accumulators."""
        dev = self.device
        acc = state.get("accum", {})
        self.x = state["x"].to(device=dev, dtype=torch.float32).clone()
        self.y = state["y"].to(device=dev, dtype=torch.float32).clone()
        self.vx = state["vx"].to(device=dev, dtype=torch.float32).clone()
        self.vy = state["vy"].to(device=dev, dtype=torch.float32).clone()
        self.th = state["th"].to(device=dev, dtype=torch.float32).clone()
        self.om = state["om"].to(device=dev, dtype=torch.float32).clone()

        def _load_f32(key: str, default: float) -> torch.Tensor:
            src = state.get(key, acc.get(key))
            if src is not None:
                return src.to(device=dev, dtype=torch.float32).clone()
            return torch.full((self.B,), default, dtype=torch.float32, device=dev)

        self.s1 = _load_f32("s1", V6_S_INIT)
        self.s2 = _load_f32("s2", V6_S_INIT)
        self.last_u1 = _load_f32("last_u1", 0.0)
        self.last_u2 = _load_f32("last_u2", 0.0)
        self.last_urot = _load_f32("last_urot", 0.0)
        self.last_bite = _load_f32("last_bite", 0.0)

        self.cx = state["cx"].to(device=dev, dtype=torch.float32).clone()
        self.cy = state["cy"].to(device=dev, dtype=torch.float32).clone()
        self.E = state["E"].to(device=dev, dtype=torch.float32).clone()

        self.shadow = state["shadow"].to(device=dev, dtype=torch.int32).clone()
        self.shadow_tau = state["shadow_tau"].to(device=dev, dtype=torch.int32).clone()
        self.rng_cnt = state["rng_cnt"].to(device=dev, dtype=torch.int32).clone()
        self.shadow_rng_cnt = state["shadow_rng_cnt"].to(device=dev, dtype=torch.int32).clone()
        self.t = int(state["t_done"] if "t_done" in state else state.get("t", 0))

        self.accum = {
            k: acc[k].to(device=dev, dtype=torch.float32).clone()
            if k in acc
            else torch.zeros((self.B,), dtype=torch.float32, device=dev)
            for k in V6_ACCUM_KEYS
        }
        self._bind_accum_refs()

    @torch.no_grad()
    def raw_intero(self) -> torch.Tensor:
        """Return unpermuted `[B, 4]` interoceptive vector `[g1_prev, g2_prev, u_rot_prev, bite_prev]`."""
        return torch.stack([self.last_u1, self.last_u2, self.last_urot, self.last_bite], dim=1)

    @torch.no_grad()
    def obs(
        self,
        *,
        omit_sens: bool = False,
        omit_satiety: bool = False,
        omit_shadow: bool = False,
        omit_intero: bool = False,
        shuf_intero_val: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Render 17-port raw non-negative sensory observation `x_t` (`float32[B, 17]`)."""
        if omit_sens:
            return torch.zeros((self.B, V6_P_SENS), dtype=torch.float32, device=self.device)

        c_th = torch.cos(self.th)
        s_th = torch.sin(self.th)
        sx = torch.stack([c_th, -s_th, s_th], dim=1)
        sy = torch.stack([s_th, c_th, -c_th], dim=1)
        qx = self.x[:, None] + V6_R_HEAD * sx
        qy = self.y[:, None] + V6_R_HEAD * sy
        dx = qx[:, :, None] - self.cx[:, None, :]
        dy = qy[:, :, None] - self.cy[:, None, :]
        d2 = dx * dx + dy * dy
        kern = self.E[:, None, :] * torch.exp(-d2 / V6_TWO_SIGMA_ODOR_SQ_F32)

        o_r = kern[:, :, 4] + kern[:, :, 5]
        o_a = (kern[:, :, 0] + kern[:, :, 1]) + o_r
        o_b = (kern[:, :, 2] + kern[:, :, 3]) + o_r

        if omit_satiety:
            sat = torch.zeros((self.B, 2), dtype=torch.float32, device=self.device)
        else:
            sat = torch.stack([self.s1, self.s2], dim=1)

        if omit_intero:
            intero = torch.zeros((self.B, 4), dtype=torch.float32, device=self.device)
        elif shuf_intero_val is not None:
            sv = (
                shuf_intero_val
                if (shuf_intero_val.dtype == torch.float32 and shuf_intero_val.device == self.device)
                else shuf_intero_val.to(device=self.device, dtype=torch.float32)
            )
            if tuple(sv.shape) != (self.B, 4):
                raise ValueError(f"Expected shuf_intero_val shape ({self.B}, 4), got {tuple(sv.shape)}")
            intero = sv
        else:
            intero = torch.stack([self.last_u1, self.last_u2, self.last_urot, self.last_bite], dim=1)

        if omit_shadow:
            sh = torch.zeros((self.B, 1), dtype=torch.float32, device=self.device)
        else:
            sh = self.shadow.to(dtype=torch.float32)[:, None]

        fw_x = -V6_K_WALL * (
            (self.x - V6_WALL_MARGIN).clamp_min(0.0) - (-V6_WALL_MARGIN - self.x).clamp_min(0.0)
        )
        fw_y = -V6_K_WALL * (
            (self.y - V6_WALL_MARGIN).clamp_min(0.0) - (-V6_WALL_MARGIN - self.y).clamp_min(0.0)
        )
        f_fwd_w = fw_x * c_th + fw_y * s_th
        f_left_w = -fw_x * s_th + fw_y * c_th
        wall_ports = torch.stack(
            [
                f_fwd_w.clamp_min(0.0) + 0.0,
                (-f_fwd_w).clamp_min(0.0) + 0.0,
                f_left_w.clamp_min(0.0) + 0.0,
                (-f_left_w).clamp_min(0.0) + 0.0,
            ],
            dim=1,
        )
        x_raw = torch.cat([o_a, o_b, sat, intero, sh, wall_ports], dim=1)
        return torch.gather(x_raw, 1, self._sens_perm_l)

    def _respawn_blobs_fp32(self, depleted: torch.Tensor, eat_x: torch.Tensor, eat_y: torch.Tensor) -> None:
        b_indices = torch.nonzero(depleted.any(dim=1), as_tuple=False).reshape(-1).tolist()
        if not b_indices:
            return
        dev = self.cx.device
        dep_cpu = depleted[b_indices].detach().cpu().tolist()
        px_cpu = eat_x[b_indices].detach().cpu().tolist()
        py_cpu = eat_y[b_indices].detach().cpu().tolist()
        cx_cpu = self.cx[b_indices].detach().cpu().tolist()
        cy_cpu = self.cy[b_indices].detach().cpu().tolist()
        rc_cpu = self.rng_cnt[b_indices].detach().cpu().tolist()
        ws_cpu = self.batch.world_seed[b_indices].detach().cpu().tolist()
        resp_add = [0.0] * len(b_indices)
        ov_add = [0.0] * len(b_indices)

        f_m074 = _f32(-V6_BLOB_BOUND)
        f_148 = _f32(2.0 * V6_BLOB_BOUND)
        f_075 = _f32(V6_RESPAWN_BODY_DIST)
        f_065 = _f32(V6_RESPAWN_BLOB_DIST)
        f_056 = V6_SAFE_ROT_DIST_F32
        f_inf = _f32(1e9)
        pack_f = _F32_STRUCT.pack
        unpack_f = _F32_STRUCT.unpack
        sqrt_m = math.sqrt

        for loc_i in range(len(b_indices)):
            px = unpack_f(pack_f(px_cpu[loc_i]))[0]
            py = unpack_f(pack_f(py_cpu[loc_i]))[0]
            cxs = [unpack_f(pack_f(v))[0] for v in cx_cpu[loc_i]]
            cys = [unpack_f(pack_f(v))[0] for v in cy_cpu[loc_i]]
            rc = int(rc_cpu[loc_i]) & 0xFFFFFFFF
            ws = int(ws_cpu[loc_i]) & 0xFFFFFFFF

            for m in range(V6_N_BLOBS):
                if not dep_cpu[loc_i][m]:
                    continue
                resp_add[loc_i] += 1.0
                chosen_x = f_m074
                chosen_y = f_m074
                best_key: Any = None

                for _ in range(V6_RESPAWN_CANDS):
                    z = (ws * 0x9E3779B9 + rc * 0x7F4A7C15) & 0xFFFFFFFF
                    rc = (rc + 1) & 0xFFFFFFFF
                    z = ((z ^ (z >> 16)) * 0x85EBCA6B) & 0xFFFFFFFF
                    z = ((z ^ (z >> 13)) * 0xC2B2AE35) & 0xFFFFFFFF
                    z = (z ^ (z >> 16)) & 0xFFFFFFFF
                    ux = float(z >> 8) * _SPLITMIX_INV_2P24

                    z = (ws * 0x9E3779B9 + rc * 0x7F4A7C15) & 0xFFFFFFFF
                    rc = (rc + 1) & 0xFFFFFFFF
                    z = ((z ^ (z >> 16)) * 0x85EBCA6B) & 0xFFFFFFFF
                    z = ((z ^ (z >> 13)) * 0xC2B2AE35) & 0xFFFFFFFF
                    z = (z ^ (z >> 16)) & 0xFFFFFFFF
                    uy = float(z >> 8) * _SPLITMIX_INV_2P24

                    cand_x = unpack_f(pack_f(f_m074 + unpack_f(pack_f(f_148 * ux))[0]))[0]
                    cand_y = unpack_f(pack_f(f_m074 + unpack_f(pack_f(f_148 * uy))[0]))[0]

                    dx_s = unpack_f(pack_f(cand_x - px))[0]
                    dy_s = unpack_f(pack_f(cand_y - py))[0]
                    d_self = unpack_f(
                        pack_f(sqrt_m(unpack_f(pack_f(unpack_f(pack_f(dx_s * dx_s))[0] + unpack_f(pack_f(dy_s * dy_s))[0]))[0]))
                    )[0]

                    min_other = f_inf
                    min_opp = f_inf
                    opp_indices = (4, 5) if m < 4 else (0, 1, 2, 3)
                    for j in range(V6_N_BLOBS):
                        if j == m:
                            continue
                        dx_j = unpack_f(pack_f(cand_x - cxs[j]))[0]
                        dy_j = unpack_f(pack_f(cand_y - cys[j]))[0]
                        d_j = unpack_f(
                            pack_f(sqrt_m(unpack_f(pack_f(unpack_f(pack_f(dx_j * dx_j))[0] + unpack_f(pack_f(dy_j * dy_j))[0]))[0]))
                        )[0]
                        if d_j < min_other:
                            min_other = d_j
                        if j in opp_indices and d_j < min_opp:
                            min_opp = d_j

                    if d_self >= f_075 and min_other >= f_065:
                        chosen_x = cand_x
                        chosen_y = cand_y
                        break

                    m_self = unpack_f(pack_f(d_self - f_075))[0]
                    m_other = unpack_f(pack_f(min_other - f_065))[0]
                    margin = m_self if m_self < m_other else m_other
                    if self.safe_rot_fallback:
                        key = (
                            1 if min_opp >= f_056 else 0,
                            1 if min_other >= f_056 else 0,
                            margin,
                        )
                    else:
                        key = margin

                    if best_key is None or key > best_key:
                        best_key = key
                        chosen_x = cand_x
                        chosen_y = cand_y

                cxs[m] = chosen_x
                cys[m] = chosen_y
                opp_indices = (4, 5) if m < 4 else (0, 1, 2, 3)
                min_opp_final = f_inf
                for j in opp_indices:
                    dx_j = unpack_f(pack_f(chosen_x - cxs[j]))[0]
                    dy_j = unpack_f(pack_f(chosen_y - cys[j]))[0]
                    d_j = unpack_f(
                        pack_f(sqrt_m(unpack_f(pack_f(unpack_f(pack_f(dx_j * dx_j))[0] + unpack_f(pack_f(dy_j * dy_j))[0]))[0]))
                    )[0]
                    if d_j < min_opp_final:
                        min_opp_final = d_j
                if min_opp_final < f_056:
                    ov_add[loc_i] += 1.0

            cx_cpu[loc_i] = cxs
            cy_cpu[loc_i] = cys
            rc_cpu[loc_i] = _u32_to_i32(rc)

        idx_t = torch.tensor(b_indices, dtype=torch.long, device=dev)
        self.cx[idx_t] = torch.tensor(cx_cpu, dtype=torch.float32, device=dev)
        self.cy[idx_t] = torch.tensor(cy_cpu, dtype=torch.float32, device=dev)
        self.rng_cnt[idx_t] = torch.tensor(rc_cpu, dtype=torch.int32, device=dev)
        add_r = torch.tensor(resp_add, dtype=torch.float32, device=dev)
        self.resp_cnt[idx_t] = self.resp_cnt[idx_t] + add_r
        self.good_rot_overlap_respawns[idx_t] = (
            self.good_rot_overlap_respawns[idx_t] + torch.tensor(ov_add, dtype=torch.float32, device=dev)
        )

    @torch.no_grad()
    def step(self, m_phys: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Advance `PondWorld-V6-Clean` by one tick using physical 2-fin activations `m_phys [B, 2]`."""
        m_p = (
            m_phys
            if (m_phys.dtype == torch.float32 and m_phys.device == self.device)
            else m_phys.to(device=self.device, dtype=torch.float32)
        )
        m_log = torch.gather(m_p, 1, self._inv_mot_perm_l)
        m_L = m_log[:, 0]
        m_R = m_log[:, 1]

        fw_x = -V6_K_WALL * (
            (self.x - V6_WALL_MARGIN).clamp_min(0.0) - (-V6_WALL_MARGIN - self.x).clamp_min(0.0)
        )
        fw_y = -V6_K_WALL * (
            (self.y - V6_WALL_MARGIN).clamp_min(0.0) - (-V6_WALL_MARGIN - self.y).clamp_min(0.0)
        )
        c_th = torch.cos(self.th)
        s_th = torch.sin(self.th)
        v_par = self.vx * c_th + self.vy * s_th
        v_perp = -self.vx * s_th + self.vy * c_th
        f_fwd = _HALF_F_MAX_F32 * (m_L + m_R)
        tau_yaw = V6_TAU_MAX * (m_R - m_L)
        v_par_p = _ONE_MINUS_GAMMA_PAR_F32 * v_par + f_fwd
        v_perp_p = _ONE_MINUS_GAMMA_PERP_F32 * v_perp
        vx_new = (v_par_p * c_th - v_perp_p * s_th) + fw_x
        vy_new = (v_par_p * s_th + v_perp_p * c_th) + fw_y
        x_new = (self.x + vx_new).clamp(-1.0, 1.0)
        y_new = (self.y + vy_new).clamp(-1.0, 1.0)
        om_new = _ONE_MINUS_GAMMA_OM_F32 * self.om + tau_yaw
        th_raw = self.th + om_new
        th_new = torch.remainder(th_raw + _PI_F32, _TWO_PI_F32) - _PI_F32
        th_new = torch.where(th_new <= -_PI_F32, th_new + _TWO_PI_F32, th_new)

        self.x, self.y, self.vx, self.vy, self.th, self.om = x_new, y_new, vx_new, vy_new, th_new, om_new
        max_xy = torch.maximum(x_new.abs(), y_new.abs())
        torch.maximum(self.max_abs_p, max_xy, out=self.max_abs_p)
        self.wall_cnt.add_((max_xy > V6_WALL_MARGIN).to(dtype=torch.float32))

        eat_x = x_new + V6_R_HEAD * torch.cos(th_new)
        eat_y = y_new + V6_R_HEAD * torch.sin(th_new)
        dx_b = eat_x[:, None] - self.cx
        dy_b = eat_y[:, None] - self.cy
        d2_b = dx_b * dx_b + dy_b * dy_b
        q_b = (1.0 - d2_b / V6_R_EAT_SQ_F32).clamp_min(0.0)
        u_m = self.E * (q_b * q_b)

        r_A = u_m[:, 0] + u_m[:, 1]
        r_B = u_m[:, 2] + u_m[:, 3]
        u_rot = u_m[:, 4] + u_m[:, 5]

        d2_gr = (
            (self.cx[:, :4, None] - self.cx[:, None, 4:]) ** 2
            + (self.cy[:, :4, None] - self.cy[:, None, 4:]) ** 2
        )
        self.good_rot_overlap_ticks.add_((d2_gr < (2.0 * V6_R_EAT) ** 2).any(dim=(1, 2)).to(dtype=torch.float32))

        is_pos = self.batch.s0_val > 0.0
        g_1 = torch.where(is_pos, r_A, r_B)
        g_2 = torch.where(is_pos, r_B, r_A)
        E_t = m_L + m_R
        burn_t = V6_DELTA_BMR + V6_C_EFF_SAT * E_t

        s1_pre = (self.s1 - burn_t).clamp_min(0.0)
        s2_pre = (self.s2 - burn_t).clamp_min(0.0)
        s1_raw = s1_pre + self.alpha_eat * g_1
        s2_raw = s2_pre + self.alpha_eat * g_2

        d1_pre = s1_pre - V6_S_OPT
        d2_pre = s2_pre - V6_S_OPT
        d1_raw = s1_raw - V6_S_OPT
        d2_raw = s2_raw - V6_S_OPT
        f1_pre = 1.0 - V6_K_SAT * (d1_pre * d1_pre)
        f2_pre = 1.0 - V6_K_SAT * (d2_pre * d2_pre)
        f1_raw = 1.0 - V6_K_SAT * (d1_raw * d1_raw)
        f2_raw = 1.0 - V6_K_SAT * (d2_raw * d2_raw)

        b1 = (s1_pre > V6_S_OPT + 0.02) & (g_1 > 1e-4)
        b2 = (s2_pre > V6_S_OPT + 0.02) & (g_2 > 1e-4)
        self.bloat_eat_events.add_(b1.to(dtype=torch.float32) + b2.to(dtype=torch.float32))
        self.bloat_honest_events.add_(
            (b1 & (f1_raw < f1_pre)).to(dtype=torch.float32)
            + (b2 & (f2_raw < f2_pre)).to(dtype=torch.float32)
        )

        self.s1 = s1_raw.clamp_max(1.0)
        self.s2 = s2_raw.clamp_max(1.0)

        is_sh = self.shadow == 1
        strike = (is_sh & (self.shadow_tau >= V6_SH_N_WARN)).to(dtype=torch.float32)
        p_pred = self.c_pred * strike * E_t
        bite = strike * 0.5 * E_t

        self.shadow_ticks.add_(is_sh.to(dtype=torch.float32))
        self.strike_ticks.add_(strike)

        self.shadow_rng_cnt, u_sh = splitmix32_step_batch_u32(self.batch.shadow_seed, self.shadow_rng_cnt)
        trig_on = (~is_sh) & (u_sh < V6_SH_P_WARN)
        in_warn = is_sh & (self.shadow_tau < V6_SH_N_WARN)
        in_strike = is_sh & (self.shadow_tau >= V6_SH_N_WARN)
        stay_strike = in_strike & (u_sh >= V6_SH_P_END)

        self.shadow = (trig_on | in_warn | stay_strike).to(dtype=torch.int32)
        self.shadow_tau = torch.where(
            in_warn | stay_strike,
            self.shadow_tau + 1,
            torch.zeros_like(self.shadow_tau),
        )

        dH = 0.5 * (f1_raw + f2_raw) - self.c_rot * u_rot - p_pred

        self.last_u1 = g_1
        self.last_u2 = g_2
        self.last_urot = u_rot
        self.last_bite = bite

        self.r_sum.add_(dH)
        self.in_band1_cnt.add_(((self.s1 > V6_BAND_LO) & (self.s1 < V6_BAND_HI)).to(dtype=torch.float32))
        self.in_band2_cnt.add_(((self.s2 > V6_BAND_LO) & (self.s2 < V6_BAND_HI)).to(dtype=torch.float32))
        self.u_rot_sum.add_(u_rot)
        self.bite_sum.add_(bite)
        self.p_pred_sum.add_(p_pred)
        self.g1_sum.add_(g_1)
        self.g2_sum.add_(g_2)
        self.eff_sum.add_(E_t)

        e_new = self.E - V6_KAPPA_EAT * u_m
        depleted = e_new < V6_E_MIN
        self.E = torch.where(depleted, torch.ones_like(e_new), e_new)
        if bool(depleted.any().item()):
            self._respawn_blobs_fp32(depleted, eat_x, eat_y)

        self.t += 1
        info = {
            "m_log": m_log,
            "dH": dH,
            "r_env": dH,
            "E_t": E_t,
            "g_1": g_1,
            "g_2": g_2,
            "u_rot": u_rot,
            "bite": bite,
            "p_pred": p_pred,
            "strike": strike,
            "s1": self.s1,
            "s2": self.s2,
            "eat_x": eat_x,
            "eat_y": eat_y,
        }
        return dH, info

    def summary(self) -> dict[str, torch.Tensor]:
        """Return all locked scalar per-world metrics (`float32[B]`)."""
        return _summarize_from_acc_cols(self.accum, self.t)

    @torch.no_grad()
    def run_controller(
        self,
        controller_fn: Callable[["PondWorldV6Clean", torch.Tensor, int], torch.Tensor],
        *,
        total_ticks: int | None = None,
        omit_sens: bool = False,
        omit_satiety: bool = False,
        omit_shadow: bool = False,
        omit_intero: bool = False,
        shuf_intero_trace: torch.Tensor | None = None,
        shuf_intero_perm: torch.Tensor | None = None,
        return_rew_trace: bool = False,
        return_intero_trace: bool = False,
    ) -> dict[str, Any]:
        """Run an arbitrary physical-port controller callback for `total_ticks` steps."""
        self.reset()
        tot = self.total_ticks if total_ticks is None else int(total_ticks)
        rew_trace = (
            torch.empty((self.B, tot), dtype=torch.float32, device=self.device)
            if return_rew_trace
            else None
        )
        intero_trace = (
            torch.empty((self.B, tot, 4), dtype=torch.float32, device=self.device)
            if return_intero_trace
            else None
        )
        eff_shuf: torch.Tensor | None = None
        if shuf_intero_trace is not None:
            tr_c = shuf_intero_trace.to(device=self.device, dtype=torch.float32)
            if tr_c.ndim == 2:
                tr_c = tr_c.unsqueeze(0).expand(self.B, tr_c.shape[0], 4)
            elif tr_c.shape[0] == 1 and self.B > 1:
                tr_c = tr_c.expand(self.B, tr_c.shape[1], 4)
            elif tr_c.shape[0] != self.B:
                tr_c = tr_c[torch.arange(self.B, device=self.device) % tr_c.shape[0]]
            if shuf_intero_perm is not None:
                eff_shuf = apply_v6_shuf_intero_perm(tr_c, shuf_intero_perm)
            else:
                eff_shuf = tr_c

        for t in range(tot):
            if intero_trace is not None:
                if omit_sens or omit_intero:
                    intero_trace[:, t, :] = 0.0
                elif eff_shuf is not None:
                    intero_trace[:, t, :] = eff_shuf[:, t, :]
                else:
                    intero_trace[:, t, :] = self.raw_intero()
            shuf_val = eff_shuf[:, t, :] if eff_shuf is not None else None
            obs_t = self.obs(
                omit_sens=omit_sens,
                omit_satiety=omit_satiety,
                omit_shadow=omit_shadow,
                omit_intero=omit_intero,
                shuf_intero_val=shuf_val,
            )
            m_phys = controller_fn(self, obs_t, t)
            r_t, _ = self.step(m_phys)
            if rew_trace is not None:
                rew_trace[:, t] = r_t

        out: dict[str, Any] = self.summary()
        if rew_trace is not None:
            out["rew_trace"] = rew_trace
        if intero_trace is not None:
            out["intero_trace"] = intero_trace
        return out


PondWorldV6 = PondWorldV6Clean
PondWorld = PondWorldV6Clean


# ---------------------------------------------------------------------------
# Reference 9 LIF Controllers & Baseline Verification
# ---------------------------------------------------------------------------

def _select_target_batched(
    world: PondWorldV6Clean,
    target_is_a: torch.Tensor,
    include_rot_mask: torch.Tensor,
    avoid_other_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    eat_x, eat_y = world.eat_coords()
    dx = world.cx - eat_x[:, None]
    dy = world.cy - eat_y[:, None]
    dist = torch.sqrt(dx * dx + dy * dy + 1e-12)

    is_a = torch.tensor([True, True, False, False, False, False], device=world.device)[None, :]
    is_b = torch.tensor([False, False, True, True, False, False], device=world.device)[None, :]
    is_r = torch.tensor([False, False, False, False, True, True], device=world.device)[None, :]

    want_a = target_is_a[:, None]
    is_cand = torch.where(want_a, is_a, is_b) | (include_rot_mask[:, None] & is_r)
    is_oth = ~is_cand

    score = (world.E - 0.12).clamp_min(0.01) / (dist + 0.15)
    score = torch.where(is_cand, score, torch.full_like(score, -1e9))
    best_i = score.argmax(dim=1, keepdim=True)
    tx = torch.gather(world.cx, 1, best_i).squeeze(1)
    ty = torch.gather(world.cy, 1, best_i).squeeze(1)

    w_rep = world.E * ((1.0 - dist / 0.50).clamp_min(0.0) ** 2)
    w_rep = torch.where(is_oth & avoid_other_mask[:, None], w_rep, torch.zeros_like(w_rep))
    rep_x = -(w_rep * (dx / (dist + 1e-4))).sum(dim=1) * 3.5
    rep_y = -(w_rep * (dy / (dist + 1e-4))).sum(dim=1) * 3.5

    dx_r = world.cx[:, 4:6] - eat_x[:, None]
    dy_r = world.cy[:, 4:6] - eat_y[:, None]
    d_r = torch.sqrt(dx_r * dx_r + dy_r * dy_r + 1e-12)
    gx0 = tx - eat_x
    gy0 = ty - eat_y
    gn = torch.sqrt(gx0 * gx0 + gy0 * gy0 + 1e-12)
    ux = gx0 / gn
    uy_d = gy0 / gn
    proj = dx_r * ux[:, None] + dy_r * uy_d[:, None]
    perp = torch.abs(dx_r * uy_d[:, None] - dy_r * ux[:, None])
    in_path = (proj > 0.0) & (proj < gn[:, None]) & (perp < 0.36) & (d_r < 0.65)
    cross = ux[:, None] * dy_r - uy_d[:, None] * dx_r
    sgn_t = torch.where(cross >= 0.0, 1.0, -1.0)
    tx_perp = sgn_t * (-dy_r) / (d_r + 1e-4)
    ty_perp = sgn_t * dx_r / (d_r + 1e-4)
    w_tang = torch.where(
        in_path & avoid_other_mask[:, None],
        2.5 * ((0.38 - perp).clamp_min(0.0) / 0.38),
        torch.zeros_like(d_r),
    )
    rep_x = rep_x + (w_tang * tx_perp).sum(dim=1)
    rep_y = rep_y + (w_tang * ty_perp).sum(dim=1)
    return tx, ty, rep_x, rep_y


def _safe_rest_target_v6(world: PondWorldV6Clean) -> tuple[torch.Tensor, torch.Tensor]:
    eat_x, eat_y = world.eat_coords()
    dx = eat_x[:, None] - world.cx
    dy = eat_y[:, None] - world.cy
    dist = torch.sqrt(dx * dx + dy * dy + 1e-12)
    w_rep = (0.34 - dist).clamp_min(0.0)
    rep_x = (w_rep * (dx / dist)).sum(dim=1)
    rep_y = (w_rep * (dy / dist)).sum(dim=1)
    rep_n = torch.sqrt(rep_x * rep_x + rep_y * rep_y + 1e-12)
    has_rep = rep_n > 1e-5
    rx = torch.where(has_rep, world.x + 0.35 * (rep_x / rep_n), world.x)
    ry = torch.where(has_rep, world.y + 0.35 * (rep_y / rep_n), world.y)
    return rx, ry


def _fish_2fin_pd_commands(
    world: PondWorldV6Clean,
    tx: torch.Tensor,
    ty: torch.Tensor,
    rep_x: torch.Tensor,
    rep_y: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    gain = 1.60
    c_th = torch.cos(world.th)
    s_th = torch.sin(world.th)
    eat_x = world.x + V6_R_HEAD * c_th
    eat_y = world.y + V6_R_HEAD * s_th
    dx_e = tx - eat_x
    dy_e = ty - eat_y
    err_fwd_e = (dx_e + 0.35 * rep_x) * c_th + (dy_e + 0.35 * rep_y) * s_th
    err_lat_e = -(dx_e + 0.35 * rep_x) * s_th + (dy_e + 0.35 * rep_y) * c_th
    dist_e = torch.sqrt(dx_e * dx_e + dy_e * dy_e + 1e-12)
    v_par = world.vx * c_th + world.vy * s_th

    ang_err = torch.atan2(err_lat_e, err_fwd_e)
    close = dist_e < 0.06
    u_yaw = torch.where(close, -gain * 8.0 * world.om, gain * (5.5 * ang_err - 10.0 * world.om))
    align = torch.cos(ang_err).clamp_min(0.0)
    u_fwd_far = gain * (22.0 * align * dist_e - 22.0 * v_par)
    u_fwd_close = gain * (18.0 * err_fwd_e - 28.0 * v_par)
    u_fwd = torch.where(close, u_fwd_close, u_fwd_far)
    return u_fwd, u_yaw


def _commands_to_2fin_lif(
    u_fwd: torch.Tensor,
    u_yaw: torch.Tensor,
    rng: torch.Generator,
    u_rand_override: torch.Tensor | None = None,
) -> torch.Tensor:
    u_L = u_fwd - u_yaw
    u_R = u_fwd + u_yaw
    probs = torch.stack([torch.tanh(u_L.clamp_min(0.0)), torch.tanh(u_R.clamp_min(0.0))], dim=1)
    probs = torch.where(probs > 0.06, probs, torch.zeros_like(probs))
    if u_rand_override is None:
        u_rand = torch.rand(probs.shape, generator=rng, device=probs.device, dtype=torch.float32)
    else:
        u_rand = u_rand_override
    return (u_rand < probs).to(dtype=torch.float32)


@torch.no_grad()
def run_v6_reference_controllers(
    base_batch: PondV6CleanBatch,
    *,
    alpha_eat: float = V6_ALPHA_EAT,
    c_rot: float = V6_C_ROT,
    c_pred: float = V6_C_PRED,
    seed: int = 0,
    total_ticks: int | None = None,
    collect_oracle_obs: bool = False,
) -> tuple[dict[str, dict[str, Any]], torch.Tensor | None]:
    """Run all 9 `V6_CONTROLLERS` in one batched `PondWorldV6Clean` matching `calib_v6_clean.py`."""
    w_cnt = base_batch.batch_size
    n_ctrl = len(V6_CONTROLLERS)
    big_batch = repeat_v6_pond_batch(base_batch, n_ctrl)
    if total_ticks is not None:
        big_batch.total_ticks = int(total_ticks)
    world = PondWorldV6Clean(big_batch, alpha_eat=alpha_eat, c_rot=c_rot, c_pred=c_pred)
    dev = world.device
    b_all = world.B
    tot = world.total_ticks

    rng_cpu = torch.Generator(device="cpu").manual_seed(int(seed) * 1000003 + 42)
    pre_rand_pd: torch.Tensor | None = None
    pre_rand_fin: torch.Tensor | None = None
    if dev.type != "cpu":
        # Pre-draw on CPU in one batch so CUDA runs the exact same MT19937 controller sequence as CPU.
        pd_list = []
        fin_list = []
        for _ in range(tot):
            pd_list.append(torch.rand((b_all, V6_A_PORTS), generator=rng_cpu, dtype=torch.float32))
            fin_list.append(torch.rand((b_all, V6_A_PORTS), generator=rng_cpu, dtype=torch.float32))
        pre_rand_pd = torch.stack(pd_list, dim=0).to(device=dev)
        pre_rand_fin = torch.stack(fin_list, dim=0).to(device=dev)

    zeros_b = torch.zeros((b_all,), dtype=torch.float32, device=dev)

    def _mask_ctrl(name: str) -> torch.Tensor:
        idx = V6_CONTROLLERS.index(name)
        m = torch.zeros((b_all,), dtype=torch.bool, device=dev)
        m[idx * w_cnt : (idx + 1) * w_cnt] = True
        return m

    m_still = _mask_ctrl("still")
    m_rand = _mask_ctrl("blind_rand")
    m_any = _mask_ctrl("chase_any")
    m_nostop = _mask_ctrl("chase_good_nostop")
    m_cap85 = _mask_ctrl("oracle_cap85")
    m_fixed = _mask_ctrl("oracle_fixed_pol")
    m_ign_rot = _mask_ctrl("chase_dual_ign_rot_veto")
    m_noveto = _mask_ctrl("chase_dual_avoid_rot_noveto")
    use_veto_mask = ~(m_still | m_rand | m_any | m_nostop | m_noveto)

    is_resting = torch.zeros((b_all,), dtype=torch.bool, device=dev)
    want_s1 = torch.ones((b_all,), dtype=torch.bool, device=dev)
    ign_try_r = torch.ones((b_all,), dtype=torch.bool, device=dev)
    ign_timer = torch.zeros((b_all,), dtype=torch.int32, device=dev)

    oracle_obs_list: list[torch.Tensor] | None = [] if collect_oracle_obs else None
    oracle_slice = slice(8 * w_cnt, 9 * w_cnt)

    for tick_i in range(tot):
        obs_t = world.obs()
        obs_log = torch.empty_like(obs_t)
        obs_log.scatter_(1, world._sens_perm_l, obs_t)
        if oracle_obs_list is not None:
            oracle_obs_list.append(obs_log[oracle_slice])

        cap_hi = torch.where(
            m_nostop,
            torch.full_like(world.s1, 1.10),
            torch.where(m_cap85, torch.full_like(world.s1, 0.860), torch.full_like(world.s1, 0.585)),
        )
        cap_lo = cap_hi - 0.040
        sw_2 = want_s1 & ((world.s1 >= cap_hi) | (world.s2 < world.s1 - 0.10)) & (world.s2 < cap_hi)
        sw_1 = (~want_s1) & ((world.s2 >= cap_hi) | (world.s1 < world.s2 - 0.10)) & (world.s1 < cap_hi)
        want_s1 = torch.where(sw_2, False, torch.where(sw_1, True, want_s1))

        both_hi = (world.s1 >= cap_hi) & (world.s2 >= cap_hi)
        any_lo = (world.s1 < cap_lo) | (world.s2 < cap_lo)
        is_resting = torch.where(both_hi, True, torch.where(any_lo, False, is_resting))
        should_eat = torch.where(m_nostop, torch.ones_like(is_resting), ~is_resting)

        is_pos = big_batch.s0_val > 0.0
        eff_pos = torch.where(m_fixed, torch.ones_like(is_pos), is_pos)
        target_is_a = torch.where(eff_pos, want_s1, ~want_s1)

        inc_rot = m_ign_rot & ign_try_r
        tx_eat, ty_eat, rx_eat, ry_eat = _select_target_batched(
            world, target_is_a, include_rot_mask=inc_rot, avoid_other_mask=(~m_ign_rot)
        )
        tx_rest, ty_rest = _safe_rest_target_v6(world)
        tx = torch.where(should_eat, tx_eat, tx_rest)
        ty = torch.where(should_eat, ty_eat, ty_rest)
        rep_x = torch.where(should_eat, rx_eat, zeros_b)
        rep_y = torch.where(should_eat, ry_eat, zeros_b)

        u_fwd, u_yaw = _fish_2fin_pd_commands(world, tx, ty, rep_x, rep_y)
        eat_x, eat_y = world.eat_coords()
        min_d = torch.sqrt((eat_x[:, None] - world.cx) ** 2 + (eat_y[:, None] - world.cy) ** 2).min(dim=1).values
        resting_safe = (~should_eat) & (min_d >= V6_R_EAT + 0.02)
        u_fwd = torch.where(resting_safe, zeros_b, u_fwd)
        u_yaw = torch.where(resting_safe, zeros_b, u_yaw)

        o_sum = obs_log[:, 0:3] + obs_log[:, 3:6]
        u_fwd_any = 0.6 * (o_sum[:, 0] - 0.5 * (o_sum[:, 1] + o_sum[:, 2])) + 0.14
        u_yaw_any = 2.0 * (o_sum[:, 1] - o_sum[:, 2])
        u_fwd = torch.where(m_any, u_fwd_any, u_fwd)
        u_yaw = torch.where(m_any, u_yaw_any, u_yaw)

        if pre_rand_pd is not None and pre_rand_fin is not None:
            m_log = _commands_to_2fin_lif(u_fwd, u_yaw, rng_cpu, u_rand_override=pre_rand_pd[tick_i])
            u_rand_fin = pre_rand_fin[tick_i]
        else:
            m_log = _commands_to_2fin_lif(u_fwd, u_yaw, rng_cpu)
            u_rand_fin = torch.rand((b_all, V6_A_PORTS), generator=rng_cpu, device=dev)
        m_log = torch.where(m_still[:, None], torch.zeros_like(m_log), m_log)
        m_log = torch.where(m_rand[:, None], (u_rand_fin < 0.055).to(dtype=torch.float32), m_log)
        m_log = torch.where((use_veto_mask & (world.shadow == 1))[:, None], torch.zeros_like(m_log), m_log)

        m_phys = torch.empty_like(m_log)
        m_phys.scatter_(1, world._inv_mot_perm_l, m_log)
        _, info = world.step(m_phys)

        eating_r = info["u_rot"] > 0.01
        ign_timer = torch.where(eating_r, ign_timer + 1, (ign_timer - 1).clamp_min(0))
        ign_try_r = torch.where(ign_timer > 4, False, torch.where(ign_timer == 0, True, ign_try_r))

    t_f = float(tot)
    j_all = world.r_sum / t_f
    results: dict[str, dict[str, Any]] = {}
    for ci, ctrl in enumerate(V6_CONTROLLERS):
        sl = slice(ci * w_cnt, (ci + 1) * w_cnt)
        j_c = j_all[sl]
        pol_c = big_batch.s0_val[sl]
        pos_m = pol_c > 0.0
        neg_m = ~pos_m
        be = float(world.bloat_eat_events[sl].sum().item())
        bh = float(world.bloat_honest_events[sl].sum().item())
        tr = float(world.resp_cnt[sl].sum().item())
        ovr = float(world.good_rot_overlap_respawns[sl].sum().item())
        results[ctrl] = {
            "J_mean": float(j_c.mean().item()),
            "J_life": j_c.clone(),
            "pol_pos": float(j_c[pos_m].mean().item()) if bool(pos_m.any().item()) else float("nan"),
            "pol_neg": float(j_c[neg_m].mean().item()) if bool(neg_m.any().item()) else float("nan"),
            "in_band_1": float((world.in_band1_cnt[sl] / t_f).mean().item()),
            "in_band_2": float((world.in_band2_cnt[sl] / t_f).mean().item()),
            "u_rot_sum": float(world.u_rot_sum[sl].mean().item()),
            "bite_sum": float(world.bite_sum[sl].mean().item()),
            "p_pred_sum": float(world.p_pred_sum[sl].mean().item()),
            "bloat_eat_events": be,
            "bloat_honest_frac": (bh / be) if be > 0.0 else 1.0,
            "ov_tick_frac": float((world.good_rot_overlap_ticks[sl] / t_f).mean().item()),
            "ov_resp_frac": (ovr / tr) if tr > 0.0 else 0.0,
            "max_abs_p": float(world.max_abs_p[sl].max().item()),
        }
    obs_out = torch.stack(oracle_obs_list, dim=1) if oracle_obs_list is not None else None
    return results, obs_out


@torch.no_grad()
def run_pond_v6_controller(
    batch: PondV6CleanBatch | Sequence[int],
    controller: str | Callable[["PondWorldV6Clean", torch.Tensor, int], torch.Tensor],
    *,
    actuator: str = "lif",
    omit_sens: bool = False,
    omit_satiety: bool = False,
    omit_shadow: bool = False,
    omit_intero: bool = False,
    shuf_intero_trace: torch.Tensor | None = None,
    shuf_intero_perm: torch.Tensor | None = None,
    total_ticks: int | None = None,
    seed: int = 0,
    return_rew_trace: bool = False,
    return_intero_trace: bool = False,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Run a named V6 reference controller or custom callback on `PondV6CleanBatch`."""
    normalize_act_mode(actuator)
    pb_in = build_v6_pond_batch(batch, device=device) if not isinstance(batch, PondV6CleanBatch) else batch

    if callable(controller):
        world = PondWorldV6Clean(pb_in)
        return world.run_controller(
            controller,
            total_ticks=total_ticks,
            omit_sens=omit_sens,
            omit_satiety=omit_satiety,
            omit_shadow=omit_shadow,
            omit_intero=omit_intero,
            shuf_intero_trace=shuf_intero_trace,
            shuf_intero_perm=shuf_intero_perm,
            return_rew_trace=return_rew_trace,
            return_intero_trace=return_intero_trace,
        )

    ctrl = str(controller).strip().lower()
    if ctrl not in V6_CONTROLLERS:
        raise ValueError(f"Unknown controller={controller!r}; expected one of {V6_CONTROLLERS}")

    world = PondWorldV6Clean(pb_in)
    dev = world.device
    b_size = world.B
    tot = world.total_ticks if total_ticks is None else int(total_ticks)

    rng_cpu = torch.Generator(device="cpu").manual_seed(int(seed) * 1000003 + 42)
    pre_rand_ctrl: torch.Tensor | None = None
    if dev.type != "cpu" and ctrl != "still" and not omit_sens:
        pre_rand_ctrl = torch.stack(
            [torch.rand((b_size, V6_A_PORTS), generator=rng_cpu, dtype=torch.float32) for _ in range(tot)],
            dim=0,
        ).to(device=dev)
    zeros_b = torch.zeros((b_size,), dtype=torch.float32, device=dev)
    zeros_2 = torch.zeros((b_size, V6_A_PORTS), dtype=torch.float32, device=dev)

    rew_trace = torch.empty((b_size, tot), dtype=torch.float32, device=dev) if return_rew_trace else None
    intero_trace = torch.empty((b_size, tot, 4), dtype=torch.float32, device=dev) if return_intero_trace else None

    eff_shuf: torch.Tensor | None = None
    if shuf_intero_trace is not None:
        tr_c = shuf_intero_trace.to(device=dev, dtype=torch.float32)
        if tr_c.ndim == 2:
            tr_c = tr_c.unsqueeze(0).expand(b_size, tr_c.shape[0], 4)
        elif tr_c.shape[0] == 1 and b_size > 1:
            tr_c = tr_c.expand(b_size, tr_c.shape[1], 4)
        elif tr_c.shape[0] != b_size:
            tr_c = tr_c[torch.arange(b_size, device=dev) % tr_c.shape[0]]
        eff_shuf = apply_v6_shuf_intero_perm(tr_c, shuf_intero_perm) if shuf_intero_perm is not None else tr_c

    is_resting = torch.zeros((b_size,), dtype=torch.bool, device=dev)
    want_s1 = torch.ones((b_size,), dtype=torch.bool, device=dev)
    ign_try_r = torch.ones((b_size,), dtype=torch.bool, device=dev)
    ign_timer = torch.zeros((b_size,), dtype=torch.int32, device=dev)

    use_veto = ctrl not in ("still", "blind_rand", "chase_any", "chase_good_nostop", "chase_dual_avoid_rot_noveto")
    is_nostop = ctrl == "chase_good_nostop"
    is_cap85 = ctrl == "oracle_cap85"
    is_fixed = ctrl == "oracle_fixed_pol"
    is_ign_rot = ctrl == "chase_dual_ign_rot_veto"

    for t in range(tot):
        if intero_trace is not None:
            if omit_sens or omit_intero:
                intero_trace[:, t, :] = 0.0
            elif eff_shuf is not None:
                intero_trace[:, t, :] = eff_shuf[:, t, :]
            else:
                intero_trace[:, t, :] = world.raw_intero()

        shuf_val = eff_shuf[:, t, :] if eff_shuf is not None else None
        obs_t = world.obs(
            omit_sens=omit_sens,
            omit_satiety=omit_satiety,
            omit_shadow=omit_shadow,
            omit_intero=omit_intero,
            shuf_intero_val=shuf_val,
        )
        obs_log = torch.empty_like(obs_t)
        obs_log.scatter_(1, world._sens_perm_l, obs_t)

        if ctrl == "still" or omit_sens:
            m_log = zeros_2
        elif ctrl == "blind_rand":
            u_r = (
                pre_rand_ctrl[t]
                if pre_rand_ctrl is not None
                else torch.rand((b_size, V6_A_PORTS), generator=rng_cpu, device=dev)
            )
            m_log = (u_r < 0.055).to(dtype=torch.float32)
        elif ctrl == "chase_any":
            o_sum = obs_log[:, 0:3] + obs_log[:, 3:6]
            u_fwd = 0.6 * (o_sum[:, 0] - 0.5 * (o_sum[:, 1] + o_sum[:, 2])) + 0.14
            u_yaw = 2.0 * (o_sum[:, 1] - o_sum[:, 2])
            m_log = _commands_to_2fin_lif(
                u_fwd, u_yaw, rng_cpu, u_rand_override=(pre_rand_ctrl[t] if pre_rand_ctrl is not None else None)
            )
        else:
            if omit_satiety:
                should_eat = torch.ones((b_size,), dtype=torch.bool, device=dev)
            else:
                cap_hi_v = 1.10 if is_nostop else (0.860 if is_cap85 else 0.585)
                cap_lo_v = cap_hi_v - 0.040
                sw_2 = want_s1 & ((world.s1 >= cap_hi_v) | (world.s2 < world.s1 - 0.10)) & (world.s2 < cap_hi_v)
                sw_1 = (~want_s1) & ((world.s2 >= cap_hi_v) | (world.s1 < world.s2 - 0.10)) & (world.s1 < cap_hi_v)
                want_s1 = torch.where(sw_2, False, torch.where(sw_1, True, want_s1))
                both_hi = (world.s1 >= cap_hi_v) & (world.s2 >= cap_hi_v)
                any_lo = (world.s1 < cap_lo_v) | (world.s2 < cap_lo_v)
                is_resting = torch.where(both_hi, True, torch.where(any_lo, False, is_resting))
                should_eat = torch.ones_like(is_resting) if is_nostop else (~is_resting)

            is_pos = pb_in.s0_val > 0.0
            eff_pos = torch.ones_like(is_pos) if is_fixed else is_pos
            target_is_a = torch.where(eff_pos, want_s1, ~want_s1)
            inc_rot = ign_try_r if is_ign_rot else torch.zeros((b_size,), dtype=torch.bool, device=dev)
            avoid_oth = torch.full((b_size,), not is_ign_rot, dtype=torch.bool, device=dev)

            tx_eat, ty_eat, rx_eat, ry_eat = _select_target_batched(
                world, target_is_a, include_rot_mask=inc_rot, avoid_other_mask=avoid_oth
            )
            tx_rest, ty_rest = _safe_rest_target_v6(world)
            tx = torch.where(should_eat, tx_eat, tx_rest)
            ty = torch.where(should_eat, ty_eat, ty_rest)
            rep_x = torch.where(should_eat, rx_eat, zeros_b)
            rep_y = torch.where(should_eat, ry_eat, zeros_b)

            u_fwd, u_yaw = _fish_2fin_pd_commands(world, tx, ty, rep_x, rep_y)
            eat_x, eat_y = world.eat_coords()
            min_d = torch.sqrt((eat_x[:, None] - world.cx) ** 2 + (eat_y[:, None] - world.cy) ** 2).min(dim=1).values
            resting_safe = (~should_eat) & (min_d >= V6_R_EAT + 0.02)
            u_fwd = torch.where(resting_safe, zeros_b, u_fwd)
            u_yaw = torch.where(resting_safe, zeros_b, u_yaw)

            m_log = _commands_to_2fin_lif(
                u_fwd, u_yaw, rng_cpu, u_rand_override=(pre_rand_ctrl[t] if pre_rand_ctrl is not None else None)
            )
            if use_veto and (not omit_shadow):
                m_log = torch.where((obs_log[:, 12] > 0.5)[:, None], zeros_2, m_log)

        m_phys = torch.empty_like(m_log)
        m_phys.scatter_(1, world._inv_mot_perm_l, m_log)
        r_t, info = world.step(m_phys)
        if rew_trace is not None:
            rew_trace[:, t] = r_t

        if is_ign_rot:
            eating_r = info["u_rot"] > 0.01
            ign_timer = torch.where(eating_r, ign_timer + 1, (ign_timer - 1).clamp_min(0))
            ign_try_r = torch.where(ign_timer > 4, False, torch.where(ign_timer == 0, True, ign_try_r))

    out: dict[str, Any] = world.summary()
    if rew_trace is not None:
        out["rew_trace"] = rew_trace
    if intero_trace is not None:
        out["intero_trace"] = intero_trace
    return out


run_pond_controller = run_pond_v6_controller


def check_odor_and_overlap(batch: PondV6CleanBatch) -> dict[str, float]:
    """Verify 0% good-vs-rot initial feeding-circle overlap and measure A vs R odor contrast."""
    cx, cy, E = batch.init_cx, batch.init_cy, batch.init_E
    d2_gr = (cx[:, :4, None] - cx[:, None, 4:]) ** 2 + (cy[:, :4, None] - cy[:, None, 4:]) ** 2
    init_ov = float((d2_gr < (2.0 * V6_R_EAT) ** 2).any().item())
    min_gr_dist = math.sqrt(float(d2_gr.min().item()))
    res: dict[str, float] = {
        "init_good_rot_overlap_any": init_ov,
        "min_good_rot_dist": min_gr_dist,
    }
    for label, idx in (("at_A", 0), ("at_R", 4)):
        d2 = (cx[:, idx : idx + 1] - cx) ** 2 + (cy[:, idx : idx + 1] - cy) ** 2
        kern = E * torch.exp(-d2 / V6_TWO_SIGMA_ODOR_SQ_F32)
        o_r = kern[:, 4] + kern[:, 5]
        o_a = (kern[:, 0] + kern[:, 1]) + o_r
        o_b = (kern[:, 2] + kern[:, 3]) + o_r
        res[f"{label}_OA"] = float(o_a.mean().item())
        res[f"{label}_OB"] = float(o_b.mean().item())
    return res


def verify_v6_pond_baselines(
    device: torch.device | str = "cpu",
    *,
    world_seeds: Sequence[int] | None = None,
    total_ticks: int | None = None,
    verbose: bool = False,
) -> dict[str, Any]:
    """Verify `PondWorld-V6-Clean` physics, `0.0%` overlap, `dual_perm == 0.0`, bloat honesty, and 9-controller gradient."""
    dev = torch.device(device)
    seeds = list(EVAL_WORLD_SEEDS if world_seeds is None else world_seeds)
    tot = V6_T_TOTAL if total_ticks is None else int(total_ticks)
    pols = balanced_polarities(len(seeds))

    # 1. Verify 0 resamples on EVAL, DEV, VAL_DEV when using default seeds, plus 0% initial overlap on 100 random seeds
    _, eval_resamples = build_v6_pond_batch(EVAL_WORLD_SEEDS, total_ticks=tot, device="cpu", return_resample_counts=True)
    _, dev_resamples = build_v6_pond_batch(DEV_WORLD_SEEDS, total_ticks=tot, device="cpu", return_resample_counts=True)
    _, val_resamples = build_v6_pond_batch(VAL_DEV_SEEDS, total_ticks=tot, device="cpu", return_resample_counts=True)
    assert max(eval_resamples) == 0, f"EVAL seeds required resampling: {eval_resamples}"
    assert max(dev_resamples) == 0, f"DEV seeds required resampling: {dev_resamples}"
    assert max(val_resamples) == 0, f"VAL_DEV seeds required resampling: {val_resamples}"

    rand_batch, rand_resamples = build_v6_pond_batch(
        list(range(1, 101)), total_ticks=tot, device="cpu", return_resample_counts=True
    )
    rand_ov = check_odor_and_overlap(rand_batch)
    assert rand_ov["init_good_rot_overlap_any"] == 0.0, (
        f"100 random seeds produced initial good-vs-rot overlap: {rand_ov}"
    )
    assert rand_ov["min_good_rot_dist"] >= V6_SAFE_ROT_DIST - 1e-6

    # 2. Build target evaluation batch
    batch = build_v6_pond_batch(seeds, total_ticks=tot, polarities=pols, device=dev)
    odor_ov = check_odor_and_overlap(batch)
    assert odor_ov["init_good_rot_overlap_any"] == 0.0, f"Initial overlap detected: {odor_ov}"

    # 3. Dual port-permutation equivariance (17 sensory x 2 motor == 0.0 diff)
    tau_s = [(i * 5 + 3) % V6_P_SENS for i in range(V6_P_SENS)]
    tau_m = [1, 0]
    batch_perm = permute_v6_pond_ports(batch, tau_s, tau_m)
    dp_ticks = min(240, tot)
    res_orig = run_pond_v6_controller(batch, "oracle_full", total_ticks=dp_ticks, return_rew_trace=True)
    res_perm = run_pond_v6_controller(batch_perm, "oracle_full", total_ticks=dp_ticks, return_rew_trace=True)
    dual_perm_max_diff = float((res_orig["rew_trace"] - res_perm["rew_trace"]).abs().max().item())
    assert dual_perm_max_diff == 0.0, f"dual_perm_max_diff={dual_perm_max_diff} != 0.0"

    # 4. Run all 9 reference controllers
    res_9, _ = run_v6_reference_controllers(
        batch,
        alpha_eat=V6_ALPHA_EAT,
        c_rot=V6_C_ROT,
        c_pred=V6_C_PRED,
        seed=0,
        total_ticks=tot,
        collect_oracle_obs=False,
    )

    j_map = {ctrl: float(res_9[ctrl]["J_mean"]) for ctrl in V6_CONTROLLERS}
    # Strict 4-tier gradient: 1 < 2 < 3 < 4 < 6 < 7 < 5 < 8 < 9
    expected_chain = (
        "still",
        "blind_rand",
        "chase_any",
        "chase_good_nostop",
        "oracle_fixed_pol",
        "chase_dual_ign_rot_veto",
        "oracle_cap85",
        "chase_dual_avoid_rot_noveto",
        "oracle_full",
    )
    for lo_name, hi_name in zip(expected_chain[:-1], expected_chain[1:]):
        assert j_map[lo_name] < j_map[hi_name], (
            f"Controller ordering failed: {lo_name}={j_map[lo_name]:.5f} >= {hi_name}={j_map[hi_name]:.5f} | {j_map}"
        )

    for ctrl in V6_CONTROLLERS:
        bh = float(res_9[ctrl]["bloat_honest_frac"])
        assert bh == 1.0, f"{ctrl}: bloat_honest_frac={bh} != 1.0"
        assert float(res_9[ctrl]["max_abs_p"]) <= 1.0 + 1e-7

    assert float(res_9["oracle_full"]["ov_tick_frac"]) == 0.0, (
        f"oracle_full ov_tick_frac={res_9['oracle_full']['ov_tick_frac']} != 0.0"
    )
    assert float(res_9["oracle_full"]["ov_resp_frac"]) == 0.0, (
        f"oracle_full ov_resp_frac={res_9['oracle_full']['ov_resp_frac']} != 0.0"
    )

    if verbose:
        print(
            f"[pond_v6 baselines] {dev} T={tot} init_ov={odor_ov['init_good_rot_overlap_any']*100:.1f}% "
            f"dual_perm={dual_perm_max_diff:.1e}",
            flush=True,
        )
        for i, ctrl in enumerate(V6_CONTROLLERS, 1):
            rc = res_9[ctrl]
            print(
                f"  {i}. {ctrl:26s} J={rc['J_mean']:+.5f} (pol+={rc['pol_pos']:+.5f}, pol-={rc['pol_neg']:+.5f}) "
                f"u_rot={rc['u_rot_sum']:6.2f} bite={rc['bite_sum']:6.2f} "
                f"bloat_hon={rc['bloat_honest_frac']:.3f} ov_tick={rc['ov_tick_frac']*100:.2f}%",
                flush=True,
            )

    return {
        "passed": True,
        "world_id": V6_WORLD_ID,
        "device": str(dev),
        "seeds": seeds,
        "total_ticks": tot,
        "polarities_pos": sum(1 for p in pols if p > 0.0),
        "polarities_neg": sum(1 for p in pols if p < 0.0),
        "eval_resamples_max": max(eval_resamples),
        "dev_resamples_max": max(dev_resamples),
        "val_dev_resamples_max": max(val_resamples),
        "rand100_resamples_sum": sum(rand_resamples),
        "rand100_min_good_rot_dist": rand_ov["min_good_rot_dist"],
        "init_good_rot_overlap_any": odor_ov["init_good_rot_overlap_any"],
        "min_good_rot_dist": odor_ov["min_good_rot_dist"],
        "dual_perm_max_diff": dual_perm_max_diff,
        "bloat_honest_frac": 1.0,
        "oracle_full_ov_tick_frac": float(res_9["oracle_full"]["ov_tick_frac"]),
        "oracle_full_ov_resp_frac": float(res_9["oracle_full"]["ov_resp_frac"]),
        "controllers": {
            ctrl: {k: v for k, v in res_9[ctrl].items() if k != "J_life"}
            for ctrl in V6_CONTROLLERS
        },
        "j_means": {ctrl: round(j_map[ctrl], 6) for ctrl in V6_CONTROLLERS},
    }


# ---------------------------------------------------------------------------
# Zero-Spill NVRTC CUDA World Snippet & Argument Packer
# ---------------------------------------------------------------------------

def _extract_v6_const_tensors(pond_consts_tensors: Any) -> tuple[torch.Tensor, ...]:
    if isinstance(pond_consts_tensors, PondV6CleanBatch):
        return tuple(getattr(pond_consts_tensors, k) for k in V6_CONST_TENSOR_NAMES)
    if isinstance(pond_consts_tensors, Mapping):
        missing = [k for k in V6_CONST_TENSOR_NAMES if k not in pond_consts_tensors]
        if missing:
            raise KeyError(f"Missing PondV6 constant tensor keys: {missing}")
        return tuple(pond_consts_tensors[k] for k in V6_CONST_TENSOR_NAMES)
    if isinstance(pond_consts_tensors, (tuple, list)):
        if len(pond_consts_tensors) != len(V6_CONST_TENSOR_NAMES):
            raise ValueError(
                f"Expected {len(V6_CONST_TENSOR_NAMES)} PondV6 constant tensors, got {len(pond_consts_tensors)}"
            )
        return tuple(pond_consts_tensors)
    raise TypeError(
        "pond_consts_tensors must be PondV6CleanBatch, Mapping[str, Tensor], or 5-tuple of Tensors"
    )


def pack_cuda_args(
    pond_consts_tensors: Any,
    pond_pose_t: torch.Tensor,
    pond_blobs_t: torch.Tensor,
    pond_i32_t: torch.Tensor,
    pond_acc_t: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Pack and strictly validate all 9 `PondWorld-V6-Clean` CUDA kernel tensors in parameter order."""
    consts = _extract_v6_const_tensors(pond_consts_tensors)
    all_args = consts + (pond_pose_t, pond_blobs_t, pond_i32_t, pond_acc_t)
    assert len(all_args) == 9, f"Expected 9 PondV6 CUDA tensors, got {len(all_args)}"

    for idx, t in enumerate(all_args):
        assert isinstance(t, torch.Tensor), f"arg[{idx}] must be torch.Tensor, got {type(t)}"
        assert t.is_contiguous(), f"arg[{idx}] must be contiguous"

    dev = pond_pose_t.device
    for idx, t in enumerate(all_args):
        assert t.device == dev, f"arg[{idx}] device {t.device} != {dev}"

    b_pond = int(consts[0].shape[0])
    assert b_pond >= 1, f"B_pond must be >= 1, got {b_pond}"
    b_dyn = int(pond_pose_t.shape[0])

    const_specs = (
        (torch.float32, (b_pond,)),
        (torch.int32, (b_pond,)),
        (torch.int32, (b_pond,)),
        (torch.int32, (b_pond, V6_A_PORTS)),
        (torch.int32, (b_pond, V6_P_SENS)),
    )
    for idx, (tensor, (exp_dtype, exp_shape)) in enumerate(zip(consts, const_specs)):
        name = V6_CONST_TENSOR_NAMES[idx]
        assert tensor.dtype == exp_dtype, f"{name} dtype {tensor.dtype} != {exp_dtype}"
        assert tuple(tensor.shape) == exp_shape, f"{name} shape {tuple(tensor.shape)} != {exp_shape}"

    dyn_specs = (
        ("pond_pose_t", pond_pose_t, torch.float32, (b_dyn, 6)),
        ("pond_blobs_t", pond_blobs_t, torch.float32, (b_dyn, 18)),
        ("pond_i32_t", pond_i32_t, torch.int32, (b_dyn, 4)),
        ("pond_acc_t", pond_acc_t, torch.float32, (b_dyn, len(V6_CUDA_ACC_KEYS))),
    )
    for name, tensor, exp_dtype, exp_shape in dyn_specs:
        assert tensor.dtype == exp_dtype, f"{name} dtype {tensor.dtype} != {exp_dtype}"
        assert tuple(tensor.shape) == exp_shape, f"{name} shape {tuple(tensor.shape)} != {exp_shape}"

    return all_args


def get_v6_cuda_world_snippet(
    *,
    body_mode: int | str = V6_BODY_FISH,
    act_mode: int | str = V6_ACT_LIF,
    no_abl: bool = False,
) -> dict[str, Any]:
    """Return Zero-Spill NVRTC FP32 CUDA world snippet and metadata for `pond_v6`."""
    _, bm_id = normalize_body_mode(body_mode)
    _, am_id = normalize_act_mode(act_mode)
    na = 1 if bool(no_abl) else 0

    defines_cu = f"""
#ifndef P_DIM
#define P_DIM {V6_P_SENS}
#endif
#ifndef A_PORTS
#define A_PORTS {V6_A_PORTS}
#endif
#ifndef G_GLOB
#define G_GLOB 2
#endif
#ifndef N_BLOBS
#define N_BLOBS {V6_N_BLOBS}
#endif
#ifndef N_MID
#define N_MID 768
#endif
#ifndef BODY_FISH
#define BODY_FISH {V6_BODY_FISH}
#endif
#ifndef BODY_MODE
#define BODY_MODE {bm_id}
#endif
#ifndef ACT_LIF
#define ACT_LIF {V6_ACT_LIF}
#endif
#ifndef ACT_MODE
#define ACT_MODE {am_id}
#endif
#ifndef NO_ABL
#define NO_ABL {na}
#endif

#define V6_ABL_NO_PLAST            {V6_ABL_NO_PLAST}
#define V6_ABL_FREEZE_MID          {V6_ABL_FREEZE_MID}
#define V6_ABL_FREEZE_MID_PLAST    {V6_ABL_FREEZE_MID_PLAST}
#define V6_ABL_OMIT_SENS           {V6_ABL_OMIT_SENS}
#define V6_ABL_OMIT_SATIETY        {V6_ABL_OMIT_SATIETY}
#define V6_ABL_ZERO_H_MID          {V6_ABL_ZERO_H_MID}
#define V6_ABL_INHIB               {V6_ABL_INHIB}
#define V6_ABL_SHUF_INTERO         {V6_ABL_SHUF_INTERO}
#define V6_ABL_ZERO_GLOB           {V6_ABL_ZERO_GLOB}
#define V6_ABL_ZERO_LOC            {V6_ABL_ZERO_LOC}
#define V6_ABL_ZERO_HIDDEN         {V6_ABL_ZERO_HIDDEN}
#define V6_ABL_ZERO_HIDDEN_REGIONS {V6_ABL_ZERO_HIDDEN_REGIONS}
#define V6_ABL_OMIT_SHADOW         {V6_ABL_OMIT_SHADOW}
#define V6_ABL_ZERO_INTER_BUS      {V6_ABL_ZERO_INTER_BUS}

#define ABL_NO_PLAST               V6_ABL_NO_PLAST
#define ABL_FREEZE_MID_PLAST       V6_ABL_FREEZE_MID
#define ABL_OMIT_SENS              V6_ABL_OMIT_SENS
#define ABL_OMIT_SATIETY           V6_ABL_OMIT_SATIETY
#define ABL_ZERO_H_MID             V6_ABL_ZERO_H_MID
#define ABL_INHIB                  V6_ABL_INHIB
#define ABL_SHUF_INTERO            V6_ABL_SHUF_INTERO
#define ABL_ZERO_GLOB              V6_ABL_ZERO_GLOB
#define ABL_ZERO_LOC               V6_ABL_ZERO_LOC
#define ABL_ZERO_HIDDEN            V6_ABL_ZERO_HIDDEN
#define ABL_ZERO_HIDDEN_REGIONS    V6_ABL_ZERO_HIDDEN
#define ABL_OMIT_SHADOW            V6_ABL_OMIT_SHADOW
#define ABL_ZERO_INTER_BUS         V6_ABL_ZERO_INTER_BUS

#define V6_T_TOTAL                 {V6_T_TOTAL}
#define V6_ZERO_H_PERIOD           {V6_ZERO_H_PERIOD}
#define V6_R_HEAD                  0.15f
#define V6_R_EAT                   0.28f
#define V6_R_EAT_SQ_F              {repr(V6_R_EAT_SQ_F32)}f
#define V6_KAPPA_EAT               0.030f
#define V6_E_MIN                   0.15f
#define V6_SIGMA_ODOR              0.30f
#define V6_TWO_SIGMA_ODOR_SQ_F     {repr(V6_TWO_SIGMA_ODOR_SQ_F32)}f
#define V6_F_MAX                   0.0080f
#define V6_HALF_F_MAX_F            {repr(_HALF_F_MAX_F32)}f
#define V6_TAU_MAX                 0.055f
#define V6_GAMMA_PAR               0.12f
#define V6_GAMMA_PERP              0.48f
#define V6_GAMMA_OM                0.25f
#define V6_OM_GAMMA_PAR_F          {repr(_ONE_MINUS_GAMMA_PAR_F32)}f
#define V6_OM_GAMMA_PERP_F         {repr(_ONE_MINUS_GAMMA_PERP_F32)}f
#define V6_OM_GAMMA_OM_F           {repr(_ONE_MINUS_GAMMA_OM_F32)}f
#define V6_WALL_MARGIN             0.85f
#define V6_K_WALL                  0.25f
#define V6_BLOB_BOUND              0.74f
#define V6_BLOB_SPAN               1.48f
#define V6_RESPAWN_CANDS           16
#define V6_RESPAWN_BODY_DIST       0.75f
#define V6_RESPAWN_BLOB_DIST       0.65f
#define V6_SAFE_ROT_DIST_F         {repr(V6_SAFE_ROT_DIST_F32)}f
#define V6_SAFE_ROT_DIST_SQ_F      {repr(V6_SAFE_ROT_DIST_SQ_F32)}f

#define V6_S_INIT                  0.35f
#define V6_S_OPT                   0.55f
#define V6_K_SAT                   10.0f
#define V6_DELTA_BMR               0.0014f
#define V6_C_EFF_SAT               0.00045f
#define V6_ALPHA_EAT               0.032f
#define V6_C_ROT                   4.0f
#define V6_C_PRED                  2.5f
#define V6_BAND_LO_F               {repr(_BAND_LO_F32)}f
#define V6_BAND_HI_F               {repr(_BAND_HI_F32)}f
#define V6_SH_P_WARN_F             {repr(_SH_P_WARN_F32)}f
#define V6_SH_N_WARN               8
#define V6_SH_P_END_F              {repr(_SH_P_END_F32)}f

#define V6_PI_F                    {repr(_PI_F32)}f
#define V6_TWO_PI_F                {repr(_TWO_PI_F32)}f

#define POSE_DIM                   6
#define BLOBS_DIM                  18
#define I32_DIM                    4
#define POND_ACC_DIM               {len(V6_CUDA_ACC_KEYS)}
#ifndef TRAJ_PACK_DIM
#define TRAJ_PACK_DIM              30
#endif

#define EVO_WORLD_RO_PARAMS_DECL \\
    const float* __restrict__ g_s0_val, \\
    const int* __restrict__ g_world_seed, \\
    const int* __restrict__ g_shadow_seed, \\
    const int* __restrict__ g_inv_mot_perm, \\
    const int* __restrict__ g_sens_perm

#define EVO_WORLD_RO_ARGS_PASS \\
    g_s0_val, g_world_seed, g_shadow_seed, g_inv_mot_perm, g_sens_perm

#define EVO_WORLD_OUT_PARAMS_DECL \\
    float* __restrict__ g_pond_pose, \\
    float* __restrict__ g_pond_blobs, \\
    int* __restrict__ g_pond_i32, \\
    float* __restrict__ g_pond_acc

#define EVO_WORLD_OUT_ARGS_PASS \\
    g_pond_pose, g_pond_blobs, g_pond_i32, g_pond_acc

#define EVO_WORLD_KERNEL_PARAMS_DECL \\
    EVO_WORLD_RO_PARAMS_DECL, \\
    EVO_WORLD_OUT_PARAMS_DECL

#define EVO_WORLD_KERNEL_ARGS_PASS \\
    EVO_WORLD_RO_ARGS_PASS, \\
    EVO_WORLD_OUT_ARGS_PASS
"""

    helpers_cu = r"""
__device__ __forceinline__ float v6_splitmix32_u01(unsigned int seed, unsigned int& rng_cnt) {
    unsigned int c = rng_cnt;
    rng_cnt = c + 1u;
    unsigned int z = seed * 0x9E3779B9u + c * 0x7F4A7C15u;
    z = (z ^ (z >> 16)) * 0x85EBCA6Bu;
    z = (z ^ (z >> 13)) * 0xC2B2AE35u;
    z = z ^ (z >> 16);
    return (float)(z >> 8) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ void v6_sincos_pi(float x, float& s_out, float& c_out) {
    float qf = rintf(x * 0.63661977236758134308f);
    int q = (int)qf;
    float r = (x - qf * 1.57079637050628662109375f) - qf * (-4.37113900018624283e-8f);
    float r2 = r * r;
    float sr = r + (r * r2) * (-1.6666654611e-1f + r2 * (8.3321608736e-3f + r2 * (-1.9515295891e-4f)));
    float cr = (1.0f - 0.5f * r2) + (r2 * r2) * (4.166664568298827e-2f + r2 * (-1.388731625493765e-3f + r2 * 2.443315711809948e-5f));
    float s = (q & 1) ? cr : sr;
    float c = (q & 1) ? -sr : cr;
    if (q & 2) { s = -s; c = -c; }
    s_out = s;
    c_out = c;
}

struct PondSmem {
    float x, y, vx, vy, th, om;
    float s1, s2;
    float last_u1, last_u2, last_urot, last_bite;
    float cx[N_BLOBS];
    float cy[N_BLOBS];
    float E[N_BLOBS];
    int shadow;
    int shadow_tau;
    unsigned int rng_cnt;
    unsigned int shadow_rng_cnt;
    float s0_val;
    unsigned int world_seed;
    unsigned int shadow_seed;
    int inv_mot_perm[A_PORTS];
    int sens_perm[P_DIM];
#if ACT_MODE == ACT_LIF
    float lam_pre;
    float om_lam_pre;
#endif
    float sin_th_cur;
    float cos_th_cur;
    float r_true_cur;
    float e_eff_cur;
    float g1_cur;
    float g2_cur;
    float u_rot_cur;
    float bite_cur;
    float p_pred_cur;
    float eat_x_cur;
    float eat_y_cur;
    float r_sum;
    float u_rot_sum;
    float bite_sum;
    float p_pred_sum;
    float max_abs_p;
    float g1_sum;
    float g2_sum;
    float eff_sum;
    int in_band1_cnt;
    int in_band2_cnt;
    int resp_cnt;
    int good_rot_overlap_ticks;
    int good_rot_overlap_respawns;
    int bloat_eat_events;
    int bloat_honest_events;
    int shadow_ticks;
    int strike_ticks;
    int wall_cnt;
#if !NO_ABL
    float mot_max_abs[A_PORTS];
#endif
};

__device__ __forceinline__ void v6_pond_read_intero(
    int b,
    int t,
    int flags,
    int shuf_B,
    int shuf_t_base,
    int shuf_T,
    const float* __restrict__ shuf_intero_ext,
    const int* __restrict__ shuf_intero_perm,
    const PondSmem& sp,
    float& out0,
    float& out1,
    float& out2,
    float& out3
) {
#if NO_ABL
    (void)b;
    (void)t;
    (void)flags;
    (void)shuf_B;
    (void)shuf_t_base;
    (void)shuf_T;
    (void)shuf_intero_ext;
    (void)shuf_intero_perm;
    out0 = sp.last_u1;
    out1 = sp.last_u2;
    out2 = sp.last_urot;
    out3 = sp.last_bite;
#else
    if ((flags & V6_ABL_OMIT_SENS) != 0) {
        out0 = 0.0f;
        out1 = 0.0f;
        out2 = 0.0f;
        out3 = 0.0f;
    } else if (shuf_intero_ext != nullptr) {
        int sb = (shuf_B <= 1) ? 0 : (b % shuf_B);
        int t_rel = t - shuf_t_base;
        if (shuf_intero_perm != nullptr && (flags & V6_ABL_SHUF_INTERO) != 0) {
            t_rel = shuf_intero_perm[t_rel];
        }
        size_t off = ((size_t)sb * (size_t)shuf_T + (size_t)t_rel) * 4u;
        out0 = __ldg(&shuf_intero_ext[off + 0u]);
        out1 = __ldg(&shuf_intero_ext[off + 1u]);
        out2 = __ldg(&shuf_intero_ext[off + 2u]);
        out3 = __ldg(&shuf_intero_ext[off + 3u]);
    } else {
        out0 = sp.last_u1;
        out1 = sp.last_u2;
        out2 = sp.last_urot;
        out3 = sp.last_bite;
    }
#endif
}

__device__ __forceinline__ void v6_pond_obs(
    int b,
    int t,
    int flags,
    int shuf_B,
    int shuf_t_base,
    int shuf_T,
    const float* __restrict__ shuf_intero_ext,
    PondSmem& sp,
    float* s_xraw,
    float* s_h_dst,
    const int* __restrict__ shuf_intero_perm = nullptr
) {
#if !NO_ABL
    if ((flags & V6_ABL_OMIT_SENS) != 0) {
        for (int i = 0; i < P_DIM; ++i) {
            s_xraw[i] = 0.0f;
            s_h_dst[i] = 0.0f;
        }
        return;
    }
#endif
    float ca = 0.0f, sa = 0.0f;
    v6_sincos_pi(sp.th, sa, ca);
    sp.sin_th_cur = sa;
    sp.cos_th_cur = ca;

    float sx[3] = { ca, -sa, sa };
    float sy[3] = { sa, ca, -ca };
    for (int q = 0; q < 3; ++q) {
        float qx = sp.x + V6_R_HEAD * sx[q];
        float qy = sp.y + V6_R_HEAD * sy[q];
        float k[N_BLOBS];
        for (int m = 0; m < N_BLOBS; ++m) {
            float dx = qx - sp.cx[m];
            float dy = qy - sp.cy[m];
            float d2 = dx * dx + dy * dy;
            k[m] = sp.E[m] * expf(-d2 / V6_TWO_SIGMA_ODOR_SQ_F);
        }
        float o_r = k[4] + k[5];
        s_xraw[q] = (k[0] + k[1]) + o_r;
        s_xraw[3 + q] = (k[2] + k[3]) + o_r;
    }

#if NO_ABL
    s_xraw[6] = sp.s1;
    s_xraw[7] = sp.s2;
#else
    if ((flags & V6_ABL_OMIT_SATIETY) != 0) {
        s_xraw[6] = 0.0f;
        s_xraw[7] = 0.0f;
    } else {
        s_xraw[6] = sp.s1;
        s_xraw[7] = sp.s2;
    }
#endif

    v6_pond_read_intero(
        b, t, flags, shuf_B, shuf_t_base, shuf_T,
        shuf_intero_ext, shuf_intero_perm, sp,
        s_xraw[8], s_xraw[9], s_xraw[10], s_xraw[11]
    );

#if NO_ABL
    s_xraw[12] = (float)sp.shadow;
#else
    s_xraw[12] = ((flags & V6_ABL_OMIT_SHADOW) != 0) ? 0.0f : (float)sp.shadow;
#endif

    float fw_x = -V6_K_WALL * (fmaxf(0.0f, sp.x - V6_WALL_MARGIN) - fmaxf(0.0f, -V6_WALL_MARGIN - sp.x));
    float fw_y = -V6_K_WALL * (fmaxf(0.0f, sp.y - V6_WALL_MARGIN) - fmaxf(0.0f, -V6_WALL_MARGIN - sp.y));
    float f_fwd_w = fw_x * ca + fw_y * sa;
    float f_left_w = -fw_x * sa + fw_y * ca;
    s_xraw[13] = fmaxf(0.0f, f_fwd_w) + 0.0f;
    s_xraw[14] = fmaxf(0.0f, -f_fwd_w) + 0.0f;
    s_xraw[15] = fmaxf(0.0f, f_left_w) + 0.0f;
    s_xraw[16] = fmaxf(0.0f, -f_left_w) + 0.0f;

    for (int i = 0; i < P_DIM; ++i) {
        s_h_dst[i] = s_xraw[sp.sens_perm[i]];
    }
}

__device__ __forceinline__ void v6_pond_obs_warp(
    int lane,
    int b,
    int t,
    int flags,
    int shuf_B,
    int shuf_t_base,
    int shuf_T,
    const float* __restrict__ shuf_intero_ext,
    PondSmem& sp,
    float* s_xraw,
    float* s_h_dst,
    float* s_p_dst,
    const float* s_p_prev,
    const int* __restrict__ shuf_intero_perm = nullptr
) {
#if !NO_ABL
    if ((flags & V6_ABL_OMIT_SENS) != 0) {
        if (lane < P_DIM) {
            s_h_dst[lane] = 0.0f;
  #if ACT_MODE == ACT_LIF
            if (s_p_dst != nullptr && s_p_prev != nullptr) {
                s_p_dst[lane] = sp.om_lam_pre * s_p_prev[lane];
            }
  #endif
        }
        __syncwarp(0xFFFFFFFFu);
        return;
    }
#endif
#if ACT_MODE != ACT_LIF
    (void)s_p_dst;
    (void)s_p_prev;
#endif

    float px = 0.0f, py = 0.0f, ca = 0.0f, sa = 0.0f;
    if (lane == 0) {
        px = sp.x;
        py = sp.y;
        v6_sincos_pi(sp.th, sa, ca);
        sp.sin_th_cur = sa;
        sp.cos_th_cur = ca;
    }
    px = __shfl_sync(0xFFFFFFFFu, px, 0);
    py = __shfl_sync(0xFFFFFFFFu, py, 0);
    ca = __shfl_sync(0xFFFFFFFFu, ca, 0);
    sa = __shfl_sync(0xFFFFFFFFu, sa, 0);

    // Lanes 0..17 compute 3 probes x 6 blobs in exact PyTorch summation order: (k0+k1) + (k4+k5) and (k2+k3) + (k4+k5)
    float term = 0.0f;
    int q = lane / N_BLOBS;
    int m = lane - q * N_BLOBS;
    if (lane < 18) {
        float sx = (q == 0) ? ca : ((q == 1) ? -sa : sa);
        float sy = (q == 0) ? sa : ((q == 1) ? ca : -ca);
        float qx = px + V6_R_HEAD * sx;
        float qy = py + V6_R_HEAD * sy;
        float dx = qx - sp.cx[m];
        float dy = qy - sp.cy[m];
        float d2 = dx * dx + dy * dy;
        term = sp.E[m] * expf(-d2 / V6_TWO_SIGMA_ODOR_SQ_F);
    }
    float pair_sum = term + __shfl_down_sync(0xFFFFFFFFu, term, 1);
    float o_r_for_a = __shfl_down_sync(0xFFFFFFFFu, pair_sum, 4);
    float o_r_for_b = __shfl_down_sync(0xFFFFFFFFu, pair_sum, 2);
    if (lane < 18) {
        if (m == 0) s_xraw[q] = pair_sum + o_r_for_a;
        if (m == 2) s_xraw[3 + q] = pair_sum + o_r_for_b;
    }

    if (lane == 18) {
#if NO_ABL
        s_xraw[6] = sp.s1;
        s_xraw[7] = sp.s2;
#else
        if ((flags & V6_ABL_OMIT_SATIETY) != 0) {
            s_xraw[6] = 0.0f;
            s_xraw[7] = 0.0f;
        } else {
            s_xraw[6] = sp.s1;
            s_xraw[7] = sp.s2;
        }
#endif
    }

    if (lane == 19) {
        v6_pond_read_intero(
            b, t, flags, shuf_B, shuf_t_base, shuf_T,
            shuf_intero_ext, shuf_intero_perm, sp,
            s_xraw[8], s_xraw[9], s_xraw[10], s_xraw[11]
        );
    }

    if (lane == 20) {
#if NO_ABL
        s_xraw[12] = (float)sp.shadow;
#else
        s_xraw[12] = ((flags & V6_ABL_OMIT_SHADOW) != 0) ? 0.0f : (float)sp.shadow;
#endif
    }

    if (lane == 21) {
        float fw_x = -V6_K_WALL * (fmaxf(0.0f, px - V6_WALL_MARGIN) - fmaxf(0.0f, -V6_WALL_MARGIN - px));
        float fw_y = -V6_K_WALL * (fmaxf(0.0f, py - V6_WALL_MARGIN) - fmaxf(0.0f, -V6_WALL_MARGIN - py));
        float f_fwd_w = fw_x * ca + fw_y * sa;
        float f_left_w = -fw_x * sa + fw_y * ca;
        s_xraw[13] = fmaxf(0.0f, f_fwd_w) + 0.0f;
        s_xraw[14] = fmaxf(0.0f, -f_fwd_w) + 0.0f;
        s_xraw[15] = fmaxf(0.0f, f_left_w) + 0.0f;
        s_xraw[16] = fmaxf(0.0f, -f_left_w) + 0.0f;
    }
    __syncwarp(0xFFFFFFFFu);

    if (lane < P_DIM) {
        float sv = s_xraw[sp.sens_perm[lane]];
        s_h_dst[lane] = sv;
#if ACT_MODE == ACT_LIF
        if (s_p_dst != nullptr && s_p_prev != nullptr) {
            s_p_dst[lane] = sp.om_lam_pre * s_p_prev[lane] + sp.lam_pre * sv;
        }
#endif
    }
}

__device__ __forceinline__ void v6_pond_respawn_warp(
    int lane,
    PondSmem& sp,
    const float* s_u_m
) {
    bool is_blob = (lane < N_BLOBS);
    bool need_resp = false;
    float e_upd = 0.0f;
    if (is_blob) {
        float e_n = sp.E[lane] - V6_KAPPA_EAT * s_u_m[lane];
        if (e_n < V6_E_MIN) {
            need_resp = true;
            e_upd = 1.0f;
        } else {
            e_upd = e_n;
        }
    }
    unsigned int resp_mask = __ballot_sync(0xFFFFFFFFu, is_blob && need_resp);
    if (resp_mask == 0u) {
        if (is_blob) {
            sp.E[lane] = e_upd;
        }
        __syncwarp(0xFFFFFFFFu);
        return;
    }

    if (is_blob) {
        sp.E[lane] = e_upd;
    }
    if (lane == 0) {
        float ex = sp.eat_x_cur;
        float ey = sp.eat_y_cur;
        for (int m = 0; m < N_BLOBS; ++m) {
            if ((resp_mask & (1u << m)) == 0u) continue;
            sp.resp_cnt += 1;
            float chosen_x = -V6_BLOB_BOUND;
            float chosen_y = -V6_BLOB_BOUND;
            int best_opp_ok = -1;
            int best_oth_ok = -1;
            float best_margin = -1e9f;

            for (int cand = 0; cand < V6_RESPAWN_CANDS; ++cand) {
                float ux = v6_splitmix32_u01(sp.world_seed, sp.rng_cnt);
                float uy = v6_splitmix32_u01(sp.world_seed, sp.rng_cnt);
                float cand_x = -V6_BLOB_BOUND + V6_BLOB_SPAN * ux;
                float cand_y = -V6_BLOB_BOUND + V6_BLOB_SPAN * uy;

                float dx_s = cand_x - ex;
                float dy_s = cand_y - ey;
                float d_self = sqrtf(dx_s * dx_s + dy_s * dy_s);

                float min_other = 1e9f;
                float min_opp = 1e9f;
                for (int j = 0; j < N_BLOBS; ++j) {
                    if (j == m) continue;
                    float dx_j = cand_x - sp.cx[j];
                    float dy_j = cand_y - sp.cy[j];
                    float d_j = sqrtf(dx_j * dx_j + dy_j * dy_j);
                    if (d_j < min_other) min_other = d_j;
                    bool is_opp = (m < 4) ? (j >= 4) : (j < 4);
                    if (is_opp && d_j < min_opp) min_opp = d_j;
                }

                if (d_self >= V6_RESPAWN_BODY_DIST && min_other >= V6_RESPAWN_BLOB_DIST) {
                    chosen_x = cand_x;
                    chosen_y = cand_y;
                    break;
                }

                int opp_ok = (min_opp >= V6_SAFE_ROT_DIST_F) ? 1 : 0;
                int oth_ok = (min_other >= V6_SAFE_ROT_DIST_F) ? 1 : 0;
                float margin = fminf(d_self - V6_RESPAWN_BODY_DIST, min_other - V6_RESPAWN_BLOB_DIST);
                bool better = (cand == 0)
                    || (opp_ok > best_opp_ok)
                    || (opp_ok == best_opp_ok && oth_ok > best_oth_ok)
                    || (opp_ok == best_opp_ok && oth_ok == best_oth_ok && margin > best_margin);
                if (better) {
                    best_opp_ok = opp_ok;
                    best_oth_ok = oth_ok;
                    best_margin = margin;
                    chosen_x = cand_x;
                    chosen_y = cand_y;
                }
            }

            sp.cx[m] = chosen_x;
            sp.cy[m] = chosen_y;

            float min_opp_final = 1e9f;
            for (int j = 0; j < N_BLOBS; ++j) {
                bool is_opp = (m < 4) ? (j >= 4) : (j < 4);
                if (!is_opp) continue;
                float dx_j = chosen_x - sp.cx[j];
                float dy_j = chosen_y - sp.cy[j];
                float d_j = sqrtf(dx_j * dx_j + dy_j * dy_j);
                if (d_j < min_opp_final) min_opp_final = d_j;
            }
            if (min_opp_final < V6_SAFE_ROT_DIST_F) {
                sp.good_rot_overlap_respawns += 1;
            }
        }
    }
    __syncwarp(0xFFFFFFFFu);
}

__device__ __forceinline__ void v6_pond_step_core_warp(
    int lane,
    float m_phys_0,
    float m_phys_1,
    int flags,
    PondSmem& sp,
    float* s_xraw
) {
    float ex_b = 0.0f, ey_b = 0.0f;
    float m_L = 0.0f, m_R = 0.0f;

    if (lane == 0) {
        m_L = (sp.inv_mot_perm[0] == 0) ? m_phys_0 : m_phys_1;
        m_R = (sp.inv_mot_perm[1] == 0) ? m_phys_0 : m_phys_1;

        float px = sp.x;
        float py = sp.y;
        float vx = sp.vx;
        float vy = sp.vy;
        float th = sp.th;
        float om = sp.om;

        float fw_x = -V6_K_WALL * (fmaxf(0.0f, px - V6_WALL_MARGIN) - fmaxf(0.0f, -V6_WALL_MARGIN - px));
        float fw_y = -V6_K_WALL * (fmaxf(0.0f, py - V6_WALL_MARGIN) - fmaxf(0.0f, -V6_WALL_MARGIN - py));

        float st, ct;
#if NO_ABL
        st = sp.sin_th_cur;
        ct = sp.cos_th_cur;
#else
        if ((flags & V6_ABL_OMIT_SENS) == 0) {
            st = sp.sin_th_cur;
            ct = sp.cos_th_cur;
        } else {
            v6_sincos_pi(th, st, ct);
        }
#endif
        float v_par = vx * ct + vy * st;
        float v_perp = -vx * st + vy * ct;
        float f_fwd = V6_HALF_F_MAX_F * (m_L + m_R);
        float tau_yaw = V6_TAU_MAX * (m_R - m_L);
        float v_par_p = V6_OM_GAMMA_PAR_F * v_par + f_fwd;
        float v_perp_p = V6_OM_GAMMA_PERP_F * v_perp;
        float vx_new = (v_par_p * ct - v_perp_p * st) + fw_x;
        float vy_new = (v_par_p * st + v_perp_p * ct) + fw_y;
        float x_new = fminf(1.0f, fmaxf(-1.0f, px + vx_new));
        float y_new = fminf(1.0f, fmaxf(-1.0f, py + vy_new));
        float om_new = V6_OM_GAMMA_OM_F * om + tau_yaw;
        float th_raw = th + om_new;
        float th_a = th_raw + V6_PI_F;
        float th_rem = th_a - floorf(th_a / V6_TWO_PI_F) * V6_TWO_PI_F;
        float th_new = th_rem - V6_PI_F;
        if (th_new <= -V6_PI_F) {
            th_new = th_new + V6_TWO_PI_F;
        }

        sp.x = x_new;
        sp.y = y_new;
        sp.vx = vx_new;
        sp.vy = vy_new;
        sp.th = th_new;
        sp.om = om_new;

        float abs_p = fmaxf(fabsf(x_new), fabsf(y_new));
        if (abs_p > sp.max_abs_p) sp.max_abs_p = abs_p;
        if (abs_p > V6_WALL_MARGIN) sp.wall_cnt += 1;

        float st_new, ct_new;
        v6_sincos_pi(th_new, st_new, ct_new);
        ex_b = x_new + V6_R_HEAD * ct_new;
        ey_b = y_new + V6_R_HEAD * st_new;
        sp.eat_x_cur = ex_b;
        sp.eat_y_cur = ey_b;
        sp.e_eff_cur = m_L + m_R;
    }
    ex_b = __shfl_sync(0xFFFFFFFFu, ex_b, 0);
    ey_b = __shfl_sync(0xFFFFFFFFu, ey_b, 0);

    if (lane < N_BLOBS) {
        float dx_b = ex_b - sp.cx[lane];
        float dy_b = ey_b - sp.cy[lane];
        float d2_b = dx_b * dx_b + dy_b * dy_b;
        float q_b = fmaxf(0.0f, 1.0f - d2_b / V6_R_EAT_SQ_F);
        s_xraw[lane] = sp.E[lane] * (q_b * q_b);
    }
    __syncwarp(0xFFFFFFFFu);

    if (lane == 0) {
        float r_A = s_xraw[0] + s_xraw[1];
        float r_B = s_xraw[2] + s_xraw[3];
        float u_rot = s_xraw[4] + s_xraw[5];

        bool any_ov = false;
        for (int g = 0; g < 4; ++g) {
            for (int r = 4; r < 6; ++r) {
                float dx_o = sp.cx[g] - sp.cx[r];
                float dy_o = sp.cy[g] - sp.cy[r];
                float d2_o = dx_o * dx_o + dy_o * dy_o;
                if (d2_o < V6_SAFE_ROT_DIST_SQ_F) {
                    any_ov = true;
                }
            }
        }
        if (any_ov) sp.good_rot_overlap_ticks += 1;

        bool is_pos = (sp.s0_val > 0.0f);
        float g_1 = is_pos ? r_A : r_B;
        float g_2 = is_pos ? r_B : r_A;
        float E_t = sp.e_eff_cur;
        float burn_t = V6_DELTA_BMR + V6_C_EFF_SAT * E_t;

        float s1_pre = fmaxf(0.0f, sp.s1 - burn_t);
        float s2_pre = fmaxf(0.0f, sp.s2 - burn_t);
        float s1_raw = s1_pre + V6_ALPHA_EAT * g_1;
        float s2_raw = s2_pre + V6_ALPHA_EAT * g_2;

        float d1_pre = s1_pre - V6_S_OPT;
        float d2_pre = s2_pre - V6_S_OPT;
        float d1_raw = s1_raw - V6_S_OPT;
        float d2_raw = s2_raw - V6_S_OPT;
        float f1_pre = 1.0f - V6_K_SAT * (d1_pre * d1_pre);
        float f2_pre = 1.0f - V6_K_SAT * (d2_pre * d2_pre);
        float f1_raw = 1.0f - V6_K_SAT * (d1_raw * d1_raw);
        float f2_raw = 1.0f - V6_K_SAT * (d2_raw * d2_raw);

        bool b1 = (s1_pre > V6_S_OPT + 0.02f) && (g_1 > 1e-4f);
        bool b2 = (s2_pre > V6_S_OPT + 0.02f) && (g_2 > 1e-4f);
        if (b1) {
            sp.bloat_eat_events += 1;
            if (f1_raw < f1_pre) sp.bloat_honest_events += 1;
        }
        if (b2) {
            sp.bloat_eat_events += 1;
            if (f2_raw < f2_pre) sp.bloat_honest_events += 1;
        }

        float s1_nxt = fminf(1.0f, s1_raw);
        float s2_nxt = fminf(1.0f, s2_raw);
        sp.s1 = s1_nxt;
        sp.s2 = s2_nxt;

        bool is_sh = (sp.shadow == 1);
        float strike = (is_sh && (sp.shadow_tau >= V6_SH_N_WARN)) ? 1.0f : 0.0f;
        float p_pred = V6_C_PRED * strike * E_t;
        float bite = strike * 0.5f * E_t;

        if (is_sh) sp.shadow_ticks += 1;
        if (strike > 0.5f) sp.strike_ticks += 1;

        float u_sh = v6_splitmix32_u01(sp.shadow_seed, sp.shadow_rng_cnt);
        bool trig_on = (!is_sh) && (u_sh < V6_SH_P_WARN_F);
        bool in_warn = is_sh && (sp.shadow_tau < V6_SH_N_WARN);
        bool in_strike = is_sh && (sp.shadow_tau >= V6_SH_N_WARN);
        bool stay_strike = in_strike && (u_sh >= V6_SH_P_END_F);

        sp.shadow = (trig_on || in_warn || stay_strike) ? 1 : 0;
        sp.shadow_tau = (in_warn || stay_strike) ? (sp.shadow_tau + 1) : 0;

        float dH = 0.5f * (f1_raw + f2_raw) - V6_C_ROT * u_rot - p_pred;

        sp.last_u1 = g_1;
        sp.last_u2 = g_2;
        sp.last_urot = u_rot;
        sp.last_bite = bite;

        sp.r_true_cur = dH;
        sp.g1_cur = g_1;
        sp.g2_cur = g_2;
        sp.u_rot_cur = u_rot;
        sp.bite_cur = bite;
        sp.p_pred_cur = p_pred;

        sp.r_sum += dH;
        if (s1_nxt > V6_BAND_LO_F && s1_nxt < V6_BAND_HI_F) sp.in_band1_cnt += 1;
        if (s2_nxt > V6_BAND_LO_F && s2_nxt < V6_BAND_HI_F) sp.in_band2_cnt += 1;
        sp.u_rot_sum += u_rot;
        sp.bite_sum += bite;
        sp.p_pred_sum += p_pred;
        sp.g1_sum += g_1;
        sp.g2_sum += g_2;
        sp.eff_sum += E_t;
    }
}

__device__ __forceinline__ void v6_pond_record_intero(
    int b,
    int t,
    int t_rec_base,
    int rec_T,
    int flags,
    int shuf_B,
    int shuf_t_base,
    int shuf_T,
    const float* __restrict__ shuf_intero_ext,
    float* __restrict__ rec_intero,
    const PondSmem& sp,
    const int* __restrict__ shuf_intero_perm = nullptr
) {
#if !NO_ABL
    if (rec_intero != nullptr) {
        size_t dst_off = ((size_t)b * (size_t)rec_T + (size_t)(t - t_rec_base)) * 4u;
        v6_pond_read_intero(
            b, t, flags, shuf_B, shuf_t_base, shuf_T,
            shuf_intero_ext, shuf_intero_perm, sp,
            rec_intero[dst_off + 0u],
            rec_intero[dst_off + 1u],
            rec_intero[dst_off + 2u],
            rec_intero[dst_off + 3u]
        );
    }
#else
    (void)b;
    (void)t;
    (void)t_rec_base;
    (void)rec_T;
    (void)flags;
    (void)shuf_B;
    (void)shuf_t_base;
    (void)shuf_T;
    (void)shuf_intero_ext;
    (void)rec_intero;
    (void)sp;
    (void)shuf_intero_perm;
#endif
}

__device__ __forceinline__ void v6_pond_step(
    int lane,
    int b,
    int t,
    int t_rec_base,
    int rec_T,
    int flags,
    int shuf_B,
    int shuf_t_base,
    int shuf_T,
    const float* __restrict__ shuf_intero_ext,
    float* __restrict__ rec_intero,
    float* __restrict__ rec_rew,
    PondSmem& sp,
    float* s_xraw,
    float m_phys_0,
    float m_phys_1,
    const int* __restrict__ shuf_intero_perm = nullptr
) {
    if (lane == 0) {
        v6_pond_record_intero(
            b, t, t_rec_base, rec_T, flags,
            shuf_B, shuf_t_base, shuf_T,
            shuf_intero_ext, rec_intero, sp, shuf_intero_perm
        );
#if !NO_ABL
        float mp0 = fabsf(m_phys_0);
        float mp1 = fabsf(m_phys_1);
        if (mp0 > sp.mot_max_abs[0]) sp.mot_max_abs[0] = mp0;
        if (mp1 > sp.mot_max_abs[1]) sp.mot_max_abs[1] = mp1;
#endif
        v6_sincos_pi(sp.th, sp.sin_th_cur, sp.cos_th_cur);
    }
    v6_pond_step_core_warp(lane, m_phys_0, m_phys_1, flags, sp, s_xraw);
    if (lane == 0 && rec_rew != nullptr) {
        rec_rew[(size_t)b * (size_t)rec_T + (size_t)(t - t_rec_base)] = sp.r_true_cur;
    }
    __syncwarp(0xFFFFFFFFu);
    v6_pond_respawn_warp(lane, sp, s_xraw);
}

__device__ __forceinline__ void evo_world_init_smem(
    int b,
    int B_pond,
    PondSmem& sp,
    float* __restrict__ g_mot_max_abs,
    EVO_WORLD_KERNEL_PARAMS_DECL
) {
    int wp = (b < B_pond) ? b : (b % B_pond);
    sp.s0_val = __ldg(&g_s0_val[wp]);
    sp.world_seed = (unsigned int)__ldg(&g_world_seed[wp]);
    sp.shadow_seed = (unsigned int)__ldg(&g_shadow_seed[wp]);
    for (int a = 0; a < A_PORTS; ++a) {
        sp.inv_mot_perm[a] = __ldg(&g_inv_mot_perm[wp * A_PORTS + a]);
    }
    for (int s = 0; s < P_DIM; ++s) {
        sp.sens_perm[s] = __ldg(&g_sens_perm[wp * P_DIM + s]);
    }

    const float* bp = g_pond_pose + (size_t)b * 6u;
    sp.x = bp[0];
    sp.y = bp[1];
    sp.vx = bp[2];
    sp.vy = bp[3];
    sp.th = bp[4];
    sp.om = bp[5];

    const float* bb = g_pond_blobs + (size_t)b * 18u;
    for (int m = 0; m < N_BLOBS; ++m) {
        sp.cx[m] = bb[m];
        sp.cy[m] = bb[6 + m];
        sp.E[m] = bb[12 + m];
    }

    const int* bi = g_pond_i32 + (size_t)b * 4u;
    sp.rng_cnt = (unsigned int)bi[0];
    sp.shadow_rng_cnt = (unsigned int)bi[1];
    sp.shadow = bi[2];
    sp.shadow_tau = bi[3];

    const float* ba = g_pond_acc + (size_t)b * (size_t)POND_ACC_DIM;
    sp.r_sum = ba[0];
    sp.in_band1_cnt = (int)ba[1];
    sp.in_band2_cnt = (int)ba[2];
    sp.u_rot_sum = ba[3];
    sp.bite_sum = ba[4];
    sp.p_pred_sum = ba[5];
    sp.resp_cnt = (int)ba[6];
    sp.good_rot_overlap_ticks = (int)ba[7];
    sp.good_rot_overlap_respawns = (int)ba[8];
    sp.bloat_eat_events = (int)ba[9];
    sp.bloat_honest_events = (int)ba[10];
    sp.max_abs_p = ba[11];
    sp.g1_sum = ba[12];
    sp.g2_sum = ba[13];
    sp.eff_sum = ba[14];
    sp.shadow_ticks = (int)ba[15];
    sp.strike_ticks = (int)ba[16];
    sp.wall_cnt = (int)ba[17];
    sp.s1 = ba[18];
    sp.s2 = ba[19];
    sp.last_u1 = ba[20];
    sp.last_u2 = ba[21];
    sp.last_urot = ba[22];
    sp.last_bite = ba[23];

#if !NO_ABL
    if (g_mot_max_abs != nullptr) {
        for (int k = 0; k < A_PORTS; ++k) {
            sp.mot_max_abs[k] = g_mot_max_abs[b * A_PORTS + k];
        }
    } else {
        for (int k = 0; k < A_PORTS; ++k) {
            sp.mot_max_abs[k] = 0.0f;
        }
    }
#else
    (void)g_mot_max_abs;
#endif
}

__device__ __forceinline__ bool evo_world_zero_h_at_start(
    int wp,
    int flags,
    EVO_WORLD_RO_PARAMS_DECL
) {
    (void)wp;
    (void)flags;
    (void)g_s0_val;
    (void)g_world_seed;
    (void)g_shadow_seed;
    (void)g_inv_mot_perm;
    (void)g_sens_perm;
    return false;
}

__device__ __forceinline__ bool evo_world_zero_h_at_start(
    int wp,
    int flags,
    EVO_WORLD_KERNEL_PARAMS_DECL
) {
    (void)g_pond_pose;
    (void)g_pond_blobs;
    (void)g_pond_i32;
    (void)g_pond_acc;
    return evo_world_zero_h_at_start(wp, flags, EVO_WORLD_RO_ARGS_PASS);
}

__device__ __forceinline__ bool evo_world_zero_h_at_tick(
    int t,
    int flags,
    const PondSmem& sp
) {
    (void)sp;
#if NO_ABL
    (void)t;
    (void)flags;
    return false;
#else
    return ((flags & V6_ABL_ZERO_H_MID) != 0) && (t > 0) && ((t % V6_ZERO_H_PERIOD) == 0);
#endif
}

__device__ __forceinline__ void evo_world_write_obs_warp(
    int lane,
    int b,
    int t,
    int flags,
    int shuf_B,
    int shuf_t_base,
    int shuf_T,
    const float* __restrict__ shuf_intero_ext,
    PondSmem& sp,
    float* s_xraw,
    float* s_h_dst,
    float* s_p_dst,
    const float* s_p_prev,
    const int* __restrict__ shuf_intero_perm = nullptr
) {
    v6_pond_obs_warp(
        lane, b, t, flags, shuf_B, shuf_t_base, shuf_T,
        shuf_intero_ext, sp, s_xraw, s_h_dst, s_p_dst, s_p_prev, shuf_intero_perm
    );
}

__device__ __forceinline__ void evo_world_step_stage1_warp(
    int lane,
    int b,
    int t,
    int t_rec_base,
    int rec_T,
    int flags,
    int shuf_B,
    int shuf_t_base,
    int shuf_T,
    const float* __restrict__ shuf_intero_ext,
    float* __restrict__ rec_intero,
    PondSmem& sp,
    float* s_xraw,
    const float* s_h_nxt,
    const int* __restrict__ shuf_intero_perm = nullptr
) {
    float m_phys_0 = 0.0f;
    float m_phys_1 = 0.0f;
    if (lane == 0) {
        v6_pond_record_intero(
            b, t, t_rec_base, rec_T, flags,
            shuf_B, shuf_t_base, shuf_T,
            shuf_intero_ext, rec_intero, sp, shuf_intero_perm
        );
        m_phys_0 = s_h_nxt[P_DIM + N_MID + 0];
        m_phys_1 = s_h_nxt[P_DIM + N_MID + 1];
#if !NO_ABL
        float mp0 = fabsf(m_phys_0);
        float mp1 = fabsf(m_phys_1);
        if (mp0 > sp.mot_max_abs[0]) sp.mot_max_abs[0] = mp0;
        if (mp1 > sp.mot_max_abs[1]) sp.mot_max_abs[1] = mp1;
#endif
    }
    v6_pond_step_core_warp(lane, m_phys_0, m_phys_1, flags, sp, s_xraw);
}

__device__ __forceinline__ void evo_world_step_stage2_warp(
    int lane,
    int b,
    int t,
    int t_end,
    int t_rec_base,
    int rec_T,
    int t_traj_first,
    int traj_stride,
    int traj_S,
    int flags,
    int shuf_B,
    int shuf_t_base,
    int shuf_T,
    const float* __restrict__ shuf_intero_ext,
    float* __restrict__ rec_rew,
    float* __restrict__ traj_buf,
    PondSmem& sp,
    float* s_xraw,
    float* s_h_nxt,
    float* s_p_nxt,
    const float* s_p_cur,
    const int* __restrict__ shuf_intero_perm = nullptr
) {
    if (lane == 0 && rec_rew != nullptr) {
        rec_rew[(size_t)b * (size_t)rec_T + (size_t)(t - t_rec_base)] = sp.r_true_cur;
    }
    __syncwarp(0xFFFFFFFFu);

    v6_pond_respawn_warp(lane, sp, s_xraw);

    if (lane == 0 && traj_buf != nullptr && traj_stride > 0 && t >= t_traj_first && ((t - t_traj_first) % traj_stride) == 0) {
        int s_idx = (t - t_traj_first) / traj_stride;
        if (s_idx < traj_S) {
            float* dst = traj_buf + (((size_t)b * (size_t)traj_S + (size_t)s_idx) * (size_t)TRAJ_PACK_DIM);
            dst[0] = sp.x;
            dst[1] = sp.y;
            dst[2] = sp.th;
            for (int m = 0; m < N_BLOBS; ++m) {
                dst[3 + m] = sp.cx[m];
                dst[9 + m] = sp.cy[m];
                dst[15 + m] = sp.E[m];
            }
            dst[21] = (float)sp.shadow;
            dst[22] = (float)sp.shadow_tau;
            dst[23] = s_h_nxt[P_DIM + N_MID + sp.inv_mot_perm[0]];
            dst[24] = s_h_nxt[P_DIM + N_MID + sp.inv_mot_perm[1]];
            dst[25] = sp.r_true_cur;
            dst[26] = sp.s1;
            dst[27] = sp.s2;
            dst[28] = sp.u_rot_cur;
            dst[29] = sp.bite_cur;
        }
    }

    if (t + 1 < t_end) {
        v6_pond_obs_warp(
            lane, b, t + 1, flags, shuf_B, shuf_t_base, shuf_T,
            shuf_intero_ext, sp, s_xraw, s_h_nxt, s_p_nxt, s_p_cur, shuf_intero_perm
        );
    } else {
#if ACT_MODE == ACT_LIF
        if (lane < P_DIM && s_p_nxt != nullptr && s_p_cur != nullptr) {
            s_p_nxt[lane] = s_p_cur[lane];
        }
#else
        (void)s_p_nxt;
        (void)s_p_cur;
#endif
    }
}

__device__ __forceinline__ void evo_world_flush_smem(
    int b,
    PondSmem& sp,
    float* __restrict__ g_mot_max_abs,
    EVO_WORLD_OUT_PARAMS_DECL
) {
    float* bp = g_pond_pose + (size_t)b * 6u;
    bp[0] = sp.x;
    bp[1] = sp.y;
    bp[2] = sp.vx;
    bp[3] = sp.vy;
    bp[4] = sp.th;
    bp[5] = sp.om;

    float* bb = g_pond_blobs + (size_t)b * 18u;
    for (int m = 0; m < N_BLOBS; ++m) {
        bb[m] = sp.cx[m];
        bb[6 + m] = sp.cy[m];
        bb[12 + m] = sp.E[m];
    }

    int* bi = g_pond_i32 + (size_t)b * 4u;
    bi[0] = (int)sp.rng_cnt;
    bi[1] = (int)sp.shadow_rng_cnt;
    bi[2] = sp.shadow;
    bi[3] = sp.shadow_tau;

    float* ba = g_pond_acc + (size_t)b * (size_t)POND_ACC_DIM;
    ba[0] = sp.r_sum;
    ba[1] = (float)sp.in_band1_cnt;
    ba[2] = (float)sp.in_band2_cnt;
    ba[3] = sp.u_rot_sum;
    ba[4] = sp.bite_sum;
    ba[5] = sp.p_pred_sum;
    ba[6] = (float)sp.resp_cnt;
    ba[7] = (float)sp.good_rot_overlap_ticks;
    ba[8] = (float)sp.good_rot_overlap_respawns;
    ba[9] = (float)sp.bloat_eat_events;
    ba[10] = (float)sp.bloat_honest_events;
    ba[11] = sp.max_abs_p;
    ba[12] = sp.g1_sum;
    ba[13] = sp.g2_sum;
    ba[14] = sp.eff_sum;
    ba[15] = (float)sp.shadow_ticks;
    ba[16] = (float)sp.strike_ticks;
    ba[17] = (float)sp.wall_cnt;
    ba[18] = sp.s1;
    ba[19] = sp.s2;
    ba[20] = sp.last_u1;
    ba[21] = sp.last_u2;
    ba[22] = sp.last_urot;
    ba[23] = sp.last_bite;

#if !NO_ABL
    if (g_mot_max_abs != nullptr) {
        for (int k = 0; k < A_PORTS; ++k) {
            g_mot_max_abs[b * A_PORTS + k] = sp.mot_max_abs[k];
        }
    }
#else
    (void)g_mot_max_abs;
#endif
}

__device__ __forceinline__ void evo_world_flush_smem(
    int b,
    PondSmem& sp,
    float* __restrict__ g_mot_max_abs,
    EVO_WORLD_KERNEL_PARAMS_DECL
) {
    (void)g_s0_val;
    (void)g_world_seed;
    (void)g_shadow_seed;
    (void)g_inv_mot_perm;
    (void)g_sens_perm;
    evo_world_flush_smem(b, sp, g_mot_max_abs, EVO_WORLD_OUT_ARGS_PASS);
}
"""

    return {
        "world_id": V6_WORLD_ID,
        "kernel_tag_suffix": V6_WORLD_ID,
        "code": helpers_cu,
        "defines": defines_cu,
        "helpers_cu": helpers_cu,
        "defines_cu": defines_cu,
        "world_acc_dim": len(V6_CUDA_ACC_KEYS),
        "world_acc_keys": V6_CUDA_ACC_KEYS,
        "acc_keys": V6_CUDA_ACC_KEYS,
        "acc_defaults": dict(V6_CUDA_ACC_DEFAULTS),
        "state_spec": copy.deepcopy(V6_STATE_SPEC),
        "pose_dim": 6,
        "blobs_dim": 18,
        "i32_dim": 4,
        "traj_pack_dim": 30,
        "ablate_flags": dict(V6_ABLATE_FLAGS),
        "const_tensor_names": V6_CONST_TENSOR_NAMES,
        "pack_cuda_args": pack_cuda_args,
        "unpack_summary_from_acc": unpack_summary_from_acc,
    }


get_cuda_world_snippet = get_v6_cuda_world_snippet


# ---------------------------------------------------------------------------
# WorldSpec & WorldEntry Registration
# ---------------------------------------------------------------------------

WORLD_SPEC = WorldSpec(
    world_id=V6_WORLD_ID,
    display_name="PondWorld V6-Clean (17-Port Raw 2-Fin Dual-Nutrient Predator Pond)",
    world_kind="pond",
    n_sens_ports=V6_P_SENS,
    n_out_ports=V6_A_PORTS,
    provides_external_r_env=False,
    supported_bodies=("fish",),
    horizon_ticks=V6_T_TOTAL,
    has_cuda_snippet=True,
    description=(
        "V6-Clean fish-only 2D pond with symmetric 2-fin {0,1}^2 LIF actuators, "
        "single-layer soft wall + [-1,1] clamp, 6 blobs (2A+2B+2R) with 0% initial "
        "good/rot overlap and instant full-health safe_rot_fallback respawn, smooth "
        "unimodal dual-nutrient satiety, independent SplitMix32 predator shadow stream, "
        "17 raw non-negative sensory ports, and Zero-Spill NVRTC FP32 CUDA snippet."
    ),
)

WORLD_ENTRY = WorldEntry(
    spec=WORLD_SPEC,
    world_cls=PondWorldV6Clean,
    build_batch=build_v6_pond_batch,
    repeat_batch=repeat_v6_pond_batch,
    index_select_batch=index_select_v6_pond_batch,
    flip_polarity=flip_v6_pond_polarities,
    permute_ports=permute_v6_pond_ports,
    run_controller=run_pond_v6_controller,
    verify_baselines=verify_v6_pond_baselines,
    cuda_snippet_fn=get_v6_cuda_world_snippet,
)


__all__ = [
    "WORLD_SPEC",
    "WORLD_ENTRY",
    "V6_WORLD_ID",
    "V6_BODY_FISH",
    "V6_BODY_NAMES",
    "V6_BODY_MAP",
    "V6_ACT_LIF",
    "V6_ACTUATORS",
    "V6_ACT_MAP",
    "V6_P_SENS",
    "V6_A_PORTS",
    "V6_N_BLOBS",
    "V6_T_TOTAL",
    "V6_ZERO_H_PERIOD",
    "V6_R_HEAD",
    "V6_R_EAT",
    "V6_R_EAT_SQ_F32",
    "V6_KAPPA_EAT",
    "V6_E_MIN",
    "V6_SIGMA_ODOR",
    "V6_TWO_SIGMA_ODOR_SQ_F32",
    "V6_F_MAX",
    "V6_TAU_MAX",
    "V6_GAMMA_PAR",
    "V6_GAMMA_PERP",
    "V6_GAMMA_OM",
    "V6_WALL_MARGIN",
    "V6_K_WALL",
    "V6_INIT_R_MIN",
    "V6_INIT_R_MAX",
    "V6_INIT_ALPHA_JITTER",
    "V6_INIT_MAX_RESAMPLE",
    "V6_SAFE_ROT_DIST",
    "V6_SAFE_ROT_DIST_F32",
    "V6_SAFE_ROT_DIST_SQ_F32",
    "V6_BLOB_BOUND",
    "V6_RESPAWN_CANDS",
    "V6_RESPAWN_BODY_DIST",
    "V6_RESPAWN_BLOB_DIST",
    "V6_S_INIT",
    "V6_S_OPT",
    "V6_K_SAT",
    "V6_DELTA_BMR",
    "V6_C_EFF_SAT",
    "V6_ALPHA_EAT",
    "V6_C_ROT",
    "V6_C_PRED",
    "V6_BAND_LO",
    "V6_BAND_HI",
    "V6_SH_P_WARN",
    "V6_SH_N_WARN",
    "V6_SH_P_END",
    "EVAL_WORLD_SEEDS",
    "DEV_WORLD_SEEDS",
    "VAL_DEV_SEEDS",
    "V6_EVAL_WORLD_SEEDS",
    "V6_DEV_WORLD_SEEDS",
    "V6_VAL_DEV_SEEDS",
    "V6_PORT_NAMES",
    "V6_CONTROLLERS",
    "V6_ACCUM_KEYS",
    "V6_CUDA_ACC_KEYS",
    "V6_CUDA_ACC_DEFAULTS",
    "V6_ABL_NO_PLAST",
    "V6_ABL_FREEZE_MID",
    "V6_ABL_FREEZE_MID_PLAST",
    "V6_ABL_OMIT_SENS",
    "V6_ABL_OMIT_SATIETY",
    "V6_ABL_ZERO_H_MID",
    "V6_ABL_INHIB",
    "V6_ABL_SHUF_INTERO",
    "V6_ABL_ZERO_GLOB",
    "V6_ABL_ZERO_LOC",
    "V6_ABL_ZERO_HIDDEN",
    "V6_ABL_ZERO_HIDDEN_REGIONS",
    "V6_ABL_OMIT_SHADOW",
    "V6_ABL_ZERO_INTER_BUS",
    "V6_ABLATE_FLAGS",
    "V6_CONST_TENSOR_NAMES",
    "V6_STATE_SPEC",
    "PondV6CleanBatch",
    "PondV6Batch",
    "PondBatch",
    "PondWorldV6Clean",
    "PondWorldV6",
    "PondWorld",
    "normalize_body_mode",
    "normalize_act_mode",
    "balanced_polarities",
    "f_sat_v6",
    "splitmix32_hash_u32",
    "splitmix32_step_u32",
    "splitmix32_step_batch_u32",
    "build_v6_pond_batch",
    "repeat_v6_pond_batch",
    "index_select_v6_pond_batch",
    "flip_v6_pond_polarities",
    "flip_v6_pond_polarity",
    "permute_v6_pond_ports",
    "build_v6_shuf_intero_perm",
    "apply_v6_shuf_intero_perm",
    "unpack_summary_from_acc",
    "run_v6_reference_controllers",
    "run_pond_v6_controller",
    "run_pond_controller",
    "check_odor_and_overlap",
    "verify_v6_pond_baselines",
    "pack_cuda_args",
    "get_v6_cuda_world_snippet",
    "get_cuda_world_snippet",
]
