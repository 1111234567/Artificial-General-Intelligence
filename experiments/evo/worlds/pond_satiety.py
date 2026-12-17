"""PondWorld-V5.2 (`pond_satiety`): Pure-FP32 2-Variable Satiety-Health Pond & Warp-25 CUDA Snippet.

Clean first-principles 2-variable physiological redesign (`s` satiety + `H` health) built on
`experiments.evo.worlds.pond_base`, preserving bit-exact IEEE-754 FP32 rigid-body fish physics,
SplitMix32 16-candidate respawn, zero fog (`v_fog === 1.0`), continuous multi-flip waveform
`u_flip_v52(t)` (1800-tick flips with symmetric 30-tick cosine across `T=7200` and `T=14400`),
pure instantaneous Zone-4 eating feedback (`g_good` / `g_bad`, strictly 0 when not eating and
100% bloat-honest), and a stitched Warp-25 CUDA world snippet.
"""

from __future__ import annotations

from collections.abc import Mapping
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
_wrap_pi_tensor = pb._wrap_pi_tensor
_validate_bijection = pb._validate_bijection
balanced_polarities = pb.balanced_polarities
splitmix32_hash_u32 = pb.splitmix32_hash_u32
splitmix32_step_u32 = pb.splitmix32_step_u32
splitmix32_step_batch_u32 = pb.splitmix32_step_batch_u32

# ---------------------------------------------------------------------------
# Locked PondWorld-V5.2 Constants
# ---------------------------------------------------------------------------

V52_WORLD_ID: str = "pond_satiety"
V52_BODY_FISH: int = pb.POND_BODY_FISH
V52_BODY_NAMES: tuple[str, ...] = ("fish",)
V52_BODY_MAP: dict[str, int] = {"fish": V52_BODY_FISH}

V52_P_SENS: int = 20
V52_A_PORTS: int = pb.POND_A_PORTS
V52_N_BLOBS: int = pb.POND_N_BLOBS
V52_N_BLOBS_PER_CLASS: int = pb.POND_N_BLOBS_PER_CLASS
V52_T_TOTAL: int = pb.POND_T_TOTAL
V52_FLIP_PERIOD: int = 1800
V52_FLIP_CYCLE: int = 3600
V52_FLIP_HALF: int = 15
V52_ZERO_H_PERIOD: int = 600

V52_R_MOUTH_FISH: float = pb.POND_R_MOUTH_FISH
V52_R_EAT: float = pb.POND_R_EAT
V52_KAPPA_EAT: float = pb.POND_KAPPA_EAT
V52_E_MIN: float = pb.POND_E_MIN
V52_GROW_STEP: float = pb.POND_GROW_STEP
V52_F_MAX: float = pb.POND_F_MAX
V52_TAU_MAX: float = pb.POND_TAU_MAX
V52_GAMMA_PAR: float = pb.POND_GAMMA_PAR
V52_GAMMA_PERP: float = pb.POND_GAMMA_PERP
V52_GAMMA_OM: float = pb.POND_GAMMA_OM
V52_WALL_MARGIN: float = pb.POND_WALL_MARGIN
V52_K_WALL: float = pb.POND_K_WALL
V52_R_ANT: float = pb.POND_R_ANT
V52_SIGMA_ODOR: float = pb.POND_SIGMA_ODOR
V52_KAPPA_ODOR: float = pb.POND_KAPPA_ODOR
V52_SIGMA_WALL: float = pb.POND_SIGMA_WALL

V52_BLOB_BOUND: float = pb.POND_BLOB_BOUND
V52_INIT_R_MIN: float = 0.64
V52_INIT_R_MAX: float = 0.74
V52_INIT_ALPHA_JITTER: float = pb.POND_INIT_ALPHA_JITTER
V52_RESPAWN_CANDS: int = pb.POND_RESPAWN_CANDS
V52_RESPAWN_BODY_DIST: float = pb.POND_RESPAWN_BODY_DIST
V52_RESPAWN_BLOB_DIST: float = pb.POND_RESPAWN_BLOB_DIST
V52_WALL_HARD_BOUNCE: float = pb.POND_WALL_HARD_BOUNCE
V52_RAY_EPS: float = pb.POND_RAY_EPS
V52_RAY_INF: float = pb.POND_RAY_INF

V52_R_EAT_SQ_F32: float = pb.POND_R_EAT_SQ_F32
V52_TWO_SIGMA_ODOR_SQ_F32: float = pb.POND_TWO_SIGMA_ODOR_SQ_F32
V52_TWO_SIGMA_WALL_SQ_F32: float = pb.POND_TWO_SIGMA_WALL_SQ_F32

# Exact 2-variable physiological constants
V52_S_INIT: float = 0.35
V52_DELTA_BMR: float = 0.0025
V52_C_EFF_SAT: float = 0.0008
V52_ALPHA_EAT: float = 0.018
V52_S_OPT: float = 0.50
V52_K_LO: float = 10.0
V52_K_HI: float = 6.5
V52_C_POIS: float = 4.0
V52_H_SCALE: float = 0.10
V52_K_INTERO: float = 5.0
V52_S_BAND_LO: float = 0.50 - math.sqrt(1.0 / 10.0)
V52_S_BAND_HI: float = 0.50 + math.sqrt(1.0 / 6.5)

_S_BAND_LO_F32: float = _f32(V52_S_BAND_LO)
_S_BAND_HI_F32: float = _f32(V52_S_BAND_HI)

EVAL_WORLD_SEEDS: tuple[int, ...] = pb.POND_EVAL_WORLD_SEEDS
VAL_DEV_SEEDS: tuple[int, ...] = pb.POND_VAL_DEV_SEEDS
V52_EVAL_WORLD_SEEDS: tuple[int, ...] = pb.POND_EVAL_WORLD_SEEDS
V52_VAL_DEV_SEEDS: tuple[int, ...] = pb.POND_VAL_DEV_SEEDS

V52_CONTROLLERS: tuple[str, ...] = (
    "still",
    "blind_rand",
    "blind_sat",
    "chase_odor_a",
    "chase_any",
    "chase_food_fixed",
    "chase_food_no_stop",
    "oracle_cap85",
    "oracle_satiety",
)
V52_ACTUATORS: tuple[str, ...] = ("postanh", "lif")

V52_ACCUM_KEYS: tuple[str, ...] = (
    "r_sum",
    "s0_sum",
    "s1_sum",
    "s2_sum",
    "s3_sum",
    "flip_sum",
    "s_sum",
    "in_band_cnt",
    "bloat_cnt",
    "starve_cnt",
    "food_eat_sum",
    "poison_eat_sum",
    "food_sum",
    "pois_sum",
    "eff_sum",
    "wall_cnt",
    "resp_cnt",
    "speed_sum",
    "max_abs_p",
    "mot_sat_cnt",
    "s0_cnt",
    "s1_cnt",
    "s2_cnt",
    "s3_cnt",
    "flip_cnt",
)

V52_CUDA_ACC_KEYS: tuple[str, ...] = V52_ACCUM_KEYS + (
    "s",
    "last_good",
    "last_bad",
)

V52_CUDA_ACC_DEFAULTS: dict[str, float] = {
    "s": V52_S_INIT,
}

V52_ABL_NO_PLAST: int = 1 << 0
V52_ABL_FREEZE_MID: int = 1 << 1
V52_ABL_OMIT_SENS: int = 1 << 2
V52_ABL_OMIT_SATIETY: int = 1 << 3
V52_ABL_OMIT_CTX: int = V52_ABL_OMIT_SATIETY
V52_ABL_ZERO_H_MID: int = 1 << 4
V52_ABL_NO_REWIRE: int = 1 << 5
V52_ABL_INHIB: int = 1 << 6
V52_ABL_OMIT_INTERO: int = 1 << 7
V52_ABL_ZERO_GLOB: int = 1 << 8
V52_ABL_ZERO_SEMI: int = 1 << 9
V52_ABL_OMIT_BODY: int = 1 << 10
V52_ABL_FREEZE_MID_PLAST: int = V52_ABL_FREEZE_MID

V52_ABLATE_FLAGS: dict[str, int] = {
    "no_plast": V52_ABL_NO_PLAST,
    "freeze_mid_plast": V52_ABL_FREEZE_MID_PLAST,
    "omit_sens": V52_ABL_OMIT_SENS,
    "omit_satiety": V52_ABL_OMIT_SATIETY,
    "omit_ctx": V52_ABL_OMIT_CTX,
    "zero_h_mid": V52_ABL_ZERO_H_MID,
    "no_rewire": V52_ABL_NO_REWIRE,
    "ablate_inhib": V52_ABL_INHIB,
    "omit_intero": V52_ABL_OMIT_INTERO,
    "zero_glob": V52_ABL_ZERO_GLOB,
    "zero_semi": V52_ABL_ZERO_SEMI,
    "omit_body": V52_ABL_OMIT_BODY,
}

V52_CONST_TENSOR_NAMES: tuple[str, ...] = (
    "s0_val",
    "world_seed",
    "inv_mot_perm",
    "sens_perm",
)


def normalize_body_mode(body_mode: int | str = V52_BODY_FISH) -> tuple[str, int]:
    """Validate and normalize V5.2 body mode (fish-only: `1` / `'fish'`)."""
    if isinstance(body_mode, int) and not isinstance(body_mode, bool):
        if body_mode != V52_BODY_FISH:
            raise ValueError(f"PondWorld-V5.2 is fish-only (body_mode={V52_BODY_FISH}), got {body_mode}")
        return "fish", V52_BODY_FISH
    key = str(body_mode).strip().lower()
    if key != "fish":
        raise ValueError(f"PondWorld-V5.2 is fish-only ('fish'), got {body_mode!r}")
    return "fish", V52_BODY_FISH


def _u_flip_v52_scalar(t: int) -> float:
    """Evaluate exact FP32 `u_flip_v52(t)` with symmetric 30-tick cosines at `1800, 3600, 5400, 7200, ...`."""
    ti = int(t)
    if ti < V52_FLIP_HALF:
        return 1.0
    tm = ti % V52_FLIP_CYCLE
    if tm < V52_FLIP_HALF:
        return _f32(-math.cos(math.pi * (float(tm + V52_FLIP_HALF) + 0.5) / float(2 * V52_FLIP_HALF)))
    if tm < V52_FLIP_PERIOD - V52_FLIP_HALF:
        return 1.0
    if tm < V52_FLIP_PERIOD + V52_FLIP_HALF:
        return _f32(math.cos(math.pi * (float(tm - (V52_FLIP_PERIOD - V52_FLIP_HALF)) + 0.5) / float(2 * V52_FLIP_HALF)))
    if tm < V52_FLIP_CYCLE - V52_FLIP_HALF:
        return -1.0
    return _f32(-math.cos(math.pi * (float(tm - (V52_FLIP_CYCLE - V52_FLIP_HALF)) + 0.5) / float(2 * V52_FLIP_HALF)))


def _build_u_flip_luts() -> tuple[list[float], list[float]]:
    """Precompute FP32 LUTs for `t in 0..7199` and periodic `t >= 15` (`tm in 0..3599`)."""
    lut_7200 = [_u_flip_v52_scalar(t) for t in range(V52_T_TOTAL)]
    lut_cycle = [_u_flip_v52_scalar(t + V52_FLIP_CYCLE) for t in range(V52_FLIP_CYCLE)]
    return lut_7200, lut_cycle


_U_FLIP_LUT_PY, _U_FLIP_CYCLE_LUT_PY = _build_u_flip_luts()


def u_flip_v52(t: int | torch.Tensor) -> float | torch.Tensor:
    """Continuous multi-flip waveform (1800-tick flips, symmetric 30-tick cosine at `1800*k`)."""
    if isinstance(t, torch.Tensor):
        t_i = t.to(dtype=torch.int64)
        tm = torch.remainder(t_i, V52_FLIP_CYCLE)
        out = torch.ones(t_i.shape, dtype=torch.float32, device=t.device)
        m_wrap_hi = (t_i >= V52_FLIP_HALF) & (tm < V52_FLIP_HALF)
        if bool(m_wrap_hi.any().item()):
            ang = (_PI_F32 * ((tm[m_wrap_hi] + V52_FLIP_HALF).to(dtype=torch.float32) + 0.5)) / 30.0
            out[m_wrap_hi] = -torch.cos(ang)
        m_down = (tm >= (V52_FLIP_PERIOD - V52_FLIP_HALF)) & (tm < (V52_FLIP_PERIOD + V52_FLIP_HALF))
        if bool(m_down.any().item()):
            ang = (_PI_F32 * ((tm[m_down] - (V52_FLIP_PERIOD - V52_FLIP_HALF)).to(dtype=torch.float32) + 0.5)) / 30.0
            out[m_down] = torch.cos(ang)
        m_neg = (tm >= (V52_FLIP_PERIOD + V52_FLIP_HALF)) & (tm < (V52_FLIP_CYCLE - V52_FLIP_HALF))
        out = torch.where(m_neg, torch.full_like(out, -1.0), out)
        m_up = tm >= (V52_FLIP_CYCLE - V52_FLIP_HALF)
        if bool(m_up.any().item()):
            ang = (_PI_F32 * ((tm[m_up] - (V52_FLIP_CYCLE - V52_FLIP_HALF)).to(dtype=torch.float32) + 0.5)) / 30.0
            out[m_up] = -torch.cos(ang)
        return out

    ti = int(t)
    if ti < V52_T_TOTAL:
        return float(_U_FLIP_LUT_PY[ti]) if ti >= 0 else _u_flip_v52_scalar(ti)
    return float(_U_FLIP_CYCLE_LUT_PY[ti % V52_FLIP_CYCLE])


u_season_v52 = u_flip_v52


def v_fog_v52(t: int | torch.Tensor) -> float | torch.Tensor:
    """V5.2 has zero periodic fog (`v_fog === 1.0`)."""
    if isinstance(t, torch.Tensor):
        return torch.ones(t.shape, dtype=torch.float32, device=t.device)
    return 1.0


def f_sat_v52(sv: float | torch.Tensor, ovf: float | torch.Tensor = 0.0) -> float | torch.Tensor:
    """Smooth unimodal health rate `1 - k(s)(s - 0.5)^2 - K_HI * ovf`."""
    if isinstance(sv, torch.Tensor) or isinstance(ovf, torch.Tensor):
        sv_t = sv if isinstance(sv, torch.Tensor) else torch.as_tensor(sv, dtype=torch.float32, device=ovf.device)
        diff = sv_t - V52_S_OPT
        k_side = torch.where(sv_t <= V52_S_OPT, V52_K_LO, V52_K_HI)
        return (1.0 - k_side * (diff * diff)) - V52_K_HI * ovf
    sv_f = float(sv)
    diff_f = sv_f - V52_S_OPT
    k_f = V52_K_LO if sv_f <= V52_S_OPT else V52_K_HI
    return (1.0 - k_f * (diff_f * diff_f)) - V52_K_HI * float(ovf)


# ---------------------------------------------------------------------------
# PondV52Batch Dataclass & Deterministic Batch Builders / Transforms
# ---------------------------------------------------------------------------

@dataclass
class PondV52Batch:
    """Contiguous GPU/CPU batch descriptor for `B` independent `PondWorldV52` instances."""

    body_mode: int
    total_ticks: int
    init_cx: torch.Tensor
    init_cy: torch.Tensor
    init_E: torch.Tensor
    init_theta: torch.Tensor
    s0_val: torch.Tensor
    world_seed: torch.Tensor
    inv_mot_perm: torch.Tensor
    sens_perm: torch.Tensor
    world_id: str = V52_WORLD_ID

    @property
    def batch_size(self) -> int:
        return int(self.s0_val.shape[0])

    @property
    def device(self) -> torch.device:
        return self.s0_val.device

    def to(self, device: torch.device | str) -> "PondV52Batch":
        dev = torch.device(device)
        return PondV52Batch(
            body_mode=int(self.body_mode),
            total_ticks=int(self.total_ticks),
            init_cx=self.init_cx.to(device=dev, dtype=torch.float32).contiguous(),
            init_cy=self.init_cy.to(device=dev, dtype=torch.float32).contiguous(),
            init_E=self.init_E.to(device=dev, dtype=torch.float32).contiguous(),
            init_theta=self.init_theta.to(device=dev, dtype=torch.float32).contiguous(),
            s0_val=self.s0_val.to(device=dev, dtype=torch.float32).contiguous(),
            world_seed=self.world_seed.to(device=dev, dtype=torch.int32).contiguous(),
            inv_mot_perm=self.inv_mot_perm.to(device=dev, dtype=torch.int32).contiguous(),
            sens_perm=self.sens_perm.to(device=dev, dtype=torch.int32).contiguous(),
            world_id=str(self.world_id),
        )

    def clone(self) -> "PondV52Batch":
        return PondV52Batch(
            body_mode=int(self.body_mode),
            total_ticks=int(self.total_ticks),
            init_cx=self.init_cx.clone().contiguous(),
            init_cy=self.init_cy.clone().contiguous(),
            init_E=self.init_E.clone().contiguous(),
            init_theta=self.init_theta.clone().contiguous(),
            s0_val=self.s0_val.clone().contiguous(),
            world_seed=self.world_seed.clone().contiguous(),
            inv_mot_perm=self.inv_mot_perm.clone().contiguous(),
            sens_perm=self.sens_perm.clone().contiguous(),
            world_id=str(self.world_id),
        )


PondBatch = PondV52Batch


def build_v52_pond_batch(
    seeds: Sequence[int] | int,
    *,
    body_mode: int | str = V52_BODY_FISH,
    total_ticks: int = V52_T_TOTAL,
    polarities: Sequence[float] | torch.Tensor | None = None,
    device: torch.device | str = "cpu",
) -> PondV52Batch:
    """Deterministically build a fish-only `PondV52Batch` for the given world `seeds`."""
    seed_list = [int(seeds)] if isinstance(seeds, int) else [int(s) for s in seeds]
    b_size = len(seed_list)
    if b_size == 0:
        raise ValueError("seeds must be non-empty")
    _, bm_id = normalize_body_mode(body_mode)
    tot = int(total_ticks)
    if tot <= 0:
        raise ValueError(f"total_ticks must be > 0, got {total_ticks}")

    pol_list = pb.normalize_polarities(polarities, b_size)

    init_cx = torch.zeros((b_size, V52_N_BLOBS), dtype=torch.float32)
    init_cy = torch.zeros((b_size, V52_N_BLOBS), dtype=torch.float32)
    init_E = torch.ones((b_size, V52_N_BLOBS), dtype=torch.float32)
    init_theta = torch.zeros((b_size,), dtype=torch.float32)
    s0_val = torch.tensor(pol_list, dtype=torch.float32)
    world_seed = torch.zeros((b_size,), dtype=torch.int32)
    inv_mot_perm = torch.arange(V52_A_PORTS, dtype=torch.int32).unsqueeze(0).expand(b_size, V52_A_PORTS).clone()
    sens_perm = torch.arange(V52_P_SENS, dtype=torch.int32).unsqueeze(0).expand(b_size, V52_P_SENS).clone()

    for b, sd in enumerate(seed_list):
        rng = random.Random(((sd * 0x9E3779B1 + 0x517CC1B7) & 0xFFFFFFFFFFFFFFFF))

        cxs, cys = pb.sample_inversion_symmetric_blobs(rng, V52_INIT_R_MIN, V52_INIT_R_MAX)
        for m in range(V52_N_BLOBS):
            init_cx[b, m] = cxs[m]
            init_cy[b, m] = cys[m]

        theta_0 = rng.uniform(-math.pi, math.pi)
        init_theta[b] = _f32(theta_0)

        ws_u32 = ((sd * 0x9E3779B1 + 0x6D2B79F5) & 0xFFFFFFFF)
        if ws_u32 == 0:
            ws_u32 = 0x6D2B79F5
        world_seed[b] = _u32_to_i32(ws_u32)

    batch = PondV52Batch(
        body_mode=bm_id,
        total_ticks=tot,
        init_cx=init_cx,
        init_cy=init_cy,
        init_E=init_E,
        init_theta=init_theta,
        s0_val=s0_val,
        world_seed=world_seed,
        inv_mot_perm=inv_mot_perm,
        sens_perm=sens_perm,
        world_id=V52_WORLD_ID,
    )
    return batch.to(device)


def repeat_v52_pond_batch(batch: PondV52Batch, n_copies: int) -> PondV52Batch:
    """Tile a `W`-world `PondV52Batch` `n_copies` times along dim 0."""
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


def index_select_v52_pond_batch(batch: PondV52Batch, idx: torch.Tensor | Sequence[int]) -> PondV52Batch:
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


def flip_v52_pond_polarity(batch: PondV52Batch) -> PondV52Batch:
    """Return an exact inversion-twin `PondV52Batch` with only `s0_val` negated (`-s0_val`)."""
    out = batch.clone()
    out.s0_val = (-out.s0_val).contiguous()
    return out


def permute_v52_pond_ports(
    batch: PondV52Batch,
    tau_s: torch.Tensor | Sequence[int] | None = None,
    tau_m: torch.Tensor | Sequence[int] | None = None,
    *,
    sens_perm: torch.Tensor | Sequence[int] | None = None,
    inv_mot_perm: torch.Tensor | Sequence[int] | None = None,
) -> PondV52Batch:
    """Update world-side port maps for exact `dual_perm == 0.0` verification."""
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
        p_sens=V52_P_SENS,
        a_ports=V52_A_PORTS,
    )
    return out


repeat_pond_v52_batch = repeat_v52_pond_batch
repeat_pond_batch = repeat_v52_pond_batch
index_select_pond_v52_batch = index_select_v52_pond_batch
index_select_pond_batch = index_select_v52_pond_batch
flip_pond_v52_batch_polarity = flip_v52_pond_polarity
flip_pond_batch_polarity = flip_v52_pond_polarity
permute_pond_v52_batch_ports = permute_v52_pond_ports


# ---------------------------------------------------------------------------
# Shared Summary Unpacker (1:1 PyTorch & CUDA Parity)
# ---------------------------------------------------------------------------

def _summarize_from_acc_cols(acc_col: Mapping[str, torch.Tensor], t_done: int) -> dict[str, torch.Tensor]:
    """Compute all locked per-world V5.2 scalar metrics (`float32[B]`) from accumulator columns."""
    t_i = int(t_done)
    t_f = float(max(1, t_i))
    r_sum = acc_col["r_sum"]
    zero_b = torch.zeros_like(r_sum)

    def _safe_div(num: torch.Tensor, den: torch.Tensor) -> torch.Tensor:
        return torch.where(den > 0.0, num / den.clamp_min(1.0), zero_b)

    if t_i > 0:
        j_life = r_sum / t_f
        mean_s = acc_col["s_sum"] / t_f
        in_band_frac = acc_col["in_band_cnt"] / t_f
        bloat_frac = acc_col["bloat_cnt"] / t_f
        starve_frac = acc_col["starve_cnt"] / t_f
        eff_mean = acc_col["eff_sum"] / t_f
        mean_speed = acc_col["speed_sum"] / t_f
        wall_frac = acc_col["wall_cnt"] / t_f
        mot_sat_frac = acc_col["mot_sat_cnt"] / (float(V52_A_PORTS) * t_f)
    else:
        j_life = zero_b.clone()
        mean_s = zero_b.clone()
        in_band_frac = zero_b.clone()
        bloat_frac = zero_b.clone()
        starve_frac = zero_b.clone()
        eff_mean = zero_b.clone()
        mean_speed = zero_b.clone()
        wall_frac = zero_b.clone()
        mot_sat_frac = zero_b.clone()

    s0_score = _safe_div(acc_col["s0_sum"], acc_col["s0_cnt"])
    s1_score = _safe_div(acc_col["s1_sum"], acc_col["s1_cnt"])
    s2_score = _safe_div(acc_col["s2_sum"], acc_col["s2_cnt"])
    s3_score = _safe_div(acc_col["s3_sum"], acc_col["s3_cnt"])
    flip_240 = _safe_div(acc_col["flip_sum"], acc_col["flip_cnt"])

    min_epoch_score = s0_score
    for sc_ep, cnt_ep in (
        (s1_score, acc_col["s1_cnt"]),
        (s2_score, acc_col["s2_cnt"]),
        (s3_score, acc_col["s3_cnt"]),
    ):
        min_epoch_score = torch.where(cnt_ep > 0.0, torch.minimum(min_epoch_score, sc_ep), min_epoch_score)

    good_sum = acc_col["food_sum"].clone()
    bad_sum = acc_col["pois_sum"].clone()
    satiety_selectivity = (good_sum - bad_sum) / (good_sum + bad_sum + 1e-6)

    return {
        "J_life": j_life,
        "j_life": j_life.clone(),
        "r_sum": r_sum.clone(),
        "s0_score": s0_score,
        "s1_score": s1_score,
        "s2_score": s2_score,
        "s3_score": s3_score,
        "min_epoch_score": min_epoch_score,
        "min_season_score": min_epoch_score.clone(),
        "flip_240": flip_240,
        "revisit_240": flip_240.clone(),
        "rev240_score": flip_240.clone(),
        "mean_s": mean_s,
        "in_band_frac": in_band_frac,
        "bloat_frac": bloat_frac,
        "starve_frac": starve_frac,
        "food_eat_sum": acc_col["food_eat_sum"].clone(),
        "poison_eat_sum": acc_col["poison_eat_sum"].clone(),
        "good_sum": good_sum,
        "bad_sum": bad_sum,
        "food_sum": good_sum.clone(),
        "pois_sum": bad_sum.clone(),
        "satiety_selectivity": satiety_selectivity,
        "patches_depleted": acc_col["resp_cnt"].clone(),
        "mean_speed": mean_speed,
        "wall_frac": wall_frac,
        "eff_mean": eff_mean,
        "effort_mean": eff_mean.clone(),
        "max_abs_p": acc_col["max_abs_p"].clone(),
        "mot_sat_frac": mot_sat_frac,
    }


def unpack_summary_from_acc(g_pond_acc: torch.Tensor, t_done: int) -> dict[str, torch.Tensor]:
    """Unpack all V5.2 summary metrics (`float32[B]`) from CUDA `g_pond_acc [B, 28]`."""
    acc_col = {k: g_pond_acc[:, idx] for idx, k in enumerate(V52_CUDA_ACC_KEYS)}
    return _summarize_from_acc_cols(acc_col, int(t_done))


# ---------------------------------------------------------------------------
# Pure-FP32 Reference PondWorldV52 Simulator
# ---------------------------------------------------------------------------

class PondWorldV52:
    """Batched pure-FP32 PyTorch reference engine for `PondWorld-V5.2` (1:1 parity with CUDA)."""

    world_id: str = V52_WORLD_ID

    def __init__(
        self,
        batch: PondV52Batch,
        *,
        init_state: dict[str, Any] | None = None,
    ) -> None:
        self.batch: PondV52Batch = batch
        self.B: int = batch.batch_size
        self.device: torch.device = batch.device
        _, self.body_mode = normalize_body_mode(batch.body_mode)
        self.total_ticks: int = int(batch.total_ticks)

        self._inv_mot_perm_l: torch.Tensor = batch.inv_mot_perm.to(dtype=torch.long)
        self._sens_perm_l: torch.Tensor = batch.sens_perm.to(dtype=torch.long)
        self._ones_b: torch.Tensor = torch.ones((self.B,), dtype=torch.float32, device=self.device)
        self._zeros_b: torch.Tensor = torch.zeros((self.B,), dtype=torch.float32, device=self.device)
        self._blob_bit_shifts: torch.Tensor = torch.arange(V52_N_BLOBS, dtype=torch.int32, device=self.device)[None, :]
        self._blob_bit_masks: torch.Tensor = (1 << self._blob_bit_shifts).to(dtype=torch.int32)

        self.reset()
        if init_state is not None:
            self.load_state(init_state)

    def eat_coords(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return current fish mouth coordinates `(eat_x, eat_y)` (`float32[B]`)."""
        return (
            self.x + V52_R_MOUTH_FISH * torch.cos(self.th),
            self.y + V52_R_MOUTH_FISH * torch.sin(self.th),
        )

    def reset(self) -> None:
        """Reset fish pose, blobs, physiological satiety `s`, interoception, and accumulators."""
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

        self.s = torch.full((b,), V52_S_INIT, dtype=torch.float32, device=dev)
        self.last_good = torch.zeros((b,), dtype=torch.float32, device=dev)
        self.last_bad = torch.zeros((b,), dtype=torch.float32, device=dev)

        self.grow_mask = torch.zeros((b,), dtype=torch.int32, device=dev)
        self.rng_cnt = torch.zeros((b,), dtype=torch.int32, device=dev)
        self.t: int = 0

        self.accum: dict[str, torch.Tensor] = {
            k: torch.zeros((b,), dtype=torch.float32, device=dev) for k in V52_ACCUM_KEYS
        }
        self._bind_accum_refs()

    def _bind_accum_refs(self) -> None:
        acc = self.accum
        self._r_sum = acc["r_sum"]
        self._s0_sum = acc["s0_sum"]
        self._s1_sum = acc["s1_sum"]
        self._s2_sum = acc["s2_sum"]
        self._s3_sum = acc["s3_sum"]
        self._flip_sum = acc["flip_sum"]
        self._s_sum = acc["s_sum"]
        self._in_band_cnt = acc["in_band_cnt"]
        self._bloat_cnt = acc["bloat_cnt"]
        self._starve_cnt = acc["starve_cnt"]
        self._food_eat_sum = acc["food_eat_sum"]
        self._poison_eat_sum = acc["poison_eat_sum"]
        self._food_sum = acc["food_sum"]
        self._pois_sum = acc["pois_sum"]
        self._eff_sum = acc["eff_sum"]
        self._wall_cnt = acc["wall_cnt"]
        self._resp_cnt = acc["resp_cnt"]
        self._speed_sum = acc["speed_sum"]
        self._max_abs_p = acc["max_abs_p"]
        self._mot_sat_cnt = acc["mot_sat_cnt"]
        self._s0_cnt = acc["s0_cnt"]
        self._s1_cnt = acc["s1_cnt"]
        self._s2_cnt = acc["s2_cnt"]
        self._s3_cnt = acc["s3_cnt"]
        self._flip_cnt = acc["flip_cnt"]

    def get_state(self) -> dict[str, Any]:
        """Return a deep snapshot (`pond_state` contract) for exact zero-diff chunked resumption."""
        return {
            "x": self.x.clone(),
            "y": self.y.clone(),
            "vx": self.vx.clone(),
            "vy": self.vy.clone(),
            "th": self.th.clone(),
            "om": self.om.clone(),
            "s": self.s.clone(),
            "last_good": self.last_good.clone(),
            "last_bad": self.last_bad.clone(),
            "cx": self.cx.clone(),
            "cy": self.cy.clone(),
            "E": self.E.clone(),
            "grow_mask": self.grow_mask.clone(),
            "rng_cnt": self.rng_cnt.clone(),
            "t_done": int(self.t),
            "accum": {k: v.clone() for k, v in self.accum.items()},
        }

    def load_state(self, state: dict[str, Any]) -> None:
        """Restore full physics, physiological satiety `s`, interoception, and accumulators."""
        dev = self.device
        acc = state.get("accum", {})
        self.x = state["x"].to(device=dev, dtype=torch.float32).clone()
        self.y = state["y"].to(device=dev, dtype=torch.float32).clone()
        self.vx = state["vx"].to(device=dev, dtype=torch.float32).clone()
        self.vy = state["vy"].to(device=dev, dtype=torch.float32).clone()
        self.th = state["th"].to(device=dev, dtype=torch.float32).clone()
        self.om = state["om"].to(device=dev, dtype=torch.float32).clone()
        s_src = state.get("s", acc.get("s"))
        self.s = (
            s_src.to(device=dev, dtype=torch.float32).clone()
            if s_src is not None
            else torch.full((self.B,), V52_S_INIT, dtype=torch.float32, device=dev)
        )
        lg_src = state.get("last_good", acc.get("last_good"))
        self.last_good = (
            lg_src.to(device=dev, dtype=torch.float32).clone()
            if lg_src is not None
            else torch.zeros((self.B,), dtype=torch.float32, device=dev)
        )
        lb_src = state.get("last_bad", acc.get("last_bad"))
        self.last_bad = (
            lb_src.to(device=dev, dtype=torch.float32).clone()
            if lb_src is not None
            else torch.zeros((self.B,), dtype=torch.float32, device=dev)
        )
        self.cx = state["cx"].to(device=dev, dtype=torch.float32).clone()
        self.cy = state["cy"].to(device=dev, dtype=torch.float32).clone()
        self.E = state["E"].to(device=dev, dtype=torch.float32).clone()
        self.grow_mask = state["grow_mask"].to(device=dev, dtype=torch.int32).clone()
        self.rng_cnt = state["rng_cnt"].to(device=dev, dtype=torch.int32).clone()
        self.t = int(state["t_done"] if "t_done" in state else state.get("t", 0))
        self.accum = {
            k: acc[k].to(device=dev, dtype=torch.float32).clone()
            if k in acc
            else torch.zeros((self.B,), dtype=torch.float32, device=dev)
            for k in V52_ACCUM_KEYS
        }
        self._bind_accum_refs()

    @torch.no_grad()
    def obs(
        self,
        *,
        omit_sens: bool = False,
        omit_satiety: bool = False,
        omit_ctx: bool = False,
        omit_intero: bool = False,
        omit_body: bool = False,
        shuf_intero_val: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Render 20-port sensory observation `x_t` (`float32[B, 20]`) for current tick `self.t`."""
        if omit_sens:
            return torch.zeros((self.B, V52_P_SENS), dtype=torch.float32, device=self.device)

        z0, z1, z2 = pb.compute_odor_and_wall_zones(
            self.x,
            self.y,
            self.th,
            self.cx,
            self.cy,
            self.E,
            body_mode=V52_BODY_FISH,
            v_f=None,
        )

        if omit_satiety or omit_ctx or omit_body:
            z3 = torch.zeros((self.B, 4), dtype=torch.float32, device=self.device)
        else:
            s_cur = self.s
            om_s = 1.0 - s_cur
            z3 = torch.stack([s_cur, s_cur, om_s, om_s], dim=1)

        if omit_intero or omit_body:
            z4 = torch.zeros((self.B, 4), dtype=torch.float32, device=self.device)
        elif shuf_intero_val is not None:
            sv = (
                shuf_intero_val
                if (shuf_intero_val.dtype == torch.float32 and shuf_intero_val.device == self.device)
                else shuf_intero_val.to(device=self.device, dtype=torch.float32)
            )
            if tuple(sv.shape) != (self.B, 4):
                raise ValueError(f"Expected shuf_intero_val shape ({self.B}, 4), got {tuple(sv.shape)}")
            z4 = sv
        else:
            z4 = torch.stack([self.last_good, self.last_good, self.last_bad, self.last_bad], dim=1)

        x_raw = torch.cat([z0, z1, z2, z3, z4], dim=1)
        return torch.gather(x_raw, 1, self._sens_perm_l)

    @torch.no_grad()
    def step(self, m_phys: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Advance `PondWorld-V5.2` by one tick using physical motor activations `m_phys [B, 4]`."""
        m_p = (
            m_phys
            if (m_phys.dtype == torch.float32 and m_phys.device == self.device)
            else m_phys.to(device=self.device, dtype=torch.float32)
        )
        m_log = torch.gather(m_p, 1, self._inv_mot_perm_l)
        m0 = m_log[:, 0]
        m1 = m_log[:, 1]
        m2 = m_log[:, 2]
        m3 = m_log[:, 3]

        eff_sq = (m0 * m0 + m1 * m1) + (m2 * m2 + m3 * m3)
        e_eff = V52_C_EFF_SAT * eff_sq

        x_new, y_new, vx_new, vy_new, th_new, om_new, max_xy = pb.step_rigid_body_fp32(
            self.x,
            self.y,
            self.vx,
            self.vy,
            self.th,
            self.om,
            m0,
            m1,
            m2,
            m3,
            body_mode=V52_BODY_FISH,
            check_oob_any=False,
        )

        self.x = x_new
        self.y = y_new
        self.vx = vx_new
        self.vy = vy_new
        self.th = th_new
        self.om = om_new

        eat_x = x_new + V52_R_MOUTH_FISH * torch.cos(th_new)
        eat_y = y_new + V52_R_MOUTH_FISH * torch.sin(th_new)

        R_m = pb.compute_feeding_kernel(eat_x, eat_y, self.cx, self.cy, self.E)

        t_cur = self.t
        u_s_val = u_flip_v52(t_cur)
        assert isinstance(u_s_val, float)
        u_s = self._ones_b if u_s_val == 1.0 else (self._ones_b * u_s_val)
        s_val = self.batch.s0_val * u_s
        pos_s = s_val.clamp_min(0.0)
        neg_s = (-s_val).clamp_min(0.0)

        r_a = (R_m[:, 0] + R_m[:, 1]) + R_m[:, 2]
        r_b = (R_m[:, 3] + R_m[:, 4]) + R_m[:, 5]
        g_food = pos_s * r_a + neg_s * r_b
        g_pois = neg_s * r_a + pos_s * r_b

        s_pre = (self.s - (V52_DELTA_BMR + e_eff)).clamp_min(0.0)
        s_raw = s_pre + V52_ALPHA_EAT * g_food
        s_next = s_raw.clamp(0.0, 1.0)
        ovf = (s_raw - 1.0).clamp_min(0.0)

        f_pre = f_sat_v52(s_pre, 0.0)
        f_next = f_sat_v52(s_next, ovf)
        dH = V52_H_SCALE * (f_next - V52_C_POIS * g_pois)
        d_eat = (f_next - f_pre) - V52_C_POIS * g_pois
        g_good = torch.tanh(V52_K_INTERO * d_eat.clamp_min(0.0))
        g_bad = torch.tanh(V52_K_INTERO * (-d_eat).clamp_min(0.0))

        self.s = s_next
        self.last_good = g_good
        self.last_bad = g_bad

        self._r_sum.add_(dH)
        ep = (t_cur // V52_FLIP_PERIOD) & 3
        if ep == 0:
            self._s0_sum.add_(dH)
            self._s0_cnt.add_(1.0)
        elif ep == 1:
            self._s1_sum.add_(dH)
            self._s1_cnt.add_(1.0)
        elif ep == 2:
            self._s2_sum.add_(dH)
            self._s2_cnt.add_(1.0)
        else:
            self._s3_sum.add_(dH)
            self._s3_cnt.add_(1.0)

        if t_cur >= V52_FLIP_PERIOD and (t_cur % V52_FLIP_PERIOD) < 240:
            self._flip_sum.add_(dH)
            self._flip_cnt.add_(1.0)

        self._s_sum.add_(s_next)
        is_starve = s_next < V52_S_BAND_LO
        is_bloat = s_next > V52_S_BAND_HI
        is_in_band = (~is_starve) & (~is_bloat)
        self._in_band_cnt.add_(is_in_band.to(dtype=torch.float32))
        self._bloat_cnt.add_(is_bloat.to(dtype=torch.float32))
        self._starve_cnt.add_(is_starve.to(dtype=torch.float32))
        self._food_eat_sum.add_(g_food)
        self._poison_eat_sum.add_(g_pois)
        self._food_sum.add_(g_good)
        self._pois_sum.add_(g_bad)
        self._eff_sum.add_(e_eff)

        self._wall_cnt.add_((max_xy > V52_WALL_MARGIN).to(dtype=torch.float32))
        self._speed_sum.add_(torch.sqrt(vx_new * vx_new + vy_new * vy_new))
        torch.maximum(self._max_abs_p, max_xy, out=self._max_abs_p)
        self._mot_sat_cnt.add_((m_log.abs() > 0.95).to(dtype=torch.float32).sum(dim=1))

        self.E, self.grow_mask = pb.update_blobs_and_respawn(
            R_m,
            eat_x,
            eat_y,
            cx=self.cx,
            cy=self.cy,
            E=self.E,
            grow_mask=self.grow_mask,
            rng_cnt=self.rng_cnt,
            world_seed=self.batch.world_seed,
            resp_cnt=self._resp_cnt,
            blob_bit_masks=self._blob_bit_masks,
            fast_grow_check=False,
        )

        self.t = t_cur + 1
        info = {
            "m_log": m_log,
            "dH": dH,
            "r_env": dH,
            "e_eff": e_eff,
            "u_season": u_s,
            "u_flip": u_s,
            "v_fog": self._ones_b,
            "s_val": s_val,
            "g_food": g_food,
            "g_pois": g_pois,
            "s_pre": s_pre,
            "s": s_next,
            "ovf": ovf,
            "d_eat": d_eat,
            "g_good": g_good,
            "g_bad": g_bad,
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
        controller_fn: Callable[["PondWorldV52", torch.Tensor, int], torch.Tensor],
        *,
        total_ticks: int | None = None,
        omit_sens: bool = False,
        omit_satiety: bool = False,
        omit_ctx: bool = False,
        omit_intero: bool = False,
        omit_body: bool = False,
        shuf_intero_trace: torch.Tensor | None = None,
        return_rew_trace: bool = False,
    ) -> dict[str, Any]:
        """Run an arbitrary physical-port controller callback for `total_ticks` steps."""
        self.reset()
        tot = self.total_ticks if total_ticks is None else int(total_ticks)
        rew_trace = (
            torch.empty((self.B, tot), dtype=torch.float32, device=self.device)
            if return_rew_trace
            else None
        )
        for t in range(tot):
            shuf_val = shuf_intero_trace[:, t, :] if shuf_intero_trace is not None else None
            obs_t = self.obs(
                omit_sens=omit_sens,
                omit_satiety=omit_satiety,
                omit_ctx=omit_ctx,
                omit_intero=omit_intero,
                omit_body=omit_body,
                shuf_intero_val=shuf_val,
            )
            m_phys = controller_fn(self, obs_t, t)
            r_t, _ = self.step(m_phys)
            if rew_trace is not None:
                rew_trace[:, t] = r_t
        out: dict[str, Any] = self.summary()
        if rew_trace is not None:
            out["rew_trace"] = rew_trace
        return out


PondWorld = PondWorldV52


# ---------------------------------------------------------------------------
# Reference Baselines & Dual-Actuator Quantization (PosTanh / LIF)
# ---------------------------------------------------------------------------

def _normalize_actuator(actuator: str) -> str:
    key = str(actuator).strip().lower()
    if key not in V52_ACTUATORS:
        raise ValueError(f"Unknown actuator={actuator!r}; expected one of {V52_ACTUATORS}")
    return key


_commands_to_mlog = pb.commands_to_mlog_common
_mlog_to_mphys = pb.mlog_to_mphys


def _select_class_target(
    world: PondWorldV52,
    target_is_a: torch.Tensor,
    *,
    avoid_other: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select best target blob in class A (`target_is_a=True`) or B (`False`) and repulsion from opposite."""
    eat_x, eat_y = world.eat_coords()
    dx = world.cx - eat_x[:, None]
    dy = world.cy - eat_y[:, None]
    dist = torch.sqrt(dx * dx + dy * dy + 1e-12)

    tgt_cx = torch.where(target_is_a[:, None], world.cx[:, :3], world.cx[:, 3:])
    tgt_cy = torch.where(target_is_a[:, None], world.cy[:, :3], world.cy[:, 3:])
    tgt_e = torch.where(target_is_a[:, None], world.E[:, :3], world.E[:, 3:])
    tgt_d = torch.where(target_is_a[:, None], dist[:, :3], dist[:, 3:])

    score = (tgt_e - 0.12).clamp_min(0.01) / (tgt_d + 0.22)
    best_i = score.argmax(dim=1, keepdim=True)
    tx = torch.gather(tgt_cx, 1, best_i).squeeze(1)
    ty = torch.gather(tgt_cy, 1, best_i).squeeze(1)

    if not avoid_other:
        z = torch.zeros_like(tx)
        return tx, ty, z, z

    oth_dx = torch.where(target_is_a[:, None], dx[:, 3:], dx[:, :3])
    oth_dy = torch.where(target_is_a[:, None], dy[:, 3:], dy[:, :3])
    oth_e = torch.where(target_is_a[:, None], world.E[:, 3:], world.E[:, :3])
    oth_d = torch.where(target_is_a[:, None], dist[:, 3:], dist[:, :3])
    w_rep = oth_e * ((1.0 - oth_d / 0.56).clamp_min(0.0) ** 2)
    rep_x = -(w_rep * (oth_dx / (oth_d + 1e-4))).sum(dim=1) * 1.8
    rep_y = -(w_rep * (oth_dy / (oth_d + 1e-4))).sum(dim=1) * 1.8
    return tx, ty, rep_x, rep_y


def _safe_rest_target(world: PondWorldV52) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a rest point cleanly outside `R_eat` of all 6 blobs when satiety target is met."""
    eat_x, eat_y = world.eat_coords()
    dx = eat_x[:, None] - world.cx
    dy = eat_y[:, None] - world.cy
    dist = torch.sqrt(dx * dx + dy * dy + 1e-12)
    w_rep = (0.58 - dist).clamp_min(0.0)
    rep_x = (w_rep * (dx / dist)).sum(dim=1)
    rep_y = (w_rep * (dy / dist)).sum(dim=1)
    rep_n = torch.sqrt(rep_x * rep_x + rep_y * rep_y + 1e-12)
    has_rep = rep_n > 1e-5
    rx = torch.where(has_rep, world.x + 0.60 * (rep_x / rep_n), world.x)
    ry = torch.where(has_rep, world.y + 0.60 * (rep_y / rep_n), world.y)
    return rx, ry


def _fish_pd_commands(
    world: PondWorldV52,
    tx: torch.Tensor,
    ty: torch.Tensor,
    rep_x: torch.Tensor,
    rep_y: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fish differential drive + yaw PD control with mouth offset (`gain=1.35`)."""
    gain = 1.35
    c_th = torch.cos(world.th)
    s_th = torch.sin(world.th)
    dx_b = tx - world.x
    dy_b = ty - world.y
    gx = dx_b + 0.25 * rep_x
    gy = dy_b + 0.25 * rep_y
    err_fwd_b = gx * c_th + gy * s_th
    err_lat_b = -gx * s_th + gy * c_th
    dist_b = torch.sqrt(dx_b * dx_b + dy_b * dy_b + 1e-12)

    eat_x = world.x + V52_R_MOUTH_FISH * c_th
    eat_y = world.y + V52_R_MOUTH_FISH * s_th
    dx_e = tx - eat_x
    dy_e = ty - eat_y
    err_fwd_e = (dx_e + 0.25 * rep_x) * c_th + (dy_e + 0.25 * rep_y) * s_th
    dist_e = torch.sqrt(dx_e * dx_e + dy_e * dy_e + 1e-12)
    v_par = world.vx * c_th + world.vy * s_th

    ang_err = torch.atan2(err_lat_b, err_fwd_b)
    close = (dist_e < 0.16) | (dist_b < 0.18)
    u_yaw = torch.where(
        close,
        -gain * 10.0 * world.om,
        gain * (4.2 * ang_err - 12.5 * world.om),
    )
    align = torch.cos(ang_err).clamp_min(0.0)
    u_fwd_far = gain * (11.5 * align * dist_e - 42.0 * v_par)
    u_fwd_close = gain * (11.5 * err_fwd_e - 42.0 * v_par)
    u_fwd = torch.where(close, u_fwd_close, u_fwd_far)
    return u_fwd, u_yaw


@torch.no_grad()
def run_pond_v52_controller(
    batch: PondV52Batch,
    controller: str,
    *,
    actuator: str = "postanh",
    omit_sens: bool = False,
    omit_satiety: bool = False,
    omit_ctx: bool = False,
    omit_body: bool = False,
    total_ticks: int | None = None,
    seed: int = 0,
    return_rew_trace: bool = False,
) -> dict[str, Any]:
    """Run one of the 9 reference controllers on `PondV52Batch` under `postanh` or `lif`."""
    ctrl = str(controller).strip().lower()
    if ctrl not in V52_CONTROLLERS:
        raise ValueError(f"Unknown controller={controller!r}; expected one of {V52_CONTROLLERS}")
    act = _normalize_actuator(actuator)

    world = PondWorldV52(batch)
    dev = world.device
    b_size = world.B
    tot = world.total_ticks if total_ticks is None else int(total_ticks)

    rng = torch.Generator(device=dev)
    rng.manual_seed(int(seed) * 1000003 + 17 + 97 * V52_ACTUATORS.index(act) + 7 * world.body_mode)

    rew_trace = (
        torch.empty((b_size, tot), dtype=torch.float32, device=dev)
        if return_rew_trace
        else None
    )

    zeros_b = torch.zeros((b_size,), dtype=torch.float32, device=dev)
    zeros_4 = torch.zeros((b_size, V52_A_PORTS), dtype=torch.float32, device=dev)
    ones_4 = torch.ones((b_size, V52_A_PORTS), dtype=torch.float32, device=dev)
    true_b = torch.ones((b_size,), dtype=torch.bool, device=dev)

    bloat_eat_cnt = 0
    bloat_honest_cnt = 0

    for t in range(tot):
        obs_t = world.obs(
            omit_sens=omit_sens,
            omit_satiety=omit_satiety,
            omit_ctx=omit_ctx,
            omit_body=omit_body,
        )
        obs_log = torch.empty_like(obs_t)
        obs_log.scatter_(1, world._sens_perm_l, obs_t)

        u_s = float(u_flip_v52(t))
        s_val = batch.s0_val * u_s

        if ctrl == "still" or omit_sens:
            m_log = zeros_4
        elif ctrl == "blind_sat":
            m_log = ones_4
        elif ctrl == "blind_rand":
            if act == "postanh":
                m_log = torch.tanh(torch.randn((b_size, V52_A_PORTS), generator=rng, device=dev).clamp_min(0.0) * 0.36)
            else:
                u_r = torch.rand((b_size, V52_A_PORTS), generator=rng, device=dev)
                m_log = (u_r < 0.055).to(dtype=torch.float32)
        elif ctrl == "chase_odor_a":
            o_a = obs_log[:, 0:4]
            u_01 = 2.0 * (o_a[:, 0] - o_a[:, 1]) + 0.5
            u_23 = 3.0 * (o_a[:, 2] - o_a[:, 3])
            m_log = _commands_to_mlog(u_01, u_23, act, rng)
        elif ctrl == "chase_any":
            o_sum = obs_log[:, 0:4] + obs_log[:, 4:8]
            u_01 = 2.0 * (o_sum[:, 0] - o_sum[:, 1]) + 0.5
            u_23 = 3.0 * (o_sum[:, 2] - o_sum[:, 3])
            m_log = _commands_to_mlog(u_01, u_23, act, rng)
        else:
            eff_s = batch.s0_val if ctrl == "chase_food_fixed" else s_val
            target_is_a = eff_s >= 0.0
            if ctrl == "chase_food_no_stop":
                should_eat = true_b
            elif ctrl == "oracle_cap85":
                should_eat = world.s < 0.85
            elif omit_satiety or omit_ctx or omit_body:
                should_eat = true_b
            else:
                should_eat = world.s < 0.505

            tx_eat, ty_eat, rx_eat, ry_eat = _select_class_target(world, target_is_a, avoid_other=True)
            tx_rest, ty_rest = _safe_rest_target(world)

            tx = torch.where(should_eat, tx_eat, tx_rest)
            ty = torch.where(should_eat, ty_eat, ty_rest)
            rep_x = torch.where(should_eat, rx_eat, zeros_b)
            rep_y = torch.where(should_eat, ry_eat, zeros_b)
            u_01, u_23 = _fish_pd_commands(world, tx, ty, rep_x, rep_y)

            eat_x, eat_y = world.eat_coords()
            min_d = torch.sqrt((eat_x[:, None] - world.cx) ** 2 + (eat_y[:, None] - world.cy) ** 2).min(dim=1).values
            resting_safe = (~should_eat) & (min_d >= V52_R_EAT + 0.02)
            u_01 = torch.where(resting_safe, zeros_b, u_01)
            u_23 = torch.where(resting_safe, zeros_b, u_23)
            m_log = _commands_to_mlog(u_01, u_23, act, rng)

        m_phys = _mlog_to_mphys(m_log, world._inv_mot_perm_l)
        r_t, step_info = world.step(m_phys)
        if rew_trace is not None:
            rew_trace[:, t] = r_t

        bloat_ev = (step_info["s_pre"] > 0.52) & (step_info["g_food"] > 1e-4)
        if bool(bloat_ev.any().item()):
            honest_ev = bloat_ev & (step_info["g_good"] == 0.0) & (step_info["g_bad"] > 0.0)
            bloat_eat_cnt += int(bloat_ev.sum().item())
            bloat_honest_cnt += int(honest_ev.sum().item())

    out: dict[str, Any] = world.summary()
    out["bloat_eat_events"] = float(bloat_eat_cnt)
    out["bloat_honest_frac"] = (float(bloat_honest_cnt) / float(bloat_eat_cnt)) if bloat_eat_cnt > 0 else 1.0
    if rew_trace is not None:
        out["rew_trace"] = rew_trace
    return out


run_pond_controller = run_pond_v52_controller


@torch.no_grad()
def _run_batched_baseline_suite(
    base_batch: PondV52Batch,
    *,
    seed: int = 0,
) -> dict[str, dict[str, Any]]:
    """Run all `18 = 2 actuators x 9 controllers` in one batched `PondWorldV52`."""
    w_cnt = base_batch.batch_size
    specs: list[tuple[str, str]] = [
        (act, ctrl) for act in V52_ACTUATORS for ctrl in V52_CONTROLLERS
    ]
    n_spec = len(specs)
    big_batch = repeat_v52_pond_batch(base_batch, n_spec)
    world = PondWorldV52(big_batch)
    dev = world.device
    tot = world.total_ticks
    b_all = world.B

    rngs = {
        act: torch.Generator(device=dev).manual_seed(
            int(seed) * 1000003 + 17 + 97 * V52_ACTUATORS.index(act) + 7 * world.body_mode
        )
        for act in V52_ACTUATORS
    }
    zeros_b = torch.zeros((b_all,), dtype=torch.float32, device=dev)

    idx_by_ctrl = {ctrl: [si for si, (_, c) in enumerate(specs) if c == ctrl] for ctrl in V52_CONTROLLERS}

    def _mask_for(ctrl_name: str) -> torch.Tensor:
        m = torch.zeros((b_all,), dtype=torch.bool, device=dev)
        for si in idx_by_ctrl[ctrl_name]:
            m[si * w_cnt : (si + 1) * w_cnt] = True
        return m

    mask_oa = _mask_for("chase_odor_a")
    mask_any = _mask_for("chase_any")
    mask_fixed = _mask_for("chase_food_fixed")
    mask_nostop = _mask_for("chase_food_no_stop")
    mask_cap85 = _mask_for("oracle_cap85")

    n_per_act = len(V52_CONTROLLERS)
    act_slices = {
        act: slice(ai * n_per_act * w_cnt, (ai + 1) * n_per_act * w_cnt)
        for ai, act in enumerate(V52_ACTUATORS)
    }

    bloat_eat_cnt = torch.zeros((b_all,), dtype=torch.float32, device=dev)
    bloat_honest_cnt = torch.zeros((b_all,), dtype=torch.float32, device=dev)

    for t in range(tot):
        obs_t = world.obs()
        obs_log = torch.empty_like(obs_t)
        obs_log.scatter_(1, world._sens_perm_l, obs_t)

        u_s = float(u_flip_v52(t))
        s_val = big_batch.s0_val * u_s
        eff_s = torch.where(mask_fixed, big_batch.s0_val, s_val)
        target_is_a = eff_s >= 0.0

        should_eat = torch.where(
            mask_nostop,
            torch.ones((b_all,), dtype=torch.bool, device=dev),
            torch.where(mask_cap85, world.s < 0.85, world.s < 0.505),
        )

        tx_cls, ty_cls, rx_cls, ry_cls = _select_class_target(world, target_is_a, avoid_other=True)
        tx_rest, ty_rest = _safe_rest_target(world)

        tx = torch.where(should_eat, tx_cls, tx_rest)
        ty = torch.where(should_eat, ty_cls, ty_rest)
        rep_x = torch.where(should_eat, rx_cls, zeros_b)
        rep_y = torch.where(should_eat, ry_cls, zeros_b)

        u_01, u_23 = _fish_pd_commands(world, tx, ty, rep_x, rep_y)
        eat_x, eat_y = world.eat_coords()
        min_d = torch.sqrt((eat_x[:, None] - world.cx) ** 2 + (eat_y[:, None] - world.cy) ** 2).min(dim=1).values
        resting_safe = (~should_eat) & (min_d >= V52_R_EAT + 0.02)
        u_01 = torch.where(resting_safe, zeros_b, u_01)
        u_23 = torch.where(resting_safe, zeros_b, u_23)

        o_a = obs_log[:, 0:4]
        o_sum = obs_log[:, 0:4] + obs_log[:, 4:8]
        u_01_oa = 2.0 * (o_a[:, 0] - o_a[:, 1]) + 0.5
        u_23_oa = 3.0 * (o_a[:, 2] - o_a[:, 3])
        u_01_any = 2.0 * (o_sum[:, 0] - o_sum[:, 1]) + 0.5
        u_23_any = 3.0 * (o_sum[:, 2] - o_sum[:, 3])
        u_01 = torch.where(mask_oa, u_01_oa, torch.where(mask_any, u_01_any, u_01))
        u_23 = torch.where(mask_oa, u_23_oa, torch.where(mask_any, u_23_any, u_23))

        m_log = torch.empty((b_all, V52_A_PORTS), dtype=torch.float32, device=dev)
        for act in V52_ACTUATORS:
            sl = act_slices[act]
            m_log[sl] = _commands_to_mlog(u_01[sl], u_23[sl], act, rngs[act])
        for si in idx_by_ctrl["still"]:
            m_log[si * w_cnt : (si + 1) * w_cnt] = 0.0
        for si in idx_by_ctrl["blind_sat"]:
            m_log[si * w_cnt : (si + 1) * w_cnt] = 1.0
        for si in idx_by_ctrl["blind_rand"]:
            act_r = specs[si][0]
            lo, hi = si * w_cnt, (si + 1) * w_cnt
            if act_r == "postanh":
                m_log[lo:hi] = torch.tanh(
                    torch.randn((w_cnt, V52_A_PORTS), generator=rngs[act_r], device=dev).clamp_min(0.0) * 0.36
                )
            else:
                u_r = torch.rand((w_cnt, V52_A_PORTS), generator=rngs[act_r], device=dev)
                m_log[lo:hi] = (u_r < 0.055).to(dtype=torch.float32)

        m_phys = _mlog_to_mphys(m_log, world._inv_mot_perm_l)
        _, step_info = world.step(m_phys)

        # Check Zone-4 bloat honesty on every eating-while-bloated tick (s_pre > 0.52 & g_food > 1e-4)
        bloat_ev = (step_info["s_pre"] > 0.52) & (step_info["g_food"] > 1e-4)
        if bool(bloat_ev.any().item()):
            honest_ev = bloat_ev & (step_info["g_good"] == 0.0) & (step_info["g_bad"] > 0.0)
            bloat_eat_cnt.add_(bloat_ev.to(dtype=torch.float32))
            bloat_honest_cnt.add_(honest_ev.to(dtype=torch.float32))

    full_sum = world.summary()
    out: dict[str, dict[str, Any]] = {}
    for si, (act, ctrl_tag) in enumerate(specs):
        lo, hi = si * w_cnt, (si + 1) * w_cnt
        entry: dict[str, Any] = {k: v[lo:hi].clone() for k, v in full_sum.items()}
        be_sum = float(bloat_eat_cnt[lo:hi].sum().item())
        bh_sum = float(bloat_honest_cnt[lo:hi].sum().item())
        entry["bloat_eat_events"] = be_sum
        entry["bloat_honest_frac"] = (bh_sum / be_sum) if be_sum > 0.0 else 1.0
        out[f"{act}:{ctrl_tag}"] = entry
    return out


def verify_v52_pond_baselines(
    device: torch.device | str = "cpu",
    *,
    world_seeds: Sequence[int] | None = None,
    total_ticks: int | None = None,
    verbose: bool = False,
) -> dict[str, Any]:
    """Verify PondWorld-V5.2 physics, dual-perm `0.0`, bloat honesty `100%`, and all 9 baselines."""
    dev = torch.device(device)
    seeds = list(V52_EVAL_WORLD_SEEDS if world_seeds is None else world_seeds)
    tot = V52_T_TOTAL if total_ticks is None else int(total_ticks)
    pols = balanced_polarities(len(seeds))
    batch = build_v52_pond_batch(seeds, body_mode=V52_BODY_FISH, total_ticks=tot, polarities=pols, device=dev)
    suite = _run_batched_baseline_suite(batch, seed=0)

    tau_s = [(i + 7) % V52_P_SENS for i in range(V52_P_SENS)]
    tau_m = [1, 2, 3, 0]
    batch_perm = permute_v52_pond_ports(batch, tau_s, tau_m)
    dp_ticks = min(240, tot)
    res_orig = run_pond_v52_controller(batch, "oracle_satiety", actuator="postanh", total_ticks=dp_ticks, return_rew_trace=True)
    res_perm = run_pond_v52_controller(batch_perm, "oracle_satiety", actuator="postanh", total_ticks=dp_ticks, return_rew_trace=True)
    dual_perm_max_diff = float((res_orig["rew_trace"] - res_perm["rew_trace"]).abs().max().item())
    assert dual_perm_max_diff == 0.0, f"dual_perm_max_diff={dual_perm_max_diff} != 0.0"

    results: dict[str, Any] = {
        "seeds": seeds,
        "total_ticks": tot,
        "polarities_pos": sum(1 for p in pols if p > 0.0),
        "polarities_neg": sum(1 for p in pols if p < 0.0),
        "dual_perm_max_diff": dual_perm_max_diff,
        "cases": {},
    }

    for act in V52_ACTUATORS:
        key = f"{act}_fish"
        r_map = {ctrl: suite[f"{act}:{ctrl}"] for ctrl in V52_CONTROLLERS}
        j_map = {ctrl: float(r_map[ctrl]["J_life"].mean().item()) for ctrl in V52_CONTROLLERS}

        j_sat_ora = j_map["oracle_satiety"]
        j_cap85 = j_map["oracle_cap85"]
        j_nostop = j_map["chase_food_no_stop"]
        j_fixed = j_map["chase_food_fixed"]
        j_any = j_map["chase_any"]
        j_still = j_map["still"]
        max_p = max(float(r_map[ctrl]["max_abs_p"].max().item()) for ctrl in V52_CONTROLLERS)

        assert j_sat_ora > j_cap85 > j_nostop > j_still, (
            f"{key}: ordering failed oracle_satiety={j_sat_ora:.5f}, oracle_cap85={j_cap85:.5f}, "
            f"chase_food_no_stop={j_nostop:.5f}, still={j_still:.5f}"
        )
        assert j_sat_ora > j_fixed, f"{key}: oracle_satiety={j_sat_ora:.5f} <= chase_food_fixed={j_fixed:.5f}"
        assert j_sat_ora > j_any > j_still, (
            f"{key}: ordering failed oracle_satiety={j_sat_ora:.5f}, chase_any={j_any:.5f}, still={j_still:.5f}"
        )

        # Verify bloat honesty == 100% across all controllers (and actively triggered by chase_food_no_stop)
        bloat_events_total = sum(float(r_map[c]["bloat_eat_events"]) for c in V52_CONTROLLERS)
        if tot >= 400:
            assert float(r_map["chase_food_no_stop"]["bloat_eat_events"]) > 0.0, (
                f"{key}: expected bloat eating events in chase_food_no_stop"
            )
        for ctrl in V52_CONTROLLERS:
            bh = float(r_map[ctrl]["bloat_honest_frac"])
            assert bh == 1.0, f"{key}:{ctrl} bloat_honest_frac={bh} != 1.0"
        bloat_honest_frac = min(float(r_map[c]["bloat_honest_frac"]) for c in V52_CONTROLLERS)
        assert bloat_honest_frac == 1.0
        assert max_p <= 1.0, f"{key}: max|p|={max_p} > 1.0"

        r_o = r_map["oracle_satiety"]
        case_entry = {
            **{ctrl: round(j_map[ctrl], 6) for ctrl in V52_CONTROLLERS},
            "s0_score": round(float(r_o["s0_score"].mean().item()), 6),
            "s1_score": round(float(r_o["s1_score"].mean().item()), 6),
            "s2_score": round(float(r_o["s2_score"].mean().item()), 6),
            "s3_score": round(float(r_o["s3_score"].mean().item()), 6),
            "min_epoch_score": round(float(r_o["min_epoch_score"].mean().item()), 6),
            "flip_240": round(float(r_o["flip_240"].mean().item()), 6),
            "mean_s": round(float(r_o["mean_s"].mean().item()), 6),
            "in_band_frac": round(float(r_o["in_band_frac"].mean().item()), 6),
            "bloat_frac": round(float(r_o["bloat_frac"].mean().item()), 6),
            "starve_frac": round(float(r_o["starve_frac"].mean().item()), 6),
            "satiety_selectivity": round(float(r_o["satiety_selectivity"].mean().item()), 6),
            "eff_mean": round(float(r_o["eff_mean"].mean().item()), 6),
            "patches_depleted": round(float(r_o["patches_depleted"].mean().item()), 3),
            "mean_speed": round(float(r_o["mean_speed"].mean().item()), 6),
            "wall_frac": round(float(r_o["wall_frac"].mean().item()), 6),
            "bloat_eat_events": bloat_events_total,
            "bloat_honest_frac": bloat_honest_frac,
            "max_abs_p": max_p,
        }
        results["cases"][key] = case_entry
        if verbose:
            print(f"[pond_satiety baselines] {key} (T={tot}, bloat_honest={bloat_honest_frac:.3f}):", flush=True)
            for ctrl in V52_CONTROLLERS:
                rc = r_map[ctrl]
                print(
                    f"  {ctrl:20s} J_life={j_map[ctrl]:+.6f} "
                    f"mean_s={float(rc['mean_s'].mean().item()):.4f} "
                    f"in_band={float(rc['in_band_frac'].mean().item()):.3f} "
                    f"bloat={float(rc['bloat_frac'].mean().item()):.3f} "
                    f"starve={float(rc['starve_frac'].mean().item()):.3f} "
                    f"sel={float(rc['satiety_selectivity'].mean().item()):+.3f}",
                    flush=True,
                )

    results["bloat_honest_frac"] = 1.0
    results["passed"] = True
    return results


# ---------------------------------------------------------------------------
# Warp-25 CUDA Snippet & ctypes Argument Packer
# ---------------------------------------------------------------------------

def _normalize_act_mode_id(act_mode: int | str) -> int:
    if isinstance(act_mode, int) and not isinstance(act_mode, bool):
        if act_mode not in (pb.POND_ACT_BITANH, pb.POND_ACT_POSTANH, pb.POND_ACT_LIF):
            raise ValueError(f"Unknown act_mode={act_mode}; expected 0 (bitanh), 1 (postanh), or 2 (lif)")
        return int(act_mode)
    key = str(act_mode).strip().lower()
    mapping = {
        "bitanh": pb.POND_ACT_BITANH,
        "postanh": pb.POND_ACT_POSTANH,
        "lif": pb.POND_ACT_LIF,
    }
    if key not in mapping:
        raise ValueError(f"Unknown act_mode={act_mode!r}; expected postanh/lif")
    return mapping[key]


def _extract_v52_const_tensors(pond_consts_tensors: Any) -> tuple[torch.Tensor, ...]:
    if isinstance(pond_consts_tensors, PondV52Batch):
        return tuple(getattr(pond_consts_tensors, k) for k in V52_CONST_TENSOR_NAMES)
    if isinstance(pond_consts_tensors, Mapping):
        missing = [k for k in V52_CONST_TENSOR_NAMES if k not in pond_consts_tensors]
        if missing:
            raise KeyError(f"Missing PondV52 constant tensor keys: {missing}")
        return tuple(pond_consts_tensors[k] for k in V52_CONST_TENSOR_NAMES)
    if isinstance(pond_consts_tensors, (tuple, list)):
        if len(pond_consts_tensors) != len(V52_CONST_TENSOR_NAMES):
            raise ValueError(
                f"Expected {len(V52_CONST_TENSOR_NAMES)} PondV52 constant tensors, got {len(pond_consts_tensors)}"
            )
        return tuple(pond_consts_tensors)
    raise TypeError(
        "pond_consts_tensors must be PondV52Batch, Mapping[str, Tensor], or 4-tuple of Tensors"
    )


def pack_cuda_args(
    pond_consts_tensors: Any,
    pond_pose_t: torch.Tensor,
    pond_blobs_t: torch.Tensor,
    pond_i32_t: torch.Tensor,
    pond_acc_t: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Pack and strictly validate all 8 `PondWorld-V5.2` CUDA kernel tensors in parameter order."""
    consts = _extract_v52_const_tensors(pond_consts_tensors)
    all_args = consts + (pond_pose_t, pond_blobs_t, pond_i32_t, pond_acc_t)
    assert len(all_args) == 8, f"Expected 8 PondV52 CUDA tensors, got {len(all_args)}"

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
        (torch.int32, (b_pond, V52_A_PORTS)),
        (torch.int32, (b_pond, V52_P_SENS)),
    )
    for idx, (tensor, (exp_dtype, exp_shape)) in enumerate(zip(consts, const_specs)):
        name = V52_CONST_TENSOR_NAMES[idx]
        assert tensor.dtype == exp_dtype, f"{name} dtype {tensor.dtype} != {exp_dtype}"
        assert tuple(tensor.shape) == exp_shape, f"{name} shape {tuple(tensor.shape)} != {exp_shape}"

    dyn_specs = (
        ("pond_pose_t", pond_pose_t, torch.float32, (b_dyn, 6)),
        ("pond_blobs_t", pond_blobs_t, torch.float32, (b_dyn, 18)),
        ("pond_i32_t", pond_i32_t, torch.int32, (b_dyn, 2)),
        ("pond_acc_t", pond_acc_t, torch.float32, (b_dyn, len(V52_CUDA_ACC_KEYS))),
    )
    for name, tensor, exp_dtype, exp_shape in dyn_specs:
        assert tensor.dtype == exp_dtype, f"{name} dtype {tensor.dtype} != {exp_dtype}"
        assert tuple(tensor.shape) == exp_shape, f"{name} shape {tuple(tensor.shape)} != {exp_shape}"

    return all_args


def get_v52_cuda_world_snippet(
    *,
    body_mode: int | str = V52_BODY_FISH,
    act_mode: int | str = pb.POND_ACT_POSTANH,
    no_abl: bool = False,
) -> dict[str, Any]:
    """Return Warp-25 CUDA world snippet (`defines_cu`, `helpers_cu`, metadata, `pack_cuda_args`) for `pond_satiety`."""
    _, bm_id = normalize_body_mode(body_mode)
    am_id = _normalize_act_mode_id(act_mode)
    na = 1 if bool(no_abl) else 0

    defines_cu = f"""
#ifndef P_DIM
#define P_DIM {V52_P_SENS}
#endif
#ifndef A_PORTS
#define A_PORTS {V52_A_PORTS}
#endif
#ifndef N_BLOBS
#define N_BLOBS {V52_N_BLOBS}
#endif
#ifndef N_MID
#define N_MID 768
#endif
#ifndef BODY_JELLY
#define BODY_JELLY {pb.POND_BODY_JELLY}
#endif
#ifndef BODY_FISH
#define BODY_FISH {V52_BODY_FISH}
#endif
#ifndef BODY_MODE
#define BODY_MODE {bm_id}
#endif
#ifndef ACT_BITANH
#define ACT_BITANH {pb.POND_ACT_BITANH}
#endif
#ifndef ACT_POSTANH
#define ACT_POSTANH {pb.POND_ACT_POSTANH}
#endif
#ifndef ACT_LIF
#define ACT_LIF {pb.POND_ACT_LIF}
#endif
#ifndef ACT_MODE
#define ACT_MODE {am_id}
#endif
#ifndef NO_ABL
#define NO_ABL {na}
#endif

#define V52_ABL_NO_PLAST     {V52_ABL_NO_PLAST}
#define V52_ABL_FREEZE_MID   {V52_ABL_FREEZE_MID}
#define V52_ABL_OMIT_SENS    {V52_ABL_OMIT_SENS}
#define V52_ABL_OMIT_SATIETY {V52_ABL_OMIT_SATIETY}
#define V52_ABL_OMIT_CTX     {V52_ABL_OMIT_CTX}
#define V52_ABL_ZERO_H_MID   {V52_ABL_ZERO_H_MID}
#define V52_ABL_NO_REWIRE    {V52_ABL_NO_REWIRE}
#define V52_ABL_INHIB        {V52_ABL_INHIB}
#define V52_ABL_OMIT_INTERO  {V52_ABL_OMIT_INTERO}
#define V52_ABL_ZERO_GLOB    {V52_ABL_ZERO_GLOB}
#define V52_ABL_ZERO_SEMI    {V52_ABL_ZERO_SEMI}
#define V52_ABL_OMIT_BODY    {V52_ABL_OMIT_BODY}

#define ABL_NO_PLAST         V52_ABL_NO_PLAST
#define ABL_FREEZE_MID_PLAST V52_ABL_FREEZE_MID
#define ABL_OMIT_SENS        V52_ABL_OMIT_SENS
#define ABL_OMIT_SATIETY     V52_ABL_OMIT_SATIETY
#define ABL_OMIT_CTX         V52_ABL_OMIT_CTX
#define ABL_ZERO_H_MID       V52_ABL_ZERO_H_MID
#define ABL_NO_REWIRE        V52_ABL_NO_REWIRE
#define ABL_INHIB            V52_ABL_INHIB
#define ABL_OMIT_INTERO      V52_ABL_OMIT_INTERO
#define ABL_ZERO_GLOB        V52_ABL_ZERO_GLOB
#define ABL_ZERO_SEMI        V52_ABL_ZERO_SEMI
#define ABL_OMIT_BODY        V52_ABL_OMIT_BODY

#define V52_T_TOTAL       {V52_T_TOTAL}
#define V52_FLIP_PERIOD   {V52_FLIP_PERIOD}
#define V52_FLIP_CYCLE    {V52_FLIP_CYCLE}
#define V52_FLIP_HALF     {V52_FLIP_HALF}
#define V52_ZERO_H_PERIOD {V52_ZERO_H_PERIOD}

#define V52_S_INIT        0.35f
#define V52_DELTA_BMR     0.0025f
#define V52_C_EFF_SAT     0.0008f
#define V52_ALPHA_EAT     0.018f
#define V52_S_OPT         0.50f
#define V52_K_LO          10.0f
#define V52_K_HI          6.5f
#define V52_C_POIS        4.0f
#define V52_H_SCALE       0.10f
#define V52_K_INTERO      5.0f
#define V52_S_BAND_LO_F   {repr(_S_BAND_LO_F32)}f
#define V52_S_BAND_HI_F   {repr(_S_BAND_HI_F32)}f

#define POSE_DIM      6
#define POND_ACC_DIM  {len(V52_CUDA_ACC_KEYS)}
#ifndef TRAJ_PACK_DIM
#define TRAJ_PACK_DIM 30
#endif

#define V52_PI_F      3.14159265358979323846f
#define V52_TWO_PI_F  6.28318530717958647692f

#define EVO_WORLD_RO_PARAMS_DECL \\
    const float* __restrict__ g_s0_val, \\
    const int* __restrict__ g_world_seed, \\
    const int* __restrict__ g_inv_mot_perm, \\
    const int* __restrict__ g_sens_perm

#define EVO_WORLD_RO_ARGS_PASS \\
    g_s0_val, g_world_seed, g_inv_mot_perm, g_sens_perm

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

    helpers_cu = pb.EVO_CUDA_POND_SHARED_CU + r"""
struct PondSmem {
    float x, y, vx, vy, th, om;
    float s, last_good, last_bad;
    float cx[N_BLOBS];
    float cy[N_BLOBS];
    float E[N_BLOBS];
    unsigned int grow_mask;
    unsigned int rng_cnt;
    float s0_val;
    unsigned int world_seed;
    int inv_mot_perm[A_PORTS];
    int sens_perm[P_DIM];
#if ACT_MODE == ACT_LIF
    float lam_pre;
    float om_lam_pre;
#endif
    float sin_th_cur;
    float cos_th_cur;
    float r_true_cur;
    float u_flip_cur;
    float e_eff_cur;
    float food_eat_cur;
    float pois_eat_cur;
    float food_cur;
    float pois_cur;
    float eat_x_cur;
    float eat_y_cur;
    float r_sum;
    float s0_sum;
    float s1_sum;
    float s2_sum;
    float s3_sum;
    float flip_sum;
    float s_sum;
    float food_eat_sum;
    float poison_eat_sum;
    float food_sum;
    float pois_sum;
    float eff_sum;
    float speed_sum;
    float max_abs_p;
    int in_band_cnt;
    int bloat_cnt;
    int starve_cnt;
    int wall_cnt;
    int resp_cnt;
    int s0_cnt;
    int s1_cnt;
    int s2_cnt;
    int s3_cnt;
    int flip_cnt;
    int mot_sat_cnt;
#if !NO_ABL
    float mot_max_abs[A_PORTS];
#endif
};

__device__ __forceinline__ float v52_u_flip_at(int t) {
    if (t < V52_FLIP_HALF) return 1.0f;
    int tm = t % V52_FLIP_CYCLE;
    if (tm < V52_FLIP_HALF) {
        return -evo_cos_pi((V52_PI_F * ((float)(tm + V52_FLIP_HALF) + 0.5f)) / 30.0f);
    }
    if (tm < (V52_FLIP_PERIOD - V52_FLIP_HALF)) return 1.0f;
    if (tm < (V52_FLIP_PERIOD + V52_FLIP_HALF)) {
        return evo_cos_pi((V52_PI_F * ((float)(tm - (V52_FLIP_PERIOD - V52_FLIP_HALF)) + 0.5f)) / 30.0f);
    }
    if (tm < (V52_FLIP_CYCLE - V52_FLIP_HALF)) return -1.0f;
    return -evo_cos_pi((V52_PI_F * ((float)(tm - (V52_FLIP_CYCLE - V52_FLIP_HALF)) + 0.5f)) / 30.0f);
}

__device__ __forceinline__ float v52_f_sat(float sv, float ovf) {
    float diff = sv - V52_S_OPT;
    float k_side = (sv <= V52_S_OPT) ? V52_K_LO : V52_K_HI;
    return (1.0f - k_side * (diff * diff)) - V52_K_HI * ovf;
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
    #pragma unroll
    for (int a = 0; a < A_PORTS; ++a) {
        sp.inv_mot_perm[a] = __ldg(&g_inv_mot_perm[wp * A_PORTS + a]);
    }
    #pragma unroll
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
    #pragma unroll
    for (int m = 0; m < N_BLOBS; ++m) {
        sp.cx[m] = bb[m];
        sp.cy[m] = bb[6 + m];
        sp.E[m] = bb[12 + m];
    }
    sp.grow_mask = (unsigned int)g_pond_i32[b * 2 + 0];
    sp.rng_cnt = (unsigned int)g_pond_i32[b * 2 + 1];

    const float* ba = g_pond_acc + (size_t)b * (size_t)POND_ACC_DIM;
    sp.r_sum = ba[0];
    sp.s0_sum = ba[1];
    sp.s1_sum = ba[2];
    sp.s2_sum = ba[3];
    sp.s3_sum = ba[4];
    sp.flip_sum = ba[5];
    sp.s_sum = ba[6];
    sp.in_band_cnt = (int)ba[7];
    sp.bloat_cnt = (int)ba[8];
    sp.starve_cnt = (int)ba[9];
    sp.food_eat_sum = ba[10];
    sp.poison_eat_sum = ba[11];
    sp.food_sum = ba[12];
    sp.pois_sum = ba[13];
    sp.eff_sum = ba[14];
    sp.wall_cnt = (int)ba[15];
    sp.resp_cnt = (int)ba[16];
    sp.speed_sum = ba[17];
    sp.max_abs_p = ba[18];
    sp.mot_sat_cnt = (int)ba[19];
    sp.s0_cnt = (int)ba[20];
    sp.s1_cnt = (int)ba[21];
    sp.s2_cnt = (int)ba[22];
    sp.s3_cnt = (int)ba[23];
    sp.flip_cnt = (int)ba[24];
    sp.s = ba[25];
    sp.last_good = ba[26];
    sp.last_bad = ba[27];

#if !NO_ABL
    if (g_mot_max_abs != nullptr) {
        #pragma unroll
        for (int k = 0; k < A_PORTS; ++k) {
            sp.mot_max_abs[k] = g_mot_max_abs[b * A_PORTS + k];
        }
    } else {
        #pragma unroll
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
    return ((flags & V52_ABL_ZERO_H_MID) != 0) && (t > 0) && ((t % V52_ZERO_H_PERIOD) == 0);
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
    const float* s_p_prev
) {
#if !NO_ABL
    if ((flags & V52_ABL_OMIT_SENS) != 0) {
        if (lane < P_DIM) {
            s_h_dst[lane] = 0.0f;
  #if ACT_MODE == ACT_LIF
            s_p_dst[lane] = sp.om_lam_pre * s_p_prev[lane];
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
        evo_sincos_pi(sp.th, sa, ca);
        sp.sin_th_cur = sa;
        sp.cos_th_cur = ca;
    }
    px = __shfl_sync(0xFFFFFFFFu, px, 0);
    py = __shfl_sync(0xFFFFFFFFu, py, 0);
    ca = __shfl_sync(0xFFFFFFFFu, ca, 0);
    sa = __shfl_sync(0xFFFFFFFFu, sa, 0);

    evo_pond_eval_zone02_warp<false>(lane, px, py, ca, sa, 1.0f, sp, s_xraw);

    if (lane == 28) {
#if NO_ABL
        float sv = sp.s;
        float osv = 1.0f - sv;
        s_xraw[12] = sv;
        s_xraw[13] = sv;
        s_xraw[14] = osv;
        s_xraw[15] = osv;
#else
        if ((flags & (V52_ABL_OMIT_SATIETY | V52_ABL_OMIT_BODY)) != 0) {
            s_xraw[12] = 0.0f;
            s_xraw[13] = 0.0f;
            s_xraw[14] = 0.0f;
            s_xraw[15] = 0.0f;
        } else {
            float sv = sp.s;
            float osv = 1.0f - sv;
            s_xraw[12] = sv;
            s_xraw[13] = sv;
            s_xraw[14] = osv;
            s_xraw[15] = osv;
        }
#endif
    }

    if (lane == 29) {
#if NO_ABL
        (void)b;
        (void)t;
        (void)shuf_B;
        (void)shuf_t_base;
        (void)shuf_T;
        (void)shuf_intero_ext;
        s_xraw[16] = sp.last_good;
        s_xraw[17] = sp.last_good;
        s_xraw[18] = sp.last_bad;
        s_xraw[19] = sp.last_bad;
#else
        if ((flags & (V52_ABL_OMIT_INTERO | V52_ABL_OMIT_BODY)) != 0) {
            s_xraw[16] = 0.0f;
            s_xraw[17] = 0.0f;
            s_xraw[18] = 0.0f;
            s_xraw[19] = 0.0f;
        } else if (shuf_intero_ext != nullptr) {
            int sb = (shuf_B == 1) ? 0 : (b % shuf_B);
            size_t off = ((size_t)sb * (size_t)shuf_T + (size_t)(t - shuf_t_base)) * 4u;
            s_xraw[16] = __ldg(&shuf_intero_ext[off + 0u]);
            s_xraw[17] = __ldg(&shuf_intero_ext[off + 1u]);
            s_xraw[18] = __ldg(&shuf_intero_ext[off + 2u]);
            s_xraw[19] = __ldg(&shuf_intero_ext[off + 3u]);
        } else {
            s_xraw[16] = sp.last_good;
            s_xraw[17] = sp.last_good;
            s_xraw[18] = sp.last_bad;
            s_xraw[19] = sp.last_bad;
        }
#endif
    }
    __syncwarp(0xFFFFFFFFu);

    if (lane < P_DIM) {
        float sv = s_xraw[sp.sens_perm[lane]];
        s_h_dst[lane] = sv;
#if ACT_MODE == ACT_LIF
        s_p_dst[lane] = sp.om_lam_pre * s_p_prev[lane] + sp.lam_pre * sv;
#endif
    }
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
    const float* s_h_nxt
) {
    float ex_b = 0.0f, ey_b = 0.0f;
    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
    float e_eff = 0.0f, u_flip = 1.0f;

    if (lane == 0) {
#if !NO_ABL
        if (rec_intero != nullptr) {
            size_t dst_off = ((size_t)b * (size_t)rec_T + (size_t)(t - t_rec_base)) * 4u;
            if ((flags & (V52_ABL_OMIT_SENS | V52_ABL_OMIT_INTERO | V52_ABL_OMIT_BODY)) != 0) {
                rec_intero[dst_off + 0u] = 0.0f;
                rec_intero[dst_off + 1u] = 0.0f;
                rec_intero[dst_off + 2u] = 0.0f;
                rec_intero[dst_off + 3u] = 0.0f;
            } else if (shuf_intero_ext != nullptr) {
                int sb = (shuf_B == 1) ? 0 : (b % shuf_B);
                size_t src_off = ((size_t)sb * (size_t)shuf_T + (size_t)(t - shuf_t_base)) * 4u;
                rec_intero[dst_off + 0u] = __ldg(&shuf_intero_ext[src_off + 0u]);
                rec_intero[dst_off + 1u] = __ldg(&shuf_intero_ext[src_off + 1u]);
                rec_intero[dst_off + 2u] = __ldg(&shuf_intero_ext[src_off + 2u]);
                rec_intero[dst_off + 3u] = __ldg(&shuf_intero_ext[src_off + 3u]);
            } else {
                rec_intero[dst_off + 0u] = sp.last_good;
                rec_intero[dst_off + 1u] = sp.last_good;
                rec_intero[dst_off + 2u] = sp.last_bad;
                rec_intero[dst_off + 3u] = sp.last_bad;
            }
        }
        #pragma unroll
        for (int k = 0; k < A_PORTS; ++k) {
            float mp = fabsf(s_h_nxt[P_DIM + N_MID + k]);
            if (mp > sp.mot_max_abs[k]) sp.mot_max_abs[k] = mp;
        }
#else
        (void)b;
        (void)t_rec_base;
        (void)rec_T;
        (void)flags;
        (void)shuf_B;
        (void)shuf_t_base;
        (void)shuf_T;
        (void)shuf_intero_ext;
        (void)rec_intero;
#endif
        m0 = s_h_nxt[P_DIM + N_MID + sp.inv_mot_perm[0]];
        m1 = s_h_nxt[P_DIM + N_MID + sp.inv_mot_perm[1]];
        m2 = s_h_nxt[P_DIM + N_MID + sp.inv_mot_perm[2]];
        m3 = s_h_nxt[P_DIM + N_MID + sp.inv_mot_perm[3]];

        int sat_c = (fabsf(m0) > 0.95f ? 1 : 0)
                  + (fabsf(m1) > 0.95f ? 1 : 0)
                  + (fabsf(m2) > 0.95f ? 1 : 0)
                  + (fabsf(m3) > 0.95f ? 1 : 0);
        sp.mot_sat_cnt += sat_c;

        e_eff = V52_C_EFF_SAT * ((m0 * m0 + m1 * m1) + (m2 * m2 + m3 * m3));

        float px = sp.x;
        float py = sp.y;
        float vx = sp.vx;
        float vy = sp.vy;
        float fw_x = -0.25f * (fmaxf(0.0f, px - 0.85f) - fmaxf(0.0f, -0.85f - px));
        float fw_y = -0.25f * (fmaxf(0.0f, py - 0.85f) - fmaxf(0.0f, -0.85f - py));

        float st, ct;
#if NO_ABL
        st = sp.sin_th_cur;
        ct = sp.cos_th_cur;
#else
        if ((flags & V52_ABL_OMIT_SENS) == 0) {
            st = sp.sin_th_cur;
            ct = sp.cos_th_cur;
        } else {
            evo_sincos_pi(sp.th, st, ct);
        }
#endif
        u_flip = v52_u_flip_at(t);
        sp.u_flip_cur = u_flip;

        float th = sp.th;
        float om = sp.om;
        float v_par = vx * ct + vy * st;
        float v_perp = -vx * st + vy * ct;
        float f_fwd = 0.0080f * (m0 - m1);
        float tau_yaw = 0.055f * (m2 - m3);
        float v_par_n = (1.0f - 0.12f) * v_par + f_fwd;
        float v_perp_n = (1.0f - 0.48f) * v_perp;
        vx = (v_par_n * ct - v_perp_n * st) + fw_x;
        vy = (v_par_n * st + v_perp_n * ct) + fw_y;
        px = px + vx;
        py = py + vy;
        om = (1.0f - 0.25f) * om + tau_yaw;
        th = th + om;
        while (th > V52_PI_F) th -= V52_TWO_PI_F;
        while (th <= -V52_PI_F) th += V52_TWO_PI_F;
        sp.th = th;
        sp.om = om;

        if (px > 1.0f) { px = 1.0f; vx = -0.5f * vx; }
        else if (px < -1.0f) { px = -1.0f; vx = -0.5f * vx; }
        if (py > 1.0f) { py = 1.0f; vy = -0.5f * vy; }
        else if (py < -1.0f) { py = -1.0f; vy = -0.5f * vy; }
        sp.x = px;
        sp.y = py;
        sp.vx = vx;
        sp.vy = vy;

        float st_new, ct_new;
        evo_sincos_pi(th, st_new, ct_new);
        ex_b = px + 0.14f * ct_new;
        ey_b = py + 0.14f * st_new;
        sp.eat_x_cur = ex_b;
        sp.eat_y_cur = ey_b;
    }
    ex_b = __shfl_sync(0xFFFFFFFFu, ex_b, 0);
    ey_b = __shfl_sync(0xFFFFFFFFu, ey_b, 0);

    if (lane < N_BLOBS) {
        float dx = ex_b - sp.cx[lane];
        float dy = ey_b - sp.cy[lane];
        float d2 = dx * dx + dy * dy;
        float q = fmaxf(0.0f, 1.0f - d2 / 0.2304f);
        s_xraw[lane] = sp.E[lane] * (q * q);
    }
    __syncwarp(0xFFFFFFFFu);

    if (lane == 0) {
        float r_a = (s_xraw[0] + s_xraw[1]) + s_xraw[2];
        float r_b = (s_xraw[3] + s_xraw[4]) + s_xraw[5];
        float s_val = sp.s0_val * u_flip;
        float pos_s = fmaxf(0.0f, s_val);
        float neg_s = fmaxf(0.0f, -s_val);
        float g_food = pos_s * r_a + neg_s * r_b;
        float g_pois = neg_s * r_a + pos_s * r_b;

        float s_pre = fmaxf(0.0f, sp.s - (V52_DELTA_BMR + e_eff));
        float s_raw = s_pre + V52_ALPHA_EAT * g_food;
        float s_nxt = fminf(1.0f, fmaxf(0.0f, s_raw));
        float ovf = fmaxf(0.0f, s_raw - 1.0f);

        float f_pre = v52_f_sat(s_pre, 0.0f);
        float f_nxt = v52_f_sat(s_nxt, ovf);
        float dH = V52_H_SCALE * (f_nxt - V52_C_POIS * g_pois);
        float d_eat = (f_nxt - f_pre) - V52_C_POIS * g_pois;
        float g_good = tanhf(V52_K_INTERO * fmaxf(0.0f, d_eat));
        float g_bad = tanhf(V52_K_INTERO * fmaxf(0.0f, -d_eat));

        sp.s = s_nxt;
        sp.last_good = g_good;
        sp.last_bad = g_bad;
        sp.r_true_cur = dH;
        sp.e_eff_cur = e_eff;
        sp.food_eat_cur = g_food;
        sp.pois_eat_cur = g_pois;
        sp.food_cur = g_good;
        sp.pois_cur = g_bad;
    }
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
    const float* s_p_cur
) {
    if (lane == 0) {
        int ep = (t / V52_FLIP_PERIOD) & 3;
        float dH = sp.r_true_cur;

        sp.r_sum += dH;
        if (ep == 0) {
            sp.s0_sum += dH;
            sp.s0_cnt += 1;
        } else if (ep == 1) {
            sp.s1_sum += dH;
            sp.s1_cnt += 1;
        } else if (ep == 2) {
            sp.s2_sum += dH;
            sp.s2_cnt += 1;
        } else {
            sp.s3_sum += dH;
            sp.s3_cnt += 1;
        }
        if (t >= V52_FLIP_PERIOD && (t % V52_FLIP_PERIOD) < 240) {
            sp.flip_sum += dH;
            sp.flip_cnt += 1;
        }

        float sv = sp.s;
        sp.s_sum += sv;
        if (sv < V52_S_BAND_LO_F) {
            sp.starve_cnt += 1;
        } else if (sv > V52_S_BAND_HI_F) {
            sp.bloat_cnt += 1;
        } else {
            sp.in_band_cnt += 1;
        }
        sp.food_eat_sum += sp.food_eat_cur;
        sp.poison_eat_sum += sp.pois_eat_cur;
        sp.food_sum += sp.food_cur;
        sp.pois_sum += sp.pois_cur;
        sp.eff_sum += sp.e_eff_cur;

        float abs_p = fmaxf(fabsf(sp.x), fabsf(sp.y));
        if (abs_p > 0.85f) sp.wall_cnt += 1;
        if (abs_p > sp.max_abs_p) sp.max_abs_p = abs_p;
        sp.speed_sum += sqrtf(sp.vx * sp.vx + sp.vy * sp.vy);

        if (rec_rew != nullptr) {
            rec_rew[(size_t)b * (size_t)rec_T + (size_t)(t - t_rec_base)] = dH;
        }
    }
    __syncwarp(0xFFFFFFFFu);

    evo_pond_deplete_respawn_warp(lane, sp, s_xraw);

    if (lane == 0 && traj_buf != nullptr && traj_stride > 0 && t >= t_traj_first && ((t - t_traj_first) % traj_stride) == 0) {
        int s_idx = (t - t_traj_first) / traj_stride;
        if (s_idx < traj_S) {
            float* dst = traj_buf + (((size_t)b * (size_t)traj_S + (size_t)s_idx) * (size_t)TRAJ_PACK_DIM);
            dst[0] = sp.x;
            dst[1] = sp.y;
            dst[2] = sp.th;
            #pragma unroll
            for (int m = 0; m < N_BLOBS; ++m) {
                dst[3 + m] = sp.cx[m];
                dst[9 + m] = sp.cy[m];
                dst[15 + m] = sp.E[m];
            }
            dst[21] = 1.0f;
            dst[22] = sp.u_flip_cur;
            dst[23] = s_h_nxt[P_DIM + N_MID + sp.inv_mot_perm[0]];
            dst[24] = s_h_nxt[P_DIM + N_MID + sp.inv_mot_perm[1]];
            dst[25] = s_h_nxt[P_DIM + N_MID + sp.inv_mot_perm[2]];
            dst[26] = s_h_nxt[P_DIM + N_MID + sp.inv_mot_perm[3]];
            dst[27] = sp.r_true_cur;
            dst[28] = sp.s;
            dst[29] = sp.r_true_cur;
        }
    }

    if (t + 1 < t_end) {
        evo_world_write_obs_warp(
            lane, b, t + 1, flags, shuf_B, shuf_t_base, shuf_T,
            shuf_intero_ext, sp, s_xraw, s_h_nxt, s_p_nxt, s_p_cur
        );
    } else {
#if ACT_MODE == ACT_LIF
        if (lane < P_DIM) {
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
    #pragma unroll
    for (int m = 0; m < N_BLOBS; ++m) {
        bb[m] = sp.cx[m];
        bb[6 + m] = sp.cy[m];
        bb[12 + m] = sp.E[m];
    }
    g_pond_i32[b * 2 + 0] = (int)sp.grow_mask;
    g_pond_i32[b * 2 + 1] = (int)sp.rng_cnt;

    float* ba = g_pond_acc + (size_t)b * (size_t)POND_ACC_DIM;
    ba[0] = sp.r_sum;
    ba[1] = sp.s0_sum;
    ba[2] = sp.s1_sum;
    ba[3] = sp.s2_sum;
    ba[4] = sp.s3_sum;
    ba[5] = sp.flip_sum;
    ba[6] = sp.s_sum;
    ba[7] = (float)sp.in_band_cnt;
    ba[8] = (float)sp.bloat_cnt;
    ba[9] = (float)sp.starve_cnt;
    ba[10] = sp.food_eat_sum;
    ba[11] = sp.poison_eat_sum;
    ba[12] = sp.food_sum;
    ba[13] = sp.pois_sum;
    ba[14] = sp.eff_sum;
    ba[15] = (float)sp.wall_cnt;
    ba[16] = (float)sp.resp_cnt;
    ba[17] = sp.speed_sum;
    ba[18] = sp.max_abs_p;
    ba[19] = (float)sp.mot_sat_cnt;
    ba[20] = (float)sp.s0_cnt;
    ba[21] = (float)sp.s1_cnt;
    ba[22] = (float)sp.s2_cnt;
    ba[23] = (float)sp.s3_cnt;
    ba[24] = (float)sp.flip_cnt;
    ba[25] = sp.s;
    ba[26] = sp.last_good;
    ba[27] = sp.last_bad;

#if !NO_ABL
    if (g_mot_max_abs != nullptr) {
        #pragma unroll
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
    (void)g_inv_mot_perm;
    (void)g_sens_perm;
    evo_world_flush_smem(b, sp, g_mot_max_abs, EVO_WORLD_OUT_ARGS_PASS);
}
"""

    return {
        "world_id": V52_WORLD_ID,
        "kernel_tag_suffix": V52_WORLD_ID,
        "pose_dim": 6,
        "traj_pack_dim": 30,
        "acc_keys": V52_CUDA_ACC_KEYS,
        "acc_defaults": dict(V52_CUDA_ACC_DEFAULTS),
        "ablate_flags": dict(V52_ABLATE_FLAGS),
        "const_tensor_names": V52_CONST_TENSOR_NAMES,
        "defines_cu": defines_cu,
        "helpers_cu": helpers_cu,
        "pack_cuda_args": pack_cuda_args,
        "unpack_summary_from_acc": unpack_summary_from_acc,
    }


get_cuda_world_snippet = get_v52_cuda_world_snippet


# ---------------------------------------------------------------------------
# WorldSpec & WorldEntry Registration
# ---------------------------------------------------------------------------

WORLD_SPEC = WorldSpec(
    world_id=V52_WORLD_ID,
    display_name="PondWorld V5.2 (2-Variable Satiety-Health Fish)",
    world_kind="pond",
    n_sens_ports=V52_P_SENS,
    n_out_ports=V52_A_PORTS,
    provides_external_r_env=False,
    supported_bodies=("fish",),
    horizon_ticks=V52_T_TOTAL,
    has_cuda_snippet=True,
    description=(
        "Fogless fish-only 2D pond with 2 physiological variables (satiety s and "
        "health H), smooth unimodal health band, effort-in-burn, 1800-tick continuous "
        "cosine flips, pure instantaneous Zone-4 eating feedback, and Warp-25 CUDA snippet."
    ),
)

WORLD_ENTRY = WorldEntry(
    spec=WORLD_SPEC,
    world_cls=PondWorldV52,
    build_batch=build_v52_pond_batch,
    repeat_batch=repeat_v52_pond_batch,
    index_select_batch=index_select_v52_pond_batch,
    flip_polarity=flip_v52_pond_polarity,
    permute_ports=permute_v52_pond_ports,
    run_controller=run_pond_v52_controller,
    verify_baselines=verify_v52_pond_baselines,
    cuda_snippet_fn=get_v52_cuda_world_snippet,
)


__all__ = [
    "WORLD_SPEC",
    "WORLD_ENTRY",
    "V52_WORLD_ID",
    "V52_BODY_FISH",
    "V52_BODY_NAMES",
    "V52_BODY_MAP",
    "V52_P_SENS",
    "V52_A_PORTS",
    "V52_N_BLOBS",
    "V52_N_BLOBS_PER_CLASS",
    "V52_T_TOTAL",
    "V52_FLIP_PERIOD",
    "V52_FLIP_CYCLE",
    "V52_FLIP_HALF",
    "V52_ZERO_H_PERIOD",
    "V52_R_MOUTH_FISH",
    "V52_R_EAT",
    "V52_KAPPA_EAT",
    "V52_E_MIN",
    "V52_GROW_STEP",
    "V52_F_MAX",
    "V52_TAU_MAX",
    "V52_GAMMA_PAR",
    "V52_GAMMA_PERP",
    "V52_GAMMA_OM",
    "V52_WALL_MARGIN",
    "V52_K_WALL",
    "V52_R_ANT",
    "V52_SIGMA_ODOR",
    "V52_KAPPA_ODOR",
    "V52_SIGMA_WALL",
    "V52_BLOB_BOUND",
    "V52_INIT_R_MIN",
    "V52_INIT_R_MAX",
    "V52_INIT_ALPHA_JITTER",
    "V52_RESPAWN_CANDS",
    "V52_RESPAWN_BODY_DIST",
    "V52_RESPAWN_BLOB_DIST",
    "V52_WALL_HARD_BOUNCE",
    "V52_RAY_EPS",
    "V52_RAY_INF",
    "V52_R_EAT_SQ_F32",
    "V52_TWO_SIGMA_ODOR_SQ_F32",
    "V52_TWO_SIGMA_WALL_SQ_F32",
    "V52_S_INIT",
    "V52_DELTA_BMR",
    "V52_C_EFF_SAT",
    "V52_ALPHA_EAT",
    "V52_S_OPT",
    "V52_K_LO",
    "V52_K_HI",
    "V52_C_POIS",
    "V52_H_SCALE",
    "V52_K_INTERO",
    "V52_S_BAND_LO",
    "V52_S_BAND_HI",
    "EVAL_WORLD_SEEDS",
    "VAL_DEV_SEEDS",
    "V52_EVAL_WORLD_SEEDS",
    "V52_VAL_DEV_SEEDS",
    "V52_CONTROLLERS",
    "V52_ACTUATORS",
    "V52_ACCUM_KEYS",
    "V52_CUDA_ACC_KEYS",
    "V52_CUDA_ACC_DEFAULTS",
    "V52_ABL_NO_PLAST",
    "V52_ABL_FREEZE_MID",
    "V52_ABL_FREEZE_MID_PLAST",
    "V52_ABL_OMIT_SENS",
    "V52_ABL_OMIT_SATIETY",
    "V52_ABL_OMIT_CTX",
    "V52_ABL_ZERO_H_MID",
    "V52_ABL_NO_REWIRE",
    "V52_ABL_INHIB",
    "V52_ABL_OMIT_INTERO",
    "V52_ABL_ZERO_GLOB",
    "V52_ABL_ZERO_SEMI",
    "V52_ABL_OMIT_BODY",
    "V52_ABLATE_FLAGS",
    "V52_CONST_TENSOR_NAMES",
    "PondV52Batch",
    "PondBatch",
    "PondWorldV52",
    "PondWorld",
    "normalize_body_mode",
    "balanced_polarities",
    "build_v52_pond_batch",
    "repeat_v52_pond_batch",
    "repeat_pond_v52_batch",
    "repeat_pond_batch",
    "index_select_v52_pond_batch",
    "index_select_pond_v52_batch",
    "index_select_pond_batch",
    "flip_v52_pond_polarity",
    "flip_pond_v52_batch_polarity",
    "flip_pond_batch_polarity",
    "permute_v52_pond_ports",
    "permute_pond_v52_batch_ports",
    "splitmix32_hash_u32",
    "splitmix32_step_u32",
    "splitmix32_step_batch_u32",
    "u_flip_v52",
    "u_season_v52",
    "v_fog_v52",
    "f_sat_v52",
    "unpack_summary_from_acc",
    "run_pond_v52_controller",
    "run_pond_controller",
    "verify_v52_pond_baselines",
    "pack_cuda_args",
    "get_v52_cuda_world_snippet",
    "get_cuda_world_snippet",
]
