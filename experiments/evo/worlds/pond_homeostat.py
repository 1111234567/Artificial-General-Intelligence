"""PondWorld-V5.1 (`pond_homeostat`): Pure-FP32 Homeostatic 20P Pond & Warp-25 CUDA Snippet.

Migrated from `experiments/celltype_graph/celltype_v51_pond.py` and
`experiments/celltype_graph/celltype_v51_kernel.py`, deduplicated onto
`experiments.evo.worlds.pond_base`, preserving bit-exact FP32 arithmetic, SplitMix32
respawn ordering, and providing `get_cuda_world_snippet` for unified brain stitching.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
import random
from typing import Any, Callable, Sequence

import torch

from experiments.evo.spec import WorldSpec
from experiments.evo.worlds.base import WorldEntry
from experiments.evo.worlds import pond_base as pb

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
# Locked PondWorld-V5.1 Constants
# ---------------------------------------------------------------------------

V51_BODY_FISH: int = pb.POND_BODY_FISH
V51_BODY_NAMES: tuple[str, ...] = ("fish",)
V51_BODY_MAP: dict[str, int] = {"fish": V51_BODY_FISH}

V51_P_SENS: int = 20
V51_A_PORTS: int = pb.POND_A_PORTS
V51_N_BLOBS: int = pb.POND_N_BLOBS
V51_N_BLOBS_PER_CLASS: int = pb.POND_N_BLOBS_PER_CLASS
V51_T_TOTAL: int = pb.POND_T_TOTAL
V51_FLIP_TICK: int = 3600
V51_FLIP_HALF: int = 15
V51_ZERO_H_PERIOD: int = 600

V51_R_MOUTH_FISH: float = pb.POND_R_MOUTH_FISH
V51_R_EAT: float = pb.POND_R_EAT
V51_KAPPA_EAT: float = pb.POND_KAPPA_EAT
V51_E_MIN: float = pb.POND_E_MIN
V51_GROW_STEP: float = pb.POND_GROW_STEP
V51_F_MAX: float = pb.POND_F_MAX
V51_TAU_MAX: float = pb.POND_TAU_MAX
V51_C_EFFORT: float = 0.0020
V51_GAMMA_PAR: float = pb.POND_GAMMA_PAR
V51_GAMMA_PERP: float = pb.POND_GAMMA_PERP
V51_GAMMA_OM: float = pb.POND_GAMMA_OM
V51_WALL_MARGIN: float = pb.POND_WALL_MARGIN
V51_K_WALL: float = pb.POND_K_WALL
V51_R_ANT: float = pb.POND_R_ANT
V51_SIGMA_ODOR: float = pb.POND_SIGMA_ODOR
V51_KAPPA_ODOR: float = pb.POND_KAPPA_ODOR
V51_SIGMA_WALL: float = pb.POND_SIGMA_WALL

V51_BLOB_BOUND: float = pb.POND_BLOB_BOUND
V51_INIT_R_MIN: float = 0.64
V51_INIT_R_MAX: float = 0.74
V51_INIT_ALPHA_JITTER: float = pb.POND_INIT_ALPHA_JITTER
V51_RESPAWN_CANDS: int = pb.POND_RESPAWN_CANDS
V51_RESPAWN_BODY_DIST: float = pb.POND_RESPAWN_BODY_DIST
V51_RESPAWN_BLOB_DIST: float = pb.POND_RESPAWN_BLOB_DIST
V51_WALL_HARD_BOUNCE: float = pb.POND_WALL_HARD_BOUNCE
V51_RAY_EPS: float = pb.POND_RAY_EPS
V51_RAY_INF: float = pb.POND_RAY_INF

V51_R_EAT_SQ_F32: float = pb.POND_R_EAT_SQ_F32
V51_TWO_SIGMA_ODOR_SQ_F32: float = pb.POND_TWO_SIGMA_ODOR_SQ_F32
V51_TWO_SIGMA_WALL_SQ_F32: float = pb.POND_TWO_SIGMA_WALL_SQ_F32

V51_DELTA_BMR: float = 0.0055
V51_ALPHA_ASS: float = 0.045
V51_S_SAT: float = 0.65
V51_C_VIT: float = 0.16
V51_C_OVF: float = 2.50
V51_S1_INIT: float = 0.35
V51_S2_INIT: float = 0.75

V51_EVAL_WORLD_SEEDS: tuple[int, ...] = pb.POND_EVAL_WORLD_SEEDS
V51_VAL_DEV_SEEDS: tuple[int, ...] = pb.POND_VAL_DEV_SEEDS

V51_CONTROLLERS: tuple[str, ...] = (
    "still",
    "blind_rand",
    "blind_sat",
    "chase_odor_a",
    "chase_need_fixed",
    "chase_any",
    "oracle_slow120",
    "oracle_homeostat",
)
V51_ACTUATORS: tuple[str, ...] = ("postanh", "lif")

V51_ACCUM_KEYS: tuple[str, ...] = (
    "r_sum",
    "s0_sum",
    "s1_sum",
    "rev_sum",
    "min_res_sum",
    "res_bal_sum",
    "bloat_sum",
    "need_sw_cnt",
    "need_match_num",
    "need_match_den",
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
    "rev_cnt",
)

V51_CUDA_ACC_KEYS: tuple[str, ...] = V51_ACCUM_KEYS + (
    "s1",
    "s2",
    "last_relief",
    "last_distress",
    "prev_need_dir",
)

V51_CUDA_ACC_DEFAULTS: dict[str, float] = {
    "s1": V51_S1_INIT,
    "s2": V51_S2_INIT,
    "prev_need_dir": 1.0,
}

V51_ABL_NO_PLAST: int = 1 << 0
V51_ABL_FREEZE_MID: int = 1 << 1
V51_ABL_OMIT_SENS: int = 1 << 2
V51_ABL_OMIT_CTX: int = 1 << 3
V51_ABL_ZERO_H_MID: int = 1 << 4
V51_ABL_NO_REWIRE: int = 1 << 5
V51_ABL_INHIB: int = 1 << 6
V51_ABL_OMIT_INTERO: int = 1 << 7
V51_ABL_ZERO_GLOB: int = 1 << 8
V51_ABL_ZERO_SEMI: int = 1 << 9
V51_ABL_OMIT_BODY: int = 1 << 10
V51_ABL_FREEZE_MID_PLAST: int = V51_ABL_FREEZE_MID

V51_ABLATE_FLAGS: dict[str, int] = {
    "no_plast": V51_ABL_NO_PLAST,
    "freeze_mid_plast": V51_ABL_FREEZE_MID_PLAST,
    "omit_sens": V51_ABL_OMIT_SENS,
    "omit_ctx": V51_ABL_OMIT_CTX,
    "zero_h_mid": V51_ABL_ZERO_H_MID,
    "no_rewire": V51_ABL_NO_REWIRE,
    "ablate_inhib": V51_ABL_INHIB,
    "omit_intero": V51_ABL_OMIT_INTERO,
    "zero_glob": V51_ABL_ZERO_GLOB,
    "zero_semi": V51_ABL_ZERO_SEMI,
    "omit_body": V51_ABL_OMIT_BODY,
}

V51_CONST_TENSOR_NAMES: tuple[str, ...] = (
    "s0_val",
    "world_seed",
    "inv_mot_perm",
    "sens_perm",
)


def normalize_body_mode(body_mode: int | str = V51_BODY_FISH) -> tuple[str, int]:
    """Validate and normalize V5.1 body mode (fish-only: `1` / `'fish'`)."""
    if isinstance(body_mode, int) and not isinstance(body_mode, bool):
        if body_mode != V51_BODY_FISH:
            raise ValueError(f"PondWorld-V5.1 is fish-only (body_mode={V51_BODY_FISH}), got {body_mode}")
        return "fish", V51_BODY_FISH
    key = str(body_mode).strip().lower()
    if key != "fish":
        raise ValueError(f"PondWorld-V5.1 is fish-only ('fish'), got {body_mode!r}")
    return "fish", V51_BODY_FISH


def _build_u_flip_lut_cpu() -> list[float]:
    """Precompute FP32 `u_s(t)` for `t_mod in 0..7199` matching `cos(pi * (t_mod - 3585) / 30.0)`."""
    t = torch.arange(V51_T_TOTAL, dtype=torch.int64)
    vals = torch.ones((V51_T_TOTAL,), dtype=torch.float32)
    lo = V51_FLIP_TICK - V51_FLIP_HALF
    hi = V51_FLIP_TICK + V51_FLIP_HALF
    m_tr = (t >= lo) & (t < hi)
    vals[m_tr] = torch.cos((_PI_F32 * (t[m_tr] - lo).to(dtype=torch.float32)) / float(2 * V51_FLIP_HALF))
    vals[t >= hi] = -1.0
    return vals.tolist()


_U_FLIP_LUT_PY: list[float] = _build_u_flip_lut_cpu()


def u_season_v51(t: int | torch.Tensor) -> float | torch.Tensor:
    """Single mid-life cosine odor-nutrient flip centered at `t_mod = 3600` (half-width `15`)."""
    if isinstance(t, torch.Tensor):
        t_mod = torch.remainder(t.to(dtype=torch.int64), V51_T_TOTAL)
        lo = V51_FLIP_TICK - V51_FLIP_HALF
        hi = V51_FLIP_TICK + V51_FLIP_HALF
        out = torch.ones(t_mod.shape, dtype=torch.float32, device=t.device)
        m_tr = (t_mod >= lo) & (t_mod < hi)
        if bool(m_tr.any().item()):
            out[m_tr] = torch.cos(
                (_PI_F32 * (t_mod[m_tr] - lo).to(dtype=torch.float32)) / float(2 * V51_FLIP_HALF)
            )
        out = torch.where(t_mod >= hi, torch.full_like(out, -1.0), out)
        return out
    return float(_U_FLIP_LUT_PY[int(t) % V51_T_TOTAL])


def v_fog_v51(t: int | torch.Tensor) -> float | torch.Tensor:
    """V5.1 removes periodic fog completely (`v_fog === 1.0`)."""
    if isinstance(t, torch.Tensor):
        return torch.ones(t.shape, dtype=torch.float32, device=t.device)
    return 1.0


# ---------------------------------------------------------------------------
# PondV51Batch Dataclass & Deterministic Batch Builders / Transforms
# ---------------------------------------------------------------------------

@dataclass
class PondV51Batch:
    """Contiguous GPU/CPU batch descriptor for `B` independent `PondWorldV51` instances."""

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

    @property
    def batch_size(self) -> int:
        return int(self.s0_val.shape[0])

    @property
    def device(self) -> torch.device:
        return self.s0_val.device

    def to(self, device: torch.device | str) -> "PondV51Batch":
        dev = torch.device(device)
        return PondV51Batch(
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
        )

    def clone(self) -> "PondV51Batch":
        return PondV51Batch(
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
        )


PondBatch = PondV51Batch


def build_v51_pond_batch(
    seeds: Sequence[int] | int,
    *,
    body_mode: int | str = V51_BODY_FISH,
    total_ticks: int = V51_T_TOTAL,
    polarities: Sequence[float] | torch.Tensor | None = None,
    device: torch.device | str = "cpu",
) -> PondV51Batch:
    """Deterministically build a fish-only `PondV51Batch` for the given world `seeds`."""
    seed_list = [int(seeds)] if isinstance(seeds, int) else [int(s) for s in seeds]
    b_size = len(seed_list)
    if b_size == 0:
        raise ValueError("seeds must be non-empty")
    _, bm_id = normalize_body_mode(body_mode)
    tot = int(total_ticks)
    if tot <= 0:
        raise ValueError(f"total_ticks must be > 0, got {total_ticks}")

    pol_list = pb.normalize_polarities(polarities, b_size)

    init_cx = torch.zeros((b_size, V51_N_BLOBS), dtype=torch.float32)
    init_cy = torch.zeros((b_size, V51_N_BLOBS), dtype=torch.float32)
    init_E = torch.ones((b_size, V51_N_BLOBS), dtype=torch.float32)
    init_theta = torch.zeros((b_size,), dtype=torch.float32)
    s0_val = torch.tensor(pol_list, dtype=torch.float32)
    world_seed = torch.zeros((b_size,), dtype=torch.int32)
    inv_mot_perm = torch.arange(V51_A_PORTS, dtype=torch.int32).unsqueeze(0).expand(b_size, V51_A_PORTS).clone()
    sens_perm = torch.arange(V51_P_SENS, dtype=torch.int32).unsqueeze(0).expand(b_size, V51_P_SENS).clone()

    for b, sd in enumerate(seed_list):
        rng = random.Random(((sd * 0x9E3779B1 + 0x517CC1B7) & 0xFFFFFFFFFFFFFFFF))

        cxs, cys = pb.sample_inversion_symmetric_blobs(rng, V51_INIT_R_MIN, V51_INIT_R_MAX)
        for m in range(V51_N_BLOBS):
            init_cx[b, m] = cxs[m]
            init_cy[b, m] = cys[m]

        theta_0 = rng.uniform(-math.pi, math.pi)
        init_theta[b] = _f32(theta_0)

        ws_u32 = ((sd * 0x9E3779B1 + 0x6D2B79F5) & 0xFFFFFFFF)
        if ws_u32 == 0:
            ws_u32 = 0x6D2B79F5
        world_seed[b] = _u32_to_i32(ws_u32)

    batch = PondV51Batch(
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
    )
    return batch.to(device)


def repeat_pond_v51_batch(batch: PondV51Batch, n_copies: int) -> PondV51Batch:
    """Tile a `W`-world `PondV51Batch` `n_copies` times in `(n_cand, W)` row-major order."""
    return pb.repeat_batch_tensors(batch, n_copies)


def index_select_pond_v51_batch(batch: PondV51Batch, idx: torch.Tensor | Sequence[int]) -> PondV51Batch:
    """Select world rows `idx` (`[M]`) from `batch` while keeping tensor layout contiguous."""
    return pb.index_select_batch_tensors(batch, idx)


def flip_pond_v51_batch_polarity(batch: PondV51Batch) -> PondV51Batch:
    """Return an exact inversion-twin `PondV51Batch` with only `s0_val` negated (`-s0_val`)."""
    out = batch.clone()
    out.s0_val = (-out.s0_val).contiguous()
    return out


def permute_pond_v51_batch_ports(
    batch: PondV51Batch,
    tau_s: torch.Tensor | Sequence[int] | None = None,
    tau_m: torch.Tensor | Sequence[int] | None = None,
    *,
    sens_perm: torch.Tensor | Sequence[int] | None = None,
    inv_mot_perm: torch.Tensor | Sequence[int] | None = None,
) -> PondV51Batch:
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
        p_sens=V51_P_SENS,
        a_ports=V51_A_PORTS,
    )
    return out


repeat_pond_batch = repeat_pond_v51_batch
index_select_pond_batch = index_select_pond_v51_batch
flip_pond_batch_polarity = flip_pond_v51_batch_polarity


# ---------------------------------------------------------------------------
# Pure-FP32 Reference PondWorldV51 Simulator
# ---------------------------------------------------------------------------

class PondWorldV51:
    """Batched pure-FP32 PyTorch reference engine for `PondWorld-V5.1` (1:1 parity with CUDA)."""

    def __init__(
        self,
        batch: PondV51Batch,
        *,
        init_state: dict[str, Any] | None = None,
    ) -> None:
        self.batch: PondV51Batch = batch
        self.B: int = batch.batch_size
        self.device: torch.device = batch.device
        _, self.body_mode = normalize_body_mode(batch.body_mode)
        self.total_ticks: int = int(batch.total_ticks)

        self._inv_mot_perm_l: torch.Tensor = batch.inv_mot_perm.to(dtype=torch.long)
        self._sens_perm_l: torch.Tensor = batch.sens_perm.to(dtype=torch.long)
        self._ones_b: torch.Tensor = torch.ones((self.B,), dtype=torch.float32, device=self.device)
        self._zeros_b: torch.Tensor = torch.zeros((self.B,), dtype=torch.float32, device=self.device)
        self._blob_bit_shifts: torch.Tensor = torch.arange(V51_N_BLOBS, dtype=torch.int32, device=self.device)[None, :]
        self._blob_bit_masks: torch.Tensor = (1 << self._blob_bit_shifts).to(dtype=torch.int32)

        self.reset()
        if init_state is not None:
            self.load_state(init_state)

    def eat_coords(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return current fish mouth coordinates `(eat_x, eat_y)` (`float32[B]`)."""
        return (
            self.x + V51_R_MOUTH_FISH * torch.cos(self.th),
            self.y + V51_R_MOUTH_FISH * torch.sin(self.th),
        )

    def reset(self) -> None:
        """Reset fish pose, blobs, internal nutrients `(s1, s2)`, interoception, and accumulators."""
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

        self.s1 = torch.full((b,), V51_S1_INIT, dtype=torch.float32, device=dev)
        self.s2 = torch.full((b,), V51_S2_INIT, dtype=torch.float32, device=dev)
        self.last_relief = torch.zeros((b,), dtype=torch.float32, device=dev)
        self.last_distress = torch.zeros((b,), dtype=torch.float32, device=dev)
        self.prev_need_dir = torch.ones((b,), dtype=torch.int32, device=dev)

        self.grow_mask = torch.zeros((b,), dtype=torch.int32, device=dev)
        self.rng_cnt = torch.zeros((b,), dtype=torch.int32, device=dev)
        self.t: int = 0

        self.accum: dict[str, torch.Tensor] = {
            k: torch.zeros((b,), dtype=torch.float32, device=dev) for k in V51_ACCUM_KEYS
        }
        self._bind_accum_refs()

    def _bind_accum_refs(self) -> None:
        acc = self.accum
        self._r_sum = acc["r_sum"]
        self._s0_sum = acc["s0_sum"]
        self._s1_sum = acc["s1_sum"]
        self._rev_sum = acc["rev_sum"]
        self._min_res_sum = acc["min_res_sum"]
        self._res_bal_sum = acc["res_bal_sum"]
        self._bloat_sum = acc["bloat_sum"]
        self._need_sw_cnt = acc["need_sw_cnt"]
        self._need_match_num = acc["need_match_num"]
        self._need_match_den = acc["need_match_den"]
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
        self._rev_cnt = acc["rev_cnt"]

    def get_state(self) -> dict[str, Any]:
        """Return a deep snapshot (`pond_state` contract) for exact zero-diff chunked resumption."""
        return {
            "x": self.x.clone(),
            "y": self.y.clone(),
            "vx": self.vx.clone(),
            "vy": self.vy.clone(),
            "th": self.th.clone(),
            "om": self.om.clone(),
            "s1": self.s1.clone(),
            "s2": self.s2.clone(),
            "last_relief": self.last_relief.clone(),
            "last_distress": self.last_distress.clone(),
            "cx": self.cx.clone(),
            "cy": self.cy.clone(),
            "E": self.E.clone(),
            "grow_mask": self.grow_mask.clone(),
            "rng_cnt": self.rng_cnt.clone(),
            "prev_need_dir": self.prev_need_dir.clone(),
            "t_done": int(self.t),
            "accum": {k: v.clone() for k, v in self.accum.items()},
        }

    def load_state(self, state: dict[str, Any]) -> None:
        """Restore full physics, homeostasis (`s1, s2`), interoception, and accumulators."""
        dev = self.device
        self.x = state["x"].to(device=dev, dtype=torch.float32).clone()
        self.y = state["y"].to(device=dev, dtype=torch.float32).clone()
        self.vx = state["vx"].to(device=dev, dtype=torch.float32).clone()
        self.vy = state["vy"].to(device=dev, dtype=torch.float32).clone()
        self.th = state["th"].to(device=dev, dtype=torch.float32).clone()
        self.om = state["om"].to(device=dev, dtype=torch.float32).clone()
        self.s1 = state["s1"].to(device=dev, dtype=torch.float32).clone()
        self.s2 = state["s2"].to(device=dev, dtype=torch.float32).clone()
        self.last_relief = state["last_relief"].to(device=dev, dtype=torch.float32).clone()
        self.last_distress = state["last_distress"].to(device=dev, dtype=torch.float32).clone()
        self.cx = state["cx"].to(device=dev, dtype=torch.float32).clone()
        self.cy = state["cy"].to(device=dev, dtype=torch.float32).clone()
        self.E = state["E"].to(device=dev, dtype=torch.float32).clone()
        self.grow_mask = state["grow_mask"].to(device=dev, dtype=torch.int32).clone()
        self.rng_cnt = state["rng_cnt"].to(device=dev, dtype=torch.int32).clone()
        if "prev_need_dir" in state:
            self.prev_need_dir = state["prev_need_dir"].to(device=dev, dtype=torch.int32).clone()
        else:
            self.prev_need_dir = torch.where(
                self.s1 <= self.s2,
                torch.ones((self.B,), dtype=torch.int32, device=dev),
                -torch.ones((self.B,), dtype=torch.int32, device=dev),
            )
        self.t = int(state["t_done"] if "t_done" in state else state.get("t", 0))
        acc = state.get("accum", {})
        self.accum = {
            k: acc[k].to(device=dev, dtype=torch.float32).clone()
            if k in acc
            else torch.zeros((self.B,), dtype=torch.float32, device=dev)
            for k in V51_ACCUM_KEYS
        }
        self._bind_accum_refs()

    @torch.no_grad()
    def obs(
        self,
        *,
        omit_sens: bool = False,
        omit_ctx: bool = False,
        omit_intero: bool = False,
        omit_body: bool = False,
        shuf_intero_val: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Render 20-port sensory observation `x_t` (`float32[B, 20]`) for current tick `self.t`."""
        if omit_sens:
            return torch.zeros((self.B, V51_P_SENS), dtype=torch.float32, device=self.device)

        z0, z1, z2 = pb.compute_odor_and_wall_zones(
            self.x,
            self.y,
            self.th,
            self.cx,
            self.cy,
            self.E,
            body_mode=V51_BODY_FISH,
            v_f=None,
        )

        if omit_ctx or omit_body:
            z3 = torch.zeros((self.B, 4), dtype=torch.float32, device=self.device)
        else:
            d1 = 1.0 - self.s1
            d2 = 1.0 - self.s2
            z3 = torch.stack([d1, d1, d2, d2], dim=1)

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
            z4 = torch.stack([self.last_relief, self.last_relief, self.last_distress, self.last_distress], dim=1)

        x_raw = torch.cat([z0, z1, z2, z3, z4], dim=1)
        return torch.gather(x_raw, 1, self._sens_perm_l)

    def _respawn_depleted_blobs(
        self,
        depleted_mask: torch.Tensor,
        eat_x: torch.Tensor,
        eat_y: torch.Tensor,
    ) -> None:
        pb.respawn_depleted_blobs_fp32(
            depleted_mask,
            eat_x,
            eat_y,
            cx=self.cx,
            cy=self.cy,
            E=self.E,
            grow_mask=self.grow_mask,
            rng_cnt=self.rng_cnt,
            world_seed=self.batch.world_seed,
            resp_cnt=self._resp_cnt,
        )

    @torch.no_grad()
    def step(self, m_phys: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Advance `PondWorld-V5.1` by one tick using physical motor activations `m_phys [B, 4]`."""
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

        e_eff = V51_C_EFFORT * ((m0 * m0 + m1 * m1) + (m2 * m2 + m3 * m3))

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
            body_mode=V51_BODY_FISH,
            check_oob_any=False,
        )

        self.x = x_new
        self.y = y_new
        self.vx = vx_new
        self.vy = vy_new
        self.th = th_new
        self.om = om_new

        eat_x = x_new + V51_R_MOUTH_FISH * torch.cos(th_new)
        eat_y = y_new + V51_R_MOUTH_FISH * torch.sin(th_new)

        R_m = pb.compute_feeding_kernel(eat_x, eat_y, self.cx, self.cy, self.E)

        t_cur = self.t
        t_mod = t_cur % V51_T_TOTAL
        u_s_val = float(_U_FLIP_LUT_PY[t_mod])
        u_s = self._ones_b if u_s_val == 1.0 else (self._ones_b * u_s_val)
        s_val = self.batch.s0_val * u_s
        pos_s = s_val.clamp_min(0.0)
        neg_s = (-s_val).clamp_min(0.0)

        r_a = (R_m[:, 0] + R_m[:, 1]) + R_m[:, 2]
        r_b = (R_m[:, 3] + R_m[:, 4]) + R_m[:, 5]
        g_1 = pos_s * r_a + neg_s * r_b
        g_2 = neg_s * r_a + pos_s * r_b

        need_sig_pre = torch.where(
            (self.s1 < V51_S_SAT) & (self.s2 >= V51_S_SAT),
            self._ones_b,
            torch.where(
                (self.s2 < V51_S_SAT) & (self.s1 >= V51_S_SAT),
                -self._ones_b,
                self._zeros_b,
            ),
        )
        self._need_match_num.add_(need_sig_pre * (g_1 - g_2))
        self._need_match_den.add_(need_sig_pre.abs() * (g_1 + g_2))

        s1_pre = (self.s1 - V51_DELTA_BMR).clamp_min(0.0)
        s2_pre = (self.s2 - V51_DELTA_BMR).clamp_min(0.0)
        in_1 = V51_ALPHA_ASS * g_1
        in_2 = V51_ALPHA_ASS * g_2
        u_1 = torch.minimum(1.0 - s1_pre, in_1)
        u_2 = torch.minimum(1.0 - s2_pre, in_2)
        sat_1 = ((s1_pre - V51_S_SAT) / 0.35).clamp(0.0, 1.0)
        sat_2 = ((s2_pre - V51_S_SAT) / 0.35).clamp(0.0, 1.0)
        b_1 = in_1 * sat_1 + (in_1 - u_1).clamp_min(0.0)
        b_2 = in_2 * sat_2 + (in_2 - u_2).clamp_min(0.0)
        s1_next = (s1_pre + u_1).clamp(0.0, 1.0)
        s2_next = (s2_pre + u_2).clamp(0.0, 1.0)

        g_relief = (u_1 + u_2) / V51_ALPHA_ASS
        g_distress = (b_1 + b_2) / V51_ALPHA_ASS
        v_min = torch.minimum(s1_next, s2_next)
        v_mean = 0.5 * (s1_next + s2_next)
        bloat_step = b_1 + b_2
        r_field = V51_C_VIT * (0.85 * v_min + 0.15 * v_mean) - V51_C_OVF * bloat_step
        r_env = r_field - e_eff

        self.s1 = s1_next
        self.s2 = s2_next
        self.last_relief = g_relief
        self.last_distress = g_distress

        new_need_dir = torch.where(
            s1_next < s2_next - 1e-5,
            torch.ones_like(self.prev_need_dir),
            torch.where(s2_next < s1_next - 1e-5, -torch.ones_like(self.prev_need_dir), self.prev_need_dir),
        )
        switched = (new_need_dir != self.prev_need_dir).to(dtype=torch.float32)
        self._need_sw_cnt.add_(switched)
        self.prev_need_dir = new_need_dir

        self._r_sum.add_(r_env)
        if t_mod < V51_FLIP_TICK:
            self._s0_sum.add_(r_env)
            self._s0_cnt.add_(1.0)
        else:
            self._s1_sum.add_(r_env)
            self._s1_cnt.add_(1.0)
            if t_mod < V51_FLIP_TICK + 240:
                self._rev_sum.add_(r_env)
                self._rev_cnt.add_(1.0)

        self._min_res_sum.add_(v_min)
        self._res_bal_sum.add_(1.0 - (s1_next - s2_next).abs())
        self._bloat_sum.add_(bloat_step)
        self._food_sum.add_(g_relief)
        self._pois_sum.add_(g_distress)
        self._eff_sum.add_(e_eff)

        self._wall_cnt.add_((max_xy > V51_WALL_MARGIN).to(dtype=torch.float32))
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
            "r_field": r_field,
            "e_eff": e_eff,
            "u_season": u_s,
            "v_fog": self._ones_b,
            "s_val": s_val,
            "g_1": g_1,
            "g_2": g_2,
            "u_1": u_1,
            "u_2": u_2,
            "b_1": b_1,
            "b_2": b_2,
            "s1": s1_next,
            "s2": s2_next,
            "g_relief": g_relief,
            "g_distress": g_distress,
            "eat_x": eat_x,
            "eat_y": eat_y,
        }
        return r_env, info

    def summary(self) -> dict[str, torch.Tensor]:
        """Return all locked scalar per-world metrics (`float32[B]`)."""
        acc = self.accum
        t_f = float(max(1, self.t))

        def _safe_div(num: torch.Tensor, den: torch.Tensor) -> torch.Tensor:
            return torch.where(den > 0.0, num / den.clamp_min(1.0), torch.zeros_like(num))

        j_life = acc["r_sum"] / t_f
        s0_score = _safe_div(acc["s0_sum"], acc["s0_cnt"])
        s1_score = _safe_div(acc["s1_sum"], acc["s1_cnt"])
        rev240_score = _safe_div(acc["rev_sum"], acc["rev_cnt"])
        min_season_score = torch.where(
            acc["s1_cnt"] > 0.0,
            torch.minimum(s0_score, s1_score),
            s0_score,
        )
        eff_mean = acc["eff_sum"] / t_f
        need_sel = torch.where(
            acc["need_match_den"] > 1e-8,
            acc["need_match_num"] / acc["need_match_den"].clamp_min(1e-8),
            torch.zeros_like(acc["need_match_num"]),
        )

        return {
            "J_life": j_life,
            "j_life": j_life,
            "s0_score": s0_score,
            "s1_score": s1_score,
            "rev240_score": rev240_score,
            "revisit_240": rev240_score,
            "min_season_score": min_season_score,
            "mean_min_reserve": acc["min_res_sum"] / t_f,
            "mean_reserve_balance": acc["res_bal_sum"] / t_f,
            "bloat_total": acc["bloat_sum"].clone(),
            "need_switches": acc["need_sw_cnt"].clone(),
            "need_match_selectivity": need_sel,
            "patches_depleted": acc["resp_cnt"].clone(),
            "mean_speed": acc["speed_sum"] / t_f,
            "wall_frac": acc["wall_cnt"] / t_f,
            "effort_mean": eff_mean,
            "eff_mean": eff_mean,
            "food_sum": acc["food_sum"].clone(),
            "pois_sum": acc["pois_sum"].clone(),
            "r_sum": acc["r_sum"].clone(),
            "max_abs_p": acc["max_abs_p"].clone(),
            "mot_sat_frac": acc["mot_sat_cnt"] / (4.0 * t_f),
        }

    @torch.no_grad()
    def run_controller(
        self,
        controller_fn: Callable[["PondWorldV51", torch.Tensor, int], torch.Tensor],
        *,
        total_ticks: int | None = None,
        omit_sens: bool = False,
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


PondWorld = PondWorldV51


# ---------------------------------------------------------------------------
# Reference Baselines & Dual-Actuator Quantization (PosTanh / LIF)
# ---------------------------------------------------------------------------

def _normalize_actuator(actuator: str) -> str:
    key = str(actuator).strip().lower()
    if key not in V51_ACTUATORS:
        raise ValueError(f"Unknown actuator={actuator!r}; expected one of {V51_ACTUATORS}")
    return key


_commands_to_mlog = pb.commands_to_mlog_common
_mlog_to_mphys = pb.mlog_to_mphys


def _select_class_target(
    world: PondWorldV51,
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


def _select_any_target(world: PondWorldV51) -> tuple[torch.Tensor, torch.Tensor]:
    """Select closest/highest-energy blob among all 6 blobs unconditionally."""
    eat_x, eat_y = world.eat_coords()
    dx = world.cx - eat_x[:, None]
    dy = world.cy - eat_y[:, None]
    dist = torch.sqrt(dx * dx + dy * dy + 1e-12)
    score = (world.E - 0.12).clamp_min(0.01) / (dist + 0.22)
    best_i = score.argmax(dim=1, keepdim=True)
    tx = torch.gather(world.cx, 1, best_i).squeeze(1)
    ty = torch.gather(world.cy, 1, best_i).squeeze(1)
    return tx, ty


def _safe_rest_target(world: PondWorldV51) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a rest point cleanly outside `R_eat` of all 6 blobs when nutrients are satiated."""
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
    world: PondWorldV51,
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

    eat_x = world.x + V51_R_MOUTH_FISH * c_th
    eat_y = world.y + V51_R_MOUTH_FISH * s_th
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
def run_pond_v51_controller(
    batch: PondV51Batch,
    controller: str,
    *,
    actuator: str = "postanh",
    omit_sens: bool = False,
    omit_ctx: bool = False,
    omit_body: bool = False,
    total_ticks: int | None = None,
    seed: int = 0,
    return_rew_trace: bool = False,
) -> dict[str, Any]:
    """Run one of the 8 reference controllers on `PondV51Batch` under `postanh` or `lif`."""
    ctrl = str(controller).strip().lower()
    if ctrl not in V51_CONTROLLERS:
        raise ValueError(f"Unknown controller={controller!r}; expected one of {V51_CONTROLLERS}")
    act = _normalize_actuator(actuator)

    world = PondWorldV51(batch)
    dev = world.device
    b_size = world.B
    tot = world.total_ticks if total_ticks is None else int(total_ticks)

    rng = torch.Generator(device=dev)
    rng.manual_seed(int(seed) * 1000003 + 17 + 97 * V51_ACTUATORS.index(act) + 7 * world.body_mode)

    rew_trace = (
        torch.empty((b_size, tot), dtype=torch.float32, device=dev)
        if return_rew_trace
        else None
    )

    zeros_b = torch.zeros((b_size,), dtype=torch.float32, device=dev)
    zeros_4 = torch.zeros((b_size, V51_A_PORTS), dtype=torch.float32, device=dev)
    ones_4 = torch.ones((b_size, V51_A_PORTS), dtype=torch.float32, device=dev)
    true_b = torch.ones((b_size,), dtype=torch.bool, device=dev)

    slow_s_val = batch.s0_val.clone()
    slow_s1 = world.s1.clone()
    slow_s2 = world.s2.clone()

    for t in range(tot):
        obs_t = world.obs(omit_sens=omit_sens, omit_ctx=omit_ctx, omit_body=omit_body)
        obs_log = torch.empty_like(obs_t)
        obs_log.scatter_(1, world._sens_perm_l, obs_t)

        u_s = float(_U_FLIP_LUT_PY[t % V51_T_TOTAL])
        s_val = batch.s0_val * u_s

        if ctrl == "still" or omit_sens:
            m_log = zeros_4
        elif ctrl == "blind_sat":
            m_log = ones_4
        elif ctrl == "blind_rand":
            if act == "postanh":
                m_log = torch.tanh(torch.randn((b_size, V51_A_PORTS), generator=rng, device=dev).clamp_min(0.0) * 0.36)
            else:
                u_r = torch.rand((b_size, V51_A_PORTS), generator=rng, device=dev)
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
            if ctrl == "chase_need_fixed":
                eff_s = batch.s0_val
                eff_s1 = world.s1
                eff_s2 = world.s2
            elif ctrl == "oracle_slow120":
                if t % 120 == 0:
                    slow_s_val = s_val.clone()
                    slow_s1 = world.s1.clone()
                    slow_s2 = world.s2.clone()
                eff_s = slow_s_val
                eff_s1 = slow_s1
                eff_s2 = slow_s2
            else:
                eff_s = s_val
                eff_s1 = world.s1
                eff_s2 = world.s2

            if omit_ctx or omit_body:
                need_1 = true_b
            else:
                need_1 = eff_s1 <= eff_s2

            need_val = torch.where(need_1, eff_s1, eff_s2)
            should_eat = need_val < 0.655
            target_is_a = torch.where(eff_s >= 0.0, need_1, ~need_1)

            tx_eat, ty_eat, rx_eat, ry_eat = _select_class_target(world, target_is_a, avoid_other=True)
            tx_rest, ty_rest = _safe_rest_target(world)

            tx = torch.where(should_eat, tx_eat, tx_rest)
            ty = torch.where(should_eat, ty_eat, ty_rest)
            rep_x = torch.where(should_eat, rx_eat, zeros_b)
            rep_y = torch.where(should_eat, ry_eat, zeros_b)
            u_01, u_23 = _fish_pd_commands(world, tx, ty, rep_x, rep_y)

            eat_x, eat_y = world.eat_coords()
            min_d = torch.sqrt((eat_x[:, None] - world.cx) ** 2 + (eat_y[:, None] - world.cy) ** 2).min(dim=1).values
            resting_safe = (~should_eat) & (min_d >= V51_R_EAT + 0.02)
            u_01 = torch.where(resting_safe, zeros_b, u_01)
            u_23 = torch.where(resting_safe, zeros_b, u_23)
            m_log = _commands_to_mlog(u_01, u_23, act, rng)

        m_phys = _mlog_to_mphys(m_log, world._inv_mot_perm_l)
        r_t, _ = world.step(m_phys)
        if rew_trace is not None:
            rew_trace[:, t] = r_t

    out: dict[str, Any] = world.summary()
    if rew_trace is not None:
        out["rew_trace"] = rew_trace
    return out


run_pond_controller = run_pond_v51_controller


@torch.no_grad()
def _run_batched_baseline_suite(
    base_batch: PondV51Batch,
    *,
    seed: int = 0,
) -> dict[str, dict[str, torch.Tensor]]:
    """Run all `16 = 2 actuators x 8 controllers` in one batched `PondWorldV51`."""
    w_cnt = base_batch.batch_size
    specs: list[tuple[str, str]] = []
    for act in V51_ACTUATORS:
        for ctrl in V51_CONTROLLERS:
            specs.append((act, ctrl))

    n_spec = len(specs)
    big_batch = repeat_pond_v51_batch(base_batch, n_spec)
    world = PondWorldV51(big_batch)
    dev = world.device
    tot = world.total_ticks
    b_all = world.B

    rngs = {
        act: torch.Generator(device=dev).manual_seed(
            int(seed) * 1000003 + 17 + 97 * V51_ACTUATORS.index(act) + 7 * world.body_mode
        )
        for act in V51_ACTUATORS
    }

    zeros_b = torch.zeros((b_all,), dtype=torch.float32, device=dev)

    idx_still = [si for si, (_, c) in enumerate(specs) if c == "still"]
    idx_sat = [si for si, (_, c) in enumerate(specs) if c == "blind_sat"]
    idx_rand = [si for si, (_, c) in enumerate(specs) if c == "blind_rand"]
    idx_oa = [si for si, (_, c) in enumerate(specs) if c == "chase_odor_a"]
    idx_any = [si for si, (_, c) in enumerate(specs) if c == "chase_any"]
    idx_fixed = [si for si, (_, c) in enumerate(specs) if c == "chase_need_fixed"]
    idx_slow = [si for si, (_, c) in enumerate(specs) if c == "oracle_slow120"]

    mask_oa = torch.zeros((b_all,), dtype=torch.bool, device=dev)
    mask_any = torch.zeros((b_all,), dtype=torch.bool, device=dev)
    mask_fixed = torch.zeros((b_all,), dtype=torch.bool, device=dev)
    mask_slow = torch.zeros((b_all,), dtype=torch.bool, device=dev)
    for si in idx_oa:
        mask_oa[si * w_cnt : (si + 1) * w_cnt] = True
    for si in idx_any:
        mask_any[si * w_cnt : (si + 1) * w_cnt] = True
    for si in idx_fixed:
        mask_fixed[si * w_cnt : (si + 1) * w_cnt] = True
    for si in idx_slow:
        mask_slow[si * w_cnt : (si + 1) * w_cnt] = True

    n_per_act = len(V51_CONTROLLERS)
    act_slices = {
        act: slice(ai * n_per_act * w_cnt, (ai + 1) * n_per_act * w_cnt)
        for ai, act in enumerate(V51_ACTUATORS)
    }

    slow_s_val = big_batch.s0_val.clone()
    slow_s1 = world.s1.clone()
    slow_s2 = world.s2.clone()

    for t in range(tot):
        obs_t = world.obs()
        obs_log = torch.empty_like(obs_t)
        obs_log.scatter_(1, world._sens_perm_l, obs_t)

        u_s = float(_U_FLIP_LUT_PY[t % V51_T_TOTAL])
        s_val = big_batch.s0_val * u_s
        if t % 120 == 0:
            slow_s_val = s_val.clone()
            slow_s1 = world.s1.clone()
            slow_s2 = world.s2.clone()

        eff_s = torch.where(mask_fixed, big_batch.s0_val, torch.where(mask_slow, slow_s_val, s_val))
        eff_s1 = torch.where(mask_slow, slow_s1, world.s1)
        eff_s2 = torch.where(mask_slow, slow_s2, world.s2)

        need_1 = eff_s1 <= eff_s2
        need_val = torch.where(need_1, eff_s1, eff_s2)
        should_eat = need_val < 0.655
        target_is_a = torch.where(eff_s >= 0.0, need_1, ~need_1)

        tx_cls, ty_cls, rx_cls, ry_cls = _select_class_target(world, target_is_a, avoid_other=True)
        tx_rest, ty_rest = _safe_rest_target(world)

        tx = torch.where(should_eat, tx_cls, tx_rest)
        ty = torch.where(should_eat, ty_cls, ty_rest)
        rep_x = torch.where(should_eat, rx_cls, zeros_b)
        rep_y = torch.where(should_eat, ry_cls, zeros_b)

        u_01, u_23 = _fish_pd_commands(world, tx, ty, rep_x, rep_y)
        eat_x, eat_y = world.eat_coords()
        min_d = torch.sqrt((eat_x[:, None] - world.cx) ** 2 + (eat_y[:, None] - world.cy) ** 2).min(dim=1).values
        resting_safe = (~should_eat) & (min_d >= V51_R_EAT + 0.02)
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

        m_log = torch.empty((b_all, V51_A_PORTS), dtype=torch.float32, device=dev)
        for act in V51_ACTUATORS:
            sl = act_slices[act]
            m_log[sl] = _commands_to_mlog(u_01[sl], u_23[sl], act, rngs[act])
        for si in idx_still:
            m_log[si * w_cnt : (si + 1) * w_cnt] = 0.0
        for si in idx_sat:
            m_log[si * w_cnt : (si + 1) * w_cnt] = 1.0
        for si in idx_rand:
            act_r = specs[si][0]
            lo, hi = si * w_cnt, (si + 1) * w_cnt
            if act_r == "postanh":
                m_log[lo:hi] = torch.tanh(
                    torch.randn((w_cnt, V51_A_PORTS), generator=rngs[act_r], device=dev).clamp_min(0.0) * 0.36
                )
            else:
                u_r = torch.rand((w_cnt, V51_A_PORTS), generator=rngs[act_r], device=dev)
                m_log[lo:hi] = (u_r < 0.055).to(dtype=torch.float32)

        m_phys = _mlog_to_mphys(m_log, world._inv_mot_perm_l)
        world.step(m_phys)

    full_sum = world.summary()
    out: dict[str, dict[str, torch.Tensor]] = {}
    for si, (act, ctrl_tag) in enumerate(specs):
        lo, hi = si * w_cnt, (si + 1) * w_cnt
        out[f"{act}:{ctrl_tag}"] = {k: v[lo:hi].clone() for k, v in full_sum.items()}
    return out


def verify_v51_pond_baselines(device: torch.device | str = "cpu") -> dict[str, Any]:
    """Verify PondWorld-V5.1 physics, dual-perm equivariance (`0.0`), and all 8 reference baselines."""
    dev = torch.device(device)
    seeds = list(V51_EVAL_WORLD_SEEDS)
    pols = balanced_polarities(len(seeds))
    batch = build_v51_pond_batch(seeds, body_mode=V51_BODY_FISH, polarities=pols, device=dev)
    suite = _run_batched_baseline_suite(batch, seed=0)

    tau_s = [(i + 7) % V51_P_SENS for i in range(V51_P_SENS)]
    tau_m = [1, 2, 3, 0]
    batch_perm = permute_pond_v51_batch_ports(batch, tau_s, tau_m)
    res_orig = run_pond_v51_controller(batch, "oracle_homeostat", actuator="postanh", total_ticks=240, return_rew_trace=True)
    res_perm = run_pond_v51_controller(batch_perm, "oracle_homeostat", actuator="postanh", total_ticks=240, return_rew_trace=True)
    dual_perm_max_diff = float((res_orig["rew_trace"] - res_perm["rew_trace"]).abs().max().item())
    assert dual_perm_max_diff == 0.0, f"dual_perm_max_diff={dual_perm_max_diff} != 0.0"

    results: dict[str, Any] = {
        "seeds": seeds,
        "polarities_pos": sum(1 for p in pols if p > 0.0),
        "polarities_neg": sum(1 for p in pols if p < 0.0),
        "dual_perm_max_diff": dual_perm_max_diff,
        "cases": {},
    }

    for act in V51_ACTUATORS:
        key = f"{act}_fish"
        r_map = {ctrl: suite[f"{act}:{ctrl}"] for ctrl in V51_CONTROLLERS}
        j_map = {ctrl: float(r_map[ctrl]["J_life"].mean().item()) for ctrl in V51_CONTROLLERS}

        j_homeo = j_map["oracle_homeostat"]
        j_slow = j_map["oracle_slow120"]
        j_fixed = j_map["chase_need_fixed"]
        j_any = j_map["chase_any"]
        j_oa = j_map["chase_odor_a"]
        j_still = j_map["still"]
        j_sat = j_map["blind_sat"]
        max_p = max(float(r_map[ctrl]["max_abs_p"].max().item()) for ctrl in V51_CONTROLLERS)

        assert j_homeo > j_slow > j_any > j_still > j_sat, (
            f"{key}: ordering failed homeo={j_homeo:.5f}, slow120={j_slow:.5f}, "
            f"any={j_any:.5f}, still={j_still:.5f}, sat={j_sat:.5f}"
        )
        assert j_homeo > 2.0 * j_any, f"{key}: homeo={j_homeo:.5f} <= 2 * chase_any={j_any:.5f}"
        assert j_homeo > j_fixed, f"{key}: homeo={j_homeo:.5f} <= chase_need_fixed={j_fixed:.5f}"
        assert j_any > j_oa, f"{key}: chase_any={j_any:.5f} <= chase_odor_a={j_oa:.5f}"
        assert max_p <= 1.0, f"{key}: max|p|={max_p} > 1.0"

        r_h = r_map["oracle_homeostat"]
        results["cases"][key] = {
            **{ctrl: round(j_map[ctrl], 6) for ctrl in V51_CONTROLLERS},
            "s0_score": round(float(r_h["s0_score"].mean().item()), 6),
            "s1_score": round(float(r_h["s1_score"].mean().item()), 6),
            "rev240_score": round(float(r_h["rev240_score"].mean().item()), 6),
            "min_season_score": round(float(r_h["min_season_score"].mean().item()), 6),
            "mean_min_reserve": round(float(r_h["mean_min_reserve"].mean().item()), 6),
            "mean_reserve_balance": round(float(r_h["mean_reserve_balance"].mean().item()), 6),
            "bloat_total": round(float(r_h["bloat_total"].mean().item()), 6),
            "need_switches": round(float(r_h["need_switches"].mean().item()), 3),
            "need_match_selectivity": round(float(r_h["need_match_selectivity"].mean().item()), 6),
            "effort_mean": round(float(r_h["effort_mean"].mean().item()), 6),
            "patches_depleted": round(float(r_h["patches_depleted"].mean().item()), 3),
            "mean_speed": round(float(r_h["mean_speed"].mean().item()), 6),
            "wall_frac": round(float(r_h["wall_frac"].mean().item()), 6),
            "max_abs_p": max_p,
        }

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


def _extract_v51_const_tensors(pond_consts_tensors: Any) -> tuple[torch.Tensor, ...]:
    if isinstance(pond_consts_tensors, PondV51Batch):
        return tuple(getattr(pond_consts_tensors, k) for k in V51_CONST_TENSOR_NAMES)
    if isinstance(pond_consts_tensors, Mapping):
        missing = [k for k in V51_CONST_TENSOR_NAMES if k not in pond_consts_tensors]
        if missing:
            raise KeyError(f"Missing PondV51 constant tensor keys: {missing}")
        return tuple(pond_consts_tensors[k] for k in V51_CONST_TENSOR_NAMES)
    if isinstance(pond_consts_tensors, (tuple, list)):
        if len(pond_consts_tensors) != len(V51_CONST_TENSOR_NAMES):
            raise ValueError(
                f"Expected {len(V51_CONST_TENSOR_NAMES)} PondV51 constant tensors, got {len(pond_consts_tensors)}"
            )
        return tuple(pond_consts_tensors)
    raise TypeError(
        "pond_consts_tensors must be PondV51Batch, Mapping[str, Tensor], or 4-tuple of Tensors"
    )


def pack_cuda_args(
    pond_consts_tensors: Any,
    pond_pose_t: torch.Tensor,
    pond_blobs_t: torch.Tensor,
    pond_i32_t: torch.Tensor,
    pond_acc_t: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Pack and strictly validate all 8 `PondWorld-V5.1` CUDA kernel tensors in parameter order."""
    consts = _extract_v51_const_tensors(pond_consts_tensors)
    all_args = consts + (pond_pose_t, pond_blobs_t, pond_i32_t, pond_acc_t)
    assert len(all_args) == 8, f"Expected 8 PondV51 CUDA tensors, got {len(all_args)}"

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
        (torch.int32, (b_pond, V51_A_PORTS)),
        (torch.int32, (b_pond, V51_P_SENS)),
    )
    for idx, (tensor, (exp_dtype, exp_shape)) in enumerate(zip(consts, const_specs)):
        name = V51_CONST_TENSOR_NAMES[idx]
        assert tensor.dtype == exp_dtype, f"{name} dtype {tensor.dtype} != {exp_dtype}"
        assert tuple(tensor.shape) == exp_shape, f"{name} shape {tuple(tensor.shape)} != {exp_shape}"

    dyn_specs = (
        ("pond_pose_t", pond_pose_t, torch.float32, (b_dyn, 6)),
        ("pond_blobs_t", pond_blobs_t, torch.float32, (b_dyn, 18)),
        ("pond_i32_t", pond_i32_t, torch.int32, (b_dyn, 2)),
        ("pond_acc_t", pond_acc_t, torch.float32, (b_dyn, len(V51_CUDA_ACC_KEYS))),
    )
    for name, tensor, exp_dtype, exp_shape in dyn_specs:
        assert tensor.dtype == exp_dtype, f"{name} dtype {tensor.dtype} != {exp_dtype}"
        assert tuple(tensor.shape) == exp_shape, f"{name} shape {tuple(tensor.shape)} != {exp_shape}"

    return all_args


def get_cuda_world_snippet(
    *,
    body_mode: int | str = V51_BODY_FISH,
    act_mode: int | str = pb.POND_ACT_POSTANH,
    no_abl: bool = False,
) -> dict[str, Any]:
    """Return Warp-25 CUDA world snippet (`defines_cu`, `helpers_cu`, metadata, `pack_cuda_args`) for `pond_homeostat`."""
    _, bm_id = normalize_body_mode(body_mode)
    am_id = _normalize_act_mode_id(act_mode)
    na = 1 if bool(no_abl) else 0

    defines_cu = f"""
#ifndef P_DIM
#define P_DIM {V51_P_SENS}
#endif
#ifndef A_PORTS
#define A_PORTS {V51_A_PORTS}
#endif
#ifndef N_BLOBS
#define N_BLOBS {V51_N_BLOBS}
#endif
#ifndef N_MID
#define N_MID 768
#endif
#ifndef BODY_JELLY
#define BODY_JELLY {pb.POND_BODY_JELLY}
#endif
#ifndef BODY_FISH
#define BODY_FISH {V51_BODY_FISH}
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

#define V51_ABL_NO_PLAST     {V51_ABL_NO_PLAST}
#define V51_ABL_FREEZE_MID   {V51_ABL_FREEZE_MID}
#define V51_ABL_OMIT_SENS    {V51_ABL_OMIT_SENS}
#define V51_ABL_OMIT_CTX     {V51_ABL_OMIT_CTX}
#define V51_ABL_ZERO_H_MID   {V51_ABL_ZERO_H_MID}
#define V51_ABL_NO_REWIRE    {V51_ABL_NO_REWIRE}
#define V51_ABL_INHIB        {V51_ABL_INHIB}
#define V51_ABL_OMIT_INTERO  {V51_ABL_OMIT_INTERO}
#define V51_ABL_ZERO_GLOB    {V51_ABL_ZERO_GLOB}
#define V51_ABL_ZERO_SEMI    {V51_ABL_ZERO_SEMI}
#define V51_ABL_OMIT_BODY    {V51_ABL_OMIT_BODY}

#define ABL_NO_PLAST         V51_ABL_NO_PLAST
#define ABL_FREEZE_MID_PLAST V51_ABL_FREEZE_MID
#define ABL_OMIT_SENS        V51_ABL_OMIT_SENS
#define ABL_OMIT_CTX         V51_ABL_OMIT_CTX
#define ABL_ZERO_H_MID       V51_ABL_ZERO_H_MID
#define ABL_NO_REWIRE        V51_ABL_NO_REWIRE
#define ABL_INHIB            V51_ABL_INHIB
#define ABL_OMIT_INTERO      V51_ABL_OMIT_INTERO
#define ABL_ZERO_GLOB        V51_ABL_ZERO_GLOB
#define ABL_ZERO_SEMI        V51_ABL_ZERO_SEMI
#define ABL_OMIT_BODY        V51_ABL_OMIT_BODY

#define V51_T_TOTAL       {V51_T_TOTAL}
#define V51_FLIP_TICK     {V51_FLIP_TICK}
#define V51_FLIP_HALF     {V51_FLIP_HALF}
#define V51_ZERO_H_PERIOD {V51_ZERO_H_PERIOD}

#define V51_DELTA_BMR     0.0055f
#define V51_ALPHA_ASS     0.045f
#define V51_S_SAT         0.65f
#define V51_C_VIT         0.16f
#define V51_C_OVF         2.50f
#define V51_C_EFFORT      0.0020f

#define POSE_DIM      6
#define POND_ACC_DIM  {len(V51_CUDA_ACC_KEYS)}
#ifndef TRAJ_PACK_DIM
#define TRAJ_PACK_DIM 30
#endif

#define V51_PI_F      3.14159265358979323846f
#define V51_TWO_PI_F  6.28318530717958647692f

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
    float s1, s2;
    float last_relief, last_distress;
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
    float food_cur;
    float pois_cur;
    float bloat_cur;
    float eat_x_cur;
    float eat_y_cur;
    float r_sum;
    float s0_sum;
    float s1_sum;
    float rev_sum;
    float min_res_sum;
    float res_bal_sum;
    float bloat_sum;
    float need_match_num;
    float need_match_den;
    float food_sum;
    float pois_sum;
    float eff_sum;
    float speed_sum;
    float max_abs_p;
    int wall_cnt;
    int resp_cnt;
    int s0_cnt;
    int s1_cnt;
    int rev_cnt;
    int mot_sat_cnt;
    int need_sw_cnt;
    int prev_need_dir;
#if !NO_ABL
    float mot_max_abs[A_PORTS];
#endif
};

__device__ __forceinline__ float v51_u_flip_at(int ts) {
    if (ts < (V51_FLIP_TICK - V51_FLIP_HALF)) return 1.0f;
    if (ts >= (V51_FLIP_TICK + V51_FLIP_HALF)) return -1.0f;
    return evo_cos_pi((V51_PI_F * (float)(ts - (V51_FLIP_TICK - V51_FLIP_HALF))) / 30.0f);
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
    sp.rev_sum = ba[3];
    sp.min_res_sum = ba[4];
    sp.res_bal_sum = ba[5];
    sp.bloat_sum = ba[6];
    sp.need_sw_cnt = (int)ba[7];
    sp.need_match_num = ba[8];
    sp.need_match_den = ba[9];
    sp.food_sum = ba[10];
    sp.pois_sum = ba[11];
    sp.eff_sum = ba[12];
    sp.wall_cnt = (int)ba[13];
    sp.resp_cnt = (int)ba[14];
    sp.speed_sum = ba[15];
    sp.max_abs_p = ba[16];
    sp.mot_sat_cnt = (int)ba[17];
    sp.s0_cnt = (int)ba[18];
    sp.s1_cnt = (int)ba[19];
    sp.rev_cnt = (int)ba[20];
    sp.s1 = ba[21];
    sp.s2 = ba[22];
    sp.last_relief = ba[23];
    sp.last_distress = ba[24];
    sp.prev_need_dir = (ba[25] >= 0.0f) ? 1 : -1;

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
    return ((flags & V51_ABL_ZERO_H_MID) != 0) && (t > 0) && ((t % V51_ZERO_H_PERIOD) == 0);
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
    if ((flags & V51_ABL_OMIT_SENS) != 0) {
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
        float d1 = 1.0f - sp.s1;
        float d2 = 1.0f - sp.s2;
        s_xraw[12] = d1;
        s_xraw[13] = d1;
        s_xraw[14] = d2;
        s_xraw[15] = d2;
#else
        if ((flags & (V51_ABL_OMIT_CTX | V51_ABL_OMIT_BODY)) != 0) {
            s_xraw[12] = 0.0f;
            s_xraw[13] = 0.0f;
            s_xraw[14] = 0.0f;
            s_xraw[15] = 0.0f;
        } else {
            float d1 = 1.0f - sp.s1;
            float d2 = 1.0f - sp.s2;
            s_xraw[12] = d1;
            s_xraw[13] = d1;
            s_xraw[14] = d2;
            s_xraw[15] = d2;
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
        s_xraw[16] = sp.last_relief;
        s_xraw[17] = sp.last_relief;
        s_xraw[18] = sp.last_distress;
        s_xraw[19] = sp.last_distress;
#else
        if ((flags & (V51_ABL_OMIT_INTERO | V51_ABL_OMIT_BODY)) != 0) {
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
            s_xraw[16] = sp.last_relief;
            s_xraw[17] = sp.last_relief;
            s_xraw[18] = sp.last_distress;
            s_xraw[19] = sp.last_distress;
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
            if ((flags & (V51_ABL_OMIT_SENS | V51_ABL_OMIT_INTERO | V51_ABL_OMIT_BODY)) != 0) {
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
                rec_intero[dst_off + 0u] = sp.last_relief;
                rec_intero[dst_off + 1u] = sp.last_relief;
                rec_intero[dst_off + 2u] = sp.last_distress;
                rec_intero[dst_off + 3u] = sp.last_distress;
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

        e_eff = V51_C_EFFORT * ((m0 * m0 + m1 * m1) + (m2 * m2 + m3 * m3));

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
        if ((flags & V51_ABL_OMIT_SENS) == 0) {
            st = sp.sin_th_cur;
            ct = sp.cos_th_cur;
        } else {
            evo_sincos_pi(sp.th, st, ct);
        }
#endif
        u_flip = v51_u_flip_at(t % V51_T_TOTAL);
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
        while (th > V51_PI_F) th -= V51_TWO_PI_F;
        while (th <= -V51_PI_F) th += V51_TWO_PI_F;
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
        float g1 = pos_s * r_a + neg_s * r_b;
        float g2 = neg_s * r_a + pos_s * r_b;

        float s1_old = sp.s1;
        float s2_old = sp.s2;
        float need_sig_pre = (s1_old < V51_S_SAT && s2_old >= V51_S_SAT)
            ? 1.0f
            : ((s2_old < V51_S_SAT && s1_old >= V51_S_SAT) ? -1.0f : 0.0f);
        sp.need_match_num += need_sig_pre * (g1 - g2);
        sp.need_match_den += fabsf(need_sig_pre) * (g1 + g2);

        float s1_pre = fmaxf(0.0f, s1_old - V51_DELTA_BMR);
        float s2_pre = fmaxf(0.0f, s2_old - V51_DELTA_BMR);
        float in1 = V51_ALPHA_ASS * g1;
        float in2 = V51_ALPHA_ASS * g2;
        float u1 = fminf(1.0f - s1_pre, in1);
        float u2 = fminf(1.0f - s2_pre, in2);
        float sat1 = fminf(1.0f, fmaxf(0.0f, (s1_pre - V51_S_SAT) / 0.35f));
        float sat2 = fminf(1.0f, fmaxf(0.0f, (s2_pre - V51_S_SAT) / 0.35f));
        float b1 = in1 * sat1 + fmaxf(0.0f, in1 - u1);
        float b2 = in2 * sat2 + fmaxf(0.0f, in2 - u2);
        float s1_nxt = fminf(1.0f, s1_pre + u1);
        float s2_nxt = fminf(1.0f, s2_pre + u2);

        float g_relief = (u1 + u2) / V51_ALPHA_ASS;
        float bloat = b1 + b2;
        float g_distress = bloat / V51_ALPHA_ASS;
        float v_min = fminf(s1_nxt, s2_nxt);
        float v_mean = 0.5f * (s1_nxt + s2_nxt);
        float r_true = (V51_C_VIT * (0.85f * v_min + 0.15f * v_mean) - V51_C_OVF * bloat) - e_eff;

        int cur_dir = sp.prev_need_dir;
        if (s1_nxt < s2_nxt - 1e-5f) cur_dir = 1;
        else if (s2_nxt < s1_nxt - 1e-5f) cur_dir = -1;
        if (cur_dir != sp.prev_need_dir) {
            sp.need_sw_cnt += 1;
            sp.prev_need_dir = cur_dir;
        }

        sp.s1 = s1_nxt;
        sp.s2 = s2_nxt;
        sp.last_relief = g_relief;
        sp.last_distress = g_distress;
        sp.r_true_cur = r_true;
        sp.e_eff_cur = e_eff;
        sp.food_cur = g_relief;
        sp.pois_cur = g_distress;
        sp.bloat_cur = bloat;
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
        int ts = t % V51_T_TOTAL;
        float r_true = sp.r_true_cur;

        sp.r_sum += r_true;
        if (ts < V51_FLIP_TICK) {
            sp.s0_sum += r_true;
            sp.s0_cnt += 1;
        } else {
            sp.s1_sum += r_true;
            sp.s1_cnt += 1;
            if (ts < V51_FLIP_TICK + 240) {
                sp.rev_sum += r_true;
                sp.rev_cnt += 1;
            }
        }

        sp.min_res_sum += fminf(sp.s1, sp.s2);
        sp.res_bal_sum += (1.0f - fabsf(sp.s1 - sp.s2));
        sp.bloat_sum += sp.bloat_cur;
        sp.food_sum += sp.food_cur;
        sp.pois_sum += sp.pois_cur;
        sp.eff_sum += sp.e_eff_cur;

        float abs_p = fmaxf(fabsf(sp.x), fabsf(sp.y));
        if (abs_p > 0.85f) sp.wall_cnt += 1;
        if (abs_p > sp.max_abs_p) sp.max_abs_p = abs_p;
        sp.speed_sum += sqrtf(sp.vx * sp.vx + sp.vy * sp.vy);

        if (rec_rew != nullptr) {
            rec_rew[(size_t)b * (size_t)rec_T + (size_t)(t - t_rec_base)] = r_true;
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
            dst[28] = sp.s1;
            dst[29] = sp.s2;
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
    ba[3] = sp.rev_sum;
    ba[4] = sp.min_res_sum;
    ba[5] = sp.res_bal_sum;
    ba[6] = sp.bloat_sum;
    ba[7] = (float)sp.need_sw_cnt;
    ba[8] = sp.need_match_num;
    ba[9] = sp.need_match_den;
    ba[10] = sp.food_sum;
    ba[11] = sp.pois_sum;
    ba[12] = sp.eff_sum;
    ba[13] = (float)sp.wall_cnt;
    ba[14] = (float)sp.resp_cnt;
    ba[15] = sp.speed_sum;
    ba[16] = sp.max_abs_p;
    ba[17] = (float)sp.mot_sat_cnt;
    ba[18] = (float)sp.s0_cnt;
    ba[19] = (float)sp.s1_cnt;
    ba[20] = (float)sp.rev_cnt;
    ba[21] = sp.s1;
    ba[22] = sp.s2;
    ba[23] = sp.last_relief;
    ba[24] = sp.last_distress;
    ba[25] = (float)sp.prev_need_dir;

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
        "world_id": "pond_homeostat",
        "kernel_tag_suffix": "pond_homeostat",
        "pose_dim": 6,
        "traj_pack_dim": 30,
        "acc_keys": V51_CUDA_ACC_KEYS,
        "acc_defaults": dict(V51_CUDA_ACC_DEFAULTS),
        "ablate_flags": dict(V51_ABLATE_FLAGS),
        "const_tensor_names": V51_CONST_TENSOR_NAMES,
        "defines_cu": defines_cu,
        "helpers_cu": helpers_cu,
        "pack_cuda_args": pack_cuda_args,
    }


# ---------------------------------------------------------------------------
# WorldSpec & WorldEntry Registration
# ---------------------------------------------------------------------------

WORLD_SPEC = WorldSpec(
    world_id="pond_homeostat",
    display_name="PondWorld V5.1 (Homeostatic Dual-Need Fish)",
    world_kind="pond",
    n_sens_ports=20,
    n_out_ports=4,
    provides_external_r_env=False,
    supported_bodies=("fish",),
    horizon_ticks=7200,
    has_cuda_snippet=True,
    description=(
        "Fogless fish-only 2D pond with two depleting internal homeostatic "
        "nutrients (S1, S2), asymmetric bloat toxicity, mid-life T=3600 odor-to-"
        "nutrient flip, and Warp-25 fused CUDA world snippet."
    ),
)

WORLD_ENTRY = WorldEntry(
    spec=WORLD_SPEC,
    world_cls=PondWorldV51,
    build_batch=build_v51_pond_batch,
    repeat_batch=repeat_pond_v51_batch,
    index_select_batch=index_select_pond_v51_batch,
    flip_polarity=flip_pond_v51_batch_polarity,
    permute_ports=permute_pond_v51_batch_ports,
    run_controller=run_pond_v51_controller,
    verify_baselines=verify_v51_pond_baselines,
    cuda_snippet_fn=get_cuda_world_snippet,
)


__all__ = [
    "WORLD_SPEC",
    "WORLD_ENTRY",
    "V51_BODY_FISH",
    "V51_BODY_NAMES",
    "V51_BODY_MAP",
    "V51_P_SENS",
    "V51_A_PORTS",
    "V51_N_BLOBS",
    "V51_N_BLOBS_PER_CLASS",
    "V51_T_TOTAL",
    "V51_FLIP_TICK",
    "V51_FLIP_HALF",
    "V51_ZERO_H_PERIOD",
    "V51_R_MOUTH_FISH",
    "V51_R_EAT",
    "V51_KAPPA_EAT",
    "V51_E_MIN",
    "V51_GROW_STEP",
    "V51_F_MAX",
    "V51_TAU_MAX",
    "V51_C_EFFORT",
    "V51_GAMMA_PAR",
    "V51_GAMMA_PERP",
    "V51_GAMMA_OM",
    "V51_WALL_MARGIN",
    "V51_K_WALL",
    "V51_R_ANT",
    "V51_SIGMA_ODOR",
    "V51_KAPPA_ODOR",
    "V51_SIGMA_WALL",
    "V51_BLOB_BOUND",
    "V51_INIT_R_MIN",
    "V51_INIT_R_MAX",
    "V51_INIT_ALPHA_JITTER",
    "V51_RESPAWN_CANDS",
    "V51_RESPAWN_BODY_DIST",
    "V51_RESPAWN_BLOB_DIST",
    "V51_WALL_HARD_BOUNCE",
    "V51_RAY_EPS",
    "V51_RAY_INF",
    "V51_R_EAT_SQ_F32",
    "V51_TWO_SIGMA_ODOR_SQ_F32",
    "V51_TWO_SIGMA_WALL_SQ_F32",
    "V51_DELTA_BMR",
    "V51_ALPHA_ASS",
    "V51_S_SAT",
    "V51_C_VIT",
    "V51_C_OVF",
    "V51_S1_INIT",
    "V51_S2_INIT",
    "V51_EVAL_WORLD_SEEDS",
    "V51_VAL_DEV_SEEDS",
    "V51_CONTROLLERS",
    "V51_ACTUATORS",
    "V51_ACCUM_KEYS",
    "V51_CUDA_ACC_KEYS",
    "V51_CUDA_ACC_DEFAULTS",
    "V51_ABL_NO_PLAST",
    "V51_ABL_FREEZE_MID",
    "V51_ABL_FREEZE_MID_PLAST",
    "V51_ABL_OMIT_SENS",
    "V51_ABL_OMIT_CTX",
    "V51_ABL_ZERO_H_MID",
    "V51_ABL_NO_REWIRE",
    "V51_ABL_INHIB",
    "V51_ABL_OMIT_INTERO",
    "V51_ABL_ZERO_GLOB",
    "V51_ABL_ZERO_SEMI",
    "V51_ABL_OMIT_BODY",
    "V51_ABLATE_FLAGS",
    "V51_CONST_TENSOR_NAMES",
    "PondV51Batch",
    "PondBatch",
    "PondWorldV51",
    "PondWorld",
    "normalize_body_mode",
    "balanced_polarities",
    "build_v51_pond_batch",
    "repeat_pond_v51_batch",
    "repeat_pond_batch",
    "index_select_pond_v51_batch",
    "index_select_pond_batch",
    "flip_pond_v51_batch_polarity",
    "flip_pond_batch_polarity",
    "permute_pond_v51_batch_ports",
    "splitmix32_hash_u32",
    "splitmix32_step_u32",
    "splitmix32_step_batch_u32",
    "u_season_v51",
    "v_fog_v51",
    "run_pond_v51_controller",
    "run_pond_controller",
    "verify_v51_pond_baselines",
    "pack_cuda_args",
    "get_cuda_world_snippet",
]
