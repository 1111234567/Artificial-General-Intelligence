"""PondWorld-V5 (`pond_v5`): Pure-FP32 20-Port Continuous Pond & Warp-25 CUDA Snippet.

Migrated from `experiments/celltype_graph/celltype_v5_pond.py` and
`experiments/celltype_graph/celltype_v5_kernel.py`, deduplicated onto
`experiments.evo.worlds.pond_base`, preserving bit-exact FP32 arithmetic, SplitMix32
respawn ordering, and providing `get_cuda_world_snippet` for kernel stitching.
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
# Reused Pure-FP32 / Season / Fog / SplitMix32 Helpers from pond_base
# ---------------------------------------------------------------------------

_F32_STRUCT = pb._F32_STRUCT
_PI_F32: float = pb._PI_F32
_TWO_PI_F32: float = pb._TWO_PI_F32
_SPLITMIX_INV_2P24: float = pb._SPLITMIX_INV_2P24
_SEASON01_LUT_PY: list[float] = pb._SEASON01_LUT_PY
_ACCUM_KEYS: tuple[str, ...] = pb._V35_ACCUM_KEYS

_f32 = pb._f32
_u32_to_i32 = pb._u32_to_i32
_get_fog_luts = pb._get_fog_luts
_build_s2_bounds = pb._build_s2_bounds
_wrap_pi_tensor = pb._wrap_pi_tensor
_validate_bijection = pb._validate_bijection
balanced_polarities = pb.balanced_polarities
splitmix32_hash_u32 = pb.splitmix32_hash_u32
splitmix32_step_u32 = pb.splitmix32_step_u32
splitmix32_step_batch_u32 = pb.splitmix32_step_batch_u32
u_season_at = pb.u_season_at
v_fog_at = pb.v_fog_at
normalize_body_mode = pb.normalize_pond_body_mode

# ---------------------------------------------------------------------------
# Locked Shared Contract Constants (strictly aligned with V5 spec)
# ---------------------------------------------------------------------------

V5_BODY_JELLY: int = pb.POND_BODY_JELLY
V5_BODY_FISH: int = pb.POND_BODY_FISH
V5_BODY_NAMES: tuple[str, ...] = pb.POND_BODY_NAMES
V5_BODY_MAP: dict[str, int] = dict(pb.POND_BODY_MAP)

V5_P_SENS: int = 20
V5_A_PORTS: int = pb.POND_A_PORTS
V5_N_BLOBS: int = pb.POND_N_BLOBS
V5_N_BLOBS_PER_CLASS: int = pb.POND_N_BLOBS_PER_CLASS
V5_T_TOTAL: int = pb.POND_T_TOTAL
V5_SEASON_LEN: int = pb.POND_SEASON_LEN
V5_FOG_PERIOD: int = pb.POND_FOG_PERIOD

V5_R_MOUTH_FISH: float = pb.POND_R_MOUTH_FISH
V5_R_EAT: float = pb.POND_R_EAT
V5_KAPPA_EAT: float = pb.POND_KAPPA_EAT
V5_E_MIN: float = pb.POND_E_MIN
V5_GROW_STEP: float = pb.POND_GROW_STEP
V5_F_MAX: float = pb.POND_F_MAX
V5_TAU_MAX: float = pb.POND_TAU_MAX
V5_C_EFFORT: float = 0.010
V5_GAMMA_PAR: float = pb.POND_GAMMA_PAR
V5_GAMMA_PERP: float = pb.POND_GAMMA_PERP
V5_GAMMA_OM: float = pb.POND_GAMMA_OM
V5_WALL_MARGIN: float = pb.POND_WALL_MARGIN
V5_K_WALL: float = pb.POND_K_WALL
V5_R_ANT: float = pb.POND_R_ANT
V5_SIGMA_ODOR: float = pb.POND_SIGMA_ODOR
V5_KAPPA_ODOR: float = pb.POND_KAPPA_ODOR
V5_SIGMA_WALL: float = pb.POND_SIGMA_WALL

V5_BLOB_BOUND: float = pb.POND_BLOB_BOUND
V5_INIT_R_MIN: float = 0.64
V5_INIT_R_MAX: float = 0.74
V5_INIT_ALPHA_JITTER: float = pb.POND_INIT_ALPHA_JITTER
V5_RESPAWN_CANDS: int = pb.POND_RESPAWN_CANDS
V5_RESPAWN_BODY_DIST: float = pb.POND_RESPAWN_BODY_DIST
V5_RESPAWN_BLOB_DIST: float = pb.POND_RESPAWN_BLOB_DIST
V5_WALL_HARD_BOUNCE: float = pb.POND_WALL_HARD_BOUNCE
V5_RAY_EPS: float = pb.POND_RAY_EPS
V5_RAY_INF: float = pb.POND_RAY_INF

V5_FOG_CLEAR_END: int = pb.POND_FOG_CLEAR_END
V5_FOG_IN_END: int = pb.POND_FOG_IN_END
V5_FOG_DARK_END: int = pb.POND_FOG_DARK_END
V5_FOG_PHI_MAX: int = pb.POND_FOG_PHI_MAX
V5_SEASON_TRANS_HALF: int = pb.POND_SEASON_TRANS_HALF
V5_S2_SEG_LENS: tuple[int, ...] = pb.POND_S2_SEG_LENS

V5_R_EAT_SQ_F32: float = pb.POND_R_EAT_SQ_F32
V5_TWO_SIGMA_ODOR_SQ_F32: float = pb.POND_TWO_SIGMA_ODOR_SQ_F32
V5_TWO_SIGMA_WALL_SQ_F32: float = pb.POND_TWO_SIGMA_WALL_SQ_F32

V5_EVAL_WORLD_SEEDS: tuple[int, ...] = pb.POND_EVAL_WORLD_SEEDS
V5_VAL_DEV_SEEDS: tuple[int, ...] = pb.POND_VAL_DEV_SEEDS

V5_CONTROLLERS: tuple[str, ...] = (
    "still",
    "blind_sat",
    "blind_rand",
    "edge_camper",
    "oracle_react",
    "oracle_mem",
)
V5_ACTUATORS: tuple[str, ...] = ("bitanh", "postanh", "lif")

V5_ABL_OMIT_SENS: int = 1 << 0
V5_ABL_OMIT_CTX: int = 1 << 1
V5_ABL_NO_FOG: int = 1 << 2
V5_ABL_ZERO_H_FOG: int = 1 << 3
V5_ABL_FREEZE_MID_PLAST: int = 1 << 4
V5_ABL_INHIB: int = 1 << 5
V5_ABL_OMIT_INTERO: int = 1 << 6
V5_ABL_ZERO_GLOB: int = 1 << 7
V5_ABL_ZERO_SEMI: int = 1 << 8
V5_ABL_NO_PLAST: int = 1 << 9
V5_ABL_NO_REWIRE: int = 1 << 10

V5_ABLATE_FLAGS: dict[str, int] = {
    "omit_sens": V5_ABL_OMIT_SENS,
    "omit_ctx": V5_ABL_OMIT_CTX,
    "no_fog": V5_ABL_NO_FOG,
    "zero_h_fog": V5_ABL_ZERO_H_FOG,
    "freeze_mid_plast": V5_ABL_FREEZE_MID_PLAST,
    "ablate_inhib": V5_ABL_INHIB,
    "omit_intero": V5_ABL_OMIT_INTERO,
    "zero_glob": V5_ABL_ZERO_GLOB,
    "zero_semi": V5_ABL_ZERO_SEMI,
    "no_plast": V5_ABL_NO_PLAST,
    "no_rewire": V5_ABL_NO_REWIRE,
}

V5_CONST_TENSOR_NAMES: tuple[str, ...] = (
    "cos_th_w",
    "sin_th_w",
    "cos_psi_w",
    "sin_psi_w",
    "s0_val",
    "phi_fog",
    "world_seed",
    "inv_mot_perm",
    "sens_perm",
    "s2_bounds",
)


# ---------------------------------------------------------------------------
# PondV5Batch Dataclass & Deterministic Batch Builders / Transforms
# ---------------------------------------------------------------------------

@dataclass
class PondV5Batch:
    """Contiguous GPU/CPU batch descriptor for `B` independent `PondWorldV5` instances."""

    body_mode: int
    total_ticks: int
    init_cx: torch.Tensor
    init_cy: torch.Tensor
    init_E: torch.Tensor
    cos_th_w: torch.Tensor
    sin_th_w: torch.Tensor
    cos_psi_w: torch.Tensor
    sin_psi_w: torch.Tensor
    init_theta: torch.Tensor
    s0_val: torch.Tensor
    phi_fog: torch.Tensor
    world_seed: torch.Tensor
    inv_mot_perm: torch.Tensor
    sens_perm: torch.Tensor
    s2_bounds: torch.Tensor

    @property
    def batch_size(self) -> int:
        return int(self.s0_val.shape[0])

    @property
    def device(self) -> torch.device:
        return self.s0_val.device

    def to(self, device: torch.device | str) -> "PondV5Batch":
        dev = torch.device(device)
        return PondV5Batch(
            body_mode=int(self.body_mode),
            total_ticks=int(self.total_ticks),
            init_cx=self.init_cx.to(device=dev, dtype=torch.float32).contiguous(),
            init_cy=self.init_cy.to(device=dev, dtype=torch.float32).contiguous(),
            init_E=self.init_E.to(device=dev, dtype=torch.float32).contiguous(),
            cos_th_w=self.cos_th_w.to(device=dev, dtype=torch.float32).contiguous(),
            sin_th_w=self.sin_th_w.to(device=dev, dtype=torch.float32).contiguous(),
            cos_psi_w=self.cos_psi_w.to(device=dev, dtype=torch.float32).contiguous(),
            sin_psi_w=self.sin_psi_w.to(device=dev, dtype=torch.float32).contiguous(),
            init_theta=self.init_theta.to(device=dev, dtype=torch.float32).contiguous(),
            s0_val=self.s0_val.to(device=dev, dtype=torch.float32).contiguous(),
            phi_fog=self.phi_fog.to(device=dev, dtype=torch.int32).contiguous(),
            world_seed=self.world_seed.to(device=dev, dtype=torch.int32).contiguous(),
            inv_mot_perm=self.inv_mot_perm.to(device=dev, dtype=torch.int32).contiguous(),
            sens_perm=self.sens_perm.to(device=dev, dtype=torch.int32).contiguous(),
            s2_bounds=self.s2_bounds.to(device=dev, dtype=torch.int32).contiguous(),
        )

    def clone(self) -> "PondV5Batch":
        return PondV5Batch(
            body_mode=int(self.body_mode),
            total_ticks=int(self.total_ticks),
            init_cx=self.init_cx.clone().contiguous(),
            init_cy=self.init_cy.clone().contiguous(),
            init_E=self.init_E.clone().contiguous(),
            cos_th_w=self.cos_th_w.clone().contiguous(),
            sin_th_w=self.sin_th_w.clone().contiguous(),
            cos_psi_w=self.cos_psi_w.clone().contiguous(),
            sin_psi_w=self.sin_psi_w.clone().contiguous(),
            init_theta=self.init_theta.clone().contiguous(),
            s0_val=self.s0_val.clone().contiguous(),
            phi_fog=self.phi_fog.clone().contiguous(),
            world_seed=self.world_seed.clone().contiguous(),
            inv_mot_perm=self.inv_mot_perm.clone().contiguous(),
            sens_perm=self.sens_perm.clone().contiguous(),
            s2_bounds=self.s2_bounds.clone().contiguous(),
        )


PondBatch = PondV5Batch


def build_v5_pond_batch(
    seeds: Sequence[int] | int,
    *,
    body_mode: int | str = V5_BODY_FISH,
    total_ticks: int = V5_T_TOTAL,
    polarities: Sequence[float] | torch.Tensor | None = None,
    device: torch.device | str = "cpu",
) -> PondV5Batch:
    """Deterministically build a `PondV5Batch` for the given world `seeds`."""
    seed_list = [int(seeds)] if isinstance(seeds, int) else [int(s) for s in seeds]
    b_size = len(seed_list)
    if b_size == 0:
        raise ValueError("seeds must be non-empty")
    _, bm_id = normalize_body_mode(body_mode)
    tot = int(total_ticks)
    if tot <= 0:
        raise ValueError(f"total_ticks must be > 0, got {total_ticks}")

    pol_list = pb.normalize_polarities(polarities, b_size)

    init_cx = torch.zeros((b_size, V5_N_BLOBS), dtype=torch.float32)
    init_cy = torch.zeros((b_size, V5_N_BLOBS), dtype=torch.float32)
    init_E = torch.ones((b_size, V5_N_BLOBS), dtype=torch.float32)
    cos_th_w = torch.zeros((b_size,), dtype=torch.float32)
    sin_th_w = torch.zeros((b_size,), dtype=torch.float32)
    cos_psi_w = torch.zeros((b_size,), dtype=torch.float32)
    sin_psi_w = torch.zeros((b_size,), dtype=torch.float32)
    init_theta = torch.zeros((b_size,), dtype=torch.float32)
    s0_val = torch.tensor(pol_list, dtype=torch.float32)
    phi_fog = torch.zeros((b_size,), dtype=torch.int32)
    world_seed = torch.zeros((b_size,), dtype=torch.int32)
    inv_mot_perm = torch.arange(V5_A_PORTS, dtype=torch.int32).unsqueeze(0).expand(b_size, V5_A_PORTS).clone()
    sens_perm = torch.arange(V5_P_SENS, dtype=torch.int32).unsqueeze(0).expand(b_size, V5_P_SENS).clone()
    s2_bounds = torch.zeros((b_size, 11), dtype=torch.int32)

    for b, sd in enumerate(seed_list):
        rng = random.Random(((sd * 0x9E3779B1 + 0x517CC1B7) & 0xFFFFFFFFFFFFFFFF))

        cxs, cys = pb.sample_inversion_symmetric_blobs(rng, V5_INIT_R_MIN, V5_INIT_R_MAX)
        for m in range(V5_N_BLOBS):
            init_cx[b, m] = cxs[m]
            init_cy[b, m] = cys[m]

        theta_0 = rng.uniform(-math.pi, math.pi)
        c0 = _f32(math.cos(theta_0))
        s0 = _f32(math.sin(theta_0))
        cos_th_w[b] = c0
        sin_th_w[b] = s0
        cos_psi_w[b] = c0
        sin_psi_w[b] = s0
        init_theta[b] = _f32(theta_0)

        phi_fog[b] = rng.randrange(0, V5_FOG_PHI_MAX)

        ws_u32 = ((sd * 0x9E3779B1 + 0x6D2B79F5) & 0xFFFFFFFF)
        if ws_u32 == 0:
            ws_u32 = 0x6D2B79F5
        world_seed[b] = _u32_to_i32(ws_u32)

        bounds = _build_s2_bounds(rng)
        for bi, bv in enumerate(bounds):
            s2_bounds[b, bi] = bv

    batch = PondV5Batch(
        body_mode=bm_id,
        total_ticks=tot,
        init_cx=init_cx,
        init_cy=init_cy,
        init_E=init_E,
        cos_th_w=cos_th_w,
        sin_th_w=sin_th_w,
        cos_psi_w=cos_psi_w,
        sin_psi_w=sin_psi_w,
        init_theta=init_theta,
        s0_val=s0_val,
        phi_fog=phi_fog,
        world_seed=world_seed,
        inv_mot_perm=inv_mot_perm,
        sens_perm=sens_perm,
        s2_bounds=s2_bounds,
    )
    return batch.to(device)


def repeat_pond_v5_batch(batch: PondV5Batch, n_copies: int) -> PondV5Batch:
    """Tile a `W`-world `PondV5Batch` `n_copies` times in `(n_cand, W)` row-major order."""
    return pb.repeat_batch_tensors(batch, n_copies)


def index_select_pond_v5_batch(batch: PondV5Batch, idx: torch.Tensor | Sequence[int]) -> PondV5Batch:
    """Select world rows `idx` (`[M]`) from `batch` while keeping tensor layout contiguous."""
    return pb.index_select_batch_tensors(batch, idx)


def flip_pond_v5_batch_polarity(batch: PondV5Batch) -> PondV5Batch:
    """Return an exact inversion-twin `PondV5Batch` with only `s0_val` negated (`-s0_val`)."""
    out = batch.clone()
    out.s0_val = (-out.s0_val).contiguous()
    return out


def permute_pond_v5_batch_ports(
    batch: PondV5Batch,
    tau_s: torch.Tensor | Sequence[int] | None = None,
    tau_m: torch.Tensor | Sequence[int] | None = None,
    *,
    sens_perm: torch.Tensor | Sequence[int] | None = None,
    inv_mot_perm: torch.Tensor | Sequence[int] | None = None,
) -> PondV5Batch:
    """Update world-side port maps for Stage 0 exact `dual_perm == 0.0` verification."""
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
        p_sens=V5_P_SENS,
        a_ports=V5_A_PORTS,
    )
    return out


repeat_pond_batch = repeat_pond_v5_batch
index_select_pond_batch = index_select_pond_v5_batch
flip_pond_batch_polarity = flip_pond_v5_batch_polarity


# ---------------------------------------------------------------------------
# Pure-FP32 Reference PondWorldV5 Simulator
# ---------------------------------------------------------------------------

class PondWorldV5:
    """Batched pure-FP32 PyTorch reference engine for `PondWorld-V5` (1:1 parity with CUDA)."""

    def __init__(
        self,
        batch: PondV5Batch,
        *,
        init_state: dict[str, Any] | None = None,
    ) -> None:
        self.batch: PondV5Batch = batch
        self.B: int = batch.batch_size
        self.device: torch.device = batch.device
        self.body_mode: int = int(batch.body_mode)
        self.total_ticks: int = int(batch.total_ticks)

        self._inv_mot_perm_l: torch.Tensor = batch.inv_mot_perm.to(dtype=torch.long)
        self._sens_perm_l: torch.Tensor = batch.sens_perm.to(dtype=torch.long)
        self._phi_fog_i64: torch.Tensor = batch.phi_fog.to(dtype=torch.int64)
        self._v_fog_lut, self._clr_mask_lut, self._fog_mask_lut = _get_fog_luts(self.device)
        self._ones_b: torch.Tensor = torch.ones((self.B,), dtype=torch.float32, device=self.device)
        self._blob_bit_shifts: torch.Tensor = torch.arange(V5_N_BLOBS, dtype=torch.int32, device=self.device)[None, :]
        self._blob_bit_masks: torch.Tensor = (1 << self._blob_bit_shifts).to(dtype=torch.int32)
        self._s2_u_lut: torch.Tensor | None = None

        self._cache_t: int = -1
        self._cache_no_fog: bool = False
        self._cache_u_s: torch.Tensor | None = None
        self._cache_v_f: torch.Tensor | None = None

        self.reset()
        if init_state is not None:
            self.load_state(init_state)

    def _ensure_s2_u_lut(self) -> torch.Tensor:
        if self._s2_u_lut is None:
            t_s2 = torch.arange(2 * V5_SEASON_LEN, V5_T_TOTAL, dtype=torch.int64, device=self.device)[:, None]
            self._s2_u_lut = u_season_at(t_s2, self.batch.s2_bounds[None, :, :]).contiguous()
        return self._s2_u_lut

    def _season_and_fog(self, t_cur: int, *, no_fog: bool) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            self._cache_t == t_cur
            and self._cache_no_fog == no_fog
            and self._cache_u_s is not None
            and self._cache_v_f is not None
        ):
            return self._cache_u_s, self._cache_v_f
        t_season = t_cur % V5_T_TOTAL
        if t_season < 2 * V5_SEASON_LEN:
            u_val = _SEASON01_LUT_PY[t_season]
            u_s = self._ones_b if u_val == 1.0 else (self._ones_b * u_val)
        else:
            u_s = self._ensure_s2_u_lut()[t_season - 2 * V5_SEASON_LEN]
        if no_fog:
            v_f = self._ones_b
        else:
            v_f = self._v_fog_lut[(self._phi_fog_i64 + t_cur) % V5_FOG_PERIOD]
        self._cache_t = t_cur
        self._cache_no_fog = no_fog
        self._cache_u_s = u_s
        self._cache_v_f = v_f
        return u_s, v_f

    def eat_coords(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return current feeding mouth coordinates `(eat_x, eat_y)` (`float32[B]`)."""
        if self.body_mode == V5_BODY_JELLY:
            return self.x, self.y
        return (
            self.x + V5_R_MOUTH_FISH * torch.cos(self.th),
            self.y + V5_R_MOUTH_FISH * torch.sin(self.th),
        )

    def reset(self) -> None:
        """Reset pose, blobs, interoception (`last_food/last_poison`), SplitMix32 counter, and accumulators."""
        dev = self.device
        b = self.B
        self.x = torch.zeros((b,), dtype=torch.float32, device=dev)
        self.y = torch.zeros((b,), dtype=torch.float32, device=dev)
        self.vx = torch.zeros((b,), dtype=torch.float32, device=dev)
        self.vy = torch.zeros((b,), dtype=torch.float32, device=dev)
        self.th = (
            self.batch.init_theta.clone()
            if self.body_mode == V5_BODY_FISH
            else torch.zeros((b,), dtype=torch.float32, device=dev)
        )
        self.om = torch.zeros((b,), dtype=torch.float32, device=dev)
        self.cx = self.batch.init_cx.clone()
        self.cy = self.batch.init_cy.clone()
        self.E = self.batch.init_E.clone()
        self.last_food = torch.zeros((b,), dtype=torch.float32, device=dev)
        self.last_poison = torch.zeros((b,), dtype=torch.float32, device=dev)
        self.grow_mask = torch.zeros((b,), dtype=torch.int32, device=dev)
        self.rng_cnt = torch.zeros((b,), dtype=torch.int32, device=dev)
        self.t: int = 0

        self.accum: dict[str, torch.Tensor] = {
            k: torch.zeros((b,), dtype=torch.float32, device=dev) for k in _ACCUM_KEYS
        }
        self._bind_accum_refs()
        self._cache_t = -1
        self._cache_u_s = None
        self._cache_v_f = None

    def _bind_accum_refs(self) -> None:
        acc = self.accum
        self._r_sum = acc["r_sum"]
        self._s0_sum = acc["s0_sum"]
        self._s1_sum = acc["s1_sum"]
        self._s2_sum = acc["s2_sum"]
        self._rev_sum = acc["rev_sum"]
        self._fog_sum = acc["fog_sum"]
        self._clr_sum = acc["clr_sum"]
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
        self._rev_cnt = acc["rev_cnt"]
        self._fog_cnt = acc["fog_cnt"]
        self._clr_cnt = acc["clr_cnt"]

    def get_state(self) -> dict[str, Any]:
        """Return a deep snapshot (`pond_state` contract) for exact zero-diff chunked resumption."""
        return {
            "x": self.x.clone(),
            "y": self.y.clone(),
            "vx": self.vx.clone(),
            "vy": self.vy.clone(),
            "th": self.th.clone(),
            "om": self.om.clone(),
            "last_food": self.last_food.clone(),
            "last_poison": self.last_poison.clone(),
            "cx": self.cx.clone(),
            "cy": self.cy.clone(),
            "E": self.E.clone(),
            "grow_mask": self.grow_mask.clone(),
            "rng_cnt": self.rng_cnt.clone(),
            "t_done": int(self.t),
            "accum": {k: v.clone() for k, v in self.accum.items()},
        }

    def load_state(self, state: dict[str, Any]) -> None:
        """Restore full physics, interoception, and accumulators from a `get_state()` snapshot."""
        dev = self.device
        self.x = state["x"].to(device=dev, dtype=torch.float32).clone()
        self.y = state["y"].to(device=dev, dtype=torch.float32).clone()
        self.vx = state["vx"].to(device=dev, dtype=torch.float32).clone()
        self.vy = state["vy"].to(device=dev, dtype=torch.float32).clone()
        self.th = state["th"].to(device=dev, dtype=torch.float32).clone()
        self.om = state["om"].to(device=dev, dtype=torch.float32).clone()
        self.cx = state["cx"].to(device=dev, dtype=torch.float32).clone()
        self.cy = state["cy"].to(device=dev, dtype=torch.float32).clone()
        self.E = state["E"].to(device=dev, dtype=torch.float32).clone()
        self.last_food = state["last_food"].to(device=dev, dtype=torch.float32).clone()
        self.last_poison = state["last_poison"].to(device=dev, dtype=torch.float32).clone()
        self.grow_mask = state["grow_mask"].to(device=dev, dtype=torch.int32).clone()
        self.rng_cnt = state["rng_cnt"].to(device=dev, dtype=torch.int32).clone()
        self.t = int(state["t_done"] if "t_done" in state else state.get("t", 0))
        acc = state.get("accum", {})
        self.accum = {
            k: acc[k].to(device=dev, dtype=torch.float32).clone()
            if k in acc
            else torch.zeros((self.B,), dtype=torch.float32, device=dev)
            for k in _ACCUM_KEYS
        }
        self._bind_accum_refs()
        self._cache_t = -1
        self._cache_u_s = None
        self._cache_v_f = None

    @torch.no_grad()
    def obs(
        self,
        *,
        omit_sens: bool = False,
        omit_ctx: bool = False,
        omit_intero: bool = False,
        shuf_intero_val: torch.Tensor | None = None,
        no_fog: bool = False,
    ) -> torch.Tensor:
        """Render 20-port sensory observation `x_t` (`float32[B, 20]`) for current tick `self.t`."""
        if omit_sens:
            return torch.zeros((self.B, V5_P_SENS), dtype=torch.float32, device=self.device)

        u_s, v_f = self._season_and_fog(self.t, no_fog=no_fog)
        z0, z1, z2 = pb.compute_odor_and_wall_zones(
            self.x,
            self.y,
            self.th,
            self.cx,
            self.cy,
            self.E,
            body_mode=self.body_mode,
            cos_psi_w=self.batch.cos_psi_w,
            sin_psi_w=self.batch.sin_psi_w,
            v_f=v_f,
        )

        if omit_ctx:
            z3 = torch.zeros((self.B, 4), dtype=torch.float32, device=self.device)
        else:
            p_a = 0.5 * (1.0 + u_s)
            p_b = 1.0 - p_a
            z3 = torch.stack([p_a, p_a, p_b, p_b], dim=1)

        if omit_intero:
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
            z4 = torch.stack([self.last_food, self.last_food, self.last_poison, self.last_poison], dim=1)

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
    def step(
        self,
        m_phys: torch.Tensor,
        *,
        no_fog: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Advance PondWorld-V5 by one tick using physical motor activations `m_phys [B, 4]`."""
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

        e_eff = V5_C_EFFORT * ((m0 * m0 + m1 * m1) + (m2 * m2 + m3 * m3))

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
            body_mode=self.body_mode,
            cos_th_w=self.batch.cos_th_w,
            sin_th_w=self.batch.sin_th_w,
            check_oob_any=False,
        )

        self.x = x_new
        self.y = y_new
        self.vx = vx_new
        self.vy = vy_new
        self.th = th_new
        self.om = om_new

        if self.body_mode == V5_BODY_JELLY:
            eat_x = x_new
            eat_y = y_new
        else:
            eat_x = x_new + V5_R_MOUTH_FISH * torch.cos(th_new)
            eat_y = y_new + V5_R_MOUTH_FISH * torch.sin(th_new)

        R_m = pb.compute_feeding_kernel(eat_x, eat_y, self.cx, self.cy, self.E)

        t_cur = self.t
        t_season = t_cur % V5_T_TOTAL
        u_s, v_f = self._season_and_fog(t_cur, no_fog=no_fog)
        s_val = self.batch.s0_val * u_s

        r_a = (R_m[:, 0] + R_m[:, 1]) + R_m[:, 2]
        r_b = (R_m[:, 3] + R_m[:, 4]) + R_m[:, 5]
        pos_s = s_val.clamp_min(0.0)
        neg_s = (-s_val).clamp_min(0.0)
        g_food = pos_s * r_a + neg_s * r_b
        g_poison = neg_s * r_a + pos_s * r_b
        r_field = g_food - g_poison
        r_env = r_field - e_eff

        self.last_food = g_food
        self.last_poison = g_poison

        self._r_sum.add_(r_env)
        if t_season < V5_SEASON_LEN:
            self._s0_sum.add_(r_env)
            self._s0_cnt.add_(1.0)
        elif t_season < 2 * V5_SEASON_LEN:
            self._s1_sum.add_(r_env)
            self._s1_cnt.add_(1.0)
        else:
            self._s2_sum.add_(r_env)
            self._s2_cnt.add_(1.0)
            if t_season < 2 * V5_SEASON_LEN + 240:
                self._rev_sum.add_(r_env)
                self._rev_cnt.add_(1.0)

        phi = (self._phi_fog_i64 + t_cur) % V5_FOG_PERIOD
        clr_m = self._clr_mask_lut[phi]
        fog_m = self._fog_mask_lut[phi]
        self._clr_sum.add_(r_env * clr_m)
        self._clr_cnt.add_(clr_m)
        self._fog_sum.add_(r_env * fog_m)
        self._fog_cnt.add_(fog_m)

        self._food_sum.add_(g_food)
        self._pois_sum.add_(g_poison)
        self._eff_sum.add_(e_eff)

        self._wall_cnt.add_((max_xy > V5_WALL_MARGIN).to(dtype=torch.float32))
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
            "v_fog": v_f,
            "s_val": s_val,
            "g_food": g_food,
            "g_poison": g_poison,
            "eat_x": eat_x,
            "eat_y": eat_y,
        }
        return r_env, info

    def summary(self) -> dict[str, torch.Tensor]:
        """Return all 15 locked per-world scalar metrics (`float32[B]`)."""
        acc = self.accum
        t_f = float(max(1, self.t))

        def _safe_div(num: torch.Tensor, den: torch.Tensor) -> torch.Tensor:
            return torch.where(den > 0.0, num / den.clamp_min(1.0), torch.zeros_like(num))

        return {
            "j_life": acc["r_sum"] / t_f,
            "s0_score": _safe_div(acc["s0_sum"], acc["s0_cnt"]),
            "s1_score": _safe_div(acc["s1_sum"], acc["s1_cnt"]),
            "s2_score": _safe_div(acc["s2_sum"], acc["s2_cnt"]),
            "revisit_240": _safe_div(acc["rev_sum"], acc["rev_cnt"]),
            "fog_score": _safe_div(acc["fog_sum"], acc["fog_cnt"]),
            "clear_score": _safe_div(acc["clr_sum"], acc["clr_cnt"]),
            "food_sum": acc["food_sum"].clone(),
            "pois_sum": acc["pois_sum"].clone(),
            "eff_mean": acc["eff_sum"] / t_f,
            "wall_frac": acc["wall_cnt"] / t_f,
            "patches_depleted": acc["resp_cnt"].clone(),
            "mean_speed": acc["speed_sum"] / t_f,
            "max_abs_p": acc["max_abs_p"].clone(),
            "mot_sat_frac": acc["mot_sat_cnt"] / (4.0 * t_f),
        }

    @torch.no_grad()
    def run_controller(
        self,
        controller_fn: Callable[["PondWorldV5", torch.Tensor, int], torch.Tensor],
        *,
        total_ticks: int | None = None,
        omit_sens: bool = False,
        omit_ctx: bool = False,
        omit_intero: bool = False,
        shuf_intero_trace: torch.Tensor | None = None,
        no_fog: bool = False,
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
                shuf_intero_val=shuf_val,
                no_fog=no_fog,
            )
            m_phys = controller_fn(self, obs_t, t)
            r_t, _ = self.step(m_phys, no_fog=no_fog)
            if rew_trace is not None:
                rew_trace[:, t] = r_t
        out: dict[str, Any] = self.summary()
        if rew_trace is not None:
            out["rew_trace"] = rew_trace
        return out


PondWorld = PondWorldV5


# ---------------------------------------------------------------------------
# Reference Baselines & 3-Actuator Quantization (BiTanh / PosTanh / LIF)
# ---------------------------------------------------------------------------

def _normalize_actuator(actuator: str) -> str:
    key = str(actuator).strip().lower()
    if key not in V5_ACTUATORS:
        raise ValueError(f"Unknown actuator={actuator!r}; expected one of {V5_ACTUATORS}")
    return key


_commands_to_mlog = pb.commands_to_mlog_common
_mlog_to_mphys = pb.mlog_to_mphys


def _select_oracle_target(
    world: PondWorldV5,
    s_val: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select best currently-sweet blob `(tx, ty)` and poison repulsion `(rep_x, rep_y)` at `p_eat`."""
    eat_x, eat_y = world.eat_coords()
    dx = world.cx - eat_x[:, None]
    dy = world.cy - eat_y[:, None]
    dist = torch.sqrt(dx * dx + dy * dy + 1e-12)

    is_a_sweet = s_val >= 0.0
    sweet_cx = torch.where(is_a_sweet[:, None], world.cx[:, :3], world.cx[:, 3:])
    sweet_cy = torch.where(is_a_sweet[:, None], world.cy[:, :3], world.cy[:, 3:])
    sweet_e = torch.where(is_a_sweet[:, None], world.E[:, :3], world.E[:, 3:])
    sweet_d = torch.where(is_a_sweet[:, None], dist[:, :3], dist[:, 3:])

    score = (sweet_e - 0.12).clamp_min(0.01) / (sweet_d + 0.22)
    best_i = score.argmax(dim=1, keepdim=True)
    tx = torch.gather(sweet_cx, 1, best_i).squeeze(1)
    ty = torch.gather(sweet_cy, 1, best_i).squeeze(1)

    pois_dx = torch.where(is_a_sweet[:, None], dx[:, 3:], dx[:, :3])
    pois_dy = torch.where(is_a_sweet[:, None], dy[:, 3:], dy[:, :3])
    pois_e = torch.where(is_a_sweet[:, None], world.E[:, 3:], world.E[:, :3])
    pois_d = torch.where(is_a_sweet[:, None], dist[:, 3:], dist[:, :3])
    w_rep = pois_e * ((1.0 - pois_d / 0.54).clamp_min(0.0) ** 2) * (s_val.abs()[:, None])
    rep_x = -(w_rep * (pois_dx / (pois_d + 1e-4))).sum(dim=1) * 1.8
    rep_y = -(w_rep * (pois_dy / (pois_d + 1e-4))).sum(dim=1) * 1.8
    return tx, ty, rep_x, rep_y


def _edge_camper_target(
    world: PondWorldV5,
    tx_c: torch.Tensor,
    ty_c: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Target the origin-facing rim outside `R_eat + r_mouth + 0.02` of ALL 6 blobs."""
    rim_d = V5_R_EAT + 0.02 + (V5_R_MOUTH_FISH if world.body_mode == V5_BODY_FISH else 0.0)
    r_c = torch.sqrt(tx_c * tx_c + ty_c * ty_c + 1e-12)
    scale = ((r_c - rim_d) / r_c).clamp_min(0.0)
    camp_x = tx_c * scale
    camp_y = ty_c * scale
    dx_all = camp_x[:, None] - world.cx
    dy_all = camp_y[:, None] - world.cy
    min_d = torch.sqrt(dx_all * dx_all + dy_all * dy_all + 1e-12).min(dim=1).values
    safe = min_d >= rim_d
    camp_x = torch.where(safe, camp_x, torch.zeros_like(camp_x))
    camp_y = torch.where(safe, camp_y, torch.zeros_like(camp_y))
    return camp_x, camp_y


def _pd_commands(
    world: PondWorldV5,
    tx: torch.Tensor,
    ty: torch.Tensor,
    rep_x: torch.Tensor,
    rep_y: torch.Tensor,
    *,
    actuator: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Body-aware PD steering commands `(u_01, u_23)` bringing `p_eat` toward `(tx, ty)`."""
    gain = 1.0 if actuator == "bitanh" else 1.35

    if world.body_mode == V5_BODY_JELLY:
        dx = tx - world.x
        dy = ty - world.y
        ax = gain * (11.0 * dx - 42.0 * world.vx + rep_x)
        ay = gain * (11.0 * dy - 42.0 * world.vy + rep_y)
        u_01 = ax * world.batch.cos_th_w + ay * world.batch.sin_th_w
        u_23 = -ax * world.batch.sin_th_w + ay * world.batch.cos_th_w
        return u_01, u_23

    c_th = torch.cos(world.th)
    s_th = torch.sin(world.th)
    dx_b = tx - world.x
    dy_b = ty - world.y
    gx = dx_b + 0.25 * rep_x
    gy = dy_b + 0.25 * rep_y
    err_fwd_b = gx * c_th + gy * s_th
    err_lat_b = -gx * s_th + gy * c_th
    dist_b = torch.sqrt(dx_b * dx_b + dy_b * dy_b + 1e-12)

    eat_x = world.x + V5_R_MOUTH_FISH * c_th
    eat_y = world.y + V5_R_MOUTH_FISH * s_th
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
def run_pond_v5_controller(
    batch: PondV5Batch,
    controller: str,
    *,
    actuator: str = "bitanh",
    no_fog: bool = False,
    omit_sens: bool = False,
    omit_ctx: bool = False,
    total_ticks: int | None = None,
    seed: int = 0,
    return_rew_trace: bool = False,
) -> dict[str, Any]:
    """Run a built-in reference controller on `PondV5Batch` under the specified `actuator`."""
    ctrl = str(controller).strip().lower()
    if ctrl not in V5_CONTROLLERS:
        raise ValueError(f"Unknown controller={controller!r}; expected one of {V5_CONTROLLERS}")
    act = _normalize_actuator(actuator)

    world = PondWorldV5(batch)
    dev = world.device
    b_size = world.B
    tot = world.total_ticks if total_ticks is None else int(total_ticks)

    rng = torch.Generator(device=dev)
    rng.manual_seed(int(seed) * 1000003 + 17 + 97 * V5_ACTUATORS.index(act) + 7 * world.body_mode)

    rew_trace = (
        torch.empty((b_size, tot), dtype=torch.float32, device=dev)
        if return_rew_trace
        else None
    )

    zeros_b = torch.zeros((b_size,), dtype=torch.float32, device=dev)
    zeros_4 = torch.zeros((b_size, V5_A_PORTS), dtype=torch.float32, device=dev)
    ones_4 = torch.ones((b_size, V5_A_PORTS), dtype=torch.float32, device=dev)

    mem_tx = torch.zeros((b_size,), dtype=torch.float32, device=dev)
    mem_ty = torch.zeros((b_size,), dtype=torch.float32, device=dev)
    mem_valid = torch.zeros((b_size,), dtype=torch.bool, device=dev)
    prev_sign = torch.zeros((b_size,), dtype=torch.float32, device=dev)

    for t in range(tot):
        u_s, v_f = world._season_and_fog(t, no_fog=no_fog)
        s_val = batch.s0_val * u_s

        if ctrl == "still" or omit_sens:
            m_log = zeros_4
        elif ctrl == "blind_sat":
            m_log = ones_4
        elif ctrl == "blind_rand":
            if act == "bitanh":
                m_log = torch.tanh(torch.randn((b_size, V5_A_PORTS), generator=rng, device=dev) * 0.25)
            elif act == "postanh":
                m_log = torch.tanh(torch.randn((b_size, V5_A_PORTS), generator=rng, device=dev).clamp_min(0.0) * 0.36)
            else:
                u_r = torch.rand((b_size, V5_A_PORTS), generator=rng, device=dev)
                m_log = (u_r < 0.055).to(dtype=torch.float32)
        elif ctrl == "edge_camper":
            tx_c, ty_c, _, _ = _select_oracle_target(world, s_val)
            camp_x, camp_y = _edge_camper_target(world, tx_c, ty_c)
            u_01, u_23 = _pd_commands(world, camp_x, camp_y, zeros_b, zeros_b, actuator=act)
            u_01 = u_01.clamp(-0.5, 0.5)
            u_23 = u_23.clamp(-0.5, 0.5)
            m_log = _commands_to_mlog(u_01, u_23, act, rng)
        elif ctrl == "oracle_react":
            tx, ty, rep_x, rep_y = _select_oracle_target(world, s_val)
            u_01, u_23 = _pd_commands(world, tx, ty, rep_x, rep_y, actuator=act)
            can_see = v_f > 0.05
            u_01 = torch.where(can_see, u_01, zeros_b)
            u_23 = torch.where(can_see, u_23, zeros_b)
            m_log = _commands_to_mlog(u_01, u_23, act, rng)
        else:
            cur_sign = torch.where(s_val >= 0.0, torch.ones_like(s_val), -torch.ones_like(s_val))
            if t > 0 and not omit_ctx:
                flipped = cur_sign != prev_sign
                mem_valid = mem_valid & (~flipped)
            prev_sign = cur_sign

            tx_now, ty_now, rep_x_now, rep_y_now = _select_oracle_target(world, s_val)
            can_see = v_f > 0.05
            mem_tx = torch.where(can_see, tx_now, mem_tx)
            mem_ty = torch.where(can_see, ty_now, mem_ty)
            mem_valid = mem_valid | can_see

            rep_x = torch.where(can_see, rep_x_now, zeros_b)
            rep_y = torch.where(can_see, rep_y_now, zeros_b)
            u_01, u_23 = _pd_commands(world, mem_tx, mem_ty, rep_x, rep_y, actuator=act)
            active = can_see | mem_valid
            u_01 = torch.where(active, u_01, zeros_b)
            u_23 = torch.where(active, u_23, zeros_b)
            m_log = _commands_to_mlog(u_01, u_23, act, rng)

        m_phys = _mlog_to_mphys(m_log, world._inv_mot_perm_l)
        r_t, _ = world.step(m_phys, no_fog=no_fog)
        if rew_trace is not None:
            rew_trace[:, t] = r_t

    out: dict[str, Any] = world.summary()
    if rew_trace is not None:
        out["rew_trace"] = rew_trace
    return out


run_pond_controller = run_pond_v5_controller


@torch.no_grad()
def _run_batched_baseline_suite(
    base_batch: PondV5Batch,
    *,
    seed: int = 0,
) -> dict[str, dict[str, torch.Tensor]]:
    """Run all 18 `(actuator in {bitanh, postanh, lif}) x 6 baselines` in one batched `PondWorldV5`."""
    w_cnt = base_batch.batch_size
    specs: list[tuple[str, str, bool]] = []
    for act in V5_ACTUATORS:
        specs.extend([
            (act, "still", False),
            (act, "blind_sat", False),
            (act, "edge_camper", False),
            (act, "oracle_react", False),
            (act, "oracle_mem", False),
            (act, "oracle_no_fog", True),
        ])
    n_spec = len(specs)
    big_batch = repeat_pond_v5_batch(base_batch, n_spec)
    world = PondWorldV5(big_batch)
    dev = world.device
    tot = world.total_ticks
    b_all = world.B

    rngs = {
        act: torch.Generator(device=dev).manual_seed(
            int(seed) * 1000003 + 17 + 97 * V5_ACTUATORS.index(act) + 7 * world.body_mode
        )
        for act in V5_ACTUATORS
    }

    no_fog_mask = torch.zeros((b_all,), dtype=torch.bool, device=dev)
    for si, (_, _, nf) in enumerate(specs):
        if nf:
            no_fog_mask[si * w_cnt : (si + 1) * w_cnt] = True

    gain_vec = torch.ones((b_all,), dtype=torch.float32, device=dev)
    for si, (act, _, _) in enumerate(specs):
        if act != "bitanh":
            gain_vec[si * w_cnt : (si + 1) * w_cnt] = 1.35

    mem_tx = torch.zeros((b_all,), dtype=torch.float32, device=dev)
    mem_ty = torch.zeros((b_all,), dtype=torch.float32, device=dev)
    mem_valid = torch.zeros((b_all,), dtype=torch.bool, device=dev)
    prev_sign = torch.zeros((b_all,), dtype=torch.float32, device=dev)
    zeros_b = torch.zeros((b_all,), dtype=torch.float32, device=dev)

    idx_still = [si for si, (_, c, _) in enumerate(specs) if c == "still"]
    idx_sat = [si for si, (_, c, _) in enumerate(specs) if c == "blind_sat"]
    idx_camp = [si for si, (_, c, _) in enumerate(specs) if c == "edge_camper"]
    idx_react = [si for si, (_, c, _) in enumerate(specs) if c == "oracle_react"]
    idx_mem = [si for si, (_, c, _) in enumerate(specs) if c in ("oracle_mem", "oracle_no_fog")]

    camp_mask = torch.zeros((b_all,), dtype=torch.bool, device=dev)
    react_mask = torch.zeros((b_all,), dtype=torch.bool, device=dev)
    mem_mask = torch.zeros((b_all,), dtype=torch.bool, device=dev)
    for si in idx_camp:
        camp_mask[si * w_cnt : (si + 1) * w_cnt] = True
    for si in idx_react:
        react_mask[si * w_cnt : (si + 1) * w_cnt] = True
    for si in idx_mem:
        mem_mask[si * w_cnt : (si + 1) * w_cnt] = True

    act_slices = {
        act: slice(ai * 6 * w_cnt, (ai + 1) * 6 * w_cnt)
        for ai, act in enumerate(V5_ACTUATORS)
    }

    for t in range(tot):
        u_s, v_f_raw = world._season_and_fog(t, no_fog=False)
        v_f = torch.where(no_fog_mask, world._ones_b, v_f_raw)
        s_val = big_batch.s0_val * u_s
        can_see = v_f > 0.05

        tx_now, ty_now, rep_x_now, rep_y_now = _select_oracle_target(world, s_val)

        cur_sign = torch.where(s_val >= 0.0, world._ones_b, -world._ones_b)
        if t > 0:
            mem_valid = mem_valid & (cur_sign == prev_sign)
        prev_sign = cur_sign

        mem_tx = torch.where(can_see, tx_now, mem_tx)
        mem_ty = torch.where(can_see, ty_now, mem_ty)
        mem_valid = mem_valid | can_see

        camp_x, camp_y = _edge_camper_target(world, tx_now, ty_now)

        tx = torch.where(camp_mask, camp_x, torch.where(mem_mask, mem_tx, tx_now))
        ty = torch.where(camp_mask, camp_y, torch.where(mem_mask, mem_ty, ty_now))
        rep_x = torch.where(camp_mask | (~can_see), zeros_b, rep_x_now)
        rep_y = torch.where(camp_mask | (~can_see), zeros_b, rep_y_now)

        if world.body_mode == V5_BODY_JELLY:
            dx = tx - world.x
            dy = ty - world.y
            ax = gain_vec * (11.0 * dx - 42.0 * world.vx + rep_x)
            ay = gain_vec * (11.0 * dy - 42.0 * world.vy + rep_y)
            u_01 = ax * big_batch.cos_th_w + ay * big_batch.sin_th_w
            u_23 = -ax * big_batch.sin_th_w + ay * big_batch.cos_th_w
        else:
            c_th = torch.cos(world.th)
            s_th = torch.sin(world.th)
            dx_b = tx - world.x
            dy_b = ty - world.y
            gx = dx_b + 0.25 * rep_x
            gy = dy_b + 0.25 * rep_y
            err_fwd_b = gx * c_th + gy * s_th
            err_lat_b = -gx * s_th + gy * c_th
            dist_b = torch.sqrt(dx_b * dx_b + dy_b * dy_b + 1e-12)

            eat_x = world.x + V5_R_MOUTH_FISH * c_th
            eat_y = world.y + V5_R_MOUTH_FISH * s_th
            dx_e = tx - eat_x
            dy_e = ty - eat_y
            err_fwd_e = (dx_e + 0.25 * rep_x) * c_th + (dy_e + 0.25 * rep_y) * s_th
            dist_e = torch.sqrt(dx_e * dx_e + dy_e * dy_e + 1e-12)
            v_par = world.vx * c_th + world.vy * s_th

            ang_err = torch.atan2(err_lat_b, err_fwd_b)
            close = (dist_e < 0.16) | (dist_b < 0.18)
            u_23 = torch.where(
                close,
                -gain_vec * 10.0 * world.om,
                gain_vec * (4.2 * ang_err - 12.5 * world.om),
            )
            align = torch.cos(ang_err).clamp_min(0.0)
            u_01 = torch.where(
                close,
                gain_vec * (11.5 * err_fwd_e - 42.0 * v_par),
                gain_vec * (11.5 * align * dist_e - 42.0 * v_par),
            )

        u_01 = torch.where(camp_mask, u_01.clamp(-0.5, 0.5), u_01)
        u_23 = torch.where(camp_mask, u_23.clamp(-0.5, 0.5), u_23)
        u_01 = torch.where(react_mask & (~can_see), zeros_b, u_01)
        u_23 = torch.where(react_mask & (~can_see), zeros_b, u_23)
        u_01 = torch.where(mem_mask & (~(can_see | mem_valid)), zeros_b, u_01)
        u_23 = torch.where(mem_mask & (~(can_see | mem_valid)), zeros_b, u_23)

        m_log = torch.empty((b_all, V5_A_PORTS), dtype=torch.float32, device=dev)
        for act in V5_ACTUATORS:
            sl = act_slices[act]
            m_log[sl] = _commands_to_mlog(u_01[sl], u_23[sl], act, rngs[act])
        for si in idx_still:
            m_log[si * w_cnt : (si + 1) * w_cnt] = 0.0
        for si in idx_sat:
            m_log[si * w_cnt : (si + 1) * w_cnt] = 1.0

        m_phys = _mlog_to_mphys(m_log, world._inv_mot_perm_l)
        world.step(m_phys, no_fog=False)

    full_sum = world.summary()
    out: dict[str, dict[str, torch.Tensor]] = {}
    for si, (act, ctrl_tag, _) in enumerate(specs):
        lo, hi = si * w_cnt, (si + 1) * w_cnt
        out[f"{act}:{ctrl_tag}"] = {k: v[lo:hi].clone() for k, v in full_sum.items()}
    return out


def verify_v5_pond_baselines(device: torch.device | str = "cpu") -> dict[str, Any]:
    """Verify PondWorld-V5 physics, fish-mouth & origin-safety bounds, and 3-actuator skylines."""
    dev = torch.device(device)
    seeds = list(V5_EVAL_WORLD_SEEDS)
    pols = balanced_polarities(len(seeds))
    results: dict[str, Any] = {
        "seeds": seeds,
        "polarities_pos": sum(1 for p in pols if p > 0.0),
        "polarities_neg": sum(1 for p in pols if p < 0.0),
        "cases": {},
    }

    for body_id, body_name in enumerate(V5_BODY_NAMES):
        batch = build_v5_pond_batch(seeds, body_mode=body_id, polarities=pols, device=dev)
        suite = _run_batched_baseline_suite(batch, seed=0)
        for act in V5_ACTUATORS:
            key = f"{act}_{body_name}"
            r_still = suite[f"{act}:still"]
            r_sat = suite[f"{act}:blind_sat"]
            r_camp = suite[f"{act}:edge_camper"]
            r_react = suite[f"{act}:oracle_react"]
            r_mem = suite[f"{act}:oracle_mem"]
            r_nofog = suite[f"{act}:oracle_no_fog"]

            still_j = float(r_still["j_life"].mean().item())
            sat_j = float(r_sat["j_life"].mean().item())
            camp_j = float(r_camp["j_life"].mean().item())
            react_j = float(r_react["j_life"].mean().item())
            mem_j = float(r_mem["j_life"].mean().item())
            nofog_j = float(r_nofog["j_life"].mean().item())

            react_fog = float(r_react["fog_score"].mean().item())
            mem_fog = float(r_mem["fog_score"].mean().item())
            mem_clr = float(r_mem["clear_score"].mean().item())
            fog_boost_pct = 100.0 * (mem_fog - react_fog) / max(1e-6, abs(react_fog))

            max_p = max(
                float(r["max_abs_p"].max().item())
                for r in (r_still, r_sat, r_camp, r_react, r_mem, r_nofog)
            )

            assert still_j == 0.0, f"{key}: still={still_j} != 0.0"
            assert abs(sat_j - (-0.040)) < 1e-5, f"{key}: blind_sat={sat_j} != -0.040"
            assert camp_j <= 0.005 and camp_j <= 0.05 * mem_j, (
                f"{key}: edge_camper={camp_j} exceeds anti-exploit cap (0.005 / 5% of oracle_mem={mem_j})"
            )
            assert mem_j >= 0.25, f"{key}: oracle_mem={mem_j} < +0.25"
            assert mem_fog > react_fog, f"{key}: mem_fog={mem_fog} <= react_fog={react_fog}"
            assert max_p <= 1.0, f"{key}: max|p|={max_p} > 1.0"

            results["cases"][key] = {
                "still": still_j,
                "blind_sat": sat_j,
                "edge_camper": camp_j,
                "oracle_react": react_j,
                "oracle_mem": mem_j,
                "oracle_no_fog": nofog_j,
                "s0": float(r_mem["s0_score"].mean().item()),
                "s1": float(r_mem["s1_score"].mean().item()),
                "s2": float(r_mem["s2_score"].mean().item()),
                "revisit_240": float(r_mem["revisit_240"].mean().item()),
                "clear_score": mem_clr,
                "react_fog": react_fog,
                "mem_fog": mem_fog,
                "fog_boost_pct": fog_boost_pct,
                "eff_mean": float(r_mem["eff_mean"].mean().item()),
                "patches_depleted": float(r_mem["patches_depleted"].mean().item()),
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
        raise ValueError(f"Unknown act_mode={act_mode!r}; expected bitanh/postanh/lif")
    return mapping[key]


def _extract_v5_const_tensors(pond_consts_tensors: Any) -> tuple[torch.Tensor, ...]:
    if isinstance(pond_consts_tensors, PondV5Batch):
        return tuple(getattr(pond_consts_tensors, k) for k in V5_CONST_TENSOR_NAMES)
    if isinstance(pond_consts_tensors, Mapping):
        missing = [k for k in V5_CONST_TENSOR_NAMES if k not in pond_consts_tensors]
        if missing:
            raise KeyError(f"Missing PondV5 constant tensor keys: {missing}")
        return tuple(pond_consts_tensors[k] for k in V5_CONST_TENSOR_NAMES)
    if isinstance(pond_consts_tensors, (tuple, list)):
        if len(pond_consts_tensors) != len(V5_CONST_TENSOR_NAMES):
            raise ValueError(
                f"Expected {len(V5_CONST_TENSOR_NAMES)} PondV5 constant tensors, got {len(pond_consts_tensors)}"
            )
        return tuple(pond_consts_tensors)
    raise TypeError(
        "pond_consts_tensors must be PondV5Batch, Mapping[str, Tensor], or 10-tuple of Tensors"
    )


def pack_cuda_args(
    pond_consts_tensors: Any,
    pond_pose_t: torch.Tensor,
    pond_blobs_t: torch.Tensor,
    pond_i32_t: torch.Tensor,
    pond_acc_t: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Pack and strictly validate all 14 `PondWorld-V5` CUDA kernel tensors in parameter order."""
    consts = _extract_v5_const_tensors(pond_consts_tensors)
    all_args = consts + (pond_pose_t, pond_blobs_t, pond_i32_t, pond_acc_t)
    assert len(all_args) == 14, f"Expected 14 PondV5 CUDA tensors, got {len(all_args)}"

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
        (torch.float32, (b_pond,)),
        (torch.float32, (b_pond,)),
        (torch.float32, (b_pond,)),
        (torch.float32, (b_pond,)),
        (torch.int32, (b_pond,)),
        (torch.int32, (b_pond,)),
        (torch.int32, (b_pond, V5_A_PORTS)),
        (torch.int32, (b_pond, V5_P_SENS)),
        (torch.int32, (b_pond, 11)),
    )
    for idx, (tensor, (exp_dtype, exp_shape)) in enumerate(zip(consts, const_specs)):
        name = V5_CONST_TENSOR_NAMES[idx]
        assert tensor.dtype == exp_dtype, f"{name} dtype {tensor.dtype} != {exp_dtype}"
        assert tuple(tensor.shape) == exp_shape, f"{name} shape {tuple(tensor.shape)} != {exp_shape}"

    dyn_specs = (
        ("pond_pose_t", pond_pose_t, torch.float32, (b_dyn, 8)),
        ("pond_blobs_t", pond_blobs_t, torch.float32, (b_dyn, 18)),
        ("pond_i32_t", pond_i32_t, torch.int32, (b_dyn, 2)),
        ("pond_acc_t", pond_acc_t, torch.float32, (b_dyn, len(_ACCUM_KEYS))),
    )
    for name, tensor, exp_dtype, exp_shape in dyn_specs:
        assert tensor.dtype == exp_dtype, f"{name} dtype {tensor.dtype} != {exp_dtype}"
        assert tuple(tensor.shape) == exp_shape, f"{name} shape {tuple(tensor.shape)} != {exp_shape}"

    return all_args


def get_cuda_world_snippet(
    *,
    body_mode: int | str = V5_BODY_FISH,
    act_mode: int | str = pb.POND_ACT_POSTANH,
    no_abl: bool = False,
) -> dict[str, Any]:
    """Return Warp-25 CUDA world snippet (`defines_cu`, `helpers_cu`, metadata, `pack_cuda_args`) for `pond_v5`."""
    _, bm_id = normalize_body_mode(body_mode)
    am_id = _normalize_act_mode_id(act_mode)
    na = 1 if bool(no_abl) else 0

    defines_cu = f"""
#ifndef P_DIM
#define P_DIM {V5_P_SENS}
#endif
#ifndef A_PORTS
#define A_PORTS {V5_A_PORTS}
#endif
#ifndef N_BLOBS
#define N_BLOBS {V5_N_BLOBS}
#endif
#ifndef N_MID
#define N_MID 768
#endif
#ifndef BODY_JELLY
#define BODY_JELLY {V5_BODY_JELLY}
#endif
#ifndef BODY_FISH
#define BODY_FISH {V5_BODY_FISH}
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

#define ABL_OMIT_SENS        {V5_ABL_OMIT_SENS}
#define ABL_OMIT_CTX         {V5_ABL_OMIT_CTX}
#define ABL_NO_FOG           {V5_ABL_NO_FOG}
#define ABL_ZERO_H_FOG       {V5_ABL_ZERO_H_FOG}
#define ABL_FREEZE_MID_PLAST {V5_ABL_FREEZE_MID_PLAST}
#define ABL_INHIB            {V5_ABL_INHIB}
#define ABL_OMIT_INTERO      {V5_ABL_OMIT_INTERO}
#define ABL_ZERO_GLOB        {V5_ABL_ZERO_GLOB}
#define ABL_ZERO_SEMI        {V5_ABL_ZERO_SEMI}
#define ABL_NO_PLAST         {V5_ABL_NO_PLAST}
#define ABL_NO_REWIRE        {V5_ABL_NO_REWIRE}

#define POSE_DIM      8
#define POND_ACC_DIM  {len(_ACCUM_KEYS)}
#ifndef TRAJ_PACK_DIM
#define TRAJ_PACK_DIM 28
#endif

#define V5_PI_F      3.14159265358979323846f
#define V5_TWO_PI_F  6.28318530717958647692f

#define EVO_WORLD_RO_PARAMS_DECL \\
    const float* __restrict__ g_cos_th_w, \\
    const float* __restrict__ g_sin_th_w, \\
    const float* __restrict__ g_cos_psi_w, \\
    const float* __restrict__ g_sin_psi_w, \\
    const float* __restrict__ g_s0_val, \\
    const int* __restrict__ g_phi_fog, \\
    const int* __restrict__ g_world_seed, \\
    const int* __restrict__ g_inv_mot_perm, \\
    const int* __restrict__ g_sens_perm, \\
    const int* __restrict__ g_s2_bounds

#define EVO_WORLD_RO_ARGS_PASS \\
    g_cos_th_w, g_sin_th_w, g_cos_psi_w, g_sin_psi_w, g_s0_val, \\
    g_phi_fog, g_world_seed, g_inv_mot_perm, g_sens_perm, g_s2_bounds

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
    float last_food, last_poison;
    float cx[N_BLOBS];
    float cy[N_BLOBS];
    float E[N_BLOBS];
    unsigned int grow_mask;
    unsigned int rng_cnt;
    float cos_th_w, sin_th_w, cos_psi_w, sin_psi_w, s0_val;
    int phi_fog;
    unsigned int world_seed;
    int inv_mot_perm[A_PORTS];
    int sens_perm[P_DIM];
    int s2_bounds[11];
#if ACT_MODE == ACT_LIF
    float lam_pre;
    float om_lam_pre;
#endif
    float us_cur;
    float vf_cur;
    float r_true_cur;
    float s_val_cur;
    float e_eff_cur;
    float g_food_cur;
    float g_poison_cur;
    float eat_x_cur;
    float eat_y_cur;
    float us_stage1;
    int s2_cursor;
#if BODY_MODE == BODY_FISH
    float sin_th_cur;
    float cos_th_cur;
#endif
    float r_sum;
    float s0_sum;
    float s1_sum;
    float s2_sum;
    float rev_sum;
    float fog_sum;
    float clr_sum;
    float food_sum;
    float pois_sum;
    float eff_sum;
    float speed_sum;
    float max_abs_p;
    int wall_cnt;
    int resp_cnt;
    int fog_cnt;
    int clr_cnt;
    int s0_cnt;
    int s1_cnt;
    int s2_cnt;
    int rev_cnt;
    int mot_sat_cnt;
#if !NO_ABL
    float mot_max_abs[A_PORTS];
#endif
};

__device__ __forceinline__ float v5_u_season_fast(int ts, const int* bnd, int& cursor) {
    if (ts == 0 || cursor < 1 || ts < bnd[cursor] - 15) cursor = 1;
    if (ts < bnd[1] - 15) return 1.0f;
    #pragma unroll 1
    while (cursor <= 9 && ts >= bnd[cursor] + 15) {
        ++cursor;
    }
    if (cursor > 9) return -1.0f;
    int bk = bnd[cursor];
    if (ts >= bk - 15) {
        float hit_sgn = (cursor & 1) ? 1.0f : -1.0f;
        return hit_sgn * evo_cos_pi(V5_PI_F * ((float)(ts - (bk - 15)) + 0.5f) / 30.0f);
    }
    return ((cursor - 1) & 1) ? -1.0f : 1.0f;
}

__device__ __forceinline__ float v5_v_fog_at(int phi, bool no_fog) {
    if (no_fog || phi < 72) return 1.0f;
    if (phi < 80) {
        return 0.5f * (1.0f + evo_cos_pi(V5_PI_F * ((float)(phi - 72) + 0.5f) / 8.0f));
    }
    if (phi < 112) return 0.0f;
    return 0.5f * (1.0f - evo_cos_pi(V5_PI_F * ((float)(phi - 112) + 0.5f) / 8.0f));
}

__device__ __forceinline__ void evo_world_init_smem(
    int b,
    int B_pond,
    PondSmem& sp,
    float* __restrict__ g_mot_max_abs,
    EVO_WORLD_KERNEL_PARAMS_DECL
) {
    int wp = (b < B_pond) ? b : (b % B_pond);
    sp.s2_cursor = 1;
    sp.cos_th_w = __ldg(&g_cos_th_w[wp]);
    sp.sin_th_w = __ldg(&g_sin_th_w[wp]);
    sp.cos_psi_w = __ldg(&g_cos_psi_w[wp]);
    sp.sin_psi_w = __ldg(&g_sin_psi_w[wp]);
    sp.s0_val = __ldg(&g_s0_val[wp]);
    sp.phi_fog = __ldg(&g_phi_fog[wp]);
    sp.world_seed = (unsigned int)__ldg(&g_world_seed[wp]);
    #pragma unroll
    for (int a = 0; a < A_PORTS; ++a) {
        sp.inv_mot_perm[a] = __ldg(&g_inv_mot_perm[wp * A_PORTS + a]);
    }
    #pragma unroll
    for (int s = 0; s < P_DIM; ++s) {
        sp.sens_perm[s] = __ldg(&g_sens_perm[wp * P_DIM + s]);
    }
    #pragma unroll
    for (int k = 0; k < 11; ++k) {
        sp.s2_bounds[k] = __ldg(&g_s2_bounds[wp * 11 + k]);
    }

    const float* bp = g_pond_pose + (size_t)b * 8u;
    sp.x = bp[0];
    sp.y = bp[1];
    sp.vx = bp[2];
    sp.vy = bp[3];
    sp.th = bp[4];
    sp.om = bp[5];
    sp.last_food = bp[6];
    sp.last_poison = bp[7];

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
    sp.rev_sum = ba[4];
    sp.fog_sum = ba[5];
    sp.clr_sum = ba[6];
    sp.food_sum = ba[7];
    sp.pois_sum = ba[8];
    sp.eff_sum = ba[9];
    sp.wall_cnt = (int)ba[10];
    sp.resp_cnt = (int)ba[11];
    sp.speed_sum = ba[12];
    sp.max_abs_p = ba[13];
    sp.mot_sat_cnt = (int)ba[14];
    sp.s0_cnt = (int)ba[15];
    sp.s1_cnt = (int)ba[16];
    sp.s2_cnt = (int)ba[17];
    sp.rev_cnt = (int)ba[18];
    sp.fog_cnt = (int)ba[19];
    sp.clr_cnt = (int)ba[20];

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
    (void)g_cos_th_w;
    (void)g_sin_th_w;
    (void)g_cos_psi_w;
    (void)g_sin_psi_w;
    (void)g_s0_val;
    (void)g_world_seed;
    (void)g_inv_mot_perm;
    (void)g_sens_perm;
    (void)g_s2_bounds;
#if NO_ABL
    (void)wp;
    (void)flags;
    (void)g_phi_fog;
    return false;
#else
    return ((flags & ABL_ZERO_H_FOG) != 0)
        && ((flags & ABL_NO_FOG) == 0)
        && ((__ldg(&g_phi_fog[wp]) % 120) == 80);
#endif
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
#if NO_ABL
    (void)t;
    (void)flags;
    (void)sp;
    return false;
#else
    return ((flags & ABL_ZERO_H_FOG) != 0)
        && ((flags & ABL_NO_FOG) == 0)
        && (((t + 1 + sp.phi_fog) % 120) == 80);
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
    if ((flags & ABL_OMIT_SENS) != 0) {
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
    float vf = 0.0f, us = 0.0f, px = 0.0f, py = 0.0f, ca = 0.0f, sa = 0.0f;
    if (lane == 0) {
        int phi = (t + sp.phi_fog) % 120;
#if NO_ABL
        vf = v5_v_fog_at(phi, false);
#else
        vf = v5_v_fog_at(phi, (flags & ABL_NO_FOG) != 0);
#endif
        int ts = t % 7200;
        us = v5_u_season_fast(ts, sp.s2_bounds, sp.s2_cursor);
        sp.vf_cur = vf;
        sp.us_cur = us;
        px = sp.x;
        py = sp.y;
#if BODY_MODE == BODY_JELLY
        ca = sp.cos_psi_w;
        sa = sp.sin_psi_w;
#else
        evo_sincos_pi(sp.th, sa, ca);
        sp.sin_th_cur = sa;
        sp.cos_th_cur = ca;
#endif
    }
    vf = __shfl_sync(0xFFFFFFFFu, vf, 0);
    us = __shfl_sync(0xFFFFFFFFu, us, 0);
    px = __shfl_sync(0xFFFFFFFFu, px, 0);
    py = __shfl_sync(0xFFFFFFFFu, py, 0);
    ca = __shfl_sync(0xFFFFFFFFu, ca, 0);
    sa = __shfl_sync(0xFFFFFFFFu, sa, 0);

    evo_pond_eval_zone02_warp<true>(lane, px, py, ca, sa, vf, sp, s_xraw);

    if (lane == 28) {
#if NO_ABL
        float p_a = 0.5f * (1.0f + us);
        float p_b = 1.0f - p_a;
        s_xraw[12] = p_a;
        s_xraw[13] = p_a;
        s_xraw[14] = p_b;
        s_xraw[15] = p_b;
#else
        if ((flags & ABL_OMIT_CTX) != 0) {
            s_xraw[12] = 0.0f;
            s_xraw[13] = 0.0f;
            s_xraw[14] = 0.0f;
            s_xraw[15] = 0.0f;
        } else {
            float p_a = 0.5f * (1.0f + us);
            float p_b = 1.0f - p_a;
            s_xraw[12] = p_a;
            s_xraw[13] = p_a;
            s_xraw[14] = p_b;
            s_xraw[15] = p_b;
        }
#endif
    }

    if (lane == 29) {
#if NO_ABL
        (void)b;
        (void)shuf_B;
        (void)shuf_t_base;
        (void)shuf_T;
        (void)shuf_intero_ext;
        s_xraw[16] = sp.last_food;
        s_xraw[17] = sp.last_food;
        s_xraw[18] = sp.last_poison;
        s_xraw[19] = sp.last_poison;
#else
        if ((flags & ABL_OMIT_INTERO) != 0) {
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
            s_xraw[16] = sp.last_food;
            s_xraw[17] = sp.last_food;
            s_xraw[18] = sp.last_poison;
            s_xraw[19] = sp.last_poison;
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
    float e_eff = 0.0f, s_val = 0.0f, us_cur = 0.0f;

    if (lane == 0) {
#if !NO_ABL
        if (rec_intero != nullptr) {
            size_t dst_off = ((size_t)b * (size_t)rec_T + (size_t)(t - t_rec_base)) * 4u;
            if ((flags & (ABL_OMIT_SENS | ABL_OMIT_INTERO)) != 0) {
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
                rec_intero[dst_off + 0u] = sp.last_food;
                rec_intero[dst_off + 1u] = sp.last_food;
                rec_intero[dst_off + 2u] = sp.last_poison;
                rec_intero[dst_off + 3u] = sp.last_poison;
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

        e_eff = 0.010f * ((m0 * m0 + m1 * m1) + (m2 * m2 + m3 * m3));

        float px = sp.x;
        float py = sp.y;
        float vx = sp.vx;
        float vy = sp.vy;
        float fw_x = -0.25f * (fmaxf(0.0f, px - 0.85f) - fmaxf(0.0f, -0.85f - px));
        float fw_y = -0.25f * (fmaxf(0.0f, py - 0.85f) - fmaxf(0.0f, -0.85f - py));

#if NO_ABL
        (void)t;
        us_cur = sp.us_cur;
  #if BODY_MODE == BODY_FISH
        float st = sp.sin_th_cur;
        float ct = sp.cos_th_cur;
  #endif
#else
        us_cur = ((flags & ABL_OMIT_SENS) == 0)
            ? sp.us_cur
            : v5_u_season_fast(t % 7200, sp.s2_bounds, sp.s2_cursor);
  #if BODY_MODE == BODY_FISH
        float st, ct;
        if ((flags & ABL_OMIT_SENS) == 0) {
            st = sp.sin_th_cur;
            ct = sp.cos_th_cur;
        } else {
            evo_sincos_pi(sp.th, st, ct);
        }
  #endif
#endif
        sp.us_stage1 = us_cur;
        s_val = sp.s0_val * us_cur;

#if BODY_MODE == BODY_JELLY
        float f_par = 0.0080f * (m0 - m1);
        float f_perp = 0.0080f * (m2 - m3);
        float fx = f_par * sp.cos_th_w - f_perp * sp.sin_th_w;
        float fy = f_par * sp.sin_th_w + f_perp * sp.cos_th_w;
        vx = (1.0f - 0.12f) * vx + fx + fw_x;
        vy = (1.0f - 0.12f) * vy + fy + fw_y;
        px = px + vx;
        py = py + vy;
#else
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
        while (th > V5_PI_F) th -= V5_TWO_PI_F;
        while (th <= -V5_PI_F) th += V5_TWO_PI_F;
        sp.th = th;
        sp.om = om;
#endif
        if (px > 1.0f) { px = 1.0f; vx = -0.5f * vx; }
        else if (px < -1.0f) { px = -1.0f; vx = -0.5f * vx; }
        if (py > 1.0f) { py = 1.0f; vy = -0.5f * vy; }
        else if (py < -1.0f) { py = -1.0f; vy = -0.5f * vy; }
        sp.x = px;
        sp.y = py;
        sp.vx = vx;
        sp.vy = vy;

#if BODY_MODE == BODY_JELLY
        ex_b = px;
        ey_b = py;
#else
        float st_new, ct_new;
        evo_sincos_pi(th, st_new, ct_new);
        ex_b = px + 0.14f * ct_new;
        ey_b = py + 0.14f * st_new;
#endif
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
        float pos_s = fmaxf(0.0f, s_val);
        float neg_s = fmaxf(0.0f, -s_val);
        float g_food = pos_s * r_a + neg_s * r_b;
        float g_poison = neg_s * r_a + pos_s * r_b;
        float r_true = (g_food - g_poison) - e_eff;
        sp.r_true_cur = r_true;
        sp.s_val_cur = s_val;
        sp.e_eff_cur = e_eff;
        sp.g_food_cur = g_food;
        sp.g_poison_cur = g_poison;
        sp.last_food = g_food;
        sp.last_poison = g_poison;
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
    int phi = (t + sp.phi_fog) % 120;
    if (lane == 0) {
        int ts = t % 7200;
        float r_true = sp.r_true_cur;

        sp.r_sum += r_true;
        if (ts < 2400) {
            sp.s0_sum += r_true;
            sp.s0_cnt += 1;
        } else if (ts < 4800) {
            sp.s1_sum += r_true;
            sp.s1_cnt += 1;
        } else {
            sp.s2_sum += r_true;
            sp.s2_cnt += 1;
            if (ts < 5040) {
                sp.rev_sum += r_true;
                sp.rev_cnt += 1;
            }
        }
        if (phi < 72) {
            sp.clr_sum += r_true;
            sp.clr_cnt += 1;
        } else if (phi >= 80 && phi < 112) {
            sp.fog_sum += r_true;
            sp.fog_cnt += 1;
        }

        sp.food_sum += sp.g_food_cur;
        sp.pois_sum += sp.g_poison_cur;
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
#if NO_ABL
            float vf_t = sp.vf_cur;
#else
            float vf_t = ((flags & ABL_OMIT_SENS) == 0)
                ? sp.vf_cur
                : v5_v_fog_at(phi, (flags & ABL_NO_FOG) != 0);
#endif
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
            dst[21] = vf_t;
            dst[22] = sp.us_stage1;
            dst[23] = s_h_nxt[P_DIM + N_MID + sp.inv_mot_perm[0]];
            dst[24] = s_h_nxt[P_DIM + N_MID + sp.inv_mot_perm[1]];
            dst[25] = s_h_nxt[P_DIM + N_MID + sp.inv_mot_perm[2]];
            dst[26] = s_h_nxt[P_DIM + N_MID + sp.inv_mot_perm[3]];
            dst[27] = sp.r_true_cur;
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
    float* bp = g_pond_pose + (size_t)b * 8u;
    bp[0] = sp.x;
    bp[1] = sp.y;
    bp[2] = sp.vx;
    bp[3] = sp.vy;
    bp[4] = sp.th;
    bp[5] = sp.om;
    bp[6] = sp.last_food;
    bp[7] = sp.last_poison;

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
    ba[4] = sp.rev_sum;
    ba[5] = sp.fog_sum;
    ba[6] = sp.clr_sum;
    ba[7] = sp.food_sum;
    ba[8] = sp.pois_sum;
    ba[9] = sp.eff_sum;
    ba[10] = (float)sp.wall_cnt;
    ba[11] = (float)sp.resp_cnt;
    ba[12] = sp.speed_sum;
    ba[13] = sp.max_abs_p;
    ba[14] = (float)sp.mot_sat_cnt;
    ba[15] = (float)sp.s0_cnt;
    ba[16] = (float)sp.s1_cnt;
    ba[17] = (float)sp.s2_cnt;
    ba[18] = (float)sp.rev_cnt;
    ba[19] = (float)sp.fog_cnt;
    ba[20] = (float)sp.clr_cnt;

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
    (void)g_cos_th_w;
    (void)g_sin_th_w;
    (void)g_cos_psi_w;
    (void)g_sin_psi_w;
    (void)g_s0_val;
    (void)g_phi_fog;
    (void)g_world_seed;
    (void)g_inv_mot_perm;
    (void)g_sens_perm;
    (void)g_s2_bounds;
    evo_world_flush_smem(b, sp, g_mot_max_abs, EVO_WORLD_OUT_ARGS_PASS);
}
"""

    return {
        "world_id": "pond_v5",
        "kernel_tag_suffix": "pond_v5",
        "pose_dim": 8,
        "traj_pack_dim": 28,
        "acc_keys": _ACCUM_KEYS,
        "acc_defaults": {},
        "ablate_flags": dict(V5_ABLATE_FLAGS),
        "const_tensor_names": V5_CONST_TENSOR_NAMES,
        "defines_cu": defines_cu,
        "helpers_cu": helpers_cu,
        "pack_cuda_args": pack_cuda_args,
    }


# ---------------------------------------------------------------------------
# WorldSpec & WorldEntry Registration
# ---------------------------------------------------------------------------

WORLD_SPEC = WorldSpec(
    world_id="pond_v5",
    display_name="PondWorld V5 (20P Autonomous Interoceptive)",
    world_kind="pond",
    n_sens_ports=20,
    n_out_ports=4,
    provides_external_r_env=False,
    supported_bodies=("fish", "jelly"),
    horizon_ticks=7200,
    has_cuda_snippet=True,
    description=(
        "2D continuous pond with 20 typed sensory ports (4 interoceptive Zone 4 "
        "ports carrying last_food/last_poison), 3 macro-seasons, periodic fog, "
        "and Warp-25 fused CUDA world snippet."
    ),
)

WORLD_ENTRY = WorldEntry(
    spec=WORLD_SPEC,
    world_cls=PondWorldV5,
    build_batch=build_v5_pond_batch,
    repeat_batch=repeat_pond_v5_batch,
    index_select_batch=index_select_pond_v5_batch,
    flip_polarity=flip_pond_v5_batch_polarity,
    permute_ports=permute_pond_v5_batch_ports,
    run_controller=run_pond_v5_controller,
    verify_baselines=verify_v5_pond_baselines,
    cuda_snippet_fn=get_cuda_world_snippet,
)


__all__ = [
    "WORLD_SPEC",
    "WORLD_ENTRY",
    "V5_BODY_JELLY",
    "V5_BODY_FISH",
    "V5_BODY_NAMES",
    "V5_BODY_MAP",
    "V5_P_SENS",
    "V5_A_PORTS",
    "V5_N_BLOBS",
    "V5_N_BLOBS_PER_CLASS",
    "V5_T_TOTAL",
    "V5_SEASON_LEN",
    "V5_FOG_PERIOD",
    "V5_R_MOUTH_FISH",
    "V5_R_EAT",
    "V5_KAPPA_EAT",
    "V5_E_MIN",
    "V5_GROW_STEP",
    "V5_F_MAX",
    "V5_TAU_MAX",
    "V5_C_EFFORT",
    "V5_GAMMA_PAR",
    "V5_GAMMA_PERP",
    "V5_GAMMA_OM",
    "V5_WALL_MARGIN",
    "V5_K_WALL",
    "V5_R_ANT",
    "V5_SIGMA_ODOR",
    "V5_KAPPA_ODOR",
    "V5_SIGMA_WALL",
    "V5_BLOB_BOUND",
    "V5_INIT_R_MIN",
    "V5_INIT_R_MAX",
    "V5_INIT_ALPHA_JITTER",
    "V5_RESPAWN_CANDS",
    "V5_RESPAWN_BODY_DIST",
    "V5_RESPAWN_BLOB_DIST",
    "V5_WALL_HARD_BOUNCE",
    "V5_RAY_EPS",
    "V5_RAY_INF",
    "V5_FOG_CLEAR_END",
    "V5_FOG_IN_END",
    "V5_FOG_DARK_END",
    "V5_FOG_PHI_MAX",
    "V5_SEASON_TRANS_HALF",
    "V5_S2_SEG_LENS",
    "V5_R_EAT_SQ_F32",
    "V5_TWO_SIGMA_ODOR_SQ_F32",
    "V5_TWO_SIGMA_WALL_SQ_F32",
    "V5_EVAL_WORLD_SEEDS",
    "V5_VAL_DEV_SEEDS",
    "V5_CONTROLLERS",
    "V5_ACTUATORS",
    "V5_ABL_OMIT_SENS",
    "V5_ABL_OMIT_CTX",
    "V5_ABL_NO_FOG",
    "V5_ABL_ZERO_H_FOG",
    "V5_ABL_FREEZE_MID_PLAST",
    "V5_ABL_INHIB",
    "V5_ABL_OMIT_INTERO",
    "V5_ABL_ZERO_GLOB",
    "V5_ABL_ZERO_SEMI",
    "V5_ABL_NO_PLAST",
    "V5_ABL_NO_REWIRE",
    "V5_ABLATE_FLAGS",
    "V5_CONST_TENSOR_NAMES",
    "PondV5Batch",
    "PondBatch",
    "PondWorldV5",
    "PondWorld",
    "normalize_body_mode",
    "balanced_polarities",
    "build_v5_pond_batch",
    "repeat_pond_v5_batch",
    "repeat_pond_batch",
    "index_select_pond_v5_batch",
    "index_select_pond_batch",
    "flip_pond_v5_batch_polarity",
    "flip_pond_batch_polarity",
    "permute_pond_v5_batch_ports",
    "splitmix32_hash_u32",
    "splitmix32_step_u32",
    "splitmix32_step_batch_u32",
    "u_season_at",
    "v_fog_at",
    "run_pond_v5_controller",
    "run_pond_controller",
    "verify_v5_pond_baselines",
    "pack_cuda_args",
    "get_cuda_world_snippet",
]
