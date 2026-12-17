"""PondWorld-V3/V4 (`pond_v3`): Pure-FP32 2D Continuous Physics Engine.

Migrated from `experiments/celltype_graph/celltype_v3_pond.py` and deduplicated onto
`experiments.evo.worlds.pond_base`, preserving bit-exact FP32 arithmetic, SplitMix32
respawn ordering, and all original symbols/constants.
"""

from __future__ import annotations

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
# Locked Shared Contract Constants (strictly aligned with V3/V4 spec)
# ---------------------------------------------------------------------------

V3_BODY_JELLY: int = pb.POND_BODY_JELLY
V3_BODY_FISH: int = pb.POND_BODY_FISH
V3_BODY_NAMES: tuple[str, ...] = pb.POND_BODY_NAMES
V3_BODY_MAP: dict[str, int] = dict(pb.POND_BODY_MAP)

V3_P_SENS: int = 16
V3_A_PORTS: int = pb.POND_A_PORTS
V3_N_BLOBS: int = pb.POND_N_BLOBS
V3_N_BLOBS_PER_CLASS: int = pb.POND_N_BLOBS_PER_CLASS
V3_T_TOTAL: int = pb.POND_T_TOTAL
V3_SEASON_LEN: int = pb.POND_SEASON_LEN
V3_FOG_PERIOD: int = pb.POND_FOG_PERIOD

V3_R_EAT: float = pb.POND_R_EAT
V3_KAPPA_EAT: float = pb.POND_KAPPA_EAT
V3_E_MIN: float = pb.POND_E_MIN
V3_GROW_STEP: float = pb.POND_GROW_STEP
V3_F_MAX: float = pb.POND_F_MAX
V3_TAU_MAX: float = pb.POND_TAU_MAX
V3_C_EFFORT: float = 0.010
V3_GAMMA_PAR: float = pb.POND_GAMMA_PAR
V3_GAMMA_PERP: float = pb.POND_GAMMA_PERP
V3_GAMMA_OM: float = pb.POND_GAMMA_OM
V3_WALL_MARGIN: float = pb.POND_WALL_MARGIN
V3_K_WALL: float = pb.POND_K_WALL
V3_R_ANT: float = pb.POND_R_ANT
V3_SIGMA_ODOR: float = pb.POND_SIGMA_ODOR
V3_KAPPA_ODOR: float = pb.POND_KAPPA_ODOR
V3_SIGMA_WALL: float = pb.POND_SIGMA_WALL

V3_BLOB_BOUND: float = pb.POND_BLOB_BOUND
V3_INIT_R_MIN: float = 0.50
V3_INIT_R_MAX: float = 0.74
V3_INIT_ALPHA_JITTER: float = pb.POND_INIT_ALPHA_JITTER
V3_RESPAWN_CANDS: int = pb.POND_RESPAWN_CANDS
V3_RESPAWN_BODY_DIST: float = pb.POND_RESPAWN_BODY_DIST
V3_RESPAWN_BLOB_DIST: float = pb.POND_RESPAWN_BLOB_DIST
V3_WALL_HARD_BOUNCE: float = pb.POND_WALL_HARD_BOUNCE
V3_RAY_EPS: float = pb.POND_RAY_EPS
V3_RAY_INF: float = pb.POND_RAY_INF

V3_FOG_CLEAR_END: int = pb.POND_FOG_CLEAR_END
V3_FOG_IN_END: int = pb.POND_FOG_IN_END
V3_FOG_DARK_END: int = pb.POND_FOG_DARK_END
V3_FOG_PHI_MAX: int = pb.POND_FOG_PHI_MAX
V3_SEASON_TRANS_HALF: int = pb.POND_SEASON_TRANS_HALF
V3_S2_SEG_LENS: tuple[int, ...] = pb.POND_S2_SEG_LENS

V3_R_EAT_SQ_F32: float = pb.POND_R_EAT_SQ_F32
V3_TWO_SIGMA_ODOR_SQ_F32: float = pb.POND_TWO_SIGMA_ODOR_SQ_F32
V3_TWO_SIGMA_WALL_SQ_F32: float = pb.POND_TWO_SIGMA_WALL_SQ_F32

V3_EVAL_WORLD_SEEDS: tuple[int, ...] = pb.POND_EVAL_WORLD_SEEDS
V3_VAL_DEV_SEEDS: tuple[int, ...] = pb.POND_VAL_DEV_SEEDS

V3_CONTROLLERS: tuple[str, ...] = (
    "still",
    "blind_rand",
    "blind_sat",
    "edge_camper",
    "oracle_react",
    "oracle_mem",
)
V3_ACTUATORS: tuple[str, ...] = ("bitanh", "postanh", "lif")


# ---------------------------------------------------------------------------
# PondBatch Dataclass & Deterministic Batch Builders / Transforms
# ---------------------------------------------------------------------------

@dataclass
class PondBatch:
    """Contiguous GPU/CPU batch descriptor for `B` independent `PondWorld` instances."""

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

    def to(self, device: torch.device | str) -> "PondBatch":
        dev = torch.device(device)
        return PondBatch(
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

    def clone(self) -> "PondBatch":
        return PondBatch(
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


def build_v3_pond_batch(
    seeds: Sequence[int] | int,
    *,
    body_mode: int | str = V3_BODY_FISH,
    total_ticks: int = V3_T_TOTAL,
    polarities: Sequence[float] | torch.Tensor | None = None,
    device: torch.device | str = "cpu",
    permute_typed_only: bool = True,
) -> PondBatch:
    """Deterministically build a `PondBatch` for the given world `seeds`."""
    seed_list = [int(seeds)] if isinstance(seeds, int) else [int(s) for s in seeds]
    b_size = len(seed_list)
    if b_size == 0:
        raise ValueError("seeds must be non-empty")
    _, bm_id = normalize_body_mode(body_mode)
    tot = int(total_ticks)
    if tot <= 0:
        raise ValueError(f"total_ticks must be > 0, got {total_ticks}")

    pol_list = pb.normalize_polarities(polarities, b_size)

    init_cx = torch.zeros((b_size, V3_N_BLOBS), dtype=torch.float32)
    init_cy = torch.zeros((b_size, V3_N_BLOBS), dtype=torch.float32)
    init_E = torch.ones((b_size, V3_N_BLOBS), dtype=torch.float32)
    cos_th_w = torch.zeros((b_size,), dtype=torch.float32)
    sin_th_w = torch.zeros((b_size,), dtype=torch.float32)
    cos_psi_w = torch.zeros((b_size,), dtype=torch.float32)
    sin_psi_w = torch.zeros((b_size,), dtype=torch.float32)
    init_theta = torch.zeros((b_size,), dtype=torch.float32)
    s0_val = torch.tensor(pol_list, dtype=torch.float32)
    phi_fog = torch.zeros((b_size,), dtype=torch.int32)
    world_seed = torch.zeros((b_size,), dtype=torch.int32)
    inv_mot_perm = torch.zeros((b_size, V3_A_PORTS), dtype=torch.int32)
    sens_perm = torch.zeros((b_size, V3_P_SENS), dtype=torch.int32)
    s2_bounds = torch.zeros((b_size, 11), dtype=torch.int32)

    for b, sd in enumerate(seed_list):
        rng = random.Random(((sd * 0x9E3779B1 + 0x517CC1B7) & 0xFFFFFFFFFFFFFFFF))

        cxs, cys = pb.sample_inversion_symmetric_blobs(rng, V3_INIT_R_MIN, V3_INIT_R_MAX)
        for m in range(V3_N_BLOBS):
            init_cx[b, m] = cxs[m]
            init_cy[b, m] = cys[m]

        th_w = rng.uniform(-math.pi, math.pi)
        psi_w = rng.uniform(-math.pi, math.pi)
        th0 = rng.uniform(-math.pi, math.pi)
        cos_th_w[b] = _f32(math.cos(th_w))
        sin_th_w[b] = _f32(math.sin(th_w))
        cos_psi_w[b] = _f32(math.cos(psi_w))
        sin_psi_w[b] = _f32(math.sin(psi_w))
        init_theta[b] = _f32(th0)

        phi_fog[b] = rng.randrange(0, V3_FOG_PHI_MAX)

        ws_u32 = ((sd * 0x9E3779B1 + 0x6D2B79F5) & 0xFFFFFFFF)
        if ws_u32 == 0:
            ws_u32 = 0x6D2B79F5
        world_seed[b] = _u32_to_i32(ws_u32)

        imp = [0, 1, 2, 3]
        rng.shuffle(imp)
        for a in range(V3_A_PORTS):
            inv_mot_perm[b, a] = imp[a]

        if permute_typed_only:
            sp: list[int] = []
            for z in range(4):
                zone = [4 * z + q for q in range(4)]
                rng.shuffle(zone)
                sp.extend(zone)
        else:
            sp = list(range(V3_P_SENS))
            rng.shuffle(sp)
        for s_i in range(V3_P_SENS):
            sens_perm[b, s_i] = sp[s_i]

        bounds = pb._build_s2_bounds(rng)
        for bi, bv in enumerate(bounds):
            s2_bounds[b, bi] = bv

    batch = PondBatch(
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


sample_pond_batch = build_v3_pond_batch


def repeat_pond_batch(batch: PondBatch, n_copies: int) -> PondBatch:
    """Tile a `W`-world `PondBatch` `n_copies` times in `(n_cand, W)` row-major order."""
    return pb.repeat_batch_tensors(batch, n_copies)


def index_select_pond_batch(batch: PondBatch, idx: torch.Tensor | Sequence[int]) -> PondBatch:
    """Select a subset/reordering of worlds along batch dim 0 from `batch`."""
    return pb.index_select_batch_tensors(batch, idx)


def flip_pond_batch_polarity(batch: PondBatch) -> PondBatch:
    """Return an exact inversion-twin `PondBatch` with only `s0_val` negated (`-s0_val`)."""
    out = batch.clone()
    out.s0_val = (-out.s0_val).contiguous()
    return out


def permute_pond_batch_ports(
    batch: PondBatch,
    tau_s: torch.Tensor,
    tau_m: torch.Tensor,
) -> PondBatch:
    """Update world-side port maps for exact `dual_perm == 0.0` verification."""
    out = batch.clone()
    out.sens_perm, out.inv_mot_perm = pb.permute_port_tensors(
        batch.sens_perm,
        batch.inv_mot_perm,
        tau_s,
        tau_m,
        p_sens=V3_P_SENS,
        a_ports=V3_A_PORTS,
    )
    return out


# ---------------------------------------------------------------------------
# Pure-FP32 Reference PondWorld Simulator
# ---------------------------------------------------------------------------

class PondWorld:
    """Batched pure-FP32 PyTorch reference engine for `PondWorld-V3/V4`."""

    def __init__(
        self,
        batch: PondBatch,
        *,
        init_state: dict[str, Any] | None = None,
    ) -> None:
        self.batch: PondBatch = batch
        self.B: int = batch.batch_size
        self.device: torch.device = batch.device
        self.body_mode: int = int(batch.body_mode)
        self.total_ticks: int = int(batch.total_ticks)

        self._inv_mot_perm_l: torch.Tensor = batch.inv_mot_perm.to(dtype=torch.long)
        self._sens_perm_l: torch.Tensor = batch.sens_perm.to(dtype=torch.long)
        self._phi_fog_i64: torch.Tensor = batch.phi_fog.to(dtype=torch.int64)
        self._v_fog_lut, self._clr_mask_lut, self._fog_mask_lut = _get_fog_luts(self.device)
        self._ones_b: torch.Tensor = torch.ones((self.B,), dtype=torch.float32, device=self.device)
        self._blob_bit_shifts: torch.Tensor = torch.arange(V3_N_BLOBS, dtype=torch.int32, device=self.device)[None, :]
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
            t_s2 = torch.arange(2 * V3_SEASON_LEN, V3_T_TOTAL, dtype=torch.int64, device=self.device)[:, None]
            self._s2_u_lut = u_season_at(t_s2, self.batch.s2_bounds[None, :, :]).contiguous()
        return self._s2_u_lut

    def _season_and_fog(self, t_cur: int, *, no_fog: bool) -> tuple[torch.Tensor, torch.Tensor]:
        if self._cache_t == t_cur and self._cache_no_fog == no_fog and self._cache_u_s is not None and self._cache_v_f is not None:
            return self._cache_u_s, self._cache_v_f
        t_season = t_cur % V3_T_TOTAL
        if t_season < 2 * V3_SEASON_LEN:
            u_val = _SEASON01_LUT_PY[t_season]
            u_s = self._ones_b if u_val == 1.0 else (self._ones_b * u_val)
        else:
            u_s = self._ensure_s2_u_lut()[t_season - 2 * V3_SEASON_LEN]
        if no_fog:
            v_f = self._ones_b
        else:
            v_f = self._v_fog_lut[(self._phi_fog_i64 + t_cur) % V3_FOG_PERIOD]
        self._cache_t = t_cur
        self._cache_no_fog = no_fog
        self._cache_u_s = u_s
        self._cache_v_f = v_f
        return u_s, v_f

    def reset(self) -> None:
        """Reset pose, blobs, SplitMix32 counter, tick clock, and all metric accumulators."""
        dev = self.device
        b = self.B
        self.x = torch.zeros((b,), dtype=torch.float32, device=dev)
        self.y = torch.zeros((b,), dtype=torch.float32, device=dev)
        self.vx = torch.zeros((b,), dtype=torch.float32, device=dev)
        self.vy = torch.zeros((b,), dtype=torch.float32, device=dev)
        self.th = (
            self.batch.init_theta.clone()
            if self.body_mode == V3_BODY_FISH
            else torch.zeros((b,), dtype=torch.float32, device=dev)
        )
        self.om = torch.zeros((b,), dtype=torch.float32, device=dev)
        self.cx = self.batch.init_cx.clone()
        self.cy = self.batch.init_cy.clone()
        self.E = self.batch.init_E.clone()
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
        """Return a deep snapshot (`pond_state` contract) for exact chunked resumption."""
        return {
            "x": self.x.clone(),
            "y": self.y.clone(),
            "vx": self.vx.clone(),
            "vy": self.vy.clone(),
            "th": self.th.clone(),
            "om": self.om.clone(),
            "cx": self.cx.clone(),
            "cy": self.cy.clone(),
            "E": self.E.clone(),
            "grow_mask": self.grow_mask.clone(),
            "rng_cnt": self.rng_cnt.clone(),
            "t_done": int(self.t),
            "accum": {k: v.clone() for k, v in self.accum.items()},
        }

    def load_state(self, state: dict[str, Any]) -> None:
        """Restore full physics & accumulator state from a `get_state()` snapshot."""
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
        self.grow_mask = state["grow_mask"].to(device=dev, dtype=torch.int32).clone()
        self.rng_cnt = state["rng_cnt"].to(device=dev, dtype=torch.int32).clone()
        self.t = int(state["t_done"])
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
        no_fog: bool = False,
    ) -> torch.Tensor:
        """Render 16-port sensory observation `x_t` (`float32[B, 16]`) for current tick `self.t`."""
        if omit_sens:
            return torch.zeros((self.B, V3_P_SENS), dtype=torch.float32, device=self.device)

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

        x_raw = torch.cat([z0, z1, z2, z3], dim=1)
        return torch.gather(x_raw, 1, self._sens_perm_l)

    def _respawn_depleted_blobs(self, depleted_mask: torch.Tensor) -> None:
        pb.respawn_depleted_blobs_fp32(
            depleted_mask,
            self.x,
            self.y,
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
        """Advance PondWorld by one physical tick using physical motor activations `m_phys [B, 4]`."""
        m_p = m_phys if (m_phys.dtype == torch.float32 and m_phys.device == self.device) else m_phys.to(device=self.device, dtype=torch.float32)
        m_log = torch.gather(m_p, 1, self._inv_mot_perm_l)
        m0 = m_log[:, 0]
        m1 = m_log[:, 1]
        m2 = m_log[:, 2]
        m3 = m_log[:, 3]

        e_eff = V3_C_EFFORT * ((m0 * m0 + m1 * m1) + (m2 * m2 + m3 * m3))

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
            check_oob_any=True,
        )

        self.x = x_new
        self.y = y_new
        self.vx = vx_new
        self.vy = vy_new
        self.th = th_new
        self.om = om_new

        R_m = pb.compute_feeding_kernel(x_new, y_new, self.cx, self.cy, self.E)

        t_cur = self.t
        t_season = t_cur % V3_T_TOTAL
        u_s, v_f = self._season_and_fog(t_cur, no_fog=no_fog)
        s_val = self.batch.s0_val * u_s

        diff_ab = ((R_m[:, 0] - R_m[:, 3]) + (R_m[:, 1] - R_m[:, 4])) + (R_m[:, 2] - R_m[:, 5])
        r_field = s_val * diff_ab
        r = r_field - e_eff

        self._r_sum.add_(r)
        if t_season < V3_SEASON_LEN:
            self._s0_sum.add_(r)
            self._s0_cnt.add_(1.0)
        elif t_season < 2 * V3_SEASON_LEN:
            self._s1_sum.add_(r)
            self._s1_cnt.add_(1.0)
        else:
            self._s2_sum.add_(r)
            self._s2_cnt.add_(1.0)
            if t_season < 2 * V3_SEASON_LEN + 240:
                self._rev_sum.add_(r)
                self._rev_cnt.add_(1.0)

        phi = (self._phi_fog_i64 + t_cur) % V3_FOG_PERIOD
        clr_m = self._clr_mask_lut[phi]
        fog_m = self._fog_mask_lut[phi]
        self._clr_sum.add_(r * clr_m)
        self._clr_cnt.add_(clr_m)
        self._fog_sum.add_(r * fog_m)
        self._fog_cnt.add_(fog_m)

        r_a = (R_m[:, 0] + R_m[:, 1]) + R_m[:, 2]
        r_b = (R_m[:, 3] + R_m[:, 4]) + R_m[:, 5]
        pos_s = s_val.clamp_min(0.0)
        neg_s = (-s_val).clamp_min(0.0)
        self._food_sum.add_(pos_s * r_a + neg_s * r_b)
        self._pois_sum.add_(neg_s * r_a + pos_s * r_b)
        self._eff_sum.add_(e_eff)

        self._wall_cnt.add_((max_xy > V3_WALL_MARGIN).to(dtype=torch.float32))
        self._speed_sum.add_(torch.sqrt(vx_new * vx_new + vy_new * vy_new))
        torch.maximum(self._max_abs_p, max_xy, out=self._max_abs_p)
        self._mot_sat_cnt.add_((m_log.abs() > 0.95).to(dtype=torch.float32).sum(dim=1))

        self.E, self.grow_mask = pb.update_blobs_and_respawn(
            R_m,
            x_new,
            y_new,
            cx=self.cx,
            cy=self.cy,
            E=self.E,
            grow_mask=self.grow_mask,
            rng_cnt=self.rng_cnt,
            world_seed=self.batch.world_seed,
            resp_cnt=self._resp_cnt,
            blob_bit_masks=self._blob_bit_masks,
            fast_grow_check=True,
        )

        self.t = t_cur + 1
        info = {
            "m_log": m_log,
            "r_field": r_field,
            "e_eff": e_eff,
            "u_season": u_s,
            "v_fog": v_f,
            "s_val": s_val,
        }
        return r, info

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
        controller_fn: Callable[["PondWorld", torch.Tensor, int], torch.Tensor],
        *,
        total_ticks: int | None = None,
        omit_sens: bool = False,
        omit_ctx: bool = False,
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
            obs_t = self.obs(omit_sens=omit_sens, omit_ctx=omit_ctx, no_fog=no_fog)
            m_phys = controller_fn(self, obs_t, t)
            r_t, _ = self.step(m_phys, no_fog=no_fog)
            if rew_trace is not None:
                rew_trace[:, t] = r_t
        out: dict[str, Any] = self.summary()
        if rew_trace is not None:
            out["rew_trace"] = rew_trace
        return out


def pond_step(world: PondWorld, m_phys: torch.Tensor, *, no_fog: bool = False) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Advance a `PondWorld` instance by one tick."""
    return world.step(m_phys, no_fog=no_fog)


# ---------------------------------------------------------------------------
# Reference Baselines & 3-Actuator Quantization (BiTanh / PosTanh / LIF)
# ---------------------------------------------------------------------------

def _normalize_actuator(actuator: str) -> str:
    key = str(actuator).strip().lower()
    if key not in V3_ACTUATORS:
        raise ValueError(f"Unknown actuator={actuator!r}; expected one of {V3_ACTUATORS}")
    return key


_commands_to_mlog = pb.commands_to_mlog_common
_mlog_to_mphys = pb.mlog_to_mphys


def _select_oracle_target(
    world: PondWorld,
    s_val: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select best currently-sweet blob `(tx, ty)` and poison repulsion `(rep_x, rep_y)`."""
    dx = world.cx - world.x[:, None]
    dy = world.cy - world.y[:, None]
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
    world: PondWorld,
    tx_c: torch.Tensor,
    ty_c: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Target the origin-facing rim point at `R_eat + 0.02` outside `(tx_c, ty_c)` and all 6 blobs."""
    rim_d = V3_R_EAT + 0.02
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
    world: PondWorld,
    tx: torch.Tensor,
    ty: torch.Tensor,
    rep_x: torch.Tensor,
    rep_y: torch.Tensor,
    *,
    actuator: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Body-aware PD steering commands `(u_01, u_23)` toward `(tx, ty)` with braking."""
    gain = 1.0 if actuator == "bitanh" else 1.35
    dx = tx - world.x
    dy = ty - world.y

    if world.body_mode == V3_BODY_JELLY:
        ax = gain * (11.0 * dx - 42.0 * world.vx + rep_x)
        ay = gain * (11.0 * dy - 42.0 * world.vy + rep_y)
        u_01 = ax * world.batch.cos_th_w + ay * world.batch.sin_th_w
        u_23 = -ax * world.batch.sin_th_w + ay * world.batch.cos_th_w
        return u_01, u_23

    c_th = torch.cos(world.th)
    s_th = torch.sin(world.th)
    gx = dx + 0.25 * rep_x
    gy = dy + 0.25 * rep_y
    err_fwd = gx * c_th + gy * s_th
    err_lat = -gx * s_th + gy * c_th
    v_par = world.vx * c_th + world.vy * s_th
    dist = torch.sqrt(dx * dx + dy * dy + 1e-12)

    ang_err = torch.atan2(err_lat, err_fwd)
    close = dist < 0.18
    u_yaw = torch.where(
        close,
        -gain * 10.0 * world.om,
        gain * (4.2 * ang_err - 12.5 * world.om),
    )
    align = torch.cos(ang_err).clamp_min(0.0)
    u_fwd_far = gain * (11.5 * align * dist - 42.0 * v_par)
    u_fwd_close = gain * (11.5 * err_fwd - 42.0 * v_par)
    u_fwd = torch.where(close, u_fwd_close, u_fwd_far)
    return u_fwd, u_yaw


@torch.no_grad()
def run_pond_controller(
    batch: PondBatch,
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
    """Run a built-in reference controller on `batch` under the specified `actuator`."""
    ctrl = str(controller).strip().lower()
    if ctrl not in V3_CONTROLLERS:
        raise ValueError(f"Unknown controller={controller!r}; expected one of {V3_CONTROLLERS}")
    act = _normalize_actuator(actuator)

    world = PondWorld(batch)
    dev = world.device
    b_size = world.B
    tot = world.total_ticks if total_ticks is None else int(total_ticks)

    rng = torch.Generator(device=dev)
    rng.manual_seed(int(seed) * 1000003 + 17 + 97 * V3_ACTUATORS.index(act) + 7 * world.body_mode)

    rew_trace = (
        torch.empty((b_size, tot), dtype=torch.float32, device=dev)
        if return_rew_trace
        else None
    )

    zeros_b = torch.zeros((b_size,), dtype=torch.float32, device=dev)
    zeros_4 = torch.zeros((b_size, V3_A_PORTS), dtype=torch.float32, device=dev)
    ones_4 = torch.ones((b_size, V3_A_PORTS), dtype=torch.float32, device=dev)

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
                m_log = torch.tanh(torch.randn((b_size, V3_A_PORTS), generator=rng, device=dev) * 0.25)
            elif act == "postanh":
                m_log = torch.tanh(torch.randn((b_size, V3_A_PORTS), generator=rng, device=dev).clamp_min(0.0) * 0.36)
            else:
                u_r = torch.rand((b_size, V3_A_PORTS), generator=rng, device=dev)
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
        else:  # oracle_mem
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


@torch.no_grad()
def _run_batched_baseline_suite(
    base_batch: PondBatch,
    *,
    seed: int = 0,
) -> dict[str, dict[str, torch.Tensor]]:
    """Run all 18 `(actuator in {bitanh, postanh, lif}) x 6 baselines` in one batched `PondWorld`."""
    w_cnt = base_batch.batch_size
    specs: list[tuple[str, str, bool]] = []
    for act in V3_ACTUATORS:
        specs.extend([
            (act, "still", False),
            (act, "blind_sat", False),
            (act, "edge_camper", False),
            (act, "oracle_react", False),
            (act, "oracle_mem", False),
            (act, "oracle_no_fog", True),
        ])
    n_spec = len(specs)
    big_batch = repeat_pond_batch(base_batch, n_spec)
    world = PondWorld(big_batch)
    dev = world.device
    tot = world.total_ticks
    b_all = world.B

    rngs = {
        act: torch.Generator(device=dev).manual_seed(
            int(seed) * 1000003 + 17 + 97 * V3_ACTUATORS.index(act) + 7 * world.body_mode
        )
        for act in V3_ACTUATORS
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
        for ai, act in enumerate(V3_ACTUATORS)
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

        dx = tx - world.x
        dy = ty - world.y
        if world.body_mode == V3_BODY_JELLY:
            ax = gain_vec * (11.0 * dx - 42.0 * world.vx + rep_x)
            ay = gain_vec * (11.0 * dy - 42.0 * world.vy + rep_y)
            u_01 = ax * big_batch.cos_th_w + ay * big_batch.sin_th_w
            u_23 = -ax * big_batch.sin_th_w + ay * big_batch.cos_th_w
        else:
            c_th = torch.cos(world.th)
            s_th = torch.sin(world.th)
            gx = dx + 0.25 * rep_x
            gy = dy + 0.25 * rep_y
            err_fwd = gx * c_th + gy * s_th
            err_lat = -gx * s_th + gy * c_th
            v_par = world.vx * c_th + world.vy * s_th
            dist = torch.sqrt(dx * dx + dy * dy + 1e-12)
            ang_err = torch.atan2(err_lat, err_fwd)
            close = dist < 0.18
            u_23 = torch.where(
                close,
                -gain_vec * 10.0 * world.om,
                gain_vec * (4.2 * ang_err - 12.5 * world.om),
            )
            align = torch.cos(ang_err).clamp_min(0.0)
            u_01 = torch.where(
                close,
                gain_vec * (11.5 * err_fwd - 42.0 * v_par),
                gain_vec * (11.5 * align * dist - 42.0 * v_par),
            )

        u_01 = torch.where(camp_mask, u_01.clamp(-0.5, 0.5), u_01)
        u_23 = torch.where(camp_mask, u_23.clamp(-0.5, 0.5), u_23)
        u_01 = torch.where(react_mask & (~can_see), zeros_b, u_01)
        u_23 = torch.where(react_mask & (~can_see), zeros_b, u_23)
        u_01 = torch.where(mem_mask & (~(can_see | mem_valid)), zeros_b, u_01)
        u_23 = torch.where(mem_mask & (~(can_see | mem_valid)), zeros_b, u_23)

        m_log = torch.empty((b_all, V3_A_PORTS), dtype=torch.float32, device=dev)
        for act in V3_ACTUATORS:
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


def verify_v3_pond_baselines(device: torch.device | str = "cpu") -> dict[str, Any]:
    """Verify PondWorld physics, anti-cheat bounds, and 3-actuator skylines on `5201..5220`."""
    dev = torch.device(device)
    seeds = list(V3_EVAL_WORLD_SEEDS)
    pols = balanced_polarities(len(seeds))
    results: dict[str, Any] = {
        "seeds": seeds,
        "polarities_pos": sum(1 for p in pols if p > 0.0),
        "polarities_neg": sum(1 for p in pols if p < 0.0),
        "cases": {},
    }

    for body_id, body_name in enumerate(V3_BODY_NAMES):
        batch = build_v3_pond_batch(seeds, body_mode=body_id, polarities=pols, device=dev)
        suite = _run_batched_baseline_suite(batch, seed=0)
        for act in V3_ACTUATORS:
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


evaluate_pond_controllers = verify_v3_pond_baselines

# ---------------------------------------------------------------------------
# WorldSpec & WorldEntry Registration
# ---------------------------------------------------------------------------

WORLD_SPEC = WorldSpec(
    world_id="pond_v3",
    display_name="PondWorld V3/V4 (16P External r_env)",
    world_kind="pond",
    n_sens_ports=16,
    n_out_ports=4,
    provides_external_r_env=True,
    supported_bodies=("fish", "jelly"),
    horizon_ticks=7200,
    has_cuda_snippet=False,
    description=(
        "2D continuous pond with 16 typed sensory ports, 3 macro-seasons, "
        "periodic smooth fog, and external reward feedback (V0-V4)."
    ),
)

WORLD_ENTRY = WorldEntry(
    spec=WORLD_SPEC,
    world_cls=PondWorld,
    build_batch=build_v3_pond_batch,
    repeat_batch=repeat_pond_batch,
    index_select_batch=index_select_pond_batch,
    flip_polarity=flip_pond_batch_polarity,
    permute_ports=permute_pond_batch_ports,
    run_controller=run_pond_controller,
    verify_baselines=verify_v3_pond_baselines,
)


__all__ = [
    "WORLD_SPEC",
    "WORLD_ENTRY",
    "V3_BODY_JELLY",
    "V3_BODY_FISH",
    "V3_BODY_NAMES",
    "V3_BODY_MAP",
    "V3_P_SENS",
    "V3_A_PORTS",
    "V3_N_BLOBS",
    "V3_N_BLOBS_PER_CLASS",
    "V3_T_TOTAL",
    "V3_SEASON_LEN",
    "V3_FOG_PERIOD",
    "V3_R_EAT",
    "V3_KAPPA_EAT",
    "V3_E_MIN",
    "V3_GROW_STEP",
    "V3_F_MAX",
    "V3_TAU_MAX",
    "V3_C_EFFORT",
    "V3_GAMMA_PAR",
    "V3_GAMMA_PERP",
    "V3_GAMMA_OM",
    "V3_WALL_MARGIN",
    "V3_K_WALL",
    "V3_R_ANT",
    "V3_SIGMA_ODOR",
    "V3_KAPPA_ODOR",
    "V3_SIGMA_WALL",
    "V3_BLOB_BOUND",
    "V3_INIT_R_MIN",
    "V3_INIT_R_MAX",
    "V3_INIT_ALPHA_JITTER",
    "V3_RESPAWN_CANDS",
    "V3_RESPAWN_BODY_DIST",
    "V3_RESPAWN_BLOB_DIST",
    "V3_WALL_HARD_BOUNCE",
    "V3_RAY_EPS",
    "V3_RAY_INF",
    "V3_FOG_CLEAR_END",
    "V3_FOG_IN_END",
    "V3_FOG_DARK_END",
    "V3_FOG_PHI_MAX",
    "V3_SEASON_TRANS_HALF",
    "V3_S2_SEG_LENS",
    "V3_R_EAT_SQ_F32",
    "V3_TWO_SIGMA_ODOR_SQ_F32",
    "V3_TWO_SIGMA_WALL_SQ_F32",
    "V3_EVAL_WORLD_SEEDS",
    "V3_VAL_DEV_SEEDS",
    "V3_CONTROLLERS",
    "V3_ACTUATORS",
    "PondBatch",
    "PondWorld",
    "pond_step",
    "normalize_body_mode",
    "balanced_polarities",
    "build_v3_pond_batch",
    "sample_pond_batch",
    "repeat_pond_batch",
    "index_select_pond_batch",
    "flip_pond_batch_polarity",
    "permute_pond_batch_ports",
    "splitmix32_hash_u32",
    "splitmix32_step_u32",
    "splitmix32_step_batch_u32",
    "u_season_at",
    "v_fog_at",
    "run_pond_controller",
    "verify_v3_pond_baselines",
    "evaluate_pond_controllers",
]
