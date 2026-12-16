"""Celltype Graph V5 PondWorld (`06-celltype-graph`): Pure-FP32 2D Continuous Physics Engine.

Strict reference implementation of `PondWorld-V5` with zero external dependencies
(PyTorch + Python standard library only), reusing shared pure geometry, SplitMix32,
3-Macro-Season, and periodic smooth fog helpers from `celltype_v3_pond.py` without
modifying any V0-V4 module:

  - Locked V3 mass, thrust, drag, soft cushion + hard bounce walls, 3-Macro-Season
    (`T = 7200`), and 120-tick periodic fog constants & FP32 parenthesization orders.
  - Fixed anatomical ports by default (`sens_perm = arange(20)`, `inv_mot_perm = arange(4)`),
    with `permute_pond_v5_batch_ports(batch, tau_s, tau_m)` reserved for Stage 0 `dual_perm == 0.0`.
  - Symmetric body initialization: `jelly` sets `cos_psi_w == cos_th_w`, `sin_psi_w == sin_th_w`
    from the same `theta_0 ~ U[-pi, pi)` used for `fish` `init_theta`.
  - Forward-shifted fish mouth eating point (`V5_R_MOUTH_FISH = 0.14`):
      * `jelly`: `p_eat = (x_new, y_new)`
      * `fish`:  `p_eat = (x_new + 0.14 * cos(th_new), y_new + 0.14 * sin(th_new))`
    Used identically for feeding kernel `R_m`, depletion, and SplitMix32 respawn (`||c_new - p_eat|| >= 0.75`).
  - Inversion-symmetric initial blob radii `r_m ~ U[0.64, 0.74]` guaranteeing
    `||p_eat(0) - c_m(0)|| >= 0.50 > 0.48 = V5_R_EAT` (zero initial eating, `omit_sens == 0.0`,
    and `omit_intero <= 0` twin theorem).
  - 20-port left-wall observation (`5 x 4` grid): Zones 0..3 (`0..15`) match V3; Zone 4 (`16..19`)
    delivers raw unscaled `[last_food, last_food, last_poison, last_poison]` (`0.0` at `t == 0`,
    zero `F_wall`, zero `E_eff`), with `omit_intero` / `shuf_intero_val` controls before `sens_perm`.
  - External net fitness `r_env = (g_food - g_poison) - e_eff` and full snapshot persistence
    (`last_food`, `last_poison`, `t_done`, and all 21 `accum` tensors) for exact `0.0` chunking.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Any, Callable, Sequence

import torch

from experiments.celltype_graph import celltype_v3_pond as v3_pond

# ---------------------------------------------------------------------------
# Reused Pure FP32 / Season / Fog / SplitMix32 Helpers from V3 (Read-Only)
# ---------------------------------------------------------------------------

_F32_STRUCT = v3_pond._F32_STRUCT
_PI_F32: float = v3_pond._PI_F32
_TWO_PI_F32: float = v3_pond._TWO_PI_F32
_SPLITMIX_INV_2P24: float = v3_pond._SPLITMIX_INV_2P24
_SEASON01_LUT_PY: list[float] = v3_pond._SEASON01_LUT_PY
_ACCUM_KEYS: tuple[str, ...] = v3_pond._ACCUM_KEYS

_f32 = v3_pond._f32
_u32_to_i32 = v3_pond._u32_to_i32
_get_fog_luts = v3_pond._get_fog_luts
_wrap_pi_tensor = v3_pond._wrap_pi_tensor
_validate_bijection = v3_pond._validate_bijection
balanced_polarities = v3_pond.balanced_polarities
splitmix32_hash_u32 = v3_pond.splitmix32_hash_u32
splitmix32_step_u32 = v3_pond.splitmix32_step_u32
splitmix32_step_batch_u32 = v3_pond.splitmix32_step_batch_u32
u_season_at = v3_pond.u_season_at
v_fog_at = v3_pond.v_fog_at

# ---------------------------------------------------------------------------
# Locked Shared Contract Constants (strictly aligned with V5 spec & CUDA)
# ---------------------------------------------------------------------------

V5_BODY_JELLY: int = v3_pond.V3_BODY_JELLY
V5_BODY_FISH: int = v3_pond.V3_BODY_FISH
V5_BODY_NAMES: tuple[str, ...] = v3_pond.V3_BODY_NAMES
V5_BODY_MAP: dict[str, int] = dict(v3_pond.V3_BODY_MAP)

V5_P_SENS: int = 20
V5_A_PORTS: int = v3_pond.V3_A_PORTS
V5_N_BLOBS: int = v3_pond.V3_N_BLOBS
V5_N_BLOBS_PER_CLASS: int = v3_pond.V3_N_BLOBS_PER_CLASS
V5_T_TOTAL: int = v3_pond.V3_T_TOTAL
V5_SEASON_LEN: int = v3_pond.V3_SEASON_LEN
V5_FOG_PERIOD: int = v3_pond.V3_FOG_PERIOD

V5_R_MOUTH_FISH: float = 0.14
V5_R_EAT: float = v3_pond.V3_R_EAT
V5_KAPPA_EAT: float = v3_pond.V3_KAPPA_EAT
V5_E_MIN: float = v3_pond.V3_E_MIN
V5_GROW_STEP: float = v3_pond.V3_GROW_STEP
V5_F_MAX: float = v3_pond.V3_F_MAX
V5_TAU_MAX: float = v3_pond.V3_TAU_MAX
V5_C_EFFORT: float = v3_pond.V3_C_EFFORT
V5_GAMMA_PAR: float = v3_pond.V3_GAMMA_PAR
V5_GAMMA_PERP: float = v3_pond.V3_GAMMA_PERP
V5_GAMMA_OM: float = v3_pond.V3_GAMMA_OM
V5_WALL_MARGIN: float = v3_pond.V3_WALL_MARGIN
V5_K_WALL: float = v3_pond.V3_K_WALL
V5_R_ANT: float = v3_pond.V3_R_ANT
V5_SIGMA_ODOR: float = v3_pond.V3_SIGMA_ODOR
V5_KAPPA_ODOR: float = v3_pond.V3_KAPPA_ODOR
V5_SIGMA_WALL: float = v3_pond.V3_SIGMA_WALL

V5_BLOB_BOUND: float = v3_pond.V3_BLOB_BOUND
V5_INIT_R_MIN: float = 0.64
V5_INIT_R_MAX: float = 0.74
V5_INIT_ALPHA_JITTER: float = v3_pond.V3_INIT_ALPHA_JITTER
V5_RESPAWN_CANDS: int = v3_pond.V3_RESPAWN_CANDS
V5_RESPAWN_BODY_DIST: float = v3_pond.V3_RESPAWN_BODY_DIST
V5_RESPAWN_BLOB_DIST: float = v3_pond.V3_RESPAWN_BLOB_DIST
V5_WALL_HARD_BOUNCE: float = v3_pond.V3_WALL_HARD_BOUNCE
V5_RAY_EPS: float = v3_pond.V3_RAY_EPS
V5_RAY_INF: float = v3_pond.V3_RAY_INF

V5_FOG_CLEAR_END: int = v3_pond.V3_FOG_CLEAR_END
V5_FOG_IN_END: int = v3_pond.V3_FOG_IN_END
V5_FOG_DARK_END: int = v3_pond.V3_FOG_DARK_END
V5_FOG_PHI_MAX: int = v3_pond.V3_FOG_PHI_MAX
V5_SEASON_TRANS_HALF: int = v3_pond.V3_SEASON_TRANS_HALF
V5_S2_SEG_LENS: tuple[int, ...] = v3_pond.V3_S2_SEG_LENS

V5_R_EAT_SQ_F32: float = v3_pond.V3_R_EAT_SQ_F32
V5_TWO_SIGMA_ODOR_SQ_F32: float = v3_pond.V3_TWO_SIGMA_ODOR_SQ_F32
V5_TWO_SIGMA_WALL_SQ_F32: float = v3_pond.V3_TWO_SIGMA_WALL_SQ_F32

V5_EVAL_WORLD_SEEDS: tuple[int, ...] = v3_pond.V3_EVAL_WORLD_SEEDS
V5_VAL_DEV_SEEDS: tuple[int, ...] = v3_pond.V3_VAL_DEV_SEEDS

V5_CONTROLLERS: tuple[str, ...] = v3_pond.V3_CONTROLLERS
V5_ACTUATORS: tuple[str, ...] = v3_pond.V3_ACTUATORS

normalize_body_mode = v3_pond.normalize_body_mode


def _build_s2_bounds(rng: random.Random) -> list[int]:
    """Build deterministic 11-entry Season-2 schedule `[0, 2400, 4800, b3..b9, 7200]`."""
    alpha_lens = list(V5_S2_SEG_LENS)
    beta_lens = list(V5_S2_SEG_LENS)
    rng.shuffle(alpha_lens)
    rng.shuffle(beta_lens)
    bounds = [0, V5_SEASON_LEN, 2 * V5_SEASON_LEN]
    cur = 2 * V5_SEASON_LEN
    for seg_i in range(4):
        cur += alpha_lens[seg_i]
        bounds.append(cur)
        cur += beta_lens[seg_i]
        bounds.append(cur)
    return bounds


# ---------------------------------------------------------------------------
# PondV5Batch Dataclass & Deterministic Batch Builders / Transforms
# ---------------------------------------------------------------------------

@dataclass
class PondV5Batch:
    """Contiguous GPU/CPU batch descriptor for `B` independent `PondWorldV5` instances.

    All tensor fields live on the same `device` and are `.contiguous()`:
      - `body_mode`: `0` (`jelly`) or `1` (`fish`).
      - `total_ticks`: default `7200`; season cycles via `t % 7200` and fog via `(t + phi_fog) % 120`.
      - `init_cx, init_cy, init_E`: `float32[B, 6]` initial 6-blob coordinates & energies (`r in [0.64, 0.74]`).
      - `cos_th_w, sin_th_w`: `float32[B]` world thrust basis for `jelly` (shared `theta_0`).
      - `cos_psi_w, sin_psi_w`: `float32[B]` world sensory basis for `jelly` (`== cos_th_w, sin_th_w`).
      - `init_theta`: `float32[B]` initial heading for `fish` (`theta_0 in [-pi, pi)`).
      - `s0_val`: `float32[B]` initial ecological polarity in `{+1.0, -1.0}`.
      - `phi_fog`: `int32[B]` initial fog phase in `0..39`.
      - `world_seed`: `int32[B]` deterministic per-world SplitMix32 seed (bit-cast to `uint32_t`).
      - `inv_mot_perm`: `int32[B, 4]` inverse motor permutation (identity `arange(4)` by default).
      - `sens_perm`: `int32[B, 20]` sensory permutation (identity `arange(20)` by default).
      - `s2_bounds`: `int32[B, 11]` season boundaries `[0, 2400, 4800, b3..b9, 7200]`.
    """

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
    body_mode: int | str,
    total_ticks: int = V5_T_TOTAL,
    polarities: Sequence[float] | torch.Tensor | None = None,
    device: torch.device | str = "cpu",
) -> PondV5Batch:
    """Deterministically build a `PondV5Batch` for the given world `seeds`.

    Anatomy ports are fixed to identity (`sens_perm = arange(20)`, `inv_mot_perm = arange(4)`),
    `jelly` aligns `cos_psi_w == cos_th_w, sin_psi_w == sin_th_w` to the same `theta_0 ~ U[-pi, pi)`
    as `fish` `init_theta`, and initial 6-blob radii lie in `[0.64, 0.74]` so
    `||p_eat(0) - c_m(0)|| >= 0.50 > 0.48 = V5_R_EAT` holds for both bodies.
    """
    seed_list = [int(seeds)] if isinstance(seeds, int) else [int(s) for s in seeds]
    b_size = len(seed_list)
    if b_size == 0:
        raise ValueError("seeds must be non-empty")
    _, bm_id = normalize_body_mode(body_mode)
    tot = int(total_ticks)
    if tot <= 0:
        raise ValueError(f"total_ticks must be > 0, got {total_ticks}")

    if polarities is None:
        pol_list = balanced_polarities(b_size)
    else:
        if isinstance(polarities, torch.Tensor):
            pol_raw = [float(v) for v in polarities.detach().cpu().reshape(-1).tolist()]
        else:
            pol_raw = [float(v) for v in polarities]
        if len(pol_raw) != b_size:
            raise ValueError(f"polarities length {len(pol_raw)} != len(seeds) {b_size}")
        pol_list = []
        for p in pol_raw:
            if abs(abs(p) - 1.0) > 1e-6:
                raise ValueError(f"Each polarity must be +1.0 or -1.0, got {p}")
            pol_list.append(1.0 if p > 0.0 else -1.0)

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

        # 1) Inversion-symmetric 6-blob initialization (r_m in [0.64, 0.74])
        for m in range(V5_N_BLOBS_PER_CLASS):
            r_m = rng.uniform(V5_INIT_R_MIN, V5_INIT_R_MAX)
            alpha_m = m * (math.pi / 3.0) + rng.uniform(-V5_INIT_ALPHA_JITTER, V5_INIT_ALPHA_JITTER)
            px = _f32(r_m * math.cos(alpha_m))
            py = _f32(r_m * math.sin(alpha_m))
            if rng.randrange(2) == 0:
                init_cx[b, m] = px
                init_cy[b, m] = py
                init_cx[b, m + 3] = -px
                init_cy[b, m + 3] = -py
            else:
                init_cx[b, m] = -px
                init_cy[b, m] = -py
                init_cx[b, m + 3] = px
                init_cy[b, m + 3] = py

        # 2) Shared body orientation theta_0 ~ U[-pi, pi) for jelly (psi == th) and fish
        theta_0 = rng.uniform(-math.pi, math.pi)
        c0 = _f32(math.cos(theta_0))
        s0 = _f32(math.sin(theta_0))
        cos_th_w[b] = c0
        sin_th_w[b] = s0
        cos_psi_w[b] = c0
        sin_psi_w[b] = s0
        init_theta[b] = _f32(theta_0)

        # 3) Fog initial phase in 0..39
        phi_fog[b] = rng.randrange(0, V5_FOG_PHI_MAX)

        # 4) SplitMix32 32-bit world seed (non-zero uint32 bit-cast to int32)
        ws_u32 = ((sd * 0x9E3779B1 + 0x6D2B79F5) & 0xFFFFFFFF)
        if ws_u32 == 0:
            ws_u32 = 0x6D2B79F5
        world_seed[b] = _u32_to_i32(ws_u32)

        # 5) Season-2 8-segment shuffled alternating revisit boundaries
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
    nc = int(n_copies)
    if nc <= 0:
        raise ValueError(f"n_copies must be >= 1, got {n_copies}")

    def _tile(t: torch.Tensor) -> torch.Tensor:
        reps = (nc,) + (1,) * (t.ndim - 1)
        return t.repeat(*reps).contiguous()

    return PondV5Batch(
        body_mode=int(batch.body_mode),
        total_ticks=int(batch.total_ticks),
        init_cx=_tile(batch.init_cx),
        init_cy=_tile(batch.init_cy),
        init_E=_tile(batch.init_E),
        cos_th_w=_tile(batch.cos_th_w),
        sin_th_w=_tile(batch.sin_th_w),
        cos_psi_w=_tile(batch.cos_psi_w),
        sin_psi_w=_tile(batch.sin_psi_w),
        init_theta=_tile(batch.init_theta),
        s0_val=_tile(batch.s0_val),
        phi_fog=_tile(batch.phi_fog),
        world_seed=_tile(batch.world_seed),
        inv_mot_perm=_tile(batch.inv_mot_perm),
        sens_perm=_tile(batch.sens_perm),
        s2_bounds=_tile(batch.s2_bounds),
    )


def index_select_pond_v5_batch(batch: PondV5Batch, idx: torch.Tensor | Sequence[int]) -> PondV5Batch:
    """Select a subset/reordering of worlds along batch dim 0 from `batch`."""
    idx_t = (
        idx.to(device=batch.device, dtype=torch.long)
        if isinstance(idx, torch.Tensor)
        else torch.tensor([int(i) for i in idx], dtype=torch.long, device=batch.device)
    )
    if idx_t.ndim != 1:
        raise ValueError(f"idx must be 1D, got shape {tuple(idx_t.shape)}")

    def _sel(t: torch.Tensor) -> torch.Tensor:
        return t.index_select(0, idx_t).contiguous()

    return PondV5Batch(
        body_mode=int(batch.body_mode),
        total_ticks=int(batch.total_ticks),
        init_cx=_sel(batch.init_cx),
        init_cy=_sel(batch.init_cy),
        init_E=_sel(batch.init_E),
        cos_th_w=_sel(batch.cos_th_w),
        sin_th_w=_sel(batch.sin_th_w),
        cos_psi_w=_sel(batch.cos_psi_w),
        sin_psi_w=_sel(batch.sin_psi_w),
        init_theta=_sel(batch.init_theta),
        s0_val=_sel(batch.s0_val),
        phi_fog=_sel(batch.phi_fog),
        world_seed=_sel(batch.world_seed),
        inv_mot_perm=_sel(batch.inv_mot_perm),
        sens_perm=_sel(batch.sens_perm),
        s2_bounds=_sel(batch.s2_bounds),
    )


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
    """Update world-side port maps for Stage 0 exact `dual_perm == 0.0` verification.

    When the brain relabels physical sensory sources `i -> tau_s[i]` (`[20]` or `[B, 20]`)
    and permutes motor neurons `k -> tau_m[k]` (`[4]` or `[B, 4]`), updating the world maps to:
      - `sens_perm'[b, s] = sens_perm[b, inv_tau_s[s]]`
      - `inv_mot_perm'[b, a] = tau_m[inv_mot_perm[b, a]]`
    preserves `x'[tau_s[i]] == x[i]` and `m_log'[a] == m_log[a]` bit-for-bit in pure FP32.
    """
    if tau_s is not None and sens_perm is not None:
        raise ValueError("Specify only one of tau_s or sens_perm")
    if tau_m is not None and inv_mot_perm is not None:
        raise ValueError("Specify only one of tau_m or inv_mot_perm")
    raw_s = sens_perm if tau_s is None else tau_s
    raw_m = inv_mot_perm if tau_m is None else tau_m
    if raw_s is None or raw_m is None:
        raise ValueError("Both sensory permutation (tau_s) and motor permutation (tau_m) are required")

    dev = batch.device
    b_size = batch.batch_size
    ts = torch.as_tensor(raw_s, dtype=torch.long, device=dev)
    tm = torch.as_tensor(raw_m, dtype=torch.long, device=dev)

    if ts.ndim not in (1, 2) or (ts.ndim == 2 and ts.shape[0] != b_size):
        raise ValueError(f"tau_s must have shape [20] or [{b_size}, 20], got {tuple(ts.shape)}")
    if tm.ndim not in (1, 2) or (tm.ndim == 2 and tm.shape[0] != b_size):
        raise ValueError(f"tau_m must have shape [4] or [{b_size}, 4], got {tuple(tm.shape)}")
    _validate_bijection(ts, V5_P_SENS, "tau_s")
    _validate_bijection(tm, V5_A_PORTS, "tau_m")

    out = batch.clone()
    if ts.ndim == 1:
        inv_ts = torch.empty((V5_P_SENS,), dtype=torch.long, device=dev)
        inv_ts[ts] = torch.arange(V5_P_SENS, dtype=torch.long, device=dev)
        out.sens_perm = batch.sens_perm.index_select(1, inv_ts).contiguous()
    else:
        inv_ts = torch.empty_like(ts)
        ar = torch.arange(V5_P_SENS, dtype=torch.long, device=dev).unsqueeze(0).expand(b_size, V5_P_SENS)
        inv_ts.scatter_(1, ts, ar)
        out.sens_perm = torch.gather(batch.sens_perm, 1, inv_ts).contiguous()

    tm_i32 = tm.to(dtype=torch.int32)
    imp_l = batch.inv_mot_perm.to(dtype=torch.long)
    if tm.ndim == 1:
        out.inv_mot_perm = tm_i32[imp_l].contiguous()
    else:
        out.inv_mot_perm = torch.gather(tm_i32, 1, imp_l).contiguous()

    return out


repeat_pond_batch = repeat_pond_v5_batch
index_select_pond_batch = index_select_pond_v5_batch
flip_pond_batch_polarity = flip_pond_v5_batch_polarity


# ---------------------------------------------------------------------------
# Pure-FP32 Reference PondWorldV5 Simulator
# ---------------------------------------------------------------------------

class PondWorldV5:
    """Batched pure-FP32 PyTorch reference engine for `PondWorld-V5` (1:1 parity with CUDA).

    Causal tick sequence:
      1. `x_t = world.obs(omit_sens=..., omit_ctx=..., omit_intero=..., shuf_intero_val=..., no_fog=...)`
      2. Agent / controller computes physical motor output `m_phys` (`float32[B, 4]`).
      3. `r_env, info = world.step(m_phys, no_fog=...)`
      4. After `T` ticks, `world.summary()` returns all 15 locked scalar metrics (`float32[B]`),
         and `world.get_state()` / `world.load_state(...)` allow exact zero-diff chunked resume.
    """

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
            "cx": self.cx.clone(),
            "cy": self.cy.clone(),
            "E": self.E.clone(),
            "last_food": self.last_food.clone(),
            "last_poison": self.last_poison.clone(),
            "grow_mask": self.grow_mask.clone(),
            "rng_cnt": self.rng_cnt.clone(),
            "t_done": int(self.t),
            "accum": {k: v.clone() for k, v in self.accum.items()},
        }

    def load_state(self, state: dict[str, Any]) -> None:
        """Restore full physics, Zone 4 interoception, and accumulator state from `get_state()`."""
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

        if self.body_mode == V5_BODY_JELLY:
            cos_a = self.batch.cos_psi_w
            sin_a = self.batch.sin_psi_w
        else:
            cos_a = torch.cos(self.th)
            sin_a = torch.sin(self.th)

        sx = torch.stack([cos_a, -cos_a, -sin_a, sin_a], dim=1)  # [B, 4]
        sy = torch.stack([sin_a, -sin_a, cos_a, -cos_a], dim=1)  # [B, 4]

        # Zones 0 & 1: wide odor plumes at probe points q_q = p + r_ant * s_q (fog-gated)
        qx = self.x[:, None] + V5_R_ANT * sx
        qy = self.y[:, None] + V5_R_ANT * sy
        dx = qx[:, :, None] - self.cx[:, None, :]
        dy = qy[:, :, None] - self.cy[:, None, :]
        d2 = dx * dx + dy * dy
        kern = self.E[:, None, :] * torch.exp(-d2 / V5_TWO_SIGMA_ODOR_SQ_F32)
        o_a = (kern[:, :, 0] + kern[:, :, 1]) + kern[:, :, 2]
        o_b = (kern[:, :, 3] + kern[:, :, 4]) + kern[:, :, 5]
        vf_col = v_f[:, None]
        z0 = vf_col * torch.tanh(V5_KAPPA_ODOR * o_a)
        z1 = vf_col * torch.tanh(V5_KAPPA_ODOR * o_b)

        # Zone 2: positive-ray wall whiskers (unaffected by fog)
        sx_safe = torch.where(sx.abs() > V5_RAY_EPS, sx, torch.ones_like(sx))
        sy_safe = torch.where(sy.abs() > V5_RAY_EPS, sy, torch.ones_like(sy))
        dx_ray = torch.where(
            sx > V5_RAY_EPS,
            (1.0 - self.x[:, None]) / sx_safe,
            torch.where(sx < -V5_RAY_EPS, (1.0 + self.x[:, None]) / (-sx_safe), V5_RAY_INF),
        )
        dy_ray = torch.where(
            sy > V5_RAY_EPS,
            (1.0 - self.y[:, None]) / sy_safe,
            torch.where(sy < -V5_RAY_EPS, (1.0 + self.y[:, None]) / (-sy_safe), V5_RAY_INF),
        )
        d_wall = torch.minimum(dx_ray, dy_ray).clamp_min(0.0)
        z2 = torch.exp(-(d_wall * d_wall) / V5_TWO_SIGMA_WALL_SQ_F32)

        # Zone 3: smooth season context [p_alpha, p_alpha, p_beta, p_beta]
        if omit_ctx:
            z3 = torch.zeros((self.B, 4), dtype=torch.float32, device=self.device)
        else:
            p_a = 0.5 * (1.0 + u_s)
            p_b = 1.0 - p_a
            z3 = torch.stack([p_a, p_a, p_b, p_b], dim=1)

        # Zone 4 (16..19): raw unscaled [last_food, last_food, last_poison, last_poison]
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
        """Exact sequential SplitMix32 16-candidate respawn for depleted `(b, m)` blobs using `p_eat`."""
        b_indices = torch.nonzero(depleted_mask.any(dim=1), as_tuple=False).reshape(-1).tolist()
        if not b_indices:
            return

        dev = self.device
        dep_cpu = depleted_mask[b_indices].detach().cpu().tolist()
        px_cpu = eat_x[b_indices].detach().cpu().tolist()
        py_cpu = eat_y[b_indices].detach().cpu().tolist()
        cx_cpu = self.cx[b_indices].detach().cpu().tolist()
        cy_cpu = self.cy[b_indices].detach().cpu().tolist()
        e_cpu = self.E[b_indices].detach().cpu().tolist()
        gm_cpu = self.grow_mask[b_indices].detach().cpu().tolist()
        rc_cpu = self.rng_cnt[b_indices].detach().cpu().tolist()
        ws_cpu = self.batch.world_seed[b_indices].detach().cpu().tolist()
        resp_add = [0.0] * len(b_indices)

        f_m074 = _f32(-0.74)
        f_148 = _f32(1.48)
        f_075 = _f32(V5_RESPAWN_BODY_DIST)
        f_036 = _f32(V5_RESPAWN_BLOB_DIST)
        f_emin = _f32(V5_E_MIN)
        f_inf = _f32(1e9)
        f_ninf = _f32(-1e9)
        pack_f = _F32_STRUCT.pack
        unpack_f = _F32_STRUCT.unpack
        sqrt_m = math.sqrt

        for loc_i in range(len(b_indices)):
            px = unpack_f(pack_f(px_cpu[loc_i]))[0]
            py = unpack_f(pack_f(py_cpu[loc_i]))[0]
            cxs = [unpack_f(pack_f(v))[0] for v in cx_cpu[loc_i]]
            cys = [unpack_f(pack_f(v))[0] for v in cy_cpu[loc_i]]
            es = [unpack_f(pack_f(v))[0] for v in e_cpu[loc_i]]
            gm = int(gm_cpu[loc_i])
            rc = int(rc_cpu[loc_i]) & 0xFFFFFFFF
            ws = int(ws_cpu[loc_i]) & 0xFFFFFFFF

            for m in range(V5_N_BLOBS):
                if not dep_cpu[loc_i][m]:
                    continue
                resp_add[loc_i] += 1.0
                best_x = f_m074
                best_y = f_m074
                best_margin = f_ninf
                chosen_x = f_m074
                chosen_y = f_m074
                found = False

                for cand in range(V5_RESPAWN_CANDS):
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
                    for j in range(V5_N_BLOBS):
                        if j == m:
                            continue
                        dx_j = unpack_f(pack_f(cand_x - cxs[j]))[0]
                        dy_j = unpack_f(pack_f(cand_y - cys[j]))[0]
                        d_j = unpack_f(
                            pack_f(sqrt_m(unpack_f(pack_f(unpack_f(pack_f(dx_j * dx_j))[0] + unpack_f(pack_f(dy_j * dy_j))[0]))[0]))
                        )[0]
                        if d_j < min_other:
                            min_other = d_j

                    if d_self >= f_075 and min_other >= f_036:
                        chosen_x = cand_x
                        chosen_y = cand_y
                        found = True
                        break

                    m_self = unpack_f(pack_f(d_self - f_075))[0]
                    m_other = unpack_f(pack_f(min_other - f_036))[0]
                    margin = m_self if m_self < m_other else m_other
                    if cand == 0 or margin > best_margin:
                        best_margin = margin
                        best_x = cand_x
                        best_y = cand_y

                if not found:
                    chosen_x = best_x
                    chosen_y = best_y

                cxs[m] = chosen_x
                cys[m] = chosen_y
                es[m] = f_emin
                gm |= 1 << m

            cx_cpu[loc_i] = cxs
            cy_cpu[loc_i] = cys
            e_cpu[loc_i] = es
            gm_cpu[loc_i] = gm
            rc_cpu[loc_i] = _u32_to_i32(rc)

        idx_t = torch.tensor(b_indices, dtype=torch.long, device=dev)
        self.cx[idx_t] = torch.tensor(cx_cpu, dtype=torch.float32, device=dev)
        self.cy[idx_t] = torch.tensor(cy_cpu, dtype=torch.float32, device=dev)
        self.E[idx_t] = torch.tensor(e_cpu, dtype=torch.float32, device=dev)
        self.grow_mask[idx_t] = torch.tensor(gm_cpu, dtype=torch.int32, device=dev)
        self.rng_cnt[idx_t] = torch.tensor(rc_cpu, dtype=torch.int32, device=dev)
        self.accum["resp_cnt"][idx_t] = self.accum["resp_cnt"][idx_t] + torch.tensor(
            resp_add, dtype=torch.float32, device=dev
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

        # Fixed parenthesized effort sum for exact dual_perm == 0.0
        e_eff = V5_C_EFFORT * ((m0 * m0 + m1 * m1) + (m2 * m2 + m3 * m3))

        # Soft elastic cushion wall force at current pose (x_t, y_t)
        fw_x = -V5_K_WALL * (
            (self.x - V5_WALL_MARGIN).clamp_min(0.0) - (-V5_WALL_MARGIN - self.x).clamp_min(0.0)
        )
        fw_y = -V5_K_WALL * (
            (self.y - V5_WALL_MARGIN).clamp_min(0.0) - (-V5_WALL_MARGIN - self.y).clamp_min(0.0)
        )

        # Symplectic Euler body dynamics
        if self.body_mode == V5_BODY_JELLY:
            f_par = V5_F_MAX * (m0 - m1)
            f_perp = V5_F_MAX * (m2 - m3)
            fx = f_par * self.batch.cos_th_w - f_perp * self.batch.sin_th_w
            fy = f_par * self.batch.sin_th_w + f_perp * self.batch.cos_th_w
            vx_new = (1.0 - V5_GAMMA_PAR) * self.vx + fx + fw_x
            vy_new = (1.0 - V5_GAMMA_PAR) * self.vy + fy + fw_y
            x_new = self.x + vx_new
            y_new = self.y + vy_new
            om_new = self.om
            th_new = self.th
        else:
            c_th = torch.cos(self.th)
            s_th = torch.sin(self.th)
            v_par = self.vx * c_th + self.vy * s_th
            v_perp = -self.vx * s_th + self.vy * c_th
            f_fwd = V5_F_MAX * (m0 - m1)
            tau_yaw = V5_TAU_MAX * (m2 - m3)
            v_par_p = (1.0 - V5_GAMMA_PAR) * v_par + f_fwd
            v_perp_p = (1.0 - V5_GAMMA_PERP) * v_perp
            vx_new = (v_par_p * c_th - v_perp_p * s_th) + fw_x
            vy_new = (v_par_p * s_th + v_perp_p * c_th) + fw_y
            x_new = self.x + vx_new
            y_new = self.y + vy_new
            om_new = (1.0 - V5_GAMMA_OM) * self.om + tau_yaw
            th_new = _wrap_pi_tensor(self.th + om_new)

        # Hard boundary bounce fallback on body center (|p| > 1.0 -> sign(p), v *= -0.5)
        oob_x = x_new.abs() > 1.0
        x_new = torch.where(oob_x, x_new.sign(), x_new)
        vx_new = torch.where(oob_x, V5_WALL_HARD_BOUNCE * vx_new, vx_new)
        oob_y = y_new.abs() > 1.0
        y_new = torch.where(oob_y, y_new.sign(), y_new)
        vy_new = torch.where(oob_y, V5_WALL_HARD_BOUNCE * vy_new, vy_new)
        max_xy = torch.maximum(x_new.abs(), y_new.abs())

        self.x = x_new
        self.y = y_new
        self.vx = vx_new
        self.vy = vy_new
        self.th = th_new
        self.om = om_new

        # Eating point p_eat(t+1): body center for jelly, mouth +0.14 along heading for fish
        if self.body_mode == V5_BODY_JELLY:
            eat_x = x_new
            eat_y = y_new
        else:
            eat_x = x_new + V5_R_MOUTH_FISH * torch.cos(th_new)
            eat_y = y_new + V5_R_MOUTH_FISH * torch.sin(th_new)

        # C^1 compactly supported quartic feeding kernel at p_eat(t+1)
        dx_b = eat_x[:, None] - self.cx
        dy_b = eat_y[:, None] - self.cy
        d2_b = dx_b * dx_b + dy_b * dy_b
        q_b = (1.0 - d2_b / V5_R_EAT_SQ_F32).clamp_min(0.0)
        R_m = self.E * (q_b * q_b)

        t_cur = self.t
        t_season = t_cur % V5_T_TOTAL
        u_s, v_f = self._season_and_fog(t_cur, no_fog=no_fog)
        s_val = self.batch.s0_val * u_s

        # Canonical Zone 4 interoception & parenthesized external fitness r_env = (g_food - g_poison) - e_eff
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

        # Metric accumulators (strictly aligned with CUDA kernel; in-place updates)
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

        # Blob growth, conserved depletion, and SplitMix32 remote respawn (using p_eat)
        e_mature = self.E - V5_KAPPA_EAT * R_m
        is_growing = (self.grow_mask[:, None] & self._blob_bit_masks) != 0
        e_grow = (self.E + V5_GROW_STEP).clamp_max(1.0)
        done_grow = is_growing & (e_grow >= 1.0)
        clear_bits = (done_grow.to(dtype=torch.int32) * self._blob_bit_masks).sum(dim=1, dtype=torch.int32)
        self.grow_mask = self.grow_mask & (~clear_bits)
        depleted = (~is_growing) & (e_mature < V5_E_MIN)
        self.E = torch.where(is_growing, e_grow, e_mature)

        if bool(depleted.any().item()):
            self._respawn_depleted_blobs(depleted, eat_x, eat_y)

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


def _commands_to_mlog(
    u_01: torch.Tensor,
    u_23: torch.Tensor,
    actuator: str,
    rng: torch.Generator,
) -> torch.Tensor:
    """Map signed desired channel commands `(u_01, u_23)` to canonical `m_log [B, 4]`."""
    if actuator == "bitanh":
        c01 = torch.tanh(0.5 * u_01)
        c23 = torch.tanh(0.5 * u_23)
        return torch.stack([c01, -c01, c23, -c23], dim=1)

    p0 = torch.tanh(u_01.clamp_min(0.0))
    p1 = torch.tanh((-u_01).clamp_min(0.0))
    p2 = torch.tanh(u_23.clamp_min(0.0))
    p3 = torch.tanh((-u_23).clamp_min(0.0))
    probs = torch.stack([p0, p1, p2, p3], dim=1)
    if actuator == "postanh":
        return probs

    probs = torch.where(probs > 0.06, probs, torch.zeros_like(probs))
    u_rand = torch.rand(probs.shape, generator=rng, device=probs.device, dtype=torch.float32)
    return (u_rand < probs).to(dtype=torch.float32)


def _mlog_to_mphys(m_log: torch.Tensor, inv_mot_perm_l: torch.Tensor) -> torch.Tensor:
    """Invert canonical logical motor permutation so `gather(m_phys, inv_mot_perm) == m_log`."""
    m_phys = torch.empty_like(m_log)
    m_phys.scatter_(1, inv_mot_perm_l, m_log)
    return m_phys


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

    # Fish differential drive + yaw PD control with mouth offset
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


run_pond_controller = run_pond_v5_controller


# ---------------------------------------------------------------------------
# Held-Out 20-World 3-Actuator Baseline Verification Gate
# ---------------------------------------------------------------------------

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


__all__ = [
    # Locked constants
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
    # Core classes & helpers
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
]


if __name__ == "__main__":
    import json
    import time

    t0 = time.perf_counter()
    res = verify_v5_pond_baselines(device="cpu")
    dt = time.perf_counter() - t0
    print(json.dumps({"elapsed_s": round(dt, 2), **res}, indent=2))
