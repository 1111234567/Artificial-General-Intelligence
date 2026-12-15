"""Celltype Graph V3 PondWorld (`06-celltype-graph`): Pure-FP32 2D Continuous Physics Engine.

Strict reference implementation of `PondWorld` (spec: `docs/experiments/06-celltype-graph/celltype-graph-v3.md`
§3.4-§3.6 & §5.1-§5.4) with zero external dependencies (PyTorch + Python standard library only):

  - Dual controlled bodies sharing identical mass (1.0), thrust limit (`F_max = 0.0080`),
    forward viscous damping (`gamma_par = 0.12`), and effort cost (`c_effort = 0.010`):
      * `V3_BODY_JELLY (0)`: omnidirectional world-rotated thruster basis `theta_w`,
        independent fixed sensory frame `psi_w`.
      * `V3_BODY_FISH (1)`: first-person differential drive with anisotropic keel drag
        (`gamma_perp = 0.48 = 4 * gamma_par`), yaw torque (`tau_max = 0.055`, `gamma_om = 0.25`),
        and body-rotated sensory frame `theta_t`.
  - Soft elastic cushion wall (`wall_margin = 0.85`, `k_wall = 0.25`) + hard boundary
    reflection fallback (`|p| > 1.0 -> sign(p), v *= -0.5`).
  - 6 blobs (3 A + 3 B) with inversion-symmetric origin-safe initialization (`r in [0.50, 0.74]`),
    C^1 compactly supported quartic eating/depletion conservation kernel (`R_eat = 0.48`,
    `kappa_eat = 0.030`, `E_min = 0.15`, `grow_step = 0.05`), and bit-exact cross-backend
    counter-based SplitMix32 16-candidate remote respawn.
  - Label-free 3-Macro-Season schedule (`T = 7200 = 3 x 2400`, shuffled Season-2 8-segment
    revisit `{240, 280, 320, 360}` with 30-tick half-cosine transitions, exact zero net bias,
    periodic `t % 7200` for extended `T > 7200`), periodic smooth fog (`P_fog = 120`:
    72 clear / 8 fade-in / 32 dark / 8 fade-out), and 16-port `typed` 4-organ-zone readout
    (zero velocity channels).
  - Canonical logical motor ordering (`m_log[a] = m[inv_mot_perm[b, a]]`) and fixed
    parenthesized FP32 summation orders guaranteeing bit-exact `dual_perm == 0.0` and
    inversion-twin `no_plast` exact zero-mean field reward.
  - Reference controllers (`still`, `blind_rand`, `blind_sat`, `edge_camper`, `oracle_react`,
    `oracle_mem`) across all 3 actuator quantizations (`bitanh`, `postanh`, `lif`) plus
    `verify_v3_pond_baselines()` self-check on the 20 held-out worlds (`5201..5220`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
import struct
from typing import Any, Callable, Sequence

import torch

# ---------------------------------------------------------------------------
# Locked Shared Contract Constants (strictly aligned with v3 spec & CUDA kernel)
# ---------------------------------------------------------------------------

V3_BODY_JELLY: int = 0
V3_BODY_FISH: int = 1
V3_BODY_NAMES: tuple[str, ...] = ("jelly", "fish")
V3_BODY_MAP: dict[str, int] = {
    "jelly": V3_BODY_JELLY,
    "fish": V3_BODY_FISH,
}

V3_P_SENS: int = 16
V3_A_PORTS: int = 4
V3_N_BLOBS: int = 6
V3_N_BLOBS_PER_CLASS: int = 3
V3_T_TOTAL: int = 7200
V3_SEASON_LEN: int = 2400
V3_FOG_PERIOD: int = 120

V3_R_EAT: float = 0.48
V3_KAPPA_EAT: float = 0.030
V3_E_MIN: float = 0.15
V3_GROW_STEP: float = 0.05
V3_F_MAX: float = 0.0080
V3_TAU_MAX: float = 0.055
V3_C_EFFORT: float = 0.010
V3_GAMMA_PAR: float = 0.12
V3_GAMMA_PERP: float = 0.48
V3_GAMMA_OM: float = 0.25
V3_WALL_MARGIN: float = 0.85
V3_K_WALL: float = 0.25
V3_R_ANT: float = 0.18
V3_SIGMA_ODOR: float = 0.55
V3_KAPPA_ODOR: float = 0.60
V3_SIGMA_WALL: float = 0.25

# Additional locked PondWorld geometry, timing & FP32 literal constants
V3_BLOB_BOUND: float = 0.74
V3_INIT_R_MIN: float = 0.50
V3_INIT_R_MAX: float = 0.74
V3_INIT_ALPHA_JITTER: float = 0.18
V3_RESPAWN_CANDS: int = 16
V3_RESPAWN_BODY_DIST: float = 0.75
V3_RESPAWN_BLOB_DIST: float = 0.36
V3_WALL_HARD_BOUNCE: float = -0.5
V3_RAY_EPS: float = 1e-6
V3_RAY_INF: float = 1e9

V3_FOG_CLEAR_END: int = 72
V3_FOG_IN_END: int = 80
V3_FOG_DARK_END: int = 112
V3_FOG_PHI_MAX: int = 40
V3_SEASON_TRANS_HALF: int = 15
V3_S2_SEG_LENS: tuple[int, ...] = (240, 280, 320, 360)

V3_R_EAT_SQ_F32: float = 0.2304      # 0.48^2 exact FP32 literal shared with CUDA
V3_TWO_SIGMA_ODOR_SQ_F32: float = 0.605  # 2 * 0.55^2 exact FP32 literal shared with CUDA
V3_TWO_SIGMA_WALL_SQ_F32: float = 0.125  # 2 * 0.25^2 exact power of 2 in FP32

V3_EVAL_WORLD_SEEDS: tuple[int, ...] = tuple(range(5201, 5221))
V3_VAL_DEV_SEEDS: tuple[int, ...] = tuple(range(10000, 10020))

V3_CONTROLLERS: tuple[str, ...] = (
    "still",
    "blind_rand",
    "blind_sat",
    "edge_camper",
    "oracle_react",
    "oracle_mem",
)
V3_ACTUATORS: tuple[str, ...] = ("bitanh", "postanh", "lif")

_F32_STRUCT = struct.Struct("<f")
_PI_F32: float = _F32_STRUCT.unpack(_F32_STRUCT.pack(math.pi))[0]
_TWO_PI_F32: float = _F32_STRUCT.unpack(_F32_STRUCT.pack(2.0 * math.pi))[0]
_SPLITMIX_INV_2P24: float = 1.0 / 16777216.0  # Exact 2^-24 in IEEE-754 FP32


def _f32(x: float) -> float:
    """Round Python scalar to exact IEEE-754 binary32 precision."""
    return _F32_STRUCT.unpack(_F32_STRUCT.pack(float(x)))[0]


def _build_fog_luts_cpu() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build exact 120-entry FP32 lookup tables `(v_fog, is_clear_mask, is_dark_mask)`."""
    phi = torch.arange(V3_FOG_PERIOD, dtype=torch.int64)
    v = torch.ones((V3_FOG_PERIOD,), dtype=torch.float32)
    m_in = (phi >= V3_FOG_CLEAR_END) & (phi < V3_FOG_IN_END)
    m_dk = (phi >= V3_FOG_IN_END) & (phi < V3_FOG_DARK_END)
    m_out = phi >= V3_FOG_DARK_END
    dt_in = (phi[m_in] - V3_FOG_CLEAR_END).to(dtype=torch.float32) + 0.5
    v[m_in] = 0.5 * (1.0 + torch.cos((_PI_F32 * dt_in) / 8.0))
    v[m_dk] = 0.0
    dt_out = (phi[m_out] - V3_FOG_DARK_END).to(dtype=torch.float32) + 0.5
    v[m_out] = 0.5 * (1.0 - torch.cos((_PI_F32 * dt_out) / 8.0))
    clr_m = (phi < V3_FOG_CLEAR_END).to(dtype=torch.float32)
    dk_m = m_dk.to(dtype=torch.float32)
    return v.contiguous(), clr_m.contiguous(), dk_m.contiguous()


_FOG_LUT_CPU: tuple[torch.Tensor, torch.Tensor, torch.Tensor] = _build_fog_luts_cpu()
_FOG_LUT_CACHE: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {"cpu": _FOG_LUT_CPU}


def _get_fog_luts(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = str(device)
    luts = _FOG_LUT_CACHE.get(key)
    if luts is None:
        luts = tuple(t.to(device=device).contiguous() for t in _FOG_LUT_CPU)  # type: ignore[assignment]
        _FOG_LUT_CACHE[key] = luts
    return luts


def _build_season01_lut_cpu() -> list[float]:
    """Exact FP32 values of `u_season(t)` for `t in 0..4799` using `torch.cos` (0-ULP parity)."""
    t = torch.arange(2 * V3_SEASON_LEN, dtype=torch.int64)
    vals = torch.ones((2 * V3_SEASON_LEN,), dtype=torch.float32)
    b1_lo = V3_SEASON_LEN - V3_SEASON_TRANS_HALF
    b1_hi = V3_SEASON_LEN + V3_SEASON_TRANS_HALF
    b2_lo = 2 * V3_SEASON_LEN - V3_SEASON_TRANS_HALF
    m1 = (t >= b1_lo) & (t < b1_hi)
    vals[m1] = torch.cos((_PI_F32 * ((t[m1] - b1_lo).to(dtype=torch.float32) + 0.5)) / 30.0)
    vals[t >= b1_hi] = -1.0
    m2 = t >= b2_lo
    vals[m2] = -torch.cos((_PI_F32 * ((t[m2] - b2_lo).to(dtype=torch.float32) + 0.5)) / 30.0)
    return vals.tolist()


_SEASON01_LUT_PY: list[float] = _build_season01_lut_cpu()

_ACCUM_KEYS: tuple[str, ...] = (
    "r_sum",
    "s0_sum",
    "s1_sum",
    "s2_sum",
    "rev_sum",
    "fog_sum",
    "clr_sum",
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
    "rev_cnt",
    "fog_cnt",
    "clr_cnt",
)


def normalize_body_mode(body_mode: int | str) -> tuple[str, int]:
    """Normalize body mode to `(name, id)` in `{0: 'jelly', 1: 'fish'}`."""
    if isinstance(body_mode, int) and not isinstance(body_mode, bool):
        if body_mode not in (V3_BODY_JELLY, V3_BODY_FISH):
            raise ValueError(f"Unknown body_mode={body_mode}; expected 0 (jelly) or 1 (fish)")
        return V3_BODY_NAMES[body_mode], int(body_mode)
    key = str(body_mode).strip().lower()
    if key not in V3_BODY_MAP:
        raise ValueError(f"Unknown body_mode={body_mode!r}; expected one of {V3_BODY_NAMES}")
    return key, V3_BODY_MAP[key]


def _wrap_pi_tensor(th: torch.Tensor) -> torch.Tensor:
    """Wrap angles in radians into `(-pi, pi]` matching CUDA `while` loop."""
    out = th
    while bool((out > _PI_F32).any().item()):
        out = torch.where(out > _PI_F32, out - _TWO_PI_F32, out)
    while bool((out <= -_PI_F32).any().item()):
        out = torch.where(out <= -_PI_F32, out + _TWO_PI_F32, out)
    return out


# ---------------------------------------------------------------------------
# Bit-Exact Counter-Based SplitMix32 PRNG (uint32_t mod 2^32)
# ---------------------------------------------------------------------------

def splitmix32_hash_u32(world_seed: int, rng_cnt: int) -> int:
    """Exact 32-bit unsigned SplitMix32 hash returning raw `z3` in `[0, 2^32 - 1]`."""
    ws = int(world_seed) & 0xFFFFFFFF
    rc = int(rng_cnt) & 0xFFFFFFFF
    z = (ws * 0x9E3779B9 + rc * 0x7F4A7C15) & 0xFFFFFFFF
    z = ((z ^ (z >> 16)) * 0x85EBCA6B) & 0xFFFFFFFF
    z = ((z ^ (z >> 13)) * 0xC2B2AE35) & 0xFFFFFFFF
    z = (z ^ (z >> 16)) & 0xFFFFFFFF
    return z


def splitmix32_step_u32(world_seed: int, rng_cnt: int) -> tuple[int, float]:
    """Advance counter-based SplitMix32 by one step (use-then-increment `rng_cnt`).

    Uses the current `rng_cnt` to compute `z3` in exact `uint32_t` arithmetic (mod 2^32),
    converts `(z3 >> 8) / 2^24` to an exact IEEE-754 FP32 uniform in `[0.0, 1.0)`, and
    returns `(next_rng_cnt, u)` where `next_rng_cnt = (rng_cnt + 1) & 0xFFFFFFFF`.
    """
    z3 = splitmix32_hash_u32(world_seed, rng_cnt)
    u = float(z3 >> 8) * _SPLITMIX_INV_2P24
    next_cnt = (int(rng_cnt) + 1) & 0xFFFFFFFF
    return next_cnt, u


def _mul_u32_i64(x: torch.Tensor, c: int) -> torch.Tensor:
    """Exact `(x * c) mod 2^32` on `int64` tensors in `[0, 2^32 - 1]` with zero signed overflow."""
    c_u32 = int(c) & 0xFFFFFFFF
    c_lo = c_u32 & 0xFFFF
    x_lo = x & 0xFFFF
    x_hi = (x >> 16) & 0xFFFF
    return ((((x_hi * c_lo) & 0xFFFF) << 16) + (x_lo * c_u32)) & 0xFFFFFFFF


def splitmix32_step_batch_u32(
    world_seed: torch.Tensor,
    rng_cnt: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized PyTorch exact `uint32_t` SplitMix32 step (use-then-increment).

    Args:
        world_seed: integer tensor (`int32` bit-cast as `uint32_t`, or `int64`).
        rng_cnt: integer tensor of same broadcast shape (`int32` or `int64`).

    Returns:
        `(next_rng_cnt, u)` where `next_rng_cnt` has dtype `int32` (wrapping mod 2^32)
        and `u` is `float32` in `[0.0, 1.0)` bit-identical to `splitmix32_step_u32` and CUDA.
    """
    ws = world_seed.to(dtype=torch.int64) & 0xFFFFFFFF
    rc = rng_cnt.to(dtype=torch.int64) & 0xFFFFFFFF
    z = (_mul_u32_i64(ws, 0x9E3779B9) + _mul_u32_i64(rc, 0x7F4A7C15)) & 0xFFFFFFFF
    z = _mul_u32_i64(z ^ (z >> 16), 0x85EBCA6B)
    z = _mul_u32_i64(z ^ (z >> 13), 0xC2B2AE35)
    z = (z ^ (z >> 16)) & 0xFFFFFFFF
    u = (z >> 8).to(dtype=torch.float32) * _SPLITMIX_INV_2P24
    next_rc_u32 = (rc + 1) & 0xFFFFFFFF
    next_rc_i32 = torch.where(next_rc_u32 >= 0x80000000, next_rc_u32 - 0x100000000, next_rc_u32).to(dtype=torch.int32)
    return next_rc_i32, u


# ---------------------------------------------------------------------------
# PondBatch Dataclass & Deterministic Batch Builders / Transforms
# ---------------------------------------------------------------------------

@dataclass
class PondBatch:
    """Contiguous GPU/CPU batch descriptor for `B` independent `PondWorld` instances.

    All tensor fields live on the same `device` and are `.contiguous()`:
      - `body_mode`: `0` (`jelly`) or `1` (`fish`).
      - `total_ticks`: default `7200`; for `T > 7200` (e.g. `14400`), season cycles via
        `t_season = t % 7200` and fog continues via `(t + phi_fog) % 120`.
      - `init_cx, init_cy, init_E`: `float32[B, 6]` initial 6-blob coordinates & energies.
      - `cos_th_w, sin_th_w`: `float32[B]` world thrust basis for `jelly`.
      - `cos_psi_w, sin_psi_w`: `float32[B]` world sensory basis for `jelly`.
      - `init_theta`: `float32[B]` initial heading for `fish` in `[-pi, pi)`.
      - `s0_val`: `float32[B]` initial ecological polarity in `{+1.0, -1.0}`.
      - `phi_fog`: `int32[B]` initial fog phase in `0..39`.
      - `world_seed`: `int32[B]` deterministic per-world SplitMix32 seed (bit-cast to `uint32_t`).
      - `inv_mot_perm`: `int32[B, 4]` inverse motor permutation (`m_log[a] = m[inv_mot_perm[b, a]]`).
      - `sens_perm`: `int32[B, 16]` sensory permutation (`x[b, s] = x_raw[b, sens_perm[b, s]]`).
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


def balanced_polarities(n: int) -> list[float]:
    """Return alternating `+1.0 / -1.0` polarities (exact `n//2` each for every even `n`)."""
    n_i = int(n)
    if n_i < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    return [1.0 if (i % 2 == 0) else -1.0 for i in range(n_i)]


def _u32_to_i32(val: int) -> int:
    u = int(val) & 0xFFFFFFFF
    return u - 0x100000000 if u >= 0x80000000 else u


def build_v3_pond_batch(
    seeds: Sequence[int] | int,
    *,
    body_mode: int | str,
    total_ticks: int = V3_T_TOTAL,
    polarities: Sequence[float] | torch.Tensor | None = None,
    device: torch.device | str = "cpu",
    permute_typed_only: bool = True,
) -> PondBatch:
    """Deterministically build a `PondBatch` for the given world `seeds`.

    Each world's initial inversion-symmetric 6 blobs, random thruster/sensor/heading angles,
    4-organ-zone sensory permutations (`permute_typed_only=True`) or full S_16 permutation,
    motor permutation, fog phase in `0..39`, SplitMix32 seed, and shuffled Season-2
    8-segment boundaries (`{240, 280, 320, 360}`) depend solely on its `seed` (independent
    of `body_mode`, `polarities`, and batch position), enabling paired cross-body and
    exact inversion-twin tests.

    When `polarities is None`, defaults to `balanced_polarities(len(seeds))`.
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

        # 1) Inversion-symmetric 6-blob initialization (3 sectors x antipodal A/B pair)
        for m in range(V3_N_BLOBS_PER_CLASS):
            r_m = rng.uniform(V3_INIT_R_MIN, V3_INIT_R_MAX)
            alpha_m = m * (math.pi / 3.0) + rng.uniform(-V3_INIT_ALPHA_JITTER, V3_INIT_ALPHA_JITTER)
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

        # 2) Independent world thruster angle, world sensory angle, and fish initial heading
        th_w = rng.uniform(-math.pi, math.pi)
        psi_w = rng.uniform(-math.pi, math.pi)
        th0 = rng.uniform(-math.pi, math.pi)
        cos_th_w[b] = _f32(math.cos(th_w))
        sin_th_w[b] = _f32(math.sin(th_w))
        cos_psi_w[b] = _f32(math.cos(psi_w))
        sin_psi_w[b] = _f32(math.sin(psi_w))
        init_theta[b] = _f32(th0)

        # 3) Fog initial phase in 0..39 (guarantees >= 33 clear ticks at start)
        phi_fog[b] = rng.randrange(0, V3_FOG_PHI_MAX)

        # 4) SplitMix32 32-bit world seed (non-zero well-mixed uint32 bit-cast to int32)
        ws_u32 = ((sd * 0x9E3779B1 + 0x6D2B79F5) & 0xFFFFFFFF)
        if ws_u32 == 0:
            ws_u32 = 0x6D2B79F5
        world_seed[b] = _u32_to_i32(ws_u32)

        # 5) Motor permutation (uniform S_4) and sensory permutation (S_4^4 typed or full S_16)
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

        # 6) Season-2 8-segment shuffled alternating revisit schedule (sum alpha == sum beta == 1200)
        alpha_lens = list(V3_S2_SEG_LENS)
        beta_lens = list(V3_S2_SEG_LENS)
        rng.shuffle(alpha_lens)
        rng.shuffle(beta_lens)
        bounds = [0, V3_SEASON_LEN, 2 * V3_SEASON_LEN]
        cur = 2 * V3_SEASON_LEN
        for seg_i in range(4):
            cur += alpha_lens[seg_i]
            bounds.append(cur)
            cur += beta_lens[seg_i]
            bounds.append(cur)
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


def repeat_pond_batch(batch: PondBatch, n_copies: int) -> PondBatch:
    """Tile a `W`-world `PondBatch` `n_copies` times in `(n_cand, W)` row-major order.

    If `batch` holds `W` worlds `[w_0, ..., w_{W-1}]`, the returned batch holds
    `B = n_copies * W` entries ordered as `[w_0, ..., w_{W-1}, w_0, ..., w_{W-1}, ...]`
    so flat index `b = cand_idx * W + world_idx` aligns directly with `cand_idx = b // W`
    and `world_idx = b % W` (matching V2/V3 candidate-world evaluation tiling).
    """
    nc = int(n_copies)
    if nc <= 0:
        raise ValueError(f"n_copies must be >= 1, got {n_copies}")

    def _tile(t: torch.Tensor) -> torch.Tensor:
        reps = (nc,) + (1,) * (t.ndim - 1)
        return t.repeat(*reps).contiguous()

    return PondBatch(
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


def index_select_pond_batch(batch: PondBatch, idx: torch.Tensor | Sequence[int]) -> PondBatch:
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

    return PondBatch(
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


def flip_pond_batch_polarity(batch: PondBatch) -> PondBatch:
    """Return an exact inversion-twin `PondBatch` with only `s0_val` negated (`-s0_val`)."""
    out = batch.clone()
    out.s0_val = (-out.s0_val).contiguous()
    return out


def _validate_bijection(perm: torch.Tensor, size: int, name: str) -> None:
    if perm.shape[-1] != size:
        raise ValueError(f"{name} last dim must be {size}, got shape {tuple(perm.shape)}")
    sorted_p = torch.sort(perm, dim=-1).values
    expected = torch.arange(size, dtype=perm.dtype, device=perm.device)
    if not bool((sorted_p == expected).all().item()):
        raise ValueError(f"{name} must be a valid bijection of 0..{size - 1}")


def permute_pond_batch_ports(
    batch: PondBatch,
    tau_s: torch.Tensor,
    tau_m: torch.Tensor,
) -> PondBatch:
    """Update world-side port maps for exact `dual_perm == 0.0` verification (§3.4.1).

    When the brain relabels physical sensory sources `i -> tau_s[i]` and permutes motor
    rows/sources `k -> tau_m[k]`, updating the world port maps to:
      - `sens_perm'[b, s] = sens_perm[b, inv_tau_s[s]]`
      - `inv_mot_perm'[b, a] = tau_m[inv_mot_perm[b, a]]`
    preserves `x'[tau_s[i]] == x[i]` and `m_log'[a] == m_log[a]` bit-for-bit in pure FP32.

    Supports both shared 1D permutations (`[16]`, `[4]`) and per-world 2D permutations
    (`[B, 16]`, `[B, 4]`).
    """
    dev = batch.device
    b_size = batch.batch_size
    ts = torch.as_tensor(tau_s, dtype=torch.long, device=dev)
    tm = torch.as_tensor(tau_m, dtype=torch.long, device=dev)

    if ts.ndim not in (1, 2) or (ts.ndim == 2 and ts.shape[0] != b_size):
        raise ValueError(f"tau_s must have shape [16] or [{b_size}, 16], got {tuple(ts.shape)}")
    if tm.ndim not in (1, 2) or (tm.ndim == 2 and tm.shape[0] != b_size):
        raise ValueError(f"tau_m must have shape [4] or [{b_size}, 4], got {tuple(tm.shape)}")
    _validate_bijection(ts, V3_P_SENS, "tau_s")
    _validate_bijection(tm, V3_A_PORTS, "tau_m")

    out = batch.clone()
    if ts.ndim == 1:
        inv_ts = torch.empty((V3_P_SENS,), dtype=torch.long, device=dev)
        inv_ts[ts] = torch.arange(V3_P_SENS, dtype=torch.long, device=dev)
        out.sens_perm = batch.sens_perm.index_select(1, inv_ts).contiguous()
    else:
        inv_ts = torch.empty_like(ts)
        ar = torch.arange(V3_P_SENS, dtype=torch.long, device=dev).unsqueeze(0).expand(b_size, V3_P_SENS)
        inv_ts.scatter_(1, ts, ar)
        out.sens_perm = torch.gather(batch.sens_perm, 1, inv_ts).contiguous()

    tm_i32 = tm.to(dtype=torch.int32)
    imp_l = batch.inv_mot_perm.to(dtype=torch.long)
    if tm.ndim == 1:
        out.inv_mot_perm = tm_i32[imp_l].contiguous()
    else:
        out.inv_mot_perm = torch.gather(tm_i32, 1, imp_l).contiguous()

    return out


# ---------------------------------------------------------------------------
# Smooth 3-Macro-Season Waveform & Periodic Smooth Fog Envelope
# ---------------------------------------------------------------------------

def u_season_at(
    t_season: int | torch.Tensor,
    s2_bounds: torch.Tensor,
) -> torch.Tensor:
    """Evaluate smooth 3-Macro-Season waveform `u_season(t) in [-1, +1]` (§3.5.1).

    Cycles `t_season = t % 7200` automatically for `T > 7200` (e.g. `2x` lifespan).
    Uses exact FP32 expression `sgn * cosf(PI_F * ((float)(ts - (b_k - 15)) + 0.5f) / 30.0f)`
    in each 30-tick half-cosine transition `[b_k - 15, b_k + 15)` (`k = 1..9`).

    Args:
        t_season: scalar `int` or integer tensor broadcastable against `s2_bounds[..., 0]`.
        s2_bounds: `int32[..., 11]` boundaries `[0, 2400, 4800, b3..b9, 7200]`.

    Returns:
        `float32` tensor of shape broadcast(`t_season`, `s2_bounds.shape[:-1]`).
    """
    dev = s2_bounds.device
    b_int = s2_bounds.to(dtype=torch.int64)
    if isinstance(t_season, int):
        ts_val = int(t_season) % V3_T_TOTAL
        b_shape = s2_bounds.shape[:-1]
        # Fast scalar-tick path: Seasons 0 & 1 are world-independent (uses exact torch.cos LUT)
        if ts_val < 2 * V3_SEASON_LEN:
            return torch.full(b_shape, _SEASON01_LUT_PY[ts_val], dtype=torch.float32, device=dev)
        if ts_val < 2 * V3_SEASON_LEN + V3_SEASON_TRANS_HALF:
            dt_t = torch.tensor(float(ts_val - (2 * V3_SEASON_LEN - V3_SEASON_TRANS_HALF)) + 0.5, dtype=torch.float32)
            val = float((-torch.cos((_PI_F32 * dt_t) / 30.0)).item())
            return torch.full(b_shape, val, dtype=torch.float32, device=dev)
        ts = torch.full(b_shape, ts_val, dtype=torch.int64, device=dev)
    else:
        ts_raw = torch.remainder(t_season.to(device=dev, dtype=torch.int64), V3_T_TOTAL)
        ts, _ = torch.broadcast_tensors(ts_raw, b_int[..., 0])

    # General vectorized path covering all 9 internal boundaries k = 1..9
    # Default plateau: determine segment index k_seg such that b_k <= ts < b_{k+1}
    # Start with +1 for ts < b1 - 15, then overwrite each plateau & transition k = 1..9
    out = torch.ones_like(ts, dtype=torch.float32)
    b_exp = b_int.expand(*ts.shape, 11)
    for k in range(1, 10):
        bk = b_exp[..., k]
        lo = bk - V3_SEASON_TRANS_HALF
        hi = bk + V3_SEASON_TRANS_HALF
        sgn_trans = 1.0 if (k % 2 == 1) else -1.0
        sgn_plat = -1.0 if (k % 2 == 1) else 1.0

        # Plateau after boundary k (will be overwritten by subsequent k+1 boundary/plateau)
        out = torch.where(ts >= hi, torch.full_like(out, sgn_plat), out)

        in_trans = (ts >= lo) & (ts < hi)
        if bool(in_trans.any().item()):
            dt_f = (ts - lo).to(dtype=torch.float32) + 0.5
            ang = (_PI_F32 * dt_f) / 30.0
            val_t = sgn_trans * torch.cos(ang)
            out = torch.where(in_trans, val_t, out)
    return out


def v_fog_at(
    t: int | torch.Tensor,
    phi_fog: torch.Tensor,
    *,
    no_fog: bool = False,
) -> torch.Tensor:
    """Evaluate periodic smooth fog envelope `v_fog(t) in [0, 1]` (§3.5.2).

    Period `120`: `[0, 72) -> 1.0`, `[72, 80)` half-cosine fade-in, `[80, 112) -> 0.0`,
    `[112, 120)` half-cosine fade-out. When `no_fog=True`, returns constant `1.0`.
    """
    dev = phi_fog.device
    pf = phi_fog.to(dtype=torch.int64)
    if isinstance(t, int):
        phi = torch.remainder(pf + int(t), V3_FOG_PERIOD)
    else:
        t_i = t.to(device=dev, dtype=torch.int64)
        phi = torch.remainder(t_i + pf, V3_FOG_PERIOD)

    if no_fog:
        return torch.ones_like(phi, dtype=torch.float32)

    v_lut, _, _ = _get_fog_luts(dev)
    return v_lut[phi]


# ---------------------------------------------------------------------------
# Pure-FP32 Reference PondWorld Simulator
# ---------------------------------------------------------------------------

class PondWorld:
    """Batched pure-FP32 PyTorch reference engine for `PondWorld` (1:1 parity with CUDA).

    Causal tick sequence:
      1. `x_t = world.obs(omit_sens=..., omit_ctx=..., no_fog=...)`
      2. Agent / controller computes physical motor output `m_phys` (`float32[B, 4]`).
      3. `r_t, info = world.step(m_phys, no_fog=...)`
      4. After `T` ticks, `world.summary()` returns all 15 locked scalar metrics (`float32[B]`),
         and `world.get_state()` / `world.load_state(...)` allow exact zero-diff chunked resume.
    """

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

        # Single-tick cache linking `obs()` -> `step()` on the same tick `self.t`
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

        if self.body_mode == V3_BODY_JELLY:
            cos_a = self.batch.cos_psi_w
            sin_a = self.batch.sin_psi_w
        else:
            cos_a = torch.cos(self.th)
            sin_a = torch.sin(self.th)

        # 4 orthogonal antenna unit vectors: s0=(c,s), s1=(-c,-s), s2=(-s,c), s3=(s,-c)
        sx = torch.stack([cos_a, -cos_a, -sin_a, sin_a], dim=1)  # [B, 4]
        sy = torch.stack([sin_a, -sin_a, cos_a, -cos_a], dim=1)  # [B, 4]

        # Zones 0 & 1: wide odor plumes at probe points q_q = p + r_ant * s_q (fog-gated)
        qx = self.x[:, None] + V3_R_ANT * sx
        qy = self.y[:, None] + V3_R_ANT * sy
        dx = qx[:, :, None] - self.cx[:, None, :]
        dy = qy[:, :, None] - self.cy[:, None, :]
        d2 = dx * dx + dy * dy
        kern = self.E[:, None, :] * torch.exp(-d2 / V3_TWO_SIGMA_ODOR_SQ_F32)
        o_a = (kern[:, :, 0] + kern[:, :, 1]) + kern[:, :, 2]
        o_b = (kern[:, :, 3] + kern[:, :, 4]) + kern[:, :, 5]
        vf_col = v_f[:, None]
        z0 = vf_col * torch.tanh(V3_KAPPA_ODOR * o_a)
        z1 = vf_col * torch.tanh(V3_KAPPA_ODOR * o_b)

        # Zone 2: positive-ray wall whiskers (unaffected by fog)
        sx_safe = torch.where(sx.abs() > V3_RAY_EPS, sx, torch.ones_like(sx))
        sy_safe = torch.where(sy.abs() > V3_RAY_EPS, sy, torch.ones_like(sy))
        dx_ray = torch.where(
            sx > V3_RAY_EPS,
            (1.0 - self.x[:, None]) / sx_safe,
            torch.where(sx < -V3_RAY_EPS, (1.0 + self.x[:, None]) / (-sx_safe), V3_RAY_INF),
        )
        dy_ray = torch.where(
            sy > V3_RAY_EPS,
            (1.0 - self.y[:, None]) / sy_safe,
            torch.where(sy < -V3_RAY_EPS, (1.0 + self.y[:, None]) / (-sy_safe), V3_RAY_INF),
        )
        d_wall = torch.minimum(dx_ray, dy_ray).clamp_min(0.0)
        z2 = torch.exp(-(d_wall * d_wall) / V3_TWO_SIGMA_WALL_SQ_F32)

        # Zone 3: smooth season context [p_alpha, p_alpha, p_beta, p_beta] (masked before sens_perm)
        if omit_ctx:
            z3 = torch.zeros((self.B, 4), dtype=torch.float32, device=self.device)
        else:
            p_a = 0.5 * (1.0 + u_s)
            p_b = 1.0 - p_a
            z3 = torch.stack([p_a, p_a, p_b, p_b], dim=1)

        x_raw = torch.cat([z0, z1, z2, z3], dim=1)
        return torch.gather(x_raw, 1, self._sens_perm_l)

    def _respawn_depleted_blobs(self, depleted_mask: torch.Tensor) -> None:
        """Exact sequential SplitMix32 16-candidate respawn for depleted `(b, m)` blobs.

        Executes in ascending `m = 0..5` per world `b`, updating `cx[b, m], cy[b, m], E[b, m]`,
        `grow_mask[b]`, and `rng_cnt[b]` immediately so subsequent `m' > m` see the new location.
        Uses exact IEEE-754 FP32 arithmetic matching CUDA `--fmad=false`.
        """
        b_indices = torch.nonzero(depleted_mask.any(dim=1), as_tuple=False).reshape(-1).tolist()
        if not b_indices:
            return

        dev = self.device
        dep_cpu = depleted_mask[b_indices].detach().cpu().tolist()
        x_cpu = self.x[b_indices].detach().cpu().tolist()
        y_cpu = self.y[b_indices].detach().cpu().tolist()
        cx_cpu = self.cx[b_indices].detach().cpu().tolist()
        cy_cpu = self.cy[b_indices].detach().cpu().tolist()
        e_cpu = self.E[b_indices].detach().cpu().tolist()
        gm_cpu = self.grow_mask[b_indices].detach().cpu().tolist()
        rc_cpu = self.rng_cnt[b_indices].detach().cpu().tolist()
        ws_cpu = self.batch.world_seed[b_indices].detach().cpu().tolist()
        resp_add = [0.0] * len(b_indices)

        f_m074 = _f32(-0.74)
        f_148 = _f32(1.48)
        f_075 = _f32(V3_RESPAWN_BODY_DIST)
        f_036 = _f32(V3_RESPAWN_BLOB_DIST)
        f_emin = _f32(V3_E_MIN)
        f_inf = _f32(1e9)
        f_ninf = _f32(-1e9)
        pack_f = _F32_STRUCT.pack
        unpack_f = _F32_STRUCT.unpack
        sqrt_m = math.sqrt

        for loc_i in range(len(b_indices)):
            px = unpack_f(pack_f(x_cpu[loc_i]))[0]
            py = unpack_f(pack_f(y_cpu[loc_i]))[0]
            cxs = [unpack_f(pack_f(v))[0] for v in cx_cpu[loc_i]]
            cys = [unpack_f(pack_f(v))[0] for v in cy_cpu[loc_i]]
            es = [unpack_f(pack_f(v))[0] for v in e_cpu[loc_i]]
            gm = int(gm_cpu[loc_i])
            rc = int(rc_cpu[loc_i]) & 0xFFFFFFFF
            ws = int(ws_cpu[loc_i]) & 0xFFFFFFFF

            for m in range(V3_N_BLOBS):
                if not dep_cpu[loc_i][m]:
                    continue
                resp_add[loc_i] += 1.0
                best_x = f_m074
                best_y = f_m074
                best_margin = f_ninf
                chosen_x = f_m074
                chosen_y = f_m074
                found = False

                for cand in range(V3_RESPAWN_CANDS):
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
                    d_self = unpack_f(pack_f(sqrt_m(unpack_f(pack_f(unpack_f(pack_f(dx_s * dx_s))[0] + unpack_f(pack_f(dy_s * dy_s))[0]))[0])))[0]

                    min_other = f_inf
                    for j in range(V3_N_BLOBS):
                        if j == m:
                            continue
                        dx_j = unpack_f(pack_f(cand_x - cxs[j]))[0]
                        dy_j = unpack_f(pack_f(cand_y - cys[j]))[0]
                        d_j = unpack_f(pack_f(sqrt_m(unpack_f(pack_f(unpack_f(pack_f(dx_j * dx_j))[0] + unpack_f(pack_f(dy_j * dy_j))[0]))[0])))[0]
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
        """Advance PondWorld by one physical tick using physical motor activations `m_phys [B, 4]`.

        Returns:
            `(r, info)` where `r` is `float32[B]` net reward `r_field - E_eff`, and `info`
            contains `m_log`, `r_field`, `e_eff`, `u_season`, `v_fog`, `s_val`.
        """
        m_p = m_phys if (m_phys.dtype == torch.float32 and m_phys.device == self.device) else m_phys.to(device=self.device, dtype=torch.float32)
        m_log = torch.gather(m_p, 1, self._inv_mot_perm_l)
        m0 = m_log[:, 0]
        m1 = m_log[:, 1]
        m2 = m_log[:, 2]
        m3 = m_log[:, 3]

        # Fixed parenthesized effort sum for exact dual_perm == 0.0
        e_eff = V3_C_EFFORT * ((m0 * m0 + m1 * m1) + (m2 * m2 + m3 * m3))

        # Soft elastic cushion wall force at current pose (x_t, y_t)
        fw_x = -V3_K_WALL * (
            (self.x - V3_WALL_MARGIN).clamp_min(0.0) - (-V3_WALL_MARGIN - self.x).clamp_min(0.0)
        )
        fw_y = -V3_K_WALL * (
            (self.y - V3_WALL_MARGIN).clamp_min(0.0) - (-V3_WALL_MARGIN - self.y).clamp_min(0.0)
        )

        # Symplectic Euler body dynamics
        if self.body_mode == V3_BODY_JELLY:
            f_par = V3_F_MAX * (m0 - m1)
            f_perp = V3_F_MAX * (m2 - m3)
            fx = f_par * self.batch.cos_th_w - f_perp * self.batch.sin_th_w
            fy = f_par * self.batch.sin_th_w + f_perp * self.batch.cos_th_w
            vx_new = (1.0 - V3_GAMMA_PAR) * self.vx + fx + fw_x
            vy_new = (1.0 - V3_GAMMA_PAR) * self.vy + fy + fw_y
            x_new = self.x + vx_new
            y_new = self.y + vy_new
            om_new = self.om
            th_new = self.th
        else:
            c_th = torch.cos(self.th)
            s_th = torch.sin(self.th)
            v_par = self.vx * c_th + self.vy * s_th
            v_perp = -self.vx * s_th + self.vy * c_th
            f_fwd = V3_F_MAX * (m0 - m1)
            tau_yaw = V3_TAU_MAX * (m2 - m3)
            v_par_p = (1.0 - V3_GAMMA_PAR) * v_par + f_fwd
            v_perp_p = (1.0 - V3_GAMMA_PERP) * v_perp
            vx_new = v_par_p * c_th - v_perp_p * s_th + fw_x
            vy_new = v_par_p * s_th + v_perp_p * c_th + fw_y
            x_new = self.x + vx_new
            y_new = self.y + vy_new
            om_new = (1.0 - V3_GAMMA_OM) * self.om + tau_yaw
            th_new = _wrap_pi_tensor(self.th + om_new)

        # Hard boundary bounce fallback (|p| > 1.0 -> sign(p), v *= -0.5)
        abs_x = x_new.abs()
        abs_y = y_new.abs()
        max_xy = torch.maximum(abs_x, abs_y)
        if bool((max_xy > 1.0).any().item()):
            oob_x = abs_x > 1.0
            if bool(oob_x.any().item()):
                x_new = torch.where(oob_x, x_new.sign(), x_new)
                vx_new = torch.where(oob_x, V3_WALL_HARD_BOUNCE * vx_new, vx_new)
                abs_x = x_new.abs()
            oob_y = abs_y > 1.0
            if bool(oob_y.any().item()):
                y_new = torch.where(oob_y, y_new.sign(), y_new)
                vy_new = torch.where(oob_y, V3_WALL_HARD_BOUNCE * vy_new, vy_new)
                abs_y = y_new.abs()
            max_xy = torch.maximum(abs_x, abs_y)

        self.x = x_new
        self.y = y_new
        self.vx = vx_new
        self.vy = vy_new
        self.th = th_new
        self.om = om_new

        # C^1 compactly supported quartic eating kernel at new pose with pre-depletion E(t)
        dx_b = x_new[:, None] - self.cx
        dy_b = y_new[:, None] - self.cy
        d2_b = dx_b * dx_b + dy_b * dy_b
        q_b = (1.0 - d2_b / V3_R_EAT_SQ_F32).clamp_min(0.0)
        R_m = self.E * (q_b * q_b)

        t_cur = self.t
        t_season = t_cur % V3_T_TOTAL
        u_s, v_f = self._season_and_fog(t_cur, no_fog=no_fog)
        s_val = self.batch.s0_val * u_s

        # Canonical paired A-B difference for exact origin & inversion-twin symmetry
        diff_ab = ((R_m[:, 0] - R_m[:, 3]) + (R_m[:, 1] - R_m[:, 4])) + (R_m[:, 2] - R_m[:, 5])
        r_field = s_val * diff_ab
        r = r_field - e_eff

        # Metric accumulators (strictly aligned with CUDA kernel; in-place updates)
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

        # Blob growth, symmetric conserved depletion, and SplitMix32 remote respawn
        e_mature = self.E - V3_KAPPA_EAT * R_m
        if bool(self.grow_mask.any().item()):
            is_growing = (self.grow_mask[:, None] & self._blob_bit_masks) != 0
            e_grow = (self.E + V3_GROW_STEP).clamp_max(1.0)
            done_grow = is_growing & (e_grow >= 1.0)
            depleted = (~is_growing) & (e_mature < V3_E_MIN)
            self.E = torch.where(is_growing, e_grow, e_mature)
            if bool(done_grow.any().item()):
                clear_bits = (done_grow.to(dtype=torch.int32) * self._blob_bit_masks).sum(dim=1, dtype=torch.int32)
                self.grow_mask = self.grow_mask & (~clear_bits)
        else:
            depleted = e_mature < V3_E_MIN
            self.E = e_mature

        if bool(depleted.any().item()):
            self._respawn_depleted_blobs(depleted)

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


# ---------------------------------------------------------------------------
# Reference Baselines & 3-Actuator Quantization (BiTanh / PosTanh / LIF)
# ---------------------------------------------------------------------------

def _normalize_actuator(actuator: str) -> str:
    key = str(actuator).strip().lower()
    if key not in V3_ACTUATORS:
        raise ValueError(f"Unknown actuator={actuator!r}; expected one of {V3_ACTUATORS}")
    return key


def _commands_to_mlog(
    u_01: torch.Tensor,
    u_23: torch.Tensor,
    actuator: str,
    rng: torch.Generator,
) -> torch.Tensor:
    """Map signed desired channel commands `(u_01, u_23)` to canonical `m_log [B, 4]`.

    Strictly enforces each activation platform's real motor range under identical physics:
      - `bitanh`:  `m_k in (-1, 1)` optimal bidirectional push-pull `(+tanh(0.5*u), -tanh(0.5*u))`.
      - `postanh`: `m_k in [0, 1)` unidirectional antagonistic contraction `(tanh(u+), tanh(u-))`.
      - `lif`:     `m_k in {0, 1}` stochastic Bernoulli pulse-rate modulation with rate `tanh(u±)`.
    """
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

    # LIF: stochastic binary spikes {0.0, 1.0} (suppress sub-0.06 micro-drift spikes)
    probs = torch.where(probs > 0.06, probs, torch.zeros_like(probs))
    u_rand = torch.rand(probs.shape, generator=rng, device=probs.device, dtype=torch.float32)
    return (u_rand < probs).to(dtype=torch.float32)


def _mlog_to_mphys(m_log: torch.Tensor, inv_mot_perm_l: torch.Tensor) -> torch.Tensor:
    """Invert canonical logical motor permutation so `gather(m_phys, inv_mot_perm) == m_log`."""
    m_phys = torch.empty_like(m_log)
    m_phys.scatter_(1, inv_mot_perm_l, m_log)
    return m_phys


def _select_oracle_target(
    world: PondWorld,
    s_val: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select best currently-sweet blob `(tx, ty)` and poison repulsion `(rep_x, rep_y)`."""
    dx = world.cx - world.x[:, None]  # [B, 6]
    dy = world.cy - world.y[:, None]  # [B, 6]
    dist = torch.sqrt(dx * dx + dy * dy + 1e-12)

    is_a_sweet = s_val >= 0.0
    # Sweet blobs: 0..2 if A sweet else 3..5; poison blobs: the other 3
    sweet_cx = torch.where(is_a_sweet[:, None], world.cx[:, :3], world.cx[:, 3:])
    sweet_cy = torch.where(is_a_sweet[:, None], world.cy[:, :3], world.cy[:, 3:])
    sweet_e = torch.where(is_a_sweet[:, None], world.E[:, :3], world.E[:, 3:])
    sweet_d = torch.where(is_a_sweet[:, None], dist[:, :3], dist[:, 3:])

    # Utility prefers mature high-energy nearby sweet blobs
    score = (sweet_e - 0.12).clamp_min(0.01) / (sweet_d + 0.22)
    best_i = score.argmax(dim=1, keepdim=True)
    tx = torch.gather(sweet_cx, 1, best_i).squeeze(1)
    ty = torch.gather(sweet_cy, 1, best_i).squeeze(1)

    # Mild poison avoidance when encroaching near a poison patch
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
    # Verify camp point lies outside R_eat + 0.02 of ALL 6 blobs (no secondary blob overlap);
    # otherwise fall back to origin (guaranteed >= 0.50 > R_eat from every initial blob).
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

    # Fish differential drive + yaw PD control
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
    """Run a built-in reference controller on `batch` under the specified `actuator`.

    Supported `controller` names:
      - `"still"`:        zero motor command (`j_life == 0.0`).
      - `"blind_rand"`:   sensory-blind random exploration (zero-mean field reward across twins).
      - `"blind_sat"`:    all-4 muscles saturated to `1.0` (`F == 0`, `j_life == -0.040`).
      - `"edge_camper"`:  adversarial rim camper targeting `d = R_eat` of the nearest sweet blob
                          (locked to `<= 0.0` by the C^1 quartic conservation kernel).
      - `"oracle_react"`: fog-blind reactive PD oracle (stops driving during full dark fog).
      - `"oracle_mem"`:   working-memory PD oracle retaining its last seen target across dark fog.
    """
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

    # Working memory buffer for `oracle_mem` (last clearly observed sweet blob center)
    mem_tx = torch.zeros((b_size,), dtype=torch.float32, device=dev)
    mem_ty = torch.zeros((b_size,), dtype=torch.float32, device=dev)
    mem_valid = torch.zeros((b_size,), dtype=torch.bool, device=dev)
    prev_sign = torch.zeros((b_size,), dtype=torch.float32, device=dev)

    for t in range(tot):
        # Compute season/fog state (and render obs only if caller/parity needs it; built-in
        # controllers read PondWorld's exact `v_fog` / `u_season` directly for speed).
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
            # Target a rim point just outside R_eat = 0.48 of the nearest sweet blob
            # (classic un-conserved Gaussian rim exploit; strictly <= 0 under V3 quartic kernel).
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
            # If season flips while in fog (via un-fogged Zone 3 context), invalidate stale target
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


# ---------------------------------------------------------------------------
# Held-Out 20-World 3-Actuator Baseline Verification Gate
# ---------------------------------------------------------------------------

@torch.no_grad()
def _run_batched_baseline_suite(
    base_batch: PondBatch,
    *,
    seed: int = 0,
) -> dict[str, dict[str, torch.Tensor]]:
    """Run all 18 `(actuator in {bitanh, postanh, lif}) x 6 baselines` in one batched `PondWorld`.

    Executes the exact same `PondWorld.step()` physics and controller equations as
    `run_pond_controller()`, amortizing Python loop dispatch 18x for fast CPU preflight.
    """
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

    # Pre-build index masks/slices for each `(act, mode)`
    no_fog_mask = torch.zeros((b_all,), dtype=torch.bool, device=dev)
    for si, (_, _, nf) in enumerate(specs):
        if nf:
            no_fog_mask[si * w_cnt : (si + 1) * w_cnt] = True

    # Gain vector per row (bitanh = 1.0, postanh/lif = 1.35)
    gain_vec = torch.ones((b_all,), dtype=torch.float32, device=dev)
    for si, (act, _, _) in enumerate(specs):
        if act != "bitanh":
            gain_vec[si * w_cnt : (si + 1) * w_cnt] = 1.35

    mem_tx = torch.zeros((b_all,), dtype=torch.float32, device=dev)
    mem_ty = torch.zeros((b_all,), dtype=torch.float32, device=dev)
    mem_valid = torch.zeros((b_all,), dtype=torch.bool, device=dev)
    prev_sign = torch.zeros((b_all,), dtype=torch.float32, device=dev)
    zeros_b = torch.zeros((b_all,), dtype=torch.float32, device=dev)

    # Precompute bitmask slices by controller family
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

        # Edge camper target: rim point at R_eat + 0.025 outside nearest sweet blob & other blobs
        camp_x, camp_y = _edge_camper_target(world, tx_now, ty_now)

        tx = torch.where(camp_mask, camp_x, torch.where(mem_mask, mem_tx, tx_now))
        ty = torch.where(camp_mask, camp_y, torch.where(mem_mask, mem_ty, ty_now))
        rep_x = torch.where(camp_mask | (~can_see), zeros_b, rep_x_now)
        rep_y = torch.where(camp_mask | (~can_see), zeros_b, rep_y_now)

        # Vectorized body-aware PD across all 360 rows at once (identical to `_pd_commands`)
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

        # Apply per-controller gating/clamping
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
    """Verify PondWorld physics, anti-cheat bounds, and 3-actuator skylines on `5201..5220`.

    Runs `still`, `blind_sat`, `edge_camper`, `oracle_react`, `oracle_mem`, and `oracle_mem`
    with `no_fog=True` across all `(actuator in {bitanh, postanh, lif}) x (body in {jelly, fish})`
    on the 20 held-out worlds (`5201..5220`, balanced `10+10` polarities) and asserts:
      - `still == 0.0` (exact)
      - `blind_sat == -0.040` (within 1e-5)
      - `edge_camper <= 0.005` and `<= 5%` of `oracle_mem` (blocks the old +0.227 exploit while allowing tiny cross-OS transit grazing)
      - `oracle_mem >= +0.25`
      - `oracle_mem.fog_score > oracle_react.fog_score`
      - `max_abs_p <= 1.0` everywhere
    """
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


__all__ = [
    # Locked constants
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
    # Core classes & helpers
    "PondBatch",
    "PondWorld",
    "normalize_body_mode",
    "balanced_polarities",
    "build_v3_pond_batch",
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
]


if __name__ == "__main__":
    import json
    import time

    t0 = time.perf_counter()
    res = verify_v3_pond_baselines(device="cpu")
    dt = time.perf_counter() - t0
    print(json.dumps({"elapsed_s": round(dt, 2), **res}, indent=2))
