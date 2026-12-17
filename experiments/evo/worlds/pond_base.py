"""Shared pure-FP32 geometry, SplitMix32, physics, respawn, and CUDA math base for Pond worlds.

Preserves exact IEEE-754 binary32 operation ordering and SplitMix32 counter advancement
across `pond_v3`, `pond_v5`, and `pond_homeostat` (`< 1e-6` drift vs Wave-0 baseline).
"""

from __future__ import annotations

from dataclasses import fields
import math
import random
import struct
from typing import Any, Sequence

import torch

# ---------------------------------------------------------------------------
# Pure-FP32 Scalars & Locked Shared Pond Constants
# ---------------------------------------------------------------------------

_F32_STRUCT = struct.Struct("<f")
_PI_F32: float = _F32_STRUCT.unpack(_F32_STRUCT.pack(math.pi))[0]
_TWO_PI_F32: float = _F32_STRUCT.unpack(_F32_STRUCT.pack(2.0 * math.pi))[0]
_SPLITMIX_INV_2P24: float = 1.0 / 16777216.0  # Exact 2^-24 in IEEE-754 FP32

POND_BODY_JELLY: int = 0
POND_BODY_FISH: int = 1
POND_BODY_NAMES: tuple[str, ...] = ("jelly", "fish")
POND_BODY_MAP: dict[str, int] = {
    "jelly": POND_BODY_JELLY,
    "fish": POND_BODY_FISH,
}

POND_ACT_BITANH: int = 0
POND_ACT_POSTANH: int = 1
POND_ACT_LIF: int = 2

POND_A_PORTS: int = 4
POND_N_BLOBS: int = 6
POND_N_BLOBS_PER_CLASS: int = 3
POND_T_TOTAL: int = 7200
POND_SEASON_LEN: int = 2400
POND_FOG_PERIOD: int = 120

POND_R_MOUTH_FISH: float = 0.14
POND_R_EAT: float = 0.48
POND_KAPPA_EAT: float = 0.030
POND_E_MIN: float = 0.15
POND_GROW_STEP: float = 0.05
POND_F_MAX: float = 0.0080
POND_TAU_MAX: float = 0.055
POND_GAMMA_PAR: float = 0.12
POND_GAMMA_PERP: float = 0.48
POND_GAMMA_OM: float = 0.25
POND_WALL_MARGIN: float = 0.85
POND_K_WALL: float = 0.25
POND_R_ANT: float = 0.18
POND_SIGMA_ODOR: float = 0.55
POND_KAPPA_ODOR: float = 0.60
POND_SIGMA_WALL: float = 0.25

POND_BLOB_BOUND: float = 0.74
POND_INIT_ALPHA_JITTER: float = 0.18
POND_RESPAWN_CANDS: int = 16
POND_RESPAWN_BODY_DIST: float = 0.75
POND_RESPAWN_BLOB_DIST: float = 0.36
POND_WALL_HARD_BOUNCE: float = -0.5
POND_RAY_EPS: float = 1e-6
POND_RAY_INF: float = 1e9

POND_FOG_CLEAR_END: int = 72
POND_FOG_IN_END: int = 80
POND_FOG_DARK_END: int = 112
POND_FOG_PHI_MAX: int = 40
POND_SEASON_TRANS_HALF: int = 15
POND_S2_SEG_LENS: tuple[int, ...] = (240, 280, 320, 360)

POND_R_EAT_SQ_F32: float = 0.2304
POND_TWO_SIGMA_ODOR_SQ_F32: float = 0.605
POND_TWO_SIGMA_WALL_SQ_F32: float = 0.125

POND_EVAL_WORLD_SEEDS: tuple[int, ...] = tuple(range(5201, 5221))
POND_VAL_DEV_SEEDS: tuple[int, ...] = tuple(range(10000, 10020))

_V35_ACCUM_KEYS: tuple[str, ...] = (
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


def _f32(x: float) -> float:
    """Round Python scalar to exact IEEE-754 binary32 precision."""
    return _F32_STRUCT.unpack(_F32_STRUCT.pack(float(x)))[0]


def _u32_to_i32(val: int) -> int:
    """Reinterpret unsigned 32-bit integer bits as signed int32."""
    u = int(val) & 0xFFFFFFFF
    return u - 0x100000000 if u >= 0x80000000 else u


def _wrap_pi_tensor(th: torch.Tensor) -> torch.Tensor:
    """Wrap angles in radians into `(-pi, pi]` matching CUDA `while` loop."""
    out = th
    while bool((out > _PI_F32).any().item()):
        out = torch.where(out > _PI_F32, out - _TWO_PI_F32, out)
    while bool((out <= -_PI_F32).any().item()):
        out = torch.where(out <= -_PI_F32, out + _TWO_PI_F32, out)
    return out


def _validate_bijection(perm: torch.Tensor, size: int, name: str) -> None:
    """Assert `perm` has last dimension `size` and each row is a bijection of `0..size-1`."""
    if perm.shape[-1] != size:
        raise ValueError(f"{name} last dim must be {size}, got shape {tuple(perm.shape)}")
    sorted_p = torch.sort(perm, dim=-1).values
    expected = torch.arange(size, dtype=perm.dtype, device=perm.device)
    if not bool((sorted_p == expected).all().item()):
        raise ValueError(f"{name} must be a valid bijection of 0..{size - 1}")


def balanced_polarities(n: int) -> list[float]:
    """Return alternating `+1.0 / -1.0` polarities (exact `n//2` each for every even `n`)."""
    n_i = int(n)
    if n_i < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    return [1.0 if (i % 2 == 0) else -1.0 for i in range(n_i)]


def normalize_polarities(
    polarities: Sequence[float] | torch.Tensor | None,
    b_size: int,
) -> list[float]:
    """Validate and normalize per-world polarity signs to `+1.0` / `-1.0`."""
    if polarities is None:
        return balanced_polarities(b_size)
    if isinstance(polarities, torch.Tensor):
        pol_raw = [float(v) for v in polarities.detach().cpu().reshape(-1).tolist()]
    else:
        pol_raw = [float(v) for v in polarities]
    if len(pol_raw) != b_size:
        raise ValueError(f"polarities length {len(pol_raw)} != len(seeds) {b_size}")
    pol_list: list[float] = []
    for p in pol_raw:
        if abs(abs(p) - 1.0) > 1e-6:
            raise ValueError(f"Each polarity must be +1.0 or -1.0, got {p}")
        pol_list.append(1.0 if p > 0.0 else -1.0)
    return pol_list


def normalize_pond_body_mode(body_mode: int | str) -> tuple[str, int]:
    """Normalize body mode to `(name, id)` in `{0: 'jelly', 1: 'fish'}`."""
    if isinstance(body_mode, int) and not isinstance(body_mode, bool):
        if body_mode not in (POND_BODY_JELLY, POND_BODY_FISH):
            raise ValueError(f"Unknown body_mode={body_mode}; expected 0 (jelly) or 1 (fish)")
        return POND_BODY_NAMES[body_mode], int(body_mode)
    key = str(body_mode).strip().lower()
    if key not in POND_BODY_MAP:
        raise ValueError(f"Unknown body_mode={body_mode!r}; expected one of {POND_BODY_NAMES}")
    return key, POND_BODY_MAP[key]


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
    """Advance counter-based SplitMix32 by one step (use-then-increment `rng_cnt`)."""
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
    """Vectorized PyTorch exact `uint32_t` SplitMix32 step (use-then-increment)."""
    ws = world_seed.to(dtype=torch.int64) & 0xFFFFFFFF
    rc = rng_cnt.to(dtype=torch.int64) & 0xFFFFFFFF
    z = (_mul_u32_i64(ws, 0x9E3779B9) + _mul_u32_i64(rc, 0x7F4A7C15)) & 0xFFFFFFFF
    z = _mul_u32_i64(z ^ (z >> 16), 0x85EBCA6B)
    z = _mul_u32_i64(z ^ (z >> 13), 0xC2B2AE35)
    z = (z ^ (z >> 16)) & 0xFFFFFFFF
    u = (z >> 8).to(dtype=torch.float32) * _SPLITMIX_INV_2P24
    next_rc_u32 = (rc + 1) & 0xFFFFFFFF
    next_rc_i32 = torch.where(
        next_rc_u32 >= 0x80000000,
        next_rc_u32 - 0x100000000,
        next_rc_u32,
    ).to(dtype=torch.int32)
    return next_rc_i32, u


# ---------------------------------------------------------------------------
# Smooth 3-Macro-Season Waveform & Periodic Smooth Fog LUTs (V3/V5)
# ---------------------------------------------------------------------------

def _build_fog_luts_cpu() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build exact 120-entry FP32 lookup tables `(v_fog, is_clear_mask, is_dark_mask)`."""
    phi = torch.arange(POND_FOG_PERIOD, dtype=torch.int64)
    v = torch.ones((POND_FOG_PERIOD,), dtype=torch.float32)
    m_in = (phi >= POND_FOG_CLEAR_END) & (phi < POND_FOG_IN_END)
    m_dk = (phi >= POND_FOG_IN_END) & (phi < POND_FOG_DARK_END)
    m_out = phi >= POND_FOG_DARK_END
    dt_in = (phi[m_in] - POND_FOG_CLEAR_END).to(dtype=torch.float32) + 0.5
    v[m_in] = 0.5 * (1.0 + torch.cos((_PI_F32 * dt_in) / 8.0))
    v[m_dk] = 0.0
    dt_out = (phi[m_out] - POND_FOG_DARK_END).to(dtype=torch.float32) + 0.5
    v[m_out] = 0.5 * (1.0 - torch.cos((_PI_F32 * dt_out) / 8.0))
    clr_m = (phi < POND_FOG_CLEAR_END).to(dtype=torch.float32)
    dk_m = m_dk.to(dtype=torch.float32)
    return v.contiguous(), clr_m.contiguous(), dk_m.contiguous()


_FOG_LUT_CPU: tuple[torch.Tensor, torch.Tensor, torch.Tensor] = _build_fog_luts_cpu()
_FOG_LUT_CACHE: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {"cpu": _FOG_LUT_CPU}


def _get_fog_luts(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return cached device-resident fog LUTs."""
    key = str(device)
    luts = _FOG_LUT_CACHE.get(key)
    if luts is None:
        luts = tuple(t.to(device=device).contiguous() for t in _FOG_LUT_CPU)  # type: ignore[assignment]
        _FOG_LUT_CACHE[key] = luts
    return luts


def _build_season01_lut_cpu() -> list[float]:
    """Exact FP32 values of `u_season(t)` for `t in 0..4799` using `torch.cos`."""
    t = torch.arange(2 * POND_SEASON_LEN, dtype=torch.int64)
    vals = torch.ones((2 * POND_SEASON_LEN,), dtype=torch.float32)
    b1_lo = POND_SEASON_LEN - POND_SEASON_TRANS_HALF
    b1_hi = POND_SEASON_LEN + POND_SEASON_TRANS_HALF
    b2_lo = 2 * POND_SEASON_LEN - POND_SEASON_TRANS_HALF
    m1 = (t >= b1_lo) & (t < b1_hi)
    vals[m1] = torch.cos((_PI_F32 * ((t[m1] - b1_lo).to(dtype=torch.float32) + 0.5)) / 30.0)
    vals[t >= b1_hi] = -1.0
    m2 = t >= b2_lo
    vals[m2] = -torch.cos((_PI_F32 * ((t[m2] - b2_lo).to(dtype=torch.float32) + 0.5)) / 30.0)
    return vals.tolist()


_SEASON01_LUT_PY: list[float] = _build_season01_lut_cpu()


def _build_s2_bounds(rng: random.Random) -> list[int]:
    """Build deterministic 11-entry Season-2 schedule `[0, 2400, 4800, b3..b9, 7200]`."""
    alpha_lens = list(POND_S2_SEG_LENS)
    beta_lens = list(POND_S2_SEG_LENS)
    rng.shuffle(alpha_lens)
    rng.shuffle(beta_lens)
    bounds = [0, POND_SEASON_LEN, 2 * POND_SEASON_LEN]
    cur = 2 * POND_SEASON_LEN
    for seg_i in range(4):
        cur += alpha_lens[seg_i]
        bounds.append(cur)
        cur += beta_lens[seg_i]
        bounds.append(cur)
    return bounds


def u_season_at(
    t_season: int | torch.Tensor,
    s2_bounds: torch.Tensor,
) -> torch.Tensor:
    """Evaluate smooth 3-Macro-Season waveform `u_season(t) in [-1, +1]`."""
    dev = s2_bounds.device
    b_int = s2_bounds.to(dtype=torch.int64)
    if isinstance(t_season, int):
        ts_val = int(t_season) % POND_T_TOTAL
        b_shape = s2_bounds.shape[:-1]
        if ts_val < 2 * POND_SEASON_LEN:
            return torch.full(b_shape, _SEASON01_LUT_PY[ts_val], dtype=torch.float32, device=dev)
        if ts_val < 2 * POND_SEASON_LEN + POND_SEASON_TRANS_HALF:
            dt_t = torch.tensor(
                float(ts_val - (2 * POND_SEASON_LEN - POND_SEASON_TRANS_HALF)) + 0.5,
                dtype=torch.float32,
            )
            val = float((-torch.cos((_PI_F32 * dt_t) / 30.0)).item())
            return torch.full(b_shape, val, dtype=torch.float32, device=dev)
        ts = torch.full(b_shape, ts_val, dtype=torch.int64, device=dev)
    else:
        ts_raw = torch.remainder(t_season.to(device=dev, dtype=torch.int64), POND_T_TOTAL)
        ts, _ = torch.broadcast_tensors(ts_raw, b_int[..., 0])

    out = torch.ones_like(ts, dtype=torch.float32)
    b_exp = b_int.expand(*ts.shape, 11)
    for k in range(1, 10):
        bk = b_exp[..., k]
        lo = bk - POND_SEASON_TRANS_HALF
        hi = bk + POND_SEASON_TRANS_HALF
        sgn_trans = 1.0 if (k % 2 == 1) else -1.0
        sgn_plat = -1.0 if (k % 2 == 1) else 1.0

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
    """Evaluate periodic smooth fog envelope `v_fog(t) in [0, 1]`."""
    dev = phi_fog.device
    pf = phi_fog.to(dtype=torch.int64)
    if isinstance(t, int):
        phi = torch.remainder(pf + int(t), POND_FOG_PERIOD)
    else:
        t_i = t.to(device=dev, dtype=torch.int64)
        phi = torch.remainder(t_i + pf, POND_FOG_PERIOD)

    if no_fog:
        return torch.ones_like(phi, dtype=torch.float32)

    v_lut, _, _ = _get_fog_luts(dev)
    return v_lut[phi]


# ---------------------------------------------------------------------------
# Shared Batch Utilities & Pure-FP32 Physics / Respawn / Sensor Helpers
# ---------------------------------------------------------------------------

def sample_inversion_symmetric_blobs(
    rng: random.Random,
    r_min: float,
    r_max: float,
) -> tuple[list[float], list[float]]:
    """Sample 6 inversion-symmetric blob coordinates `(cx[6], cy[6])` consuming exact RNG draws."""
    cxs = [0.0] * POND_N_BLOBS
    cys = [0.0] * POND_N_BLOBS
    for m in range(POND_N_BLOBS_PER_CLASS):
        r_m = rng.uniform(r_min, r_max)
        alpha_m = m * (math.pi / 3.0) + rng.uniform(-POND_INIT_ALPHA_JITTER, POND_INIT_ALPHA_JITTER)
        px = _f32(r_m * math.cos(alpha_m))
        py = _f32(r_m * math.sin(alpha_m))
        if rng.randrange(2) == 0:
            cxs[m] = px
            cys[m] = py
            cxs[m + 3] = -px
            cys[m + 3] = -py
        else:
            cxs[m] = -px
            cys[m] = -py
            cxs[m + 3] = px
            cys[m + 3] = py
    return cxs, cys


def repeat_batch_tensors(batch: Any, n_copies: int) -> Any:
    """Tile all tensor fields of a PondBatch dataclass `n_copies` times along dim 0."""
    nc = int(n_copies)
    if nc <= 0:
        raise ValueError(f"n_copies must be >= 1, got {n_copies}")
    kwargs: dict[str, Any] = {}
    for f in fields(batch):
        val = getattr(batch, f.name)
        if isinstance(val, torch.Tensor):
            reps = (nc,) + (1,) * (val.ndim - 1)
            kwargs[f.name] = val.repeat(*reps).contiguous()
        else:
            kwargs[f.name] = int(val)
    return type(batch)(**kwargs)


def index_select_batch_tensors(batch: Any, idx: torch.Tensor | Sequence[int]) -> Any:
    """Select rows along dim 0 across all tensor fields of a PondBatch dataclass."""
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
        else:
            kwargs[f.name] = int(val)
    return type(batch)(**kwargs)


def permute_port_tensors(
    sens_perm: torch.Tensor,
    inv_mot_perm: torch.Tensor,
    tau_s: torch.Tensor | Sequence[int],
    tau_m: torch.Tensor | Sequence[int],
    *,
    p_sens: int,
    a_ports: int = POND_A_PORTS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute updated `(sens_perm', inv_mot_perm')` for exact `dual_perm == 0.0` verification."""
    dev = sens_perm.device
    b_size = int(sens_perm.shape[0])
    ts = torch.as_tensor(tau_s, dtype=torch.long, device=dev)
    tm = torch.as_tensor(tau_m, dtype=torch.long, device=dev)

    if ts.ndim not in (1, 2) or (ts.ndim == 2 and ts.shape[0] != b_size):
        raise ValueError(f"tau_s must have shape [{p_sens}] or [{b_size}, {p_sens}], got {tuple(ts.shape)}")
    if tm.ndim not in (1, 2) or (tm.ndim == 2 and tm.shape[0] != b_size):
        raise ValueError(f"tau_m must have shape [{a_ports}] or [{b_size}, {a_ports}], got {tuple(tm.shape)}")
    _validate_bijection(ts, p_sens, "tau_s")
    _validate_bijection(tm, a_ports, "tau_m")

    if ts.ndim == 1:
        inv_ts = torch.empty((p_sens,), dtype=torch.long, device=dev)
        inv_ts[ts] = torch.arange(p_sens, dtype=torch.long, device=dev)
        out_sens = sens_perm.index_select(1, inv_ts).contiguous()
    else:
        inv_ts = torch.empty_like(ts)
        ar = torch.arange(p_sens, dtype=torch.long, device=dev).unsqueeze(0).expand(b_size, p_sens)
        inv_ts.scatter_(1, ts, ar)
        out_sens = torch.gather(sens_perm, 1, inv_ts).contiguous()

    tm_i32 = tm.to(dtype=torch.int32)
    imp_l = inv_mot_perm.to(dtype=torch.long)
    if tm.ndim == 1:
        out_mot = tm_i32[imp_l].contiguous()
    else:
        out_mot = torch.gather(tm_i32, 1, imp_l).contiguous()
    return out_sens, out_mot


def compute_odor_and_wall_zones(
    x: torch.Tensor,
    y: torch.Tensor,
    th: torch.Tensor,
    cx: torch.Tensor,
    cy: torch.Tensor,
    E: torch.Tensor,
    *,
    body_mode: int,
    cos_psi_w: torch.Tensor | None = None,
    sin_psi_w: torch.Tensor | None = None,
    v_f: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute sensory Zones 0..2 `(z0, z1, z2)` in exact FP32 summation order."""
    if body_mode == POND_BODY_JELLY:
        assert cos_psi_w is not None and sin_psi_w is not None
        cos_a = cos_psi_w
        sin_a = sin_psi_w
    else:
        cos_a = torch.cos(th)
        sin_a = torch.sin(th)

    sx = torch.stack([cos_a, -cos_a, -sin_a, sin_a], dim=1)
    sy = torch.stack([sin_a, -sin_a, cos_a, -cos_a], dim=1)

    qx = x[:, None] + POND_R_ANT * sx
    qy = y[:, None] + POND_R_ANT * sy
    dx = qx[:, :, None] - cx[:, None, :]
    dy = qy[:, :, None] - cy[:, None, :]
    d2 = dx * dx + dy * dy
    kern = E[:, None, :] * torch.exp(-d2 / POND_TWO_SIGMA_ODOR_SQ_F32)
    o_a = (kern[:, :, 0] + kern[:, :, 1]) + kern[:, :, 2]
    o_b = (kern[:, :, 3] + kern[:, :, 4]) + kern[:, :, 5]
    if v_f is not None:
        vf_col = v_f[:, None]
        z0 = vf_col * torch.tanh(POND_KAPPA_ODOR * o_a)
        z1 = vf_col * torch.tanh(POND_KAPPA_ODOR * o_b)
    else:
        z0 = torch.tanh(POND_KAPPA_ODOR * o_a)
        z1 = torch.tanh(POND_KAPPA_ODOR * o_b)

    sx_safe = torch.where(sx.abs() > POND_RAY_EPS, sx, torch.ones_like(sx))
    sy_safe = torch.where(sy.abs() > POND_RAY_EPS, sy, torch.ones_like(sy))
    dx_ray = torch.where(
        sx > POND_RAY_EPS,
        (1.0 - x[:, None]) / sx_safe,
        torch.where(sx < -POND_RAY_EPS, (1.0 + x[:, None]) / (-sx_safe), POND_RAY_INF),
    )
    dy_ray = torch.where(
        sy > POND_RAY_EPS,
        (1.0 - y[:, None]) / sy_safe,
        torch.where(sy < -POND_RAY_EPS, (1.0 + y[:, None]) / (-sy_safe), POND_RAY_INF),
    )
    d_wall = torch.minimum(dx_ray, dy_ray).clamp_min(0.0)
    z2 = torch.exp(-(d_wall * d_wall) / POND_TWO_SIGMA_WALL_SQ_F32)
    return z0, z1, z2


def step_rigid_body_fp32(
    x: torch.Tensor,
    y: torch.Tensor,
    vx: torch.Tensor,
    vy: torch.Tensor,
    th: torch.Tensor,
    om: torch.Tensor,
    m0: torch.Tensor,
    m1: torch.Tensor,
    m2: torch.Tensor,
    m3: torch.Tensor,
    *,
    body_mode: int,
    cos_th_w: torch.Tensor | None = None,
    sin_th_w: torch.Tensor | None = None,
    check_oob_any: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Advance rigid-body pose/velocity with soft cushion wall & hard bounce in pure FP32."""
    fw_x = -POND_K_WALL * (
        (x - POND_WALL_MARGIN).clamp_min(0.0) - (-POND_WALL_MARGIN - x).clamp_min(0.0)
    )
    fw_y = -POND_K_WALL * (
        (y - POND_WALL_MARGIN).clamp_min(0.0) - (-POND_WALL_MARGIN - y).clamp_min(0.0)
    )

    if body_mode == POND_BODY_JELLY:
        assert cos_th_w is not None and sin_th_w is not None
        f_par = POND_F_MAX * (m0 - m1)
        f_perp = POND_F_MAX * (m2 - m3)
        fx = f_par * cos_th_w - f_perp * sin_th_w
        fy = f_par * sin_th_w + f_perp * cos_th_w
        vx_new = (1.0 - POND_GAMMA_PAR) * vx + fx + fw_x
        vy_new = (1.0 - POND_GAMMA_PAR) * vy + fy + fw_y
        x_new = x + vx_new
        y_new = y + vy_new
        om_new = om
        th_new = th
    else:
        c_th = torch.cos(th)
        s_th = torch.sin(th)
        v_par = vx * c_th + vy * s_th
        v_perp = -vx * s_th + vy * c_th
        f_fwd = POND_F_MAX * (m0 - m1)
        tau_yaw = POND_TAU_MAX * (m2 - m3)
        v_par_p = (1.0 - POND_GAMMA_PAR) * v_par + f_fwd
        v_perp_p = (1.0 - POND_GAMMA_PERP) * v_perp
        vx_new = (v_par_p * c_th - v_perp_p * s_th) + fw_x
        vy_new = (v_par_p * s_th + v_perp_p * c_th) + fw_y
        x_new = x + vx_new
        y_new = y + vy_new
        om_new = (1.0 - POND_GAMMA_OM) * om + tau_yaw
        th_new = _wrap_pi_tensor(th + om_new)

    if check_oob_any:
        abs_x = x_new.abs()
        abs_y = y_new.abs()
        max_xy = torch.maximum(abs_x, abs_y)
        if bool((max_xy > 1.0).any().item()):
            oob_x = abs_x > 1.0
            if bool(oob_x.any().item()):
                x_new = torch.where(oob_x, x_new.sign(), x_new)
                vx_new = torch.where(oob_x, POND_WALL_HARD_BOUNCE * vx_new, vx_new)
                abs_x = x_new.abs()
            oob_y = abs_y > 1.0
            if bool(oob_y.any().item()):
                y_new = torch.where(oob_y, y_new.sign(), y_new)
                vy_new = torch.where(oob_y, POND_WALL_HARD_BOUNCE * vy_new, vy_new)
                abs_y = y_new.abs()
            max_xy = torch.maximum(abs_x, abs_y)
    else:
        oob_x = x_new.abs() > 1.0
        x_new = torch.where(oob_x, x_new.sign(), x_new)
        vx_new = torch.where(oob_x, POND_WALL_HARD_BOUNCE * vx_new, vx_new)
        oob_y = y_new.abs() > 1.0
        y_new = torch.where(oob_y, y_new.sign(), y_new)
        vy_new = torch.where(oob_y, POND_WALL_HARD_BOUNCE * vy_new, vy_new)
        max_xy = torch.maximum(x_new.abs(), y_new.abs())

    return x_new, y_new, vx_new, vy_new, th_new, om_new, max_xy


def compute_feeding_kernel(
    eat_x: torch.Tensor,
    eat_y: torch.Tensor,
    cx: torch.Tensor,
    cy: torch.Tensor,
    E: torch.Tensor,
) -> torch.Tensor:
    """Evaluate C^1 compactly supported quartic eating kernel `R_m` at `(eat_x, eat_y)`."""
    dx_b = eat_x[:, None] - cx
    dy_b = eat_y[:, None] - cy
    d2_b = dx_b * dx_b + dy_b * dy_b
    q_b = (1.0 - d2_b / POND_R_EAT_SQ_F32).clamp_min(0.0)
    return E * (q_b * q_b)


def respawn_depleted_blobs_fp32(
    depleted_mask: torch.Tensor,
    eat_x: torch.Tensor,
    eat_y: torch.Tensor,
    *,
    cx: torch.Tensor,
    cy: torch.Tensor,
    E: torch.Tensor,
    grow_mask: torch.Tensor,
    rng_cnt: torch.Tensor,
    world_seed: torch.Tensor,
    resp_cnt: torch.Tensor,
) -> None:
    """Exact sequential SplitMix32 16-candidate respawn for depleted `(b, m)` blobs."""
    b_indices = torch.nonzero(depleted_mask.any(dim=1), as_tuple=False).reshape(-1).tolist()
    if not b_indices:
        return

    dev = cx.device
    dep_cpu = depleted_mask[b_indices].detach().cpu().tolist()
    px_cpu = eat_x[b_indices].detach().cpu().tolist()
    py_cpu = eat_y[b_indices].detach().cpu().tolist()
    cx_cpu = cx[b_indices].detach().cpu().tolist()
    cy_cpu = cy[b_indices].detach().cpu().tolist()
    e_cpu = E[b_indices].detach().cpu().tolist()
    gm_cpu = grow_mask[b_indices].detach().cpu().tolist()
    rc_cpu = rng_cnt[b_indices].detach().cpu().tolist()
    ws_cpu = world_seed[b_indices].detach().cpu().tolist()
    resp_add = [0.0] * len(b_indices)

    f_m074 = _f32(-0.74)
    f_148 = _f32(1.48)
    f_075 = _f32(POND_RESPAWN_BODY_DIST)
    f_036 = _f32(POND_RESPAWN_BLOB_DIST)
    f_emin = _f32(POND_E_MIN)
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

        for m in range(POND_N_BLOBS):
            if not dep_cpu[loc_i][m]:
                continue
            resp_add[loc_i] += 1.0
            best_x = f_m074
            best_y = f_m074
            best_margin = f_ninf
            chosen_x = f_m074
            chosen_y = f_m074
            found = False

            for cand in range(POND_RESPAWN_CANDS):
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
                for j in range(POND_N_BLOBS):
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
    cx[idx_t] = torch.tensor(cx_cpu, dtype=torch.float32, device=dev)
    cy[idx_t] = torch.tensor(cy_cpu, dtype=torch.float32, device=dev)
    E[idx_t] = torch.tensor(e_cpu, dtype=torch.float32, device=dev)
    grow_mask[idx_t] = torch.tensor(gm_cpu, dtype=torch.int32, device=dev)
    rng_cnt[idx_t] = torch.tensor(rc_cpu, dtype=torch.int32, device=dev)
    resp_cnt[idx_t] = resp_cnt[idx_t] + torch.tensor(resp_add, dtype=torch.float32, device=dev)


def update_blobs_and_respawn(
    R_m: torch.Tensor,
    eat_x: torch.Tensor,
    eat_y: torch.Tensor,
    *,
    cx: torch.Tensor,
    cy: torch.Tensor,
    E: torch.Tensor,
    grow_mask: torch.Tensor,
    rng_cnt: torch.Tensor,
    world_seed: torch.Tensor,
    resp_cnt: torch.Tensor,
    blob_bit_masks: torch.Tensor,
    fast_grow_check: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply blob growth/depletion and SplitMix32 remote respawn, returning `(E_new, grow_mask_new)`."""
    e_mature = E - POND_KAPPA_EAT * R_m
    if (not fast_grow_check) or bool(grow_mask.any().item()):
        is_growing = (grow_mask[:, None] & blob_bit_masks) != 0
        e_grow = (E + POND_GROW_STEP).clamp_max(1.0)
        done_grow = is_growing & (e_grow >= 1.0)
        if fast_grow_check:
            if bool(done_grow.any().item()):
                clear_bits = (done_grow.to(dtype=torch.int32) * blob_bit_masks).sum(dim=1, dtype=torch.int32)
                grow_mask = grow_mask & (~clear_bits)
        else:
            clear_bits = (done_grow.to(dtype=torch.int32) * blob_bit_masks).sum(dim=1, dtype=torch.int32)
            grow_mask = grow_mask & (~clear_bits)
        depleted = (~is_growing) & (e_mature < POND_E_MIN)
        E_out = torch.where(is_growing, e_grow, e_mature)
    else:
        depleted = e_mature < POND_E_MIN
        E_out = e_mature

    if bool(depleted.any().item()):
        respawn_depleted_blobs_fp32(
            depleted,
            eat_x,
            eat_y,
            cx=cx,
            cy=cy,
            E=E_out,
            grow_mask=grow_mask,
            rng_cnt=rng_cnt,
            world_seed=world_seed,
            resp_cnt=resp_cnt,
        )
    return E_out, grow_mask


def commands_to_mlog_common(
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


def mlog_to_mphys(m_log: torch.Tensor, inv_mot_perm_l: torch.Tensor) -> torch.Tensor:
    """Invert canonical logical motor permutation so `gather(m_phys, inv_mot_perm) == m_log`."""
    m_phys = torch.empty_like(m_log)
    m_phys.scatter_(1, inv_mot_perm_l, m_log)
    return m_phys


# ---------------------------------------------------------------------------
# Public CUDA `__device__` Math Helpers (Shared by V5 & V5.1 Warp-25 Snippets)
# ---------------------------------------------------------------------------

EVO_CUDA_MATH_HELPERS_CU: str = r"""
__device__ __forceinline__ float evo_splitmix32_next(unsigned int world_seed, unsigned int& rng_cnt) {
    unsigned int c = rng_cnt;
    rng_cnt = c + 1u;
    unsigned int z = world_seed * 0x9E3779B9u + c * 0x7F4A7C15u;
    z = (z ^ (z >> 16)) * 0x85EBCA6Bu;
    z = (z ^ (z >> 13)) * 0xC2B2AE35u;
    z = z ^ (z >> 16);
    return (float)(z >> 8) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ void evo_sincos_pi(float x, float& s_out, float& c_out) {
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

__device__ __forceinline__ float evo_cos_pi(float x) {
    float s_unused, c_out;
    evo_sincos_pi(x, s_unused, c_out);
    return c_out;
}
"""

EVO_CUDA_POND_SHARED_CU: str = EVO_CUDA_MATH_HELPERS_CU + r"""
template <bool ApplyVf, typename SmemT>
__device__ __forceinline__ void evo_pond_eval_zone02_warp(
    int lane,
    float px,
    float py,
    float ca,
    float sa,
    float vf,
    const SmemT& sp,
    float* s_xraw
) {
    float term = 0.0f;
    int q_o = lane / 6;
    int m_o = lane - q_o * 6;
    if (lane < 24) {
        float sx = (q_o == 0) ? ca : ((q_o == 1) ? -ca : ((q_o == 2) ? -sa : sa));
        float sy = (q_o == 0) ? sa : ((q_o == 1) ? -sa : ((q_o == 2) ? ca : -ca));
        float qx = px + 0.18f * sx;
        float qy = py + 0.18f * sy;
        float dx = qx - sp.cx[m_o];
        float dy = qy - sp.cy[m_o];
        float d2 = dx * dx + dy * dy;
        term = sp.E[m_o] * expf(-d2 / 0.605f);
    }
    float t1 = __shfl_down_sync(0xFFFFFFFFu, term, 1);
    float t2 = __shfl_down_sync(0xFFFFFFFFu, term, 2);
    if (lane < 24 && (m_o == 0 || m_o == 3)) {
        float o_sum = (term + t1) + t2;
        int dst_q = (m_o == 0) ? q_o : (4 + q_o);
        float od = tanhf(0.60f * o_sum);
        s_xraw[dst_q] = ApplyVf ? (vf * od) : od;
    }

    if (lane >= 24 && lane < 28) {
        int q_w = lane - 24;
        float sx = (q_w == 0) ? ca : ((q_w == 1) ? -ca : ((q_w == 2) ? -sa : sa));
        float sy = (q_w == 0) ? sa : ((q_w == 1) ? -sa : ((q_w == 2) ? ca : -ca));
        float dx_w = 1e9f;
        if (sx > 1e-6f) dx_w = (1.0f - px) / sx;
        else if (sx < -1e-6f) dx_w = (1.0f + px) / (-sx);
        float dy_w = 1e9f;
        if (sy > 1e-6f) dy_w = (1.0f - py) / sy;
        else if (sy < -1e-6f) dy_w = (1.0f + py) / (-sy);
        float d_wall = fmaxf(0.0f, fminf(dx_w, dy_w));
        s_xraw[8 + q_w] = expf(-(d_wall * d_wall) * 8.0f);
    }
}

template <typename SmemT>
__device__ __forceinline__ void evo_pond_deplete_respawn_warp(
    int lane,
    SmemT& sp,
    const float* s_xraw
) {
    bool is_blob = (lane < N_BLOBS);
    bool is_grow = false;
    bool need_resp = false;
    bool grow_done = false;
    float e_upd = 0.0f;
    if (is_blob) {
        unsigned int bit = 1u << lane;
        is_grow = (sp.grow_mask & bit) != 0u;
        if (is_grow) {
            float e_n = sp.E[lane] + 0.05f;
            if (e_n >= 1.0f) {
                e_upd = 1.0f;
                grow_done = true;
            } else {
                e_upd = e_n;
            }
        } else {
            float e_n = sp.E[lane] - 0.030f * s_xraw[lane];
            if (e_n < 0.15f) {
                need_resp = true;
            } else {
                e_upd = e_n;
            }
        }
    }
    unsigned int resp_mask = __ballot_sync(0xFFFFFFFFu, is_blob && need_resp);
    unsigned int clear_grow_mask = __ballot_sync(0xFFFFFFFFu, is_blob && grow_done);

    if (resp_mask == 0u) {
        if (is_blob) {
            sp.E[lane] = e_upd;
        }
        if (lane == 0 && clear_grow_mask != 0u) {
            sp.grow_mask &= ~clear_grow_mask;
        }
    } else if (lane == 0) {
        float ex = sp.eat_x_cur;
        float ey = sp.eat_y_cur;
        for (int m = 0; m < N_BLOBS; ++m) {
            unsigned int bit = 1u << m;
            if (sp.grow_mask & bit) {
                float e_new = sp.E[m] + 0.05f;
                if (e_new >= 1.0f) {
                    sp.E[m] = 1.0f;
                    sp.grow_mask &= ~bit;
                } else {
                    sp.E[m] = e_new;
                }
            } else {
                float e_new = sp.E[m] - 0.030f * s_xraw[m];
                if (e_new < 0.15f) {
                    sp.resp_cnt += 1;
                    float best_x = 0.0f;
                    float best_y = 0.0f;
                    float best_margin = -1e9f;
                    for (int cand = 0; cand < 16; ++cand) {
                        float ux = evo_splitmix32_next(sp.world_seed, sp.rng_cnt);
                        float uy = evo_splitmix32_next(sp.world_seed, sp.rng_cnt);
                        float cx_c = -0.74f + 1.48f * ux;
                        float cy_c = -0.74f + 1.48f * uy;
                        float dx_s = cx_c - ex;
                        float dy_s = cy_c - ey;
                        float d_self = sqrtf(dx_s * dx_s + dy_s * dy_s);
                        float min_other = 1e9f;
                        for (int o = 0; o < N_BLOBS; ++o) {
                            if (o == m) continue;
                            float dx_o = cx_c - sp.cx[o];
                            float dy_o = cy_c - sp.cy[o];
                            float d_o = sqrtf(dx_o * dx_o + dy_o * dy_o);
                            if (d_o < min_other) min_other = d_o;
                        }
                        if (d_self >= 0.75f && min_other >= 0.36f) {
                            best_x = cx_c;
                            best_y = cy_c;
                            break;
                        }
                        float margin = fminf(d_self - 0.75f, min_other - 0.36f);
                        if (cand == 0 || margin > best_margin) {
                            best_margin = margin;
                            best_x = cx_c;
                            best_y = cy_c;
                        }
                    }
                    sp.cx[m] = best_x;
                    sp.cy[m] = best_y;
                    sp.E[m] = 0.15f;
                    sp.grow_mask |= bit;
                } else {
                    sp.E[m] = e_new;
                }
            }
        }
    }
    __syncwarp(0xFFFFFFFFu);
}
"""


__all__ = [
    "_F32_STRUCT",
    "_PI_F32",
    "_TWO_PI_F32",
    "_SPLITMIX_INV_2P24",
    "POND_BODY_JELLY",
    "POND_BODY_FISH",
    "POND_BODY_NAMES",
    "POND_BODY_MAP",
    "POND_ACT_BITANH",
    "POND_ACT_POSTANH",
    "POND_ACT_LIF",
    "POND_A_PORTS",
    "POND_N_BLOBS",
    "POND_N_BLOBS_PER_CLASS",
    "POND_T_TOTAL",
    "POND_SEASON_LEN",
    "POND_FOG_PERIOD",
    "POND_R_MOUTH_FISH",
    "POND_R_EAT",
    "POND_KAPPA_EAT",
    "POND_E_MIN",
    "POND_GROW_STEP",
    "POND_F_MAX",
    "POND_TAU_MAX",
    "POND_GAMMA_PAR",
    "POND_GAMMA_PERP",
    "POND_GAMMA_OM",
    "POND_WALL_MARGIN",
    "POND_K_WALL",
    "POND_R_ANT",
    "POND_SIGMA_ODOR",
    "POND_KAPPA_ODOR",
    "POND_SIGMA_WALL",
    "POND_BLOB_BOUND",
    "POND_INIT_ALPHA_JITTER",
    "POND_RESPAWN_CANDS",
    "POND_RESPAWN_BODY_DIST",
    "POND_RESPAWN_BLOB_DIST",
    "POND_WALL_HARD_BOUNCE",
    "POND_RAY_EPS",
    "POND_RAY_INF",
    "POND_FOG_CLEAR_END",
    "POND_FOG_IN_END",
    "POND_FOG_DARK_END",
    "POND_FOG_PHI_MAX",
    "POND_SEASON_TRANS_HALF",
    "POND_S2_SEG_LENS",
    "POND_R_EAT_SQ_F32",
    "POND_TWO_SIGMA_ODOR_SQ_F32",
    "POND_TWO_SIGMA_WALL_SQ_F32",
    "POND_EVAL_WORLD_SEEDS",
    "POND_VAL_DEV_SEEDS",
    "_V35_ACCUM_KEYS",
    "_SEASON01_LUT_PY",
    "_f32",
    "_u32_to_i32",
    "_wrap_pi_tensor",
    "_validate_bijection",
    "_get_fog_luts",
    "_build_s2_bounds",
    "balanced_polarities",
    "normalize_polarities",
    "normalize_pond_body_mode",
    "splitmix32_hash_u32",
    "splitmix32_step_u32",
    "splitmix32_step_batch_u32",
    "u_season_at",
    "v_fog_at",
    "sample_inversion_symmetric_blobs",
    "repeat_batch_tensors",
    "index_select_batch_tensors",
    "permute_port_tensors",
    "compute_odor_and_wall_zones",
    "step_rigid_body_fp32",
    "compute_feeding_kernel",
    "respawn_depleted_blobs_fp32",
    "update_blobs_and_respawn",
    "commands_to_mlog_common",
    "mlog_to_mphys",
    "EVO_CUDA_MATH_HELPERS_CU",
    "EVO_CUDA_POND_SHARED_CU",
]
