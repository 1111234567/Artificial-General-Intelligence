"""Standalone bit-exact IEEE-754 FP32 PondWorld-V5.2 (`pond_satiety`) for T5.

Zero imports from `experiments.*` so `thetrybe_lab` stays completely self-contained.
Matches the locked PondWorld-V5.2 (fish-only) physics, 2-variable satiety/health
physiology (`s` + `H`), 1800-tick cosine polarity flips, Zone 0..4 sensory layout
(including honest instantaneous Zone-4 good/bad eating feedback), SplitMix32
16-candidate respawn, and Warp-physics CUDA code snippet.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
import math
import random
import struct
from typing import Any, Callable, Sequence

import torch


# ---------------------------------------------------------------------------
# Pure-FP32 Scalars & Locked PondWorld-V5.2 Constants
# ---------------------------------------------------------------------------

_F32_STRUCT = struct.Struct("<f")


def _f32(x: float) -> float:
    """Round Python scalar to exact IEEE-754 binary32 precision."""
    return _F32_STRUCT.unpack(_F32_STRUCT.pack(float(x)))[0]


def _u32_to_i32(val: int) -> int:
    """Reinterpret unsigned 32-bit integer bits as signed int32."""
    u = int(val) & 0xFFFFFFFF
    return u - 0x100000000 if u >= 0x80000000 else u


_PI_F32: float = _f32(math.pi)
_TWO_PI_F32: float = _f32(2.0 * math.pi)
_SPLITMIX_INV_2P24: float = 1.0 / 16777216.0  # Exact 2^-24 in IEEE-754 FP32

T5_WORLD_ID: str = "pond_satiety"
T5_BODY_FISH: int = 1
T5_P_SENS: int = 20
T5_A_PORTS: int = 4
T5_N_BLOBS: int = 6
T5_N_BLOBS_PER_CLASS: int = 3
T5_T_TOTAL: int = 7200
T5_FLIP_PERIOD: int = 1800
T5_FLIP_CYCLE: int = 3600
T5_FLIP_HALF: int = 15
T5_ZERO_H_PERIOD: int = 600

T5_R_MOUTH_FISH: float = 0.14
T5_R_EAT: float = 0.48
T5_KAPPA_EAT: float = 0.030
T5_E_MIN: float = 0.15
T5_GROW_STEP: float = 0.05
T5_F_MAX: float = 0.0080
T5_TAU_MAX: float = 0.055
T5_GAMMA_PAR: float = 0.12
T5_GAMMA_PERP: float = 0.48
T5_GAMMA_OM: float = 0.25
T5_WALL_MARGIN: float = 0.85
T5_K_WALL: float = 0.25
T5_R_ANT: float = 0.18
T5_SIGMA_ODOR: float = 0.55
T5_KAPPA_ODOR: float = 0.60
T5_SIGMA_WALL: float = 0.25

T5_BLOB_BOUND: float = 0.74
T5_INIT_R_MIN: float = 0.64
T5_INIT_R_MAX: float = 0.74
T5_INIT_ALPHA_JITTER: float = 0.18
T5_RESPAWN_CANDS: int = 16
T5_RESPAWN_BODY_DIST: float = 0.75
T5_RESPAWN_BLOB_DIST: float = 0.36
T5_WALL_HARD_BOUNCE: float = -0.5
T5_RAY_EPS: float = 1e-6
T5_RAY_INF: float = 1e9

T5_R_EAT_SQ_F32: float = 0.2304
T5_TWO_SIGMA_ODOR_SQ_F32: float = 0.605
T5_TWO_SIGMA_WALL_SQ_F32: float = 0.125

# Exact 2-variable physiological constants
T5_S_INIT: float = 0.35
T5_DELTA_BMR: float = 0.0025
T5_C_EFF_SAT: float = 0.0008
T5_ALPHA_EAT: float = 0.018
T5_S_OPT: float = 0.50
T5_K_LO: float = 10.0
T5_K_HI: float = 6.5
T5_C_POIS: float = 4.0
T5_H_SCALE: float = 0.10
T5_K_INTERO: float = 5.0
T5_S_BAND_LO: float = 0.50 - math.sqrt(1.0 / 10.0)
T5_S_BAND_HI: float = 0.50 + math.sqrt(1.0 / 6.5)

_S_BAND_LO_F32: float = _f32(T5_S_BAND_LO)
_S_BAND_HI_F32: float = _f32(T5_S_BAND_HI)

EVAL_WORLD_SEEDS: tuple[int, ...] = tuple(range(5201, 5221))
VAL_DEV_SEEDS: tuple[int, ...] = tuple(range(10000, 10020))

T5_REF_CONTROLLERS: tuple[str, ...] = (
    "still",
    "blind_rand",
    "chase_any",
    "chase_food_no_stop",
    "oracle_cap85",
    "oracle_satiety",
)
T5_ACTUATORS: tuple[str, ...] = ("postanh", "lif")

T5_ACCUM_KEYS: tuple[str, ...] = (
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

T5_CUDA_ACC_KEYS: tuple[str, ...] = T5_ACCUM_KEYS + (
    "s",
    "last_good",
    "last_bad",
)

# Unified surgical ablation flags (shared across Python, T5 brain, and NVRTC CUDA kernel)
T5_ABL_NO_PLAST: int = 1 << 0
T5_ABL_FREEZE_MID_PLAST: int = 1 << 1
T5_ABL_OMIT_SENS: int = 1 << 2
T5_ABL_OMIT_SATIETY: int = 1 << 3
T5_ABL_OMIT_CTX: int = T5_ABL_OMIT_SATIETY
T5_ABL_ZERO_H_MID: int = 1 << 4
T5_ABL_INHIB: int = 1 << 5
T5_ABL_OMIT_INTERO: int = 1 << 6
T5_ABL_OMIT_BODY: int = 1 << 7
T5_ABL_FROZEN_FIELD: int = 1 << 8
T5_ABL_NO_DIFFUSION: int = 1 << 9
T5_ABL_GLOBAL_MEAN_ONLY: int = 1 << 10
T5_ABL_NO_CH0: int = 1 << 11
T5_ABL_NO_CH1: int = 1 << 12

T5_ABLATE_FLAGS: dict[str, int] = {
    "no_plast": T5_ABL_NO_PLAST,
    "freeze_mid_plast": T5_ABL_FREEZE_MID_PLAST,
    "omit_sens": T5_ABL_OMIT_SENS,
    "omit_satiety": T5_ABL_OMIT_SATIETY,
    "omit_ctx": T5_ABL_OMIT_CTX,
    "zero_h_mid": T5_ABL_ZERO_H_MID,
    "ablate_inhib": T5_ABL_INHIB,
    "omit_intero": T5_ABL_OMIT_INTERO,
    "omit_body": T5_ABL_OMIT_BODY,
    "frozen_field": T5_ABL_FROZEN_FIELD,
    "no_diffusion": T5_ABL_NO_DIFFUSION,
    "global_mean_only": T5_ABL_GLOBAL_MEAN_ONLY,
    "no_ch0": T5_ABL_NO_CH0,
    "no_ch1": T5_ABL_NO_CH1,
}

T5_CONST_TENSOR_NAMES: tuple[str, ...] = (
    "s0_val",
    "world_seed",
    "inv_mot_perm",
    "sens_perm",
)


# ---------------------------------------------------------------------------
# Bit-Exact Helper Functions
# ---------------------------------------------------------------------------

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


def normalize_polarities(polarities: Sequence[float] | torch.Tensor | None, b_size: int) -> list[float]:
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


def _u_flip_v52_scalar(t: int) -> float:
    """Evaluate exact FP32 `u_flip_v52(t)` with symmetric 30-tick cosines at `1800, 3600, 5400, 7200, ...`."""
    ti = int(t)
    if ti < T5_FLIP_HALF:
        return 1.0
    tm = ti % T5_FLIP_CYCLE
    if tm < T5_FLIP_HALF:
        return _f32(-math.cos(math.pi * (float(tm + T5_FLIP_HALF) + 0.5) / float(2 * T5_FLIP_HALF)))
    if tm < T5_FLIP_PERIOD - T5_FLIP_HALF:
        return 1.0
    if tm < T5_FLIP_PERIOD + T5_FLIP_HALF:
        return _f32(math.cos(math.pi * (float(tm - (T5_FLIP_PERIOD - T5_FLIP_HALF)) + 0.5) / float(2 * T5_FLIP_HALF)))
    if tm < T5_FLIP_CYCLE - T5_FLIP_HALF:
        return -1.0
    return _f32(-math.cos(math.pi * (float(tm - (T5_FLIP_CYCLE - T5_FLIP_HALF)) + 0.5) / float(2 * T5_FLIP_HALF)))


def _build_u_flip_luts() -> tuple[list[float], list[float]]:
    lut_7200 = [_u_flip_v52_scalar(t) for t in range(T5_T_TOTAL)]
    lut_cycle = [_u_flip_v52_scalar(t + T5_FLIP_CYCLE) for t in range(T5_FLIP_CYCLE)]
    return lut_7200, lut_cycle


_U_FLIP_LUT_PY, _U_FLIP_CYCLE_LUT_PY = _build_u_flip_luts()


def u_flip_v52(t: int | torch.Tensor) -> float | torch.Tensor:
    """Continuous multi-flip waveform (1800-tick flips, symmetric 30-tick cosine at `1800*k`)."""
    if isinstance(t, torch.Tensor):
        t_i = t.to(dtype=torch.int64)
        tm = torch.remainder(t_i, T5_FLIP_CYCLE)
        out = torch.ones(t_i.shape, dtype=torch.float32, device=t.device)
        m_wrap_hi = (t_i >= T5_FLIP_HALF) & (tm < T5_FLIP_HALF)
        if bool(m_wrap_hi.any().item()):
            ang = (_PI_F32 * ((tm[m_wrap_hi] + T5_FLIP_HALF).to(dtype=torch.float32) + 0.5)) / 30.0
            out[m_wrap_hi] = -torch.cos(ang)
        m_down = (tm >= (T5_FLIP_PERIOD - T5_FLIP_HALF)) & (tm < (T5_FLIP_PERIOD + T5_FLIP_HALF))
        if bool(m_down.any().item()):
            ang = (_PI_F32 * ((tm[m_down] - (T5_FLIP_PERIOD - T5_FLIP_HALF)).to(dtype=torch.float32) + 0.5)) / 30.0
            out[m_down] = torch.cos(ang)
        m_neg = (tm >= (T5_FLIP_PERIOD + T5_FLIP_HALF)) & (tm < (T5_FLIP_CYCLE - T5_FLIP_HALF))
        out = torch.where(m_neg, torch.full_like(out, -1.0), out)
        m_up = tm >= (T5_FLIP_CYCLE - T5_FLIP_HALF)
        if bool(m_up.any().item()):
            ang = (_PI_F32 * ((tm[m_up] - (T5_FLIP_CYCLE - T5_FLIP_HALF)).to(dtype=torch.float32) + 0.5)) / 30.0
            out[m_up] = -torch.cos(ang)
        return out

    ti = int(t)
    if ti < T5_T_TOTAL:
        return float(_U_FLIP_LUT_PY[ti]) if ti >= 0 else _u_flip_v52_scalar(ti)
    return float(_U_FLIP_CYCLE_LUT_PY[ti % T5_FLIP_CYCLE])


def f_sat_v52(sv: float | torch.Tensor, ovf: float | torch.Tensor = 0.0) -> float | torch.Tensor:
    """Smooth unimodal health rate `1 - k(s)(s - 0.5)^2 - K_HI * ovf` peaking at `s = 0.50`."""
    if isinstance(sv, torch.Tensor) or isinstance(ovf, torch.Tensor):
        sv_t = sv if isinstance(sv, torch.Tensor) else torch.as_tensor(sv, dtype=torch.float32, device=ovf.device)
        diff = sv_t - T5_S_OPT
        k_side = torch.where(sv_t <= T5_S_OPT, T5_K_LO, T5_K_HI)
        return (1.0 - k_side * (diff * diff)) - T5_K_HI * ovf
    sv_f = float(sv)
    diff_f = sv_f - T5_S_OPT
    k_f = T5_K_LO if sv_f <= T5_S_OPT else T5_K_HI
    return (1.0 - k_f * (diff_f * diff_f)) - T5_K_HI * float(ovf)


def sample_inversion_symmetric_blobs(
    rng: random.Random,
    r_min: float,
    r_max: float,
) -> tuple[list[float], list[float]]:
    """Sample 6 inversion-symmetric blob coordinates `(cx[6], cy[6])`."""
    cxs = [0.0] * T5_N_BLOBS
    cys = [0.0] * T5_N_BLOBS
    for m in range(T5_N_BLOBS_PER_CLASS):
        r_m = rng.uniform(r_min, r_max)
        alpha_m = m * (math.pi / 3.0) + rng.uniform(-T5_INIT_ALPHA_JITTER, T5_INIT_ALPHA_JITTER)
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


def permute_port_tensors(
    sens_perm: torch.Tensor,
    inv_mot_perm: torch.Tensor,
    tau_s: torch.Tensor | Sequence[int],
    tau_m: torch.Tensor | Sequence[int],
    *,
    p_sens: int = T5_P_SENS,
    a_ports: int = T5_A_PORTS,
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute sensory Zones 0..2 `(z0, z1, z2)` for fish body in exact FP32 summation order."""
    cos_a = torch.cos(th)
    sin_a = torch.sin(th)
    sx = torch.stack([cos_a, -cos_a, -sin_a, sin_a], dim=1)
    sy = torch.stack([sin_a, -sin_a, cos_a, -cos_a], dim=1)

    qx = x[:, None] + T5_R_ANT * sx
    qy = y[:, None] + T5_R_ANT * sy
    dx = qx[:, :, None] - cx[:, None, :]
    dy = qy[:, :, None] - cy[:, None, :]
    d2 = dx * dx + dy * dy
    kern = E[:, None, :] * torch.exp(-d2 / T5_TWO_SIGMA_ODOR_SQ_F32)
    o_a = (kern[:, :, 0] + kern[:, :, 1]) + kern[:, :, 2]
    o_b = (kern[:, :, 3] + kern[:, :, 4]) + kern[:, :, 5]
    z0 = torch.tanh(T5_KAPPA_ODOR * o_a)
    z1 = torch.tanh(T5_KAPPA_ODOR * o_b)

    sx_safe = torch.where(sx.abs() > T5_RAY_EPS, sx, torch.ones_like(sx))
    sy_safe = torch.where(sy.abs() > T5_RAY_EPS, sy, torch.ones_like(sy))
    dx_ray = torch.where(
        sx > T5_RAY_EPS,
        (1.0 - x[:, None]) / sx_safe,
        torch.where(sx < -T5_RAY_EPS, (1.0 + x[:, None]) / (-sx_safe), T5_RAY_INF),
    )
    dy_ray = torch.where(
        sy > T5_RAY_EPS,
        (1.0 - y[:, None]) / sy_safe,
        torch.where(sy < -T5_RAY_EPS, (1.0 + y[:, None]) / (-sy_safe), T5_RAY_INF),
    )
    d_wall = torch.minimum(dx_ray, dy_ray).clamp_min(0.0)
    z2 = torch.exp(-(d_wall * d_wall) / T5_TWO_SIGMA_WALL_SQ_F32)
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Advance rigid-body fish pose/velocity with soft cushion wall & hard bounce in pure FP32."""
    fw_x = -T5_K_WALL * (
        (x - T5_WALL_MARGIN).clamp_min(0.0) - (-T5_WALL_MARGIN - x).clamp_min(0.0)
    )
    fw_y = -T5_K_WALL * (
        (y - T5_WALL_MARGIN).clamp_min(0.0) - (-T5_WALL_MARGIN - y).clamp_min(0.0)
    )

    c_th = torch.cos(th)
    s_th = torch.sin(th)
    v_par = vx * c_th + vy * s_th
    v_perp = -vx * s_th + vy * c_th
    f_fwd = T5_F_MAX * (m0 - m1)
    tau_yaw = T5_TAU_MAX * (m2 - m3)
    v_par_p = (1.0 - T5_GAMMA_PAR) * v_par + f_fwd
    v_perp_p = (1.0 - T5_GAMMA_PERP) * v_perp
    vx_new = (v_par_p * c_th - v_perp_p * s_th) + fw_x
    vy_new = (v_par_p * s_th + v_perp_p * c_th) + fw_y
    x_new = x + vx_new
    y_new = y + vy_new
    om_new = (1.0 - T5_GAMMA_OM) * om + tau_yaw
    th_new = _wrap_pi_tensor(th + om_new)

    oob_x = x_new.abs() > 1.0
    x_new = torch.where(oob_x, x_new.sign(), x_new)
    vx_new = torch.where(oob_x, T5_WALL_HARD_BOUNCE * vx_new, vx_new)
    oob_y = y_new.abs() > 1.0
    y_new = torch.where(oob_y, y_new.sign(), y_new)
    vy_new = torch.where(oob_y, T5_WALL_HARD_BOUNCE * vy_new, vy_new)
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
    q_b = (1.0 - d2_b / T5_R_EAT_SQ_F32).clamp_min(0.0)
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
    f_075 = _f32(T5_RESPAWN_BODY_DIST)
    f_036 = _f32(T5_RESPAWN_BLOB_DIST)
    f_emin = _f32(T5_E_MIN)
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

        for m in range(T5_N_BLOBS):
            if not dep_cpu[loc_i][m]:
                continue
            resp_add[loc_i] += 1.0
            best_x = f_m074
            best_y = f_m074
            best_margin = f_ninf
            chosen_x = f_m074
            chosen_y = f_m074
            found = False

            for cand in range(T5_RESPAWN_CANDS):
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
                for j in range(T5_N_BLOBS):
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
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply blob growth/depletion and SplitMix32 remote respawn, returning `(E_new, grow_mask_new)`."""
    e_mature = E - T5_KAPPA_EAT * R_m
    is_growing = (grow_mask[:, None] & blob_bit_masks) != 0
    e_grow = (E + T5_GROW_STEP).clamp_max(1.0)
    done_grow = is_growing & (e_grow >= 1.0)
    clear_bits = (done_grow.to(dtype=torch.int32) * blob_bit_masks).sum(dim=1, dtype=torch.int32)
    grow_mask = grow_mask & (~clear_bits)
    depleted = (~is_growing) & (e_mature < T5_E_MIN)
    E_out = torch.where(is_growing, e_grow, e_mature)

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


# ---------------------------------------------------------------------------
# PondSatietyBatch & Deterministic Builders
# ---------------------------------------------------------------------------

@dataclass
class PondSatietyBatch:
    """Contiguous GPU/CPU batch descriptor for `B` independent `PondSatietyWorld` instances."""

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
    world_id: str = T5_WORLD_ID

    @property
    def batch_size(self) -> int:
        return int(self.s0_val.shape[0])

    @property
    def device(self) -> torch.device:
        return self.s0_val.device

    def to(self, device: torch.device | str) -> "PondSatietyBatch":
        dev = torch.device(device)
        return PondSatietyBatch(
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

    def clone(self) -> "PondSatietyBatch":
        return PondSatietyBatch(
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


def build_pond_satiety_batch(
    seeds: Sequence[int] | int,
    *,
    total_ticks: int = T5_T_TOTAL,
    polarities: Sequence[float] | torch.Tensor | None = None,
    device: torch.device | str = "cpu",
) -> PondSatietyBatch:
    """Deterministically build a fish-only `PondSatietyBatch` for the given world `seeds`."""
    seed_list = [int(seeds)] if isinstance(seeds, int) else [int(s) for s in seeds]
    b_size = len(seed_list)
    if b_size == 0:
        raise ValueError("seeds must be non-empty")
    tot = int(total_ticks)
    if tot <= 0:
        raise ValueError(f"total_ticks must be > 0, got {total_ticks}")

    pol_list = normalize_polarities(polarities, b_size)
    init_cx = torch.zeros((b_size, T5_N_BLOBS), dtype=torch.float32)
    init_cy = torch.zeros((b_size, T5_N_BLOBS), dtype=torch.float32)
    init_E = torch.ones((b_size, T5_N_BLOBS), dtype=torch.float32)
    init_theta = torch.zeros((b_size,), dtype=torch.float32)
    s0_val = torch.tensor(pol_list, dtype=torch.float32)
    world_seed = torch.zeros((b_size,), dtype=torch.int32)
    inv_mot_perm = torch.arange(T5_A_PORTS, dtype=torch.int32).unsqueeze(0).expand(b_size, T5_A_PORTS).clone()
    sens_perm = torch.arange(T5_P_SENS, dtype=torch.int32).unsqueeze(0).expand(b_size, T5_P_SENS).clone()

    for b, sd in enumerate(seed_list):
        rng = random.Random(((sd * 0x9E3779B1 + 0x517CC1B7) & 0xFFFFFFFFFFFFFFFF))
        cxs, cys = sample_inversion_symmetric_blobs(rng, T5_INIT_R_MIN, T5_INIT_R_MAX)
        for m in range(T5_N_BLOBS):
            init_cx[b, m] = cxs[m]
            init_cy[b, m] = cys[m]
        init_theta[b] = _f32(rng.uniform(-math.pi, math.pi))
        ws_u32 = ((sd * 0x9E3779B1 + 0x6D2B79F5) & 0xFFFFFFFF)
        if ws_u32 == 0:
            ws_u32 = 0x6D2B79F5
        world_seed[b] = _u32_to_i32(ws_u32)

    batch = PondSatietyBatch(
        body_mode=T5_BODY_FISH,
        total_ticks=tot,
        init_cx=init_cx,
        init_cy=init_cy,
        init_E=init_E,
        init_theta=init_theta,
        s0_val=s0_val,
        world_seed=world_seed,
        inv_mot_perm=inv_mot_perm,
        sens_perm=sens_perm,
        world_id=T5_WORLD_ID,
    )
    return batch.to(device)


def repeat_pond_satiety_batch(batch: PondSatietyBatch, n_copies: int) -> PondSatietyBatch:
    """Tile a `W`-world `PondSatietyBatch` `n_copies` times along dim 0."""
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
    return PondSatietyBatch(**kwargs)


def index_select_pond_satiety_batch(batch: PondSatietyBatch, idx: torch.Tensor | Sequence[int]) -> PondSatietyBatch:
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
    return PondSatietyBatch(**kwargs)


def flip_pond_satiety_polarity(batch: PondSatietyBatch) -> PondSatietyBatch:
    """Return an exact inversion-twin `PondSatietyBatch` with only `s0_val` negated."""
    out = batch.clone()
    out.s0_val = (-out.s0_val).contiguous()
    return out


def permute_pond_satiety_ports(
    batch: PondSatietyBatch,
    tau_s: torch.Tensor | Sequence[int],
    tau_m: torch.Tensor | Sequence[int],
) -> PondSatietyBatch:
    """Update world-side port maps for exact `dual_perm == 0.0` verification."""
    out = batch.clone()
    out.sens_perm, out.inv_mot_perm = permute_port_tensors(
        batch.sens_perm,
        batch.inv_mot_perm,
        tau_s,
        tau_m,
        p_sens=T5_P_SENS,
        a_ports=T5_A_PORTS,
    )
    return out


# ---------------------------------------------------------------------------
# Summary Unpacker (1:1 PyTorch & CUDA Parity)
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
        mot_sat_frac = acc_col["mot_sat_cnt"] / (float(T5_A_PORTS) * t_f)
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
        "flip_240": flip_240,
        "mean_s": mean_s,
        "in_band_frac": in_band_frac,
        "bloat_frac": bloat_frac,
        "starve_frac": starve_frac,
        "food_eat_sum": acc_col["food_eat_sum"].clone(),
        "poison_eat_sum": acc_col["poison_eat_sum"].clone(),
        "good_sum": good_sum,
        "bad_sum": bad_sum,
        "satiety_selectivity": satiety_selectivity,
        "patches_depleted": acc_col["resp_cnt"].clone(),
        "mean_speed": mean_speed,
        "wall_frac": wall_frac,
        "eff_mean": eff_mean,
        "max_abs_p": acc_col["max_abs_p"].clone(),
        "mot_sat_frac": mot_sat_frac,
    }


def unpack_pond_summary_from_acc(g_pond_acc: torch.Tensor, t_done: int) -> dict[str, torch.Tensor]:
    """Unpack all V5.2 summary metrics (`float32[B]`) from CUDA `g_pond_acc [B, 28]`."""
    acc_col = {k: g_pond_acc[:, idx] for idx, k in enumerate(T5_CUDA_ACC_KEYS)}
    return _summarize_from_acc_cols(acc_col, int(t_done))


# ---------------------------------------------------------------------------
# Pure-FP32 Reference PondSatietyWorld Simulator
# ---------------------------------------------------------------------------

class PondSatietyWorld:
    """Batched pure-FP32 PyTorch reference engine for `PondWorld-V5.2` (1:1 parity with CUDA)."""

    world_id: str = T5_WORLD_ID

    def __init__(self, batch: PondSatietyBatch) -> None:
        self.batch: PondSatietyBatch = batch
        self.B: int = batch.batch_size
        self.device: torch.device = batch.device
        self.body_mode: int = T5_BODY_FISH
        self.total_ticks: int = int(batch.total_ticks)

        self._inv_mot_perm_l: torch.Tensor = batch.inv_mot_perm.to(dtype=torch.long)
        self._sens_perm_l: torch.Tensor = batch.sens_perm.to(dtype=torch.long)
        self._ones_b: torch.Tensor = torch.ones((self.B,), dtype=torch.float32, device=self.device)
        self._blob_bit_shifts: torch.Tensor = torch.arange(T5_N_BLOBS, dtype=torch.int32, device=self.device)[None, :]
        self._blob_bit_masks: torch.Tensor = (1 << self._blob_bit_shifts).to(dtype=torch.int32)
        self.reset()

    def eat_coords(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return current fish mouth coordinates `(eat_x, eat_y)` (`float32[B]`)."""
        return (
            self.x + T5_R_MOUTH_FISH * torch.cos(self.th),
            self.y + T5_R_MOUTH_FISH * torch.sin(self.th),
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

        self.s = torch.full((b,), T5_S_INIT, dtype=torch.float32, device=dev)
        self.last_good = torch.zeros((b,), dtype=torch.float32, device=dev)
        self.last_bad = torch.zeros((b,), dtype=torch.float32, device=dev)

        self.grow_mask = torch.zeros((b,), dtype=torch.int32, device=dev)
        self.rng_cnt = torch.zeros((b,), dtype=torch.int32, device=dev)
        self.t: int = 0

        self.accum: dict[str, torch.Tensor] = {
            k: torch.zeros((b,), dtype=torch.float32, device=dev) for k in T5_ACCUM_KEYS
        }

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
            return torch.zeros((self.B, T5_P_SENS), dtype=torch.float32, device=self.device)

        z0, z1, z2 = compute_odor_and_wall_zones(self.x, self.y, self.th, self.cx, self.cy, self.E)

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
        """Advance `PondSatietyWorld` by one tick using physical motor activations `m_phys [B, 4]`."""
        m_p = (
            m_phys
            if (m_phys.dtype == torch.float32 and m_phys.device == self.device)
            else m_phys.to(device=self.device, dtype=torch.float32)
        )
        m_log = torch.gather(m_p, 1, self._inv_mot_perm_l)
        m0, m1, m2, m3 = m_log[:, 0], m_log[:, 1], m_log[:, 2], m_log[:, 3]

        eff_sq = (m0 * m0 + m1 * m1) + (m2 * m2 + m3 * m3)
        e_eff = T5_C_EFF_SAT * eff_sq

        x_new, y_new, vx_new, vy_new, th_new, om_new, max_xy = step_rigid_body_fp32(
            self.x, self.y, self.vx, self.vy, self.th, self.om, m0, m1, m2, m3,
        )
        self.x, self.y, self.vx, self.vy, self.th, self.om = x_new, y_new, vx_new, vy_new, th_new, om_new

        eat_x = x_new + T5_R_MOUTH_FISH * torch.cos(th_new)
        eat_y = y_new + T5_R_MOUTH_FISH * torch.sin(th_new)
        R_m = compute_feeding_kernel(eat_x, eat_y, self.cx, self.cy, self.E)

        t_cur = self.t
        u_s_val = float(u_flip_v52(t_cur))
        u_s = self._ones_b if u_s_val == 1.0 else (self._ones_b * u_s_val)
        s_val = self.batch.s0_val * u_s
        pos_s = s_val.clamp_min(0.0)
        neg_s = (-s_val).clamp_min(0.0)

        r_a = (R_m[:, 0] + R_m[:, 1]) + R_m[:, 2]
        r_b = (R_m[:, 3] + R_m[:, 4]) + R_m[:, 5]
        g_food = pos_s * r_a + neg_s * r_b
        g_pois = neg_s * r_a + pos_s * r_b

        s_pre = (self.s - (T5_DELTA_BMR + e_eff)).clamp_min(0.0)
        s_raw = s_pre + T5_ALPHA_EAT * g_food
        s_next = s_raw.clamp(0.0, 1.0)
        ovf = (s_raw - 1.0).clamp_min(0.0)

        f_pre = f_sat_v52(s_pre, 0.0)
        f_next = f_sat_v52(s_next, ovf)
        dH = T5_H_SCALE * (f_next - T5_C_POIS * g_pois)
        d_eat = (f_next - f_pre) - T5_C_POIS * g_pois
        g_good = torch.tanh(T5_K_INTERO * d_eat.clamp_min(0.0))
        g_bad = torch.tanh(T5_K_INTERO * (-d_eat).clamp_min(0.0))

        self.s = s_next
        self.last_good = g_good
        self.last_bad = g_bad

        acc = self.accum
        acc["r_sum"].add_(dH)
        ep = (t_cur // T5_FLIP_PERIOD) & 3
        acc[f"s{ep}_sum"].add_(dH)
        acc[f"s{ep}_cnt"].add_(1.0)

        if t_cur >= T5_FLIP_PERIOD and (t_cur % T5_FLIP_PERIOD) < 240:
            acc["flip_sum"].add_(dH)
            acc["flip_cnt"].add_(1.0)

        acc["s_sum"].add_(s_next)
        is_starve = s_next < T5_S_BAND_LO
        is_bloat = s_next > T5_S_BAND_HI
        is_in_band = (~is_starve) & (~is_bloat)
        acc["in_band_cnt"].add_(is_in_band.to(dtype=torch.float32))
        acc["bloat_cnt"].add_(is_bloat.to(dtype=torch.float32))
        acc["starve_cnt"].add_(is_starve.to(dtype=torch.float32))
        acc["food_eat_sum"].add_(g_food)
        acc["poison_eat_sum"].add_(g_pois)
        acc["food_sum"].add_(g_good)
        acc["pois_sum"].add_(g_bad)
        acc["eff_sum"].add_(e_eff)
        acc["wall_cnt"].add_((max_xy > T5_WALL_MARGIN).to(dtype=torch.float32))
        acc["speed_sum"].add_(torch.sqrt(vx_new * vx_new + vy_new * vy_new))
        torch.maximum(acc["max_abs_p"], max_xy, out=acc["max_abs_p"])
        acc["mot_sat_cnt"].add_((m_log.abs() > 0.95).to(dtype=torch.float32).sum(dim=1))

        self.E, self.grow_mask = update_blobs_and_respawn(
            R_m,
            eat_x,
            eat_y,
            cx=self.cx,
            cy=self.cy,
            E=self.E,
            grow_mask=self.grow_mask,
            rng_cnt=self.rng_cnt,
            world_seed=self.batch.world_seed,
            resp_cnt=acc["resp_cnt"],
            blob_bit_masks=self._blob_bit_masks,
        )

        self.t = t_cur + 1
        info = {
            "m_log": m_log,
            "dH": dH,
            "e_eff": e_eff,
            "u_flip": u_s,
            "s_val": s_val,
            "g_food": g_food,
            "g_pois": g_pois,
            "s_pre": s_pre,
            "s": s_next,
            "ovf": ovf,
            "g_good": g_good,
            "g_bad": g_bad,
            "eat_x": eat_x,
            "eat_y": eat_y,
        }
        return dH, info

    def summary(self) -> dict[str, torch.Tensor]:
        """Return all locked scalar per-world metrics (`float32[B]`)."""
        return _summarize_from_acc_cols(self.accum, self.t)


# ---------------------------------------------------------------------------
# Reference Skyline / Floor Controllers
# ---------------------------------------------------------------------------

def _commands_to_mlog(
    u_01: torch.Tensor,
    u_23: torch.Tensor,
    actuator: str,
    rng: torch.Generator,
) -> torch.Tensor:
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


def _select_class_target(world: PondSatietyWorld, target_is_a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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

    oth_dx = torch.where(target_is_a[:, None], dx[:, 3:], dx[:, :3])
    oth_dy = torch.where(target_is_a[:, None], dy[:, 3:], dy[:, :3])
    oth_e = torch.where(target_is_a[:, None], world.E[:, 3:], world.E[:, :3])
    oth_d = torch.where(target_is_a[:, None], dist[:, 3:], dist[:, :3])
    w_rep = oth_e * ((1.0 - oth_d / 0.56).clamp_min(0.0) ** 2)
    rep_x = -(w_rep * (oth_dx / (oth_d + 1e-4))).sum(dim=1) * 1.8
    rep_y = -(w_rep * (oth_dy / (oth_d + 1e-4))).sum(dim=1) * 1.8
    return tx, ty, rep_x, rep_y


def _safe_rest_target(world: PondSatietyWorld) -> tuple[torch.Tensor, torch.Tensor]:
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
    world: PondSatietyWorld,
    tx: torch.Tensor,
    ty: torch.Tensor,
    rep_x: torch.Tensor,
    rep_y: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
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

    eat_x = world.x + T5_R_MOUTH_FISH * c_th
    eat_y = world.y + T5_R_MOUTH_FISH * s_th
    dx_e = tx - eat_x
    dy_e = ty - eat_y
    err_fwd_e = (dx_e + 0.25 * rep_x) * c_th + (dy_e + 0.25 * rep_y) * s_th
    dist_e = torch.sqrt(dx_e * dx_e + dy_e * dy_e + 1e-12)
    v_par = world.vx * c_th + world.vy * s_th

    ang_err = torch.atan2(err_lat_b, err_fwd_b)
    close = (dist_e < 0.16) | (dist_b < 0.18)
    u_yaw = torch.where(close, -gain * 10.0 * world.om, gain * (4.2 * ang_err - 12.5 * world.om))
    align = torch.cos(ang_err).clamp_min(0.0)
    u_fwd_far = gain * (11.5 * align * dist_e - 42.0 * v_par)
    u_fwd_close = gain * (11.5 * err_fwd_e - 42.0 * v_par)
    u_fwd = torch.where(close, u_fwd_close, u_fwd_far)
    return u_fwd, u_yaw


@torch.no_grad()
def run_pond_reference_controller(
    batch: PondSatietyBatch,
    controller: str,
    *,
    actuator: str = "postanh",
    omit_sens: bool = False,
    total_ticks: int | None = None,
    seed: int = 0,
    return_rew_trace: bool = False,
) -> dict[str, Any]:
    """Run one of the reference skyline/floor controllers on `PondSatietyBatch`."""
    ctrl = str(controller).strip().lower()
    if ctrl not in T5_REF_CONTROLLERS:
        raise ValueError(f"Unknown controller={controller!r}; expected one of {T5_REF_CONTROLLERS}")
    act = str(actuator).strip().lower()
    if act not in T5_ACTUATORS:
        raise ValueError(f"Unknown actuator={actuator!r}; expected one of {T5_ACTUATORS}")

    world = PondSatietyWorld(batch)
    dev = world.device
    b_size = world.B
    tot = world.total_ticks if total_ticks is None else int(total_ticks)

    rng = torch.Generator(device=dev).manual_seed(int(seed) * 1000003 + 17 + 97 * T5_ACTUATORS.index(act) + 7)
    rew_trace = torch.empty((b_size, tot), dtype=torch.float32, device=dev) if return_rew_trace else None
    zeros_b = torch.zeros((b_size,), dtype=torch.float32, device=dev)
    zeros_4 = torch.zeros((b_size, T5_A_PORTS), dtype=torch.float32, device=dev)
    true_b = torch.ones((b_size,), dtype=torch.bool, device=dev)

    bloat_eat_cnt = 0
    bloat_honest_cnt = 0

    for t in range(tot):
        obs_t = world.obs(omit_sens=omit_sens)
        obs_log = torch.empty_like(obs_t)
        obs_log.scatter_(1, world._sens_perm_l, obs_t)

        u_s = float(u_flip_v52(t))
        s_val = batch.s0_val * u_s

        if ctrl == "still" or omit_sens:
            m_log = zeros_4
        elif ctrl == "blind_rand":
            if act == "postanh":
                m_log = torch.tanh(torch.randn((b_size, T5_A_PORTS), generator=rng, device=dev).clamp_min(0.0) * 0.36)
            else:
                u_r = torch.rand((b_size, T5_A_PORTS), generator=rng, device=dev)
                m_log = (u_r < 0.055).to(dtype=torch.float32)
        elif ctrl == "chase_any":
            o_sum = obs_log[:, 0:4] + obs_log[:, 4:8]
            u_01 = 2.0 * (o_sum[:, 0] - o_sum[:, 1]) + 0.5
            u_23 = 3.0 * (o_sum[:, 2] - o_sum[:, 3])
            m_log = _commands_to_mlog(u_01, u_23, act, rng)
        else:
            target_is_a = s_val >= 0.0
            if ctrl == "chase_food_no_stop":
                should_eat = true_b
            elif ctrl == "oracle_cap85":
                should_eat = world.s < 0.85
            else:
                should_eat = world.s < 0.505
            tx_eat, ty_eat, rx_eat, ry_eat = _select_class_target(world, target_is_a)
            tx_rest, ty_rest = _safe_rest_target(world)
            tx = torch.where(should_eat, tx_eat, tx_rest)
            ty = torch.where(should_eat, ty_eat, ty_rest)
            rep_x = torch.where(should_eat, rx_eat, zeros_b)
            rep_y = torch.where(should_eat, ry_eat, zeros_b)
            u_01, u_23 = _fish_pd_commands(world, tx, ty, rep_x, rep_y)
            eat_x, eat_y = world.eat_coords()
            min_d = torch.sqrt((eat_x[:, None] - world.cx) ** 2 + (eat_y[:, None] - world.cy) ** 2).min(dim=1).values
            resting_safe = (~should_eat) & (min_d >= T5_R_EAT + 0.02)
            u_01 = torch.where(resting_safe, zeros_b, u_01)
            u_23 = torch.where(resting_safe, zeros_b, u_23)
            m_log = _commands_to_mlog(u_01, u_23, act, rng)

        m_phys = torch.empty_like(m_log)
        m_phys.scatter_(1, world._inv_mot_perm_l, m_log)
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


# ---------------------------------------------------------------------------
# Warp-Physics CUDA Snippet & ctypes Argument Packer
# ---------------------------------------------------------------------------

def pack_pond_cuda_args(
    pond_batch_or_consts: Any,
    pond_pose_t: torch.Tensor,
    pond_blobs_t: torch.Tensor,
    pond_i32_t: torch.Tensor,
    pond_acc_t: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Pack and strictly validate all 8 `PondSatietyWorld` CUDA kernel tensors in parameter order."""
    if isinstance(pond_batch_or_consts, PondSatietyBatch):
        consts = tuple(getattr(pond_batch_or_consts, k) for k in T5_CONST_TENSOR_NAMES)
    elif isinstance(pond_batch_or_consts, Mapping):
        consts = tuple(pond_batch_or_consts[k] for k in T5_CONST_TENSOR_NAMES)
    else:
        consts = tuple(pond_batch_or_consts)
    all_args = consts + (pond_pose_t, pond_blobs_t, pond_i32_t, pond_acc_t)
    assert len(all_args) == 8
    dev = pond_pose_t.device
    for t in all_args:
        assert isinstance(t, torch.Tensor) and t.is_contiguous() and t.device == dev
    return all_args


T5_CUDA_POND_SATIETY_CU: str = rf"""
#define T5_P_DIM        {T5_P_SENS}
#define T5_A_PORTS      {T5_A_PORTS}
#define T5_N_BLOBS      {T5_N_BLOBS}
#define T5_T_TOTAL      {T5_T_TOTAL}
#define T5_FLIP_PERIOD  {T5_FLIP_PERIOD}
#define T5_FLIP_CYCLE   {T5_FLIP_CYCLE}
#define T5_FLIP_HALF    {T5_FLIP_HALF}
#define T5_ZERO_H_PER   {T5_ZERO_H_PERIOD}

#define T5_ABL_NO_PLAST         {T5_ABL_NO_PLAST}
#define T5_ABL_FREEZE_MID_PLAST {T5_ABL_FREEZE_MID_PLAST}
#define T5_ABL_OMIT_SENS        {T5_ABL_OMIT_SENS}
#define T5_ABL_OMIT_SATIETY     {T5_ABL_OMIT_SATIETY}
#define T5_ABL_OMIT_CTX         {T5_ABL_OMIT_CTX}
#define T5_ABL_ZERO_H_MID       {T5_ABL_ZERO_H_MID}
#define T5_ABL_INHIB            {T5_ABL_INHIB}
#define T5_ABL_OMIT_INTERO      {T5_ABL_OMIT_INTERO}
#define T5_ABL_OMIT_BODY        {T5_ABL_OMIT_BODY}
#define T5_ABL_FROZEN_FIELD     {T5_ABL_FROZEN_FIELD}
#define T5_ABL_NO_DIFFUSION     {T5_ABL_NO_DIFFUSION}
#define T5_ABL_GLOBAL_MEAN_ONLY {T5_ABL_GLOBAL_MEAN_ONLY}
#define T5_ABL_NO_CH0           {T5_ABL_NO_CH0}
#define T5_ABL_NO_CH1           {T5_ABL_NO_CH1}

#define T5_S_INIT        0.35f
#define T5_DELTA_BMR     0.0025f
#define T5_C_EFF_SAT     0.0008f
#define T5_ALPHA_EAT     0.018f
#define T5_S_OPT         0.50f
#define T5_K_LO          10.0f
#define T5_K_HI          6.5f
#define T5_C_POIS        4.0f
#define T5_H_SCALE       0.10f
#define T5_K_INTERO      5.0f
#define T5_S_BAND_LO_F   {repr(_S_BAND_LO_F32)}f
#define T5_S_BAND_HI_F   {repr(_S_BAND_HI_F32)}f

#define T5_POND_ACC_DIM  {len(T5_CUDA_ACC_KEYS)}
#define T5_PI_F          3.14159265358979323846f
#define T5_TWO_PI_F      6.28318530717958647692f

struct PondSmem {{
    float x, y, vx, vy, th, om;
    float s, last_good, last_bad;
    float cx[T5_N_BLOBS];
    float cy[T5_N_BLOBS];
    float E[T5_N_BLOBS];
    unsigned int grow_mask;
    unsigned int rng_cnt;
    float s0_val;
    unsigned int world_seed;
    int inv_mot_perm[T5_A_PORTS];
    int sens_perm[T5_P_DIM];
    float sin_th_cur, cos_th_cur;
    float r_true_cur, u_flip_cur, e_eff_cur;
    float food_eat_cur, pois_eat_cur, food_cur, pois_cur;
    float eat_x_cur, eat_y_cur;
    float r_sum, s0_sum, s1_sum, s2_sum, s3_sum, flip_sum, s_sum;
    float food_eat_sum, poison_eat_sum, food_sum, pois_sum, eff_sum, speed_sum, max_abs_p;
    int in_band_cnt, bloat_cnt, starve_cnt, wall_cnt, resp_cnt;
    int s0_cnt, s1_cnt, s2_cnt, s3_cnt, flip_cnt, mot_sat_cnt;
}};

__device__ __forceinline__ float t5_splitmix32_next(unsigned int world_seed, unsigned int& rng_cnt) {{
    unsigned int c = rng_cnt;
    rng_cnt = c + 1u;
    unsigned int z = world_seed * 0x9E3779B9u + c * 0x7F4A7C15u;
    z = (z ^ (z >> 16)) * 0x85EBCA6Bu;
    z = (z ^ (z >> 13)) * 0xC2B2AE35u;
    z = z ^ (z >> 16);
    return (float)(z >> 8) * (1.0f / 16777216.0f);
}}

__device__ __forceinline__ void t5_sincos_pi(float x, float& s_out, float& c_out) {{
    float qf = rintf(x * 0.63661977236758134308f);
    int q = (int)qf;
    float r = (x - qf * 1.57079637050628662109375f) - qf * (-4.37113900018624283e-8f);
    float r2 = r * r;
    float sr = r + (r * r2) * (-1.6666654611e-1f + r2 * (8.3321608736e-3f + r2 * (-1.9515295891e-4f)));
    float cr = (1.0f - 0.5f * r2) + (r2 * r2) * (4.166664568298827e-2f + r2 * (-1.388731625493765e-3f + r2 * 2.443315711809948e-5f));
    float s = (q & 1) ? cr : sr;
    float c = (q & 1) ? -sr : cr;
    if (q & 2) {{ s = -s; c = -c; }}
    s_out = s;
    c_out = c;
}}

__device__ __forceinline__ float t5_cos_pi(float x) {{
    float s_unused, c_out;
    t5_sincos_pi(x, s_unused, c_out);
    return c_out;
}}

__device__ __forceinline__ float t5_u_flip_at(int t) {{
    if (t < T5_FLIP_HALF) return 1.0f;
    int tm = t % T5_FLIP_CYCLE;
    if (tm < T5_FLIP_HALF) {{
        return -t5_cos_pi((T5_PI_F * ((float)(tm + T5_FLIP_HALF) + 0.5f)) / 30.0f);
    }}
    if (tm < (T5_FLIP_PERIOD - T5_FLIP_HALF)) return 1.0f;
    if (tm < (T5_FLIP_PERIOD + T5_FLIP_HALF)) {{
        return t5_cos_pi((T5_PI_F * ((float)(tm - (T5_FLIP_PERIOD - T5_FLIP_HALF)) + 0.5f)) / 30.0f);
    }}
    if (tm < (T5_FLIP_CYCLE - T5_FLIP_HALF)) return -1.0f;
    return -t5_cos_pi((T5_PI_F * ((float)(tm - (T5_FLIP_CYCLE - T5_FLIP_HALF)) + 0.5f)) / 30.0f);
}}

__device__ __forceinline__ float t5_f_sat(float sv, float ovf) {{
    float diff = sv - T5_S_OPT;
    float k_side = (sv <= T5_S_OPT) ? T5_K_LO : T5_K_HI;
    return (1.0f - k_side * (diff * diff)) - T5_K_HI * ovf;
}}

__device__ __forceinline__ void t5_world_init_smem(
    int b,
    int B_pond,
    PondSmem& sp,
    const float* __restrict__ g_s0_val,
    const int* __restrict__ g_world_seed,
    const int* __restrict__ g_inv_mot_perm,
    const int* __restrict__ g_sens_perm,
    const float* __restrict__ g_pond_pose,
    const float* __restrict__ g_pond_blobs,
    const int* __restrict__ g_pond_i32,
    const float* __restrict__ g_pond_acc
) {{
    int wp = (b < B_pond) ? b : (b % B_pond);
    sp.s0_val = __ldg(&g_s0_val[wp]);
    sp.world_seed = (unsigned int)__ldg(&g_world_seed[wp]);
    #pragma unroll
    for (int a = 0; a < T5_A_PORTS; ++a) sp.inv_mot_perm[a] = __ldg(&g_inv_mot_perm[wp * T5_A_PORTS + a]);
    #pragma unroll
    for (int s = 0; s < T5_P_DIM; ++s) sp.sens_perm[s] = __ldg(&g_sens_perm[wp * T5_P_DIM + s]);

    const float* bp = g_pond_pose + (size_t)b * 6u;
    sp.x = bp[0]; sp.y = bp[1]; sp.vx = bp[2]; sp.vy = bp[3]; sp.th = bp[4]; sp.om = bp[5];

    const float* bb = g_pond_blobs + (size_t)b * 18u;
    #pragma unroll
    for (int m = 0; m < T5_N_BLOBS; ++m) {{
        sp.cx[m] = bb[m]; sp.cy[m] = bb[6 + m]; sp.E[m] = bb[12 + m];
    }}
    sp.grow_mask = (unsigned int)g_pond_i32[b * 2 + 0];
    sp.rng_cnt = (unsigned int)g_pond_i32[b * 2 + 1];

    const float* ba = g_pond_acc + (size_t)b * (size_t)T5_POND_ACC_DIM;
    sp.r_sum = ba[0]; sp.s0_sum = ba[1]; sp.s1_sum = ba[2]; sp.s2_sum = ba[3]; sp.s3_sum = ba[4];
    sp.flip_sum = ba[5]; sp.s_sum = ba[6];
    sp.in_band_cnt = (int)ba[7]; sp.bloat_cnt = (int)ba[8]; sp.starve_cnt = (int)ba[9];
    sp.food_eat_sum = ba[10]; sp.poison_eat_sum = ba[11]; sp.food_sum = ba[12]; sp.pois_sum = ba[13];
    sp.eff_sum = ba[14]; sp.wall_cnt = (int)ba[15]; sp.resp_cnt = (int)ba[16];
    sp.speed_sum = ba[17]; sp.max_abs_p = ba[18]; sp.mot_sat_cnt = (int)ba[19];
    sp.s0_cnt = (int)ba[20]; sp.s1_cnt = (int)ba[21]; sp.s2_cnt = (int)ba[22]; sp.s3_cnt = (int)ba[23];
    sp.flip_cnt = (int)ba[24];
    sp.s = ba[25]; sp.last_good = ba[26]; sp.last_bad = ba[27];
}}

__device__ __forceinline__ void t5_world_write_obs_warp(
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
    float* s_sens_out
) {{
    if ((flags & T5_ABL_OMIT_SENS) != 0) {{
        if (lane < T5_P_DIM) s_sens_out[lane] = 0.0f;
        __syncwarp(0xFFFFFFFFu);
        return;
    }}
    float px = 0.0f, py = 0.0f, ca = 0.0f, sa = 0.0f;
    if (lane == 0) {{
        px = sp.x; py = sp.y;
        t5_sincos_pi(sp.th, sa, ca);
        sp.sin_th_cur = sa;
        sp.cos_th_cur = ca;
    }}
    px = __shfl_sync(0xFFFFFFFFu, px, 0);
    py = __shfl_sync(0xFFFFFFFFu, py, 0);
    ca = __shfl_sync(0xFFFFFFFFu, ca, 0);
    sa = __shfl_sync(0xFFFFFFFFu, sa, 0);

    float term = 0.0f;
    int q_o = lane / 6;
    int m_o = lane - q_o * 6;
    if (lane < 24) {{
        float sx = (q_o == 0) ? ca : ((q_o == 1) ? -ca : ((q_o == 2) ? -sa : sa));
        float sy = (q_o == 0) ? sa : ((q_o == 1) ? -sa : ((q_o == 2) ? ca : -ca));
        float qx = px + 0.18f * sx;
        float qy = py + 0.18f * sy;
        float dx = qx - sp.cx[m_o];
        float dy = qy - sp.cy[m_o];
        term = sp.E[m_o] * expf(-(dx * dx + dy * dy) / 0.605f);
    }}
    float t1 = __shfl_down_sync(0xFFFFFFFFu, term, 1);
    float t2 = __shfl_down_sync(0xFFFFFFFFu, term, 2);
    if (lane < 24 && (m_o == 0 || m_o == 3)) {{
        float o_sum = (term + t1) + t2;
        int dst_q = (m_o == 0) ? q_o : (4 + q_o);
        s_xraw[dst_q] = tanhf(0.60f * o_sum);
    }}

    if (lane >= 24 && lane < 28) {{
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
    }}

    if (lane == 28) {{
        if ((flags & (T5_ABL_OMIT_SATIETY | T5_ABL_OMIT_BODY)) != 0) {{
            s_xraw[12] = 0.0f; s_xraw[13] = 0.0f; s_xraw[14] = 0.0f; s_xraw[15] = 0.0f;
        }} else {{
            float sv = sp.s;
            float osv = 1.0f - sv;
            s_xraw[12] = sv; s_xraw[13] = sv; s_xraw[14] = osv; s_xraw[15] = osv;
        }}
    }}

    if (lane == 29) {{
        if ((flags & (T5_ABL_OMIT_INTERO | T5_ABL_OMIT_BODY)) != 0) {{
            s_xraw[16] = 0.0f; s_xraw[17] = 0.0f; s_xraw[18] = 0.0f; s_xraw[19] = 0.0f;
        }} else if (shuf_intero_ext != nullptr) {{
            int sb = (shuf_B == 1) ? 0 : (b % shuf_B);
            size_t off = ((size_t)sb * (size_t)shuf_T + (size_t)(t - shuf_t_base)) * 4u;
            s_xraw[16] = __ldg(&shuf_intero_ext[off + 0u]);
            s_xraw[17] = __ldg(&shuf_intero_ext[off + 1u]);
            s_xraw[18] = __ldg(&shuf_intero_ext[off + 2u]);
            s_xraw[19] = __ldg(&shuf_intero_ext[off + 3u]);
        }} else {{
            s_xraw[16] = sp.last_good;
            s_xraw[17] = sp.last_good;
            s_xraw[18] = sp.last_bad;
            s_xraw[19] = sp.last_bad;
        }}
    }}
    __syncwarp(0xFFFFFFFFu);

    if (lane < T5_P_DIM) {{
        s_sens_out[lane] = s_xraw[sp.sens_perm[lane]];
    }}
}}

__device__ __forceinline__ void t5_world_step_stage1_warp(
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
    const float* s_mot
) {{
    float ex_b = 0.0f, ey_b = 0.0f;
    float e_eff = 0.0f, u_flip = 1.0f;

    if (lane == 0) {{
        if (rec_intero != nullptr) {{
            size_t dst_off = ((size_t)b * (size_t)rec_T + (size_t)(t - t_rec_base)) * 4u;
            if ((flags & (T5_ABL_OMIT_SENS | T5_ABL_OMIT_INTERO | T5_ABL_OMIT_BODY)) != 0) {{
                rec_intero[dst_off + 0u] = 0.0f; rec_intero[dst_off + 1u] = 0.0f;
                rec_intero[dst_off + 2u] = 0.0f; rec_intero[dst_off + 3u] = 0.0f;
            }} else if (shuf_intero_ext != nullptr) {{
                int sb = (shuf_B == 1) ? 0 : (b % shuf_B);
                size_t src_off = ((size_t)sb * (size_t)shuf_T + (size_t)(t - shuf_t_base)) * 4u;
                rec_intero[dst_off + 0u] = __ldg(&shuf_intero_ext[src_off + 0u]);
                rec_intero[dst_off + 1u] = __ldg(&shuf_intero_ext[src_off + 1u]);
                rec_intero[dst_off + 2u] = __ldg(&shuf_intero_ext[src_off + 2u]);
                rec_intero[dst_off + 3u] = __ldg(&shuf_intero_ext[src_off + 3u]);
            }} else {{
                rec_intero[dst_off + 0u] = sp.last_good; rec_intero[dst_off + 1u] = sp.last_good;
                rec_intero[dst_off + 2u] = sp.last_bad; rec_intero[dst_off + 3u] = sp.last_bad;
            }}
        }}
        float m0 = s_mot[sp.inv_mot_perm[0]];
        float m1 = s_mot[sp.inv_mot_perm[1]];
        float m2 = s_mot[sp.inv_mot_perm[2]];
        float m3 = s_mot[sp.inv_mot_perm[3]];
        sp.mot_sat_cnt += (fabsf(m0) > 0.95f ? 1 : 0) + (fabsf(m1) > 0.95f ? 1 : 0)
                        + (fabsf(m2) > 0.95f ? 1 : 0) + (fabsf(m3) > 0.95f ? 1 : 0);
        e_eff = T5_C_EFF_SAT * ((m0 * m0 + m1 * m1) + (m2 * m2 + m3 * m3));

        float px = sp.x, py = sp.y, vx = sp.vx, vy = sp.vy;
        float fw_x = -0.25f * (fmaxf(0.0f, px - 0.85f) - fmaxf(0.0f, -0.85f - px));
        float fw_y = -0.25f * (fmaxf(0.0f, py - 0.85f) - fmaxf(0.0f, -0.85f - py));

        float st, ct;
        if ((flags & T5_ABL_OMIT_SENS) == 0) {{
            st = sp.sin_th_cur; ct = sp.cos_th_cur;
        }} else {{
            t5_sincos_pi(sp.th, st, ct);
        }}
        u_flip = t5_u_flip_at(t);
        sp.u_flip_cur = u_flip;

        float th = sp.th, om = sp.om;
        float v_par = vx * ct + vy * st;
        float v_perp = -vx * st + vy * ct;
        float f_fwd = 0.0080f * (m0 - m1);
        float tau_yaw = 0.055f * (m2 - m3);
        float v_par_n = (1.0f - 0.12f) * v_par + f_fwd;
        float v_perp_n = (1.0f - 0.48f) * v_perp;
        vx = (v_par_n * ct - v_perp_n * st) + fw_x;
        vy = (v_par_n * st + v_perp_n * ct) + fw_y;
        px = px + vx; py = py + vy;
        om = (1.0f - 0.25f) * om + tau_yaw;
        th = th + om;
        while (th > T5_PI_F) th -= T5_TWO_PI_F;
        while (th <= -T5_PI_F) th += T5_TWO_PI_F;
        sp.th = th; sp.om = om;

        if (px > 1.0f) {{ px = 1.0f; vx = -0.5f * vx; }}
        else if (px < -1.0f) {{ px = -1.0f; vx = -0.5f * vx; }}
        if (py > 1.0f) {{ py = 1.0f; vy = -0.5f * vy; }}
        else if (py < -1.0f) {{ py = -1.0f; vy = -0.5f * vy; }}
        sp.x = px; sp.y = py; sp.vx = vx; sp.vy = vy;

        float st_new, ct_new;
        t5_sincos_pi(th, st_new, ct_new);
        ex_b = px + 0.14f * ct_new;
        ey_b = py + 0.14f * st_new;
        sp.eat_x_cur = ex_b; sp.eat_y_cur = ey_b;
    }}
    ex_b = __shfl_sync(0xFFFFFFFFu, ex_b, 0);
    ey_b = __shfl_sync(0xFFFFFFFFu, ey_b, 0);

    if (lane < T5_N_BLOBS) {{
        float dx = ex_b - sp.cx[lane];
        float dy = ey_b - sp.cy[lane];
        float q = fmaxf(0.0f, 1.0f - (dx * dx + dy * dy) / 0.2304f);
        s_xraw[lane] = sp.E[lane] * (q * q);
    }}
    __syncwarp(0xFFFFFFFFu);

    if (lane == 0) {{
        float r_a = (s_xraw[0] + s_xraw[1]) + s_xraw[2];
        float r_b = (s_xraw[3] + s_xraw[4]) + s_xraw[5];
        float s_val = sp.s0_val * u_flip;
        float pos_s = fmaxf(0.0f, s_val);
        float neg_s = fmaxf(0.0f, -s_val);
        float g_food = pos_s * r_a + neg_s * r_b;
        float g_pois = neg_s * r_a + pos_s * r_b;

        float s_pre = fmaxf(0.0f, sp.s - (T5_DELTA_BMR + e_eff));
        float s_raw = s_pre + T5_ALPHA_EAT * g_food;
        float s_nxt = fminf(1.0f, fmaxf(0.0f, s_raw));
        float ovf = fmaxf(0.0f, s_raw - 1.0f);

        float f_pre = t5_f_sat(s_pre, 0.0f);
        float f_nxt = t5_f_sat(s_nxt, ovf);
        float dH = T5_H_SCALE * (f_nxt - T5_C_POIS * g_pois);
        float d_eat = (f_nxt - f_pre) - T5_C_POIS * g_pois;
        float g_good = tanhf(T5_K_INTERO * fmaxf(0.0f, d_eat));
        float g_bad = tanhf(T5_K_INTERO * fmaxf(0.0f, -d_eat));

        sp.s = s_nxt; sp.last_good = g_good; sp.last_bad = g_bad;
        sp.r_true_cur = dH; sp.e_eff_cur = e_eff;
        sp.food_eat_cur = g_food; sp.pois_eat_cur = g_pois;
        sp.food_cur = g_good; sp.pois_cur = g_bad;
    }}
}}

__device__ __forceinline__ void t5_world_step_stage2_warp(
    int lane,
    int b,
    int t,
    int t_rec_base,
    int rec_T,
    float* __restrict__ rec_rew,
    PondSmem& sp,
    const float* s_xraw
) {{
    if (lane == 0) {{
        int ep = (t / T5_FLIP_PERIOD) & 3;
        float dH = sp.r_true_cur;
        sp.r_sum += dH;
        if (ep == 0) {{ sp.s0_sum += dH; sp.s0_cnt += 1; }}
        else if (ep == 1) {{ sp.s1_sum += dH; sp.s1_cnt += 1; }}
        else if (ep == 2) {{ sp.s2_sum += dH; sp.s2_cnt += 1; }}
        else {{ sp.s3_sum += dH; sp.s3_cnt += 1; }}
        if (t >= T5_FLIP_PERIOD && (t % T5_FLIP_PERIOD) < 240) {{
            sp.flip_sum += dH; sp.flip_cnt += 1;
        }}
        float sv = sp.s;
        sp.s_sum += sv;
        if (sv < T5_S_BAND_LO_F) sp.starve_cnt += 1;
        else if (sv > T5_S_BAND_HI_F) sp.bloat_cnt += 1;
        else sp.in_band_cnt += 1;

        sp.food_eat_sum += sp.food_eat_cur;
        sp.poison_eat_sum += sp.pois_eat_cur;
        sp.food_sum += sp.food_cur;
        sp.pois_sum += sp.pois_cur;
        sp.eff_sum += sp.e_eff_cur;

        float abs_p = fmaxf(fabsf(sp.x), fabsf(sp.y));
        if (abs_p > 0.85f) sp.wall_cnt += 1;
        if (abs_p > sp.max_abs_p) sp.max_abs_p = abs_p;
        sp.speed_sum += sqrtf(sp.vx * sp.vx + sp.vy * sp.vy);

        if (rec_rew != nullptr) {{
            rec_rew[(size_t)b * (size_t)rec_T + (size_t)(t - t_rec_base)] = dH;
        }}
    }}
    __syncwarp(0xFFFFFFFFu);

    bool is_blob = (lane < T5_N_BLOBS);
    bool is_grow = false, need_resp = false, grow_done = false;
    float e_upd = 0.0f;
    if (is_blob) {{
        unsigned int bit = 1u << lane;
        is_grow = (sp.grow_mask & bit) != 0u;
        if (is_grow) {{
            float e_n = sp.E[lane] + 0.05f;
            if (e_n >= 1.0f) {{ e_upd = 1.0f; grow_done = true; }}
            else e_upd = e_n;
        }} else {{
            float e_n = sp.E[lane] - 0.030f * s_xraw[lane];
            if (e_n < 0.15f) need_resp = true;
            else e_upd = e_n;
        }}
    }}
    unsigned int resp_mask = __ballot_sync(0xFFFFFFFFu, is_blob && need_resp);
    unsigned int clear_grow_mask = __ballot_sync(0xFFFFFFFFu, is_blob && grow_done);

    if (resp_mask == 0u) {{
        if (is_blob) sp.E[lane] = e_upd;
        if (lane == 0 && clear_grow_mask != 0u) sp.grow_mask &= ~clear_grow_mask;
    }} else if (lane == 0) {{
        float ex = sp.eat_x_cur, ey = sp.eat_y_cur;
        for (int m = 0; m < T5_N_BLOBS; ++m) {{
            unsigned int bit = 1u << m;
            if (sp.grow_mask & bit) {{
                float e_new = sp.E[m] + 0.05f;
                if (e_new >= 1.0f) {{ sp.E[m] = 1.0f; sp.grow_mask &= ~bit; }}
                else sp.E[m] = e_new;
            }} else {{
                float e_new = sp.E[m] - 0.030f * s_xraw[m];
                if (e_new < 0.15f) {{
                    sp.resp_cnt += 1;
                    float best_x = 0.0f, best_y = 0.0f, best_margin = -1e9f;
                    for (int cand = 0; cand < 16; ++cand) {{
                        float ux = t5_splitmix32_next(sp.world_seed, sp.rng_cnt);
                        float uy = t5_splitmix32_next(sp.world_seed, sp.rng_cnt);
                        float cx_c = -0.74f + 1.48f * ux;
                        float cy_c = -0.74f + 1.48f * uy;
                        float dx_s = cx_c - ex, dy_s = cy_c - ey;
                        float d_self = sqrtf(dx_s * dx_s + dy_s * dy_s);
                        float min_other = 1e9f;
                        for (int o = 0; o < T5_N_BLOBS; ++o) {{
                            if (o == m) continue;
                            float dx_o = cx_c - sp.cx[o], dy_o = cy_c - sp.cy[o];
                            float d_o = sqrtf(dx_o * dx_o + dy_o * dy_o);
                            if (d_o < min_other) min_other = d_o;
                        }}
                        if (d_self >= 0.75f && min_other >= 0.36f) {{
                            best_x = cx_c; best_y = cy_c; break;
                        }}
                        float margin = fminf(d_self - 0.75f, min_other - 0.36f);
                        if (cand == 0 || margin > best_margin) {{
                            best_margin = margin; best_x = cx_c; best_y = cy_c;
                        }}
                    }}
                    sp.cx[m] = best_x; sp.cy[m] = best_y;
                    sp.E[m] = 0.15f;
                    sp.grow_mask |= bit;
                }} else {{
                    sp.E[m] = e_new;
                }}
            }}
        }}
    }}
    __syncwarp(0xFFFFFFFFu);
}}

__device__ __forceinline__ void t5_world_flush_smem(
    int b,
    PondSmem& sp,
    float* __restrict__ g_pond_pose,
    float* __restrict__ g_pond_blobs,
    int* __restrict__ g_pond_i32,
    float* __restrict__ g_pond_acc
) {{
    float* bp = g_pond_pose + (size_t)b * 6u;
    bp[0] = sp.x; bp[1] = sp.y; bp[2] = sp.vx; bp[3] = sp.vy; bp[4] = sp.th; bp[5] = sp.om;
    float* bb = g_pond_blobs + (size_t)b * 18u;
    #pragma unroll
    for (int m = 0; m < T5_N_BLOBS; ++m) {{
        bb[m] = sp.cx[m]; bb[6 + m] = sp.cy[m]; bb[12 + m] = sp.E[m];
    }}
    g_pond_i32[b * 2 + 0] = (int)sp.grow_mask;
    g_pond_i32[b * 2 + 1] = (int)sp.rng_cnt;

    float* ba = g_pond_acc + (size_t)b * (size_t)T5_POND_ACC_DIM;
    ba[0] = sp.r_sum; ba[1] = sp.s0_sum; ba[2] = sp.s1_sum; ba[3] = sp.s2_sum; ba[4] = sp.s3_sum;
    ba[5] = sp.flip_sum; ba[6] = sp.s_sum;
    ba[7] = (float)sp.in_band_cnt; ba[8] = (float)sp.bloat_cnt; ba[9] = (float)sp.starve_cnt;
    ba[10] = sp.food_eat_sum; ba[11] = sp.poison_eat_sum; ba[12] = sp.food_sum; ba[13] = sp.pois_sum;
    ba[14] = sp.eff_sum; ba[15] = (float)sp.wall_cnt; ba[16] = (float)sp.resp_cnt;
    ba[17] = sp.speed_sum; ba[18] = sp.max_abs_p; ba[19] = (float)sp.mot_sat_cnt;
    ba[20] = (float)sp.s0_cnt; ba[21] = (float)sp.s1_cnt; ba[22] = (float)sp.s2_cnt; ba[23] = (float)sp.s3_cnt;
    ba[24] = (float)sp.flip_cnt;
    ba[25] = sp.s; ba[26] = sp.last_good; ba[27] = sp.last_bad;
}}
"""
