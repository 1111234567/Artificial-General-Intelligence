"""T1 (thetrybe v1): Fast-Neuron + Slow-Recirculation Closed-Box Fluid Prototype.

Pure-PyTorch, readable, NVRTC-free 3D neural-fluid co-evolution baseline distilled from V0-V4:
  - Keeps: V0 slow `h_bar` centering, 3-factor reward-modulated eligibility plasticity + homeostatic
    threshold `theta`, directional flow-guided attention routing (`c_alpha`), and V4's clean `[0, 1]^3`
    closed-box incompressible spectral Navier-Stokes domain (real 3D recirculation vortices).
  - Drops: 4,000-line NVRTC CUDA strings, V3 periodic fake wind, V2 open-loop pumps/dyes, and V6
    unconstrained void IO drains (which flushed out recirculation and idled mid neurons).
  - T1 Core Innovation (Timescale Decoupling):
      Within each environment tick (trial), neurons settle rapidly over `D` fast steps against a
      quasi-steady 3D flow field (eliminating micro-step fluid jitter & speedup bottleneck), while
      the closed-box fluid advances by `1` slow macro-step per trial driven by trial-averaged
      neural body force—turning `[0, 1]^3` vortices into a persistent cross-trial memory tank.
  - Built-in Causal Audit:
      Every evaluation automatically runs `frozen_fluid`, `zero_force`, `no_plasticity`,
      `shuffled_reward`, and (on `mirror_a`) `omit_cue1` to verify genuine fluid reliance.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import torch


def _resolve_agi_repo_root() -> Path:
    candidates = [
        os.environ.get("AGI_REPO_ROOT", "").strip(),
        str(Path(__file__).resolve().parent.parent),
        str(Path(__file__).resolve().parent.parent / "Artificial-General-Intelegence"),
        str(Path(__file__).resolve().parent.parent / "Artificial-General-Intelligence"),
        "/Users/thetrybe/Desktop/agi/Artificial-General-Intelegence",
        "/content/agi_t1",
        "/content/agi",
    ]
    for raw in candidates:
        if not raw:
            continue
        p = Path(raw).resolve()
        if (p / "experiments" / "genomic_agent" / "world.py").is_file():
            return p
    raise FileNotFoundError(
        "Could not locate AGI repo root containing experiments/genomic_agent/world.py; "
        "set AGI_REPO_ROOT env var."
    )


AGI_REPO_ROOT: Path = _resolve_agi_repo_root()
if str(AGI_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(AGI_REPO_ROOT))

from experiments.genomic_agent.highres_fluid_genetics import (  # noqa: E402
    VAL_DEV_SEEDS,
    _sample_cauchy_pos,
    _sample_norm_unit,
    build_dynamic_dev_stream,
    dynamic_dev_seeds,
    update_shade_memory,
)
from experiments.genomic_agent.kernel_fluid_kernel import (  # noqa: E402
    default_motor_coords,
    default_sensory_coords,
)
from experiments.genomic_agent.litmus_worlds import (  # noqa: E402
    PHASE_CUE1,
    PHASE_READY,
    TemporalXORDistractorConfig,
    TemporalXORDistractorWorld,
)
from experiments.genomic_agent.minimal_ablation_study import (  # noqa: E402
    _paired_comparison,
    _summarize_vector,
)
from experiments.genomic_agent.world import EVAL_WORLD_SEEDS  # noqa: E402


# ---------------------------------------------------------------------------
# Constants & Clean 18D Interpretable Genome
# ---------------------------------------------------------------------------

MAC_N: int = 8
MAC_CELLS: int = 512
PORT_DIM: int = 16
ACTION_DIM: int = 4
T1_DIM: int = 18

# Fixed non-degenerate physics constants
FIXED_C_S: float = 1.0
FIXED_GAMMA_P: float = 0.05
FIXED_J_SAT: float = 0.1
FIXED_V_SAT: float = 0.05
FIXED_V_SAT_PL: float = 0.05
FIXED_LAM_TH: float = 1e-4

T1_GENOME_NAMES: tuple[str, ...] = (
    # Fast neural tissue (6D)
    "d_ticks_raw",
    "lam_u_raw",
    "h_target_raw",
    "eta_th_raw",
    "lam_hbar_raw",
    "l_syn_raw",
    # 3-factor local plasticity (5D)
    "sigma_w0_raw",
    "headroom_raw",
    "eta_w_raw",
    "lam_e_raw",
    "lam_r_raw",
    # Slow closed-box fluid & coupling (7D)
    "nu_raw",
    "mu_visc_raw",
    "mu_adv_raw",
    "c_f_pos",
    "c_f_neg",
    "c_alpha",
    "beta_flow_pl_raw",
)

_SPEC_CACHE: dict[str, dict[str, torch.Tensor]] = {}


def make_t1_init_center() -> torch.Tensor:
    """Sensible, physically balanced 18D initialization center."""
    return torch.tensor(
        [
            -0.5,   # d_ticks ~ 7 (in [2, 16])
            0.0,    # lam_u = 0.5
            -0.8,   # h_target ~ 0.13
            0.0,    # eta_th ~ 5e-4
            0.0,    # lam_hbar ~ 2e-4
            0.2,    # l_syn ~ 0.18
            0.0,    # sigma_w0 = 0.35
            0.0,    # headroom = 1.2 -> w_scale = 0.77
            0.0,    # eta_w = 0.02
            -1.0,   # lam_e ~ 0.27
            -1.5,   # lam_r ~ 0.04
            -1.4,   # nu ~ 0.19 (slow fluid damping -> persistent vortex memory!)
            0.0,    # mu_visc ~ 0.02
            0.0,    # mu_adv ~ 0.30
            1.5,    # c_f_pos (unbounded body force push)
            -0.5,   # c_f_neg (unbounded inhibited force/drag)
            2.0,    # c_alpha (directional routing gain)
            0.5,    # beta_flow_pl ~ 0.62
        ],
        dtype=torch.float32,
    )


def decode_t1_genome(
    raw_g: torch.Tensor,
    *,
    max_d: int = 16,
    max_lsyn: float = 0.0,
) -> dict[str, torch.Tensor]:
    """Decode raw unconstrained 18D vector into physical parameters."""
    g = raw_g.to(dtype=torch.float32)
    md = max(2, int(max_d))
    d_ticks = torch.round(2.0 + float(md - 2) * torch.sigmoid(g[..., 0])).to(torch.int64).clamp(2, md)
    lam_u = torch.sigmoid(g[..., 1]).clamp(1e-4, 1.0 - 1e-4)
    h_target = 0.01 + 0.39 * torch.sigmoid(g[..., 2])
    eta_th = 0.0005 * torch.exp(g[..., 3].clamp(-4.0, 5.0))
    lam_hbar = 0.0002 * torch.exp(g[..., 4].clamp(-4.0, 5.0))
    l_syn = 0.15 * torch.exp(g[..., 5].clamp(-3.0, 3.0))
    if max_lsyn > 0.0:
        l_syn = l_syn.clamp(max=float(max_lsyn))

    sigma_w0 = 0.35 * torch.exp(g[..., 6].clamp(-4.0, 4.0))
    headroom = 0.2 + torch.exp(g[..., 7].clamp(-4.0, 4.0))
    w_scale = sigma_w0 * (1.0 + headroom)
    eta_w = 0.02 * torch.exp(g[..., 8].clamp(-5.0, 4.0))
    lam_e = torch.sigmoid(g[..., 9]).clamp(1e-4, 1.0 - 1e-4)
    lam_r = 0.005 + 0.195 * torch.sigmoid(g[..., 10])

    nu = 0.01 + 0.89 * torch.sigmoid(g[..., 11])
    mu_visc = 0.02 * torch.exp(g[..., 12].clamp(-5.0, 4.0))
    mu_adv = 0.30 * torch.exp(g[..., 13].clamp(-5.0, 4.0))
    c_f_pos = g[..., 14].clamp(-25.0, 25.0)
    c_f_neg = g[..., 15].clamp(-25.0, 25.0)
    c_alpha = g[..., 16].clamp(-25.0, 25.0)
    beta_flow_pl = torch.sigmoid(g[..., 17])

    return {
        "d_ticks": d_ticks,
        "lam_u": lam_u,
        "h_target": h_target,
        "eta_th": eta_th,
        "lam_hbar": lam_hbar,
        "l_syn": l_syn,
        "sigma_w0": sigma_w0,
        "headroom": headroom,
        "w_scale": w_scale,
        "eta_w": eta_w,
        "lam_e": lam_e,
        "lam_r": lam_r,
        "nu": nu,
        "mu_visc": mu_visc,
        "mu_adv": mu_adv,
        "c_f_pos": c_f_pos,
        "c_f_neg": c_f_neg,
        "c_alpha": c_alpha,
        "beta_flow_pl": beta_flow_pl,
    }


def format_decoded_t1_genome(raw_g: torch.Tensor, *, max_d: int = 16, max_lsyn: float = 0.0) -> dict[str, Any]:
    dec = decode_t1_genome(raw_g.detach().cpu(), max_d=max_d, max_lsyn=max_lsyn)
    out: dict[str, Any] = {}
    for k, v in dec.items():
        val = v.item()
        out[k] = int(val) if k == "d_ticks" else round(float(val), 6)
    return out


# ---------------------------------------------------------------------------
# Environment Streams (`mirror_s_long` & `mirror_a`)
# ---------------------------------------------------------------------------

@dataclass
class T1Stream:
    world_tag: str
    split: str
    unit_seeds: list[int]
    b_unit: int
    total_ticks: int
    era_len: int
    r_hit: float
    r_miss: float
    r_off: float
    obs_unit: torch.Tensor     # (T, b_unit, 16)
    target_unit: torch.Tensor  # (T, b_unit)
    ready_unit: torch.Tensor   # (T, b_unit) bool
    phase_unit: torch.Tensor | None  # (T, b_unit) uint8 for mirror_a


def build_t1_stream(
    world_tag: str,
    world_seeds: list[int] | tuple[int, ...],
    *,
    split: str = "dev",
    era_len: int = 1200,
    device: torch.device,
) -> T1Stream:
    seeds_l = [int(s) for s in world_seeds]
    tag = str(world_tag)
    if tag == "mirror_s_long":
        s = build_dynamic_dev_stream(tag, seeds_l, split=split, era_len=int(era_len), device=device)
        return T1Stream(
            world_tag=tag,
            split=split,
            unit_seeds=seeds_l,
            b_unit=int(s.b_unit),
            total_ticks=int(s.total_ticks),
            era_len=int(era_len),
            r_hit=float(s.r_hit),
            r_miss=float(s.r_miss),
            r_off=float(s.r_off),
            obs_unit=s.obs_unit.contiguous(),
            target_unit=s.target_unit.contiguous(),
            ready_unit=s.ready_unit.contiguous(),
            phase_unit=None,
        )

    if tag != "mirror_a":
        raise ValueError(f"Unsupported world_tag={world_tag!r}; expected 'mirror_s_long' or 'mirror_a'")

    e_l = int(era_len)
    cfg = TemporalXORDistractorConfig(
        port_dim=PORT_DIM,
        action_dim=ACTION_DIM,
        era_lengths=(e_l, e_l, e_l),
        delay_choices=(1, 2),
        reward_offset=0.0,
    )
    w_ref = TemporalXORDistractorWorld(seeds_l, split=split, config=cfg, device="cpu")
    b_unit = len(seeds_l)
    tot_t = int(cfg.total_ticks)

    obs_cpu = torch.empty((tot_t, b_unit, PORT_DIM), dtype=torch.float32)
    tgt_cpu = torch.empty((tot_t, b_unit), dtype=torch.long)
    ready_cpu = torch.empty((tot_t, b_unit), dtype=torch.bool)
    phase_cpu = torch.empty((tot_t, b_unit), dtype=torch.uint8)

    b_idx = torch.arange(b_unit, dtype=torch.long)
    inv_act_perm = torch.argsort(w_ref.action_perm, dim=1)
    zero_act = torch.zeros((b_unit,), dtype=torch.long)

    obs = w_ref.reset()
    for t in range(tot_t):
        obs_cpu[t].copy_(obs)
        phase_cpu[t].copy_(w_ref.phase.to(torch.uint8))
        ready_cpu[t].copy_(w_ref.phase == PHASE_READY)
        xor_cls = ((w_ref.c1 * w_ref.c2) > 0.0).long()
        canon_tgt = w_ref._target_tbl[b_idx, w_ref.current_era(), xor_cls]
        tgt_cpu[t].copy_(inv_act_perm[b_idx, canon_tgt])
        obs, _, _ = w_ref.step(zero_act)
    w_ref.reset()

    return T1Stream(
        world_tag=tag,
        split=split,
        unit_seeds=seeds_l,
        b_unit=b_unit,
        total_ticks=tot_t,
        era_len=e_l,
        r_hit=float(cfg.hit_reward),
        r_miss=float(cfg.miss_penalty),
        r_off=0.0,
        obs_unit=obs_cpu.to(device=device).contiguous(),
        target_unit=tgt_cpu.to(device=device).contiguous(),
        ready_unit=ready_cpu.to(device=device).contiguous(),
        phase_unit=phase_cpu.to(device=device).contiguous(),
    )


# ---------------------------------------------------------------------------
# Closed-Box [0, 1]^3 8x8x8 MAC Spectral Navier-Stokes Solver (V4 Physics)
# ---------------------------------------------------------------------------

def _get_box_spectral_tables(device: torch.device) -> dict[str, torch.Tensor]:
    key = str(device)
    if key in _SPEC_CACHE:
        return _SPEC_CACHE[key]

    n = MAC_N
    inv_h2 = float(n * n)
    m = np.arange(n, dtype=np.float64)[:, None]
    i = np.arange(n, dtype=np.float64)[None, :]
    scale_n = np.where(m == 0, math.sqrt(1.0 / n), 0.5)
    q_dct2 = (scale_n * np.cos(math.pi * m * (i + 0.5) / n)).astype(np.float32)
    lam_n = (4.0 * inv_h2 * (np.sin(math.pi * np.arange(n, dtype=np.float64) / (2.0 * n)) ** 2)).astype(np.float32)

    m7 = np.arange(1, n, dtype=np.float64)[:, None]
    k7 = np.arange(1, n, dtype=np.float64)[None, :]
    q_dst1 = (0.5 * np.sin(math.pi * m7 * k7 / n)).astype(np.float32)
    lam_d = (4.0 * inv_h2 * (np.sin(math.pi * np.arange(1, n, dtype=np.float64) / (2.0 * n)) ** 2)).astype(np.float32)
    dx_eig = (16.0 * np.sin(math.pi * np.arange(1, n, dtype=np.float64) / 16.0)).astype(np.float32)

    gx = np.arange(n, dtype=np.float32)
    xc_3d = torch.from_numpy((gx + 0.5) * 0.125)[:, None, None].expand(n, n, n).to(device)
    yc_3d = torch.from_numpy((gx + 0.5) * 0.125)[None, :, None].expand(n, n, n).to(device)
    zc_3d = torch.from_numpy((gx + 0.5) * 0.125)[None, None, :].expand(n, n, n).to(device)
    xf_3d = torch.from_numpy(gx * 0.125)[:, None, None].expand(n, n, n).to(device)
    yf_3d = torch.from_numpy(gx * 0.125)[None, :, None].expand(n, n, n).to(device)
    zf_3d = torch.from_numpy(gx * 0.125)[None, None, :].expand(n, n, n).to(device)

    lam_d_t = torch.from_numpy(lam_d).to(device)
    lam_n_t = torch.from_numpy(lam_n).to(device)
    tables = {
        "q_dct2": torch.from_numpy(q_dct2).to(device),
        "q_dst1": torch.from_numpy(q_dst1).to(device),
        "dx_eig": torch.from_numpy(dx_eig).to(device),
        "lam_vx": lam_d_t[None, :, None, None] + lam_n_t[None, None, :, None] + lam_n_t[None, None, None, :],
        "lam_vy": lam_n_t[None, :, None, None] + lam_d_t[None, None, :, None] + lam_n_t[None, None, None, :],
        "lam_vz": lam_n_t[None, :, None, None] + lam_n_t[None, None, :, None] + lam_d_t[None, None, None, :],
        "lam_3d": lam_n_t[None, :, None, None] + lam_n_t[None, None, :, None] + lam_n_t[None, None, None, :],
        "xc_1": xc_3d[1:].reshape(1, 448),
        "yc_1": yc_3d[1:].reshape(1, 448),
        "zc_1": zc_3d[1:].reshape(1, 448),
        "xf_1": xf_3d[1:].reshape(1, 448),
        "xc_2": xc_3d[:, 1:, :].reshape(1, 448),
        "yc_2": yc_3d[:, 1:, :].reshape(1, 448),
        "zc_2": zc_3d[:, 1:, :].reshape(1, 448),
        "yf_2": yf_3d[:, 1:, :].reshape(1, 448),
        "xc_3": xc_3d[:, :, 1:].reshape(1, 448),
        "yc_3": yc_3d[:, :, 1:].reshape(1, 448),
        "zc_3": zc_3d[:, :, 1:].reshape(1, 448),
        "zf_3": zf_3d[:, :, 1:].reshape(1, 448),
    }
    _SPEC_CACHE[key] = tables
    return tables


def _sample_box_face(
    field: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    z: torch.Tensor,
    axis: str,
) -> torch.Tensor:
    b = int(field.shape[0])
    b_idx = torch.arange(b, device=field.device)[:, None]

    def _c(coord: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s = torch.clamp(coord * 8.0 - 0.5, 0.0, 7.0)
        i0 = torch.clamp(torch.floor(s).to(torch.long), 0, 6)
        return i0, i0 + 1, s - i0.to(torch.float32)

    def _f(coord: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s = torch.clamp(coord * 8.0, 0.0, 8.0)
        i0 = torch.clamp(torch.floor(s).to(torch.long), 0, 7)
        return i0, i0 + 1, s - i0.to(torch.float32)

    if axis == "x":
        i0, i1, tx = _f(x); j0, j1, ty = _c(y); k0, k1, tz = _c(z)
        zx = torch.zeros((b, 1, 8, 8), dtype=field.dtype, device=field.device)
        pad = torch.cat([zx, field[:, 1:, :, :], zx], dim=1)
    elif axis == "y":
        i0, i1, tx = _c(x); j0, j1, ty = _f(y); k0, k1, tz = _c(z)
        zy = torch.zeros((b, 8, 1, 8), dtype=field.dtype, device=field.device)
        pad = torch.cat([zy, field[:, :, 1:, :], zy], dim=2)
    else:
        i0, i1, tx = _c(x); j0, j1, ty = _c(y); k0, k1, tz = _f(z)
        zz = torch.zeros((b, 8, 8, 1), dtype=field.dtype, device=field.device)
        pad = torch.cat([zz, field[:, :, :, 1:], zz], dim=3)

    wx0, wy0, wz0 = 1.0 - tx, 1.0 - ty, 1.0 - tz
    v00 = wz0 * pad[b_idx, i0, j0, k0] + tz * pad[b_idx, i0, j0, k1]
    v01 = wz0 * pad[b_idx, i0, j1, k0] + tz * pad[b_idx, i0, j1, k1]
    v10 = wz0 * pad[b_idx, i1, j0, k0] + tz * pad[b_idx, i1, j0, k1]
    v11 = wz0 * pad[b_idx, i1, j1, k0] + tz * pad[b_idx, i1, j1, k1]
    return wx0 * (wy0 * v00 + ty * v01) + tx * (wy0 * v10 + ty * v11)


def mac_box_ns_step(
    *,
    p_grid: torch.Tensor,
    vx: torch.Tensor,
    vy: torch.Tensor,
    vz: torch.Tensor,
    fc_x: torch.Tensor,
    fc_y: torch.Tensor,
    fc_z: torch.Tensor,
    fc_d: torch.Tensor,
    nu: torch.Tensor,
    gamma_p: float,
    c_s: float,
    mu_visc: torch.Tensor,
    mu_adv: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Advance closed-box [0, 1]^3 8x8x8 staggered MAC Navier-Stokes by 1 macro-step."""
    dev = p_grid.device
    b = int(p_grid.shape[0])
    sp = _get_box_spectral_tables(dev)
    q_dct2, q_dst1, dx_eig = sp["q_dct2"], sp["q_dst1"], sp["dx_eig"]

    vx_pad = torch.cat([vx, torch.zeros((b, 1, 8, 8), dtype=vx.dtype, device=dev)], dim=1)
    vy_pad = torch.cat([vy, torch.zeros((b, 8, 1, 8), dtype=vy.dtype, device=dev)], dim=2)
    vz_pad = torch.cat([vz, torch.zeros((b, 8, 8, 1), dtype=vz.dtype, device=dev)], dim=3)
    ma = mu_adv[:, None]
    om_nu = (1.0 - nu)[:, None, None, None]

    # vx faces ix=1..7
    uy_at_x = 0.25 * (vy_pad[:, :-1, :-1, :] + vy_pad[:, 1:, :-1, :] + vy_pad[:, :-1, 1:, :] + vy_pad[:, 1:, 1:, :])
    uz_at_x = 0.25 * (vz_pad[:, :-1, :, :-1] + vz_pad[:, 1:, :, :-1] + vz_pad[:, :-1, :, 1:] + vz_pad[:, 1:, :, 1:])
    adv_vx_int = _sample_box_face(
        vx,
        torch.clamp(sp["xf_1"] - ma * vx[:, 1:, :, :].reshape(b, 448), 0.0, 1.0),
        torch.clamp(sp["yc_1"] - ma * uy_at_x.reshape(b, 448), 0.0, 1.0),
        torch.clamp(sp["zc_1"] - ma * uz_at_x.reshape(b, 448), 0.0, 1.0),
        "x",
    ).reshape(b, 7, 8, 8)
    adv_vx = torch.cat(
        [
            torch.zeros((b, 1, 8, 8), dtype=vx.dtype, device=dev),
            om_nu * torch.exp(-0.5 * (fc_d[:, :-1] + fc_d[:, 1:])) * adv_vx_int + 0.5 * (fc_x[:, :-1] + fc_x[:, 1:]),
        ],
        dim=1,
    )

    # vy faces iy=1..7
    ux_at_y = 0.25 * (vx_pad[:, :-1, :-1, :] + vx_pad[:, 1:, :-1, :] + vx_pad[:, :-1, 1:, :] + vx_pad[:, 1:, 1:, :])
    uz_at_y = 0.25 * (vz_pad[:, :, :-1, :-1] + vz_pad[:, :, 1:, :-1] + vz_pad[:, :, :-1, 1:] + vz_pad[:, :, 1:, 1:])
    adv_vy_int = _sample_box_face(
        vy,
        torch.clamp(sp["xc_2"] - ma * ux_at_y.reshape(b, 448), 0.0, 1.0),
        torch.clamp(sp["yf_2"] - ma * vy[:, :, 1:, :].reshape(b, 448), 0.0, 1.0),
        torch.clamp(sp["zc_2"] - ma * uz_at_y.reshape(b, 448), 0.0, 1.0),
        "y",
    ).reshape(b, 8, 7, 8)
    adv_vy = torch.cat(
        [
            torch.zeros((b, 8, 1, 8), dtype=vy.dtype, device=dev),
            om_nu * torch.exp(-0.5 * (fc_d[:, :, :-1] + fc_d[:, :, 1:])) * adv_vy_int + 0.5 * (fc_y[:, :, :-1] + fc_y[:, :, 1:]),
        ],
        dim=2,
    )

    # vz faces iz=1..7
    ux_at_z = 0.25 * (vx_pad[:, :-1, :, :-1] + vx_pad[:, 1:, :, :-1] + vx_pad[:, :-1, :, 1:] + vx_pad[:, 1:, :, 1:])
    uy_at_z = 0.25 * (vy_pad[:, :, :-1, :-1] + vy_pad[:, :, 1:, :-1] + vy_pad[:, :, :-1, 1:] + vy_pad[:, :, 1:, 1:])
    adv_vz_int = _sample_box_face(
        vz,
        torch.clamp(sp["xc_3"] - ma * ux_at_z.reshape(b, 448), 0.0, 1.0),
        torch.clamp(sp["yc_3"] - ma * uy_at_z.reshape(b, 448), 0.0, 1.0),
        torch.clamp(sp["zf_3"] - ma * vz[:, :, :, 1:].reshape(b, 448), 0.0, 1.0),
        "z",
    ).reshape(b, 8, 8, 7)
    adv_vz = torch.cat(
        [
            torch.zeros((b, 8, 8, 1), dtype=vz.dtype, device=dev),
            om_nu * torch.exp(-0.5 * (fc_d[:, :, :, :-1] + fc_d[:, :, :, 1:])) * adv_vz_int
            + 0.5 * (fc_z[:, :, :, :-1] + fc_z[:, :, :, 1:]),
        ],
        dim=3,
    )

    mv = mu_visc[:, None, None, None]
    vx_h_int = torch.einsum("mi,nj,pk,bijk->bmnp", q_dst1, q_dct2, q_dct2, adv_vx[:, 1:]) / (1.0 + mv * sp["lam_vx"])
    vy_h_int = torch.einsum("mi,nj,pk,bijk->bmnp", q_dct2, q_dst1, q_dct2, adv_vy[:, :, 1:]) / (1.0 + mv * sp["lam_vy"])
    vz_h_int = torch.einsum("mi,nj,pk,bijk->bmnp", q_dct2, q_dct2, q_dst1, adv_vz[:, :, :, 1:]) / (1.0 + mv * sp["lam_vz"])

    p_hat = torch.einsum("mi,nj,pk,bijk->bmnp", q_dct2, q_dct2, q_dct2, (1.0 - float(gamma_p)) * p_grid)
    d_hat = torch.zeros_like(p_hat)
    d_hat[:, 1:, :, :] = d_hat[:, 1:, :, :] + dx_eig[None, :, None, None] * vx_h_int
    d_hat[:, :, 1:, :] = d_hat[:, :, 1:, :] + dx_eig[None, None, :, None] * vy_h_int
    d_hat[:, :, :, 1:] = d_hat[:, :, :, 1:] + dx_eig[None, None, None, :] * vz_h_int

    q_hat = (p_hat - float(c_s) * d_hat) / (1.0 + (float(c_s) ** 2) * sp["lam_3d"])
    q_hat[:, 0, 0, 0] = p_hat[:, 0, 0, 0]

    vx_hn = vx_h_int + float(c_s) * dx_eig[None, :, None, None] * q_hat[:, 1:, :, :]
    vy_hn = vy_h_int + float(c_s) * dx_eig[None, None, :, None] * q_hat[:, :, 1:, :]
    vz_hn = vz_h_int + float(c_s) * dx_eig[None, None, None, :] * q_hat[:, :, :, 1:]

    z_x = torch.zeros((b, 1, 8, 8), dtype=vx.dtype, device=dev)
    z_y = torch.zeros((b, 8, 1, 8), dtype=vy.dtype, device=dev)
    z_z = torch.zeros((b, 8, 8, 1), dtype=vz.dtype, device=dev)
    vx_n = torch.cat([z_x, torch.einsum("mi,nj,pk,bmnp->bijk", q_dst1, q_dct2, q_dct2, vx_hn)], dim=1)
    vy_n = torch.cat([z_y, torch.einsum("mi,nj,pk,bmnp->bijk", q_dct2, q_dst1, q_dct2, vy_hn)], dim=2)
    vz_n = torch.cat([z_z, torch.einsum("mi,nj,pk,bmnp->bijk", q_dct2, q_dct2, q_dst1, vz_hn)], dim=3)
    p_n = torch.einsum("mi,nj,pk,bmnp->bijk", q_dct2, q_dct2, q_dct2, q_hat)
    return p_n, vx_n, vy_n, vz_n


def compute_box_flow_diagnostics(
    vx: torch.Tensor,
    vy: torch.Tensor,
    vz: torch.Tensor,
    vel_tis: torch.Tensor,
) -> dict[str, float]:
    """Compute divergence, 3D curl vorticity, axial energy fraction, and spatial diversity."""
    b = int(vx.shape[0])
    vx_pad = torch.cat([vx, torch.zeros((b, 1, 8, 8), dtype=vx.dtype, device=vx.device)], dim=1)
    vy_pad = torch.cat([vy, torch.zeros((b, 8, 1, 8), dtype=vy.dtype, device=vy.device)], dim=2)
    vz_pad = torch.cat([vz, torch.zeros((b, 8, 8, 1), dtype=vz.dtype, device=vz.device)], dim=3)

    h_inv = float(MAC_N)
    div = ((vx_pad[:, 1:] - vx_pad[:, :-1]) + (vy_pad[:, :, 1:] - vy_pad[:, :, :-1]) + (vz_pad[:, :, :, 1:] - vz_pad[:, :, :, :-1])) * h_inv
    div_rms = float(torch.sqrt((div * div).mean()).item())

    # Staggered interior edge vorticity (B, 7, 7, 7)
    cx = ((vz[:, 1:, 1:, 1:] - vz[:, 1:, :-1, 1:]) - (vy[:, 1:, 1:, 1:] - vy[:, 1:, 1:, :-1])) * h_inv
    cy = ((vx[:, 1:, 1:, 1:] - vx[:, 1:, 1:, :-1]) - (vz[:, 1:, 1:, 1:] - vz[:, :-1, 1:, 1:])) * h_inv
    cz = ((vy[:, 1:, 1:, 1:] - vy[:, :-1, 1:, 1:]) - (vx[:, 1:, 1:, 1:] - vx[:, 1:, :-1, 1:])) * h_inv
    curl_rms = float(torch.sqrt((cx * cx + cy * cy + cz * cz).mean()).item())

    # Energy fraction along x / y / z at tissue cells
    vx_c = 0.5 * (vx_pad[:, :-1] + vx_pad[:, 1:])
    vy_c = 0.5 * (vy_pad[:, :, :-1] + vy_pad[:, :, 1:])
    vz_c = 0.5 * (vz_pad[:, :, :, :-1] + vz_pad[:, :, :, 1:])
    ex = float((vx_c * vx_c).mean().item())
    ey = float((vy_c * vy_c).mean().item())
    ez = float((vz_c * vz_c).mean().item())
    vx_efrac = ex / max(1e-12, ex + ey + ez)

    vnorm = torch.sqrt((vel_tis * vel_tis).sum(dim=-1))
    v_norm_mean = float(vnorm.mean().item())
    v_unit = vel_tis / vnorm.clamp_min(1e-8)[..., None]
    mean_dir = v_unit.mean(dim=1)
    dir_align = float(torch.sqrt((mean_dir * mean_dir).sum(dim=-1)).mean().item())
    spatial_div = max(0.0, 1.0 - dir_align) if v_norm_mean > 1e-8 else 0.0

    return {
        "div_rms": div_rms,
        "curl_rms": curl_rms,
        "vx_energy_frac": vx_efrac,
        "spatial_dir_diversity": spatial_div,
        "v_norm_mean": v_norm_mean,
    }


# ---------------------------------------------------------------------------
# Tissue Geometry, State Initialization, and (S+M) Dual-Permutation
# ---------------------------------------------------------------------------

def init_t1_batch(
    *,
    raw_genomes: torch.Tensor,
    birth_seeds: list[int],
    n_mid: int = 192,
    k_syn: int = 32,
    max_d: int = 16,
    max_lsyn: float = 0.0,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Build Euclidean closed-box [0, 1]^3 geometry and initial state buffers."""
    b_size = int(raw_genomes.shape[0])
    if len(birth_seeds) != b_size:
        raise ValueError(f"birth_seeds len ({len(birth_seeds)}) != batch ({b_size})")

    n_tis = int(n_mid) + ACTION_DIM
    n_src = PORT_DIM + n_tis
    dec = decode_t1_genome(raw_genomes.to(device=device, dtype=torch.float32), max_d=max_d, max_lsyn=max_lsyn)

    pos_s_1 = default_sensory_coords(PORT_DIM, 3, device=torch.device("cpu"))
    pos_m_1 = default_motor_coords(ACTION_DIM, 3, device=torch.device("cpu"))
    pos_s = pos_s_1[None, :, :].expand(b_size, PORT_DIM, 3).to(device=device).contiguous()

    pos_mid_l, zw_l = [], []
    for sk in birth_seeds:
        g = torch.Generator(device="cpu").manual_seed(int(sk))
        pos_mid_l.append(torch.rand((int(n_mid), 3), generator=g, dtype=torch.float32))
        zw_l.append(torch.randn((n_tis, int(k_syn)), generator=g, dtype=torch.float32))
    pos_mid = torch.stack(pos_mid_l, dim=0).to(device=device)
    pos_m = pos_m_1[None, :, :].expand(b_size, ACTION_DIM, 3).to(device=device).contiguous()
    pos_tis = torch.cat([pos_mid, pos_m], dim=1)
    pos_src = torch.cat([pos_s, pos_tis], dim=1)  # (B, n_src, 3)

    # Pure Euclidean K-NN with zero self-loops and zero S->M direct shortcuts
    d_ts = pos_src[:, None, :, :] - pos_tis[:, :, None, :]  # src - dst
    d2_ts = (d_ts * d_ts).sum(dim=-1)
    ti = torch.arange(n_tis, dtype=torch.long, device=device)
    d2_ts[:, ti, PORT_DIM + ti] = float("inf")
    d2_ts[:, int(n_mid) :, :PORT_DIM] = float("inf")
    syn_d2, syn_nb = torch.topk(d2_ts, int(k_syn), dim=-1, largest=False, sorted=True)

    b_idx = torch.arange(b_size, device=device)[:, None, None]
    vec_ji = pos_tis[:, :, None, :] - pos_src[b_idx, syn_nb]  # src -> dst flow alignment vector
    dist_ji = torch.sqrt((vec_ji * vec_ji).sum(dim=-1, keepdim=True).clamp_min(1e-12))
    u_ji = vec_ji / dist_ji

    l_syn2 = (2.0 * (dec["l_syn"] ** 2))[:, None, None]
    raw_k = torch.exp(-syn_d2 / l_syn2.clamp_min(1e-12))
    inv_z = 1.0 / torch.sqrt((raw_k * raw_k).sum(dim=-1, keepdim=True).clamp_min(1e-12))
    k_syn_hat = raw_k * inv_z

    zw = torch.stack(zw_l, dim=0).to(device=device)
    W = dec["sigma_w0"][:, None, None] * inv_z * zw

    # Clamped [0, 1]^3 trilinear P2G scatter weights (B, n_tis, 8)
    px_t, py_t, pz_t = pos_tis[..., 0], pos_tis[..., 1], pos_tis[..., 2]
    sx = torch.clamp(px_t * 8.0 - 0.5, 0.0, 7.0)
    sy = torch.clamp(py_t * 8.0 - 0.5, 0.0, 7.0)
    sz = torch.clamp(pz_t * 8.0 - 0.5, 0.0, 7.0)
    i0 = torch.clamp(torch.floor(sx).to(torch.long), 0, 6); tx = sx - i0.to(torch.float32); i1 = i0 + 1
    j0 = torch.clamp(torch.floor(sy).to(torch.long), 0, 6); ty = sy - j0.to(torch.float32); j1 = j0 + 1
    k0 = torch.clamp(torch.floor(sz).to(torch.long), 0, 6); tz = sz - k0.to(torch.float32); k1 = k0 + 1
    wx0, wy0, wz0 = 1.0 - tx, 1.0 - ty, 1.0 - tz
    p2g_idx = torch.stack(
        [
            (i0 << 6) | (j0 << 3) | k0,
            (i0 << 6) | (j0 << 3) | k1,
            (i0 << 6) | (j1 << 3) | k0,
            (i0 << 6) | (j1 << 3) | k1,
            (i1 << 6) | (j0 << 3) | k0,
            (i1 << 6) | (j0 << 3) | k1,
            (i1 << 6) | (j1 << 3) | k0,
            (i1 << 6) | (j1 << 3) | k1,
        ],
        dim=-1,
    )
    p2g_w = torch.stack(
        [
            wx0 * wy0 * wz0,
            wx0 * wy0 * tz,
            wx0 * ty * wz0,
            wx0 * ty * tz,
            tx * wy0 * wz0,
            tx * wy0 * tz,
            tx * ty * wz0,
            tx * ty * tz,
        ],
        dim=-1,
    )

    state = {
        "W": W,
        "e_mat": torch.zeros_like(W),
        "u": torch.zeros((b_size, n_tis), dtype=torch.float32, device=device),
        "h": torch.zeros((b_size, n_tis), dtype=torch.float32, device=device),
        "theta": torch.zeros((b_size, n_tis), dtype=torch.float32, device=device),
        "h_bar": torch.zeros((b_size, n_tis), dtype=torch.float32, device=device),
        "vel": torch.zeros((b_size, n_tis, 3), dtype=torch.float32, device=device),
        "grid_p": torch.zeros((b_size, 8, 8, 8), dtype=torch.float32, device=device),
        "grid_vx": torch.zeros((b_size, 8, 8, 8), dtype=torch.float32, device=device),
        "grid_vy": torch.zeros((b_size, 8, 8, 8), dtype=torch.float32, device=device),
        "grid_vz": torch.zeros((b_size, 8, 8, 8), dtype=torch.float32, device=device),
        "r_bar": torch.zeros((b_size,), dtype=torch.float32, device=device),
    }
    geom: dict[str, Any] = {
        "n_mid": int(n_mid),
        "k_syn": int(k_syn),
        "n_tis": n_tis,
        "n_src": n_src,
        "pos_tis": pos_tis,
        "syn_nb": syn_nb,
        "u_ji": u_ji,
        "k_syn_hat": k_syn_hat,
        "p2g_idx": p2g_idx,
        "p2g_w": p2g_w,
        "s_to_m_shortcuts": int((syn_nb[:, int(n_mid) :, :] < PORT_DIM).sum().item()),
        **dec,
    }
    return state, geom


def permute_t1_state_and_params(
    state: dict[str, torch.Tensor],
    geom: dict[str, Any],
    perm_mid: torch.Tensor,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Permute intermediate neurons (leaving S and M order intact) for equivariance testing."""
    n_mid = int(geom["n_mid"])
    dev = geom["pos_tis"].device
    pm = perm_mid.to(device=dev, dtype=torch.long)
    tis_perm = torch.cat([pm, torch.arange(n_mid, n_mid + ACTION_DIM, device=dev, dtype=torch.long)])
    src_perm = torch.cat([torch.arange(PORT_DIM, device=dev, dtype=torch.long), PORT_DIM + tis_perm])
    inv_src = torch.argsort(src_perm)

    new_state = {
        "W": state["W"][:, tis_perm, :].clone(),
        "e_mat": state["e_mat"][:, tis_perm, :].clone(),
        "u": state["u"][:, tis_perm].clone(),
        "h": state["h"][:, tis_perm].clone(),
        "theta": state["theta"][:, tis_perm].clone(),
        "h_bar": state["h_bar"][:, tis_perm].clone(),
        "vel": state["vel"][:, tis_perm, :].clone(),
        "grid_p": state["grid_p"].clone(),
        "grid_vx": state["grid_vx"].clone(),
        "grid_vy": state["grid_vy"].clone(),
        "grid_vz": state["grid_vz"].clone(),
        "r_bar": state["r_bar"].clone(),
    }
    new_geom = dict(geom)
    new_geom["pos_tis"] = geom["pos_tis"][:, tis_perm, :].clone()
    new_geom["syn_nb"] = inv_src[geom["syn_nb"][:, tis_perm, :]].clone()
    new_geom["u_ji"] = geom["u_ji"][:, tis_perm, :, :].clone()
    new_geom["k_syn_hat"] = geom["k_syn_hat"][:, tis_perm, :].clone()
    new_geom["p2g_idx"] = geom["p2g_idx"][:, tis_perm, :].clone()
    new_geom["p2g_w"] = geom["p2g_w"][:, tis_perm, :].clone()
    return new_state, new_geom


# ---------------------------------------------------------------------------
# Fast-Neuron + Slow-Recirculation Rollout & Metrics
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_t1_rollout(
    *,
    state: dict[str, torch.Tensor],
    geom: dict[str, Any],
    stream: T1Stream,
    k_start: int = 0,
    k_end: int | None = None,
    plastic: bool = True,
    frozen_fluid: bool = False,
    zero_force: bool = False,
    omit_cue1: bool = False,
    shuffled_rewards: torch.Tensor | None = None,
    fluid_substeps: int = 1,
    record_traces: bool = False,
) -> dict[str, Any]:
    """Run T1 rollout with fast neural settling and slow per-trial closed-box fluid update."""
    dev = state["W"].device
    b_size = int(state["W"].shape[0])
    n_mid = int(geom["n_mid"])
    n_tis = int(geom["n_tis"])
    t_end = int(stream.total_ticks if k_end is None else k_end)

    W = state["W"].clone()
    e_mat = state["e_mat"].clone()
    u = state["u"].clone()
    h = state["h"].clone()
    theta = state["theta"].clone()
    h_bar = state["h_bar"].clone()
    vel = state["vel"].clone()
    grid_p = state["grid_p"].clone()
    grid_vx = state["grid_vx"].clone()
    grid_vy = state["grid_vy"].clone()
    grid_vz = state["grid_vz"].clone()
    r_bar = state["r_bar"].clone()

    syn_nb = geom["syn_nb"]
    u_ji = geom["u_ji"]
    k_syn_hat = geom["k_syn_hat"]
    p2g_idx = geom["p2g_idx"]
    p2g_w = geom["p2g_w"]
    flat_p2g_idx = p2g_idx.reshape(b_size, -1)

    px_t, py_t, pz_t = geom["pos_tis"][..., 0], geom["pos_tis"][..., 1], geom["pos_tis"][..., 2]
    px_c = torch.clamp(px_t, 0.0625, 0.9375)
    py_c = torch.clamp(py_t, 0.0625, 0.9375)
    pz_c = torch.clamp(pz_t, 0.0625, 0.9375)

    lam_u = geom["lam_u"][:, None]
    h_target = geom["h_target"][:, None]
    eta_th = geom["eta_th"][:, None]
    lam_hbar = geom["lam_hbar"][:, None]
    w_scale = geom["w_scale"][:, None, None]
    eta_w = geom["eta_w"][:, None]
    lam_e = geom["lam_e"][:, None, None]
    lam_r = geom["lam_r"]
    nu = geom["nu"]
    mu_visc = geom["mu_visc"]
    mu_adv = geom["mu_adv"]
    cf_pos = geom["c_f_pos"][:, None]
    cf_neg = geom["c_f_neg"][:, None]
    c_alpha = geom["c_alpha"][:, None, None]
    bfpl = geom["beta_flow_pl"][:, None]

    d_ticks = geom["d_ticks"].reshape(b_size)
    max_d = int(d_ticks.max().item())
    inv_dticks = 1.0 / d_ticks.to(torch.float32)[:, None, None]
    b_idx = torch.arange(b_size, device=dev)[:, None, None]
    b_world = torch.arange(b_size, device=dev) % int(stream.b_unit)

    n_k = t_end - int(k_start)
    rec_rew = torch.empty((n_k, b_size), dtype=torch.float32, device=dev) if record_traces else None
    rec_cm = torch.empty((n_k, b_size), dtype=torch.bool, device=dev) if record_traces else None
    rec_ht = torch.empty((n_k, b_size), dtype=torch.bool, device=dev) if record_traces else None

    r_sum = torch.zeros((b_size,), dtype=torch.float32, device=dev)
    dead_cnt = torch.zeros((b_size,), dtype=torch.float32, device=dev)
    rdy_cnt = torch.zeros((b_size,), dtype=torch.float32, device=dev)

    vnorm = torch.sqrt((vel * vel).sum(dim=-1))
    vsat2 = FIXED_V_SAT * FIXED_V_SAT
    vsatpl2 = FIXED_V_SAT_PL * FIXED_V_SAT_PL
    jsat2 = FIXED_J_SAT * FIXED_J_SAT
    om_lth = 1.0 - FIXED_LAM_TH

    substeps = max(1, int(fluid_substeps))

    for idx_k, k in enumerate(range(int(k_start), t_end)):
        x_k = stream.obs_unit[k, b_world]
        if omit_cue1 and stream.phase_unit is not None:
            is_cue1 = (stream.phase_unit[k, b_world] == PHASE_CUE1)[:, None]
            x_k = torch.where(is_cue1, torch.zeros_like(x_k), x_k)
        tgt_k = stream.target_unit[k, b_world]
        rdy_k = stream.ready_unit[k, b_world]

        # 1. Quasi-steady directional attention routing computed ONCE per trial
        vh = vel * torch.rsqrt((vel * vel).sum(dim=-1, keepdim=True) + vsat2)
        dot_a = c_alpha * (vh[:, :, None, :] * u_ji).sum(dim=-1)
        a_raw = torch.exp(dot_a - dot_a.amax(dim=-1, keepdim=True))
        a2_sum = ((k_syn_hat * a_raw) ** 2).sum(dim=-1, keepdim=True).clamp_min(1e-12)
        alpha_t = a_raw * torch.rsqrt(a2_sum)

        f_acc = torch.zeros((b_size, n_tis, 3), dtype=torch.float32, device=dev)
        d_acc = torch.zeros((b_size, n_tis), dtype=torch.float32, device=dev)

        # 2. Fast neural settling loop (`D` fast steps)
        for tau in range(max_d):
            act2 = (tau < d_ticks)[:, None]
            act3 = act2[:, :, None]

            src = torch.cat([x_k, h], dim=1)
            q_mat = alpha_t * src[b_idx, syn_nb]
            wke = k_syn_hat * W * q_mat
            syn = wke.sum(dim=-1)
            j_vec = (wke[..., None] * u_ji).sum(dim=2)

            u = torch.where(act2, (1.0 - lam_u) * u + lam_u * syn, u)
            u_eff = u + theta
            tu = torch.tanh(u_eff)
            hp = torch.clamp_min(tu, 0.0)
            hn = torch.clamp_min(-tu, 0.0)
            s_trace = hp - h_bar
            h_bar = torch.where(act2, (1.0 - lam_hbar) * h_bar + lam_hbar * hp, h_bar)
            h = torch.where(act2, hp, h)
            theta = torch.where(act2, om_lth * theta + eta_th * (h_target - hp), theta)

            if plastic:
                e_mat = torch.where(act3, (1.0 - lam_e) * e_mat + lam_e * (s_trace[:, :, None] * q_mat), e_mat)

            if not frozen_fluid and not zero_force:
                push = torch.clamp_min(cf_pos, 0.0) * hp + torch.clamp_min(cf_neg, 0.0) * hn
                damp = torch.clamp_min(-cf_pos, 0.0) * hp + torch.clamp_min(-cf_neg, 0.0) * hn
                j_norm_inv = torch.rsqrt((j_vec * j_vec).sum(dim=-1) + jsat2)
                f_neu = j_vec * (push * j_norm_inv)[..., None]
                f_acc = f_acc + torch.where(act3, f_neu, 0.0)
                d_acc = d_acc + torch.where(act2, damp, 0.0)

        # 3. Trial commit & 3-factor flow-gated plasticity
        u_eff = u + theta
        m_log = u_eff[:, n_mid:]
        act = torch.argmax(m_log, dim=-1)
        hit = rdy_k & (act == tgt_k)
        r_env = torch.where(rdy_k, torch.where(hit, float(stream.r_hit), float(stream.r_miss)), float(stream.r_off))

        r_sum = r_sum + r_env
        rdy_cnt = rdy_cnt + rdy_k.float()
        dead_cnt = dead_cnt + (rdy_k & (m_log.amax(dim=-1) <= 0.0)).float()
        if rec_rew is not None:
            rec_rew[idx_k] = r_env
            rec_cm[idx_k] = rdy_k
            rec_ht[idx_k] = hit

        if plastic:
            r_eff = shuffled_rewards[k, b_world] if shuffled_rewards is not None else r_env
            delta = torch.where(rdy_k, r_eff - r_bar, 0.0)
            r_bar = torch.where(rdy_k, (1.0 - lam_r) * r_bar + lam_r * r_eff, r_bar)
            d_rew = delta[:, None, None] * e_mat
            g_flow = (1.0 - bfpl) + bfpl * (vnorm * torch.rsqrt(vnorm * vnorm + vsatpl2))
            gamma = (eta_w * g_flow)[:, :, None] * d_rew.abs()
            exp_g = torch.exp(-gamma)
            w_new = W * exp_g + w_scale * torch.sign(d_rew) * (1.0 - exp_g)
            W = torch.where((delta != 0.0)[:, None, None], w_new, W)

        # 4. Slow closed-box fluid macro-step (1x or `substeps` per trial)
        if not frozen_fluid:
            fc_x = torch.zeros((b_size, MAC_CELLS), dtype=torch.float32, device=dev)
            fc_y = torch.zeros((b_size, MAC_CELLS), dtype=torch.float32, device=dev)
            fc_z = torch.zeros((b_size, MAC_CELLS), dtype=torch.float32, device=dev)
            fc_d = torch.zeros((b_size, MAC_CELLS), dtype=torch.float32, device=dev)
            if not zero_force:
                f_mean = f_acc * inv_dticks
                d_mean = d_acc * inv_dticks[..., 0]
                fc_x.scatter_add_(1, flat_p2g_idx, (p2g_w * f_mean[..., 0:1]).reshape(b_size, -1))
                fc_y.scatter_add_(1, flat_p2g_idx, (p2g_w * f_mean[..., 1:2]).reshape(b_size, -1))
                fc_z.scatter_add_(1, flat_p2g_idx, (p2g_w * f_mean[..., 2:3]).reshape(b_size, -1))
                fc_d.scatter_add_(1, flat_p2g_idx, (p2g_w * d_mean[..., None]).reshape(b_size, -1))

            fc_x3 = fc_x.reshape(b_size, 8, 8, 8)
            fc_y3 = fc_y.reshape(b_size, 8, 8, 8)
            fc_z3 = fc_z.reshape(b_size, 8, 8, 8)
            fc_d3 = fc_d.reshape(b_size, 8, 8, 8)
            for _ in range(substeps):
                grid_p, grid_vx, grid_vy, grid_vz = mac_box_ns_step(
                    p_grid=grid_p, vx=grid_vx, vy=grid_vy, vz=grid_vz,
                    fc_x=fc_x3, fc_y=fc_y3, fc_z=fc_z3, fc_d=fc_d3,
                    nu=nu, gamma_p=FIXED_GAMMA_P, c_s=FIXED_C_S, mu_visc=mu_visc, mu_adv=mu_adv,
                )
            vel = torch.stack(
                [
                    _sample_box_face(grid_vx, px_c, py_t, pz_t, "x"),
                    _sample_box_face(grid_vy, px_t, py_c, pz_t, "y"),
                    _sample_box_face(grid_vz, px_t, py_t, pz_c, "z"),
                ],
                dim=-1,
            )
            vnorm = torch.sqrt((vel * vel).sum(dim=-1))

    state["W"].copy_(W)
    state["e_mat"].copy_(e_mat)
    state["u"].copy_(u)
    state["h"].copy_(h)
    state["theta"].copy_(theta)
    state["h_bar"].copy_(h_bar)
    state["vel"].copy_(vel)
    state["grid_p"].copy_(grid_p)
    state["grid_vx"].copy_(grid_vx)
    state["grid_vy"].copy_(grid_vy)
    state["grid_vz"].copy_(grid_vz)
    state["r_bar"].copy_(r_bar)

    flow_diag = compute_box_flow_diagnostics(grid_vx, grid_vy, grid_vz, vel)
    out: dict[str, Any] = {
        "mean_return_per_ready": (r_sum / rdy_cnt.clamp_min(1.0)),
        "dead_motor_frac": float((dead_cnt / rdy_cnt.clamp_min(1.0)).mean().item()),
        "flow_diag": flow_diag,
    }
    if record_traces:
        out["rec_rew"] = rec_rew
        out["rec_cm"] = rec_cm
        out["rec_ht"] = rec_ht
    return out


def compute_late_metrics(rec_cm: torch.Tensor, rec_ht: torch.Tensor, rec_rew: torch.Tensor, era_len: int) -> dict[str, torch.Tensor]:
    """Compute per-individual commit_acc, era0/1/2 late 25% accuracy, and late3_mean_acc."""
    cm = rec_cm.float()
    ht = rec_ht.float()
    tot = cm.sum(dim=0).clamp_min(1.0)
    commit_acc = ht.sum(dim=0) / tot
    overall_ret = rec_rew.sum(dim=0) / tot

    e = int(era_len)
    era_accs = []
    for ei in range(3):
        s0, s1 = ei * e, (ei + 1) * e
        cm_e = cm[s0:s1]
        ht_e = ht[s0:s1]
        # Last 25% of ticks in era
        l0 = s0 + int(0.75 * e)
        cm_l = cm[l0:s1].sum(dim=0).clamp_min(1.0)
        ht_l = ht[l0:s1].sum(dim=0)
        era_accs.append(ht_l / cm_l)
    late3 = (era_accs[0] + era_accs[1] + era_accs[2]) / 3.0
    return {
        "overall_return": overall_ret,
        "commit_acc": commit_acc,
        "era0_late_acc": era_accs[0],
        "era1_late_acc": era_accs[1],
        "era2_late_acc": era_accs[2],
        "late3_mean_acc": late3,
    }


# ---------------------------------------------------------------------------
# SHADE Evolution & Built-in Causal Ablation Suite
# ---------------------------------------------------------------------------

def _eval_population(
    *,
    pop: torch.Tensor,
    world_seeds: list[int],
    world_tag: str,
    era_len: int,
    n_mid: int,
    k_syn: int,
    max_d: int,
    max_lsyn: float,
    fluid_substeps: int,
    gen_seed: int,
    device: torch.device,
    paired_halves: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    stream = build_t1_stream(world_tag, world_seeds, split="dev", era_len=era_len, device=device)
    n_pop = int(pop.shape[0])
    n_dev = len(world_seeds)
    rep_pop = pop.repeat_interleave(n_dev, dim=0)
    if paired_halves:
        assert n_pop % 2 == 0
        half = n_pop // 2
        b_half = [int(gen_seed) * 1009 + i * 37 + w for i in range(half) for w in range(n_dev)]
        b_seeds = b_half + b_half
    else:
        b_seeds = [int(gen_seed) * 1009 + i * 37 + w for i in range(n_pop) for w in range(n_dev)]

    st, gm = init_t1_batch(
        raw_genomes=rep_pop, birth_seeds=b_seeds,
        n_mid=n_mid, k_syn=k_syn, max_d=max_d, max_lsyn=max_lsyn, device=device,
    )
    res = run_t1_rollout(state=st, geom=gm, stream=stream, fluid_substeps=fluid_substeps, record_traces=True)
    met = compute_late_metrics(res["rec_cm"], res["rec_ht"], res["rec_rew"], era_len=era_len)
    fit = met["late3_mean_acc"].reshape(n_pop, n_dev).mean(dim=1)
    return fit, res["flow_diag"]


def train_t1_shade(
    *,
    world_tag: str,
    train_seed: int,
    evo_gens: int,
    n_pop: int,
    n_dev: int,
    era_len: int,
    n_mid: int,
    k_syn: int,
    max_d: int,
    max_lsyn: float,
    fluid_substeps: int,
    device: torch.device,
) -> dict[str, Any]:
    rng = torch.Generator(device="cpu").manual_seed(int(train_seed) * 7919 + 42)
    center = make_t1_init_center()
    pop = (center[None, :] + 0.55 * torch.randn((n_pop, T1_DIM), generator=rng, dtype=torch.float32)).to(device)
    pop[0] = center.to(device)

    mem_size = 6
    mem_f = torch.full((mem_size,), 0.5, dtype=torch.float32)
    mem_cr = torch.full((mem_size,), 0.5, dtype=torch.float32)
    mem_ptr = 0
    archive: list[torch.Tensor] = []

    val_seeds = list(VAL_DEV_SEEDS[: max(2, min(8, n_dev * 2))])
    best_val = -1.0
    best_genome = center.clone()
    trace: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    dev0 = dynamic_dev_seeds(train_seed, 0, n_dev)
    fit, _ = _eval_population(
        pop=pop, world_seeds=dev0, world_tag=world_tag, era_len=era_len,
        n_mid=n_mid, k_syn=k_syn, max_d=max_d, max_lsyn=max_lsyn,
        fluid_substeps=fluid_substeps, gen_seed=train_seed * 1000, device=device,
    )

    for gen in range(1, evo_gens + 1):
        tg0 = time.perf_counter()
        dev_seeds = dynamic_dev_seeds(train_seed, gen, n_dev)
        order = torch.argsort(fit, descending=True)
        pop_cpu = pop.detach().cpu()

        children = torch.empty_like(pop_cpu)
        f_list, cr_list = [], []
        top_k = max(2, int(round(0.2 * n_pop)))

        for i in range(n_pop):
            mi = int(torch.randint(0, mem_size, (1,), generator=rng).item())
            fi = _sample_cauchy_pos(rng, float(mem_f[mi].item()), 0.1)
            cr_loc = float(mem_cr[mi].item())
            cri = 0.0 if cr_loc < 0.0 else _sample_norm_unit(rng, cr_loc, 0.1)
            f_list.append(fi)
            cr_list.append(cri)

            pbest_idx = int(order[int(torch.randint(0, top_k, (1,), generator=rng).item())].item())
            r1 = int(torch.randint(0, n_pop, (1,), generator=rng).item())
            pool_n = n_pop + len(archive)
            r2_raw = int(torch.randint(0, pool_n, (1,), generator=rng).item())
            v_r2 = pop_cpu[r2_raw] if r2_raw < n_pop else archive[r2_raw - n_pop]

            xi = pop_cpu[i]
            mutant = xi + fi * (pop_cpu[pbest_idx] - xi) + fi * (pop_cpu[r1] - v_r2)
            j_rand = int(torch.randint(0, T1_DIM, (1,), generator=rng).item())
            mask = torch.rand((T1_DIM,), generator=rng) < cri
            mask[j_rand] = True
            children[i] = torch.where(mask, mutant, xi).clamp(-12.0, 12.0)

        ch_dev = children.to(device)
        both_fit, fl = _eval_population(
            pop=torch.cat([pop, ch_dev], dim=0), world_seeds=dev_seeds, world_tag=world_tag, era_len=era_len,
            n_mid=n_mid, k_syn=k_syn, max_d=max_d, max_lsyn=max_lsyn,
            fluid_substeps=fluid_substeps, gen_seed=train_seed * 1000 + gen, device=device,
            paired_halves=True,
        )
        par_fit = both_fit[:n_pop]
        ch_fit = both_fit[n_pop:]

        imp = ch_fit > par_fit
        succ_f, succ_cr, succ_dw = [], [], []
        for i in range(n_pop):
            if bool(imp[i].item()):
                archive.append(pop_cpu[i].clone())
                pop[i] = ch_dev[i]
                succ_f.append(f_list[i])
                succ_cr.append(cr_list[i])
                succ_dw.append(float((ch_fit[i] - par_fit[i]).item()))
        if len(archive) > 2 * n_pop:
            keep = torch.randperm(len(archive), generator=rng)[: 2 * n_pop].tolist()
            archive = [archive[idx] for idx in keep]
        fit = torch.where(imp, ch_fit, par_fit)
        mem_f, mem_cr, mem_ptr = update_shade_memory(
            mem_f=mem_f,
            mem_cr=mem_cr,
            mem_ptr=mem_ptr,
            succ_f=succ_f,
            impr_f=succ_dw,
            succ_cr=succ_cr,
            impr_cr=succ_dw,
        )

        best_idx = int(torch.argmax(fit).item())
        gen_dt = time.perf_counter() - tg0

        # Periodic validation check on top-4 to track genuine non-overfit winner
        if gen == 1 or gen % 5 == 0 or gen == evo_gens:
            top4 = pop[torch.argsort(fit, descending=True)[: min(4, n_pop)]]
            v_fit, v_fl = _eval_population(
                pop=top4, world_seeds=val_seeds, world_tag=world_tag, era_len=era_len,
                n_mid=n_mid, k_syn=k_syn, max_d=max_d, max_lsyn=max_lsyn,
                fluid_substeps=fluid_substeps, gen_seed=9000 + train_seed, device=device,
            )
            vi = int(torch.argmax(v_fit).item())
            vs = float(v_fit[vi].item())
            if vs > best_val:
                best_val = vs
                best_genome = top4[vi].detach().cpu().clone()
            dec_b = format_decoded_t1_genome(best_genome, max_d=max_d, max_lsyn=max_lsyn)
            print(
                f"[gen {gen:3d}/{evo_gens}] {gen_dt:.1f}s | dev_best={float(fit[best_idx].item()):.4f} "
                f"| val_best={best_val:.4f} | D={dec_b['d_ticks']} nu={dec_b['nu']:.3f} "
                f"lsyn={dec_b['l_syn']:.3f} bfpl={dec_b['beta_flow_pl']:.2f} "
                f"| curl={v_fl['curl_rms']:.4f} |v|={v_fl['v_norm_mean']:.4f}",
                flush=True,
            )
            trace.append(
                {
                    "gen": gen,
                    "sec": round(gen_dt, 2),
                    "dev_best": round(float(fit[best_idx].item()), 5),
                    "val_best": round(best_val, 5),
                    "curl_rms": round(v_fl["curl_rms"], 5),
                    "v_norm": round(v_fl["v_norm_mean"], 5),
                }
            )

    return {
        "best_raw_genome": [float(x) for x in best_genome.tolist()],
        "decoded_genome": format_decoded_t1_genome(best_genome, max_d=max_d, max_lsyn=max_lsyn),
        "best_val_score": round(best_val, 5),
        "train_wall_sec": round(time.perf_counter() - t0, 2),
        "trace": trace,
    }


def evaluate_t1_with_ablations(
    *,
    raw_genome: torch.Tensor,
    world_tag: str,
    era_len: int,
    eval_seeds: list[int],
    n_mid: int,
    k_syn: int,
    max_d: int,
    max_lsyn: float,
    fluid_substeps: int,
    eval_reps: int = 2,
    device: torch.device,
) -> dict[str, Any]:
    """Run held-out evaluation PLUS built-in causal ablations (`frozen_fluid`, `zero_force`, etc.)."""
    stream = build_t1_stream(world_tag, eval_seeds, split="eval", era_len=era_len, device=device)
    n_w = len(eval_seeds)
    b_tot = n_w * int(eval_reps)
    rep_g = raw_genome.to(device)[None, :].expand(b_tot, T1_DIM).contiguous()
    b_seeds = [61001 + rep * 131 + wi for rep in range(int(eval_reps)) for wi in range(n_w)]

    def _run_arm(
        *,
        plastic: bool = True,
        frozen_fluid: bool = False,
        zero_force: bool = False,
        omit_cue1: bool = False,
        shuffled: bool = False,
    ) -> tuple[dict[str, Any], list[float]]:
        st, gm = init_t1_batch(
            raw_genomes=rep_g, birth_seeds=b_seeds,
            n_mid=n_mid, k_syn=k_syn, max_d=max_d, max_lsyn=max_lsyn, device=device,
        )
        shuf_t = None
        if shuffled:
            g_sh = torch.Generator(device="cpu").manual_seed(424242)
            perm = torch.randperm(stream.total_ticks, generator=g_sh).to(device)
            rnd_hit = (torch.rand(stream.ready_unit.shape, generator=g_sh) < 0.25).to(device)
            r_hit_t = torch.tensor(float(stream.r_hit), dtype=torch.float32, device=device)
            r_miss_t = torch.tensor(float(stream.r_miss), dtype=torch.float32, device=device)
            r_off_t = torch.tensor(float(stream.r_off), dtype=torch.float32, device=device)
            raw_r = torch.where(
                stream.ready_unit,
                torch.where(rnd_hit, r_hit_t, r_miss_t),
                r_off_t,
            )
            shuf_t = raw_r[perm]
        res = run_t1_rollout(
            state=st, geom=gm, stream=stream,
            plastic=plastic, frozen_fluid=frozen_fluid, zero_force=zero_force,
            omit_cue1=omit_cue1, shuffled_rewards=shuf_t,
            fluid_substeps=fluid_substeps, record_traces=True,
        )
        met = compute_late_metrics(res["rec_cm"], res["rec_ht"], res["rec_rew"], era_len=era_len)
        late_pw = [float(x) for x in met["late3_mean_acc"].reshape(int(eval_reps), n_w).mean(dim=0).tolist()]
        acc_pw = [float(x) for x in met["commit_acc"].reshape(int(eval_reps), n_w).mean(dim=0).tolist()]
        ret_pw = [float(x) for x in met["overall_return"].reshape(int(eval_reps), n_w).mean(dim=0).tolist()]
        summary = {
            "late3_mean_acc": _summarize_vector(late_pw),
            "commit_acc": _summarize_vector(acc_pw),
            "overall_return": _summarize_vector(ret_pw),
            "dead_motor_frac": round(res["dead_motor_frac"], 5),
            "flow_diag": {k: round(v, 5) for k, v in res["flow_diag"].items()},
        }
        return summary, late_pw

    full_sum, full_pw = _run_arm()
    frz_sum, frz_pw = _run_arm(frozen_fluid=True)
    zf_sum, zf_pw = _run_arm(zero_force=True)
    np_sum, _ = _run_arm(plastic=False)
    sh_sum, _ = _run_arm(shuffled=True)

    ablations: dict[str, Any] = {
        "full": full_sum,
        "frozen_fluid": {"summary": frz_sum, "delta_vs_full": _paired_comparison(frz_pw, full_pw)},
        "zero_force": {"summary": zf_sum, "delta_vs_full": _paired_comparison(zf_pw, full_pw)},
        "no_plasticity": np_sum,
        "shuffled_reward": sh_sum,
    }
    if world_tag == "mirror_a":
        oc_sum, oc_pw = _run_arm(omit_cue1=True)
        ablations["omit_cue1"] = {"summary": oc_sum, "delta_vs_full": _paired_comparison(oc_pw, full_pw)}
    return ablations


# ---------------------------------------------------------------------------
# Built-in Smoke Verification (Equivariance, Wall-Zero, Null Forcing, Speed)
# ---------------------------------------------------------------------------

def run_smoke_checks(
    *,
    world_tag: str,
    n_mid: int,
    k_syn: int,
    max_d: int,
    max_lsyn: float,
    fluid_substeps: int,
    device: torch.device,
) -> dict[str, Any]:
    g = make_t1_init_center()
    raw = torch.stack([g, g + 0.1 * torch.randn(T1_DIM)], dim=0).to(device)
    st, gm = init_t1_batch(
        raw_genomes=raw, birth_seeds=[5101, 5102],
        n_mid=n_mid, k_syn=k_syn, max_d=max_d, max_lsyn=max_lsyn, device=device,
    )
    assert gm["s_to_m_shortcuts"] == 0, f"Unexpected S->M shortcuts: {gm['s_to_m_shortcuts']}"

    # 1. Exact closed-box wall zero & vorticity under fast-neural + slow-fluid
    stream = build_t1_stream(world_tag, [101, 202], split="dev", era_len=24, device=device)
    t0 = time.perf_counter()
    res = run_t1_rollout(state=st, geom=gm, stream=stream, fluid_substeps=fluid_substeps, record_traces=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    smoke_sec = time.perf_counter() - t0

    assert float(st["grid_vx"][:, 0, :, :].abs().max().item()) == 0.0
    assert float(st["grid_vy"][:, :, 0, :].abs().max().item()) == 0.0
    assert float(st["grid_vz"][:, :, :, 0].abs().max().item()) == 0.0
    assert res["flow_diag"]["curl_rms"] > 0.0, "Expected non-zero 3D curl vorticity under closed-box neural forcing!"

    # 2. Causal switches: frozen_fluid & zero_force & no_plasticity
    st_f, gm_f = init_t1_batch(raw_genomes=raw, birth_seeds=[5101, 5102], n_mid=n_mid, k_syn=k_syn, max_d=max_d, max_lsyn=max_lsyn, device=device)
    run_t1_rollout(state=st_f, geom=gm_f, stream=stream, frozen_fluid=True, fluid_substeps=fluid_substeps)
    assert float(st_f["vel"].abs().max().item()) == 0.0

    st_z, gm_z = init_t1_batch(raw_genomes=raw, birth_seeds=[5101, 5102], n_mid=n_mid, k_syn=k_syn, max_d=max_d, max_lsyn=max_lsyn, device=device)
    run_t1_rollout(state=st_z, geom=gm_z, stream=stream, zero_force=True, fluid_substeps=fluid_substeps)
    assert float(st_z["vel"].abs().max().item()) == 0.0

    st_np, gm_np = init_t1_batch(raw_genomes=raw, birth_seeds=[5101, 5102], n_mid=n_mid, k_syn=k_syn, max_d=max_d, max_lsyn=max_lsyn, device=device)
    w0 = st_np["W"].clone()
    run_t1_rollout(state=st_np, geom=gm_np, stream=stream, plastic=False, fluid_substeps=fluid_substeps)
    assert float((st_np["W"] - w0).abs().max().item()) == 0.0

    # 3. Intermediate-neuron permutation equivariance
    st_a, gm_a = init_t1_batch(raw_genomes=raw[:1], birth_seeds=[5101], n_mid=n_mid, k_syn=k_syn, max_d=max_d, max_lsyn=max_lsyn, device=device)
    perm_mid = torch.randperm(n_mid, generator=torch.Generator(device="cpu").manual_seed(77))
    st_b, gm_b = permute_t1_state_and_params(st_a, gm_a, perm_mid)
    r_a = run_t1_rollout(state=st_a, geom=gm_a, stream=stream, fluid_substeps=fluid_substeps, record_traces=True)
    r_b = run_t1_rollout(state=st_b, geom=gm_b, stream=stream, fluid_substeps=fluid_substeps, record_traces=True)
    assert int((r_a["rec_ht"] != r_b["rec_ht"]).sum().item()) == 0
    assert float((st_a["grid_p"] - st_b["grid_p"]).abs().max().item()) < 1e-5
    h_diff = float((st_a["h"][:, perm_mid] - st_b["h"][:, :n_mid]).abs().max().item())
    assert h_diff < 1e-5, f"Equivariance diff too high: {h_diff}"

    return {
        "world": world_tag,
        "device": str(device),
        "smoke_sec": round(smoke_sec, 4),
        "s_to_m_shortcuts": gm["s_to_m_shortcuts"],
        "flow_diag": {k: round(v, 5) for k, v in res["flow_diag"].items()},
        "perm_h_diff": h_diff,
    }


def _pick_device(arg: str) -> torch.device:
    if arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(arg)


def main() -> None:
    parser = argparse.ArgumentParser(description="T1 Fast-Neuron + Slow-Recirculation Closed-Box Fluid")
    parser.add_argument("--mode", choices=["smoke", "fast", "train", "eval"], default="smoke")
    parser.add_argument("--world", choices=["mirror_s_long", "mirror_a"], default="mirror_s_long")
    parser.add_argument("--n-mid", type=int, default=192)
    parser.add_argument("--k-syn", type=int, default=32)
    parser.add_argument("--max-d", type=int, default=16)
    parser.add_argument("--max-lsyn", type=float, default=0.0, help="Optional upper clamp on l_syn (0 = unclamped)")
    parser.add_argument("--fluid-substeps", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gens", type=int, default=0, help="Override evolution generations (0 = preset)")
    parser.add_argument("--n-pop", type=int, default=0, help="Override population size (0 = preset)")
    parser.add_argument("--era-len", type=int, default=0, help="Override era length (0 = preset)")
    parser.add_argument("--ckpt", type=str, default="", help="Checkpoint path for --mode eval")
    parser.add_argument("--out-dir", type=str, default=str(Path(__file__).resolve().parent / "runs"))
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    device = _pick_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "smoke":
        sm = run_smoke_checks(
            world_tag=args.world, n_mid=args.n_mid, k_syn=args.k_syn,
            max_d=args.max_d, max_lsyn=args.max_lsyn, fluid_substeps=args.fluid_substeps, device=device,
        )
        print("T1 SMOKE PASS:", json.dumps(sm, ensure_ascii=False))
        return

    if args.mode in ("fast", "train"):
        is_fast = args.mode == "fast"
        gens = args.gens or (30 if is_fast else 60)
        n_pop = args.n_pop or (24 if is_fast else 48)
        n_dev = 2 if is_fast else 4
        era_len = args.era_len or (400 if is_fast else 1200)
        eval_seeds = list(EVAL_WORLD_SEEDS[:8] if is_fast else EVAL_WORLD_SEEDS)

        print(f"=== T1 {args.mode.upper()} | world={args.world} device={device} gens={gens} pop={n_pop}x{n_dev} era={era_len} ===", flush=True)
        tr = train_t1_shade(
            world_tag=args.world, train_seed=args.seed, evo_gens=gens, n_pop=n_pop, n_dev=n_dev,
            era_len=era_len, n_mid=args.n_mid, k_syn=args.k_syn, max_d=args.max_d,
            max_lsyn=args.max_lsyn, fluid_substeps=args.fluid_substeps, device=device,
        )
        raw_best = torch.tensor(tr["best_raw_genome"], dtype=torch.float32)
        print("Best decoded genome:", json.dumps(tr["decoded_genome"]), flush=True)
        tag = f"t1_{args.mode}_{args.world}_s{args.seed}"
        ckpt_path = out_dir / f"{tag}.json"
        ckpt_path.write_text(
            json.dumps({"config": vars(args), "train": tr, "ablations": None}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"Saved training checkpoint to {ckpt_path}", flush=True)

        print("=== Running Held-Out Blind Eval & Built-in Causal Ablations ===", flush=True)
        abls = evaluate_t1_with_ablations(
            raw_genome=raw_best, world_tag=args.world, era_len=era_len, eval_seeds=eval_seeds,
            n_mid=args.n_mid, k_syn=args.k_syn, max_d=args.max_d, max_lsyn=args.max_lsyn,
            fluid_substeps=args.fluid_substeps, eval_reps=2, device=device,
        )
        full_l3 = abls["full"]["late3_mean_acc"]["mean"]
        frz_d = abls["frozen_fluid"]["delta_vs_full"]["diff_mean"]
        frz_p = abls["frozen_fluid"]["delta_vs_full"]["p_exact"]
        np_acc = abls["no_plasticity"]["commit_acc"]["mean"]
        sh_acc = abls["shuffled_reward"]["commit_acc"]["mean"]
        extra = ""
        if "omit_cue1" in abls:
            oc_d = abls["omit_cue1"]["delta_vs_full"]["diff_mean"]
            extra = f" | omit_cue1={oc_d:+.4f}"
        print(
            f"RESULT full_late3={full_l3:.4f} | frozen_delta={frz_d:+.4f} (p={frz_p}) "
            f"| no_plast={np_acc:.4f} | shuf_rew={sh_acc:.4f}{extra}",
            flush=True,
        )

        payload = {"config": vars(args), "train": tr, "ablations": abls}
        ckpt_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved results to {ckpt_path}", flush=True)
        return

    if args.mode == "eval":
        if not args.ckpt:
            raise ValueError("--ckpt path required for --mode eval")
        saved = json.loads(Path(args.ckpt).read_text(encoding="utf-8"))
        raw_best = torch.tensor(saved["train"]["best_raw_genome"], dtype=torch.float32)
        era_len = args.era_len or 1200
        abls = evaluate_t1_with_ablations(
            raw_genome=raw_best, world_tag=args.world, era_len=era_len, eval_seeds=list(EVAL_WORLD_SEEDS),
            n_mid=args.n_mid, k_syn=args.k_syn, max_d=args.max_d, max_lsyn=args.max_lsyn,
            fluid_substeps=args.fluid_substeps, eval_reps=4, device=device,
        )
        print(json.dumps(abls, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
