"""T3 (thetrybe v3 — Route 1A): Dual-Role Closed-Box Slow-Vortex Memory + Advected Volumetric Reward Echo.

Clean 18D pure-PyTorch architecture distilled from T1, T2 (6-seed 4060 Ti diagnostic), and V8:
  1. Fixes T2's 2x `inv_z` fan-in shrinkage bug (`W = sigma_w0 * zw`, unit L2 `k_syn_hat`) and replaces
     half-wave ReLU + hard argmax with zero-bias bipolar `tanh` + temperature Softmax/Gumbel zero-sum
     action contrast `d_m = I(m==a*) - pi_m` + per-node RMS calibration + Oja update.
  2. Dual-Role Closed-Box 3D Fluid (`8x8x8` rigid `[0, 1]^3` incompressible spectral NS):
     - Role A (Slow Cross-Trial Memory Tank): Neurons apply continuous body force `f_neu` via `c_f`
       to maintain persistent low-dissipation 3D recirculation vortices; neurons read this vortex
       additively via their dendritic antenna vector `u_flow = c_v2u * (v_hat . m_hat)` without any
       multiplicative flow-choking product.
     - Role B (Volumetric Advected Reward Echo): On READY ticks, motor ports inject a directional
       3D volumetric reward force `c_fb * delta * d_m * dir_m_hat`, and the echo wave advances for
       `K_echo` closed-box NS steps advected along the *background slow memory vortex* `(bg_vx, bg_vy,
       bg_vz)`, carrying spatially targeted directional credit deep into intermediate layers.
  3. Pure-Echo Mid-Layer Credit Assignment: By default (`mid_glob_weight=0.0`), intermediate layers
     receive NO global scalar `delta` — their eligibility traces update strictly from the 3D advected
     reward echo `vel_fb`.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import json
from pathlib import Path
import sys
import time
from typing import Any

import torch
import torch.nn.functional as F

_LAB_DIR = Path(__file__).resolve().parent
if str(_LAB_DIR) not in sys.path:
    sys.path.insert(0, str(_LAB_DIR))

import t3_meta_ga  # noqa: E402
import t3_nvrtc_kernel as t3_cuda  # noqa: E402

from t1_slow_vortex import (  # noqa: E402
    ACTION_DIM,
    AGI_REPO_ROOT,
    FIXED_C_S,
    FIXED_GAMMA_P,
    FIXED_J_SAT,
    FIXED_V_SAT,
    MAC_CELLS,
    MAC_N,
    PORT_DIM,
    T1Stream,
    _get_box_spectral_tables,
    _pick_device,
    _sample_box_face,
    build_t1_stream,
    compute_box_flow_diagnostics,
    compute_late_metrics,
    mac_box_ns_step,
)

from experiments.genomic_agent.highres_fluid_genetics import (  # noqa: E402
    VAL_DEV_SEEDS,
    _sample_cauchy_pos,
    _sample_norm_unit,
    dynamic_dev_seeds,
    update_shade_memory,
)
from experiments.genomic_agent.kernel_fluid_kernel import (  # noqa: E402
    default_motor_coords,
    default_sensory_coords,
)
from experiments.genomic_agent.litmus_worlds import PHASE_CUE1  # noqa: E402
from experiments.genomic_agent.minimal_ablation_study import (  # noqa: E402
    _paired_comparison,
    _summarize_vector,
)
from experiments.genomic_agent.world import EVAL_WORLD_SEEDS  # noqa: E402


# ---------------------------------------------------------------------------
# Constants & Clean 18D Dual-Role Genome
# ---------------------------------------------------------------------------

T3_DIM: int = 18
FIXED_V_SAT_FB: float = 0.01
FIXED_NU_ECHO: float = 0.05

T3_GENOME_NAMES: tuple[str, ...] = (
    # Block 0 — Fast Bipolar Neural Tissue (6D)
    "d_ticks_raw",
    "sigma_w0_raw",
    "a_act_raw",
    "lam_u_raw",
    "l_syn_raw",
    "temp_act_raw",
    # Block 1 — Trial-Scale EH Plasticity & Oja Stability (5D)
    "eta_w_raw",
    "lam_w_raw",
    "lam_e_trial_raw",
    "lam_ubar_raw",
    "lam_r_raw",
    # Block 2 — Dual-Role Closed-Box 3D Fluid (7D)
    "nu_raw",
    "mu_visc_raw",
    "mu_adv_raw",
    "c_f_raw",
    "c_v2u_raw",
    "c_fb_raw",
    "beta_echo_raw",
)


def make_t3_init_center() -> torch.Tensor:
    """Balanced 18D initialization center for T3 Route 1A."""
    return torch.tensor(
        [
            # Block 0 (6D)
            -0.5,   # d_ticks ~ 10 in [2, 24]
            0.0,    # sigma_w0 = 1.20
            0.0,    # a_act = 1.00
            -1.1,   # lam_u ~ 0.25
            0.0,    # l_syn = 0.22
            0.0,    # temp_act = 0.25
            # Block 1 (5D)
            0.0,    # eta_w = 0.05
            0.0,    # lam_w = 0.01
            -0.6,   # lam_e_trial ~ 0.36
            -1.4,   # lam_ubar ~ 0.20
            -1.7,   # lam_r ~ 0.05
            # Block 2 (7D)
            -1.4,   # nu ~ 0.19
            0.0,    # mu_visc = 0.02
            0.0,    # mu_adv = 0.40
            2.5,    # c_f = 2.5
            1.0,    # c_v2u = 1.0
            4.0,    # c_fb = 4.0
            1.5,    # beta_echo = 1.5
        ],
        dtype=torch.float32,
    )


def decode_t3_genome(
    raw_g: torch.Tensor,
    *,
    max_d: int = 24,
    max_lsyn: float = 0.0,
) -> dict[str, torch.Tensor]:
    """Decode raw unconstrained 18D vector into T3 physical parameters."""
    if int(raw_g.shape[-1]) != T3_DIM:
        raise ValueError(f"Expected T3 genome dim={T3_DIM}, got {raw_g.shape[-1]}")
    g = raw_g.to(dtype=torch.float32)
    md = max(2, int(max_d))

    d_ticks = torch.round(2.0 + float(md - 2) * torch.sigmoid(g[..., 0])).to(torch.int64).clamp(2, md)
    sigma_w0 = 1.20 * torch.exp(g[..., 1].clamp(-3.5, 2.5))
    a_act = 1.00 * torch.exp(g[..., 2].clamp(-3.0, 2.5))
    lam_u = 0.005 + 0.985 * torch.sigmoid(g[..., 3])
    l_syn = 0.22 * torch.exp(g[..., 4].clamp(-2.5, 2.5))
    if max_lsyn > 0.0:
        l_syn = l_syn.clamp(max=float(max_lsyn))
    temp_act = 0.25 * torch.exp(g[..., 5].clamp(-4.5, 2.5))

    eta_w = 0.05 * torch.exp(g[..., 6].clamp(-4.5, 3.0))
    lam_w = 0.01 * torch.exp(g[..., 7].clamp(-5.0, 3.0))
    lam_e_trial = 0.02 + 0.97 * torch.sigmoid(g[..., 8])
    lam_ubar = 0.01 + 0.98 * torch.sigmoid(g[..., 9])
    lam_r = 0.005 + 0.295 * torch.sigmoid(g[..., 10])

    nu = 0.01 + 0.89 * torch.sigmoid(g[..., 11])
    mu_visc = 0.02 * torch.exp(g[..., 12].clamp(-4.0, 3.0))
    mu_adv = 0.40 * torch.exp(g[..., 13].clamp(-4.0, 2.5))
    c_f = g[..., 14].clamp(-15.0, 15.0)
    c_v2u = g[..., 15].clamp(-10.0, 10.0)
    c_fb = g[..., 16].clamp(-20.0, 20.0)
    beta_echo = g[..., 17].clamp(-10.0, 10.0)

    return {
        "d_ticks": d_ticks,
        "sigma_w0": sigma_w0,
        "a_act": a_act,
        "lam_u": lam_u,
        "l_syn": l_syn,
        "temp_act": temp_act,
        "eta_w": eta_w,
        "lam_w": lam_w,
        "lam_e_trial": lam_e_trial,
        "lam_ubar": lam_ubar,
        "lam_r": lam_r,
        "nu": nu,
        "mu_visc": mu_visc,
        "mu_adv": mu_adv,
        "c_f": c_f,
        "c_v2u": c_v2u,
        "c_fb": c_fb,
        "beta_echo": beta_echo,
    }


def format_decoded_t3_genome(raw_g: torch.Tensor, *, max_d: int = 24, max_lsyn: float = 0.0) -> dict[str, Any]:
    dec = decode_t3_genome(raw_g.detach().cpu(), max_d=max_d, max_lsyn=max_lsyn)
    out: dict[str, Any] = {}
    for k, v in dec.items():
        val = v.item()
        out[k] = int(val) if k == "d_ticks" else round(float(val), 6)
    return out


# ---------------------------------------------------------------------------
# Background-Advected Closed-Box Reward Echo Physics Step
# ---------------------------------------------------------------------------

def mac_box_echo_step(
    *,
    p_e: torch.Tensor,
    vx_e: torch.Tensor,
    vy_e: torch.Tensor,
    vz_e: torch.Tensor,
    bg_vx: torch.Tensor,
    bg_vy: torch.Tensor,
    bg_vz: torch.Tensor,
    fc_x: torch.Tensor,
    fc_y: torch.Tensor,
    fc_z: torch.Tensor,
    nu_echo: float,
    gamma_p: float,
    c_s: float,
    mu_visc: torch.Tensor,
    mu_adv: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Advance closed-box 8x8x8 echo velocity advected along background slow vortex `(bg_vx, bg_vy, bg_vz)`."""
    dev = p_e.device
    b = int(p_e.shape[0])
    sp = _get_box_spectral_tables(dev)
    q_dct2, q_dst1, dx_eig = sp["q_dct2"], sp["q_dst1"], sp["dx_eig"]

    bg_vx_pad = torch.cat([bg_vx, torch.zeros((b, 1, 8, 8), dtype=bg_vx.dtype, device=dev)], dim=1)
    bg_vy_pad = torch.cat([bg_vy, torch.zeros((b, 8, 1, 8), dtype=bg_vy.dtype, device=dev)], dim=2)
    bg_vz_pad = torch.cat([bg_vz, torch.zeros((b, 8, 8, 1), dtype=bg_vz.dtype, device=dev)], dim=3)
    ma = mu_adv[:, None]
    om_nu = 1.0 - float(nu_echo)

    # vx_e faces ix=1..7 advected along background slow vortex
    uy_at_x = 0.25 * (bg_vy_pad[:, :-1, :-1, :] + bg_vy_pad[:, 1:, :-1, :] + bg_vy_pad[:, :-1, 1:, :] + bg_vy_pad[:, 1:, 1:, :])
    uz_at_x = 0.25 * (bg_vz_pad[:, :-1, :, :-1] + bg_vz_pad[:, 1:, :, :-1] + bg_vz_pad[:, :-1, :, 1:] + bg_vz_pad[:, 1:, :, 1:])
    adv_vx_int = _sample_box_face(
        vx_e,
        torch.clamp(sp["xf_1"] - ma * bg_vx[:, 1:, :, :].reshape(b, 448), 0.0, 1.0),
        torch.clamp(sp["yc_1"] - ma * uy_at_x.reshape(b, 448), 0.0, 1.0),
        torch.clamp(sp["zc_1"] - ma * uz_at_x.reshape(b, 448), 0.0, 1.0),
        "x",
    ).reshape(b, 7, 8, 8)
    adv_vx = torch.cat(
        [
            torch.zeros((b, 1, 8, 8), dtype=vx_e.dtype, device=dev),
            om_nu * adv_vx_int + 0.5 * (fc_x[:, :-1] + fc_x[:, 1:]),
        ],
        dim=1,
    )

    # vy_e faces iy=1..7
    ux_at_y = 0.25 * (bg_vx_pad[:, :-1, :-1, :] + bg_vx_pad[:, 1:, :-1, :] + bg_vx_pad[:, :-1, 1:, :] + bg_vx_pad[:, 1:, 1:, :])
    uz_at_y = 0.25 * (bg_vz_pad[:, :, :-1, :-1] + bg_vz_pad[:, :, 1:, :-1] + bg_vz_pad[:, :, :-1, 1:] + bg_vz_pad[:, :, 1:, 1:])
    adv_vy_int = _sample_box_face(
        vy_e,
        torch.clamp(sp["xc_2"] - ma * ux_at_y.reshape(b, 448), 0.0, 1.0),
        torch.clamp(sp["yf_2"] - ma * bg_vy[:, :, 1:, :].reshape(b, 448), 0.0, 1.0),
        torch.clamp(sp["zc_2"] - ma * uz_at_y.reshape(b, 448), 0.0, 1.0),
        "y",
    ).reshape(b, 8, 7, 8)
    adv_vy = torch.cat(
        [
            torch.zeros((b, 8, 1, 8), dtype=vy_e.dtype, device=dev),
            om_nu * adv_vy_int + 0.5 * (fc_y[:, :, :-1] + fc_y[:, :, 1:]),
        ],
        dim=2,
    )

    # vz_e faces iz=1..7
    ux_at_z = 0.25 * (bg_vx_pad[:, :-1, :, :-1] + bg_vx_pad[:, 1:, :, :-1] + bg_vx_pad[:, :-1, :, 1:] + bg_vx_pad[:, 1:, :, 1:])
    uy_at_z = 0.25 * (bg_vy_pad[:, :, :-1, :-1] + bg_vy_pad[:, :, 1:, :-1] + bg_vy_pad[:, :, :-1, 1:] + bg_vy_pad[:, :, 1:, 1:])
    adv_vz_int = _sample_box_face(
        vz_e,
        torch.clamp(sp["xc_3"] - ma * ux_at_z.reshape(b, 448), 0.0, 1.0),
        torch.clamp(sp["yc_3"] - ma * uy_at_z.reshape(b, 448), 0.0, 1.0),
        torch.clamp(sp["zf_3"] - ma * bg_vz[:, :, :, 1:].reshape(b, 448), 0.0, 1.0),
        "z",
    ).reshape(b, 8, 8, 7)
    adv_vz = torch.cat(
        [
            torch.zeros((b, 8, 8, 1), dtype=vz_e.dtype, device=dev),
            om_nu * adv_vz_int + 0.5 * (fc_z[:, :, :, :-1] + fc_z[:, :, :, 1:]),
        ],
        dim=3,
    )

    mv = mu_visc[:, None, None, None]
    vx_h_int = torch.einsum("mi,nj,pk,bijk->bmnp", q_dst1, q_dct2, q_dct2, adv_vx[:, 1:]) / (1.0 + mv * sp["lam_vx"])
    vy_h_int = torch.einsum("mi,nj,pk,bijk->bmnp", q_dct2, q_dst1, q_dct2, adv_vy[:, :, 1:]) / (1.0 + mv * sp["lam_vy"])
    vz_h_int = torch.einsum("mi,nj,pk,bijk->bmnp", q_dct2, q_dct2, q_dst1, adv_vz[:, :, :, 1:]) / (1.0 + mv * sp["lam_vz"])

    p_hat = torch.einsum("mi,nj,pk,bijk->bmnp", q_dct2, q_dct2, q_dct2, (1.0 - float(gamma_p)) * p_e)
    d_hat = torch.zeros_like(p_hat)
    d_hat[:, 1:, :, :] = d_hat[:, 1:, :, :] + dx_eig[None, :, None, None] * vx_h_int
    d_hat[:, :, 1:, :] = d_hat[:, :, 1:, :] + dx_eig[None, None, :, None] * vy_h_int
    d_hat[:, :, :, 1:] = d_hat[:, :, :, 1:] + dx_eig[None, None, None, :] * vz_h_int

    q_hat = (p_hat - float(c_s) * d_hat) / (1.0 + (float(c_s) ** 2) * sp["lam_3d"])
    q_hat[:, 0, 0, 0] = p_hat[:, 0, 0, 0]

    vx_hn = vx_h_int + float(c_s) * dx_eig[None, :, None, None] * q_hat[:, 1:, :, :]
    vy_hn = vy_h_int + float(c_s) * dx_eig[None, None, :, None] * q_hat[:, :, 1:, :]
    vz_hn = vz_h_int + float(c_s) * dx_eig[None, None, None, :] * q_hat[:, :, :, 1:]

    z_x = torch.zeros((b, 1, 8, 8), dtype=vx_e.dtype, device=dev)
    z_y = torch.zeros((b, 8, 1, 8), dtype=vy_e.dtype, device=dev)
    z_z = torch.zeros((b, 8, 8, 1), dtype=vz_e.dtype, device=dev)
    vx_n = torch.cat([z_x, torch.einsum("mi,nj,pk,bmnp->bijk", q_dst1, q_dct2, q_dct2, vx_hn)], dim=1)
    vy_n = torch.cat([z_y, torch.einsum("mi,nj,pk,bmnp->bijk", q_dct2, q_dst1, q_dct2, vy_hn)], dim=2)
    vz_n = torch.cat([z_z, torch.einsum("mi,nj,pk,bmnp->bijk", q_dct2, q_dct2, q_dst1, vz_hn)], dim=3)
    p_n = torch.einsum("mi,nj,pk,bmnp->bijk", q_dct2, q_dct2, q_dct2, q_hat)
    return p_n, vx_n, vy_n, vz_n


# ---------------------------------------------------------------------------
# Tissue Geometry, State Initialization, and (S+M) Dual-Permutation
# ---------------------------------------------------------------------------

_T3_GEOM_CACHE: OrderedDict[
    tuple[int, int, int],
    tuple[
        torch.Tensor,  # pos_tis_1 (n_tis, 3)
        torch.Tensor,  # zw_1 (n_tis, k_syn)
        torch.Tensor,  # syn_nb_1 (n_tis, k_syn)
        torch.Tensor,  # syn_d2_1 (n_tis, k_syn)
        torch.Tensor,  # u_ji_1 (n_tis, k_syn, 3)
        torch.Tensor,  # p2g_idx_1 (n_tis, 8)
        torch.Tensor,  # p2g_w_1 (n_tis, 8)
        int,           # s_to_m_shortcuts_1
    ],
] = OrderedDict()
MAX_T3_GEOM_CACHE: int = 512


def _build_single_t3_geom(n_mid: int, k_syn: int, seed: int) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    int,
]:
    """Build and cache Euclidean closed-box [0, 1]^3 geometry for one birth seed on CPU."""
    ckey = (int(n_mid), int(k_syn), int(seed))
    if ckey in _T3_GEOM_CACHE:
        _T3_GEOM_CACHE.move_to_end(ckey)
        return _T3_GEOM_CACHE[ckey]

    n_tis = int(n_mid) + ACTION_DIM
    pos_s_1 = default_sensory_coords(PORT_DIM, 3, device=torch.device("cpu"))
    pos_m_1 = default_motor_coords(ACTION_DIM, 3, device=torch.device("cpu"))
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    pos_mid_1 = torch.rand((int(n_mid), 3), generator=g, dtype=torch.float32)
    zw_1 = torch.randn((n_tis, int(k_syn)), generator=g, dtype=torch.float32)

    pos_tis_1 = torch.cat([pos_mid_1, pos_m_1], dim=0)
    pos_src_1 = torch.cat([pos_s_1, pos_tis_1], dim=0)

    d_ts = pos_src_1[None, :, :] - pos_tis_1[:, None, :]
    d2_ts = (d_ts * d_ts).sum(dim=-1)
    ti = torch.arange(n_tis, dtype=torch.long)
    d2_ts[ti, PORT_DIM + ti] = float("inf")
    d2_ts[int(n_mid) :, :PORT_DIM] = float("inf")
    syn_d2_1, syn_nb_1 = torch.topk(d2_ts, int(k_syn), dim=-1, largest=False, sorted=True)

    vec_ji = pos_tis_1[:, None, :] - pos_src_1[syn_nb_1]
    dist_ji = torch.sqrt((vec_ji * vec_ji).sum(dim=-1, keepdim=True).clamp_min(1e-12))
    u_ji_1 = (vec_ji / dist_ji).contiguous()

    px_t, py_t, pz_t = pos_tis_1[:, 0], pos_tis_1[:, 1], pos_tis_1[:, 2]
    sx = torch.clamp(px_t * 8.0 - 0.5, 0.0, 7.0)
    sy = torch.clamp(py_t * 8.0 - 0.5, 0.0, 7.0)
    sz = torch.clamp(pz_t * 8.0 - 0.5, 0.0, 7.0)
    i0 = torch.clamp(torch.floor(sx).to(torch.long), 0, 6); tx = sx - i0.to(torch.float32); i1 = i0 + 1
    j0 = torch.clamp(torch.floor(sy).to(torch.long), 0, 6); ty = sy - j0.to(torch.float32); j1 = j0 + 1
    k0 = torch.clamp(torch.floor(sz).to(torch.long), 0, 6); tz = sz - k0.to(torch.float32); k1 = k0 + 1
    wx0, wy0, wz0 = 1.0 - tx, 1.0 - ty, 1.0 - tz
    p2g_idx_1 = torch.stack(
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
    ).contiguous()
    p2g_w_1 = torch.stack(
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
    ).contiguous()
    sc_1 = int((syn_nb_1[int(n_mid) :, :] < PORT_DIM).sum().item())

    entry = (
        pos_tis_1.contiguous(),
        zw_1.contiguous(),
        syn_nb_1.contiguous(),
        syn_d2_1.contiguous(),
        u_ji_1,
        p2g_idx_1,
        p2g_w_1,
        sc_1,
    )
    _T3_GEOM_CACHE[ckey] = entry
    _T3_GEOM_CACHE.move_to_end(ckey)
    while len(_T3_GEOM_CACHE) > MAX_T3_GEOM_CACHE:
        _T3_GEOM_CACHE.popitem(last=False)
    return entry


def init_t3_batch(
    *,
    raw_genomes: torch.Tensor,
    birth_seeds: list[int],
    n_mid: int = 192,
    k_syn: int = 32,
    max_d: int = 24,
    max_lsyn: float = 0.0,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Build Euclidean closed-box [0, 1]^3 geometry and zero-dark initial state for T3."""
    b_size = int(raw_genomes.shape[0])
    if len(birth_seeds) != b_size:
        raise ValueError(f"birth_seeds len ({len(birth_seeds)}) != batch ({b_size})")

    n_tis = int(n_mid) + ACTION_DIM
    dec = decode_t3_genome(raw_genomes.to(device=device, dtype=torch.float32), max_d=max_d, max_lsyn=max_lsyn)

    uniq_map: dict[int, int] = {}
    uniq_entries: list[tuple[Any, ...]] = []
    seed_idx_list: list[int] = []
    for sk_raw in birth_seeds:
        sk = int(sk_raw)
        if sk not in uniq_map:
            uniq_map[sk] = len(uniq_entries)
            uniq_entries.append(_build_single_t3_geom(int(n_mid), int(k_syn), sk))
        seed_idx_list.append(uniq_map[sk])

    pos_tis_u = torch.stack([e[0] for e in uniq_entries], dim=0).to(device=device)
    zw_u = torch.stack([e[1] for e in uniq_entries], dim=0).to(device=device)
    syn_nb_u = torch.stack([e[2] for e in uniq_entries], dim=0).to(device=device)
    syn_d2_u = torch.stack([e[3] for e in uniq_entries], dim=0).to(device=device)
    u_ji_u = torch.stack([e[4] for e in uniq_entries], dim=0).to(device=device)
    p2g_idx_u = torch.stack([e[5] for e in uniq_entries], dim=0).to(device=device)
    p2g_w_u = torch.stack([e[6] for e in uniq_entries], dim=0).to(device=device)
    sc_u = [int(e[7]) for e in uniq_entries]

    seed_idx_t = torch.tensor(seed_idx_list, dtype=torch.long, device=device)
    pos_tis = pos_tis_u[seed_idx_t].contiguous()
    zw = zw_u[seed_idx_t].contiguous()
    syn_nb = syn_nb_u[seed_idx_t].contiguous()
    syn_d2 = syn_d2_u[seed_idx_t].contiguous()
    u_ji = u_ji_u[seed_idx_t].contiguous()
    p2g_idx = p2g_idx_u[seed_idx_t].contiguous()
    p2g_w = p2g_w_u[seed_idx_t].contiguous()
    s_to_m_shortcuts = sum(sc_u[idx] for idx in seed_idx_list)

    l_syn2 = (2.0 * (dec["l_syn"] ** 2))[:, None, None]
    raw_k = torch.exp(-syn_d2 / l_syn2.clamp_min(1e-12))
    inv_z = 1.0 / torch.sqrt((raw_k * raw_k).sum(dim=-1, keepdim=True).clamp_min(1e-12))
    k_syn_hat = (raw_k * inv_z).contiguous()

    # CRITICAL FIX vs T2: unit-variance W multiplied by sigma_w0 ONLY (no double inv_z!)
    W = dec["sigma_w0"][:, None, None] * zw

    state = {
        "W": W,
        "e_mat": torch.zeros((b_size, n_tis, int(k_syn)), dtype=torch.float32, device=device),
        "u": torch.zeros((b_size, n_tis), dtype=torch.float32, device=device),
        "h": torch.zeros((b_size, n_tis), dtype=torch.float32, device=device),
        "u_bar": torch.zeros((b_size, n_tis), dtype=torch.float32, device=device),
        "v_rms": torch.zeros((b_size, n_tis), dtype=torch.float32, device=device),
        "vel": torch.zeros((b_size, n_tis, 3), dtype=torch.float32, device=device),
        "vel_fb": torch.zeros((b_size, n_tis, 3), dtype=torch.float32, device=device),
        "grid_p": torch.zeros((b_size, MAC_N, MAC_N, MAC_N), dtype=torch.float32, device=device),
        "grid_vx": torch.zeros((b_size, MAC_N, MAC_N, MAC_N), dtype=torch.float32, device=device),
        "grid_vy": torch.zeros((b_size, MAC_N, MAC_N, MAC_N), dtype=torch.float32, device=device),
        "grid_vz": torch.zeros((b_size, MAC_N, MAC_N, MAC_N), dtype=torch.float32, device=device),
        "r_bar": torch.zeros((b_size,), dtype=torch.float32, device=device),
    }
    geom: dict[str, Any] = {
        "n_mid": int(n_mid),
        "k_syn": int(k_syn),
        "n_tis": n_tis,
        "pos_tis": pos_tis,
        "syn_nb": syn_nb,
        "syn_nb_flat": syn_nb.reshape(b_size, -1).contiguous(),
        "u_ji": u_ji,
        "k_syn_hat": k_syn_hat,
        "p2g_idx": p2g_idx,
        "p2g_w": p2g_w,
        "s_to_m_shortcuts": s_to_m_shortcuts,
        "_geom_id_b": seed_idx_t.to(torch.int32).contiguous(),
        "_pos_tis_u": pos_tis_u,
        "_syn_nb_u": syn_nb_u,
        "_u_ji_u": u_ji_u,
        "_t3_geom_dedup_valid": True,
        **dec,
    }
    return state, geom


def permute_t3_state_and_params(
    state: dict[str, torch.Tensor],
    geom: dict[str, Any],
    perm_mid: torch.Tensor,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Permute intermediate neurons (leaving S and M order intact) for T3 equivariance testing."""
    b_size = int(state["W"].shape[0])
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
        "u_bar": state["u_bar"][:, tis_perm].clone(),
        "v_rms": state["v_rms"][:, tis_perm].clone(),
        "vel": state["vel"][:, tis_perm, :].clone(),
        "vel_fb": state["vel_fb"][:, tis_perm, :].clone(),
        "grid_p": state["grid_p"].clone(),
        "grid_vx": state["grid_vx"].clone(),
        "grid_vy": state["grid_vy"].clone(),
        "grid_vz": state["grid_vz"].clone(),
        "r_bar": state["r_bar"].clone(),
    }
    new_syn_nb = inv_src[geom["syn_nb"][:, tis_perm, :]].clone()
    new_geom = dict(geom)
    new_geom["pos_tis"] = geom["pos_tis"][:, tis_perm, :].clone()
    new_geom["syn_nb"] = new_syn_nb
    new_geom["syn_nb_flat"] = new_syn_nb.reshape(b_size, -1).contiguous()
    new_geom["u_ji"] = geom["u_ji"][:, tis_perm, :, :].clone()
    new_geom["k_syn_hat"] = geom["k_syn_hat"][:, tis_perm, :].clone()
    new_geom["p2g_idx"] = geom["p2g_idx"][:, tis_perm, :].clone()
    new_geom["p2g_w"] = geom["p2g_w"][:, tis_perm, :].clone()
    new_geom["_t3_geom_dedup_valid"] = False
    new_geom.pop("_nvrtc_packed", None)
    return new_state, new_geom


def resolve_t3_backend(
    backend: str,
    *,
    device: torch.device,
    n_mid: int,
    k_syn: int,
) -> str:
    """Resolve active execution backend (`cuda` NVRTC kernel vs `pytorch` reference)."""
    req = str(backend).strip().lower()
    if req not in ("auto", "cuda", "pytorch"):
        raise ValueError(f"Unsupported backend={backend!r}; expected 'auto', 'cuda', or 'pytorch'")
    if req == "pytorch":
        return "pytorch"
    if req == "cuda":
        if device.type != "cuda":
            raise RuntimeError(f"backend='cuda' requested, but device is {device}")
        return "cuda"
    if device.type == "cuda" and int(k_syn) in (8, 16, 32) and int(n_mid) <= 256:
        try:
            t3_cuda._t3_layout_candidates(int(n_mid), int(k_syn))
            return "cuda"
        except ValueError:
            return "pytorch"
    return "pytorch"


# ---------------------------------------------------------------------------
# Dual-Role Rollout: Additive Slow-Vortex Memory + Advected Volumetric Echo
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_t3_rollout(
    *,
    state: dict[str, torch.Tensor],
    geom: dict[str, Any],
    stream: T1Stream,
    k_start: int = 0,
    k_end: int | None = None,
    plastic: bool = True,
    frozen_fluid: bool = False,
    zero_force: bool = False,
    no_fwd_flow: bool = False,
    zero_echo: bool = False,
    omit_cue1: bool = False,
    omit_sensory: bool = False,
    use_gumbel: bool = True,
    gumbel_seed: int = 12345,
    paired_halves: bool = False,
    shuffled_rewards: torch.Tensor | None = None,
    fluid_substeps: int = 1,
    echo_steps: int = 2,
    mid_glob_weight: float = 0.0,
    record_traces: bool = False,
    backend: str = "auto",
    gpu_profile: str = "auto",
    step_callback: Any = None,
) -> dict[str, Any]:
    """Run T3 dual-role slow-vortex memory + background-advected volumetric reward echo rollout."""
    dev = state["W"].device
    b_size = int(state["W"].shape[0])
    n_mid = int(geom["n_mid"])
    n_tis = int(geom["n_tis"])
    k_syn = int(geom["k_syn"])
    t_end = int(stream.total_ticks if k_end is None else k_end)

    active_backend = "pytorch" if step_callback is not None else resolve_t3_backend(backend, device=dev, n_mid=n_mid, k_syn=k_syn)
    if active_backend == "cuda":
        return t3_cuda.run_t3_rollout_cuda(
            state=state,
            geom=geom,
            stream=stream,
            k_start=k_start,
            k_end=k_end,
            plastic=plastic,
            frozen_fluid=frozen_fluid,
            zero_force=zero_force,
            no_fwd_flow=no_fwd_flow,
            zero_echo=zero_echo,
            omit_cue1=omit_cue1,
            omit_sensory=omit_sensory,
            use_gumbel=use_gumbel,
            gumbel_seed=gumbel_seed,
            paired_halves=paired_halves,
            shuffled_rewards=shuffled_rewards,
            fluid_substeps=fluid_substeps,
            echo_steps=echo_steps,
            mid_glob_weight=mid_glob_weight,
            record_traces=record_traces,
            gpu_profile=gpu_profile,
        )

    if dev.type == "cuda":
        t3_cuda.enforce_pure_fp32()

    if paired_halves and b_size % 2 != 0:
        raise ValueError(f"paired_halves=True requires even batch size, got {b_size}")

    W = state["W"].clone()
    e_mat = state["e_mat"].clone()
    u = state["u"].clone()
    h = state["h"].clone()
    u_bar = state["u_bar"].clone()
    v_rms = state["v_rms"].clone()
    vel = state["vel"].clone()
    vel_fb = state["vel_fb"].clone()
    grid_p = state["grid_p"].clone()
    grid_vx = state["grid_vx"].clone()
    grid_vy = state["grid_vy"].clone()
    grid_vz = state["grid_vz"].clone()
    r_bar = state["r_bar"].clone()

    syn_nb_flat = geom["syn_nb_flat"]
    u_ji = geom["u_ji"]
    u_ji_mid = u_ji[:, :n_mid, :, :]
    u_ji_m = u_ji[:, n_mid:, :, :]
    k_syn_hat = geom["k_syn_hat"]
    p2g_idx = geom["p2g_idx"]
    p2g_w = geom["p2g_w"]
    flat_p2g_idx = p2g_idx.reshape(b_size, -1)
    flat_p2g_m = p2g_idx[:, n_mid:, :].reshape(b_size, -1)
    p2g_w_m = p2g_w[:, n_mid:, :]

    px_t, py_t, pz_t = geom["pos_tis"][..., 0], geom["pos_tis"][..., 1], geom["pos_tis"][..., 2]
    px_c = torch.clamp(px_t, 0.0625, 0.9375)
    py_c = torch.clamp(py_t, 0.0625, 0.9375)
    pz_c = torch.clamp(pz_t, 0.0625, 0.9375)

    a_act = geom["a_act"][:, None]
    lam_u = geom["lam_u"][:, None]
    temp_act = geom["temp_act"][:, None]
    eta_w = geom["eta_w"][:, None, None]
    lam_w = geom["lam_w"][:, None, None]
    lam_e_trial = geom["lam_e_trial"][:, None, None]
    lam_ubar = geom["lam_ubar"][:, None]
    lam_r = geom["lam_r"]
    nu = geom["nu"]
    mu_visc = geom["mu_visc"]
    mu_adv = geom["mu_adv"]
    c_f = geom["c_f"][:, None]
    c_v2u = geom["c_v2u"][:, None]
    c_fb = geom["c_fb"]
    beta_echo = geom["beta_echo"]

    d_ticks = geom["d_ticks"].reshape(b_size)
    max_d = int(d_ticks.max().item())
    inv_dticks = 1.0 / d_ticks.to(torch.float32)[:, None, None]
    b_world = torch.arange(b_size, device=dev) % int(stream.b_unit)

    src = torch.empty((b_size, PORT_DIM + n_tis), dtype=torch.float32, device=dev)
    ones_motor = torch.ones((b_size, ACTION_DIM), dtype=torch.float32, device=dev)
    zero_fc_grid = torch.zeros((b_size, MAC_N, MAC_N, MAC_N), dtype=torch.float32, device=dev)
    zero_fc_flat = torch.zeros((b_size, MAC_CELLS), dtype=torch.float32, device=dev)
    g_act = torch.Generator(device=dev).manual_seed(int(gumbel_seed)) if use_gumbel else None

    r_hit_t = torch.tensor(float(stream.r_hit), dtype=torch.float32, device=dev)
    r_miss_t = torch.tensor(float(stream.r_miss), dtype=torch.float32, device=dev)
    r_off_t = torch.tensor(float(stream.r_off), dtype=torch.float32, device=dev)

    # Precompute host boolean mask ONCE so non-READY trials incur zero per-tick GPU sync
    rdy_any_k = stream.ready_unit.any(dim=1).cpu().tolist()

    f_acc = torch.empty((b_size, n_tis, 3), dtype=torch.float32, device=dev)
    j_acc_m = torch.empty((b_size, ACTION_DIM, 3), dtype=torch.float32, device=dev)
    c_acc = torch.empty((b_size, n_tis, k_syn), dtype=torch.float32, device=dev)

    n_k = t_end - int(k_start)
    rec_rew = torch.empty((n_k, b_size), dtype=torch.float32, device=dev) if record_traces else None
    rec_cm = torch.empty((n_k, b_size), dtype=torch.bool, device=dev) if record_traces else None
    rec_ht = torch.empty((n_k, b_size), dtype=torch.bool, device=dev) if record_traces else None

    r_sum = torch.zeros((b_size,), dtype=torch.float32, device=dev)
    dead_cnt = torch.zeros((b_size,), dtype=torch.float32, device=dev)
    rdy_cnt = torch.zeros((b_size,), dtype=torch.float32, device=dev)
    echo_v_acc = torch.zeros((), dtype=torch.float32, device=dev)
    echo_cnt = 0

    vsat2 = FIXED_V_SAT * FIXED_V_SAT
    vsat_fb2 = FIXED_V_SAT_FB * FIXED_V_SAT_FB
    jsat2 = FIXED_J_SAT * FIXED_J_SAT
    substeps = max(1, int(fluid_substeps))
    k_echo = max(1, int(echo_steps))
    mg_w = float(mid_glob_weight)

    need_fwd_force = (not frozen_fluid) and (not zero_force)
    allow_echo = plastic and (not frozen_fluid) and (not zero_echo)

    for idx_k, k in enumerate(range(int(k_start), t_end)):
        is_rdy_tick = bool(rdy_any_k[k])
        run_echo_k = allow_echo and is_rdy_tick

        if omit_sensory:
            src[:, :PORT_DIM].zero_()
        else:
            x_k = stream.obs_unit[k, b_world]
            if omit_cue1 and stream.phase_unit is not None:
                is_cue1 = (stream.phase_unit[k, b_world] == PHASE_CUE1)[:, None]
                x_k = torch.where(is_cue1, torch.zeros_like(x_k), x_k)
            src[:, :PORT_DIM].copy_(x_k)
        tgt_k = stream.target_unit[k, b_world]
        rdy_k = stream.ready_unit[k, b_world]

        # 1. Precompute trial-constant effective weights & additive slow-vortex memory readout
        kw = k_syn_hat * W
        m_vec = torch.matmul(kw.unsqueeze(2), u_ji).squeeze(2)
        if (not frozen_fluid) and (not no_fwd_flow):
            m_hat = m_vec * torch.rsqrt((m_vec * m_vec).sum(dim=-1, keepdim=True) + jsat2)
            v_hat = vel * torch.rsqrt((vel * vel).sum(dim=-1, keepdim=True) + vsat2)
            u_flow = c_v2u * (v_hat * m_hat).sum(dim=-1)
        else:
            u_flow = None

        if plastic:
            e_mat.mul_(1.0 - lam_e_trial)

        f_acc.zero_()
        j_acc_m.zero_()
        c_acc.zero_()

        # 2. Fast bipolar neural settling loop (`D` micro-steps)
        for tau in range(max_d):
            act2 = (tau < d_ticks)[:, None]
            src[:, PORT_DIM:].copy_(h)
            src_nb = torch.gather(src, 1, syn_nb_flat).view(b_size, n_tis, k_syn)
            wke = kw * src_nb
            z_syn = wke.sum(dim=-1)
            z_tot = z_syn + u_flow if u_flow is not None else z_syn

            u = torch.where(act2, (1.0 - lam_u) * u + lam_u * z_tot, u)
            hp_bip = torch.tanh(a_act * u)
            h = torch.where(act2, hp_bip, h)

            if plastic:
                psi_mid = torch.tanh(a_act * (u[:, :n_mid] - u_bar[:, :n_mid]))
                psi = torch.cat([psi_mid, ones_motor], dim=1)
                psi_m = torch.where(act2, psi, 0.0)
                c_acc.addcmul_(psi_m[:, :, None], src_nb)

            if need_fwd_force:
                j_vec = torch.matmul(wke.unsqueeze(2), u_ji).squeeze(2)
                j_norm_inv = torch.rsqrt((j_vec * j_vec).sum(dim=-1) + jsat2)
                f_scale = torch.where(act2, c_f * hp_bip * j_norm_inv, 0.0)
                f_acc.addcmul_(j_vec, f_scale[..., None])
                if run_echo_k:
                    j_acc_m.add_(torch.where(act2[:, :, None], j_vec[:, n_mid:, :], 0.0))
            elif run_echo_k:
                j_m_step = torch.matmul(wke[:, n_mid:, :].unsqueeze(2), u_ji_m).squeeze(2)
                j_acc_m.add_(torch.where(act2[:, :, None], j_m_step, 0.0))

        # 3. Trial-end slow traces, zero-dark-protected Softmax/Gumbel commit, echo & plasticity
        u_bar.mul_(1.0 - lam_ubar).add_(u * lam_ubar)
        if plastic:
            e_mat.add_((c_acc * inv_dticks) * lam_e_trial)

        m_log = u[:, n_mid:]
        is_dead = m_log.abs().amax(dim=-1) < 1e-12
        s = m_log / temp_act
        s_shift = s - s.amax(dim=-1, keepdim=True)
        exp_s = torch.exp(s_shift)
        pi = exp_s / exp_s.sum(dim=-1, keepdim=True).clamp_min(1e-12)

        if use_gumbel:
            if paired_halves:
                half = b_size // 2
                u_h = torch.rand((half, ACTION_DIM), generator=g_act, device=dev, dtype=torch.float32)
                u_g = torch.cat([u_h, u_h], dim=0)
            else:
                u_g = torch.rand((b_size, ACTION_DIM), generator=g_act, device=dev, dtype=torch.float32)
            gumbel = -torch.log(-torch.log(u_g.clamp(1e-6, 1.0 - 1e-6)))
            q_act = torch.log(pi.clamp_min(1e-12)) + gumbel
            act = torch.argmax(q_act, dim=-1)
        else:
            act = torch.argmax(m_log, dim=-1)

        hit = rdy_k & (~is_dead) & (act == tgt_k)
        r_env = torch.where(rdy_k, torch.where(hit, r_hit_t, r_miss_t), r_off_t)
        delta_k = torch.zeros((b_size,), dtype=torch.float32, device=dev)
        vx_e_k, vy_e_k, vz_e_k, p_e_k = None, None, None, None

        r_sum = r_sum + r_env
        rdy_cnt = rdy_cnt + rdy_k.float()
        dead_cnt = dead_cnt + (rdy_k & is_dead).float()
        if rec_rew is not None:
            rec_rew[idx_k] = r_env
            rec_cm[idx_k] = rdy_k
            rec_ht[idx_k] = hit

        if plastic and is_rdy_tick:
            one_hot = F.one_hot(act, num_classes=ACTION_DIM).to(torch.float32)
            valid_rdy = rdy_k & (~is_dead)
            d_m = torch.where(valid_rdy[:, None], one_hot - pi, 0.0)

            r_eff = shuffled_rewards[k, b_world] if shuffled_rewards is not None else r_env
            delta = torch.where(valid_rdy, r_eff - r_bar, 0.0)
            delta_k = delta
            r_bar = torch.where(rdy_k, (1.0 - lam_r) * r_bar + lam_r * r_eff, r_bar)
            do_upd = valid_rdy & (delta != 0.0)

            if not frozen_fluid and not zero_echo:
                j_mean_m = j_acc_m * inv_dticks
                dir_m = -(j_mean_m + 0.1 * m_vec[:, n_mid:, :])
                dir_m_hat = dir_m * torch.rsqrt((dir_m * dir_m).sum(dim=-1, keepdim=True) + jsat2)
                f_echo_m = (c_fb[:, None] * delta[:, None] * d_m)[..., None] * dir_m_hat

                ef_x = torch.zeros((b_size, MAC_CELLS), dtype=torch.float32, device=dev)
                ef_y = torch.zeros((b_size, MAC_CELLS), dtype=torch.float32, device=dev)
                ef_z = torch.zeros((b_size, MAC_CELLS), dtype=torch.float32, device=dev)
                ef_x.scatter_add_(1, flat_p2g_m, (p2g_w_m * f_echo_m[..., 0:1]).reshape(b_size, -1))
                ef_y.scatter_add_(1, flat_p2g_m, (p2g_w_m * f_echo_m[..., 1:2]).reshape(b_size, -1))
                ef_z.scatter_add_(1, flat_p2g_m, (p2g_w_m * f_echo_m[..., 2:3]).reshape(b_size, -1))
                ef_x3 = ef_x.reshape(b_size, MAC_N, MAC_N, MAC_N)
                ef_y3 = ef_y.reshape(b_size, MAC_N, MAC_N, MAC_N)
                ef_z3 = ef_z.reshape(b_size, MAC_N, MAC_N, MAC_N)

                p_e = torch.zeros_like(grid_p)
                vx_e = torch.zeros_like(grid_vx)
                vy_e = torch.zeros_like(grid_vy)
                vz_e = torch.zeros_like(grid_vz)
                for es in range(k_echo):
                    p_e, vx_e, vy_e, vz_e = mac_box_echo_step(
                        p_e=p_e, vx_e=vx_e, vy_e=vy_e, vz_e=vz_e,
                        bg_vx=grid_vx, bg_vy=grid_vy, bg_vz=grid_vz,
                        fc_x=ef_x3 if es == 0 else zero_fc_grid,
                        fc_y=ef_y3 if es == 0 else zero_fc_grid,
                        fc_z=ef_z3 if es == 0 else zero_fc_grid,
                        nu_echo=FIXED_NU_ECHO, gamma_p=FIXED_GAMMA_P, c_s=FIXED_C_S,
                        mu_visc=mu_visc, mu_adv=mu_adv,
                    )
                vel_fb = torch.stack(
                    [
                        _sample_box_face(vx_e, px_c, py_t, pz_t, "x"),
                        _sample_box_face(vy_e, px_t, py_c, pz_t, "y"),
                        _sample_box_face(vz_e, px_t, py_t, pz_c, "z"),
                    ],
                    dim=-1,
                )
                echo_v_acc = echo_v_acc + torch.sqrt((vel_fb * vel_fb).sum(dim=-1)).mean()
                echo_cnt += 1
                if step_callback is not None:
                    vx_e_k, vy_e_k, vz_e_k, p_e_k = vx_e, vy_e, vz_e, p_e
            else:
                vel_fb.zero_()

            # Per-node RMS self-calibration & Oja weight update
            e_tilde = e_mat.clone()
            e_tilde[:, n_mid:, :] = d_m[:, :, None] * e_mat[:, n_mid:, :]
            ms_i = (e_tilde * e_tilde).mean(dim=-1)
            v_rms = torch.where(do_upd[:, None], (1.0 - lam_r[:, None]) * v_rms + lam_r[:, None] * ms_i, v_rms)
            e_hat = e_tilde * torch.rsqrt(v_rms[:, :, None] + 1e-8)

            drive_m = delta[:, None, None] * e_hat[:, n_mid:, :]
            v_fb_mid = vel_fb[:, :n_mid, :]
            vh_fb = v_fb_mid * torch.rsqrt((v_fb_mid * v_fb_mid).sum(dim=-1, keepdim=True) + vsat_fb2)
            alpha_fb = (vh_fb[:, :, None, :] * u_ji_mid).sum(dim=-1)
            mid_sig = beta_echo[:, None, None] * alpha_fb
            if mg_w != 0.0:
                mid_sig = mid_sig + mg_w * delta[:, None, None]
            drive_mid = mid_sig * e_hat[:, :n_mid, :]

            drive = torch.cat([drive_mid, drive_m], dim=1)
            has_drive = do_upd[:, None] & (drive.abs().amax(dim=-1) > 0.0)
            w_new = (1.0 - lam_w * (h * h)[:, :, None]) * W + eta_w * torch.tanh(drive)
            W = torch.where(has_drive[:, :, None], w_new, W)

        # 4. Slow closed-box forward fluid macro-step (Role A persistent memory vortex)
        if not frozen_fluid:
            fc_x = torch.zeros((b_size, MAC_CELLS), dtype=torch.float32, device=dev)
            fc_y = torch.zeros((b_size, MAC_CELLS), dtype=torch.float32, device=dev)
            fc_z = torch.zeros((b_size, MAC_CELLS), dtype=torch.float32, device=dev)
            if not zero_force:
                f_mean = f_acc * inv_dticks
                fc_x.scatter_add_(1, flat_p2g_idx, (p2g_w * f_mean[..., 0:1]).reshape(b_size, -1))
                fc_y.scatter_add_(1, flat_p2g_idx, (p2g_w * f_mean[..., 1:2]).reshape(b_size, -1))
                fc_z.scatter_add_(1, flat_p2g_idx, (p2g_w * f_mean[..., 2:3]).reshape(b_size, -1))

            fc_x3 = fc_x.reshape(b_size, MAC_N, MAC_N, MAC_N)
            fc_y3 = fc_y.reshape(b_size, MAC_N, MAC_N, MAC_N)
            fc_z3 = fc_z.reshape(b_size, MAC_N, MAC_N, MAC_N)
            fc_d3 = zero_fc_flat.reshape(b_size, MAC_N, MAC_N, MAC_N)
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

        if step_callback is not None:
            step_callback(
                k,
                {
                    "x_k": src[:, :PORT_DIM],
                    "h": h,
                    "pi": pi,
                    "act": act,
                    "tgt": tgt_k,
                    "rdy": rdy_k,
                    "hit": hit,
                    "delta": delta_k,
                    "grid_p": grid_p,
                    "grid_vx": grid_vx,
                    "grid_vy": grid_vy,
                    "grid_vz": grid_vz,
                    "vel": vel,
                    "p_e": p_e_k,
                    "vx_e": vx_e_k,
                    "vy_e": vy_e_k,
                    "vz_e": vz_e_k,
                    "vel_fb": vel_fb,
                    "W": W,
                },
            )

    state["W"].copy_(W)
    state["e_mat"].copy_(e_mat)
    state["u"].copy_(u)
    state["h"].copy_(h)
    state["u_bar"].copy_(u_bar)
    state["v_rms"].copy_(v_rms)
    state["vel"].copy_(vel)
    state["vel_fb"].copy_(vel_fb)
    state["grid_p"].copy_(grid_p)
    state["grid_vx"].copy_(grid_vx)
    state["grid_vy"].copy_(grid_vy)
    state["grid_vz"].copy_(grid_vz)
    state["r_bar"].copy_(r_bar)

    flow_diag = compute_box_flow_diagnostics(grid_vx, grid_vy, grid_vz, vel)
    flow_diag["echo_v_rms"] = float((echo_v_acc / max(1, echo_cnt)).item()) if echo_cnt > 0 else 0.0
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


# ---------------------------------------------------------------------------
# SHADE Evolution & Built-in 7-Arm Causal Ablation Suite
# ---------------------------------------------------------------------------

def _eval_population_t3(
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
    echo_steps: int,
    mid_glob_weight: float,
    gen_seed: int,
    device: torch.device,
    paired_halves: bool = False,
    shared_crn_birth: bool = False,
    stream: T1Stream | None = None,
    backend: str = "auto",
    gpu_profile: str = "auto",
) -> tuple[torch.Tensor, dict[str, float]]:
    if stream is None:
        stream = build_t1_stream(world_tag, world_seeds, split="dev", era_len=era_len, device=device)
    n_pop = int(pop.shape[0])
    n_dev = len(world_seeds)
    rep_pop = pop.repeat_interleave(n_dev, dim=0)
    if shared_crn_birth:
        # Full-population Common Random Numbers (CRN): 1 birth layout per world per gen
        # Lower selection variance + deduplicates geometry cache from B down to n_dev (~2x faster).
        b_seeds = [int(gen_seed) * 1009 + w for _ in range(n_pop) for w in range(n_dev)]
    elif paired_halves:
        assert n_pop % 2 == 0
        half = n_pop // 2
        b_half = [int(gen_seed) * 1009 + i * 37 + w for i in range(half) for w in range(n_dev)]
        b_seeds = b_half + b_half
    else:
        b_seeds = [int(gen_seed) * 1009 + i * 37 + w for i in range(n_pop) for w in range(n_dev)]

    st, gm = init_t3_batch(
        raw_genomes=rep_pop, birth_seeds=b_seeds,
        n_mid=n_mid, k_syn=k_syn, max_d=max_d, max_lsyn=max_lsyn, device=device,
    )
    res = run_t3_rollout(
        state=st,
        geom=gm,
        stream=stream,
        use_gumbel=True,
        gumbel_seed=12345 + int(gen_seed),
        paired_halves=paired_halves,
        fluid_substeps=fluid_substeps,
        echo_steps=echo_steps,
        mid_glob_weight=mid_glob_weight,
        record_traces=True,
        backend=backend,
        gpu_profile=gpu_profile,
    )
    met = compute_late_metrics(res["rec_cm"], res["rec_ht"], res["rec_rew"], era_len=era_len)
    fit = met["late3_mean_acc"].reshape(n_pop, n_dev).mean(dim=1)
    return fit, res["flow_diag"]


def train_t3_shade(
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
    echo_steps: int,
    mid_glob_weight: float,
    device: torch.device,
    backend: str = "auto",
    gpu_profile: str = "auto",
    raw_bound: float = 12.0,
    val_n: int = 0,
) -> dict[str, Any]:
    if device.type == "cuda":
        t3_cuda.enforce_pure_fp32()
    rng = torch.Generator(device="cpu").manual_seed(int(train_seed) * 7919 + 42)
    center = make_t3_init_center()
    rb = max(0.5, float(raw_bound))
    pop = (center[None, :] + 0.55 * torch.randn((n_pop, T3_DIM), generator=rng, dtype=torch.float32)).clamp(-rb, rb).to(device)
    pop[0] = center.to(device)

    mem_size = 6
    mem_f = torch.full((mem_size,), 0.5, dtype=torch.float32)
    mem_cr = torch.full((mem_size,), 0.5, dtype=torch.float32)
    mem_ptr = 0
    archive: list[torch.Tensor] = []

    n_val = int(val_n) if int(val_n) > 0 else max(2, min(8, n_dev * 2))
    val_seeds = list(VAL_DEV_SEEDS[: min(len(VAL_DEV_SEEDS), n_val)])
    val_stream = build_t1_stream(world_tag, val_seeds, split="dev", era_len=era_len, device=device)
    best_val = -1.0
    best_genome = center.clone()
    trace: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    dev0 = dynamic_dev_seeds(train_seed, 0, n_dev)
    fit, _ = _eval_population_t3(
        pop=pop, world_seeds=dev0, world_tag=world_tag, era_len=era_len,
        n_mid=n_mid, k_syn=k_syn, max_d=max_d, max_lsyn=max_lsyn,
        fluid_substeps=fluid_substeps, echo_steps=echo_steps, mid_glob_weight=mid_glob_weight,
        gen_seed=train_seed * 1000, device=device, backend=backend, gpu_profile=gpu_profile,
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
            j_rand = int(torch.randint(0, T3_DIM, (1,), generator=rng).item())
            mask = torch.rand((T3_DIM,), generator=rng) < cri
            mask[j_rand] = True
            children[i] = torch.where(mask, mutant, xi).clamp(-rb, rb)

        ch_dev = children.to(device)
        both_fit, _ = _eval_population_t3(
            pop=torch.cat([pop, ch_dev], dim=0), world_seeds=dev_seeds, world_tag=world_tag, era_len=era_len,
            n_mid=n_mid, k_syn=k_syn, max_d=max_d, max_lsyn=max_lsyn,
            fluid_substeps=fluid_substeps, echo_steps=echo_steps, mid_glob_weight=mid_glob_weight,
            gen_seed=train_seed * 1000 + gen, device=device, paired_halves=True,
            backend=backend, gpu_profile=gpu_profile,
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

        if gen == 1 or gen % 5 == 0 or gen == evo_gens:
            top4 = pop[torch.argsort(fit, descending=True)[: min(4, n_pop)]]
            v_fit, v_fl = _eval_population_t3(
                pop=top4, world_seeds=val_seeds, world_tag=world_tag, era_len=era_len,
                n_mid=n_mid, k_syn=k_syn, max_d=max_d, max_lsyn=max_lsyn,
                fluid_substeps=fluid_substeps, echo_steps=echo_steps, mid_glob_weight=mid_glob_weight,
                gen_seed=9000 + train_seed, device=device, stream=val_stream,
                backend=backend, gpu_profile=gpu_profile,
            )
            vi = int(torch.argmax(v_fit).item())
            vs = float(v_fit[vi].item())
            if vs > best_val:
                best_val = vs
                best_genome = top4[vi].detach().cpu().clone()
            dec_b = format_decoded_t3_genome(best_genome, max_d=max_d, max_lsyn=max_lsyn)
            print(
                f"[gen {gen:3d}/{evo_gens}] {gen_dt:.1f}s | dev_best={float(fit[best_idx].item()):.4f} "
                f"| val_best={best_val:.4f} | D={dec_b['d_ticks']} lu={dec_b['lam_u']:.3f} "
                f"nu={dec_b['nu']:.3f} cv2u={dec_b['c_v2u']:.2f} cfb={dec_b['c_fb']:.2f} "
                f"becho={dec_b['beta_echo']:.2f} | curl={v_fl['curl_rms']:.4f} echo={v_fl['echo_v_rms']:.4f}",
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
                    "echo_v_rms": round(v_fl["echo_v_rms"], 5),
                }
            )

    return {
        "best_raw_genome": [float(x) for x in best_genome.tolist()],
        "decoded_genome": format_decoded_t3_genome(best_genome, max_d=max_d, max_lsyn=max_lsyn),
        "best_val_score": round(best_val, 5),
        "train_wall_sec": round(time.perf_counter() - t0, 2),
        "trace": trace,
    }


def train_t3_ga(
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
    echo_steps: int,
    mid_glob_weight: float,
    device: torch.device,
    backend: str = "auto",
    gpu_profile: str = "auto",
    raw_bound: float = 12.0,
    val_n: int = 0,
    log_every: int = 5,
    state_out: Path | None = None,
    resume_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train T3 18D genome with zero-SA, zero-score-prior 4-Island Metaheuristic GA (`meta4i_v3`)."""
    if device.type == "cuda":
        t3_cuda.enforce_pure_fp32()

    n_val = int(val_n) if int(val_n) > 0 else max(2, min(8, n_dev * 2))
    val_seeds = list(VAL_DEV_SEEDS[: min(len(VAL_DEV_SEEDS), n_val)])
    val_stream = build_t1_stream(world_tag, val_seeds, split="dev", era_len=era_len, device=device)

    def _eval_dev(cand_cpu: torch.Tensor, gen_idx: int) -> torch.Tensor:
        dev_seeds = dynamic_dev_seeds(train_seed, gen_idx, n_dev)
        # LPT sort by descending d_ticks to pack equal-length organisms into GPU waves (zero drift)
        d_cands = decode_t3_genome(cand_cpu, max_d=max_d, max_lsyn=max_lsyn)["d_ticks"]
        order = torch.argsort(d_cands, descending=True)
        cand_sorted = cand_cpu.index_select(0, order)
        fit_sorted, _ = _eval_population_t3(
            pop=cand_sorted.to(device), world_seeds=dev_seeds, world_tag=world_tag, era_len=era_len,
            n_mid=n_mid, k_syn=k_syn, max_d=max_d, max_lsyn=max_lsyn,
            fluid_substeps=fluid_substeps, echo_steps=echo_steps, mid_glob_weight=mid_glob_weight,
            gen_seed=train_seed * 1000 + gen_idx, device=device, paired_halves=False,
            shared_crn_birth=True, backend=backend, gpu_profile=gpu_profile,
        )
        fit_out = torch.empty_like(fit_sorted)
        fit_out.index_copy_(0, order.to(fit_sorted.device), fit_sorted)
        return fit_out

    def _eval_val(cand_cpu: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        return _eval_population_t3(
            pop=cand_cpu.to(device), world_seeds=val_seeds, world_tag=world_tag, era_len=era_len,
            n_mid=n_mid, k_syn=k_syn, max_d=max_d, max_lsyn=max_lsyn,
            fluid_substeps=fluid_substeps, echo_steps=echo_steps, mid_glob_weight=mid_glob_weight,
            gen_seed=9000 + train_seed, device=device, stream=val_stream,
            backend=backend, gpu_profile=gpu_profile,
        )

    return t3_meta_ga.run_t3_meta4i_ga(
        train_seed=train_seed,
        evo_gens=evo_gens,
        n_pop=n_pop,
        n_dev=n_dev,
        raw_bound=raw_bound,
        max_lsyn=max_lsyn,
        max_d=max_d,
        eval_dev_fn=_eval_dev,
        eval_val_fn=_eval_val,
        format_decoded_fn=lambda g: format_decoded_t3_genome(g, max_d=max_d, max_lsyn=max_lsyn),
        log_every=log_every,
        state_out=state_out,
        resume_meta=resume_meta,
    )


def evaluate_t3_with_ablations(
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
    echo_steps: int,
    mid_glob_weight: float,
    eval_reps: int = 2,
    device: torch.device,
    backend: str = "auto",
    gpu_profile: str = "auto",
) -> dict[str, Any]:
    """Run held-out evaluation PLUS built-in T3 7-arm causal ablations."""
    if device.type == "cuda":
        t3_cuda.enforce_pure_fp32()
    stream = build_t1_stream(world_tag, eval_seeds, split="eval", era_len=era_len, device=device)
    n_w = len(eval_seeds)
    b_tot = n_w * int(eval_reps)
    rep_g = raw_genome.to(device)[None, :].expand(b_tot, T3_DIM).contiguous()
    b_seeds = [61001 + rep * 131 + wi for rep in range(int(eval_reps)) for wi in range(n_w)]

    def _run_arm(
        *,
        plastic: bool = True,
        frozen_fluid: bool = False,
        zero_force: bool = False,
        no_fwd_flow: bool = False,
        zero_echo: bool = False,
        omit_cue1: bool = False,
        shuffled: bool = False,
    ) -> tuple[dict[str, Any], list[float]]:
        st, gm = init_t3_batch(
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
        res = run_t3_rollout(
            state=st, geom=gm, stream=stream,
            plastic=plastic, frozen_fluid=frozen_fluid, zero_force=zero_force,
            no_fwd_flow=no_fwd_flow, zero_echo=zero_echo, omit_cue1=omit_cue1,
            use_gumbel=True, gumbel_seed=424242, shuffled_rewards=shuf_t,
            fluid_substeps=fluid_substeps, echo_steps=echo_steps,
            mid_glob_weight=mid_glob_weight, record_traces=True,
            backend=backend, gpu_profile=gpu_profile,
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
    nf_sum, nf_pw = _run_arm(no_fwd_flow=True)
    ne_sum, ne_pw = _run_arm(zero_echo=True)
    zf_sum, zf_pw = _run_arm(zero_force=True)
    np_sum, _ = _run_arm(plastic=False)
    sh_sum, _ = _run_arm(shuffled=True)

    ablations: dict[str, Any] = {
        "full": full_sum,
        "frozen_fluid": {"summary": frz_sum, "delta_vs_full": _paired_comparison(frz_pw, full_pw)},
        "no_fwd_flow": {"summary": nf_sum, "delta_vs_full": _paired_comparison(nf_pw, full_pw)},
        "no_echo": {"summary": ne_sum, "delta_vs_full": _paired_comparison(ne_pw, full_pw)},
        "zero_force": {"summary": zf_sum, "delta_vs_full": _paired_comparison(zf_pw, full_pw)},
        "no_plasticity": np_sum,
        "shuffled_reward": sh_sum,
    }
    if world_tag == "mirror_a":
        oc_sum, oc_pw = _run_arm(omit_cue1=True)
        ablations["omit_cue1"] = {"summary": oc_sum, "delta_vs_full": _paired_comparison(oc_pw, full_pw)}
    return ablations


# ---------------------------------------------------------------------------
# Built-in Smoke Verification (Zero Dark, Equivariance, Dual-Role Switches)
# ---------------------------------------------------------------------------

def run_t3_smoke_checks(
    *,
    world_tag: str,
    n_mid: int,
    k_syn: int,
    max_d: int,
    max_lsyn: float,
    fluid_substeps: int,
    echo_steps: int,
    mid_glob_weight: float,
    device: torch.device,
    backend: str = "auto",
    gpu_profile: str = "auto",
) -> dict[str, Any]:
    active_backend = resolve_t3_backend(backend, device=device, n_mid=n_mid, k_syn=k_syn)
    g = make_t3_init_center()
    raw = torch.stack([g, g + 0.1 * torch.randn(T3_DIM)], dim=0).to(device)
    st, gm = init_t3_batch(
        raw_genomes=raw, birth_seeds=[5101, 5102],
        n_mid=n_mid, k_syn=k_syn, max_d=max_d, max_lsyn=max_lsyn, device=device,
    )
    assert gm["s_to_m_shortcuts"] == 0, f"Unexpected S->M shortcuts: {gm['s_to_m_shortcuts']}"

    stream = build_t1_stream(world_tag, [101, 202], split="dev", era_len=24, device=device)
    t0 = time.perf_counter()
    res = run_t3_rollout(
        state=st, geom=gm, stream=stream, use_gumbel=True, gumbel_seed=12345,
        fluid_substeps=fluid_substeps, echo_steps=echo_steps, mid_glob_weight=mid_glob_weight,
        record_traces=True, backend=active_backend, gpu_profile=gpu_profile,
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    smoke_sec = time.perf_counter() - t0

    assert float(st["grid_vx"][:, 0, :, :].abs().max().item()) == 0.0
    assert float(st["grid_vy"][:, :, 0, :].abs().max().item()) == 0.0
    assert float(st["grid_vz"][:, :, :, 0].abs().max().item()) == 0.0
    assert res["flow_diag"]["curl_rms"] > 0.0, "Expected non-zero 3D curl vorticity!"
    assert res["flow_diag"]["echo_v_rms"] > 0.0, "Expected non-zero 3D reward echo velocity!"

    # Zero-dark-self-excitation check (`omit_sensory=True`)
    st_os, gm_os = init_t3_batch(raw_genomes=raw, birth_seeds=[5101, 5102], n_mid=n_mid, k_syn=k_syn, max_d=max_d, max_lsyn=max_lsyn, device=device)
    w_os0 = st_os["W"].clone()
    r_os = run_t3_rollout(
        state=st_os, geom=gm_os, stream=stream, omit_sensory=True, fluid_substeps=fluid_substeps,
        echo_steps=echo_steps, record_traces=True, backend=active_backend, gpu_profile=gpu_profile,
    )
    omit_dark_max = max(
        float(st_os["u"].abs().max().item()),
        float(st_os["h"].abs().max().item()),
        float(st_os["vel"].abs().max().item()),
        float(st_os["vel_fb"].abs().max().item()),
        float((st_os["W"] - w_os0).abs().max().item()),
        float(r_os["rec_ht"].float().sum().item()),
    )
    assert omit_dark_max == 0.0, f"Zero-dark violation: {omit_dark_max}"

    # Causal switches: frozen_fluid, zero_force, no_fwd_flow, zero_echo, no_plasticity
    st_f, gm_f = init_t3_batch(raw_genomes=raw, birth_seeds=[5101, 5102], n_mid=n_mid, k_syn=k_syn, max_d=max_d, max_lsyn=max_lsyn, device=device)
    r_f = run_t3_rollout(
        state=st_f, geom=gm_f, stream=stream, frozen_fluid=True, fluid_substeps=fluid_substeps,
        echo_steps=echo_steps, backend=active_backend, gpu_profile=gpu_profile,
    )
    assert float(st_f["vel"].abs().max().item()) == 0.0 and r_f["flow_diag"]["echo_v_rms"] == 0.0

    st_z, gm_z = init_t3_batch(raw_genomes=raw, birth_seeds=[5101, 5102], n_mid=n_mid, k_syn=k_syn, max_d=max_d, max_lsyn=max_lsyn, device=device)
    r_z = run_t3_rollout(
        state=st_z, geom=gm_z, stream=stream, zero_force=True, fluid_substeps=fluid_substeps,
        echo_steps=echo_steps, backend=active_backend, gpu_profile=gpu_profile,
    )
    assert float(st_z["vel"].abs().max().item()) == 0.0 and r_z["flow_diag"]["echo_v_rms"] > 0.0

    st_ne, gm_ne = init_t3_batch(raw_genomes=raw, birth_seeds=[5101, 5102], n_mid=n_mid, k_syn=k_syn, max_d=max_d, max_lsyn=max_lsyn, device=device)
    w_ne0 = st_ne["W"].clone()
    r_ne = run_t3_rollout(
        state=st_ne, geom=gm_ne, stream=stream, zero_echo=True, mid_glob_weight=0.0,
        fluid_substeps=fluid_substeps, echo_steps=echo_steps, backend=active_backend, gpu_profile=gpu_profile,
    )
    assert r_ne["flow_diag"]["echo_v_rms"] == 0.0
    assert float((st_ne["W"][:, :n_mid] - w_ne0[:, :n_mid]).abs().max().item()) == 0.0

    st_np, gm_np = init_t3_batch(raw_genomes=raw, birth_seeds=[5101, 5102], n_mid=n_mid, k_syn=k_syn, max_d=max_d, max_lsyn=max_lsyn, device=device)
    w_np0 = st_np["W"].clone()
    run_t3_rollout(
        state=st_np, geom=gm_np, stream=stream, plastic=False, fluid_substeps=fluid_substeps,
        echo_steps=echo_steps, backend=active_backend, gpu_profile=gpu_profile,
    )
    assert float((st_np["W"] - w_np0).abs().max().item()) == 0.0

    # Intermediate-neuron permutation equivariance (deterministic under use_gumbel=False, 16 active ticks)
    st_a, gm_a = init_t3_batch(raw_genomes=raw[:1], birth_seeds=[5101], n_mid=n_mid, k_syn=k_syn, max_d=max_d, max_lsyn=max_lsyn, device=device)
    perm_mid = torch.randperm(n_mid, generator=torch.Generator(device="cpu").manual_seed(77))
    st_b, gm_b = permute_t3_state_and_params(st_a, gm_a, perm_mid)
    r_a = run_t3_rollout(
        state=st_a, geom=gm_a, stream=stream, k_end=16, use_gumbel=False, fluid_substeps=fluid_substeps,
        echo_steps=echo_steps, mid_glob_weight=mid_glob_weight, record_traces=True,
        backend=active_backend, gpu_profile=gpu_profile,
    )
    r_b = run_t3_rollout(
        state=st_b, geom=gm_b, stream=stream, k_end=16, use_gumbel=False, fluid_substeps=fluid_substeps,
        echo_steps=echo_steps, mid_glob_weight=mid_glob_weight, record_traces=True,
        backend=active_backend, gpu_profile=gpu_profile,
    )
    assert int((r_a["rec_ht"] != r_b["rec_ht"]).sum().item()) == 0
    assert float((st_a["grid_p"] - st_b["grid_p"]).abs().max().item()) < 1e-5
    h_diff = float((st_a["h"][:, perm_mid] - st_b["h"][:, :n_mid]).abs().max().item())
    assert h_diff < 1e-5, f"Equivariance diff too high: {h_diff}"

    return {
        "world": world_tag,
        "device": str(device),
        "backend": active_backend,
        "smoke_sec": round(smoke_sec, 4),
        "s_to_m_shortcuts": gm["s_to_m_shortcuts"],
        "omit_sensory_max": omit_dark_max,
        "flow_diag": {k: round(v, 5) for k, v in res["flow_diag"].items()},
        "perm_h_diff": h_diff,
    }


def _collect_backend_info(device: torch.device, *, backend: str, gpu_profile: str, n_mid: int, k_syn: int) -> dict[str, Any]:
    active = resolve_t3_backend(backend, device=device, n_mid=n_mid, k_syn=k_syn)
    info: dict[str, Any] = {"backend": active, "device": str(device)}
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        prof = t3_cuda.resolve_t3_gpu_profile(gpu_profile, props)
        info.update(
            {
                "gpu_name": props.name,
                "gpu_profile": prof,
                "sm_count": int(props.multi_processor_count),
                "vram_gb": round(float(props.total_memory) / float(1024 ** 3), 2),
                "recommended_parallel_seeds": t3_cuda.recommended_parallel_seeds(props, gpu_profile=prof),
            }
        )
        if active == "cuda":
            _, _, attrs = t3_cuda.compile_t3_nvrtc_kernel(
                n_mid=n_mid, k_syn=k_syn, plastic=True, frozen_fluid=False, gpu_profile=prof, strict_fp32=True
            )
            info["cuda_attrs"] = attrs
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description="T3 Route 1A: Dual-Role Slow-Vortex Memory + Advected Volumetric Echo")
    parser.add_argument("--preset", choices=["standard", "local"], default="standard",
                        help="'standard' (18D, K=32) or 'local' (Direction 1 anti-shortcut: K=8, max_lsyn=0.15, echo=3, raw_bound=5, val_n=16)")
    parser.add_argument("--optimizer", choices=["shade", "ga"], default="shade",
                        help="Evolution optimizer: 'shade' (original SHADE) or 'ga' (Zero-SA, Zero-Score-Prior 4-Island meta4i_v3 GA)")
    parser.add_argument("--mode", choices=["smoke", "fast", "train", "eval", "parity"], default="smoke")
    parser.add_argument("--world", choices=["mirror_s_long", "mirror_a"], default="mirror_a")
    parser.add_argument("--n-mid", type=int, default=192)
    parser.add_argument("--k-syn", type=int, default=0, help="Synapses per neuron (0 = preset default: 32 standard, 8 local)")
    parser.add_argument("--max-d", type=int, default=24)
    parser.add_argument("--max-lsyn", type=float, default=-1.0, help="Upper clamp on l_syn (<0 = preset default: 0.0 standard, 0.15 local)")
    parser.add_argument("--fluid-substeps", type=int, default=1)
    parser.add_argument("--echo-steps", type=int, default=0, help="Echo steps per READY tick (0 = preset default: 2 standard, 3 local)")
    parser.add_argument("--mid-glob-weight", type=float, default=0.0, help="Global delta leak to mid layer (0 = pure echo credit)")
    parser.add_argument("--raw-bound", type=float, default=0.0, help="SHADE raw genome clamp (0 = preset default: 12.0 standard, 5.0 local)")
    parser.add_argument("--val-n", type=int, default=0, help="Validation world count (0 = preset default: auto<=8 standard, 16 local)")
    parser.add_argument("--tag-prefix", type=str, default="", help="Output file prefix (default: 't3' standard, 't3_local' local)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gens", type=int, default=0, help="Override evolution generations (0 = preset)")
    parser.add_argument("--n-pop", type=int, default=0, help="Override population size (0 = preset)")
    parser.add_argument("--era-len", type=int, default=0, help="Override era length (0 = preset)")
    parser.add_argument("--ckpt", type=str, default="", help="Checkpoint path for --mode eval")
    parser.add_argument("--out-dir", type=str, default=str(_LAB_DIR / "runs"))
    parser.add_argument("--log-every", type=int, default=5, help="Validation log & GA resume checkpoint cadence (gens)")
    parser.add_argument("--no-resume", action="store_true", help="Disable automatic resume from {tag}_state.pt in --mode train --optimizer ga")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--backend", choices=["auto", "cuda", "pytorch"], default="auto")
    parser.add_argument("--gpu-profile", choices=list(t3_cuda.ALL_T3_GPU_PROFILES), default="auto")
    args = parser.parse_args()

    is_local = args.preset == "local"
    args.k_syn = int(args.k_syn) if int(args.k_syn) > 0 else (8 if is_local else 32)
    args.max_lsyn = float(args.max_lsyn) if float(args.max_lsyn) >= 0.0 else (0.15 if is_local else 0.0)
    args.echo_steps = int(args.echo_steps) if int(args.echo_steps) > 0 else (3 if is_local else 2)
    args.raw_bound = float(args.raw_bound) if float(args.raw_bound) > 0.0 else (5.0 if is_local else 12.0)
    args.val_n = int(args.val_n) if int(args.val_n) > 0 else (16 if is_local else 0)
    tag_prefix = args.tag_prefix.strip() or ("t3_local" if is_local else "t3")

    device = _pick_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "parity":
        if device.type != "cuda":
            raise RuntimeError("--mode parity requires a CUDA GPU.")
        print(f"=== T3 Pure-FP32 NVRTC CUDA Parity Audit + 1-Gen Bench (profile={args.gpu_profile}, k_syn={args.k_syn}, echo_steps={args.echo_steps}) ===", flush=True)
        parity_rep = t3_cuda.verify_t3_cuda_parity(
            era_len=args.era_len or 80,
            n_mid=args.n_mid,
            k_syn=args.k_syn,
            max_d=args.max_d,
            gpu_profile=args.gpu_profile,
        )
        bench_rep = t3_cuda.bench_t3_cuda_gen(
            world_tag=args.world,
            n_pop=args.n_pop or 48,
            era_len=args.era_len or 1200,
            n_mid=args.n_mid,
            k_syn=args.k_syn,
            max_d=args.max_d,
            gpu_profile=args.gpu_profile,
        )
        print("T3 PARITY PASS:", json.dumps({"variants": len(parity_rep), "bench": bench_rep}, ensure_ascii=False), flush=True)
        return

    if args.mode == "smoke":
        sm = run_t3_smoke_checks(
            world_tag=args.world, n_mid=args.n_mid, k_syn=args.k_syn,
            max_d=args.max_d, max_lsyn=args.max_lsyn,
            fluid_substeps=args.fluid_substeps, echo_steps=args.echo_steps,
            mid_glob_weight=args.mid_glob_weight, device=device,
            backend=args.backend, gpu_profile=args.gpu_profile,
        )
        print("T3 SMOKE PASS:", json.dumps(sm, ensure_ascii=False))
        return

    if args.mode in ("fast", "train"):
        is_fast = args.mode == "fast"
        gens = args.gens or (30 if is_fast else 60)
        n_pop = args.n_pop or (24 if is_fast else 48)
        n_dev = 2 if is_fast else 4
        era_len = args.era_len or (400 if is_fast else 1200)
        eval_seeds = list(EVAL_WORLD_SEEDS[:8] if is_fast else EVAL_WORLD_SEEDS)
        b_info = _collect_backend_info(
            device, backend=args.backend, gpu_profile=args.gpu_profile, n_mid=args.n_mid, k_syn=args.k_syn
        )

        print(
            f"=== T3 {args.mode.upper()} | preset={args.preset} opt={args.optimizer} world={args.world} seed={args.seed} device={device} "
            f"backend={b_info['backend']} gens={gens} pop={n_pop}x{n_dev} era={era_len} "
            f"k_syn={args.k_syn} max_lsyn={args.max_lsyn} echo_steps={args.echo_steps} raw_bound={args.raw_bound} val_n={args.val_n or 'auto'} ===",
            flush=True,
        )
        tag = f"{tag_prefix}_{args.mode}_{args.world}_s{args.seed}"
        state_out_p: Path | None = None
        resume_meta: dict[str, Any] | None = None
        if args.optimizer == "ga" and (not is_fast) and (not args.no_resume):
            state_out_p = out_dir / f"{tag}_state.pt"
            resume_meta = {
                "preset": args.preset,
                "world": args.world,
                "era_len": int(era_len),
                "n_mid": int(args.n_mid),
                "k_syn": int(args.k_syn),
                "echo_steps": int(args.echo_steps),
                "mid_glob_weight": float(args.mid_glob_weight),
                "val_n": int(args.val_n),
            }

        if args.optimizer == "ga":
            tr = train_t3_ga(
                world_tag=args.world, train_seed=args.seed, evo_gens=gens, n_pop=n_pop, n_dev=n_dev,
                era_len=era_len, n_mid=args.n_mid, k_syn=args.k_syn, max_d=args.max_d,
                max_lsyn=args.max_lsyn, fluid_substeps=args.fluid_substeps,
                echo_steps=args.echo_steps, mid_glob_weight=args.mid_glob_weight, device=device,
                backend=args.backend, gpu_profile=args.gpu_profile,
                raw_bound=args.raw_bound, val_n=args.val_n,
                log_every=max(1, int(args.log_every)),
                state_out=state_out_p, resume_meta=resume_meta,
            )
        else:
            tr = train_t3_shade(
                world_tag=args.world, train_seed=args.seed, evo_gens=gens, n_pop=n_pop, n_dev=n_dev,
                era_len=era_len, n_mid=args.n_mid, k_syn=args.k_syn, max_d=args.max_d,
                max_lsyn=args.max_lsyn, fluid_substeps=args.fluid_substeps,
                echo_steps=args.echo_steps, mid_glob_weight=args.mid_glob_weight, device=device,
                backend=args.backend, gpu_profile=args.gpu_profile,
                raw_bound=args.raw_bound, val_n=args.val_n,
            )
        raw_best = torch.tensor(tr["best_raw_genome"], dtype=torch.float32)
        print("Best decoded genome:", json.dumps(tr["decoded_genome"]), flush=True)

        ckpt_path = out_dir / f"{tag}.json"
        ckpt_path.write_text(
            json.dumps(
                {"config": vars(args), "backend_info": b_info, "train": tr, "ablations": None},
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        print(f"Saved training checkpoint to {ckpt_path}", flush=True)

        print("=== Running Held-Out Blind Eval & Built-in 7-Arm Causal Ablations ===", flush=True)
        abls = evaluate_t3_with_ablations(
            raw_genome=raw_best, world_tag=args.world, era_len=era_len, eval_seeds=eval_seeds,
            n_mid=args.n_mid, k_syn=args.k_syn, max_d=args.max_d, max_lsyn=args.max_lsyn,
            fluid_substeps=args.fluid_substeps, echo_steps=args.echo_steps,
            mid_glob_weight=args.mid_glob_weight, eval_reps=2, device=device,
            backend=args.backend, gpu_profile=args.gpu_profile,
        )
        full_l3 = abls["full"]["late3_mean_acc"]["mean"]
        frz_d = abls["frozen_fluid"]["delta_vs_full"]["diff_mean"]
        frz_p = abls["frozen_fluid"]["delta_vs_full"]["p_exact"]
        nf_d = abls["no_fwd_flow"]["delta_vs_full"]["diff_mean"]
        ne_d = abls["no_echo"]["delta_vs_full"]["diff_mean"]
        zf_d = abls["zero_force"]["delta_vs_full"]["diff_mean"]
        np_acc = abls["no_plasticity"]["commit_acc"]["mean"]
        sh_acc = abls["shuffled_reward"]["commit_acc"]["mean"]
        extra = ""
        if "omit_cue1" in abls:
            oc_d = abls["omit_cue1"]["delta_vs_full"]["diff_mean"]
            extra = f" | omit_cue1={oc_d:+.4f}"
        print(
            f"RESULT full_late3={full_l3:.4f} | frozen_delta={frz_d:+.4f} (p={frz_p}) "
            f"| no_fwd_delta={nf_d:+.4f} | no_echo_delta={ne_d:+.4f} | zero_force_delta={zf_d:+.4f} "
            f"| no_plast={np_acc:.4f} | shuf_rew={sh_acc:.4f}{extra}",
            flush=True,
        )

        payload = {"config": vars(args), "backend_info": b_info, "train": tr, "ablations": abls}
        ckpt_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved results to {ckpt_path}", flush=True)
        return

    if args.mode == "eval":
        if not args.ckpt:
            raise ValueError("--ckpt path required for --mode eval")
        saved = json.loads(Path(args.ckpt).read_text(encoding="utf-8"))
        raw_best = torch.tensor(saved["train"]["best_raw_genome"], dtype=torch.float32)
        era_len = args.era_len or 1200
        abls = evaluate_t3_with_ablations(
            raw_genome=raw_best, world_tag=args.world, era_len=era_len, eval_seeds=list(EVAL_WORLD_SEEDS),
            n_mid=args.n_mid, k_syn=args.k_syn, max_d=args.max_d, max_lsyn=args.max_lsyn,
            fluid_substeps=args.fluid_substeps, echo_steps=args.echo_steps,
            mid_glob_weight=args.mid_glob_weight, eval_reps=4, device=device,
            backend=args.backend, gpu_profile=args.gpu_profile,
        )
        print(json.dumps(abls, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
