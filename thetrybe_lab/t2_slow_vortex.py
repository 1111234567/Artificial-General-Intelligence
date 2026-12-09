"""T2 (thetrybe v2): Fast-Neuron + Exploration Noise + Slow-Eligibility + Slow Closed-Box Fluid.

Builds directly on T1 (`t1_slow_vortex.py`) and resolves both bottlenecks observed on Colab T4:
  1. Fixes the `mirror_s_long` 28% learning deadlock by introducing coherent trial-level somatic
     exploration noise & Node-Perturbation credit assignment (`sig_eps`, `np_mix`), inhibited
     negative-logic eligibility (`beta_neg`), reward baseline floor (`r_floor`), and properly
     scaled orthogonal trial-scale genome parameters (`sigma_w0`, `w_scale`, `lr_abs`, `eta_th_trial`).
  2. Resolves `mirror_a` cross-trial eligibility washout by upgrading `e_mat` from micro-step
     updates (which decayed `D` times per trial) to a true trial-scale slow eligibility trace
     (`lam_e_trial`, updated ONCE per trial), directly bridging `CUE1 -> DIST -> READY`.
  3. Speeds up the pure-PyTorch fast neural inner loop via pre-factored `ka_w`, `torch.gather` on
     flattened neighbor indices, batched `torch.matmul` for `j_vec`, pre-allocated `src` buffer,
     and paired Common Random Numbers (`paired_halves=True`) for both geometry and exploration noise.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import torch

_LAB_DIR = Path(__file__).resolve().parent
if str(_LAB_DIR) not in sys.path:
    sys.path.insert(0, str(_LAB_DIR))

import t1_slow_vortex as t1  # noqa: E402
from t1_slow_vortex import (  # noqa: E402
    ACTION_DIM,
    AGI_REPO_ROOT,
    FIXED_C_S,
    FIXED_GAMMA_P,
    FIXED_J_SAT,
    FIXED_LAM_TH,
    FIXED_V_SAT,
    FIXED_V_SAT_PL,
    MAC_CELLS,
    MAC_N,
    PORT_DIM,
    T1Stream,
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
from experiments.genomic_agent.minimal_ablation_study import (  # noqa: E402
    _paired_comparison,
    _summarize_vector,
)
from experiments.genomic_agent.world import EVAL_WORLD_SEEDS  # noqa: E402


# ---------------------------------------------------------------------------
# Constants & Clean 22D Orthogonal Trial-Scale Genome
# ---------------------------------------------------------------------------

T2_DIM: int = 22

T2_GENOME_NAMES: tuple[str, ...] = (
    # Block 0 — Fast Neural Tissue & Exploration (8D)
    "d_ticks_raw",
    "sigma_w0_raw",
    "lam_u_raw",
    "h_target_raw",
    "eta_th_trial_raw",
    "lam_hbar_trial_raw",
    "l_syn_raw",
    "sig_eps_raw",
    # Block 1 — Trial-Scale 3-Factor Plasticity & Cross-Trial Slow Eligibility (7D)
    "headroom_raw",
    "lr_abs_raw",
    "lam_e_trial_raw",
    "beta_neg",
    "np_mix_raw",
    "lam_r_raw",
    "r_floor_raw",
    # Block 2 — Slow Closed-Box 3D Fluid & Flow-Gated Coupling (7D)
    "nu_raw",
    "mu_visc_raw",
    "mu_adv_raw",
    "c_f_pos_ss",
    "c_f_neg_ss",
    "c_alpha",
    "beta_flow_pl_raw",
)


def make_t2_init_center() -> torch.Tensor:
    """Calibrated 22D orthogonal initialization center for T2."""
    return torch.tensor(
        [
            # Block 0 (8D)
            -0.3,   # d_ticks ~ 8 in [2, 16]
            0.0,    # sigma_w0 = 1.10
            0.2,    # lam_u ~ 0.55
            -1.5,   # h_target ~ 0.08
            0.0,    # eta_th_trial = 0.03
            0.0,    # lam_hbar_trial = 0.01
            0.0,    # l_syn = 0.25
            0.0,    # sig_eps = 0.08
            # Block 1 (7D)
            0.85,   # headroom ~ 2.54 -> w_scale ~ 3.89
            0.0,    # lr_abs = 0.35 -> eta_w = lr_abs / w_scale
            -0.2,   # lam_e_trial ~ 0.47 (retains ~53% after 1 tick, ~28% after 2 ticks)
            0.8,    # beta_neg = 0.80
            0.0,    # np_mix = 0.50
            -1.2,   # lam_r ~ 0.05
            0.0,    # r_floor = -0.10
            # Block 2 (7D)
            -1.2,   # nu ~ 0.22
            0.0,    # mu_visc = 0.02
            0.0,    # mu_adv = 0.30
            3.0,    # c_f_pos_ss -> c_f_pos = c_f_pos_ss * nu
            -0.5,   # c_f_neg_ss -> c_f_neg = c_f_neg_ss * nu
            1.5,    # c_alpha
            0.2,    # beta_flow_pl ~ 0.55
        ],
        dtype=torch.float32,
    )


def decode_t2_genome(
    raw_g: torch.Tensor,
    *,
    max_d: int = 16,
    max_lsyn: float = 0.0,
) -> dict[str, torch.Tensor]:
    """Decode raw unconstrained 22D vector into physical trial-scale and micro-step parameters."""
    if int(raw_g.shape[-1]) != T2_DIM:
        raise ValueError(f"Expected T2 genome dim={T2_DIM}, got {raw_g.shape[-1]}")
    g = raw_g.to(dtype=torch.float32)
    md = max(2, int(max_d))

    d_ticks = torch.round(2.0 + float(md - 2) * torch.sigmoid(g[..., 0])).to(torch.int64).clamp(2, md)
    d_f = d_ticks.to(torch.float32)

    sigma_w0 = 1.10 * torch.exp(g[..., 1].clamp(-4.0, 3.0))
    lam_u = torch.sigmoid(g[..., 2]).clamp(1e-4, 1.0 - 1e-4)
    h_target = 0.01 + 0.39 * torch.sigmoid(g[..., 3])
    eta_th_trial = 0.03 * torch.exp(g[..., 4].clamp(-4.0, 4.0))
    eta_th = eta_th_trial / d_f
    lam_hbar_trial = 0.01 * torch.exp(g[..., 5].clamp(-4.0, 4.0))
    lam_hbar = (lam_hbar_trial / d_f).clamp(1e-5, 0.5)
    l_syn = 0.25 * torch.exp(g[..., 6].clamp(-3.0, 3.0))
    if max_lsyn > 0.0:
        l_syn = l_syn.clamp(max=float(max_lsyn))
    sig_eps = 0.08 * torch.exp(g[..., 7].clamp(-6.0, 2.5))

    headroom = 0.2 + torch.exp(g[..., 8].clamp(-3.0, 4.0))
    w_scale = sigma_w0 * (1.0 + headroom)
    lr_abs = 0.35 * torch.exp(g[..., 9].clamp(-4.0, 3.0))
    eta_w = lr_abs / w_scale.clamp_min(1e-12)
    lam_e_trial = 0.05 + 0.94 * torch.sigmoid(g[..., 10])
    beta_neg = g[..., 11].clamp(-5.0, 5.0)
    np_mix = torch.sigmoid(g[..., 12])
    lam_r = 0.005 + 0.195 * torch.sigmoid(g[..., 13])
    r_floor = -0.50 + 0.80 * torch.sigmoid(g[..., 14])

    nu = 0.01 + 0.89 * torch.sigmoid(g[..., 15])
    mu_visc = 0.02 * torch.exp(g[..., 16].clamp(-5.0, 4.0))
    mu_adv = 0.30 * torch.exp(g[..., 17].clamp(-5.0, 4.0))
    c_f_pos_ss = g[..., 18].clamp(-25.0, 25.0)
    c_f_pos = c_f_pos_ss * nu
    c_f_neg_ss = g[..., 19].clamp(-25.0, 25.0)
    c_f_neg = c_f_neg_ss * nu
    c_alpha = g[..., 20].clamp(-25.0, 25.0)
    beta_flow_pl = torch.sigmoid(g[..., 21])

    return {
        "d_ticks": d_ticks,
        "sigma_w0": sigma_w0,
        "lam_u": lam_u,
        "h_target": h_target,
        "eta_th_trial": eta_th_trial,
        "eta_th": eta_th,
        "lam_hbar_trial": lam_hbar_trial,
        "lam_hbar": lam_hbar,
        "l_syn": l_syn,
        "sig_eps": sig_eps,
        "headroom": headroom,
        "w_scale": w_scale,
        "lr_abs": lr_abs,
        "eta_w": eta_w,
        "lam_e_trial": lam_e_trial,
        "beta_neg": beta_neg,
        "np_mix": np_mix,
        "lam_r": lam_r,
        "r_floor": r_floor,
        "nu": nu,
        "mu_visc": mu_visc,
        "mu_adv": mu_adv,
        "c_f_pos_ss": c_f_pos_ss,
        "c_f_pos": c_f_pos,
        "c_f_neg_ss": c_f_neg_ss,
        "c_f_neg": c_f_neg,
        "c_alpha": c_alpha,
        "beta_flow_pl": beta_flow_pl,
    }


def format_decoded_t2_genome(raw_g: torch.Tensor, *, max_d: int = 16, max_lsyn: float = 0.0) -> dict[str, Any]:
    dec = decode_t2_genome(raw_g.detach().cpu(), max_d=max_d, max_lsyn=max_lsyn)
    out: dict[str, Any] = {}
    for k, v in dec.items():
        val = v.item()
        out[k] = int(val) if k == "d_ticks" else round(float(val), 6)
    return out


# ---------------------------------------------------------------------------
# Tissue Geometry, State Initialization, and (S+M) Dual-Permutation
# ---------------------------------------------------------------------------

def init_t2_batch(
    *,
    raw_genomes: torch.Tensor,
    birth_seeds: list[int],
    n_mid: int = 192,
    k_syn: int = 32,
    max_d: int = 16,
    max_lsyn: float = 0.0,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Build Euclidean closed-box [0, 1]^3 geometry and initial state buffers for T2."""
    b_size = int(raw_genomes.shape[0])
    if len(birth_seeds) != b_size:
        raise ValueError(f"birth_seeds len ({len(birth_seeds)}) != batch ({b_size})")

    n_tis = int(n_mid) + ACTION_DIM
    dec = decode_t2_genome(raw_genomes.to(device=device, dtype=torch.float32), max_d=max_d, max_lsyn=max_lsyn)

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
    pos_src = torch.cat([pos_s, pos_tis], dim=1)

    # Pure Euclidean K-NN with zero self-loops and zero S->M direct shortcuts
    d_ts = pos_src[:, None, :, :] - pos_tis[:, :, None, :]
    d2_ts = (d_ts * d_ts).sum(dim=-1)
    ti = torch.arange(n_tis, dtype=torch.long, device=device)
    d2_ts[:, ti, PORT_DIM + ti] = float("inf")
    d2_ts[:, int(n_mid) :, :PORT_DIM] = float("inf")
    syn_d2, syn_nb = torch.topk(d2_ts, int(k_syn), dim=-1, largest=False, sorted=True)

    b_idx = torch.arange(b_size, device=device)[:, None, None]
    vec_ji = pos_tis[:, :, None, :] - pos_src[b_idx, syn_nb]
    dist_ji = torch.sqrt((vec_ji * vec_ji).sum(dim=-1, keepdim=True).clamp_min(1e-12))
    u_ji = (vec_ji / dist_ji).contiguous()

    l_syn2 = (2.0 * (dec["l_syn"] ** 2))[:, None, None]
    raw_k = torch.exp(-syn_d2 / l_syn2.clamp_min(1e-12))
    inv_z = 1.0 / torch.sqrt((raw_k * raw_k).sum(dim=-1, keepdim=True).clamp_min(1e-12))
    k_syn_hat = (raw_k * inv_z).contiguous()

    zw = torch.stack(zw_l, dim=0).to(device=device)
    W = dec["sigma_w0"][:, None, None] * inv_z * zw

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
        "e_mat": torch.zeros((b_size, n_tis, int(k_syn)), dtype=torch.float32, device=device),
        "u": torch.zeros((b_size, n_tis), dtype=torch.float32, device=device),
        "h": torch.zeros((b_size, n_tis), dtype=torch.float32, device=device),
        "theta": torch.zeros((b_size, n_tis), dtype=torch.float32, device=device),
        "h_bar": torch.zeros((b_size, n_tis), dtype=torch.float32, device=device),
        "vel": torch.zeros((b_size, n_tis, 3), dtype=torch.float32, device=device),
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
        "s_to_m_shortcuts": int((syn_nb[:, int(n_mid) :, :] < PORT_DIM).sum().item()),
        **dec,
    }
    return state, geom


def permute_t2_state_and_params(
    state: dict[str, torch.Tensor],
    geom: dict[str, Any],
    perm_mid: torch.Tensor,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Permute intermediate neurons (leaving S and M order intact) for equivariance testing."""
    new_state, new_geom = t1.permute_t1_state_and_params(state, geom, perm_mid)
    b_size = int(new_geom["syn_nb"].shape[0])
    new_geom["syn_nb_flat"] = new_geom["syn_nb"].reshape(b_size, -1).contiguous()
    return new_state, new_geom


# ---------------------------------------------------------------------------
# Fast-Neuron + Exploration Noise + Slow-Eligibility + Slow-Fluid Rollout
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_t2_rollout(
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
    use_noise: bool = True,
    noise_seed: int = 12345,
    paired_halves: bool = False,
    shuffled_rewards: torch.Tensor | None = None,
    fluid_substeps: int = 1,
    record_traces: bool = False,
) -> dict[str, Any]:
    """Run T2 rollout with fast inner loop, trial-coherent exploration noise, slow e_mat, and closed-box fluid."""
    dev = state["W"].device
    b_size = int(state["W"].shape[0])
    n_mid = int(geom["n_mid"])
    n_tis = int(geom["n_tis"])
    k_syn = int(geom["k_syn"])
    t_end = int(stream.total_ticks if k_end is None else k_end)

    if paired_halves and b_size % 2 != 0:
        raise ValueError(f"paired_halves=True requires even batch size, got {b_size}")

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

    syn_nb_flat = geom["syn_nb_flat"]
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
    sig_eps = geom["sig_eps"][:, None]
    w_scale = geom["w_scale"][:, None, None]
    eta_w = geom["eta_w"][:, None]
    lam_e_trial = geom["lam_e_trial"][:, None, None]
    beta_neg = geom["beta_neg"][:, None]
    np_mix = geom["np_mix"][:, None]
    lam_r = geom["lam_r"]
    r_floor = geom["r_floor"]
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
    b_world = torch.arange(b_size, device=dev) % int(stream.b_unit)

    src = torch.empty((b_size, PORT_DIM + n_tis), dtype=torch.float32, device=dev)
    is_motor = torch.zeros((1, n_tis), dtype=torch.bool, device=dev)
    is_motor[:, n_mid:] = True

    g_noise = torch.Generator(device=dev).manual_seed(int(noise_seed)) if use_noise else None
    r_hit_t = torch.tensor(float(stream.r_hit), dtype=torch.float32, device=dev)
    r_miss_t = torch.tensor(float(stream.r_miss), dtype=torch.float32, device=dev)
    r_off_t = torch.tensor(float(stream.r_off), dtype=torch.float32, device=dev)

    f_acc = torch.empty((b_size, n_tis, 3), dtype=torch.float32, device=dev)
    d_acc = torch.empty((b_size, n_tis), dtype=torch.float32, device=dev)
    c_acc = torch.empty((b_size, n_tis, k_syn), dtype=torch.float32, device=dev)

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
            is_cue1 = (stream.phase_unit[k, b_world] == t1.PHASE_CUE1)[:, None]
            x_k = torch.where(is_cue1, torch.zeros_like(x_k), x_k)
        src[:, :PORT_DIM].copy_(x_k)
        tgt_k = stream.target_unit[k, b_world]
        rdy_k = stream.ready_unit[k, b_world]

        # Coherent trial-level somatic exploration noise drawn ONCE per trial
        if use_noise:
            if paired_halves:
                half = b_size // 2
                e_h = torch.randn((half, n_tis), generator=g_noise, device=dev, dtype=torch.float32)
                eps_k = torch.cat([e_h, e_h], dim=0)
            else:
                eps_k = torch.randn((b_size, n_tis), generator=g_noise, device=dev, dtype=torch.float32)
            noise_k = sig_eps * eps_k
        else:
            eps_k = None
            noise_k = None

        # 1. Quasi-steady directional attention routing & pre-factored effective weights ONCE per trial
        vh = vel * torch.rsqrt((vel * vel).sum(dim=-1, keepdim=True) + vsat2)
        dot_a = c_alpha * (vh[:, :, None, :] * u_ji).sum(dim=-1)
        a_raw = torch.exp(dot_a - dot_a.amax(dim=-1, keepdim=True))
        a2_sum = ((k_syn_hat * a_raw) ** 2).sum(dim=-1, keepdim=True).clamp_min(1e-12)
        alpha_t = a_raw * torch.rsqrt(a2_sum)
        ka_w = (k_syn_hat * alpha_t) * W

        f_acc.zero_()
        d_acc.zero_()
        c_acc.zero_()

        # 2. Fast neural settling loop (`D` fast steps)
        for tau in range(max_d):
            act2 = (tau < d_ticks)[:, None]
            src[:, PORT_DIM:].copy_(h)
            src_nb = torch.gather(src, 1, syn_nb_flat).view(b_size, n_tis, k_syn)
            wke = ka_w * src_nb
            syn = wke.sum(dim=-1)

            u = torch.where(act2, (1.0 - lam_u) * u + lam_u * syn, u)
            u_eff = (u + theta + noise_k) if use_noise else (u + theta)
            tu = torch.tanh(u_eff)
            hp = torch.clamp_min(tu, 0.0)
            hn = torch.clamp_min(-tu, 0.0)
            h_cov = (hp - h_bar) - beta_neg * hn
            if use_noise:
                deriv = torch.where((u_eff > 0.0) | is_motor, 1.0 - tu * tu, 0.0)
                h_post = (1.0 - np_mix) * h_cov + np_mix * (eps_k * deriv)
            else:
                h_post = (1.0 - np_mix) * h_cov

            h_bar = torch.where(act2, (1.0 - lam_hbar) * h_bar + lam_hbar * hp, h_bar)
            h = torch.where(act2, hp, h)
            theta = torch.where(act2, om_lth * theta + eta_th * (h_target - hp), theta)

            if plastic:
                hp_m = torch.where(act2, h_post, 0.0)
                c_acc.addcmul_(hp_m[:, :, None], src_nb)

            if not frozen_fluid and not zero_force:
                j_vec = torch.matmul(wke.unsqueeze(2), u_ji).squeeze(2)
                push = torch.clamp_min(cf_pos, 0.0) * hp + torch.clamp_min(cf_neg, 0.0) * hn
                damp = torch.clamp_min(-cf_pos, 0.0) * hp + torch.clamp_min(-cf_neg, 0.0) * hn
                push_m = torch.where(act2, push, 0.0)
                damp_m = torch.where(act2, damp, 0.0)
                j_norm_inv = torch.rsqrt((j_vec * j_vec).sum(dim=-1) + jsat2)
                f_acc.addcmul_(j_vec, (push_m * j_norm_inv)[..., None])
                d_acc.add_(damp_m)

        # 3. Trial commit & trial-scale slow eligibility + 3-factor flow-gated plasticity (ONCE per trial)
        u_eff_c = (u + theta + noise_k) if use_noise else (u + theta)
        m_log = u_eff_c[:, n_mid:]
        act = torch.argmax(m_log, dim=-1)
        hit = rdy_k & (act == tgt_k)
        r_env = torch.where(rdy_k, torch.where(hit, r_hit_t, r_miss_t), r_off_t)

        r_sum = r_sum + r_env
        rdy_cnt = rdy_cnt + rdy_k.float()
        dead_cnt = dead_cnt + (rdy_k & (m_log.amax(dim=-1) <= 0.0)).float()
        if rec_rew is not None:
            rec_rew[idx_k] = r_env
            rec_cm[idx_k] = rdy_k
            rec_ht[idx_k] = hit

        if plastic:
            c_trial = (c_acc * inv_dticks) * alpha_t
            e_mat.mul_(1.0 - lam_e_trial).add_(c_trial * lam_e_trial)

            r_eff = shuffled_rewards[k, b_world] if shuffled_rewards is not None else r_env
            r_base = torch.maximum(r_floor, r_bar)
            delta = torch.where(rdy_k, r_eff - r_base, 0.0)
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


# ---------------------------------------------------------------------------
# SHADE Evolution & Built-in Causal Ablation Suite
# ---------------------------------------------------------------------------

def _eval_population_t2(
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

    st, gm = init_t2_batch(
        raw_genomes=rep_pop, birth_seeds=b_seeds,
        n_mid=n_mid, k_syn=k_syn, max_d=max_d, max_lsyn=max_lsyn, device=device,
    )
    res = run_t2_rollout(
        state=st,
        geom=gm,
        stream=stream,
        use_noise=True,
        noise_seed=12345 + int(gen_seed),
        paired_halves=paired_halves,
        fluid_substeps=fluid_substeps,
        record_traces=True,
    )
    met = compute_late_metrics(res["rec_cm"], res["rec_ht"], res["rec_rew"], era_len=era_len)
    fit = met["late3_mean_acc"].reshape(n_pop, n_dev).mean(dim=1)
    return fit, res["flow_diag"]


def train_t2_shade(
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
    center = make_t2_init_center()
    pop = (center[None, :] + 0.55 * torch.randn((n_pop, T2_DIM), generator=rng, dtype=torch.float32)).to(device)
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
    fit, _ = _eval_population_t2(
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
            j_rand = int(torch.randint(0, T2_DIM, (1,), generator=rng).item())
            mask = torch.rand((T2_DIM,), generator=rng) < cri
            mask[j_rand] = True
            children[i] = torch.where(mask, mutant, xi).clamp(-12.0, 12.0)

        ch_dev = children.to(device)
        both_fit, _ = _eval_population_t2(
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

        if gen == 1 or gen % 5 == 0 or gen == evo_gens:
            top4 = pop[torch.argsort(fit, descending=True)[: min(4, n_pop)]]
            v_fit, v_fl = _eval_population_t2(
                pop=top4, world_seeds=val_seeds, world_tag=world_tag, era_len=era_len,
                n_mid=n_mid, k_syn=k_syn, max_d=max_d, max_lsyn=max_lsyn,
                fluid_substeps=fluid_substeps, gen_seed=9000 + train_seed, device=device,
            )
            vi = int(torch.argmax(v_fit).item())
            vs = float(v_fit[vi].item())
            if vs > best_val:
                best_val = vs
                best_genome = top4[vi].detach().cpu().clone()
            dec_b = format_decoded_t2_genome(best_genome, max_d=max_d, max_lsyn=max_lsyn)
            print(
                f"[gen {gen:3d}/{evo_gens}] {gen_dt:.1f}s | dev_best={float(fit[best_idx].item()):.4f} "
                f"| val_best={best_val:.4f} | D={dec_b['d_ticks']} nu={dec_b['nu']:.3f} "
                f"lr={dec_b['lr_abs']:.3f} le={dec_b['lam_e_trial']:.2f} eps={dec_b['sig_eps']:.3f} "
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
        "decoded_genome": format_decoded_t2_genome(best_genome, max_d=max_d, max_lsyn=max_lsyn),
        "best_val_score": round(best_val, 5),
        "train_wall_sec": round(time.perf_counter() - t0, 2),
        "trace": trace,
    }


def evaluate_t2_with_ablations(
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
    """Run held-out evaluation PLUS built-in T2 causal ablations (`frozen_fluid`, `zero_force`, `no_noise`, etc.)."""
    stream = build_t1_stream(world_tag, eval_seeds, split="eval", era_len=era_len, device=device)
    n_w = len(eval_seeds)
    b_tot = n_w * int(eval_reps)
    rep_g = raw_genome.to(device)[None, :].expand(b_tot, T2_DIM).contiguous()
    b_seeds = [61001 + rep * 131 + wi for rep in range(int(eval_reps)) for wi in range(n_w)]

    def _run_arm(
        *,
        plastic: bool = True,
        frozen_fluid: bool = False,
        zero_force: bool = False,
        omit_cue1: bool = False,
        use_noise: bool = True,
        shuffled: bool = False,
    ) -> tuple[dict[str, Any], list[float]]:
        st, gm = init_t2_batch(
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
        res = run_t2_rollout(
            state=st, geom=gm, stream=stream,
            plastic=plastic, frozen_fluid=frozen_fluid, zero_force=zero_force,
            omit_cue1=omit_cue1, use_noise=use_noise, noise_seed=424242,
            shuffled_rewards=shuf_t, fluid_substeps=fluid_substeps, record_traces=True,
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
    nn_sum, nn_pw = _run_arm(use_noise=False)
    np_sum, _ = _run_arm(plastic=False)
    sh_sum, _ = _run_arm(shuffled=True)

    ablations: dict[str, Any] = {
        "full": full_sum,
        "frozen_fluid": {"summary": frz_sum, "delta_vs_full": _paired_comparison(frz_pw, full_pw)},
        "zero_force": {"summary": zf_sum, "delta_vs_full": _paired_comparison(zf_pw, full_pw)},
        "no_noise": {"summary": nn_sum, "delta_vs_full": _paired_comparison(nn_pw, full_pw)},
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

def run_t2_smoke_checks(
    *,
    world_tag: str,
    n_mid: int,
    k_syn: int,
    max_d: int,
    max_lsyn: float,
    fluid_substeps: int,
    device: torch.device,
) -> dict[str, Any]:
    g = make_t2_init_center()
    raw = torch.stack([g, g + 0.1 * torch.randn(T2_DIM)], dim=0).to(device)
    st, gm = init_t2_batch(
        raw_genomes=raw, birth_seeds=[5101, 5102],
        n_mid=n_mid, k_syn=k_syn, max_d=max_d, max_lsyn=max_lsyn, device=device,
    )
    assert gm["s_to_m_shortcuts"] == 0, f"Unexpected S->M shortcuts: {gm['s_to_m_shortcuts']}"

    stream = build_t1_stream(world_tag, [101, 202], split="dev", era_len=24, device=device)
    t0 = time.perf_counter()
    res = run_t2_rollout(
        state=st, geom=gm, stream=stream, use_noise=True, noise_seed=12345,
        fluid_substeps=fluid_substeps, record_traces=True,
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    smoke_sec = time.perf_counter() - t0

    assert float(st["grid_vx"][:, 0, :, :].abs().max().item()) == 0.0
    assert float(st["grid_vy"][:, :, 0, :].abs().max().item()) == 0.0
    assert float(st["grid_vz"][:, :, :, 0].abs().max().item()) == 0.0
    assert res["flow_diag"]["curl_rms"] > 0.0, "Expected non-zero 3D curl vorticity under closed-box neural forcing!"

    # Causal switches: frozen_fluid, zero_force, no_plasticity, no_noise vs noise
    st_f, gm_f = init_t2_batch(raw_genomes=raw, birth_seeds=[5101, 5102], n_mid=n_mid, k_syn=k_syn, max_d=max_d, max_lsyn=max_lsyn, device=device)
    run_t2_rollout(state=st_f, geom=gm_f, stream=stream, frozen_fluid=True, fluid_substeps=fluid_substeps)
    assert float(st_f["vel"].abs().max().item()) == 0.0

    st_z, gm_z = init_t2_batch(raw_genomes=raw, birth_seeds=[5101, 5102], n_mid=n_mid, k_syn=k_syn, max_d=max_d, max_lsyn=max_lsyn, device=device)
    run_t2_rollout(state=st_z, geom=gm_z, stream=stream, zero_force=True, fluid_substeps=fluid_substeps)
    assert float(st_z["vel"].abs().max().item()) == 0.0

    st_np, gm_np = init_t2_batch(raw_genomes=raw, birth_seeds=[5101, 5102], n_mid=n_mid, k_syn=k_syn, max_d=max_d, max_lsyn=max_lsyn, device=device)
    w0 = st_np["W"].clone()
    run_t2_rollout(state=st_np, geom=gm_np, stream=stream, plastic=False, fluid_substeps=fluid_substeps)
    assert float((st_np["W"] - w0).abs().max().item()) == 0.0

    # Intermediate-neuron permutation equivariance (deterministic under use_noise=False)
    st_a, gm_a = init_t2_batch(raw_genomes=raw[:1], birth_seeds=[5101], n_mid=n_mid, k_syn=k_syn, max_d=max_d, max_lsyn=max_lsyn, device=device)
    perm_mid = torch.randperm(n_mid, generator=torch.Generator(device="cpu").manual_seed(77))
    st_b, gm_b = permute_t2_state_and_params(st_a, gm_a, perm_mid)
    r_a = run_t2_rollout(state=st_a, geom=gm_a, stream=stream, use_noise=False, fluid_substeps=fluid_substeps, record_traces=True)
    r_b = run_t2_rollout(state=st_b, geom=gm_b, stream=stream, use_noise=False, fluid_substeps=fluid_substeps, record_traces=True)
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


def main() -> None:
    parser = argparse.ArgumentParser(description="T2 Slow-Vortex + Exploration Noise + Slow-Eligibility Engine")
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
    parser.add_argument("--out-dir", type=str, default=str(_LAB_DIR / "runs"))
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    device = _pick_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "smoke":
        sm = run_t2_smoke_checks(
            world_tag=args.world, n_mid=args.n_mid, k_syn=args.k_syn,
            max_d=args.max_d, max_lsyn=args.max_lsyn, fluid_substeps=args.fluid_substeps, device=device,
        )
        print("T2 SMOKE PASS:", json.dumps(sm, ensure_ascii=False))
        return

    if args.mode in ("fast", "train"):
        is_fast = args.mode == "fast"
        gens = args.gens or (30 if is_fast else 60)
        n_pop = args.n_pop or (24 if is_fast else 48)
        n_dev = 2 if is_fast else 4
        era_len = args.era_len or (400 if is_fast else 1200)
        eval_seeds = list(EVAL_WORLD_SEEDS[:8] if is_fast else EVAL_WORLD_SEEDS)

        print(f"=== T2 {args.mode.upper()} | world={args.world} device={device} gens={gens} pop={n_pop}x{n_dev} era={era_len} ===", flush=True)
        tr = train_t2_shade(
            world_tag=args.world, train_seed=args.seed, evo_gens=gens, n_pop=n_pop, n_dev=n_dev,
            era_len=era_len, n_mid=args.n_mid, k_syn=args.k_syn, max_d=args.max_d,
            max_lsyn=args.max_lsyn, fluid_substeps=args.fluid_substeps, device=device,
        )
        raw_best = torch.tensor(tr["best_raw_genome"], dtype=torch.float32)
        print("Best decoded genome:", json.dumps(tr["decoded_genome"]), flush=True)

        tag = f"t2_{args.mode}_{args.world}_s{args.seed}"
        ckpt_path = out_dir / f"{tag}.json"
        ckpt_path.write_text(
            json.dumps({"config": vars(args), "train": tr, "ablations": None}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"Saved training checkpoint to {ckpt_path}", flush=True)

        print("=== Running Held-Out Blind Eval & Built-in Causal Ablations ===", flush=True)
        abls = evaluate_t2_with_ablations(
            raw_genome=raw_best, world_tag=args.world, era_len=era_len, eval_seeds=eval_seeds,
            n_mid=args.n_mid, k_syn=args.k_syn, max_d=args.max_d, max_lsyn=args.max_lsyn,
            fluid_substeps=args.fluid_substeps, eval_reps=2, device=device,
        )
        full_l3 = abls["full"]["late3_mean_acc"]["mean"]
        frz_d = abls["frozen_fluid"]["delta_vs_full"]["diff_mean"]
        frz_p = abls["frozen_fluid"]["delta_vs_full"]["p_exact"]
        nn_d = abls["no_noise"]["delta_vs_full"]["diff_mean"]
        np_acc = abls["no_plasticity"]["commit_acc"]["mean"]
        sh_acc = abls["shuffled_reward"]["commit_acc"]["mean"]
        extra = ""
        if "omit_cue1" in abls:
            oc_d = abls["omit_cue1"]["delta_vs_full"]["diff_mean"]
            extra = f" | omit_cue1={oc_d:+.4f}"
        print(
            f"RESULT full_late3={full_l3:.4f} | frozen_delta={frz_d:+.4f} (p={frz_p}) "
            f"| no_noise_delta={nn_d:+.4f} | no_plast={np_acc:.4f} | shuf_rew={sh_acc:.4f}{extra}",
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
        abls = evaluate_t2_with_ablations(
            raw_genome=raw_best, world_tag=args.world, era_len=era_len, eval_seeds=list(EVAL_WORLD_SEEDS),
            n_mid=args.n_mid, k_syn=args.k_syn, max_d=args.max_d, max_lsyn=args.max_lsyn,
            fluid_substeps=args.fluid_substeps, eval_reps=4, device=device,
        )
        print(json.dumps(abls, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
