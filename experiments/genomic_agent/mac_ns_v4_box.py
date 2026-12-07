"""Closed-Box [0, 1]^3 Closed-Loop Neural-Body-Force 8x8x8 MAC Navier-Stokes (`mac_v4_box`, 25D).

Pure single-factor topological domain change on top of `mac_v3_neuforce` (`[0, 1]_x x T^2` -> `[0, 1]^3`):
  1. Replace y/z periodic wrap-around with rigid impermeable free-slip walls on all 6 faces of [0, 1]^3:
       - `vx` has `vx=0` at `x=0, 1` (`DST-I` in x, `DCT-II` in y, z)
       - `vy` has `vy=0` at `y=0, 1` (`DCT-II` in x, `DST-I` in y, `DCT-II` in z)
       - `vz` has `vz=0` at `z=0, 1` (`DCT-II` in x, y, `DST-I` in z)
       - `p` has Neumann `DCT-II` on all 3 axes (`(0,0,0)` mode only in `p`, zero constant mode in velocity).
  2. Replace `_wrap_diff` with Euclidean [0, 1]^3 coordinates when constructing `K_SYN = 32` synaptic neighborhoods,
     using clamped box trilinear P2G scatter, semi-Lagrangian backtrace clamping, and G2P velocity sampling.

Promoted core module under `experiments/genomic_agent/`; reuses infrastructure from `mac_ns_v2_abc.py`.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(os.environ.get("AGI_REPO_ROOT", "")).resolve() if os.environ.get("AGI_REPO_ROOT", "").strip() else Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
DATA_DIR = REPO_ROOT / "data" / "mac-ns-fluid"

from experiments.genomic_agent import mac_ns_v2_abc as v2  # noqa: E402
from experiments.genomic_agent.highres_fluid_genetics import (  # noqa: E402
    PROBE_METRICS,
    VAL_DEV_SEEDS,
    build_dynamic_dev_stream,
    dynamic_dev_seeds,
)
from experiments.genomic_agent.highres_fluid_kernel import (  # noqa: E402
    K_SYN,
    MAX_SRC,
    MAX_TIS,
    _expand_node_param,
    _init_nvrtc,
)
from experiments.genomic_agent.kernel_fluid_kernel import (  # noqa: E402
    default_motor_coords,
    default_sensory_coords,
)
from experiments.genomic_agent.minimal_ablation_study import (  # noqa: E402
    _paired_comparison,
    _summarize_vector,
)
from experiments.genomic_agent.spatial_local_kernel import _broadcast_vec  # noqa: E402
from experiments.genomic_agent.world import EVAL_WORLD_SEEDS  # noqa: E402

MAC_N: int = 8
MAC_CELLS: int = 512
V4_DIM: int = 25
V4_BLOCKS: tuple[slice, slice, slice] = (slice(0, 7), slice(7, 13), slice(13, 25))
V4_NAME: str = "mac_v4_box"

_V4_KERNEL_CACHE: dict[tuple[Any, ...], tuple[ctypes.CDLL, ctypes.c_void_p, dict[str, int]]] = {}
_BOX_GEOM_CACHE: OrderedDict[
    tuple[int, int, int, int, int],
    tuple[
        torch.Tensor,  # pos_mid_1 (N_mid, 3)
        torch.Tensor,  # zw_1 (N_tis, K_SYN)
        torch.Tensor,  # syn_nb_1_i16 (N_tis, K_SYN)
        torch.Tensor,  # syn_d2_1 (N_tis, K_SYN)
        torch.Tensor,  # syn_u_1 (N_tis, K_SYN, 3)
        int,           # s_to_m_shortcuts
    ],
] = OrderedDict()
MAX_BOX_GEOM_CACHE: int = 256


# ---------------------------------------------------------------------------
# 25D Genome Encoding/Decoding (identical parameter space to `mac_v3_neuforce`)
# ---------------------------------------------------------------------------

def make_v4_init_center() -> torch.Tensor:
    vals: list[float] = [
        # Block 0 (0..6): Fast neural & synaptic
        math.log(20.0),      # 0: d_ticks >= 1
        math.log(1.10),      # 1: sigma_w0
        v2._logit(0.60),     # 2: lam_u
        math.log(0.05),      # 3: h_target
        math.log(0.035),     # 4: eta_th_trial
        v2._logit(0.01),     # 5: lam_th_trial
        math.log(0.45),      # 6: l_syn
        # Block 1 (7..12): Trial plasticity & baseline
        math.log(3.00),      # 7: headroom
        math.log(0.50),      # 8: lr_abs
        v2._logit(0.75),     # 9: lam_c_trial
        v2._logit(0.55),     # 10: lam_e_trial
        v2._logit(0.08),     # 11: lam_hbar_trial
        v2._logit(0.06),     # 12: lam_r
        # Block 2 (13..24): Closed-box 6-wall MAC NS + Closed-Loop Neural Body Force
        v2._logit(0.18),     # 13: nu
        v2._logit(0.10),     # 14: gamma_p
        math.log(0.15),      # 15: c_s
        math.log(0.005),     # 16: mu_visc
        math.log(0.10),      # 17: mu_adv
        1.50,                # 18: c_f_pos in R (+ push, - drag, 0 off)
        0.00,                # 19: c_f_neg in R (+ push, - drag, 0 off)
        math.log(1.00),      # 20: j_sat > 0
        2.00,                # 21: c_alpha in R
        math.log(1.00),      # 22: v_sat > 0
        math.log(1.00),      # 23: v_sat_pl > 0
        v2._logit(0.80),     # 24: beta_flow_pl in (0, 1)
    ]
    out = torch.tensor(vals, dtype=torch.float32)
    assert out.numel() == V4_DIM
    return out


def decode_v4_genome(raw_g: torch.Tensor) -> dict[str, torch.Tensor]:
    if int(raw_g.shape[-1]) != V4_DIM:
        raise ValueError(f"Expected dim={V4_DIM}, got {raw_g.shape[-1]}")

    d_ticks_raw = torch.round(torch.exp(raw_g[..., 0])).clamp_min(1.0)
    d_ticks = torch.clamp(d_ticks_raw, max=1e6).to(torch.int32)
    d_f = d_ticks.to(torch.float32)

    sigma_w0 = torch.exp(raw_g[..., 1])
    lam_u = torch.sigmoid(raw_g[..., 2])
    h_target = torch.exp(raw_g[..., 3])
    eta_th_trial = torch.exp(raw_g[..., 4])
    eta_th = eta_th_trial / d_f
    lam_th_trial = torch.sigmoid(raw_g[..., 5])
    lth_c = lam_th_trial.clamp(1e-6, 1.0 - 1e-6)
    lam_th = -torch.expm1(torch.log1p(-lth_c) / d_f)
    l_syn = torch.exp(raw_g[..., 6]).clamp_min(1e-6)

    headroom = torch.exp(raw_g[..., 7]).clamp_min(1e-12)
    w_scale = sigma_w0 * (1.0 + headroom)
    z_init_std = 0.5 * torch.log1p(2.0 / headroom)

    lr_abs = torch.exp(raw_g[..., 8])
    eta_w = lr_abs / w_scale.clamp_min(1e-20)

    lam_c_trial = torch.sigmoid(raw_g[..., 9])
    lc_c = lam_c_trial.clamp(1e-6, 1.0 - 1e-6)
    lam_c = -torch.expm1(torch.log1p(-lc_c) / d_f)

    lam_e_trial = torch.sigmoid(raw_g[..., 10])
    le_c = lam_e_trial.clamp(1e-6, 1.0 - 1e-6)
    lam_e = -torch.expm1(torch.log1p(-le_c) / d_f)

    lam_hbar_trial = torch.sigmoid(raw_g[..., 11])
    lhb_c = lam_hbar_trial.clamp(1e-6, 1.0 - 1e-6)
    lam_hbar = -torch.expm1(torch.log1p(-lhb_c) / d_f)

    lam_r = torch.sigmoid(raw_g[..., 12])

    nu = torch.sigmoid(raw_g[..., 13])
    gamma_p = torch.sigmoid(raw_g[..., 14])
    c_s = torch.exp(raw_g[..., 15])
    mu_visc = torch.exp(raw_g[..., 16])
    mu_adv = torch.exp(raw_g[..., 17])
    c_f_pos = raw_g[..., 18]
    c_f_neg = raw_g[..., 19]
    j_sat = torch.exp(raw_g[..., 20])
    c_alpha = raw_g[..., 21]
    v_sat = torch.exp(raw_g[..., 22])
    v_sat_pl = torch.exp(raw_g[..., 23])
    beta_flow_pl = torch.sigmoid(raw_g[..., 24])

    return {
        "d_ticks": d_ticks,
        "d_ticks_raw": d_ticks_raw,
        "sigma_w0": sigma_w0,
        "z_init_std": z_init_std,
        "lam_u": lam_u,
        "h_target": h_target,
        "eta_th_trial": eta_th_trial,
        "eta_th": eta_th,
        "lam_th_trial": lam_th_trial,
        "lam_th": lam_th,
        "l_syn": l_syn,
        "headroom": headroom,
        "w_scale": w_scale,
        "lr_abs": lr_abs,
        "eta_w": eta_w,
        "lam_c_trial": lam_c_trial,
        "lam_c": lam_c,
        "lam_e_trial": lam_e_trial,
        "lam_e": lam_e,
        "lam_hbar_trial": lam_hbar_trial,
        "lam_hbar": lam_hbar,
        "lam_r": lam_r,
        "nu": nu,
        "gamma_p": gamma_p,
        "c_s": c_s,
        "mu_visc": mu_visc,
        "mu_adv": mu_adv,
        "c_f_pos": c_f_pos,
        "c_f_neg": c_f_neg,
        "j_sat": j_sat,
        "c_alpha": c_alpha,
        "v_sat": v_sat,
        "v_sat_pl": v_sat_pl,
        "beta_flow_pl": beta_flow_pl,
    }


def v4_genome_to_phenotype_vec(raw_g: torch.Tensor) -> torch.Tensor:
    dec = decode_v4_genome(raw_g)

    def _p(t: torch.Tensor) -> torch.Tensor:
        return torch.tanh(0.5 * torch.log(t.clamp_min(1e-12)))

    cols = [
        _p(dec["d_ticks"].to(torch.float32)),
        _p(dec["sigma_w0"]),
        dec["lam_u"],
        _p(dec["h_target"]),
        _p(dec["eta_th_trial"]),
        dec["lam_th_trial"],
        _p(dec["l_syn"]),
        _p(dec["headroom"]),
        _p(dec["lr_abs"]),
        dec["lam_c_trial"],
        dec["lam_e_trial"],
        dec["lam_hbar_trial"],
        dec["lam_r"],
        dec["nu"],
        dec["gamma_p"],
        _p(dec["c_s"]),
        _p(dec["mu_visc"]),
        _p(dec["mu_adv"]),
        torch.tanh(0.5 * dec["c_f_pos"]),
        torch.tanh(0.5 * dec["c_f_neg"]),
        _p(dec["j_sat"]),
        torch.tanh(0.5 * dec["c_alpha"]),
        _p(dec["v_sat"]),
        _p(dec["v_sat_pl"]),
        dec["beta_flow_pl"],
    ]
    return torch.stack(cols, dim=-1)


def format_decoded_v4_genome(g_cpu: torch.Tensor) -> dict[str, Any]:
    dec = decode_v4_genome(g_cpu)
    res: dict[str, Any] = {}
    for k, v in dec.items():
        if k == "d_ticks_raw":
            continue
        res[k] = int(v.item()) if k == "d_ticks" else round(float(v.item()), 6)
    return res


# ---------------------------------------------------------------------------
# Closed-Box Euclidean Synaptic Geometry & Initialization
# ---------------------------------------------------------------------------

def _build_box_syn_geometry(
    *,
    pos_s_u: torch.Tensor,    # (U, P, 3)
    pos_mid_u: torch.Tensor,  # (U, N_mid, 3)
    pos_m_u: torch.Tensor,    # (U, A, 3)
    port_dim: int,
    n_mid: int,
    action_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build directed `K_SYN = 32` neighborhood table using pure Euclidean [0, 1]^3 distance."""
    u_cnt = int(pos_mid_u.shape[0])
    n_tis = n_mid + action_dim
    dev = pos_mid_u.device

    pos_tis_u = torch.cat([pos_mid_u, pos_m_u], dim=1)  # (U, N_tis, 3)
    pos_src_u = torch.cat([pos_s_u, pos_tis_u], dim=1)  # (U, N_src, 3)

    d_ts = pos_tis_u[:, :, None, :] - pos_src_u[:, None, :, :]  # Pure Euclidean in [0, 1]^3
    d2_ts = (d_ts * d_ts).sum(dim=-1)
    ti = torch.arange(n_tis, dtype=torch.long, device=dev)
    d2_ts[:, ti, port_dim + ti] = float("inf")
    syn_d2_u, syn_nb_raw = torch.topk(d2_ts, K_SYN, dim=-1, largest=False, sorted=True)

    u_idx_3 = torch.arange(u_cnt, dtype=torch.long, device=dev)[:, None, None]
    d_ji_u = d_ts[u_idx_3, ti[None, :, None], syn_nb_raw]
    inv_d_ji_u = torch.where(syn_d2_u > 1e-12, torch.rsqrt(syn_d2_u.clamp_min(1e-12)), 0.0)
    syn_u_u = (d_ji_u * inv_d_ji_u[..., None]).contiguous()
    syn_nb_u = syn_nb_raw.to(torch.int16).contiguous()
    return syn_nb_u, syn_d2_u.contiguous(), syn_u_u


def init_mac_v4_box_batch(
    *,
    raw_genomes: torch.Tensor,
    birth_seeds: list[int],
    port_dim: int,
    n_mid: int,
    action_dim: int,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any]]:
    g_dev = raw_genomes.to(device=device, dtype=torch.float32)
    b_size = int(g_dev.shape[0])
    if len(birth_seeds) != b_size:
        raise ValueError(f"Expected {b_size} birth_seeds, got {len(birth_seeds)}")
    p_dim, n_m, a_dim = int(port_dim), int(n_mid), int(action_dim)
    n_tis = n_m + a_dim
    n_src = p_dim + n_tis
    assert n_m <= 192 and a_dim <= 4 and n_tis <= MAX_TIS and n_src <= MAX_SRC

    dec = decode_v4_genome(g_dev)

    uniq_map: dict[int, int] = {}
    uniq_seeds: list[int] = []
    seed_idx_list: list[int] = []
    for rs in birth_seeds:
        sk = int(rs)
        if sk not in uniq_map:
            uniq_map[sk] = len(uniq_seeds)
            uniq_seeds.append(sk)
        seed_idx_list.append(uniq_map[sk])

    cpu_dev = torch.device("cpu")
    uncached_seeds: list[int] = []
    for sk in uniq_seeds:
        ckey = (3, p_dim, n_m, a_dim, sk)
        if ckey in _BOX_GEOM_CACHE:
            _BOX_GEOM_CACHE.move_to_end(ckey)
        else:
            uncached_seeds.append(sk)

    if uncached_seeds:
        pos_mid_new_l, zw_new_l = [], []
        for sk in uncached_seeds:
            g = torch.Generator(device="cpu").manual_seed(sk)
            pos_mid_new_l.append(torch.rand((n_m, 3), generator=g, dtype=torch.float32))
            zw_new_l.append(torch.randn((n_tis, K_SYN), generator=g, dtype=torch.float32))
        pos_mid_new_u = torch.stack(pos_mid_new_l, dim=0)
        zw_new_u = torch.stack(zw_new_l, dim=0)
        ps_cpu = default_sensory_coords(p_dim, 3, cpu_dev)
        pm_cpu = default_motor_coords(a_dim, 3, cpu_dev)
        pos_s_new_u = ps_cpu[None, :, :].expand(len(uncached_seeds), p_dim, 3).contiguous()
        pos_m_new_u = pm_cpu[None, :, :].expand(len(uncached_seeds), a_dim, 3).contiguous()
        syn_nb_u_new, syn_d2_u_new, syn_u_u_new = _build_box_syn_geometry(
            pos_s_u=pos_s_new_u, pos_mid_u=pos_mid_new_u, pos_m_u=pos_m_new_u,
            port_dim=p_dim, n_mid=n_m, action_dim=a_dim,
        )
        for idx_u, sk in enumerate(uncached_seeds):
            ckey = (3, p_dim, n_m, a_dim, sk)
            syn_nb_1 = syn_nb_u_new[idx_u].contiguous()
            sc_1 = int((syn_nb_1[n_m:, :] < p_dim).sum().item())
            assert sc_1 == 0, f"Unexpected s->m shortcut in box geometry (seed={sk}): {sc_1}"
            _BOX_GEOM_CACHE[ckey] = (
                pos_mid_new_u[idx_u].contiguous(),
                zw_new_u[idx_u].contiguous(),
                syn_nb_1,
                syn_d2_u_new[idx_u].contiguous(),
                syn_u_u_new[idx_u].contiguous(),
                sc_1,
            )
            _BOX_GEOM_CACHE.move_to_end(ckey)
            while len(_BOX_GEOM_CACHE) > MAX_BOX_GEOM_CACHE:
                _BOX_GEOM_CACHE.popitem(last=False)

    ps_base = default_sensory_coords(p_dim, 3, device)
    pm_base = default_motor_coords(a_dim, 3, device)
    u_len = len(uniq_seeds)
    pos_s_u = ps_base[None, :, :].expand(u_len, p_dim, 3).contiguous()
    pos_m_u = pm_base[None, :, :].expand(u_len, a_dim, 3).contiguous()

    entries = [_BOX_GEOM_CACHE[(3, p_dim, n_m, a_dim, sk)] for sk in uniq_seeds]
    pos_mid_u = torch.stack([e[0] for e in entries], dim=0).to(device)
    zw_u = torch.stack([e[1] for e in entries], dim=0).to(device)
    syn_nb_u = torch.stack([e[2] for e in entries], dim=0).to(device)
    syn_d2_u = torch.stack([e[3] for e in entries], dim=0).to(device)
    syn_u_u = torch.stack([e[4] for e in entries], dim=0).to(device)
    s_to_m_shortcuts = sum(e[5] for e in entries)
    assert s_to_m_shortcuts == 0
    pos_src_u = torch.cat([pos_s_u, pos_mid_u, pos_m_u], dim=1).contiguous()

    gather_idx = torch.tensor(seed_idx_list, dtype=torch.long, device=device)
    geom_id_b = gather_idx.to(torch.int32).contiguous()

    syn_d2 = syn_d2_u.index_select(0, gather_idx)
    zw_b = zw_u.index_select(0, gather_idx)

    l_syn_t = _expand_node_param(dec["l_syn"], b_size, n_tis, device, min_val=1e-6)
    k_syn_raw = torch.exp(-syn_d2 / (2.0 * l_syn_t[:, :, None] ** 2))
    k_syn_inv_z = torch.rsqrt((k_syn_raw * k_syn_raw).sum(dim=-1) + 1e-8).contiguous()
    k_syn_hat = k_syn_raw * k_syn_inv_z[:, :, None]

    w_scale_t = _expand_node_param(dec["w_scale"], b_size, n_tis, device)
    z_std_v = _broadcast_vec(dec["z_init_std"], 0.55, b_size, device).contiguous()
    w_init = (w_scale_t[:, :, None] * torch.tanh(zw_b * z_std_v[:, None, None])).contiguous()
    w_T = w_init.transpose(1, 2).contiguous()

    d_ticks_t = dec["d_ticks"].to(device=device, dtype=torch.int32).reshape(b_size).clamp_min(1).contiguous()

    pb: dict[str, Any] = {
        "space_dim": 3,
        "port_dim": p_dim,
        "n_mid": n_m,
        "action_dim": a_dim,
        "n_tis": n_tis,
        "n_src": n_src,
        "d_ticks": d_ticks_t,
        "s_to_m_shortcuts": int(s_to_m_shortcuts),
        "geom_id_b": geom_id_b,
        "pos_src_u": pos_src_u,
        "syn_nb_uT": syn_nb_u.transpose(1, 2).contiguous(),
        "syn_ux_uT": syn_u_u[..., 0].transpose(1, 2).contiguous(),
        "syn_uy_uT": syn_u_u[..., 1].transpose(1, 2).contiguous(),
        "syn_uz_uT": syn_u_u[..., 2].transpose(1, 2).contiguous(),
        "k_syn_hat_T": k_syn_hat.transpose(1, 2).contiguous(),
        "k_syn_inv_z": k_syn_inv_z,
    }
    for dst_k, src_k in (
        ("lam_u_b", "lam_u"),
        ("lam_c_b", "lam_c"),
        ("lam_e_b", "lam_e"),
        ("eta_w_b", "eta_w"),
        ("w_scale_b", "w_scale"),
        ("lam_hb_b", "lam_hbar"),
        ("h_target_b", "h_target"),
        ("eta_th_b", "eta_th"),
        ("lam_th_b", "lam_th"),
        ("lam_r_b", "lam_r"),
        ("nu_b", "nu"),
        ("gamma_p_b", "gamma_p"),
        ("c_s_b", "c_s"),
        ("mu_visc_b", "mu_visc"),
        ("mu_adv_b", "mu_adv"),
        ("c_f_pos_b", "c_f_pos"),
        ("c_f_neg_b", "c_f_neg"),
        ("j_sat_b", "j_sat"),
        ("c_alpha_b", "c_alpha"),
        ("v_sat_b", "v_sat"),
        ("v_sat_pl_b", "v_sat_pl"),
        ("beta_flow_pl_b", "beta_flow_pl"),
    ):
        pb[dst_k] = dec[src_k].to(device=device, dtype=torch.float32).reshape(b_size).contiguous()

    sb: dict[str, Any] = {
        "W_T": w_T,
        "ce_mat_T": torch.zeros((b_size, K_SYN, n_tis, 2), dtype=torch.float32, device=device),
        "u": torch.zeros((b_size, n_tis), dtype=torch.float32, device=device),
        "h": torch.zeros((b_size, n_tis), dtype=torch.float32, device=device),
        "theta": torch.zeros((b_size, n_tis), dtype=torch.float32, device=device),
        "h_bar": torch.zeros((b_size, n_tis), dtype=torch.float32, device=device),
        "p": torch.zeros((b_size, n_tis), dtype=torch.float32, device=device),
        "vel_x": torch.zeros((b_size, n_tis), dtype=torch.float32, device=device),
        "vel_y": torch.zeros((b_size, n_tis), dtype=torch.float32, device=device),
        "vel_z": torch.zeros((b_size, n_tis), dtype=torch.float32, device=device),
        "grid_p": torch.zeros((b_size, MAC_CELLS), dtype=torch.float32, device=device),
        "grid_vx": torch.zeros((b_size, MAC_CELLS), dtype=torch.float32, device=device),
        "grid_vy": torch.zeros((b_size, MAC_CELLS), dtype=torch.float32, device=device),
        "grid_vz": torch.zeros((b_size, MAC_CELLS), dtype=torch.float32, device=device),
        "r_bar": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "reward_sum": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "score_sum": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "dead_cnt": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "act_cnt": torch.zeros((b_size,), dtype=torch.float32, device=device),
    }
    v2.pack_v2_coalesced_buffers(sb, pb)
    return sb, pb


def permute_mac_v4_state_and_params(
    sb: dict[str, Any],
    pb: dict[str, Any],
    *,
    port_perm: torch.Tensor,
    action_perm: torch.Tensor,
) -> tuple[dict[str, Any], dict[str, Any]]:
    v2.sync_W_T_from_L(sb, pb)
    dev = sb["h"].device
    p_dim = int(pb["port_dim"])
    n_mid = int(pb["n_mid"])
    a_dim = int(pb["action_dim"])

    pp = port_perm.to(device=dev, dtype=torch.long)
    ap = action_perm.to(device=dev, dtype=torch.long)
    tis_perm = torch.cat([torch.arange(n_mid, dtype=torch.long, device=dev), n_mid + ap], dim=0)
    src_perm = torch.cat([pp, p_dim + tis_perm], dim=0)
    inv_src = torch.argsort(src_perm).to(torch.int16)

    sb_p: dict[str, Any] = {}
    for k, v in sb.items():
        if v is None or not isinstance(v, torch.Tensor):
            sb_p[k] = v
        elif k == "W_T":
            sb_p[k] = v[:, :, tis_perm].contiguous()
        elif k == "ce_mat_T":
            sb_p[k] = v[:, :, tis_perm, :].contiguous()
        elif k in ("u", "h", "theta", "h_bar", "p", "vel_x", "vel_y", "vel_z"):
            sb_p[k] = v[:, tis_perm].contiguous()
        else:
            sb_p[k] = v.clone()

    pb_p: dict[str, Any] = {}
    for k, v in pb.items():
        if v is None or not isinstance(v, torch.Tensor):
            pb_p[k] = v
        elif k == "pos_src_u":
            pb_p[k] = v[:, src_perm, :].contiguous()
        elif k in ("k_syn_hat_T", "syn_ux_uT", "syn_uy_uT", "syn_uz_uT"):
            pb_p[k] = v[:, :, tis_perm].contiguous()
        elif k == "syn_nb_uT":
            pb_p[k] = inv_src[v.long()][:, :, tis_perm].contiguous()
        elif k == "k_syn_inv_z":
            pb_p[k] = v[:, tis_perm].contiguous()
        else:
            pb_p[k] = v.clone()

    v2.pack_v2_coalesced_buffers(sb_p, pb_p)
    return sb_p, pb_p


# ---------------------------------------------------------------------------
# Hardware-Accelerated V4 6-Walled Box NVRTC CUDA Kernel (sm_89 4060 Ti & sm_75 T4)
# ---------------------------------------------------------------------------

def _build_v4_cuda_source() -> str:
    spec_consts = "\n".join(
        [
            v2._format_c_1d(v2._SPEC_NP["lam_n"], "c_lam_N"),
            v2._format_c_1d(v2._SPEC_NP["lam_d"], "c_lam_D"),
            v2._format_c_1d(v2._SPEC_NP["dx_eig"], "c_dx_eig"),
        ]
    )
    body = r"""
#define PLASTIC __PLASTIC__
#define COLLECT_DIAG __DIAG__
#define FROZEN_FLUID __FROZEN__
#define EDGES_PER_T 16
#define BLOCK_THREADS 384
#define MIN_BLKS ((COLLECT_DIAG || FROZEN_FLUID) ? 1 : 2)
#define MAX_TIS 196
#define MAX_MID 192
#define MAX_SRC 212
#define MAX_P 16
#define MAX_A 4
#define EH_REGS 12
#define MAC_N 8
#define MAC_CELLS 512
#define INV_S16 (1.0f / 32767.0f)

#define ISQ8 0.35355339059327376f
#define C8_1 0.46193976625564338f
#define C8_3 0.19134171618254489f
#define C16_1 0.49039264020161522f
#define C16_3 0.41573480615127262f
#define C16_5 0.27778511650980111f
#define C16_7 0.09754516100806413f

__SPECTRAL_CONSTS__

__device__ __forceinline__ int mac_idx(int ix, int iy, int iz) {
    return (ix << 6) | (iy << 3) | iz;
}

__device__ __forceinline__ float get_vx(const float* sh_vx, int ix, int iy, int iz) {
    if (ix <= 0 || ix >= 8) return 0.0f;
    iy = min(7, max(0, iy));
    iz = min(7, max(0, iz));
    return sh_vx[mac_idx(ix, iy, iz)];
}

__device__ __forceinline__ float get_vy(const float* sh_vy, int ix, int iy, int iz) {
    if (iy <= 0 || iy >= 8) return 0.0f;
    ix = min(7, max(0, ix));
    iz = min(7, max(0, iz));
    return sh_vy[mac_idx(ix, iy, iz)];
}

__device__ __forceinline__ float get_vz(const float* sh_vz, int ix, int iy, int iz) {
    if (iz <= 0 || iz >= 8) return 0.0f;
    ix = min(7, max(0, ix));
    iy = min(7, max(0, iy));
    return sh_vz[mac_idx(ix, iy, iz)];
}

__device__ __forceinline__ float sample_vx(const float* sh_vx, float x, float y, float z) {
    float sx = x * 8.0f;
    if (!isfinite(sx)) sx = 0.0f;
    sx = fminf(8.0f, fmaxf(0.0f, sx));
    int i0 = min(7, max(0, (int)floorf(sx)));
    float tx = sx - (float)i0;
    int i1 = i0 + 1;

    float sy = y * 8.0f - 0.5f;
    if (!isfinite(sy)) sy = 0.0f;
    sy = fminf(7.0f, fmaxf(0.0f, sy));
    int j0 = min(6, max(0, (int)floorf(sy)));
    float ty = sy - (float)j0;
    int j1 = j0 + 1;

    float sz = z * 8.0f - 0.5f;
    if (!isfinite(sz)) sz = 0.0f;
    sz = fminf(7.0f, fmaxf(0.0f, sz));
    int k0 = min(6, max(0, (int)floorf(sz)));
    float tz = sz - (float)k0;
    int k1 = k0 + 1;

    float wx0 = 1.0f - tx, wy0 = 1.0f - ty, wz0 = 1.0f - tz;
    float v00 = wz0 * get_vx(sh_vx, i0, j0, k0) + tz * get_vx(sh_vx, i0, j0, k1);
    float v01 = wz0 * get_vx(sh_vx, i0, j1, k0) + tz * get_vx(sh_vx, i0, j1, k1);
    float v10 = wz0 * get_vx(sh_vx, i1, j0, k0) + tz * get_vx(sh_vx, i1, j0, k1);
    float v11 = wz0 * get_vx(sh_vx, i1, j1, k0) + tz * get_vx(sh_vx, i1, j1, k1);
    return wx0 * (wy0 * v00 + ty * v01) + tx * (wy0 * v10 + ty * v11);
}

__device__ __forceinline__ float sample_vy(const float* sh_vy, float x, float y, float z) {
    float sx = x * 8.0f - 0.5f;
    if (!isfinite(sx)) sx = 0.0f;
    sx = fminf(7.0f, fmaxf(0.0f, sx));
    int i0 = min(6, max(0, (int)floorf(sx)));
    float tx = sx - (float)i0;
    int i1 = i0 + 1;

    float sy = y * 8.0f;
    if (!isfinite(sy)) sy = 0.0f;
    sy = fminf(8.0f, fmaxf(0.0f, sy));
    int j0 = min(7, max(0, (int)floorf(sy)));
    float ty = sy - (float)j0;
    int j1 = j0 + 1;

    float sz = z * 8.0f - 0.5f;
    if (!isfinite(sz)) sz = 0.0f;
    sz = fminf(7.0f, fmaxf(0.0f, sz));
    int k0 = min(6, max(0, (int)floorf(sz)));
    float tz = sz - (float)k0;
    int k1 = k0 + 1;

    float wx0 = 1.0f - tx, wy0 = 1.0f - ty, wz0 = 1.0f - tz;
    float v00 = wz0 * get_vy(sh_vy, i0, j0, k0) + tz * get_vy(sh_vy, i0, j0, k1);
    float v01 = wz0 * get_vy(sh_vy, i0, j1, k0) + tz * get_vy(sh_vy, i0, j1, k1);
    float v10 = wz0 * get_vy(sh_vy, i1, j0, k0) + tz * get_vy(sh_vy, i1, j0, k1);
    float v11 = wz0 * get_vy(sh_vy, i1, j1, k0) + tz * get_vy(sh_vy, i1, j1, k1);
    return wx0 * (wy0 * v00 + ty * v01) + tx * (wy0 * v10 + ty * v11);
}

__device__ __forceinline__ float sample_vz(const float* sh_vz, float x, float y, float z) {
    float sx = x * 8.0f - 0.5f;
    if (!isfinite(sx)) sx = 0.0f;
    sx = fminf(7.0f, fmaxf(0.0f, sx));
    int i0 = min(6, max(0, (int)floorf(sx)));
    float tx = sx - (float)i0;
    int i1 = i0 + 1;

    float sy = y * 8.0f - 0.5f;
    if (!isfinite(sy)) sy = 0.0f;
    sy = fminf(7.0f, fmaxf(0.0f, sy));
    int j0 = min(6, max(0, (int)floorf(sy)));
    float ty = sy - (float)j0;
    int j1 = j0 + 1;

    float sz = z * 8.0f;
    if (!isfinite(sz)) sz = 0.0f;
    sz = fminf(8.0f, fmaxf(0.0f, sz));
    int k0 = min(7, max(0, (int)floorf(sz)));
    float tz = sz - (float)k0;
    int k1 = k0 + 1;

    float wx0 = 1.0f - tx, wy0 = 1.0f - ty, wz0 = 1.0f - tz;
    float v00 = wz0 * get_vz(sh_vz, i0, j0, k0) + tz * get_vz(sh_vz, i0, j0, k1);
    float v01 = wz0 * get_vz(sh_vz, i0, j1, k0) + tz * get_vz(sh_vz, i0, j1, k1);
    float v10 = wz0 * get_vz(sh_vz, i1, j0, k0) + tz * get_vz(sh_vz, i1, j0, k1);
    float v11 = wz0 * get_vz(sh_vz, i1, j1, k0) + tz * get_vz(sh_vz, i1, j1, k1);
    return wx0 * (wy0 * v00 + ty * v01) + tx * (wy0 * v10 + ty * v11);
}

__device__ __forceinline__ float sample_p(const float* sh_p, float x, float y, float z) {
    float sx = x * 8.0f - 0.5f;
    if (!isfinite(sx)) sx = 0.0f;
    sx = fminf(7.0f, fmaxf(0.0f, sx));
    int i0 = min(6, max(0, (int)floorf(sx)));
    float tx = sx - (float)i0;
    int i1 = i0 + 1;

    float sy = y * 8.0f - 0.5f;
    if (!isfinite(sy)) sy = 0.0f;
    sy = fminf(7.0f, fmaxf(0.0f, sy));
    int j0 = min(6, max(0, (int)floorf(sy)));
    float ty = sy - (float)j0;
    int j1 = j0 + 1;

    float sz = z * 8.0f - 0.5f;
    if (!isfinite(sz)) sz = 0.0f;
    sz = fminf(7.0f, fmaxf(0.0f, sz));
    int k0 = min(6, max(0, (int)floorf(sz)));
    float tz = sz - (float)k0;
    int k1 = k0 + 1;

    float wx0 = 1.0f - tx, wy0 = 1.0f - ty, wz0 = 1.0f - tz;
    float v00 = wz0 * sh_p[mac_idx(i0, j0, k0)] + tz * sh_p[mac_idx(i0, j0, k1)];
    float v01 = wz0 * sh_p[mac_idx(i0, j1, k0)] + tz * sh_p[mac_idx(i0, j1, k1)];
    float v10 = wz0 * sh_p[mac_idx(i1, j0, k0)] + tz * sh_p[mac_idx(i1, j0, k1)];
    float v11 = wz0 * sh_p[mac_idx(i1, j1, k0)] + tz * sh_p[mac_idx(i1, j1, k1)];
    return wx0 * (wy0 * v00 + ty * v01) + tx * (wy0 * v10 + ty * v11);
}

__device__ __forceinline__ void p2g_force_cell(
    float px, float py, float pz,
    float fx, float fy, float fz, float fd,
    float* sh_fc_x, float* sh_fc_y, float* sh_fc_z, float* sh_fc_d
) {
    float sx = fminf(7.0f, fmaxf(0.0f, px * 8.0f - 0.5f));
    int i0 = min(6, max(0, (int)floorf(sx)));
    float tx = sx - (float)i0;

    float sy = fminf(7.0f, fmaxf(0.0f, py * 8.0f - 0.5f));
    int j0 = min(6, max(0, (int)floorf(sy)));
    float ty = sy - (float)j0;

    float sz = fminf(7.0f, fmaxf(0.0f, pz * 8.0f - 0.5f));
    int k0 = min(6, max(0, (int)floorf(sz)));
    float tz = sz - (float)k0;
    int k1 = k0 + 1;

    bool has_f = (fx != 0.0f || fy != 0.0f || fz != 0.0f);
    bool has_d = (fd != 0.0f);
    #pragma unroll 1
    for (int di = 0; di < 2; ++di) {
        int ix = i0 + di;
        float wx = (di == 0) ? (1.0f - tx) : tx;
        #pragma unroll 1
        for (int dj = 0; dj < 2; ++dj) {
            int iy = j0 + dj;
            float wxy = wx * ((dj == 0) ? (1.0f - ty) : ty);
            int c0 = mac_idx(ix, iy, k0);
            int c1 = mac_idx(ix, iy, k1);
            float wa = wxy * (1.0f - tz);
            float wb = wxy * tz;
            if (has_f) {
                atomicAdd(&sh_fc_x[c0], wa * fx); atomicAdd(&sh_fc_y[c0], wa * fy); atomicAdd(&sh_fc_z[c0], wa * fz);
                atomicAdd(&sh_fc_x[c1], wb * fx); atomicAdd(&sh_fc_y[c1], wb * fy); atomicAdd(&sh_fc_z[c1], wb * fz);
            }
            if (has_d) {
                atomicAdd(&sh_fc_d[c0], wa * fd);
                atomicAdd(&sh_fc_d[c1], wb * fd);
            }
        }
    }
}

__device__ __forceinline__ void dct2_fwd(float r[8]) {
    float o0, o1, o2, o3;
    {
        float p0 = r[0] + r[7], p1 = r[1] + r[6], p2 = r[2] + r[5], p3 = r[3] + r[4];
        float ep0 = p0 + p3, ep1 = p1 + p2, em0 = p0 - p3, em1 = p1 - p2;
        o0 = (ep0 + ep1) * ISQ8;
        o1 = C8_1 * em0 + C8_3 * em1;
        o2 = (ep0 - ep1) * ISQ8;
        o3 = C8_3 * em0 - C8_1 * em1;
    }
    float m0 = r[0] - r[7], m1 = r[1] - r[6], m2 = r[2] - r[5], m3 = r[3] - r[4];
    r[0] = o0; r[2] = o1; r[4] = o2; r[6] = o3;
    r[1] = C16_1 * m0 + C16_3 * m1 + C16_5 * m2 + C16_7 * m3;
    r[3] = C16_3 * m0 - C16_7 * m1 - C16_1 * m2 - C16_5 * m3;
    r[5] = C16_5 * m0 - C16_1 * m1 + C16_7 * m2 + C16_3 * m3;
    r[7] = C16_7 * m0 - C16_5 * m1 + C16_3 * m2 - C16_1 * m3;
}

__device__ __forceinline__ void dct2_inv(float r[8]) {
    float p0, p1, p2, p3;
    {
        float ep0 = (r[0] + r[4]) * ISQ8;
        float ep1 = (r[0] - r[4]) * ISQ8;
        float em0 = C8_1 * r[2] + C8_3 * r[6];
        float em1 = C8_3 * r[2] - C8_1 * r[6];
        p0 = ep0 + em0; p3 = ep0 - em0;
        p1 = ep1 + em1; p2 = ep1 - em1;
    }
    float r1 = r[1], r3 = r[3], r5 = r[5], r7 = r[7];
    float m0 = C16_1 * r1 + C16_3 * r3 + C16_5 * r5 + C16_7 * r7;
    float m1 = C16_3 * r1 - C16_7 * r3 - C16_1 * r5 - C16_5 * r7;
    float m2 = C16_5 * r1 - C16_1 * r3 + C16_7 * r5 + C16_3 * r7;
    float m3 = C16_7 * r1 - C16_5 * r3 + C16_3 * r5 - C16_1 * r7;
    r[0] = p0 + m0; r[1] = p1 + m1; r[2] = p2 + m2; r[3] = p3 + m3;
    r[4] = p3 - m3; r[5] = p2 - m2; r[6] = p1 - m1; r[7] = p0 - m0;
}

__device__ __forceinline__ void dst1_sym(float r[8]) {
    float p1 = r[1] + r[7], p2 = r[2] + r[6], p3 = r[3] + r[5];
    float d1 = r[1] - r[7], d2 = r[2] - r[6], d3 = r[3] - r[5];
    float x4 = r[4];
    float t0 = C8_3 * p1 + C8_1 * p3;
    float t1 = C8_1 * p1 - C8_3 * p3;
    float sp = ISQ8 * p2 + 0.5f * x4;
    float sm = ISQ8 * p2 - 0.5f * x4;
    float ds = ISQ8 * (d1 + d3);
    float d2h = 0.5f * d2;
    r[1] = t0 + sp;
    r[2] = ds + d2h;
    r[3] = t1 + sm;
    r[4] = 0.5f * (d1 - d3);
    r[5] = t1 - sm;
    r[6] = ds - d2h;
    r[7] = t0 - sp;
}

extern "C" __global__ void __launch_bounds__(BLOCK_THREADS, MIN_BLKS) mac_v4_box_chunk(
    int k_start,
    int k_end,
    int B,
    int n_mid,
    int n_tis,
    int n_src,
    int p_dim,
    int a_dim,
    const int* __restrict__ d_ticks_b,
    int omit_sensory,
    int shuf_mode,
    float r_hit,
    float r_miss,
    float r_off,
    const float* __restrict__ obs_unit,
    const int* __restrict__ tgt_unit,
    const unsigned char* __restrict__ rdy_unit,
    const unsigned char* __restrict__ score_mask,
    int b_unit,
    const float* __restrict__ shuf_r,
    const int* __restrict__ geom_id_b,
    const float* __restrict__ pos_src_u,
    const short4* __restrict__ syn_u4_mL,
    float2* __restrict__ wk_mL,
    const short4* __restrict__ syn_u4_aL,
    const float* __restrict__ k_syn_aL,
    const float* __restrict__ lam_u_b,
    const float* __restrict__ lam_c_b,
    const float* __restrict__ lam_e_b,
    const float* __restrict__ eta_w_b,
    const float* __restrict__ w_scale_b,
    const float* __restrict__ lam_hb_b,
    const float* __restrict__ h_target_b,
    const float* __restrict__ eta_th_b,
    const float* __restrict__ lam_th_b,
    const float* __restrict__ lam_r_b,
    const float* __restrict__ nu_b,
    const float* __restrict__ gamma_p_b,
    const float* __restrict__ c_s_b,
    const float* __restrict__ mu_visc_b,
    const float* __restrict__ mu_adv_b,
    const float* __restrict__ c_f_pos_b,
    const float* __restrict__ c_f_neg_b,
    const float* __restrict__ j_sat_b,
    const float* __restrict__ c_alpha_b,
    const float* __restrict__ v_sat_b,
    const float* __restrict__ v_sat_pl_b,
    const float* __restrict__ beta_flow_pl_b,
    float2* __restrict__ ce_mL,
    float* __restrict__ W_aL,
    float2* __restrict__ ce_aL,
    float* __restrict__ g_u,
    float* __restrict__ g_h,
    float* __restrict__ g_theta,
    float* __restrict__ g_hbar,
    float* __restrict__ g_p,
    float* __restrict__ g_vel_x,
    float* __restrict__ g_vel_y,
    float* __restrict__ g_vel_z,
    float* __restrict__ g_grid_p,
    float* __restrict__ g_grid_vx,
    float* __restrict__ g_grid_vy,
    float* __restrict__ g_grid_vz,
    float* __restrict__ g_r_bar,
    float* __restrict__ g_reward_sum,
    float* __restrict__ g_score_sum,
    float* __restrict__ g_dead_cnt,
    float* __restrict__ g_act_cnt,
    float* __restrict__ rec_rew,
    unsigned char* __restrict__ rec_cm,
    unsigned char* __restrict__ rec_ht,
    float* __restrict__ diag_acc,
    float* __restrict__ diag_max_w
) {
    int b = (int)blockIdx.x;
    if (b >= B) return;
    int tid = (int)threadIdx.x;

    __shared__ float sh_h[2][MAX_SRC];
    __shared__ float sh_u[MAX_TIS];
    __shared__ float sh_theta[MAX_TIS];
    __shared__ float sh_hbar[MAX_TIS];
    __shared__ float sh_vel_x[MAX_TIS];
    __shared__ float sh_vel_y[MAX_TIS];
    __shared__ float sh_vel_z[MAX_TIS];
    __shared__ float sh_u_eff_m[MAX_A];
    __shared__ float sh_mw[MAX_A * 32];
#if PLASTIC
    __shared__ float sh_mcx[MAX_A * 32];
    __shared__ float sh_mcy[MAX_A * 32];
#endif

    __shared__ float sh_p_grid[MAC_CELLS];
    __shared__ float sh_vx[MAC_CELLS];
    __shared__ float sh_vy[MAC_CELLS];
    __shared__ float sh_vz[MAC_CELLS];
#if !FROZEN_FLUID
    __shared__ float sh_fc_x[MAC_CELLS];
    __shared__ float sh_fc_y[MAC_CELLS];
    __shared__ float sh_fc_z[MAC_CELLS];
    __shared__ float sh_fc_d[MAC_CELLS];
#endif
    __shared__ float sh_tmp_pool[3 * MAC_CELLS];
    #define sh_tmp_x (sh_tmp_pool)
    #define sh_tmp_y (sh_tmp_pool + MAC_CELLS)
    #define sh_tmp_z (sh_tmp_pool + 2 * MAC_CELLS)

    __shared__ float sh_lam_u, sh_lam_c, sh_lam_e, sh_eta_w, sh_w_scale;
    __shared__ float sh_lam_hb, sh_h_target, sh_eta_th, sh_lam_th, sh_lam_r;
    __shared__ float sh_nu, sh_gp, sh_cs, sh_mv, sh_ma;
    __shared__ float sh_cfpos, sh_cfneg, sh_jsat2, sh_calpha, sh_vsat2, sh_vsatpl2, sh_bfpl;
    __shared__ float sh_r_bar, sh_delta, sh_r_sum, sh_score_sum, sh_p_dc;
    __shared__ int sh_dead_sum, sh_act_sum, sh_g, sh_n4, sh_g_ebase, sh_b_ebase, sh_ww, sh_dticks;

#if COLLECT_DIAG
    __shared__ float sh_wred[2][12];
    __shared__ float sh_wred2[2][12];
    __shared__ float sh_wmax[12];
    __shared__ double sh_acc_vx;
    __shared__ double sh_acc_vn;
    __shared__ float sh_max_w_blk;
#endif

#if PLASTIC
    float cx_r[EDGES_PER_T];
    float cy_r[EDGES_PER_T];
#endif

    if (tid == 0) {
        int g0 = geom_id_b[b];
        sh_g = g0;
        sh_lam_u = lam_u_b[b];
        sh_lam_c = lam_c_b[b];
        sh_lam_e = lam_e_b[b];
        sh_eta_w = eta_w_b[b];
        sh_w_scale = w_scale_b[b];
        sh_lam_hb = lam_hb_b[b];
        sh_h_target = h_target_b[b];
        sh_eta_th = eta_th_b[b];
        sh_lam_th = lam_th_b[b];
        sh_lam_r = lam_r_b[b];
        sh_nu = nu_b[b];
        sh_gp = gamma_p_b[b];
        sh_cs = c_s_b[b];
        sh_mv = mu_visc_b[b];
        sh_ma = mu_adv_b[b];
        sh_cfpos = c_f_pos_b[b];
        sh_cfneg = c_f_neg_b[b];
        float js = j_sat_b[b];
        sh_jsat2 = js * js;
        sh_calpha = c_alpha_b[b];
        float vs = v_sat_b[b];
        float vs_pl = v_sat_pl_b[b];
        sh_vsat2 = vs * vs;
        sh_vsatpl2 = vs_pl * vs_pl;
        sh_bfpl = beta_flow_pl_b[b];
        sh_r_bar = g_r_bar[b];
        sh_r_sum = g_reward_sum[b];
        sh_score_sum = g_score_sum[b];
        sh_p_dc = 0.0f;
        sh_dead_sum = 0;
        sh_act_sum = 0;
        sh_delta = 0.0f;
        sh_n4 = n_mid * 2;
        sh_g_ebase = g0 * (EDGES_PER_T * sh_n4);
        sh_b_ebase = b * (EDGES_PER_T * sh_n4);
        sh_ww = b % b_unit;
        sh_dticks = d_ticks_b[b];
#if COLLECT_DIAG
        sh_acc_vx = 0.0;
        sh_acc_vn = 0.0;
        sh_max_w_blk = diag_max_w ? diag_max_w[b] : 0.0f;
#endif
    }

    if (tid < n_tis) {
        int bt = b * n_tis + tid;
        sh_u[tid] = g_u[bt];
        sh_theta[tid] = g_theta[bt];
        sh_hbar[tid] = g_hbar[bt];
        sh_vel_x[tid] = g_vel_x[bt];
        sh_vel_y[tid] = g_vel_y[bt];
        sh_vel_z[tid] = g_vel_z[bt];
        sh_h[0][p_dim + tid] = g_h[bt];
    }
    for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
        int bg = b * MAC_CELLS + c;
        int ix = c >> 6, iy = (c >> 3) & 7, iz = c & 7;
        sh_p_grid[c] = g_grid_p[bg];
        sh_vx[c] = (ix >= 1) ? g_grid_vx[bg] : 0.0f;
        sh_vy[c] = (iy >= 1) ? g_grid_vy[bg] : 0.0f;
        sh_vz[c] = (iz >= 1) ? g_grid_vz[bg] : 0.0f;
#if !FROZEN_FLUID
        sh_fc_x[c] = 0.0f;
        sh_fc_y[c] = 0.0f;
        sh_fc_z[c] = 0.0f;
        sh_fc_d[c] = 0.0f;
#endif
    }
#if PLASTIC
    if (tid < n_mid * 2) {
        int b_eb = b * (EDGES_PER_T * BLOCK_THREADS);
        #pragma unroll
        for (int r = 0; r < EDGES_PER_T; ++r) {
            int b_idx = b_eb + r * BLOCK_THREADS + tid;
            float2 ce = ce_mL[b_idx];
            cx_r[r] = ce.x;
            cy_r[r] = ce.y;
        }
    }
#endif
    if (tid < a_dim * 32) {
        int ai = b * (a_dim * 32) + tid;
        sh_mw[tid] = W_aL[ai];
#if PLASTIC
        float2 ce = ce_aL[ai];
        sh_mcx[tid] = ce.x;
        sh_mcy[tid] = ce.y;
#endif
    }
    __syncthreads();

    int cur = 0;
    #pragma unroll 1
    for (int k = k_start; k < k_end; ++k) {
        if (tid < p_dim) {
            float sv = omit_sensory ? 0.0f : obs_unit[(k * b_unit + sh_ww) * p_dim + tid];
            sh_h[0][tid] = sv;
            sh_h[1][tid] = sv;
        }
        __syncthreads();

        #pragma unroll 1
        for (int tau = 0; tau < sh_dticks; ++tau) {
            int nxt = cur ^ 1;

            // --- Step A1 (384t): 192 mid neurons + causal flux & closed-box P2G force/drag ---
            {
                int i = tid >> 1;
                int lane2 = tid & 1;
                float a2_sum = 0.0f;
                float syn_raw = 0.0f;
#if !FROZEN_FLUID
                float jx_raw = 0.0f, jy_raw = 0.0f, jz_raw = 0.0f;
#endif
#if PLASTIC
                float eh_r[EH_REGS];
#endif
                {
                    int g_eb = sh_g_ebase, b_eb = sh_b_ebase;
                    float calpha = sh_calpha;
                    float vhx = 0.0f, vhy = 0.0f, vhz = 0.0f;
                    {
                        float vx_o = sh_vel_x[i], vy_o = sh_vel_y[i], vz_o = sh_vel_z[i];
                        float sc_v = rsqrtf(vx_o * vx_o + vy_o * vy_o + vz_o * vz_o + sh_vsat2) * (calpha * INV_S16);
                        vhx = vx_o * sc_v;
                        vhy = vy_o * sc_v;
                        vhz = vz_o * sc_v;
                    }
                    float max_dot = 0.0f;
                    if (fabsf(calpha) > 25.0f) {
                        max_dot = -1e30f;
                        #pragma unroll 1
                        for (int r = 0; r < EDGES_PER_T; ++r) {
                            short4 u4 = __ldg(&syn_u4_mL[g_eb + r * BLOCK_THREADS + tid]);
                            max_dot = fmaxf(max_dot, vhx * (float)u4.x + vhy * (float)u4.y + vhz * (float)u4.z);
                        }
                        max_dot = fmaxf(max_dot, __shfl_xor_sync(0xffffffffu, max_dot, 1));
                    }
                    #pragma unroll
                    for (int r = 0; r < EDGES_PER_T; ++r) {
                        int off = r * BLOCK_THREADS + tid;
                        short4 u4 = __ldg(&syn_u4_mL[g_eb + off]);
                        float2 wk = wk_mL[b_eb + off];
                        float e_r = __expf((vhx * (float)u4.x + vhy * (float)u4.y + vhz * (float)u4.z) - max_dot);
                        float eh = e_r * sh_h[cur][(int)u4.w];
#if PLASTIC
                        if (r < EH_REGS) eh_r[r] = eh;
                        else sh_tmp_pool[(r - EH_REGS) * BLOCK_THREADS + tid] = eh;
#endif
                        float ke = wk.y * e_r;
                        a2_sum += ke * ke;
                        float wke = wk.y * wk.x * eh;
                        syn_raw += wke;
#if !FROZEN_FLUID
                        jx_raw += wke * (float)u4.x;
                        jy_raw += wke * (float)u4.y;
                        jz_raw += wke * (float)u4.z;
#endif
                    }
                }
                a2_sum += __shfl_xor_sync(0xffffffffu, a2_sum, 1);
                syn_raw += __shfl_xor_sync(0xffffffffu, syn_raw, 1);
#if !FROZEN_FLUID
                jx_raw += __shfl_xor_sync(0xffffffffu, jx_raw, 1);
                jy_raw += __shfl_xor_sync(0xffffffffu, jy_raw, 1);
                jz_raw += __shfl_xor_sync(0xffffffffu, jz_raw, 1);
#endif
                float inv_anorm = rsqrtf(fmaxf(a2_sum, (fabsf(sh_calpha) > 25.0f) ? 1e-12f : 1e-34f));
                {
                    float s_trace_i;
#if !FROZEN_FLUID
                    float fx_n = 0.0f, fy_n = 0.0f, fz_n = 0.0f, fd_n = 0.0f;
#endif
                    {
                        float p_lu = sh_lam_u;
                        float u_i = (1.0f - p_lu) * sh_u[i] + p_lu * (syn_raw * inv_anorm);
                        float th_i = sh_theta[i];
                        float u_eff_i = u_i + th_i;
                        float tu_i = tanhf(u_eff_i);
                        float hp_i = fmaxf(tu_i, 0.0f);
                        float hb_i = sh_hbar[i];
                        s_trace_i = hp_i - hb_i;
                        if (lane2 == 0) {
                            sh_u[i] = u_i;
                            sh_theta[i] = (1.0f - sh_lam_th) * th_i + sh_eta_th * (sh_h_target - hp_i);
                            float p_lhb = sh_lam_hb;
                            sh_hbar[i] = (1.0f - p_lhb) * hb_i + p_lhb * hp_i;
                            sh_h[nxt][p_dim + i] = hp_i;
#if !FROZEN_FLUID
                            float hn_i = fmaxf(-tu_i, 0.0f);
                            float cf_p = sh_cfpos, cf_n = sh_cfneg;
                            float push_i = (cf_p > 0.0f ? cf_p * hp_i : 0.0f) + (cf_n > 0.0f ? cf_n * hn_i : 0.0f);
                            fd_n = (cf_p < 0.0f ? -cf_p * hp_i : 0.0f) + (cf_n < 0.0f ? -cf_n * hn_i : 0.0f);
                            if (push_i > 0.0f) {
                                float sc_j = inv_anorm * INV_S16;
                                float jx = jx_raw * sc_j, jy = jy_raw * sc_j, jz = jz_raw * sc_j;
                                float fs = push_i * rsqrtf(jx * jx + jy * jy + jz * jz + sh_jsat2);
                                fx_n = jx * fs;
                                fy_n = jy * fs;
                                fz_n = jz * fs;
                            }
#endif
                        }
                    }
#if PLASTIC
                    float p_lc = sh_lam_c, om_lc = 1.0f - p_lc;
                    float sc_q = p_lc * s_trace_i * inv_anorm;
                    float p_le = sh_lam_e, om_le = 1.0f - p_le;
                    #pragma unroll
                    for (int r = 0; r < EDGES_PER_T; ++r) {
                        float eh = (r < EH_REGS) ? eh_r[r] : sh_tmp_pool[(r - EH_REGS) * BLOCK_THREADS + tid];
                        float cx = om_lc * cx_r[r] + sc_q * eh;
                        float cy = om_le * cy_r[r] + p_le * cx;
                        cx_r[r] = cx;
                        cy_r[r] = cy;
                    }
#endif
#if !FROZEN_FLUID
                    if (lane2 == 0 && (fx_n != 0.0f || fy_n != 0.0f || fz_n != 0.0f || fd_n != 0.0f)) {
                        int ps = (sh_g * n_src + p_dim + i) * 3;
                        p2g_force_cell(
                            __ldg(&pos_src_u[ps + 0]), __ldg(&pos_src_u[ps + 1]), __ldg(&pos_src_u[ps + 2]),
                            fx_n, fy_n, fz_n, fd_n,
                            sh_fc_x, sh_fc_y, sh_fc_z, sh_fc_d
                        );
                    }
#endif
                }
            }

            // --- Step A2 (128t): 4 motor neurons + causal flux & closed-box P2G force/drag ---
            if (tid < a_dim * 32) {
                int am_i = tid >> 5;
                int ni = n_mid + am_i;
                int l32 = tid & 31;
                float vx_m = sh_vel_x[ni], vy_m = sh_vel_y[ni], vz_m = sh_vel_z[ni];
                float sc_m = rsqrtf(vx_m * vx_m + vy_m * vy_m + vz_m * vz_m + sh_vsat2) * (sh_calpha * INV_S16);
                short4 u4 = __ldg(&syn_u4_aL[sh_g * (a_dim * 32) + tid]);
                float ks = __ldg(&k_syn_aL[b * (a_dim * 32) + tid]);
                float dot_a = (vx_m * (float)u4.x + vy_m * (float)u4.y + vz_m * (float)u4.z) * sc_m;
                float md = dot_a;
                for (int ow = 16; ow > 0; ow >>= 1) md = fmaxf(md, __shfl_xor_sync(0xffffffffu, md, ow));
                float e_r = __expf(dot_a - md);
                float eh = e_r * sh_h[cur][(int)u4.w];
                float ke = ks * e_r;
                float a2m = ke * ke;
                float wke_m = ks * sh_mw[tid] * eh;
                float srm = wke_m;
#if !FROZEN_FLUID
                float jxm = wke_m * (float)u4.x, jym = wke_m * (float)u4.y, jzm = wke_m * (float)u4.z;
#endif
                for (int ow = 16; ow > 0; ow >>= 1) {
                    a2m += __shfl_xor_sync(0xffffffffu, a2m, ow);
                    srm += __shfl_xor_sync(0xffffffffu, srm, ow);
#if !FROZEN_FLUID
                    jxm += __shfl_xor_sync(0xffffffffu, jxm, ow);
                    jym += __shfl_xor_sync(0xffffffffu, jym, ow);
                    jzm += __shfl_xor_sync(0xffffffffu, jzm, ow);
#endif
                }
                float inv_m = rsqrtf(fmaxf(a2m, 1e-12f));
                float p_lu = sh_lam_u;
                float um = (1.0f - p_lu) * sh_u[ni] + p_lu * (srm * inv_m);
                float thm = sh_theta[ni];
                float uem = um + thm;
                float tum = tanhf(uem);
                float hpm = fmaxf(tum, 0.0f);
                float hbm = sh_hbar[ni];
                if (l32 == 0) {
                    sh_u[ni] = um;
                    sh_theta[ni] = (1.0f - sh_lam_th) * thm + sh_eta_th * (sh_h_target - hpm);
                    float p_lhb = sh_lam_hb;
                    sh_hbar[ni] = (1.0f - p_lhb) * hbm + p_lhb * hpm;
                    sh_h[nxt][p_dim + ni] = hpm;
                    sh_u_eff_m[am_i] = uem;
#if !FROZEN_FLUID
                    float hnm = fmaxf(-tum, 0.0f);
                    float cf_p = sh_cfpos, cf_n = sh_cfneg;
                    float push_m = (cf_p > 0.0f ? cf_p * hpm : 0.0f) + (cf_n > 0.0f ? cf_n * hnm : 0.0f);
                    float damp_m = (cf_p < 0.0f ? -cf_p * hpm : 0.0f) + (cf_n < 0.0f ? -cf_n * hnm : 0.0f);
                    if (push_m > 0.0f || damp_m > 0.0f) {
                        float sc_j = inv_m * INV_S16;
                        float jx = jxm * sc_j, jy = jym * sc_j, jz = jzm * sc_j;
                        float fs = push_m * rsqrtf(jx * jx + jy * jy + jz * jz + sh_jsat2);
                        int ps = (sh_g * n_src + p_dim + ni) * 3;
                        p2g_force_cell(
                            __ldg(&pos_src_u[ps + 0]), __ldg(&pos_src_u[ps + 1]), __ldg(&pos_src_u[ps + 2]),
                            jx * fs, jy * fs, jz * fs, damp_m,
                            sh_fc_x, sh_fc_y, sh_fc_z, sh_fc_d
                        );
                    }
#endif
                }
#if PLASTIC
                float p_lc = sh_lam_c, p_le = sh_lam_e;
                float cx = (1.0f - p_lc) * sh_mcx[tid] + (p_lc * (hpm - hbm) * inv_m) * eh;
                float cy = (1.0f - p_le) * sh_mcy[tid] + p_le * cx;
                sh_mcx[tid] = cx;
                sh_mcy[tid] = cy;
#endif
            }
            __syncthreads();

#if !FROZEN_FLUID
            // --- Step B: Closed-Box Semi-Lagrangian Velocity Advection + Body Force + Drag + P Bleed ---
            {
                float om_nu = 1.0f - sh_nu;
                float ma = sh_ma;
                for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
                    int ix = c >> 6, iy = (c >> 3) & 7, iz = c & 7;
                    float xc = ((float)ix + 0.5f) * 0.125f;
                    float yc = ((float)iy + 0.5f) * 0.125f;
                    float zc = ((float)iz + 0.5f) * 0.125f;

                    float vx_out = 0.0f;
                    if (ix >= 1) {
                        float ux = sh_vx[c];
                        float uy = 0.25f * (get_vy(sh_vy, ix - 1, iy, iz)     + get_vy(sh_vy, ix, iy, iz)
                                          + get_vy(sh_vy, ix - 1, iy + 1, iz) + get_vy(sh_vy, ix, iy + 1, iz));
                        float uz = 0.25f * (get_vz(sh_vz, ix - 1, iy, iz)     + get_vz(sh_vz, ix, iy, iz)
                                          + get_vz(sh_vz, ix - 1, iy, iz + 1) + get_vz(sh_vz, ix, iy, iz + 1));
                        float avx = sample_vx(
                            sh_vx,
                            fminf(1.0f, fmaxf(0.0f, (float)ix * 0.125f - ma * ux)),
                            fminf(1.0f, fmaxf(0.0f, yc - ma * uy)),
                            fminf(1.0f, fmaxf(0.0f, zc - ma * uz))
                        );
                        int c_xm = mac_idx(ix - 1, iy, iz);
                        float fx_f = 0.5f * (sh_fc_x[c_xm] + sh_fc_x[c]);
                        float dx_f = 0.5f * (sh_fc_d[c_xm] + sh_fc_d[c]);
                        vx_out = om_nu * __expf(-dx_f) * avx + fx_f;
                    }
                    sh_tmp_x[c] = vx_out;

                    float vy_out = 0.0f;
                    if (iy >= 1) {
                        float ux = 0.25f * (get_vx(sh_vx, ix, iy - 1, iz) + get_vx(sh_vx, ix + 1, iy - 1, iz)
                                          + get_vx(sh_vx, ix, iy, iz)     + get_vx(sh_vx, ix + 1, iy, iz));
                        float uy = sh_vy[c];
                        float uz = 0.25f * (get_vz(sh_vz, ix, iy - 1, iz)     + get_vz(sh_vz, ix, iy, iz)
                                          + get_vz(sh_vz, ix, iy - 1, iz + 1) + get_vz(sh_vz, ix, iy, iz + 1));
                        float avy = sample_vy(
                            sh_vy,
                            fminf(1.0f, fmaxf(0.0f, xc - ma * ux)),
                            fminf(1.0f, fmaxf(0.0f, (float)iy * 0.125f - ma * uy)),
                            fminf(1.0f, fmaxf(0.0f, zc - ma * uz))
                        );
                        int c_ym = mac_idx(ix, iy - 1, iz);
                        float fy_f = 0.5f * (sh_fc_y[c_ym] + sh_fc_y[c]);
                        float dy_f = 0.5f * (sh_fc_d[c_ym] + sh_fc_d[c]);
                        vy_out = om_nu * __expf(-dy_f) * avy + fy_f;
                    }
                    sh_tmp_y[c] = vy_out;

                    float vz_out = 0.0f;
                    if (iz >= 1) {
                        float ux = 0.25f * (get_vx(sh_vx, ix, iy, iz - 1) + get_vx(sh_vx, ix + 1, iy, iz - 1)
                                          + get_vx(sh_vx, ix, iy, iz)     + get_vx(sh_vx, ix + 1, iy, iz));
                        float uy = 0.25f * (get_vy(sh_vy, ix, iy, iz - 1) + get_vy(sh_vy, ix, iy + 1, iz - 1)
                                          + get_vy(sh_vy, ix, iy, iz)     + get_vy(sh_vy, ix, iy + 1, iz));
                        float uz = sh_vz[c];
                        float avz = sample_vz(
                            sh_vz,
                            fminf(1.0f, fmaxf(0.0f, xc - ma * ux)),
                            fminf(1.0f, fmaxf(0.0f, yc - ma * uy)),
                            fminf(1.0f, fmaxf(0.0f, (float)iz * 0.125f - ma * uz))
                        );
                        int c_zm = mac_idx(ix, iy, iz - 1);
                        float fz_f = 0.5f * (sh_fc_z[c_zm] + sh_fc_z[c]);
                        float dz_f = 0.5f * (sh_fc_d[c_zm] + sh_fc_d[c]);
                        vz_out = om_nu * __expf(-dz_f) * avz + fz_f;
                    }
                    sh_tmp_z[c] = vz_out;

                    sh_p_grid[c] = (1.0f - sh_gp) * sh_p_grid[c];
                }
                __syncthreads();
            }

            // --- Step C+D: Symmetric 6-Walled Closed-Box Spectral Solver (DST-I normal, DCT-II tangential & p) ---
            {
                // 1) z_fwd (f==2 vz uses DST-I; others use DCT-II)
                if (tid < 256) {
                    int f = tid >> 6;
                    int line = tid & 63;
                    int base = line << 3;
                    const float* src_ptr = (f == 0) ? sh_tmp_x : ((f == 1) ? sh_tmp_y : ((f == 2) ? sh_tmp_z : sh_p_grid));
                    float*       dst_ptr = (f == 0) ? sh_vx    : ((f == 1) ? sh_vy    : ((f == 2) ? sh_vz    : sh_p_grid));
                    float r[8];
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) r[t] = src_ptr[base | t];
                    if (f == 2) {
                        r[0] = 0.0f;
                        dst1_sym(r);
                    } else {
                        dct2_fwd(r);
                    }
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) dst_ptr[base | t] = r[t];
                }
                __syncthreads();

                // 2) y_fwd (f==1 vy uses DST-I; others use DCT-II)
                if (tid < 256) {
                    int f = tid >> 6;
                    int line = tid & 63;
                    int base = ((line >> 3) << 6) | (line & 7);
                    float* ptr = (f == 0) ? sh_vx : ((f == 1) ? sh_vy : ((f == 2) ? sh_vz : sh_p_grid));
                    float r[8];
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) r[t] = ptr[base | (t << 3)];
                    if (f == 1) {
                        r[0] = 0.0f;
                        dst1_sym(r);
                    } else {
                        dct2_fwd(r);
                    }
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) ptr[base | (t << 3)] = r[t];
                }
                __syncthreads();

                // 3) x_fwd + implicit viscosity (f==0 vx uses DST-I; f==1,2,3 use DCT-II; all velocity modes have lambda > 0)
                if (tid < 256) {
                    int f = tid >> 6;
                    int line = tid & 63;
                    int ky = line >> 3, kz = line & 7;
                    float mv = sh_mv;
                    float* ptr = (f == 0) ? sh_vx : ((f == 1) ? sh_vy : ((f == 2) ? sh_vz : sh_p_grid));
                    float r[8];
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) r[t] = ptr[(t << 6) | line];

                    if (f == 0) {
                        r[0] = 0.0f;
                        dst1_sym(r);
                        float lyz = c_lam_N[ky] + c_lam_N[kz];
                        #pragma unroll
                        for (int m = 1; m < 8; ++m) {
                            r[m] = __fdividef(r[m], 1.0f + mv * (c_lam_D[m - 1] + lyz));
                        }
                    } else if (f == 1) {
                        if (ky == 0) {
                            #pragma unroll
                            for (int m = 0; m < 8; ++m) r[m] = 0.0f;
                        } else {
                            dct2_fwd(r);
                            float lyz = c_lam_D[ky - 1] + c_lam_N[kz];
                            #pragma unroll
                            for (int m = 0; m < 8; ++m) {
                                r[m] = __fdividef(r[m], 1.0f + mv * (c_lam_N[m] + lyz));
                            }
                        }
                    } else if (f == 2) {
                        if (kz == 0) {
                            #pragma unroll
                            for (int m = 0; m < 8; ++m) r[m] = 0.0f;
                        } else {
                            dct2_fwd(r);
                            float lyz = c_lam_N[ky] + c_lam_D[kz - 1];
                            #pragma unroll
                            for (int m = 0; m < 8; ++m) {
                                r[m] = __fdividef(r[m], 1.0f + mv * (c_lam_N[m] + lyz));
                            }
                        }
                    } else {
                        dct2_fwd(r);
                        if (line == 0) sh_p_dc = r[0];
                    }
                    #pragma unroll
                    for (int m = 0; m < 8; ++m) ptr[(m << 6) | line] = r[m];
                }
                __syncthreads();

                // 4) Spectral Divergence + Helmholtz -> sh_tmp_x
                for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
                    int kx = c >> 6, ky = (c >> 3) & 7, kz = c & 7;
                    float dv = (kx >= 1 ? c_dx_eig[kx - 1] * sh_vx[c] : 0.0f)
                             + (ky >= 1 ? c_dx_eig[ky - 1] * sh_vy[c] : 0.0f)
                             + (kz >= 1 ? c_dx_eig[kz - 1] * sh_vz[c] : 0.0f);

                    float ap = sh_p_grid[c];
                    float cs = sh_cs;
                    float q_h;
                    if (c == 0) {
                        q_h = (cs <= 1.0f) ? ap : 0.0f;
                    } else {
                        float lam = c_lam_N[kx] + c_lam_N[ky] + c_lam_N[kz];
                        if (cs <= 1.0f) {
                            q_h = __fdividef(ap - cs * dv, 1.0f + (cs * cs) * lam);
                        } else {
                            float inv_cs = __fdividef(1.0f, cs);
                            q_h = __fdividef(ap * inv_cs - dv, inv_cs * inv_cs + lam);
                        }
                    }
                    sh_tmp_x[c] = q_h;
                }
                __syncthreads();

                // 5) Spectral Grad + x_inv
                if (tid < 256) {
                    int f = tid >> 6;
                    int line = tid & 63;
                    int ky = line >> 3, kz = line & 7;
                    float cs = sh_cs;
                    float gsc = (cs <= 1.0f) ? cs : 1.0f;
                    float* ptr = (f == 0) ? sh_vx : ((f == 1) ? sh_vy : ((f == 2) ? sh_vz : sh_p_grid));
                    float r[8];

                    if (f == 0) {
                        r[0] = 0.0f;
                        #pragma unroll
                        for (int m = 1; m < 8; ++m) {
                            int idx = (m << 6) | line;
                            r[m] = ptr[idx] + gsc * c_dx_eig[m - 1] * sh_tmp_x[idx];
                        }
                        dst1_sym(r);
                    } else if (f == 1) {
                        if (ky == 0) {
                            #pragma unroll
                            for (int m = 0; m < 8; ++m) r[m] = 0.0f;
                        } else {
                            float gky = gsc * c_dx_eig[ky - 1];
                            #pragma unroll
                            for (int m = 0; m < 8; ++m) {
                                int idx = (m << 6) | line;
                                r[m] = ptr[idx] + gky * sh_tmp_x[idx];
                            }
                            dct2_inv(r);
                        }
                    } else if (f == 2) {
                        if (kz == 0) {
                            #pragma unroll
                            for (int m = 0; m < 8; ++m) r[m] = 0.0f;
                        } else {
                            float gkz = gsc * c_dx_eig[kz - 1];
                            #pragma unroll
                            for (int m = 0; m < 8; ++m) {
                                int idx = (m << 6) | line;
                                r[m] = ptr[idx] + gkz * sh_tmp_x[idx];
                            }
                            dct2_inv(r);
                        }
                    } else {
                        if (cs <= 1.0f) {
                            #pragma unroll
                            for (int m = 0; m < 8; ++m) r[m] = sh_tmp_x[(m << 6) | line];
                        } else {
                            float inv_cs = __fdividef(1.0f, cs);
                            #pragma unroll
                            for (int m = 0; m < 8; ++m) r[m] = sh_tmp_x[(m << 6) | line] * inv_cs;
                            if (line == 0) r[0] = sh_p_dc;
                        }
                        dct2_inv(r);
                    }
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) ptr[(t << 6) | line] = r[t];
                }
                __syncthreads();

                // 6) y_inv (f==1 vy uses DST-I + wall zero at iy=0; others use DCT-II)
                if (tid < 256) {
                    int f = tid >> 6, line = tid & 63;
                    int base = ((line >> 3) << 6) | (line & 7);
                    float* ptr = (f == 0) ? sh_vx : ((f == 1) ? sh_vy : ((f == 2) ? sh_vz : sh_p_grid));
                    float r[8];
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) r[t] = ptr[base | (t << 3)];
                    if (f == 1) {
                        r[0] = 0.0f;
                        dst1_sym(r);
                        r[0] = 0.0f;
                    } else {
                        dct2_inv(r);
                        if ((f == 0 && (line >> 3) == 0) || (f == 2 && (line & 7) == 0)) {
                            #pragma unroll
                            for (int t = 0; t < 8; ++t) r[t] = 0.0f;
                        }
                    }
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) ptr[base | (t << 3)] = r[t];
                }
                __syncthreads();

                // 7) z_inv (f==2 vz uses DST-I + wall zero at iz=0; others use DCT-II)
                if (tid < 256) {
                    int f = tid >> 6, line = tid & 63;
                    int base = line << 3;
                    float* ptr = (f == 0) ? sh_vx : ((f == 1) ? sh_vy : ((f == 2) ? sh_vz : sh_p_grid));
                    float r[8];
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) r[t] = ptr[base | t];
                    if (f == 2) {
                        r[0] = 0.0f;
                        dst1_sym(r);
                        r[0] = 0.0f;
                    } else {
                        dct2_inv(r);
                        if ((f == 0 && (line >> 3) == 0) || (f == 1 && (line & 7) == 0)) {
                            #pragma unroll
                            for (int t = 0; t < 8; ++t) r[t] = 0.0f;
                        }
                    }
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) ptr[base | t] = r[t];
                }
                __syncthreads();
            }
#endif

            // --- Step E (384t): Closed-Box Trilinear G2P Velocity Sampling + Clear sh_fc ---
            {
#if COLLECT_DIAG
                float dvx = 0.0f;
                float dvn = 0.0f;
#endif
                if (tid < n_tis) {
                    int ps = (sh_g * n_src + p_dim + tid) * 3;
                    float px = __ldg(&pos_src_u[ps + 0]);
                    float py = __ldg(&pos_src_u[ps + 1]);
                    float pz = __ldg(&pos_src_u[ps + 2]);
                    float px_c = fminf(0.9375f, fmaxf(0.0625f, px));
                    float py_c = fminf(0.9375f, fmaxf(0.0625f, py));
                    float pz_c = fminf(0.9375f, fmaxf(0.0625f, pz));
                    float vxn = sample_vx(sh_vx, px_c, py, pz);
                    float vyn = sample_vy(sh_vy, px, py_c, pz);
                    float vzn = sample_vz(sh_vz, px, py, pz_c);
                    sh_vel_x[tid] = vxn;
                    sh_vel_y[tid] = vyn;
                    sh_vel_z[tid] = vzn;
#if COLLECT_DIAG
                    dvx = vxn;
                    dvn = sqrtf(vxn * vxn + vyn * vyn + vzn * vzn);
#endif
                }
#if !FROZEN_FLUID
                for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
                    sh_fc_x[c] = 0.0f;
                    sh_fc_y[c] = 0.0f;
                    sh_fc_z[c] = 0.0f;
                    sh_fc_d[c] = 0.0f;
                }
#endif
#if COLLECT_DIAG
                for (int off_w = 16; off_w > 0; off_w >>= 1) {
                    dvx += __shfl_down_sync(0xffffffffu, dvx, off_w);
                    dvn += __shfl_down_sync(0xffffffffu, dvn, off_w);
                }
                if ((tid & 31) == 0) {
                    sh_wred[nxt][tid >> 5] = dvx;
                    sh_wred2[nxt][tid >> 5] = dvn;
                }
#endif
            }

            __syncthreads();
            cur = nxt;

#if COLLECT_DIAG
            if (tid == 0) {
                float svx = 0.0f, svn = 0.0f;
                int n_warps = BLOCK_THREADS >> 5;
                for (int w = 0; w < n_warps; ++w) {
                    svx += sh_wred[cur][w];
                    svn += sh_wred2[cur][w];
                }
                float inv_n = 1.0f / (float)n_tis;
                sh_acc_vx += (double)(svx * inv_n);
                sh_acc_vn += (double)(svn * inv_n);
            }
#endif

            if (tau == sh_dticks - 1) {
                if (tid == 0) {
                    int ww = sh_ww;
                    int rdy = (int)rdy_unit[k * b_unit + ww];
                    int best_a = 0;
                    float best_v = sh_u_eff_m[0];
                    int pos_cnt = (best_v > 0.0f) ? 1 : 0;
                    for (int a = 1; a < a_dim; ++a) {
                        float val = sh_u_eff_m[a];
                        if (val > 0.0f) ++pos_cnt;
                        if (val > best_v) {
                            best_v = val;
                            best_a = a;
                        }
                    }
                    int hit = (rdy && (best_a == tgt_unit[k * b_unit + ww])) ? 1 : 0;
                    float r_env = rdy ? (hit ? r_hit : r_miss) : r_off;
                    sh_r_sum += r_env;
                    if (score_mask && score_mask[k]) sh_score_sum += r_env;
                    if (rdy) {
                        if (best_v <= 0.0f) ++sh_dead_sum;
                        sh_act_sum += pos_cnt;
                    }
                    if (rec_rew) rec_rew[k * B + b] = r_env;
                    if (rec_cm) rec_cm[k * B + b] = (unsigned char)(rdy ? 1 : 0);
                    if (rec_ht) rec_ht[k * B + b] = (unsigned char)hit;
                    sh_delta = 0.0f;
                    if (PLASTIC && rdy) {
                        float r_eff = shuf_mode ? shuf_r[k * B + b] : r_env;
                        sh_delta = r_eff - sh_r_bar;
                        float p_lr = sh_lam_r;
                        sh_r_bar = (1.0f - p_lr) * sh_r_bar + p_lr * r_eff;
                    }
                }
#if PLASTIC
                __syncthreads();
                float dl = sh_delta;
                if (dl != 0.0f) {
#if COLLECT_DIAG
                    float local_mw = 0.0f;
#endif
                    if (tid < n_mid * 2) {
                        int i = tid >> 1;
                        float vx = sh_vel_x[i], vy = sh_vel_y[i], vz = sh_vel_z[i];
                        float v2 = vx * vx + vy * vy + vz * vz;
                        float p_bfpl = sh_bfpl;
                        float g_flow = (1.0f - p_bfpl) + p_bfpl * (sqrtf(v2) * rsqrtf(v2 + sh_vsatpl2));
                        float ew_eff = sh_eta_w * g_flow;
                        float p_ws = sh_w_scale;
                        int b_eb = sh_b_ebase;
                        #pragma unroll
                        for (int r = 0; r < EDGES_PER_T; ++r) {
                            int bi = b_eb + r * BLOCK_THREADS + tid;
                            float d_rew = dl * cy_r[r];
                            float exp_g = __expf(-(ew_eff * fabsf(d_rew)));
                            float sgn = (d_rew > 0.0f) ? 1.0f : ((d_rew < 0.0f) ? -1.0f : 0.0f);
                            float2 wk = wk_mL[bi];
                            float w_new = wk.x * exp_g + p_ws * sgn * (1.0f - exp_g);
                            wk.x = w_new;
                            wk_mL[bi] = wk;
#if COLLECT_DIAG
                            local_mw = fmaxf(local_mw, fabsf(w_new));
#endif
                        }
                    }
                    if (tid < a_dim * 32) {
                        int ni = n_mid + (tid >> 5);
                        float vx = sh_vel_x[ni], vy = sh_vel_y[ni], vz = sh_vel_z[ni];
                        float v2 = vx * vx + vy * vy + vz * vz;
                        float p_bfpl = sh_bfpl;
                        float g_flow = (1.0f - p_bfpl) + p_bfpl * (sqrtf(v2) * rsqrtf(v2 + sh_vsatpl2));
                        float ew_eff = sh_eta_w * g_flow;
                        float d_rew = dl * sh_mcy[tid];
                        float exp_g = __expf(-(ew_eff * fabsf(d_rew)));
                        float sgn = (d_rew > 0.0f) ? 1.0f : ((d_rew < 0.0f) ? -1.0f : 0.0f);
                        float w_new = sh_mw[tid] * exp_g + sh_w_scale * sgn * (1.0f - exp_g);
                        sh_mw[tid] = w_new;
#if COLLECT_DIAG
                        local_mw = fmaxf(local_mw, fabsf(w_new));
#endif
                    }
#if COLLECT_DIAG
                    for (int off_w = 16; off_w > 0; off_w >>= 1) {
                        local_mw = fmaxf(local_mw, __shfl_down_sync(0xffffffffu, local_mw, off_w));
                    }
                    if ((tid & 31) == 0) sh_wmax[tid >> 5] = local_mw;
                    __syncthreads();
                    if (tid == 0) {
                        int n_warps = BLOCK_THREADS >> 5;
                        float mw = sh_max_w_blk;
                        for (int w = 0; w < n_warps; ++w) mw = fmaxf(mw, sh_wmax[w]);
                        sh_max_w_blk = mw;
                    }
#endif
                }
#endif
            }
        }
    }

#if PLASTIC
    if (tid < n_mid * 2) {
        int b_eb = sh_b_ebase;
        #pragma unroll
        for (int r = 0; r < EDGES_PER_T; ++r) {
            ce_mL[b_eb + r * BLOCK_THREADS + tid] = make_float2(cx_r[r], cy_r[r]);
        }
    }
    if (tid < a_dim * 32) {
        int ai = b * (a_dim * 32) + tid;
        W_aL[ai] = sh_mw[tid];
        ce_aL[ai] = make_float2(sh_mcx[tid], sh_mcy[tid]);
    }
#endif
    if (tid < n_tis) {
        int bt = b * n_tis + tid;
        int psf = (sh_g * n_src + p_dim + tid) * 3;
        g_u[bt] = sh_u[tid];
        g_h[bt] = sh_h[cur][p_dim + tid];
        g_theta[bt] = sh_theta[tid];
        g_hbar[bt] = sh_hbar[tid];
        g_p[bt] = sample_p(sh_p_grid, pos_src_u[psf + 0], pos_src_u[psf + 1], pos_src_u[psf + 2]);
        g_vel_x[bt] = sh_vel_x[tid];
        g_vel_y[bt] = sh_vel_y[tid];
        g_vel_z[bt] = sh_vel_z[tid];
    }
    for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
        int bg = b * MAC_CELLS + c;
        int ix = c >> 6, iy = (c >> 3) & 7, iz = c & 7;
        g_grid_p[bg] = sh_p_grid[c];
        g_grid_vx[bg] = (ix >= 1) ? sh_vx[c] : 0.0f;
        g_grid_vy[bg] = (iy >= 1) ? sh_vy[c] : 0.0f;
        g_grid_vz[bg] = (iz >= 1) ? sh_vz[c] : 0.0f;
    }
    if (tid == 0) {
        g_r_bar[b] = sh_r_bar;
        g_reward_sum[b] = sh_r_sum;
        g_score_sum[b] = sh_score_sum;
        g_dead_cnt[b] += (float)sh_dead_sum;
        g_act_cnt[b] += (float)sh_act_sum;
#if COLLECT_DIAG
        if (diag_acc) {
            diag_acc[b * 2 + 0] += (float)sh_acc_vx;
            diag_acc[b * 2 + 1] += (float)sh_acc_vn;
        }
        if (diag_max_w) diag_max_w[b] = sh_max_w_blk;
#endif
    }
    #undef sh_tmp_x
    #undef sh_tmp_y
    #undef sh_tmp_z
}
"""
    return body.replace("__SPECTRAL_CONSTS__", spec_consts)


_V4_CUDA_TEMPLATE = _build_v4_cuda_source()


def _get_v4_kernel(
    *,
    plastic: bool,
    collect_diag: bool,
    frozen_fluid: bool,
    device: torch.device,
) -> tuple[ctypes.CDLL, ctypes.c_void_p, dict[str, int]]:
    dev_idx = 0 if device.index is None else int(device.index)
    props = torch.cuda.get_device_properties(dev_idx)
    maj, min_ = int(props.major), int(props.minor)
    pl = int(bool(plastic))
    dg = int(bool(collect_diag))
    fr = int(bool(frozen_fluid))
    key = (maj, min_, pl, dg, fr)
    nvrtc, nvcuda, nvrtc_name = _init_nvrtc()
    nvcuda.cuFuncSetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    nvcuda.cuFuncSetAttribute.restype = ctypes.c_int
    nvcuda.cuFuncGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_void_p]
    nvcuda.cuFuncGetAttribute.restype = ctypes.c_int
    if key in _V4_KERNEL_CACHE:
        _, fn, attrs = _V4_KERNEL_CACHE[key]
        return nvcuda, fn, attrs

    src = (
        _V4_CUDA_TEMPLATE.replace("__PLASTIC__", str(pl))
        .replace("__DIAG__", str(dg))
        .replace("__FROZEN__", str(fr))
    )
    cuda_ver = str(torch.version.cuda or "unknown")
    digest = hashlib.sha256(
        f"ns_mac_v4_box|{nvrtc_name}|{cuda_ver}|sm_{maj}{min_}|pl={pl}|dg={dg}|fr={fr}|{src}".encode("utf-8")
    ).hexdigest()[:32]
    cache_dir = Path(tempfile.gettempdir()) / "agi_nvrtc_cache"
    raw_bytes: bytes | None = None
    for ext in (".cubin", ".ptx"):
        cpath = cache_dir / f"ns_mac_v4_{digest}{ext}"
        if cpath.is_file():
            raw_bytes = cpath.read_bytes()
            break

    if not raw_bytes:
        prog = ctypes.c_void_p()
        assert nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode("utf-8"), b"ns_mac_v4_box.cu", 0, None, None) == 0
        opts = (ctypes.c_char_p * 1)(f"--gpu-architecture=sm_{maj}{min_}".encode("utf-8"))
        rc_comp = nvrtc.nvrtcCompileProgram(prog, 1, opts)
        ext = ".cubin"
        if rc_comp == 0:
            sz = ctypes.c_size_t()
            if nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(sz)) == 0 and sz.value > 0:
                buf = ctypes.create_string_buffer(sz.value)
                assert nvrtc.nvrtcGetCUBIN(prog, ctypes.cast(buf, ctypes.c_void_p)) == 0
                raw_bytes = buf.raw
        if not raw_bytes:
            ext = ".ptx"
            nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
            prog = ctypes.c_void_p()
            assert nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode("utf-8"), b"ns_mac_v4_box.cu", 0, None, None) == 0
            opts_p = (ctypes.c_char_p * 1)(f"--gpu-architecture=compute_{maj}{min_}".encode("utf-8"))
            if nvrtc.nvrtcCompileProgram(prog, 1, opts_p) != 0:
                lsz = ctypes.c_size_t()
                nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(lsz))
                lbuf = ctypes.create_string_buffer(max(1, lsz.value))
                nvrtc.nvrtcGetProgramLog(prog, ctypes.cast(lbuf, ctypes.c_void_p))
                nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
                raise RuntimeError(f"NVRTC compile failed:\n{lbuf.value.decode('utf-8', errors='replace')}")
            sz = ctypes.c_size_t()
            assert nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(sz)) == 0
            buf = ctypes.create_string_buffer(sz.value)
            assert nvrtc.nvrtcGetPTX(prog, ctypes.cast(buf, ctypes.c_void_p)) == 0
            raw_bytes = buf.raw
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
        cache_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".tmp_nsmv4_{digest}_", dir=str(cache_dir))
        with os.fdopen(fd, "wb") as f:
            f.write(raw_bytes)
        os.replace(tmp_name, cache_dir / f"ns_mac_v4_{digest}{ext}")

    img = ctypes.create_string_buffer(raw_bytes, len(raw_bytes))
    mod, fn = ctypes.c_void_p(), ctypes.c_void_p()
    assert nvcuda.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(img, ctypes.c_void_p)) == 0
    assert nvcuda.cuModuleGetFunction(ctypes.byref(fn), mod, b"mac_v4_box_chunk") == 0

    shm, loc, regs = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    assert nvcuda.cuFuncGetAttribute(ctypes.byref(shm), 1, fn) == 0
    assert nvcuda.cuFuncGetAttribute(ctypes.byref(loc), 3, fn) == 0
    assert nvcuda.cuFuncGetAttribute(ctypes.byref(regs), 4, fn) == 0
    assert nvcuda.cuFuncSetAttribute(fn, 9, 100) == 0
    nvcuda.cuOccupancyMaxActiveBlocksPerMultiprocessor.argtypes = [
        ctypes.POINTER(ctypes.c_int), ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t
    ]
    nvcuda.cuOccupancyMaxActiveBlocksPerMultiprocessor.restype = ctypes.c_int
    blks_sm = ctypes.c_int()
    assert nvcuda.cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(blks_sm), fn, 384, 0) == 0

    max_optin = int(props.shared_memory_per_block_optin)
    attrs = {
        "shared_bytes": int(shm.value),
        "dyn_shared_bytes": 0,
        "total_shared_bytes": int(shm.value),
        "local_spill_bytes": int(loc.value),
        "num_regs": int(regs.value),
        "block_threads": 384,
        "active_blks_per_sm": int(blks_sm.value),
    }
    assert attrs["local_spill_bytes"] == 0, f"Register spill in V4(pl={pl},dg={dg},fr={fr}): {attrs}"
    assert attrs["total_shared_bytes"] <= max_optin, f"Smem {attrs['total_shared_bytes']} > optin {max_optin}: {attrs}"
    if pl == 1 and dg == 0 and fr == 0:
        assert attrs["total_shared_bytes"] * 2 <= 65536, f"2-block SMEM {attrs['total_shared_bytes']*2} > T4 65536: {attrs}"
        assert attrs["active_blks_per_sm"] >= 2, f"Expected >=2 blocks/SM, got {attrs}"
    _V4_KERNEL_CACHE[key] = (mod, fn, attrs)
    return nvcuda, fn, attrs


@torch.no_grad()
def run_mac_v4_rollout_cuda(
    *,
    b_size: int,
    k_start: int,
    k_end: int,
    plastic: bool,
    omit_sensory: bool,
    frozen_fluid: bool = False,
    r_hit: float,
    r_miss: float,
    r_off: float,
    obs_unit: torch.Tensor,
    tgt_unit: torch.Tensor,
    rdy_unit: torch.Tensor,
    score_mask: torch.Tensor | None,
    shuffled_rewards: torch.Tensor | None,
    state_bufs: dict[str, Any],
    param_bufs: dict[str, Any],
    rec_rew: torch.Tensor | None = None,
    rec_cm: torch.Tensor | None = None,
    rec_ht: torch.Tensor | None = None,
    diag_acc: torch.Tensor | None = None,
    diag_max_w: torch.Tensor | None = None,
    chunk_trials: int = 1200,
) -> None:
    dev = state_bufs["h"].device
    b_unit = int(obs_unit.shape[1])
    n_mid = int(param_bufs["n_mid"])
    assert n_mid == 192
    n_tis = int(param_bufs["n_tis"])
    n_src = int(param_bufs["n_src"])
    p_dim = int(param_bufs["port_dim"])
    a_dim = int(param_bufs["action_dim"])

    collect_diag = (diag_acc is not None) or (diag_max_w is not None)
    nvcuda, fn, _ = _get_v4_kernel(
        plastic=plastic, collect_diag=collect_diag, frozen_fluid=frozen_fluid, device=dev
    )

    d_ticks_t = param_bufs["d_ticks"].to(device=dev, dtype=torch.int32).reshape(b_size).contiguous()
    obs_c = obs_unit.contiguous()
    tgt_c = tgt_unit.to(torch.int32).contiguous()
    rdy_c = rdy_unit.to(torch.uint8).contiguous()
    mask_ptr = score_mask.to(torch.uint8).contiguous().data_ptr() if score_mask is not None else 0
    pos_src_c = param_bufs["pos_src_u"].contiguous()
    shuf_ptr = shuffled_rewards.contiguous().data_ptr() if shuffled_rewards is not None else 0
    shuf_mode = 1 if shuffled_rewards is not None else 0
    rec_rew_ptr = rec_rew.data_ptr() if rec_rew is not None else 0
    rec_cm_ptr = rec_cm.data_ptr() if rec_cm is not None else 0
    rec_ht_ptr = rec_ht.data_ptr() if rec_ht is not None else 0
    diag_acc_ptr = diag_acc.contiguous().data_ptr() if diag_acc is not None else 0
    diag_mw_ptr = diag_max_w.contiguous().data_ptr() if diag_max_w is not None else 0

    stream = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
    if sys.platform != "win32":
        eff_chunk = max(1, min(int(chunk_trials), int(k_end) - int(k_start)))
    else:
        d_mean_est = max(1.0, float(d_ticks_t.to(torch.float32).mean().item()))
        d_max_est = max(1, int(d_ticks_t.max().item()))
        wddm_by_total = max(1, int(8_000_000 // max(1, int(b_size * d_mean_est))))
        wddm_by_single = max(1, int(80_000 // d_max_est))
        eff_chunk = max(1, min(int(chunk_trials), wddm_by_total, wddm_by_single))

    for ks in range(int(k_start), int(k_end), eff_chunk):
        ke = min(int(k_end), ks + eff_chunk)
        c_args: list[Any] = [
            ctypes.c_int(ks),
            ctypes.c_int(ke),
            ctypes.c_int(b_size),
            ctypes.c_int(n_mid),
            ctypes.c_int(n_tis),
            ctypes.c_int(n_src),
            ctypes.c_int(p_dim),
            ctypes.c_int(a_dim),
            ctypes.c_void_p(d_ticks_t.data_ptr()),
            ctypes.c_int(int(omit_sensory)),
            ctypes.c_int(shuf_mode),
            ctypes.c_float(float(r_hit)),
            ctypes.c_float(float(r_miss)),
            ctypes.c_float(float(r_off)),
            ctypes.c_void_p(obs_c.data_ptr()),
            ctypes.c_void_p(tgt_c.data_ptr()),
            ctypes.c_void_p(rdy_c.data_ptr()),
            ctypes.c_void_p(mask_ptr),
            ctypes.c_int(b_unit),
            ctypes.c_void_p(shuf_ptr),
            ctypes.c_void_p(param_bufs["geom_id_b"].data_ptr()),
            ctypes.c_void_p(pos_src_c.data_ptr()),
            ctypes.c_void_p(param_bufs["syn_u4_mL"].data_ptr()),
            ctypes.c_void_p(state_bufs["wk_mL"].data_ptr()),
            ctypes.c_void_p(param_bufs["syn_u4_aL"].data_ptr()),
            ctypes.c_void_p(param_bufs["k_syn_aL"].data_ptr()),
            ctypes.c_void_p(param_bufs["lam_u_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["lam_c_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["lam_e_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["eta_w_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["w_scale_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["lam_hb_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["h_target_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["eta_th_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["lam_th_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["lam_r_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["nu_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["gamma_p_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["c_s_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["mu_visc_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["mu_adv_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["c_f_pos_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["c_f_neg_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["j_sat_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["c_alpha_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["v_sat_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["v_sat_pl_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["beta_flow_pl_b"].data_ptr()),
            ctypes.c_void_p(state_bufs["ce_mL"].data_ptr()),
            ctypes.c_void_p(state_bufs["W_aL"].data_ptr()),
            ctypes.c_void_p(state_bufs["ce_aL"].data_ptr()),
            ctypes.c_void_p(state_bufs["u"].data_ptr()),
            ctypes.c_void_p(state_bufs["h"].data_ptr()),
            ctypes.c_void_p(state_bufs["theta"].data_ptr()),
            ctypes.c_void_p(state_bufs["h_bar"].data_ptr()),
            ctypes.c_void_p(state_bufs["p"].data_ptr()),
            ctypes.c_void_p(state_bufs["vel_x"].data_ptr()),
            ctypes.c_void_p(state_bufs["vel_y"].data_ptr()),
            ctypes.c_void_p(state_bufs["vel_z"].data_ptr()),
            ctypes.c_void_p(state_bufs["grid_p"].data_ptr()),
            ctypes.c_void_p(state_bufs["grid_vx"].data_ptr()),
            ctypes.c_void_p(state_bufs["grid_vy"].data_ptr()),
            ctypes.c_void_p(state_bufs["grid_vz"].data_ptr()),
            ctypes.c_void_p(state_bufs["r_bar"].data_ptr()),
            ctypes.c_void_p(state_bufs["reward_sum"].data_ptr()),
            ctypes.c_void_p(state_bufs["score_sum"].data_ptr()),
            ctypes.c_void_p(state_bufs["dead_cnt"].data_ptr()),
            ctypes.c_void_p(state_bufs["act_cnt"].data_ptr()),
            ctypes.c_void_p(rec_rew_ptr),
            ctypes.c_void_p(rec_cm_ptr),
            ctypes.c_void_p(rec_ht_ptr),
            ctypes.c_void_p(diag_acc_ptr),
            ctypes.c_void_p(diag_mw_ptr),
        ]
        kparams = (ctypes.c_void_p * len(c_args))(*(ctypes.addressof(a) for a in c_args))
        rc = nvcuda.cuLaunchKernel(
            fn, b_size, 1, 1, 384, 1, 1, 0, stream, kparams, None
        )
        assert rc == 0, f"cuLaunchKernel failed with code {rc}"


# ---------------------------------------------------------------------------
# Pure-FP32 PyTorch Closed-Box Reference (parity & divergence/vorticity checks)
# ---------------------------------------------------------------------------

def _torch_sample_box_face(
    field: torch.Tensor,  # (B, 8, 8, 8), face[axis == 0] == 0, padded 0 at boundary 8
    x: torch.Tensor,
    y: torch.Tensor,
    z: torch.Tensor,
    axis: str,
) -> torch.Tensor:
    b = field.shape[0]
    b_idx = torch.arange(b, device=field.device)[:, None]
    z_zero = torch.zeros((b, 1, 8, 8), dtype=field.dtype, device=field.device)

    def _clamped_center(coord: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s = torch.clamp(coord * 8.0 - 0.5, 0.0, 7.0)
        i0 = torch.clamp(torch.floor(s).to(torch.long), 0, 6)
        return i0, i0 + 1, s - i0.to(torch.float32)

    def _clamped_face(coord: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s = torch.clamp(coord * 8.0, 0.0, 8.0)
        i0 = torch.clamp(torch.floor(s).to(torch.long), 0, 7)
        return i0, i0 + 1, s - i0.to(torch.float32)

    if axis == "x":
        i0, i1, tx = _clamped_face(x)
        j0, j1, ty = _clamped_center(y)
        k0, k1, tz = _clamped_center(z)
        pad = torch.cat([z_zero, field[:, 1:, :, :], z_zero], dim=1)
    elif axis == "y":
        i0, i1, tx = _clamped_center(x)
        j0, j1, ty = _clamped_face(y)
        k0, k1, tz = _clamped_center(z)
        zy = torch.zeros((b, 8, 1, 8), dtype=field.dtype, device=field.device)
        pad = torch.cat([zy, field[:, :, 1:, :], zy], dim=2)
    elif axis == "z":
        i0, i1, tx = _clamped_center(x)
        j0, j1, ty = _clamped_center(y)
        k0, k1, tz = _clamped_face(z)
        zz = torch.zeros((b, 8, 8, 1), dtype=field.dtype, device=field.device)
        pad = torch.cat([zz, field[:, :, :, 1:], zz], dim=3)
    else:
        raise ValueError(f"Unknown face axis {axis!r}")

    wx0, wy0, wz0 = 1.0 - tx, 1.0 - ty, 1.0 - tz
    v00 = wz0 * pad[b_idx, i0, j0, k0] + tz * pad[b_idx, i0, j0, k1]
    v01 = wz0 * pad[b_idx, i0, j1, k0] + tz * pad[b_idx, i0, j1, k1]
    v10 = wz0 * pad[b_idx, i1, j0, k0] + tz * pad[b_idx, i1, j0, k1]
    v11 = wz0 * pad[b_idx, i1, j1, k0] + tz * pad[b_idx, i1, j1, k1]
    return wx0 * (wy0 * v00 + ty * v01) + tx * (wy0 * v10 + ty * v11)


def _torch_sample_box_p(field: torch.Tensor, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    b = field.shape[0]
    b_idx = torch.arange(b, device=field.device)[:, None]
    sx = torch.clamp(x * 8.0 - 0.5, 0.0, 7.0)
    sy = torch.clamp(y * 8.0 - 0.5, 0.0, 7.0)
    sz = torch.clamp(z * 8.0 - 0.5, 0.0, 7.0)
    i0 = torch.clamp(torch.floor(sx).to(torch.long), 0, 6); tx = sx - i0.to(torch.float32); i1 = i0 + 1
    j0 = torch.clamp(torch.floor(sy).to(torch.long), 0, 6); ty = sy - j0.to(torch.float32); j1 = j0 + 1
    k0 = torch.clamp(torch.floor(sz).to(torch.long), 0, 6); tz = sz - k0.to(torch.float32); k1 = k0 + 1
    wx0, wy0, wz0 = 1.0 - tx, 1.0 - ty, 1.0 - tz
    v00 = wz0 * field[b_idx, i0, j0, k0] + tz * field[b_idx, i0, j0, k1]
    v01 = wz0 * field[b_idx, i0, j1, k0] + tz * field[b_idx, i0, j1, k1]
    v10 = wz0 * field[b_idx, i1, j0, k0] + tz * field[b_idx, i1, j0, k1]
    v11 = wz0 * field[b_idx, i1, j1, k0] + tz * field[b_idx, i1, j1, k1]
    return wx0 * (wy0 * v00 + ty * v01) + tx * (wy0 * v10 + ty * v11)


def mac_v4_step_torch(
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
    gamma_p: torch.Tensor,
    c_s: torch.Tensor,
    mu_visc: torch.Tensor,
    mu_adv: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dev = p_grid.device
    b = int(p_grid.shape[0])
    q_dct2 = torch.from_numpy(v2._SPEC_NP["q_dct2"]).to(dev)
    q_dst1 = torch.from_numpy(v2._SPEC_NP["q_dst1"]).to(dev)
    lam_n = torch.from_numpy(v2._SPEC_NP["lam_n"]).to(dev)
    lam_d = torch.from_numpy(v2._SPEC_NP["lam_d"]).to(dev)
    dx_eig = torch.from_numpy(v2._SPEC_NP["dx_eig"]).to(dev)

    gx = torch.arange(8, dtype=torch.float32, device=dev)
    xc_3d = ((gx + 0.5) * 0.125)[:, None, None].expand(8, 8, 8).reshape(1, 512)
    yc_3d = ((gx + 0.5) * 0.125)[None, :, None].expand(8, 8, 8).reshape(1, 512)
    zc_3d = ((gx + 0.5) * 0.125)[None, None, :].expand(8, 8, 8).reshape(1, 512)
    xf_3d = (gx * 0.125)[:, None, None].expand(8, 8, 8).reshape(1, 512)
    yf_3d = (gx * 0.125)[None, :, None].expand(8, 8, 8).reshape(1, 512)
    zf_3d = (gx * 0.125)[None, None, :].expand(8, 8, 8).reshape(1, 512)

    ma = mu_adv[:, None]
    om_nu = (1.0 - nu)[:, None, None, None]

    vx_pad = torch.cat([vx, torch.zeros((b, 1, 8, 8), dtype=vx.dtype, device=dev)], dim=1)
    vy_pad = torch.cat([vy, torch.zeros((b, 8, 1, 8), dtype=vy.dtype, device=dev)], dim=2)
    vz_pad = torch.cat([vz, torch.zeros((b, 8, 8, 1), dtype=vz.dtype, device=dev)], dim=3)

    # vx faces ix=1..7
    uy_at_x = 0.25 * (vy_pad[:, :-1, :-1, :] + vy_pad[:, 1:, :-1, :] + vy_pad[:, :-1, 1:, :] + vy_pad[:, 1:, 1:, :])
    uz_at_x = 0.25 * (vz_pad[:, :-1, :, :-1] + vz_pad[:, 1:, :, :-1] + vz_pad[:, :-1, :, 1:] + vz_pad[:, 1:, :, 1:])
    adv_vx_int = _torch_sample_box_face(
        vx,
        torch.clamp(xf_3d[:, 64:] - ma * vx[:, 1:].reshape(b, 448), 0.0, 1.0),
        torch.clamp(yc_3d[:, 64:] - ma * uy_at_x.reshape(b, 448), 0.0, 1.0),
        torch.clamp(zc_3d[:, 64:] - ma * uz_at_x.reshape(b, 448), 0.0, 1.0),
        "x",
    ).reshape(b, 7, 8, 8)
    fx_int = 0.5 * (fc_x[:, :-1] + fc_x[:, 1:])
    dx_int = 0.5 * (fc_d[:, :-1] + fc_d[:, 1:])
    adv_vx = torch.cat([torch.zeros((b, 1, 8, 8), dtype=vx.dtype, device=dev), om_nu * torch.exp(-dx_int) * adv_vx_int + fx_int], dim=1)

    # vy faces iy=1..7
    ux_at_y = 0.25 * (vx_pad[:, :-1, :-1, :] + vx_pad[:, 1:, :-1, :] + vx_pad[:, :-1, 1:, :] + vx_pad[:, 1:, 1:, :])
    uz_at_y = 0.25 * (vz_pad[:, :, :-1, :-1] + vz_pad[:, :, 1:, :-1] + vz_pad[:, :, :-1, 1:] + vz_pad[:, :, 1:, 1:])
    adv_vy_int = _torch_sample_box_face(
        vy,
        torch.clamp(xc_3d.reshape(1, 8, 8, 8)[:, :, 1:, :].reshape(1, 448) - ma * ux_at_y.reshape(b, 448), 0.0, 1.0),
        torch.clamp(yf_3d.reshape(1, 8, 8, 8)[:, :, 1:, :].reshape(1, 448) - ma * vy[:, :, 1:].reshape(b, 448), 0.0, 1.0),
        torch.clamp(zc_3d.reshape(1, 8, 8, 8)[:, :, 1:, :].reshape(1, 448) - ma * uz_at_y.reshape(b, 448), 0.0, 1.0),
        "y",
    ).reshape(b, 8, 7, 8)
    fy_int = 0.5 * (fc_y[:, :, :-1] + fc_y[:, :, 1:])
    dy_int = 0.5 * (fc_d[:, :, :-1] + fc_d[:, :, 1:])
    adv_vy = torch.cat([torch.zeros((b, 8, 1, 8), dtype=vy.dtype, device=dev), om_nu * torch.exp(-dy_int) * adv_vy_int + fy_int], dim=2)

    # vz faces iz=1..7
    ux_at_z = 0.25 * (vx_pad[:, :-1, :, :-1] + vx_pad[:, 1:, :, :-1] + vx_pad[:, :-1, :, 1:] + vx_pad[:, 1:, :, 1:])
    uy_at_z = 0.25 * (vy_pad[:, :, :-1, :-1] + vy_pad[:, :, 1:, :-1] + vy_pad[:, :, :-1, 1:] + vy_pad[:, :, 1:, 1:])
    adv_vz_int = _torch_sample_box_face(
        vz,
        torch.clamp(xc_3d.reshape(1, 8, 8, 8)[:, :, :, 1:].reshape(1, 448) - ma * ux_at_z.reshape(b, 448), 0.0, 1.0),
        torch.clamp(yc_3d.reshape(1, 8, 8, 8)[:, :, :, 1:].reshape(1, 448) - ma * uy_at_z.reshape(b, 448), 0.0, 1.0),
        torch.clamp(zf_3d.reshape(1, 8, 8, 8)[:, :, :, 1:].reshape(1, 448) - ma * vz[:, :, :, 1:].reshape(b, 448), 0.0, 1.0),
        "z",
    ).reshape(b, 8, 8, 7)
    fz_int = 0.5 * (fc_z[:, :, :, :-1] + fc_z[:, :, :, 1:])
    dz_int = 0.5 * (fc_d[:, :, :, :-1] + fc_d[:, :, :, 1:])
    adv_vz = torch.cat([torch.zeros((b, 8, 8, 1), dtype=vz.dtype, device=dev), om_nu * torch.exp(-dz_int) * adv_vz_int + fz_int], dim=3)

    # 3-Axis closed-box spectral transforms
    mv = mu_visc[:, None, None, None]
    lam_vx = lam_d[None, :, None, None] + lam_n[None, None, :, None] + lam_n[None, None, None, :]
    lam_vy = lam_n[None, :, None, None] + lam_d[None, None, :, None] + lam_n[None, None, None, :]
    lam_vz = lam_n[None, :, None, None] + lam_n[None, None, :, None] + lam_d[None, None, None, :]
    lam_3d = lam_n[None, :, None, None] + lam_n[None, None, :, None] + lam_n[None, None, None, :]

    def _dct_xyz(a: torch.Tensor) -> torch.Tensor:
        return torch.einsum("mi,nj,pk,bijk->bmnp", q_dct2, q_dct2, q_dct2, a)

    def _idct_xyz(a: torch.Tensor) -> torch.Tensor:
        return torch.einsum("mi,nj,pk,bmnp->bijk", q_dct2, q_dct2, q_dct2, a)

    vx_h_int = torch.einsum("mi,nj,pk,bijk->bmnp", q_dst1, q_dct2, q_dct2, adv_vx[:, 1:]) / (1.0 + mv * lam_vx)
    vy_h_int = torch.einsum("mi,nj,pk,bijk->bmnp", q_dct2, q_dst1, q_dct2, adv_vy[:, :, 1:]) / (1.0 + mv * lam_vy)
    vz_h_int = torch.einsum("mi,nj,pk,bijk->bmnp", q_dct2, q_dct2, q_dst1, adv_vz[:, :, :, 1:]) / (1.0 + mv * lam_vz)

    p_star = (1.0 - gamma_p[:, None, None, None]) * p_grid
    p_hat = _dct_xyz(p_star)
    p_dc = p_hat[:, 0, 0, 0].clone()

    d_hat = torch.zeros_like(p_hat)
    d_hat[:, 1:, :, :] = d_hat[:, 1:, :, :] + dx_eig[None, :, None, None] * vx_h_int
    d_hat[:, :, 1:, :] = d_hat[:, :, 1:, :] + dx_eig[None, None, :, None] * vy_h_int
    d_hat[:, :, :, 1:] = d_hat[:, :, :, 1:] + dx_eig[None, None, None, :] * vz_h_int

    cs4 = c_s[:, None, None, None]
    is_dc = torch.zeros((1, 8, 8, 8), dtype=torch.bool, device=dev)
    is_dc[0, 0, 0, 0] = True
    is_sm = cs4 <= 1.0
    inv_cs = 1.0 / cs4.clamp_min(1e-30)

    q_hat = torch.where(
        is_sm,
        (p_hat - cs4 * d_hat) / (1.0 + (cs4 * cs4) * lam_3d),
        (p_hat * inv_cs - d_hat) / (inv_cs * inv_cs + lam_3d.clamp_min(1e-12)),
    )
    q_hat = torch.where(is_dc, torch.where(is_sm, p_hat, torch.zeros_like(p_hat)), q_hat)

    gsc = torch.where(is_sm, cs4, torch.ones_like(cs4))
    vx_hn = vx_h_int + gsc * dx_eig[None, :, None, None] * q_hat[:, 1:, :, :]
    vy_hn = vy_h_int + gsc * dx_eig[None, None, :, None] * q_hat[:, :, 1:, :]
    vz_hn = vz_h_int + gsc * dx_eig[None, None, None, :] * q_hat[:, :, :, 1:]

    z_x = torch.zeros((b, 1, 8, 8), dtype=vx.dtype, device=dev)
    z_y = torch.zeros((b, 8, 1, 8), dtype=vy.dtype, device=dev)
    z_z = torch.zeros((b, 8, 8, 1), dtype=vz.dtype, device=dev)
    vx_n = torch.cat([z_x, torch.einsum("mi,nj,pk,bmnp->bijk", q_dst1, q_dct2, q_dct2, vx_hn)], dim=1)
    vy_n = torch.cat([z_y, torch.einsum("mi,nj,pk,bmnp->bijk", q_dct2, q_dst1, q_dct2, vy_hn)], dim=2)
    vz_n = torch.cat([z_z, torch.einsum("mi,nj,pk,bmnp->bijk", q_dct2, q_dct2, q_dst1, vz_hn)], dim=3)

    p_hat_out = torch.where(is_sm, q_hat, q_hat * inv_cs)
    p_hat_out = torch.where(is_dc, torch.where(is_sm, q_hat, p_dc[:, None, None, None]), p_hat_out)
    p_n = _idct_xyz(p_hat_out)
    return p_n, vx_n, vy_n, vz_n


@torch.no_grad()
def run_mac_v4_rollout_torch(
    *,
    b_size: int,
    k_start: int,
    k_end: int,
    plastic: bool,
    omit_sensory: bool,
    frozen_fluid: bool = False,
    r_hit: float,
    r_miss: float,
    r_off: float,
    obs_unit: torch.Tensor,
    tgt_unit: torch.Tensor,
    rdy_unit: torch.Tensor,
    score_mask: torch.Tensor | None,
    shuffled_rewards: torch.Tensor | None,
    state_bufs: dict[str, Any],
    param_bufs: dict[str, Any],
    rec_rew: torch.Tensor | None = None,
    rec_cm: torch.Tensor | None = None,
    rec_ht: torch.Tensor | None = None,
    diag_acc: torch.Tensor | None = None,
    diag_max_w: torch.Tensor | None = None,
    quantize_u_s16: bool = True,
) -> None:
    dev = state_bufs["h"].device
    p_dim = int(param_bufs["port_dim"])
    n_mid = int(param_bufs["n_mid"])
    assert n_mid == 192
    n_tis = int(param_bufs["n_tis"])

    v2.sync_W_T_from_L(state_bufs, param_bufs)

    g_idx = param_bufs["geom_id_b"].long()
    pos_src = param_bufs["pos_src_u"].index_select(0, g_idx)
    pos_tis = pos_src[:, p_dim:, :]

    # Clamped [0, 1]^3 P2G trilinear scatter weights
    px_t, py_t, pz_t = pos_tis[..., 0], pos_tis[..., 1], pos_tis[..., 2]
    sx_p = torch.clamp(px_t * 8.0 - 0.5, 0.0, 7.0)
    sy_p = torch.clamp(py_t * 8.0 - 0.5, 0.0, 7.0)
    sz_p = torch.clamp(pz_t * 8.0 - 0.5, 0.0, 7.0)
    i0_p = torch.clamp(torch.floor(sx_p).to(torch.long), 0, 6); tx_p = sx_p - i0_p.to(torch.float32); i1_p = i0_p + 1
    j0_p = torch.clamp(torch.floor(sy_p).to(torch.long), 0, 6); ty_p = sy_p - j0_p.to(torch.float32); j1_p = j0_p + 1
    k0_p = torch.clamp(torch.floor(sz_p).to(torch.long), 0, 6); tz_p = sz_p - k0_p.to(torch.float32); k1_p = k0_p + 1
    wx0_p, wy0_p, wz0_p = 1.0 - tx_p, 1.0 - ty_p, 1.0 - tz_p

    p2g_idx = torch.stack(
        [
            (i0_p << 6) | (j0_p << 3) | k0_p,
            (i0_p << 6) | (j0_p << 3) | k1_p,
            (i0_p << 6) | (j1_p << 3) | k0_p,
            (i0_p << 6) | (j1_p << 3) | k1_p,
            (i1_p << 6) | (j0_p << 3) | k0_p,
            (i1_p << 6) | (j0_p << 3) | k1_p,
            (i1_p << 6) | (j1_p << 3) | k0_p,
            (i1_p << 6) | (j1_p << 3) | k1_p,
        ],
        dim=-1,
    )
    p2g_w = torch.stack(
        [
            wx0_p * wy0_p * wz0_p,
            wx0_p * wy0_p * tz_p,
            wx0_p * ty_p * wz0_p,
            wx0_p * ty_p * tz_p,
            tx_p * wy0_p * wz0_p,
            tx_p * wy0_p * tz_p,
            tx_p * ty_p * wz0_p,
            tx_p * ty_p * tz_p,
        ],
        dim=-1,
    )

    syn_nb = param_bufs["syn_nb_uT"].index_select(0, g_idx).transpose(1, 2).long()
    k_syn_hat = param_bufs["k_syn_hat_T"].transpose(1, 2)
    b_idx = torch.arange(b_size, device=dev)[:, None, None]
    pos_nb = pos_src[b_idx, syn_nb]

    d_ji = pos_tis[:, :, None, :] - pos_nb  # Pure Euclidean closed-box displacement
    d2_ji = (d_ji * d_ji).sum(dim=-1)
    inv_d_ji = torch.where(d2_ji > 1e-12, torch.rsqrt(d2_ji.clamp_min(1e-12)), 0.0)
    u_ji = d_ji * inv_d_ji[..., None]
    if quantize_u_s16:
        u_ji = torch.round(u_ji.clamp(-1.0, 1.0) * 32767.0) * (1.0 / 32767.0)

    W = state_bufs["W_T"].transpose(1, 2).clone()
    c_mat = state_bufs["ce_mat_T"][..., 0].transpose(1, 2).clone()
    e_mat = state_bufs["ce_mat_T"][..., 1].transpose(1, 2).clone()
    u = state_bufs["u"].clone()
    h = state_bufs["h"].clone()
    theta = state_bufs["theta"].clone()
    h_bar = state_bufs["h_bar"].clone()
    vel = torch.stack([state_bufs["vel_x"], state_bufs["vel_y"], state_bufs["vel_z"]], dim=-1)
    vnorm = torch.sqrt((vel * vel).sum(dim=-1))

    grid_p = state_bufs["grid_p"].reshape(b_size, 8, 8, 8).clone()
    grid_vx = state_bufs["grid_vx"].reshape(b_size, 8, 8, 8).clone()
    grid_vy = state_bufs["grid_vy"].reshape(b_size, 8, 8, 8).clone()
    grid_vz = state_bufs["grid_vz"].reshape(b_size, 8, 8, 8).clone()

    r_bar = state_bufs["r_bar"].clone()
    reward_sum = state_bufs["reward_sum"].clone()
    score_sum = state_bufs["score_sum"].clone()
    dead_cnt = state_bufs["dead_cnt"].clone()
    act_cnt = state_bufs["act_cnt"].clone()

    lam_u = param_bufs["lam_u_b"][:, None]
    lam_c = param_bufs["lam_c_b"][:, None, None]
    lam_e = param_bufs["lam_e_b"][:, None, None]
    eta_w = param_bufs["eta_w_b"][:, None]
    w_scale = param_bufs["w_scale_b"][:, None, None]
    lam_hbar = param_bufs["lam_hb_b"][:, None]
    h_target = param_bufs["h_target_b"][:, None]
    eta_th = param_bufs["eta_th_b"][:, None]
    lam_th = param_bufs["lam_th_b"][:, None]
    lam_r = param_bufs["lam_r_b"]

    nu = param_bufs["nu_b"]
    gamma_p = param_bufs["gamma_p_b"]
    c_s = param_bufs["c_s_b"]
    mu_visc = param_bufs["mu_visc_b"]
    mu_adv = param_bufs["mu_adv_b"]
    cf_pos = param_bufs["c_f_pos_b"][:, None]
    cf_neg = param_bufs["c_f_neg_b"][:, None]
    jsat2 = (param_bufs["j_sat_b"] ** 2)[:, None]
    c_alpha = param_bufs["c_alpha_b"][:, None, None]
    vsat2 = (param_bufs["v_sat_b"] ** 2)[:, None, None]
    vsatpl2 = (param_bufs["v_sat_pl_b"] ** 2)[:, None]
    bfpl = param_bufs["beta_flow_pl_b"][:, None]

    acc_vx = torch.zeros((b_size,), dtype=torch.float32, device=dev)
    acc_vn = torch.zeros((b_size,), dtype=torch.float32, device=dev)
    max_w_v = W.abs().amax(dim=(1, 2)) if diag_max_w is None else diag_max_w.clone()

    d_ticks_t = param_bufs["d_ticks"].to(device=dev, dtype=torch.int32).reshape(b_size)
    max_d = int(d_ticks_t.max().item())
    b_world_idx = torch.arange(b_size, device=dev) % int(obs_unit.shape[1])

    px_c = torch.clamp(px_t, 0.0625, 0.9375)
    py_c = torch.clamp(py_t, 0.0625, 0.9375)
    pz_c = torch.clamp(pz_t, 0.0625, 0.9375)

    for k in range(int(k_start), int(k_end)):
        x_k = torch.zeros((b_size, p_dim), device=dev) if omit_sensory else obs_unit[k, b_world_idx]
        tgt_k = tgt_unit[k, b_world_idx].to(torch.int64)
        rdy_k = rdy_unit[k, b_world_idx].bool()
        sc_m = bool(score_mask[k].item()) if score_mask is not None else False

        for tau in range(max_d):
            active_b = tau < d_ticks_t
            act2 = active_b[:, None]
            act3 = active_b[:, None, None]
            act4 = active_b[:, None, None, None]
            is_commit_b = tau == (d_ticks_t - 1)

            src = torch.cat([x_k, h], dim=1)
            src_nb = src[b_idx, syn_nb]
            vh = vel * torch.rsqrt((vel * vel).sum(dim=-1, keepdim=True) + vsat2)
            dot_a = c_alpha * (vh[:, :, None, :] * u_ji).sum(dim=-1)
            dot_shift = dot_a - dot_a.amax(dim=-1, keepdim=True)
            a_raw = torch.exp(dot_shift)
            a2_sum = ((k_syn_hat * a_raw) ** 2).sum(dim=-1, keepdim=True).clamp_min(1e-12)
            alpha_t = a_raw * torch.rsqrt(a2_sum)
            q_mat = alpha_t * src_nb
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
            theta = torch.where(act2, (1.0 - lam_th) * theta + eta_th * (h_target - hp), theta)

            if plastic:
                c_mat = torch.where(act3, (1.0 - lam_c) * c_mat + lam_c * (s_trace[:, :, None] * q_mat), c_mat)
                e_mat = torch.where(act3, (1.0 - lam_e) * e_mat + lam_e * c_mat, e_mat)

            if not frozen_fluid:
                push = torch.clamp_min(cf_pos, 0.0) * hp + torch.clamp_min(cf_neg, 0.0) * hn
                damp = torch.clamp_min(-cf_pos, 0.0) * hp + torch.clamp_min(-cf_neg, 0.0) * hn
                j_norm_inv = torch.rsqrt((j_vec * j_vec).sum(dim=-1) + jsat2)
                f_neu = j_vec * (push * j_norm_inv)[..., None]

                fc_x = torch.zeros((b_size, 512), dtype=torch.float32, device=dev)
                fc_y = torch.zeros((b_size, 512), dtype=torch.float32, device=dev)
                fc_z = torch.zeros((b_size, 512), dtype=torch.float32, device=dev)
                fc_d = torch.zeros((b_size, 512), dtype=torch.float32, device=dev)
                flat_idx = p2g_idx.reshape(b_size, -1)
                fc_x.scatter_add_(1, flat_idx, (p2g_w * f_neu[..., 0:1]).reshape(b_size, -1))
                fc_y.scatter_add_(1, flat_idx, (p2g_w * f_neu[..., 1:2]).reshape(b_size, -1))
                fc_z.scatter_add_(1, flat_idx, (p2g_w * f_neu[..., 2:3]).reshape(b_size, -1))
                fc_d.scatter_add_(1, flat_idx, (p2g_w * damp[..., None]).reshape(b_size, -1))

                p_n, vx_n, vy_n, vz_n = mac_v4_step_torch(
                    p_grid=grid_p, vx=grid_vx, vy=grid_vy, vz=grid_vz,
                    fc_x=fc_x.reshape(b_size, 8, 8, 8),
                    fc_y=fc_y.reshape(b_size, 8, 8, 8),
                    fc_z=fc_z.reshape(b_size, 8, 8, 8),
                    fc_d=fc_d.reshape(b_size, 8, 8, 8),
                    nu=nu, gamma_p=gamma_p, c_s=c_s, mu_visc=mu_visc, mu_adv=mu_adv,
                )
                grid_p = torch.where(act4, p_n, grid_p)
                grid_vx = torch.where(act4, vx_n, grid_vx)
                grid_vy = torch.where(act4, vy_n, grid_vy)
                grid_vz = torch.where(act4, vz_n, grid_vz)

            vel_new = torch.stack(
                [
                    _torch_sample_box_face(grid_vx, px_c, py_t, pz_t, "x"),
                    _torch_sample_box_face(grid_vy, px_t, py_c, pz_t, "y"),
                    _torch_sample_box_face(grid_vz, px_t, py_t, pz_c, "z"),
                ],
                dim=-1,
            )
            vel = torch.where(act3, vel_new, vel)
            vnorm = torch.sqrt((vel * vel).sum(dim=-1))

            acc_vx = torch.where(active_b, acc_vx + vel[:, :, 0].mean(dim=-1), acc_vx)
            acc_vn = torch.where(active_b, acc_vn + vnorm.mean(dim=-1), acc_vn)

            delta = torch.zeros((b_size,), device=dev)
            if bool(is_commit_b.any().item()):
                m_log = u_eff[:, n_mid:]
                act = torch.argmax(m_log, dim=-1)
                hit = rdy_k & (act == tgt_k)
                r_env = torch.where(rdy_k, torch.where(hit, float(r_hit), float(r_miss)), float(r_off))
                reward_sum = torch.where(is_commit_b, reward_sum + r_env, reward_sum)
                if sc_m:
                    score_sum = torch.where(is_commit_b, score_sum + r_env, score_sum)
                dead_cnt = torch.where(is_commit_b & rdy_k & (m_log.amax(dim=-1) <= 0.0), dead_cnt + 1.0, dead_cnt)
                act_cnt = torch.where(is_commit_b & rdy_k, act_cnt + (m_log > 0.0).float().sum(dim=-1), act_cnt)
                if rec_rew is not None:
                    rec_rew[k] = torch.where(is_commit_b, r_env, rec_rew[k])
                if rec_cm is not None:
                    rec_cm[k] = torch.where(is_commit_b, rdy_k, rec_cm[k])
                if rec_ht is not None:
                    rec_ht[k] = torch.where(is_commit_b, hit, rec_ht[k])
                if plastic:
                    r_eff = shuffled_rewards[k] if shuffled_rewards is not None else r_env
                    commit_rdy = is_commit_b & rdy_k
                    delta = torch.where(commit_rdy, r_eff - r_bar, 0.0)
                    r_bar = torch.where(commit_rdy, (1.0 - lam_r) * r_bar + lam_r * r_eff, r_bar)

            if plastic:
                do_w_b = is_commit_b & (delta != 0.0)
                if bool(do_w_b.any().item()):
                    d_rew = delta[:, None, None] * e_mat
                    g_flow = (1.0 - bfpl) + bfpl * (vnorm * torch.rsqrt(vnorm * vnorm + vsatpl2))
                    ew_eff = eta_w * g_flow
                    gamma = ew_eff[:, :, None] * d_rew.abs()
                    exp_g = torch.exp(-gamma)
                    w_new = W * exp_g + w_scale * torch.sign(d_rew) * (1.0 - exp_g)
                    W = torch.where(do_w_b[:, None, None], w_new, W)
                    max_w_v = torch.where(do_w_b, torch.maximum(max_w_v, W.abs().amax(dim=(1, 2))), max_w_v)

    p_tis = _torch_sample_box_p(grid_p, px_t, py_t, pz_t)
    state_bufs["W_T"].copy_(W.transpose(1, 2))
    state_bufs["ce_mat_T"][..., 0].copy_(c_mat.transpose(1, 2))
    state_bufs["ce_mat_T"][..., 1].copy_(e_mat.transpose(1, 2))
    v2.pack_v2_coalesced_buffers(state_bufs, param_bufs)
    state_bufs["u"].copy_(u)
    state_bufs["h"].copy_(h)
    state_bufs["theta"].copy_(theta)
    state_bufs["h_bar"].copy_(h_bar)
    state_bufs["p"].copy_(p_tis)
    state_bufs["vel_x"].copy_(vel[..., 0])
    state_bufs["vel_y"].copy_(vel[..., 1])
    state_bufs["vel_z"].copy_(vel[..., 2])
    state_bufs["grid_p"].copy_(grid_p.reshape(b_size, 512))
    state_bufs["grid_vx"].copy_(grid_vx.reshape(b_size, 512))
    state_bufs["grid_vy"].copy_(grid_vy.reshape(b_size, 512))
    state_bufs["grid_vz"].copy_(grid_vz.reshape(b_size, 512))
    state_bufs["r_bar"].copy_(r_bar)
    state_bufs["reward_sum"].copy_(reward_sum)
    state_bufs["score_sum"].copy_(score_sum)
    state_bufs["dead_cnt"].copy_(dead_cnt)
    state_bufs["act_cnt"].copy_(act_cnt)
    if diag_acc is not None:
        diag_acc[:, 0] += acc_vx
        diag_acc[:, 1] += acc_vn
    if diag_max_w is not None:
        diag_max_w.copy_(max_w_v)


# ---------------------------------------------------------------------------
# Candidate Eval, Preflight, and Throughput Benchmark
# ---------------------------------------------------------------------------

def _compute_box_vorticity_and_energy(
    gvx: torch.Tensor,  # (..., 8, 8, 8)
    gvy: torch.Tensor,
    gvz: torch.Tensor,
) -> tuple[float, float, float, float, float]:
    """Return `(vx_efrac, vy_efrac, vz_efrac, div_rms, curl_rms)` for closed-box MAC grid."""
    z_x = torch.zeros_like(gvx[..., :1, :, :])
    z_y = torch.zeros_like(gvy[..., :, :1, :])
    z_z = torch.zeros_like(gvz[..., :, :, :1])
    gvx_p = torch.cat([gvx, z_x], dim=-3)
    gvy_p = torch.cat([gvy, z_y], dim=-2)
    gvz_p = torch.cat([gvz, z_z], dim=-1)

    ux_c = 0.5 * (gvx_p[..., :-1, :, :] + gvx_p[..., 1:, :, :])
    uy_c = 0.5 * (gvy_p[..., :, :-1, :] + gvy_p[..., :, 1:, :])
    uz_c = 0.5 * (gvz_p[..., :, :, :-1] + gvz_p[..., :, :, 1:])

    ex = float(ux_c.pow(2).sum().item())
    ey = float(uy_c.pow(2).sum().item())
    ez = float(uz_c.pow(2).sum().item())
    etot = max(1e-30, ex + ey + ez)

    div_g = ((gvx_p[..., 1:, :, :] - gvx_p[..., :-1, :, :])
           + (gvy_p[..., :, 1:, :] - gvy_p[..., :, :-1, :])
           + (gvz_p[..., :, :, 1:] - gvz_p[..., :, :, :-1])) * 8.0
    div_rms = float(div_g.pow(2).mean().sqrt().item())

    # Central-difference vorticity on interior 6x6x6 cell centers (dx = 1/8 => 1/(2*dx) = 4.0)
    dw_dy = (uz_c[..., 1:-1, 2:, 1:-1] - uz_c[..., 1:-1, :-2, 1:-1]) * 4.0
    dv_dz = (uy_c[..., 1:-1, 1:-1, 2:] - uy_c[..., 1:-1, 1:-1, :-2]) * 4.0
    du_dz = (ux_c[..., 1:-1, 1:-1, 2:] - ux_c[..., 1:-1, 1:-1, :-2]) * 4.0
    dw_dx = (uz_c[..., 2:, 1:-1, 1:-1] - uz_c[..., :-2, 1:-1, 1:-1]) * 4.0
    dv_dx = (uy_c[..., 2:, 1:-1, 1:-1] - uy_c[..., :-2, 1:-1, 1:-1]) * 4.0
    du_dy = (ux_c[..., 1:-1, 2:, 1:-1] - ux_c[..., 1:-1, :-2, 1:-1]) * 4.0
    cx = dw_dy - dv_dz
    cy = du_dz - dw_dx
    cz = dv_dx - du_dy
    curl_rms = float((cx * cx + cy * cy + cz * cz).mean().sqrt().item())
    return ex / etot, ey / etot, ez / etot, div_rms, curl_rms


def _compute_spatial_dir_diversity(vel: torch.Tensor) -> float:
    """`1 - mean(cos(v_i, mean(v)))` over neurons (shape `(B, N, 3)` or `(T, B, N, 3)`)."""
    v_mean = vel.mean(dim=-2, keepdim=True)
    v_norm = torch.sqrt((vel * vel).sum(dim=-1)).clamp_min(1e-12)
    vm_norm = torch.sqrt((v_mean * v_mean).sum(dim=-1)).clamp_min(1e-12)
    cos = ((vel * v_mean).sum(dim=-1)) / (v_norm * vm_norm)
    return float((1.0 - cos).mean().item())


def eval_v4_candidates(
    *,
    cand_vecs: torch.Tensor,
    birth_seeds_reps: list[int],
    stream_dev: Any,
    score_mask: torch.Tensor,
    n_mid: int,
    chunk_trials: int,
    max_d_ticks: int,
    device: torch.device,
) -> torch.Tensor:
    n_dev = int(stream_dev.b_unit)
    n_reps = len(birth_seeds_reps)
    c_tot = int(cand_vecs.shape[0])
    scores = torch.full((c_tot,), -1e6, dtype=torch.float32)

    dec = decode_v4_genome(cand_vecs)
    d_cands = dec["d_ticks"]
    d_raw = dec["d_ticks_raw"]
    fin_mask = torch.isfinite(cand_vecs).all(dim=-1)
    for k, v in dec.items():
        if k != "d_ticks":
            fin_mask = fin_mask & torch.isfinite(v)
    valid_mask = fin_mask & (d_raw <= float(max_d_ticks))
    valid_idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
    if valid_idx.numel() == 0:
        return scores

    order_local = torch.argsort(d_cands[valid_idx], descending=True)
    sorted_idx = valid_idx[order_local]
    cand_sorted = cand_vecs[sorted_idx]

    w_per_cand = n_reps * n_dev
    max_cands_launch = max(1, 1024 // w_per_cand)
    k_total = int(stream_dev.total_ticks)
    mask_denom = max(1.0, float(score_mask.to(torch.float32).sum().item()))

    sub_scores: list[torch.Tensor] = []
    v_tot = int(sorted_idx.numel())
    for st in range(0, v_tot, max_cands_launch):
        c_sub = cand_sorted[st : min(v_tot, st + max_cands_launch)]
        k_c = int(c_sub.shape[0])
        b_tot = k_c * w_per_cand
        batched_g = c_sub[:, None, :].expand(k_c, w_per_cand, V4_DIM).reshape(b_tot, V4_DIM).contiguous()
        b_seeds_flat = [int(bs) * 31 + w_idx for _ in range(k_c) for bs in birth_seeds_reps for w_idx in range(n_dev)]
        sb, pb = init_mac_v4_box_batch(
            raw_genomes=batched_g, birth_seeds=b_seeds_flat,
            port_dim=int(stream_dev.port_dim), n_mid=n_mid, action_dim=int(stream_dev.action_dim), device=device,
        )
        run_mac_v4_rollout_cuda(
            b_size=b_tot, k_start=0, k_end=k_total, plastic=True, omit_sensory=False,
            r_hit=stream_dev.r_hit, r_miss=stream_dev.r_miss, r_off=stream_dev.r_off,
            obs_unit=stream_dev.obs_unit, tgt_unit=stream_dev.target_unit, rdy_unit=stream_dev.ready_unit,
            score_mask=score_mask, shuffled_rewards=None, state_bufs=sb, param_bufs=pb, chunk_trials=chunk_trials,
        )
        raw_ret = (sb["score_sum"] / mask_denom).detach().cpu().to(torch.float32)
        safe_ret = torch.nan_to_num(raw_ret, nan=-1e6, posinf=-1e6, neginf=-1e6)
        sub_scores.append(safe_ret.reshape(k_c, w_per_cand).mean(dim=-1))

    scores[sorted_idx] = torch.cat(sub_scores, dim=0)
    return scores


def benchmark_v4_throughput(device: torch.device, *, n_mid: int = 192) -> dict[str, Any]:
    seeds = dynamic_dev_seeds(0, 1, 4)
    stream_b = build_dynamic_dev_stream("mirror_s_long", seeds, split="dev", era_len=1200, device=device)
    score_mask = v2.build_late_score_mask(stream_b.total_ticks, stream_b.world_ref.era_bounds, device=device)
    b_size = 384
    b_seeds = [6017 * 31 + w for _ in range(96) for w in range(4)]

    c0 = make_v4_init_center()
    _ = eval_v4_candidates(
        cand_vecs=c0[None, :].repeat(8, 1), birth_seeds_reps=[6017], stream_dev=stream_b, score_mask=score_mask,
        n_mid=n_mid, chunk_trials=1200, max_d_ticks=96, device=device,
    )
    torch.cuda.synchronize(device)

    g_d72 = c0.clone()
    g_d72[0] = math.log(72.0)
    batched_72 = g_d72[None, None, :].expand(96, 4, V4_DIM).reshape(b_size, V4_DIM).contiguous()
    sb, pb = init_mac_v4_box_batch(
        raw_genomes=batched_72, birth_seeds=b_seeds, port_dim=16, n_mid=n_mid, action_dim=4, device=device
    )
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    run_mac_v4_rollout_cuda(
        b_size=b_size, k_start=0, k_end=3600, plastic=True, omit_sensory=False,
        r_hit=stream_b.r_hit, r_miss=stream_b.r_miss, r_off=stream_b.r_off,
        obs_unit=stream_b.obs_unit, tgt_unit=stream_b.target_unit, rdy_unit=stream_b.ready_unit,
        score_mask=score_mask, shuffled_rewards=None, state_bufs=sb, param_bufs=pb, chunk_trials=1200,
    )
    torch.cuda.synchronize(device)
    sec_72 = time.perf_counter() - t0

    rng = torch.Generator(device="cpu").manual_seed(777)
    cands_i = c0[None, :] + 0.45 * torch.randn((96, V4_DIM), generator=rng, dtype=torch.float32)
    cands_i[0].copy_(c0)
    torch.cuda.synchronize(device)
    t2 = time.perf_counter()
    _ = eval_v4_candidates(
        cand_vecs=cands_i, birth_seeds_reps=[6017], stream_dev=stream_b, score_mask=score_mask,
        n_mid=n_mid, chunk_trials=1200, max_d_ticks=96, device=device,
    )
    torch.cuda.synchronize(device)
    sec_init = time.perf_counter() - t2
    mticks_s = (b_size * 3600 * 72) / max(1e-6, sec_72) / 1e6
    out = {
        "gpu": torch.cuda.get_device_name(0),
        "d72_384_sec": round(sec_72, 3),
        "init96_384_sec": round(sec_init, 3),
        "rollout_Mticks_per_s": round(mticks_s, 3),
    }
    print(f"  [BENCH box] D=72 (384 rollouts): {sec_72:.3f}s ({mticks_s:.3f} M ticks/s) | init-dist (384): {sec_init:.3f}s", flush=True)
    return out


def preflight_verify(device: torch.device, n_mid: int = 192, *, run_bench: bool = True) -> dict[str, Any]:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    gpu_name = torch.cuda.get_device_name(0)
    assert "5070" not in gpu_name, f"Refusing RTX 5070 Ti: {gpu_name}"
    print(f"=== PREFLIGHT V4 ({V4_NAME} 25D 6-Walled Box, GPU={gpu_name}) ===", flush=True)

    props = torch.cuda.get_device_properties(0)
    max_optin = int(props.shared_memory_per_block_optin)

    # 1. Compile all 5 kernel variants & assert 0B spill + T4-compatible 2-block SMEM
    attrs: dict[str, Any] = {}
    for pl_k in (True, False):
        for dg_k in (False, True):
            for fr_k in (False, True):
                if fr_k and (not pl_k or dg_k):
                    continue
                tag = f"v4_pl{int(pl_k)}_dg{int(dg_k)}_fr{int(fr_k)}"
                _, _, ka = _get_v4_kernel(plastic=pl_k, collect_diag=dg_k, frozen_fluid=fr_k, device=device)
                assert ka["local_spill_bytes"] == 0, f"Spill in {tag}: {ka}"
                assert ka["total_shared_bytes"] <= max_optin, f"Smem overflow in {tag}: {ka}"
                attrs[tag] = ka
                print(
                    f"  kernel {tag:16s}: regs={ka['num_regs']:2d}, shm={ka['shared_bytes']:5d}B, spill=0B, blks/SM={ka['active_blks_per_sm']}",
                    flush=True,
                )

    dyn0 = dynamic_dev_seeds(0, 0, 4)
    s_par = build_dynamic_dev_stream("mirror_s_long", dyn0, split="dev", era_len=1200, device=device)
    b_par, k_par = 4, 8
    obs_par = s_par.obs_unit[:k_par, :b_par].contiguous()
    tgt_par = s_par.target_unit[:k_par, :b_par].contiguous()
    rdy_par = s_par.ready_unit[:k_par, :b_par].contiguous()
    mask_par = torch.tensor([0, 0, 1, 1, 0, 1, 0, 1], dtype=torch.uint8, device=device)
    b_seeds = [101, 102, 103, 104]

    def _make_regime_batch(cfp_vals: list[float], cfn_vals: list[float]) -> torch.Tensor:
        c0 = make_v4_init_center()
        r = c0[None, :].repeat(b_par, 1)
        r[:, 0] = torch.tensor([math.log(6.0), math.log(14.0), math.log(9.0), math.log(20.0)], dtype=torch.float32)
        r[:, 13] = torch.tensor([v2._logit(0.05), v2._logit(0.25), v2._logit(0.60), v2._logit(0.15)], dtype=torch.float32)
        r[:, 14] = torch.tensor([v2._logit(0.04), v2._logit(0.15), v2._logit(0.35), v2._logit(0.08)], dtype=torch.float32)
        r[:, 15] = torch.tensor([math.log(0.25), math.log(4.0), math.log(0.85), math.log(50.0)], dtype=torch.float32)
        r[:, 16] = torch.tensor([math.log(0.002), math.log(0.05), math.log(0.8), math.log(8.0)], dtype=torch.float32)
        r[:, 17] = torch.tensor([math.log(0.05), math.log(0.35), math.log(0.02), math.log(0.6)], dtype=torch.float32)
        r[:, 18] = torch.tensor(cfp_vals, dtype=torch.float32)
        r[:, 19] = torch.tensor(cfn_vals, dtype=torch.float32)
        r[:, 20] = torch.tensor([math.log(0.4), math.log(1.5), math.log(0.8), math.log(3.0)], dtype=torch.float32)
        r[:, 21] = torch.tensor([2.5, 0.0, -1.8, 3.5], dtype=torch.float32)
        r[:, 24] = torch.tensor([v2._logit(0.10), v2._logit(0.95), v2._logit(0.50), v2._logit(0.80)], dtype=torch.float32)
        return r

    # 2. CUDA vs PyTorch parity across 3 body-force regimes + wall-normal zeros
    regimes = [
        ("pos_pos", [1.8, 1.8, 1.8, 1.8], [0.9, 0.9, 0.9, 0.9]),
        ("neg_neg", [-1.2, -1.2, -1.2, -1.2], [-0.8, -0.8, -0.8, -0.8]),
        ("mixed",   [1.5, -1.5, 2.2, 0.8], [-1.0, 1.2, -0.6, -1.4]),
    ]
    parity_out: dict[str, Any] = {}
    for rtag, cfp_l, cfn_l in regimes:
        raw_p = _make_regime_batch(cfp_l, cfn_l)
        sb_cu, pb_cu = init_mac_v4_box_batch(raw_genomes=raw_p, birth_seeds=b_seeds, port_dim=16, n_mid=n_mid, action_dim=4, device=device)
        sb_pt, pb_pt = init_mac_v4_box_batch(raw_genomes=raw_p, birth_seeds=b_seeds, port_dim=16, n_mid=n_mid, action_dim=4, device=device)
        rr_cu = torch.zeros((k_par, b_par), dtype=torch.float32, device=device)
        rh_cu = torch.zeros((k_par, b_par), dtype=torch.bool, device=device)
        rr_pt, rh_pt = torch.zeros_like(rr_cu), torch.zeros_like(rh_cu)
        da_cu = torch.zeros((b_par, 2), dtype=torch.float32, device=device)
        da_pt = torch.zeros_like(da_cu)
        dw_cu = sb_cu["W_T"].abs().amax(dim=(1, 2)).contiguous()
        dw_pt = dw_cu.clone()

        for ks_c, ke_c in ((0, 4), (4, 8)):
            run_mac_v4_rollout_cuda(
                b_size=b_par, k_start=ks_c, k_end=ke_c, plastic=True, omit_sensory=False,
                r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
                obs_unit=obs_par, tgt_unit=tgt_par, rdy_unit=rdy_par, score_mask=mask_par, shuffled_rewards=None,
                state_bufs=sb_cu, param_bufs=pb_cu, rec_rew=rr_cu, rec_ht=rh_cu, diag_acc=da_cu, diag_max_w=dw_cu, chunk_trials=4,
            )
            run_mac_v4_rollout_torch(
                b_size=b_par, k_start=ks_c, k_end=ke_c, plastic=True, omit_sensory=False,
                r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
                obs_unit=obs_par, tgt_unit=tgt_par, rdy_unit=rdy_par, score_mask=mask_par, shuffled_rewards=None,
                state_bufs=sb_pt, param_bufs=pb_pt, rec_rew=rr_pt, rec_ht=rh_pt, diag_acc=da_pt, diag_max_w=dw_pt, quantize_u_s16=True,
            )

        v2.sync_W_T_from_L(sb_cu, pb_cu)
        v2.sync_W_T_from_L(sb_pt, pb_pt)
        s_hit = int((rh_cu ^ rh_pt).sum().item())
        s_w = float((sb_cu["W_T"] - sb_pt["W_T"]).abs().max().item())
        s_vel = max(float((sb_cu[vk] - sb_pt[vk]).abs().max().item()) for vk in ("vel_x", "vel_y", "vel_z"))
        s_gp = float((sb_cu["grid_p"] - sb_pt["grid_p"]).abs().max().item())
        s_gv = max(float((sb_cu[vk] - sb_pt[vk]).abs().max().item()) for vk in ("grid_vx", "grid_vy", "grid_vz"))
        s_sc = float((sb_cu["score_sum"] - sb_pt["score_sum"]).abs().max().item())
        s_da = float((da_cu - da_pt).abs().max().item())
        s_dw = float((dw_cu - dw_pt).abs().max().item())

        w_zero = max(
            float(sb_cu["grid_vx"].reshape(b_par, 8, 8, 8)[:, 0].abs().max().item()),
            float(sb_cu["grid_vy"].reshape(b_par, 8, 8, 8)[:, :, 0].abs().max().item()),
            float(sb_cu["grid_vz"].reshape(b_par, 8, 8, 8)[:, :, :, 0].abs().max().item()),
        )
        assert w_zero == 0.0, f"Wall normal face non-zero in {rtag}: {w_zero}"
        assert s_hit == 0 and s_w < 5e-5 and s_vel < 5e-5 and s_gp < 5e-5 and s_gv < 5e-5 and s_sc < 1e-5 and s_da < 5e-4 and s_dw < 5e-5, (
            rtag, s_hit, s_w, s_vel, s_gp, s_gv, s_sc, s_da, s_dw
        )
        parity_out[rtag] = {"hit": s_hit, "w": s_w, "vel": s_vel, "gp": s_gp, "gv": s_gv, "wall_zero": w_zero}
        print(f"  parity [{rtag:7s}]: hit={s_hit}, w={s_w:.2e}, vel={s_vel:.2e}, gp={s_gp:.2e}, gv={s_gv:.2e}, wall0={w_zero:.1e} PASS", flush=True)

    # 3. Double permutation (S + M) equivariance
    rng = torch.Generator(device="cpu").manual_seed(20261207)
    raw_eq = _make_regime_batch([1.5, -1.5, 2.2, 0.8], [-1.0, 1.2, -0.6, -1.4])
    pp = torch.randperm(16, generator=rng).to(device)
    ap = torch.randperm(4, generator=rng).to(device)
    inv_ap = torch.argsort(ap)
    sb_a, pb_a = init_mac_v4_box_batch(raw_genomes=raw_eq, birth_seeds=b_seeds, port_dim=16, n_mid=n_mid, action_dim=4, device=device)
    sb_b, pb_b = permute_mac_v4_state_and_params(sb_a, pb_a, port_perm=pp, action_perm=ap)
    rh_a = torch.zeros((k_par, b_par), dtype=torch.bool, device=device)
    rh_b = torch.zeros_like(rh_a)
    run_mac_v4_rollout_cuda(
        b_size=b_par, k_start=0, k_end=k_par, plastic=True, omit_sensory=False,
        r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
        obs_unit=obs_par, tgt_unit=tgt_par, rdy_unit=rdy_par, score_mask=mask_par, shuffled_rewards=None,
        state_bufs=sb_a, param_bufs=pb_a, rec_ht=rh_a, chunk_trials=8,
    )
    run_mac_v4_rollout_cuda(
        b_size=b_par, k_start=0, k_end=k_par, plastic=True, omit_sensory=False,
        r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
        obs_unit=obs_par[:, :, pp].contiguous(), tgt_unit=inv_ap[tgt_par].contiguous(), rdy_unit=rdy_par, score_mask=mask_par,
        shuffled_rewards=None, state_bufs=sb_b, param_bufs=pb_b, rec_ht=rh_b, chunk_trials=8,
    )
    v2.sync_W_T_from_L(sb_a, pb_a)
    v2.sync_W_T_from_L(sb_b, pb_b)
    tis_p = torch.cat([torch.arange(n_mid, dtype=torch.long, device=device), n_mid + ap], dim=0)
    dp_hit = int((rh_a ^ rh_b).sum().item())
    dp_w = float((sb_a["W_T"][:, :, tis_p] - sb_b["W_T"]).abs().max().item())
    dp_vel = max(float((sb_a[vk][:, tis_p] - sb_b[vk]).abs().max().item()) for vk in ("vel_x", "vel_y", "vel_z"))
    dp_g = max(float((sb_a[gk] - sb_b[gk]).abs().max().item()) for gk in ("grid_p", "grid_vx", "grid_vy", "grid_vz", "score_sum"))
    assert dp_hit == 0 and dp_w < 5e-5 and dp_vel < 5e-5 and dp_g < 5e-5, (dp_hit, dp_w, dp_vel, dp_g)
    print(f"  dual_perm (S+M): hit={dp_hit}, w={dp_w:.2e}, vel={dp_vel:.2e}, grid={dp_g:.2e} PASS", flush=True)

    # 4. Zero-forcing null check
    raw_zero = make_v4_init_center()[None, :].repeat(b_par, 1)
    raw_zero[:, 18] = 0.0
    raw_zero[:, 19] = 0.0
    sb_z, pb_z = init_mac_v4_box_batch(raw_genomes=raw_zero, birth_seeds=b_seeds, port_dim=16, n_mid=n_mid, action_dim=4, device=device)
    run_mac_v4_rollout_cuda(
        b_size=b_par, k_start=0, k_end=k_par, plastic=True, omit_sensory=False,
        r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
        obs_unit=obs_par, tgt_unit=tgt_par, rdy_unit=rdy_par, score_mask=mask_par, shuffled_rewards=None,
        state_bufs=sb_z, param_bufs=pb_z, chunk_trials=8,
    )
    z_max = max(float(sb_z[k].abs().max().item()) for k in ("grid_p", "grid_vx", "grid_vy", "grid_vz", "vel_x", "vel_y", "vel_z"))
    assert z_max == 0.0, f"Zero-forcing leaked non-zero fluid: {z_max}"
    print(f"  zero_forcing_null: max(|grid, vel|) = {z_max:.1e} PASS", flush=True)

    # 5. Live untrained 3D vortex/recirculation stats + 40-tick silent decay
    raw_live = make_v4_init_center()[None, :].repeat(4, 1)
    sb_l, pb_l = init_mac_v4_box_batch(raw_genomes=raw_live, birth_seeds=b_seeds, port_dim=16, n_mid=n_mid, action_dim=4, device=device)
    vxs, vys, vzs, vels = [], [], [], []
    for k_t in range(20):
        run_mac_v4_rollout_cuda(
            b_size=4, k_start=k_t, k_end=k_t + 1, plastic=True, omit_sensory=False,
            r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
            obs_unit=s_par.obs_unit[:20], tgt_unit=s_par.target_unit[:20], rdy_unit=s_par.ready_unit[:20],
            score_mask=None, shuffled_rewards=None, state_bufs=sb_l, param_bufs=pb_l, chunk_trials=1,
        )
        vxs.append(sb_l["grid_vx"].reshape(4, 8, 8, 8).clone())
        vys.append(sb_l["grid_vy"].reshape(4, 8, 8, 8).clone())
        vzs.append(sb_l["grid_vz"].reshape(4, 8, 8, 8).clone())
        vels.append(torch.stack([sb_l["vel_x"], sb_l["vel_y"], sb_l["vel_z"]], dim=-1).clone())

    vx_ef, vy_ef, vz_ef, div_r, curl_r = _compute_box_vorticity_and_energy(
        torch.stack(vxs, 0), torch.stack(vys, 0), torch.stack(vzs, 0)
    )
    sp_div = _compute_spatial_dir_diversity(torch.stack(vels, 0))
    vn_l = torch.sqrt(sb_l["vel_x"] ** 2 + sb_l["vel_y"] ** 2 + sb_l["vel_z"] ** 2)
    pos_x_l = pb_l["pos_src_u"][pb_l["geom_id_b"].long(), 16:, 0]
    vn_front = float(vn_l[pos_x_l < 0.25].mean().item())
    vn_mid = float(vn_l[(pos_x_l >= 0.35) & (pos_x_l <= 0.65)].mean().item())
    vn_mot = float(vn_l[:, n_mid:].mean().item())
    assert vn_front > 1e-4 and vn_mid > 1e-4 and vn_mot > 1e-4 and torch.isfinite(vn_l).all()

    obs_sil = torch.zeros((40, 4, 16), dtype=torch.float32, device=device)
    tgt_sil = s_par.target_unit[:40, :4].contiguous()
    rdy_sil = torch.zeros((40, 4), dtype=torch.uint8, device=device)
    run_mac_v4_rollout_cuda(
        b_size=4, k_start=0, k_end=40, plastic=False, omit_sensory=True,
        r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
        obs_unit=obs_sil, tgt_unit=tgt_sil, rdy_unit=rdy_sil, score_mask=None, shuffled_rewards=None,
        state_bufs=sb_l, param_bufs=pb_l, chunk_trials=40,
    )
    drain_h = float(sb_l["h"].abs().max().item())
    drain_v = float(torch.sqrt(sb_l["vel_x"] ** 2 + sb_l["vel_y"] ** 2 + sb_l["vel_z"] ** 2).max().item())
    drain_p = float(sb_l["grid_p"].abs().max().item())
    assert math.isfinite(drain_h) and math.isfinite(drain_v) and math.isfinite(drain_p)
    print(
        f"  untrained live 3D box: v(front/mid/mot)=({vn_front:.4f}/{vn_mid:.4f}/{vn_mot:.4f}), "
        f"E(x/y/z)=({vx_ef:.3f}/{vy_ef:.3f}/{vz_ef:.3f}), sp_dir_div={sp_div:.4f}, curl_rms={curl_r:.4f}, div_rms={div_r:.4f}\n"
        f"    40-tick silent: max_h={drain_h:.4e}, max_v={drain_v:.4e}, max_p={drain_p:.4e} PASS",
        flush=True,
    )

    bench_res = benchmark_v4_throughput(device, n_mid=n_mid) if run_bench else None
    return {"attrs": attrs, "parity": parity_out, "benchmark": bench_res}


# ---------------------------------------------------------------------------
# Speciated SHADE Training (saves BOTH champ ckpt and resume gen state)
# ---------------------------------------------------------------------------

def apply_v4_shade_selection(
    *,
    pop: torch.Tensor,
    offspring: torch.Tensor,
    phenos: torch.Tensor,
    ema_scores: torch.Tensor,
    p_scores: torch.Tensor,
    o_scores: torch.Tensor,
    f_used: torch.Tensor,
    cr_used: torch.Tensor,
    archive: list[tuple[torch.Tensor, torch.Tensor]],
    mem_f: torch.Tensor,
    mem_cr: torch.Tensor,
    mem_ptr: int,
    compat_thresh: float,
    hof: list[tuple[float, torch.Tensor]],
    gen_idx: int,
    rng: torch.Generator,
    min_sp: int = 6,
    max_sp: int = 12,
) -> tuple[torch.Tensor, list[list[int]], float, list[tuple[torch.Tensor, torch.Tensor]], torch.Tensor, torch.Tensor, int, list[tuple[float, torch.Tensor]]]:
    n_pop, dim = int(pop.shape[0]), int(pop.shape[1])
    succ_f: list[float] = []
    impr_f: list[float] = []
    succ_cr: list[float] = []
    impr_cr: list[float] = []

    for i in range(n_pop):
        ps = float(p_scores[i].item())
        os_v = float(o_scores[i].item())
        prev_ema = float(ema_scores[i].item())
        if os_v >= ps and os_v > -1e5:
            if ps > -1e5:
                archive.append((pop[i].clone(), phenos[i].clone()))
            pop[i] = offspring[i].clone()
            ema_scores[i] = os_v if (ps <= -1e5 or prev_ema <= -1e5) else (0.5 * prev_ema + 0.5 * os_v)
            p_scores[i] = os_v
            if os_v > ps and ps > -1e5:
                gain = os_v - ps
                succ_cr.append(float(cr_used[i].item()))
                impr_cr.append(gain)
                if float(f_used[i].item()) > 0.0:
                    succ_f.append(float(f_used[i].item()))
                    impr_f.append(gain)
        else:
            if ps <= -1e5 or prev_ema <= -1e5:
                ema_scores[i] = ps
            else:
                ema_scores[i] = 0.7 * prev_ema + 0.3 * ps

    max_arch = 2 * n_pop
    if len(archive) > max_arch:
        keep_idx = torch.randperm(len(archive), generator=rng)[:max_arch].tolist()
        archive = [archive[k] for k in keep_idx]

    mem_f, mem_cr, mem_ptr = v2.update_shade_memory(
        mem_f=mem_f, mem_cr=mem_cr, mem_ptr=mem_ptr,
        succ_f=succ_f, impr_f=impr_f, succ_cr=succ_cr, impr_cr=impr_cr,
    )

    if gen_idx % 8 == 0:
        elite_order = torch.argsort(ema_scores, descending=True).tolist()
        valid_elites = [idx for idx in elite_order if float(ema_scores[idx].item()) > -1e5]
        lethal_slots = [idx for idx in range(n_pop) if float(p_scores[idx].item()) <= -1e5]
        if valid_elites:
            for l_i, slot in enumerate(lethal_slots):
                src_e = pop[valid_elites[l_i % min(4, len(valid_elites))]]
                pop[slot] = src_e + 0.15 * torch.randn((dim,), generator=rng, dtype=torch.float32)
                ema_scores[slot] = -1e6

    new_phenos = v4_genome_to_phenotype_vec(pop)
    species, compat_thresh = v2.speciate_population_scaled(
        new_phenos, ema_scores, compat_thresh, min_sp=min_sp, max_sp=max_sp
    )

    g_best = int(torch.argmax(p_scores).item())
    g_best_sc = float(p_scores[g_best].item())
    if g_best_sc > -1e5:
        cand_vec = pop[g_best].clone()
        merged_idx = -1
        for h_i, (_, h_vec) in enumerate(hof):
            if float(torch.norm(cand_vec - h_vec, p=2).item()) <= 1e-4:
                merged_idx = h_i
                break
        if merged_idx >= 0:
            if g_best_sc > hof[merged_idx][0]:
                hof[merged_idx] = (g_best_sc, cand_vec)
        else:
            hof.append((g_best_sc, cand_vec))
        hof.sort(key=lambda x: x[0], reverse=True)
        hof = hof[:16]

    return new_phenos, species, compat_thresh, archive, mem_f, mem_cr, mem_ptr, hof


def train_v4_shade(
    *,
    world_tag: str,
    train_seed: int,
    evo_gens: int,
    n_pop: int,
    n_dev: int,
    n_mid: int,
    chunk_trials: int,
    max_d_ticks: int,
    era_len: int,
    device: torch.device,
    state_out: Path,
) -> tuple[torch.Tensor, dict[str, Any]]:
    center_init = make_v4_init_center()
    rng = torch.Generator(device="cpu").manual_seed(31_000 + int(train_seed) * 131 + 17)
    t_start = time.perf_counter()

    pop = center_init[None, :] + 0.45 * torch.randn((n_pop, V4_DIM), generator=rng, dtype=torch.float32)
    pop[0].copy_(center_init)
    phenos = v4_genome_to_phenotype_vec(pop)

    val_stream = build_dynamic_dev_stream(world_tag, VAL_DEV_SEEDS, split="dev", era_len=era_len, device=device)
    score_mask = v2.build_late_score_mask(val_stream.total_ticks, val_stream.world_ref.era_bounds, device=device)

    seeds_0 = dynamic_dev_seeds(train_seed, 0, n_dev)
    stream_0 = build_dynamic_dev_stream(world_tag, seeds_0, split="dev", era_len=era_len, device=device)
    b_seeds_0 = [6_000 + int(train_seed) * 100]
    scores = eval_v4_candidates(
        cand_vecs=pop, birth_seeds_reps=b_seeds_0, stream_dev=stream_0, score_mask=score_mask,
        n_mid=n_mid, chunk_trials=chunk_trials, max_d_ticks=max_d_ticks, device=device,
    )
    ema_scores = scores.clone()
    p_scores = scores.clone()

    compat_thresh = 1.25 * math.sqrt(float(V4_DIM) / 20.0)
    species, compat_thresh = v2.speciate_population_scaled(phenos, ema_scores, compat_thresh, min_sp=6, max_sp=12)
    archive: list[tuple[torch.Tensor, torch.Tensor]] = []
    mem_f = torch.full((6,), 0.50, dtype=torch.float32)
    mem_cr = torch.full((6,), 0.70, dtype=torch.float32)
    mem_ptr = 0

    best_idx_0 = int(torch.argmax(scores).item())
    hof: list[tuple[float, torch.Tensor]] = [(float(scores[best_idx_0].item()), pop[best_idx_0].clone())]
    dev_trace: list[float] = [round(float(scores[best_idx_0].item()), 4)]
    species_counts: list[int] = [len(species)]
    gen_times: list[float] = []
    start_gen = 1

    if state_out.is_file():
        st = torch.load(state_out, map_location="cpu", weights_only=False)
        if int(st.get("train_seed", -1)) == int(train_seed) and int(st.get("n_pop", -1)) == int(n_pop):
            pop = st["pop"].clone()
            phenos = v4_genome_to_phenotype_vec(pop)
            ema_scores = st["ema_scores"].clone()
            p_scores = st["p_scores"].clone()
            species = st["species"]
            compat_thresh = float(st["compat_thresh"])
            archive = st["archive"]
            mem_f = st["mem_f"].clone()
            mem_cr = st["mem_cr"].clone()
            mem_ptr = int(st["mem_ptr"])
            hof = st["hof"]
            dev_trace = list(st["dev_trace"])
            species_counts = list(st["species_counts"])
            gen_times = list(st["gen_times"])
            rng.set_state(st["rng_state"])
            start_gen = int(st["last_gen"]) + 1
            print(f"\nResumed [{V4_NAME} s{train_seed}] from gen {start_gen - 1}/{evo_gens}", flush=True)

    print(
        f"\n=== V4 SHADE [{V4_NAME} | seed={train_seed}] (gens={evo_gens}, pop={n_pop}, D_dim={V4_DIM}, gpu={torch.cuda.get_device_name(0)}) ===",
        flush=True,
    )

    for gen_idx in range(start_gen, int(evo_gens) + 1):
        tg0 = time.perf_counter()
        offspring, f_used, cr_used = v2.generate_shade_offspring_blocks(
            pop=pop, phenos=phenos, species=species, archive=archive, mem_f=mem_f, mem_cr=mem_cr,
            compat_thresh=compat_thresh, rng=rng, block_slices=V4_BLOCKS,
        )
        w_seeds_g = dynamic_dev_seeds(train_seed, gen_idx, n_dev)
        stream_g = build_dynamic_dev_stream(world_tag, w_seeds_g, split="dev", era_len=era_len, device=device)
        b_seeds_g = [6_000 + int(train_seed) * 100 + gen_idx * 17]
        joint_cands = torch.cat([pop, offspring], dim=0)
        joint_scores = eval_v4_candidates(
            cand_vecs=joint_cands, birth_seeds_reps=b_seeds_g, stream_dev=stream_g, score_mask=score_mask,
            n_mid=n_mid, chunk_trials=chunk_trials, max_d_ticks=max_d_ticks, device=device,
        )
        p_scores = joint_scores[:n_pop]
        o_scores = joint_scores[n_pop:]

        phenos, species, compat_thresh, archive, mem_f, mem_cr, mem_ptr, hof = apply_v4_shade_selection(
            pop=pop, offspring=offspring, phenos=phenos, ema_scores=ema_scores,
            p_scores=p_scores, o_scores=o_scores, f_used=f_used, cr_used=cr_used,
            archive=archive, mem_f=mem_f, mem_cr=mem_cr, mem_ptr=mem_ptr,
            compat_thresh=compat_thresh, hof=hof, gen_idx=gen_idx, rng=rng, min_sp=6, max_sp=12,
        )
        gen_times.append(time.perf_counter() - tg0)
        species_counts.append(len(species))
        g_best_idx = int(torch.argmax(p_scores).item())
        g_best_sc = float(p_scores[g_best_idx].item())

        if gen_idx % 10 == 0 or gen_idx == int(evo_gens):
            dev_trace.append(round(g_best_sc, 4))
            db = decode_v4_genome(pop[g_best_idx])
            print(
                f"  [V4-s{train_seed}] gen={gen_idx:2d}/{evo_gens} ({gen_times[-1]:.2f}s/gen) | late_dyn={g_best_sc:+.4f} "
                f"| sp={len(species):2d} | D={int(db['d_ticks'].item()):2d} | mv={float(db['mu_visc'].item()):.3g} "
                f"| ls={float(db['l_syn'].item()):.2f} | cf=({float(db['c_f_pos'].item()):+.3f},{float(db['c_f_neg'].item()):+.3f})",
                flush=True,
            )
        if gen_idx % 20 == 0 or gen_idx == int(evo_gens):
            state_out.parent.mkdir(parents=True, exist_ok=True)
            tmp_p = state_out.with_suffix(".tmp")
            torch.save(
                {
                    "arm": V4_NAME, "train_seed": int(train_seed), "n_pop": int(n_pop), "last_gen": gen_idx,
                    "pop": pop, "ema_scores": ema_scores, "p_scores": p_scores, "species": species,
                    "compat_thresh": compat_thresh, "archive": archive, "mem_f": mem_f, "mem_cr": mem_cr,
                    "mem_ptr": mem_ptr, "hof": hof, "dev_trace": dev_trace, "species_counts": species_counts,
                    "gen_times": gen_times, "rng_state": rng.get_state(),
                },
                tmp_p,
            )
            os.replace(tmp_p, state_out)

    cand_pool: list[torch.Tensor] = [pop[sp[0]] for sp in species[:8] if float(ema_scores[sp[0]].item()) > -1e5]
    cand_pool.extend(g for _, g in hof[:8])
    if not cand_pool:
        cand_pool.append(pop[int(torch.argmax(p_scores).item())])
    unique_cands: list[torch.Tensor] = []
    for c in cand_pool:
        if all(float(torch.norm(c - u, p=2).item()) > 1e-4 for u in unique_cands):
            unique_cands.append(c)
    cand_stack = torch.stack(unique_cands, dim=0)
    val_b_seeds = [8_000 + int(train_seed) * 100 + r * 101 for r in range(2)]
    val_scores = eval_v4_candidates(
        cand_vecs=cand_stack, birth_seeds_reps=val_b_seeds, stream_dev=val_stream, score_mask=score_mask,
        n_mid=n_mid, chunk_trials=chunk_trials, max_d_ticks=max_d_ticks, device=device,
    )
    win_idx = int(torch.argmax(val_scores).item())
    selected = cand_stack[win_idx].detach().cpu()
    dec_sel = decode_v4_genome(selected)
    t_end = time.perf_counter()

    return selected, {
        "arm": V4_NAME,
        "train_seed": int(train_seed),
        "worker_gpu": torch.cuda.get_device_name(0),
        "train_sec": round(t_end - t_start, 2),
        "mean_sec_per_gen": round(float(np.mean(gen_times)) if gen_times else 0.0, 2),
        "init_best_dyn_dev": round(float(scores[best_idx_0].item()), 5),
        "final_val_dev_score": round(float(val_scores[win_idx].item()), 5),
        "n_val_candidates": len(unique_cands),
        "selected_d_ticks": int(dec_sel["d_ticks"].item()),
        "species_count_range": [int(min(species_counts)), int(max(species_counts))],
        "archive_size": len(archive),
        "dyn_dev_trace": dev_trace,
    }


# ---------------------------------------------------------------------------
# Full Blind Evaluation, Causal Ablations & Closed-Box Flow Structure Diagnostics
# ---------------------------------------------------------------------------

def eval_v4_on_stream(
    *,
    genome: torch.Tensor,
    stream: Any,
    train_seed: int,
    n_mid: int,
    chunk_trials: int,
    n_reps: int,
    device: torch.device,
    plastic: bool = True,
    frozen_fluid: bool = False,
    frozen_fields: dict[str, torch.Tensor] | None = None,
    shuffled_rewards: torch.Tensor | None = None,
) -> tuple[dict[str, Any], list[dict[str, float]], torch.Tensor]:
    n_eval = int(stream.b_unit)
    b_eval = n_eval * n_reps
    k_total = int(stream.total_ticks)
    score_mask = v2.build_late_score_mask(k_total, stream.world_ref.era_bounds, device=device)

    g_batch = genome.to(device=device, dtype=torch.float32)[None, :].expand(b_eval, V4_DIM).contiguous()
    b_seeds = [100_000 + int(train_seed) * 10_000 + r * 1_000 + w_idx for r in range(n_reps) for w_idx in range(n_eval)]

    sb, pb = init_mac_v4_box_batch(
        raw_genomes=g_batch, birth_seeds=b_seeds,
        port_dim=int(stream.port_dim), n_mid=n_mid, action_dim=int(stream.action_dim), device=device,
    )
    if frozen_fluid and frozen_fields is not None:
        for fk in ("grid_p", "grid_vx", "grid_vy", "grid_vz"):
            sb[fk].copy_(frozen_fields[fk].to(device)[None, :].expand(b_eval, MAC_CELLS))

    rec_rew = torch.zeros((k_total, b_eval), dtype=torch.float32, device=device)
    rec_cm = torch.zeros((k_total, b_eval), dtype=torch.bool, device=device)
    rec_ht = torch.zeros((k_total, b_eval), dtype=torch.bool, device=device)

    run_mac_v4_rollout_cuda(
        b_size=b_eval, k_start=0, k_end=k_total, plastic=plastic, omit_sensory=False, frozen_fluid=frozen_fluid,
        r_hit=stream.r_hit, r_miss=stream.r_miss, r_off=stream.r_off,
        obs_unit=stream.obs_unit, tgt_unit=stream.target_unit, rdy_unit=stream.ready_unit,
        score_mask=score_mask, shuffled_rewards=shuffled_rewards, state_bufs=sb, param_bufs=pb,
        rec_rew=rec_rew, rec_cm=rec_cm, rec_ht=rec_ht, chunk_trials=chunk_trials,
    )

    rows = stream.world_ref.compute_per_world_metrics({"reward": rec_rew, "is_commit": rec_cm, "is_hit": rec_ht})
    b0, b1, b2, b3 = stream.world_ref.era_bounds
    era_l = max(1, b1 - b0)
    tail300 = max(1, era_l // 4)
    tail100 = 100
    ht_f = rec_ht.float()
    per_world: list[dict[str, float]] = []
    for wi in range(n_eval):
        rep_idxs = [r * n_eval + wi for r in range(n_reps)]
        row_d = {m: float(np.mean([float(rows[ri][m]) for ri in rep_idxs])) for m in PROBE_METRICS}
        e2_late = float(ht_f[max(b2, b3 - tail100) : b3, rep_idxs].mean().item())
        l3_300 = float(
            np.mean(
                [
                    float(ht_f[max(b0, b1 - tail300) : b1, rep_idxs].mean().item()),
                    float(ht_f[max(b1, b2 - tail300) : b2, rep_idxs].mean().item()),
                    float(ht_f[max(b2, b3 - tail300) : b3, rep_idxs].mean().item()),
                ]
            )
        )
        l3_100 = float(np.mean([row_d["era0_late_acc"], row_d["era1_late_acc"], e2_late]))
        row_d["era2_late_acc"] = e2_late
        row_d["late3_mean_acc_300"] = l3_300
        row_d["late3_mean_acc_100"] = l3_100
        per_world.append(row_d)

    ready_per_world = max(1.0, float(stream.ready_unit.to(torch.float32).sum().item()) / float(n_eval))
    dead_motor = float(sb["dead_cnt"].mean().item()) / ready_per_world
    summary = {m: _summarize_vector([pw[m] for pw in per_world]) for m in (PROBE_METRICS + ("era2_late_acc", "late3_mean_acc_300", "late3_mean_acc_100"))}
    summary["dead_motor_frac"] = round(dead_motor, 5)
    return summary, per_world, rec_rew


def run_reward_offset_audit_v4(
    *,
    genome: torch.Tensor,
    world_tag: str,
    train_seed: int,
    n_mid: int,
    chunk_trials: int,
    device: torch.device,
) -> dict[str, Any]:
    s_00 = build_dynamic_dev_stream(world_tag, EVAL_WORLD_SEEDS, split="eval", reward_offset=0.00, era_len=1200, device=device)
    s_tax = build_dynamic_dev_stream(world_tag, EVAL_WORLD_SEEDS, split="eval", reward_offset=-0.05, era_len=1200, device=device)
    s_p50 = build_dynamic_dev_stream(world_tag, EVAL_WORLD_SEEDS, split="eval", reward_offset=+0.50, era_len=1200, device=device)
    out: dict[str, Any] = {}
    for tag, strm in (("offset_0.00", s_00), ("offset_-0.05", s_tax), ("offset_+0.50", s_p50)):
        sm, _, _ = eval_v4_on_stream(
            genome=genome, stream=strm, train_seed=train_seed,
            n_mid=n_mid, chunk_trials=chunk_trials, n_reps=2, device=device, plastic=True,
        )
        out[tag] = {
            "late3_mean_acc_300": round(float(sm["late3_mean_acc_300"]["mean"]), 5),
            "commit_acc": round(float(sm["commit_acc"]["mean"]), 5),
            "dead_motor_frac": sm["dead_motor_frac"],
        }
    return out


def _sample_window_fields_v4(
    sb: dict[str, Any],
    pb: dict[str, Any],
    val_stream_4: Any,
    score_mask: torch.Tensor,
    k_start: int,
    k_end: int,
) -> dict[str, Any]:
    b_size = int(val_stream_4.b_unit)
    h_s, vel_s, p_s, hb_s = [], [], [], []
    gp_s, gvx_s, gvy_s, gvz_s = [], [], [], []
    for k_t in range(int(k_start), int(k_end)):
        run_mac_v4_rollout_cuda(
            b_size=b_size, k_start=k_t, k_end=k_t + 1, plastic=True, omit_sensory=False,
            r_hit=val_stream_4.r_hit, r_miss=val_stream_4.r_miss, r_off=val_stream_4.r_off,
            obs_unit=val_stream_4.obs_unit, tgt_unit=val_stream_4.target_unit, rdy_unit=val_stream_4.ready_unit,
            score_mask=score_mask, shuffled_rewards=None, state_bufs=sb, param_bufs=pb, chunk_trials=1,
        )
        h_s.append(sb["h"].clone())
        vel_s.append(torch.stack([sb["vel_x"], sb["vel_y"], sb["vel_z"]], dim=-1).clone())
        p_s.append(sb["p"].clone())
        hb_s.append(sb["h_bar"].clone())
        gp_s.append(sb["grid_p"].reshape(b_size, 8, 8, 8).clone())
        gvx_s.append(sb["grid_vx"].reshape(b_size, 8, 8, 8).clone())
        gvy_s.append(sb["grid_vy"].reshape(b_size, 8, 8, 8).clone())
        gvz_s.append(sb["grid_vz"].reshape(b_size, 8, 8, 8).clone())
    vel_t = torch.stack(vel_s, 0)
    return {
        "h": torch.stack(h_s, 0),
        "vel": vel_t,
        "v": torch.sqrt((vel_t * vel_t).sum(dim=-1)),
        "vx": vel_t[..., 0],
        "p": torch.stack(p_s, 0),
        "hb": torch.stack(hb_s, 0),
        "gp": torch.stack(gp_s, 0),
        "gvx": torch.stack(gvx_s, 0),
        "gvy": torch.stack(gvy_s, 0),
        "gvz": torch.stack(gvz_s, 0),
    }


def _vec_shift(v1: torch.Tensor, v0: torch.Tensor) -> tuple[float, float]:
    diff = float((v1 - v0).pow(2).sum().sqrt().item())
    n0 = max(1e-8, float(v0.pow(2).sum().sqrt().item()))
    n1 = max(1e-8, float(v1.pow(2).sum().sqrt().item()))
    cos = float((v1 * v0).sum().item()) / (n0 * n1)
    return round(diff / n0, 5), round(1.0 - max(-1.0, min(1.0, cos)), 6)


def run_depth_and_flow_diagnosis_v4(
    *,
    genome: torch.Tensor,
    val_stream_4: Any,
    n_mid: int,
    chunk_trials: int,
    device: torch.device,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, torch.Tensor]]:
    b_size = int(val_stream_4.b_unit)
    seeds = list(val_stream_4.unit_seeds)
    g_batch = genome.to(device=device, dtype=torch.float32)[None, :].expand(b_size, V4_DIM).contiguous()
    sb, pb = init_mac_v4_box_batch(
        raw_genomes=g_batch, birth_seeds=seeds,
        port_dim=int(val_stream_4.port_dim), n_mid=n_mid, action_dim=int(val_stream_4.action_dim), device=device,
    )
    score_mask = v2.build_late_score_mask(val_stream_4.total_ticks, val_stream_4.world_ref.era_bounds, device=device)
    v2.sync_W_T_from_L(sb, pb)
    W_0 = sb["W_T"].clone()

    run_mac_v4_rollout_cuda(
        b_size=b_size, k_start=0, k_end=1160, plastic=True, omit_sensory=False,
        r_hit=val_stream_4.r_hit, r_miss=val_stream_4.r_miss, r_off=val_stream_4.r_off,
        obs_unit=val_stream_4.obs_unit, tgt_unit=val_stream_4.target_unit, rdy_unit=val_stream_4.ready_unit,
        score_mask=score_mask, shuffled_rewards=None, state_bufs=sb, param_bufs=pb, chunk_trials=chunk_trials,
    )
    w_e0 = _sample_window_fields_v4(sb, pb, val_stream_4, score_mask, 1160, 1200)
    v2.sync_W_T_from_L(sb, pb)
    W_1200 = sb["W_T"].clone()

    run_mac_v4_rollout_cuda(
        b_size=b_size, k_start=1200, k_end=2360, plastic=True, omit_sensory=False,
        r_hit=val_stream_4.r_hit, r_miss=val_stream_4.r_miss, r_off=val_stream_4.r_off,
        obs_unit=val_stream_4.obs_unit, tgt_unit=val_stream_4.target_unit, rdy_unit=val_stream_4.ready_unit,
        score_mask=score_mask, shuffled_rewards=None, state_bufs=sb, param_bufs=pb, chunk_trials=chunk_trials,
    )
    w_e1 = _sample_window_fields_v4(sb, pb, val_stream_4, score_mask, 2360, 2400)
    v2.sync_W_T_from_L(sb, pb)
    W_2400 = sb["W_T"].clone()
    th_2400 = sb["theta"].clone()

    run_mac_v4_rollout_cuda(
        b_size=b_size, k_start=2400, k_end=3560, plastic=True, omit_sensory=False,
        r_hit=val_stream_4.r_hit, r_miss=val_stream_4.r_miss, r_off=val_stream_4.r_off,
        obs_unit=val_stream_4.obs_unit, tgt_unit=val_stream_4.target_unit, rdy_unit=val_stream_4.ready_unit,
        score_mask=score_mask, shuffled_rewards=None, state_bufs=sb, param_bufs=pb, chunk_trials=chunk_trials,
    )
    w_e2 = _sample_window_fields_v4(sb, pb, val_stream_4, score_mask, 3560, 3600)
    v2.sync_W_T_from_L(sb, pb)
    W_3600 = sb["W_T"].clone()

    h_avg = w_e1["h"].mean(dim=0)
    v_avg = w_e1["v"].mean(dim=0)
    vx_avg = w_e1["vx"].mean(dim=0)
    p_avg = w_e1["p"].mean(dim=0)
    hb_avg = w_e1["hb"].mean(dim=0)
    gp_t, gvx_t, gvy_t, gvz_t = w_e1["gp"], w_e1["gvx"], w_e1["gvy"], w_e1["gvz"]

    gid = pb["geom_id_b"].long()
    p_dim = int(val_stream_4.port_dim)
    pos_tis = pb["pos_src_u"][gid, p_dim:, :]
    pos_x = pos_tis[..., 0]
    is_mid = (torch.arange(n_mid + 4, device=device)[None, :] < n_mid).expand(b_size, -1)

    bins = [
        ("[0.0,0.2)", (pos_x < 0.2) & is_mid),
        ("[0.2,0.4)", (pos_x >= 0.2) & (pos_x < 0.4) & is_mid),
        ("[0.4,0.6)", (pos_x >= 0.4) & (pos_x < 0.6) & is_mid),
        ("[0.6,0.8)", (pos_x >= 0.6) & (pos_x < 0.8) & is_mid),
        ("[0.8,1.0)", (pos_x >= 0.8) & is_mid),
        ("motor(1.0)", ~is_mid),
    ]
    dW_e0 = (W_1200 - W_0).transpose(1, 2)
    dW_e1 = (W_2400 - W_1200).transpose(1, 2)
    dW_e2 = (W_3600 - W_2400).transpose(1, 2)
    W_t24 = W_2400.transpose(1, 2)

    out_bins: list[dict[str, Any]] = []
    for label, mask in bins:
        w_m = W_t24[mask]
        vn_m = float(v_avg[mask].mean().item())
        vx_m = float(vx_avg[mask].mean().item())
        out_bins.append(
            {
                "bin": label,
                "n_nodes": int(mask.sum().item()),
                "v_norm": round(vn_m, 5),
                "vx_align": round((vx_m / vn_m) if vn_m > 1e-8 else 0.0, 4),
                "p_mean": round(float(p_avg[mask].mean().item()), 5),
                "h_pos": round(float(h_avg[mask].mean().item()), 5),
                "h_bar": round(float(hb_avg[mask].mean().item()), 5),
                "W_mean": round(float(w_m.mean().item()), 4),
                "f_neg": round(float((w_m < 0.0).float().mean().item()), 4),
                "dW_E0_rms": round(float(dW_e0[mask].pow(2).mean().sqrt().item()), 5),
                "dW_E1_rms": round(float(dW_e1[mask].pow(2).mean().sqrt().item()), 5),
                "dW_E2_rms": round(float(dW_e2[mask].pow(2).mean().sqrt().item()), 5),
                "theta_rms_end": round(float(th_2400[mask].pow(2).mean().sqrt().item()), 4),
            }
        )

    vx_ef, vy_ef, vz_ef, div_rms, curl_rms = _compute_box_vorticity_and_energy(gvx_t, gvy_t, gvz_t)
    sp_dir_div = _compute_spatial_dir_diversity(w_e1["vel"])

    vx_mid = gvx_t[:, :, 3:5, :, :]
    p_mid = gp_t[:, :, 3:5, :, :]
    vx_rms_mid = max(1e-8, float(vx_mid.pow(2).mean().sqrt().item()))
    p_rms_mid = max(1e-8, float(p_mid.pow(2).mean().sqrt().item()))
    v_dir_norm = torch.sqrt(vx_mid ** 2 + gvy_t[:, :, 3:5] ** 2 + gvz_t[:, :, 3:5] ** 2).clamp_min(1e-8)
    ux_mid = vx_mid / v_dir_norm
    uy_mid = gvy_t[:, :, 3:5] / v_dir_norm
    uz_mid = gvz_t[:, :, 3:5] / v_dir_norm
    v_dir_trial_disp = float(torch.sqrt(ux_mid.std(dim=0) ** 2 + uy_mid.std(dim=0) ** 2 + uz_mid.std(dim=0) ** 2).mean().item())

    vm_0 = torch.cat([w_e0["gvx"].mean(0), w_e0["gvy"].mean(0), w_e0["gvz"].mean(0)], dim=1)
    vm_1 = torch.cat([w_e1["gvx"].mean(0), w_e1["gvy"].mean(0), w_e1["gvz"].mean(0)], dim=1)
    vm_2 = torch.cat([w_e2["gvx"].mean(0), w_e2["gvy"].mean(0), w_e2["gvz"].mean(0)], dim=1)
    sh01_l2, sh01_cos = _vec_shift(vm_1, vm_0)
    sh12_l2, sh12_cos = _vec_shift(vm_2, vm_1)

    mac_diag: dict[str, Any] = {
        "grid_p_depth_x": [round(float(gp_t[:, :, ix_k].mean().item()), 4) for ix_k in range(8)],
        "grid_vx_face_x": [round(float(gvx_t[:, :, ix_k].mean().item()), 4) for ix_k in range(1, 8)],
        "div_rms": round(div_rms, 5),
        "curl_rms": round(curl_rms, 5),
        "vx_energy_frac": round(vx_ef, 5),
        "vy_energy_frac": round(vy_ef, 5),
        "vz_energy_frac": round(vz_ef, 5),
        "spatial_dir_diversity": round(sp_dir_div, 5),
        "transverse_speed_mean": round(float(torch.sqrt(gvy_t ** 2 + gvz_t ** 2).mean().item()), 5),
        "mid_depth_vx_contrast": round(float(vx_mid.std(dim=(-2, -1)).mean().item()) / vx_rms_mid, 5),
        "mid_depth_p_contrast": round(float(p_mid.std(dim=(-2, -1)).mean().item()) / p_rms_mid, 5),
        "mid_vx_trial_std_norm": round(float(vx_mid.std(dim=0).mean().item()) / vx_rms_mid, 5),
        "mid_p_trial_std_norm": round(float(p_mid.std(dim=0).mean().item()) / p_rms_mid, 5),
        "mid_v_dir_trial_dispersion": round(v_dir_trial_disp, 5),
        "flow_era_shift_0to1_l2": sh01_l2,
        "flow_era_cos_dist_0to1": sh01_cos,
        "flow_era_shift_1to2_l2": sh12_l2,
        "flow_era_cos_dist_1to2": sh12_cos,
    }

    steady_fields = {
        "grid_p": gp_t.mean(dim=(0, 1)).reshape(MAC_CELLS).detach().cpu(),
        "grid_vx": gvx_t.mean(dim=(0, 1)).reshape(MAC_CELLS).detach().cpu(),
        "grid_vy": gvy_t.mean(dim=(0, 1)).reshape(MAC_CELLS).detach().cpu(),
        "grid_vz": gvz_t.mean(dim=(0, 1)).reshape(MAC_CELLS).detach().cpu(),
    }
    return out_bins, mac_diag, steady_fields


def evaluate_all_v4_runs(
    *,
    runs_dir: Path,
    out_json: Path,
    n_mid: int = 192,
    chunk_trials: int = 1200,
    eval_reps: int = 4,
    device: torch.device,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    world_tag = "mirror_s_long"
    eval_1200 = build_dynamic_dev_stream(world_tag, EVAL_WORLD_SEEDS, split="eval", era_len=1200, device=device)
    eval_2400 = build_dynamic_dev_stream(world_tag, EVAL_WORLD_SEEDS, split="eval", era_len=2400, device=device)
    val_stream_4 = build_dynamic_dev_stream(world_tag, VAL_DEV_SEEDS[:4], split="dev", era_len=1200, device=device)
    bench_summary = benchmark_v4_throughput(device, n_mid=n_mid)

    per_seed_res: dict[str, Any] = {}
    pw12_by_seed: list[list[dict[str, float]]] = []
    pw24_by_seed: list[list[dict[str, float]]] = []

    for s in (0, 1, 2):
        ck_path = runs_dir / f"box_s{s}.pt"
        if not ck_path.is_file():
            raise FileNotFoundError(f"Missing trained checkpoint: {ck_path}")
        tr_data = torch.load(ck_path, map_location="cpu", weights_only=False)
        g_champ = tr_data["genome"].clone()
        tlog = tr_data["tlog"]

        print(f"\n=== EVALUATING [{V4_NAME} | seed={s}] ===", flush=True)
        ev12, pw12, rew12 = eval_v4_on_stream(
            genome=g_champ, stream=eval_1200, train_seed=s,
            n_mid=n_mid, chunk_trials=chunk_trials, n_reps=eval_reps, device=device, plastic=True,
        )
        ev24, pw24, _ = eval_v4_on_stream(
            genome=g_champ, stream=eval_2400, train_seed=s,
            n_mid=n_mid, chunk_trials=chunk_trials, n_reps=eval_reps, device=device, plastic=True,
        )
        np12, _, _ = eval_v4_on_stream(
            genome=g_champ, stream=eval_1200, train_seed=s,
            n_mid=n_mid, chunk_trials=chunk_trials, n_reps=2, device=device, plastic=False,
        )
        perm_gen = torch.Generator(device="cpu").manual_seed(800_000 + s)
        t_perm = torch.randperm(eval_1200.total_ticks, generator=perm_gen).to(device)
        shuf_r = rew12[:, : 2 * int(eval_1200.b_unit)][t_perm].contiguous()
        shuf12, _, _ = eval_v4_on_stream(
            genome=g_champ, stream=eval_1200, train_seed=s,
            n_mid=n_mid, chunk_trials=chunk_trials, n_reps=2, device=device, plastic=True, shuffled_rewards=shuf_r,
        )
        depth_bins, mac_diag, steady_fields = run_depth_and_flow_diagnosis_v4(
            genome=g_champ, val_stream_4=val_stream_4, n_mid=n_mid, chunk_trials=chunk_trials, device=device,
        )

        frz12, pw_frz12, _ = eval_v4_on_stream(
            genome=g_champ, stream=eval_1200, train_seed=s,
            n_mid=n_mid, chunk_trials=chunk_trials, n_reps=eval_reps, device=device,
            plastic=True, frozen_fluid=True, frozen_fields=steady_fields,
        )
        mech_ab: dict[str, Any] = {
            "frozen_fluid_1200": {
                "summary": frz12,
                "delta_vs_full": _paired_comparison(
                    [pw["late3_mean_acc_300"] for pw in pw_frz12],
                    [pw["late3_mean_acc_300"] for pw in pw12],
                ),
            }
        }
        for ktag, idxs in (
            ("zero_force_1200", (18, 19)),
            ("zero_cfneg_1200", (19,)),
        ):
            g_z = g_champ.clone()
            for gi in idxs:
                g_z[gi] = 0.0
            zk12, pw_zk12, _ = eval_v4_on_stream(
                genome=g_z, stream=eval_1200, train_seed=s,
                n_mid=n_mid, chunk_trials=chunk_trials, n_reps=eval_reps, device=device, plastic=True,
            )
            mech_ab[ktag] = {
                "summary": zk12,
                "delta_vs_full": _paired_comparison(
                    [pw["late3_mean_acc_300"] for pw in pw_zk12],
                    [pw["late3_mean_acc_300"] for pw in pw12],
                ),
            }

        rew_audit = run_reward_offset_audit_v4(
            genome=g_champ, world_tag=world_tag, train_seed=s, n_mid=n_mid, chunk_trials=chunk_trials, device=device,
        )
        s_res = {
            "train_log": tlog,
            "raw_genome": [round(float(x), 6) for x in g_champ.tolist()],
            "decoded_genome": format_decoded_v4_genome(g_champ),
            "eval_1200": ev12,
            "eval_2400": ev24,
            "causal_controls_1200_reps2": {"no_plasticity": np12, "shuffled_reward": shuf12},
            "mechanism_ablations_1200_reps4": mech_ab,
            "reward_offset_audit": rew_audit,
            "depth_profile_E1_val4": depth_bins,
            "mac_flow_diag_E1_val4": mac_diag,
        }
        per_seed_res[str(s)] = s_res
        pw12_by_seed.append(pw12)
        pw24_by_seed.append(pw24)

        print(
            f"  [{V4_NAME} s{s}] EVAL-1200 late3_300={ev12['late3_mean_acc_300']['mean']:.4f} "
            f"| EVAL-2400 late3_300={ev24['late3_mean_acc_300']['mean']:.4f} "
            f"| frz={mech_ab['frozen_fluid_1200']['delta_vs_full']['diff_mean']:+.4f}(p={mech_ab['frozen_fluid_1200']['delta_vs_full']['p_exact']:.4g}) "
            f"| zF={mech_ab['zero_force_1200']['delta_vs_full']['diff_mean']:+.4f} "
            f"| E(x/y/z)=({mac_diag['vx_energy_frac']:.3f}/{mac_diag['vy_energy_frac']:.3f}/{mac_diag['vz_energy_frac']:.3f}) "
            f"| sp_div={mac_diag['spatial_dir_diversity']:.4f} curl={mac_diag['curl_rms']:.4f}",
            flush=True,
        )

    n_w = len(pw12_by_seed[0])
    agg_keys = ("overall_return", "commit_acc", "late3_mean_acc_300", "late3_mean_acc_100", "era0_late_acc", "era1_late_acc", "era2_late_acc", "revisit_first4_acc")
    agg_pw_12 = {m: [float(np.mean([pw12_by_seed[si][wi][m] for si in range(3)])) for wi in range(n_w)] for m in agg_keys}
    agg_pw_24 = {m: [float(np.mean([pw24_by_seed[si][wi][m] for si in range(3)])) for wi in range(n_w)] for m in agg_keys}

    seed_stats_12, seed_stats_24 = {}, {}
    for m in ("commit_acc", "late3_mean_acc_300", "late3_mean_acc_100", "era0_late_acc", "era1_late_acc", "era2_late_acc", "revisit_first4_acc"):
        vals12 = [float(per_seed_res[str(si)]["eval_1200"][m]["mean"]) for si in (0, 1, 2)]
        vals24 = [float(per_seed_res[str(si)]["eval_2400"][m]["mean"]) for si in (0, 1, 2)]
        seed_stats_12[m] = {"per_seed": [round(v, 5) for v in vals12], "mean": round(float(np.mean(vals12)), 5), "std": round(float(np.std(vals12, ddof=1)), 5), "min": round(float(min(vals12)), 5)}
        seed_stats_24[m] = {"per_seed": [round(v, 5) for v in vals24], "mean": round(float(np.mean(vals24)), 5), "std": round(float(np.std(vals24, ddof=1)), 5), "min": round(float(min(vals24)), 5)}

    paired_vs_arm_a: dict[str, Any] = {}
    abc_runs_dir = DATA_DIR / "abc_v2_runs"
    if all((abc_runs_dir / f"A_s{s}.pt").is_file() for s in (0, 1, 2)):
        a_pw12_s, a_pw24_s = [], []
        for s in (0, 1, 2):
            ack = torch.load(abc_runs_dir / f"A_s{s}.pt", map_location="cpu", weights_only=False)
            ag = ack["genome"].clone()
            _, apw12, _ = v2.eval_v2_arm_on_stream(
                arm="A", genome=ag, stream=eval_1200, train_seed=s,
                n_mid=n_mid, chunk_trials=chunk_trials, n_reps=eval_reps, device=device, plastic=True,
            )
            _, apw24, _ = v2.eval_v2_arm_on_stream(
                arm="A", genome=ag, stream=eval_2400, train_seed=s,
                n_mid=n_mid, chunk_trials=chunk_trials, n_reps=eval_reps, device=device, plastic=True,
            )
            a_pw12_s.append(apw12)
            a_pw24_s.append(apw24)
        a_agg_12 = {m: [float(np.mean([a_pw12_s[si][wi][m] for si in range(3)])) for wi in range(n_w)] for m in agg_keys}
        a_agg_24 = {m: [float(np.mean([a_pw24_s[si][wi][m] for si in range(3)])) for wi in range(n_w)] for m in agg_keys}
        paired_vs_arm_a = {
            "eval_1200": {m: _paired_comparison(agg_pw_12[m], a_agg_12[m]) for m in agg_keys},
            "eval_2400": {m: _paired_comparison(agg_pw_24[m], a_agg_24[m]) for m in agg_keys},
        }

    paired_vs_v3: dict[str, Any] = {}
    v3_runs_dir = DATA_DIR / "neuforce_v3_runs"
    if all((v3_runs_dir / f"neuforce_s{s}.pt").is_file() for s in (0, 1, 2)):
        from experiments.genomic_agent import mac_ns_v3_neuforce as v3  # noqa: E402
        v3_pw12_s, v3_pw24_s = [], []
        for s in (0, 1, 2):
            vck = torch.load(v3_runs_dir / f"neuforce_s{s}.pt", map_location="cpu", weights_only=False)
            vg = vck["genome"].clone()
            _, vpw12, _ = v3.eval_v3_on_stream(
                genome=vg, stream=eval_1200, train_seed=s,
                n_mid=n_mid, chunk_trials=chunk_trials, n_reps=eval_reps, device=device, plastic=True,
            )
            _, vpw24, _ = v3.eval_v3_on_stream(
                genome=vg, stream=eval_2400, train_seed=s,
                n_mid=n_mid, chunk_trials=chunk_trials, n_reps=eval_reps, device=device, plastic=True,
            )
            v3_pw12_s.append(vpw12)
            v3_pw24_s.append(vpw24)
        v3_agg_12 = {m: [float(np.mean([v3_pw12_s[si][wi][m] for si in range(3)])) for wi in range(n_w)] for m in agg_keys}
        v3_agg_24 = {m: [float(np.mean([v3_pw24_s[si][wi][m] for si in range(3)])) for wi in range(n_w)] for m in agg_keys}
        paired_vs_v3 = {
            "eval_1200": {m: _paired_comparison(agg_pw_12[m], v3_agg_12[m]) for m in agg_keys},
            "eval_2400": {m: _paired_comparison(agg_pw_24[m], v3_agg_24[m]) for m in agg_keys},
        }

    if paired_vs_v3:
        print(
            f"\nPaired V4(box) vs V3(periodic_yz):"
            f"\n  EVAL-1200 late3_300 diff={paired_vs_v3['eval_1200']['late3_mean_acc_300']['diff_mean']:+.5f} (p={paired_vs_v3['eval_1200']['late3_mean_acc_300']['p_exact']:.5g})"
            f"\n  EVAL-2400 late3_300 diff={paired_vs_v3['eval_2400']['late3_mean_acc_300']['diff_mean']:+.5f} (p={paired_vs_v3['eval_2400']['late3_mean_acc_300']['p_exact']:.5g})",
            flush=True,
        )
    if paired_vs_arm_a:
        print(
            f"Paired V4(box) vs Arm A(open-loop abs):"
            f"\n  EVAL-1200 late3_300 diff={paired_vs_arm_a['eval_1200']['late3_mean_acc_300']['diff_mean']:+.5f} (p={paired_vs_arm_a['eval_1200']['late3_mean_acc_300']['p_exact']:.5g})"
            f"\n  EVAL-2400 late3_300 diff={paired_vs_arm_a['eval_2400']['late3_mean_acc_300']['diff_mean']:+.5f} (p={paired_vs_arm_a['eval_2400']['late3_mean_acc_300']['p_exact']:.5g})",
            flush=True,
        )

    payload = {
        "config": {
            "arm_name": V4_NAME,
            "world_tag": world_tag,
            "dim": V4_DIM,
            "evo_gens": 80,
            "n_pop": 96,
            "n_dev": 4,
            "seeds": [0, 1, 2],
            "fitness": "per_era_late_25pct",
            "eval_gpu": torch.cuda.get_device_name(0),
        },
        "benchmark": bench_summary,
        "per_seed": per_seed_res,
        "seed_stats_1200": seed_stats_12,
        "seed_stats_2400": seed_stats_24,
        "world_agg_1200": {m: _summarize_vector(v) for m, v in agg_pw_12.items()},
        "world_agg_2400": {m: _summarize_vector(v) for m, v in agg_pw_24.items()},
        "paired_vs_v3": paired_vs_v3,
        "paired_vs_arm_a": paired_vs_arm_a,
        "eval_wall_sec": round(time.perf_counter() - t0, 2),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved V4 results to {out_json} (eval_wall={payload['eval_wall_sec']:.1f}s)", flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=str, default=None)
    parser.add_argument("--mode", type=str, required=True, choices=["preflight", "bench", "train", "eval"])
    parser.add_argument("--train-seed", type=int, default=0)
    parser.add_argument("--evo-gens", type=int, default=80)
    parser.add_argument("--n-pop", type=int, default=96)
    parser.add_argument("--n-dev", type=int, default=4)
    parser.add_argument("--era-len", type=int, default=1200)
    parser.add_argument("--n-mid", type=int, default=192)
    parser.add_argument("--eval-reps", type=int, default=4)
    parser.add_argument("--runs-dir", type=str, default=str(DATA_DIR / "box_v4_runs"))
    parser.add_argument("--out-json", type=str, default=str(DATA_DIR / "ns_mac_v4_box_results.json"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA device required"

    if args.mode == "preflight":
        preflight_verify(device, n_mid=args.n_mid, run_bench=True)
        print("V4 preflight passed cleanly.", flush=True)
        return

    if args.mode == "bench":
        benchmark_v4_throughput(device, n_mid=args.n_mid)
        return

    if args.mode == "train":
        runs_dir = Path(args.runs_dir)
        runs_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = runs_dir / f"box_s{args.train_seed}.pt"
        state_path = runs_dir / f"box_s{args.train_seed}_gen{args.evo_gens}_state.pt"
        g_champ, tlog = train_v4_shade(
            world_tag="mirror_s_long", train_seed=args.train_seed,
            evo_gens=args.evo_gens, n_pop=args.n_pop, n_dev=args.n_dev, n_mid=args.n_mid,
            chunk_trials=1200, max_d_ticks=96, era_len=args.era_len, device=device, state_out=state_path,
        )
        tmp_c = ckpt_path.with_suffix(".tmp")
        torch.save({"arm": V4_NAME, "train_seed": int(args.train_seed), "genome": g_champ, "tlog": tlog}, tmp_c)
        os.replace(tmp_c, ckpt_path)
        print(f"Saved trained checkpoint to {ckpt_path} and resume state to {state_path}", flush=True)
        return

    if args.mode == "eval":
        evaluate_all_v4_runs(
            runs_dir=Path(args.runs_dir), out_json=Path(args.out_json),
            n_mid=args.n_mid, chunk_trials=1200, eval_reps=args.eval_reps, device=device,
        )
        return


if __name__ == "__main__":
    main()
