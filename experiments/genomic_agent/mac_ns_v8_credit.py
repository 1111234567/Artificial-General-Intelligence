"""V8 Local Credit Assignment (`mac_ns_v8_credit`): 51D MultiNuclei base + zero forward dot gating + Arms A/B/C.

Arms:
  - Arm A (`54D`, `arm="a"`): Background 3D fluid direction gating + bipolar leaky + equivariant Gumbel Softmax + outer-tick EH trace + per-neuron RMS + Oja.
  - Arm B (`56D`, `arm="b"`): Zero-net-flux motor-wall Chorin Poisson reward echo (`v_fb`) modulating hidden updates.
  - Arm C (`56D`, `arm="c"`): Coupled Learning / Equilibrium Propagation (`K_nudge=3`) dual-phase contrastive hidden teaching signal (`h_nudge - h_free`).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

import numpy as np
import torch

REPO_ROOT: Path = (
    Path(os.environ.get("AGI_REPO_ROOT", "")).resolve()
    if os.environ.get("AGI_REPO_ROOT", "").strip()
    else Path(__file__).resolve().parents[2]
)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
DATA_DIR: Path = REPO_ROOT / "data" / "mac-ns-fluid"

from experiments.genomic_agent import mac_ns_v2_abc as v2  # noqa: E402
from experiments.genomic_agent import mac_ns_v6_grid16 as g16  # noqa: E402
from experiments.genomic_agent import mac_ns_v6_ioflow as v6  # noqa: E402
from experiments.genomic_agent import mac_ns_v7_pure as v7  # noqa: E402
from experiments.genomic_agent import mac_ns_v8_kernel as k8  # noqa: E402
from experiments.genomic_agent import mac_ns_v9_ga as v9_ga  # noqa: E402
from experiments.genomic_agent.organism import sample_gumbel_stream  # noqa: E402

TOPO_NAME: str = v7.TOPO_NAME
MAC_N: int = k8.MAC_N
MAC_CELLS: int = k8.MAC_CELLS
N_MID: int = k8.N_MID
K_SYN: int = k8.K_SYN
MAX_P: int = k8.MAX_P
MAX_A: int = k8.MAX_A
N_TIS: int = k8.N_TIS
N_SRC: int = k8.N_SRC
K_NUDGE: int = k8.K_NUDGE

V7_LEAKY_DIM: int = v7.V7_LEAKY_DIM
V7_MN_N_NUCLEI: int = v7.V7_MN_N_NUCLEI
V7_MN_NUC_DIM: int = v7.V7_MN_NUC_DIM
V7_MN_BASE_DIM: int = v7.V7_LEAKY_MN_DIM
V7_MN_BG7_IDX: tuple[int, ...] = v7.V7_MN_BG7_IDX

V8_ARM_DIMS: dict[str, int] = {"a": 54, "b": 56, "c": 56}
V8_BASE_BLOCKS: tuple[slice, ...] = (
    slice(0, 5),
    slice(5, 11),
    slice(11, 15),
    slice(15, 27),
    slice(27, 39),
    slice(39, 51),
)
ALL_V8_WORLDS: tuple[str, ...] = ("mirror_a4", "mirror_s_long", "ep3_a4")
ALL_V8_OPTIMIZERS: tuple[str, ...] = ("shade", "ga")
PROBE_METRICS: tuple[str, ...] = v7.PROBE_METRICS

_EXP_SAFE_BOUNDS: tuple[float, float] = (-8.0, 4.0)
_SIG_SAFE_BOUNDS: tuple[float, float] = (-6.0, 6.0)
_LIN_SAFE_BOUNDS: tuple[float, float] = (-50.0, 50.0)
_D_SAFE_BOUNDS: tuple[float, float] = (0.0, math.log(64.0))
_MU_SAFE_BOUNDS: tuple[float, float] = (-3.0, 3.0)
_NUC_SIG_BOUNDS: tuple[float, float] = (math.log(0.05), math.log(0.60))
_WMIX_SAFE_BOUNDS: tuple[float, float] = (-3.0, 3.0)

_TRAIT_BOUNDS_7: tuple[tuple[float, float], ...] = (
    _EXP_SAFE_BOUNDS,  # sigma_w0
    _EXP_SAFE_BOUNDS,  # a_act
    _LIN_SAFE_BOUNDS,  # c_f
    _SIG_SAFE_BOUNDS,  # lam_u
    _EXP_SAFE_BOUNDS,  # eta_w
    _SIG_SAFE_BOUNDS,  # lam_e_tick
    _SIG_SAFE_BOUNDS,  # lam_w
)


def _v8_arm_name(arm: str) -> str:
    return f"mac_v8_arm_{k8.normalize_v8_arm(arm)}"


def _v8_ckpt_prefix(arm: str) -> str:
    return f"v8_arm_{k8.normalize_v8_arm(arm)}"


def _v8_dim(arm: str) -> int:
    return V8_ARM_DIMS[k8.normalize_v8_arm(arm)]


def _v8_blocks(arm: str) -> tuple[slice, ...]:
    dim = _v8_dim(arm)
    return (*V8_BASE_BLOCKS, slice(V7_MN_BASE_DIM, dim))


def make_v8_init_center(arm: str = "b") -> torch.Tensor:
    arm_n = k8.normalize_v8_arm(arm)
    vals: list[float] = [
        math.log(16.0),      # 0: d_ticks >= 1
        math.log(0.15),      # 1*: sigma_w0 > 0 (edge-of-chaos g_eff ~ 1.21)
        math.log(1.00),      # 2*: a_act > 0
        2.00,                # 3*: c_f in R
        v2._logit(0.35),     # 4*: lam_u in (0, 1)
        math.log(0.05),      # 5: dt > 0
        math.log(0.005),     # 6: mu_visc > 0
        math.log(1.50),      # 7: nu > 0
        12.00,               # 8: c_io_s_pos in R
        -6.00,               # 9: c_io_s_neg in R
        -3.00,               # 10: c_io_m in R
        math.log(0.05),      # 11*: eta_w > 0
        v2._logit(0.25),     # 12*: lam_e_tick in (0, 1)
        v2._logit(0.06),     # 13: lam_r in (0, 1)
        v2._logit(0.01),     # 14*: lam_w in (0, 1)
    ]
    bg7 = [vals[idx] for idx in V7_MN_BG7_IDX]
    for _ in range(V7_MN_N_NUCLEI):
        vals.extend([0.0, 0.0, 0.0, math.log(0.18), 0.0])
        vals.extend(bg7)
    if arm_n == "a":
        vals.extend([math.log(0.50), v2._logit(0.15), 1.00])
    elif arm_n == "b":
        vals.extend([math.log(0.50), v2._logit(0.15), 1.00, 12.00, v2._logit(0.50)])
    else:
        vals.extend([math.log(0.50), math.log(0.50), 2.00, 12.00, v2._logit(0.20)])
    out = torch.tensor(vals, dtype=torch.float32)
    assert out.numel() == _v8_dim(arm_n)
    return out


def make_v8_init_std(arm: str = "b") -> torch.Tensor:
    arm_n = k8.normalize_v8_arm(arm)
    stds: list[float] = [
        0.45, 0.45, 0.45, 1.50, 0.45,
        0.45, 0.45, 0.45, 6.00, 4.00, 2.00,
        0.45, 0.45, 0.45, 0.45,
    ]
    bg7_s = [stds[idx] for idx in V7_MN_BG7_IDX]
    for _ in range(V7_MN_N_NUCLEI):
        stds.extend([0.0, 0.0, 0.0, 0.45, 0.45])
        stds.extend(bg7_s)
    if arm_n == "a":
        stds.extend([0.45, 0.45, 0.60])
    elif arm_n == "b":
        stds.extend([0.45, 0.45, 0.60, 6.00, 0.45])
    else:
        stds.extend([0.45, 0.45, 1.00, 6.00, 0.45])
    out = torch.tensor(stds, dtype=torch.float32)
    assert out.numel() == _v8_dim(arm_n)
    return out


def guard_v8_raw_genome(raw_g: torch.Tensor, arm: str) -> torch.Tensor:
    """Clamp raw genome vectors strictly within SHADE safe-domain FP32 bounds."""
    arm_n = k8.normalize_v8_arm(arm)
    expected_dim = _v8_dim(arm_n)
    if int(raw_g.shape[-1]) != expected_dim:
        raise ValueError(f"Expected dim {expected_dim} for arm={arm_n}, got {int(raw_g.shape[-1])}")

    out = raw_g.clone()
    is_1d = out.ndim == 1
    view = out.unsqueeze(0) if is_1d else out

    lo_hi: list[tuple[float, float]] = [
        _D_SAFE_BOUNDS,    # 0: d_ticks
        _EXP_SAFE_BOUNDS,  # 1: sigma_w0
        _EXP_SAFE_BOUNDS,  # 2: a_act
        _LIN_SAFE_BOUNDS,  # 3: c_f
        _SIG_SAFE_BOUNDS,  # 4: lam_u
        _EXP_SAFE_BOUNDS,  # 5: dt
        _EXP_SAFE_BOUNDS,  # 6: mu_visc
        _EXP_SAFE_BOUNDS,  # 7: nu
        _LIN_SAFE_BOUNDS,  # 8: c_io_s_pos
        _LIN_SAFE_BOUNDS,  # 9: c_io_s_neg
        _LIN_SAFE_BOUNDS,  # 10: c_io_m
        _EXP_SAFE_BOUNDS,  # 11: eta_w
        _SIG_SAFE_BOUNDS,  # 12: lam_e_tick
        _SIG_SAFE_BOUNDS,  # 13: lam_r
        _SIG_SAFE_BOUNDS,  # 14: lam_w
    ]
    for _ in range(V7_MN_N_NUCLEI):
        lo_hi.extend([_MU_SAFE_BOUNDS, _MU_SAFE_BOUNDS, _MU_SAFE_BOUNDS, _NUC_SIG_BOUNDS, _WMIX_SAFE_BOUNDS])
        lo_hi.extend(_TRAIT_BOUNDS_7)
    if arm_n == "a":
        lo_hi.extend([_EXP_SAFE_BOUNDS, _SIG_SAFE_BOUNDS, _LIN_SAFE_BOUNDS])
    elif arm_n == "b":
        lo_hi.extend([_EXP_SAFE_BOUNDS, _SIG_SAFE_BOUNDS, _LIN_SAFE_BOUNDS, _LIN_SAFE_BOUNDS, _SIG_SAFE_BOUNDS])
    else:
        lo_hi.extend([_EXP_SAFE_BOUNDS, _EXP_SAFE_BOUNDS, _LIN_SAFE_BOUNDS, _LIN_SAFE_BOUNDS, _SIG_SAFE_BOUNDS])

    lo_t = torch.tensor([x[0] for x in lo_hi], dtype=view.dtype, device=view.device)
    hi_t = torch.tensor([x[1] for x in lo_hi], dtype=view.dtype, device=view.device)
    view.copy_(torch.clamp(torch.nan_to_num(view, nan=0.0, posinf=50.0, neginf=-50.0), min=lo_t, max=hi_t))
    return out


def sample_v8_init_population(n_pop: int, *, arm: str, rng: torch.Generator) -> torch.Tensor:
    arm_n = k8.normalize_v8_arm(arm)
    dim = _v8_dim(arm_n)
    center = make_v8_init_center(arm_n)
    std = make_v8_init_std(arm_n)
    pop = center[None, :] + std[None, :] * torch.randn((n_pop, dim), generator=rng, dtype=torch.float32)
    pop[0].copy_(center)
    mu_01 = 0.1 + 0.8 * torch.rand((n_pop, V7_MN_N_NUCLEI, 3), generator=rng, dtype=torch.float32)
    mu_raw = torch.logit(mu_01)
    for gi in range(V7_MN_N_NUCLEI):
        off_g = V7_LEAKY_DIM + gi * V7_MN_NUC_DIM
        pop[:, off_g : off_g + 3] = mu_raw[:, gi, :]
    return guard_v8_raw_genome(pop, arm_n)


def decode_v8_genome(raw_g: torch.Tensor, *, arm: str) -> dict[str, torch.Tensor]:
    arm_n = k8.normalize_v8_arm(arm)
    expected_dim = _v8_dim(arm_n)
    if int(raw_g.shape[-1]) != expected_dim:
        raise ValueError(f"Expected genome dim {expected_dim} for arm={arm_n}, got {int(raw_g.shape[-1])}")

    d_ticks_raw = torch.round(torch.exp(raw_g[..., 0])).clamp_min(1.0)
    d_ticks = torch.clamp(d_ticks_raw, max=1e6).to(torch.int32)
    n_blocks = raw_g[..., V7_LEAKY_DIM:V7_MN_BASE_DIM].reshape(*raw_g.shape[:-1], V7_MN_N_NUCLEI, V7_MN_NUC_DIM)
    out: dict[str, torch.Tensor] = {
        "d_ticks": d_ticks,
        "d_ticks_raw": d_ticks_raw,
        "sigma_w0": torch.exp(raw_g[..., 1]),
        "a_act": torch.exp(raw_g[..., 2]),
        "c_f": raw_g[..., 3],
        "lam_u": torch.sigmoid(raw_g[..., 4]),
        "dt": torch.exp(raw_g[..., 5]),
        "mu_visc": torch.exp(raw_g[..., 6]),
        "nu": torch.exp(raw_g[..., 7]),
        "c_io_s_pos": raw_g[..., 8],
        "c_io_s_neg": raw_g[..., 9],
        "c_io_m": raw_g[..., 10],
        "eta_w": torch.exp(raw_g[..., 11]),
        "lam_e_tick": torch.sigmoid(raw_g[..., 12]),
        "lam_r": torch.sigmoid(raw_g[..., 13]),
        "lam_w": torch.sigmoid(raw_g[..., 14]),
        "bg_raw7": raw_g[..., list(V7_MN_BG7_IDX)],
        "nuc_mu": torch.sigmoid(n_blocks[..., :3]),
        "nuc_sigma": torch.exp(n_blocks[..., 3]),
        "nuc_w_mix_raw": n_blocks[..., 4],
        "nuc_w_mix": torch.exp(n_blocks[..., 4]),
        "nuc_raw7": n_blocks[..., 5:],
        "temp_act": torch.exp(raw_g[..., 51]),
    }
    if arm_n in ("a", "b"):
        out["lam_ubar"] = torch.sigmoid(raw_g[..., 52])
        out["beta_flow"] = raw_g[..., 53]
    if arm_n == "b":
        out["c_fb"] = raw_g[..., 54]
        out["beta_glob"] = torch.sigmoid(raw_g[..., 55])
    if arm_n == "c":
        out["kappa_nudge"] = torch.exp(raw_g[..., 52])
        out["beta_nudge"] = raw_g[..., 53]
        out["c_fb"] = raw_g[..., 54]
        out["beta_glob"] = torch.sigmoid(raw_g[..., 55])
    return out


def format_decoded_v8_genome(g_cpu: torch.Tensor, *, arm: str) -> dict[str, Any]:
    arm_n = k8.normalize_v8_arm(arm)
    d = decode_v8_genome(g_cpu, arm=arm_n)
    out: dict[str, Any] = {
        "arm": arm_n,
        "d_ticks": int(d["d_ticks"].item()),
        "sigma_w0": round(float(d["sigma_w0"].item()), 6),
        "a_act": round(float(d["a_act"].item()), 6),
        "c_f": round(float(d["c_f"].item()), 6),
        "lam_u": round(float(d["lam_u"].item()), 6),
        "dt": round(float(d["dt"].item()), 6),
        "mu_visc": round(float(d["mu_visc"].item()), 6),
        "nu": round(float(d["nu"].item()), 6),
        "c_io_s_pos": round(float(d["c_io_s_pos"].item()), 6),
        "c_io_s_neg": round(float(d["c_io_s_neg"].item()), 6),
        "c_io_m": round(float(d["c_io_m"].item()), 6),
        "eta_w": round(float(d["eta_w"].item()), 6),
        "lam_e_tick": round(float(d["lam_e_tick"].item()), 6),
        "lam_r": round(float(d["lam_r"].item()), 6),
        "lam_w": round(float(d["lam_w"].item()), 6),
        "temp_act": round(float(d["temp_act"].item()), 6),
    }
    if arm_n in ("a", "b"):
        out["lam_ubar"] = round(float(d["lam_ubar"].item()), 6)
        out["beta_flow"] = round(float(d["beta_flow"].item()), 6)
    if arm_n == "b":
        out["c_fb"] = round(float(d["c_fb"].item()), 6)
        out["beta_glob"] = round(float(d["beta_glob"].item()), 6)
    if arm_n == "c":
        out["kappa_nudge"] = round(float(d["kappa_nudge"].item()), 6)
        out["beta_nudge"] = round(float(d["beta_nudge"].item()), 6)
        out["c_fb"] = round(float(d["c_fb"].item()), 6)
        out["beta_glob"] = round(float(d["beta_glob"].item()), 6)
    nuclei_out: list[dict[str, Any]] = []
    nr = d["nuc_raw7"]
    for gi in range(V7_MN_N_NUCLEI):
        r7 = nr[gi]
        nuclei_out.append({
            "nucleus": gi,
            "mu": [round(float(x), 5) for x in d["nuc_mu"][gi].tolist()],
            "sigma": round(float(d["nuc_sigma"][gi].item()), 6),
            "w_mix": round(float(d["nuc_w_mix"][gi].item()), 6),
            "sigma_w0": round(float(torch.exp(r7[0]).item()), 6),
            "a_act": round(float(torch.exp(r7[1]).item()), 6),
            "c_f": round(float(r7[2].item()), 6),
            "lam_u": round(float(torch.sigmoid(r7[3]).item()), 6),
            "eta_w": round(float(torch.exp(r7[4]).item()), 6),
            "lam_e_tick": round(float(torch.sigmoid(r7[5]).item()), 6),
            "lam_w": round(float(torch.sigmoid(r7[6]).item()), 6),
        })
    out["nuclei"] = nuclei_out
    return out


def v8_genome_to_phenotype_vec(raw_g: torch.Tensor, *, arm: str) -> torch.Tensor:
    arm_n = k8.normalize_v8_arm(arm)
    dec = decode_v8_genome(raw_g, arm=arm_n)
    feats: list[torch.Tensor] = [
        v7.v7_genome_to_phenotype_vec(raw_g[..., :V7_MN_BASE_DIM], mem_mode="leaky", spatial_mode="multinuclei"),
        torch.tanh(0.5 * torch.log(dec["temp_act"].clamp_min(1e-12))).unsqueeze(-1),
    ]
    if arm_n in ("a", "b"):
        feats.append(dec["lam_ubar"].unsqueeze(-1))
        feats.append(torch.tanh(0.35 * torch.asinh(dec["beta_flow"])).unsqueeze(-1))
    if arm_n == "b":
        feats.append(torch.tanh(0.25 * torch.asinh(dec["c_fb"])).unsqueeze(-1))
        feats.append(dec["beta_glob"].unsqueeze(-1))
    if arm_n == "c":
        feats.append(torch.tanh(0.5 * torch.log(dec["kappa_nudge"].clamp_min(1e-12))).unsqueeze(-1))
        feats.append(torch.tanh(0.35 * torch.asinh(dec["beta_nudge"])).unsqueeze(-1))
        feats.append(torch.tanh(0.25 * torch.asinh(dec["c_fb"])).unsqueeze(-1))
        feats.append(dec["beta_glob"].unsqueeze(-1))
    return torch.cat(feats, dim=-1).contiguous()


def _interpolate_v8_multinuclei_params(
    *,
    pos_tis_b: torch.Tensor,      # (B, 772, 3)
    dec: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Interpolate 3-Gaussian + background RBF fields across 772 neurons (outer-tick decoupled lam_e_tick & direct lam_w)."""
    b_size = int(pos_tis_b.shape[0])
    dev = pos_tis_b.device
    d_ng = pos_tis_b[:, :, None, :] - dec["nuc_mu"][:, None, :, :]
    d2_ng = (d_ng * d_ng).sum(dim=-1)
    sig2 = (dec["nuc_sigma"] * dec["nuc_sigma"]).clamp_min(1e-24)[:, None, :]
    w_nuc = dec["nuc_w_mix"][:, None, :] * torch.exp(-d2_ng / (2.0 * sig2))
    w_bg = torch.ones((b_size, N_TIS, 1), dtype=torch.float32, device=dev)
    w_all = torch.cat([w_bg, w_nuc], dim=-1)
    pi_ig = w_all / w_all.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    raw7_n = dec["bg_raw7"][:, None, :] + torch.einsum("bng,bgk->bnk", pi_ig[..., 1:], dec["nuc_raw7"] - dec["bg_raw7"][:, None, :])
    sigma_w0_n = torch.exp(raw7_n[..., 0])
    a_act_n = torch.exp(raw7_n[..., 1])
    c_f_n = raw7_n[..., 2]
    lam_u_n = torch.sigmoid(raw7_n[..., 3])
    eta_w_n = torch.exp(raw7_n[..., 4])
    lam_e_tick_n = torch.sigmoid(raw7_n[..., 5])
    lam_w_n = torch.sigmoid(raw7_n[..., 6])

    n_p4_b = torch.stack([a_act_n, c_f_n, 1.0 - lam_u_n, lam_e_tick_n], dim=-1).contiguous()
    n_p2_b = torch.stack([eta_w_n, lam_w_n], dim=-1).contiguous()
    return {"sigma_w0_n": sigma_w0_n.contiguous(), "n_p4_b": n_p4_b, "n_p2_b": n_p2_b}


def init_mac_v8_batch(
    *,
    raw_genomes: torch.Tensor,
    birth_seeds: list[int],
    arm: str,
    r_bar_init: float = 0.0,
    port_dim: int = MAX_P,
    action_dim: int = MAX_A,
    device: torch.device,
    need_fluid_out: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    arm_n = k8.normalize_v8_arm(arm)
    g_dev = raw_genomes.to(device=device, dtype=torch.float32)
    b_size = int(g_dev.shape[0])
    if len(birth_seeds) != b_size:
        raise ValueError(f"Expected {b_size} birth_seeds, got {len(birth_seeds)}")

    dec = decode_v8_genome(g_dev, arm=arm_n)
    p_dim, a_dim = int(port_dim), int(action_dim)
    assert p_dim == MAX_P and a_dim == MAX_A

    ps_base = v7.default_sensory_coords(p_dim, 3, device)
    pm_base = v7.default_motor_coords(a_dim, 3, device)
    sp_slice = torch.cat(
        [dec["nuc_mu"].reshape(b_size, 9), dec["nuc_sigma"].reshape(b_size, 3), dec["nuc_w_mix_raw"].reshape(b_size, 3)],
        dim=-1,
    ).detach().cpu().numpy()

    uniq_map: dict[tuple[int, bytes], int] = {}
    rep_b_idx: list[int] = []
    rep_seeds: list[int] = []
    geom_idx_list: list[int] = []
    for bi, rs in enumerate(birth_seeds):
        key = (int(rs), sp_slice[bi].tobytes())
        if key not in uniq_map:
            uniq_map[key] = len(rep_b_idx)
            rep_b_idx.append(bi)
            rep_seeds.append(int(rs))
        geom_idx_list.append(uniq_map[key])

    u_len = len(rep_b_idx)
    rep_idx_t = torch.tensor(rep_b_idx, dtype=torch.long, device=device)
    tpls = [v7._get_or_build_mn_seed_tpl(sk) for sk in rep_seeds]
    eps_fg_u = torch.stack([t[0] for t in tpls], dim=0).to(device)
    zw_tpl_u = torch.stack([t[1] for t in tpls], dim=0).to(device)

    pos_mid_u = v7._sample_multinuclei_pos_mid_u(
        nuc_mu_u=dec["nuc_mu"].index_select(0, rep_idx_t),
        nuc_sigma_u=dec["nuc_sigma"].index_select(0, rep_idx_t),
        nuc_w_mix_raw_u=dec["nuc_w_mix_raw"].index_select(0, rep_idx_t),
        eps_fg_u=eps_fg_u,
    )
    pos_s_u = ps_base[None, :, :].expand(u_len, p_dim, 3).contiguous()
    pos_m_u = pm_base[None, :, :].expand(u_len, a_dim, 3).contiguous()
    pos_src_u = torch.cat([pos_s_u, pos_mid_u, pos_m_u], dim=1).contiguous()

    syn_nb_chunks, syn_u_chunks = [], []
    for cs in range(0, u_len, 32):
        ce = min(u_len, cs + 32)
        nb_c, _, u_c = v6._build_v6_syn_geometry(
            topo="box768_k8_local",
            pos_s_u=pos_s_u[cs:ce], pos_mid_u=pos_mid_u[cs:ce], pos_m_u=pos_m_u[cs:ce],
            port_dim=p_dim, n_mid=N_MID, action_dim=a_dim, long_range_scores_u=None,
        )
        syn_nb_chunks.append(nb_c)
        syn_u_chunks.append(u_c)
    syn_nb_u = torch.cat(syn_nb_chunks, dim=0).contiguous()
    syn_u_u = torch.cat(syn_u_chunks, dim=0).contiguous()
    s_to_m_shortcuts = int((syn_nb_u[:, N_MID:, :] < p_dim).sum().item())
    assert s_to_m_shortcuts == 0

    syn_nb_uT = syn_nb_u.transpose(1, 2).contiguous()
    gather_idx = torch.tensor(geom_idx_list, dtype=torch.long, device=device)
    geom_id_b = gather_idx.to(torch.int32).contiguous()
    zw_b = zw_tpl_u.index_select(0, gather_idx)
    pos_tis_b = pos_src_u.index_select(0, gather_idx)[:, p_dim:, :]
    interp = _interpolate_v8_multinuclei_params(pos_tis_b=pos_tis_b, dec=dec)
    w_T = (interp["sigma_w0_n"][:, :, None] * zw_b).transpose(1, 2).contiguous()

    zeros_b = torch.zeros((b_size,), dtype=torch.float32, device=device)
    if arm_n == "a":
        aux_p2_b = dec["lam_ubar"].reshape(b_size).contiguous()
        aux_p3_b = dec["beta_flow"].reshape(b_size).contiguous()
        aux_p4_b = zeros_b
        aux_p5_b = zeros_b
    elif arm_n == "b":
        aux_p2_b = dec["lam_ubar"].reshape(b_size).contiguous()
        aux_p3_b = dec["beta_flow"].reshape(b_size).contiguous()
        aux_p4_b = dec["c_fb"].reshape(b_size).contiguous()
        aux_p5_b = dec["beta_glob"].reshape(b_size).contiguous()
    else:
        aux_p2_b = dec["kappa_nudge"].reshape(b_size).contiguous()
        aux_p3_b = dec["beta_nudge"].reshape(b_size).contiguous()
        aux_p4_b = dec["c_fb"].reshape(b_size).contiguous()
        aux_p5_b = dec["beta_glob"].reshape(b_size).contiguous()

    pb: dict[str, Any] = {
        "arm": arm_n,
        "topo": TOPO_NAME,
        "k_syn": K_SYN,
        "space_dim": 3,
        "port_dim": p_dim,
        "n_mid": N_MID,
        "action_dim": a_dim,
        "n_tis": N_TIS,
        "n_src": N_SRC,
        "d_ticks": dec["d_ticks"].to(device=device, dtype=torch.int32).reshape(b_size).contiguous(),
        "s_to_m_shortcuts": int(s_to_m_shortcuts),
        "geom_id_b": geom_id_b,
        "pos_src_u": pos_src_u,
        "syn_nb_uT": syn_nb_uT,
        "syn_ux_uT": syn_u_u[..., 0].transpose(1, 2).contiguous(),
        "syn_uy_uT": syn_u_u[..., 1].transpose(1, 2).contiguous(),
        "syn_uz_uT": syn_u_u[..., 2].transpose(1, 2).contiguous(),
        "n_p4_b": interp["n_p4_b"],
        "n_p2_b": interp["n_p2_b"],
        "dt_b": dec["dt"].to(device=device, dtype=torch.float32).reshape(b_size).contiguous(),
        "mu_visc_b": dec["mu_visc"].to(device=device, dtype=torch.float32).reshape(b_size).contiguous(),
        "nu_b": dec["nu"].to(device=device, dtype=torch.float32).reshape(b_size).contiguous(),
        "c_io_s_pos_b": dec["c_io_s_pos"].to(device=device, dtype=torch.float32).reshape(b_size).contiguous(),
        "c_io_s_neg_b": dec["c_io_s_neg"].to(device=device, dtype=torch.float32).reshape(b_size).contiguous(),
        "c_io_m_b": dec["c_io_m"].to(device=device, dtype=torch.float32).reshape(b_size).contiguous(),
        "lam_r_b": dec["lam_r"].to(device=device, dtype=torch.float32).reshape(b_size).contiguous(),
        "temp_act_b": dec["temp_act"].to(device=device, dtype=torch.float32).reshape(b_size).contiguous(),
        "aux_p2_b": aux_p2_b.to(device=device, dtype=torch.float32),
        "aux_p3_b": aux_p3_b.to(device=device, dtype=torch.float32),
        "aux_p4_b": aux_p4_b.to(device=device, dtype=torch.float32),
        "aux_p5_b": aux_p5_b.to(device=device, dtype=torch.float32),
    }

    sb: dict[str, Any] = {
        "W_T": w_T,
        "e_mat_T": torch.zeros((b_size, K_SYN, N_TIS), dtype=torch.float32, device=device),
        "h": torch.zeros((b_size, N_TIS), dtype=torch.float32, device=device),
        "u": torch.zeros((b_size, N_TIS), dtype=torch.float32, device=device),
        "u_bar": torch.zeros((b_size, N_MID), dtype=torch.float32, device=device),
        "e_rms": torch.zeros((b_size, N_TIS), dtype=torch.float32, device=device),
        "z_mot": torch.zeros((b_size, MAX_A), dtype=torch.float32, device=device),
        "r_bar": torch.full((b_size,), float(r_bar_init), dtype=torch.float32, device=device),
        "reward_sum": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "score_sum": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "dead_cnt": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "act_cnt": torch.zeros((b_size,), dtype=torch.float32, device=device),
    }
    if need_fluid_out or arm_n == "a":
        sb.update({
            "u_free": torch.zeros((b_size, N_TIS), dtype=torch.float32, device=device),
            "h_free": torch.zeros((b_size, N_TIS), dtype=torch.float32, device=device),
            "vel_fb": torch.zeros((b_size, N_TIS, 4), dtype=torch.float32, device=device),
            "p": torch.zeros((b_size, N_TIS), dtype=torch.float32, device=device),
            "vel_x": torch.zeros((b_size, N_TIS), dtype=torch.float32, device=device),
            "vel_y": torch.zeros((b_size, N_TIS), dtype=torch.float32, device=device),
            "vel_z": torch.zeros((b_size, N_TIS), dtype=torch.float32, device=device),
            "grid_p": torch.zeros((b_size, MAC_CELLS), dtype=torch.float32, device=device),
            "grid_vx": torch.zeros((b_size, MAC_CELLS), dtype=torch.float32, device=device),
            "grid_vy": torch.zeros((b_size, MAC_CELLS), dtype=torch.float32, device=device),
            "grid_vz": torch.zeros((b_size, MAC_CELLS), dtype=torch.float32, device=device),
            "g_nforce": torch.zeros((b_size, N_TIS, 4), dtype=torch.float32, device=device),
            "g_fc": torch.zeros((b_size, MAC_CELLS, 4), dtype=torch.float32, device=device),
            "g_adv_xy": torch.zeros((b_size, 2, MAC_CELLS), dtype=torch.float32, device=device),
        })
        v7.pack_v7_coalesced_buffers(sb, pb)
    else:
        _pack_v8_neural_only_buffers(sb, pb)
    if arm_n in ("b", "c"):
        pb["fb_basis_u"] = build_v8_fb_basis_u(
            pos_src_u=pb["pos_src_u"], port_dim=p_dim, n_mid=N_MID, action_dim=a_dim
        )
    pb["syn_nb_m_u32"] = _pack_v8_nb_u32(pb["syn_nb_uT"])
    return sb, pb


def _pack_v8_nb_u32(syn_nb_uT: torch.Tensor) -> torch.Tensor:
    nb_m = syn_nb_uT[:, :, :N_MID].transpose(1, 2).to(torch.int64)
    paired = (nb_m[..., 0::2] & 0xFFFF) | ((nb_m[..., 1::2] & 0xFFFF) << 16)
    return paired.to(torch.int32).contiguous()


def _pack_v8_neural_only_buffers(sb: dict[str, Any], pb: dict[str, Any]) -> None:
    n_mid = int(pb["n_mid"])
    ux_s16 = v2._to_s16_unit(pb["syn_ux_uT"])
    uy_s16 = v2._to_s16_unit(pb["syn_uy_uT"])
    uz_s16 = v2._to_s16_unit(pb["syn_uz_uT"])
    nb_s16 = pb["syn_nb_uT"].to(torch.int16)
    u4_uT = torch.stack([ux_s16, uy_s16, uz_s16, nb_s16], dim=-1)
    pb["syn_u4_mL"] = u4_uT[:, :, :n_mid, :].contiguous()
    pb["syn_u4_aL"] = u4_uT[:, :, n_mid:, :].permute(0, 2, 1, 3).contiguous()
    sb["W_mL"] = sb["W_T"][:, :, :n_mid].contiguous()
    sb["W_aL"] = sb["W_T"][:, :, n_mid:].permute(0, 2, 1).contiguous()
    sb["e_mL"] = sb["e_mat_T"][:, :, :n_mid].contiguous()
    sb["e_aL"] = sb["e_mat_T"][:, :, n_mid:].permute(0, 2, 1).contiguous()


_V8_FB_WALL_CACHE: dict[tuple[bytes, str], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _solve_poisson_fb_fields(q_slice15_b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact 1-slice closed-box Poisson Green's function grid fields `(vx_fb, vy_fb, vz_fb)`."""
    dev = q_slice15_b.device
    q_dct2 = torch.from_numpy(g16._SPEC16_NP["q_dct2"]).to(dev)
    q_dst1 = torch.from_numpy(g16._SPEC16_NP["q_dst1"]).to(dev)
    lam_n = torch.from_numpy(g16._SPEC16_NP["lam_n"]).to(dev)
    dx_eig = torch.from_numpy(g16._SPEC16_NP["dx_eig"]).to(dev)

    q15_hat = torch.einsum("nj,pk,bjk->bnp", q_dct2, q_dct2, q_slice15_b)
    q_fb_hat = q_dct2[:, 15][None, :, None, None] * q15_hat[:, None, :, :]
    lam_3d = lam_n[None, :, None, None] + lam_n[None, None, :, None] + lam_n[None, None, None, :]
    is_dc = torch.zeros((1, 16, 16, 16), dtype=torch.bool, device=dev)
    is_dc[0, 0, 0, 0] = True
    phi_hat = torch.where(is_dc, torch.zeros_like(q_fb_hat), q_fb_hat / lam_3d.clamp_min(1e-12))

    vx_h = dx_eig[None, :, None, None] * phi_hat[:, 1:, :, :]
    vy_h = dx_eig[None, None, :, None] * phi_hat[:, :, 1:, :]
    vz_h = dx_eig[None, None, None, :] * phi_hat[:, :, :, 1:]

    b_sz = int(q_slice15_b.shape[0])
    vx_fb = torch.cat([torch.zeros((b_sz, 1, 16, 16), dtype=torch.float32, device=dev),
                       torch.einsum("mi,nj,pk,bmnp->bijk", q_dst1, q_dct2, q_dct2, vx_h)], dim=1)
    vy_fb = torch.cat([torch.zeros((b_sz, 16, 1, 16), dtype=torch.float32, device=dev),
                       torch.einsum("mi,nj,pk,bmnp->bijk", q_dct2, q_dst1, q_dct2, vy_h)], dim=2)
    vz_fb = torch.cat([torch.zeros((b_sz, 16, 16, 1), dtype=torch.float32, device=dev),
                       torch.einsum("mi,nj,pk,bmnp->bijk", q_dct2, q_dct2, q_dst1, vz_h)], dim=3)
    return vx_fb.contiguous(), vy_fb.contiguous(), vz_fb.contiguous()


def _sample_basis4_points(
    vx_fb: torch.Tensor,  # (4, 16, 16, 16)
    vy_fb: torch.Tensor,
    vz_fb: torch.Tensor,
    px: torch.Tensor,     # (Ug, N)
    py: torch.Tensor,
    pz: torch.Tensor,
) -> torch.Tensor:
    """Vectorized trilinear G2P of 4 unit-flux Poisson basis fields at `(Ug, N)` coordinates -> `(Ug, N, 4, 4)`."""
    dev = vx_fb.device
    a_cnt = int(vx_fb.shape[0])

    def _c_idx(c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s = torch.clamp(c * 16.0 - 0.5, 0.0, 15.0)
        i0 = torch.clamp(torch.floor(s).to(torch.long), 0, 14)
        return i0, i0 + 1, s - i0.to(torch.float32)

    def _f_idx(c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s = torch.clamp(c * 16.0, 0.0, 16.0)
        i0 = torch.clamp(torch.floor(s).to(torch.long), 0, 15)
        return i0, i0 + 1, s - i0.to(torch.float32)

    def _trilin(pad_f: torch.Tensor, st0: int, st1: int, ix: tuple[Any, ...], iy: tuple[Any, ...], iz: tuple[Any, ...]) -> torch.Tensor:
        i0, i1, tx = ix
        j0, j1, ty = iy
        k0, k1, tz = iz
        wx0, wy0, wz0 = 1.0 - tx, 1.0 - ty, 1.0 - tz
        f_flat = pad_f.reshape(a_cnt, -1)
        b00, b01 = i0 * st0 + j0 * st1, i0 * st0 + j1 * st1
        b10, b11 = i1 * st0 + j0 * st1, i1 * st0 + j1 * st1
        v00 = wz0 * f_flat[:, b00 + k0] + tz * f_flat[:, b00 + k1]
        v01 = wz0 * f_flat[:, b01 + k0] + tz * f_flat[:, b01 + k1]
        v10 = wz0 * f_flat[:, b10 + k0] + tz * f_flat[:, b10 + k1]
        v11 = wz0 * f_flat[:, b11 + k0] + tz * f_flat[:, b11 + k1]
        return (wx0 * (wy0 * v00 + ty * v01) + tx * (wy0 * v10 + ty * v11)).permute(1, 2, 0)

    px_c = torch.clamp(px, 0.03125, 0.96875)
    py_c = torch.clamp(py, 0.03125, 0.96875)
    pz_c = torch.clamp(pz, 0.03125, 0.96875)

    zx = torch.zeros((a_cnt, 1, 16, 16), dtype=torch.float32, device=dev)
    px_pad = torch.cat([zx, vx_fb[:, 1:, :, :], zx], dim=1)
    comp_x = _trilin(px_pad, 256, 16, _f_idx(px_c), _c_idx(py), _c_idx(pz))

    zy = torch.zeros((a_cnt, 16, 1, 16), dtype=torch.float32, device=dev)
    py_pad = torch.cat([zy, vy_fb[:, :, 1:, :], zy], dim=2)
    comp_y = _trilin(py_pad, 272, 16, _c_idx(px), _f_idx(py_c), _c_idx(pz))

    zz = torch.zeros((a_cnt, 16, 16, 1), dtype=torch.float32, device=dev)
    pz_pad = torch.cat([zz, vz_fb[:, :, :, 1:], zz], dim=3)
    comp_z = _trilin(pz_pad, 272, 17, _c_idx(px), _c_idx(py), _f_idx(pz_c))

    zeros_w = torch.zeros_like(comp_x)
    return torch.stack([comp_x, comp_y, comp_z, zeros_w], dim=-1).contiguous()


def build_v8_fb_basis_u(
    *,
    pos_src_u: torch.Tensor,
    port_dim: int,
    n_mid: int,
    action_dim: int,
) -> torch.Tensor:
    """Build exact 4-port Poisson Green's function velocity basis `(U, n_mid, 4, 4)` at hidden neuron coords."""
    u_len = int(pos_src_u.shape[0])
    dev = pos_src_u.device
    pos_mid_u = pos_src_u[:, port_dim : port_dim + n_mid, :]
    pos_m_u = pos_src_u[:, port_dim + n_mid : port_dim + n_mid + action_dim, :]

    def _get_wall_fields(src_row_1: torch.Tensor, m_bytes: bytes) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ck = (m_bytes, str(dev))
        if ck in _V8_FB_WALL_CACHE:
            return _V8_FB_WALL_CACHE[ck]
        io_p, io_w = g16._build_io_port_p2g16_tables(src_row_1.detach().cpu(), port_dim, n_mid, action_dim)
        p15 = io_p[0, 15 * 256 : 16 * 256].to(dev)
        w15 = io_w[0, 15 * 256 : 16 * 256].to(dev)
        q_basis = torch.stack(
            [torch.where(p15 == (port_dim + am), w15, 0.0).reshape(16, 16) for am in range(action_dim)],
            dim=0,
        )
        res = _solve_poisson_fb_fields(q_basis)
        if len(_V8_FB_WALL_CACHE) >= 32:
            _V8_FB_WALL_CACHE.clear()
        _V8_FB_WALL_CACHE[ck] = res
        return res

    if u_len == 1 or bool((pos_m_u == pos_m_u[:1]).all().item()):
        m0_bytes = pos_m_u[0].detach().cpu().numpy().astype(np.float32).tobytes()
        vx_4, vy_4, vz_4 = _get_wall_fields(pos_src_u[0:1], m0_bytes)
        return _sample_basis4_points(vx_4, vy_4, vz_4, pos_mid_u[..., 0], pos_mid_u[..., 1], pos_mid_u[..., 2])

    out = torch.empty((u_len, n_mid, action_dim, 4), dtype=torch.float32, device=dev)
    groups: dict[bytes, list[int]] = {}
    m_cpu = pos_m_u.detach().cpu().numpy().astype(np.float32)
    for ui in range(u_len):
        groups.setdefault(m_cpu[ui].tobytes(), []).append(ui)
    for m_bytes, idxs in groups.items():
        idx_t = torch.tensor(idxs, dtype=torch.long, device=dev)
        u0 = idxs[0]
        vx_4, vy_4, vz_4 = _get_wall_fields(pos_src_u[u0 : u0 + 1], m_bytes)
        pm_g = pos_mid_u.index_select(0, idx_t)
        out[idx_t] = _sample_basis4_points(vx_4, vy_4, vz_4, pm_g[..., 0], pm_g[..., 1], pm_g[..., 2])
    return out.contiguous()


def permute_mac_v8_state_and_params(
    sb: dict[str, Any],
    pb: dict[str, Any],
    *,
    port_perm: torch.Tensor,
    action_perm: torch.Tensor,
) -> tuple[dict[str, Any], dict[str, Any]]:
    v7.sync_v7_W_T_from_L(sb)
    dev = sb["h"].device
    p_dim = int(pb["port_dim"])
    n_mid = int(pb["n_mid"])
    pp = port_perm.to(device=dev, dtype=torch.long)
    ap = action_perm.to(device=dev, dtype=torch.long)
    tis_perm = torch.cat([torch.arange(n_mid, dtype=torch.long, device=dev), n_mid + ap], dim=0)
    src_perm = torch.cat([pp, p_dim + tis_perm], dim=0)
    inv_src = torch.argsort(src_perm).to(torch.int16)

    sb_p: dict[str, Any] = {}
    for k, v in sb.items():
        if v is None or not isinstance(v, torch.Tensor):
            sb_p[k] = v
        elif k in ("W_T", "e_mat_T"):
            sb_p[k] = v[:, :, tis_perm].contiguous()
        elif k in ("h", "u", "e_rms", "u_free", "h_free", "vel_fb", "p", "vel_x", "vel_y", "vel_z", "g_nforce"):
            sb_p[k] = v[:, tis_perm].contiguous()
        elif k == "z_mot":
            sb_p[k] = v[:, ap].contiguous()
        else:
            sb_p[k] = v.clone()

    pb_p: dict[str, Any] = {}
    for k, v in pb.items():
        if v is None or not isinstance(v, torch.Tensor):
            pb_p[k] = v
        elif k == "pos_src_u":
            pb_p[k] = v[:, src_perm, :].contiguous()
        elif k in ("syn_ux_uT", "syn_uy_uT", "syn_uz_uT"):
            pb_p[k] = v[:, :, tis_perm].contiguous()
        elif k == "syn_nb_uT":
            pb_p[k] = inv_src[v.long()][:, :, tis_perm].contiguous()
        elif k in ("n_p4_b", "n_p2_b"):
            pb_p[k] = v[:, tis_perm, :].contiguous()
        elif k in ("syn_nb_m_u32", "fb_basis_u"):
            continue
        else:
            pb_p[k] = v.clone()

    if "grid_vx" in sb_p:
        v7.pack_v7_coalesced_buffers(sb_p, pb_p)
    else:
        _pack_v8_neural_only_buffers(sb_p, pb_p)
    pb_p["syn_nb_m_u32"] = _pack_v8_nb_u32(pb_p["syn_nb_uT"])
    if "fb_basis_u" in pb:
        pb_p["fb_basis_u"] = build_v8_fb_basis_u(
            pos_src_u=pb_p["pos_src_u"], port_dim=p_dim, n_mid=n_mid, action_dim=int(pb["action_dim"])
        )
    return sb_p, pb_p


def _sorted_sum4_torch(ex: torch.Tensor) -> torch.Tensor:
    s, _ = torch.sort(ex, dim=-1)
    return (s[..., 0] + s[..., 1]) + (s[..., 2] + s[..., 3])


def _solve_poisson_fb_torch(
    *,
    q_slice15_b: torch.Tensor,     # (B, 16, 16)
    px_t: torch.Tensor,
    py_t: torch.Tensor,
    pz_t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact 1-slice closed-box Poisson Green's function velocity v_fb & G2P sample at neuron coords."""
    vx_fb, vy_fb, vz_fb = _solve_poisson_fb_fields(q_slice15_b)

    px_c = torch.clamp(px_t, 0.03125, 0.96875)
    py_c = torch.clamp(py_t, 0.03125, 0.96875)
    pz_c = torch.clamp(pz_t, 0.03125, 0.96875)
    vel_fb_tis = torch.stack(
        [
            g16._torch_sample_box16_face(vx_fb, px_c, py_t, pz_t, "x"),
            g16._torch_sample_box16_face(vy_fb, px_t, py_c, pz_t, "y"),
            g16._torch_sample_box16_face(vz_fb, px_t, py_t, pz_c, "z"),
        ],
        dim=-1,
    )
    return vel_fb_tis, vx_fb, vy_fb, vz_fb


@torch.no_grad()
def run_mac_v8_rollout_torch(
    *,
    b_size: int,
    k_start: int,
    k_end: int,
    plastic: bool,
    omit_sensory: bool,
    frozen_fluid: bool = False,
    zero_fb_flow: bool = False,
    input_mode: str = "pulse",
    r_hit: float,
    r_miss: float,
    r_off: float,
    obs_unit: torch.Tensor,
    tgt_unit: torch.Tensor,
    rdy_unit: torch.Tensor,
    score_mask: torch.Tensor | None,
    gumbel_unit: torch.Tensor | None,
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
    """Exact pure-FP32 PyTorch reference matching `mac_v8_credit_g16_chunk` across Arms A/B/C."""
    arm_n = k8.normalize_v8_arm(param_bufs["arm"])
    arm_id = {"a": 0, "b": 1, "c": 2}[arm_n]
    im_norm = v6._normalize_input_mode(input_mode)
    dev = state_bufs["h"].device
    p_dim = int(param_bufs["port_dim"])
    n_mid = int(param_bufs["n_mid"])
    a_dim = int(param_bufs["action_dim"])

    v7.sync_v7_W_T_from_L(state_bufs)
    g_idx = param_bufs["geom_id_b"].long()
    pos_src = param_bufs["pos_src_u"].index_select(0, g_idx)
    pos_tis = pos_src[:, p_dim:, :]
    px_t, py_t, pz_t = pos_tis[..., 0], pos_tis[..., 1], pos_tis[..., 2]

    px_m, py_m, pz_m = px_t[:, :n_mid], py_t[:, :n_mid], pz_t[:, :n_mid]
    sx_p = torch.clamp(px_m * 16.0 - 0.5, 0.0, 15.0)
    sy_p = torch.clamp(py_m * 16.0 - 0.5, 0.0, 15.0)
    sz_p = torch.clamp(pz_m * 16.0 - 0.5, 0.0, 15.0)
    i0_p = torch.clamp(torch.floor(sx_p).to(torch.long), 0, 14); tx_p = sx_p - i0_p.to(torch.float32); i1_p = i0_p + 1
    j0_p = torch.clamp(torch.floor(sy_p).to(torch.long), 0, 14); ty_p = sy_p - j0_p.to(torch.float32); j1_p = j0_p + 1
    k0_p = torch.clamp(torch.floor(sz_p).to(torch.long), 0, 14); tz_p = sz_p - k0_p.to(torch.float32); k1_p = k0_p + 1
    wx0_p, wy0_p, wz0_p = 1.0 - tx_p, 1.0 - ty_p, 1.0 - tz_p
    p2g_idx_mid = torch.stack(
        [
            (i0_p << 8) | (j0_p << 4) | k0_p, (i0_p << 8) | (j0_p << 4) | k1_p,
            (i0_p << 8) | (j1_p << 4) | k0_p, (i0_p << 8) | (j1_p << 4) | k1_p,
            (i1_p << 8) | (j0_p << 4) | k0_p, (i1_p << 8) | (j0_p << 4) | k1_p,
            (i1_p << 8) | (j1_p << 4) | k0_p, (i1_p << 8) | (j1_p << 4) | k1_p,
        ],
        dim=-1,
    )
    p2g_w_mid = torch.stack(
        [
            wx0_p * wy0_p * wz0_p, wx0_p * wy0_p * tz_p, wx0_p * ty_p * wz0_p, wx0_p * ty_p * tz_p,
            tx_p * wy0_p * wz0_p,  tx_p * wy0_p * tz_p,  tx_p * ty_p * wz0_p,  tx_p * ty_p * tz_p,
        ],
        dim=-1,
    )

    io_port_b = param_bufs["io_cell_port_u"].index_select(0, g_idx)
    io_w_b = param_bufs["io_cell_w_u"].index_select(0, g_idx)
    safe_io_pid = io_port_b.clamp_min(0).long()
    io_port15 = io_port_b[:, 15 * 256 : 16 * 256]
    io_w15 = io_w_b[:, 15 * 256 : 16 * 256]

    syn_nb = param_bufs["syn_nb_uT"].index_select(0, g_idx).transpose(1, 2).long()
    b_idx = torch.arange(b_size, device=dev)[:, None, None]
    pos_nb = pos_src[b_idx, syn_nb]
    d_ji = pos_tis[:, :, None, :] - pos_nb
    d2_ji = (d_ji * d_ji).sum(dim=-1)
    inv_d_ji = torch.where(d2_ji > 1e-12, torch.rsqrt(d2_ji.clamp_min(1e-12)), 0.0)
    u_ji = d_ji * inv_d_ji[..., None]
    if quantize_u_s16:
        u_ji = torch.round(u_ji.clamp(-1.0, 1.0) * 32767.0) * (1.0 / 32767.0)

    W = state_bufs["W_T"].transpose(1, 2).clone()
    e_mat = state_bufs["e_mat_T"].transpose(1, 2).clone()
    h = state_bufs["h"].clone()
    u = state_bufs["u"].clone()
    u_bar = state_bufs["u_bar"].clone()
    e_rms = state_bufs["e_rms"].clone()
    z_mot = state_bufs["z_mot"].clone()
    f_mid_cur = state_bufs["g_nforce"][:, :n_mid, :3].clone()
    vel = torch.stack([state_bufs["vel_x"], state_bufs["vel_y"], state_bufs["vel_z"]], dim=-1)

    grid_p = state_bufs["grid_p"].reshape(b_size, 16, 16, 16).clone()
    grid_vx = state_bufs["grid_vx"].reshape(b_size, 16, 16, 16).clone()
    grid_vy = state_bufs["grid_vy"].reshape(b_size, 16, 16, 16).clone()
    grid_vz = state_bufs["grid_vz"].reshape(b_size, 16, 16, 16).clone()

    r_bar = state_bufs["r_bar"].clone()
    reward_sum = state_bufs["reward_sum"].clone()
    score_sum = state_bufs["score_sum"].clone()
    dead_cnt = state_bufs["dead_cnt"].clone()
    act_cnt = state_bufs["act_cnt"].clone()

    np4 = param_bufs["n_p4_b"]
    np2 = param_bufs["n_p2_b"]
    a_act = np4[:, :, 0]
    c_f_mid = np4[:, :n_mid, 1]
    om_lu = np4[:, :, 2]
    lam_e_tick = np4[:, :, 3][..., None]
    eta_w = np2[:, :, 0][..., None]
    lam_w = np2[:, :, 1][..., None]

    dt = param_bufs["dt_b"]
    mu_visc = param_bufs["mu_visc_b"]
    nu = param_bufs["nu_b"]
    cio_sp = param_bufs["c_io_s_pos_b"][:, None]
    cio_sn = param_bufs["c_io_s_neg_b"][:, None]
    cio_m = param_bufs["c_io_m_b"][:, None]
    lam_r = param_bufs["lam_r_b"]
    temp_act = param_bufs["temp_act_b"]
    aux2 = param_bufs["aux_p2_b"]
    aux3 = param_bufs["aux_p3_b"]
    aux4 = param_bufs["aux_p4_b"]
    aux5 = param_bufs["aux_p5_b"]

    acc_vx = torch.zeros((b_size,), dtype=torch.float32, device=dev)
    acc_vn = torch.zeros((b_size,), dtype=torch.float32, device=dev)
    max_w_v = W.abs().amax(dim=(1, 2)) if diag_max_w is None else diag_max_w.clone()

    d_ticks_t = param_bufs["d_ticks"].to(device=dev, dtype=torch.int32).reshape(b_size)
    max_d = int(d_ticks_t.max().item())
    b_world_idx = torch.arange(b_size, device=dev) % int(obs_unit.shape[1])

    px_c = torch.clamp(px_t, 0.03125, 0.96875)
    py_c = torch.clamp(py_t, 0.03125, 0.96875)
    pz_c = torch.clamp(pz_t, 0.03125, 0.96875)

    for k in range(int(k_start), int(k_end)):
        x_k = torch.zeros((b_size, p_dim), device=dev) if omit_sensory else obs_unit[k, b_world_idx]
        q_s = cio_sp * torch.clamp_min(x_k, 0.0) + cio_sn * torch.clamp_min(-x_k, 0.0)
        tgt_k = tgt_unit[k, b_world_idx].to(torch.int64)
        rdy_k = rdy_unit[k, b_world_idx].bool()
        sc_m = bool(score_mask[k].item()) if score_mask is not None else False
        gumb_k = gumbel_unit[k, b_world_idx] if gumbel_unit is not None else torch.zeros((b_size, a_dim), device=dev)

        for tau in range(max_d):
            active_b = tau < d_ticks_t
            act2 = active_b[:, None]
            act3 = active_b[:, None, None]
            act4 = active_b[:, None, None, None]
            is_commit_b = tau == (d_ticks_t - 1)
            x_tau = x_k if (im_norm == "clamped" or tau == 0) else torch.zeros_like(x_k)
            q_s_tau = q_s if (im_norm == "clamped" or tau == 0) else torch.zeros_like(q_s)

            if not frozen_fluid:
                q_m = cio_m * h[:, n_mid:]
                io_q = torch.cat([q_s_tau, q_m], dim=1)
                q_port_flat = torch.where(io_port_b >= 0, io_w_b * io_q.gather(1, safe_io_pid), 0.0)
                fc_x = torch.zeros((b_size, MAC_CELLS), dtype=torch.float32, device=dev)
                fc_y = torch.zeros((b_size, MAC_CELLS), dtype=torch.float32, device=dev)
                fc_z = torch.zeros((b_size, MAC_CELLS), dtype=torch.float32, device=dev)
                if bool((c_f_mid != 0.0).any().item()):
                    flat_idx = p2g_idx_mid.reshape(b_size, -1)
                    fc_x.scatter_add_(1, flat_idx, (p2g_w_mid * f_mid_cur[..., 0:1]).reshape(b_size, -1))
                    fc_y.scatter_add_(1, flat_idx, (p2g_w_mid * f_mid_cur[..., 1:2]).reshape(b_size, -1))
                    fc_z.scatter_add_(1, flat_idx, (p2g_w_mid * f_mid_cur[..., 2:3]).reshape(b_size, -1))
                p_n, vx_n, vy_n, vz_n = v7.mac_v7_step_torch(
                    vx=grid_vx, vy=grid_vy, vz=grid_vz,
                    fc_x=fc_x.reshape(b_size, 16, 16, 16),
                    fc_y=fc_y.reshape(b_size, 16, 16, 16),
                    fc_z=fc_z.reshape(b_size, 16, 16, 16),
                    q_port_grid=q_port_flat.reshape(b_size, 16, 16, 16),
                    dt=dt, mu_visc=mu_visc, nu=nu,
                )
                grid_p = torch.where(act4, p_n, grid_p)
                grid_vx = torch.where(act4, vx_n, grid_vx)
                grid_vy = torch.where(act4, vy_n, grid_vy)
                grid_vz = torch.where(act4, vz_n, grid_vz)

            vel_new = torch.stack(
                [
                    g16._torch_sample_box16_face(grid_vx, px_c, py_t, pz_t, "x"),
                    g16._torch_sample_box16_face(grid_vy, px_t, py_c, pz_t, "y"),
                    g16._torch_sample_box16_face(grid_vz, px_t, py_t, pz_c, "z"),
                ],
                dim=-1,
            )
            vel = torch.where(act3, vel_new, vel)
            vnorm = torch.sqrt((vel * vel).sum(dim=-1))
            acc_vx = torch.where(active_b, acc_vx + vel[:, :, 0].mean(dim=-1), acc_vx)
            acc_vn = torch.where(active_b, acc_vn + vnorm.mean(dim=-1), acc_vn)

            # Zero forward flow gating + bipolar leaky tanh
            src = torch.cat([x_tau, h], dim=1)
            src_nb = src[b_idx, syn_nb]
            m_mat = W * src_nb
            z_all = m_mat.sum(dim=-1)
            u_new = om_lu * u + z_all
            hp = torch.tanh(a_act * u_new)
            mot_out = u_new[:, n_mid:]

            if plastic:
                inv_D = (1.0 / d_ticks_t.to(torch.float32))[:, None, None]
                decay = torch.where(torch.full_like(lam_e_tick, tau == 0, dtype=torch.bool), 1.0 - lam_e_tick, 1.0)
                if arm_id < 2:
                    psi_mid = torch.tanh(a_act[:, :n_mid] * (u_new[:, :n_mid] - u_bar))
                    inc_mid = inv_D * psi_mid[..., None] * src_nb[:, :n_mid, :]
                    if bool(is_commit_b.any().item()):
                        lu_b = aux2[:, None]
                        u_bar_new = (1.0 - lu_b) * u_bar + lu_b * u_new[:, :n_mid]
                        u_bar = torch.where(is_commit_b[:, None], u_bar_new, u_bar)
                else:
                    inc_mid = inv_D * src_nb[:, :n_mid, :]
                inc_mot = inv_D * src_nb[:, n_mid:, :]
                inc_all = torch.cat([inc_mid, inc_mot], dim=1)
                e_new = decay * e_mat + inc_all
                e_mat = torch.where(act3, e_new, e_mat)

            if not frozen_fluid:
                j_mid = (m_mat[:, :n_mid, :, None] * u_ji[:, :n_mid, :, :]).sum(dim=2)
                jn = torch.sqrt((j_mid * j_mid).sum(dim=-1, keepdim=True))
                f_new = torch.where(
                    (hp[:, :n_mid, None] != 0.0) & (c_f_mid[..., None] != 0.0) & (jn > 0.0),
                    j_mid * (c_f_mid * hp[:, :n_mid] / (jn[..., 0] + 1e-8))[..., None],
                    0.0,
                )
                f_mid_cur = torch.where(act3[:, :1, :], f_new, f_mid_cur)

            h = torch.where(act2, hp, h)
            u = torch.where(act2, u_new, u)
            z_mot = torch.where(act2[:, :1], mot_out, z_mot)

            delta = torch.zeros((b_size,), device=dev)
            dm = torch.zeros((b_size, a_dim), device=dev)
            if bool(is_commit_b.any().item()):
                max_abs_l = z_mot.abs().amax(dim=-1)
                dead_b = rdy_k & (max_abs_l == 0.0)
                alive_rdy = rdy_k & (max_abs_l > 0.0)
                inv_t = (1.0 / temp_act.clamp_min(1e-4))[:, None]
                s_sc = z_mot * inv_t
                s_max = s_sc.amax(dim=-1, keepdim=True)
                ex = torch.exp(s_sc - s_max)
                z4 = _sorted_sum4_torch(ex)[:, None]
                pi_m = ex / z4
                q_m = (s_sc - s_max - torch.log(z4)) + gumb_k
                best_q, best_a = torch.max(q_m, dim=-1)
                tie_cnt = (q_m == best_q[:, None]).sum(dim=-1)
                hit = alive_rdy & (tie_cnt == 1) & (best_a == tgt_k)

                one_hot = torch.nn.functional.one_hot(best_a, num_classes=a_dim).to(torch.float32)
                dm = torch.where(alive_rdy[:, None], one_hot - pi_m, 0.0)
                r_env = torch.where(rdy_k, torch.where(hit, float(r_hit), float(r_miss)), float(r_off))
                reward_sum = torch.where(is_commit_b, reward_sum + r_env, reward_sum)
                if sc_m:
                    score_sum = torch.where(is_commit_b, score_sum + r_env, score_sum)
                dead_cnt = torch.where(is_commit_b & dead_b, dead_cnt + 1.0, dead_cnt)
                act_cnt = torch.where(is_commit_b & alive_rdy, act_cnt + (z_mot > 0.0).float().sum(dim=-1), act_cnt)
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
                    vel_fb_b = torch.zeros((b_size, N_TIS, 3), dtype=torch.float32, device=dev)
                    if (not frozen_fluid) and (not zero_fb_flow) and (arm_id >= 1):
                        q_fb_m = aux4[:, None] * delta[:, None] * dm  # (B, 4)
                        pid_off = (io_port15 - MAX_P).clamp_min(0).long()
                        q_s15 = torch.where(io_port15 >= MAX_P, io_w15 * q_fb_m.gather(1, pid_off), 0.0)
                        vel_fb_b, vx_fb, vy_fb, vz_fb = _solve_poisson_fb_torch(
                            q_slice15_b=q_s15.reshape(b_size, 16, 16), px_t=px_t, py_t=py_t, pz_t=pz_t,
                        )
                        grid_vx = torch.where(do_w_b[:, None, None, None], grid_vx + vx_fb, grid_vx)
                        grid_vy = torch.where(do_w_b[:, None, None, None], grid_vy + vy_fb, grid_vy)
                        grid_vz = torch.where(do_w_b[:, None, None, None], grid_vz + vz_fb, grid_vz)

                    h_post_all = h.clone()
                    L_nudge_mid = torch.zeros((b_size, n_mid), dtype=torch.float32, device=dev)
                    if arm_id == 2:
                        u_free = u.clone()
                        h_free = h.clone()
                        kap = aux2
                        if bool((kap != 0.0).any().item()):
                            vf_hat = vel_fb_b / torch.sqrt((vel_fb_b * vel_fb_b).sum(dim=-1, keepdim=True) + 1.0)
                            alpha_fb_mid = (vf_hat[:, :n_mid, None, :] * u_ji[:, :n_mid, :, :]).sum(dim=-1)
                            W_mid_eff = W[:, :n_mid, :] + kap[:, None, None] * alpha_fb_mid
                            u_nudge = u_free.clone()
                            h_nudge = h_free.clone()
                            x_zero = torch.zeros((b_size, p_dim), dtype=torch.float32, device=dev)
                            for _ns in range(K_NUDGE):
                                src_n = torch.cat([x_zero, h_nudge], dim=1)
                                snb_n = src_n[b_idx, syn_nb]
                                z_mid_n = (W_mid_eff * snb_n[:, :n_mid, :]).sum(dim=-1)
                                z_mot_n = (W[:, n_mid:, :] * snb_n[:, n_mid:, :]).sum(dim=-1) + (kap * delta)[:, None] * dm
                                z_tot_n = torch.cat([z_mid_n, z_mot_n], dim=1)
                                u_nudge = om_lu * u_nudge + z_tot_n
                                h_nudge = torch.tanh(a_act * u_nudge)
                            nudge_active = do_w_b & (kap != 0.0)
                            L_nudge_mid = torch.where(nudge_active[:, None], h_nudge[:, :n_mid] - h_free[:, :n_mid], 0.0)
                        h_post_all = h_free

                    e_tilde_mid = e_mat[:, :n_mid, :]
                    e_tilde_mot = dm[:, :, None] * e_mat[:, n_mid:, :]
                    e_tilde = torch.cat([e_tilde_mid, e_tilde_mot], dim=1)
                    ms = (e_tilde * e_tilde).mean(dim=-1)
                    e_rms_cand = (1.0 - lam_r[:, None]) * e_rms + lam_r[:, None] * ms
                    e_rms = torch.where(do_w_b[:, None], e_rms_cand, e_rms)
                    e_hat = e_tilde / (torch.sqrt(e_rms_cand) + 1e-6)[..., None]

                    if arm_id == 0:
                        v_hat = vel[:, :n_mid, :] / torch.sqrt((vel[:, :n_mid, :] ** 2).sum(dim=-1, keepdim=True) + 1.0)
                        af = (v_hat[:, :, None, :] * u_ji[:, :n_mid, :, :]).sum(dim=-1)
                        drv_mid = delta[:, None, None] * (1.0 + aux3[:, None, None] * af) * e_hat[:, :n_mid, :]
                    elif arm_id == 1:
                        vf_hat = vel_fb_b[:, :n_mid, :] / torch.sqrt((vel_fb_b[:, :n_mid, :] ** 2).sum(dim=-1, keepdim=True) + 1.0)
                        af = (vf_hat[:, :, None, :] * u_ji[:, :n_mid, :, :]).sum(dim=-1)
                        drv_mid = ((aux5 * delta)[:, None, None] + aux3[:, None, None] * af) * e_hat[:, :n_mid, :]
                    else:
                        head_sig = (aux5 * delta)[:, None] * h_post_all[:, :n_mid] + aux3[:, None] * L_nudge_mid
                        drv_mid = head_sig[..., None] * e_hat[:, :n_mid, :]

                    drv_mot = delta[:, None, None] * e_hat[:, n_mid:, :]
                    drv_all = torch.cat([drv_mid, drv_mot], dim=1)
                    decay_oja = 1.0 - lam_w * (h_post_all * h_post_all)[..., None]
                    w_new = decay_oja * W + eta_w * torch.tanh(drv_all)
                    W = torch.where(do_w_b[:, None, None], w_new, W)
                    max_w_v = torch.where(do_w_b, torch.maximum(max_w_v, W.abs().amax(dim=(1, 2))), max_w_v)

    state_bufs["W_T"].copy_(W.transpose(1, 2))
    state_bufs["e_mat_T"].copy_(e_mat.transpose(1, 2))
    v7.pack_v7_coalesced_buffers(state_bufs, param_bufs)
    state_bufs["h"].copy_(h)
    state_bufs["u"].copy_(u)
    state_bufs["u_bar"].copy_(u_bar)
    state_bufs["e_rms"].copy_(e_rms)
    state_bufs["z_mot"].copy_(z_mot)
    state_bufs["g_nforce"][:, :n_mid, :3].copy_(f_mid_cur)
    state_bufs["p"].copy_(g16._torch_sample_box16_p(grid_p, px_t, py_t, pz_t))
    state_bufs["vel_x"].copy_(vel[..., 0])
    state_bufs["vel_y"].copy_(vel[..., 1])
    state_bufs["vel_z"].copy_(vel[..., 2])
    state_bufs["grid_p"].copy_(grid_p.reshape(b_size, MAC_CELLS))
    state_bufs["grid_vx"].copy_(grid_vx.reshape(b_size, MAC_CELLS))
    state_bufs["grid_vy"].copy_(grid_vy.reshape(b_size, MAC_CELLS))
    state_bufs["grid_vz"].copy_(grid_vz.reshape(b_size, MAC_CELLS))
    state_bufs["r_bar"].copy_(r_bar)
    state_bufs["reward_sum"].copy_(reward_sum)
    state_bufs["score_sum"].copy_(score_sum)
    state_bufs["dead_cnt"].copy_(dead_cnt)
    state_bufs["act_cnt"].copy_(act_cnt)
    if diag_acc is not None:
        diag_acc[:, 0].add_(acc_vx)
        diag_acc[:, 1].add_(acc_vn)
    if diag_max_w is not None:
        diag_max_w.copy_(max_w_v)


@torch.no_grad()
def run_mac_v8_rollout_cuda(
    *,
    b_size: int,
    k_start: int,
    k_end: int,
    plastic: bool,
    omit_sensory: bool,
    frozen_fluid: bool = False,
    zero_fb_flow: bool = False,
    input_mode: str = "pulse",
    gpu_profile: str = "auto",
    r_hit: float,
    r_miss: float,
    r_off: float,
    obs_unit: torch.Tensor,
    tgt_unit: torch.Tensor,
    rdy_unit: torch.Tensor,
    score_mask: torch.Tensor | None,
    gumbel_unit: torch.Tensor | None,
    shuffled_rewards: torch.Tensor | None,
    state_bufs: dict[str, Any],
    param_bufs: dict[str, Any],
    rec_rew: torch.Tensor | None = None,
    rec_cm: torch.Tensor | None = None,
    rec_ht: torch.Tensor | None = None,
    diag_acc: torch.Tensor | None = None,
    diag_max_w: torch.Tensor | None = None,
    chunk_trials: int = 0,
    need_fluid_out: bool = True,
    sync_weights: bool = True,
) -> dict[str, Any]:
    dev = state_bufs["h"].device
    assert dev.type == "cuda"
    arm_n = k8.normalize_v8_arm(param_bufs["arm"])
    im_norm = v6._normalize_input_mode(input_mode)
    collect_diag = (diag_acc is not None) or (diag_max_w is not None)
    fast_neural = (arm_n in ("b", "c")) and (not bool(need_fluid_out)) and (not collect_diag)
    props = torch.cuda.get_device_properties(0 if dev.index is None else int(dev.index))
    nvrtc, nvcuda, nvrtc_name = v7._init_nvrtc()
    _, fn, attrs = k8.get_v8_nvrtc_kernel(
        arm=arm_n, plastic=plastic, collect_diag=collect_diag,
        frozen_fluid=frozen_fluid, zero_fb_flow=zero_fb_flow,
        input_mode=im_norm, gpu_profile=gpu_profile, fast_neural=fast_neural,
        nvrtc=nvrtc, nvcuda=nvcuda, nvrtc_name=nvrtc_name, props=props,
    )

    k0, k1 = int(k_start), int(k_end)
    if k1 <= k0:
        return attrs
    max_d = int(param_bufs["d_ticks"].max().item())
    res_prof = str(attrs.get("profile", k8.resolve_v8_gpu_profile(gpu_profile, props)))
    eff_chunk = (
        int(chunk_trials)
        if int(chunk_trials) > 0
        else k8.suggest_v8_chunk_trials(
            max_d, arm=arm_n, gpu_profile=res_prof, b_size=int(b_size), total_ticks=k1 - k0, fast_neural=fast_neural
        )
    )
    b_unit = int(obs_unit.shape[1])
    b_threads = int(attrs["block_threads"])
    dyn_smem = int(attrs["dyn_smem_bytes"])
    stream_ptr = ctypes.c_void_p(int(torch.cuda.current_stream(dev).cuda_stream))

    def _p(t: torch.Tensor | None) -> int:
        return int(t.data_ptr()) if t is not None else 0

    d_ticks_t = param_bufs["d_ticks"].to(device=dev, dtype=torch.int32).reshape(b_size).contiguous()
    obs_c = obs_unit.to(dtype=torch.float32).contiguous()
    tgt_c = tgt_unit.to(dtype=torch.int32).contiguous()
    rdy_c = rdy_unit.to(dtype=torch.uint8).contiguous()
    mask_c = score_mask.to(dtype=torch.uint8).contiguous() if score_mask is not None else None
    gumb_c = gumbel_unit.to(dtype=torch.float32).contiguous() if gumbel_unit is not None else None
    shuf_c = shuffled_rewards.to(dtype=torch.float32).contiguous() if shuffled_rewards is not None else None

    if fast_neural:
        if "syn_nb_m_u32" not in param_bufs:
            param_bufs["syn_nb_m_u32"] = _pack_v8_nb_u32(param_bufs["syn_nb_uT"])
        if "fb_basis_u" not in param_bufs:
            param_bufs["fb_basis_u"] = build_v8_fb_basis_u(
                pos_src_u=param_bufs["pos_src_u"],
                port_dim=int(param_bufs["port_dim"]),
                n_mid=int(param_bufs["n_mid"]),
                action_dim=int(param_bufs["action_dim"]),
            )

    for cs in range(k0, k1, eff_chunk):
        ce = min(k1, cs + eff_chunk)
        if fast_neural:
            vals: list[Any] = [
                ctypes.c_int(cs), ctypes.c_int(ce), ctypes.c_int(int(b_size)),
                ctypes.c_int(int(param_bufs["n_mid"])), ctypes.c_int(int(param_bufs["n_tis"])),
                ctypes.c_int(int(param_bufs["n_src"])), ctypes.c_int(int(param_bufs["port_dim"])),
                ctypes.c_int(int(param_bufs["action_dim"])),
                ctypes.c_uint64(_p(d_ticks_t)),
                ctypes.c_int(1 if omit_sensory else 0),
                ctypes.c_int(1 if shuf_c is not None else 0),
                ctypes.c_float(float(r_hit)), ctypes.c_float(float(r_miss)), ctypes.c_float(float(r_off)),
                ctypes.c_uint64(_p(obs_c)), ctypes.c_uint64(_p(tgt_c)), ctypes.c_uint64(_p(rdy_c)),
                ctypes.c_uint64(_p(mask_c)), ctypes.c_uint64(_p(gumb_c)), ctypes.c_int(b_unit),
                ctypes.c_uint64(_p(shuf_c)), ctypes.c_uint64(_p(param_bufs["geom_id_b"])),
                ctypes.c_uint64(_p(param_bufs["syn_nb_m_u32"])),
                ctypes.c_uint64(_p(param_bufs["syn_u4_mL"])), ctypes.c_uint64(_p(state_bufs["W_mL"])), ctypes.c_uint64(_p(state_bufs["e_mL"])),
                ctypes.c_uint64(_p(param_bufs["syn_u4_aL"])), ctypes.c_uint64(_p(state_bufs["W_aL"])), ctypes.c_uint64(_p(state_bufs["e_aL"])),
                ctypes.c_uint64(_p(param_bufs["fb_basis_u"])),
                ctypes.c_uint64(_p(param_bufs["lam_r_b"])), ctypes.c_uint64(_p(param_bufs["temp_act_b"])),
                ctypes.c_uint64(_p(param_bufs["aux_p2_b"])), ctypes.c_uint64(_p(param_bufs["aux_p3_b"])),
                ctypes.c_uint64(_p(param_bufs["aux_p4_b"])), ctypes.c_uint64(_p(param_bufs["aux_p5_b"])),
                ctypes.c_uint64(_p(state_bufs["h"])), ctypes.c_uint64(_p(state_bufs["u"])),
                ctypes.c_uint64(_p(state_bufs["u_bar"])), ctypes.c_uint64(_p(state_bufs["e_rms"])),
                ctypes.c_uint64(_p(state_bufs["z_mot"])),
                ctypes.c_uint64(_p(state_bufs["r_bar"])), ctypes.c_uint64(_p(state_bufs["reward_sum"])),
                ctypes.c_uint64(_p(state_bufs["score_sum"])), ctypes.c_uint64(_p(state_bufs["dead_cnt"])), ctypes.c_uint64(_p(state_bufs["act_cnt"])),
                ctypes.c_uint64(_p(rec_rew)), ctypes.c_uint64(_p(rec_cm)), ctypes.c_uint64(_p(rec_ht)),
                ctypes.c_uint64(_p(param_bufs["n_p4_b"])), ctypes.c_uint64(_p(param_bufs["n_p2_b"])),
            ]
        else:
            vals = [
                ctypes.c_int(cs), ctypes.c_int(ce), ctypes.c_int(int(b_size)),
                ctypes.c_int(int(param_bufs["n_mid"])), ctypes.c_int(int(param_bufs["n_tis"])),
                ctypes.c_int(int(param_bufs["n_src"])), ctypes.c_int(int(param_bufs["port_dim"])),
                ctypes.c_int(int(param_bufs["action_dim"])),
                ctypes.c_uint64(_p(d_ticks_t)),
                ctypes.c_int(1 if omit_sensory else 0),
                ctypes.c_int(1 if shuf_c is not None else 0),
                ctypes.c_float(float(r_hit)), ctypes.c_float(float(r_miss)), ctypes.c_float(float(r_off)),
                ctypes.c_uint64(_p(obs_c)), ctypes.c_uint64(_p(tgt_c)), ctypes.c_uint64(_p(rdy_c)),
                ctypes.c_uint64(_p(mask_c)), ctypes.c_uint64(_p(gumb_c)), ctypes.c_int(b_unit),
                ctypes.c_uint64(_p(shuf_c)), ctypes.c_uint64(_p(param_bufs["geom_id_b"])),
                ctypes.c_uint64(_p(param_bufs["pos_src_u"])),
                ctypes.c_uint64(_p(param_bufs["syn_u4_mL"])), ctypes.c_uint64(_p(state_bufs["W_mL"])), ctypes.c_uint64(_p(state_bufs["e_mL"])),
                ctypes.c_uint64(_p(param_bufs["syn_u4_aL"])), ctypes.c_uint64(_p(state_bufs["W_aL"])), ctypes.c_uint64(_p(state_bufs["e_aL"])),
                ctypes.c_uint64(_p(param_bufs["dt_b"])), ctypes.c_uint64(_p(param_bufs["mu_visc_b"])), ctypes.c_uint64(_p(param_bufs["nu_b"])),
                ctypes.c_uint64(_p(param_bufs["c_io_s_pos_b"])), ctypes.c_uint64(_p(param_bufs["c_io_s_neg_b"])), ctypes.c_uint64(_p(param_bufs["c_io_m_b"])),
                ctypes.c_uint64(_p(param_bufs["lam_r_b"])), ctypes.c_uint64(_p(param_bufs["temp_act_b"])),
                ctypes.c_uint64(_p(param_bufs["aux_p2_b"])), ctypes.c_uint64(_p(param_bufs["aux_p3_b"])),
                ctypes.c_uint64(_p(param_bufs["aux_p4_b"])), ctypes.c_uint64(_p(param_bufs["aux_p5_b"])),
                ctypes.c_uint64(_p(state_bufs["h"])), ctypes.c_uint64(_p(state_bufs["u"])),
                ctypes.c_uint64(_p(state_bufs["u_bar"])), ctypes.c_uint64(_p(state_bufs["e_rms"])),
                ctypes.c_uint64(_p(state_bufs["u_free"])), ctypes.c_uint64(_p(state_bufs["h_free"])),
                ctypes.c_uint64(_p(state_bufs["vel_fb"])),
                ctypes.c_uint64(_p(state_bufs["z_mot"])), ctypes.c_uint64(_p(state_bufs["p"])),
                ctypes.c_uint64(_p(state_bufs["vel_x"])), ctypes.c_uint64(_p(state_bufs["vel_y"])), ctypes.c_uint64(_p(state_bufs["vel_z"])),
                ctypes.c_uint64(_p(state_bufs["grid_p"])), ctypes.c_uint64(_p(state_bufs["grid_vx"])),
                ctypes.c_uint64(_p(state_bufs["grid_vy"])), ctypes.c_uint64(_p(state_bufs["grid_vz"])),
                ctypes.c_uint64(_p(state_bufs["r_bar"])), ctypes.c_uint64(_p(state_bufs["reward_sum"])),
                ctypes.c_uint64(_p(state_bufs["score_sum"])), ctypes.c_uint64(_p(state_bufs["dead_cnt"])), ctypes.c_uint64(_p(state_bufs["act_cnt"])),
                ctypes.c_uint64(_p(rec_rew)), ctypes.c_uint64(_p(rec_cm)), ctypes.c_uint64(_p(rec_ht)),
                ctypes.c_uint64(_p(diag_acc)), ctypes.c_uint64(_p(diag_max_w)),
                ctypes.c_uint64(_p(param_bufs["p2g_csr_off_u"])), ctypes.c_uint64(_p(param_bufs["p2g_csr_n_u"])), ctypes.c_uint64(_p(param_bufs["p2g_csr_w_u"])),
                ctypes.c_uint64(_p(param_bufs["g2p_f4_u"])),
                ctypes.c_uint64(_p(state_bufs["g_nforce"])), ctypes.c_uint64(_p(state_bufs["g_fc"])), ctypes.c_uint64(_p(state_bufs["g_adv_xy"])),
                ctypes.c_uint64(_p(param_bufs["io_cell_port_u"])), ctypes.c_uint64(_p(param_bufs["io_cell_w_u"])),
                ctypes.c_uint64(_p(param_bufs["n_p4_b"])), ctypes.c_uint64(_p(param_bufs["n_p2_b"])),
            ]
        kparams = (ctypes.c_void_p * len(vals))(*[ctypes.cast(ctypes.pointer(v), ctypes.c_void_p) for v in vals])
        rc = nvcuda.cuLaunchKernel(fn, int(b_size), 1, 1, b_threads, 1, 1, dyn_smem, stream_ptr, kparams, None)
        assert rc == 0, f"cuLaunchKernel failed for V8 arm={arm_n} (fast={fast_neural}): rc={rc}"
    if sync_weights:
        v7.sync_v7_W_T_from_L(state_bufs)
    return attrs


def eval_v8_candidates(
    *,
    cand_vecs: torch.Tensor,
    arm: str,
    birth_seeds_reps: list[int],
    stream_dev: Any,
    score_mask: torch.Tensor,
    gumbel_unit: torch.Tensor,
    chunk_trials: int,
    max_d_ticks: int,
    input_mode: str = "pulse",
    gpu_profile: str = "auto",
    device: torch.device,
) -> torch.Tensor:
    arm_n = k8.normalize_v8_arm(arm)
    im_norm = v6._normalize_input_mode(input_mode)
    n_dev = int(stream_dev.b_unit)
    n_reps = len(birth_seeds_reps)
    c_tot = int(cand_vecs.shape[0])
    scores = torch.full((c_tot,), -1e6, dtype=torch.float32)

    dec = decode_v8_genome(cand_vecs, arm=arm_n)
    d_cands = dec["d_ticks"]
    d_raw = dec["d_ticks_raw"]
    fin_mask = torch.isfinite(cand_vecs).all(dim=-1)
    for k_d, v_d in dec.items():
        if k_d != "d_ticks":
            v_fin = torch.isfinite(v_d)
            while v_fin.ndim > fin_mask.ndim:
                v_fin = v_fin.all(dim=-1)
            fin_mask = fin_mask & v_fin
    valid_mask = fin_mask & (d_raw <= float(max_d_ticks))

    valid_idxs = [ci for ci in range(c_tot) if bool(valid_mask[ci].item())]
    valid_idxs.sort(key=lambda ci: (-int(d_cands[ci].item()), ci))

    res_prof = gpu_profile
    if device.type == "cuda":
        res_prof = k8.resolve_v8_gpu_profile(
            gpu_profile, torch.cuda.get_device_properties(0 if device.index is None else int(device.index))
        )
    per_cand_n = max(1, n_dev * n_reps)
    ready_cnt_u = (stream_dev.ready_unit.bool() & score_mask[:, None].bool()).to(torch.float32).sum(dim=0).clamp_min(1.0)
    use_fast_b = arm_n in ("b", "c")

    pos = 0
    while pos < len(valid_idxs):
        batch_max_d = int(d_cands[valid_idxs[pos]].item())
        max_eval_b = k8.suggest_v8_max_eval_b(
            batch_max_d, gpu_profile=res_prof, n_dev=n_dev, n_reps=n_reps, fast_neural=use_fast_b
        )
        c_per_sub = max(1, max_eval_b // per_cand_n)
        sub_cs = valid_idxs[pos : pos + c_per_sub]
        pos += len(sub_cs)
        nc = len(sub_cs)
        b_sub = nc * per_cand_n
        sub_idx_t = torch.tensor(sub_cs, dtype=torch.long)
        batched_g = cand_vecs[sub_idx_t][:, None, :].expand(nc, per_cand_n, int(cand_vecs.shape[1])).reshape(b_sub, -1).contiguous()
        b_seeds_sub = [int(bs) + wi for _ in range(nc) for bs in birth_seeds_reps for wi in range(n_dev)]
        sb, pb = init_mac_v8_batch(
            raw_genomes=batched_g, birth_seeds=b_seeds_sub,
            arm=arm_n, r_bar_init=float(stream_dev.r_off),
            port_dim=int(stream_dev.port_dim), action_dim=int(stream_dev.action_dim),
            device=device, need_fluid_out=(not use_fast_b),
        )
        run_mac_v8_rollout_cuda(
            b_size=b_sub, k_start=0, k_end=int(stream_dev.total_ticks),
            plastic=True, omit_sensory=False, input_mode=im_norm, gpu_profile=res_prof,
            r_hit=stream_dev.r_hit, r_miss=stream_dev.r_miss, r_off=stream_dev.r_off,
            obs_unit=stream_dev.obs_unit, tgt_unit=stream_dev.target_unit, rdy_unit=stream_dev.ready_unit,
            score_mask=score_mask, gumbel_unit=gumbel_unit, shuffled_rewards=None,
            state_bufs=sb, param_bufs=pb, chunk_trials=chunk_trials,
            need_fluid_out=(not use_fast_b), sync_weights=False,
        )
        sc_mat = (sb["score_sum"].reshape(nc, n_reps, n_dev) / ready_cnt_u[None, None, :]).reshape(nc, per_cand_n)
        means = sc_mat.mean(dim=-1).cpu()
        for li, ci in enumerate(sub_cs):
            v_s = float(means[li].item())
            if math.isfinite(v_s):
                scores[ci] = v_s
    return scores


def _zero_v8_genes(raw_g: torch.Tensor, key_names: tuple[str, ...], *, arm: str) -> torch.Tensor:
    arm_n = k8.normalize_v8_arm(arm)
    out = raw_g.clone()
    cf_idx = (3, 15 + 5 + 2, 27 + 5 + 2, 39 + 5 + 2)
    simple_idx: dict[str, tuple[int, ...]] = {
        "c_f": cf_idx,
        "c_io_s_pos": (8,),
        "c_io_s_neg": (9,),
        "c_io_m": (10,),
        "c_fb": (54,) if arm_n in ("b", "c") else (),
        "beta_nudge": (53,) if arm_n == "c" else (),
    }
    for name in key_names:
        if name == "kappa_nudge":
            if arm_n == "c":
                out[..., 52] = -30.0
        elif name in simple_idx:
            for idx in simple_idx[name]:
                out[..., idx] = 0.0
        else:
            raise KeyError(f"Unknown V8 zero-gene key: {name!r}")
    return out


@torch.no_grad()
def _capture_steady_v8_fields(
    *,
    genome: torch.Tensor,
    arm: str,
    stream: Any,
    gumbel_unit: torch.Tensor,
    train_seed: int,
    input_mode: str,
    gpu_profile: str,
    device: torch.device,
    k_snap: int = 100,
) -> dict[str, torch.Tensor]:
    arm_n = k8.normalize_v8_arm(arm)
    b_snap = min(4, int(stream.b_unit))
    k_run = max(1, min(int(k_snap), int(stream.total_ticks)))
    g_batch = genome.to(device=device, dtype=torch.float32)[None, :].expand(b_snap, int(genome.numel())).contiguous()
    b_seeds = [90_000 + int(train_seed) * 100 + w for w in range(b_snap)]
    sb, pb = init_mac_v8_batch(
        raw_genomes=g_batch, birth_seeds=b_seeds, arm=arm_n, r_bar_init=float(stream.r_off),
        port_dim=int(stream.port_dim), action_dim=int(stream.action_dim), device=device,
    )
    run_mac_v8_rollout_cuda(
        b_size=b_snap, k_start=0, k_end=k_run, plastic=True, omit_sensory=False,
        input_mode=input_mode, gpu_profile=gpu_profile,
        r_hit=stream.r_hit, r_miss=stream.r_miss, r_off=stream.r_off,
        obs_unit=stream.obs_unit[:k_run, :b_snap].contiguous(),
        tgt_unit=stream.target_unit[:k_run, :b_snap].contiguous(),
        rdy_unit=stream.ready_unit[:k_run, :b_snap].contiguous(),
        score_mask=None, gumbel_unit=gumbel_unit[:k_run, :b_snap].contiguous(),
        shuffled_rewards=None, state_bufs=sb, param_bufs=pb, chunk_trials=k_run,
    )
    return {fk: sb[fk].mean(dim=0).detach().cpu() for fk in ("grid_p", "grid_vx", "grid_vy", "grid_vz")}


def _measure_live_v8_flow(
    *,
    world_tag: str,
    genome: torch.Tensor,
    arm: str,
    input_mode: str,
    gpu_profile: str,
    device: torch.device,
) -> dict[str, Any]:
    arm_n = k8.normalize_v8_arm(arm)
    im_norm = v6._normalize_input_mode(input_mode)
    s_par = v9_ga.build_v9_stream(world_tag, [101, 202, 303, 404], split="dev", era_len=1200, device=device)
    gumb = sample_gumbel_stream(40, 4, 4, seed=7771, device=device)
    b_seeds = [5111, 5112, 5113, 5114]
    raw_live = genome.to(torch.float32)[None, :].repeat(4, 1)
    sb_l, pb_l = init_mac_v8_batch(raw_genomes=raw_live, birth_seeds=b_seeds, arm=arm_n, r_bar_init=float(s_par.r_off), device=device)
    vxs, vys, vzs, vels, vx_t_means = [], [], [], [], []
    for k_t in range(20):
        run_mac_v8_rollout_cuda(
            b_size=4, k_start=k_t, k_end=k_t + 1, plastic=True, omit_sensory=False,
            input_mode=im_norm, gpu_profile=gpu_profile,
            r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
            obs_unit=s_par.obs_unit[:20], tgt_unit=s_par.target_unit[:20], rdy_unit=s_par.ready_unit[:20],
            score_mask=None, gumbel_unit=gumb[:20], shuffled_rewards=None, state_bufs=sb_l, param_bufs=pb_l, chunk_trials=1,
        )
        gvx = sb_l["grid_vx"].reshape(4, 16, 16, 16)
        vxs.append(gvx.clone())
        vys.append(sb_l["grid_vy"].reshape(4, 16, 16, 16).clone())
        vzs.append(sb_l["grid_vz"].reshape(4, 16, 16, 16).clone())
        vels.append(torch.stack([sb_l["vel_x"], sb_l["vel_y"], sb_l["vel_z"]], dim=-1).clone())
        vx_t_means.append(float(gvx[:, 1:, :, :].mean().item()))

    vx_ef, vy_ef, vz_ef, div_r, curl_r = g16._compute_box16_vorticity_and_energy(
        torch.stack(vxs, 0), torch.stack(vys, 0), torch.stack(vzs, 0)
    )
    sp_div = v7.v4._compute_spatial_dir_diversity(torch.stack(vels, 0))
    vn_l = torch.sqrt(sb_l["vel_x"] ** 2 + sb_l["vel_y"] ** 2 + sb_l["vel_z"] ** 2)
    pos_x_l = pb_l["pos_src_u"][pb_l["geom_id_b"].long(), 16:, 0]
    vx_arr = np.array(vx_t_means, dtype=np.float64)
    vx_m = float(vx_arr.mean())
    cv_vx = float(vx_arr.std()) / (abs(vx_m) + 1e-6)

    obs_sil = torch.zeros((40, 4, 16), dtype=torch.float32, device=device)
    rdy_sil = torch.zeros((40, 4), dtype=torch.uint8, device=device)
    run_mac_v8_rollout_cuda(
        b_size=4, k_start=0, k_end=40, plastic=False, omit_sensory=True,
        input_mode=im_norm, gpu_profile=gpu_profile,
        r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
        obs_unit=obs_sil, tgt_unit=s_par.target_unit[:40, :4].contiguous(), rdy_unit=rdy_sil,
        score_mask=None, gumbel_unit=gumb, shuffled_rewards=None, state_bufs=sb_l, param_bufs=pb_l, chunk_trials=40,
    )
    vn_sil = torch.sqrt(sb_l["vel_x"] ** 2 + sb_l["vel_y"] ** 2 + sb_l["vel_z"] ** 2)
    return {
        "v_front": round(float(vn_l[pos_x_l < 0.25].mean().item()), 5),
        "v_mid": round(float(vn_l[(pos_x_l >= 0.35) & (pos_x_l <= 0.65)].mean().item()), 5),
        "v_mot": round(float(vn_l[:, N_MID:].mean().item()), 5),
        "vx_mean": round(vx_m, 5), "cv_vx": round(cv_vx, 4),
        "ex": round(vx_ef, 4), "ey": round(vy_ef, 4), "ez": round(vz_ef, 4),
        "div_rms": round(div_r, 6), "curl_rms": round(curl_r, 5), "sp_dir_div": round(sp_div, 4),
        "drain_max_h": float(sb_l["h"].abs().max().item()),
        "drain_max_v": float(vn_sil.max().item()),
        "drain_max_p": float(sb_l["grid_p"].abs().max().item()),
    }


def preflight_verify_v8(
    device: torch.device,
    *,
    arm: str = "b",
    world_tag: str = "mirror_a4",
    input_mode: str = "pulse",
    gpu_profile: str = "auto",
    bench_gen: bool = True,
) -> dict[str, Any]:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    arm_n = k8.normalize_v8_arm(arm)
    im_norm = v6._normalize_input_mode(input_mode)
    props = torch.cuda.get_device_properties(0 if device.index is None else int(device.index))
    res_prof = k8.resolve_v8_gpu_profile(gpu_profile, props)
    nvrtc, nvcuda, nvrtc_name = v7._init_nvrtc()
    print(f"\n=== MAC_V8 Stage-1 Preflight [arm={arm_n} | world={world_tag} | input={im_norm} | profile={res_prof} (req={gpu_profile}) | gpu={props.name}] ===", flush=True)

    # 1) Compile variants & assert 0B spill
    var_attrs: dict[str, Any] = {}
    for fast_opt in ((False, True) if arm_n in ("b", "c") else (False,)):
        for pl_k, dg_k, fr_k, zfb_k in (
            (1, 0, 0, 0), (1, 1, 0, 0), (0, 0, 0, 0), (1, 0, 1, 0), (1, 0, 0, 1)
        ):
            if arm_n == "a" and zfb_k == 1:
                continue
            if fast_opt and dg_k == 1:
                continue
            _, _, ka = k8.get_v8_nvrtc_kernel(
                arm=arm_n, plastic=bool(pl_k), collect_diag=bool(dg_k),
                frozen_fluid=bool(fr_k), zero_fb_flow=bool(zfb_k),
                input_mode=im_norm, gpu_profile=gpu_profile, fast_neural=fast_opt,
                nvrtc=nvrtc, nvcuda=nvcuda, nvrtc_name=nvrtc_name, props=props,
            )
            tag = f"{'fast_' if fast_opt else ''}pl{pl_k}_dg{dg_k}_fr{fr_k}_zfb{zfb_k}"
            var_attrs[tag] = ka
            print(
                f"  kernel v8_{arm_n}_{tag} [{ka['profile']}]: bt={ka['block_threads']}, regs={ka['num_regs']}, "
                f"shm={ka['shared_bytes']}B, spill={ka['local_spill_bytes']}B, blks/SM={ka['active_blks_per_sm']}",
                flush=True,
            )

    # 2) Build test stream & MultiNuclei heterogeneous regime builder
    s_par = v9_ga.build_v9_stream(world_tag, [101, 202, 303, 404], split="dev", era_len=1200, device=device)
    if str(world_tag) == "ep3_a4":
        s_ev_chk = v9_ga.build_v9_stream("ep3_a4", [5201, 5202], split="eval", era_len=1200, device="cpu")
        w_dev = s_par.world_ref
        w_ev = s_ev_chk.world_ref
        for er_chk in list(w_dev.ep_rules) + list(w_ev.ep_rules):
            assert len(er_chk) == 3
            for cls_id in range(4):
                assert len({er_chk[0][cls_id], er_chk[1][cls_id], er_chk[2][cls_id]}) == 3
        inv_perm = torch.argsort(w_dev.port_perm, dim=1)
        noise_t = w_dev._noise_stream[:, : w_dev.total_ticks, :].permute(1, 0, 2)
        canon = torch.gather(s_par.obs_unit.cpu(), 2, inv_perm[None, :, :].expand_as(s_par.obs_unit.cpu())) - noise_t
        is_ctx = s_par.phase_unit.cpu() == v9_ga.PHASE_CTX
        assert float(canon[:, :, 6:12][~is_ctx].abs().max().item()) < 1e-6
        assert float(canon[:, :, 6:12][is_ctx].abs().max().item()) > 0.5
        sm_ep = v9_ga.build_v9_score_mask("ep3_a4", s_par.total_ticks, w_dev, device=torch.device("cpu"))
        assert int(sm_ep[: w_dev.split_tick].sum().item()) == 0
        assert int(sm_ep[w_dev.split_tick :].sum().item()) == (s_par.total_ticks - w_dev.split_tick)
        print("  ep3_a4 invariants (Klein4 disjoint + 1-tick CTX pulse + 60% block[20..40] + 40% mixed) PASS", flush=True)
    b_par, k_par = 4, 40
    obs_par = s_par.obs_unit[:k_par].contiguous()
    tgt_par = s_par.target_unit[:k_par].contiguous()
    rdy_par = s_par.ready_unit[:k_par].contiguous()
    mask_par = v9_ga.build_v9_score_mask(world_tag, k_par, s_par.world_ref, device=device) if str(world_tag) == "ep3_a4" else v2.build_late_score_mask(k_par, (0, 12, 24, 40), device=device)
    gumb_par = sample_gumbel_stream(k_par, b_par, 4, seed=4040, device=device)
    b_seeds = [5111, 5112, 5113, 5114]

    def _make_regime(cf_list, io_list):
        base = make_v8_init_center(arm_n)
        mus = [(0.22, 0.30, 0.70), (0.52, 0.75, 0.28), (0.82, 0.45, 0.55)]
        sigs = [0.16, 0.22, 0.14]
        wmixs = [1.5, 0.8, 1.8]
        offsets7 = [
            (-0.20, -0.15, +2.0, +0.25, +0.175, -0.30, +0.30),
            (+0.025, -0.10, -2.0, -0.10, -0.30, +0.40, -0.25),
            (-0.15, +0.025, +3.0, +0.15, +0.25, -0.15, +0.10),
        ]
        for gi in range(V7_MN_N_NUCLEI):
            off_g = V7_LEAKY_DIM + gi * V7_MN_NUC_DIM
            base[off_g : off_g + 3] = torch.tensor([v2._logit(x) for x in mus[gi]], dtype=torch.float32)
            base[off_g + 3] = math.log(sigs[gi])
            base[off_g + 4] = math.log(wmixs[gi])
            for pi, dr in enumerate(offsets7[gi]):
                base[off_g + 5 + pi] = base[V7_MN_BG7_IDX[pi]] + float(dr)
        out = []
        for ci, (cfv, iov) in enumerate(zip(cf_list, io_list)):
            g = base.clone()
            g[0] = math.log(float([12, 14, 16, 18][ci]))
            shift = float(cfv) - float(g[3].item())
            for ci_idx in (3, 15 + 5 + 2, 27 + 5 + 2, 39 + 5 + 2):
                g[ci_idx] = g[ci_idx] + shift
            g[8], g[9], g[10] = [float(x) for x in iov]
            out.append(g)
        return torch.stack(out, dim=0)

    # 3) CUDA vs PyTorch Pure-FP32 Parity across regimes
    io_mix = [(12.0, -6.0, -3.0), (10.0, -8.0, 2.5), (16.0, -4.0, -5.0), (8.0, 6.0, -2.0)]
    parity_out: dict[str, Any] = {}
    for rtag, cfs, frz, zfb, k_chk in (
        ("normal", [2.0, -1.5, 4.0, 0.0], False, False, 40),
        ("frozen", [0.0, 0.0, 0.0, 0.0], True, False, 40),
        *((("zero_fb_flow", [2.0, -1.5, 4.0, 0.0], False, True, 40),) if arm_n in ("b", "c") else ()),
    ):
        raw_p = _make_regime(cfs, io_mix)
        sb_c, pb_c = init_mac_v8_batch(raw_genomes=raw_p, birth_seeds=b_seeds, arm=arm_n, r_bar_init=float(s_par.r_off), device=device)
        sb_t, pb_t = init_mac_v8_batch(raw_genomes=raw_p, birth_seeds=b_seeds, arm=arm_n, r_bar_init=float(s_par.r_off), device=device)
        diag_c = torch.zeros((b_par, 2), dtype=torch.float32, device=device)
        diag_t = torch.zeros((b_par, 2), dtype=torch.float32, device=device)
        mw_c = torch.zeros((b_par,), dtype=torch.float32, device=device)
        mw_t = torch.zeros((b_par,), dtype=torch.float32, device=device)
        rh_c = torch.zeros((k_chk, b_par), dtype=torch.bool, device=device)
        rh_t = torch.zeros((k_chk, b_par), dtype=torch.bool, device=device)

        run_mac_v8_rollout_cuda(
            b_size=b_par, k_start=0, k_end=k_chk, plastic=True, omit_sensory=False,
            frozen_fluid=frz, zero_fb_flow=zfb, input_mode=im_norm, gpu_profile=gpu_profile,
            r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
            obs_unit=obs_par[:k_chk], tgt_unit=tgt_par[:k_chk], rdy_unit=rdy_par[:k_chk],
            score_mask=mask_par[:k_chk], gumbel_unit=gumb_par[:k_chk], shuffled_rewards=None,
            state_bufs=sb_c, param_bufs=pb_c, rec_ht=rh_c, diag_acc=diag_c, diag_max_w=mw_c, chunk_trials=k_chk,
        )
        run_mac_v8_rollout_torch(
            b_size=b_par, k_start=0, k_end=k_chk, plastic=True, omit_sensory=False,
            frozen_fluid=frz, zero_fb_flow=zfb, input_mode=im_norm,
            r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
            obs_unit=obs_par[:k_chk], tgt_unit=tgt_par[:k_chk], rdy_unit=rdy_par[:k_chk],
            score_mask=mask_par[:k_chk], gumbel_unit=gumb_par[:k_chk], shuffled_rewards=None,
            state_bufs=sb_t, param_bufs=pb_t, rec_ht=rh_t, diag_acc=diag_t, diag_max_w=mw_t,
        )
        v7.sync_v7_W_T_from_L(sb_c)
        v7.sync_v7_W_T_from_L(sb_t)
        sh = float((sb_c["h"] - sb_t["h"]).abs().max().item())
        su = float((sb_c["u"] - sb_t["u"]).abs().max().item())
        sw = float((sb_c["W_T"] - sb_t["W_T"]).abs().max().item())
        se = float((sb_c["e_mat_T"] - sb_t["e_mat_T"]).abs().max().item())
        svel = max(float((sb_c[k] - sb_t[k]).abs().max().item()) for k in ("vel_x", "vel_y", "vel_z"))
        sgv = max(float((sb_c[k] - sb_t[k]).abs().max().item()) for k in ("grid_p", "grid_vx", "grid_vy", "grid_vz"))
        shit = int((rh_c ^ rh_t).sum().item())
        parity_out[rtag] = {"h": sh, "u": su, "w": sw, "e": se, "vel": svel, "gv": sgv, "hit": shit}
        tol_hu = 1e-3 if (str(world_tag) == "ep3_a4" and arm_n in ("b", "c") and rtag in ("frozen", "zero_fb_flow")) else 2e-4
        assert shit == 0 and sh < tol_hu and sw < 2e-4 and svel < 2e-4 and sgv < 2e-4, (rtag, parity_out[rtag])
        print(f"  parity [{rtag} k={k_chk}]: hit={shit}, h={sh:.2e}, u={su:.2e}, w={sw:.2e}, e={se:.2e}, vel={svel:.2e}, gv={sgv:.2e} PASS", flush=True)
        if arm_n in ("b", "c"):
            sb_f, pb_f = init_mac_v8_batch(
                raw_genomes=raw_p, birth_seeds=b_seeds, arm=arm_n, r_bar_init=float(s_par.r_off), device=device, need_fluid_out=False
            )
            rh_f = torch.zeros((k_chk, b_par), dtype=torch.bool, device=device)
            run_mac_v8_rollout_cuda(
                b_size=b_par, k_start=0, k_end=k_chk, plastic=True, omit_sensory=False,
                frozen_fluid=frz, zero_fb_flow=zfb, input_mode=im_norm, gpu_profile=gpu_profile,
                r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
                obs_unit=obs_par[:k_chk], tgt_unit=tgt_par[:k_chk], rdy_unit=rdy_par[:k_chk],
                score_mask=mask_par[:k_chk], gumbel_unit=gumb_par[:k_chk], shuffled_rewards=None,
                state_bufs=sb_f, param_bufs=pb_f, rec_ht=rh_f, chunk_trials=k_chk, need_fluid_out=False,
            )
            f_h = float((sb_f["h"] - sb_t["h"]).abs().max().item())
            f_u = float((sb_f["u"] - sb_t["u"]).abs().max().item())
            f_w = float((sb_f["W_T"] - sb_t["W_T"]).abs().max().item())
            f_e = float((sb_f["e_mat_T"] - sb_t["e_mat_T"]).abs().max().item())
            f_sc = float((sb_f["score_sum"] - sb_t["score_sum"]).abs().max().item())
            f_hit = int((rh_f ^ rh_t).sum().item())
            parity_out[f"fast_{rtag}"] = {"h": f_h, "u": f_u, "w": f_w, "e": f_e, "score": f_sc, "hit": f_hit}
            assert f_hit == 0 and f_h < tol_hu and f_u < tol_hu and f_w < 2e-4 and f_e < tol_hu and f_sc < 2e-4, (
                f"fast_{rtag}", parity_out[f"fast_{rtag}"]
            )
            print(f"  parity [fast_{rtag} k={k_chk}]: hit={f_hit}, h={f_h:.2e}, u={f_u:.2e}, w={f_w:.2e}, e={f_e:.2e}, sc={f_sc:.2e} PASS", flush=True)

    # 4) Strict (S+M) Dual Permutation Equivariance (with permuted Gumbel stream!)
    rng_eq = torch.Generator(device="cpu").manual_seed(202612)
    pp = torch.randperm(16, generator=rng_eq).to(device)
    ap = torch.randperm(4, generator=rng_eq).to(device)
    inv_ap = torch.argsort(ap)
    raw_eq = _make_regime([2.0, -1.5, 4.0, 0.0], io_mix)
    sb_a, pb_a = init_mac_v8_batch(raw_genomes=raw_eq, birth_seeds=b_seeds, arm=arm_n, r_bar_init=float(s_par.r_off), device=device)
    sb_b, pb_b = permute_mac_v8_state_and_params(sb_a, pb_a, port_perm=pp, action_perm=ap)
    rh_a = torch.zeros((k_par, b_par), dtype=torch.bool, device=device)
    rh_b = torch.zeros((k_par, b_par), dtype=torch.bool, device=device)
    run_mac_v8_rollout_cuda(
        b_size=b_par, k_start=0, k_end=k_par, plastic=True, omit_sensory=False,
        input_mode=im_norm, gpu_profile=gpu_profile,
        r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
        obs_unit=obs_par, tgt_unit=tgt_par, rdy_unit=rdy_par, score_mask=mask_par, gumbel_unit=gumb_par,
        shuffled_rewards=None, state_bufs=sb_a, param_bufs=pb_a, rec_ht=rh_a, chunk_trials=k_par,
    )
    run_mac_v8_rollout_cuda(
        b_size=b_par, k_start=0, k_end=k_par, plastic=True, omit_sensory=False,
        input_mode=im_norm, gpu_profile=gpu_profile,
        r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
        obs_unit=obs_par[:, :, pp].contiguous(), tgt_unit=inv_ap[tgt_par.long()].to(torch.int32).contiguous(),
        rdy_unit=rdy_par, score_mask=mask_par, gumbel_unit=gumb_par[:, :, ap].contiguous(),
        shuffled_rewards=None, state_bufs=sb_b, param_bufs=pb_b, rec_ht=rh_b, chunk_trials=k_par,
    )
    v7.sync_v7_W_T_from_L(sb_a)
    v7.sync_v7_W_T_from_L(sb_b)
    tis_p = torch.cat([torch.arange(N_MID, dtype=torch.long, device=device), N_MID + ap], dim=0)
    dp_hit = int((rh_a ^ rh_b).sum().item())
    dp_w = float((sb_a["W_T"][:, :, tis_p] - sb_b["W_T"]).abs().max().item())
    dp_u = float((sb_a["u"][:, tis_p] - sb_b["u"]).abs().max().item())
    dp_vel = max(float((sb_a[vk][:, tis_p] - sb_b[vk]).abs().max().item()) for vk in ("vel_x", "vel_y", "vel_z"))
    dp_g = max(float((sb_a[gk] - sb_b[gk]).abs().max().item()) for gk in ("grid_p", "grid_vx", "grid_vy", "grid_vz", "score_sum"))
    zm_peak = float(sb_a["z_mot"].abs().max().item())
    assert zm_peak > 0.01 and dp_hit == 0 and dp_w < 1e-5 and dp_u < 1e-5 and dp_vel < 1e-5 and dp_g < 1e-5, (
        dp_hit, dp_w, dp_u, dp_vel, dp_g, zm_peak
    )
    print(f"  dual_perm (S+M): hit={dp_hit}, w={dp_w:.2e}, u={dp_u:.2e}, vel={dp_vel:.2e}, grid={dp_g:.2e}, zm_peak={zm_peak:.3f} PASS", flush=True)
    if arm_n in ("b", "c"):
        sb_fa, pb_fa = init_mac_v8_batch(raw_genomes=raw_eq, birth_seeds=b_seeds, arm=arm_n, r_bar_init=float(s_par.r_off), device=device, need_fluid_out=False)
        sb_fb, pb_fb = permute_mac_v8_state_and_params(sb_fa, pb_fa, port_perm=pp, action_perm=ap)
        rh_fa = torch.zeros((k_par, b_par), dtype=torch.bool, device=device)
        rh_fb = torch.zeros((k_par, b_par), dtype=torch.bool, device=device)
        run_mac_v8_rollout_cuda(
            b_size=b_par, k_start=0, k_end=k_par, plastic=True, omit_sensory=False,
            input_mode=im_norm, gpu_profile=gpu_profile,
            r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
            obs_unit=obs_par, tgt_unit=tgt_par, rdy_unit=rdy_par, score_mask=mask_par, gumbel_unit=gumb_par,
            shuffled_rewards=None, state_bufs=sb_fa, param_bufs=pb_fa, rec_ht=rh_fa, chunk_trials=k_par, need_fluid_out=False,
        )
        run_mac_v8_rollout_cuda(
            b_size=b_par, k_start=0, k_end=k_par, plastic=True, omit_sensory=False,
            input_mode=im_norm, gpu_profile=gpu_profile,
            r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
            obs_unit=obs_par[:, :, pp].contiguous(), tgt_unit=inv_ap[tgt_par.long()].to(torch.int32).contiguous(),
            rdy_unit=rdy_par, score_mask=mask_par, gumbel_unit=gumb_par[:, :, ap].contiguous(),
            shuffled_rewards=None, state_bufs=sb_fb, param_bufs=pb_fb, rec_ht=rh_fb, chunk_trials=k_par, need_fluid_out=False,
        )
        f_dp_hit = int((rh_fa ^ rh_fb).sum().item())
        f_dp_w = float((sb_fa["W_T"][:, :, tis_p] - sb_fb["W_T"]).abs().max().item())
        f_dp_u = float((sb_fa["u"][:, tis_p] - sb_fb["u"]).abs().max().item())
        f_dp_sc = float((sb_fa["score_sum"] - sb_fb["score_sum"]).abs().max().item())
        assert f_dp_hit == 0 and f_dp_w < 1e-5 and f_dp_u < 1e-5 and f_dp_sc < 1e-5, (
            f_dp_hit, f_dp_w, f_dp_u, f_dp_sc
        )
        print(f"  fast_dual_perm (S+M): hit={f_dp_hit}, w={f_dp_w:.2e}, u={f_dp_u:.2e}, sc={f_dp_sc:.2e} PASS", flush=True)

    # 5) Strict Zero-Dark-Self-Ignition + Exact Translation-Invariant tax_neg005
    sb_dk, pb_dk = init_mac_v8_batch(raw_genomes=raw_eq, birth_seeds=b_seeds, arm=arm_n, r_bar_init=float(s_par.r_off), device=device)
    w0_dk = sb_dk["W_T"].clone()
    rh_dk = torch.zeros((k_par, b_par), dtype=torch.bool, device=device)
    run_mac_v8_rollout_cuda(
        b_size=b_par, k_start=0, k_end=k_par, plastic=True, omit_sensory=True,
        input_mode=im_norm, gpu_profile=gpu_profile,
        r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
        obs_unit=obs_par, tgt_unit=tgt_par, rdy_unit=rdy_par, score_mask=mask_par, gumbel_unit=gumb_par,
        shuffled_rewards=None, state_bufs=sb_dk, param_bufs=pb_dk, rec_ht=rh_dk, chunk_trials=k_par,
    )
    v7.sync_v7_W_T_from_L(sb_dk)
    dk_h = float(sb_dk["h"].abs().max().item())
    dk_u = float(sb_dk["u"].abs().max().item())
    dk_v = max(float(sb_dk[k].abs().max().item()) for k in ("grid_vx", "grid_vy", "grid_vz", "vel_x", "vel_y", "vel_z"))
    dk_e = float(sb_dk["e_mat_T"].abs().max().item())
    dk_hits = int(rh_dk.sum().item())
    dk_dw = float((sb_dk["W_T"] - w0_dk).abs().max().item())
    assert dk_h == 0.0 and dk_u == 0.0 and dk_v == 0.0 and dk_e == 0.0 and dk_hits == 0 and dk_dw == 0.0, (
        dk_h, dk_u, dk_v, dk_e, dk_hits, dk_dw
    )
    print(f"  zero_dark_self_ignition (omit_sensory=True): max|h|={dk_h:.1e}, max|v|={dk_v:.1e}, max|e|={dk_e:.1e}, max|dW|={dk_dw:.1e}, hits={dk_hits} PASS", flush=True)

    sb_tx0, pb_tx0 = init_mac_v8_batch(raw_genomes=raw_eq, birth_seeds=b_seeds, arm=arm_n, r_bar_init=float(s_par.r_off), device=device)
    sb_tx5, pb_tx5 = init_mac_v8_batch(raw_genomes=raw_eq, birth_seeds=b_seeds, arm=arm_n, r_bar_init=float(s_par.r_off - 0.05), device=device)
    rh_tx0 = torch.zeros((k_par, b_par), dtype=torch.bool, device=device)
    rh_tx5 = torch.zeros((k_par, b_par), dtype=torch.bool, device=device)
    run_mac_v8_rollout_cuda(
        b_size=b_par, k_start=0, k_end=k_par, plastic=True, omit_sensory=False,
        input_mode=im_norm, gpu_profile=gpu_profile,
        r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
        obs_unit=obs_par, tgt_unit=tgt_par, rdy_unit=rdy_par, score_mask=mask_par, gumbel_unit=gumb_par,
        shuffled_rewards=None, state_bufs=sb_tx0, param_bufs=pb_tx0, rec_ht=rh_tx0, chunk_trials=k_par,
    )
    run_mac_v8_rollout_cuda(
        b_size=b_par, k_start=0, k_end=k_par, plastic=True, omit_sensory=False,
        input_mode=im_norm, gpu_profile=gpu_profile,
        r_hit=s_par.r_hit - 0.05, r_miss=s_par.r_miss - 0.05, r_off=s_par.r_off - 0.05,
        obs_unit=obs_par, tgt_unit=tgt_par, rdy_unit=rdy_par, score_mask=mask_par, gumbel_unit=gumb_par,
        shuffled_rewards=None, state_bufs=sb_tx5, param_bufs=pb_tx5, rec_ht=rh_tx5, chunk_trials=k_par,
    )
    v7.sync_v7_W_T_from_L(sb_tx0)
    v7.sync_v7_W_T_from_L(sb_tx5)
    tx_hit = int((rh_tx0 ^ rh_tx5).sum().item())
    tx_w = float((sb_tx0["W_T"] - sb_tx5["W_T"]).abs().max().item())
    tx_adj_r = float(((sb_tx0["reward_sum"] / float(k_par)) - ((sb_tx5["reward_sum"] / float(k_par)) + 0.05)).abs().max().item())
    assert tx_hit == 0 and tx_w < 1e-5 and tx_adj_r < 1e-5, (tx_hit, tx_w, tx_adj_r)
    print(f"  tax_neg005 translation invariance: hit_diff={tx_hit}, w_diff={tx_w:.2e}, adj_ret_diff={tx_adj_r:.2e} PASS", flush=True)

    # 6) Untrained live flow + 1-gen bench (gen0 alive stats)
    live_flow = _measure_live_v8_flow(world_tag=world_tag, genome=make_v8_init_center(arm_n), arm=arm_n, input_mode=im_norm, gpu_profile=gpu_profile, device=device)
    assert math.isfinite(live_flow["drain_max_h"]) and math.isfinite(live_flow["drain_max_v"])
    print(f"  live 16^3 box: v(f/m/mot)=({live_flow['v_front']:.4f}/{live_flow['v_mid']:.4f}/{live_flow['v_mot']:.4f}), curl={live_flow['curl_rms']:.4f}, div={live_flow['div_rms']:.2e}", flush=True)

    sec_per_gen = None
    gen0_alive = None
    if bench_gen:
        rng_b = torch.Generator(device="cpu").manual_seed(4242)
        pop_b = sample_v8_init_population(192, arm=arm_n, rng=rng_b)
        st_b = v9_ga.build_v9_stream(world_tag, v7.dynamic_dev_seeds(0, 1, 4), split="dev", era_len=1200, device=device)
        sm_b = v9_ga.build_v9_score_mask(world_tag, st_b.total_ticks, st_b.world_ref, device=device)
        gb_b = sample_gumbel_stream(st_b.total_ticks, st_b.b_unit, st_b.action_dim, seed=55551, device=device)
        max_b_64 = k8.suggest_v8_max_eval_b(64, gpu_profile=res_prof, n_dev=4, n_reps=1, fast_neural=(arm_n in ("b", "c")))
        d64_ch = k8.suggest_v8_chunk_trials(64, arm=arm_n, gpu_profile=res_prof, b_size=max_b_64, fast_neural=(arm_n in ("b", "c")))
        torch.cuda.synchronize(device)
        tb0 = time.perf_counter()
        sc_b = eval_v8_candidates(
            cand_vecs=pop_b, arm=arm_n, birth_seeds_reps=[6117], stream_dev=st_b, score_mask=sm_b,
            gumbel_unit=gb_b, chunk_trials=0, max_d_ticks=64, input_mode=im_norm, gpu_profile=res_prof, device=device,
        )
        torch.cuda.synchronize(device)
        sec_per_gen = round(time.perf_counter() - tb0, 2)
        gen0_alive = int((sc_b > -0.95).sum().item())
        print(f"  bench 1-gen (pop=96+96, prof={res_prof}, maxB={max_b_64}, D64_ch={d64_ch}): {sec_per_gen:.2f}s/gen | alive(>-0.95)={gen0_alive}/192 | max={float(sc_b.max()):+.4f} PASS", flush=True)

    return {
        "variants": var_attrs,
        "parity": parity_out,
        "dual_perm": {"hit": dp_hit, "w": dp_w, "u": dp_u, "vel": dp_vel, "grid": dp_g, "zm_peak": zm_peak},
        "zero_dark": {"h": dk_h, "v": dk_v, "e": dk_e, "dw": dk_dw, "hits": dk_hits},
        "tax_neg005": {"hit": tx_hit, "w": tx_w, "adj_ret": tx_adj_r},
        "live_flow": live_flow,
        "sec_per_gen": sec_per_gen,
        "gen0_alive": gen0_alive,
    }


def _apply_v8_shade_selection(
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
    arm: str,
    min_sp: int = 6,
    max_sp: int = 12,
) -> tuple[torch.Tensor, list[list[int]], float, list[tuple[torch.Tensor, torch.Tensor]], torch.Tensor, torch.Tensor, int, list[tuple[float, torch.Tensor]]]:
    arm_n = k8.normalize_v8_arm(arm)
    n_pop, dim = int(pop.shape[0]), int(pop.shape[1])
    succ_f: list[float] = []
    impr_f: list[float] = []
    succ_cr: list[float] = []
    impr_cr: list[float] = []

    for i in range(n_pop):
        ps, os_val = float(p_scores[i].item()), float(o_scores[i].item())
        ema_scores[i] = os_val if float(ema_scores[i].item()) <= -1e5 else (0.75 * float(ema_scores[i].item()) + 0.25 * ps)
        if os_val > -1e5 and (os_val >= ps or ps <= -1e5):
            if os_val > ps and ps > -1e5:
                d_val = os_val - ps
                succ_f.append(float(f_used[i].item()))
                impr_f.append(d_val)
                succ_cr.append(float(cr_used[i].item()))
                impr_cr.append(d_val)
            archive.append((pop[i].clone(), phenos[i].clone()))
            pop[i] = offspring[i].clone()
            p_scores[i] = os_val
            ema_scores[i] = os_val

    max_arch = 2 * n_pop
    if len(archive) > max_arch:
        keep_idx = torch.randperm(len(archive), generator=rng)[:max_arch].tolist()
        archive = [archive[k] for k in keep_idx]

    mem_f, mem_cr, mem_ptr = v2.update_shade_memory(
        mem_f=mem_f, mem_cr=mem_cr, mem_ptr=mem_ptr, succ_f=succ_f, impr_f=impr_f, succ_cr=succ_cr, impr_cr=impr_cr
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

    pop.copy_(guard_v8_raw_genome(pop, arm_n))
    new_phenos = v8_genome_to_phenotype_vec(pop, arm=arm_n)
    species, compat_thresh = v2.speciate_population_scaled(new_phenos, ema_scores, compat_thresh, min_sp=min_sp, max_sp=max_sp)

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


def train_v8_shade(
    *,
    arm: str = "b",
    world_tag: str = "mirror_a4",
    train_seed: int,
    evo_gens: int = 160,
    n_pop: int = 96,
    n_dev: int = 4,
    chunk_trials: int = 0,
    max_d_ticks: int = 64,
    era_len: int = 1200,
    input_mode: str = "pulse",
    gpu_profile: str = "auto",
    device: torch.device,
    state_out: Path | None = None,
    log_every: int = 5,
) -> tuple[torch.Tensor, dict[str, Any]]:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    arm_n = k8.normalize_v8_arm(arm)
    im_norm = v6._normalize_input_mode(input_mode)
    arm_name = _v8_arm_name(arm_n)
    v_dim = _v8_dim(arm_n)
    v_blocks = _v8_blocks(arm_n)
    rng = torch.Generator(device="cpu").manual_seed(51_000 + int(train_seed) * 131 + 17)
    t_start = time.perf_counter()

    pop = sample_v8_init_population(n_pop, arm=arm_n, rng=rng)
    phenos = v8_genome_to_phenotype_vec(pop, arm=arm_n)

    val_stream = v9_ga.build_v9_stream(world_tag, v7.VAL_DEV_SEEDS, split="dev", era_len=era_len, device=device)
    score_mask = v9_ga.build_v9_score_mask(world_tag, val_stream.total_ticks, val_stream.world_ref, device=device)
    val_gumb = sample_gumbel_stream(val_stream.total_ticks, val_stream.b_unit, val_stream.action_dim, seed=70_000 + int(train_seed), device=device)

    w_seeds_0 = v7.dynamic_dev_seeds(train_seed, 0, n_dev)
    stream_0 = v9_ga.build_v9_stream(world_tag, w_seeds_0, split="dev", era_len=era_len, device=device)
    gumb_0 = sample_gumbel_stream(stream_0.total_ticks, stream_0.b_unit, stream_0.action_dim, seed=55_000 + int(train_seed) * 1000, device=device)
    scores = eval_v8_candidates(
        cand_vecs=pop, arm=arm_n, birth_seeds_reps=[6_000 + int(train_seed) * 100],
        stream_dev=stream_0, score_mask=score_mask, gumbel_unit=gumb_0,
        chunk_trials=chunk_trials, max_d_ticks=max_d_ticks, input_mode=im_norm, gpu_profile=gpu_profile, device=device,
    )
    ema_scores = scores.clone()
    p_scores = scores.clone()
    gen0_sorted = torch.sort(scores[scores > -1e5], descending=True).values
    gen0_stats = {
        "center": round(float(scores[0].item()), 5),
        "min": round(float(gen0_sorted[-1].item()), 5) if gen0_sorted.numel() > 0 else -1e6,
        "median": round(float(torch.median(gen0_sorted).item()), 5) if gen0_sorted.numel() > 0 else -1e6,
        "max": round(float(gen0_sorted[0].item()), 5) if gen0_sorted.numel() > 0 else -1e6,
        "top5": [round(float(x), 5) for x in gen0_sorted[:5].tolist()],
    }

    compat_thresh = 1.25 * math.sqrt(float(v_dim) / 20.0)
    species, compat_thresh = v2.speciate_population_scaled(phenos, ema_scores, compat_thresh, min_sp=6, max_sp=12)
    archive: list[tuple[torch.Tensor, torch.Tensor]] = []
    mem_f = torch.full((6,), 0.5, dtype=torch.float32)
    mem_cr = torch.full((6,), 0.7, dtype=torch.float32)
    mem_ptr = 0
    best_idx_0 = int(torch.argmax(scores).item())
    hof: list[tuple[float, torch.Tensor]] = [(float(scores[best_idx_0].item()), pop[best_idx_0].clone())]
    dev_trace: list[float] = [round(float(scores[best_idx_0].item()), 4)]
    gen_log: list[dict[str, Any]] = []
    species_counts: list[int] = [len(species)]
    gen_times: list[float] = []
    start_gen = 1

    if state_out is not None and state_out.is_file():
        st = torch.load(state_out, map_location="cpu", weights_only=False)
        if (
            st.get("arm_id") == arm_n
            and int(st.get("n_pop", -1)) == n_pop
            and st.get("world_tag") == world_tag
            and st.get("input_mode") == im_norm
            and int(st["pop"].shape[1]) == v_dim
            and int(st.get("train_seed", -1)) == train_seed
        ):
            pop = guard_v8_raw_genome(st["pop"].clone(), arm_n)
            phenos = v8_genome_to_phenotype_vec(pop, arm=arm_n)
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
            gen_log = list(st.get("gen_log", []))
            species_counts = list(st["species_counts"])
            gen_times = list(st["gen_times"])
            rng.set_state(st["rng_state"])
            start_gen = int(st["last_gen"]) + 1
            print(f"\nResumed [{arm_name} | {world_tag} s{train_seed}] from gen {start_gen - 1}/{evo_gens}", flush=True)

    print(
        f"\n=== {arm_name.upper()} SHADE [{arm_name}:{TOPO_NAME} | world={world_tag} | input={im_norm} | seed={train_seed}] "
        f"(gens={evo_gens}, pop={n_pop}, dim={v_dim}, gpu={torch.cuda.get_device_name(0)}) ===",
        flush=True,
    )

    for gen_idx in range(start_gen, int(evo_gens) + 1):
        tg0 = time.perf_counter()
        offspring, f_used, cr_used = v2.generate_shade_offspring_blocks(
            pop=pop, phenos=phenos, species=species, archive=archive, mem_f=mem_f, mem_cr=mem_cr,
            compat_thresh=compat_thresh, rng=rng, block_slices=v_blocks,
        )
        offspring = guard_v8_raw_genome(offspring, arm_n)
        w_seeds_g = v7.dynamic_dev_seeds(train_seed, gen_idx, n_dev)
        stream_g = v9_ga.build_v9_stream(world_tag, w_seeds_g, split="dev", era_len=era_len, device=device)
        gumb_g = sample_gumbel_stream(stream_g.total_ticks, stream_g.b_unit, stream_g.action_dim, seed=55_000 + int(train_seed) * 1000 + gen_idx, device=device)
        b_seeds_g = [6_000 + int(train_seed) * 100 + gen_idx * 17]
        joint_cands = torch.cat([pop, offspring], dim=0)
        joint_scores = eval_v8_candidates(
            cand_vecs=joint_cands, arm=arm_n, birth_seeds_reps=b_seeds_g, stream_dev=stream_g,
            score_mask=score_mask, gumbel_unit=gumb_g, chunk_trials=chunk_trials, max_d_ticks=max_d_ticks,
            input_mode=im_norm, gpu_profile=gpu_profile, device=device,
        )
        p_scores = joint_scores[:n_pop]
        o_scores = joint_scores[n_pop:]

        phenos, species, compat_thresh, archive, mem_f, mem_cr, mem_ptr, hof = _apply_v8_shade_selection(
            pop=pop, offspring=offspring, phenos=phenos, ema_scores=ema_scores,
            p_scores=p_scores, o_scores=o_scores, f_used=f_used, cr_used=cr_used,
            archive=archive, mem_f=mem_f, mem_cr=mem_cr, mem_ptr=mem_ptr,
            compat_thresh=compat_thresh, hof=hof, gen_idx=gen_idx, rng=rng, arm=arm_n, min_sp=6, max_sp=12,
        )
        gen_times.append(time.perf_counter() - tg0)
        species_counts.append(len(species))
        g_best_idx = int(torch.argmax(p_scores).item())
        g_best_sc = float(p_scores[g_best_idx].item())
        dev_trace.append(round(g_best_sc, 4))

        if (gen_idx % log_every == 0) or (gen_idx == evo_gens):
            db = decode_v8_genome(pop[g_best_idx], arm=arm_n)
            p_abs_max = round(float(pop.abs().max().item()), 3)
            g_entry = {
                "gen": gen_idx,
                "sec_per_gen": round(float(gen_times[-1]), 2),
                "late_dyn": round(g_best_sc, 5),
                "species": len(species),
                "d_ticks": int(db["d_ticks"].item()),
                "lam_u": round(float(db["lam_u"].item()), 4),
                "eta_w": round(float(db["eta_w"].item()), 5),
                "lam_e_tick": round(float(db["lam_e_tick"].item()), 4),
                "temp_act": round(float(db["temp_act"].item()), 4),
                "c_fb": round(float(db["c_fb"].item()), 3) if "c_fb" in db else None,
                "pop_abs_max": p_abs_max,
            }
            gen_log.append(g_entry)
            fb_str = f" | cfb={g_entry['c_fb']:+.2f}" if g_entry["c_fb"] is not None else ""
            print(
                f"  [{arm_name} s{train_seed}] gen={gen_idx:3d}/{evo_gens} ({gen_times[-1]:.2f}s/gen) | late_dyn={g_best_sc:+.4f} "
                f"| sp={len(species):2d} | D={g_entry['d_ticks']:2d} | lu={g_entry['lam_u']:.3f} | ew={g_entry['eta_w']:.3g} "
                f"| T={g_entry['temp_act']:.3f}{fb_str} | pmax={p_abs_max:.1f}",
                flush=True,
            )
            if state_out is not None:
                state_out.parent.mkdir(parents=True, exist_ok=True)
                tmp_p = state_out.with_suffix(".tmp")
                torch.save(
                    {
                        "arm": arm_name, "arm_id": arm_n, "topo": TOPO_NAME, "world_tag": world_tag, "input_mode": im_norm,
                        "train_seed": int(train_seed), "n_pop": int(n_pop), "evo_gens": int(evo_gens), "last_gen": gen_idx,
                        "pop": pop, "ema_scores": ema_scores, "p_scores": p_scores, "species": species,
                        "compat_thresh": compat_thresh, "archive": archive, "mem_f": mem_f, "mem_cr": mem_cr,
                        "mem_ptr": mem_ptr, "hof": hof, "dev_trace": dev_trace, "gen_log": gen_log,
                        "species_counts": species_counts, "gen_times": gen_times, "rng_state": rng.get_state(),
                    },
                    tmp_p,
                )
                os.replace(tmp_p, state_out)

    cand_pool = [pop[sp[0]] for sp in species[:8] if float(ema_scores[sp[0]].item()) > -1e5]
    cand_pool.extend(guard_v8_raw_genome(g, arm_n) for _, g in hof[:8])
    if not cand_pool:
        cand_pool.append(pop[int(torch.argmax(p_scores).item())])
    unique_cands: list[torch.Tensor] = []
    for c in cand_pool:
        if all(float(torch.norm(c - u_v, p=2).item()) > 1e-4 for u_v in unique_cands):
            unique_cands.append(c)
    cand_stack = torch.stack(unique_cands, dim=0)
    val_b_seeds = [8_000 + int(train_seed) * 100 + r * 101 for r in range(2)]
    val_scores = eval_v8_candidates(
        cand_vecs=cand_stack, arm=arm_n, birth_seeds_reps=val_b_seeds, stream_dev=val_stream,
        score_mask=score_mask, gumbel_unit=val_gumb, chunk_trials=chunk_trials, max_d_ticks=max_d_ticks,
        input_mode=im_norm, gpu_profile=gpu_profile, device=device,
    )
    win_idx = int(torch.argmax(val_scores).item())
    selected = guard_v8_raw_genome(cand_stack[win_idx].detach().cpu(), arm_n)
    dec_sel = decode_v8_genome(selected, arm=arm_n)
    t_end = time.perf_counter()

    return selected, {
        "arm": arm_name, "arm_id": arm_n, "topo": TOPO_NAME, "world_tag": world_tag, "input_mode": im_norm,
        "train_seed": int(train_seed), "evo_gens": int(evo_gens),
        "worker_gpu": torch.cuda.get_device_name(0),
        "train_sec": round(t_end - t_start, 2),
        "mean_sec_per_gen": round(float(np.mean(gen_times)) if gen_times else 0.0, 2),
        "gen0_stats": gen0_stats,
        "init_best_dyn_dev": round(float(scores[best_idx_0].item()), 5),
        "final_val_dev_score": round(float(val_scores[win_idx].item()), 5),
        "n_val_candidates": len(unique_cands),
        "selected_d_ticks": int(dec_sel["d_ticks"].item()),
        "species_count_range": [int(min(species_counts)), int(max(species_counts))],
        "archive_size": len(archive),
        "dyn_dev_trace": dev_trace,
        "gen_log": gen_log,
    }


def train_v8_ga(
    *,
    arm: str = "b",
    world_tag: str = "ep3_a4",
    train_seed: int,
    evo_gens: int = 160,
    n_pop: int = 192,
    n_dev: int = 4,
    chunk_trials: int = 0,
    max_d_ticks: int = 64,
    era_len: int = 2400,
    input_mode: str = "pulse",
    gpu_profile: str = "auto",
    device: torch.device,
    state_out: Path | None = None,
    log_every: int = 5,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Optimize 54D/56D V8 genomes via 4-Island Global+Local Metaheuristic GA (zero-prior wide LHS)."""
    arm_n = k8.normalize_v8_arm(arm)
    im_norm = v6._normalize_input_mode(input_mode)
    arm_name = _v8_arm_name(arm_n)
    v_blocks = _v8_blocks(arm_n)
    low, high = v9_ga.make_wide_v8_bounds(arm_n)
    core_blocks = (0, 1, 2, len(v_blocks) - 1)

    score_mask_cache: dict[int, torch.Tensor] = {}

    def _eval_batch(cand_x: torch.Tensor, stream_dev: Any, b_seeds: list[int], gen_idx: int) -> torch.Tensor:
        tot_t = int(stream_dev.total_ticks)
        if tot_t not in score_mask_cache:
            score_mask_cache[tot_t] = v9_ga.build_v9_score_mask(world_tag, tot_t, stream_dev.world_ref, device=device)
        g_seed = 70_000 + int(train_seed) if gen_idx > int(evo_gens) else (55_000 + int(train_seed) * 1000 + int(gen_idx))
        gumb = sample_gumbel_stream(tot_t, stream_dev.b_unit, stream_dev.action_dim, seed=g_seed, device=device)
        return eval_v8_candidates(
            cand_vecs=cand_x, arm=arm_n, birth_seeds_reps=b_seeds, stream_dev=stream_dev,
            score_mask=score_mask_cache[tot_t], gumbel_unit=gumb, chunk_trials=chunk_trials,
            max_d_ticks=max_d_ticks, input_mode=im_norm, gpu_profile=gpu_profile, device=device,
        )

    def _decode_summary(rep_x: torch.Tensor, pop_stack: torch.Tensor) -> tuple[dict[str, Any], str]:
        dec_pop = decode_v8_genome(pop_stack, arm=arm_n)
        unique_d = int(len(set(int(d) for d in dec_pop["d_ticks"].tolist())))
        db = decode_v8_genome(rep_x, arm=arm_n)
        fields: dict[str, Any] = {
            "unique_d": unique_d,
            "d_ticks": int(db["d_ticks"].item()),
            "sigma_w0": round(float(db["sigma_w0"].item()), 4),
            "lam_u": round(float(db["lam_u"].item()), 4),
            "eta_w": round(float(db["eta_w"].item()), 5),
            "lam_e_tick": round(float(db["lam_e_tick"].item()), 4),
            "lam_w": round(float(db["lam_w"].item()), 5),
            "temp_act": round(float(db["temp_act"].item()), 4),
            "c_fb": round(float(db["c_fb"].item()), 3) if "c_fb" in db else None,
        }
        fb_str = f" cfb={fields['c_fb']:+.1f}" if fields["c_fb"] is not None else ""
        s = (
            f"uD={unique_d:2d} D={fields['d_ticks']:2d} sw={fields['sigma_w0']:.2g} "
            f"lu={fields['lam_u']:.3f} let={fields['lam_e_tick']:.3f} ew={fields['eta_w']:.3g} "
            f"Tact={fields['temp_act']:.3f}{fb_str}"
        )
        return fields, s

    selected, tlog = v9_ga.run_meta4i_v3(
        arm_tag=arm_name,
        banner_title=f"{arm_name.upper()} ({TOPO_NAME} | {world_tag} | {im_norm})",
        world_tag=world_tag,
        train_seed=train_seed,
        evo_gens=evo_gens,
        n_pop=n_pop,
        n_dev=n_dev,
        n_islands=4,
        migrate_every=10,
        era_len=era_len,
        input_mode=im_norm,
        init_low=low,
        init_high=high,
        block_slices=v_blocks,
        core_block_indices=(0, 1, 2, 6),
        d_idx=0,
        device=device,
        state_out=state_out,
        log_every=log_every,
        val_dev_seeds=v7.VAL_DEV_SEEDS,
        dynamic_dev_seeds_fn=v7.dynamic_dev_seeds,
        eval_batch_fn=_eval_batch,
        decode_summary_fn=_decode_summary,
        guard_fn=lambda v: guard_v8_raw_genome(v, arm_n),
        resume_meta={"arm_id": arm_n, "topo": TOPO_NAME},
    )
    dec_sel = decode_v8_genome(selected, arm=arm_n)
    tlog["arm_id"] = arm_n
    tlog["topo"] = TOPO_NAME
    tlog["selected_d_ticks"] = int(dec_sel["d_ticks"].item())
    return selected, tlog


@torch.no_grad()
def eval_v8_on_stream(
    *,
    genome: torch.Tensor,
    arm: str,
    stream: Any,
    train_seed: int,
    chunk_trials: int = 0,
    n_reps: int = 4,
    input_mode: str = "pulse",
    gpu_profile: str = "auto",
    device: torch.device,
    plastic: bool = True,
    frozen_fluid: bool = False,
    frozen_fields: dict[str, torch.Tensor] | None = None,
    zero_fb_flow: bool = False,
    shuffled_rewards: torch.Tensor | None = None,
    omit_sensory: bool = False,
    omit_cue1: bool = False,
    omit_ctx: bool = False,
    reward_shift: float = 0.0,
) -> tuple[dict[str, Any], list[dict[str, float]], torch.Tensor]:
    arm_n = k8.normalize_v8_arm(arm)
    im_norm = v6._normalize_input_mode(input_mode)
    n_eval = int(stream.b_unit)
    b_eval = n_eval * n_reps
    k_total = int(stream.total_ticks)
    score_mask = v9_ga.build_v9_score_mask(stream.world_tag, k_total, stream.world_ref, device=device)

    g_batch = genome.to(device=device, dtype=torch.float32)[None, :].expand(b_eval, int(genome.numel())).contiguous()
    b_seeds = [100_000 + int(train_seed) * 10_000 + r * 1_000 + w_idx for r in range(n_reps) for w_idx in range(n_eval)]
    r_hit = float(stream.r_hit) + float(reward_shift)
    r_miss = float(stream.r_miss) + float(reward_shift)
    r_off = float(stream.r_off) + float(reward_shift)

    use_fast_b = arm_n in ("b", "c")
    sb, pb = init_mac_v8_batch(
        raw_genomes=g_batch, birth_seeds=b_seeds, arm=arm_n, r_bar_init=r_off,
        port_dim=int(stream.port_dim), action_dim=int(stream.action_dim), device=device,
        need_fluid_out=(not use_fast_b),
    )
    if frozen_fluid and frozen_fields is not None:
        for fk in ("grid_p", "grid_vx", "grid_vy", "grid_vz"):
            if fk in sb:
                sb[fk].copy_(frozen_fields[fk].to(device)[None, :].expand(b_eval, MAC_CELLS))

    eff_obs = stream.obs_unit
    phase_u = getattr(stream, "phase_unit", None)
    if omit_cue1 and phase_u is not None:
        eff_obs = torch.where(phase_u[:, :, None] == v7.PHASE_CUE1, torch.zeros_like(eff_obs), eff_obs)
    if omit_ctx and phase_u is not None:
        eff_obs = torch.where(phase_u[:, :, None] == v9_ga.PHASE_CTX, torch.zeros_like(eff_obs), eff_obs)
    eff_obs = eff_obs.contiguous()

    gumb_eval = sample_gumbel_stream(k_total, n_eval, int(stream.action_dim), seed=900_000 + int(train_seed) * 100 + k_total, device=device)
    rec_rew = torch.zeros((k_total, b_eval), dtype=torch.float32, device=device)
    rec_cm = torch.zeros((k_total, b_eval), dtype=torch.bool, device=device)
    rec_ht = torch.zeros((k_total, b_eval), dtype=torch.bool, device=device)

    run_mac_v8_rollout_cuda(
        b_size=b_eval, k_start=0, k_end=k_total,
        plastic=plastic, omit_sensory=omit_sensory, frozen_fluid=frozen_fluid, zero_fb_flow=zero_fb_flow,
        input_mode=im_norm, gpu_profile=gpu_profile,
        r_hit=r_hit, r_miss=r_miss, r_off=r_off,
        obs_unit=eff_obs, tgt_unit=stream.target_unit, rdy_unit=stream.ready_unit,
        score_mask=score_mask, gumbel_unit=gumb_eval, shuffled_rewards=shuffled_rewards,
        state_bufs=sb, param_bufs=pb, rec_rew=rec_rew, rec_cm=rec_cm, rec_ht=rec_ht, chunk_trials=chunk_trials,
        need_fluid_out=(not use_fast_b), sync_weights=False,
    )

    rows = stream.world_ref.compute_per_world_metrics({"reward": rec_rew, "is_commit": rec_cm, "is_hit": rec_ht})
    b0, b1, b2, b3 = stream.world_ref.era_bounds
    tail300 = max(1, (b1 - b0) // 4)
    ht_f = rec_ht.float()
    cm_f = rec_cm.float()

    def _masked_acc(lo: int, hi: int, idxs: list[int]) -> float:
        num = float((ht_f[lo:hi, idxs] * cm_f[lo:hi, idxs]).sum().item())
        den = float(cm_f[lo:hi, idxs].sum().item())
        return num / den if den > 0.0 else 0.0

    def _first8_acc(ri: int) -> float:
        c_idx = torch.nonzero(rec_cm[b2:b3, ri], as_tuple=False).squeeze(-1)[:8]
        return float(ht_f[b2:b3, ri][c_idx].mean().item()) if c_idx.numel() > 0 else 0.0

    extra_ep3 = v9_ga.EP3_METRICS if str(stream.world_tag) == "ep3_a4" else ()
    per_world: list[dict[str, float]] = []
    for wi in range(n_eval):
        rep_idxs = [r * n_eval + wi for r in range(n_reps)]
        row_d: dict[str, float] = {}
        for m in (PROBE_METRICS + extra_ep3):
            row_d[m] = float(np.mean([float(rows[ri][m]) for ri in rep_idxs])) if all(m in rows[ri] for ri in rep_idxs) else float(np.mean([_first8_acc(ri) for ri in rep_idxs]))
        e2_late = _masked_acc(max(b2, b3 - 100), b3, rep_idxs)
        row_d["era2_late_acc"] = e2_late
        row_d["late3_mean_acc_300"] = float(np.mean([_masked_acc(max(b0, b1 - tail300), b1, rep_idxs), _masked_acc(max(b1, b2 - tail300), b2, rep_idxs), _masked_acc(max(b2, b3 - tail300), b3, rep_idxs)]))
        row_d["late3_mean_acc_100"] = float(np.mean([row_d["era0_late_acc"], row_d["era1_late_acc"], e2_late]))
        per_world.append(row_d)

    ready_per_world = max(1.0, float(stream.ready_unit.to(torch.float32).sum().item()) / float(n_eval))
    dead_motor = float(sb["dead_cnt"].mean().item()) / ready_per_world
    summary = {m: v7._summarize_vector([pw[m] for pw in per_world]) for m in (PROBE_METRICS + extra_ep3 + ("era2_late_acc", "late3_mean_acc_300", "late3_mean_acc_100"))}
    summary["dead_motor_frac"] = round(dead_motor, 5)
    if reward_shift != 0.0:
        summary["adj_overall_return"] = round(float(summary["overall_return"]["mean"]) - float(reward_shift), 5)
    return summary, per_world, rec_rew


def evaluate_v8_runs(
    *,
    arm: str = "b",
    world_tag: str = "mirror_a4",
    optimizer: str = "shade",
    runs_dir: Path,
    out_json: Path,
    chunk_trials: int = 0,
    eval_reps: int = 4,
    eval_seeds: list[int] | None = None,
    input_mode: str = "pulse",
    gpu_profile: str = "auto",
    device: torch.device,
) -> dict[str, Any]:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    t0 = time.perf_counter()
    arm_n = k8.normalize_v8_arm(arm)
    im_norm = v6._normalize_input_mode(input_mode)
    opt_n = str(optimizer).strip().lower()
    arm_name = _v8_arm_name(arm_n)
    prefix = _v8_ckpt_prefix(arm_n)
    v_dim = _v8_dim(arm_n)
    im_suf = "" if im_norm == "clamped" else f"_{im_norm}"
    opt_suf = "" if opt_n == "shade" else f"_{opt_n}"

    if eval_seeds is None:
        found: list[int] = []
        for p in runs_dir.glob(f"{prefix}_{world_tag}{im_suf}{opt_suf}_s*.pt"):
            m = re.fullmatch(rf"{re.escape(prefix)}_{re.escape(world_tag)}{re.escape(im_suf)}{re.escape(opt_suf)}_s(\d+)", p.stem)
            if m:
                found.append(int(m.group(1)))
        seeds_list = sorted(found) if found else [0]
    else:
        seeds_list = [int(x) for x in eval_seeds]

    eval_1200 = v9_ga.build_v9_stream(world_tag, v7.EVAL_WORLD_SEEDS, split="eval", era_len=1200, device=device)
    eval_2400 = v9_ga.build_v9_stream(world_tag, v7.EVAL_WORLD_SEEDS, split="eval", era_len=2400, device=device)
    gumb_1200_snap = sample_gumbel_stream(eval_1200.total_ticks, eval_1200.b_unit, eval_1200.action_dim, seed=910_000, device=device)
    per_seed_res: dict[str, Any] = {}
    pw12_by_seed, pw24_by_seed = [], []
    evo_gens_obs = 160
    metric_key = "mix_exam_acc" if str(world_tag) == "ep3_a4" else "late3_mean_acc_300"

    for s in seeds_list:
        ck_path = runs_dir / f"{prefix}_{world_tag}{im_suf}{opt_suf}_s{s}.pt"
        if not ck_path.is_file():
            raise FileNotFoundError(f"Missing trained V8 checkpoint: {ck_path}")
        tr_data = torch.load(ck_path, map_location="cpu", weights_only=False)
        g_champ = tr_data["genome"].clone()
        assert int(g_champ.numel()) == v_dim
        tlog = tr_data["tlog"]
        evo_gens_obs = int(tlog.get("evo_gens", evo_gens_obs))

        print(f"\n=== EVALUATING [{arm_name} | opt={opt_n} | world={world_tag} | input={im_norm} | seed={s}] ===", flush=True)
        ev12, pw12, rew12 = eval_v8_on_stream(genome=g_champ, arm=arm_n, stream=eval_1200, train_seed=s, chunk_trials=chunk_trials, n_reps=eval_reps, input_mode=im_norm, gpu_profile=gpu_profile, device=device, plastic=True)
        ev24, pw24, _ = eval_v8_on_stream(genome=g_champ, arm=arm_n, stream=eval_2400, train_seed=s, chunk_trials=chunk_trials, n_reps=eval_reps, input_mode=im_norm, gpu_profile=gpu_profile, device=device, plastic=True)
        np12, _, _ = eval_v8_on_stream(genome=g_champ, arm=arm_n, stream=eval_1200, train_seed=s, chunk_trials=chunk_trials, n_reps=2, input_mode=im_norm, gpu_profile=gpu_profile, device=device, plastic=False)

        perm_gen = torch.Generator(device="cpu").manual_seed(800_000 + s)
        n_eval = int(eval_1200.b_unit)
        n_shuf_reps = max(1, min(2, int(rew12.shape[1] // n_eval)))
        shuf_r = rew12[:, : n_shuf_reps * n_eval].clone()
        for wi in range(n_eval):
            rdy_idx = torch.nonzero(eval_1200.ready_unit[:, wi], as_tuple=False).squeeze(-1)
            if rdy_idx.numel() > 1:
                for rep in range(n_shuf_reps):
                    col = rep * n_eval + wi
                    p_r = torch.randperm(rdy_idx.numel(), generator=perm_gen).to(device)
                    shuf_r[rdy_idx, col] = shuf_r[rdy_idx[p_r], col]
        shuf12, _, _ = eval_v8_on_stream(genome=g_champ, arm=arm_n, stream=eval_1200, train_seed=s, chunk_trials=chunk_trials, n_reps=n_shuf_reps, input_mode=im_norm, gpu_profile=gpu_profile, device=device, plastic=True, shuffled_rewards=shuf_r)
        osens12, _, _ = eval_v8_on_stream(genome=g_champ, arm=arm_n, stream=eval_1200, train_seed=s, chunk_trials=chunk_trials, n_reps=2, input_mode=im_norm, gpu_profile=gpu_profile, device=device, plastic=True, omit_sensory=True)
        tax12, _, _ = eval_v8_on_stream(genome=g_champ, arm=arm_n, stream=eval_1200, train_seed=s, chunk_trials=chunk_trials, n_reps=2, input_mode=im_norm, gpu_profile=gpu_profile, device=device, plastic=True, reward_shift=-0.05)
        flow_diag = _measure_live_v8_flow(world_tag=world_tag, genome=g_champ, arm=arm_n, input_mode=im_norm, gpu_profile=gpu_profile, device=device)

        mech_ab: dict[str, Any] = {}
        full_vec = [pw[metric_key] for pw in pw12]
        for ktag, key_names in (
            ("zero_all_forcing_1200", ("c_f", "c_io_s_pos", "c_io_s_neg", "c_io_m")),
            ("zero_io_only_1200", ("c_io_s_pos", "c_io_s_neg", "c_io_m")),
            ("zero_mid_force_only_1200", ("c_f",)),
        ):
            g_z = _zero_v8_genes(g_champ, key_names, arm=arm_n)
            zk12, pw_zk12, _ = eval_v8_on_stream(genome=g_z, arm=arm_n, stream=eval_1200, train_seed=s, chunk_trials=chunk_trials, n_reps=eval_reps, input_mode=im_norm, gpu_profile=gpu_profile, device=device, plastic=True)
            mech_ab[ktag] = {"summary": zk12, "delta_vs_full": v7._paired_comparison([pw[metric_key] for pw in pw_zk12], full_vec)}

        steady_fields = _capture_steady_v8_fields(genome=g_champ, arm=arm_n, stream=eval_1200, gumbel_unit=gumb_1200_snap, train_seed=s, input_mode=im_norm, gpu_profile=gpu_profile, device=device)
        frz12, pw_frz12, _ = eval_v8_on_stream(genome=g_champ, arm=arm_n, stream=eval_1200, train_seed=s, chunk_trials=chunk_trials, n_reps=eval_reps, input_mode=im_norm, gpu_profile=gpu_profile, device=device, plastic=True, frozen_fluid=True, frozen_fields=steady_fields)
        mech_ab["frozen_fluid_1200"] = {"summary": frz12, "delta_vs_full": v7._paired_comparison([pw[metric_key] for pw in pw_frz12], full_vec)}

        if arm_n in ("b", "c"):
            zfb12, pw_zfb12, _ = eval_v8_on_stream(genome=g_champ, arm=arm_n, stream=eval_1200, train_seed=s, chunk_trials=chunk_trials, n_reps=eval_reps, input_mode=im_norm, gpu_profile=gpu_profile, device=device, plastic=True, zero_fb_flow=True)
            mech_ab["zero_fb_flow_1200"] = {"summary": zfb12, "delta_vs_full": v7._paired_comparison([pw[metric_key] for pw in pw_zfb12], full_vec)}
        if arm_n == "c":
            g_zn = _zero_v8_genes(g_champ, ("kappa_nudge", "beta_nudge"), arm="c")
            zn12, pw_zn12, _ = eval_v8_on_stream(genome=g_zn, arm="c", stream=eval_1200, train_seed=s, chunk_trials=chunk_trials, n_reps=eval_reps, input_mode=im_norm, gpu_profile=gpu_profile, device=device, plastic=True)
            mech_ab["zero_nudge_1200"] = {"summary": zn12, "delta_vs_full": v7._paired_comparison([pw[metric_key] for pw in pw_zn12], full_vec)}
        if world_tag in ("mirror_a4", "ep3_a4"):
            oc1_12, pw_oc1_12, _ = eval_v8_on_stream(genome=g_champ, arm=arm_n, stream=eval_1200, train_seed=s, chunk_trials=chunk_trials, n_reps=eval_reps, input_mode=im_norm, gpu_profile=gpu_profile, device=device, plastic=True, omit_cue1=True)
            mech_ab["omit_cue1_1200"] = {"summary": oc1_12, "delta_vs_full": v7._paired_comparison([pw[metric_key] for pw in pw_oc1_12], full_vec)}
        if world_tag == "ep3_a4":
            octx_12, pw_octx_12, _ = eval_v8_on_stream(genome=g_champ, arm=arm_n, stream=eval_1200, train_seed=s, chunk_trials=chunk_trials, n_reps=eval_reps, input_mode=im_norm, gpu_profile=gpu_profile, device=device, plastic=True, omit_ctx=True)
            mech_ab["omit_ctx_1200"] = {"summary": octx_12, "delta_vs_full": v7._paired_comparison([pw[metric_key] for pw in pw_octx_12], full_vec)}

        per_seed_res[str(s)] = {
            "train_log": tlog,
            "raw_genome": [round(float(x), 6) for x in g_champ.tolist()],
            "decoded_genome": format_decoded_v8_genome(g_champ, arm=arm_n),
            "eval_1200": ev12,
            "eval_2400": ev24,
            "causal_controls_1200_reps2": {"no_plasticity": np12, "shuffled_reward": shuf12, "omit_sensory": osens12, "tax_neg005": tax12},
            "mechanism_ablations_1200_reps4": mech_ab,
            "live_flow_diag": flow_diag,
        }
        pw12_by_seed.append(pw12)
        pw24_by_seed.append(pw24)
        if world_tag == "ep3_a4":
            print(
                f"  [{arm_name} s{s}] MIX-1200={ev12['mix_exam_acc']['mean']:.4f} "
                f"(ep={ev12['ep0_mix_acc']['mean']:.3f}/{ev12['ep1_mix_acc']['mean']:.3f}/{ev12['ep2_mix_acc']['mean']:.3f}, "
                f"minEp={ev12['mix_exam_min_ep_acc']['mean']:.3f}, sw={ev12['ep_switch_acc']['mean']:.3f}) "
                f"| MIX-2400={ev24['mix_exam_acc']['mean']:.4f} | omitSens={osens12['commit_acc']['mean']:.4f} "
                f"| omitC1={mech_ab.get('omit_cue1_1200', {}).get('delta_vs_full', {}).get('diff_mean', 0.0):+.4f} "
                f"| omitCtx={mech_ab.get('omit_ctx_1200', {}).get('delta_vs_full', {}).get('diff_mean', 0.0):+.4f}",
                flush=True,
            )
        else:
            print(
                f"  [{arm_name} s{s}] EVAL-1200={ev12['commit_acc']['mean']:.4f} (late3={ev12['late3_mean_acc_300']['mean']:.4f}) "
                f"| EVAL-2400={ev24['commit_acc']['mean']:.4f} | omitSens={osens12['commit_acc']['mean']:.4f} | omitC1={mech_ab.get('omit_cue1_1200', {}).get('delta_vs_full', {}).get('diff_mean', 0.0):+.4f}",
                flush=True,
            )

    n_w, n_seeds = len(pw12_by_seed[0]), len(seeds_list)
    extra_ep3 = v9_ga.EP3_METRICS if str(world_tag) == "ep3_a4" else ()
    agg_keys = ("overall_return", "commit_acc", "late3_mean_acc_300", "late3_mean_acc_100", "era0_late_acc", "era1_late_acc", "era2_late_acc", "revisit_first4_acc") + extra_ep3
    agg_pw_12 = {m: [float(np.mean([pw12_by_seed[si][wi][m] for si in range(n_seeds)])) for wi in range(n_w)] for m in agg_keys}
    agg_pw_24 = {m: [float(np.mean([pw24_by_seed[si][wi][m] for si in range(n_seeds)])) for wi in range(n_w)] for m in agg_keys}
    ddof_val = 1 if n_seeds > 1 else 0
    seed_stats_12, seed_stats_24 = {}, {}
    for m in ("commit_acc", "late3_mean_acc_300", "late3_mean_acc_100", "era0_late_acc", "era1_late_acc", "era2_late_acc", "revisit_first4_acc") + extra_ep3:
        vals12 = [float(per_seed_res[str(si)]["eval_1200"][m]["mean"]) for si in seeds_list]
        vals24 = [float(per_seed_res[str(si)]["eval_2400"][m]["mean"]) for si in seeds_list]
        seed_stats_12[m] = {"per_seed": [round(v, 5) for v in vals12], "mean": round(float(np.mean(vals12)), 5), "std": round(float(np.std(vals12, ddof=ddof_val)), 5), "min": round(float(min(vals12)), 5)}
        seed_stats_24[m] = {"per_seed": [round(v, 5) for v in vals24], "mean": round(float(np.mean(vals24)), 5), "std": round(float(np.std(vals24, ddof=ddof_val)), 5), "min": round(float(min(vals24)), 5)}

    payload = {
        "config": {
            "arm_name": arm_name, "arm": arm_n, "optimizer": opt_n, "topo": TOPO_NAME, "world_tag": world_tag, "input_mode": im_norm,
            "dim": v_dim, "n_mid": N_MID, "k_syn": K_SYN, "mac_n": MAC_N, "evo_gens": evo_gens_obs,
            "seeds": seeds_list, "eval_gpu": torch.cuda.get_device_name(0),
        },
        "per_seed": per_seed_res,
        "seed_stats_1200": seed_stats_12,
        "seed_stats_2400": seed_stats_24,
        "world_agg_1200": {m: v7._summarize_vector(v) for m, v in agg_pw_12.items()},
        "world_agg_2400": {m: v7._summarize_vector(v) for m, v in agg_pw_24.items()},
        "eval_wall_sec": round(time.perf_counter() - t0, 2),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {arm_name} results to {out_json} (eval_wall={payload['eval_wall_sec']:.1f}s)", flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, required=True, choices=["preflight", "train", "eval"])
    parser.add_argument("--arm", type=str, default="b", choices=list(k8.ALL_V8_ARMS))
    parser.add_argument("--world", type=str, default="mirror_a4", choices=list(ALL_V8_WORLDS))
    parser.add_argument("--optimizer", type=str, default="shade", choices=list(ALL_V8_OPTIMIZERS))
    parser.add_argument("--input-mode", type=str, default="pulse", choices=list(v6.ALL_INPUT_MODES))
    parser.add_argument("--gpu-profile", type=str, default="auto", choices=list(k8.ALL_V8_GPU_PROFILES))
    parser.add_argument("--train-seed", type=int, default=0)
    parser.add_argument("--evo-gens", type=int, default=160)
    parser.add_argument("--n-pop", type=int, default=96)
    parser.add_argument("--n-dev", type=int, default=4)
    parser.add_argument("--era-len", type=int, default=1200)
    parser.add_argument("--eval-reps", type=int, default=4)
    parser.add_argument("--eval-seeds", type=str, default="auto")
    parser.add_argument("--chunk-trials", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=5)
    parser.add_argument("--no-bench", action="store_true")
    parser.add_argument("--runs-dir", type=str, default=str(DATA_DIR / "v8_runs"))
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA device required"
    arm_n = k8.normalize_v8_arm(args.arm)
    im_norm = v6._normalize_input_mode(args.input_mode)
    opt_n = str(args.optimizer).strip().lower()
    arm_name = _v8_arm_name(arm_n)
    prefix = _v8_ckpt_prefix(arm_n)
    im_suf = "" if im_norm == "clamped" else f"_{im_norm}"
    opt_suf = "" if opt_n == "shade" else f"_{opt_n}"

    if args.mode == "preflight":
        preflight_verify_v8(device, arm=arm_n, world_tag=args.world, input_mode=im_norm, gpu_profile=args.gpu_profile, bench_gen=not args.no_bench)
        print(f"{arm_name} preflight passed cleanly.", flush=True)
        return

    eff_chunk = int(args.chunk_trials)
    if args.mode == "train":
        runs_dir = Path(args.runs_dir)
        runs_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = runs_dir / f"{prefix}_{args.world}{im_suf}{opt_suf}_s{args.train_seed}.pt"
        state_path = runs_dir / f"{prefix}_{args.world}{im_suf}{opt_suf}_s{args.train_seed}_gen{args.evo_gens}_state.pt"
        if opt_n == "ga":
            g_champ, tlog = train_v8_ga(
                arm=arm_n, world_tag=args.world, train_seed=args.train_seed, evo_gens=args.evo_gens,
                n_pop=args.n_pop, n_dev=args.n_dev, chunk_trials=eff_chunk, max_d_ticks=64, era_len=args.era_len,
                input_mode=im_norm, gpu_profile=args.gpu_profile, device=device, state_out=state_path, log_every=args.log_every,
            )
        else:
            g_champ, tlog = train_v8_shade(
                arm=arm_n, world_tag=args.world, train_seed=args.train_seed, evo_gens=args.evo_gens,
                n_pop=args.n_pop, n_dev=args.n_dev, chunk_trials=eff_chunk, max_d_ticks=64, era_len=args.era_len,
                input_mode=im_norm, gpu_profile=args.gpu_profile, device=device, state_out=state_path, log_every=args.log_every,
            )
        tmp_c = ckpt_path.with_suffix(".tmp")
        torch.save({"arm": arm_name, "arm_id": arm_n, "optimizer": opt_n, "topo": TOPO_NAME, "world_tag": args.world, "input_mode": im_norm, "train_seed": int(args.train_seed), "genome": g_champ, "tlog": tlog}, tmp_c)
        os.replace(tmp_c, ckpt_path)
        print(f"Saved {arm_name} checkpoint to {ckpt_path} and resume state to {state_path}", flush=True)
        return

    if args.mode == "eval":
        out_j = Path(args.out_json) if args.out_json else (Path(args.runs_dir) / f"ns_mac_{prefix}_{args.world}{im_suf}{opt_suf}_results.json")
        es_arg = str(args.eval_seeds).strip()
        eval_seeds_parsed = None if es_arg.lower() == "auto" else [int(x.strip()) for x in es_arg.split(",") if x.strip()]
        evaluate_v8_runs(
            arm=arm_n, world_tag=args.world, optimizer=opt_n, runs_dir=Path(args.runs_dir), out_json=out_j,
            chunk_trials=eff_chunk, eval_reps=args.eval_reps, eval_seeds=eval_seeds_parsed,
            input_mode=im_norm, gpu_profile=args.gpu_profile, device=device,
        )


if __name__ == "__main__":
    main()
