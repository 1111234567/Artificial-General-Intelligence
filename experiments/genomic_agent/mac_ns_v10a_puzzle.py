"""MAC Navier-Stokes V10-A: 416D Series-Parallel Puzzle Developmental Genome + Unified Bottleneck Write-Back.

Zero-overhead hot-loop reuse of V9's pure-FP32 `REG_MID_OUT` `16^3` NVRTC CUDA kernel
(`experiments/genomic_agent/mac_ns_v9_kernel.py`), upgrading ONLY birth development and
inter-generational bottleneck compression while keeping adult forward dynamics, 3D fluid physics,
2-port dual-sign readout, and outgoing flow-gated 3-factor local plasticity 100% identical to V9.

Architecture (`V10A_DIM = 416`, 7 modular puzzle blocks):
  - Block 0 [0:16]   (16D): V9 physical + fluid base (0..14) + distance penalty log(gamma_d) (15).
  - Block 1 [16:64]  (48D): M=4 3D Gaussian nuclei (12D each), canonicalized by ascending mu_x.
  - Block 2 [64:148] (84D): Series frontend cell differentiation MLP `g_cell` (6->6->3, 63D) +
                            zero-centered linear node-param modulation `W_node` (7x3, 21D).
  - Blocks 3..6 [148:416] (4 x 67D = 268D): 4 parallel shallow wiring branches `f_wire^(0..3)`
                            (`10->5(tanh)->2`), summed in physical space to produce unified
                            full-graph `24->8` outgoing edge affinity `a_{i->j}` and structured
                            birth weight mean `mu_{i->j}` across all 786 nodes (preserving
                            `s_to_m_shortcuts == 0` and exact `dual_perm` equivariance).

Controlled Arms (same `ep3_a4` pulse world & 4-Island Metaheuristic GA):
  - `v10a_ga` (Arm 1): 416D puzzle development + forced modular crossover, write-back OFF (`beta_lam=0`).
  - `v10a_wb` (Arm 2): 416D puzzle development + forced modular crossover + unified full-graph
                       proximal-L2 bottleneck write-back (`beta_lam=0.20`, ~103:1 compression)
                       producing competitive write-back offspring (never overwriting hard elites;
                       adult life & held-out eval remain 100% `torch.no_grad()`).
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from experiments.continual_benchmark import stats as cstats
from experiments.genomic_agent import mac_ns_v6_grid16 as g16
from experiments.genomic_agent import mac_ns_v6_ioflow as v6
from experiments.genomic_agent import mac_ns_v7_pure as v7
from experiments.genomic_agent import mac_ns_v9_ga as v9_ga
from experiments.genomic_agent import mac_ns_v9_kernel as k9
from experiments.genomic_agent import mac_ns_v9_kernel_g4 as k9_g4
from experiments.genomic_agent import mac_ns_v9_outgoing as v9

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_DIR: Path = REPO_ROOT / "data" / "mac-ns-fluid"

P_DIM: int = v9.P_DIM          # 16
N_MID: int = v9.N_MID          # 768
A_PORTS: int = v9.A_PORTS      # 2
N_TIS: int = v9.N_TIS          # 770
N_SEND: int = v9.N_SEND        # 784
N_SRC: int = v9.N_SRC          # 786
K_SYN: int = v9.K_SYN          # 8
K_CAND: int = 24               # 24 nearest candidates -> top-8 outgoing edges
MAC_CELLS: int = v9.MAC_CELLS  # 4096

N_NUCLEI: int = 4
NUC_DIM: int = 12
N_ZONES: int = 1 + N_NUCLEI    # 5 (bg + 4 nuclei)
Z_CELL_DIM: int = 3
CELL_IN_DIM: int = N_ZONES + 1  # 6 (pi_5 + xi_1)
CELL_HID_DIM: int = 6
CELL_MLP_DIM: int = CELL_IN_DIM * CELL_HID_DIM + CELL_HID_DIM + CELL_HID_DIM * Z_CELL_DIM + Z_CELL_DIM  # 63
W_NODE_DIM: int = 7 * Z_CELL_DIM  # 21

N_BRANCHES: int = 4
WIRE_IN_DIM: int = 2 * Z_CELL_DIM + 4  # 10 (z_i[3], z_j[3], u_ij[3], d_tilde[1])
WIRE_HID_DIM: int = 5
WIRE_OUT_DIM: int = 2                  # (delta_a, delta_mu)
WIRE_BR_DIM: int = WIRE_IN_DIM * WIRE_HID_DIM + WIRE_HID_DIM + WIRE_HID_DIM * WIRE_OUT_DIM + WIRE_OUT_DIM  # 67

OFF_BASE: int = 0
OFF_GAMMA_D: int = 15
OFF_NUC: int = 16
OFF_CELL: int = 64
OFF_WNODE: int = OFF_CELL + CELL_MLP_DIM  # 127
OFF_WIRE: int = OFF_WNODE + W_NODE_DIM    # 148
V10A_DIM: int = OFF_WIRE + N_BRANCHES * WIRE_BR_DIM  # 416

V10A_BLOCKS: tuple[slice, ...] = (
    slice(0, 16),      # Block 0: V9 base 15D + gamma_d
    slice(16, 64),     # Block 1: 4 x 12D Gaussian nuclei
    slice(64, 148),    # Block 2: g_cell (63D) + W_node (21D)
    slice(148, 215),   # Block 3: wire branch 0 (67D)
    slice(215, 282),   # Block 4: wire branch 1 (67D)
    slice(282, 349),   # Block 5: wire branch 2 (67D)
    slice(349, 416),   # Block 6: wire branch 3 (67D)
)
V10A_WHOLE_BLOCKS: tuple[int, ...] = (2, 3, 4, 5, 6)
V10A_CORE_BLOCKS: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6)
V10A_BG7_IDX: tuple[int, ...] = v7.V7_MN_BG7_IDX  # (1, 2, 3, 4, 11, 12, 14)

ALL_V10A_ARMS: tuple[str, ...] = ("ga", "wb")
TOPO_NAME: str = "box784_k24to8_puzzle416"

_V10A_SEED_CACHE: OrderedDict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = OrderedDict()
MAX_V10A_SEED_CACHE: int = 64


def normalize_v10a_arm(arm: str) -> str:
    a = str(arm).strip().lower()
    if a in ("ga", "v10a_ga", "1", "arm1", "no_wb"):
        return "ga"
    if a in ("wb", "v10a_wb", "2", "arm2", "writeback"):
        return "wb"
    raise ValueError(f"Unknown V10-A arm {arm!r}; expected 'ga' or 'wb'")


def v10a_arm_name(arm: str) -> str:
    return f"v10a_{normalize_v10a_arm(arm)}"


# ---------------------------------------------------------------------------
# 416D Genome Canonicalization, Zero-Degenerate Init & Wide Zero-Prior Bounds
# ---------------------------------------------------------------------------

def canonicalize_nuclei_by_x(raw_g: torch.Tensor) -> torch.Tensor:
    """Sort the 4 Gaussian nuclei by ascending mu_x and permute W1_cell columns 1..4 identically (0.0 drift)."""
    squeeze_out = raw_g.ndim == 1
    g = raw_g.unsqueeze(0).clone() if squeeze_out else raw_g.clone()
    b_size = int(g.shape[0])
    nucs = g[:, OFF_NUC:OFF_CELL].reshape(b_size, N_NUCLEI, NUC_DIM)
    # Ascending raw logit mu_x is strictly monotonic with sigmoid(mu_x)
    order = torch.argsort(nucs[:, :, 0], dim=1, stable=True)  # (B, 4)
    idx_nuc = order[:, :, None].expand(b_size, N_NUCLEI, NUC_DIM)
    g[:, OFF_NUC:OFF_CELL] = torch.gather(nucs, 1, idx_nuc).reshape(b_size, N_NUCLEI * NUC_DIM)

    # Permute columns 1..4 of W1_cell (shape [B, 6_out, 6_in] where in cols are [bg, nuc0..3, xi])
    w1 = g[:, OFF_CELL : OFF_CELL + CELL_IN_DIM * CELL_HID_DIM].reshape(b_size, CELL_HID_DIM, CELL_IN_DIM)
    w1_nucs = w1[:, :, 1 : 1 + N_NUCLEI]
    idx_col = order[:, None, :].expand(b_size, CELL_HID_DIM, N_NUCLEI)
    w1_sorted = w1.clone()
    w1_sorted[:, :, 1 : 1 + N_NUCLEI] = torch.gather(w1_nucs, 2, idx_col)
    g[:, OFF_CELL : OFF_CELL + CELL_IN_DIM * CELL_HID_DIM] = w1_sorted.reshape(b_size, CELL_IN_DIM * CELL_HID_DIM)
    return g[0] if squeeze_out else g


def make_v10a_v9_degenerate_genome(v9_g51: torch.Tensor) -> torch.Tensor:
    """Embed a 51D V9 genome into 416D with zero W_node / zero wire output layers and inactivated nuc3."""
    if int(v9_g51.numel()) != v9.V9_DIM:
        raise ValueError(f"Expected 51D V9 genome, got {tuple(v9_g51.shape)}")
    g = torch.zeros((V10A_DIM,), dtype=torch.float32)
    g[0:15] = v9_g51[0:15].to(dtype=torch.float32)
    g[OFF_GAMMA_D] = 0.0  # gamma_d = 1.0
    # Copy V9's 3 nuclei into nuc0..2, set nuc3 w_mix = exp(-40) ~ 0 with bg7 params
    g[OFF_NUC : OFF_NUC + 3 * NUC_DIM] = v9_g51[15:51].to(dtype=torch.float32)
    off3 = OFF_NUC + 3 * NUC_DIM
    g[off3 : off3 + 3] = torch.tensor([1.65823, 0.0, 0.0], dtype=torch.float32)
    g[off3 + 3] = -1.71480
    g[off3 + 4] = -40.0  # w_mix_3 ~= 0 -> exact degeneracy to 3 nuclei
    for j, b_i in enumerate(V10A_BG7_IDX):
        g[off3 + 5 + j] = g[b_i]
    # W_node = 0, wire output layers W2/b2 = 0 -> exact V9 degeneracy
    return g


def make_wide_v10a_bounds() -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-prior wide multi-scale scatter bounds for 416D V10-A genomes (unconstrained after gen 0)."""
    l51, h51 = v9_ga.make_wide_v9_bounds()
    low = torch.zeros((V10A_DIM,), dtype=torch.float32)
    high = torch.zeros((V10A_DIM,), dtype=torch.float32)

    low[0:15], high[0:15] = l51[0:15], h51[0:15]
    low[OFF_GAMMA_D], high[OFF_GAMMA_D] = -1.0, 1.5  # gamma_d in [0.37, 4.48]

    # 4 nuclei covering the full 3D box
    for k in range(N_NUCLEI):
        off = OFF_NUC + k * NUC_DIM
        low[off : off + 3], high[off : off + 3] = -2.5, 2.5
        low[off + 3], high[off + 3] = -2.8, -0.5
        low[off + 4], high[off + 4] = -2.5, 2.0
        for j, b_i in enumerate(V10A_BG7_IDX):
            low[off + 5 + j] = low[b_i]
            high[off + 5 + j] = high[b_i]

    # Block 2: g_cell (6->6->3) + W_node (7x3)
    p = OFF_CELL
    low[p : p + 36], high[p : p + 36] = -1.5, 1.5       # W1_cell
    p += 36
    low[p : p + 6], high[p : p + 6] = -0.75, 0.75       # b1_cell
    p += 6
    low[p : p + 18], high[p : p + 18] = -1.5, 1.5       # W2_cell
    p += 18
    low[p : p + 3], high[p : p + 3] = -0.75, 0.75       # b2_cell
    p += 3
    assert p == OFF_WNODE
    # W_node (7 rows x 3 cols): row 2 is c_f (larger linear scale)
    wn_lo = torch.full((7, Z_CELL_DIM), -0.6, dtype=torch.float32)
    wn_hi = torch.full((7, Z_CELL_DIM), 0.6, dtype=torch.float32)
    wn_lo[2, :], wn_hi[2, :] = -4.0, 4.0
    low[OFF_WNODE:OFF_WIRE] = wn_lo.reshape(-1)
    high[OFF_WNODE:OFF_WIRE] = wn_hi.reshape(-1)

    # Blocks 3..6: 4 parallel shallow wiring branches (10->5->2, 67D each)
    for m in range(N_BRANCHES):
        bm = OFF_WIRE + m * WIRE_BR_DIM
        low[bm : bm + 50], high[bm : bm + 50] = -1.2, 1.2     # W1 (5x10)
        low[bm + 50 : bm + 55], high[bm + 50 : bm + 55] = -0.6, 0.6  # b1 (5)
        low[bm + 55 : bm + 60], high[bm + 55 : bm + 60] = -0.6, 0.6  # W2_a (5)
        low[bm + 60 : bm + 65], high[bm + 60 : bm + 65] = -0.3, 0.3  # W2_mu (5)
        low[bm + 65 : bm + 67], high[bm + 65 : bm + 67] = -0.15, 0.15  # b2 (2)
    return low, high


def decode_v10a_genome(raw_g: torch.Tensor) -> dict[str, torch.Tensor]:
    """Decode unconstrained 416D V10-A genome tensor `(..., 416)` into physical & MLP parameter tensors."""
    if int(raw_g.shape[-1]) != V10A_DIM:
        raise ValueError(f"Expected V10-A 416D genome, got shape {tuple(raw_g.shape)}")
    squeeze_out = raw_g.ndim == 1
    g = raw_g.unsqueeze(0) if squeeze_out else raw_g
    b_size = int(g.shape[0])

    d_raw = torch.exp(g[:, 0].clamp(-20.0, 20.0))
    d_ticks = torch.round(d_raw).clamp(1.0, 1e6).to(torch.int32)
    bg_raw7 = torch.stack([g[:, idx] for idx in V10A_BG7_IDX], dim=-1)  # (B, 7)

    nucs = g[:, OFF_NUC:OFF_CELL].reshape(b_size, N_NUCLEI, NUC_DIM)
    nuc_mu = torch.sigmoid(nucs[:, :, 0:3])
    nuc_sigma = torch.exp(nucs[:, :, 3].clamp(-20.0, 20.0))
    nuc_w_mix_raw = nucs[:, :, 4]
    nuc_w_mix = torch.exp(nuc_w_mix_raw.clamp(-45.0, 20.0))
    nuc_raw7 = nucs[:, :, 5:12]  # (B, 4, 7)

    p = OFF_CELL
    cell_w1 = g[:, p : p + 36].reshape(b_size, CELL_HID_DIM, CELL_IN_DIM)
    p += 36
    cell_b1 = g[:, p : p + 6]
    p += 6
    cell_w2 = g[:, p : p + 18].reshape(b_size, Z_CELL_DIM, CELL_HID_DIM)
    p += 18
    cell_b2 = g[:, p : p + 3]
    w_node = g[:, OFF_WNODE:OFF_WIRE].reshape(b_size, 7, Z_CELL_DIM)

    wire_raw = g[:, OFF_WIRE:V10A_DIM].reshape(b_size, N_BRANCHES, WIRE_BR_DIM)
    wire_w1 = wire_raw[:, :, 0:50].reshape(b_size, N_BRANCHES, WIRE_HID_DIM, WIRE_IN_DIM)
    wire_b1 = wire_raw[:, :, 50:55]                                          # (B, 4, 5)
    wire_w2 = wire_raw[:, :, 55:65].reshape(b_size, N_BRANCHES, WIRE_OUT_DIM, WIRE_HID_DIM)  # (B, 4, 2, 5)
    wire_b2 = wire_raw[:, :, 65:67]                                          # (B, 4, 2)

    out: dict[str, torch.Tensor] = {
        "d_ticks": d_ticks,
        "d_ticks_raw": d_raw,
        "sigma_w0": torch.exp(g[:, 1].clamp(-20.0, 20.0)),
        "a_act": torch.exp(g[:, 2].clamp(-20.0, 20.0)),
        "c_f": g[:, 3],
        "lam_u": torch.sigmoid(g[:, 4]),
        "dt": torch.exp(g[:, 5].clamp(-20.0, 20.0)),
        "mu_visc": torch.exp(g[:, 6].clamp(-20.0, 20.0)),
        "nu": torch.exp(g[:, 7].clamp(-20.0, 20.0)),
        "c_io_s_pos": g[:, 8],
        "c_io_s_neg": g[:, 9],
        "c_io_m": g[:, 10],
        "eta_w": torch.exp(g[:, 11].clamp(-20.0, 20.0)),
        "lam_e_tick": torch.sigmoid(g[:, 12]),
        "lam_r": torch.sigmoid(g[:, 13]),
        "lam_w": torch.sigmoid(g[:, 14]),
        "gamma_d": torch.exp(g[:, OFF_GAMMA_D].clamp(-20.0, 20.0)),
        "bg_raw7": bg_raw7,
        "nuc_mu": nuc_mu,
        "nuc_sigma": nuc_sigma,
        "nuc_w_mix_raw": nuc_w_mix_raw,
        "nuc_w_mix": nuc_w_mix,
        "nuc_raw7": nuc_raw7,
        "cell_w1": cell_w1,
        "cell_b1": cell_b1,
        "cell_w2": cell_w2,
        "cell_b2": cell_b2,
        "w_node": w_node,
        "wire_w1": wire_w1,
        "wire_b1": wire_b1,
        "wire_w2": wire_w2,
        "wire_b2": wire_b2,
    }
    if squeeze_out:
        return {k: v[0] for k, v in out.items()}
    return out


# ---------------------------------------------------------------------------
# Vectorized GPU Birth Development: 4-Nuclei + g_cell + 4-Branch Parallel WireNet
# ---------------------------------------------------------------------------

def _get_or_build_v10a_seed_tpl(sk: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministically sample & cache `(eps_fg [552, 3], zw_out [784, 8], xi_node [786])` per birth seed."""
    key = int(sk)
    if key in _V10A_SEED_CACHE:
        _V10A_SEED_CACHE.move_to_end(key)
        return _V10A_SEED_CACHE[key]
    # Keep first two draws bit-identical to V9 (`eps_fg`, `zw_out`) for exact V9 degeneracy checks!
    gen = torch.Generator(device="cpu").manual_seed(key)
    eps_fg = torch.randn((v7.V7_MN_N_FG, 3), generator=gen, dtype=torch.float32)
    zw_out = torch.randn((N_SEND, K_SYN), generator=gen, dtype=torch.float32)
    xi_node = torch.randn((N_SRC,), generator=gen, dtype=torch.float32)
    _V10A_SEED_CACHE[key] = (eps_fg, zw_out, xi_node)
    _V10A_SEED_CACHE.move_to_end(key)
    while len(_V10A_SEED_CACHE) > MAX_V10A_SEED_CACHE:
        _V10A_SEED_CACHE.popitem(last=False)
    return eps_fg, zw_out, xi_node


def _sample_v10a_pos_mid_u(
    *,
    nuc_mu_u: torch.Tensor,         # (U, 4, 3)
    nuc_sigma_u: torch.Tensor,      # (U, 4)
    nuc_w_mix_raw_u: torch.Tensor,  # (U, 4)
    eps_fg_u: torch.Tensor,         # (U, 552, 3)
) -> torch.Tensor:
    """Sample 216 6x6x6 lattice bg + 552 M=4 Gaussian nuclei fg via V7's exact largest-remainder sampler."""
    return v7._sample_multinuclei_pos_mid_u(
        nuc_mu_u=nuc_mu_u,
        nuc_sigma_u=nuc_sigma_u,
        nuc_w_mix_raw_u=nuc_w_mix_raw_u,
        eps_fg_u=eps_fg_u,
    )


def _eval_parallel_wire_fused(
    e_feat: torch.Tensor,   # (C, E, 10)
    wire_w1: torch.Tensor,  # (C, 4, 5, 10)
    wire_b1: torch.Tensor,  # (C, 4, 5)
    wire_w2: torch.Tensor,  # (C, 4, 2, 5)
    wire_b2: torch.Tensor,  # (C, 4, 2)
) -> torch.Tensor:
    """Fused 4-branch shallow MLP evaluation returning summed `(delta_a, delta_mu)` of shape `(C, E, 2)`."""
    c_sz = int(e_feat.shape[0])
    # Concatenate 4 branches along hidden dim (4 * 5 = 20) -> 2 batched matmuls total!
    w1_cat_t = wire_w1.reshape(c_sz, N_BRANCHES * WIRE_HID_DIM, WIRE_IN_DIM).transpose(1, 2).contiguous()  # (C, 10, 20)
    b1_cat = wire_b1.reshape(c_sz, 1, N_BRANCHES * WIRE_HID_DIM)                                           # (C, 1, 20)
    q_cat = torch.tanh(torch.bmm(e_feat, w1_cat_t) + b1_cat)                                               # (C, E, 20)

    # W2: (C, 4, 2, 5) -> (C, 4, 5, 2) -> (C, 20, 2)
    w2_cat_t = wire_w2.transpose(2, 3).reshape(c_sz, N_BRANCHES * WIRE_HID_DIM, WIRE_OUT_DIM).contiguous()
    b2_sum = wire_b2.sum(dim=1, keepdim=True)                                                              # (C, 1, 2)
    return torch.bmm(q_cat, w2_cat_t) + b2_sum                                                             # (C, E, 2)


def _develop_v10a_topology_and_init(
    *,
    pos_src_b: torch.Tensor,    # (B, 786, 3)
    xi_node_b: torch.Tensor,    # (B, 786)
    zw_b: torch.Tensor,         # (B, 784, 8)
    dec: dict[str, torch.Tensor],
    d_ticks_t: torch.Tensor,    # (B,) int32
    zero_birth_mu: bool = False,
    euclid_topo: bool = False,
    return_wb_cache: bool = False,
    chunk_b: int = 64,
) -> dict[str, torch.Tensor]:
    """Full-graph unified birth development: 4-nuclei RBF -> g_cell -> 4-branch parallel f_wire (24->8 + mu)."""
    b_size = int(pos_src_b.shape[0])
    dev = pos_src_b.device

    # 1) 4-Gaussian + background RBF zone membership pi_n (B, 786, 5)
    nuc_mu = dec["nuc_mu"]
    nuc_sigma = dec["nuc_sigma"]
    nuc_w_mix = dec["nuc_w_mix"]
    d_ng = pos_src_b[:, :, None, :] - nuc_mu[:, None, :, :]
    d2_ng = (d_ng * d_ng).sum(dim=-1)
    sig2 = (nuc_sigma * nuc_sigma).clamp_min(1e-24)[:, None, :]
    w_nuc = nuc_w_mix[:, None, :] * torch.exp(-d2_ng / (2.0 * sig2))
    w_bg = torch.ones((b_size, N_SRC, 1), dtype=torch.float32, device=dev)
    w_all = torch.cat([w_bg, w_nuc], dim=-1)
    pi_n = w_all / w_all.sum(dim=-1, keepdim=True).clamp_min(1e-12)  # (B, 786, 5)

    # 2) Series frontend cell differentiation MLP g_cell (6 -> 6 -> 3)
    c_in = torch.cat([pi_n, xi_node_b[:, :, None]], dim=-1)  # (B, 786, 6)
    h_cell = torch.tanh(torch.bmm(c_in, dec["cell_w1"].transpose(1, 2)) + dec["cell_b1"][:, None, :])
    z_cell = torch.tanh(torch.bmm(h_cell, dec["cell_w2"].transpose(1, 2)) + dec["cell_b2"][:, None, :])  # (B, 786, 3)

    # 3) Node physical parameters (V9 Gaussian mix + W_node @ z_cell)
    bg7 = dec["bg_raw7"][:, None, :]   # (B, 1, 7)
    nuc7 = dec["nuc_raw7"]             # (B, 4, 7)
    raw7_n = bg7 + torch.einsum("bng,bgk->bnk", pi_n[..., 1:], nuc7 - bg7) + torch.bmm(z_cell, dec["w_node"].transpose(1, 2))

    r_send = raw7_n[:, :N_SEND, :]
    sigma_w0_send = torch.exp(r_send[..., 0].clamp(-20.0, 20.0))
    c_f_send = r_send[..., 2]
    eta_w_send = torch.exp(r_send[..., 4].clamp(-20.0, 20.0))
    lam_e_send = torch.sigmoid(r_send[..., 5]) / d_ticks_t.to(torch.float32)[:, None].clamp_min(1.0)
    lam_w_send = torch.sigmoid(r_send[..., 6])

    r_tis = raw7_n[:, P_DIM:, :]
    a_act_tis = torch.exp(r_tis[..., 1].clamp(-20.0, 20.0))
    om_lu_tis = 1.0 - torch.sigmoid(r_tis[..., 3])

    n_send_p4_b = torch.stack([c_f_send, eta_w_send, lam_e_send, lam_w_send], dim=-1).contiguous()
    n_tis_p2_b = torch.stack([a_act_tis, om_lu_tis], dim=-1).contiguous()

    # 4) Chunked GPU 24-NN -> 4-branch parallel f_wire -> top-8 outgoing selection & structured birth mean mu
    syn_dst_chunks: list[torch.Tensor] = []
    syn_d2_chunks: list[torch.Tensor] = []
    syn_u_chunks: list[torch.Tensor] = []
    mu_chunks: list[torch.Tensor] = []
    wb_e_chunks: list[torch.Tensor] = []

    mi_ar = torch.arange(N_MID, dtype=torch.long, device=dev)
    for cs in range(0, b_size, chunk_b):
        ce = min(b_size, cs + chunk_b)
        c_sz = ce - cs
        pos_c = pos_src_b[cs:ce]
        c_ar = torch.arange(c_sz, dtype=torch.long, device=dev)[:, None, None]

        if dev.type == "cuda":
            cand_dst_s16, d2_cand, cand_dist_opt, u_cand = k9.run_v9_outgoing_knn_cuda(
                pos_c, k_out=K_CAND, need_dist=True
            )
            assert cand_dist_opt is not None
            cand_dst = cand_dst_s16.to(torch.long)
            cand_dist = cand_dist_opt
        else:
            pos_s_c = pos_c[:, :P_DIM, :]
            pos_mid_c = pos_c[:, P_DIM : P_DIM + N_MID, :]
            pos_tis_c = pos_c[:, P_DIM:, :]           # (C, 770, 3)
            pos_send_c = pos_c[:, :N_SEND, :]         # (C, 784, 3)

            # S -> Mid (strictly zero S->M shortcuts)
            d_sm = torch.cdist(pos_s_c, pos_mid_c, p=2.0, compute_mode="donot_use_mm_for_euclid_dist")
            dist_sm, cand_sm = torch.topk(d_sm, K_CAND, dim=-1, largest=False, sorted=True)  # (C, 16, 24)

            # Mid -> Tis \ {self}
            d_mt = torch.cdist(pos_mid_c, pos_tis_c, p=2.0, compute_mode="donot_use_mm_for_euclid_dist")
            d_mt[:, mi_ar, mi_ar] = float("inf")
            dist_mt, cand_mt = torch.topk(d_mt, K_CAND, dim=-1, largest=False, sorted=True)  # (C, 768, 24)

            cand_dst = torch.cat([cand_sm, cand_mt], dim=1)    # (C, 784, 24) in [0..769]
            cand_dist = torch.cat([dist_sm, dist_mt], dim=1)   # (C, 784, 24)

            pos_dst = pos_tis_c[c_ar, cand_dst]                # (C, 784, 24, 3)
            d_vec = pos_dst - pos_send_c[:, :, None, :]
            d2_cand = (d_vec * d_vec).sum(dim=-1)
            inv_d = torch.where(d2_cand > 1e-12, torch.rsqrt(d2_cand.clamp_min(1e-12)), 0.0)
            u_cand = d_vec * inv_d[..., None]                  # (C, 784, 24, 3)

        d_bar = cand_dist.mean(dim=-1, keepdim=True).clamp_min(1e-8)
        d_tilde = cand_dist / d_bar                        # (C, 784, 24)

        z_c = z_cell[cs:ce]                                # (C, 786, 3)
        z_send = z_c[:, :N_SEND, None, :].expand(c_sz, N_SEND, K_CAND, Z_CELL_DIM)
        z_tis_c = z_c[:, P_DIM:, :]                        # (C, 770, 3)
        z_recv = z_tis_c[c_ar, cand_dst]                   # (C, 784, 24, 3)

        e_cand = torch.cat([z_send, z_recv, u_cand, d_tilde[..., None]], dim=-1).reshape(c_sz, N_SEND * K_CAND, WIRE_IN_DIM)
        out_wire = _eval_parallel_wire_fused(
            e_cand,
            dec["wire_w1"][cs:ce], dec["wire_b1"][cs:ce],
            dec["wire_w2"][cs:ce], dec["wire_b2"][cs:ce],
        ).reshape(c_sz, N_SEND, K_CAND, WIRE_OUT_DIM)

        delta_a = out_wire[..., 0]
        delta_mu = out_wire[..., 1]

        if euclid_topo:
            # Pure Euclidean top-8 (already sorted ascending in cand_dst[:, :, :8])
            sel_local = torch.arange(K_SYN, dtype=torch.long, device=dev)[None, None, :].expand(c_sz, N_SEND, K_SYN)
        else:
            gamma_d_c = dec["gamma_d"][cs:ce, None, None]
            # Exact deterministic FP32-resolvable tie-break favoring shorter Euclidean rank when delta_a == 0
            rank_bias = torch.arange(K_CAND, dtype=torch.float32, device=dev) * (1e-5 / float(K_CAND))
            score_a = -gamma_d_c * d_tilde + delta_a - rank_bias[None, None, :]
            _, sel_local = torch.topk(score_a, K_SYN, dim=-1, largest=True, sorted=True)  # (C, 784, 8)

        dst_sel = torch.gather(cand_dst, 2, sel_local).to(torch.int16)                     # (C, 784, 8)
        d2_sel = torch.gather(d2_cand, 2, sel_local)
        u_sel = torch.gather(u_cand, 2, sel_local[..., None].expand(c_sz, N_SEND, K_SYN, 3))
        mu_sel = torch.zeros_like(d2_sel) if zero_birth_mu else torch.gather(delta_mu, 2, sel_local)

        syn_dst_chunks.append(dst_sel)
        syn_d2_chunks.append(d2_sel)
        syn_u_chunks.append(u_sel)
        mu_chunks.append(mu_sel)

        if return_wb_cache:
            e_c4 = e_cand.reshape(c_sz, N_SEND, K_CAND, WIRE_IN_DIM)
            e_sel = torch.gather(e_c4, 2, sel_local[..., None].expand(c_sz, N_SEND, K_SYN, WIRE_IN_DIM))
            # Store transposed to match W_out layout (C, K_SYN, N_SEND) flattened to (C, 6272, 10)
            wb_e_chunks.append(e_sel.transpose(1, 2).reshape(c_sz, K_SYN * N_SEND, WIRE_IN_DIM).contiguous())

    syn_dst_b = torch.cat(syn_dst_chunks, dim=0).contiguous()   # (B, 784, 8)
    syn_d2_b = torch.cat(syn_d2_chunks, dim=0).contiguous()
    syn_u_b = torch.cat(syn_u_chunks, dim=0).contiguous()       # (B, 784, 8, 3)
    mu_b = torch.cat(mu_chunks, dim=0).contiguous()             # (B, 784, 8)
    w_init = (mu_b + sigma_w0_send[:, :, None] * zw_b).transpose(1, 2).contiguous()  # (B, 8, 784)

    res: dict[str, torch.Tensor] = {
        "syn_dst_b": syn_dst_b,
        "syn_d2_b": syn_d2_b,
        "syn_u_b": syn_u_b,
        "mu_b": mu_b,
        "w_init": w_init,
        "c_f_mid_max": c_f_send[:, P_DIM:].abs().amax(dim=1).contiguous(),
        "n_send_p4_b": n_send_p4_b,
        "n_tis_p2_b": n_tis_p2_b,
    }
    if return_wb_cache:
        res["wb_e_sel"] = torch.cat(wb_e_chunks, dim=0).contiguous()  # (B, 6272, 10)
    return res


def init_mac_v10a_batch(
    *,
    raw_genomes: torch.Tensor,
    birth_seeds: list[int],
    out_flow_arm: str = "a",
    gpu_profile: str = "auto",
    zero_birth_mu: bool = False,
    euclid_topo: bool = False,
    return_wb_cache: bool = False,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build full V9-compatible `(state_bufs, param_bufs)` from 416D V10-A genomes (0% hot-loop overhead)."""
    out_arm_n = v9.normalize_v9_arm(out_flow_arm)
    out_mode = v9.v9_output_flow_mode(out_arm_n)
    g_dev = canonicalize_nuclei_by_x(raw_genomes.to(device=device, dtype=torch.float32))
    b_size = int(g_dev.shape[0])
    if len(birth_seeds) != b_size:
        raise ValueError(f"Expected {b_size} birth_seeds, got {len(birth_seeds)}")

    dec = decode_v10a_genome(g_dev)
    d_ticks_t = dec["d_ticks"].to(device=device, dtype=torch.int32).reshape(b_size).clamp_min(1).contiguous()

    # Cache unique seed templates once
    uniq_seed_map: dict[int, int] = {}
    uniq_rs: list[int] = []
    b_seed_local: list[int] = []
    for sk in birth_seeds:
        isk = int(sk)
        if isk not in uniq_seed_map:
            uniq_seed_map[isk] = len(uniq_rs)
            uniq_rs.append(isk)
        b_seed_local.append(uniq_seed_map[isk])
    tpls = [_get_or_build_v10a_seed_tpl(sk) for sk in uniq_rs]
    eps_fg_base = torch.stack([t[0] for t in tpls], dim=0).to(device)
    zw_out_base = torch.stack([t[1] for t in tpls], dim=0).to(device)
    xi_node_base = torch.stack([t[2] for t in tpls], dim=0).to(device)
    seed_idx_t = torch.tensor(b_seed_local, dtype=torch.long, device=device)

    eps_fg_b = eps_fg_base.index_select(0, seed_idx_t)
    zw_b = zw_out_base.index_select(0, seed_idx_t)
    xi_node_b = xi_node_base.index_select(0, seed_idx_t)

    pos_mid_b = _sample_v10a_pos_mid_u(
        nuc_mu_u=dec["nuc_mu"],
        nuc_sigma_u=dec["nuc_sigma"],
        nuc_w_mix_raw_u=dec["nuc_w_mix_raw"],
        eps_fg_u=eps_fg_b,
    )
    pos_s_1 = v9.default_sensory_coords(P_DIM, 3, device)[None, :, :]
    pos_m_1 = v9.v9_motor_coords(device)[None, :, :]
    pos_src_b = torch.cat(
        [pos_s_1.expand(b_size, P_DIM, 3), pos_mid_b, pos_m_1.expand(b_size, A_PORTS, 3)],
        dim=1,
    ).contiguous()  # (B, 786, 3)

    eff_chunk_b = 128 if v9._normalize_gpu_profile(gpu_profile) == "sm120" else 64
    dev_out = _develop_v10a_topology_and_init(
        pos_src_b=pos_src_b,
        xi_node_b=xi_node_b,
        zw_b=zw_b,
        dec=dec,
        d_ticks_t=d_ticks_t,
        zero_birth_mu=zero_birth_mu,
        euclid_topo=euclid_topo,
        return_wb_cache=return_wb_cache,
        chunk_b=eff_chunk_b,
    )

    # Every organism gets its own developed outgoing topology index g0 = b (0% kernel overhead!)
    geom_id_b = torch.arange(b_size, dtype=torch.int32, device=device).contiguous()
    io_port_1, io_w_1 = v9._get_or_build_v9_io_tables(pos_s_1, pos_m_1, device)
    io_cell_port_u = io_port_1.expand(b_size, MAC_CELLS).contiguous()
    io_cell_w_u = io_w_1.expand(b_size, MAC_CELLS).contiguous()
    g2p_f4_u = g16._build_g2p16_precomp_f4(pos_src_b)

    syn_dst_out = dev_out["syn_dst_b"].transpose(1, 2).contiguous()  # (B, 8, 784)
    syn_u_out = dev_out["syn_u_b"]                                   # (B, 784, 8, 3)
    pb: dict[str, Any] = {
        "topo": TOPO_NAME,
        "arm": out_arm_n,
        "output_flow_mode": out_mode,
        "gpu_profile": v9._normalize_gpu_profile(gpu_profile),
        "io_walls_only": True,
        "port_dim": P_DIM,
        "n_mid": N_MID,
        "action_dim": A_PORTS,
        "n_tis": N_TIS,
        "n_send": N_SEND,
        "n_src": N_SRC,
        "k_syn": K_SYN,
        "d_ticks": d_ticks_t,
        "s_to_m_shortcuts": 0,
        "geom_id_b": geom_id_b,
        "pos_src_u": pos_src_b,
        "syn_dst_out": syn_dst_out,
        "syn_d2_u": dev_out["syn_d2_b"],
        "syn_ux_out": syn_u_out[..., 0].transpose(1, 2).contiguous(),
        "syn_uy_out": syn_u_out[..., 1].transpose(1, 2).contiguous(),
        "syn_uz_out": syn_u_out[..., 2].transpose(1, 2).contiguous(),
        "io_cell_port_u": io_cell_port_u,
        "io_cell_w_u": io_cell_w_u,
        "g2p_f4_u": g2p_f4_u,
        "c_f_max_b": dev_out["c_f_mid_max"],
        "n_send_p4_b": dev_out["n_send_p4_b"],
        "n_tis_p2_b": dev_out["n_tis_p2_b"],
    }
    v9._pack_v9_u4_out(pb)
    for k_g in ("dt", "mu_visc", "nu", "c_io_s_pos", "c_io_s_neg", "c_io_m", "lam_r"):
        pb[f"{k_g}_b"] = dec[k_g].to(device=device, dtype=torch.float32).reshape(b_size).contiguous()
    if return_wb_cache:
        pb["wb_e_sel"] = dev_out["wb_e_sel"]
        pb["wb_w_init"] = dev_out["w_init"].reshape(b_size, K_SYN * N_SEND).contiguous()

    sb: dict[str, Any] = {
        "W_out": dev_out["w_init"].clone(),
        "e_out": torch.zeros((b_size, K_SYN, N_SEND), dtype=torch.float32, device=device),
        "h": torch.zeros((b_size, N_TIS), dtype=torch.float32, device=device),
        "u": torch.zeros((b_size, N_TIS), dtype=torch.float32, device=device),
        "h_mot": torch.zeros((b_size, A_PORTS), dtype=torch.float32, device=device),
        "q_mot": torch.zeros((b_size, A_PORTS), dtype=torch.float32, device=device),
        "p": torch.zeros((b_size, N_SRC), dtype=torch.float32, device=device),
        "vel_x": torch.zeros((b_size, N_SRC), dtype=torch.float32, device=device),
        "vel_y": torch.zeros((b_size, N_SRC), dtype=torch.float32, device=device),
        "vel_z": torch.zeros((b_size, N_SRC), dtype=torch.float32, device=device),
        "grid_p": torch.zeros((b_size, MAC_CELLS), dtype=torch.float32, device=device),
        "grid_vx": torch.zeros((b_size, MAC_CELLS), dtype=torch.float32, device=device),
        "grid_vy": torch.zeros((b_size, MAC_CELLS), dtype=torch.float32, device=device),
        "grid_vz": torch.zeros((b_size, MAC_CELLS), dtype=torch.float32, device=device),
        "r_bar": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "reward_sum": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "score_sum": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "dead_cnt": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "act_cnt": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "g_nforce": torch.zeros((b_size, N_MID, 4), dtype=torch.float32, device=device),
        "g_adv_xy": torch.zeros((b_size, MAC_CELLS), dtype=torch.float32, device=device),
    }
    return sb, pb


# ---------------------------------------------------------------------------
# Unified Full-Graph Inter-Generational Bottleneck Write-Back (~103:1)
# ---------------------------------------------------------------------------

def run_v10a_bottleneck_writeback(
    *,
    parent_genomes: torch.Tensor,  # (K, 416) on CPU or GPU
    wb_e_sel: torch.Tensor,        # (K, R*6272, 10) edge features across R random-port dev worlds
    wb_dw: torch.Tensor,           # (K, R*6272) net synaptic deltas (W_final - W_init)
    beta_lam: float = 0.20,
    lam_reg: float = 1e-2,
    lr: float = 0.02,
    n_steps: int = 15,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compress multi-world full-graph dW back into the 4 parallel wire branches' mu pathway (proximal L2)."""
    k_cnt = int(parent_genomes.shape[0])
    if k_cnt == 0 or float(beta_lam) <= 0.0:
        return parent_genomes.detach().cpu().clone(), {"wb_mse_before": 0.0, "wb_mse_after": 0.0, "wb_delta_l2": 0.0}

    torch.backends.cuda.matmul.allow_tf32 = False
    g_p = canonicalize_nuclei_by_x(parent_genomes.to(device=device, dtype=torch.float32))
    e_f = wb_e_sel.to(device=device, dtype=torch.float32)
    dw = torch.nan_to_num(wb_dw.to(device=device, dtype=torch.float32), nan=0.0, posinf=0.0, neginf=0.0).clamp(-5.0, 5.0)

    wire_p = g_p[:, OFF_WIRE:V10A_DIM].reshape(k_cnt, N_BRANCHES, WIRE_BR_DIM)
    w1_0 = wire_p[:, :, 0:50].reshape(k_cnt, N_BRANCHES, WIRE_HID_DIM, WIRE_IN_DIM).detach()
    b1_0 = wire_p[:, :, 50:55].detach()
    w2_a_0 = wire_p[:, :, 55:60].detach()  # Frozen topology row!
    w2_m_0 = wire_p[:, :, 60:65].detach()
    b2_a_0 = wire_p[:, :, 65:66].detach()  # Frozen topology bias!
    b2_m_0 = wire_p[:, :, 66:67].detach()

    def _pred_mu(w1_t: torch.Tensor, b1_t: torch.Tensor, w2m_t: torch.Tensor, b2m_t: torch.Tensor) -> torch.Tensor:
        w1_cat_t = w1_t.reshape(k_cnt, N_BRANCHES * WIRE_HID_DIM, WIRE_IN_DIM).transpose(1, 2)
        b1_cat = b1_t.reshape(k_cnt, 1, N_BRANCHES * WIRE_HID_DIM)
        q_cat = torch.tanh(torch.bmm(e_f, w1_cat_t) + b1_cat)  # (K, E, 20)
        w2m_cat = w2m_t.reshape(k_cnt, N_BRANCHES * WIRE_HID_DIM, 1)
        b2m_sum = b2m_t.sum(dim=1, keepdim=True)               # (K, 1, 1)
        return (torch.bmm(q_cat, w2m_cat) + b2m_sum).squeeze(-1)  # (K, E)

    with torch.no_grad():
        mu_0 = _pred_mu(w1_0, b1_0, w2_m_0, b2_m_0)
        resid_0 = float(beta_lam) * dw
        mu_tgt = (mu_0 + resid_0).detach()
        mse_0_k = ((mu_0 - mu_tgt) ** 2).mean(dim=-1)
        mse_before = float(mse_0_k.mean().item())
        rms_tgt = float(resid_0.pow(2).mean().sqrt().item())

    if rms_tgt < 1e-9:
        return g_p.detach().cpu(), {"wb_mse_before": round(mse_before, 8), "wb_mse_after": round(mse_before, 8), "wb_delta_l2": 0.0}

    # Stage 1: Exact closed-form [K, 21, 21] proximal-L2 ridge solve on output mu head (scale-invariant, <0.5ms)
    with torch.no_grad():
        w1_cat_t = w1_0.reshape(k_cnt, N_BRANCHES * WIRE_HID_DIM, WIRE_IN_DIM).transpose(1, 2)
        b1_cat = b1_0.reshape(k_cnt, 1, N_BRANCHES * WIRE_HID_DIM)
        q_0 = torch.tanh(torch.bmm(e_f, w1_cat_t) + b1_cat)  # (K, E, 20)
        e_len = float(e_f.shape[1])
        phi = torch.cat([q_0, torch.full((k_cnt, e_f.shape[1], 1), float(N_BRANCHES), dtype=torch.float32, device=device)], dim=-1)  # (K, E, 21)
        reg_diag = torch.full((21,), max(float(lam_reg) / 244.0, 1e-6), dtype=torch.float32, device=device)
        reg_diag[20] = float(N_BRANCHES) * max(float(lam_reg) / 244.0, 1e-6)
        a_mat = torch.bmm(phi.transpose(1, 2), phi) / e_len + torch.diag(reg_diag)[None, :, :]
        b_vec = torch.bmm(phi.transpose(1, 2), resid_0.unsqueeze(-1)) / e_len
        d_theta = torch.linalg.solve(a_mat, b_vec).squeeze(-1)  # (K, 21)
        w2m_warm = w2_m_0 + d_theta[:, :20].reshape(k_cnt, N_BRANCHES, WIRE_HID_DIM)
        b2m_warm = b2_m_0 + d_theta[:, 20:21].reshape(k_cnt, 1, 1).expand(k_cnt, N_BRANCHES, 1)

        mu_w = _pred_mu(w1_0, b1_0, w2m_warm, b2m_warm)
        d_w = ((mu_w - mu_tgt) ** 2).mean(dim=-1)
        p_w = (((w2m_warm - w2_m_0) ** 2).sum(dim=(1, 2)) + ((b2m_warm - b2_m_0) ** 2).sum(dim=(1, 2))) / 244.0
        o_w = d_w + float(lam_reg) * p_w
        use_w = o_w < mse_0_k
        best_obj_k = torch.where(use_w, o_w, mse_0_k)
        best_w1 = w1_0.clone()
        best_b1 = b1_0.clone()
        best_w2m = torch.where(use_w[:, None, None], w2m_warm, w2_m_0)
        best_b2m = torch.where(use_w[:, None, None], b2m_warm, b2_m_0)

    # Stage 2: Scale-aware proximal-L2 Adam refining hidden & output mu weights (strictly inter-generational)
    lr_eff = min(float(lr), max(1e-4, 0.04 * rms_tgt))
    w1 = best_w1.clone().requires_grad_(True)
    b1 = best_b1.clone().requires_grad_(True)
    w2m = best_w2m.clone().requires_grad_(True)
    b2m = best_b2m.clone().requires_grad_(True)
    opt = torch.optim.Adam([w1, b1, w2m, b2m], lr=lr_eff)

    n_it = max(1, int(n_steps))
    for st_i in range(n_it):
        opt.zero_grad(set_to_none=True)
        mu_pred = _pred_mu(w1, b1, w2m, b2m)
        data_k = ((mu_pred - mu_tgt) ** 2).mean(dim=-1)
        prox_k = (
            ((w1 - w1_0) ** 2).sum(dim=(1, 2, 3))
            + ((b1 - b1_0) ** 2).sum(dim=(1, 2))
            + ((w2m - w2_m_0) ** 2).sum(dim=(1, 2))
            + ((b2m - b2_m_0) ** 2).sum(dim=(1, 2))
        ) / 244.0
        obj_k = data_k + float(lam_reg) * prox_k
        if st_i > 0:
            with torch.no_grad():
                imp = obj_k.detach() < best_obj_k
                best_obj_k = torch.where(imp, obj_k.detach(), best_obj_k)
                best_w1 = torch.where(imp[:, None, None, None], w1.detach(), best_w1)
                best_b1 = torch.where(imp[:, None, None], b1.detach(), best_b1)
                best_w2m = torch.where(imp[:, None, None], w2m.detach(), best_w2m)
                best_b2m = torch.where(imp[:, None, None], b2m.detach(), best_b2m)
        obj_k.sum().backward()
        opt.step()

    with torch.no_grad():
        mu_chk = _pred_mu(w1, b1, w2m, b2m)
        d_chk = ((mu_chk - mu_tgt) ** 2).mean(dim=-1)
        p_chk = (
            ((w1 - w1_0) ** 2).sum(dim=(1, 2, 3))
            + ((b1 - b1_0) ** 2).sum(dim=(1, 2))
            + ((w2m - w2_m_0) ** 2).sum(dim=(1, 2))
            + ((b2m - b2_m_0) ** 2).sum(dim=(1, 2))
        ) / 244.0
        o_chk = d_chk + float(lam_reg) * p_chk
        imp = o_chk < best_obj_k
        best_obj_k = torch.where(imp, o_chk, best_obj_k)
        best_w1 = torch.where(imp[:, None, None, None], w1, best_w1)
        best_b1 = torch.where(imp[:, None, None], b1, best_b1)
        best_w2m = torch.where(imp[:, None, None], w2m, best_w2m)
        best_b2m = torch.where(imp[:, None, None], b2m, best_b2m)

    with torch.no_grad():
        mu_after = _pred_mu(best_w1, best_b1, best_w2m, best_b2m)
        mse_after = float(((mu_after - mu_tgt) ** 2).mean().item())
        wire_new = torch.cat(
            [
                best_w1.reshape(k_cnt, N_BRANCHES, 50),
                best_b1,
                w2_a_0,
                best_w2m,
                b2_a_0,
                best_b2m,
            ],
            dim=-1,
        ).reshape(k_cnt, N_BRANCHES * WIRE_BR_DIM)
        g_out = g_p.clone()
        g_out[:, OFF_WIRE:V10A_DIM] = wire_new
        delta_l2 = float(torch.norm(g_out - g_p, dim=-1).mean().item())

    return g_out.detach().cpu(), {
        "wb_mse_before": round(mse_before, 8),
        "wb_mse_after": round(mse_after, 8),
        "wb_delta_l2": round(delta_l2, 5),
    }


# ---------------------------------------------------------------------------
# Candidate Evaluation, Mixability Diagnostic, Preflight, Training & Blind Eval
# ---------------------------------------------------------------------------

def eval_v10a_candidates(
    *,
    cand_vecs: torch.Tensor,
    birth_seeds_reps: list[int],
    stream_dev: Any,
    score_mask: torch.Tensor,
    out_flow_arm: str = "a",
    chunk_trials: int,
    max_d_ticks: int = 256,
    input_mode: str = "pulse",
    gpu_profile: str = "auto",
    device: torch.device,
    capture_wb_top_k: int = 0,
    wb_out: dict[str, Any] | None = None,
) -> torch.Tensor:
    """Evaluate 416D V10-A candidates in LPT-sorted GPU waves reusing V9's `REG_MID_OUT` CUDA kernel."""
    im_norm = v6._normalize_input_mode(input_mode)
    n_dev = int(stream_dev.b_unit)
    n_reps = len(birth_seeds_reps)
    c_tot = int(cand_vecs.shape[0])
    scores = torch.full((c_tot,), -1e6, dtype=torch.float32)

    g_can = canonicalize_nuclei_by_x(cand_vecs.to(dtype=torch.float32))
    dec = decode_v10a_genome(g_can)
    d_cands = dec["d_ticks"]
    d_raw = dec["d_ticks_raw"]
    fin_mask = torch.isfinite(g_can).all(dim=-1)
    for k, v in dec.items():
        if k != "d_ticks":
            v_fin = torch.isfinite(v)
            while v_fin.ndim > fin_mask.ndim:
                v_fin = v_fin.all(dim=-1)
            fin_mask = fin_mask & v_fin
    valid_mask = fin_mask & (d_raw <= float(max_d_ticks))
    valid_idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
    if valid_idx.numel() == 0:
        return scores

    order_local = torch.argsort(d_cands[valid_idx], descending=True)
    sorted_idx = valid_idx[order_local]
    cand_sorted = g_can[sorted_idx]

    w_per_cand = n_reps * n_dev
    k_total = int(stream_dev.total_ticks)
    if device.type == "cuda":
        dev_idx = 0 if device.index is None else int(device.index)
        eff_prof = v9._resolve_gpu_profile(gpu_profile, torch.cuda.get_device_properties(dev_idx))
    else:
        eff_prof = "auto"
    max_eval_b = k9_g4.suggest_g4_max_eval_b(k_total) if eff_prof == "sm120" else 512
    max_cands_launch = max(1, max_eval_b // w_per_cand)
    ready_cnt_u = (stream_dev.ready_unit.bool() & score_mask[:, None].bool()).to(torch.float32).sum(dim=0).clamp_min(1.0)

    need_wb = int(capture_wb_top_k) > 0 and wb_out is not None
    wb_cache_map: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    sub_scores: list[torch.Tensor] = []
    v_tot = int(sorted_idx.numel())
    for st in range(0, v_tot, max_cands_launch):
        ed = min(v_tot, st + max_cands_launch)
        c_sub = cand_sorted[st:ed]
        orig_sub = sorted_idx[st:ed].tolist()
        k_c = int(c_sub.shape[0])
        b_tot = k_c * w_per_cand
        batched_g = c_sub[:, None, :].expand(k_c, w_per_cand, V10A_DIM).reshape(b_tot, V10A_DIM).contiguous()
        b_seeds_flat = [int(bs) * 31 + w_idx for _ in range(k_c) for bs in birth_seeds_reps for w_idx in range(n_dev)]

        sb, pb = init_mac_v10a_batch(
            raw_genomes=batched_g, birth_seeds=b_seeds_flat, out_flow_arm=out_flow_arm,
            gpu_profile=gpu_profile, return_wb_cache=need_wb, device=device,
        )
        v9.run_mac_v9_rollout_cuda(
            b_size=b_tot, k_start=0, k_end=k_total, plastic=True, omit_sensory=False, input_mode=im_norm,
            r_hit=stream_dev.r_hit, r_miss=stream_dev.r_miss, r_off=stream_dev.r_off,
            obs_unit=stream_dev.obs_unit, tgt_unit=stream_dev.target_unit, rdy_unit=stream_dev.ready_unit,
            score_mask=score_mask, shuffled_rewards=None, state_bufs=sb, param_bufs=pb,
            chunk_trials=chunk_trials, gpu_profile=gpu_profile,
        )
        raw_ret = (
            (sb["score_sum"].reshape(k_c, n_reps, n_dev) / ready_cnt_u[None, None, :])
            .reshape(k_c, w_per_cand)
            .detach()
            .cpu()
            .to(torch.float32)
        )
        safe_ret = torch.nan_to_num(raw_ret, nan=-1e6, posinf=-1e6, neginf=-1e6)
        sc_c = safe_ret.mean(dim=-1)
        sub_scores.append(sc_c)

        if need_wb:
            # Single batched GPU->CPU transfer for eligible top candidates (eliminates 192 blocking sync copies)
            k_keep = min(k_c, max(int(capture_wb_top_k), 64))
            top_loc = [li for li in torch.topk(sc_c, k_keep).indices.tolist() if float(sc_c[li].item()) > -0.50]
            if top_loc:
                idx_gpu = torch.tensor(top_loc, dtype=torch.long, device=device)
                w_fin = sb["W_out"].reshape(k_c, w_per_cand, K_SYN * N_SEND).index_select(0, idx_gpu)
                w_ini = pb["wb_w_init"].reshape(k_c, w_per_cand, K_SYN * N_SEND).index_select(0, idx_gpu)
                dw_sel = (w_fin - w_ini).reshape(len(top_loc), w_per_cand * K_SYN * N_SEND).detach().cpu()
                e_sel = pb["wb_e_sel"].reshape(k_c, w_per_cand * K_SYN * N_SEND, WIRE_IN_DIM).index_select(0, idx_gpu).detach().cpu()
                for pos_i, li in enumerate(top_loc):
                    wb_cache_map[int(orig_sub[li])] = (e_sel[pos_i], dw_sel[pos_i])

    scores[sorted_idx] = torch.cat(sub_scores, dim=0)
    if need_wb and wb_out is not None:
        wb_out.clear()
        wb_out.update(wb_cache_map)
    return scores


def measure_mixability_ratio(
    *,
    elites: list[torch.Tensor],
    stream_dev: Any,
    score_mask: torch.Tensor,
    b_seeds: list[int],
    out_flow_arm: str,
    chunk_trials: int,
    max_d_ticks: int,
    input_mode: str,
    gpu_profile: str,
    device: torch.device,
    rng: torch.Generator,
    n_pairs: int = 12,
) -> dict[str, float]:
    """Cross-parent frontend (blocks 0+1+2) x backend (blocks 3..6) protocol compatibility probe."""
    if len(elites) < 2:
        return {"mixability_ratio": 0.0, "mix_survive_rate": 0.0, "mix_swapped_mean": -0.5, "mix_parent_mean": -0.5}
    swapped: list[torch.Tensor] = []
    parents_used: list[torch.Tensor] = []
    m = len(elites)
    for _ in range(n_pairs):
        i_a = int(torch.randint(0, m, (1,), generator=rng).item())
        i_b = (i_a + 1 + int(torch.randint(0, m - 1, (1,), generator=rng).item())) % m
        pa = canonicalize_nuclei_by_x(elites[i_a])
        pb = canonicalize_nuclei_by_x(elites[i_b])
        child = pa.clone()
        child[OFF_WIRE:V10A_DIM] = pb[OFF_WIRE:V10A_DIM]
        swapped.append(child)
        parents_used.append(pa)
    all_cands = torch.stack(parents_used + swapped, dim=0)
    sc = eval_v10a_candidates(
        cand_vecs=all_cands, birth_seeds_reps=b_seeds, stream_dev=stream_dev, score_mask=score_mask,
        out_flow_arm=out_flow_arm, chunk_trials=chunk_trials, max_d_ticks=max_d_ticks,
        input_mode=input_mode, gpu_profile=gpu_profile, device=device,
    )
    sc_p = sc[:n_pairs]
    sc_s = sc[n_pairs:]
    vp = sc_p[sc_p > -1e5]
    vs = sc_s[sc_s > -1e5]
    p_mean = float(vp.mean().item()) if vp.numel() > 0 else -0.5
    s_mean = float(vs.mean().item()) if vs.numel() > 0 else -0.5
    surv = float(vs.numel()) / float(n_pairs)
    denom = max(p_mean - (-0.50), 0.01)
    ratio = (s_mean - (-0.50)) / denom
    return {
        "mixability_ratio": round(float(ratio), 4),
        "mix_survive_rate": round(float(surv), 4),
        "mix_swapped_mean": round(float(s_mean), 4),
        "mix_parent_mean": round(float(p_mean), 4),
    }


def preflight_verify_v10a(
    device: torch.device,
    *,
    arm: str = "wb",
    out_flow_arm: str = "a",
    world_tag: str = "ep3_a4",
    input_mode: str = "pulse",
    gpu_profile: str = "auto",
    max_d_ticks: int = 256,
) -> None:
    """Comprehensive GPU preflight: V9 zero-degeneracy, canonicalization, parity, dual_perm, zero-dark, and write-back MSE drop."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    arm_n = normalize_v10a_arm(arm)
    props = torch.cuda.get_device_properties(0 if device.index is None else int(device.index))
    res_prof = v9._resolve_gpu_profile(gpu_profile, props)
    print(
        f"\n=== PREFLIGHT V10-A ({v10a_arm_name(arm_n)} | {TOPO_NAME} | out_flow={out_flow_arm} | "
        f"world={world_tag} | profile={res_prof}, GPU={props.name}) ===",
        flush=True,
    )

    # 1) Exact V9 zero-degeneracy & canonicalize_nuclei_by_x zero-drift check
    g_v9 = v9.make_v9_init_center()
    g_deg = make_v10a_v9_degenerate_genome(g_v9)
    sb_v9, pb_v9 = v9.init_mac_v9_batch(raw_genomes=g_v9[None, :], birth_seeds=[42], arm=out_flow_arm, gpu_profile=res_prof, device=device)
    sb_10, pb_10 = init_mac_v10a_batch(raw_genomes=g_deg[None, :], birth_seeds=[42], out_flow_arm=out_flow_arm, gpu_profile=res_prof, device=device)
    sb_10e, pb_10e = init_mac_v10a_batch(raw_genomes=g_deg[None, :], birth_seeds=[42], out_flow_arm=out_flow_arm, gpu_profile=res_prof, euclid_topo=True, zero_birth_mu=True, device=device)
    d_pos = float((pb_v9["pos_src_u"] - pb_10["pos_src_u"]).abs().max().item())
    d_p4 = float((pb_v9["n_send_p4_b"] - pb_10["n_send_p4_b"]).abs().max().item())
    d_p2 = float((pb_v9["n_tis_p2_b"] - pb_10["n_tis_p2_b"]).abs().max().item())
    # Equal-distance lattice ties may permute between topk(8) and topk(24); sorted edge distances & delta_a==0 vs euclid_topo must match identically!
    d_d2 = float((pb_v9["syn_d2_u"].sort(dim=-1).values - pb_10["syn_d2_u"].sort(dim=-1).values).abs().max().item())
    d_w_v9 = float((sb_v9["W_out"] - sb_10["W_out"]).abs().max().item())
    d_dst_e = int((pb_10["syn_dst_out"] != pb_10e["syn_dst_out"]).sum().item())
    d_w_e = float((sb_10["W_out"] - sb_10e["W_out"]).abs().max().item())
    assert d_pos == 0.0 and d_p4 < 1e-6 and d_p2 < 1e-6 and d_d2 < 1e-6 and d_w_v9 < 1e-6 and d_dst_e == 0 and d_w_e == 0.0, (
        d_pos, d_p4, d_p2, d_d2, d_w_v9, d_dst_e, d_w_e
    )
    print(f"  V9 exact zero-degeneracy: pos={d_pos:.1e}, d2={d_d2:.1e}, w={d_w_v9:.1e}, deg_vs_euclid_dst={d_dst_e} PASS", flush=True)

    rng = torch.Generator(device="cpu").manual_seed(20261210)
    lo, hi = make_wide_v10a_bounds()
    g_rand = v9_ga.sample_wide_lhs(4, lo, hi, rng=rng)
    # Build 4 non-chaotic heterogeneous 416D organisms (all 7 puzzle blocks active, matching V9 long40 stability regime)
    g_base = make_v10a_v9_degenerate_genome(v9.make_v9_init_center())
    g_calm = g_base[None, :].repeat(4, 1)
    g_calm[:, 0] = torch.tensor([math.log(12.0), math.log(14.0), math.log(16.0), math.log(18.0)], dtype=torch.float32)
    g_calm[:, 1] = math.log(0.12)
    g_calm[:, 2] = math.log(0.85)
    g_calm[:, 8] = 40.0
    g_calm[:, OFF_NUC:OFF_CELL] = g_base[OFF_NUC:OFF_CELL] + 0.15 * torch.randn((4, OFF_CELL - OFF_NUC), generator=rng)
    g_calm[:, OFF_CELL:] = g_rand[:, OFF_CELL:] * 0.35
    g_can = canonicalize_nuclei_by_x(g_calm)
    # Shuffle nuclei 0..3 randomly in g_can[0] and verify canonicalization recovers identical physics
    g_shuf = g_can[0].clone()
    perm_n = torch.tensor([2, 0, 3, 1], dtype=torch.long)
    g_shuf[OFF_NUC:OFF_CELL] = g_shuf[OFF_NUC:OFF_CELL].view(4, 12)[perm_n].reshape(-1)
    w1c = g_shuf[OFF_CELL : OFF_CELL + 36].view(6, 6).clone()
    w1c[:, 1:5] = w1c[:, 1:5][:, perm_n]
    g_shuf[OFF_CELL : OFF_CELL + 36] = w1c.reshape(-1)
    sb_c1, pb_c1 = init_mac_v10a_batch(raw_genomes=g_can[0:1], birth_seeds=[77], out_flow_arm=out_flow_arm, gpu_profile=res_prof, device=device)
    sb_c2, pb_c2 = init_mac_v10a_batch(raw_genomes=g_shuf[None, :], birth_seeds=[77], out_flow_arm=out_flow_arm, gpu_profile=res_prof, device=device)
    can_w = float((sb_c1["W_out"] - sb_c2["W_out"]).abs().max().item())
    can_dst = int((pb_c1["syn_dst_out"] != pb_c2["syn_dst_out"]).sum().item())
    assert can_dst == 0 and can_w == 0.0, f"Canonicalization drift: dst={can_dst}, w={can_w}"
    print(f"  canonicalize_nuclei_by_x exact invariance: dst_diff={can_dst}, w_diff={can_w:.2e} PASS", flush=True)

    # 2) Topology reachability & zero S->M shortcuts
    gstats = v9.compute_outgoing_graph_stats(pb_c1["syn_dst_out"][0].T)
    assert gstats["s_to_m_shortcuts"] == 0 and gstats["m_in_min"] >= 1, gstats
    print(f"  topology [{TOPO_NAME}]: m_in_min={gstats['m_in_min']}, hops med={gstats['sm_hops_med']}, S->M={gstats['s_to_m_shortcuts']} PASS", flush=True)

    # 3) NVRTC CUDA vs PyTorch parity on developed 416D organisms (k=40)
    st_p = v9_ga.build_v9_stream(world_tag, [5101, 5102, 5103, 5104], split="dev", era_len=60, device=device)
    mask_p = v9_ga.build_v9_score_mask(world_tag, st_p.total_ticks, st_p.world_ref, device=device)
    k_p = 40
    obs_p = st_p.obs_unit[:k_p].contiguous()
    tgt_p = st_p.target_unit[:k_p].contiguous()
    rdy_p = st_p.ready_unit[:k_p].contiguous()
    msk_p = mask_p[:k_p].contiguous()

    sb_cu, pb_cu = init_mac_v10a_batch(raw_genomes=g_can, birth_seeds=[101, 102, 103, 104], out_flow_arm=out_flow_arm, gpu_profile=res_prof, return_wb_cache=True, device=device)
    sb_pt = {k: v.clone() for k, v in sb_cu.items()}
    rh_cu = torch.zeros((k_p, 4), dtype=torch.bool, device=device)
    rh_pt = torch.zeros((k_p, 4), dtype=torch.bool, device=device)
    attrs = v9.run_mac_v9_rollout_cuda(
        b_size=4, k_start=0, k_end=k_p, plastic=True, omit_sensory=False, input_mode=input_mode,
        r_hit=st_p.r_hit, r_miss=st_p.r_miss, r_off=st_p.r_off,
        obs_unit=obs_p, tgt_unit=tgt_p, rdy_unit=rdy_p, score_mask=msk_p, shuffled_rewards=None,
        state_bufs=sb_cu, param_bufs=pb_cu, rec_ht=rh_cu, chunk_trials=8, gpu_profile=res_prof,
    )
    v9.run_mac_v9_rollout_torch(
        b_size=4, k_start=0, k_end=k_p, plastic=True, omit_sensory=False, input_mode=input_mode,
        r_hit=st_p.r_hit, r_miss=st_p.r_miss, r_off=st_p.r_off,
        obs_unit=obs_p, tgt_unit=tgt_p, rdy_unit=rdy_p, score_mask=msk_p, shuffled_rewards=None,
        state_bufs=sb_pt, param_bufs=pb_cu, rec_ht=rh_pt,
    )
    dh = float((sb_cu["h"] - sb_pt["h"]).abs().max().item())
    dw = float((sb_cu["W_out"] - sb_pt["W_out"]).abs().max().item())
    dhit = int((rh_cu ^ rh_pt).sum().item())
    assert int(attrs["local_spill_bytes"]) == 0 and dhit == 0 and dh < 1e-3 and dw < 5e-5, (attrs, dhit, dh, dw)
    print(f"  NVRTC parity [k=40, spill={attrs['local_spill_bytes']}B, regs={attrs['num_regs']}]: hit={dhit}, h={dh:.2e}, w={dw:.2e} PASS", flush=True)

    # 4) Pure FP32 dual_perm (S_16 + M_2 swap) exact equivariance
    pp = torch.randperm(P_DIM, generator=rng).to(device)
    ap = torch.tensor([1, 0], dtype=torch.long, device=device)
    mid_idx = torch.arange(N_MID, dtype=torch.long, device=device)
    tis_p = torch.cat([mid_idx, N_MID + ap], dim=0)
    send_p = torch.cat([pp, P_DIM + mid_idx], dim=0)
    sb_a, pb_a = init_mac_v10a_batch(raw_genomes=g_can, birth_seeds=[201, 202, 203, 204], out_flow_arm=out_flow_arm, gpu_profile=res_prof, device=device)
    sb_b, pb_b = v9.permute_mac_v9_state_and_params(sb_a, pb_a, port_perm=pp, action_perm=ap)
    rh_a = torch.zeros((k_p, 4), dtype=torch.bool, device=device)
    rh_b = torch.zeros((k_p, 4), dtype=torch.bool, device=device)
    v9.run_mac_v9_rollout_cuda(
        b_size=4, k_start=0, k_end=k_p, plastic=True, omit_sensory=False, input_mode=input_mode,
        r_hit=st_p.r_hit, r_miss=st_p.r_miss, r_off=st_p.r_off,
        obs_unit=obs_p, tgt_unit=tgt_p, rdy_unit=rdy_p, score_mask=msk_p, shuffled_rewards=None,
        state_bufs=sb_a, param_bufs=pb_a, rec_ht=rh_a, chunk_trials=8, gpu_profile=res_prof,
    )
    v9.run_mac_v9_rollout_cuda(
        b_size=4, k_start=0, k_end=k_p, plastic=True, omit_sensory=False, input_mode=input_mode,
        r_hit=st_p.r_hit, r_miss=st_p.r_miss, r_off=st_p.r_off,
        obs_unit=obs_p[:, :, pp].contiguous(), tgt_unit=v9.map_dual_sign_target(tgt_p, ap).contiguous(),
        rdy_unit=rdy_p, score_mask=msk_p, shuffled_rewards=None,
        state_bufs=sb_b, param_bufs=pb_b, rec_ht=rh_b, chunk_trials=8, gpu_profile=res_prof,
    )
    dp_hit = int((rh_a ^ rh_b).sum().item())
    dp_w = float((sb_a["W_out"][:, :, send_p] - sb_b["W_out"]).abs().max().item())
    dp_h = float((sb_a["h"][:, tis_p] - sb_b["h"]).abs().max().item())
    assert dp_hit == 0 and dp_w < 5e-5 and dp_h < 1e-4, (dp_hit, dp_w, dp_h)
    print(f"  dual_perm (S_16+M_2): hit={dp_hit}, w={dp_w:.2e}, h={dp_h:.2e} PASS", flush=True)

    # 5) Zero-dark self-ignition check
    sb_dk, pb_dk = init_mac_v10a_batch(raw_genomes=g_can, birth_seeds=[301, 302, 303, 304], out_flow_arm=out_flow_arm, gpu_profile=res_prof, device=device)
    v9.run_mac_v9_rollout_cuda(
        b_size=4, k_start=0, k_end=k_p, plastic=True, omit_sensory=True, input_mode=input_mode,
        r_hit=st_p.r_hit, r_miss=st_p.r_miss, r_off=st_p.r_off,
        obs_unit=obs_p, tgt_unit=tgt_p, rdy_unit=rdy_p, score_mask=msk_p, shuffled_rewards=None,
        state_bufs=sb_dk, param_bufs=pb_dk, chunk_trials=8, gpu_profile=res_prof,
    )
    assert float(sb_dk["h"].abs().max().item()) == 0.0 and float(sb_dk["grid_vx"].abs().max().item()) == 0.0
    print("  zero_dark_self_ignition: max|h|=0.0, max|v|=0.0 PASS", flush=True)

    # 6) Bottleneck write-back proximal L2 MSE drop check (structured + noisy dW)
    e_wb = pb_cu["wb_e_sel"]
    dw_fake = 0.25 * e_wb[..., 6].cpu() - 0.15 * e_wb[..., 0].cpu() + torch.randn((4, K_SYN * N_SEND), generator=rng) * 0.20
    g_wb, wb_st = run_v10a_bottleneck_writeback(
        parent_genomes=g_can, wb_e_sel=pb_cu["wb_e_sel"], wb_dw=dw_fake,
        beta_lam=0.20, lam_reg=1e-2, lr=0.02, n_steps=15, device=device,
    )
    assert wb_st["wb_mse_after"] < wb_st["wb_mse_before"] and bool(torch.isfinite(g_wb).all().item()), wb_st
    # Verify topology output row W2_a and b2_a were untouched by write-back
    w_p = g_can[:, OFF_WIRE:V10A_DIM].reshape(4, N_BRANCHES, WIRE_BR_DIM)
    w_n = g_wb[:, OFF_WIRE:V10A_DIM].reshape(4, N_BRANCHES, WIRE_BR_DIM)
    assert float((w_p[:, :, 55:60] - w_n[:, :, 55:60]).abs().max().item()) == 0.0
    assert float((w_p[:, :, 65:66] - w_n[:, :, 65:66]).abs().max().item()) == 0.0
    print(
        f"  bottleneck write-back: mse {wb_st['wb_mse_before']:.6f} -> {wb_st['wb_mse_after']:.6f}, "
        f"dL2={wb_st['wb_delta_l2']:.4f}, topo_row_frozen=True PASS",
        flush=True,
    )


def train_v10a_ga(
    *,
    arm: str = "wb",
    out_flow_arm: str = "a",
    world_tag: str = "ep3_a4",
    train_seed: int = 0,
    evo_gens: int = 180,
    n_pop: int = 192,
    n_dev: int = 4,
    chunk_trials: int = 0,
    max_d_ticks: int = 256,
    era_len: int = 2400,
    input_mode: str = "pulse",
    gpu_profile: str = "auto",
    beta_lam: float = 0.20,
    wb_frac: float = 0.25,
    device: torch.device,
    state_out: Path | None = None,
    log_every: int = 5,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Train 416D V10-A genome via 4-Island Forced-Puzzle Metaheuristic GA + optional full-graph bottleneck write-back."""
    arm_n = normalize_v10a_arm(arm)
    arm_tag = v10a_arm_name(arm_n)
    use_wb = (arm_n == "wb") and (float(beta_lam) > 0.0)
    eff_beta = float(beta_lam) if use_wb else 0.0
    low, high = make_wide_v10a_bounds()

    score_mask_cache: dict[int, torch.Tensor] = {}
    last_wb_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    last_cand_x: list[torch.Tensor | None] = [None]
    last_stream: list[Any] = [None]
    last_bseeds: list[list[int]] = [[6000]]
    wb_stats_last: dict[str, float] = {"wb_mse_before": 0.0, "wb_mse_after": 0.0, "wb_delta_l2": 0.0}
    mix_rng = torch.Generator(device="cpu").manual_seed(91_000 + int(train_seed) * 17)
    gen_counter = [0]

    def _eval_batch(cand_x: torch.Tensor, stream_dev: Any, b_seeds: list[int], gen_idx: int) -> torch.Tensor:
        tot_t = int(stream_dev.total_ticks)
        if tot_t not in score_mask_cache:
            score_mask_cache[tot_t] = v9_ga.build_v9_score_mask(world_tag, tot_t, stream_dev.world_ref, device=device)
        gen_counter[0] = int(gen_idx)
        last_stream[0] = stream_dev
        last_bseeds[0] = list(b_seeds)
        cap_k = int(n_pop) if (use_wb and gen_idx <= evo_gens) else 0
        sc = eval_v10a_candidates(
            cand_vecs=cand_x, birth_seeds_reps=b_seeds, stream_dev=stream_dev, score_mask=score_mask_cache[tot_t],
            out_flow_arm=out_flow_arm, chunk_trials=chunk_trials, max_d_ticks=max_d_ticks,
            input_mode=input_mode, gpu_profile=gpu_profile, device=device,
            capture_wb_top_k=cap_k, wb_out=last_wb_cache if cap_k > 0 else None,
        )
        if cap_k > 0:
            last_cand_x[0] = canonicalize_nuclei_by_x(cand_x.detach().cpu())
        return sc

    def _wb_offspring(valid_isl: list[dict[str, Any]], _isl_idx: int, rng: torch.Generator) -> list[torch.Tensor]:
        if not use_wb or not last_wb_cache or last_cand_x[0] is None:
            return []
        n_wb_isl = max(1, int(round(len(valid_isl) * float(wb_frac))))
        cand_ref = last_cand_x[0]
        matched_g: list[torch.Tensor] = []
        matched_e: list[torch.Tensor] = []
        matched_dw: list[torch.Tensor] = []
        cached_keys = list(last_wb_cache.keys())
        cached_xs = cand_ref[cached_keys]
        for ent in valid_isl[: max(n_wb_isl * 2, 8)]:
            if len(matched_g) >= n_wb_isl:
                break
            if float(ent["last"]) <= -0.50:
                continue
            dists = torch.norm(cached_xs - ent["x"][None, :], dim=-1)
            best_m = int(torch.argmin(dists).item())
            if float(dists[best_m].item()) < 1e-3:
                ck = cached_keys[best_m]
                e_t, dw_t = last_wb_cache[ck]
                matched_g.append(ent["x"].clone())
                matched_e.append(e_t)
                matched_dw.append(dw_t)
        if not matched_g:
            return []
        g_wb, st_wb = run_v10a_bottleneck_writeback(
            parent_genomes=torch.stack(matched_g, dim=0),
            wb_e_sel=torch.stack(matched_e, dim=0),
            wb_dw=torch.stack(matched_dw, dim=0),
            beta_lam=eff_beta, lam_reg=1e-2, lr=0.02, n_steps=15, device=device,
        )
        wb_stats_last.update(st_wb)
        # Tiny non-cloning perturbation on wire branches so write-back offspring stay distinct
        out_list: list[torch.Tensor] = []
        for i in range(g_wb.shape[0]):
            v = g_wb[i].clone()
            v[OFF_WIRE:V10A_DIM] = v[OFF_WIRE:V10A_DIM] + 0.01 * torch.randn((N_BRANCHES * WIRE_BR_DIM,), generator=rng)
            out_list.append(v)
        return out_list

    def _decode_summary(rep_x: torch.Tensor, pop_stack: torch.Tensor) -> tuple[dict[str, Any], str]:
        dec_pop = decode_v10a_genome(pop_stack)
        unique_d = int(len(set(int(d) for d in dec_pop["d_ticks"].tolist())))
        db = decode_v10a_genome(rep_x)
        w2_mu_rms = float(db["wire_w2"][:, 1, :].pow(2).mean().sqrt().item())
        w2_a_rms = float(db["wire_w2"][:, 0, :].pow(2).mean().sqrt().item())
        fields: dict[str, Any] = {
            "unique_d": unique_d,
            "d_ticks": int(db["d_ticks"].item()),
            "sigma_w0": round(float(db["sigma_w0"].item()), 4),
            "lam_u": round(float(db["lam_u"].item()), 4),
            "eta_w": round(float(db["eta_w"].item()), 5),
            "lam_e_tick": round(float(db["lam_e_tick"].item()), 4),
            "lam_w": round(float(db["lam_w"].item()), 5),
            "gamma_d": round(float(db["gamma_d"].item()), 3),
            "wire_mu_rms": round(w2_mu_rms, 4),
            "wire_a_rms": round(w2_a_rms, 4),
            **wb_stats_last,
        }
        mix_str = ""
        if last_stream[0] is not None and (gen_counter[0] == 1 or gen_counter[0] % max(10, int(log_every) * 2) == 0):
            tot_t = int(last_stream[0].total_ticks)
            p_n = int(pop_stack.shape[0])
            top_elites = [pop_stack[i].clone() for i in range(min(24, p_n))]
            mx = measure_mixability_ratio(
                elites=top_elites, stream_dev=last_stream[0], score_mask=score_mask_cache[tot_t],
                b_seeds=last_bseeds[0], out_flow_arm=out_flow_arm, chunk_trials=chunk_trials,
                max_d_ticks=max_d_ticks, input_mode=input_mode, gpu_profile=gpu_profile,
                device=device, rng=mix_rng, n_pairs=12,
            )
            fields.update(mx)
            mix_str = f" mix={mx['mixability_ratio']:.2f}({mx['mix_survive_rate']:.0%})"
        wb_str = f" wbL2={wb_stats_last['wb_delta_l2']:.3f}" if use_wb else ""
        s = (
            f"uD={unique_d:2d} D={fields['d_ticks']:2d} sw={fields['sigma_w0']:.2g} "
            f"lu={fields['lam_u']:.3f} let={fields['lam_e_tick']:.3f} ew={fields['eta_w']:.3g} "
            f"gd={fields['gamma_d']:.2f} wMu={w2_mu_rms:.2f}{wb_str}{mix_str}"
        )
        return fields, s

    selected, tlog = v9_ga.run_meta4i_v3(
        arm_tag=arm_tag,
        banner_title=f"{arm_tag.upper()} ({TOPO_NAME} | out={out_flow_arm} | beta_lam={eff_beta:.2f} | {world_tag})",
        world_tag=world_tag,
        train_seed=train_seed,
        evo_gens=evo_gens,
        n_pop=n_pop,
        n_dev=n_dev,
        n_islands=4,
        migrate_every=10,
        era_len=era_len,
        input_mode=input_mode,
        init_low=low,
        init_high=high,
        block_slices=V10A_BLOCKS,
        core_block_indices=(0, 1, 2),
        whole_block_indices=V10A_WHOLE_BLOCKS,
        force_mix=True,
        d_idx=0,
        device=device,
        state_out=state_out,
        log_every=log_every,
        val_dev_seeds=v9.VAL_DEV_SEEDS,
        dynamic_dev_seeds_fn=v9.dynamic_dev_seeds,
        eval_batch_fn=_eval_batch,
        decode_summary_fn=_decode_summary,
        canonicalize_fn=canonicalize_nuclei_by_x,
        custom_offspring_fn=_wb_offspring if use_wb else None,
        resume_meta={"topo": TOPO_NAME, "out_flow_arm": out_flow_arm, "beta_lam": eff_beta},
    )
    dec_sel = decode_v10a_genome(selected)
    tlog["topo"] = TOPO_NAME
    tlog["out_flow_arm"] = out_flow_arm
    tlog["beta_lam"] = eff_beta
    tlog["selected_d_ticks"] = int(dec_sel["d_ticks"].item())
    return selected, tlog


def _capture_steady_v10a_fields(
    *,
    genome: torch.Tensor,
    stream: Any,
    train_seed: int,
    out_flow_arm: str = "a",
    input_mode: str = "pulse",
    gpu_profile: str = "auto",
    device: torch.device,
    k_snap: int = 100,
) -> dict[str, torch.Tensor]:
    b_snap = min(4, int(stream.b_unit))
    k_run = max(1, min(int(k_snap), int(stream.total_ticks)))
    g_can = canonicalize_nuclei_by_x(genome.to(device=device, dtype=torch.float32))
    g_bat = g_can[None, :].expand(b_snap, V10A_DIM).contiguous()
    b_seeds = [90_000 + int(train_seed) * 100 + w for w in range(b_snap)]
    sb, pb = init_mac_v10a_batch(
        raw_genomes=g_bat, birth_seeds=b_seeds, out_flow_arm=out_flow_arm, gpu_profile=gpu_profile, device=device,
    )
    v9.run_mac_v9_rollout_cuda(
        b_size=b_snap, k_start=0, k_end=k_run, plastic=True, omit_sensory=False, input_mode=input_mode,
        r_hit=stream.r_hit, r_miss=stream.r_miss, r_off=stream.r_off,
        obs_unit=stream.obs_unit[:k_run, :b_snap].contiguous(),
        tgt_unit=stream.target_unit[:k_run, :b_snap].contiguous(),
        rdy_unit=stream.ready_unit[:k_run, :b_snap].contiguous(),
        score_mask=None, shuffled_rewards=None, state_bufs=sb, param_bufs=pb,
        chunk_trials=k_run, gpu_profile=gpu_profile,
    )
    return {fk: sb[fk].mean(dim=0).detach().cpu() for fk in ("grid_p", "grid_vx", "grid_vy", "grid_vz")}


def eval_v10a_on_stream(
    *,
    genome: torch.Tensor,
    stream: Any,
    out_flow_arm: str = "a",
    eval_reps: int = 4,
    plastic: bool = True,
    omit_sensory: bool = False,
    omit_ctx: bool = False,
    omit_cue1: bool = False,
    frozen_fluid: bool = False,
    frozen_fields: dict[str, torch.Tensor] | None = None,
    zero_birth_mu: bool = False,
    euclid_topo: bool = False,
    shuffled_rewards: torch.Tensor | None = None,
    input_mode: str = "pulse",
    chunk_trials: int = 0,
    gpu_profile: str = "auto",
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate a 416D V10-A genome on held-out 20-world EVAL stream with full ablations."""
    n_w = int(stream.b_unit)
    b_tot = n_w * int(eval_reps)
    tot_t = int(stream.total_ticks)
    g_can = canonicalize_nuclei_by_x(genome.to(device=device, dtype=torch.float32))
    g_bat = g_can[None, :].expand(b_tot, V10A_DIM).contiguous()
    b_seeds = [80_000 + r * 1009 + w for r in range(int(eval_reps)) for w in range(n_w)]

    sb, pb = init_mac_v10a_batch(
        raw_genomes=g_bat, birth_seeds=b_seeds, out_flow_arm=out_flow_arm, gpu_profile=gpu_profile,
        zero_birth_mu=zero_birth_mu, euclid_topo=euclid_topo, device=device,
    )
    if frozen_fluid and frozen_fields is not None:
        for fk in ("grid_p", "grid_vx", "grid_vy", "grid_vz"):
            sb[fk].copy_(frozen_fields[fk].to(device)[None, :].expand(b_tot, MAC_CELLS))

    obs_u = stream.obs_unit.clone()
    if omit_ctx and hasattr(stream, "phase_unit"):
        is_ctx = stream.phase_unit == v9_ga.PHASE_CTX
        obs_u[is_ctx] = 0.0
    if omit_cue1 and hasattr(stream, "phase_unit"):
        is_c1 = stream.phase_unit == v7.PHASE_CUE1
        obs_u[is_c1] = 0.0

    rec_rew = torch.zeros((tot_t, b_tot), dtype=torch.float32, device=device)
    rec_cm = torch.zeros((tot_t, b_tot), dtype=torch.bool, device=device)
    rec_ht = torch.zeros((tot_t, b_tot), dtype=torch.bool, device=device)

    eff_ch = int(chunk_trials) if int(chunk_trials) > 0 else tot_t
    v9.run_mac_v9_rollout_cuda(
        b_size=b_tot, k_start=0, k_end=tot_t, plastic=plastic, omit_sensory=omit_sensory,
        frozen_fluid=frozen_fluid, input_mode=input_mode,
        r_hit=stream.r_hit, r_miss=stream.r_miss, r_off=stream.r_off,
        obs_unit=obs_u, tgt_unit=stream.target_unit, rdy_unit=stream.ready_unit,
        score_mask=None, shuffled_rewards=shuffled_rewards, state_bufs=sb, param_bufs=pb,
        rec_rew=rec_rew, rec_cm=rec_cm, rec_ht=rec_ht, chunk_trials=eff_ch, gpu_profile=gpu_profile,
    )
    pw = stream.world_ref.compute_per_world_metrics({"reward": rec_rew, "is_commit": rec_cm, "is_hit": rec_ht})
    metrics_keys = list(pw[0].keys())
    world_means: dict[str, list[float]] = {k: [] for k in metrics_keys}
    for wi in range(n_w):
        for k in metrics_keys:
            vals = [pw[r * n_w + wi][k] for r in range(int(eval_reps))]
            world_means[k].append(float(np.mean(vals)))
    summary = {k: {"mean": round(float(np.mean(v)), 5), "std": round(float(np.std(v, ddof=1)), 5)} for k, v in world_means.items()}
    return {
        "summary": summary,
        "world_means": world_means,
        "rec_rew": rec_rew,
        "dead_motor_frac": round(float(sb["dead_cnt"].sum().item() / max(1.0, float(rec_cm.sum().item()))), 5),
    }


def evaluate_v10a_runs(
    *,
    arm: str = "wb",
    out_flow_arm: str = "a",
    world_tag: str = "ep3_a4",
    runs_dir: Path,
    out_json: Path,
    eval_seeds: list[int],
    eval_reps: int = 4,
    chunk_trials: int = 0,
    input_mode: str = "pulse",
    gpu_profile: str = "auto",
    device: torch.device,
) -> dict[str, Any]:
    """Full 20-world blind evaluation (`1200` + `2400`) + causal & V10-A developmental ablations (`zero_birth_mu`, `euclid_topo`)."""
    arm_n = normalize_v10a_arm(arm)
    arm_tag = v10a_arm_name(arm_n)
    im_suf = "" if input_mode == "clamped" else f"_{input_mode}"
    primary_m = "mix_exam_acc" if str(world_tag) == "ep3_a4" else "commit_acc"
    t0 = time.perf_counter()

    st_12 = v9_ga.build_v9_stream(world_tag, v9.EVAL_WORLD_SEEDS, split="eval", era_len=1200, device=device)
    st_24 = v9_ga.build_v9_stream(world_tag, v9.EVAL_WORLD_SEEDS, split="eval", era_len=2400, device=device)
    per_seed: dict[str, Any] = {}

    for s in eval_seeds:
        ckpt_p = runs_dir / f"{arm_tag}_{world_tag}{im_suf}_ga_s{s}.pt"
        assert ckpt_p.is_file(), f"Missing checkpoint: {ckpt_p}"
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        g = ck["genome"].to(dtype=torch.float32)

        print(f"\n=== EVALUATING [{arm_tag} | world={world_tag} | seed={s}] ===", flush=True)
        e12 = eval_v10a_on_stream(genome=g, stream=st_12, out_flow_arm=out_flow_arm, eval_reps=eval_reps, input_mode=input_mode, chunk_trials=chunk_trials, gpu_profile=gpu_profile, device=device)
        e24 = eval_v10a_on_stream(genome=g, stream=st_24, out_flow_arm=out_flow_arm, eval_reps=eval_reps, input_mode=input_mode, chunk_trials=chunk_trials, gpu_profile=gpu_profile, device=device)

        # Action-independent per-world reward permutation (matching V9's exact shuffled_rewards protocol)
        perm_gen = torch.Generator(device="cpu").manual_seed(800_000 + int(s))
        n_eval = int(st_24.b_unit)
        shuf_r = e24["rec_rew"][:, : 2 * n_eval].clone()
        for wi in range(n_eval):
            rdy_idx = torch.nonzero(st_24.ready_unit[:, wi], as_tuple=False).squeeze(-1)
            if rdy_idx.numel() > 1:
                for rep in range(2):
                    col = rep * n_eval + wi
                    p_r = torch.randperm(rdy_idx.numel(), generator=perm_gen).to(device)
                    shuf_r[rdy_idx, col] = shuf_r[rdy_idx[p_r], col]

        steady_24 = _capture_steady_v10a_fields(
            genome=g, stream=st_24, train_seed=s, out_flow_arm=out_flow_arm,
            input_mode=input_mode, gpu_profile=gpu_profile, device=device,
        )

        abl_specs = {
            "no_plast": dict(plastic=False),
            "shuf_rew": dict(shuffled_rewards=shuf_r),
            "omit_sens": dict(omit_sensory=True),
            "omit_ctx": dict(omit_ctx=True),
            "omit_cue1": dict(omit_cue1=True),
            "frozen_fluid": dict(frozen_fluid=True, frozen_fields=steady_24),
            "zero_birth_mu": dict(zero_birth_mu=True),
            "euclid_topo": dict(euclid_topo=True),
        }
        abl_24: dict[str, Any] = {}
        base_24 = np.array(e24["world_means"][primary_m], dtype=np.float64)
        for aname, kw in abl_specs.items():
            er = eval_v10a_on_stream(genome=g, stream=st_24, out_flow_arm=out_flow_arm, eval_reps=2, input_mode=input_mode, chunk_trials=chunk_trials, gpu_profile=gpu_profile, device=device, **kw)
            arr = np.array(er["world_means"][primary_m], dtype=np.float64)
            diff = arr - base_24
            p_ex = float(cstats.exact_paired_sign_perm_pvalue(diff))
            abl_24[aname] = {
                primary_m: er["summary"][primary_m]["mean"],
                "delta": round(float(diff.mean()), 5),
                "p_exact": round(p_ex, 6),
                "dead_motor_frac": er["dead_motor_frac"],
            }

        m12 = e12["summary"][primary_m]["mean"]
        m24 = e24["summary"][primary_m]["mean"]
        sw24 = e24["summary"].get("ep_switch_acc", {}).get("mean", 0.0)
        print(
            f"  [{arm_tag} s{s}] MIX-1200={m12:.4f} | MIX-2400={m24:.4f} (sw={sw24:.4f}) | "
            f"omitSens={abl_24['omit_sens'][primary_m]:.4f} | omitCtx={abl_24['omit_ctx']['delta']:+.4f} | "
            f"zeroMu={abl_24['zero_birth_mu']['delta']:+.4f} (p={abl_24['zero_birth_mu']['p_exact']:.4g}) | "
            f"euclid={abl_24['euclid_topo']['delta']:+.4f} (p={abl_24['euclid_topo']['p_exact']:.4g}) | "
            f"frozen={abl_24['frozen_fluid']['delta']:+.4f}",
            flush=True,
        )
        per_seed[str(s)] = {
            "train_log": ck.get("tlog", {}),
            "raw_genome": [round(float(x), 6) for x in g.tolist()],
            "eval_1200": e12["summary"],
            "eval_2400": e24["summary"],
            "ablations_2400": abl_24,
        }

    res = {
        "config": {
            "arm": arm_n, "arm_tag": arm_tag, "out_flow_arm": out_flow_arm, "topo": TOPO_NAME,
            "dim": V10A_DIM, "world": world_tag, "input_mode": input_mode,
            "eval_seeds": eval_seeds, "eval_reps": int(eval_reps),
        },
        "per_seed": per_seed,
        "eval_wall_sec": round(time.perf_counter() - t0, 2),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp_j = out_json.with_suffix(".tmp")
    tmp_j.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_j, out_json)
    print(f"Saved {arm_tag} results to {out_json} (eval_wall={res['eval_wall_sec']}s)", flush=True)
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="MAC NS V10-A 416D Puzzle Developmental Genome & Bottleneck Write-Back.")
    parser.add_argument("--mode", type=str, required=True, choices=["preflight", "train", "eval"])
    parser.add_argument("--arm", type=str, default="wb", choices=list(ALL_V10A_ARMS))
    parser.add_argument("--out-flow-arm", type=str, default="a", choices=["a", "b"])
    parser.add_argument("--world", type=str, default="ep3_a4", choices=["ep3_a4", "mirror_a4", "mirror_s_long"])
    parser.add_argument("--input-mode", type=str, default="pulse", choices=["clamped", "pulse"])
    parser.add_argument("--gpu-profile", type=str, default="auto", choices=["auto", "sm89", "sm120"])
    parser.add_argument("--train-seed", type=int, default=0)
    parser.add_argument("--evo-gens", type=int, default=180)
    parser.add_argument("--n-pop", type=int, default=192)
    parser.add_argument("--n-dev", type=int, default=4)
    parser.add_argument("--era-len", type=int, default=2400)
    parser.add_argument("--max-d-ticks", type=int, default=256)
    parser.add_argument("--beta-lam", type=float, default=0.20)
    parser.add_argument("--wb-frac", type=float, default=0.25)
    parser.add_argument("--eval-reps", type=int, default=4)
    parser.add_argument("--eval-seeds", type=str, default="0")
    parser.add_argument("--chunk-trials", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=5)
    parser.add_argument("--runs-dir", type=str, default=str(DATA_DIR / "v10a_runs"))
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA device required"
    arm_n = normalize_v10a_arm(args.arm)
    arm_tag = v10a_arm_name(arm_n)
    im_norm = v6._normalize_input_mode(args.input_mode)
    im_suf = "" if im_norm == "clamped" else f"_{im_norm}"
    props = torch.cuda.get_device_properties(0 if device.index is None else int(device.index))
    res_prof = v9._resolve_gpu_profile(args.gpu_profile, props)

    if args.mode == "preflight":
        preflight_verify_v10a(
            device, arm=arm_n, out_flow_arm=args.out_flow_arm, world_tag=args.world,
            input_mode=im_norm, gpu_profile=res_prof, max_d_ticks=args.max_d_ticks,
        )
        print(f"{arm_tag} preflight passed cleanly.", flush=True)
        return

    eff_chunk = (
        int(args.chunk_trials)
        if int(args.chunk_trials) > 0
        else (
            k9_g4.suggest_g4_chunk_trials(args.max_d_ticks, total_ticks=int(args.era_len) * 3)
            if res_prof == "sm120"
            else k9.suggest_v9_chunk_trials(res_prof, args.max_d_ticks, total_ticks=int(args.era_len) * 3)
        )
    )
    runs_dir = Path(args.runs_dir)
    if args.mode == "train":
        runs_dir.mkdir(parents=True, exist_ok=True)
        ckpt_p = runs_dir / f"{arm_tag}_{args.world}{im_suf}_ga_s{args.train_seed}.pt"
        state_p = runs_dir / f"{arm_tag}_{args.world}{im_suf}_ga_s{args.train_seed}_gen{args.evo_gens}_state.pt"
        g_champ, tlog = train_v10a_ga(
            arm=arm_n, out_flow_arm=args.out_flow_arm, world_tag=args.world, train_seed=args.train_seed,
            evo_gens=args.evo_gens, n_pop=args.n_pop, n_dev=args.n_dev, chunk_trials=eff_chunk,
            max_d_ticks=args.max_d_ticks, era_len=args.era_len, input_mode=im_norm, gpu_profile=res_prof,
            beta_lam=args.beta_lam, wb_frac=args.wb_frac, device=device, state_out=state_p, log_every=args.log_every,
        )
        tmp_c = ckpt_p.with_suffix(".tmp")
        torch.save(
            {
                "arm": arm_tag, "arm_id": arm_n, "out_flow_arm": args.out_flow_arm, "topo": TOPO_NAME,
                "world_tag": args.world, "input_mode": im_norm, "train_seed": int(args.train_seed),
                "genome": g_champ, "tlog": tlog,
            },
            tmp_c,
        )
        os.replace(tmp_c, ckpt_p)
        print(f"Saved {arm_tag} checkpoint to {ckpt_p}", flush=True)
        return

    if args.mode == "eval":
        out_j = Path(args.out_json) if args.out_json else (runs_dir / f"ns_mac_{arm_tag}_{args.world}{im_suf}_ga_results.json")
        es = [int(x.strip()) for x in str(args.eval_seeds).split(",") if x.strip()]
        evaluate_v10a_runs(
            arm=arm_n, out_flow_arm=args.out_flow_arm, world_tag=args.world, runs_dir=runs_dir, out_json=out_j,
            eval_seeds=es, eval_reps=args.eval_reps, chunk_trials=eff_chunk,
            input_mode=im_norm, gpu_profile=res_prof, device=device,
        )


if __name__ == "__main__":
    main()
