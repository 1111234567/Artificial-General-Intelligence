"""V9 Pure Outgoing Dual-Sign MAC Navier-Stokes (`v9_a` / `v9_b`).

Stripped cleanly to V7 51D organization with the 5 architectural simplifications:
  1. Pure outgoing synapses `W_out[i -> k_r]` (`N_SEND=784` senders, `N_TIS=770` receivers,
     `K_SYN=8`, `0` `S -> M` shortcuts); forward scatters via direct `atomicAdd` into `sh_z`.
  2. Zero fluid gating in forward propagation (`z_k = sum W_{i->k} h_i`, zero-bias bipolar
     `h_k^+ = tanh(a_act_k * u_k^+)` with pure leaky membrane `u_k^+ = (1 - lam_u_k)*u_k + z_k`).
  3. Direct 2-port dual-sign readout on unchanged `mirror_a4` (`m_0, m_1` at `(1, 0.25, 0.5)` and
     `(1, 0.75, 0.5)`): `act = ((h_0 > 0) << 1) | (h_1 > 0)` (zero/non-finite -> dead misfire).
  4. Fluid participates exclusively in outgoing local plasticity (`g_flow = max(0, v_hat_i . u_{i->k_r})`,
     `W_{i->k_r}^+ = (1 - lam_w_i * g_flow) W_{i->k_r} + (eta_w_i * g_flow * delta) e_{i->k_r}`,
     where `e_{i->k_r}^+ = (1 - lam_e_i) e_{i->k_r} + lam_e_i * (h_{k_r}^+ * h_i)`).
  5. Unconstrained 51D genome decoding (no `D <= 64` cap and no SHADE genome box clamping),
     with clean A/B control on motor output wall fluid source:
       - `v9_a` (`--arm a`, `"act"`): `q_m = c_io_m * h_mot`
       - `v9_b` (`--arm b`, `"rpe"`): `q_m = c_io_m * h_mot * delta`
"""

from __future__ import annotations

import argparse
from collections import OrderedDict, deque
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

REPO_ROOT = (
    Path(os.environ.get("AGI_REPO_ROOT", "")).resolve()
    if os.environ.get("AGI_REPO_ROOT", "").strip()
    else Path(__file__).resolve().parents[2]
)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
DATA_DIR = REPO_ROOT / "data" / "mac-ns-fluid"

from experiments.genomic_agent import mac_ns_v2_abc as v2  # noqa: E402
from experiments.genomic_agent import mac_ns_v6_ioflow as v6  # noqa: E402
from experiments.genomic_agent import mac_ns_v6_grid16 as g16  # noqa: E402
from experiments.genomic_agent import mac_ns_v7_pure as v7  # noqa: E402
from experiments.genomic_agent import mac_ns_v9_ga as v9_ga  # noqa: E402
from experiments.genomic_agent import mac_ns_v9_kernel as k9  # noqa: E402
from experiments.genomic_agent import mac_ns_v9_kernel_g4 as k9_g4  # noqa: E402
from experiments.genomic_agent.highres_fluid_genetics import (  # noqa: E402
    PROBE_METRICS,
    VAL_DEV_SEEDS,
    dynamic_dev_seeds,
)
from experiments.genomic_agent.highres_fluid_kernel import _init_nvrtc  # noqa: E402
from experiments.genomic_agent.kernel_fluid_kernel import default_sensory_coords  # noqa: E402
from experiments.genomic_agent.litmus_worlds import PHASE_CUE1  # noqa: E402
from experiments.genomic_agent.minimal_ablation_study import (  # noqa: E402
    _paired_comparison,
    _summarize_vector,
)
from experiments.genomic_agent.world import EVAL_WORLD_SEEDS  # noqa: E402

MAC_N: int = k9.MAC_N
MAC_CELLS: int = k9.MAC_CELLS
P_DIM: int = k9.P_DIM
N_MID: int = k9.N_MID
A_PORTS: int = k9.A_PORTS
K_SYN: int = k9.K_SYN
N_TIS: int = k9.N_TIS          # 770 (Mid + 2 motor ports)
N_SEND: int = k9.N_SEND        # 784 (16 sensory + 768 mid)
N_SRC: int = k9.N_SRC          # 786 (16 + 768 + 2)

V9_DIM: int = v7.V7_LEAKY_MN_DIM
V9_BLOCKS: tuple[slice, ...] = v7.V7_LEAKY_MN_BLOCKS
V9_MN_BG7_IDX: tuple[int, ...] = v7.V7_MN_BG7_IDX
TOPO_NAME: str = "box784_k8_outgoing_2port"

ALL_ARMS: tuple[str, ...] = ("a", "b")
ALL_GPU_PROFILES: tuple[str, ...] = ("auto", "sm89", "sm120")
ALL_WORLDS: tuple[str, ...] = ("mirror_a4", "mirror_s_long", "ep3_a4")
ALL_OPTIMIZERS: tuple[str, ...] = ("ga", "shade")

_V9_KERNEL_CACHE: dict[tuple[Any, ...], tuple[ctypes.CDLL, ctypes.c_void_p, dict[str, Any]]] = {}
_V9_SEED_CACHE: OrderedDict[int, tuple[torch.Tensor, torch.Tensor]] = OrderedDict()
_V9_IO_TABLE_CACHE: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
MAX_V9_SEED_CACHE: int = 256


def normalize_v9_arm(arm: str | None) -> str:
    raw = "a" if arm is None else str(arm).strip().lower()
    if raw in ("a", "v9_a", "act"):
        return "a"
    if raw in ("b", "v9_b", "rpe"):
        return "b"
    raise ValueError(f"Unknown V9 arm={arm!r}, expected 'a' or 'b'")


def v9_arm_name(arm: str) -> str:
    return "v9_a" if normalize_v9_arm(arm) == "a" else "v9_b"


def v9_output_flow_mode(arm: str) -> str:
    return "act" if normalize_v9_arm(arm) == "a" else "rpe"


def _normalize_gpu_profile(gpu_profile: str | None) -> str:
    gp = "auto" if gpu_profile is None else str(gpu_profile).strip().lower()
    if gp not in ALL_GPU_PROFILES:
        raise ValueError(f"Unknown gpu_profile={gpu_profile!r}, expected one of {ALL_GPU_PROFILES}")
    return gp


def _resolve_gpu_profile(gpu_profile: str | None, props: Any) -> str:
    gp = _normalize_gpu_profile(gpu_profile)
    if gp != "auto":
        return gp
    return "sm120" if int(props.major) >= 12 else "sm89"


def v9_motor_coords(device: torch.device) -> torch.Tensor:
    """Place the 2 symmetric motor ports cleanly on x=1 without P2G cell collision."""
    return torch.tensor([[1.0, 0.25, 0.50], [1.0, 0.75, 0.50]], dtype=torch.float32, device=device)


# ---------------------------------------------------------------------------
# Unconstrained 51D Genome (zero D<=64 cap, zero box guardrails)
# ---------------------------------------------------------------------------

def make_v9_init_center() -> torch.Tensor:
    """Build V9 51D initial genome center based on V7 51D with unattenuated forward scales."""
    c = v7.make_v7_init_center(mem_mode="leaky", spatial_mode="multinuclei").clone()
    c[1] = math.log(0.25)  # sigma_w0 (edge-of-chaos scale for unattenuated outgoing K=8)
    c[2] = math.log(1.00)  # a_act (balanced bipolar tanh slope)
    bg7 = c[list(V9_MN_BG7_IDX)].clone()
    for gi in range(v7.V7_MN_N_NUCLEI):
        off_g = v7.V7_LEAKY_DIM + gi * v7.V7_MN_NUC_DIM
        c[off_g + 5 : off_g + 12] = bg7
    return c


def make_v9_init_std() -> torch.Tensor:
    return v7.make_v7_init_std(mem_mode="leaky", spatial_mode="multinuclei").clone()


def sample_v9_init_population(n_pop: int, *, rng: torch.Generator) -> torch.Tensor:
    center = make_v9_init_center()
    std = make_v9_init_std()
    pop = center[None, :] + std[None, :] * torch.randn((int(n_pop), V9_DIM), generator=rng, dtype=torch.float32)
    pop[0].copy_(center)
    mu_01 = 0.1 + 0.8 * torch.rand((int(n_pop), v7.V7_MN_N_NUCLEI, 3), generator=rng, dtype=torch.float32)
    mu_raw = torch.logit(mu_01)
    for gi in range(v7.V7_MN_N_NUCLEI):
        off_g = v7.V7_LEAKY_DIM + gi * v7.V7_MN_NUC_DIM
        pop[:, off_g : off_g + 3] = mu_raw[:, gi, :]
    return pop


def decode_v9_genome(raw_g: torch.Tensor) -> dict[str, torch.Tensor]:
    if int(raw_g.shape[-1]) != V9_DIM:
        raise ValueError(f"Expected V9 51D genome, got shape {tuple(raw_g.shape)}")
    return v7.decode_v7_genome(raw_g, mem_mode="leaky", spatial_mode="multinuclei")


def format_decoded_v9_genome(g_cpu: torch.Tensor) -> dict[str, Any]:
    return v7.format_decoded_v7_genome(g_cpu, mem_mode="leaky", spatial_mode="multinuclei")


def v9_genome_to_phenotype_vec(raw_g: torch.Tensor) -> torch.Tensor:
    return v7.v7_genome_to_phenotype_vec(raw_g, mem_mode="leaky", spatial_mode="multinuclei")


def _zero_v9_forcing_genes(raw_g: torch.Tensor, key_names: tuple[str, ...] | list[str]) -> torch.Tensor:
    return v7._zero_v7_forcing_genes(raw_g, key_names, mem_mode="leaky", spatial_mode="multinuclei")


# ---------------------------------------------------------------------------
# Outgoing 8-NN Topology, 786-Node RBF Interpolation & Batch State Init
# ---------------------------------------------------------------------------

def _get_or_build_v9_seed_tpl(sk: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministically sample & cache `(eps_fg [552, 3], zw_out [784, 8])` per birth seed."""
    key = int(sk)
    if key in _V9_SEED_CACHE:
        _V9_SEED_CACHE.move_to_end(key)
        return _V9_SEED_CACHE[key]
    gen = torch.Generator(device="cpu").manual_seed(key)
    eps_fg = torch.randn((v7.V7_MN_N_FG, 3), generator=gen, dtype=torch.float32)
    zw_out = torch.randn((N_SEND, K_SYN), generator=gen, dtype=torch.float32)
    _V9_SEED_CACHE[key] = (eps_fg, zw_out)
    _V9_SEED_CACHE.move_to_end(key)
    while len(_V9_SEED_CACHE) > MAX_V9_SEED_CACHE:
        _V9_SEED_CACHE.popitem(last=False)
    return eps_fg, zw_out


def _build_v9_outgoing_syn_geometry(
    *,
    pos_s_u: torch.Tensor,    # (U, P_DIM, 3)
    pos_mid_u: torch.Tensor,  # (U, N_MID, 3)
    pos_m_u: torch.Tensor,    # (U, A_PORTS, 3)
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build outgoing 8-NN table `(U, N_SEND, K_SYN)` -> tissue idx `[0..N_TIS-1]` (fused SMEM NVRTC on CUDA)."""
    u_cnt = int(pos_mid_u.shape[0])
    dev = pos_mid_u.device
    if dev.type == "cuda":
        pos_src_u = torch.cat([pos_s_u, pos_mid_u, pos_m_u], dim=1).contiguous()
        dst_s16, d2_u, _, u_u = k9.run_v9_outgoing_knn_cuda(pos_src_u, k_out=K_SYN, need_dist=False)
        return dst_s16, d2_u, u_u

    pos_tis_u = torch.cat([pos_mid_u, pos_m_u], dim=1)  # (U, 770, 3)

    # S (0..15) -> Mid (0..767): strictly zero S->M shortcuts
    d_sm = torch.cdist(pos_s_u, pos_mid_u, p=2.0, compute_mode="donot_use_mm_for_euclid_dist")
    _, dst_sm = torch.topk(d_sm, K_SYN, dim=-1, largest=False, sorted=True)  # (U, 16, 8)

    # Mid (16..783) -> Tis \ {self} (0..769)
    d_mt = torch.cdist(pos_mid_u, pos_tis_u, p=2.0, compute_mode="donot_use_mm_for_euclid_dist")
    mi = torch.arange(N_MID, dtype=torch.long, device=dev)
    d_mt[:, mi, mi] = float("inf")
    _, dst_mt = torch.topk(d_mt, K_SYN, dim=-1, largest=False, sorted=True)  # (U, 768, 8)

    syn_dst_u = torch.cat([dst_sm, dst_mt], dim=1)       # (U, 784, 8) in [0..769]
    pos_send_u = torch.cat([pos_s_u, pos_mid_u], dim=1)  # (U, 784, 3)
    u_idx = torch.arange(u_cnt, dtype=torch.long, device=dev)[:, None, None]
    pos_dst = pos_tis_u[u_idx, syn_dst_u]                # (U, 784, 8, 3)
    d_out = pos_dst - pos_send_u[:, :, None, :]
    syn_d2_u = (d_out * d_out).sum(dim=-1).contiguous()
    inv_d = torch.where(syn_d2_u > 1e-12, torch.rsqrt(syn_d2_u.clamp_min(1e-12)), 0.0)
    syn_u_u = (d_out * inv_d[..., None]).contiguous()
    return syn_dst_u.to(torch.int16).contiguous(), syn_d2_u, syn_u_u


def _get_or_build_v9_io_tables(
    pos_s_1: torch.Tensor,  # (1, P_DIM, 3)
    pos_m_1: torch.Tensor,  # (1, A_PORTS, 3)
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cache constant wall IO port P2G lookup tables per CUDA device."""
    dev_key = f"{device.type}:{0 if device.index is None else int(device.index)}"
    cached = _V9_IO_TABLE_CACHE.get(dev_key)
    if cached is not None:
        return cached
    dummy_mid = torch.zeros((1, N_MID, 3), dtype=torch.float32, device=device)
    dummy_src = torch.cat([pos_s_1, dummy_mid, pos_m_1], dim=1)
    io_port_1, io_w_1 = g16._build_io_port_p2g16_tables(dummy_src, P_DIM, N_MID, A_PORTS)
    assert bool((io_port_1[:, 256:3840] < 0).all().item()), "Expected S/M IO ports strictly on x=0 and x=1 walls"
    _V9_IO_TABLE_CACHE[dev_key] = (io_port_1, io_w_1)
    return io_port_1, io_w_1


def compute_outgoing_graph_stats(syn_dst_1: torch.Tensor) -> dict[str, int]:
    """Compute outgoing graph reachability from S (0..15) to M (784..785) and motor in-degree."""
    dst_cpu = syn_dst_1.detach().cpu()  # (N_SEND, K_SYN) entries in 0..N_TIS-1
    adj: list[list[int]] = [[] for _ in range(N_SRC)]
    m_in = [0] * A_PORTS
    for i in range(N_SEND):
        for r in range(K_SYN):
            k_t = int(dst_cpu[i, r].item())
            adj[i].append(P_DIM + k_t)
            if k_t >= N_MID:
                m_in[k_t - N_MID] += 1
    s_to_m_shortcuts = int((dst_cpu[:P_DIM, :] >= N_MID).sum().item())
    hops_all: list[int] = []
    unreachable = 0
    for s in range(P_DIM):
        dist = {s: 0}
        q = deque([s])
        while q:
            u = q.popleft()
            for w in adj[u]:
                if w not in dist:
                    dist[w] = dist[u] + 1
                    q.append(w)
        for m in range(A_PORTS):
            d = dist.get(P_DIM + N_MID + m)
            if d is None:
                unreachable += 1
            else:
                hops_all.append(d)
    hops_s = sorted(hops_all) if hops_all else [999]
    return {
        "m_in_min": int(min(m_in)),
        "m_in_max": int(max(m_in)),
        "sm_hops_min": int(hops_s[0]),
        "sm_hops_med": int(hops_s[len(hops_s) // 2]),
        "sm_hops_max": int(hops_s[-1]),
        "unreachable_pairs": int(unreachable),
        "s_to_m_shortcuts": int(s_to_m_shortcuts),
    }


def _interpolate_v9_params(
    *,
    pos_src_b: torch.Tensor,  # (B, N_SRC=786, 3)
    dec: dict[str, torch.Tensor],
    d_ticks_t: torch.Tensor,  # (B,) int32
) -> dict[str, torch.Tensor]:
    """Evaluate 3-Gaussian + background RBF fields across all 786 source nodes."""
    b_size = int(pos_src_b.shape[0])
    dev = pos_src_b.device
    nuc_mu = dec["nuc_mu"]
    nuc_sigma = dec["nuc_sigma"]
    nuc_w_mix = dec["nuc_w_mix"]

    d_ng = pos_src_b[:, :, None, :] - nuc_mu[:, None, :, :]
    d2_ng = (d_ng * d_ng).sum(dim=-1)
    sig2 = (nuc_sigma * nuc_sigma).clamp_min(1e-24)[:, None, :]
    w_nuc = nuc_w_mix[:, None, :] * torch.exp(-d2_ng / (2.0 * sig2))
    w_bg = torch.ones((b_size, N_SRC, 1), dtype=torch.float32, device=dev)
    w_all = torch.cat([w_bg, w_nuc], dim=-1)
    pi_ig = w_all / w_all.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    bg7 = dec["bg_raw7"][:, None, :]   # (B, 1, 7)
    nuc7 = dec["nuc_raw7"]              # (B, 3, 7)
    # Zero bit delta when nuc7 == bg7
    raw7_n = bg7 + torch.einsum("bng,bgk->bnk", pi_ig[..., 1:], nuc7 - bg7)  # (B, 786, 7)

    # Senders (0..783)
    r_send = raw7_n[:, :N_SEND, :]
    sigma_w0_send = torch.exp(r_send[..., 0])
    c_f_send = r_send[..., 2]
    eta_w_send = torch.exp(r_send[..., 4])
    lam_e_send = torch.sigmoid(r_send[..., 5]) / d_ticks_t.to(torch.float32)[:, None].clamp_min(1.0)
    lam_w_send = torch.sigmoid(r_send[..., 6])

    # Tissue receivers (16..785 -> 0..769)
    r_tis = raw7_n[:, P_DIM:, :]
    a_act_tis = torch.exp(r_tis[..., 1])
    om_lu_tis = 1.0 - torch.sigmoid(r_tis[..., 3])

    n_send_p4_b = torch.stack([c_f_send, eta_w_send, lam_e_send, lam_w_send], dim=-1).contiguous()
    n_tis_p2_b = torch.stack([a_act_tis, om_lu_tis], dim=-1).contiguous()
    return {
        "sigma_w0_send": sigma_w0_send.contiguous(),
        "c_f_mid_max": c_f_send[:, P_DIM:].abs().amax(dim=1).contiguous(),
        "n_send_p4_b": n_send_p4_b,
        "n_tis_p2_b": n_tis_p2_b,
    }


def _pack_v9_u4_out(pb: dict[str, Any]) -> None:
    ux_s16 = v2._to_s16_unit(pb["syn_ux_out"])
    uy_s16 = v2._to_s16_unit(pb["syn_uy_out"])
    uz_s16 = v2._to_s16_unit(pb["syn_uz_out"])
    dst_s16 = pb["syn_dst_out"].to(torch.int16)
    pb["syn_u4_out"] = torch.stack([ux_s16, uy_s16, uz_s16, dst_s16], dim=-1).contiguous()


def init_mac_v9_batch(
    *,
    raw_genomes: torch.Tensor,
    birth_seeds: list[int],
    arm: str = "a",
    gpu_profile: str = "auto",
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any]]:
    arm_n = normalize_v9_arm(arm)
    out_mode = v9_output_flow_mode(arm_n)
    g_dev = raw_genomes.to(device=device, dtype=torch.float32)
    b_size = int(g_dev.shape[0])
    if len(birth_seeds) != b_size:
        raise ValueError(f"Expected {b_size} birth_seeds, got {len(birth_seeds)}")

    dec = decode_v9_genome(g_dev)
    d_ticks_t = dec["d_ticks"].to(device=device, dtype=torch.int32).reshape(b_size).clamp_min(1).contiguous()

    sp_slice = torch.cat(
        [
            dec["nuc_mu"].reshape(b_size, 9),
            dec["nuc_sigma"].reshape(b_size, 3),
            dec["nuc_w_mix_raw"].reshape(b_size, 3),
        ],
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

    uniq_seed_map: dict[int, int] = {}
    uniq_rs: list[int] = []
    rep_seed_local_idx: list[int] = []
    for sk in rep_seeds:
        if sk not in uniq_seed_map:
            uniq_seed_map[sk] = len(uniq_rs)
            uniq_rs.append(sk)
        rep_seed_local_idx.append(uniq_seed_map[sk])
    tpls = [_get_or_build_v9_seed_tpl(sk) for sk in uniq_rs]
    eps_fg_base = torch.stack([t[0] for t in tpls], dim=0).to(device)
    zw_out_base = torch.stack([t[1] for t in tpls], dim=0).to(device)
    seed_idx_t = torch.tensor(rep_seed_local_idx, dtype=torch.long, device=device)
    eps_fg_u = eps_fg_base.index_select(0, seed_idx_t)
    zw_out_u = zw_out_base.index_select(0, seed_idx_t)

    pos_mid_u = v7._sample_multinuclei_pos_mid_u(
        nuc_mu_u=dec["nuc_mu"].index_select(0, rep_idx_t),
        nuc_sigma_u=dec["nuc_sigma"].index_select(0, rep_idx_t),
        nuc_w_mix_raw_u=dec["nuc_w_mix_raw"].index_select(0, rep_idx_t),
        eps_fg_u=eps_fg_u,
    )
    pos_s_1 = default_sensory_coords(P_DIM, 3, device)[None, :, :]
    pos_m_1 = v9_motor_coords(device)[None, :, :]
    pos_s_u = pos_s_1.expand(u_len, P_DIM, 3).contiguous()
    pos_m_u = pos_m_1.expand(u_len, A_PORTS, 3).contiguous()
    pos_src_u = torch.cat([pos_s_u, pos_mid_u, pos_m_u], dim=1).contiguous()  # (U, 786, 3)

    dst_chunks, d2_chunks, u_chunks = [], [], []
    for cs in range(0, u_len, 128):
        ce = min(u_len, cs + 128)
        d_c, d2_c, u_c = _build_v9_outgoing_syn_geometry(
            pos_s_u=pos_s_u[cs:ce], pos_mid_u=pos_mid_u[cs:ce], pos_m_u=pos_m_u[cs:ce]
        )
        dst_chunks.append(d_c)
        d2_chunks.append(d2_c)
        u_chunks.append(u_c)
    syn_dst_u = torch.cat(dst_chunks, dim=0).contiguous()  # (U, 784, 8)
    syn_d2_u = torch.cat(d2_chunks, dim=0).contiguous()
    syn_u_u = torch.cat(u_chunks, dim=0).contiguous()
    s_to_m_shortcuts = 0

    gather_idx = torch.tensor(geom_idx_list, dtype=torch.long, device=device)
    geom_id_b = gather_idx.to(torch.int32).contiguous()
    zw_b = zw_out_u.index_select(0, gather_idx)        # (B, 784, 8)
    pos_src_b = pos_src_u.index_select(0, gather_idx)  # (B, 786, 3)

    interp = _interpolate_v9_params(pos_src_b=pos_src_b, dec=dec, d_ticks_t=d_ticks_t)
    w_init = (interp["sigma_w0_send"][:, :, None] * zw_b).transpose(1, 2).contiguous()  # (B, 8, 784)

    io_port_1, io_w_1 = _get_or_build_v9_io_tables(pos_s_1, pos_m_1, device)
    io_cell_port_u = io_port_1.expand(u_len, MAC_CELLS).contiguous()
    io_cell_w_u = io_w_1.expand(u_len, MAC_CELLS).contiguous()
    io_walls_only = True
    g2p_f4_u = g16._build_g2p16_precomp_f4(pos_src_u)

    pb: dict[str, Any] = {
        "topo": TOPO_NAME,
        "arm": arm_n,
        "output_flow_mode": out_mode,
        "gpu_profile": _normalize_gpu_profile(gpu_profile),
        "io_walls_only": io_walls_only,
        "port_dim": P_DIM,
        "n_mid": N_MID,
        "action_dim": A_PORTS,
        "n_tis": N_TIS,
        "n_send": N_SEND,
        "n_src": N_SRC,
        "k_syn": K_SYN,
        "d_ticks": d_ticks_t,
        "s_to_m_shortcuts": s_to_m_shortcuts,
        "geom_id_b": geom_id_b,
        "pos_src_u": pos_src_u,
        "syn_dst_out": syn_dst_u.transpose(1, 2).contiguous(),      # (U, 8, 784)
        "syn_d2_u": syn_d2_u,                                       # (U, 784, 8)
        "syn_ux_out": syn_u_u[..., 0].transpose(1, 2).contiguous(), # (U, 8, 784)
        "syn_uy_out": syn_u_u[..., 1].transpose(1, 2).contiguous(),
        "syn_uz_out": syn_u_u[..., 2].transpose(1, 2).contiguous(),
        "io_cell_port_u": io_cell_port_u,
        "io_cell_w_u": io_cell_w_u,
        "g2p_f4_u": g2p_f4_u,
        "c_f_max_b": interp["c_f_mid_max"],
        "n_send_p4_b": interp["n_send_p4_b"],
        "n_tis_p2_b": interp["n_tis_p2_b"],
    }
    _pack_v9_u4_out(pb)
    for k_g in ("dt", "mu_visc", "nu", "c_io_s_pos", "c_io_s_neg", "c_io_m", "lam_r"):
        pb[f"{k_g}_b"] = dec[k_g].to(device=device, dtype=torch.float32).reshape(b_size).contiguous()

    sb: dict[str, Any] = {
        "W_out": w_init,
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


def map_dual_sign_target(tgt: torch.Tensor, action_perm: torch.Tensor) -> torch.Tensor:
    """Remap 4-class mirror_a4 targets under an S_2 permutation of the 2 motor output ports."""
    ap = action_perm.to(device=tgt.device, dtype=torch.long)
    lut = torch.empty((4,), dtype=torch.long, device=tgt.device)
    for cls_id in range(4):
        bits = ((cls_id >> 1) & 1, cls_id & 1)
        lut[cls_id] = (bits[int(ap[0].item())] << 1) | bits[int(ap[1].item())]
    return lut[tgt.long()].to(dtype=tgt.dtype)


def permute_mac_v9_state_and_params(
    sb: dict[str, Any],
    pb: dict[str, Any],
    *,
    port_perm: torch.Tensor,
    action_perm: torch.Tensor,
) -> tuple[dict[str, Any], dict[str, Any]]:
    dev = sb["h"].device
    pp = port_perm.to(device=dev, dtype=torch.long)
    ap = action_perm.to(device=dev, dtype=torch.long)
    mid_idx = torch.arange(N_MID, dtype=torch.long, device=dev)
    tis_perm = torch.cat([mid_idx, N_MID + ap], dim=0)             # (770,)
    inv_tis = torch.argsort(tis_perm).to(torch.int16)              # old tis k -> new tis k'
    send_perm = torch.cat([pp, P_DIM + mid_idx], dim=0)            # (784,)
    src_perm = torch.cat([pp, P_DIM + tis_perm], dim=0)            # (786,)

    sb_p: dict[str, Any] = {}
    for k, v in sb.items():
        if v is None or not isinstance(v, torch.Tensor):
            sb_p[k] = v
        elif k in ("W_out", "e_out"):
            sb_p[k] = v[:, :, send_perm].contiguous()
        elif k in ("h", "u"):
            sb_p[k] = v[:, tis_perm].contiguous()
        elif k in ("h_mot", "q_mot"):
            sb_p[k] = v[:, ap].contiguous()
        elif k in ("p", "vel_x", "vel_y", "vel_z"):
            sb_p[k] = v[:, src_perm].contiguous()
        else:
            sb_p[k] = v.clone()

    pb_p: dict[str, Any] = {}
    for k, v in pb.items():
        if v is None or not isinstance(v, torch.Tensor):
            pb_p[k] = v
        elif k == "pos_src_u":
            pb_p[k] = v[:, src_perm, :].contiguous()
        elif k in ("syn_ux_out", "syn_uy_out", "syn_uz_out"):
            pb_p[k] = v[:, :, send_perm].contiguous()
        elif k == "syn_dst_out":
            pb_p[k] = inv_tis[v.long()][:, :, send_perm].contiguous()
        elif k == "n_send_p4_b":
            pb_p[k] = v[:, send_perm, :].contiguous()
        elif k == "n_tis_p2_b":
            pb_p[k] = v[:, tis_perm, :].contiguous()
        elif k == "g2p_f4_u":
            pb_p[k] = v[:, src_perm, :].contiguous()
        else:
            pb_p[k] = v.clone()

    # Rebuild IO port tables with new sensory/motor port ordering
    io_map = torch.full((P_DIM + A_PORTS,), -1, dtype=torch.long, device=dev)
    io_map[pp] = torch.arange(P_DIM, dtype=torch.long, device=dev)
    io_map[P_DIM + ap] = P_DIM + torch.arange(A_PORTS, dtype=torch.long, device=dev)
    old_io = pb["io_cell_port_u"].long()
    pb_p["io_cell_port_u"] = torch.where(
        old_io >= 0, io_map[old_io.clamp_min(0)], torch.full_like(old_io, -1)
    ).to(torch.int8).contiguous()
    pb_p["io_cell_w_u"] = pb["io_cell_w_u"].clone()
    _pack_v9_u4_out(pb_p)
    return sb_p, pb_p


# ---------------------------------------------------------------------------
# NVRTC Compilation & Execution Dispatcher
# ---------------------------------------------------------------------------

def _get_v9_kernel(
    *,
    plastic: bool,
    collect_diag: bool,
    frozen_fluid: bool,
    input_mode: str = "pulse",
    output_flow_mode: str = "act",
    gpu_profile: str | None = None,
    device: torch.device,
) -> tuple[ctypes.CDLL, ctypes.c_void_p, dict[str, Any]]:
    dev_idx = 0 if device.index is None else int(device.index)
    props = torch.cuda.get_device_properties(dev_idx)
    maj, min_ = int(props.major), int(props.minor)
    pl, dg, fr = int(bool(plastic)), int(bool(collect_diag)), int(bool(frozen_fluid))
    im_norm = v6._normalize_input_mode(input_mode)
    eff_prof = _resolve_gpu_profile(gpu_profile, props)
    key = (maj, min_, pl, dg, fr, im_norm, output_flow_mode, eff_prof)

    nvrtc, nvcuda, nvrtc_name = _init_nvrtc()
    nvcuda.cuFuncSetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    nvcuda.cuFuncSetAttribute.restype = ctypes.c_int
    nvcuda.cuFuncGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_void_p]
    nvcuda.cuFuncGetAttribute.restype = ctypes.c_int
    nvcuda.cuOccupancyMaxActiveBlocksPerMultiprocessor.argtypes = [
        ctypes.POINTER(ctypes.c_int), ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t
    ]
    nvcuda.cuOccupancyMaxActiveBlocksPerMultiprocessor.restype = ctypes.c_int

    if key in _V9_KERNEL_CACHE:
        _, fn, attrs = _V9_KERNEL_CACHE[key]
        return nvcuda, fn, attrs

    if eff_prof == "sm120":
        mod, fn, attrs = k9_g4.compile_v9_g4_kernel(
            plastic=plastic,
            collect_diag=collect_diag,
            frozen_fluid=frozen_fluid,
            input_mode=im_norm,
            output_flow_mode=output_flow_mode,
            nvrtc=nvrtc,
            nvcuda=nvcuda,
            nvrtc_name=nvrtc_name,
            props=props,
        )
    else:
        mod, fn, attrs = k9.compile_v9_kernel(
            profile_tag=eff_prof,
            bt_candidates=(512, 384, 256),
            extra_nvrtc_opts=(),
            plastic=plastic,
            collect_diag=collect_diag,
            frozen_fluid=frozen_fluid,
            input_mode=im_norm,
            output_flow_mode=output_flow_mode,
            nvrtc=nvrtc,
            nvcuda=nvcuda,
            nvrtc_name=nvrtc_name,
            props=props,
        )
    _V9_KERNEL_CACHE[key] = (mod, fn, attrs)
    return nvcuda, fn, attrs


@torch.no_grad()
def run_mac_v9_rollout_cuda(
    *,
    b_size: int,
    k_start: int,
    k_end: int,
    plastic: bool,
    omit_sensory: bool,
    frozen_fluid: bool = False,
    input_mode: str = "pulse",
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
    gpu_profile: str | None = None,
) -> dict[str, Any]:
    dev = state_bufs["h"].device
    b_unit = int(obs_unit.shape[1])
    im_norm = v6._normalize_input_mode(input_mode)
    out_mode = str(param_bufs["output_flow_mode"])
    req_prof = _normalize_gpu_profile(param_bufs.get("gpu_profile", gpu_profile))
    collect_diag = (diag_acc is not None) or (diag_max_w is not None)
    nvcuda, fn, attrs = _get_v9_kernel(
        plastic=plastic,
        collect_diag=collect_diag,
        frozen_fluid=frozen_fluid,
        input_mode=im_norm,
        output_flow_mode=out_mode,
        gpu_profile=req_prof,
        device=dev,
    )
    dyn_smem_bytes = int(attrs["dyn_smem_bytes"])
    block_threads = int(attrs["block_threads"])

    d_ticks_t = param_bufs["d_ticks"].to(device=dev, dtype=torch.int32).reshape(b_size).contiguous()
    obs_c = obs_unit.contiguous()
    tgt_c = tgt_unit.to(torch.int32).contiguous()
    rdy_c = rdy_unit.to(torch.uint8).contiguous()
    mask_c = score_mask.to(torch.uint8).contiguous() if score_mask is not None else None
    mask_ptr = mask_c.data_ptr() if mask_c is not None else 0
    pos_src_c = param_bufs["pos_src_u"].contiguous()
    shuf_c = shuffled_rewards.contiguous() if shuffled_rewards is not None else None
    shuf_ptr = shuf_c.data_ptr() if shuf_c is not None else 0
    shuf_mode = 1 if shuf_c is not None else 0
    rec_rew_ptr = rec_rew.data_ptr() if rec_rew is not None else 0
    rec_cm_ptr = rec_cm.data_ptr() if rec_cm is not None else 0
    rec_ht_ptr = rec_ht.data_ptr() if rec_ht is not None else 0
    diag_acc_c = diag_acc.contiguous() if diag_acc is not None else None
    diag_acc_ptr = diag_acc_c.data_ptr() if diag_acc_c is not None else 0
    diag_mw_c = diag_max_w.contiguous() if diag_max_w is not None else None
    diag_mw_ptr = diag_mw_c.data_ptr() if diag_mw_c is not None else 0
    io_port_c = param_bufs["io_cell_port_u"].contiguous()
    io_w_c = param_bufs["io_cell_w_u"].contiguous()
    np4_c = param_bufs["n_send_p4_b"].contiguous()
    np2_c = param_bufs["n_tis_p2_b"].contiguous()

    stream = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
    eff_chunk = max(1, min(int(chunk_trials), int(k_end) - int(k_start)))
    for ks in range(int(k_start), int(k_end), eff_chunk):
        ke = min(int(k_end), ks + eff_chunk)
        c_args: list[Any] = [
            ctypes.c_int(ks),
            ctypes.c_int(ke),
            ctypes.c_int(b_size),
            ctypes.c_int(int(omit_sensory)),
            ctypes.c_int(shuf_mode),
            ctypes.c_float(float(r_hit)),
            ctypes.c_float(float(r_miss)),
            ctypes.c_float(float(r_off)),
            ctypes.c_void_p(d_ticks_t.data_ptr()),
            ctypes.c_void_p(obs_c.data_ptr()),
            ctypes.c_void_p(tgt_c.data_ptr()),
            ctypes.c_void_p(rdy_c.data_ptr()),
            ctypes.c_void_p(mask_ptr),
            ctypes.c_int(b_unit),
            ctypes.c_void_p(shuf_ptr),
            ctypes.c_void_p(param_bufs["geom_id_b"].data_ptr()),
            ctypes.c_void_p(pos_src_c.data_ptr()),
            ctypes.c_void_p(param_bufs["syn_u4_out"].data_ptr()),
            ctypes.c_void_p(state_bufs["W_out"].data_ptr()),
            ctypes.c_void_p(state_bufs["e_out"].data_ptr()),
            ctypes.c_void_p(param_bufs["c_f_max_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["dt_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["mu_visc_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["nu_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["c_io_s_pos_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["c_io_s_neg_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["c_io_m_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["lam_r_b"].data_ptr()),
            ctypes.c_void_p(np4_c.data_ptr()),
            ctypes.c_void_p(np2_c.data_ptr()),
            ctypes.c_void_p(state_bufs["h"].data_ptr()),
            ctypes.c_void_p(state_bufs["u"].data_ptr()),
            ctypes.c_void_p(state_bufs["h_mot"].data_ptr()),
            ctypes.c_void_p(state_bufs["q_mot"].data_ptr()),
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
            ctypes.c_void_p(param_bufs["g2p_f4_u"].data_ptr()),
            ctypes.c_void_p(state_bufs["g_nforce"].data_ptr()),
            ctypes.c_void_p(state_bufs["g_adv_xy"].data_ptr()),
            ctypes.c_void_p(io_port_c.data_ptr()),
            ctypes.c_void_p(io_w_c.data_ptr()),
        ]
        kparams = (ctypes.c_void_p * len(c_args))(*(ctypes.addressof(a) for a in c_args))
        rc = nvcuda.cuLaunchKernel(
            fn, b_size, 1, 1, block_threads, 1, 1, ctypes.c_uint(dyn_smem_bytes), stream, kparams, None
        )
        assert rc == 0, f"cuLaunchKernel failed with code {rc} (V9)"
    return attrs


# ---------------------------------------------------------------------------
# Pure-FP32 PyTorch Reference Implementation
# ---------------------------------------------------------------------------

def decode_dual_sign_action_torch(h_mot: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Direct 2-port dual-sign readout: zero or non-finite in either port -> dead misfire."""
    h0 = h_mot[:, 0]
    h1 = h_mot[:, 1]
    valid = torch.isfinite(h0) & torch.isfinite(h1) & (h0 != 0.0) & (h1 != 0.0)
    b0 = (h0 > 0.0).to(torch.int64)
    b1 = (h1 > 0.0).to(torch.int64)
    act = torch.where(valid, (b0 << 1) | b1, torch.full_like(b0, -1))
    return act, valid


@torch.no_grad()
def run_mac_v9_rollout_torch(
    *,
    b_size: int,
    k_start: int,
    k_end: int,
    plastic: bool,
    omit_sensory: bool,
    frozen_fluid: bool = False,
    input_mode: str = "pulse",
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
    im_norm = v6._normalize_input_mode(input_mode)
    out_mode = str(param_bufs["output_flow_mode"])
    dev = state_bufs["h"].device

    g_idx = param_bufs["geom_id_b"].long()
    pos_src = param_bufs["pos_src_u"].index_select(0, g_idx)  # (B, 786, 3)
    pos_mid = pos_src[:, P_DIM : P_DIM + N_MID, :]
    px_s, py_s, pz_s = pos_src[..., 0], pos_src[..., 1], pos_src[..., 2]

    # Precompute Mid P2G trilinear indices matching MAC-16
    px_m, py_m, pz_m = pos_mid[..., 0], pos_mid[..., 1], pos_mid[..., 2]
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

    syn_dst = param_bufs["syn_dst_out"].index_select(0, g_idx).transpose(1, 2).long()  # (B, 784, 8) -> [0..769]
    pos_send = pos_src[:, :N_SEND, :]
    pos_tis = pos_src[:, P_DIM:, :]
    b_idx = torch.arange(b_size, device=dev)[:, None, None]
    pos_dst = pos_tis[b_idx, syn_dst]
    d_out = pos_dst - pos_send[:, :, None, :]
    d2_out = (d_out * d_out).sum(dim=-1)
    inv_d = torch.where(d2_out > 1e-12, torch.rsqrt(d2_out.clamp_min(1e-12)), 0.0)
    u_out = d_out * inv_d[..., None]
    if quantize_u_s16:
        u_out = torch.round(u_out.clamp(-1.0, 1.0) * 32767.0) * (1.0 / 32767.0)

    W_out = state_bufs["W_out"].transpose(1, 2).clone()  # (B, 784, 8)
    e_out = state_bufs["e_out"].transpose(1, 2).clone()  # (B, 784, 8)
    h = state_bufs["h"].clone()                          # (B, 770)
    u = state_bufs["u"].clone()                          # (B, 770)
    h_mot = state_bufs["h_mot"].clone()                  # (B, 2)
    f_mid_cur = state_bufs["g_nforce"][:, :, :3].clone() # (B, 768, 3)
    vel = torch.stack([state_bufs["vel_x"], state_bufs["vel_y"], state_bufs["vel_z"]], dim=-1)  # (B, 786, 3)

    grid_p = state_bufs["grid_p"].reshape(b_size, 16, 16, 16).clone()
    grid_vx = state_bufs["grid_vx"].reshape(b_size, 16, 16, 16).clone()
    grid_vy = state_bufs["grid_vy"].reshape(b_size, 16, 16, 16).clone()
    grid_vz = state_bufs["grid_vz"].reshape(b_size, 16, 16, 16).clone()

    r_bar = state_bufs["r_bar"].clone()
    reward_sum = state_bufs["reward_sum"].clone()
    score_sum = state_bufs["score_sum"].clone()
    dead_cnt = state_bufs["dead_cnt"].clone()
    act_cnt = state_bufs["act_cnt"].clone()

    np4 = param_bufs["n_send_p4_b"]  # (B, 784, 4): c_f, eta_w, lam_e, lam_w
    np2 = param_bufs["n_tis_p2_b"]   # (B, 770, 2): a_act, om_lu
    c_f_mid = np4[:, P_DIM:, 0]
    eta_w_send = np4[:, :, 1][..., None]
    lam_e_send = np4[:, :, 2][..., None]
    lam_w_send = np4[:, :, 3][..., None]
    a_act_tis = np2[:, :, 0]
    om_lu_tis = np2[:, :, 1]

    dt = param_bufs["dt_b"]
    mu_visc = param_bufs["mu_visc_b"]
    nu = param_bufs["nu_b"]
    cio_sp = param_bufs["c_io_s_pos_b"][:, None]
    cio_sn = param_bufs["c_io_s_neg_b"][:, None]
    cio_m = param_bufs["c_io_m_b"][:, None]
    lam_r = param_bufs["lam_r_b"]
    q_mot = state_bufs["q_mot"].clone() if out_mode == "rpe" else (cio_m * h[:, N_MID:])

    acc_vx = torch.zeros((b_size,), dtype=torch.float32, device=dev)
    acc_vn = torch.zeros((b_size,), dtype=torch.float32, device=dev)
    max_w_v = W_out.abs().amax(dim=(1, 2)) if diag_max_w is None else diag_max_w.clone()

    d_ticks_t = param_bufs["d_ticks"].to(device=dev, dtype=torch.int32).reshape(b_size)
    max_d = int(d_ticks_t.max().item())
    b_world_idx = torch.arange(b_size, device=dev) % int(obs_unit.shape[1])

    px_c = torch.clamp(px_s, 0.03125, 0.96875)
    py_c = torch.clamp(py_s, 0.03125, 0.96875)
    pz_c = torch.clamp(pz_s, 0.03125, 0.96875)

    for k in range(int(k_start), int(k_end)):
        x_k = torch.zeros((b_size, P_DIM), device=dev) if omit_sensory else obs_unit[k, b_world_idx]
        q_s = cio_sp * torch.clamp_min(x_k, 0.0) + cio_sn * torch.clamp_min(-x_k, 0.0)
        tgt_k = tgt_unit[k, b_world_idx].to(torch.int64)
        rdy_k = rdy_unit[k, b_world_idx].bool()
        sc_m = bool(score_mask[k].item()) if score_mask is not None else False

        for tau in range(max_d):
            active_b = tau < d_ticks_t
            act2 = active_b[:, None]
            act3 = active_b[:, None, None]
            act4 = active_b[:, None, None, None]
            is_commit_b = tau == (d_ticks_t - 1)
            x_tau = x_k if (im_norm == "clamped" or tau == 0) else torch.zeros_like(x_k)
            q_s_tau = q_s if (im_norm == "clamped" or tau == 0) else torch.zeros_like(q_s)

            if not frozen_fluid:
                io_q = torch.cat([q_s_tau, q_mot], dim=1)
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
                    g16._torch_sample_box16_face(grid_vx, px_c, py_s, pz_s, "x"),
                    g16._torch_sample_box16_face(grid_vy, px_s, py_c, pz_s, "y"),
                    g16._torch_sample_box16_face(grid_vz, px_s, py_s, pz_c, "z"),
                ],
                dim=-1,
            )
            vel = torch.where(act3, vel_new, vel)
            vnorm = torch.sqrt((vel * vel).sum(dim=-1))
            acc_vx = torch.where(active_b, acc_vx + vel[:, :, 0].mean(dim=-1), acc_vx)
            acc_vn = torch.where(active_b, acc_vn + vnorm.mean(dim=-1), acc_vn)

            # Outgoing pure-local forward (zero fluid gating)
            h_send = torch.cat([x_tau, h[:, :N_MID]], dim=1)  # (B, 784)
            msg = W_out * h_send[:, :, None]                   # (B, 784, 8)
            z_tis = torch.zeros((b_size, N_TIS), dtype=torch.float32, device=dev)
            z_tis.scatter_add_(1, syn_dst.reshape(b_size, -1), msg.reshape(b_size, -1))

            u_new = om_lu_tis * u + z_tis
            hp = torch.tanh(a_act_tis * u_new)
            h_mot_new = hp[:, N_MID:]
            if out_mode == "act":
                q_mot = torch.where(act2, cio_m * h_mot_new, q_mot)

            if not frozen_fluid:
                h_mid = h_send[:, P_DIM:]  # (B, 768)
                j_mid = (msg[:, P_DIM:, :, None] * u_out[:, P_DIM:, :, :]).sum(dim=2)
                jn = torch.sqrt((j_mid * j_mid).sum(dim=-1, keepdim=True))
                f_new = torch.where(
                    (h_mid[:, :, None] != 0.0) & (c_f_mid[..., None] != 0.0) & (jn > 0.0),
                    j_mid * (c_f_mid * h_mid.abs() / (jn[..., 0] + 1e-8))[..., None],
                    0.0,
                )
                f_mid_cur = torch.where(act3, f_new, f_mid_cur)

            if plastic:
                post = hp[b_idx, syn_dst]  # (B, 784, 8)
                e_new = (1.0 - lam_e_send) * e_out + lam_e_send * (post * h_send[:, :, None])
                e_out = torch.where(act3, e_new, e_out)

            h = torch.where(act2, hp, h)
            u = torch.where(act2, u_new, u)
            h_mot = torch.where(act2, h_mot_new, h_mot)

            delta = torch.zeros((b_size,), device=dev)
            if bool(is_commit_b.any().item()):
                act, valid = decode_dual_sign_action_torch(h_mot)
                hit = rdy_k & valid & (act == tgt_k)
                r_env = torch.where(rdy_k, torch.where(hit, float(r_hit), float(r_miss)), float(r_off))
                reward_sum = torch.where(is_commit_b, reward_sum + r_env, reward_sum)
                if sc_m:
                    score_sum = torch.where(is_commit_b, score_sum + r_env, score_sum)
                dead_cnt = torch.where(is_commit_b & rdy_k & (~valid), dead_cnt + 1.0, dead_cnt)
                n_nz = (torch.isfinite(h_mot[:, 0]) & (h_mot[:, 0] != 0.0)).to(torch.float32) + (
                    torch.isfinite(h_mot[:, 1]) & (h_mot[:, 1] != 0.0)
                ).to(torch.float32)
                act_cnt = torch.where(is_commit_b & rdy_k, act_cnt + n_nz, act_cnt)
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
                if out_mode == "rpe":
                    hm_safe = torch.where(torch.isfinite(h_mot), h_mot, 0.0)
                    q_mot = torch.where(is_commit_b[:, None], (cio_m * delta[:, None]) * hm_safe, q_mot)

            if plastic:
                do_w_b = is_commit_b & (delta != 0.0)
                if bool(do_w_b.any().item()):
                    vel_send = vel[:, :N_SEND, :]
                    inv_vn = torch.rsqrt((vel_send * vel_send).sum(dim=-1, keepdim=True) + 1.0)
                    v_hat = vel_send * inv_vn
                    g_flow = torch.clamp_min((v_hat[:, :, None, :] * u_out).sum(dim=-1), 0.0)
                    om_eff = 1.0 - lam_w_send * g_flow
                    w_new = om_eff * W_out + (eta_w_send * delta[:, None, None] * g_flow) * e_out
                    W_out = torch.where(do_w_b[:, None, None], w_new, W_out)
                    max_w_v = torch.where(do_w_b, torch.maximum(max_w_v, W_out.abs().amax(dim=(1, 2))), max_w_v)

    state_bufs["W_out"].copy_(W_out.transpose(1, 2))
    state_bufs["e_out"].copy_(e_out.transpose(1, 2))
    state_bufs["h"].copy_(h)
    state_bufs["u"].copy_(u)
    state_bufs["h_mot"].copy_(h_mot)
    state_bufs["q_mot"].copy_(q_mot)
    state_bufs["g_nforce"][:, :, :3].copy_(f_mid_cur)
    state_bufs["p"].copy_(g16._torch_sample_box16_p(grid_p, px_s, py_s, pz_s))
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


# ---------------------------------------------------------------------------
# Diagnostics, Preflight, Training & 20-World Blind Evaluation
# ---------------------------------------------------------------------------

def measure_live_v9_flow(
    *,
    world_tag: str = "mirror_a4",
    genome: torch.Tensor,
    arm: str = "a",
    input_mode: str = "pulse",
    gpu_profile: str = "auto",
    device: torch.device,
) -> dict[str, float]:
    im_norm = v6._normalize_input_mode(input_mode)
    stream = v9_ga.build_v9_stream(world_tag, [EVAL_WORLD_SEEDS[0]], split="eval", era_len=1200, device=device)
    sb, pb = init_mac_v9_batch(raw_genomes=genome[None, :], birth_seeds=[777], arm=arm, gpu_profile=gpu_profile, device=device)
    k_run = 40
    diag_acc = torch.zeros((1, 2), dtype=torch.float32, device=device)
    diag_mw = torch.zeros((1,), dtype=torch.float32, device=device)
    run_mac_v9_rollout_cuda(
        b_size=1, k_start=0, k_end=k_run, plastic=True, omit_sensory=False, input_mode=im_norm,
        r_hit=stream.r_hit, r_miss=stream.r_miss, r_off=stream.r_off,
        obs_unit=stream.obs_unit[:k_run], tgt_unit=stream.target_unit[:k_run], rdy_unit=stream.ready_unit[:k_run],
        score_mask=None, shuffled_rewards=None, state_bufs=sb, param_bufs=pb,
        diag_acc=diag_acc, diag_max_w=diag_mw, chunk_trials=k_run, gpu_profile=gpu_profile,
    )
    pos = pb["pos_src_u"][0, P_DIM:, :]  # Mid + M (770, 3)
    vel = torch.stack([sb["vel_x"][0, P_DIM:], sb["vel_y"][0, P_DIM:], sb["vel_z"][0, P_DIM:]], dim=-1)
    vnorm = torch.sqrt((vel * vel).sum(dim=-1))
    front_m = pos[:N_MID, 0] < 0.25
    mid_m = (pos[:N_MID, 0] >= 0.25) & (pos[:N_MID, 0] <= 0.75)

    gx = sb["grid_vx"].reshape(1, 1, 16, 16, 16)
    gy = sb["grid_vy"].reshape(1, 1, 16, 16, 16)
    gz = sb["grid_vz"].reshape(1, 1, 16, 16, 16)
    _, _, _, _, curl_rms = g16._compute_box16_vorticity_and_energy(gx, gy, gz)

    # 40-tick zero-input drain check
    sb_d = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in sb.items()}
    run_mac_v9_rollout_cuda(
        b_size=1, k_start=0, k_end=40, plastic=False, omit_sensory=True, input_mode=im_norm,
        r_hit=stream.r_hit, r_miss=stream.r_miss, r_off=stream.r_off,
        obs_unit=stream.obs_unit[:40], tgt_unit=stream.target_unit[:40], rdy_unit=stream.ready_unit[:40],
        score_mask=None, shuffled_rewards=None, state_bufs=sb_d, param_bufs=pb, chunk_trials=40, gpu_profile=gpu_profile,
    )
    drain_v = max(float(sb_d[k].abs().max().item()) for k in ("grid_vx", "grid_vy", "grid_vz"))
    return {
        "v_front": round(float(vnorm[:N_MID][front_m].mean().item()) if bool(front_m.any()) else 0.0, 6),
        "v_mid": round(float(vnorm[:N_MID][mid_m].mean().item()) if bool(mid_m.any()) else 0.0, 6),
        "v_mot": round(float(vnorm[N_MID:].mean().item()), 6),
        "vx_mean": round(float(diag_acc[0, 0].item()) / float(max(1, k_run * int(pb["d_ticks"][0].item()))), 6),
        "vnorm_mean": round(float(diag_acc[0, 1].item()) / float(max(1, k_run * int(pb["d_ticks"][0].item()))), 6),
        "curl_rms": round(curl_rms, 6),
        "max_w": round(float(diag_mw[0].item()), 6),
        "drain_max_h": round(float(sb_d["h"].abs().max().item()), 8),
        "drain_max_v": round(drain_v, 8),
    }


def _capture_steady_v9_fields(
    *,
    genome: torch.Tensor,
    stream: Any,
    train_seed: int,
    arm: str = "a",
    input_mode: str = "pulse",
    gpu_profile: str = "auto",
    device: torch.device,
    k_snap: int = 100,
) -> dict[str, torch.Tensor]:
    im_norm = v6._normalize_input_mode(input_mode)
    b_snap = min(4, int(stream.b_unit))
    k_run = max(1, min(int(k_snap), int(stream.total_ticks)))
    g_batch = genome.to(device=device, dtype=torch.float32)[None, :].expand(b_snap, V9_DIM).contiguous()
    b_seeds = [90_000 + int(train_seed) * 100 + w for w in range(b_snap)]
    sb, pb = init_mac_v9_batch(raw_genomes=g_batch, birth_seeds=b_seeds, arm=arm, gpu_profile=gpu_profile, device=device)
    run_mac_v9_rollout_cuda(
        b_size=b_snap, k_start=0, k_end=k_run, plastic=True, omit_sensory=False, input_mode=im_norm,
        r_hit=stream.r_hit, r_miss=stream.r_miss, r_off=stream.r_off,
        obs_unit=stream.obs_unit[:k_run, :b_snap].contiguous(),
        tgt_unit=stream.target_unit[:k_run, :b_snap].contiguous(),
        rdy_unit=stream.ready_unit[:k_run, :b_snap].contiguous(),
        score_mask=None, shuffled_rewards=None, state_bufs=sb, param_bufs=pb,
        chunk_trials=k_run, gpu_profile=gpu_profile,
    )
    return {fk: sb[fk].mean(dim=0).detach().cpu() for fk in ("grid_p", "grid_vx", "grid_vy", "grid_vz")}


def eval_v9_candidates(
    *,
    cand_vecs: torch.Tensor,
    birth_seeds_reps: list[int],
    stream_dev: Any,
    score_mask: torch.Tensor,
    arm: str = "a",
    chunk_trials: int,
    max_d_ticks: int = 256,
    input_mode: str = "pulse",
    gpu_profile: str = "auto",
    device: torch.device,
    prof_times: dict[str, float] | None = None,
) -> torch.Tensor:
    im_norm = v6._normalize_input_mode(input_mode)
    n_dev = int(stream_dev.b_unit)
    n_reps = len(birth_seeds_reps)
    c_tot = int(cand_vecs.shape[0])
    scores = torch.full((c_tot,), -1e6, dtype=torch.float32)

    dec = decode_v9_genome(cand_vecs)
    d_cands = dec["d_ticks"]
    d_raw = dec["d_ticks_raw"]
    fin_mask = torch.isfinite(cand_vecs).all(dim=-1)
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
    cand_sorted = cand_vecs[sorted_idx]

    w_per_cand = n_reps * n_dev
    k_total = int(stream_dev.total_ticks)
    if device.type == "cuda":
        dev_idx = 0 if device.index is None else int(device.index)
        eff_prof = _resolve_gpu_profile(gpu_profile, torch.cuda.get_device_properties(dev_idx))
    else:
        eff_prof = "auto"
    max_eval_b = k9_g4.suggest_g4_max_eval_b(k_total) if eff_prof == "sm120" else 1024
    max_cands_launch = max(1, max_eval_b // w_per_cand)
    ready_cnt_u = (stream_dev.ready_unit & score_mask[:, None]).to(torch.float32).sum(dim=0).clamp_min(1.0)

    sub_scores: list[torch.Tensor] = []
    v_tot = int(sorted_idx.numel())
    t_init_acc, t_kern_acc = 0.0, 0.0
    for st in range(0, v_tot, max_cands_launch):
        c_sub = cand_sorted[st : min(v_tot, st + max_cands_launch)]
        k_c = int(c_sub.shape[0])
        b_tot = k_c * w_per_cand
        batched_g = c_sub[:, None, :].expand(k_c, w_per_cand, V9_DIM).reshape(b_tot, V9_DIM).contiguous()
        b_seeds_flat = [int(bs) * 31 + w_idx for _ in range(k_c) for bs in birth_seeds_reps for w_idx in range(n_dev)]
        if prof_times is not None:
            torch.cuda.synchronize(device)
            ti0 = time.perf_counter()
        sb, pb = init_mac_v9_batch(
            raw_genomes=batched_g, birth_seeds=b_seeds_flat, arm=arm, gpu_profile=gpu_profile, device=device
        )
        if prof_times is not None:
            torch.cuda.synchronize(device)
            tk0 = time.perf_counter()
            t_init_acc += tk0 - ti0
        run_mac_v9_rollout_cuda(
            b_size=b_tot, k_start=0, k_end=k_total, plastic=True, omit_sensory=False, input_mode=im_norm,
            r_hit=stream_dev.r_hit, r_miss=stream_dev.r_miss, r_off=stream_dev.r_off,
            obs_unit=stream_dev.obs_unit, tgt_unit=stream_dev.target_unit, rdy_unit=stream_dev.ready_unit,
            score_mask=score_mask, shuffled_rewards=None, state_bufs=sb, param_bufs=pb,
            chunk_trials=chunk_trials, gpu_profile=gpu_profile,
        )
        if prof_times is not None:
            torch.cuda.synchronize(device)
            t_kern_acc += time.perf_counter() - tk0
        raw_ret = (
            (sb["score_sum"].reshape(k_c, n_reps, n_dev) / ready_cnt_u[None, None, :])
            .reshape(k_c, w_per_cand)
            .detach()
            .cpu()
            .to(torch.float32)
        )
        safe_ret = torch.nan_to_num(raw_ret, nan=-1e6, posinf=-1e6, neginf=-1e6)
        sub_scores.append(safe_ret.reshape(k_c, w_per_cand).mean(dim=-1))

    scores[sorted_idx] = torch.cat(sub_scores, dim=0)
    if prof_times is not None:
        prof_times["init_sec"] = round(t_init_acc, 3)
        prof_times["kernel_sec"] = round(t_kern_acc, 3)
    return scores


def preflight_verify_v9(
    device: torch.device,
    *,
    arm: str = "a",
    world_tag: str = "mirror_a4",
    input_mode: str = "pulse",
    gpu_profile: str = "auto",
    max_d_ticks: int = 256,
    bench_gen: bool = True,
) -> dict[str, Any]:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    arm_n = normalize_v9_arm(arm)
    out_mode = v9_output_flow_mode(arm_n)
    im_norm = v6._normalize_input_mode(input_mode)
    props = torch.cuda.get_device_properties(0 if device.index is None else int(device.index))
    res_prof = _resolve_gpu_profile(gpu_profile, props)
    arm_tag = v9_arm_name(arm_n).upper()

    print(
        f"\n=== PREFLIGHT {arm_tag} ({TOPO_NAME} [{world_tag} | input={im_norm} | out_flow={out_mode} | profile={res_prof}] "
        f"{N_SEND}/K={K_SYN}/16^3 {V9_DIM}D, GPU={props.name}) ===",
        flush=True,
    )

    # 1) Compile all 6 NVRTC kernel variants with 0 B spill assertion
    var_attrs: dict[str, Any] = {}
    for pl_k, dg_k, fr_k in (
        (True, False, False),
        (True, False, True),
        (True, True, False),
        (False, False, False),
        (False, False, True),
        (False, True, False),
    ):
        _, _, ka = _get_v9_kernel(
            plastic=pl_k, collect_diag=dg_k, frozen_fluid=fr_k,
            input_mode=im_norm, output_flow_mode=out_mode, gpu_profile=res_prof, device=device,
        )
        tag = f"pl{int(pl_k)}_dg{int(dg_k)}_fr{int(fr_k)}"
        var_attrs[tag] = ka
        print(
            f"  kernel v9_{arm_n}_{tag} [{ka['profile']}]: bt={ka['block_threads']}, reg_mid={ka['reg_mid']}, regs={ka['num_regs']}, "
            f"shm={ka['shared_bytes']}B (static={ka['static_shm_bytes']}+dyn={ka['dyn_smem_bytes']}), "
            f"spill={ka['local_spill_bytes']}B, blks/SM={ka['active_blks_per_sm']}",
            flush=True,
        )
        if res_prof == "sm120":
            assert int(ka["reg_mid"]) == 1, f"Expected reg_mid=1 on sm120, got {ka}"

    # 2) Build stream + world invariants + direct dual-sign zero/NaN misfire check + high-D decode check
    s_par = v9_ga.build_v9_stream(world_tag, [101, 202, 303, 404], split="dev", era_len=1200, device=device)
    if str(world_tag) == "ep3_a4":
        s_ev_chk = v9_ga.build_v9_stream("ep3_a4", [5201, 5202], split="eval", era_len=1200, device="cpu")
        w_dev = s_par.world_ref
        w_ev = s_ev_chk.world_ref
        for er_d in w_dev.ep_rules:
            assert all(r in v7.DEV_PERMS_4 for r in er_d)
            for c_i in range(4):
                assert er_d[0][c_i] != er_d[1][c_i] and er_d[0][c_i] != er_d[2][c_i] and er_d[1][c_i] != er_d[2][c_i]
        for er_e in w_ev.ep_rules:
            assert all(r in v7.EVAL_PERMS_4 for r in er_e)
            for c_i in range(4):
                assert er_e[0][c_i] != er_e[1][c_i] and er_e[0][c_i] != er_e[2][c_i] and er_e[1][c_i] != er_e[2][c_i]
        # Verify 1-tick entry CTX pulse isolates exclusively canonical context ports 6..11
        inv_pp = torch.argsort(w_dev.port_perm.cpu(), dim=1)
        canon_obs = torch.gather(s_par.obs_unit.cpu(), 2, inv_pp[None, :, :].expand(s_par.total_ticks, 4, P_DIM))
        sig_ctx_only = canon_obs[:, :, 6:12] - w_dev._noise_stream[:, : s_par.total_ticks, 6:12].permute(1, 0, 2)
        is_ctx_tick = s_par.phase_unit.cpu() == v9_ga.PHASE_CTX
        non_ctx_max = float(sig_ctx_only[~is_ctx_tick].abs().max().item())
        assert non_ctx_max < 1e-6, f"Context port leaked outside PHASE_CTX: {non_ctx_max}"
        exp_ctx = torch.stack(
            [
                w_dev._ctx_sig_stream[:, :, 0], -w_dev._ctx_sig_stream[:, :, 0],
                w_dev._ctx_sig_stream[:, :, 1], -w_dev._ctx_sig_stream[:, :, 1],
                w_dev._ctx_sig_stream[:, :, 2], -w_dev._ctx_sig_stream[:, :, 2],
            ],
            dim=-1,
        )
        ctx_err = float((sig_ctx_only - exp_ctx).abs().max().item())
        assert ctx_err < 1e-6, f"Context signal mismatch: {ctx_err}"
        # Verify 60% short-block lengths in [20, 40] + 40% interleaved mixed exam switching
        rdy_cpu = s_par.ready_unit.cpu().numpy()
        for bi in range(4):
            tr_ep_blk = [int(w_dev.ep_tick_np[k, bi]) for k in range(w_dev.split_tick) if rdy_cpu[k, bi]]
            blk_runs, cur_e, cur_l = [], tr_ep_blk[0], 0
            for e_i in tr_ep_blk:
                if e_i == cur_e:
                    cur_l += 1
                else:
                    blk_runs.append((cur_e, cur_l))
                    cur_e, cur_l = e_i, 1
            assert len(blk_runs) >= 6 and all(20 <= l_b <= 40 for _, l_b in blk_runs), blk_runs
            assert set(e for e, _ in blk_runs[:3]) == {0, 1, 2}, blk_runs[:3]
            tr_ep_mix = [int(w_dev.ep_tick_np[k, bi]) for k in range(w_dev.split_tick, s_par.total_ticks) if rdy_cpu[k, bi]]
            assert set(tr_ep_mix) == {0, 1, 2}, set(tr_ep_mix)
            sw_cnt = sum(1 for a_e, b_e in zip(tr_ep_mix[:-1], tr_ep_mix[1:]) if a_e != b_e)
            assert sw_cnt > 50, sw_cnt
        sm_ep_chk = v9_ga.build_v9_score_mask("ep3_a4", s_par.total_ticks, w_dev, device="cpu")
        assert int(sm_ep_chk[: w_dev.split_tick].sum().item()) == 0 and int(sm_ep_chk[w_dev.split_tick :].sum().item()) == (s_par.total_ticks - w_dev.split_tick)
        print("  ep3_a4 invariants (Klein4 disjoint + 1-tick CTX pulse + 60% block[20..40] + 40% mixed) PASS", flush=True)
    b_par, k_par = 4, 40
    obs_par = s_par.obs_unit[:k_par].contiguous()
    tgt_par = s_par.target_unit[:k_par].contiguous()
    rdy_par = s_par.ready_unit[:k_par].contiguous()
    mask_par = v2.build_late_score_mask(k_par, (0, 12, 24, 40), device=device)
    b_seeds = [5111, 5112, 5113, 5114]

    g_high_d = make_v9_init_center()
    g_high_d[0] = math.log(128.0)
    assert int(decode_v9_genome(g_high_d)["d_ticks"].item()) == 128, "D <= 64 cap must be removed!"
    act_chk, valid_chk = decode_dual_sign_action_torch(
        torch.tensor([[0.2, 0.3], [0.2, -0.3], [-0.2, 0.3], [-0.2, -0.3], [0.0, 0.5], [float("nan"), 0.5]])
    )
    assert act_chk[:4].tolist() == [3, 2, 1, 0]
    assert valid_chk[:4].all().item() and (not valid_chk[4].item()) and (not valid_chk[5].item())
    print("  unconstrained D=128 & 2-port dual-sign + zero/NaN misfire check PASS", flush=True)

    # 3) Multi-regime CUDA vs PyTorch parity (`normal`, `strong`, `frozen`, `long40`)
    def _make_regime(cf_list: list[float], io_list: list[tuple[float, float, float]], sig_ov=None, act_ov=None):
        base = make_v9_init_center()
        if sig_ov is not None:
            base[1] = math.log(sig_ov)
        if act_ov is not None:
            base[2] = math.log(act_ov)
        mus = [(0.22, 0.30, 0.70), (0.52, 0.75, 0.28), (0.82, 0.45, 0.55)]
        sigs = [0.16, 0.22, 0.14]
        wmixs = [1.5, 0.8, 1.8]
        offsets7 = [
            (-0.35, -0.30, +3.0, +0.40, +0.35, -0.30, +0.30),
            (+0.05, -0.15, -4.0, -0.45, -0.30, +0.40, -0.25),
            (-0.20, +0.05, +6.0, +0.15, +0.50, -0.15, +0.10),
        ]
        for gi, off_g in enumerate((15, 27, 39)):
            base[off_g : off_g + 3] = torch.tensor([v2._logit(x) for x in mus[gi]], dtype=torch.float32)
            base[off_g + 3] = math.log(sigs[gi])
            base[off_g + 4] = math.log(wmixs[gi])
            for p_i, d_raw in enumerate(offsets7[gi]):
                base[off_g + 5 + p_i] = base[V9_MN_BG7_IDX[p_i]] + float(d_raw)
        out = []
        for ci, (cfv, iov) in enumerate(zip(cf_list, io_list)):
            g = base.clone()
            g[0] = math.log(float([12, 14, 18, 22][ci]))
            cf_shift = float(cfv) - float(g[3].item())
            for ci_idx in (3, 22, 34, 46):
                g[ci_idx] = g[ci_idx] + cf_shift
            g[8], g[9], g[10] = [float(x) for x in iov]
            out.append(g)
        return torch.stack(out, dim=0)

    io_mix = [(25.0, -12.0, -6.0), (20.0, -15.0, 5.0), (35.0, -8.0, -10.0), (18.0, 12.0, -4.0)]
    parity_out: dict[str, Any] = {}
    for rtag, cfl, fr_flag, k_run, sig_ov, act_ov in (
        ("normal", [8.0, -7.0, 10.0, 6.0], False, 1, None, None),
        ("strong", [16.0, -14.0, 20.0, -15.0], False, 1, None, None),
        ("frozen", [8.0, -7.0, 10.0, 6.0], True, 1, None, None),
        ("long40", [8.0, -7.0, 10.0, 6.0], False, k_par, 0.12, 0.85),
    ):
        raw_r = _make_regime(cfl, io_mix, sig_ov=sig_ov, act_ov=act_ov)
        sb_c, pb_c = init_mac_v9_batch(raw_genomes=raw_r, birth_seeds=b_seeds, arm=arm_n, gpu_profile=res_prof, device=device)
        sb_t, pb_t = init_mac_v9_batch(raw_genomes=raw_r, birth_seeds=b_seeds, arm=arm_n, gpu_profile=res_prof, device=device)
        if fr_flag:
            snap = _capture_steady_v9_fields(genome=raw_r[0], stream=s_par, train_seed=0, arm=arm_n, input_mode=im_norm, gpu_profile=res_prof, device=device, k_snap=20)
            for fk in ("grid_p", "grid_vx", "grid_vy", "grid_vz"):
                f_b = snap[fk].to(device)[None, :].expand(b_par, MAC_CELLS)
                sb_c[fk].copy_(f_b)
                sb_t[fk].copy_(f_b)

        rw_c, cm_c, ht_c = torch.zeros((k_run, b_par), device=device), torch.zeros((k_run, b_par), dtype=torch.bool, device=device), torch.zeros((k_run, b_par), dtype=torch.bool, device=device)
        rw_t, cm_t, ht_t = torch.zeros_like(rw_c), torch.zeros_like(cm_c), torch.zeros_like(ht_c)
        da_c, da_t = torch.zeros((b_par, 2), device=device), torch.zeros((b_par, 2), device=device)
        dmw_c, dmw_t = torch.zeros((b_par,), device=device), torch.zeros((b_par,), device=device)

        run_mac_v9_rollout_cuda(
            b_size=b_par, k_start=0, k_end=k_run, plastic=True, omit_sensory=False, frozen_fluid=fr_flag, input_mode=im_norm,
            r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
            obs_unit=obs_par[:k_run], tgt_unit=tgt_par[:k_run], rdy_unit=rdy_par[:k_run], score_mask=mask_par[:k_run],
            shuffled_rewards=None, state_bufs=sb_c, param_bufs=pb_c,
            rec_rew=rw_c, rec_cm=cm_c, rec_ht=ht_c, diag_acc=da_c, diag_max_w=dmw_c,
            chunk_trials=min(4, k_run), gpu_profile=res_prof,
        )
        run_mac_v9_rollout_torch(
            b_size=b_par, k_start=0, k_end=k_run, plastic=True, omit_sensory=False, frozen_fluid=fr_flag, input_mode=im_norm,
            r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
            obs_unit=obs_par[:k_run], tgt_unit=tgt_par[:k_run], rdy_unit=rdy_par[:k_run], score_mask=mask_par[:k_run],
            shuffled_rewards=None, state_bufs=sb_t, param_bufs=pb_t,
            rec_rew=rw_t, rec_cm=cm_t, rec_ht=ht_t, diag_acc=da_t, diag_max_w=dmw_t, quantize_u_s16=True,
        )
        s_hit = int((ht_c ^ ht_t).sum().item())
        s_h = float((sb_c["h"] - sb_t["h"]).abs().max().item())
        s_u = float((sb_c["u"] - sb_t["u"]).abs().max().item())
        s_w = float((sb_c["W_out"] - sb_t["W_out"]).abs().max().item())
        s_vel = max(float((sb_c[vk] - sb_t[vk]).abs().max().item()) for vk in ("vel_x", "vel_y", "vel_z"))
        s_gp = float((sb_c["grid_p"] - sb_t["grid_p"]).abs().max().item())
        s_gv = max(float((sb_c[gk] - sb_t[gk]).abs().max().item()) for gk in ("grid_vx", "grid_vy", "grid_vz"))
        s_qm = float((sb_c["q_mot"] - sb_t["q_mot"]).abs().max().item())
        s_sc = float((sb_c["score_sum"] - sb_t["score_sum"]).abs().max().item())
        tol_h = 3e-4 if rtag == "strong" else 1.5e-4
        assert s_hit == 0 and s_h < tol_h and s_u < 5e-4 and s_w < 2e-4 and s_vel < 2e-4 and s_gp < 5e-4 and s_gv < 2e-4 and s_qm < 5e-4 and s_sc < 1e-5, (
            rtag, s_hit, s_h, s_u, s_w, s_vel, s_gp, s_gv, s_qm, s_sc
        )
        parity_out[rtag] = {"hit": s_hit, "h": s_h, "u": s_u, "w": s_w, "vel": s_vel, "gv": s_gv, "qm": s_qm}
        print(
            f"  parity [{rtag:6s}]: hit={s_hit}, h={s_h:.2e}, u={s_u:.2e}, w={s_w:.2e}, vel={s_vel:.2e}, gv={s_gv:.2e}, qm={s_qm:.2e} PASS",
            flush=True,
        )

    # 4) Outgoing topology stats + exact nuc7==bg7 degeneracy
    raw_top = _make_regime([8.0, -7.0, 10.0, 6.0], io_mix)
    _, pb_top = init_mac_v9_batch(raw_genomes=raw_top, birth_seeds=b_seeds, arm=arm_n, gpu_profile=res_prof, device=device)
    dst_top = pb_top["syn_dst_out"].transpose(1, 2).cpu()  # (U, 784, 8)
    gstats = [compute_outgoing_graph_stats(dst_top[bi]) for bi in range(b_par)]
    m_in_min = min(gs["m_in_min"] for gs in gstats)
    unreach_sum = sum(gs["unreachable_pairs"] for gs in gstats)
    sc_sum = sum(gs["s_to_m_shortcuts"] for gs in gstats)
    assert m_in_min >= 1 and unreach_sum == 0 and sc_sum == 0, gstats
    d_all = np.sqrt(pb_top["syn_d2_u"].cpu().numpy().ravel())
    print(
        f"  topology [{TOPO_NAME}]: m_in_min={m_in_min}, hops min={min(g['sm_hops_min'] for g in gstats)} "
        f"med={np.median([g['sm_hops_med'] for g in gstats]):.1f} max={max(g['sm_hops_max'] for g in gstats)}, "
        f"unreach={unreach_sum}, S->M={sc_sum}, d_med={np.median(d_all):.4f} PASS",
        flush=True,
    )

    c0 = make_v9_init_center()
    _, pb_c0 = init_mac_v9_batch(raw_genomes=c0[None, :], birth_seeds=[5111], arm=arm_n, gpu_profile=res_prof, device=device)
    send_span = float((pb_c0["n_send_p4_b"] - pb_c0["n_send_p4_b"][:, :1, :]).abs().max().item())
    tis_span = float((pb_c0["n_tis_p2_b"] - pb_c0["n_tis_p2_b"][:, :1, :]).abs().max().item())
    assert send_span == 0.0 and tis_span == 0.0, (send_span, tis_span)
    print(f"  nuc7==bg7 spatial uniformity check: send_span={send_span:.1e}, tis_span={tis_span:.1e} PASS", flush=True)

    # 5) Dual (S_16 + S_2) permutation equivariance (strict k=1 + atomic-variance-safe k=40)
    rng_eq = torch.Generator(device="cpu").manual_seed(20261209)
    raw_eq = _make_regime([8.0, -7.0, 10.0, 6.0], io_mix, sig_ov=0.14, act_ov=0.90)
    raw_eq[:, 8] = 60.0
    pp = torch.randperm(P_DIM, generator=rng_eq).to(device)
    ap = torch.tensor([1, 0], dtype=torch.long, device=device)  # explicit motor swap
    mid_idx = torch.arange(N_MID, dtype=torch.long, device=device)
    tis_p = torch.cat([mid_idx, N_MID + ap], dim=0)
    send_p = torch.cat([pp, P_DIM + mid_idx], dim=0)

    sb1_a, pb1_a = init_mac_v9_batch(raw_genomes=raw_eq, birth_seeds=b_seeds, arm=arm_n, gpu_profile=res_prof, device=device)
    sb1_b, pb1_b = permute_mac_v9_state_and_params(sb1_a, pb1_a, port_perm=pp, action_perm=ap)
    rh1_a = torch.zeros((1, b_par), dtype=torch.bool, device=device)
    rh1_b = torch.zeros((1, b_par), dtype=torch.bool, device=device)
    run_mac_v9_rollout_cuda(
        b_size=b_par, k_start=0, k_end=1, plastic=True, omit_sensory=False, input_mode=im_norm,
        r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
        obs_unit=obs_par[:1], tgt_unit=tgt_par[:1], rdy_unit=rdy_par[:1], score_mask=mask_par[:1], shuffled_rewards=None,
        state_bufs=sb1_a, param_bufs=pb1_a, rec_ht=rh1_a, chunk_trials=1, gpu_profile=res_prof,
    )
    run_mac_v9_rollout_cuda(
        b_size=b_par, k_start=0, k_end=1, plastic=True, omit_sensory=False, input_mode=im_norm,
        r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
        obs_unit=obs_par[:1, :, pp].contiguous(), tgt_unit=map_dual_sign_target(tgt_par[:1], ap).contiguous(),
        rdy_unit=rdy_par[:1], score_mask=mask_par[:1], shuffled_rewards=None,
        state_bufs=sb1_b, param_bufs=pb1_b, rec_ht=rh1_b, chunk_trials=1, gpu_profile=res_prof,
    )
    dp1_hit = int((rh1_a ^ rh1_b).sum().item())
    dp1_w = float((sb1_a["W_out"][:, :, send_p] - sb1_b["W_out"]).abs().max().item())
    dp1_u = float((sb1_a["u"][:, tis_p] - sb1_b["u"]).abs().max().item())
    dp1_h = float((sb1_a["h"][:, tis_p] - sb1_b["h"]).abs().max().item())
    assert dp1_hit == 0 and dp1_u < 1e-6 and dp1_h < 1e-6 and dp1_w < 1e-6, (dp1_hit, dp1_u, dp1_h, dp1_w)

    sb_a, pb_a = init_mac_v9_batch(raw_genomes=raw_eq, birth_seeds=b_seeds, arm=arm_n, gpu_profile=res_prof, device=device)
    sb_b, pb_b = permute_mac_v9_state_and_params(sb_a, pb_a, port_perm=pp, action_perm=ap)
    rh_a = torch.zeros((k_par, b_par), dtype=torch.bool, device=device)
    rh_b = torch.zeros((k_par, b_par), dtype=torch.bool, device=device)
    run_mac_v9_rollout_cuda(
        b_size=b_par, k_start=0, k_end=k_par, plastic=True, omit_sensory=False, input_mode=im_norm,
        r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
        obs_unit=obs_par, tgt_unit=tgt_par, rdy_unit=rdy_par, score_mask=mask_par, shuffled_rewards=None,
        state_bufs=sb_a, param_bufs=pb_a, rec_ht=rh_a, chunk_trials=8, gpu_profile=res_prof,
    )
    run_mac_v9_rollout_cuda(
        b_size=b_par, k_start=0, k_end=k_par, plastic=True, omit_sensory=False, input_mode=im_norm,
        r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
        obs_unit=obs_par[:, :, pp].contiguous(), tgt_unit=map_dual_sign_target(tgt_par, ap).contiguous(),
        rdy_unit=rdy_par, score_mask=mask_par, shuffled_rewards=None,
        state_bufs=sb_b, param_bufs=pb_b, rec_ht=rh_b, chunk_trials=8, gpu_profile=res_prof,
    )
    dp_hit = int((rh_a ^ rh_b).sum().item())
    dp_w = float((sb_a["W_out"][:, :, send_p] - sb_b["W_out"]).abs().max().item())
    dp_u = float((sb_a["u"][:, tis_p] - sb_b["u"]).abs().max().item())
    dp_h = float((sb_a["h"][:, tis_p] - sb_b["h"]).abs().max().item())
    dp_g = max(float((sb_a[gk] - sb_b[gk]).abs().max().item()) for gk in ("grid_p", "grid_vx", "grid_vy", "grid_vz", "score_sum"))
    hm_peak = float(sb_a["h_mot"].abs().max().item())
    assert hm_peak > 0.01 and dp_hit == 0 and dp_w < 5e-5 and dp_u < 1e-4 and dp_h < 1e-4 and dp_g < 5e-5, (
        dp_hit, dp_w, dp_u, dp_h, dp_g, hm_peak
    )
    print(
        f"  dual_perm (S_16+S_2 swap): k1_u={dp1_u:.2e} | k40: hit={dp_hit}, w={dp_w:.2e}, u={dp_u:.2e}, h={dp_h:.2e}, grid={dp_g:.2e}, hmot_peak={hm_peak:.3f} PASS",
        flush=True,
    )

    # 6) Strict zero-dark self-ignition + zero-all-forcing null (both preserve W_out identically because g_flow==0)
    raw_dark = _make_regime([12.0, -10.0, 15.0, -9.0], io_mix)
    sb_dk, pb_dk = init_mac_v9_batch(raw_genomes=raw_dark, birth_seeds=b_seeds, arm=arm_n, gpu_profile=res_prof, device=device)
    w0_dk = sb_dk["W_out"].clone()
    rh_dk = torch.zeros((k_par, b_par), dtype=torch.bool, device=device)
    run_mac_v9_rollout_cuda(
        b_size=b_par, k_start=0, k_end=k_par, plastic=True, omit_sensory=True, input_mode=im_norm,
        r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
        obs_unit=obs_par, tgt_unit=tgt_par, rdy_unit=rdy_par, score_mask=mask_par, shuffled_rewards=None,
        state_bufs=sb_dk, param_bufs=pb_dk, rec_ht=rh_dk, chunk_trials=8, gpu_profile=res_prof,
    )
    dk_h = float(sb_dk["h"].abs().max().item())
    dk_u = float(sb_dk["u"].abs().max().item())
    dk_v = max(float(sb_dk[k].abs().max().item()) for k in ("grid_vx", "grid_vy", "grid_vz", "vel_x", "vel_y", "vel_z"))
    dk_e = float(sb_dk["e_out"].abs().max().item())
    dk_w = float((sb_dk["W_out"] - w0_dk).abs().max().item())
    dk_hits = int(rh_dk.sum().item())
    assert dk_h == 0.0 and dk_u == 0.0 and dk_v == 0.0 and dk_e == 0.0 and dk_w == 0.0 and dk_hits == 0, (
        dk_h, dk_u, dk_v, dk_e, dk_w, dk_hits
    )
    print(f"  zero_dark_self_ignition (omit_sensory=True): max|h|={dk_h:.1e}, max|v|={dk_v:.1e}, max|e|={dk_e:.1e}, dW={dk_w:.1e}, hits={dk_hits} PASS", flush=True)

    raw_zf = _zero_v9_forcing_genes(make_v9_init_center()[None, :].repeat(b_par, 1), ("c_f", "c_io_s_pos", "c_io_s_neg", "c_io_m"))
    sb_zf, pb_zf = init_mac_v9_batch(raw_genomes=raw_zf, birth_seeds=b_seeds, arm=arm_n, gpu_profile=res_prof, device=device)
    w0_zf = sb_zf["W_out"].clone()
    run_mac_v9_rollout_cuda(
        b_size=b_par, k_start=0, k_end=k_par, plastic=True, omit_sensory=False, input_mode=im_norm,
        r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
        obs_unit=obs_par, tgt_unit=tgt_par, rdy_unit=rdy_par, score_mask=mask_par, shuffled_rewards=None,
        state_bufs=sb_zf, param_bufs=pb_zf, chunk_trials=8, gpu_profile=res_prof,
    )
    zf_v = max(float(sb_zf[k].abs().max().item()) for k in ("grid_vx", "grid_vy", "grid_vz", "vel_x", "vel_y", "vel_z"))
    zf_w = float((sb_zf["W_out"] - w0_zf).abs().max().item())
    zf_h = float(sb_zf["h"].abs().max().item())
    assert zf_v == 0.0 and zf_w == 0.0 and zf_h > 0.0, (zf_v, zf_w, zf_h)
    print(f"  zero_all_forcing_null: max|v|={zf_v:.1e}, dW={zf_w:.1e} (still-water frozen), live_h={zf_h:.3f} PASS", flush=True)

    # 7) Live 16^3 box flow + drain
    flow_live = measure_live_v9_flow(world_tag=world_tag, genome=c0, arm=arm_n, input_mode=im_norm, gpu_profile=res_prof, device=device)
    assert flow_live["v_front"] > 1e-5 and flow_live["v_mid"] > 1e-5, flow_live
    assert math.isfinite(flow_live["drain_max_h"]) and math.isfinite(flow_live["drain_max_v"])
    print(
        f"  live 16^3 box [{arm_tag}]: v(front/mid/mot)=({flow_live['v_front']:.4f}/{flow_live['v_mid']:.4f}/{flow_live['v_mot']:.4f}), "
        f"curl={flow_live['curl_rms']:.4f}, 40-tick silent max_h={flow_live['drain_max_h']:.1e} PASS",
        flush=True,
    )

    sec_per_gen = None
    if bench_gen:
        rng_b = torch.Generator(device="cpu").manual_seed(4242)
        pop_b = sample_v9_init_population(192, rng=rng_b)
        st_b = v9_ga.build_v9_stream(world_tag, dynamic_dev_seeds(0, 1, 4), split="dev", era_len=1200, device=device)
        sm_b = v9_ga.build_v9_score_mask(world_tag, st_b.total_ticks, st_b.world_ref, device=device)
        c_tr = (
            k9_g4.suggest_g4_chunk_trials(max_d_ticks, total_ticks=st_b.total_ticks)
            if res_prof == "sm120"
            else k9.suggest_v9_chunk_trials(res_prof, max_d_ticks, total_ticks=st_b.total_ticks)
        )
        # Warmup one tiny call before timed bench_gen so first-launch CUDA init noise is excluded
        _, _, _ = _get_v9_kernel(
            plastic=True, collect_diag=False, frozen_fluid=False,
            input_mode=im_norm, output_flow_mode=out_mode, gpu_profile=res_prof, device=device,
        )
        prof_b: dict[str, float] = {}
        torch.cuda.synchronize(device)
        tb0 = time.perf_counter()
        _ = eval_v9_candidates(
            cand_vecs=pop_b, birth_seeds_reps=[6117], stream_dev=st_b, score_mask=sm_b,
            arm=arm_n, chunk_trials=c_tr, max_d_ticks=max_d_ticks, input_mode=im_norm,
            gpu_profile=res_prof, device=device, prof_times=prof_b,
        )
        torch.cuda.synchronize(device)
        sec_per_gen = round(time.perf_counter() - tb0, 2)
        print(
            f"  bench 1-gen (pop=96+96, chunk={c_tr}, maxD={max_d_ticks}): {sec_per_gen:.2f}s/gen "
            f"(init={prof_b.get('init_sec', 0.0):.2f}s, kernel={prof_b.get('kernel_sec', 0.0):.2f}s)",
            flush=True,
        )

    return {
        "arm": arm_n,
        "profile": res_prof,
        "variants": var_attrs,
        "parity": parity_out,
        "zero_dark": {"h": dk_h, "v": dk_v, "e": dk_e, "dW": dk_w, "hits": dk_hits},
        "zero_forcing": {"v": zf_v, "dW": zf_w, "live_h": zf_h},
        "live_flow": flow_live,
        "sec_per_gen": sec_per_gen,
    }


def _apply_v9_shade_selection(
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
):
    n_pop, dim = int(pop.shape[0]), int(pop.shape[1])
    succ_f, impr_f, succ_cr, impr_cr = [], [], [], []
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

    new_phenos = v9_genome_to_phenotype_vec(pop)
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


def train_v9_shade(
    *,
    arm: str = "a",
    world_tag: str = "mirror_a4",
    train_seed: int,
    evo_gens: int = 160,
    n_pop: int = 96,
    n_dev: int = 4,
    chunk_trials: int = 10,
    max_d_ticks: int = 256,
    era_len: int = 1200,
    input_mode: str = "pulse",
    gpu_profile: str = "auto",
    device: torch.device,
    state_out: Path | None = None,
    log_every: int = 2,
) -> tuple[torch.Tensor, dict[str, Any]]:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    arm_n = normalize_v9_arm(arm)
    arm_tag = v9_arm_name(arm_n)
    out_mode = v9_output_flow_mode(arm_n)
    im_norm = v6._normalize_input_mode(input_mode)
    rng = torch.Generator(device="cpu").manual_seed(41_000 + int(train_seed) * 131 + 17)
    t_start = time.perf_counter()

    pop = sample_v9_init_population(n_pop, rng=rng)
    phenos = v9_genome_to_phenotype_vec(pop)

    val_stream = v9_ga.build_v9_stream(world_tag, VAL_DEV_SEEDS, split="dev", era_len=era_len, device=device)
    score_mask = v9_ga.build_v9_score_mask(world_tag, val_stream.total_ticks, val_stream.world_ref, device=device)

    w_seeds_0 = dynamic_dev_seeds(train_seed, 0, n_dev)
    stream_0 = v9_ga.build_v9_stream(world_tag, w_seeds_0, split="dev", era_len=era_len, device=device)
    scores = eval_v9_candidates(
        cand_vecs=pop, birth_seeds_reps=[6_000 + int(train_seed) * 100], stream_dev=stream_0,
        score_mask=score_mask, arm=arm_n, chunk_trials=chunk_trials, max_d_ticks=max_d_ticks,
        input_mode=im_norm, gpu_profile=gpu_profile, device=device,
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

    compat_thresh = 1.25 * math.sqrt(float(V9_DIM) / 20.0)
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
            int(st.get("n_pop", -1)) == n_pop
            and st.get("arm", "") == arm_tag
            and st.get("world_tag") == world_tag
            and st.get("input_mode", "pulse") == im_norm
            and int(st["pop"].shape[1]) == V9_DIM
            and int(st.get("train_seed", -1)) == train_seed
        ):
            pop = st["pop"].clone()
            phenos = v9_genome_to_phenotype_vec(pop)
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
            print(f"\nResumed [{arm_tag} | {world_tag} s{train_seed}] from gen {start_gen - 1}/{evo_gens}", flush=True)

    print(
        f"\n=== {arm_tag.upper()} SHADE [{TOPO_NAME} | out_flow={out_mode} | world={world_tag} | input={im_norm} | "
        f"seed={train_seed}] (gens={evo_gens}, pop={n_pop}, dim={V9_DIM}, N_send={N_SEND}, K={K_SYN}, maxD={max_d_ticks}, gpu={torch.cuda.get_device_name(0)}) ===",
        flush=True,
    )
    print(f"  [{arm_tag} s{train_seed}] gen=  0 | init max={gen0_stats['max']:+.4f} med={gen0_stats['median']:+.4f} center={gen0_stats['center']:+.4f}", flush=True)

    for gen_idx in range(start_gen, int(evo_gens) + 1):
        tg0 = time.perf_counter()
        offspring, f_used, cr_used = v2.generate_shade_offspring_blocks(
            pop=pop, phenos=phenos, species=species, archive=archive, mem_f=mem_f, mem_cr=mem_cr,
            compat_thresh=compat_thresh, rng=rng, block_slices=V9_BLOCKS,
        )
        w_seeds_g = dynamic_dev_seeds(train_seed, gen_idx, n_dev)
        stream_g = v9_ga.build_v9_stream(world_tag, w_seeds_g, split="dev", era_len=era_len, device=device)
        b_seeds_g = [6_000 + int(train_seed) * 100 + gen_idx * 17]
        joint_cands = torch.cat([pop, offspring], dim=0)
        joint_scores = eval_v9_candidates(
            cand_vecs=joint_cands, birth_seeds_reps=b_seeds_g, stream_dev=stream_g,
            score_mask=score_mask, arm=arm_n, chunk_trials=chunk_trials, max_d_ticks=max_d_ticks,
            input_mode=im_norm, gpu_profile=gpu_profile, device=device,
        )
        p_scores = joint_scores[:n_pop]
        o_scores = joint_scores[n_pop:]

        phenos, species, compat_thresh, archive, mem_f, mem_cr, mem_ptr, hof = _apply_v9_shade_selection(
            pop=pop, offspring=offspring, phenos=phenos, ema_scores=ema_scores,
            p_scores=p_scores, o_scores=o_scores, f_used=f_used, cr_used=cr_used,
            archive=archive, mem_f=mem_f, mem_cr=mem_cr, mem_ptr=mem_ptr,
            compat_thresh=compat_thresh, hof=hof, gen_idx=gen_idx, rng=rng, min_sp=6, max_sp=12,
        )
        gen_times.append(time.perf_counter() - tg0)
        species_counts.append(len(species))
        g_best_idx = int(torch.argmax(p_scores).item())
        g_best_sc = float(p_scores[g_best_idx].item())
        dev_trace.append(round(g_best_sc, 4))

        if (gen_idx % log_every == 0) or (gen_idx == evo_gens):
            db = decode_v9_genome(pop[g_best_idx])
            p_abs_max = round(float(pop.abs().max().item()), 3)
            g_entry = {
                "gen": gen_idx,
                "sec_per_gen": round(float(gen_times[-1]), 2),
                "late_dyn": round(g_best_sc, 5),
                "species": len(species),
                "d_ticks": int(db["d_ticks"].item()),
                "sigma_w0": round(float(db["sigma_w0"].item()), 5),
                "a_act": round(float(db["a_act"].item()), 4),
                "c_f": round(float(db["c_f"].item()), 4),
                "lam_u": round(float(db["lam_u"].item()), 5),
                "dt": round(float(db["dt"].item()), 5),
                "mu_visc": round(float(db["mu_visc"].item()), 6),
                "nu": round(float(db["nu"].item()), 4),
                "c_io_s_pos": round(float(db["c_io_s_pos"].item()), 4),
                "c_io_s_neg": round(float(db["c_io_s_neg"].item()), 4),
                "c_io_m": round(float(db["c_io_m"].item()), 4),
                "eta_w": round(float(db["eta_w"].item()), 5),
                "lam_e_tick": round(float(db["lam_e_tick"].item()), 5),
                "lam_w": round(float(db["lam_w"].item()), 5),
                "pop_abs_max": p_abs_max,
            }
            gen_log.append(g_entry)
            print(
                f"  [{arm_tag} s{train_seed}] gen={gen_idx:3d}/{evo_gens} ({gen_times[-1]:.2f}s/gen) | late_dyn={g_best_sc:+.4f} "
                f"| sp={len(species):2d} | D={int(db['d_ticks'].item()):2d} | lu={float(db['lam_u'].item()):.3f} | "
                f"let={float(db['lam_e_tick'].item()):.3f} | cf={float(db['c_f'].item()):+.2f} "
                f"| ioM={float(db['c_io_m'].item()):+.2f} | ew={float(db['eta_w'].item()):.3g} | lw={float(db['lam_w'].item()):.3g} | pmax={p_abs_max:.1f}",
                flush=True,
            )
            if state_out is not None:
                state_out.parent.mkdir(parents=True, exist_ok=True)
                tmp_p = state_out.with_suffix(".tmp")
                torch.save(
                    {
                        "arm": arm_tag, "topo": TOPO_NAME, "output_flow_mode": out_mode,
                        "world_tag": world_tag, "input_mode": im_norm, "train_seed": int(train_seed),
                        "n_pop": int(n_pop), "evo_gens": int(evo_gens), "last_gen": gen_idx,
                        "pop": pop, "ema_scores": ema_scores, "p_scores": p_scores, "species": species,
                        "compat_thresh": compat_thresh, "archive": archive, "mem_f": mem_f, "mem_cr": mem_cr,
                        "mem_ptr": mem_ptr, "hof": hof, "dev_trace": dev_trace, "gen_log": gen_log,
                        "species_counts": species_counts, "gen_times": gen_times, "rng_state": rng.get_state(),
                    },
                    tmp_p,
                )
                os.replace(tmp_p, state_out)

    cand_pool = [pop[sp[0]] for sp in species[:8] if float(ema_scores[sp[0]].item()) > -1e5]
    cand_pool.extend(g for _, g in hof[:8])
    if not cand_pool:
        cand_pool.append(pop[int(torch.argmax(p_scores).item())])
    unique_cands: list[torch.Tensor] = []
    for c in cand_pool:
        if all(float(torch.norm(c - u, p=2).item()) > 1e-4 for u in unique_cands):
            unique_cands.append(c)
    cand_stack = torch.stack(unique_cands, dim=0)
    val_b_seeds = [8_000 + int(train_seed) * 100 + r * 101 for r in range(2)]
    val_scores = eval_v9_candidates(
        cand_vecs=cand_stack, birth_seeds_reps=val_b_seeds, stream_dev=val_stream,
        score_mask=score_mask, arm=arm_n, chunk_trials=chunk_trials, max_d_ticks=max_d_ticks,
        input_mode=im_norm, gpu_profile=gpu_profile, device=device,
    )
    win_idx = int(torch.argmax(val_scores).item())
    selected = cand_stack[win_idx].detach().cpu()
    dec_sel = decode_v9_genome(selected)
    t_end = time.perf_counter()

    return selected, {
        "arm": arm_tag,
        "topo": TOPO_NAME,
        "output_flow_mode": out_mode,
        "world_tag": world_tag,
        "input_mode": im_norm,
        "train_seed": int(train_seed),
        "evo_gens": int(evo_gens),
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


def eval_v9_on_stream(
    *,
    genome: torch.Tensor,
    stream: Any,
    train_seed: int,
    arm: str = "a",
    chunk_trials: int = 10,
    n_reps: int = 4,
    input_mode: str = "pulse",
    gpu_profile: str = "auto",
    device: torch.device,
    plastic: bool = True,
    frozen_fluid: bool = False,
    frozen_fields: dict[str, torch.Tensor] | None = None,
    shuffled_rewards: torch.Tensor | None = None,
    omit_sensory: bool = False,
    omit_cue1: bool = False,
    omit_ctx: bool = False,
) -> tuple[dict[str, Any], list[dict[str, float]], torch.Tensor]:
    im_norm = v6._normalize_input_mode(input_mode)
    n_eval = int(stream.b_unit)
    b_eval = n_eval * n_reps
    k_total = int(stream.total_ticks)
    score_mask = v9_ga.build_v9_score_mask(stream.world_tag, k_total, stream.world_ref, device=device)

    g_batch = genome.to(device=device, dtype=torch.float32)[None, :].expand(b_eval, V9_DIM).contiguous()
    b_seeds = [100_000 + int(train_seed) * 10_000 + r * 1_000 + w_idx for r in range(n_reps) for w_idx in range(n_eval)]
    sb, pb = init_mac_v9_batch(raw_genomes=g_batch, birth_seeds=b_seeds, arm=arm, gpu_profile=gpu_profile, device=device)
    if frozen_fluid and frozen_fields is not None:
        for fk in ("grid_p", "grid_vx", "grid_vy", "grid_vz"):
            sb[fk].copy_(frozen_fields[fk].to(device)[None, :].expand(b_eval, MAC_CELLS))

    eff_obs = stream.obs_unit
    phase_u = getattr(stream, "phase_unit", None)
    if omit_cue1 and phase_u is not None:
        eff_obs = torch.where(phase_u[:, :, None] == PHASE_CUE1, torch.zeros_like(eff_obs), eff_obs)
    if omit_ctx and phase_u is not None:
        eff_obs = torch.where(phase_u[:, :, None] == v9_ga.PHASE_CTX, torch.zeros_like(eff_obs), eff_obs)
    eff_obs = eff_obs.contiguous()

    rec_rew = torch.zeros((k_total, b_eval), dtype=torch.float32, device=device)
    rec_cm = torch.zeros((k_total, b_eval), dtype=torch.bool, device=device)
    rec_ht = torch.zeros((k_total, b_eval), dtype=torch.bool, device=device)

    run_mac_v9_rollout_cuda(
        b_size=b_eval, k_start=0, k_end=k_total, plastic=plastic, omit_sensory=omit_sensory,
        frozen_fluid=frozen_fluid, input_mode=im_norm,
        r_hit=stream.r_hit, r_miss=stream.r_miss, r_off=stream.r_off,
        obs_unit=eff_obs, tgt_unit=stream.target_unit, rdy_unit=stream.ready_unit,
        score_mask=score_mask, shuffled_rewards=shuffled_rewards, state_bufs=sb, param_bufs=pb,
        rec_rew=rec_rew, rec_cm=rec_cm, rec_ht=rec_ht, chunk_trials=chunk_trials, gpu_profile=gpu_profile,
    )

    rows = stream.world_ref.compute_per_world_metrics({"reward": rec_rew, "is_commit": rec_cm, "is_hit": rec_ht})
    b0, b1, b2, b3 = stream.world_ref.era_bounds
    era_l = max(1, b1 - b0)
    tail300 = max(1, era_l // 4)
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
        for m in PROBE_METRICS + extra_ep3:
            if all(m in rows[ri] for ri in rep_idxs):
                row_d[m] = float(np.mean([float(rows[ri][m]) for ri in rep_idxs]))
            elif m == "revisit_first8_acc":
                row_d[m] = float(np.mean([_first8_acc(ri) for ri in rep_idxs]))
            else:
                raise KeyError(f"Metric {m!r} missing")
        e2_late = _masked_acc(max(b2, b3 - 100), b3, rep_idxs)
        l3_300 = float(
            np.mean(
                [
                    _masked_acc(max(b0, b1 - tail300), b1, rep_idxs),
                    _masked_acc(max(b1, b2 - tail300), b2, rep_idxs),
                    _masked_acc(max(b2, b3 - tail300), b3, rep_idxs),
                ]
            )
        )
        row_d["era2_late_acc"] = e2_late
        row_d["late3_mean_acc_300"] = l3_300
        row_d["late3_mean_acc_100"] = float(np.mean([row_d["era0_late_acc"], row_d["era1_late_acc"], e2_late]))
        per_world.append(row_d)

    ready_per_world = max(1.0, float(stream.ready_unit.to(torch.float32).sum().item()) / float(n_eval))
    dead_motor = float(sb["dead_cnt"].mean().item()) / ready_per_world
    summary = {m: _summarize_vector([pw[m] for pw in per_world]) for m in (PROBE_METRICS + extra_ep3 + ("era2_late_acc", "late3_mean_acc_300", "late3_mean_acc_100"))}
    summary["dead_motor_frac"] = round(dead_motor, 5)
    return summary, per_world, rec_rew


def evaluate_v9_runs(
    *,
    arm: str = "a",
    world_tag: str = "mirror_a4",
    optimizer: str = "ga",
    runs_dir: Path,
    out_json: Path,
    chunk_trials: int = 10,
    eval_reps: int = 4,
    eval_seeds: list[int] | None = None,
    input_mode: str = "pulse",
    gpu_profile: str = "auto",
    device: torch.device,
) -> dict[str, Any]:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    t0 = time.perf_counter()
    arm_n = normalize_v9_arm(arm)
    arm_tag = v9_arm_name(arm_n)
    out_mode = v9_output_flow_mode(arm_n)
    im_norm = v6._normalize_input_mode(input_mode)
    im_suf = "" if im_norm == "clamped" else f"_{im_norm}"
    opt_n = str(optimizer).strip().lower()
    opt_suf = "" if opt_n == "shade" else f"_{opt_n}"

    if eval_seeds is None:
        found: list[int] = []
        for p in runs_dir.glob(f"{arm_tag}_{world_tag}{im_suf}{opt_suf}_s*.pt"):
            m = re.fullmatch(rf"{re.escape(arm_tag)}_{re.escape(world_tag)}{re.escape(im_suf)}{re.escape(opt_suf)}_s(\d+)", p.stem)
            if m:
                found.append(int(m.group(1)))
        seeds_list = sorted(found) if found else [0]
    else:
        seeds_list = [int(x) for x in eval_seeds]

    eval_1200 = v9_ga.build_v9_stream(world_tag, EVAL_WORLD_SEEDS, split="eval", era_len=1200, device=device)
    eval_2400 = v9_ga.build_v9_stream(world_tag, EVAL_WORLD_SEEDS, split="eval", era_len=2400, device=device)
    per_seed_res: dict[str, Any] = {}
    pw12_by_seed, pw24_by_seed = [], []
    evo_gens_obs = 160
    primary_m = "mix_exam_acc" if str(world_tag) == "ep3_a4" else "late3_mean_acc_300"

    for s in seeds_list:
        ck_path = runs_dir / f"{arm_tag}_{world_tag}{im_suf}{opt_suf}_s{s}.pt"
        if not ck_path.is_file():
            raise FileNotFoundError(f"Missing trained V9 checkpoint: {ck_path}")
        tr_data = torch.load(ck_path, map_location="cpu", weights_only=False)
        g_champ = tr_data["genome"].clone()
        decode_v9_genome(g_champ)
        tlog = tr_data["tlog"]
        evo_gens_obs = int(tlog.get("evo_gens", evo_gens_obs))

        print(f"\n=== EVALUATING [{arm_tag} | opt={opt_n} | out_flow={out_mode} | world={world_tag} | input={im_norm} | seed={s}] ===", flush=True)
        ev12, pw12, rew12 = eval_v9_on_stream(genome=g_champ, stream=eval_1200, train_seed=s, arm=arm_n, chunk_trials=chunk_trials, n_reps=eval_reps, input_mode=im_norm, gpu_profile=gpu_profile, device=device, plastic=True)
        ev24, pw24, _ = eval_v9_on_stream(genome=g_champ, stream=eval_2400, train_seed=s, arm=arm_n, chunk_trials=chunk_trials, n_reps=eval_reps, input_mode=im_norm, gpu_profile=gpu_profile, device=device, plastic=True)
        np12, _, _ = eval_v9_on_stream(genome=g_champ, stream=eval_1200, train_seed=s, arm=arm_n, chunk_trials=chunk_trials, n_reps=2, input_mode=im_norm, gpu_profile=gpu_profile, device=device, plastic=False)

        perm_gen = torch.Generator(device="cpu").manual_seed(800_000 + s)
        n_eval = int(eval_1200.b_unit)
        shuf_r = rew12[:, : 2 * n_eval].clone()
        for wi in range(n_eval):
            rdy_idx = torch.nonzero(eval_1200.ready_unit[:, wi], as_tuple=False).squeeze(-1)
            if rdy_idx.numel() > 1:
                for rep in range(2):
                    col = rep * n_eval + wi
                    p_r = torch.randperm(rdy_idx.numel(), generator=perm_gen).to(device)
                    shuf_r[rdy_idx, col] = shuf_r[rdy_idx[p_r], col]
        shuf12, _, _ = eval_v9_on_stream(genome=g_champ, stream=eval_1200, train_seed=s, arm=arm_n, chunk_trials=chunk_trials, n_reps=2, input_mode=im_norm, gpu_profile=gpu_profile, device=device, plastic=True, shuffled_rewards=shuf_r)
        osens12, _, _ = eval_v9_on_stream(genome=g_champ, stream=eval_1200, train_seed=s, arm=arm_n, chunk_trials=chunk_trials, n_reps=2, input_mode=im_norm, gpu_profile=gpu_profile, device=device, plastic=True, omit_sensory=True)
        flow_diag = measure_live_v9_flow(world_tag=world_tag, genome=g_champ, arm=arm_n, input_mode=im_norm, gpu_profile=gpu_profile, device=device)

        mech_ab: dict[str, Any] = {}
        for ktag, key_names in (
            ("zero_all_forcing_1200", ("c_f", "c_io_s_pos", "c_io_s_neg", "c_io_m")),
            ("zero_io_only_1200", ("c_io_s_pos", "c_io_s_neg", "c_io_m")),
            ("zero_mid_force_only_1200", ("c_f",)),
        ):
            g_z = _zero_v9_forcing_genes(g_champ, key_names)
            zk12, pw_zk12, _ = eval_v9_on_stream(genome=g_z, stream=eval_1200, train_seed=s, arm=arm_n, chunk_trials=chunk_trials, n_reps=eval_reps, input_mode=im_norm, gpu_profile=gpu_profile, device=device, plastic=True)
            mech_ab[ktag] = {
                "summary": zk12,
                "delta_vs_full": _paired_comparison([pw[primary_m] for pw in pw_zk12], [pw[primary_m] for pw in pw12]),
            }

        steady_fields = _capture_steady_v9_fields(genome=g_champ, stream=eval_1200, train_seed=s, arm=arm_n, input_mode=im_norm, gpu_profile=gpu_profile, device=device)
        frz12, pw_frz12, _ = eval_v9_on_stream(
            genome=g_champ, stream=eval_1200, train_seed=s, arm=arm_n, chunk_trials=chunk_trials, n_reps=eval_reps,
            input_mode=im_norm, gpu_profile=gpu_profile, device=device, plastic=True, frozen_fluid=True, frozen_fields=steady_fields,
        )
        mech_ab["frozen_fluid_1200"] = {
            "summary": frz12,
            "delta_vs_full": _paired_comparison([pw[primary_m] for pw in pw_frz12], [pw[primary_m] for pw in pw12]),
        }
        if world_tag in ("mirror_a4", "ep3_a4"):
            oc1_12, pw_oc1_12, _ = eval_v9_on_stream(
                genome=g_champ, stream=eval_1200, train_seed=s, arm=arm_n, chunk_trials=chunk_trials, n_reps=eval_reps,
                input_mode=im_norm, gpu_profile=gpu_profile, device=device, plastic=True, omit_cue1=True,
            )
            mech_ab["omit_cue1_1200"] = {
                "summary": oc1_12,
                "delta_vs_full": _paired_comparison([pw[primary_m] for pw in pw_oc1_12], [pw[primary_m] for pw in pw12]),
            }
        if world_tag == "ep3_a4":
            octx_12, pw_octx_12, _ = eval_v9_on_stream(
                genome=g_champ, stream=eval_1200, train_seed=s, arm=arm_n, chunk_trials=chunk_trials, n_reps=eval_reps,
                input_mode=im_norm, gpu_profile=gpu_profile, device=device, plastic=True, omit_ctx=True,
            )
            mech_ab["omit_ctx_1200"] = {
                "summary": octx_12,
                "delta_vs_full": _paired_comparison([pw[primary_m] for pw in pw_octx_12], [pw[primary_m] for pw in pw12]),
            }

        per_seed_res[str(s)] = {
            "train_log": tlog,
            "raw_genome": [round(float(x), 6) for x in g_champ.tolist()],
            "decoded_genome": format_decoded_v9_genome(g_champ),
            "eval_1200": ev12,
            "eval_2400": ev24,
            "causal_controls_1200_reps2": {"no_plasticity": np12, "shuffled_reward": shuf12, "omit_sensory": osens12},
            "mechanism_ablations_1200_reps4": mech_ab,
            "live_flow_diag": flow_diag,
        }
        pw12_by_seed.append(pw12)
        pw24_by_seed.append(pw24)
        extra_str = f" | frz={mech_ab['frozen_fluid_1200']['delta_vs_full']['diff_mean']:+.4f}"
        if "omit_cue1_1200" in mech_ab:
            extra_str += f" | omitC1={mech_ab['omit_cue1_1200']['delta_vs_full']['diff_mean']:+.4f}"
        if "omit_ctx_1200" in mech_ab:
            extra_str += f" | omitCtx={mech_ab['omit_ctx_1200']['delta_vs_full']['diff_mean']:+.4f}"
        if world_tag == "ep3_a4":
            print(
                f"  [{arm_tag} s{s}] MIX-1200={ev12['mix_exam_acc']['mean']:.4f} "
                f"(ep={ev12['ep0_mix_acc']['mean']:.3f}/{ev12['ep1_mix_acc']['mean']:.3f}/{ev12['ep2_mix_acc']['mean']:.3f}, "
                f"minEp={ev12['mix_exam_min_ep_acc']['mean']:.3f}, sw={ev12['ep_switch_acc']['mean']:.3f}) | "
                f"MIX-2400={ev24['mix_exam_acc']['mean']:.4f} | omitSens={osens12['mix_exam_acc']['mean']:.4f} | "
                f"noPlast={np12['mix_exam_acc']['mean']:.4f}{extra_str}",
                flush=True,
            )
        else:
            print(
                f"  [{arm_tag} s{s}] EVAL-1200={ev12['late3_mean_acc_300']['mean']:.4f} | EVAL-2400={ev24['late3_mean_acc_300']['mean']:.4f} "
                f"| omitSens={osens12['late3_mean_acc_300']['mean']:.4f} | noPlast={np12['late3_mean_acc_300']['mean']:.4f}{extra_str}",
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
            "arm_name": arm_tag,
            "optimizer": opt_n,
            "output_flow_mode": out_mode,
            "topo": TOPO_NAME,
            "world_tag": world_tag,
            "input_mode": im_norm,
            "dim": V9_DIM,
            "n_send": N_SEND,
            "n_mid": N_MID,
            "a_ports": A_PORTS,
            "k_syn": K_SYN,
            "mac_n": MAC_N,
            "evo_gens": evo_gens_obs,
            "seeds": seeds_list,
            "eval_gpu": torch.cuda.get_device_name(0),
        },
        "per_seed": per_seed_res,
        "seed_stats_1200": seed_stats_12,
        "seed_stats_2400": seed_stats_24,
        "world_agg_1200": {m: _summarize_vector(v) for m, v in agg_pw_12.items()},
        "world_agg_2400": {m: _summarize_vector(v) for m, v in agg_pw_24.items()},
        "eval_wall_sec": round(time.perf_counter() - t0, 2),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp_j = out_json.with_suffix(".tmp")
    tmp_j.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_j, out_json)
    print(f"\nSaved {arm_tag} results to {out_json} (eval_wall={payload['eval_wall_sec']:.1f}s)", flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, required=True, choices=["preflight", "train", "eval"])
    parser.add_argument("--arm", type=str, default="a", choices=list(ALL_ARMS))
    parser.add_argument("--world", type=str, default="ep3_a4", choices=list(ALL_WORLDS))
    parser.add_argument("--optimizer", type=str, default="ga", choices=list(ALL_OPTIMIZERS))
    parser.add_argument("--input-mode", type=str, default="pulse", choices=list(v6.ALL_INPUT_MODES))
    parser.add_argument("--gpu-profile", type=str, default="auto", choices=list(ALL_GPU_PROFILES))
    parser.add_argument("--train-seed", type=int, default=0)
    parser.add_argument("--evo-gens", type=int, default=160)
    parser.add_argument("--n-pop", type=int, default=96)
    parser.add_argument("--n-dev", type=int, default=4)
    parser.add_argument("--era-len", type=int, default=1200)
    parser.add_argument("--max-d-ticks", type=int, default=256)
    parser.add_argument("--eval-reps", type=int, default=4)
    parser.add_argument("--eval-seeds", type=str, default="auto")
    parser.add_argument("--chunk-trials", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=2)
    parser.add_argument("--no-bench", action="store_true")
    parser.add_argument("--runs-dir", type=str, default=str(DATA_DIR / "v9_runs"))
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA device required"
    arm_n = normalize_v9_arm(args.arm)
    arm_tag = v9_arm_name(arm_n)
    out_mode = v9_output_flow_mode(arm_n)
    im_norm = v6._normalize_input_mode(args.input_mode)
    im_suf = "" if im_norm == "clamped" else f"_{im_norm}"
    opt_n = str(args.optimizer).strip().lower()
    opt_suf = "" if opt_n == "shade" else f"_{opt_n}"
    props = torch.cuda.get_device_properties(0 if device.index is None else int(device.index))
    res_prof = _resolve_gpu_profile(args.gpu_profile, props)

    if args.mode == "preflight":
        preflight_verify_v9(
            device, arm=arm_n, world_tag=args.world, input_mode=im_norm, gpu_profile=res_prof,
            max_d_ticks=args.max_d_ticks, bench_gen=not args.no_bench,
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
    if args.mode == "train":
        runs_dir = Path(args.runs_dir)
        runs_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = runs_dir / f"{arm_tag}_{args.world}{im_suf}{opt_suf}_s{args.train_seed}.pt"
        state_path = runs_dir / f"{arm_tag}_{args.world}{im_suf}{opt_suf}_s{args.train_seed}_gen{args.evo_gens}_state.pt"
        if opt_n == "ga":
            g_champ, tlog = v9_ga.train_v9_ga(
                arm=arm_n, arm_tag=arm_tag, out_mode=out_mode, topo_name=TOPO_NAME,
                world_tag=args.world, train_seed=args.train_seed, evo_gens=args.evo_gens,
                n_pop=args.n_pop, n_dev=args.n_dev, chunk_trials=eff_chunk, max_d_ticks=args.max_d_ticks,
                era_len=args.era_len, input_mode=im_norm, gpu_profile=res_prof, device=device,
                state_out=state_path, log_every=args.log_every,
                val_dev_seeds=VAL_DEV_SEEDS, dynamic_dev_seeds_fn=dynamic_dev_seeds,
                sample_init_pop_fn=sample_v9_init_population, make_init_std_fn=make_v9_init_std,
                block_slices=V9_BLOCKS, decode_genome_fn=decode_v9_genome, eval_candidates_fn=eval_v9_candidates,
            )
        else:
            g_champ, tlog = train_v9_shade(
                arm=arm_n, world_tag=args.world, train_seed=args.train_seed, evo_gens=args.evo_gens,
                n_pop=args.n_pop, n_dev=args.n_dev, chunk_trials=eff_chunk, max_d_ticks=args.max_d_ticks,
                era_len=args.era_len, input_mode=im_norm, gpu_profile=res_prof, device=device,
                state_out=state_path, log_every=args.log_every,
            )
        tmp_c = ckpt_path.with_suffix(".tmp")
        torch.save(
            {
                "arm": arm_tag, "optimizer": opt_n, "topo": TOPO_NAME, "output_flow_mode": out_mode,
                "world_tag": args.world, "input_mode": im_norm, "train_seed": int(args.train_seed),
                "genome": g_champ, "tlog": tlog,
            },
            tmp_c,
        )
        os.replace(tmp_c, ckpt_path)
        print(f"Saved {arm_tag} checkpoint to {ckpt_path}", flush=True)
        return

    if args.mode == "eval":
        out_j = Path(args.out_json) if args.out_json else (Path(args.runs_dir) / f"ns_mac_{arm_tag}_{args.world}{im_suf}{opt_suf}_results.json")
        es_arg = str(args.eval_seeds).strip()
        eval_seeds_parsed = None if es_arg.lower() == "auto" else [int(x.strip()) for x in es_arg.split(",") if x.strip()]
        evaluate_v9_runs(
            arm=arm_n, world_tag=args.world, optimizer=opt_n, runs_dir=Path(args.runs_dir), out_json=out_j,
            chunk_trials=eff_chunk, eval_reps=args.eval_reps, eval_seeds=eval_seeds_parsed,
            input_mode=im_norm, gpu_profile=res_prof, device=device,
        )
        return


if __name__ == "__main__":
    main()
