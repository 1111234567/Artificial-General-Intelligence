"""V5 High-Density Local Closed-Box [0, 1]^3 MAC Navier-Stokes (`mac_v5_box768`, 25D).

Pure single-factor topological scale + locality refinement on top of `mac_v4_box`:
  - `N_MID = 768`, `K_SYN = 8`, `MAC_N = 8` (`8x8x8 = 512` closed-box staggered grid).
  - Pure Euclidean [0, 1]^3 `K_SYN = 8` neighborhood (ONLY self-loop masked; NO `S->M` ban patch;
    naturally yields 0 sensory->motor shortcuts and 100% reachability in ~9.7 hops).
  - Identical closed-loop 25D unbounded genome & 6-wall MAC Navier-Stokes physics as `mac_ns_v4_box.py`;
    only `make_v5_init_center()` updates initial centers (`d_ticks=24.0`, `l_syn=0.18`).
  - Zero-approximation hardware-tuned NVRTC CUDA kernels targeting >=+50% speedup on BOTH
    RTX 4060 Ti (`sm_89`) and Colab Tesla T4 (`sm_75`), with pure FP32 precision (`allow_tf32 = False`).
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
import re
import sys
import tempfile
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
from experiments.genomic_agent import mac_ns_v4_box as v4  # noqa: E402
from experiments.genomic_agent.highres_fluid_genetics import (  # noqa: E402
    PROBE_METRICS,
    VAL_DEV_SEEDS,
    build_dynamic_dev_stream,
    dynamic_dev_seeds,
)
from experiments.genomic_agent.highres_fluid_kernel import (  # noqa: E402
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
V5_DIM: int = 25
V5_BLOCKS: tuple[slice, slice, slice] = v4.V4_BLOCKS
V5_NAME: str = "mac_v5_box768"

N_MID_V5: int = 768
K_SYN_V5: int = 8
MAX_MID_V5: int = 768
MAX_TIS_V5: int = 772
MAX_SRC_V5: int = 788
MAX_P: int = 16
MAX_A: int = 4

# Reused identical 25D genome decoder / phenotype projection / formatter from V4
decode_v5_genome = v4.decode_v4_genome
v5_genome_to_phenotype_vec = v4.v4_genome_to_phenotype_vec
format_decoded_v5_genome = v4.format_decoded_v4_genome

ALL_V5_LAYOUTS: tuple[str, ...] = (
    "v5_naive",
    "t256_l2_3blk_x0",
    "t256_l2_sell32_3blk",
    "t256_regce_sell32",
    "t256_regw_sell32",
)

# Locked empirically by bench-ab on RTX 4060 Ti (sm_89), Pro 6000 (sm_120), and T4 (sm_75)
_DEFAULT_ARCH_LAYOUT: dict[tuple[int, int], str] = {
    (8, 9): "t256_regce_sell32",
    (12, 0): "t256_l2_sell32_3blk",
    (7, 5): "t256_regw_sell32",
}

_V5_KERNEL_CACHE: dict[tuple[Any, ...], tuple[ctypes.CDLL, ctypes.c_void_p, dict[str, int]]] = {}
_BOX768_GEOM_CACHE: OrderedDict[
    tuple[int, int, int, int, int],
    tuple[
        torch.Tensor,  # pos_mid_1 (N_mid, 3)
        torch.Tensor,  # zw_1 (N_tis, K_SYN_V5)
        torch.Tensor,  # syn_nb_1_i16 (N_tis, K_SYN_V5)
        torch.Tensor,  # syn_d2_1 (N_tis, K_SYN_V5)
        torch.Tensor,  # syn_u_1 (N_tis, K_SYN_V5, 3)
        int,           # s_to_m_shortcuts
    ],
] = OrderedDict()
MAX_BOX768_GEOM_CACHE: int = 256


# ---------------------------------------------------------------------------
# V5 Initial Center (only d_ticks=24 & l_syn=0.18 shifted to match 768/K=8)
# ---------------------------------------------------------------------------

def make_v5_init_center() -> torch.Tensor:
    out = v4.make_v4_init_center()
    out[0] = math.log(24.0)   # d_ticks: match ~9.7 hops in 768/K=8 graph (unbounded)
    out[6] = math.log(0.18)   # l_syn: match r_mean=0.110 neighborhood radius (unbounded)
    assert out.numel() == V5_DIM
    return out


# ---------------------------------------------------------------------------
# Pure Euclidean [0, 1]^3 K_SYN = 8 Synaptic Geometry & Coalesced Packing
# ---------------------------------------------------------------------------

def _build_box768_syn_geometry(
    *,
    pos_s_u: torch.Tensor,    # (U, P, 3)
    pos_mid_u: torch.Tensor,  # (U, N_mid, 3)
    pos_m_u: torch.Tensor,    # (U, A, 3)
    port_dim: int,
    n_mid: int,
    action_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build directed `K_SYN = 8` neighborhood table using pure Euclidean [0, 1]^3 distance."""
    u_cnt = int(pos_mid_u.shape[0])
    n_tis = n_mid + action_dim
    dev = pos_mid_u.device

    pos_tis_u = torch.cat([pos_mid_u, pos_m_u], dim=1)  # (U, N_tis, 3)
    pos_src_u = torch.cat([pos_s_u, pos_tis_u], dim=1)  # (U, N_src, 3)

    d_ts = pos_tis_u[:, :, None, :] - pos_src_u[:, None, :, :]  # Pure Euclidean in [0, 1]^3
    d2_ts = (d_ts * d_ts).sum(dim=-1)
    ti = torch.arange(n_tis, dtype=torch.long, device=dev)
    d2_ts[:, ti, port_dim + ti] = float("inf")
    syn_d2_u, syn_nb_raw = torch.topk(d2_ts, K_SYN_V5, dim=-1, largest=False, sorted=True)

    u_idx_3 = torch.arange(u_cnt, dtype=torch.long, device=dev)[:, None, None]
    d_ji_u = d_ts[u_idx_3, ti[None, :, None], syn_nb_raw]
    inv_d_ji_u = torch.where(syn_d2_u > 1e-12, torch.rsqrt(syn_d2_u.clamp_min(1e-12)), 0.0)
    syn_u_u = (d_ji_u * inv_d_ji_u[..., None]).contiguous()
    syn_nb_u = syn_nb_raw.to(torch.int16).contiguous()
    return syn_nb_u, syn_d2_u.contiguous(), syn_u_u


def _build_p2g_csr_tables(pos_tis_u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build per-geometry static cell->neuron CSR gather tables for zero-atomic P2G."""
    u_len, n_tis, _ = pos_tis_u.shape
    dev = pos_tis_u.device
    px_t, py_t, pz_t = pos_tis_u[..., 0], pos_tis_u[..., 1], pos_tis_u[..., 2]
    sx_p = torch.clamp(px_t * 8.0 - 0.5, 0.0, 7.0)
    sy_p = torch.clamp(py_t * 8.0 - 0.5, 0.0, 7.0)
    sz_p = torch.clamp(pz_t * 8.0 - 0.5, 0.0, 7.0)
    i0_p = torch.clamp(torch.floor(sx_p).to(torch.long), 0, 6); tx_p = sx_p - i0_p.to(torch.float32); i1_p = i0_p + 1
    j0_p = torch.clamp(torch.floor(sy_p).to(torch.long), 0, 6); ty_p = sy_p - j0_p.to(torch.float32); j1_p = j0_p + 1
    k0_p = torch.clamp(torch.floor(sz_p).to(torch.long), 0, 6); tz_p = sz_p - k0_p.to(torch.float32); k1_p = k0_p + 1
    wx0_p, wy0_p, wz0_p = 1.0 - tx_p, 1.0 - ty_p, 1.0 - tz_p

    cells = torch.stack(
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
    ).reshape(u_len, n_tis * 8)
    weights = torch.stack(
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
    ).reshape(u_len, n_tis * 8)

    nids = torch.arange(n_tis, dtype=torch.long, device=dev)[None, :, None].expand(u_len, n_tis, 8).reshape(u_len, n_tis * 8)
    sort_key = cells * 1024 + nids
    order = torch.argsort(sort_key, dim=-1)
    cells_s = torch.gather(cells, 1, order)
    csr_n_u = torch.gather(nids, 1, order).to(torch.int16).contiguous()
    csr_w_u = torch.gather(weights, 1, order).to(torch.float32).contiguous()

    csr_off_u = torch.zeros((u_len, MAC_CELLS + 1), dtype=torch.int16, device=dev)
    for ui in range(u_len):
        cnt = torch.bincount(cells_s[ui], minlength=MAC_CELLS)
        csr_off_u[ui, 1:] = torch.cumsum(cnt, dim=0).to(torch.int16)
    return csr_off_u.contiguous(), csr_n_u, csr_w_u


def _build_p2g_sell32_tables(
    csr_off_u: torch.Tensor,
    csr_n_u: torch.Tensor,
    csr_w_u: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Pack degree-sorted paired SELL-32 P2G gather tables (`(U, 544)` meta, `(U, stride)` n/w)."""
    dev = csr_off_u.device
    u_len = int(csr_off_u.shape[0])
    off_np = csr_off_u.detach().cpu().numpy()
    n_np = csr_n_u.detach().cpu().numpy()
    w_np = csr_w_u.detach().cpu().numpy()

    raw_slices: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    max_entries = 0
    for u in range(u_len):
        deg = off_np[u, 1:] - off_np[u, :-1]
        order = np.argsort(-deg, kind="stable").astype(np.int16)
        s_offs = np.zeros(16, dtype=np.int16)
        s_lens = np.zeros(16, dtype=np.int16)
        cur = 0
        for s in range(16):
            ml = int(deg[order[s * 32 : (s + 1) * 32]].max())
            s_offs[s] = cur // 32
            s_lens[s] = ml
            cur += ml * 32
        max_entries = max(max_entries, cur)
        raw_slices.append((order, s_offs, s_lens))

    sell_stride = max(32, ((max_entries + 31) // 32) * 32)
    meta_np = np.zeros((u_len, 544), dtype=np.int16)
    sn_np = np.zeros((u_len, sell_stride), dtype=np.int16)
    sw_np = np.zeros((u_len, sell_stride), dtype=np.float32)
    for u in range(u_len):
        order, s_offs, s_lens = raw_slices[u]
        meta_np[u, :512] = order
        meta_np[u, 512:528] = s_offs
        meta_np[u, 528:544] = s_lens
        for s in range(16):
            base = int(s_offs[s]) * 32
            for lane in range(32):
                c = int(order[s * 32 + lane])
                e0, e1 = int(off_np[u, c]), int(off_np[u, c + 1])
                for e in range(e1 - e0):
                    sn_np[u, base + e * 32 + lane] = n_np[u, e0 + e]
                    sw_np[u, base + e * 32 + lane] = w_np[u, e0 + e]

    return (
        torch.from_numpy(meta_np).to(dev).contiguous(),
        torch.from_numpy(sn_np).to(dev).contiguous(),
        torch.from_numpy(sw_np).to(dev).contiguous(),
        int(sell_stride),
    )


def _build_g2p_precomp_f4(pos_tis_u: torch.Tensor) -> torch.Tensor:
    """Precompute packed `(tx_c, ty_c, tz_c, bitcast(ijk))` float4 G2P interpolation table."""
    dev = pos_tis_u.device
    pos_np = pos_tis_u.detach().cpu().numpy().astype(np.float32)
    sx = np.clip(pos_np[..., 0] * 8.0 - 0.5, 0.0, 7.0)
    sy = np.clip(pos_np[..., 1] * 8.0 - 0.5, 0.0, 7.0)
    sz = np.clip(pos_np[..., 2] * 8.0 - 0.5, 0.0, 7.0)
    ic = np.minimum(6, sx.astype(np.int32))
    jc = np.minimum(6, sy.astype(np.int32))
    kc = np.minimum(6, sz.astype(np.int32))
    i_f = np.floor(sx + 0.5).astype(np.int32)
    j_f = np.floor(sy + 0.5).astype(np.int32)
    k_f = np.floor(sz + 0.5).astype(np.int32)
    pk = (ic | (jc << 3) | (kc << 6) | (i_f << 9) | (j_f << 13) | (k_f << 17)).astype(np.int32)
    f4_np = np.stack(
        [
            (sx - ic).astype(np.float32),
            (sy - jc).astype(np.float32),
            (sz - kc).astype(np.float32),
            pk.view(np.float32),
        ],
        axis=-1,
    )
    return torch.from_numpy(f4_np).to(dev).contiguous()


def pack_v5_coalesced_buffers(sb: dict[str, Any], pb: dict[str, Any]) -> None:
    """Pack `(B, K=8, 772)` tensors + static CSR/SELL-32 P2G + precomp G2P tables."""
    n_mid = int(pb["n_mid"])
    p_dim = int(pb["port_dim"])
    assert n_mid == N_MID_V5

    ux_s16 = v2._to_s16_unit(pb["syn_ux_uT"])
    uy_s16 = v2._to_s16_unit(pb["syn_uy_uT"])
    uz_s16 = v2._to_s16_unit(pb["syn_uz_uT"])
    nb_s16 = pb["syn_nb_uT"].to(torch.int16)
    u4_uT = torch.stack([ux_s16, uy_s16, uz_s16, nb_s16], dim=-1)  # (U, 8, 772, 4)

    pb["syn_u4_mL"] = u4_uT[:, :, :n_mid, :].contiguous()                         # (U, 8, 768, 4)
    pb["syn_u4_aL"] = u4_uT[:, :, n_mid:, :].permute(0, 2, 1, 3).contiguous()     # (U, 4, 8, 4)

    k_mL = pb["k_syn_hat_T"][:, :, :n_mid].contiguous()                           # (B, 8, 768)
    pb["k_mL"] = k_mL
    pb["k_syn_aL"] = pb["k_syn_hat_T"][:, :, n_mid:].permute(0, 2, 1).contiguous()  # (B, 4, 8)

    pos_tis_u = pb["pos_src_u"][:, p_dim:, :]
    pb["p2g_csr_off_u"], pb["p2g_csr_n_u"], pb["p2g_csr_w_u"] = _build_p2g_csr_tables(pos_tis_u)
    (
        pb["p2g_sell_meta_u"],
        pb["p2g_sell_n_u"],
        pb["p2g_sell_w_u"],
        pb["p2g_sell_stride"],
    ) = _build_p2g_sell32_tables(pb["p2g_csr_off_u"], pb["p2g_csr_n_u"], pb["p2g_csr_w_u"])
    pb["g2p_f4_u"] = _build_g2p_precomp_f4(pos_tis_u)

    w_mL = sb["W_T"][:, :, :n_mid].contiguous()                                   # (B, 8, 768)
    sb["W_mL"] = w_mL
    sb["W_aL"] = sb["W_T"][:, :, n_mid:].permute(0, 2, 1).contiguous()            # (B, 4, 8)
    sb["wk_mL"] = torch.stack([w_mL, k_mL], dim=-1).contiguous()                  # (B, 8, 768, 2)

    sb["ce_mL"] = sb["ce_mat_T"][:, :, :n_mid, :].contiguous()                    # (B, 8, 768, 2)
    sb["ce_aL"] = sb["ce_mat_T"][:, :, n_mid:, :].permute(0, 2, 1, 3).contiguous()  # (B, 4, 8, 2)
    sb["_last_w_layout"] = "split"


def sync_v5_W_T_from_L(sb: dict[str, Any], pb: dict[str, Any]) -> None:
    """Reconstruct `(B, 8, 772)` tensors from whichever coalesced buffer was last updated."""
    if sb.get("_last_w_layout", "split") == "interleaved":
        w_m = sb["wk_mL"][..., 0].contiguous()
    else:
        w_m = sb["W_mL"].contiguous()
    w_a = sb["W_aL"].permute(0, 2, 1).contiguous()
    sb["W_T"] = torch.cat([w_m, w_a], dim=2).contiguous()

    ce_m = sb["ce_mL"].contiguous()
    ce_a = sb["ce_aL"].permute(0, 2, 1, 3).contiguous()
    sb["ce_mat_T"] = torch.cat([ce_m, ce_a], dim=2).contiguous()


def _ensure_w_layout_synced(sb: dict[str, Any], target_layout: str) -> None:
    cur = sb.get("_last_w_layout", "split")
    if cur == target_layout:
        return
    if target_layout == "split" and cur == "interleaved":
        sb["W_mL"].copy_(sb["wk_mL"][..., 0])
    elif target_layout == "interleaved" and cur == "split":
        sb["wk_mL"][..., 0].copy_(sb["W_mL"])
    sb["_last_w_layout"] = target_layout


def init_mac_v5_box_batch(
    *,
    raw_genomes: torch.Tensor,
    birth_seeds: list[int],
    port_dim: int = MAX_P,
    n_mid: int = N_MID_V5,
    action_dim: int = MAX_A,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any]]:
    g_dev = raw_genomes.to(device=device, dtype=torch.float32)
    b_size = int(g_dev.shape[0])
    if len(birth_seeds) != b_size:
        raise ValueError(f"Expected {b_size} birth_seeds, got {len(birth_seeds)}")
    p_dim, n_m, a_dim = int(port_dim), int(n_mid), int(action_dim)
    n_tis = n_m + a_dim
    n_src = p_dim + n_tis
    assert n_m == N_MID_V5 and a_dim == MAX_A and p_dim == MAX_P
    assert n_tis == MAX_TIS_V5 and n_src == MAX_SRC_V5

    dec = decode_v5_genome(g_dev)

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
        ckey = (5, p_dim, n_m, a_dim, sk)
        if ckey in _BOX768_GEOM_CACHE:
            _BOX768_GEOM_CACHE.move_to_end(ckey)
        else:
            uncached_seeds.append(sk)

    if uncached_seeds:
        # RNG stays on CPU for bit-exact cross-host reproducibility; topk distance runs on CUDA
        pos_mid_new_l, zw_new_l = [], []
        for sk in uncached_seeds:
            g = torch.Generator(device="cpu").manual_seed(sk)
            pos_mid_new_l.append(torch.rand((n_m, 3), generator=g, dtype=torch.float32))
            zw_new_l.append(torch.randn((n_tis, K_SYN_V5), generator=g, dtype=torch.float32))
        pos_mid_cpu_u = torch.stack(pos_mid_new_l, dim=0)
        zw_cpu_u = torch.stack(zw_new_l, dim=0)
        ps_dev = default_sensory_coords(p_dim, 3, device)
        pm_dev = default_motor_coords(a_dim, 3, device)
        pos_s_dev = ps_dev[None, :, :].expand(len(uncached_seeds), p_dim, 3).contiguous()
        pos_m_dev = pm_dev[None, :, :].expand(len(uncached_seeds), a_dim, 3).contiguous()
        syn_nb_dev, syn_d2_dev, syn_u_dev = _build_box768_syn_geometry(
            pos_s_u=pos_s_dev, pos_mid_u=pos_mid_cpu_u.to(device), pos_m_u=pos_m_dev,
            port_dim=p_dim, n_mid=n_m, action_dim=a_dim,
        )
        syn_nb_cpu = syn_nb_dev.to(cpu_dev)
        syn_d2_cpu = syn_d2_dev.to(cpu_dev)
        syn_u_cpu = syn_u_dev.to(cpu_dev)
        for idx_u, sk in enumerate(uncached_seeds):
            ckey = (5, p_dim, n_m, a_dim, sk)
            syn_nb_1 = syn_nb_cpu[idx_u].contiguous()
            sc_1 = int((syn_nb_1[n_m:, :] < p_dim).sum().item())
            assert sc_1 == 0, f"Unexpected s->m shortcut in 768/K=8 geometry (seed={sk}): {sc_1}"
            _BOX768_GEOM_CACHE[ckey] = (
                pos_mid_cpu_u[idx_u].contiguous(),
                zw_cpu_u[idx_u].contiguous(),
                syn_nb_1,
                syn_d2_cpu[idx_u].contiguous(),
                syn_u_cpu[idx_u].contiguous(),
                sc_1,
            )
            _BOX768_GEOM_CACHE.move_to_end(ckey)
            while len(_BOX768_GEOM_CACHE) > MAX_BOX768_GEOM_CACHE:
                _BOX768_GEOM_CACHE.popitem(last=False)

    ps_base = default_sensory_coords(p_dim, 3, device)
    pm_base = default_motor_coords(a_dim, 3, device)
    u_len = len(uniq_seeds)
    pos_s_u = ps_base[None, :, :].expand(u_len, p_dim, 3).contiguous()
    pos_m_u = pm_base[None, :, :].expand(u_len, a_dim, 3).contiguous()

    entries = [_BOX768_GEOM_CACHE[(5, p_dim, n_m, a_dim, sk)] for sk in uniq_seeds]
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
        "ce_mat_T": torch.zeros((b_size, K_SYN_V5, n_tis, 2), dtype=torch.float32, device=device),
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
        "g_nforce": torch.zeros((b_size, n_tis, 4), dtype=torch.float32, device=device),
    }
    pack_v5_coalesced_buffers(sb, pb)
    return sb, pb


def permute_mac_v5_state_and_params(
    sb: dict[str, Any],
    pb: dict[str, Any],
    *,
    port_perm: torch.Tensor,
    action_perm: torch.Tensor,
) -> tuple[dict[str, Any], dict[str, Any]]:
    sync_v5_W_T_from_L(sb, pb)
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

    pack_v5_coalesced_buffers(sb_p, pb_p)
    return sb_p, pb_p


# ---------------------------------------------------------------------------
# Hardware-Accelerated V5 NVRTC CUDA Kernels (`sm_89` 4060 Ti & `sm_75` T4)
# ---------------------------------------------------------------------------

_COMMON_SPEC_AND_MAC_HELPERS = r"""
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
"""


def _build_v5_naive_source() -> str:
    """Clean direct unoptimized V4-style baseline for `768/K=8` (used only in `bench-ab`)."""
    spec_consts = "\n".join(
        [
            v2._format_c_1d(v2._SPEC_NP["lam_n"], "c_lam_N"),
            v2._format_c_1d(v2._SPEC_NP["lam_d"], "c_lam_D"),
            v2._format_c_1d(v2._SPEC_NP["dx_eig"], "c_dx_eig"),
        ]
    )
    helpers = r"""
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
"""
    body = r"""
#define PLASTIC __PLASTIC__
#define COLLECT_DIAG __DIAG__
#define FROZEN_FLUID __FROZEN__
#define BLOCK_THREADS 384
#define MIN_BLKS 1
#define K_SYN 8
#define MAX_TIS 772
#define MAX_MID 768
#define MAX_SRC 788
#define MAX_P 16
#define MAX_A 4
#define MAC_N 8
#define MAC_CELLS 512
#define INV_S16 (1.0f / 32767.0f)
""" + _COMMON_SPEC_AND_MAC_HELPERS + helpers + r"""
extern "C" __global__ void __launch_bounds__(BLOCK_THREADS, MIN_BLKS) mac_v5_box768_chunk(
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
    const float* __restrict__ k_mL,
    float* __restrict__ W_mL,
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
    float* __restrict__ diag_max_w,
    const short* __restrict__ p2g_csr_off_u,
    const short* __restrict__ p2g_csr_n_u,
    const float* __restrict__ p2g_csr_w_u,
    float4* __restrict__ g_nforce,
    const short* __restrict__ p2g_sell_meta_u,
    const short* __restrict__ p2g_sell_n_u,
    const float* __restrict__ p2g_sell_w_u,
    int sell_stride,
    const float4* __restrict__ g2p_f4_u
) {
    (void)k_mL;
    (void)W_mL;
    (void)p2g_csr_off_u;
    (void)p2g_csr_n_u;
    (void)p2g_csr_w_u;
    (void)g_nforce;
    (void)p2g_sell_meta_u;
    (void)p2g_sell_n_u;
    (void)p2g_sell_w_u;
    (void)sell_stride;
    (void)g2p_f4_u;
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
    __shared__ float sh_mw[MAX_A * K_SYN];
#if PLASTIC
    __shared__ float sh_mcx[MAX_A * K_SYN];
    __shared__ float sh_mcy[MAX_A * K_SYN];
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
    __shared__ int sh_dead_sum, sh_act_sum, sh_g, sh_g_ebase, sh_b_ebase, sh_ww, sh_dticks;

#if PLASTIC
    float cx0[K_SYN], cy0[K_SYN];
    float cx1[K_SYN], cy1[K_SYN];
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
        sh_g_ebase = g0 * (K_SYN * n_mid);
        sh_b_ebase = b * (K_SYN * n_mid);
        sh_ww = b % b_unit;
        sh_dticks = d_ticks_b[b];
    }

    for (int i = tid; i < n_tis; i += BLOCK_THREADS) {
        int bt = b * n_tis + i;
        sh_u[i] = g_u[bt];
        sh_theta[i] = g_theta[bt];
        sh_hbar[i] = g_hbar[bt];
        sh_vel_x[i] = g_vel_x[bt];
        sh_vel_y[i] = g_vel_y[bt];
        sh_vel_z[i] = g_vel_z[bt];
        sh_h[0][p_dim + i] = g_h[bt];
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
    {
        int b_eb0 = b * (K_SYN * n_mid) + tid;
        int b_eb1 = b * (K_SYN * n_mid) + tid + BLOCK_THREADS;
        #pragma unroll
        for (int r = 0; r < K_SYN; ++r) {
            float2 ce0 = ce_mL[b_eb0 + r * n_mid];
            cx0[r] = ce0.x; cy0[r] = ce0.y;
            float2 ce1 = ce_mL[b_eb1 + r * n_mid];
            cx1[r] = ce1.x; cy1[r] = ce1.y;
        }
    }
#endif
    if (tid < a_dim * K_SYN) {
        int ai = b * (a_dim * K_SYN) + tid;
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

            // Step A1: 2 mid neurons sequentially with compile-time 1D arrays (0B local spill!)
            #pragma unroll
            for (int loc = 0; loc < 2; ++loc) {
                int i = tid + loc * BLOCK_THREADS;
                float a2_sum = 0.0f, syn_raw = 0.0f;
#if !FROZEN_FLUID
                float jx_raw = 0.0f, jy_raw = 0.0f, jz_raw = 0.0f;
#endif
#if PLASTIC
                float eh_r[K_SYN];
#endif
                float calpha = sh_calpha;
                float vx_o = sh_vel_x[i], vy_o = sh_vel_y[i], vz_o = sh_vel_z[i];
                float sc_v = rsqrtf(vx_o * vx_o + vy_o * vy_o + vz_o * vz_o + sh_vsat2) * (calpha * INV_S16);
                float vhx = vx_o * sc_v, vhy = vy_o * sc_v, vhz = vz_o * sc_v;
                float max_dot = 0.0f;
                if (fabsf(calpha) > 25.0f) {
                    max_dot = -1e30f;
                    #pragma unroll
                    for (int r = 0; r < K_SYN; ++r) {
                        short4 u4 = __ldg(&syn_u4_mL[sh_g_ebase + r * n_mid + i]);
                        max_dot = fmaxf(max_dot, vhx * (float)u4.x + vhy * (float)u4.y + vhz * (float)u4.z);
                    }
                }
                #pragma unroll
                for (int r = 0; r < K_SYN; ++r) {
                    int off = r * n_mid + i;
                    short4 u4 = __ldg(&syn_u4_mL[sh_g_ebase + off]);
                    float2 wk = wk_mL[sh_b_ebase + off];
                    float e_r = __expf((vhx * (float)u4.x + vhy * (float)u4.y + vhz * (float)u4.z) - max_dot);
                    float eh = e_r * sh_h[cur][(int)u4.w];
#if PLASTIC
                    eh_r[r] = eh;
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
                float inv_anorm = rsqrtf(fmaxf(a2_sum, (fabsf(calpha) > 25.0f) ? 1e-12f : 1e-34f));
                float u_i = (1.0f - sh_lam_u) * sh_u[i] + sh_lam_u * (syn_raw * inv_anorm);
                float th_i = sh_theta[i];
                float tu_i = tanhf(u_i + th_i);
                float hp_i = fmaxf(tu_i, 0.0f);
                float hb_i = sh_hbar[i];
                float s_trace_i = hp_i - hb_i;
                sh_u[i] = u_i;
                sh_theta[i] = (1.0f - sh_lam_th) * th_i + sh_eta_th * (sh_h_target - hp_i);
                sh_hbar[i] = (1.0f - sh_lam_hb) * hb_i + sh_lam_hb * hp_i;
                sh_h[nxt][p_dim + i] = hp_i;
#if PLASTIC
                float p_lc = sh_lam_c, om_lc = 1.0f - p_lc;
                float sc_q = p_lc * s_trace_i * inv_anorm;
                float p_le = sh_lam_e, om_le = 1.0f - p_le;
                #pragma unroll
                for (int r = 0; r < K_SYN; ++r) {
                    if (loc == 0) {
                        float cx = om_lc * cx0[r] + sc_q * eh_r[r];
                        float cy = om_le * cy0[r] + p_le * cx;
                        cx0[r] = cx; cy0[r] = cy;
                    } else {
                        float cx = om_lc * cx1[r] + sc_q * eh_r[r];
                        float cy = om_le * cy1[r] + p_le * cx;
                        cx1[r] = cx; cy1[r] = cy;
                    }
                }
#endif
#if !FROZEN_FLUID
                float hn_i = fmaxf(-tu_i, 0.0f);
                float cf_p = sh_cfpos, cf_n = sh_cfneg;
                float push_i = (cf_p > 0.0f ? cf_p * hp_i : 0.0f) + (cf_n > 0.0f ? cf_n * hn_i : 0.0f);
                float fd_n = (cf_p < 0.0f ? -cf_p * hp_i : 0.0f) + (cf_n < 0.0f ? -cf_n * hn_i : 0.0f);
                if (push_i > 0.0f || fd_n != 0.0f) {
                    float fx_n = 0.0f, fy_n = 0.0f, fz_n = 0.0f;
                    if (push_i > 0.0f) {
                        float sc_j = inv_anorm * INV_S16;
                        float jx = jx_raw * sc_j, jy = jy_raw * sc_j, jz = jz_raw * sc_j;
                        float fs = push_i * rsqrtf(jx * jx + jy * jy + jz * jz + sh_jsat2);
                        fx_n = jx * fs; fy_n = jy * fs; fz_n = jz * fs;
                    }
                    int ps = (sh_g * n_src + p_dim + i) * 3;
                    p2g_force_cell(
                        __ldg(&pos_src_u[ps + 0]), __ldg(&pos_src_u[ps + 1]), __ldg(&pos_src_u[ps + 2]),
                        fx_n, fy_n, fz_n, fd_n, sh_fc_x, sh_fc_y, sh_fc_z, sh_fc_d
                    );
                }
#endif
            }

            // Step A2: 4 motor neurons x 8 edges (Warp 0)
            if (tid < a_dim * K_SYN) {
                int am_i = tid >> 3, l8 = tid & 7, ni = n_mid + am_i;
                float vx_m = sh_vel_x[ni], vy_m = sh_vel_y[ni], vz_m = sh_vel_z[ni];
                float sc_m = rsqrtf(vx_m * vx_m + vy_m * vy_m + vz_m * vz_m + sh_vsat2) * (sh_calpha * INV_S16);
                short4 u4 = __ldg(&syn_u4_aL[sh_g * (a_dim * K_SYN) + tid]);
                float ks = __ldg(&k_syn_aL[b * (a_dim * K_SYN) + tid]);
                float dot_a = (vx_m * (float)u4.x + vy_m * (float)u4.y + vz_m * (float)u4.z) * sc_m;
                float md = dot_a;
                for (int ow = 4; ow > 0; ow >>= 1) md = fmaxf(md, __shfl_xor_sync(0xffffffffu, md, ow));
                float e_r = __expf(dot_a - md);
                float eh = e_r * sh_h[cur][(int)u4.w];
                float ke = ks * e_r;
                float a2m = ke * ke;
                float wke_m = ks * sh_mw[tid] * eh;
                float srm = wke_m;
#if !FROZEN_FLUID
                float jxm = wke_m * (float)u4.x, jym = wke_m * (float)u4.y, jzm = wke_m * (float)u4.z;
#endif
                for (int ow = 4; ow > 0; ow >>= 1) {
                    a2m += __shfl_xor_sync(0xffffffffu, a2m, ow);
                    srm += __shfl_xor_sync(0xffffffffu, srm, ow);
#if !FROZEN_FLUID
                    jxm += __shfl_xor_sync(0xffffffffu, jxm, ow);
                    jym += __shfl_xor_sync(0xffffffffu, jym, ow);
                    jzm += __shfl_xor_sync(0xffffffffu, jzm, ow);
#endif
                }
                float inv_m = rsqrtf(fmaxf(a2m, 1e-12f));
                float um = (1.0f - sh_lam_u) * sh_u[ni] + sh_lam_u * (srm * inv_m);
                float thm = sh_theta[ni], uem = um + thm, tum = tanhf(uem);
                float hpm = fmaxf(tum, 0.0f), hbm = sh_hbar[ni];
                if (l8 == 0) {
                    sh_u[ni] = um;
                    sh_theta[ni] = (1.0f - sh_lam_th) * thm + sh_eta_th * (sh_h_target - hpm);
                    sh_hbar[ni] = (1.0f - sh_lam_hb) * hbm + sh_lam_hb * hpm;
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
                            jx * fs, jy * fs, jz * fs, damp_m, sh_fc_x, sh_fc_y, sh_fc_z, sh_fc_d
                        );
                    }
#endif
                }
#if PLASTIC
                float cx = (1.0f - sh_lam_c) * sh_mcx[tid] + (sh_lam_c * (hpm - hbm) * inv_m) * eh;
                float cy = (1.0f - sh_lam_e) * sh_mcy[tid] + sh_lam_e * cx;
                sh_mcx[tid] = cx;
                sh_mcy[tid] = cy;
#endif
            }
            __syncthreads();

#if !FROZEN_FLUID
            // Step B (unfused)
            {
                float om_nu = 1.0f - sh_nu, ma = sh_ma;
                for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
                    int ix = c >> 6, iy = (c >> 3) & 7, iz = c & 7;
                    float xc = ((float)ix + 0.5f) * 0.125f, yc = ((float)iy + 0.5f) * 0.125f, zc = ((float)iz + 0.5f) * 0.125f;
                    float vx_out = 0.0f;
                    if (ix >= 1) {
                        float ux = sh_vx[c];
                        float uy = 0.25f * (get_vy(sh_vy, ix - 1, iy, iz) + get_vy(sh_vy, ix, iy, iz) + get_vy(sh_vy, ix - 1, iy + 1, iz) + get_vy(sh_vy, ix, iy + 1, iz));
                        float uz = 0.25f * (get_vz(sh_vz, ix - 1, iy, iz) + get_vz(sh_vz, ix, iy, iz) + get_vz(sh_vz, ix - 1, iy, iz + 1) + get_vz(sh_vz, ix, iy, iz + 1));
                        float avx = sample_vx(sh_vx, fminf(1.0f, fmaxf(0.0f, (float)ix * 0.125f - ma * ux)), fminf(1.0f, fmaxf(0.0f, yc - ma * uy)), fminf(1.0f, fmaxf(0.0f, zc - ma * uz)));
                        int cm = mac_idx(ix - 1, iy, iz);
                        vx_out = om_nu * __expf(-0.5f * (sh_fc_d[cm] + sh_fc_d[c])) * avx + 0.5f * (sh_fc_x[cm] + sh_fc_x[c]);
                    }
                    sh_tmp_x[c] = vx_out;
                    float vy_out = 0.0f;
                    if (iy >= 1) {
                        float ux = 0.25f * (get_vx(sh_vx, ix, iy - 1, iz) + get_vx(sh_vx, ix + 1, iy - 1, iz) + get_vx(sh_vx, ix, iy, iz) + get_vx(sh_vx, ix + 1, iy, iz));
                        float uy = sh_vy[c];
                        float uz = 0.25f * (get_vz(sh_vz, ix, iy - 1, iz) + get_vz(sh_vz, ix, iy, iz) + get_vz(sh_vz, ix, iy - 1, iz + 1) + get_vz(sh_vz, ix, iy, iz + 1));
                        float avy = sample_vy(sh_vy, fminf(1.0f, fmaxf(0.0f, xc - ma * ux)), fminf(1.0f, fmaxf(0.0f, (float)iy * 0.125f - ma * uy)), fminf(1.0f, fmaxf(0.0f, zc - ma * uz)));
                        int cm = mac_idx(ix, iy - 1, iz);
                        vy_out = om_nu * __expf(-0.5f * (sh_fc_d[cm] + sh_fc_d[c])) * avy + 0.5f * (sh_fc_y[cm] + sh_fc_y[c]);
                    }
                    sh_tmp_y[c] = vy_out;
                    float vz_out = 0.0f;
                    if (iz >= 1) {
                        float ux = 0.25f * (get_vx(sh_vx, ix, iy, iz - 1) + get_vx(sh_vx, ix + 1, iy, iz - 1) + get_vx(sh_vx, ix, iy, iz) + get_vx(sh_vx, ix + 1, iy, iz));
                        float uy = 0.25f * (get_vy(sh_vy, ix, iy, iz - 1) + get_vy(sh_vy, ix, iy + 1, iz - 1) + get_vy(sh_vy, ix, iy, iz) + get_vy(sh_vy, ix, iy + 1, iz));
                        float uz = sh_vz[c];
                        float avz = sample_vz(sh_vz, fminf(1.0f, fmaxf(0.0f, xc - ma * ux)), fminf(1.0f, fmaxf(0.0f, yc - ma * uy)), fminf(1.0f, fmaxf(0.0f, (float)iz * 0.125f - ma * uz)));
                        int cm = mac_idx(ix, iy, iz - 1);
                        vz_out = om_nu * __expf(-0.5f * (sh_fc_d[cm] + sh_fc_d[c])) * avz + 0.5f * (sh_fc_z[cm] + sh_fc_z[c]);
                    }
                    sh_tmp_z[c] = vz_out;
                    sh_p_grid[c] = (1.0f - sh_gp) * sh_p_grid[c];
                }
                __syncthreads();

                if (tid < 256) {
                    int f = tid >> 6, line = tid & 63, base = line << 3;
                    const float* s = (f == 0) ? sh_tmp_x : ((f == 1) ? sh_tmp_y : ((f == 2) ? sh_tmp_z : sh_p_grid));
                    float* d = (f == 0) ? sh_vx : ((f == 1) ? sh_vy : ((f == 2) ? sh_vz : sh_p_grid));
                    float r[8];
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) r[t] = s[base | t];
                    if (f == 2) { r[0] = 0.0f; dst1_sym(r); } else { dct2_fwd(r); }
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) d[base | t] = r[t];
                }
                __syncthreads();
                if (tid < 256) {
                    int f = tid >> 6, line = tid & 63, base = ((line >> 3) << 6) | (line & 7);
                    float* ptr = (f == 0) ? sh_vx : ((f == 1) ? sh_vy : ((f == 2) ? sh_vz : sh_p_grid));
                    float r[8];
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) r[t] = ptr[base | (t << 3)];
                    if (f == 1) { r[0] = 0.0f; dst1_sym(r); } else { dct2_fwd(r); }
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) ptr[base | (t << 3)] = r[t];
                }
                __syncthreads();
                if (tid < 256) {
                    int f = tid >> 6, line = tid & 63, ky = line >> 3, kz = line & 7;
                    float mv = sh_mv;
                    float* ptr = (f == 0) ? sh_vx : ((f == 1) ? sh_vy : ((f == 2) ? sh_vz : sh_p_grid));
                    float r[8];
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) r[t] = ptr[(t << 6) | line];
                    if (f == 0) {
                        r[0] = 0.0f; dst1_sym(r);
                        float lyz = c_lam_N[ky] + c_lam_N[kz];
                        #pragma unroll
                        for (int m = 1; m < 8; ++m) r[m] = __fdividef(r[m], 1.0f + mv * (c_lam_D[m - 1] + lyz));
                    } else if (f == 1) {
                        if (ky == 0) { for (int m = 0; m < 8; ++m) r[m] = 0.0f; }
                        else {
                            dct2_fwd(r); float lyz = c_lam_D[ky - 1] + c_lam_N[kz];
                            #pragma unroll
                            for (int m = 0; m < 8; ++m) r[m] = __fdividef(r[m], 1.0f + mv * (c_lam_N[m] + lyz));
                        }
                    } else if (f == 2) {
                        if (kz == 0) { for (int m = 0; m < 8; ++m) r[m] = 0.0f; }
                        else {
                            dct2_fwd(r); float lyz = c_lam_N[ky] + c_lam_D[kz - 1];
                            #pragma unroll
                            for (int m = 0; m < 8; ++m) r[m] = __fdividef(r[m], 1.0f + mv * (c_lam_N[m] + lyz));
                        }
                    } else { dct2_fwd(r); if (line == 0) sh_p_dc = r[0]; }
                    #pragma unroll
                    for (int m = 0; m < 8; ++m) ptr[(m << 6) | line] = r[m];
                }
                __syncthreads();
                for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
                    int kx = c >> 6, ky = (c >> 3) & 7, kz = c & 7;
                    float dv = (kx >= 1 ? c_dx_eig[kx - 1] * sh_vx[c] : 0.0f)
                             + (ky >= 1 ? c_dx_eig[ky - 1] * sh_vy[c] : 0.0f)
                             + (kz >= 1 ? c_dx_eig[kz - 1] * sh_vz[c] : 0.0f);
                    float ap = sh_p_grid[c], cs = sh_cs, q_h;
                    if (c == 0) q_h = (cs <= 1.0f) ? ap : 0.0f;
                    else {
                        float lam = c_lam_N[kx] + c_lam_N[ky] + c_lam_N[kz];
                        if (cs <= 1.0f) q_h = __fdividef(ap - cs * dv, 1.0f + (cs * cs) * lam);
                        else { float inv_cs = __fdividef(1.0f, cs); q_h = __fdividef(ap * inv_cs - dv, inv_cs * inv_cs + lam); }
                    }
                    sh_tmp_x[c] = q_h;
                }
                __syncthreads();
                if (tid < 256) {
                    int f = tid >> 6, line = tid & 63, ky = line >> 3, kz = line & 7;
                    float cs = sh_cs, gsc = (cs <= 1.0f) ? cs : 1.0f;
                    float* ptr = (f == 0) ? sh_vx : ((f == 1) ? sh_vy : ((f == 2) ? sh_vz : sh_p_grid));
                    float r[8];
                    if (f == 0) {
                        r[0] = 0.0f;
                        for (int m = 1; m < 8; ++m) { int idx = (m << 6) | line; r[m] = ptr[idx] + gsc * c_dx_eig[m - 1] * sh_tmp_x[idx]; }
                        dst1_sym(r);
                    } else if (f == 1) {
                        if (ky == 0) { for (int m = 0; m < 8; ++m) r[m] = 0.0f; }
                        else { float gky = gsc * c_dx_eig[ky - 1]; for (int m = 0; m < 8; ++m) { int idx = (m << 6) | line; r[m] = ptr[idx] + gky * sh_tmp_x[idx]; } dct2_inv(r); }
                    } else if (f == 2) {
                        if (kz == 0) { for (int m = 0; m < 8; ++m) r[m] = 0.0f; }
                        else { float gkz = gsc * c_dx_eig[kz - 1]; for (int m = 0; m < 8; ++m) { int idx = (m << 6) | line; r[m] = ptr[idx] + gkz * sh_tmp_x[idx]; } dct2_inv(r); }
                    } else {
                        if (cs <= 1.0f) { for (int m = 0; m < 8; ++m) r[m] = sh_tmp_x[(m << 6) | line]; }
                        else { float inv_cs = __fdividef(1.0f, cs); for (int m = 0; m < 8; ++m) r[m] = sh_tmp_x[(m << 6) | line] * inv_cs; if (line == 0) r[0] = sh_p_dc; }
                        dct2_inv(r);
                    }
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) ptr[(t << 6) | line] = r[t];
                }
                __syncthreads();
                if (tid < 256) {
                    int f = tid >> 6, line = tid & 63, base = ((line >> 3) << 6) | (line & 7);
                    float* ptr = (f == 0) ? sh_vx : ((f == 1) ? sh_vy : ((f == 2) ? sh_vz : sh_p_grid));
                    float r[8];
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) r[t] = ptr[base | (t << 3)];
                    if (f == 1) { r[0] = 0.0f; dst1_sym(r); r[0] = 0.0f; }
                    else { dct2_inv(r); if ((f == 0 && (line >> 3) == 0) || (f == 2 && (line & 7) == 0)) for (int t = 0; t < 8; ++t) r[t] = 0.0f; }
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) ptr[base | (t << 3)] = r[t];
                }
                __syncthreads();
                if (tid < 256) {
                    int f = tid >> 6, line = tid & 63, base = line << 3;
                    float* ptr = (f == 0) ? sh_vx : ((f == 1) ? sh_vy : ((f == 2) ? sh_vz : sh_p_grid));
                    float r[8];
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) r[t] = ptr[base | t];
                    if (f == 2) { r[0] = 0.0f; dst1_sym(r); r[0] = 0.0f; }
                    else { dct2_inv(r); if ((f == 0 && (line >> 3) == 0) || (f == 1 && (line & 7) == 0)) for (int t = 0; t < 8; ++t) r[t] = 0.0f; }
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) ptr[base | t] = r[t];
                }
                __syncthreads();
            }
#endif

            // Step E
            for (int i = tid; i < n_tis; i += BLOCK_THREADS) {
                int ps = (sh_g * n_src + p_dim + i) * 3;
                float px = __ldg(&pos_src_u[ps + 0]), py = __ldg(&pos_src_u[ps + 1]), pz = __ldg(&pos_src_u[ps + 2]);
                sh_vel_x[i] = sample_vx(sh_vx, fminf(0.9375f, fmaxf(0.0625f, px)), py, pz);
                sh_vel_y[i] = sample_vy(sh_vy, px, fminf(0.9375f, fmaxf(0.0625f, py)), pz);
                sh_vel_z[i] = sample_vz(sh_vz, px, py, fminf(0.9375f, fmaxf(0.0625f, pz)));
            }
#if !FROZEN_FLUID
            for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
                sh_fc_x[c] = 0.0f; sh_fc_y[c] = 0.0f; sh_fc_z[c] = 0.0f; sh_fc_d[c] = 0.0f;
            }
#endif
            __syncthreads();
            cur = nxt;

            if (tau == sh_dticks - 1) {
                if (tid == 0) {
                    int ww = sh_ww, rdy = (int)rdy_unit[k * b_unit + ww];
                    int best_a = 0; float best_v = sh_u_eff_m[0];
                    int pos_cnt = (best_v > 0.0f) ? 1 : 0;
                    for (int a = 1; a < a_dim; ++a) {
                        float val = sh_u_eff_m[a];
                        if (val > 0.0f) ++pos_cnt;
                        if (val > best_v) { best_v = val; best_a = a; }
                    }
                    int hit = (rdy && (best_a == tgt_unit[k * b_unit + ww])) ? 1 : 0;
                    float r_env = rdy ? (hit ? r_hit : r_miss) : r_off;
                    sh_r_sum += r_env;
                    if (score_mask && score_mask[k]) sh_score_sum += r_env;
                    if (rdy) { if (best_v <= 0.0f) ++sh_dead_sum; sh_act_sum += pos_cnt; }
                    if (rec_rew) rec_rew[k * B + b] = r_env;
                    if (rec_cm) rec_cm[k * B + b] = (unsigned char)(rdy ? 1 : 0);
                    if (rec_ht) rec_ht[k * B + b] = (unsigned char)hit;
                    sh_delta = 0.0f;
                    if (PLASTIC && rdy) {
                        float r_eff = shuf_mode ? shuf_r[k * B + b] : r_env;
                        sh_delta = r_eff - sh_r_bar;
                        sh_r_bar = (1.0f - sh_lam_r) * sh_r_bar + sh_lam_r * r_eff;
                    }
                }
#if PLASTIC
                __syncthreads();
                float dl = sh_delta;
                if (dl != 0.0f) {
                    #pragma unroll
                    for (int loc = 0; loc < 2; ++loc) {
                        int i = tid + loc * BLOCK_THREADS;
                        float vx = sh_vel_x[i], vy = sh_vel_y[i], vz = sh_vel_z[i];
                        float v2 = vx * vx + vy * vy + vz * vz;
                        float g_flow = (1.0f - sh_bfpl) + sh_bfpl * (sqrtf(v2) * rsqrtf(v2 + sh_vsatpl2));
                        float ew_eff = sh_eta_w * g_flow;
                        #pragma unroll
                        for (int r = 0; r < K_SYN; ++r) {
                            int bi = sh_b_ebase + r * n_mid + i;
                            float d_rew = dl * ((loc == 0) ? cy0[r] : cy1[r]);
                            float exp_g = __expf(-(ew_eff * fabsf(d_rew)));
                            float sgn = (d_rew > 0.0f) ? 1.0f : ((d_rew < 0.0f) ? -1.0f : 0.0f);
                            float2 wk = wk_mL[bi];
                            wk.x = wk.x * exp_g + sh_w_scale * sgn * (1.0f - exp_g);
                            wk_mL[bi] = wk;
                        }
                    }
                    if (tid < a_dim * K_SYN) {
                        int ni = n_mid + (tid >> 3);
                        float vx = sh_vel_x[ni], vy = sh_vel_y[ni], vz = sh_vel_z[ni];
                        float v2 = vx * vx + vy * vy + vz * vz;
                        float g_flow = (1.0f - sh_bfpl) + sh_bfpl * (sqrtf(v2) * rsqrtf(v2 + sh_vsatpl2));
                        float ew_eff = sh_eta_w * g_flow;
                        float d_rew = dl * sh_mcy[tid];
                        float exp_g = __expf(-(ew_eff * fabsf(d_rew)));
                        float sgn = (d_rew > 0.0f) ? 1.0f : ((d_rew < 0.0f) ? -1.0f : 0.0f);
                        sh_mw[tid] = sh_mw[tid] * exp_g + sh_w_scale * sgn * (1.0f - exp_g);
                    }
                }
#endif
            }
        }
    }

#if PLASTIC
    {
        int b_eb0 = sh_b_ebase + tid;
        int b_eb1 = sh_b_ebase + tid + BLOCK_THREADS;
        #pragma unroll
        for (int r = 0; r < K_SYN; ++r) {
            ce_mL[b_eb0 + r * n_mid] = make_float2(cx0[r], cy0[r]);
            ce_mL[b_eb1 + r * n_mid] = make_float2(cx1[r], cy1[r]);
        }
    }
    if (tid < a_dim * K_SYN) {
        int ai = b * (a_dim * K_SYN) + tid;
        W_aL[ai] = sh_mw[tid];
        ce_aL[ai] = make_float2(sh_mcx[tid], sh_mcy[tid]);
    }
#endif
    for (int i = tid; i < n_tis; i += BLOCK_THREADS) {
        int bt = b * n_tis + i, psf = (sh_g * n_src + p_dim + i) * 3;
        g_u[bt] = sh_u[i];
        g_h[bt] = sh_h[cur][p_dim + i];
        g_theta[bt] = sh_theta[i];
        g_hbar[bt] = sh_hbar[i];
        g_p[bt] = sample_p(sh_p_grid, pos_src_u[psf + 0], pos_src_u[psf + 1], pos_src_u[psf + 2]);
        g_vel_x[bt] = sh_vel_x[i];
        g_vel_y[bt] = sh_vel_y[i];
        g_vel_z[bt] = sh_vel_z[i];
    }
    for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
        int bg = b * MAC_CELLS + c, ix = c >> 6, iy = (c >> 3) & 7, iz = c & 7;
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
    }
    #undef sh_tmp_x
    #undef sh_tmp_y
    #undef sh_tmp_z
}
"""
    return body.replace("__SPECTRAL_CONSTS__", spec_consts)


def _build_v5_csr_source(
    *,
    block_threads: int,
    min_blks: int,
    reg_w: bool,
    reg_k: bool,
    reg_ce: bool,
    reg_state: bool,
    l2_nforce: bool,
    x_fused: bool,
    fuse_b_zfwd: bool,
    sh_vel: bool = False,
    use_sell32: bool = False,
    use_zb_g2p: bool = False,
    stepb_2pass: bool = False,
    sell_unroll: int = 4,
) -> str:
    """Zero-atomic CSR / SELL-32 P2G + multi-block hardware-optimized V5 kernel generator."""
    assert block_threads in (256, 768)
    neu_per_t = 768 // block_threads
    fld_stride = 520 if x_fused else 512
    spec_consts = "\n".join(
        [
            v2._format_c_1d(v2._SPEC_NP["lam_n"], "c_lam_N"),
            v2._format_c_1d(v2._SPEC_NP["lam_d"], "c_lam_D"),
            v2._format_c_1d(v2._SPEC_NP["dx_eig"], "c_dx_eig"),
        ]
    )
    defs = f"""
#define PLASTIC __PLASTIC__
#define COLLECT_DIAG __DIAG__
#define FROZEN_FLUID __FROZEN__
#define BLOCK_THREADS {block_threads}
#define MIN_BLKS ((COLLECT_DIAG || FROZEN_FLUID) ? 1 : {min_blks})
#define NEU_PER_T {neu_per_t}
#define REG_W {int(reg_w)}
#define REG_K {int(reg_k)}
#define REG_CE {int(reg_ce)}
#define REG_STATE {int(reg_state)}
#define L2_NFORCE {int(l2_nforce)}
#define X_FUSED {int(x_fused)}
#define FUSE_B_ZFWD {int(fuse_b_zfwd)}
#define SH_VEL {int(sh_vel)}
#define USE_SELL32 {int(use_sell32)}
#define USE_ZB_G2P {int(use_zb_g2p)}
#define STEPB_2PASS {int(stepb_2pass)}
#define SELL_UNROLL {max(1, int(sell_unroll))}
#define K_SYN 8
#define MAX_TIS 772
#define MAX_MID 768
#define MAX_SRC 788
#define MAX_P 16
#define MAX_A 4
#define MAC_N 8
#define MAC_CELLS 512
#define FLD_STRIDE {fld_stride}
#define INV_S16 (1.0f / 32767.0f)
"""
    helpers = r"""
__device__ __forceinline__ float fast_tanhf(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

#if USE_ZB_G2P
__device__ __forceinline__ float sample_vx_fast(const float* sh_vx, float x, float y, float z) {
    float sx = fminf(8.0f, fmaxf(0.0f, x * 8.0f));
    int i0 = min(7, (int)sx); float tx = sx - (float)i0; int i1 = (i0 + 1) & 7;
    float sy = fminf(7.0f, fmaxf(0.0f, y * 8.0f - 0.5f));
    int j0 = min(6, (int)sy); float ty = sy - (float)j0; int j1 = j0 + 1;
    float sz = fminf(7.0f, fmaxf(0.0f, z * 8.0f - 0.5f));
    int k0 = min(6, (int)sz); float tz = sz - (float)k0; int k1 = k0 + 1;
    float wy0 = 1.0f - ty, wz0 = 1.0f - tz;
    int b0 = i0 << 6, b1 = i1 << 6, y0 = j0 << 3, y1 = j1 << 3;
    float v00 = wz0 * sh_vx[b0 | y0 | k0] + tz * sh_vx[b0 | y0 | k1];
    float v01 = wz0 * sh_vx[b0 | y1 | k0] + tz * sh_vx[b0 | y1 | k1];
    float v10 = wz0 * sh_vx[b1 | y0 | k0] + tz * sh_vx[b1 | y0 | k1];
    float v11 = wz0 * sh_vx[b1 | y1 | k0] + tz * sh_vx[b1 | y1 | k1];
    return (1.0f - tx) * (wy0 * v00 + ty * v01) + tx * (wy0 * v10 + ty * v11);
}

__device__ __forceinline__ float sample_vy_fast(const float* sh_vy, float x, float y, float z) {
    float sx = fminf(7.0f, fmaxf(0.0f, x * 8.0f - 0.5f));
    int i0 = min(6, (int)sx); float tx = sx - (float)i0; int i1 = i0 + 1;
    float sy = fminf(8.0f, fmaxf(0.0f, y * 8.0f));
    int j0 = min(7, (int)sy); float ty = sy - (float)j0; int j1 = (j0 + 1) & 7;
    float sz = fminf(7.0f, fmaxf(0.0f, z * 8.0f - 0.5f));
    int k0 = min(6, (int)sz); float tz = sz - (float)k0; int k1 = k0 + 1;
    float wx0 = 1.0f - tx, wz0 = 1.0f - tz;
    int x0 = i0 << 6, x1 = i1 << 6, y0 = j0 << 3, y1 = j1 << 3;
    float v00 = wz0 * sh_vy[x0 | y0 | k0] + tz * sh_vy[x0 | y0 | k1];
    float v10 = wz0 * sh_vy[x1 | y0 | k0] + tz * sh_vy[x1 | y0 | k1];
    float v01 = wz0 * sh_vy[x0 | y1 | k0] + tz * sh_vy[x0 | y1 | k1];
    float v11 = wz0 * sh_vy[x1 | y1 | k0] + tz * sh_vy[x1 | y1 | k1];
    return (1.0f - ty) * (wx0 * v00 + tx * v10) + ty * (wx0 * v01 + tx * v11);
}

__device__ __forceinline__ float sample_vz_fast(const float* sh_vz, float x, float y, float z) {
    float sx = fminf(7.0f, fmaxf(0.0f, x * 8.0f - 0.5f));
    int i0 = min(6, (int)sx); float tx = sx - (float)i0; int i1 = i0 + 1;
    float sy = fminf(7.0f, fmaxf(0.0f, y * 8.0f - 0.5f));
    int j0 = min(6, (int)sy); float ty = sy - (float)j0; int j1 = j0 + 1;
    float sz = fminf(8.0f, fmaxf(0.0f, z * 8.0f));
    int k0 = min(7, (int)sz); float tz = sz - (float)k0; int k1 = (k0 + 1) & 7;
    float wx0 = 1.0f - tx, wy0 = 1.0f - ty, wz0 = 1.0f - tz;
    int b00 = (i0 << 6) | (j0 << 3), b01 = (i0 << 6) | (j1 << 3);
    int b10 = (i1 << 6) | (j0 << 3), b11 = (i1 << 6) | (j1 << 3);
    float v00 = wz0 * sh_vz[b00 | k0] + tz * sh_vz[b00 | k1];
    float v01 = wz0 * sh_vz[b01 | k0] + tz * sh_vz[b01 | k1];
    float v10 = wz0 * sh_vz[b10 | k0] + tz * sh_vz[b10 | k1];
    float v11 = wz0 * sh_vz[b11 | k0] + tz * sh_vz[b11 | k1];
    return wx0 * (wy0 * v00 + ty * v01) + tx * (wy0 * v10 + ty * v11);
}

__device__ __forceinline__ void g2p_from_f4(
    const float* sh_vx, const float* sh_vy, const float* sh_vz,
    const float4* __restrict__ g2p_f4_u, int g, int tid_tis,
    float &vx_out, float &vy_out, float &vz_out
) {
    float4 d = __ldg(&g2p_f4_u[g * MAX_TIS + tid_tis]);
    int pk = __float_as_int(d.w);
    int i0_c = pk & 7, j0_c = (pk >> 3) & 7, k0_c = (pk >> 6) & 7;
    float tx_c = d.x, ty_c = d.y, tz_c = d.z;
    float wx0_c = 1.0f - tx_c, wy0_c = 1.0f - ty_c, wz0_c = 1.0f - tz_c;
    int y0_c = j0_c << 3, y1_c = (j0_c + 1) << 3;
    {
        int i0_f = (pk >> 9) & 15;
        float tx_f = tx_c + 0.5f - (float)(i0_f - i0_c);
        int b0 = (i0_f & 7) << 6, b1 = ((i0_f + 1) & 7) << 6;
        float v00 = wz0_c * sh_vx[b0 | y0_c | k0_c] + tz_c * sh_vx[b0 | y0_c | (k0_c + 1)];
        float v01 = wz0_c * sh_vx[b0 | y1_c | k0_c] + tz_c * sh_vx[b0 | y1_c | (k0_c + 1)];
        float v10 = wz0_c * sh_vx[b1 | y0_c | k0_c] + tz_c * sh_vx[b1 | y0_c | (k0_c + 1)];
        float v11 = wz0_c * sh_vx[b1 | y1_c | k0_c] + tz_c * sh_vx[b1 | y1_c | (k0_c + 1)];
        vx_out = (1.0f - tx_f) * (wy0_c * v00 + ty_c * v01) + tx_f * (wy0_c * v10 + ty_c * v11);
    }
    {
        int j0_f = (pk >> 13) & 15;
        float ty_f = ty_c + 0.5f - (float)(j0_f - j0_c);
        int x0 = i0_c << 6, x1 = (i0_c + 1) << 6, yf0 = (j0_f & 7) << 3, yf1 = ((j0_f + 1) & 7) << 3;
        float v00 = wz0_c * sh_vy[x0 | yf0 | k0_c] + tz_c * sh_vy[x0 | yf0 | (k0_c + 1)];
        float v10 = wz0_c * sh_vy[x1 | yf0 | k0_c] + tz_c * sh_vy[x1 | yf0 | (k0_c + 1)];
        float v01 = wz0_c * sh_vy[x0 | yf1 | k0_c] + tz_c * sh_vy[x0 | yf1 | (k0_c + 1)];
        float v11 = wz0_c * sh_vy[x1 | yf1 | k0_c] + tz_c * sh_vy[x1 | yf1 | (k0_c + 1)];
        vy_out = (1.0f - ty_f) * (wx0_c * v00 + tx_c * v10) + ty_f * (wx0_c * v01 + tx_c * v11);
    }
    {
        int k0_f = (pk >> 17) & 15;
        float tz_f = tz_c + 0.5f - (float)(k0_f - k0_c);
        float wz0_f = 1.0f - tz_f;
        int kf0 = k0_f & 7, kf1 = (k0_f + 1) & 7;
        int b00 = (i0_c << 6) | y0_c, b01 = (i0_c << 6) | y1_c;
        int b10 = ((i0_c + 1) << 6) | y0_c, b11 = ((i0_c + 1) << 6) | y1_c;
        float v00 = wz0_f * sh_vz[b00 | kf0] + tz_f * sh_vz[b00 | kf1];
        float v01 = wz0_f * sh_vz[b01 | kf0] + tz_f * sh_vz[b01 | kf1];
        float v10 = wz0_f * sh_vz[b10 | kf0] + tz_f * sh_vz[b10 | kf1];
        float v11 = wz0_f * sh_vz[b11 | kf0] + tz_f * sh_vz[b11 | kf1];
        vz_out = wx0_c * (wy0_c * v00 + ty_c * v01) + tx_c * (wy0_c * v10 + ty_c * v11);
    }
}
#else
__device__ __forceinline__ float sample_vx_fast(const float* sh_vx, float x, float y, float z) {
    float sx = fminf(8.0f, fmaxf(0.0f, x * 8.0f));
    int i0 = min(7, (int)sx); float tx = sx - (float)i0; int i1 = i0 + 1;
    float sy = fminf(7.0f, fmaxf(0.0f, y * 8.0f - 0.5f));
    int j0 = min(6, (int)sy); float ty = sy - (float)j0; int j1 = j0 + 1;
    float sz = fminf(7.0f, fmaxf(0.0f, z * 8.0f - 0.5f));
    int k0 = min(6, (int)sz); float tz = sz - (float)k0; int k1 = k0 + 1;

    float wy0 = 1.0f - ty, wz0 = 1.0f - tz;
    float s0 = 0.0f;
    if (i0 >= 1) {
        int b0 = (i0 << 6);
        float v00 = wz0 * sh_vx[b0 | (j0 << 3) | k0] + tz * sh_vx[b0 | (j0 << 3) | k1];
        float v01 = wz0 * sh_vx[b0 | (j1 << 3) | k0] + tz * sh_vx[b0 | (j1 << 3) | k1];
        s0 = wy0 * v00 + ty * v01;
    }
    float s1 = 0.0f;
    if (i1 <= 7) {
        int b1 = (i1 << 6);
        float v10 = wz0 * sh_vx[b1 | (j0 << 3) | k0] + tz * sh_vx[b1 | (j0 << 3) | k1];
        float v11 = wz0 * sh_vx[b1 | (j1 << 3) | k0] + tz * sh_vx[b1 | (j1 << 3) | k1];
        s1 = wy0 * v10 + ty * v11;
    }
    return (1.0f - tx) * s0 + tx * s1;
}

__device__ __forceinline__ float sample_vy_fast(const float* sh_vy, float x, float y, float z) {
    float sx = fminf(7.0f, fmaxf(0.0f, x * 8.0f - 0.5f));
    int i0 = min(6, (int)sx); float tx = sx - (float)i0; int i1 = i0 + 1;
    float sy = fminf(8.0f, fmaxf(0.0f, y * 8.0f));
    int j0 = min(7, (int)sy); float ty = sy - (float)j0; int j1 = j0 + 1;
    float sz = fminf(7.0f, fmaxf(0.0f, z * 8.0f - 0.5f));
    int k0 = min(6, (int)sz); float tz = sz - (float)k0; int k1 = k0 + 1;

    float wy0 = 1.0f - ty, wz0 = 1.0f - tz;
    float s0 = 0.0f;
    if (j0 >= 1) {
        int b00 = (i0 << 6) | (j0 << 3), b10 = (i1 << 6) | (j0 << 3);
        float v00 = wz0 * sh_vy[b00 | k0] + tz * sh_vy[b00 | k1];
        float v10 = wz0 * sh_vy[b10 | k0] + tz * sh_vy[b10 | k1];
        s0 = (1.0f - tx) * v00 + tx * v10;
    }
    float s1 = 0.0f;
    if (j1 <= 7) {
        int b01 = (i0 << 6) | (j1 << 3), b11 = (i1 << 6) | (j1 << 3);
        float v01 = wz0 * sh_vy[b01 | k0] + tz * sh_vy[b01 | k1];
        float v11 = wz0 * sh_vy[b11 | k0] + tz * sh_vy[b11 | k1];
        s1 = (1.0f - tx) * v01 + tx * v11;
    }
    return wy0 * s0 + ty * s1;
}

__device__ __forceinline__ float sample_vz_fast(const float* sh_vz, float x, float y, float z) {
    float sx = fminf(7.0f, fmaxf(0.0f, x * 8.0f - 0.5f));
    int i0 = min(6, (int)sx); float tx = sx - (float)i0; int i1 = i0 + 1;
    float sy = fminf(7.0f, fmaxf(0.0f, y * 8.0f - 0.5f));
    int j0 = min(6, (int)sy); float ty = sy - (float)j0; int j1 = j0 + 1;
    float sz = fminf(8.0f, fmaxf(0.0f, z * 8.0f));
    int k0 = min(7, (int)sz); float tz = sz - (float)k0; int k1 = k0 + 1;

    float wx0 = 1.0f - tx, wy0 = 1.0f - ty, wz0 = 1.0f - tz;
    float s00_0 = (k0 >= 1) ? sh_vz[(i0 << 6) | (j0 << 3) | k0] : 0.0f;
    float s00_1 = (k1 <= 7) ? sh_vz[(i0 << 6) | (j0 << 3) | k1] : 0.0f;
    float s01_0 = (k0 >= 1) ? sh_vz[(i0 << 6) | (j1 << 3) | k0] : 0.0f;
    float s01_1 = (k1 <= 7) ? sh_vz[(i0 << 6) | (j1 << 3) | k1] : 0.0f;
    float s10_0 = (k0 >= 1) ? sh_vz[(i1 << 6) | (j0 << 3) | k0] : 0.0f;
    float s10_1 = (k1 <= 7) ? sh_vz[(i1 << 6) | (j0 << 3) | k1] : 0.0f;
    float s11_0 = (k0 >= 1) ? sh_vz[(i1 << 6) | (j1 << 3) | k0] : 0.0f;
    float s11_1 = (k1 <= 7) ? sh_vz[(i1 << 6) | (j1 << 3) | k1] : 0.0f;
    float v00 = wz0 * s00_0 + tz * s00_1;
    float v01 = wz0 * s01_0 + tz * s01_1;
    float v10 = wz0 * s10_0 + tz * s10_1;
    float v11 = wz0 * s11_0 + tz * s11_1;
    return wx0 * (wy0 * v00 + ty * v01) + tx * (wy0 * v10 + ty * v11);
}

__device__ __forceinline__ void g2p_from_pos(
    const float* sh_vx, const float* sh_vy, const float* sh_vz,
    const float* pos_src_u, int g, int n_src, int p_dim, int tid_tis,
    float &vx_out, float &vy_out, float &vz_out
) {
    int ps = (g * n_src + p_dim + tid_tis) * 3;
    float sx_c = fminf(7.0f, fmaxf(0.0f, __ldg(&pos_src_u[ps + 0]) * 8.0f - 0.5f));
    float sy_c = fminf(7.0f, fmaxf(0.0f, __ldg(&pos_src_u[ps + 1]) * 8.0f - 0.5f));
    float sz_c = fminf(7.0f, fmaxf(0.0f, __ldg(&pos_src_u[ps + 2]) * 8.0f - 0.5f));

    int i0_c = min(6, (int)sx_c); float tx_c = sx_c - (float)i0_c; int i1_c = i0_c + 1;
    int j0_c = min(6, (int)sy_c); float ty_c = sy_c - (float)j0_c; int j1_c = j0_c + 1;
    int k0_c = min(6, (int)sz_c); float tz_c = sz_c - (float)k0_c; int k1_c = k0_c + 1;
    float wx0_c = 1.0f - tx_c, wy0_c = 1.0f - ty_c, wz0_c = 1.0f - tz_c;

    {
        float sx_f = sx_c + 0.5f;
        int i0_f = (int)sx_f; float tx_f = sx_f - (float)i0_f; int i1_f = i0_f + 1;
        float s0 = 0.0f;
        if (i0_f >= 1) {
            int b0 = (i0_f << 6);
            float v00 = wz0_c * sh_vx[b0 | (j0_c << 3) | k0_c] + tz_c * sh_vx[b0 | (j0_c << 3) | k1_c];
            float v01 = wz0_c * sh_vx[b0 | (j1_c << 3) | k0_c] + tz_c * sh_vx[b0 | (j1_c << 3) | k1_c];
            s0 = wy0_c * v00 + ty_c * v01;
        }
        float s1 = 0.0f;
        if (i1_f <= 7) {
            int b1 = (i1_f << 6);
            float v10 = wz0_c * sh_vx[b1 | (j0_c << 3) | k0_c] + tz_c * sh_vx[b1 | (j0_c << 3) | k1_c];
            float v11 = wz0_c * sh_vx[b1 | (j1_c << 3) | k0_c] + tz_c * sh_vx[b1 | (j1_c << 3) | k1_c];
            s1 = wy0_c * v10 + ty_c * v11;
        }
        vx_out = (1.0f - tx_f) * s0 + tx_f * s1;
    }
    {
        float sy_f = sy_c + 0.5f;
        int j0_f = (int)sy_f; float ty_f = sy_f - (float)j0_f; int j1_f = j0_f + 1;
        float s0 = 0.0f;
        if (j0_f >= 1) {
            int b00 = (i0_c << 6) | (j0_f << 3), b10 = (i1_c << 6) | (j0_f << 3);
            float v00 = wz0_c * sh_vy[b00 | k0_c] + tz_c * sh_vy[b00 | k1_c];
            float v10 = wz0_c * sh_vy[b10 | k0_c] + tz_c * sh_vy[b10 | k1_c];
            s0 = wx0_c * v00 + tx_c * v10;
        }
        float s1 = 0.0f;
        if (j1_f <= 7) {
            int b01 = (i0_c << 6) | (j1_f << 3), b11 = (i1_c << 6) | (j1_f << 3);
            float v01 = wz0_c * sh_vy[b01 | k0_c] + tz_c * sh_vy[b01 | k1_c];
            float v11 = wz0_c * sh_vy[b11 | k0_c] + tz_c * sh_vy[b11 | k1_c];
            s1 = wx0_c * v01 + tx_c * v11;
        }
        vy_out = (1.0f - ty_f) * s0 + ty_f * s1;
    }
    {
        float sz_f = sz_c + 0.5f;
        int k0_f = (int)sz_f; float tz_f = sz_f - (float)k0_f; int k1_f = k0_f + 1;
        float wz0_f = 1.0f - tz_f;
        float s00_0 = (k0_f >= 1) ? sh_vz[(i0_c << 6) | (j0_c << 3) | k0_f] : 0.0f;
        float s00_1 = (k1_f <= 7) ? sh_vz[(i0_c << 6) | (j0_c << 3) | k1_f] : 0.0f;
        float s01_0 = (k0_f >= 1) ? sh_vz[(i0_c << 6) | (j1_c << 3) | k0_f] : 0.0f;
        float s01_1 = (k1_f <= 7) ? sh_vz[(i0_c << 6) | (j1_c << 3) | k1_f] : 0.0f;
        float s10_0 = (k0_f >= 1) ? sh_vz[(i1_c << 6) | (j0_c << 3) | k0_f] : 0.0f;
        float s10_1 = (k1_f <= 7) ? sh_vz[(i1_c << 6) | (j0_c << 3) | k1_f] : 0.0f;
        float s11_0 = (k0_f >= 1) ? sh_vz[(i1_c << 6) | (j1_c << 3) | k0_f] : 0.0f;
        float s11_1 = (k1_f <= 7) ? sh_vz[(i1_c << 6) | (j1_c << 3) | k1_f] : 0.0f;
        float v00 = wz0_f * s00_0 + tz_f * s00_1;
        float v01 = wz0_f * s01_0 + tz_f * s01_1;
        float v10 = wz0_f * s10_0 + tz_f * s10_1;
        float v11 = wz0_f * s11_0 + tz_f * s11_1;
        vz_out = wx0_c * (wy0_c * v00 + ty_c * v01) + tx_c * (wy0_c * v10 + ty_c * v11);
    }
}
#endif

__device__ __forceinline__ float sample_p_from_pos(
    const float* sh_p, const float* pos_src_u, int g, int n_src, int p_dim, int tid_tis
) {
    int ps = (g * n_src + p_dim + tid_tis) * 3;
    float sx_c = fminf(7.0f, fmaxf(0.0f, __ldg(&pos_src_u[ps + 0]) * 8.0f - 0.5f));
    float sy_c = fminf(7.0f, fmaxf(0.0f, __ldg(&pos_src_u[ps + 1]) * 8.0f - 0.5f));
    float sz_c = fminf(7.0f, fmaxf(0.0f, __ldg(&pos_src_u[ps + 2]) * 8.0f - 0.5f));
    int i0 = min(6, (int)sx_c); float tx = sx_c - (float)i0; int i1 = i0 + 1;
    int j0 = min(6, (int)sy_c); float ty = sy_c - (float)j0; int j1 = j0 + 1;
    int k0 = min(6, (int)sz_c); float tz = sz_c - (float)k0; int k1 = k0 + 1;
    float wx0 = 1.0f - tx, wy0 = 1.0f - ty, wz0 = 1.0f - tz;
    float v00 = wz0 * sh_p[mac_idx(i0, j0, k0)] + tz * sh_p[mac_idx(i0, j0, k1)];
    float v01 = wz0 * sh_p[mac_idx(i0, j1, k0)] + tz * sh_p[mac_idx(i0, j1, k1)];
    float v10 = wz0 * sh_p[mac_idx(i1, j0, k0)] + tz * sh_p[mac_idx(i1, j0, k1)];
    float v11 = wz0 * sh_p[mac_idx(i1, j1, k0)] + tz * sh_p[mac_idx(i1, j1, k1)];
    return wx0 * (wy0 * v00 + ty * v01) + tx * (wy0 * v10 + ty * v11);
}

__device__ __forceinline__ void step_b_face_vx(
    int q, float om_nu, float ma, bool has_drag,
    const float* sh_vx, const float* sh_vy, const float* sh_vz,
    const float* sh_fc_x, const float* sh_fc_d,
    float &out_v
) {
    int ix = (q >> 6) + 1, iy = (q >> 3) & 7, iz = q & 7;
    int c = q + 64;
    float xc = ((float)ix) * 0.125f, yc = ((float)iy + 0.5f) * 0.125f, zc = ((float)iz + 0.5f) * 0.125f;
    float ux = sh_vx[c];
    float uy = 0.25f * (get_vy(sh_vy, ix - 1, iy, iz)     + get_vy(sh_vy, ix, iy, iz)
                      + get_vy(sh_vy, ix - 1, iy + 1, iz) + get_vy(sh_vy, ix, iy + 1, iz));
    float uz = 0.25f * (get_vz(sh_vz, ix - 1, iy, iz)     + get_vz(sh_vz, ix, iy, iz)
                      + get_vz(sh_vz, ix - 1, iy, iz + 1) + get_vz(sh_vz, ix, iy, iz + 1));
    float avx = sample_vx_fast(sh_vx, fminf(1.0f, fmaxf(0.0f, xc - ma * ux)),
                                      fminf(1.0f, fmaxf(0.0f, yc - ma * uy)),
                                      fminf(1.0f, fmaxf(0.0f, zc - ma * uz)));
    int cm = mac_idx(ix - 1, iy, iz);
    float fx = 0.5f * (sh_fc_x[cm] + sh_fc_x[c]);
    float drag = has_drag ? __expf(-0.5f * (sh_fc_d[cm] + sh_fc_d[c])) : 1.0f;
    out_v = om_nu * drag * avx + fx;
}

__device__ __forceinline__ void step_b_face_vy(
    int ix, int iy, int iz, float om_nu, float ma, bool has_drag,
    const float* sh_vx, const float* sh_vy, const float* sh_vz,
    const float* sh_fc_y, const float* sh_fc_d,
    float &out_v
) {
    int c = mac_idx(ix, iy, iz);
    float xc = ((float)ix + 0.5f) * 0.125f, yc = ((float)iy) * 0.125f, zc = ((float)iz + 0.5f) * 0.125f;
    float ux = 0.25f * (get_vx(sh_vx, ix, iy - 1, iz) + get_vx(sh_vx, ix + 1, iy - 1, iz)
                      + get_vx(sh_vx, ix, iy, iz)     + get_vx(sh_vx, ix + 1, iy, iz));
    float uy = sh_vy[c];
    float uz = 0.25f * (get_vz(sh_vz, ix, iy - 1, iz)     + get_vz(sh_vz, ix, iy, iz)
                      + get_vz(sh_vz, ix, iy - 1, iz + 1) + get_vz(sh_vz, ix, iy, iz + 1));
    float avy = sample_vy_fast(sh_vy, fminf(1.0f, fmaxf(0.0f, xc - ma * ux)),
                                      fminf(1.0f, fmaxf(0.0f, yc - ma * uy)),
                                      fminf(1.0f, fmaxf(0.0f, zc - ma * uz)));
    int cm = mac_idx(ix, iy - 1, iz);
    float fy = 0.5f * (sh_fc_y[cm] + sh_fc_y[c]);
    float drag = has_drag ? __expf(-0.5f * (sh_fc_d[cm] + sh_fc_d[c])) : 1.0f;
    out_v = om_nu * drag * avy + fy;
}

__device__ __forceinline__ void step_b_face_vz(
    int ix, int iy, int iz, float om_nu, float ma, bool has_drag,
    const float* sh_vx, const float* sh_vy, const float* sh_vz,
    const float* sh_fc_z, const float* sh_fc_d,
    float &out_v
) {
    int c = mac_idx(ix, iy, iz);
    float xc = ((float)ix + 0.5f) * 0.125f, yc = ((float)iy + 0.5f) * 0.125f, zc = ((float)iz) * 0.125f;
    float ux = 0.25f * (get_vx(sh_vx, ix, iy, iz - 1) + get_vx(sh_vx, ix + 1, iy, iz - 1)
                      + get_vx(sh_vx, ix, iy, iz)     + get_vx(sh_vx, ix + 1, iy, iz));
    float uy = 0.25f * (get_vy(sh_vy, ix, iy, iz - 1) + get_vy(sh_vy, ix, iy + 1, iz - 1)
                      + get_vy(sh_vy, ix, iy, iz)     + get_vy(sh_vy, ix, iy + 1, iz));
    float uz = sh_vz[c];
    float avz = sample_vz_fast(sh_vz, fminf(1.0f, fmaxf(0.0f, xc - ma * ux)),
                                      fminf(1.0f, fmaxf(0.0f, yc - ma * uy)),
                                      fminf(1.0f, fmaxf(0.0f, zc - ma * uz)));
    int cm = mac_idx(ix, iy, iz - 1);
    float fz = 0.5f * (sh_fc_z[cm] + sh_fc_z[c]);
    float drag = has_drag ? __expf(-0.5f * (sh_fc_d[cm] + sh_fc_d[c])) : 1.0f;
    out_v = om_nu * drag * avz + fz;
}

__device__ __forceinline__ float step_a1_neuron(
    int b,
    int i,
    int n_mid,
    int g_ebase,
    int b_ebase,
    float vx_o, float vy_o, float vz_o,
    float calpha, float vsat2,
    float lam_u, float lam_th, float eta_th, float h_target, float lam_hb,
    float lam_c, float lam_e, float cf_p, float cf_n, float jsat2,
    bool has_drag,
    const float* sh_h,
    const short4* __restrict__ syn_u4_mL,
    const float* __restrict__ k_mL,
    const float2* __restrict__ wk_mL,
    float* w_arr,
    const float* k_arr,
    float* cx_arr,
    float* cy_arr,
    float2* __restrict__ ce_mL,
    float &u_ref, float &th_ref, float &hb_ref,
    float* __restrict__ g_u, float* __restrict__ g_theta, float* __restrict__ g_hbar,
    int n_tis,
    float* sh_nfx, float* sh_nfy, float* sh_nfz, float* sh_nfd,
    float4* __restrict__ g_nforce
) {
    float a2_sum = 0.0f, syn_raw = 0.0f;
#if !FROZEN_FLUID
    float jx_raw = 0.0f, jy_raw = 0.0f, jz_raw = 0.0f;
#endif
#if PLASTIC
    float eh_r[K_SYN];
#endif
    float sc_v = rsqrtf(vx_o * vx_o + vy_o * vy_o + vz_o * vz_o + vsat2) * (calpha * INV_S16);
    float vhx = vx_o * sc_v, vhy = vy_o * sc_v, vhz = vz_o * sc_v;
    float max_dot = 0.0f;
    if (fabsf(calpha) > 25.0f) {
        max_dot = -1e30f;
        #pragma unroll
        for (int r = 0; r < K_SYN; ++r) {
            short4 u4 = __ldg(&syn_u4_mL[g_ebase + r * n_mid + i]);
            max_dot = fmaxf(max_dot, vhx * (float)u4.x + vhy * (float)u4.y + vhz * (float)u4.z);
        }
    }
    #pragma unroll
    for (int r = 0; r < K_SYN; ++r) {
        int off = r * n_mid + i;
        short4 u4 = __ldg(&syn_u4_mL[g_ebase + off]);
#if REG_W
        float w_val = w_arr[r];
#if REG_K
        float k_val = k_arr[r];
#else
        float k_val = __ldg(&k_mL[b_ebase + off]);
#endif
#else
        float2 wk = wk_mL[b_ebase + off];
        float w_val = wk.x, k_val = wk.y;
#endif
        float e_r = __expf((vhx * (float)u4.x + vhy * (float)u4.y + vhz * (float)u4.z) - max_dot);
        float eh = e_r * sh_h[(int)u4.w];
#if PLASTIC
        eh_r[r] = eh;
#endif
        float ke = k_val * e_r;
        a2_sum += ke * ke;
        float wke = k_val * w_val * eh;
        syn_raw += wke;
#if !FROZEN_FLUID
        jx_raw += wke * (float)u4.x;
        jy_raw += wke * (float)u4.y;
        jz_raw += wke * (float)u4.z;
#endif
    }
    float inv_anorm = rsqrtf(fmaxf(a2_sum, (fabsf(calpha) > 25.0f) ? 1e-12f : 1e-34f));
#if REG_STATE
    float u_i = (1.0f - lam_u) * u_ref + lam_u * (syn_raw * inv_anorm);
    float th_i = th_ref;
    float tu_i = fast_tanhf(u_i + th_i);
    float hp_i = fmaxf(tu_i, 0.0f);
    float hb_i = hb_ref;
    u_ref = u_i;
    th_ref = (1.0f - lam_th) * th_i + eta_th * (h_target - hp_i);
    hb_ref = (1.0f - lam_hb) * hb_i + lam_hb * hp_i;
#else
    int bt = b * n_tis + i;
    float u_i = (1.0f - lam_u) * g_u[bt] + lam_u * (syn_raw * inv_anorm);
    float th_i = g_theta[bt];
    float tu_i = fast_tanhf(u_i + th_i);
    float hp_i = fmaxf(tu_i, 0.0f);
    float hb_i = g_hbar[bt];
    g_u[bt] = u_i;
    g_theta[bt] = (1.0f - lam_th) * th_i + eta_th * (h_target - hp_i);
    g_hbar[bt] = (1.0f - lam_hb) * hb_i + lam_hb * hp_i;
#endif
    float s_trace_i = hp_i - hb_i;
#if PLASTIC
    float om_lc = 1.0f - lam_c, sc_q = lam_c * s_trace_i * inv_anorm, om_le = 1.0f - lam_e;
    #pragma unroll
    for (int r = 0; r < K_SYN; ++r) {
#if REG_CE
        float cx = om_lc * cx_arr[r] + sc_q * eh_r[r];
        float cy = om_le * cy_arr[r] + lam_e * cx;
        cx_arr[r] = cx; cy_arr[r] = cy;
#else
        int bi = b_ebase + r * n_mid + i;
        float2 ce = ce_mL[bi];
        float cx = om_lc * ce.x + sc_q * eh_r[r];
        float cy = om_le * ce.y + lam_e * cx;
        ce_mL[bi] = make_float2(cx, cy);
#endif
    }
#endif
#if !FROZEN_FLUID
    float hn_i = fmaxf(-tu_i, 0.0f);
    float push_i = (cf_p > 0.0f ? cf_p * hp_i : 0.0f) + (cf_n > 0.0f ? cf_n * hn_i : 0.0f);
    float fd_n   = (cf_p < 0.0f ? -cf_p * hp_i : 0.0f) + (cf_n < 0.0f ? -cf_n * hn_i : 0.0f);
    float fx_n = 0.0f, fy_n = 0.0f, fz_n = 0.0f;
    if (push_i > 0.0f) {
        float sc_j = inv_anorm * INV_S16;
        float jx = jx_raw * sc_j, jy = jy_raw * sc_j, jz = jz_raw * sc_j;
        float fs = push_i * rsqrtf(jx * jx + jy * jy + jz * jz + jsat2);
        fx_n = jx * fs; fy_n = jy * fs; fz_n = jz * fs;
    }
#if L2_NFORCE
    g_nforce[b * n_tis + i] = make_float4(fx_n, fy_n, fz_n, fd_n);
#else
    sh_nfx[i] = fx_n;
    sh_nfy[i] = fy_n;
    sh_nfz[i] = fz_n;
    if (has_drag) sh_nfd[i] = fd_n;
#endif
#endif
    return hp_i;
}

#if PLASTIC
__device__ __forceinline__ void plastic_update_neuron(
    int i, int n_mid, int b_ebase,
    float vx, float vy, float vz,
    float dl, float bfpl, float eta_w, float w_scale, float vspl2,
    float* w_arr, const float* cy_arr,
    float2* __restrict__ wk_mL, const float2* __restrict__ ce_mL
#if COLLECT_DIAG
    , float &local_mw
#endif
) {
    float v2 = vx * vx + vy * vy + vz * vz;
    float g_flow = (1.0f - bfpl) + bfpl * (sqrtf(v2) * rsqrtf(v2 + vspl2));
    float ew_eff = eta_w * g_flow;
    #pragma unroll
    for (int r = 0; r < K_SYN; ++r) {
#if REG_CE
        float cyv = cy_arr[r];
#else
        float cyv = ce_mL[b_ebase + r * n_mid + i].y;
#endif
        float d_rew = dl * cyv;
        float exp_g = __expf(-(ew_eff * fabsf(d_rew)));
        float sgn = (d_rew > 0.0f) ? 1.0f : ((d_rew < 0.0f) ? -1.0f : 0.0f);
#if REG_W
        float w_new = w_arr[r] * exp_g + w_scale * sgn * (1.0f - exp_g);
        w_arr[r] = w_new;
#else
        int bi = b_ebase + r * n_mid + i;
        float2 wk = wk_mL[bi];
        float w_new = wk.x * exp_g + w_scale * sgn * (1.0f - exp_g);
        wk.x = w_new;
        wk_mL[bi] = wk;
#endif
#if COLLECT_DIAG
        local_mw = fmaxf(local_mw, fabsf(w_new));
#endif
    }
}
#endif
"""
    kernel = r"""
extern "C" __global__ void __launch_bounds__(BLOCK_THREADS, MIN_BLKS) mac_v5_box768_chunk(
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
    const float* __restrict__ k_mL,
    float* __restrict__ W_mL,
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
    float* __restrict__ diag_max_w,
    const short* __restrict__ p2g_csr_off_u,
    const short* __restrict__ p2g_csr_n_u,
    const float* __restrict__ p2g_csr_w_u,
    float4* __restrict__ g_nforce,
    const short* __restrict__ p2g_sell_meta_u,
    const short* __restrict__ p2g_sell_n_u,
    const float* __restrict__ p2g_sell_w_u,
    int sell_stride,
    const float4* __restrict__ g2p_f4_u
) {
    int b = (int)blockIdx.x;
    if (b >= B) return;
    int tid = (int)threadIdx.x;

    __shared__ float sh_h[MAX_SRC];
#if SH_VEL
    __shared__ float sh_vel_x[MAX_MID];
    __shared__ float sh_vel_y[MAX_MID];
    __shared__ float sh_vel_z[MAX_MID];
#endif
    __shared__ float sh_fields[4 * FLD_STRIDE];
    #define sh_vx     (sh_fields)
    #define sh_vy     (sh_fields + FLD_STRIDE)
    #define sh_vz     (sh_fields + 2 * FLD_STRIDE)
    #define sh_p_grid (sh_fields + 3 * FLD_STRIDE)

#if !FROZEN_FLUID
    __shared__ float sh_fc_x[MAC_CELLS];
    __shared__ float sh_fc_y[MAC_CELLS];
    __shared__ float sh_fc_z[MAC_CELLS];
    __shared__ float sh_fc_d[MAC_CELLS];
#if !L2_NFORCE
    __shared__ float sh_scratch[4 * MAX_TIS];
    #define sh_nfx (sh_scratch)
    #define sh_nfy (sh_scratch + MAX_TIS)
    #define sh_nfz (sh_scratch + 2 * MAX_TIS)
    #define sh_nfd (sh_scratch + 3 * MAX_TIS)
    #if !FUSE_B_ZFWD
    #define sh_tmp_x (sh_scratch)
    #define sh_tmp_y (sh_scratch + MAC_CELLS)
    #define sh_tmp_z (sh_scratch + 2 * MAC_CELLS)
    #endif
#elif !FUSE_B_ZFWD
    __shared__ float sh_scratch[3 * MAC_CELLS];
    #define sh_tmp_x (sh_scratch)
    #define sh_tmp_y (sh_scratch + MAC_CELLS)
    #define sh_tmp_z (sh_scratch + 2 * MAC_CELLS)
#endif
#endif

    // Motor scalars (4 x 8 edges = Warp 0)
    __shared__ float sh_mu[MAX_A];
    __shared__ float sh_mth[MAX_A];
    __shared__ float sh_mhb[MAX_A];
    __shared__ float sh_mvelx[MAX_A];
    __shared__ float sh_mvely[MAX_A];
    __shared__ float sh_mvelz[MAX_A];
    __shared__ float sh_u_eff_m[MAX_A];
    __shared__ float sh_mw[MAX_A * K_SYN];
#if PLASTIC
    __shared__ float sh_mcx[MAX_A * K_SYN];
    __shared__ float sh_mcy[MAX_A * K_SYN];
#endif

    __shared__ float sh_lam_u, sh_lam_c, sh_lam_e, sh_eta_w, sh_w_scale;
    __shared__ float sh_lam_hb, sh_h_target, sh_eta_th, sh_lam_th, sh_lam_r;
    __shared__ float sh_nu, sh_gp, sh_cs, sh_mv, sh_ma;
    __shared__ float sh_cfpos, sh_cfneg, sh_jsat2, sh_calpha, sh_vsat2, sh_vsatpl2, sh_bfpl;
    __shared__ float sh_r_bar, sh_delta, sh_r_sum, sh_score_sum, sh_p_dc;
    __shared__ int sh_dead_sum, sh_act_sum, sh_g, sh_g_ebase, sh_b_ebase, sh_ww, sh_dticks;
    __shared__ int sh_has_push, sh_has_drag;

#if COLLECT_DIAG
    __shared__ float sh_wred[24];
    __shared__ float sh_wred2[24];
    __shared__ float sh_wmax[24];
    __shared__ double sh_acc_vx;
    __shared__ double sh_acc_vn;
    __shared__ float sh_max_w_blk;
#endif

    // Flat 1D per-slot registers
#if REG_W
    float w0[K_SYN];
#if NEU_PER_T == 3
    float w1[K_SYN];
    float w2[K_SYN];
#endif
#endif
#if REG_K
    float k0[K_SYN];
#endif
#if PLASTIC && REG_CE
    float cx0[K_SYN], cy0[K_SYN];
#if NEU_PER_T == 3
    float cx1[K_SYN], cy1[K_SYN];
    float cx2[K_SYN], cy2[K_SYN];
#endif
#endif
#if REG_STATE
    float u0, th0, hb0;
#else
    float u_dummy = 0.0f, th_dummy = 0.0f, hb_dummy = 0.0f;
#endif
#if SH_VEL
    #define VX_SLOT0 (sh_vel_x[tid])
    #define VY_SLOT0 (sh_vel_y[tid])
    #define VZ_SLOT0 (sh_vel_z[tid])
#if NEU_PER_T == 3
    #define VX_SLOT1 (sh_vel_x[tid + BLOCK_THREADS])
    #define VY_SLOT1 (sh_vel_y[tid + BLOCK_THREADS])
    #define VZ_SLOT1 (sh_vel_z[tid + BLOCK_THREADS])
    #define VX_SLOT2 (sh_vel_x[tid + 2 * BLOCK_THREADS])
    #define VY_SLOT2 (sh_vel_y[tid + 2 * BLOCK_THREADS])
    #define VZ_SLOT2 (sh_vel_z[tid + 2 * BLOCK_THREADS])
#endif
#else
    float vx0, vy0, vz0;
    #define VX_SLOT0 vx0
    #define VY_SLOT0 vy0
    #define VZ_SLOT0 vz0
#if NEU_PER_T == 3
    float vx1, vy1, vz1;
    float vx2, vy2, vz2;
    #define VX_SLOT1 vx1
    #define VY_SLOT1 vy1
    #define VZ_SLOT1 vz1
    #define VX_SLOT2 vx2
    #define VY_SLOT2 vy2
    #define VZ_SLOT2 vz2
#endif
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
        float cfp = c_f_pos_b[b], cfn = c_f_neg_b[b];
        sh_cfpos = cfp;
        sh_cfneg = cfn;
        sh_has_push = (cfp > 0.0f || cfn > 0.0f) ? 1 : 0;
        sh_has_drag = (cfp < 0.0f || cfn < 0.0f) ? 1 : 0;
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
        sh_g_ebase = g0 * (K_SYN * n_mid);
        sh_b_ebase = b * (K_SYN * n_mid);
        sh_ww = b % b_unit;
        sh_dticks = d_ticks_b[b];
#if COLLECT_DIAG
        sh_acc_vx = 0.0;
        sh_acc_vn = 0.0;
        sh_max_w_blk = diag_max_w ? diag_max_w[b] : 0.0f;
#endif
    }

    int b_eb_init = b * (K_SYN * n_mid);
    {
        int i = tid, bt = b * n_tis + i;
#if REG_STATE
        u0 = g_u[bt]; th0 = g_theta[bt]; hb0 = g_hbar[bt];
#endif
        VX_SLOT0 = g_vel_x[bt]; VY_SLOT0 = g_vel_y[bt]; VZ_SLOT0 = g_vel_z[bt];
        sh_h[p_dim + i] = g_h[bt];
        #pragma unroll
        for (int r = 0; r < K_SYN; ++r) {
            int bi = b_eb_init + r * n_mid + i;
#if REG_W
            w0[r] = W_mL[bi];
#endif
#if REG_K
            k0[r] = k_mL[bi];
#endif
#if PLASTIC && REG_CE
            float2 ce = ce_mL[bi];
            cx0[r] = ce.x; cy0[r] = ce.y;
#endif
        }
    }
#if NEU_PER_T == 3
    {
        int i = tid + BLOCK_THREADS, bt = b * n_tis + i;
        VX_SLOT1 = g_vel_x[bt]; VY_SLOT1 = g_vel_y[bt]; VZ_SLOT1 = g_vel_z[bt];
        sh_h[p_dim + i] = g_h[bt];
        #pragma unroll
        for (int r = 0; r < K_SYN; ++r) {
            int bi = b_eb_init + r * n_mid + i;
#if REG_W
            w1[r] = W_mL[bi];
#endif
#if PLASTIC && REG_CE
            float2 ce = ce_mL[bi];
            cx1[r] = ce.x; cy1[r] = ce.y;
#endif
        }
    }
    {
        int i = tid + 2 * BLOCK_THREADS, bt = b * n_tis + i;
        VX_SLOT2 = g_vel_x[bt]; VY_SLOT2 = g_vel_y[bt]; VZ_SLOT2 = g_vel_z[bt];
        sh_h[p_dim + i] = g_h[bt];
        #pragma unroll
        for (int r = 0; r < K_SYN; ++r) {
            int bi = b_eb_init + r * n_mid + i;
#if REG_W
            w2[r] = W_mL[bi];
#endif
#if PLASTIC && REG_CE
            float2 ce = ce_mL[bi];
            cx2[r] = ce.x; cy2[r] = ce.y;
#endif
        }
    }
#endif

    if (tid < a_dim * K_SYN) {
        int ai = b * (a_dim * K_SYN) + tid;
        sh_mw[tid] = W_aL[ai];
#if PLASTIC
        float2 ce = ce_aL[ai];
        sh_mcx[tid] = ce.x;
        sh_mcy[tid] = ce.y;
#endif
        if ((tid & 7) == 0) {
            int am_i = tid >> 3, ni = n_mid + am_i, bt = b * n_tis + ni;
            sh_mu[am_i] = g_u[bt];
            sh_mth[am_i] = g_theta[bt];
            sh_mhb[am_i] = g_hbar[bt];
            sh_mvelx[am_i] = g_vel_x[bt];
            sh_mvely[am_i] = g_vel_y[bt];
            sh_mvelz[am_i] = g_vel_z[bt];
            sh_h[p_dim + ni] = g_h[bt];
        }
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
    __syncthreads();

    bool has_push = (sh_has_push != 0);
    bool has_drag = (sh_has_drag != 0);
    int g0_c = sh_g, g_eb_c = sh_g_ebase, b_eb_c = sh_b_ebase;

#if !L2_NFORCE && !FROZEN_FLUID
    float* nf_x_ptr = sh_nfx; float* nf_y_ptr = sh_nfy; float* nf_z_ptr = sh_nfz; float* nf_d_ptr = sh_nfd;
#else
    float* nf_x_ptr = nullptr; float* nf_y_ptr = nullptr; float* nf_z_ptr = nullptr; float* nf_d_ptr = nullptr;
#endif
#if REG_K
    const float* k0_ptr = k0;
#else
    const float* k0_ptr = nullptr;
#endif
#if !REG_W
    float* w_dummy = nullptr;
#endif
#if !(PLASTIC && REG_CE)
    float* cx_dummy = nullptr; float* cy_dummy = nullptr;
#endif

    #pragma unroll 1
    for (int k = k_start; k < k_end; ++k) {
        if (tid < p_dim) {
            sh_h[tid] = omit_sensory ? 0.0f : obs_unit[(k * b_unit + sh_ww) * p_dim + tid];
        }
        __syncthreads();

        #pragma unroll 1
        for (int tau = 0; tau < sh_dticks; ++tau) {
            float hp_new0 = 0.0f;
#if NEU_PER_T == 3
            float hp_new1 = 0.0f, hp_new2 = 0.0f;
#endif
            float hpm_new = 0.0f;

            #define p_calpha sh_calpha
            #define p_vsat2  sh_vsat2
            #define p_lu     sh_lam_u
            #define p_lth    sh_lam_th
            #define p_eth    sh_eta_th
            #define p_htgt   sh_h_target
            #define p_lhb    sh_lam_hb
            #define p_lc     sh_lam_c
            #define p_le     sh_lam_e
            #define p_cfp    sh_cfpos
            #define p_cfn    sh_cfneg
            #define p_js2    sh_jsat2

            // --- Step A1: Mid Neurons -> zero-atomic nforce write ---
#if REG_W || (PLASTIC && REG_CE)
            hp_new0 = step_a1_neuron(
                b, tid, n_mid, g_eb_c, b_eb_c, VX_SLOT0, VY_SLOT0, VZ_SLOT0,
                p_calpha, p_vsat2, p_lu, p_lth, p_eth, p_htgt, p_lhb, p_lc, p_le, p_cfp, p_cfn, p_js2,
                has_drag, sh_h, syn_u4_mL, k_mL, wk_mL,
#if REG_W
                w0,
#else
                w_dummy,
#endif
                k0_ptr,
#if PLASTIC && REG_CE
                cx0, cy0,
#else
                cx_dummy, cy_dummy,
#endif
                ce_mL,
#if REG_STATE
                u0, th0, hb0,
#else
                u_dummy, th_dummy, hb_dummy,
#endif
                g_u, g_theta, g_hbar, n_tis, nf_x_ptr, nf_y_ptr, nf_z_ptr, nf_d_ptr, g_nforce
            );
#if NEU_PER_T == 3
            hp_new1 = step_a1_neuron(
                b, tid + BLOCK_THREADS, n_mid, g_eb_c, b_eb_c, VX_SLOT1, VY_SLOT1, VZ_SLOT1,
                p_calpha, p_vsat2, p_lu, p_lth, p_eth, p_htgt, p_lhb, p_lc, p_le, p_cfp, p_cfn, p_js2,
                has_drag, sh_h, syn_u4_mL, k_mL, wk_mL,
#if REG_W
                w1,
#else
                w_dummy,
#endif
                nullptr,
#if PLASTIC && REG_CE
                cx1, cy1,
#else
                cx_dummy, cy_dummy,
#endif
                ce_mL, u_dummy, th_dummy, hb_dummy, g_u, g_theta, g_hbar, n_tis,
                nf_x_ptr, nf_y_ptr, nf_z_ptr, nf_d_ptr, g_nforce
            );
            hp_new2 = step_a1_neuron(
                b, tid + 2 * BLOCK_THREADS, n_mid, g_eb_c, b_eb_c, VX_SLOT2, VY_SLOT2, VZ_SLOT2,
                p_calpha, p_vsat2, p_lu, p_lth, p_eth, p_htgt, p_lhb, p_lc, p_le, p_cfp, p_cfn, p_js2,
                has_drag, sh_h, syn_u4_mL, k_mL, wk_mL,
#if REG_W
                w2,
#else
                w_dummy,
#endif
                nullptr,
#if PLASTIC && REG_CE
                cx2, cy2,
#else
                cx_dummy, cy_dummy,
#endif
                ce_mL, u_dummy, th_dummy, hb_dummy, g_u, g_theta, g_hbar, n_tis,
                nf_x_ptr, nf_y_ptr, nf_z_ptr, nf_d_ptr, g_nforce
            );
#endif
#else
            #pragma unroll 1
            for (int loc = 0; loc < NEU_PER_T; ++loc) {
                int i = tid + loc * BLOCK_THREADS;
#if SH_VEL
                float vx_o = sh_vel_x[i], vy_o = sh_vel_y[i], vz_o = sh_vel_z[i];
#elif NEU_PER_T == 3
                float vx_o = (loc == 0) ? vx0 : ((loc == 1) ? vx1 : vx2);
                float vy_o = (loc == 0) ? vy0 : ((loc == 1) ? vy1 : vy2);
                float vz_o = (loc == 0) ? vz0 : ((loc == 1) ? vz1 : vz2);
#else
                float vx_o = vx0, vy_o = vy0, vz_o = vz0;
#endif
                float hp_v = step_a1_neuron(
                    b, i, n_mid, g_eb_c, b_eb_c, vx_o, vy_o, vz_o,
                    p_calpha, p_vsat2, p_lu, p_lth, p_eth, p_htgt, p_lhb, p_lc, p_le, p_cfp, p_cfn, p_js2,
                    has_drag, sh_h, syn_u4_mL, k_mL, wk_mL,
                    w_dummy, nullptr, cx_dummy, cy_dummy, ce_mL,
                    u_dummy, th_dummy, hb_dummy, g_u, g_theta, g_hbar, n_tis,
                    nf_x_ptr, nf_y_ptr, nf_z_ptr, nf_d_ptr, g_nforce
                );
#if NEU_PER_T == 3
                if (loc == 0) hp_new0 = hp_v;
                else if (loc == 1) hp_new1 = hp_v;
                else hp_new2 = hp_v;
#else
                hp_new0 = hp_v;
#endif
            }
#endif

            // --- Step A2: Warp 0 Motor Neurons -> zero-atomic nforce write ---
            if (tid < a_dim * K_SYN) {
                int am_i = tid >> 3, l8 = tid & 7, ni = n_mid + am_i;
                float vx_m = sh_mvelx[am_i], vy_m = sh_mvely[am_i], vz_m = sh_mvelz[am_i];
                float sc_m = rsqrtf(vx_m * vx_m + vy_m * vy_m + vz_m * vz_m + p_vsat2) * (p_calpha * INV_S16);
                short4 u4 = __ldg(&syn_u4_aL[g0_c * (a_dim * K_SYN) + tid]);
                float ks = __ldg(&k_syn_aL[b * (a_dim * K_SYN) + tid]);
                float dot_a = (vx_m * (float)u4.x + vy_m * (float)u4.y + vz_m * (float)u4.z) * sc_m;
                float md = dot_a;
                #pragma unroll
                for (int ow = 4; ow > 0; ow >>= 1) md = fmaxf(md, __shfl_xor_sync(0xffffffffu, md, ow));
                float e_r = __expf(dot_a - md);
                float eh = e_r * sh_h[(int)u4.w];
                float ke = ks * e_r;
                float a2m = ke * ke;
                float wke_m = ks * sh_mw[tid] * eh;
                float srm = wke_m;
#if !FROZEN_FLUID
                float jxm = wke_m * (float)u4.x, jym = wke_m * (float)u4.y, jzm = wke_m * (float)u4.z;
#endif
                #pragma unroll
                for (int ow = 4; ow > 0; ow >>= 1) {
                    a2m += __shfl_xor_sync(0xffffffffu, a2m, ow);
                    srm += __shfl_xor_sync(0xffffffffu, srm, ow);
#if !FROZEN_FLUID
                    jxm += __shfl_xor_sync(0xffffffffu, jxm, ow);
                    jym += __shfl_xor_sync(0xffffffffu, jym, ow);
                    jzm += __shfl_xor_sync(0xffffffffu, jzm, ow);
#endif
                }
                float inv_m = rsqrtf(fmaxf(a2m, 1e-12f));
                float um = (1.0f - p_lu) * sh_mu[am_i] + p_lu * (srm * inv_m);
                float thm = sh_mth[am_i], uem = um + thm, tum = fast_tanhf(uem);
                float hpm = fmaxf(tum, 0.0f), hbm = sh_mhb[am_i];
                hpm_new = hpm;
                if (l8 == 0) {
                    sh_mu[am_i] = um;
                    sh_mth[am_i] = (1.0f - p_lth) * thm + p_eth * (p_htgt - hpm);
                    sh_mhb[am_i] = (1.0f - p_lhb) * hbm + p_lhb * hpm;
                    sh_u_eff_m[am_i] = uem;
#if !FROZEN_FLUID
                    float hnm = fmaxf(-tum, 0.0f);
                    float push_m = (p_cfp > 0.0f ? p_cfp * hpm : 0.0f) + (p_cfn > 0.0f ? p_cfn * hnm : 0.0f);
                    float damp_m = (p_cfp < 0.0f ? -p_cfp * hpm : 0.0f) + (p_cfn < 0.0f ? -p_cfn * hnm : 0.0f);
                    float fx_m = 0.0f, fy_m = 0.0f, fz_m = 0.0f;
                    if (push_m > 0.0f) {
                        float sc_j = inv_m * INV_S16;
                        float jx = jxm * sc_j, jy = jym * sc_j, jz = jzm * sc_j;
                        float fs = push_m * rsqrtf(jx * jx + jy * jy + jz * jz + p_js2);
                        fx_m = jx * fs; fy_m = jy * fs; fz_m = jz * fs;
                    }
#if L2_NFORCE
                    g_nforce[b * n_tis + ni] = make_float4(fx_m, fy_m, fz_m, damp_m);
#else
                    sh_nfx[ni] = fx_m;
                    sh_nfy[ni] = fy_m;
                    sh_nfz[ni] = fz_m;
                    if (has_drag) sh_nfd[ni] = damp_m;
#endif
#endif
                }
#if PLASTIC
                float cx = (1.0f - p_lc) * sh_mcx[tid] + (p_lc * (hpm - hbm) * inv_m) * eh;
                float cy = (1.0f - p_le) * sh_mcy[tid] + p_le * cx;
                sh_mcx[tid] = cx;
                sh_mcy[tid] = cy;
#endif
            }

            // Barrier 1: sh_h reads done AND all nforce writes done!
            __syncthreads();

            sh_h[p_dim + tid] = hp_new0;
#if NEU_PER_T == 3
            sh_h[p_dim + tid + BLOCK_THREADS] = hp_new1;
            sh_h[p_dim + tid + 2 * BLOCK_THREADS] = hp_new2;
#endif
            if (tid < a_dim * K_SYN && (tid & 7) == 0) {
                sh_h[p_dim + n_mid + (tid >> 3)] = hpm_new;
            }

#if FROZEN_FLUID
            if (tau == sh_dticks - 1 && tid == 0) {
                int ww = sh_ww, rdy = (int)rdy_unit[k * b_unit + ww];
                int best_a = 0; float best_v = sh_u_eff_m[0];
                int pos_cnt = (best_v > 0.0f) ? 1 : 0;
                for (int a = 1; a < a_dim; ++a) {
                    float val = sh_u_eff_m[a];
                    if (val > 0.0f) ++pos_cnt;
                    if (val > best_v) { best_v = val; best_a = a; }
                }
                int hit = (rdy && (best_a == tgt_unit[k * b_unit + ww])) ? 1 : 0;
                float r_env = rdy ? (hit ? r_hit : r_miss) : r_off;
                sh_r_sum += r_env;
                if (score_mask && score_mask[k]) sh_score_sum += r_env;
                if (rdy) { if (best_v <= 0.0f) ++sh_dead_sum; sh_act_sum += pos_cnt; }
                if (rec_rew) rec_rew[k * B + b] = r_env;
                if (rec_cm) rec_cm[k * B + b] = (unsigned char)(rdy ? 1 : 0);
                if (rec_ht) rec_ht[k * B + b] = (unsigned char)hit;
                sh_delta = 0.0f;
                if (PLASTIC && rdy) {
                    float r_eff = shuf_mode ? shuf_r[k * B + b] : r_env;
                    sh_delta = r_eff - sh_r_bar;
                    sh_r_bar = (1.0f - sh_lam_r) * sh_r_bar + sh_lam_r * r_eff;
                }
            }
            __syncthreads();
#else
            // --- Zero-Atomic Paired SELL-32 or CSR P2G Gather into sh_fc_* ---
#if USE_SELL32
            {
                int wid = tid >> 5, lane = tid & 31;
                int meta_base = g0_c * 544;
                int s_base = g0_c * sell_stride;
                #pragma unroll 1
                for (int pass = 0; pass < 2; ++pass) {
                    int s = (pass == 0) ? wid : (15 - wid);
                    int c = (int)__ldg(&p2g_sell_meta_u[meta_base + (s << 5) + lane]);
                    if (!has_push && !has_drag) {
                        sh_fc_x[c] = 0.0f; sh_fc_y[c] = 0.0f; sh_fc_z[c] = 0.0f;
                        sh_fc_d[c] = 0.0f;
                    } else {
                        int soff = s_base + (((int)__ldg(&p2g_sell_meta_u[meta_base + 512 + s])) << 5) + lane;
                        int slen = (int)__ldg(&p2g_sell_meta_u[meta_base + 528 + s]);
                        float sx = 0.0f, sy = 0.0f, sz = 0.0f, sd = 0.0f;
                        if (!has_drag) {
#if SELL_UNROLL > 1
                            #pragma unroll SELL_UNROLL
#else
                            #pragma unroll 1
#endif
                            for (int e = 0; e < slen; ++e) {
                                int idx = soff + (e << 5);
                                int nid = (int)__ldg(&p2g_sell_n_u[idx]);
                                float w = __ldg(&p2g_sell_w_u[idx]);
#if L2_NFORCE
                                float4 nf = g_nforce[b * n_tis + nid];
                                sx += w * nf.x; sy += w * nf.y; sz += w * nf.z;
#else
                                sx += w * sh_nfx[nid]; sy += w * sh_nfy[nid]; sz += w * sh_nfz[nid];
#endif
                            }
                            sh_fc_x[c] = sx; sh_fc_y[c] = sy; sh_fc_z[c] = sz;
                        } else {
                            #pragma unroll 1
                            for (int e = 0; e < slen; ++e) {
                                int idx = soff + (e << 5);
                                int nid = (int)__ldg(&p2g_sell_n_u[idx]);
                                float w = __ldg(&p2g_sell_w_u[idx]);
#if L2_NFORCE
                                float4 nf = g_nforce[b * n_tis + nid];
                                if (has_push) { sx += w * nf.x; sy += w * nf.y; sz += w * nf.z; }
                                sd += w * nf.w;
#else
                                if (has_push) { sx += w * sh_nfx[nid]; sy += w * sh_nfy[nid]; sz += w * sh_nfz[nid]; }
                                sd += w * sh_nfd[nid];
#endif
                            }
                            sh_fc_x[c] = sx; sh_fc_y[c] = sy; sh_fc_z[c] = sz;
                            sh_fc_d[c] = sd;
                        }
                    }
                }
            }
#else
            for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
                if (!has_push && !has_drag) {
                    sh_fc_x[c] = 0.0f; sh_fc_y[c] = 0.0f; sh_fc_z[c] = 0.0f;
                    sh_fc_d[c] = 0.0f;
                } else {
                    int e0 = (int)__ldg(&p2g_csr_off_u[g0_c * 513 + c]);
                    int e1 = (int)__ldg(&p2g_csr_off_u[g0_c * 513 + c + 1]);
                    float sx = 0.0f, sy = 0.0f, sz = 0.0f, sd = 0.0f;
                    int csr_base = g0_c * 6176;
                    for (int e = e0; e < e1; ++e) {
                        int nid = (int)__ldg(&p2g_csr_n_u[csr_base + e]);
                        float w = __ldg(&p2g_csr_w_u[csr_base + e]);
#if L2_NFORCE
                        float4 nf = g_nforce[b * n_tis + nid];
                        if (has_push) { sx += w * nf.x; sy += w * nf.y; sz += w * nf.z; }
                        if (has_drag) { sd += w * nf.w; }
#else
                        if (has_push) { sx += w * sh_nfx[nid]; sy += w * sh_nfy[nid]; sz += w * sh_nfz[nid]; }
                        if (has_drag) { sd += w * sh_nfd[nid]; }
#endif
                    }
                    sh_fc_x[c] = sx; sh_fc_y[c] = sy; sh_fc_z[c] = sz;
                    if (has_drag) sh_fc_d[c] = sd;
                }
            }
#endif
            // Barrier 2: sh_fc_* ready AND sh_scratch safe to reuse as sh_tmp_*
            __syncthreads();

#if FUSE_B_ZFWD
            {
                float r_b[8];
                int f = tid >> 6, line = tid & 63, base = line << 3;
                float om_nu = 1.0f - sh_nu, ma = sh_ma;
                if (tid < 256) {
                    if (f == 3) {
                        float om_gp = 1.0f - sh_gp;
                        float4 v0 = *reinterpret_cast<const float4*>(&sh_p_grid[base]);
                        float4 v1 = *reinterpret_cast<const float4*>(&sh_p_grid[base + 4]);
                        r_b[0] = om_gp * v0.x; r_b[1] = om_gp * v0.y; r_b[2] = om_gp * v0.z; r_b[3] = om_gp * v0.w;
                        r_b[4] = om_gp * v1.x; r_b[5] = om_gp * v1.y; r_b[6] = om_gp * v1.z; r_b[7] = om_gp * v1.w;
                    } else {
                        int ix = line >> 3, iy = line & 7;
                        if ((f == 0 && ix == 0) || (f == 1 && iy == 0)) {
                            #pragma unroll
                            for (int iz = 0; iz < 8; ++iz) r_b[iz] = 0.0f;
                        } else {
                            int q_base = (ix - 1) * 64 + (iy << 3);
                            #pragma unroll
                            for (int iz = 0; iz < 8; ++iz) {
                                if (f == 2 && iz == 0) r_b[iz] = 0.0f;
                                else if (f == 0) step_b_face_vx(q_base + iz, om_nu, ma, has_drag, sh_vx, sh_vy, sh_vz, sh_fc_x, sh_fc_d, r_b[iz]);
                                else if (f == 1) step_b_face_vy(ix, iy, iz, om_nu, ma, has_drag, sh_vx, sh_vy, sh_vz, sh_fc_y, sh_fc_d, r_b[iz]);
                                else step_b_face_vz(ix, iy, iz, om_nu, ma, has_drag, sh_vx, sh_vy, sh_vz, sh_fc_z, sh_fc_d, r_b[iz]);
                            }
                        }
                    }
                }
                __syncthreads();
                if (tid < 256) {
                    float* dst_ptr = sh_fields + f * FLD_STRIDE + base;
                    if (f == 2) { r_b[0] = 0.0f; dst1_sym(r_b); }
                    else if (!(f == 0 && (line >> 3) == 0) && !(f == 1 && (line & 7) == 0)) { dct2_fwd(r_b); }
                    *reinterpret_cast<float4*>(dst_ptr)     = make_float4(r_b[0], r_b[1], r_b[2], r_b[3]);
                    *reinterpret_cast<float4*>(dst_ptr + 4) = make_float4(r_b[4], r_b[5], r_b[6], r_b[7]);
                }
                __syncthreads();
            }
#else
            {
                float om_nu = 1.0f - sh_nu, ma = sh_ma;
#if STEPB_2PASS
                for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
                    int ix = c >> 6, iy = (c >> 3) & 7, iz = c & 7;
                    float vx_o = 0.0f;
                    if (ix >= 1) {
                        int cm = c - 64, iyp = (iy + 1) & 7, izp = (iz + 1) & 7;
                        float uy = 0.25f * (sh_vy[cm] + sh_vy[c] + sh_vy[((ix - 1) << 6) | (iyp << 3) | iz] + sh_vy[(ix << 6) | (iyp << 3) | iz]);
                        float uz = 0.25f * (sh_vz[cm] + sh_vz[c] + sh_vz[((ix - 1) << 6) | (iy << 3) | izp] + sh_vz[(ix << 6) | (iy << 3) | izp]);
                        float avx = sample_vx_fast(
                            sh_vx,
                            fminf(1.0f, fmaxf(0.0f, (float)ix * 0.125f - ma * sh_vx[c])),
                            fminf(1.0f, fmaxf(0.0f, ((float)iy + 0.5f) * 0.125f - ma * uy)),
                            fminf(1.0f, fmaxf(0.0f, ((float)iz + 0.5f) * 0.125f - ma * uz))
                        );
                        vx_o = om_nu * (has_drag ? __expf(-0.5f * (sh_fc_d[cm] + sh_fc_d[c])) : 1.0f) * avx + 0.5f * (sh_fc_x[cm] + sh_fc_x[c]);
                    }
                    sh_tmp_x[c] = vx_o;
                    float vy_o = 0.0f;
                    if (iy >= 1) {
                        int cm = c - 8, ixp = (ix + 1) & 7, izp = (iz + 1) & 7;
                        float ux = 0.25f * (sh_vx[cm] + sh_vx[c] + sh_vx[(ixp << 6) | ((iy - 1) << 3) | iz] + sh_vx[(ixp << 6) | (iy << 3) | iz]);
                        float uz = 0.25f * (sh_vz[cm] + sh_vz[c] + sh_vz[(ix << 6) | ((iy - 1) << 3) | izp] + sh_vz[(ix << 6) | (iy << 3) | izp]);
                        float avy = sample_vy_fast(
                            sh_vy,
                            fminf(1.0f, fmaxf(0.0f, ((float)ix + 0.5f) * 0.125f - ma * ux)),
                            fminf(1.0f, fmaxf(0.0f, (float)iy * 0.125f - ma * sh_vy[c])),
                            fminf(1.0f, fmaxf(0.0f, ((float)iz + 0.5f) * 0.125f - ma * uz))
                        );
                        vy_o = om_nu * (has_drag ? __expf(-0.5f * (sh_fc_d[cm] + sh_fc_d[c])) : 1.0f) * avy + 0.5f * (sh_fc_y[cm] + sh_fc_y[c]);
                    }
                    sh_tmp_y[c] = vy_o;
                    float vz_o = 0.0f;
                    if (iz >= 1) {
                        int cm = c - 1, ixp = (ix + 1) & 7, iyp = (iy + 1) & 7;
                        float ux = 0.25f * (sh_vx[cm] + sh_vx[c] + sh_vx[(ixp << 6) | (iy << 3) | (iz - 1)] + sh_vx[(ixp << 6) | (iy << 3) | iz]);
                        float uy = 0.25f * (sh_vy[cm] + sh_vy[c] + sh_vy[(ix << 6) | (iyp << 3) | (iz - 1)] + sh_vy[(ix << 6) | (iyp << 3) | iz]);
                        float avz = sample_vz_fast(
                            sh_vz,
                            fminf(1.0f, fmaxf(0.0f, ((float)ix + 0.5f) * 0.125f - ma * ux)),
                            fminf(1.0f, fmaxf(0.0f, ((float)iy + 0.5f) * 0.125f - ma * uy)),
                            fminf(1.0f, fmaxf(0.0f, (float)iz * 0.125f - ma * sh_vz[c]))
                        );
                        vz_o = om_nu * (has_drag ? __expf(-0.5f * (sh_fc_d[cm] + sh_fc_d[c])) : 1.0f) * avz + 0.5f * (sh_fc_z[cm] + sh_fc_z[c]);
                    }
                    sh_tmp_z[c] = vz_o;
                }
#else
                for (int q = tid; q < 1344; q += BLOCK_THREADS) {
                    if (q < 448) {
                        float out_v;
                        step_b_face_vx(q, om_nu, ma, has_drag, sh_vx, sh_vy, sh_vz, sh_fc_x, sh_fc_d, out_v);
                        sh_tmp_x[q + 64] = out_v;
                    } else if (q < 896) {
                        int q1 = q - 448;
                        int iy = (q1 >> 6) + 1, ix = (q1 >> 3) & 7, iz = q1 & 7;
                        float out_v;
                        step_b_face_vy(ix, iy, iz, om_nu, ma, has_drag, sh_vx, sh_vy, sh_vz, sh_fc_y, sh_fc_d, out_v);
                        sh_tmp_y[mac_idx(ix, iy, iz)] = out_v;
                    } else {
                        int q2 = q - 896;
                        int iz = (q2 >> 6) + 1, ix = (q2 >> 3) & 7, iy = q2 & 7;
                        float out_v;
                        step_b_face_vz(ix, iy, iz, om_nu, ma, has_drag, sh_vx, sh_vy, sh_vz, sh_fc_z, sh_fc_d, out_v);
                        sh_tmp_z[mac_idx(ix, iy, iz)] = out_v;
                    }
                }
#endif
                __syncthreads();

                // z_fwd (zero warp divergence f = tid >> 6 + float4)
                if (tid < 256) {
                    int f = tid >> 6, line = tid & 63, base = line << 3;
                    float* dst_ptr = sh_fields + f * FLD_STRIDE + base;
                    if ((f == 0 && (line >> 3) == 0) || (f == 1 && (line & 7) == 0)) {
                        *reinterpret_cast<float4*>(dst_ptr)     = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        *reinterpret_cast<float4*>(dst_ptr + 4) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    } else {
                        const float* src_ptr = (f == 0) ? sh_tmp_x : ((f == 1) ? sh_tmp_y : ((f == 2) ? sh_tmp_z : sh_p_grid));
                        float4 v0 = *reinterpret_cast<const float4*>(&src_ptr[base]);
                        float4 v1 = *reinterpret_cast<const float4*>(&src_ptr[base + 4]);
                        float r[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
                        if (f == 2) { r[0] = 0.0f; dst1_sym(r); }
                        else if (f == 3) {
                            float om_gp = 1.0f - sh_gp;
                            #pragma unroll
                            for (int t = 0; t < 8; ++t) r[t] *= om_gp;
                            dct2_fwd(r);
                        } else { dct2_fwd(r); }
                        *reinterpret_cast<float4*>(dst_ptr)     = make_float4(r[0], r[1], r[2], r[3]);
                        *reinterpret_cast<float4*>(dst_ptr + 4) = make_float4(r[4], r[5], r[6], r[7]);
                    }
                }
                __syncthreads();
            }
#endif

            // y_fwd (zero warp divergence f = tid >> 6)
            if (tid < 256) {
                int f = tid >> 6, line = tid & 63;
                int base = f * FLD_STRIDE + ((line >> 3) << 6) + (line & 7);
                if ((f == 0 && (line >> 3) == 0) || (f == 2 && (line & 7) == 0)) {
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) sh_fields[base + (t << 3)] = 0.0f;
                } else {
                    float r[8];
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) r[t] = sh_fields[base + (t << 3)];
                    if (f == 1) { r[0] = 0.0f; dst1_sym(r); } else { dct2_fwd(r); }
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) sh_fields[base + (t << 3)] = r[t];
                }
            }
            __syncthreads();

#if X_FUSED
            // Fused x_fwd + visc + div + Helmholtz + grad + x_inv (warp-shuffle across f=tid&3)
            if (tid < 256) {
                int line = tid >> 2, f = tid & 3;
                int ky = line >> 3, kz = line & 7;
                int col_base = f * FLD_STRIDE + line;
                float r[8];
                #pragma unroll
                for (int t = 0; t < 8; ++t) r[t] = sh_fields[col_base + (t << 6)];
                float mv = sh_mv, p_dc = 0.0f;
                if (f == 0) {
                    r[0] = 0.0f; dst1_sym(r);
                    float lyz = c_lam_N[ky] + c_lam_N[kz];
                    #pragma unroll
                    for (int m = 1; m < 8; ++m) r[m] = __fdividef(r[m], 1.0f + mv * (c_lam_D[m - 1] + lyz));
                } else if (f == 1) {
                    if (ky == 0) {
                        #pragma unroll
                        for (int m = 0; m < 8; ++m) r[m] = 0.0f;
                    } else {
                        dct2_fwd(r); float lyz = c_lam_D[ky - 1] + c_lam_N[kz];
                        #pragma unroll
                        for (int m = 0; m < 8; ++m) r[m] = __fdividef(r[m], 1.0f + mv * (c_lam_N[m] + lyz));
                    }
                } else if (f == 2) {
                    if (kz == 0) {
                        #pragma unroll
                        for (int m = 0; m < 8; ++m) r[m] = 0.0f;
                    } else {
                        dct2_fwd(r); float lyz = c_lam_N[ky] + c_lam_D[kz - 1];
                        #pragma unroll
                        for (int m = 0; m < 8; ++m) r[m] = __fdividef(r[m], 1.0f + mv * (c_lam_N[m] + lyz));
                    }
                } else { dct2_fwd(r); p_dc = r[0]; }

                int lane4_base = tid & 28;
                float cs = sh_cs, gsc = (cs <= 1.0f) ? cs : 1.0f;
                float inv_cs = (cs <= 1.0f) ? 1.0f : __fdividef(1.0f, cs);
                float lnyz = c_lam_N[ky] + c_lam_N[kz];
                float dy_vy = (ky >= 1) ? c_dx_eig[ky - 1] : 0.0f;
                float dz_vz = (kz >= 1) ? c_dx_eig[kz - 1] : 0.0f;
                #pragma unroll
                for (int m = 0; m < 8; ++m) {
                    float mvx = __shfl_sync(0xffffffffu, r[m], lane4_base | 0);
                    float mvy = __shfl_sync(0xffffffffu, r[m], lane4_base | 1);
                    float mvz = __shfl_sync(0xffffffffu, r[m], lane4_base | 2);
                    float ap  = __shfl_sync(0xffffffffu, r[m], lane4_base | 3);
                    float dx_vx = (m >= 1) ? c_dx_eig[m - 1] : 0.0f;
                    float dv = dx_vx * mvx + dy_vy * mvy + dz_vz * mvz;
                    float q_h;
                    if (m == 0 && line == 0) q_h = (cs <= 1.0f) ? ap : 0.0f;
                    else {
                        float lam = c_lam_N[m] + lnyz;
                        if (cs <= 1.0f) q_h = __fdividef(ap - cs * dv, 1.0f + (cs * cs) * lam);
                        else q_h = __fdividef(ap * inv_cs - dv, inv_cs * inv_cs + lam);
                    }
                    if (f == 0) r[m] = (m == 0) ? 0.0f : (r[m] + gsc * dx_vx * q_h);
                    else if (f == 1) r[m] = (ky == 0) ? 0.0f : (r[m] + gsc * dy_vy * q_h);
                    else if (f == 2) r[m] = (kz == 0) ? 0.0f : (r[m] + gsc * dz_vz * q_h);
                    else r[m] = (cs <= 1.0f) ? q_h : ((m == 0 && line == 0) ? p_dc : (q_h * inv_cs));
                }
                if (f == 0) dst1_sym(r);
                else if (f == 1) { if (ky != 0) dct2_inv(r); }
                else if (f == 2) { if (kz != 0) dct2_inv(r); }
                else dct2_inv(r);
                #pragma unroll
                for (int t = 0; t < 8; ++t) sh_fields[col_base + (t << 6)] = r[t];
            }
            __syncthreads();
#else
            // Zero-divergence x_fwd + visc -> div+Helmholtz -> grad+x_inv (f = tid >> 6)
            if (tid < 256) {
                int f = tid >> 6, line = tid & 63, ky = line >> 3, kz = line & 7;
                int col_base = f * FLD_STRIDE + line;
                float r[8];
                #pragma unroll
                for (int t = 0; t < 8; ++t) r[t] = sh_fields[col_base + (t << 6)];
                float mv = sh_mv;
                if (f == 0) {
                    r[0] = 0.0f; dst1_sym(r);
                    float lyz = c_lam_N[ky] + c_lam_N[kz];
                    #pragma unroll
                    for (int m = 1; m < 8; ++m) r[m] = __fdividef(r[m], 1.0f + mv * (c_lam_D[m - 1] + lyz));
                } else if (f == 1) {
                    if (ky == 0) {
                        #pragma unroll
                        for (int m = 0; m < 8; ++m) r[m] = 0.0f;
                    } else {
                        dct2_fwd(r); float lyz = c_lam_D[ky - 1] + c_lam_N[kz];
                        #pragma unroll
                        for (int m = 0; m < 8; ++m) r[m] = __fdividef(r[m], 1.0f + mv * (c_lam_N[m] + lyz));
                    }
                } else if (f == 2) {
                    if (kz == 0) {
                        #pragma unroll
                        for (int m = 0; m < 8; ++m) r[m] = 0.0f;
                    } else {
                        dct2_fwd(r); float lyz = c_lam_N[ky] + c_lam_D[kz - 1];
                        #pragma unroll
                        for (int m = 0; m < 8; ++m) r[m] = __fdividef(r[m], 1.0f + mv * (c_lam_N[m] + lyz));
                    }
                } else { dct2_fwd(r); if (line == 0) sh_p_dc = r[0]; }
                #pragma unroll
                for (int m = 0; m < 8; ++m) sh_fields[col_base + (m << 6)] = r[m];
            }
            __syncthreads();

            for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
                int kx = c >> 6, ky = (c >> 3) & 7, kz = c & 7;
                float dv = (kx >= 1 ? c_dx_eig[kx - 1] * sh_vx[c] : 0.0f)
                         + (ky >= 1 ? c_dx_eig[ky - 1] * sh_vy[c] : 0.0f)
                         + (kz >= 1 ? c_dx_eig[kz - 1] * sh_vz[c] : 0.0f);
                float ap = sh_p_grid[c], cs = sh_cs, q_h;
                if (c == 0) q_h = (cs <= 1.0f) ? ap : 0.0f;
                else {
                    float lam = c_lam_N[kx] + c_lam_N[ky] + c_lam_N[kz];
                    if (cs <= 1.0f) q_h = __fdividef(ap - cs * dv, 1.0f + (cs * cs) * lam);
                    else { float inv_cs = __fdividef(1.0f, cs); q_h = __fdividef(ap * inv_cs - dv, inv_cs * inv_cs + lam); }
                }
                sh_tmp_x[c] = q_h;
            }
            __syncthreads();

            if (tid < 256) {
                int f = tid >> 6, line = tid & 63, ky = line >> 3, kz = line & 7;
                int col_base = f * FLD_STRIDE + line;
                float cs = sh_cs, gsc = (cs <= 1.0f) ? cs : 1.0f;
                float r[8];
                if (f == 0) {
                    r[0] = 0.0f;
                    #pragma unroll
                    for (int m = 1; m < 8; ++m) { int idx = (m << 6) | line; r[m] = sh_vx[idx] + gsc * c_dx_eig[m - 1] * sh_tmp_x[idx]; }
                    dst1_sym(r);
                } else if (f == 1) {
                    if (ky == 0) {
                        #pragma unroll
                        for (int m = 0; m < 8; ++m) r[m] = 0.0f;
                    } else {
                        float gky = gsc * c_dx_eig[ky - 1];
                        #pragma unroll
                        for (int m = 0; m < 8; ++m) { int idx = (m << 6) | line; r[m] = sh_vy[idx] + gky * sh_tmp_x[idx]; }
                        dct2_inv(r);
                    }
                } else if (f == 2) {
                    if (kz == 0) {
                        #pragma unroll
                        for (int m = 0; m < 8; ++m) r[m] = 0.0f;
                    } else {
                        float gkz = gsc * c_dx_eig[kz - 1];
                        #pragma unroll
                        for (int m = 0; m < 8; ++m) { int idx = (m << 6) | line; r[m] = sh_vz[idx] + gkz * sh_tmp_x[idx]; }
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
                for (int t = 0; t < 8; ++t) sh_fields[col_base + (t << 6)] = r[t];
            }
            __syncthreads();
#endif

            // y_inv (zero warp divergence f = tid >> 6)
            if (tid < 256) {
                int f = tid >> 6, line = tid & 63;
                int base = f * FLD_STRIDE + ((line >> 3) << 6) + (line & 7);
                if ((f == 0 && (line >> 3) == 0) || (f == 2 && (line & 7) == 0)) {
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) sh_fields[base + (t << 3)] = 0.0f;
                } else {
                    float r[8];
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) r[t] = sh_fields[base + (t << 3)];
                    if (f == 1) { r[0] = 0.0f; dst1_sym(r); r[0] = 0.0f; } else { dct2_inv(r); }
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) sh_fields[base + (t << 3)] = r[t];
                }
            }
            __syncthreads();

            // z_inv (float4 + zero divergence) + free tid==0 trial commit & sh_delta
            if (tid < 256) {
                int f = tid >> 6, line = tid & 63, base = line << 3;
                float* ptr = sh_fields + f * FLD_STRIDE + base;
                if ((f == 0 && (line >> 3) == 0) || (f == 1 && (line & 7) == 0)) {
                    *reinterpret_cast<float4*>(ptr)     = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    *reinterpret_cast<float4*>(ptr + 4) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                } else {
                    float4 v0 = *reinterpret_cast<const float4*>(ptr);
                    float4 v1 = *reinterpret_cast<const float4*>(ptr + 4);
                    float r[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
                    if (f == 2) { r[0] = 0.0f; dst1_sym(r); r[0] = 0.0f; } else { dct2_inv(r); }
                    *reinterpret_cast<float4*>(ptr)     = make_float4(r[0], r[1], r[2], r[3]);
                    *reinterpret_cast<float4*>(ptr + 4) = make_float4(r[4], r[5], r[6], r[7]);
                }
            }
            if (tau == sh_dticks - 1 && tid == 0) {
                int ww = sh_ww, rdy = (int)rdy_unit[k * b_unit + ww];
                int best_a = 0; float best_v = sh_u_eff_m[0];
                int pos_cnt = (best_v > 0.0f) ? 1 : 0;
                for (int a = 1; a < a_dim; ++a) {
                    float val = sh_u_eff_m[a];
                    if (val > 0.0f) ++pos_cnt;
                    if (val > best_v) { best_v = val; best_a = a; }
                }
                int hit = (rdy && (best_a == tgt_unit[k * b_unit + ww])) ? 1 : 0;
                float r_env = rdy ? (hit ? r_hit : r_miss) : r_off;
                sh_r_sum += r_env;
                if (score_mask && score_mask[k]) sh_score_sum += r_env;
                if (rdy) { if (best_v <= 0.0f) ++sh_dead_sum; sh_act_sum += pos_cnt; }
                if (rec_rew) rec_rew[k * B + b] = r_env;
                if (rec_cm) rec_cm[k * B + b] = (unsigned char)(rdy ? 1 : 0);
                if (rec_ht) rec_ht[k * B + b] = (unsigned char)hit;
                sh_delta = 0.0f;
                if (PLASTIC && rdy) {
                    float r_eff = shuf_mode ? shuf_r[k * B + b] : r_env;
                    sh_delta = r_eff - sh_r_bar;
                    sh_r_bar = (1.0f - sh_lam_r) * sh_r_bar + sh_lam_r * r_eff;
                }
            }
            __syncthreads();
#endif

            // --- Step E: Barrier-Free G2P Velocity Sampling ---
#if COLLECT_DIAG
            float dvx = 0.0f, dvn = 0.0f;
#endif
#if USE_ZB_G2P
            g2p_from_f4(sh_vx, sh_vy, sh_vz, g2p_f4_u, g0_c, tid, VX_SLOT0, VY_SLOT0, VZ_SLOT0);
#else
            g2p_from_pos(sh_vx, sh_vy, sh_vz, pos_src_u, g0_c, n_src, p_dim, tid, VX_SLOT0, VY_SLOT0, VZ_SLOT0);
#endif
#if COLLECT_DIAG
            dvx += VX_SLOT0; dvn += sqrtf(VX_SLOT0 * VX_SLOT0 + VY_SLOT0 * VY_SLOT0 + VZ_SLOT0 * VZ_SLOT0);
#endif
#if NEU_PER_T == 3
#if USE_ZB_G2P
            g2p_from_f4(sh_vx, sh_vy, sh_vz, g2p_f4_u, g0_c, tid + BLOCK_THREADS, VX_SLOT1, VY_SLOT1, VZ_SLOT1);
            g2p_from_f4(sh_vx, sh_vy, sh_vz, g2p_f4_u, g0_c, tid + 2 * BLOCK_THREADS, VX_SLOT2, VY_SLOT2, VZ_SLOT2);
#else
            g2p_from_pos(sh_vx, sh_vy, sh_vz, pos_src_u, g0_c, n_src, p_dim, tid + BLOCK_THREADS, VX_SLOT1, VY_SLOT1, VZ_SLOT1);
            g2p_from_pos(sh_vx, sh_vy, sh_vz, pos_src_u, g0_c, n_src, p_dim, tid + 2 * BLOCK_THREADS, VX_SLOT2, VY_SLOT2, VZ_SLOT2);
#endif
#if COLLECT_DIAG
            dvx += VX_SLOT1 + VX_SLOT2;
            dvn += sqrtf(VX_SLOT1 * VX_SLOT1 + VY_SLOT1 * VY_SLOT1 + VZ_SLOT1 * VZ_SLOT1)
                 + sqrtf(VX_SLOT2 * VX_SLOT2 + VY_SLOT2 * VY_SLOT2 + VZ_SLOT2 * VZ_SLOT2);
#endif
#endif
            float m_vxn = 0.0f, m_vyn = 0.0f, m_vzn = 0.0f;
            if (tid < a_dim * K_SYN) {
                int am_i = tid >> 3, l8 = tid & 7;
                if (l8 == 0) {
#if USE_ZB_G2P
                    g2p_from_f4(sh_vx, sh_vy, sh_vz, g2p_f4_u, g0_c, n_mid + am_i, m_vxn, m_vyn, m_vzn);
#else
                    g2p_from_pos(sh_vx, sh_vy, sh_vz, pos_src_u, g0_c, n_src, p_dim, n_mid + am_i, m_vxn, m_vyn, m_vzn);
#endif
                    sh_mvelx[am_i] = m_vxn; sh_mvely[am_i] = m_vyn; sh_mvelz[am_i] = m_vzn;
#if COLLECT_DIAG
                    dvx += m_vxn; dvn += sqrtf(m_vxn * m_vxn + m_vyn * m_vyn + m_vzn * m_vzn);
#endif
                }
                int leader = am_i << 3;
                m_vxn = __shfl_sync(0xffffffffu, m_vxn, leader);
                m_vyn = __shfl_sync(0xffffffffu, m_vyn, leader);
                m_vzn = __shfl_sync(0xffffffffu, m_vzn, leader);
            }

#if COLLECT_DIAG
            for (int off_w = 16; off_w > 0; off_w >>= 1) {
                dvx += __shfl_down_sync(0xffffffffu, dvx, off_w);
                dvn += __shfl_down_sync(0xffffffffu, dvn, off_w);
            }
            if ((tid & 31) == 0) { sh_wred[tid >> 5] = dvx; sh_wred2[tid >> 5] = dvn; }
            __syncthreads();
            if (tid == 0) {
                float svx = 0.0f, svn = 0.0f; int n_warps = BLOCK_THREADS >> 5;
                for (int w = 0; w < n_warps; ++w) { svx += sh_wred[w]; svn += sh_wred2[w]; }
                float inv_n = 1.0f / (float)n_tis;
                sh_acc_vx += (double)(svx * inv_n); sh_acc_vn += (double)(svn * inv_n);
            }
#endif

#if PLASTIC
            if (tau == sh_dticks - 1) {
                float dl = sh_delta;
                if (dl != 0.0f) {
#if COLLECT_DIAG
                    float local_mw = 0.0f;
#endif
                    float p_bfpl = sh_bfpl, p_ew = sh_eta_w, p_ws = sh_w_scale, vspl2 = sh_vsatpl2;
#if REG_W || REG_CE
                    plastic_update_neuron(
                        tid, n_mid, b_eb_c, VX_SLOT0, VY_SLOT0, VZ_SLOT0, dl, p_bfpl, p_ew, p_ws, vspl2,
#if REG_W
                        w0,
#else
                        w_dummy,
#endif
#if REG_CE
                        cy0,
#else
                        cy_dummy,
#endif
                        wk_mL, ce_mL
#if COLLECT_DIAG
                        , local_mw
#endif
                    );
#if NEU_PER_T == 3
                    plastic_update_neuron(
                        tid + BLOCK_THREADS, n_mid, b_eb_c, VX_SLOT1, VY_SLOT1, VZ_SLOT1, dl, p_bfpl, p_ew, p_ws, vspl2,
#if REG_W
                        w1,
#else
                        w_dummy,
#endif
#if REG_CE
                        cy1,
#else
                        cy_dummy,
#endif
                        wk_mL, ce_mL
#if COLLECT_DIAG
                        , local_mw
#endif
                    );
                    plastic_update_neuron(
                        tid + 2 * BLOCK_THREADS, n_mid, b_eb_c, VX_SLOT2, VY_SLOT2, VZ_SLOT2, dl, p_bfpl, p_ew, p_ws, vspl2,
#if REG_W
                        w2,
#else
                        w_dummy,
#endif
#if REG_CE
                        cy2,
#else
                        cy_dummy,
#endif
                        wk_mL, ce_mL
#if COLLECT_DIAG
                        , local_mw
#endif
                    );
#endif
#else
                    #pragma unroll 1
                    for (int loc = 0; loc < NEU_PER_T; ++loc) {
                        int i = tid + loc * BLOCK_THREADS;
#if SH_VEL
                        float vx = sh_vel_x[i], vy = sh_vel_y[i], vz = sh_vel_z[i];
#elif NEU_PER_T == 3
                        float vx = (loc == 0) ? vx0 : ((loc == 1) ? vx1 : vx2);
                        float vy = (loc == 0) ? vy0 : ((loc == 1) ? vy1 : vy2);
                        float vz = (loc == 0) ? vz0 : ((loc == 1) ? vz1 : vz2);
#else
                        float vx = vx0, vy = vy0, vz = vz0;
#endif
                        plastic_update_neuron(
                            i, n_mid, b_eb_c, vx, vy, vz, dl, p_bfpl, p_ew, p_ws, vspl2,
                            w_dummy, cy_dummy, wk_mL, ce_mL
#if COLLECT_DIAG
                            , local_mw
#endif
                        );
                    }
#endif
                    if (tid < a_dim * K_SYN) {
                        float v2 = m_vxn * m_vxn + m_vyn * m_vyn + m_vzn * m_vzn;
                        float g_flow = (1.0f - p_bfpl) + p_bfpl * (sqrtf(v2) * rsqrtf(v2 + vspl2));
                        float ew_eff = p_ew * g_flow;
                        float d_rew = dl * sh_mcy[tid];
                        float exp_g = __expf(-(ew_eff * fabsf(d_rew)));
                        float sgn = (d_rew > 0.0f) ? 1.0f : ((d_rew < 0.0f) ? -1.0f : 0.0f);
                        float w_new = sh_mw[tid] * exp_g + p_ws * sgn * (1.0f - exp_g);
                        sh_mw[tid] = w_new;
#if COLLECT_DIAG
                        local_mw = fmaxf(local_mw, fabsf(w_new));
#endif
                    }
#if COLLECT_DIAG
                    for (int off_w = 16; off_w > 0; off_w >>= 1) local_mw = fmaxf(local_mw, __shfl_down_sync(0xffffffffu, local_mw, off_w));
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
            }
#endif
        }
    }

    // Write final state cleanly at chunk end
    {
        int i = tid, bt = b * n_tis + i;
#if PLASTIC
        int b_eb = b_eb_c + i;
        #pragma unroll
        for (int r = 0; r < K_SYN; ++r) {
#if REG_W
            W_mL[b_eb + r * n_mid] = w0[r];
#endif
#if REG_CE
            ce_mL[b_eb + r * n_mid] = make_float2(cx0[r], cy0[r]);
#endif
        }
#endif
#if REG_STATE
        g_u[bt] = u0; g_theta[bt] = th0; g_hbar[bt] = hb0;
#endif
        g_h[bt] = sh_h[p_dim + i];
        g_p[bt] = sample_p_from_pos(sh_p_grid, pos_src_u, g0_c, n_src, p_dim, i);
        g_vel_x[bt] = VX_SLOT0; g_vel_y[bt] = VY_SLOT0; g_vel_z[bt] = VZ_SLOT0;
    }
#if NEU_PER_T == 3
    {
        int i = tid + BLOCK_THREADS, bt = b * n_tis + i;
#if PLASTIC
        int b_eb = b_eb_c + i;
        #pragma unroll
        for (int r = 0; r < K_SYN; ++r) {
#if REG_W
            W_mL[b_eb + r * n_mid] = w1[r];
#endif
#if REG_CE
            ce_mL[b_eb + r * n_mid] = make_float2(cx1[r], cy1[r]);
#endif
        }
#endif
        g_h[bt] = sh_h[p_dim + i];
        g_p[bt] = sample_p_from_pos(sh_p_grid, pos_src_u, g0_c, n_src, p_dim, i);
        g_vel_x[bt] = VX_SLOT1; g_vel_y[bt] = VY_SLOT1; g_vel_z[bt] = VZ_SLOT1;
    }
    {
        int i = tid + 2 * BLOCK_THREADS, bt = b * n_tis + i;
#if PLASTIC
        int b_eb = b_eb_c + i;
        #pragma unroll
        for (int r = 0; r < K_SYN; ++r) {
#if REG_W
            W_mL[b_eb + r * n_mid] = w2[r];
#endif
#if REG_CE
            ce_mL[b_eb + r * n_mid] = make_float2(cx2[r], cy2[r]);
#endif
        }
#endif
        g_h[bt] = sh_h[p_dim + i];
        g_p[bt] = sample_p_from_pos(sh_p_grid, pos_src_u, g0_c, n_src, p_dim, i);
        g_vel_x[bt] = VX_SLOT2; g_vel_y[bt] = VY_SLOT2; g_vel_z[bt] = VZ_SLOT2;
    }
#endif

    if (tid < a_dim * K_SYN) {
        int ai = b * (a_dim * K_SYN) + tid;
#if PLASTIC
        W_aL[ai] = sh_mw[tid];
        ce_aL[ai] = make_float2(sh_mcx[tid], sh_mcy[tid]);
#endif
        if ((tid & 7) == 0) {
            int am_i = tid >> 3, ni = n_mid + am_i, bt = b * n_tis + ni;
            g_u[bt] = sh_mu[am_i];
            g_h[bt] = sh_h[p_dim + ni];
            g_theta[bt] = sh_mth[am_i];
            g_hbar[bt] = sh_mhb[am_i];
            g_p[bt] = sample_p_from_pos(sh_p_grid, pos_src_u, g0_c, n_src, p_dim, ni);
            g_vel_x[bt] = sh_mvelx[am_i];
            g_vel_y[bt] = sh_mvely[am_i];
            g_vel_z[bt] = sh_mvelz[am_i];
        }
    }

    for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
        int bg = b * MAC_CELLS + c, ix = c >> 6, iy = (c >> 3) & 7, iz = c & 7;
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
        if (diag_acc) { diag_acc[b * 2 + 0] += (float)sh_acc_vx; diag_acc[b * 2 + 1] += (float)sh_acc_vn; }
        if (diag_max_w) diag_max_w[b] = sh_max_w_blk;
#endif
    }
    #undef sh_vx
    #undef sh_vy
    #undef sh_vz
    #undef sh_p_grid
    #if !FROZEN_FLUID && !L2_NFORCE
    #undef sh_nfx
    #undef sh_nfy
    #undef sh_nfz
    #undef sh_nfd
    #endif
    #if !FROZEN_FLUID && !FUSE_B_ZFWD
    #undef sh_tmp_x
    #undef sh_tmp_y
    #undef sh_tmp_z
    #endif
    #undef p_calpha
    #undef p_vsat2
    #undef p_lu
    #undef p_lth
    #undef p_eth
    #undef p_htgt
    #undef p_lhb
    #undef p_lc
    #undef p_le
    #undef p_cfp
    #undef p_cfn
    #undef p_js2
    #undef VX_SLOT0
    #undef VY_SLOT0
    #undef VZ_SLOT0
#if NEU_PER_T == 3
    #undef VX_SLOT1
    #undef VY_SLOT1
    #undef VZ_SLOT1
    #undef VX_SLOT2
    #undef VY_SLOT2
    #undef VZ_SLOT2
#endif
}
"""
    return (defs + _COMMON_SPEC_AND_MAC_HELPERS + helpers + kernel).replace("__SPECTRAL_CONSTS__", spec_consts)


def _layout_params(layout: str, maj: int, min_: int) -> tuple[int, int, bool, bool, str]:
    """Return `(block_threads, min_blks, uses_reg_w, uses_naive_tmpl, cache_tag)`."""
    if layout == "v5_naive":
        return 384, 1, False, True, "v5_naive"
    if layout == "t256_l2_3blk_x0":
        mb = 3 if (maj, min_) >= (8, 0) else 2
        return 256, mb, False, False, f"t256_l2_3blk_x0_b{mb}"
    if layout == "t256_l2_sell32_3blk":
        mb = 3 if (maj, min_) >= (8, 0) else 2
        return 256, mb, False, False, f"t256_l2_sell32_3blk_b{mb}"
    if layout == "t256_regce_sell32":
        return 256, 2, False, False, "t256_regce_sell32"
    if layout == "t256_regw_sell32":
        return 256, 2, True, False, "t256_regw_sell32"
    raise ValueError(f"Unknown V5 kernel layout: {layout!r}")


def resolve_v5_layout(layout: str, device: torch.device) -> str:
    if layout != "auto":
        return layout
    dev_idx = 0 if device.index is None else int(device.index)
    props = torch.cuda.get_device_properties(dev_idx)
    return _DEFAULT_ARCH_LAYOUT.get((int(props.major), int(props.minor)), "t256_l2_3blk_x0")


def _compile_v5_source(
    *,
    src_template: str,
    pl: int,
    dg: int,
    fr: int,
    maj: int,
    min_: int,
    block_threads: int,
    tag: str,
    props: Any,
    nvrtc: ctypes.CDLL,
    nvcuda: ctypes.CDLL,
    nvrtc_name: str,
    allow_spill_probe: bool = False,
) -> tuple[ctypes.c_void_p, ctypes.c_void_p, dict[str, int]]:
    src = (
        src_template.replace("__PLASTIC__", str(pl))
        .replace("__DIAG__", str(dg))
        .replace("__FROZEN__", str(fr))
    )
    cuda_ver = str(torch.version.cuda or "unknown")
    digest = hashlib.sha256(
        f"ns_mac_v5_box768|{tag}|{nvrtc_name}|{cuda_ver}|sm_{maj}{min_}|pl={pl}|dg={dg}|fr={fr}|{src}".encode("utf-8")
    ).hexdigest()[:32]
    cache_dir = Path(tempfile.gettempdir()) / "agi_nvrtc_cache"
    raw_bytes: bytes | None = None
    for ext in (".cubin", ".ptx"):
        cpath = cache_dir / f"ns_mac_v5_{digest}{ext}"
        if cpath.is_file():
            raw_bytes = cpath.read_bytes()
            break

    if not raw_bytes:
        prog = ctypes.c_void_p()
        assert nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode("utf-8"), b"ns_mac_v5_box768.cu", 0, None, None) == 0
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
            assert nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode("utf-8"), b"ns_mac_v5_box768.cu", 0, None, None) == 0
            opts_p = (ctypes.c_char_p * 1)(f"--gpu-architecture=compute_{maj}{min_}".encode("utf-8"))
            if nvrtc.nvrtcCompileProgram(prog, 1, opts_p) != 0:
                lsz = ctypes.c_size_t()
                nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(lsz))
                lbuf = ctypes.create_string_buffer(max(1, lsz.value))
                nvrtc.nvrtcGetProgramLog(prog, ctypes.cast(lbuf, ctypes.c_void_p))
                nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
                raise RuntimeError(f"NVRTC compile failed for {tag}:\n{lbuf.value.decode('utf-8', errors='replace')}")
            sz = ctypes.c_size_t()
            assert nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(sz)) == 0
            buf = ctypes.create_string_buffer(sz.value)
            assert nvrtc.nvrtcGetPTX(prog, ctypes.cast(buf, ctypes.c_void_p)) == 0
            raw_bytes = buf.raw
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
        cache_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".tmp_nsmv5_{digest}_", dir=str(cache_dir))
        with os.fdopen(fd, "wb") as f:
            f.write(raw_bytes)
        os.replace(tmp_name, cache_dir / f"ns_mac_v5_{digest}{ext}")

    img = ctypes.create_string_buffer(raw_bytes, len(raw_bytes))
    mod, fn = ctypes.c_void_p(), ctypes.c_void_p()
    assert nvcuda.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(img, ctypes.c_void_p)) == 0
    assert nvcuda.cuModuleGetFunction(ctypes.byref(fn), mod, b"mac_v5_box768_chunk") == 0

    shm, loc, regs = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    assert nvcuda.cuFuncGetAttribute(ctypes.byref(shm), 1, fn) == 0
    assert nvcuda.cuFuncGetAttribute(ctypes.byref(loc), 3, fn) == 0
    assert nvcuda.cuFuncGetAttribute(ctypes.byref(regs), 4, fn) == 0
    assert nvcuda.cuFuncSetAttribute(fn, 9, 100) == 0
    blks_sm = ctypes.c_int()
    assert nvcuda.cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(blks_sm), fn, block_threads, 0) == 0

    max_optin = int(props.shared_memory_per_block_optin)
    attrs = {
        "shared_bytes": int(shm.value),
        "local_spill_bytes": int(loc.value),
        "num_regs": int(regs.value),
        "block_threads": int(block_threads),
        "active_blks_per_sm": int(blks_sm.value),
    }
    assert attrs["shared_bytes"] <= max_optin, f"Smem {attrs['shared_bytes']} > optin {max_optin} ({tag}): {attrs}"
    if not allow_spill_probe:
        assert attrs["local_spill_bytes"] == 0, f"Register spill in V5({tag}, pl={pl}, dg={dg}, fr={fr}): {attrs}"
    return mod, fn, attrs


def _get_v5_kernel(
    *,
    layout: str,
    plastic: bool,
    collect_diag: bool,
    frozen_fluid: bool,
    device: torch.device,
    allow_fallback: bool = True,
) -> tuple[ctypes.CDLL, ctypes.c_void_p, dict[str, Any]]:
    eff_layout = resolve_v5_layout(layout, device)
    dev_idx = 0 if device.index is None else int(device.index)
    props = torch.cuda.get_device_properties(dev_idx)
    maj, min_ = int(props.major), int(props.minor)
    pl, dg, fr = int(bool(plastic)), int(bool(collect_diag)), int(bool(frozen_fluid))
    key = (maj, min_, eff_layout, pl, dg, fr)

    nvrtc, nvcuda, nvrtc_name = _init_nvrtc()
    nvcuda.cuFuncSetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    nvcuda.cuFuncSetAttribute.restype = ctypes.c_int
    nvcuda.cuFuncGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_void_p]
    nvcuda.cuFuncGetAttribute.restype = ctypes.c_int
    nvcuda.cuOccupancyMaxActiveBlocksPerMultiprocessor.argtypes = [
        ctypes.POINTER(ctypes.c_int), ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t
    ]
    nvcuda.cuOccupancyMaxActiveBlocksPerMultiprocessor.restype = ctypes.c_int

    if key in _V5_KERNEL_CACHE:
        _, fn, attrs = _V5_KERNEL_CACHE[key]
        return nvcuda, fn, attrs

    if eff_layout == "v5_naive":
        bt, mb, uses_reg_w, _, _ = _layout_params(eff_layout, maj, min_)
        src_t = _build_v5_naive_source()
        mod, fn, attrs = _compile_v5_source(
            src_template=src_t, pl=pl, dg=dg, fr=fr, maj=maj, min_=min_, block_threads=bt,
            tag=eff_layout, props=props, nvrtc=nvrtc, nvcuda=nvcuda, nvrtc_name=nvrtc_name,
        )
    else:
        bt, mb, uses_reg_w, _, tag = _layout_params(eff_layout, maj, min_)
        cfg_map = {
            "t256_l2_3blk_x0": dict(
                block_threads=256, min_blks=mb, reg_w=False, reg_k=False, reg_ce=False, reg_state=False,
                l2_nforce=False, x_fused=False, fuse_b_zfwd=False,
                sh_vel=False, use_sell32=False, use_zb_g2p=False, stepb_2pass=False, sell_unroll=1,
            ),
            "t256_l2_sell32_3blk": dict(
                block_threads=256, min_blks=mb, reg_w=False, reg_k=False, reg_ce=False, reg_state=False,
                l2_nforce=False, x_fused=False, fuse_b_zfwd=False,
                sh_vel=False, use_sell32=True, use_zb_g2p=True, stepb_2pass=False, sell_unroll=1,
            ),
            "t256_regce_sell32": dict(
                block_threads=256, min_blks=2, reg_w=False, reg_k=False, reg_ce=True, reg_state=False,
                l2_nforce=False, x_fused=False, fuse_b_zfwd=False,
                sh_vel=True, use_sell32=True, use_zb_g2p=True, stepb_2pass=True, sell_unroll=4,
            ),
            "t256_regw_sell32": dict(
                block_threads=256, min_blks=2, reg_w=True, reg_k=False, reg_ce=False, reg_state=False,
                l2_nforce=False, x_fused=False, fuse_b_zfwd=False,
                sh_vel=False, use_sell32=True, use_zb_g2p=True, stepb_2pass=True, sell_unroll=2,
            ),
        }
        cfg = dict(cfg_map[eff_layout])
        mod, fn, attrs = _compile_v5_source(
            src_template=_build_v5_csr_source(**cfg),
            pl=pl, dg=dg, fr=fr, maj=maj, min_=min_, block_threads=bt,
            tag=tag, props=props, nvrtc=nvrtc, nvcuda=nvcuda, nvrtc_name=nvrtc_name,
            allow_spill_probe=allow_fallback,
        )
        if attrs["local_spill_bytes"] > 0 and allow_fallback:
            if eff_layout in ("t256_l2_3blk_x0", "t256_l2_sell32_3blk") and mb > 2:
                cfg["min_blks"] = 2
            elif eff_layout in ("t256_regce_sell32", "t256_regw_sell32"):
                cfg["sell_unroll"] = 1
            mod, fn, attrs = _compile_v5_source(
                src_template=_build_v5_csr_source(**cfg),
                pl=pl, dg=dg, fr=fr, maj=maj, min_=min_, block_threads=bt,
                tag=f"{tag}_fb", props=props, nvrtc=nvrtc, nvcuda=nvcuda, nvrtc_name=nvrtc_name,
                allow_spill_probe=False,
            )

    attrs = dict(attrs)
    attrs["layout"] = eff_layout
    attrs["uses_reg_w"] = int(uses_reg_w)
    _V5_KERNEL_CACHE[key] = (mod, fn, attrs)
    return nvcuda, fn, attrs


@torch.no_grad()
def run_mac_v5_rollout_cuda(
    *,
    b_size: int,
    k_start: int,
    k_end: int,
    plastic: bool,
    omit_sensory: bool,
    frozen_fluid: bool = False,
    layout: str = "auto",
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
) -> dict[str, Any]:
    dev = state_bufs["h"].device
    b_unit = int(obs_unit.shape[1])
    n_mid = int(param_bufs["n_mid"])
    assert n_mid == N_MID_V5
    n_tis = int(param_bufs["n_tis"])
    n_src = int(param_bufs["n_src"])
    p_dim = int(param_bufs["port_dim"])
    a_dim = int(param_bufs["action_dim"])

    collect_diag = (diag_acc is not None) or (diag_max_w is not None)
    nvcuda, fn, attrs = _get_v5_kernel(
        layout=layout, plastic=plastic, collect_diag=collect_diag, frozen_fluid=frozen_fluid, device=dev
    )
    target_w_layout = "split" if int(attrs["uses_reg_w"]) == 1 else "interleaved"
    _ensure_w_layout_synced(state_bufs, target_w_layout)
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
            ctypes.c_void_p(param_bufs["k_mL"].data_ptr()),
            ctypes.c_void_p(state_bufs["W_mL"].data_ptr()),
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
            ctypes.c_void_p(param_bufs["p2g_csr_off_u"].data_ptr()),
            ctypes.c_void_p(param_bufs["p2g_csr_n_u"].data_ptr()),
            ctypes.c_void_p(param_bufs["p2g_csr_w_u"].data_ptr()),
            ctypes.c_void_p(state_bufs["g_nforce"].data_ptr()),
            ctypes.c_void_p(param_bufs["p2g_sell_meta_u"].data_ptr()),
            ctypes.c_void_p(param_bufs["p2g_sell_n_u"].data_ptr()),
            ctypes.c_void_p(param_bufs["p2g_sell_w_u"].data_ptr()),
            ctypes.c_int(int(param_bufs["p2g_sell_stride"])),
            ctypes.c_void_p(param_bufs["g2p_f4_u"].data_ptr()),
        ]
        kparams = (ctypes.c_void_p * len(c_args))(*(ctypes.addressof(a) for a in c_args))
        rc = nvcuda.cuLaunchKernel(
            fn, b_size, 1, 1, block_threads, 1, 1, 0, stream, kparams, None
        )
        assert rc == 0, f"cuLaunchKernel failed with code {rc} (layout={attrs['layout']})"
    state_bufs["_last_w_layout"] = target_w_layout
    return attrs


# ---------------------------------------------------------------------------
# Pure-FP32 PyTorch Reference (parity verification)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_mac_v5_rollout_torch(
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
    assert n_mid == N_MID_V5

    sync_v5_W_T_from_L(state_bufs, param_bufs)

    g_idx = param_bufs["geom_id_b"].long()
    pos_src = param_bufs["pos_src_u"].index_select(0, g_idx)
    pos_tis = pos_src[:, p_dim:, :]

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

    d_ji = pos_tis[:, :, None, :] - pos_nb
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

                p_n, vx_n, vy_n, vz_n = v4.mac_v4_step_torch(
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
                    v4._torch_sample_box_face(grid_vx, px_c, py_t, pz_t, "x"),
                    v4._torch_sample_box_face(grid_vy, px_t, py_c, pz_t, "y"),
                    v4._torch_sample_box_face(grid_vz, px_t, py_t, pz_c, "z"),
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

    p_tis = v4._torch_sample_box_p(grid_p, px_t, py_t, pz_t)
    state_bufs["W_T"].copy_(W.transpose(1, 2))
    state_bufs["ce_mat_T"][..., 0].copy_(c_mat.transpose(1, 2))
    state_bufs["ce_mat_T"][..., 1].copy_(e_mat.transpose(1, 2))
    pack_v5_coalesced_buffers(state_bufs, param_bufs)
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
# Candidate Eval, Preflight, and Dual-GPU A/B Throughput Benchmark
# ---------------------------------------------------------------------------

def eval_v5_candidates(
    *,
    cand_vecs: torch.Tensor,
    birth_seeds_reps: list[int],
    stream_dev: Any,
    score_mask: torch.Tensor,
    n_mid: int = N_MID_V5,
    chunk_trials: int = 1200,
    max_d_ticks: int = 96,
    layout: str = "auto",
    device: torch.device,
) -> torch.Tensor:
    n_dev = int(stream_dev.b_unit)
    n_reps = len(birth_seeds_reps)
    c_tot = int(cand_vecs.shape[0])
    scores = torch.full((c_tot,), -1e6, dtype=torch.float32)

    dec = decode_v5_genome(cand_vecs)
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
        batched_g = c_sub[:, None, :].expand(k_c, w_per_cand, V5_DIM).reshape(b_tot, V5_DIM).contiguous()
        b_seeds_flat = [int(bs) * 31 + w_idx for _ in range(k_c) for bs in birth_seeds_reps for w_idx in range(n_dev)]
        sb, pb = init_mac_v5_box_batch(
            raw_genomes=batched_g, birth_seeds=b_seeds_flat,
            port_dim=int(stream_dev.port_dim), n_mid=n_mid, action_dim=int(stream_dev.action_dim), device=device,
        )
        run_mac_v5_rollout_cuda(
            b_size=b_tot, k_start=0, k_end=k_total, plastic=True, omit_sensory=False, layout=layout,
            r_hit=stream_dev.r_hit, r_miss=stream_dev.r_miss, r_off=stream_dev.r_off,
            obs_unit=stream_dev.obs_unit, tgt_unit=stream_dev.target_unit, rdy_unit=stream_dev.ready_unit,
            score_mask=score_mask, shuffled_rewards=None, state_bufs=sb, param_bufs=pb, chunk_trials=chunk_trials,
        )
        raw_ret = (sb["score_sum"] / mask_denom).detach().cpu().to(torch.float32)
        safe_ret = torch.nan_to_num(raw_ret, nan=-1e6, posinf=-1e6, neginf=-1e6)
        sub_scores.append(safe_ret.reshape(k_c, w_per_cand).mean(dim=-1))

    scores[sorted_idx] = torch.cat(sub_scores, dim=0)
    return scores


def benchmark_v5_layout(
    device: torch.device,
    *,
    layout: str,
    n_mid: int = N_MID_V5,
) -> dict[str, Any]:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    seeds = dynamic_dev_seeds(0, 1, 4)
    stream_b = build_dynamic_dev_stream("mirror_s_long", seeds, split="dev", era_len=1200, device=device)
    score_mask = v2.build_late_score_mask(stream_b.total_ticks, stream_b.world_ref.era_bounds, device=device)
    b_size = 384
    b_seeds = [6017 * 31 + w for _ in range(96) for w in range(4)]

    eff_layout = resolve_v5_layout(layout, device)
    _, _, ka = _get_v5_kernel(
        layout=eff_layout, plastic=True, collect_diag=False, frozen_fluid=False, device=device
    )

    c0 = make_v5_init_center()
    _ = eval_v5_candidates(
        cand_vecs=c0[None, :].repeat(8, 1), birth_seeds_reps=[6017], stream_dev=stream_b, score_mask=score_mask,
        n_mid=n_mid, chunk_trials=1200, max_d_ticks=96, layout=eff_layout, device=device,
    )
    torch.cuda.synchronize(device)

    g_d72 = c0.clone()
    g_d72[0] = math.log(72.0)
    batched_72 = g_d72[None, None, :].expand(96, 4, V5_DIM).reshape(b_size, V5_DIM).contiguous()
    sb, pb = init_mac_v5_box_batch(
        raw_genomes=batched_72, birth_seeds=b_seeds, port_dim=16, n_mid=n_mid, action_dim=4, device=device
    )
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    run_mac_v5_rollout_cuda(
        b_size=b_size, k_start=0, k_end=3600, plastic=True, omit_sensory=False, layout=eff_layout,
        r_hit=stream_b.r_hit, r_miss=stream_b.r_miss, r_off=stream_b.r_off,
        obs_unit=stream_b.obs_unit, tgt_unit=stream_b.target_unit, rdy_unit=stream_b.ready_unit,
        score_mask=score_mask, shuffled_rewards=None, state_bufs=sb, param_bufs=pb, chunk_trials=1200,
    )
    torch.cuda.synchronize(device)
    sec_72 = time.perf_counter() - t0

    rng = torch.Generator(device="cpu").manual_seed(777)
    cands_i = c0[None, :] + 0.45 * torch.randn((96, V5_DIM), generator=rng, dtype=torch.float32)
    cands_i[0].copy_(c0)
    torch.cuda.synchronize(device)
    t2 = time.perf_counter()
    _ = eval_v5_candidates(
        cand_vecs=cands_i, birth_seeds_reps=[6017], stream_dev=stream_b, score_mask=score_mask,
        n_mid=n_mid, chunk_trials=1200, max_d_ticks=96, layout=eff_layout, device=device,
    )
    torch.cuda.synchronize(device)
    sec_init = time.perf_counter() - t2
    mticks_s = (b_size * 3600 * 72) / max(1e-6, sec_72) / 1e6

    res = {
        "layout": eff_layout,
        "gpu": torch.cuda.get_device_name(0),
        "num_regs": int(ka["num_regs"]),
        "shared_bytes": int(ka["shared_bytes"]),
        "local_spill_bytes": int(ka["local_spill_bytes"]),
        "active_blks_per_sm": int(ka["active_blks_per_sm"]),
        "d72_384_sec": round(sec_72, 3),
        "init96_384_sec": round(sec_init, 3),
        "rollout_Mticks_per_s": round(mticks_s, 3),
    }
    print(
        f"  [BENCH {eff_layout:14s}] regs={res['num_regs']:2d} shm={res['shared_bytes']:5d}B spill={res['local_spill_bytes']}B "
        f"blks/SM={res['active_blks_per_sm']} | D=72(384): {sec_72:6.3f}s ({mticks_s:6.3f} M/s) | init96(384): {sec_init:6.3f}s",
        flush=True,
    )
    return res


def benchmark_v5_ab(device: torch.device, *, out_json: Path | None = None) -> dict[str, Any]:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    gpu_name = torch.cuda.get_device_name(0)
    assert "5070" not in gpu_name, f"Refusing RTX 5070 Ti: {gpu_name}"
    print(f"=== V5 DUAL-GPU A/B BENCHMARK (GPU={gpu_name}) ===", flush=True)

    # 1. Measure V4 (192/K=32/8^3) directly on this exact hardware when zero-spill compiles cleanly
    v4_bench: dict[str, Any]
    v4_mt: float | None = None
    try:
        v4_bench = v4.benchmark_v4_throughput(device, n_mid=192)
        v4_mt = float(v4_bench["rollout_Mticks_per_s"])
    except Exception as exc:
        v4_bench = {"skipped_reason": str(exc)}
        print(f"  [BENCH box] SKIPPED V4 baseline ({exc})", flush=True)

    # 2. Measure V5 unoptimized baseline (v5_naive) + all optimized zero-spill candidate layouts
    results: dict[str, Any] = {}
    for lay in ALL_V5_LAYOUTS:
        try:
            r = benchmark_v5_layout(device, layout=lay, n_mid=N_MID_V5)
            results[lay] = r
        except Exception as exc:
            print(f"  [BENCH {lay:14s}] SKIPPED ({exc})", flush=True)

    v5_naive_mt = float(results["v5_naive"]["rollout_Mticks_per_s"])
    opt_cands = [r for k, r in results.items() if k != "v5_naive" and int(r["local_spill_bytes"]) == 0]
    best = max(opt_cands, key=lambda x: float(x["rollout_Mticks_per_s"]))
    best_lay = str(best["layout"])
    best_mt = float(best["rollout_Mticks_per_s"])
    sp_vs_v4 = (best_mt / max(1e-9, v4_mt)) if v4_mt is not None else None
    sp_vs_v5_naive = best_mt / max(1e-9, v5_naive_mt)
    init_sp_vs_v4 = (
        (float(v4_bench["init96_384_sec"]) / max(1e-9, float(best["init96_384_sec"])))
        if v4_mt is not None
        else None
    )
    init_sp_vs_naive = float(results["v5_naive"]["init96_384_sec"]) / max(1e-9, float(best["init96_384_sec"]))

    v4_line = (
        f"Speedup vs V4(192/K=32):      {sp_vs_v4:.3f}x (+{(sp_vs_v4 - 1.0)*100:.1f}%) | init96: {init_sp_vs_v4:.3f}x"
        if (sp_vs_v4 is not None and init_sp_vs_v4 is not None)
        else "Speedup vs V4(192/K=32):      N/A (V4 baseline skipped on this arch)"
    )
    print(
        "",
        f"  >>> WINNER on {gpu_name}: {best_lay} ({best_mt:.3f} M ticks/s, {best['d72_384_sec']:.3f}s)",
        f"      {v4_line}",
        f"      Speedup vs V5-naive(768/K=8): {sp_vs_v5_naive:.3f}x (+{(sp_vs_v5_naive - 1.0)*100:.1f}%) | init96: {init_sp_vs_naive:.3f}x",
        sep="\n",
        flush=True,
    )

    payload = {
        "gpu": gpu_name,
        "v4_baseline": v4_bench,
        "v5_layouts": results,
        "winner_layout": best_lay,
        "winner_Mticks_per_s": best_mt,
        "speedup_vs_v4": round(sp_vs_v4, 4) if sp_vs_v4 is not None else None,
        "speedup_vs_v5_naive": round(sp_vs_v5_naive, 4),
        "init_speedup_vs_v4": round(init_sp_vs_v4, 4) if init_sp_vs_v4 is not None else None,
        "init_speedup_vs_v5_naive": round(init_sp_vs_naive, 4),
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def preflight_verify(
    device: torch.device,
    *,
    layout: str = "auto",
    n_mid: int = N_MID_V5,
    run_bench: bool = False,
) -> dict[str, Any]:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    gpu_name = torch.cuda.get_device_name(0)
    assert "5070" not in gpu_name, f"Refusing RTX 5070 Ti: {gpu_name}"
    eff_layout = resolve_v5_layout(layout, device)
    print(f"=== PREFLIGHT V5 ({V5_NAME} 768/K=8/8^3, layout={eff_layout}, GPU={gpu_name}) ===", flush=True)

    props = torch.cuda.get_device_properties(0)
    max_optin = int(props.shared_memory_per_block_optin)

    attrs: dict[str, Any] = {}
    for pl_k in (True, False):
        for dg_k in (False, True):
            for fr_k in (False, True):
                if fr_k and (not pl_k or dg_k):
                    continue
                tag = f"v5_{eff_layout}_pl{int(pl_k)}_dg{int(dg_k)}_fr{int(fr_k)}"
                _, _, ka = _get_v5_kernel(
                    layout=eff_layout, plastic=pl_k, collect_diag=dg_k, frozen_fluid=fr_k, device=device,
                    allow_fallback=False,
                )
                assert ka["local_spill_bytes"] == 0, f"Spill in {tag}: {ka}"
                assert ka["shared_bytes"] <= max_optin, f"Smem overflow in {tag}: {ka}"
                attrs[tag] = ka
                print(
                    f"  kernel {tag:28s}: regs={ka['num_regs']:2d}, shm={ka['shared_bytes']:5d}B, spill=0B, blks/SM={ka['active_blks_per_sm']}",
                    flush=True,
                )

    dyn0 = dynamic_dev_seeds(0, 0, 4)
    s_par = build_dynamic_dev_stream("mirror_s_long", dyn0, split="dev", era_len=1200, device=device)
    b_par, k_par = 4, 8
    obs_par = s_par.obs_unit[:k_par, :b_par].contiguous()
    tgt_par = s_par.target_unit[:k_par, :b_par].contiguous()
    rdy_par = s_par.ready_unit[:k_par, :b_par].contiguous()
    mask_par = torch.ones((k_par,), dtype=torch.bool, device=device)
    b_seeds = [50_000 + i for i in range(b_par)]

    def _make_regime_batch(ca_list: list[float], cfn_list: list[float]) -> torch.Tensor:
        base = make_v5_init_center()
        out = []
        for idx, (ca, cfn) in enumerate(zip(ca_list, cfn_list)):
            g = base.clone()
            g[0] = math.log(float([6, 8, 5, 7][idx]))
            g[18] = float([1.8, -1.2, 2.0, 1.4][idx])
            g[19] = float(cfn)
            g[21] = float(ca)
            out.append(g)
        return torch.stack(out, dim=0)

    parity_out: dict[str, Any] = {}
    for rtag, ca_l, cfn_l in (
        ("pos_pos", [2.0, 2.2, 1.8, 2.5], [1.2, 1.6, 0.8, 1.4]),
        ("neg_neg", [-2.2, -1.8, -2.5, -1.5], [-1.5, -1.2, -2.0, -0.8]),
        ("mixed", [2.0, -2.0, 30.0, -30.0], [0.0, -1.5, 1.0, -0.8]),
    ):
        raw_r = _make_regime_batch(ca_l, cfn_l)
        sb_c, pb_c = init_mac_v5_box_batch(raw_genomes=raw_r, birth_seeds=b_seeds, port_dim=16, n_mid=n_mid, action_dim=4, device=device)
        sb_t, pb_t = init_mac_v5_box_batch(raw_genomes=raw_r, birth_seeds=b_seeds, port_dim=16, n_mid=n_mid, action_dim=4, device=device)
        rw_c = torch.zeros((k_par, b_par), dtype=torch.float32, device=device)
        cm_c = torch.zeros((k_par, b_par), dtype=torch.bool, device=device)
        ht_c = torch.zeros((k_par, b_par), dtype=torch.bool, device=device)
        rw_t, cm_t, ht_t = torch.zeros_like(rw_c), torch.zeros_like(cm_c), torch.zeros_like(ht_c)
        da_c = torch.zeros((b_par, 2), dtype=torch.float32, device=device)
        da_t = torch.zeros_like(da_c)
        dmw_c = torch.zeros((b_par,), dtype=torch.float32, device=device)
        dmw_t = torch.zeros_like(dmw_c)

        run_mac_v5_rollout_cuda(
            b_size=b_par, k_start=0, k_end=k_par, plastic=True, omit_sensory=False, layout=eff_layout,
            r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
            obs_unit=obs_par, tgt_unit=tgt_par, rdy_unit=rdy_par, score_mask=mask_par,
            shuffled_rewards=None, state_bufs=sb_c, param_bufs=pb_c,
            rec_rew=rw_c, rec_cm=cm_c, rec_ht=ht_c, diag_acc=da_c, diag_max_w=dmw_c, chunk_trials=8,
        )
        run_mac_v5_rollout_torch(
            b_size=b_par, k_start=0, k_end=k_par, plastic=True, omit_sensory=False,
            r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
            obs_unit=obs_par, tgt_unit=tgt_par, rdy_unit=rdy_par, score_mask=mask_par,
            shuffled_rewards=None, state_bufs=sb_t, param_bufs=pb_t,
            rec_rew=rw_t, rec_cm=cm_t, rec_ht=ht_t, diag_acc=da_t, diag_max_w=dmw_t, quantize_u_s16=True,
        )
        sync_v5_W_T_from_L(sb_c, pb_c)
        s_hit = int((ht_c ^ ht_t).sum().item())
        s_w = float((sb_c["W_T"] - sb_t["W_T"]).abs().max().item())
        s_vel = max(float((sb_c[vk] - sb_t[vk]).abs().max().item()) for vk in ("vel_x", "vel_y", "vel_z"))
        s_gp = float((sb_c["grid_p"] - sb_t["grid_p"]).abs().max().item())
        s_gv = max(float((sb_c[gk] - sb_t[gk]).abs().max().item()) for gk in ("grid_vx", "grid_vy", "grid_vz"))
        s_sc = float((sb_c["score_sum"] - sb_t["score_sum"]).abs().max().item())
        s_da = float((da_c - da_t).abs().max().item())
        s_dw = float((dmw_c - dmw_t).abs().max().item())

        vx3 = sb_c["grid_vx"].reshape(b_par, 8, 8, 8)
        vy3 = sb_c["grid_vy"].reshape(b_par, 8, 8, 8)
        vz3 = sb_c["grid_vz"].reshape(b_par, 8, 8, 8)
        w_zero = max(
            float(vx3[:, 0, :, :].abs().max().item()),
            float(vy3[:, :, 0, :].abs().max().item()),
            float(vz3[:, :, :, 0].abs().max().item()),
        )
        assert s_hit == 0 and s_w < 5e-5 and s_vel < 5e-5 and s_gp < 5e-5 and s_gv < 5e-5 and s_sc < 1e-5 and s_da < 5e-4 and s_dw < 5e-5 and w_zero == 0.0, (
            rtag, s_hit, s_w, s_vel, s_gp, s_gv, s_sc, s_da, s_dw, w_zero
        )
        parity_out[rtag] = {"hit": s_hit, "w": s_w, "vel": s_vel, "gp": s_gp, "gv": s_gv, "wall_zero": w_zero}
        print(f"  parity [{rtag:7s}]: hit={s_hit}, w={s_w:.2e}, vel={s_vel:.2e}, gp={s_gp:.2e}, gv={s_gv:.2e}, wall0={w_zero:.1e} PASS", flush=True)

    # Double permutation (S + M) equivariance
    rng = torch.Generator(device="cpu").manual_seed(20261207)
    raw_eq = _make_regime_batch([1.5, -1.5, 2.2, 0.8], [-1.0, 1.2, -0.6, -1.4])
    pp = torch.randperm(16, generator=rng).to(device)
    ap = torch.randperm(4, generator=rng).to(device)
    inv_ap = torch.argsort(ap)
    sb_a, pb_a = init_mac_v5_box_batch(raw_genomes=raw_eq, birth_seeds=b_seeds, port_dim=16, n_mid=n_mid, action_dim=4, device=device)
    sb_b, pb_b = permute_mac_v5_state_and_params(sb_a, pb_a, port_perm=pp, action_perm=ap)
    rh_a = torch.zeros((k_par, b_par), dtype=torch.bool, device=device)
    rh_b = torch.zeros_like(rh_a)
    run_mac_v5_rollout_cuda(
        b_size=b_par, k_start=0, k_end=k_par, plastic=True, omit_sensory=False, layout=eff_layout,
        r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
        obs_unit=obs_par, tgt_unit=tgt_par, rdy_unit=rdy_par, score_mask=mask_par, shuffled_rewards=None,
        state_bufs=sb_a, param_bufs=pb_a, rec_ht=rh_a, chunk_trials=8,
    )
    run_mac_v5_rollout_cuda(
        b_size=b_par, k_start=0, k_end=k_par, plastic=True, omit_sensory=False, layout=eff_layout,
        r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
        obs_unit=obs_par[:, :, pp].contiguous(), tgt_unit=inv_ap[tgt_par].contiguous(), rdy_unit=rdy_par, score_mask=mask_par,
        shuffled_rewards=None, state_bufs=sb_b, param_bufs=pb_b, rec_ht=rh_b, chunk_trials=8,
    )
    sync_v5_W_T_from_L(sb_a, pb_a)
    sync_v5_W_T_from_L(sb_b, pb_b)
    tis_p = torch.cat([torch.arange(n_mid, dtype=torch.long, device=device), n_mid + ap], dim=0)
    dp_hit = int((rh_a ^ rh_b).sum().item())
    dp_w = float((sb_a["W_T"][:, :, tis_p] - sb_b["W_T"]).abs().max().item())
    dp_vel = max(float((sb_a[vk][:, tis_p] - sb_b[vk]).abs().max().item()) for vk in ("vel_x", "vel_y", "vel_z"))
    dp_g = max(float((sb_a[gk] - sb_b[gk]).abs().max().item()) for gk in ("grid_p", "grid_vx", "grid_vy", "grid_vz", "score_sum"))
    assert dp_hit == 0 and dp_w < 5e-5 and dp_vel < 5e-5 and dp_g < 5e-5, (dp_hit, dp_w, dp_vel, dp_g)
    print(f"  dual_perm (S+M): hit={dp_hit}, w={dp_w:.2e}, vel={dp_vel:.2e}, grid={dp_g:.2e} PASS", flush=True)

    # Zero-forcing null check
    raw_zero = make_v5_init_center()[None, :].repeat(b_par, 1)
    raw_zero[:, 18] = 0.0
    raw_zero[:, 19] = 0.0
    sb_z, pb_z = init_mac_v5_box_batch(raw_genomes=raw_zero, birth_seeds=b_seeds, port_dim=16, n_mid=n_mid, action_dim=4, device=device)
    run_mac_v5_rollout_cuda(
        b_size=b_par, k_start=0, k_end=k_par, plastic=True, omit_sensory=False, layout=eff_layout,
        r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
        obs_unit=obs_par, tgt_unit=tgt_par, rdy_unit=rdy_par, score_mask=mask_par, shuffled_rewards=None,
        state_bufs=sb_z, param_bufs=pb_z, chunk_trials=8,
    )
    z_max = max(float(sb_z[k].abs().max().item()) for k in ("grid_p", "grid_vx", "grid_vy", "grid_vz", "vel_x", "vel_y", "vel_z"))
    assert z_max == 0.0, f"Zero-forcing leaked non-zero fluid: {z_max}"
    print(f"  zero_forcing_null: max(|grid, vel|) = {z_max:.1e} PASS", flush=True)

    # Live untrained 3D vortex/recirculation + 40-tick silent drain
    raw_live = make_v5_init_center()[None, :].repeat(4, 1)
    sb_l, pb_l = init_mac_v5_box_batch(raw_genomes=raw_live, birth_seeds=b_seeds, port_dim=16, n_mid=n_mid, action_dim=4, device=device)
    vxs, vys, vzs, vels = [], [], [], []
    for k_t in range(20):
        run_mac_v5_rollout_cuda(
            b_size=4, k_start=k_t, k_end=k_t + 1, plastic=True, omit_sensory=False, layout=eff_layout,
            r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
            obs_unit=s_par.obs_unit[:20], tgt_unit=s_par.target_unit[:20], rdy_unit=s_par.ready_unit[:20],
            score_mask=None, shuffled_rewards=None, state_bufs=sb_l, param_bufs=pb_l, chunk_trials=1,
        )
        vxs.append(sb_l["grid_vx"].reshape(4, 8, 8, 8).clone())
        vys.append(sb_l["grid_vy"].reshape(4, 8, 8, 8).clone())
        vzs.append(sb_l["grid_vz"].reshape(4, 8, 8, 8).clone())
        vels.append(torch.stack([sb_l["vel_x"], sb_l["vel_y"], sb_l["vel_z"]], dim=-1).clone())

    vx_ef, vy_ef, vz_ef, div_r, curl_r = v4._compute_box_vorticity_and_energy(
        torch.stack(vxs, 0), torch.stack(vys, 0), torch.stack(vzs, 0)
    )
    sp_div = v4._compute_spatial_dir_diversity(torch.stack(vels, 0))
    vn_l = torch.sqrt(sb_l["vel_x"] ** 2 + sb_l["vel_y"] ** 2 + sb_l["vel_z"] ** 2)
    pos_x_l = pb_l["pos_src_u"][pb_l["geom_id_b"].long(), 16:, 0]
    vn_front = float(vn_l[pos_x_l < 0.25].mean().item())
    vn_mid = float(vn_l[(pos_x_l >= 0.35) & (pos_x_l <= 0.65)].mean().item())
    vn_mot = float(vn_l[:, n_mid:].mean().item())
    assert vn_front > 1e-4 and vn_mid > 1e-4 and vn_mot > 1e-4 and torch.isfinite(vn_l).all()

    obs_sil = torch.zeros((40, 4, 16), dtype=torch.float32, device=device)
    tgt_sil = s_par.target_unit[:40, :4].contiguous()
    rdy_sil = torch.zeros((40, 4), dtype=torch.uint8, device=device)
    run_mac_v5_rollout_cuda(
        b_size=4, k_start=0, k_end=40, plastic=False, omit_sensory=True, layout=eff_layout,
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

    bench_res = benchmark_v5_ab(device) if run_bench else None
    return {"layout": eff_layout, "attrs": attrs, "parity": parity_out, "benchmark": bench_res}


# ---------------------------------------------------------------------------
# Speciated SHADE Training (saves every 10 gens + final ckpt)
# ---------------------------------------------------------------------------

def train_v5_shade(
    *,
    world_tag: str = "mirror_s_long",
    train_seed: int,
    evo_gens: int = 160,
    n_pop: int = 96,
    n_dev: int = 4,
    n_mid: int = N_MID_V5,
    chunk_trials: int = 1200,
    max_d_ticks: int = 96,
    era_len: int = 1200,
    layout: str = "auto",
    device: torch.device,
    state_out: Path,
) -> tuple[torch.Tensor, dict[str, Any]]:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    eff_layout = resolve_v5_layout(layout, device)
    center_init = make_v5_init_center()
    rng = torch.Generator(device="cpu").manual_seed(31_000 + int(train_seed) * 131 + 17)
    t_start = time.perf_counter()

    pop = center_init[None, :] + 0.45 * torch.randn((n_pop, V5_DIM), generator=rng, dtype=torch.float32)
    pop[0].copy_(center_init)
    phenos = v5_genome_to_phenotype_vec(pop)

    val_stream = build_dynamic_dev_stream(world_tag, VAL_DEV_SEEDS, split="dev", era_len=era_len, device=device)
    score_mask = v2.build_late_score_mask(val_stream.total_ticks, val_stream.world_ref.era_bounds, device=device)

    seeds_0 = dynamic_dev_seeds(train_seed, 0, n_dev)
    stream_0 = build_dynamic_dev_stream(world_tag, seeds_0, split="dev", era_len=era_len, device=device)
    b_seeds_0 = [6_000 + int(train_seed) * 100]
    scores = eval_v5_candidates(
        cand_vecs=pop, birth_seeds_reps=b_seeds_0, stream_dev=stream_0, score_mask=score_mask,
        n_mid=n_mid, chunk_trials=chunk_trials, max_d_ticks=max_d_ticks, layout=eff_layout, device=device,
    )
    ema_scores = scores.clone()
    p_scores = scores.clone()

    compat_thresh = 1.25 * math.sqrt(float(V5_DIM) / 20.0)
    species, compat_thresh = v2.speciate_population_scaled(phenos, ema_scores, compat_thresh, min_sp=6, max_sp=12)
    archive: list[tuple[torch.Tensor, torch.Tensor]] = []
    mem_f = torch.full((6,), 0.50, dtype=torch.float32)
    mem_cr = torch.full((6,), 0.70, dtype=torch.float32)
    mem_ptr = 0

    best_idx_0 = int(torch.argmax(scores).item())
    hof: list[tuple[float, torch.Tensor]] = [(float(scores[best_idx_0].item()), pop[best_idx_0].clone())]
    dev_trace: list[float] = [round(float(scores[best_idx_0].item()), 4)]
    gen_log: list[dict[str, Any]] = []
    species_counts: list[int] = [len(species)]
    gen_times: list[float] = []
    start_gen = 1

    if state_out.is_file():
        st = torch.load(state_out, map_location="cpu", weights_only=False)
        if st.get("arm") == V5_NAME and int(st.get("train_seed", -1)) == int(train_seed) and int(st.get("n_pop", -1)) == int(n_pop):
            pop = st["pop"].clone()
            phenos = v5_genome_to_phenotype_vec(pop)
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
            print(f"\nResumed [{V5_NAME} s{train_seed}] from gen {start_gen - 1}/{evo_gens}", flush=True)

    print(
        f"\n=== V5 SHADE [{V5_NAME} | seed={train_seed} | layout={eff_layout}] (gens={evo_gens}, pop={n_pop}, N_mid={n_mid}, K=8, gpu={torch.cuda.get_device_name(0)}) ===",
        flush=True,
    )

    for gen_idx in range(start_gen, int(evo_gens) + 1):
        tg0 = time.perf_counter()
        offspring, f_used, cr_used = v2.generate_shade_offspring_blocks(
            pop=pop, phenos=phenos, species=species, archive=archive, mem_f=mem_f, mem_cr=mem_cr,
            compat_thresh=compat_thresh, rng=rng, block_slices=V5_BLOCKS,
        )
        w_seeds_g = dynamic_dev_seeds(train_seed, gen_idx, n_dev)
        stream_g = build_dynamic_dev_stream(world_tag, w_seeds_g, split="dev", era_len=era_len, device=device)
        b_seeds_g = [6_000 + int(train_seed) * 100 + gen_idx * 17]
        joint_cands = torch.cat([pop, offspring], dim=0)
        joint_scores = eval_v5_candidates(
            cand_vecs=joint_cands, birth_seeds_reps=b_seeds_g, stream_dev=stream_g, score_mask=score_mask,
            n_mid=n_mid, chunk_trials=chunk_trials, max_d_ticks=max_d_ticks, layout=eff_layout, device=device,
        )
        p_scores = joint_scores[:n_pop]
        o_scores = joint_scores[n_pop:]

        phenos, species, compat_thresh, archive, mem_f, mem_cr, mem_ptr, hof = v4.apply_v4_shade_selection(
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
            db = decode_v5_genome(pop[g_best_idx])
            g_entry = {
                "gen": int(gen_idx),
                "sec_per_gen": round(float(gen_times[-1]), 2),
                "late_dyn": round(g_best_sc, 5),
                "species": len(species),
                "d_ticks": int(db["d_ticks"].item()),
                "mu_visc": round(float(db["mu_visc"].item()), 6),
                "l_syn": round(float(db["l_syn"].item()), 4),
                "c_f_pos": round(float(db["c_f_pos"].item()), 4),
                "c_f_neg": round(float(db["c_f_neg"].item()), 4),
                "c_alpha": round(float(db["c_alpha"].item()), 4),
            }
            gen_log.append(g_entry)
            print(
                f"  [V5-s{train_seed}] gen={gen_idx:3d}/{evo_gens} ({gen_times[-1]:.2f}s/gen) | late_dyn={g_best_sc:+.4f} "
                f"| sp={len(species):2d} | D={int(db['d_ticks'].item()):2d} | mv={float(db['mu_visc'].item()):.3g} "
                f"| ls={float(db['l_syn'].item()):.2f} | cf=({float(db['c_f_pos'].item()):+.3f},{float(db['c_f_neg'].item()):+.3f})",
                flush=True,
            )
            state_out.parent.mkdir(parents=True, exist_ok=True)
            tmp_p = state_out.with_suffix(".tmp")
            torch.save(
                {
                    "arm": V5_NAME, "train_seed": int(train_seed), "n_pop": int(n_pop), "evo_gens": int(evo_gens),
                    "last_gen": gen_idx, "layout": eff_layout,
                    "pop": pop, "ema_scores": ema_scores, "p_scores": p_scores, "species": species,
                    "compat_thresh": compat_thresh, "archive": archive, "mem_f": mem_f, "mem_cr": mem_cr,
                    "mem_ptr": mem_ptr, "hof": hof, "dev_trace": dev_trace, "gen_log": gen_log,
                    "species_counts": species_counts, "gen_times": gen_times, "rng_state": rng.get_state(),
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
    val_scores = eval_v5_candidates(
        cand_vecs=cand_stack, birth_seeds_reps=val_b_seeds, stream_dev=val_stream, score_mask=score_mask,
        n_mid=n_mid, chunk_trials=chunk_trials, max_d_ticks=max_d_ticks, layout=eff_layout, device=device,
    )
    win_idx = int(torch.argmax(val_scores).item())
    selected = cand_stack[win_idx].detach().cpu()
    dec_sel = decode_v5_genome(selected)
    t_end = time.perf_counter()

    return selected, {
        "arm": V5_NAME,
        "train_seed": int(train_seed),
        "evo_gens": int(evo_gens),
        "layout": eff_layout,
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
        "gen_log": gen_log,
    }


# ---------------------------------------------------------------------------
# Full Blind Evaluation, Causal Ablations & Closed-Box Flow Structure Diagnostics
# ---------------------------------------------------------------------------

def eval_v5_on_stream(
    *,
    genome: torch.Tensor,
    stream: Any,
    train_seed: int,
    n_mid: int = N_MID_V5,
    chunk_trials: int = 1200,
    n_reps: int = 4,
    layout: str = "auto",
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

    g_batch = genome.to(device=device, dtype=torch.float32)[None, :].expand(b_eval, V5_DIM).contiguous()
    b_seeds = [100_000 + int(train_seed) * 10_000 + r * 1_000 + w_idx for r in range(n_reps) for w_idx in range(n_eval)]

    sb, pb = init_mac_v5_box_batch(
        raw_genomes=g_batch, birth_seeds=b_seeds,
        port_dim=int(stream.port_dim), n_mid=n_mid, action_dim=int(stream.action_dim), device=device,
    )
    if frozen_fluid and frozen_fields is not None:
        for fk in ("grid_p", "grid_vx", "grid_vy", "grid_vz"):
            sb[fk].copy_(frozen_fields[fk].to(device)[None, :].expand(b_eval, MAC_CELLS))

    rec_rew = torch.zeros((k_total, b_eval), dtype=torch.float32, device=device)
    rec_cm = torch.zeros((k_total, b_eval), dtype=torch.bool, device=device)
    rec_ht = torch.zeros((k_total, b_eval), dtype=torch.bool, device=device)

    run_mac_v5_rollout_cuda(
        b_size=b_eval, k_start=0, k_end=k_total, plastic=plastic, omit_sensory=False,
        frozen_fluid=frozen_fluid, layout=layout,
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


def run_reward_offset_audit_v5(
    *,
    genome: torch.Tensor,
    world_tag: str,
    train_seed: int,
    n_mid: int,
    chunk_trials: int,
    layout: str,
    device: torch.device,
) -> dict[str, Any]:
    s_00 = build_dynamic_dev_stream(world_tag, EVAL_WORLD_SEEDS, split="eval", reward_offset=0.00, era_len=1200, device=device)
    s_tax = build_dynamic_dev_stream(world_tag, EVAL_WORLD_SEEDS, split="eval", reward_offset=-0.05, era_len=1200, device=device)
    s_p50 = build_dynamic_dev_stream(world_tag, EVAL_WORLD_SEEDS, split="eval", reward_offset=+0.50, era_len=1200, device=device)
    out: dict[str, Any] = {}
    for tag, strm in (("offset_0.00", s_00), ("offset_-0.05", s_tax), ("offset_+0.50", s_p50)):
        sm, _, _ = eval_v5_on_stream(
            genome=genome, stream=strm, train_seed=train_seed,
            n_mid=n_mid, chunk_trials=chunk_trials, n_reps=2, layout=layout, device=device, plastic=True,
        )
        out[tag] = {
            "late3_mean_acc_300": round(float(sm["late3_mean_acc_300"]["mean"]), 5),
            "commit_acc": round(float(sm["commit_acc"]["mean"]), 5),
            "dead_motor_frac": sm["dead_motor_frac"],
        }
    return out


def _sample_window_fields_v5(
    sb: dict[str, Any],
    pb: dict[str, Any],
    val_stream_4: Any,
    score_mask: torch.Tensor,
    k_start: int,
    k_end: int,
    layout: str,
) -> dict[str, Any]:
    b_size = int(val_stream_4.b_unit)
    h_s, vel_s, p_s, hb_s = [], [], [], []
    gp_s, gvx_s, gvy_s, gvz_s = [], [], [], []
    for k_t in range(int(k_start), int(k_end)):
        run_mac_v5_rollout_cuda(
            b_size=b_size, k_start=k_t, k_end=k_t + 1, plastic=True, omit_sensory=False, layout=layout,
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


def run_depth_and_flow_diagnosis_v5(
    *,
    genome: torch.Tensor,
    val_stream_4: Any,
    n_mid: int,
    chunk_trials: int,
    layout: str,
    device: torch.device,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, torch.Tensor]]:
    b_size = int(val_stream_4.b_unit)
    seeds = list(val_stream_4.unit_seeds)
    g_batch = genome.to(device=device, dtype=torch.float32)[None, :].expand(b_size, V5_DIM).contiguous()
    sb, pb = init_mac_v5_box_batch(
        raw_genomes=g_batch, birth_seeds=seeds,
        port_dim=int(val_stream_4.port_dim), n_mid=n_mid, action_dim=int(val_stream_4.action_dim), device=device,
    )
    score_mask = v2.build_late_score_mask(val_stream_4.total_ticks, val_stream_4.world_ref.era_bounds, device=device)
    sync_v5_W_T_from_L(sb, pb)
    W_0 = sb["W_T"].clone()

    run_mac_v5_rollout_cuda(
        b_size=b_size, k_start=0, k_end=1160, plastic=True, omit_sensory=False, layout=layout,
        r_hit=val_stream_4.r_hit, r_miss=val_stream_4.r_miss, r_off=val_stream_4.r_off,
        obs_unit=val_stream_4.obs_unit, tgt_unit=val_stream_4.target_unit, rdy_unit=val_stream_4.ready_unit,
        score_mask=score_mask, shuffled_rewards=None, state_bufs=sb, param_bufs=pb, chunk_trials=chunk_trials,
    )
    w_e0 = _sample_window_fields_v5(sb, pb, val_stream_4, score_mask, 1160, 1200, layout)
    sync_v5_W_T_from_L(sb, pb)
    W_1200 = sb["W_T"].clone()

    run_mac_v5_rollout_cuda(
        b_size=b_size, k_start=1200, k_end=2360, plastic=True, omit_sensory=False, layout=layout,
        r_hit=val_stream_4.r_hit, r_miss=val_stream_4.r_miss, r_off=val_stream_4.r_off,
        obs_unit=val_stream_4.obs_unit, tgt_unit=val_stream_4.target_unit, rdy_unit=val_stream_4.ready_unit,
        score_mask=score_mask, shuffled_rewards=None, state_bufs=sb, param_bufs=pb, chunk_trials=chunk_trials,
    )
    w_e1 = _sample_window_fields_v5(sb, pb, val_stream_4, score_mask, 2360, 2400, layout)
    sync_v5_W_T_from_L(sb, pb)
    W_2400 = sb["W_T"].clone()
    th_2400 = sb["theta"].clone()

    run_mac_v5_rollout_cuda(
        b_size=b_size, k_start=2400, k_end=3560, plastic=True, omit_sensory=False, layout=layout,
        r_hit=val_stream_4.r_hit, r_miss=val_stream_4.r_miss, r_off=val_stream_4.r_off,
        obs_unit=val_stream_4.obs_unit, tgt_unit=val_stream_4.target_unit, rdy_unit=val_stream_4.ready_unit,
        score_mask=score_mask, shuffled_rewards=None, state_bufs=sb, param_bufs=pb, chunk_trials=chunk_trials,
    )
    w_e2 = _sample_window_fields_v5(sb, pb, val_stream_4, score_mask, 3560, 3600, layout)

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
    dW_e2 = (W_3600 := None)
    del dW_e2
    sync_v5_W_T_from_L(sb, pb)
    W_3600 = sb["W_T"].clone()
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

    vx_ef, vy_ef, vz_ef, div_rms, curl_rms = v4._compute_box_vorticity_and_energy(gvx_t, gvy_t, gvz_t)
    sp_dir_div = v4._compute_spatial_dir_diversity(w_e1["vel"])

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
    sh01_l2, sh01_cos = v4._vec_shift(vm_1, vm_0)
    sh12_l2, sh12_cos = v4._vec_shift(vm_2, vm_1)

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


def evaluate_all_v5_runs(
    *,
    runs_dir: Path,
    out_json: Path,
    n_mid: int = N_MID_V5,
    chunk_trials: int = 1200,
    eval_reps: int = 4,
    layout: str = "auto",
    eval_seeds: tuple[int, ...] | list[int] | None = None,
    device: torch.device,
) -> dict[str, Any]:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    t0 = time.perf_counter()
    eff_layout = resolve_v5_layout(layout, device)
    if eval_seeds is None:
        found: list[int] = []
        for p in runs_dir.glob("box768_s*.pt"):
            m = re.fullmatch(r"box768_s(\d+)", p.stem)
            if m:
                found.append(int(m.group(1)))
        seeds_list = sorted(found) if found else [0, 1, 2]
    else:
        seeds_list = [int(x) for x in eval_seeds]
    world_tag = "mirror_s_long"
    eval_1200 = build_dynamic_dev_stream(world_tag, EVAL_WORLD_SEEDS, split="eval", era_len=1200, device=device)
    eval_2400 = build_dynamic_dev_stream(world_tag, EVAL_WORLD_SEEDS, split="eval", era_len=2400, device=device)
    val_stream_4 = build_dynamic_dev_stream(world_tag, VAL_DEV_SEEDS[:4], split="dev", era_len=1200, device=device)
    bench_summary = benchmark_v5_layout(device, layout=eff_layout, n_mid=n_mid)

    per_seed_res: dict[str, Any] = {}
    pw12_by_seed: list[list[dict[str, float]]] = []
    pw24_by_seed: list[list[dict[str, float]]] = []
    evo_gens_obs = 160

    for s in seeds_list:
        ck_path = runs_dir / f"box768_s{s}.pt"
        if not ck_path.is_file():
            raise FileNotFoundError(f"Missing trained V5 checkpoint: {ck_path}")
        tr_data = torch.load(ck_path, map_location="cpu", weights_only=False)
        g_champ = tr_data["genome"].clone()
        tlog = tr_data["tlog"]
        evo_gens_obs = int(tlog.get("evo_gens", evo_gens_obs))

        print(f"\n=== EVALUATING [{V5_NAME} | seed={s} | layout={eff_layout}] ===", flush=True)
        ev12, pw12, rew12 = eval_v5_on_stream(
            genome=g_champ, stream=eval_1200, train_seed=s,
            n_mid=n_mid, chunk_trials=chunk_trials, n_reps=eval_reps, layout=eff_layout, device=device, plastic=True,
        )
        ev24, pw24, _ = eval_v5_on_stream(
            genome=g_champ, stream=eval_2400, train_seed=s,
            n_mid=n_mid, chunk_trials=chunk_trials, n_reps=eval_reps, layout=eff_layout, device=device, plastic=True,
        )
        np12, _, _ = eval_v5_on_stream(
            genome=g_champ, stream=eval_1200, train_seed=s,
            n_mid=n_mid, chunk_trials=chunk_trials, n_reps=2, layout=eff_layout, device=device, plastic=False,
        )
        perm_gen = torch.Generator(device="cpu").manual_seed(800_000 + s)
        t_perm = torch.randperm(eval_1200.total_ticks, generator=perm_gen).to(device)
        shuf_r = rew12[:, : 2 * int(eval_1200.b_unit)][t_perm].contiguous()
        shuf12, _, _ = eval_v5_on_stream(
            genome=g_champ, stream=eval_1200, train_seed=s,
            n_mid=n_mid, chunk_trials=chunk_trials, n_reps=2, layout=eff_layout, device=device, plastic=True, shuffled_rewards=shuf_r,
        )
        depth_bins, mac_diag, steady_fields = run_depth_and_flow_diagnosis_v5(
            genome=g_champ, val_stream_4=val_stream_4, n_mid=n_mid, chunk_trials=chunk_trials, layout=eff_layout, device=device,
        )

        frz12, pw_frz12, _ = eval_v5_on_stream(
            genome=g_champ, stream=eval_1200, train_seed=s,
            n_mid=n_mid, chunk_trials=chunk_trials, n_reps=eval_reps, layout=eff_layout, device=device,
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
        for ktag, idxs in (("zero_force_1200", (18, 19)), ("zero_cfneg_1200", (19,))):
            g_z = g_champ.clone()
            for gi in idxs:
                g_z[gi] = 0.0
            zk12, pw_zk12, _ = eval_v5_on_stream(
                genome=g_z, stream=eval_1200, train_seed=s,
                n_mid=n_mid, chunk_trials=chunk_trials, n_reps=eval_reps, layout=eff_layout, device=device, plastic=True,
            )
            mech_ab[ktag] = {
                "summary": zk12,
                "delta_vs_full": _paired_comparison(
                    [pw["late3_mean_acc_300"] for pw in pw_zk12],
                    [pw["late3_mean_acc_300"] for pw in pw12],
                ),
            }

        rew_audit = run_reward_offset_audit_v5(
            genome=g_champ, world_tag=world_tag, train_seed=s, n_mid=n_mid,
            chunk_trials=chunk_trials, layout=eff_layout, device=device,
        )
        s_res = {
            "train_log": tlog,
            "raw_genome": [round(float(x), 6) for x in g_champ.tolist()],
            "decoded_genome": format_decoded_v5_genome(g_champ),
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
            f"  [{V5_NAME} s{s}] EVAL-1200 late3_300={ev12['late3_mean_acc_300']['mean']:.4f} dead={ev12['dead_motor_frac']:.4f} "
            f"| EVAL-2400 late3_300={ev24['late3_mean_acc_300']['mean']:.4f} "
            f"| frz={mech_ab['frozen_fluid_1200']['delta_vs_full']['diff_mean']:+.4f}(p={mech_ab['frozen_fluid_1200']['delta_vs_full']['p_exact']:.4g}) "
            f"| zF={mech_ab['zero_force_1200']['delta_vs_full']['diff_mean']:+.4f} "
            f"| E(x/y/z)=({mac_diag['vx_energy_frac']:.3f}/{mac_diag['vy_energy_frac']:.3f}/{mac_diag['vz_energy_frac']:.3f}) "
            f"| sp_div={mac_diag['spatial_dir_diversity']:.4f} curl={mac_diag['curl_rms']:.4f}",
            flush=True,
        )

    n_w = len(pw12_by_seed[0])
    n_seeds = len(seeds_list)
    agg_keys = ("overall_return", "commit_acc", "late3_mean_acc_300", "late3_mean_acc_100", "era0_late_acc", "era1_late_acc", "era2_late_acc", "revisit_first4_acc")
    agg_pw_12 = {m: [float(np.mean([pw12_by_seed[si][wi][m] for si in range(n_seeds)])) for wi in range(n_w)] for m in agg_keys}
    agg_pw_24 = {m: [float(np.mean([pw24_by_seed[si][wi][m] for si in range(n_seeds)])) for wi in range(n_w)] for m in agg_keys}

    ddof_val = 1 if n_seeds > 1 else 0
    seed_stats_12, seed_stats_24 = {}, {}
    for m in ("commit_acc", "late3_mean_acc_300", "late3_mean_acc_100", "era0_late_acc", "era1_late_acc", "era2_late_acc", "revisit_first4_acc"):
        vals12 = [float(per_seed_res[str(si)]["eval_1200"][m]["mean"]) for si in seeds_list]
        vals24 = [float(per_seed_res[str(si)]["eval_2400"][m]["mean"]) for si in seeds_list]
        seed_stats_12[m] = {"per_seed": [round(v, 5) for v in vals12], "mean": round(float(np.mean(vals12)), 5), "std": round(float(np.std(vals12, ddof=ddof_val)), 5), "min": round(float(min(vals12)), 5)}
        seed_stats_24[m] = {"per_seed": [round(v, 5) for v in vals24], "mean": round(float(np.mean(vals24)), 5), "std": round(float(np.std(vals24, ddof=ddof_val)), 5), "min": round(float(min(vals24)), 5)}

    paired_vs_arm_a: dict[str, Any] = {}
    abc_runs_dir = DATA_DIR / "abc_v2_runs"
    if all((abc_runs_dir / f"A_s{s}.pt").is_file() for s in (0, 1, 2)):
        a_pw12_s, a_pw24_s = [], []
        for s in (0, 1, 2):
            ack = torch.load(abc_runs_dir / f"A_s{s}.pt", map_location="cpu", weights_only=False)
            ag = ack["genome"].clone()
            _, apw12, _ = v2.eval_v2_arm_on_stream(
                arm="A", genome=ag, stream=eval_1200, train_seed=s,
                n_mid=192, chunk_trials=chunk_trials, n_reps=eval_reps, device=device, plastic=True,
            )
            _, apw24, _ = v2.eval_v2_arm_on_stream(
                arm="A", genome=ag, stream=eval_2400, train_seed=s,
                n_mid=192, chunk_trials=chunk_trials, n_reps=eval_reps, device=device, plastic=True,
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
                n_mid=192, chunk_trials=chunk_trials, n_reps=eval_reps, device=device, plastic=True,
            )
            _, vpw24, _ = v3.eval_v3_on_stream(
                genome=vg, stream=eval_2400, train_seed=s,
                n_mid=192, chunk_trials=chunk_trials, n_reps=eval_reps, device=device, plastic=True,
            )
            v3_pw12_s.append(vpw12)
            v3_pw24_s.append(vpw24)
        v3_agg_12 = {m: [float(np.mean([v3_pw12_s[si][wi][m] for si in range(3)])) for wi in range(n_w)] for m in agg_keys}
        v3_agg_24 = {m: [float(np.mean([v3_pw24_s[si][wi][m] for si in range(3)])) for wi in range(n_w)] for m in agg_keys}
        paired_vs_v3 = {
            "eval_1200": {m: _paired_comparison(agg_pw_12[m], v3_agg_12[m]) for m in agg_keys},
            "eval_2400": {m: _paired_comparison(agg_pw_24[m], v3_agg_24[m]) for m in agg_keys},
        }

    paired_vs_v4: dict[str, Any] = {}
    v4_runs_dir = DATA_DIR / "box_v4_runs"
    if all((v4_runs_dir / f"box_s{s}.pt").is_file() for s in (0, 1, 2)):
        v4_pw12_s, v4_pw24_s = [], []
        for s in (0, 1, 2):
            v4ck = torch.load(v4_runs_dir / f"box_s{s}.pt", map_location="cpu", weights_only=False)
            v4g = v4ck["genome"].clone()
            _, v4pw12, _ = v4.eval_v4_on_stream(
                genome=v4g, stream=eval_1200, train_seed=s,
                n_mid=192, chunk_trials=chunk_trials, n_reps=eval_reps, device=device, plastic=True,
            )
            _, v4pw24, _ = v4.eval_v4_on_stream(
                genome=v4g, stream=eval_2400, train_seed=s,
                n_mid=192, chunk_trials=chunk_trials, n_reps=eval_reps, device=device, plastic=True,
            )
            v4_pw12_s.append(v4pw12)
            v4_pw24_s.append(v4pw24)
        v4_agg_12 = {m: [float(np.mean([v4_pw12_s[si][wi][m] for si in range(3)])) for wi in range(n_w)] for m in agg_keys}
        v4_agg_24 = {m: [float(np.mean([v4_pw24_s[si][wi][m] for si in range(3)])) for wi in range(n_w)] for m in agg_keys}
        paired_vs_v4 = {
            "eval_1200": {m: _paired_comparison(agg_pw_12[m], v4_agg_12[m]) for m in agg_keys},
            "eval_2400": {m: _paired_comparison(agg_pw_24[m], v4_agg_24[m]) for m in agg_keys},
        }

    for label, pd_comp in (
        ("V5(768/K=8) vs V4(192/K=32)", paired_vs_v4),
        ("V5(768/K=8) vs V3(periodic_yz)", paired_vs_v3),
        ("V5(768/K=8) vs Arm A(open-loop abs)", paired_vs_arm_a),
    ):
        if pd_comp:
            print(
                f"\nPaired {label}:"
                f"\n  EVAL-1200 late3_300 diff={pd_comp['eval_1200']['late3_mean_acc_300']['diff_mean']:+.5f} (p={pd_comp['eval_1200']['late3_mean_acc_300']['p_exact']:.5g})"
                f"\n  EVAL-2400 late3_300 diff={pd_comp['eval_2400']['late3_mean_acc_300']['diff_mean']:+.5f} (p={pd_comp['eval_2400']['late3_mean_acc_300']['p_exact']:.5g})",
                flush=True,
            )

    payload = {
        "config": {
            "arm_name": V5_NAME,
            "world_tag": world_tag,
            "dim": V5_DIM,
            "n_mid": n_mid,
            "k_syn": K_SYN_V5,
            "mac_n": MAC_N,
            "evo_gens": evo_gens_obs,
            "n_pop": 96,
            "n_dev": 4,
            "seeds": seeds_list,
            "eval_seeds": seeds_list,
            "fitness": "per_era_late_25pct",
            "eval_gpu": torch.cuda.get_device_name(0),
            "eval_layout": eff_layout,
        },
        "benchmark": bench_summary,
        "per_seed": per_seed_res,
        "seed_stats_1200": seed_stats_12,
        "seed_stats_2400": seed_stats_24,
        "world_agg_1200": {m: _summarize_vector(v) for m, v in agg_pw_12.items()},
        "world_agg_2400": {m: _summarize_vector(v) for m, v in agg_pw_24.items()},
        "paired_vs_v4": paired_vs_v4,
        "paired_vs_v3": paired_vs_v3,
        "paired_vs_arm_a": paired_vs_arm_a,
        "eval_wall_sec": round(time.perf_counter() - t0, 2),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved V5 results to {out_json} (eval_wall={payload['eval_wall_sec']:.1f}s)", flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=str, default=None)
    parser.add_argument("--mode", type=str, required=True, choices=["preflight", "bench-ab", "train", "eval"])
    parser.add_argument("--layout", type=str, default="auto", choices=["auto", *ALL_V5_LAYOUTS])
    parser.add_argument("--train-seed", type=int, default=0)
    parser.add_argument("--evo-gens", type=int, default=160)
    parser.add_argument("--n-pop", type=int, default=96)
    parser.add_argument("--n-dev", type=int, default=4)
    parser.add_argument("--era-len", type=int, default=1200)
    parser.add_argument("--n-mid", type=int, default=N_MID_V5)
    parser.add_argument("--eval-reps", type=int, default=4)
    parser.add_argument("--eval-seeds", type=str, default="auto")
    parser.add_argument("--runs-dir", type=str, default=str(DATA_DIR / "box768_v5_runs"))
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA device required"

    if args.mode == "preflight":
        preflight_verify(device, layout=args.layout, n_mid=args.n_mid, run_bench=False)
        print("V5 preflight passed cleanly.", flush=True)
        return

    if args.mode == "bench-ab":
        out_j = Path(args.out_json) if args.out_json else None
        benchmark_v5_ab(device, out_json=out_j)
        return

    if args.mode == "train":
        runs_dir = Path(args.runs_dir)
        runs_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = runs_dir / f"box768_s{args.train_seed}.pt"
        state_path = runs_dir / f"box768_s{args.train_seed}_gen{args.evo_gens}_state.pt"
        g_champ, tlog = train_v5_shade(
            world_tag="mirror_s_long", train_seed=args.train_seed,
            evo_gens=args.evo_gens, n_pop=args.n_pop, n_dev=args.n_dev, n_mid=args.n_mid,
            chunk_trials=1200, max_d_ticks=96, era_len=args.era_len, layout=args.layout,
            device=device, state_out=state_path,
        )
        tmp_c = ckpt_path.with_suffix(".tmp")
        torch.save({"arm": V5_NAME, "train_seed": int(args.train_seed), "genome": g_champ, "tlog": tlog}, tmp_c)
        os.replace(tmp_c, ckpt_path)
        print(f"Saved trained V5 checkpoint to {ckpt_path} and resume state to {state_path}", flush=True)
        return

    if args.mode == "eval":
        out_j = Path(args.out_json) if args.out_json else (Path(args.runs_dir) / "ns_mac_v5_box768_results.json")
        es_arg = str(args.eval_seeds).strip()
        eval_seeds_parsed = None if es_arg.lower() == "auto" else [int(x.strip()) for x in es_arg.split(",") if x.strip()]
        evaluate_all_v5_runs(
            runs_dir=Path(args.runs_dir), out_json=out_j,
            n_mid=args.n_mid, chunk_trials=1200, eval_reps=args.eval_reps,
            layout=args.layout, eval_seeds=eval_seeds_parsed, device=device,
        )
        return


if __name__ == "__main__":
    main()
