"""V6 Volumetric Sensory/Motor Source-Sink Closed-Box MAC Navier-Stokes (`mac_v6_ioflow`, 29D).

Extends the closed-loop 3D MAC Navier-Stokes neural fluid architecture with 4 unbounded genes
giving sensory (S) and motor (M) neurons volumetric void mass source/sink coupling instead of
internal momentum forcing at the motor layer:
  - Internal neurons (`mid`): preserve internal body force `f_neu` + damping `damp` via P2G.
  - Sensory ports (`S`, x=0): emit volumetric flow into continuous pressure (`p_star`):
      `q_S[s] = c_io_s_pos * max(x_k[s], 0) + c_io_s_neg * max(-x_k[s], 0)`.
  - Motor ports (`M`, x=1): omit internal P2G momentum force/drag and exchange volumetric flow:
      `q_M[m] = c_io_m_pos * hp_mot[m] + c_io_m_neg * hn_mot[m]`.
  - Pure FP32 (`allow_tf32 = False`), `0 B` register spill across both `192/K=32` and `768/K=8`
    NVRTC CUDA engines, and zero `(S+M)` permutation / zero-forcing leaks.

Supports three topologies under unified comparative probing, training, and blind evaluation:
  - `box192_k32`:      N_mid=192, K_SYN=32 pure Euclidean neighborhood (`mac_v4_box` topology)
  - `box768_k8_local`: N_mid=768, K_SYN=8 pure Euclidean neighborhood (`mac_v5_box768` topology)
  - `box768_k8_sw`:    N_mid=768, K_SYN=8 small-world (6 nearest + 2 deterministic long-range, 0 S->M)
"""

from __future__ import annotations

import argparse
from collections import OrderedDict, deque
import ctypes
from dataclasses import dataclass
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
from experiments.genomic_agent import mac_ns_v5_box768 as v5  # noqa: E402
from experiments.genomic_agent.highres_fluid_genetics import (  # noqa: E402
    PROBE_METRICS,
    VAL_DEV_SEEDS,
    _assert_disjoint_dev_seeds,
    build_dynamic_dev_stream,
    dynamic_dev_seeds,
)
from experiments.genomic_agent.litmus_worlds import (  # noqa: E402
    PHASE_CUE1,
    PHASE_READY,
    TemporalXORDistractorConfig,
    TemporalXORDistractorWorld,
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
MAX_P: int = 16
MAX_A: int = 4
V6_DIM: int = 29
V6_BLOCKS: tuple[slice, slice, slice] = (slice(0, 7), slice(7, 13), slice(13, 29))
V6_NAME: str = "mac_v6_ioflow"

ALL_V6_TOPOS: tuple[str, ...] = ("box192_k32", "box192_k8_local", "box768_k8_local", "box768_k8_sw")
ALL_INPUT_MODES: tuple[str, ...] = ("clamped", "pulse")
TOPO_SPECS: dict[str, tuple[int, int, float, float]] = {
    # topo -> (n_mid, k_syn, init_d_ticks, init_l_syn)
    "box192_k32": (192, 32, 20.0, 0.45),
    "box192_k8_local": (192, 8, 20.0, 0.30),
    "box768_k8_local": (768, 8, 24.0, 0.18),
    "box768_k8_sw": (768, 8, 24.0, 0.45),
    "box768_k32_local": (768, 32, 24.0, 0.25),
}


def _normalize_input_mode(input_mode: str) -> str:
    im = str(input_mode)
    if im not in ALL_INPUT_MODES:
        raise ValueError(f"Unknown input_mode={input_mode!r}, expected one of {ALL_INPUT_MODES}")
    return im

_V6_KERNEL_CACHE: dict[tuple[Any, ...], tuple[ctypes.CDLL, ctypes.c_void_p, dict[str, Any]]] = {}
_BOX6_GEOM_CACHE: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
MAX_BOX6_GEOM_CACHE: int = 256


@dataclass
class _V6Stream:
    """Unified vectorized stream supporting both dense Mirror S/B4 and sparse-ready Mirror A."""

    world_tag: str
    split: str
    reward_offset: float
    device: torch.device
    unit_seeds: list[int]
    b_unit: int
    world_ref: Any
    cfg: Any
    port_dim: int
    action_dim: int
    total_ticks: int
    r_hit: float
    r_miss: float
    r_off: float
    obs_unit: torch.Tensor
    target_unit: torch.Tensor
    ready_unit: torch.Tensor
    phase_unit: torch.Tensor | None = None


def build_v6_stream(
    world_tag: str,
    world_seeds: list[int] | tuple[int, ...],
    *,
    split: str = "dev",
    reward_offset: float = 0.0,
    era_len: int | None = None,
    device: torch.device,
) -> Any:
    """Build dense `_DynamicStream` for Mirror S/B4, `_V6Stream` for Mirror A, or balanced `mirror_a4`."""
    if str(world_tag) == "mirror_a4":
        from experiments.genomic_agent.mac_ns_v7_pure import build_v7_stream

        return build_v7_stream(
            "mirror_a4", world_seeds, split=split, reward_offset=float(reward_offset), era_len=era_len, device=device
        )
    if str(world_tag) != "mirror_a":
        return build_dynamic_dev_stream(
            world_tag, world_seeds, split=split, reward_offset=float(reward_offset), era_len=era_len, device=device
        )

    seeds_l = [int(s) for s in world_seeds]
    if split == "dev":
        _assert_disjoint_dev_seeds(seeds_l)
    e_l = 1200 if era_len is None else int(era_len)
    cfg = TemporalXORDistractorConfig(
        port_dim=16,
        action_dim=4,
        era_lengths=(e_l, e_l, e_l),
        delay_choices=(1, 2),
        reward_offset=float(reward_offset),
    )
    w_ref = TemporalXORDistractorWorld(seeds_l, split=split, config=cfg, device="cpu")
    b_unit = len(seeds_l)
    p_dim = int(cfg.port_dim)
    a_dim = int(cfg.action_dim)
    tot_t = int(cfg.total_ticks)

    obs_cpu = torch.empty((tot_t, b_unit, p_dim), dtype=torch.float32)
    tgt_cpu = torch.empty((tot_t, b_unit), dtype=torch.long)
    ready_cpu = torch.empty((tot_t, b_unit), dtype=torch.bool)
    phase_cpu = torch.empty((tot_t, b_unit), dtype=torch.uint8)

    b_idx_cpu = torch.arange(b_unit, dtype=torch.long)
    inv_act_perm = torch.argsort(w_ref.action_perm, dim=1)
    zero_act = torch.zeros((b_unit,), dtype=torch.long)

    obs = w_ref.reset()
    for t in range(tot_t):
        obs_cpu[t].copy_(obs)
        phase_cpu[t].copy_(w_ref.phase.to(torch.uint8))
        ready_cpu[t].copy_(w_ref.phase == PHASE_READY)
        xor_cls = ((w_ref.c1 * w_ref.c2) > 0.0).long()
        canon_tgt = w_ref._target_tbl[b_idx_cpu, w_ref.current_era(), xor_cls]
        tgt_cpu[t].copy_(inv_act_perm[b_idx_cpu, canon_tgt])
        obs, _, _ = w_ref.step(zero_act)
    w_ref.reset()

    return _V6Stream(
        world_tag="mirror_a",
        split=split,
        reward_offset=float(reward_offset),
        device=device,
        unit_seeds=seeds_l,
        b_unit=b_unit,
        world_ref=w_ref,
        cfg=cfg,
        port_dim=p_dim,
        action_dim=a_dim,
        total_ticks=tot_t,
        r_hit=float(cfg.hit_reward + cfg.reward_offset),
        r_miss=float(cfg.miss_penalty + cfg.reward_offset),
        r_off=float(cfg.reward_offset),
        obs_unit=obs_cpu.to(device=device).contiguous(),
        target_unit=tgt_cpu.to(device=device).contiguous(),
        ready_unit=ready_cpu.to(device=device).contiguous(),
        phase_unit=phase_cpu.to(device=device).contiguous(),
    )


def _get_topo_spec(topo: str) -> tuple[int, int, float, float]:
    if topo not in TOPO_SPECS:
        raise ValueError(f"Unknown V6 topo '{topo}', expected one of {ALL_V6_TOPOS}")
    return TOPO_SPECS[topo]


# ---------------------------------------------------------------------------
# 29D Genome Encoding / Decoding & SHADE Selection
# ---------------------------------------------------------------------------

def make_v6_init_center(topo: str) -> torch.Tensor:
    _, _, d0, ls0 = _get_topo_spec(topo)
    base25 = v4.make_v4_init_center()
    base25[0] = math.log(float(d0))
    base25[6] = math.log(float(ls0))
    io4 = torch.tensor([1.0, 0.0, -1.0, 0.0], dtype=torch.float32)
    out = torch.cat([base25, io4], dim=0)
    assert out.numel() == V6_DIM
    return out


def decode_v6_genome(raw_g: torch.Tensor) -> dict[str, torch.Tensor]:
    if int(raw_g.shape[-1]) != V6_DIM:
        raise ValueError(f"Expected dim={V6_DIM}, got {raw_g.shape[-1]}")
    dec = v4.decode_v4_genome(raw_g[..., :25])
    dec["c_io_s_pos"] = raw_g[..., 25]
    dec["c_io_s_neg"] = raw_g[..., 26]
    dec["c_io_m_pos"] = raw_g[..., 27]
    dec["c_io_m_neg"] = raw_g[..., 28]
    return dec


def v6_genome_to_phenotype_vec(raw_g: torch.Tensor) -> torch.Tensor:
    if int(raw_g.shape[-1]) != V6_DIM:
        raise ValueError(f"Expected dim={V6_DIM}, got {raw_g.shape[-1]}")
    p25 = v4.v4_genome_to_phenotype_vec(raw_g[..., :25])
    p4 = torch.tanh(0.5 * raw_g[..., 25:29])
    return torch.cat([p25, p4], dim=-1)


def format_decoded_v6_genome(g_cpu: torch.Tensor) -> dict[str, Any]:
    res = v4.format_decoded_v4_genome(g_cpu[:25])
    for idx, name in (
        (25, "c_io_s_pos"),
        (26, "c_io_s_neg"),
        (27, "c_io_m_pos"),
        (28, "c_io_m_neg"),
    ):
        res[name] = round(float(g_cpu[idx].item()), 6)
    return res


def apply_v6_shade_selection(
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
) -> tuple[
    torch.Tensor,
    list[list[int]],
    float,
    list[tuple[torch.Tensor, torch.Tensor]],
    torch.Tensor,
    torch.Tensor,
    int,
    list[tuple[float, torch.Tensor]],
]:
    """Identical SHADE replacement & speciation to V4, projected into 29D phenotype space."""
    n_pop, dim = int(pop.shape[0]), int(pop.shape[1])
    succ_f, impr_f, succ_cr, impr_cr = [], [], [], []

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

    new_phenos = v6_genome_to_phenotype_vec(pop)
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


# ---------------------------------------------------------------------------
# Topology Builders + Disjoint S/M Volumetric Port P2G Table
# ---------------------------------------------------------------------------

def _build_io_port_p2g_tables(
    pos_src_u: torch.Tensor,  # (U, N_src, 3)
    port_dim: int,
    n_mid: int,
    action_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build `(U, 512)` int8 port-id (`-1` if none) and `(U, 512)` float32 weights for S and M ports."""
    u_len = int(pos_src_u.shape[0])
    dev = pos_src_u.device
    io_coords = torch.cat(
        [pos_src_u[:, :port_dim, :], pos_src_u[:, port_dim + n_mid : port_dim + n_mid + action_dim, :]],
        dim=1,
    )  # (U, 20, 3)
    n_io = port_dim + action_dim
    port_id_u = torch.full((u_len, MAC_CELLS), -1, dtype=torch.int8, device="cpu")
    port_w_u = torch.zeros((u_len, MAC_CELLS), dtype=torch.float32, device="cpu")

    coords_cpu = io_coords.detach().cpu().numpy().astype(np.float32)
    for ui in range(u_len):
        for pid in range(n_io):
            px, py, pz = float(coords_cpu[ui, pid, 0]), float(coords_cpu[ui, pid, 1]), float(coords_cpu[ui, pid, 2])
            sx = min(7.0, max(0.0, px * 8.0 - 0.5))
            sy = min(7.0, max(0.0, py * 8.0 - 0.5))
            sz = min(7.0, max(0.0, pz * 8.0 - 0.5))
            i0 = min(6, int(math.floor(sx)))
            j0 = min(6, int(math.floor(sy)))
            k0 = min(6, int(math.floor(sz)))
            tx, ty, tz = sx - i0, sy - j0, sz - k0
            wx0, wy0, wz0 = 1.0 - tx, 1.0 - ty, 1.0 - tz
            for di, wx in ((0, wx0), (1, tx)):
                if wx <= 0.0:
                    continue
                for dj, wy in ((0, wy0), (1, ty)):
                    if wy <= 0.0:
                        continue
                    for dk, wz in ((0, wz0), (1, tz)):
                        w = wx * wy * wz
                        if w <= 0.0:
                            continue
                        cell = ((i0 + di) << 6) | ((j0 + dj) << 3) | (k0 + dk)
                        existing = int(port_id_u[ui, cell].item())
                        assert existing == -1 or existing == pid, (
                            f"Port P2G collision at cell={cell}: {existing} vs {pid}"
                        )
                        port_id_u[ui, cell] = pid
                        port_w_u[ui, cell] = float(port_w_u[ui, cell].item() + w)
    return port_id_u.to(dev).contiguous(), port_w_u.to(dev).contiguous()


def _build_v6_syn_geometry(
    *,
    topo: str,
    pos_s_u: torch.Tensor,    # (U, P, 3) on CPU
    pos_mid_u: torch.Tensor,  # (U, N_mid, 3) on CPU
    pos_m_u: torch.Tensor,    # (U, A, 3) on CPU
    port_dim: int,
    n_mid: int,
    action_dim: int,
    long_range_scores_u: torch.Tensor | None = None,  # (U, N_tis, N_src) CPU uniform [0,1)
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build directed `(U, N_tis, K_SYN)` neighborhood table for the given topology."""
    _, k_syn, _, _ = _get_topo_spec(topo)
    u_cnt = int(pos_mid_u.shape[0])
    n_tis = n_mid + action_dim
    n_src = port_dim + n_tis
    dev = pos_mid_u.device

    pos_tis_u = torch.cat([pos_mid_u, pos_m_u], dim=1)  # (U, N_tis, 3)
    pos_src_u = torch.cat([pos_s_u, pos_tis_u], dim=1)  # (U, N_src, 3)
    d_ts = pos_tis_u[:, :, None, :] - pos_src_u[:, None, :, :]
    d2_ts = (d_ts * d_ts).sum(dim=-1)
    ti = torch.arange(n_tis, dtype=torch.long, device=dev)
    d2_ts[:, ti, port_dim + ti] = float("inf")
    if topo in ("box192_k8_local", "box768_k8_local", "box768_k32_local"):
        d2_ts[:, n_mid:, :port_dim] = float("inf")

    if topo in ("box192_k32", "box192_k8_local", "box768_k8_local", "box768_k32_local"):
        syn_d2_u, syn_nb_raw = torch.topk(d2_ts, k_syn, dim=-1, largest=False, sorted=True)
    else:
        assert topo == "box768_k8_sw" and k_syn == 8
        assert long_range_scores_u is not None
        _, nb_loc6 = torch.topk(d2_ts, 6, dim=-1, largest=False, sorted=True)  # (U, N_tis, 6)
        scores = long_range_scores_u.to(device=dev, dtype=torch.float32).clone()
        scores[:, ti, port_dim + ti] = -1.0
        scores[:, n_mid:, :port_dim] = -1.0  # Strictly zero S->M direct shortcuts
        u_idx = torch.arange(u_cnt, dtype=torch.long, device=dev)[:, None, None]
        scores[u_idx, ti[None, :, None], nb_loc6] = -1.0
        _, nb_sw2 = torch.topk(scores, 2, dim=-1, largest=True, sorted=True)
        syn_nb_raw = torch.cat([nb_loc6, nb_sw2], dim=-1)  # (U, N_tis, 8)
        syn_d2_u = d2_ts[u_idx, ti[None, :, None], syn_nb_raw]

    u_idx_3 = torch.arange(u_cnt, dtype=torch.long, device=dev)[:, None, None]
    d_ji_u = d_ts[u_idx_3, ti[None, :, None], syn_nb_raw]
    inv_d_ji_u = torch.where(syn_d2_u > 1e-12, torch.rsqrt(syn_d2_u.clamp_min(1e-12)), 0.0)
    syn_u_u = (d_ji_u * inv_d_ji_u[..., None]).contiguous()
    syn_nb_u = syn_nb_raw.to(torch.int16).contiguous()
    return syn_nb_u, syn_d2_u.contiguous(), syn_u_u


def _compute_graph_stats(
    syn_nb_1: torch.Tensor,  # (N_tis, K_SYN)
    port_dim: int,
    n_mid: int,
    action_dim: int,
) -> dict[str, Any]:
    nb_cpu = syn_nb_1.detach().cpu()
    n_tis, k_syn = int(nb_cpu.shape[0]), int(nb_cpu.shape[1])
    n_src = port_dim + n_tis
    adj: list[list[int]] = [[] for _ in range(n_src)]
    for ti in range(n_tis):
        dst = port_dim + ti
        for k in range(k_syn):
            adj[int(nb_cpu[ti, k].item())].append(dst)
    s_out = [len(adj[s]) for s in range(port_dim)]
    hops_all: list[int] = []
    unreachable = 0
    for s in range(port_dim):
        dist = {s: 0}
        q = deque([s])
        while q:
            u = q.popleft()
            for w in adj[u]:
                if w not in dist:
                    dist[w] = dist[u] + 1
                    q.append(w)
        for m in range(action_dim):
            d = dist.get(port_dim + n_mid + m)
            if d is None:
                unreachable += 1
            else:
                hops_all.append(d)
    hops_s = sorted(hops_all) if hops_all else [999]
    s_out_s = sorted(s_out)
    sc = int((nb_cpu[n_mid:, :] < port_dim).sum().item())
    return {
        "s_out_min": int(s_out_s[0]),
        "s_out_med": int(s_out_s[len(s_out_s) // 2]),
        "s_out_max": int(s_out_s[-1]),
        "sm_hops_min": int(hops_s[0]),
        "sm_hops_med": int(hops_s[len(hops_s) // 2]),
        "sm_hops_max": int(hops_s[-1]),
        "unreachable_pairs": int(unreachable),
        "s_to_m_shortcuts": int(sc),
    }


def pack_v6_coalesced_buffers(sb: dict[str, Any], pb: dict[str, Any]) -> None:
    topo = str(pb["topo"])
    n_mid, k_syn, _, _ = _get_topo_spec(topo)
    p_dim = int(pb["port_dim"])
    a_dim = int(pb["action_dim"])
    assert int(pb["n_mid"]) == n_mid

    pb["io_cell_port_u"], pb["io_cell_w_u"] = _build_io_port_p2g_tables(
        pb["pos_src_u"], p_dim, n_mid, a_dim
    )

    if k_syn == 32:
        v2.pack_v2_coalesced_buffers(sb, pb)
        pos_mid_u = pb["pos_src_u"][:, p_dim : p_dim + n_mid, :]
        pos_tis_u = pb["pos_src_u"][:, p_dim:, :]
        pb["p2g_csr_off_u"], pb["p2g_csr_n_u"], pb["p2g_csr_w_u"] = v5._build_p2g_csr_tables(pos_mid_u)
        pb["g2p_f4_u"] = v5._build_g2p_precomp_f4(pos_tis_u)
        return

    assert n_mid in (192, 768) and k_syn == 8
    ux_s16 = v2._to_s16_unit(pb["syn_ux_uT"])
    uy_s16 = v2._to_s16_unit(pb["syn_uy_uT"])
    uz_s16 = v2._to_s16_unit(pb["syn_uz_uT"])
    nb_s16 = pb["syn_nb_uT"].to(torch.int16)
    u4_uT = torch.stack([ux_s16, uy_s16, uz_s16, nb_s16], dim=-1)

    pb["syn_u4_mL"] = u4_uT[:, :, :n_mid, :].contiguous()
    pb["syn_u4_aL"] = u4_uT[:, :, n_mid:, :].permute(0, 2, 1, 3).contiguous()

    k_mL = pb["k_syn_hat_T"][:, :, :n_mid].contiguous()
    pb["k_mL"] = k_mL
    pb["k_syn_aL"] = pb["k_syn_hat_T"][:, :, n_mid:].permute(0, 2, 1).contiguous()

    # Motors omit internal P2G force scattering; build CSR / SELL-32 ONLY over mid [0..n_mid)
    pos_mid_u = pb["pos_src_u"][:, p_dim : p_dim + n_mid, :]
    pos_tis_u = pb["pos_src_u"][:, p_dim:, :]
    pb["p2g_csr_off_u"], pb["p2g_csr_n_u"], pb["p2g_csr_w_u"] = v5._build_p2g_csr_tables(pos_mid_u)
    if n_mid == 768:
        (
            pb["p2g_sell_meta_u"],
            pb["p2g_sell_n_u"],
            pb["p2g_sell_w_u"],
            pb["p2g_sell_stride"],
        ) = v5._build_p2g_sell32_tables(pb["p2g_csr_off_u"], pb["p2g_csr_n_u"], pb["p2g_csr_w_u"])
    # G2P velocity sampling still covers all n_tis nodes (mid + motor)
    pb["g2p_f4_u"] = v5._build_g2p_precomp_f4(pos_tis_u)

    w_mL = sb["W_T"][:, :, :n_mid].contiguous()
    sb["W_mL"] = w_mL
    sb["W_aL"] = sb["W_T"][:, :, n_mid:].permute(0, 2, 1).contiguous()
    sb["wk_mL"] = torch.stack([w_mL, k_mL], dim=-1).contiguous()

    sb["ce_mL"] = sb["ce_mat_T"][:, :, :n_mid, :].contiguous()
    sb["ce_aL"] = sb["ce_mat_T"][:, :, n_mid:, :].permute(0, 2, 1, 3).contiguous()
    sb["_last_w_layout"] = "interleaved" if n_mid == 192 else "split"


def sync_v6_W_T_from_L(sb: dict[str, Any], pb: dict[str, Any]) -> None:
    if int(pb["k_syn"]) == 32:
        v2.sync_W_T_from_L(sb, pb)
    else:
        v5.sync_v5_W_T_from_L(sb, pb)


def init_mac_v6_box_batch(
    *,
    topo: str,
    raw_genomes: torch.Tensor,
    birth_seeds: list[int],
    port_dim: int = MAX_P,
    action_dim: int = MAX_A,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any]]:
    n_m, k_syn, _, _ = _get_topo_spec(topo)
    g_dev = raw_genomes.to(device=device, dtype=torch.float32)
    b_size = int(g_dev.shape[0])
    if len(birth_seeds) != b_size:
        raise ValueError(f"Expected {b_size} birth_seeds, got {len(birth_seeds)}")
    p_dim, a_dim = int(port_dim), int(action_dim)
    assert p_dim == MAX_P and a_dim == MAX_A
    n_tis = n_m + a_dim
    n_src = p_dim + n_tis

    dec = decode_v6_genome(g_dev)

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
    uncached_seeds = [sk for sk in uniq_seeds if (topo, p_dim, n_m, a_dim, sk) not in _BOX6_GEOM_CACHE]
    for sk in uniq_seeds:
        ckey = (topo, p_dim, n_m, a_dim, sk)
        if ckey in _BOX6_GEOM_CACHE:
            _BOX6_GEOM_CACHE.move_to_end(ckey)

    if uncached_seeds:
        if topo == "box192_k8_local":
            ps_1 = default_sensory_coords(p_dim, 3, cpu_dev)[None, :, :].contiguous()
            pm_1 = default_motor_coords(a_dim, 3, cpu_dev)[None, :, :].contiguous()
            for sk in uncached_seeds:
                ckey = (topo, p_dim, n_m, a_dim, sk)
                accepted = None
                for attempt in range(64):
                    eff_seed = sk if attempt == 0 else (sk + attempt * 1_000_003)
                    g = torch.Generator(device="cpu").manual_seed(eff_seed)
                    pos_mid_1 = torch.rand((1, n_m, 3), generator=g, dtype=torch.float32)
                    zw_1 = torch.randn((n_tis, k_syn), generator=g, dtype=torch.float32)
                    syn_nb_1u, syn_d2_1u, syn_u_1u = _build_v6_syn_geometry(
                        topo=topo,
                        pos_s_u=ps_1,
                        pos_mid_u=pos_mid_1,
                        pos_m_u=pm_1,
                        port_dim=p_dim,
                        n_mid=n_m,
                        action_dim=a_dim,
                        long_range_scores_u=None,
                    )
                    syn_nb_1 = syn_nb_1u[0].contiguous()
                    sc_1 = int((syn_nb_1[n_m:, :] < p_dim).sum().item())
                    gs = _compute_graph_stats(syn_nb_1, p_dim, n_m, a_dim)
                    if sc_1 == 0 and int(gs["s_out_min"]) >= 1 and int(gs["unreachable_pairs"]) == 0:
                        accepted = {
                            "pos_mid": pos_mid_1[0].contiguous(),
                            "zw": zw_1.contiguous(),
                            "syn_nb": syn_nb_1,
                            "syn_d2": syn_d2_1u[0].contiguous(),
                            "syn_u": syn_u_1u[0].contiguous(),
                            "sc": sc_1,
                        }
                        break
                if accepted is None:
                    raise RuntimeError(f"Failed to sample reachable {topo} graph in 64 attempts (seed={sk})")
                _BOX6_GEOM_CACHE[ckey] = accepted
                _BOX6_GEOM_CACHE.move_to_end(ckey)
                while len(_BOX6_GEOM_CACHE) > MAX_BOX6_GEOM_CACHE:
                    _BOX6_GEOM_CACHE.popitem(last=False)
        else:
            pos_mid_new_l, zw_new_l, sw_scores_l = [], [], []
            for sk in uncached_seeds:
                g = torch.Generator(device="cpu").manual_seed(sk)
                pos_mid_new_l.append(torch.rand((n_m, 3), generator=g, dtype=torch.float32))
                zw_new_l.append(torch.randn((n_tis, k_syn), generator=g, dtype=torch.float32))
                if topo == "box768_k8_sw":
                    sw_scores_l.append(torch.rand((n_tis, n_src), generator=g, dtype=torch.float32))
            pos_mid_cpu_u = torch.stack(pos_mid_new_l, dim=0)
            zw_cpu_u = torch.stack(zw_new_l, dim=0)
            sw_cpu_u = torch.stack(sw_scores_l, dim=0) if sw_scores_l else None

            ps_cpu = default_sensory_coords(p_dim, 3, cpu_dev)
            pm_cpu = default_motor_coords(a_dim, 3, cpu_dev)
            pos_s_cpu = ps_cpu[None, :, :].expand(len(uncached_seeds), p_dim, 3).contiguous()
            pos_m_cpu = pm_cpu[None, :, :].expand(len(uncached_seeds), a_dim, 3).contiguous()

            syn_nb_cpu, syn_d2_cpu, syn_u_cpu = _build_v6_syn_geometry(
                topo=topo,
                pos_s_u=pos_s_cpu,
                pos_mid_u=pos_mid_cpu_u,
                pos_m_u=pos_m_cpu,
                port_dim=p_dim,
                n_mid=n_m,
                action_dim=a_dim,
                long_range_scores_u=sw_cpu_u,
            )
            for idx_u, sk in enumerate(uncached_seeds):
                ckey = (topo, p_dim, n_m, a_dim, sk)
                syn_nb_1 = syn_nb_cpu[idx_u].contiguous()
                sc_1 = int((syn_nb_1[n_m:, :] < p_dim).sum().item())
                assert sc_1 == 0, f"Unexpected S->M shortcut ({topo}, seed={sk}): {sc_1}"
                _BOX6_GEOM_CACHE[ckey] = {
                    "pos_mid": pos_mid_cpu_u[idx_u].contiguous(),
                    "zw": zw_cpu_u[idx_u].contiguous(),
                    "syn_nb": syn_nb_1,
                    "syn_d2": syn_d2_cpu[idx_u].contiguous(),
                    "syn_u": syn_u_cpu[idx_u].contiguous(),
                    "sc": sc_1,
                }
                _BOX6_GEOM_CACHE.move_to_end(ckey)
                while len(_BOX6_GEOM_CACHE) > MAX_BOX6_GEOM_CACHE:
                    _BOX6_GEOM_CACHE.popitem(last=False)

    ps_base = default_sensory_coords(p_dim, 3, device)
    pm_base = default_motor_coords(a_dim, 3, device)
    u_len = len(uniq_seeds)
    pos_s_u = ps_base[None, :, :].expand(u_len, p_dim, 3).contiguous()
    pos_m_u = pm_base[None, :, :].expand(u_len, a_dim, 3).contiguous()

    entries = [_BOX6_GEOM_CACHE[(topo, p_dim, n_m, a_dim, sk)] for sk in uniq_seeds]
    pos_mid_u = torch.stack([e["pos_mid"] for e in entries], dim=0).to(device)
    zw_u = torch.stack([e["zw"] for e in entries], dim=0).to(device)
    syn_nb_u = torch.stack([e["syn_nb"] for e in entries], dim=0).to(device)
    syn_d2_u = torch.stack([e["syn_d2"] for e in entries], dim=0).to(device)
    syn_u_u = torch.stack([e["syn_u"] for e in entries], dim=0).to(device)
    s_to_m_shortcuts = sum(int(e["sc"]) for e in entries)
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
        "topo": topo,
        "k_syn": int(k_syn),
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
        ("c_io_s_pos_b", "c_io_s_pos"),
        ("c_io_s_neg_b", "c_io_s_neg"),
        ("c_io_m_pos_b", "c_io_m_pos"),
        ("c_io_m_neg_b", "c_io_m_neg"),
    ):
        pb[dst_k] = _broadcast_vec(dec[src_k], 0.0, b_size, device).contiguous()

    sb: dict[str, Any] = {
        "W_T": w_T,
        "ce_mat_T": torch.zeros((b_size, k_syn, n_tis, 2), dtype=torch.float32, device=device),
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
    pack_v6_coalesced_buffers(sb, pb)
    return sb, pb


def permute_mac_v6_state_and_params(
    sb: dict[str, Any],
    pb: dict[str, Any],
    *,
    port_perm: torch.Tensor,
    action_perm: torch.Tensor,
) -> tuple[dict[str, Any], dict[str, Any]]:
    sync_v6_W_T_from_L(sb, pb)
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

    pack_v6_coalesced_buffers(sb_p, pb_p)
    return sb_p, pb_p


# ---------------------------------------------------------------------------
# NVRTC CUDA Kernels (`192/K=32` and `768/K=8`, 0B spill, S/M Void Source/Sink)
# ---------------------------------------------------------------------------

def _must_replace(src: str, old: str, new: str, label: str) -> str:
    cnt = src.count(old)
    assert cnt == 1, f"Expected exact 1 occurrence of '{label}', found {cnt}"
    return src.replace(old, new)


def _patch_v6_768_source(cfg: dict[str, Any]) -> str:
    src = v5._build_v5_csr_source(**cfg)
    src = _must_replace(
        src,
        "#define PLASTIC __PLASTIC__",
        "#define PLASTIC __PLASTIC__\n#define INPUT_PULSE __PULSE__",
        "768_pulse_def",
    )
    src = _must_replace(
        src,
        "mac_v5_box768_chunk(\n",
        "mac_v6_768_chunk(\n",
        "768_fn_name",
    )
    src = _must_replace(
        src,
        "    const float4* __restrict__ g2p_f4_u\n) {",
        "    const float4* __restrict__ g2p_f4_u,\n"
        "    const float* __restrict__ c_io_s_pos_b,\n"
        "    const float* __restrict__ c_io_s_neg_b,\n"
        "    const float* __restrict__ c_io_m_pos_b,\n"
        "    const float* __restrict__ c_io_m_neg_b,\n"
        "    const signed char* __restrict__ io_cell_port_u,\n"
        "    const float* __restrict__ io_cell_w_u\n) {",
        "768_sig",
    )
    src = _must_replace(
        src,
        "    __shared__ int sh_has_push, sh_has_drag;",
        "    __shared__ int sh_has_push, sh_has_drag;\n"
        "    __shared__ float sh_io_q[MAX_P + MAX_A];\n"
        "    __shared__ float sh_cio_sp, sh_cio_sn, sh_cio_mp, sh_cio_mn;",
        "768_smem",
    )
    src = _must_replace(
        src,
        "        sh_has_drag = (cfp < 0.0f || cfn < 0.0f) ? 1 : 0;",
        "        sh_has_drag = (cfp < 0.0f || cfn < 0.0f) ? 1 : 0;\n"
        "        sh_cio_sp = c_io_s_pos_b[b];\n"
        "        sh_cio_sn = c_io_s_neg_b[b];\n"
        "        sh_cio_mp = c_io_m_pos_b[b];\n"
        "        sh_cio_mn = c_io_m_neg_b[b];",
        "768_scalars",
    )
    src = _must_replace(
        src,
        "        if (tid < p_dim) {\n"
        "            sh_h[tid] = omit_sensory ? 0.0f : obs_unit[(k * b_unit + sh_ww) * p_dim + tid];\n"
        "        }",
        "        if (tid < p_dim) {\n"
        "            float sv = omit_sensory ? 0.0f : obs_unit[(k * b_unit + sh_ww) * p_dim + tid];\n"
        "            sh_h[tid] = sv;\n"
        "            sh_io_q[tid] = sh_cio_sp * fmaxf(sv, 0.0f) + sh_cio_sn * fmaxf(-sv, 0.0f);\n"
        "        }",
        "768_sensory_q",
    )
    src = _must_replace(
        src,
        "#if !FROZEN_FLUID\n"
        "                    float hnm = fmaxf(-tum, 0.0f);\n"
        "                    float push_m = (p_cfp > 0.0f ? p_cfp * hpm : 0.0f) + (p_cfn > 0.0f ? p_cfn * hnm : 0.0f);\n"
        "                    float damp_m = (p_cfp < 0.0f ? -p_cfp * hpm : 0.0f) + (p_cfn < 0.0f ? -p_cfn * hnm : 0.0f);\n"
        "                    float fx_m = 0.0f, fy_m = 0.0f, fz_m = 0.0f;\n"
        "                    if (push_m > 0.0f) {\n"
        "                        float sc_j = inv_m * INV_S16;\n"
        "                        float jx = jxm * sc_j, jy = jym * sc_j, jz = jzm * sc_j;\n"
        "                        float fs = push_m * rsqrtf(jx * jx + jy * jy + jz * jz + p_js2);\n"
        "                        fx_m = jx * fs; fy_m = jy * fs; fz_m = jz * fs;\n"
        "                    }\n"
        "#if L2_NFORCE\n"
        "                    g_nforce[b * n_tis + ni] = make_float4(fx_m, fy_m, fz_m, damp_m);\n"
        "#else\n"
        "                    sh_nfx[ni] = fx_m;\n"
        "                    sh_nfy[ni] = fy_m;\n"
        "                    sh_nfz[ni] = fz_m;\n"
        "                    if (has_drag) sh_nfd[ni] = damp_m;\n"
        "#endif\n"
        "#endif",
        "#if !FROZEN_FLUID\n"
        "                    float hnm = fmaxf(-tum, 0.0f);\n"
        "                    sh_io_q[p_dim + am_i] = sh_cio_mp * hpm + sh_cio_mn * hnm;\n"
        "#endif",
        "768_motor_q",
    )
    src = _must_replace(
        src,
        "int csr_base = g0_c * 6176;",
        "int csr_base = g0_c * 6144;",
        "768_csr_base",
    )
    src = _must_replace(
        src,
        "                    if (f == 3) {\n"
        "                        float om_gp = 1.0f - sh_gp;\n"
        "                        float4 v0 = *reinterpret_cast<const float4*>(&sh_p_grid[base]);\n"
        "                        float4 v1 = *reinterpret_cast<const float4*>(&sh_p_grid[base + 4]);\n"
        "                        r_b[0] = om_gp * v0.x; r_b[1] = om_gp * v0.y; r_b[2] = om_gp * v0.z; r_b[3] = om_gp * v0.w;\n"
        "                        r_b[4] = om_gp * v1.x; r_b[5] = om_gp * v1.y; r_b[6] = om_gp * v1.z; r_b[7] = om_gp * v1.w;\n"
        "                    } else {",
        "                    if (f == 3) {\n"
        "                        float om_gp = 1.0f - sh_gp;\n"
        "                        float4 v0 = *reinterpret_cast<const float4*>(&sh_p_grid[base]);\n"
        "                        float4 v1 = *reinterpret_cast<const float4*>(&sh_p_grid[base + 4]);\n"
        "                        r_b[0] = om_gp * v0.x; r_b[1] = om_gp * v0.y; r_b[2] = om_gp * v0.z; r_b[3] = om_gp * v0.w;\n"
        "                        r_b[4] = om_gp * v1.x; r_b[5] = om_gp * v1.y; r_b[6] = om_gp * v1.z; r_b[7] = om_gp * v1.w;\n"
        "                        int io_base = g0_c * MAC_CELLS + base;\n"
        "                        #pragma unroll\n"
        "                        for (int t = 0; t < 8; ++t) {\n"
        "                            signed char pid = __ldg(&io_cell_port_u[io_base + t]);\n"
        "                            if (pid >= 0) r_b[t] += __ldg(&io_cell_w_u[io_base + t]) * sh_io_q[(int)pid];\n"
        "                        }\n"
        "                    } else {",
        "768_zfwd_fused",
    )
    src = _must_replace(
        src,
        "                        else if (f == 3) {\n"
        "                            float om_gp = 1.0f - sh_gp;\n"
        "                            #pragma unroll\n"
        "                            for (int t = 0; t < 8; ++t) r[t] *= om_gp;\n"
        "                            dct2_fwd(r);\n"
        "                        } else { dct2_fwd(r); }",
        "                        else if (f == 3) {\n"
        "                            float om_gp = 1.0f - sh_gp;\n"
        "                            int io_base = g0_c * MAC_CELLS + base;\n"
        "                            #pragma unroll\n"
        "                            for (int t = 0; t < 8; ++t) {\n"
        "                                signed char pid = __ldg(&io_cell_port_u[io_base + t]);\n"
        "                                float qp = (pid >= 0) ? (__ldg(&io_cell_w_u[io_base + t]) * sh_io_q[(int)pid]) : 0.0f;\n"
        "                                r[t] = r[t] * om_gp + qp;\n"
        "                            }\n"
        "                            dct2_fwd(r);\n"
        "                        } else { dct2_fwd(r); }",
        "768_zfwd_plain",
    )
    src = _must_replace(
        src,
        "        #pragma unroll 1\n        for (int tau = 0; tau < sh_dticks; ++tau) {",
        "        #pragma unroll 1\n        for (int tau = 0; tau < sh_dticks; ++tau) {\n"
        "#if INPUT_PULSE\n"
        "            if (tau == 1) {\n"
        "                if (tid < p_dim) { sh_h[tid] = 0.0f; sh_io_q[tid] = 0.0f; }\n"
        "                __syncthreads();\n"
        "            }\n"
        "#endif",
        "768_pulse_loop",
    )
    return src


def _patch_v6_192_source(min_blks: int) -> str:
    src = v4._build_v4_cuda_source()
    src = _must_replace(
        src,
        "#define PLASTIC __PLASTIC__",
        "#define PLASTIC __PLASTIC__\n#define INPUT_PULSE __PULSE__",
        "192_pulse_def",
    )
    src = _must_replace(
        src,
        "#define MIN_BLKS ((COLLECT_DIAG || FROZEN_FLUID) ? 1 : 2)",
        f"#define MIN_BLKS ((COLLECT_DIAG || FROZEN_FLUID) ? 1 : {int(min_blks)})",
        "192_min_blks",
    )
    src = _must_replace(
        src,
        "mac_v4_box_chunk(\n",
        "mac_v6_192_chunk(\n",
        "192_fn_name",
    )
    src = _must_replace(
        src,
        "    float* __restrict__ diag_acc,\n"
        "    float* __restrict__ diag_max_w\n) {",
        "    float* __restrict__ diag_acc,\n"
        "    float* __restrict__ diag_max_w,\n"
        "    const float* __restrict__ c_io_s_pos_b,\n"
        "    const float* __restrict__ c_io_s_neg_b,\n"
        "    const float* __restrict__ c_io_m_pos_b,\n"
        "    const float* __restrict__ c_io_m_neg_b,\n"
        "    const signed char* __restrict__ io_cell_port_u,\n"
        "    const float* __restrict__ io_cell_w_u\n) {",
        "192_sig",
    )
    src = _must_replace(
        src,
        "    __shared__ float sh_cfpos, sh_cfneg, sh_jsat2, sh_calpha, sh_vsat2, sh_vsatpl2, sh_bfpl;",
        "    __shared__ float sh_cfpos, sh_cfneg, sh_jsat2, sh_calpha, sh_vsat2, sh_vsatpl2, sh_bfpl;\n"
        "    __shared__ float sh_io_q[MAX_P + MAX_A];\n"
        "    __shared__ float sh_cio_sp, sh_cio_sn, sh_cio_mp, sh_cio_mn;",
        "192_smem",
    )
    src = _must_replace(
        src,
        "        sh_bfpl = beta_flow_pl_b[b];",
        "        sh_bfpl = beta_flow_pl_b[b];\n"
        "        sh_cio_sp = c_io_s_pos_b[b];\n"
        "        sh_cio_sn = c_io_s_neg_b[b];\n"
        "        sh_cio_mp = c_io_m_pos_b[b];\n"
        "        sh_cio_mn = c_io_m_neg_b[b];",
        "192_scalars",
    )
    src = _must_replace(
        src,
        "        if (tid < p_dim) {\n"
        "            float sv = omit_sensory ? 0.0f : obs_unit[(k * b_unit + sh_ww) * p_dim + tid];\n"
        "            sh_h[0][tid] = sv;\n"
        "            sh_h[1][tid] = sv;\n"
        "        }",
        "        if (tid < p_dim) {\n"
        "            float sv = omit_sensory ? 0.0f : obs_unit[(k * b_unit + sh_ww) * p_dim + tid];\n"
        "            sh_h[0][tid] = sv;\n"
        "            sh_h[1][tid] = sv;\n"
        "            sh_io_q[tid] = sh_cio_sp * fmaxf(sv, 0.0f) + sh_cio_sn * fmaxf(-sv, 0.0f);\n"
        "        }",
        "192_sensory_q",
    )
    src = _must_replace(
        src,
        "#if !FROZEN_FLUID\n"
        "                    float hnm = fmaxf(-tum, 0.0f);\n"
        "                    float cf_p = sh_cfpos, cf_n = sh_cfneg;\n"
        "                    float push_m = (cf_p > 0.0f ? cf_p * hpm : 0.0f) + (cf_n > 0.0f ? cf_n * hnm : 0.0f);\n"
        "                    float damp_m = (cf_p < 0.0f ? -cf_p * hpm : 0.0f) + (cf_n < 0.0f ? -cf_n * hnm : 0.0f);\n"
        "                    if (push_m > 0.0f || damp_m > 0.0f) {\n"
        "                        float sc_j = inv_m * INV_S16;\n"
        "                        float jx = jxm * sc_j, jy = jym * sc_j, jz = jzm * sc_j;\n"
        "                        float fs = push_m * rsqrtf(jx * jx + jy * jy + jz * jz + sh_jsat2);\n"
        "                        int ps = (sh_g * n_src + p_dim + ni) * 3;\n"
        "                        p2g_force_cell(\n"
        "                            __ldg(&pos_src_u[ps + 0]), __ldg(&pos_src_u[ps + 1]), __ldg(&pos_src_u[ps + 2]),\n"
        "                            jx * fs, jy * fs, jz * fs, damp_m,\n"
        "                            sh_fc_x, sh_fc_y, sh_fc_z, sh_fc_d\n"
        "                        );\n"
        "                    }\n"
        "#endif",
        "#if !FROZEN_FLUID\n"
        "                    float hnm = fmaxf(-tum, 0.0f);\n"
        "                    sh_io_q[p_dim + am_i] = sh_cio_mp * hpm + sh_cio_mn * hnm;\n"
        "#endif",
        "192_motor_q",
    )
    src = _must_replace(
        src,
        "                    sh_p_grid[c] = (1.0f - sh_gp) * sh_p_grid[c];",
        "                    signed char io_pid = __ldg(&io_cell_port_u[sh_g * MAC_CELLS + c]);\n"
        "                    float io_qp = (io_pid >= 0) ? (__ldg(&io_cell_w_u[sh_g * MAC_CELLS + c]) * sh_io_q[(int)io_pid]) : 0.0f;\n"
        "                    sh_p_grid[c] = (1.0f - sh_gp) * sh_p_grid[c] + io_qp;",
        "192_p_inject",
    )
    src = _must_replace(
        src,
        "        #pragma unroll 1\n        for (int tau = 0; tau < sh_dticks; ++tau) {",
        "        #pragma unroll 1\n        for (int tau = 0; tau < sh_dticks; ++tau) {\n"
        "#if INPUT_PULSE\n"
        "            if (tau == 1) {\n"
        "                if (tid < p_dim) { sh_h[0][tid] = 0.0f; sh_h[1][tid] = 0.0f; sh_io_q[tid] = 0.0f; }\n"
        "                __syncthreads();\n"
        "            }\n"
        "#endif",
        "192_pulse_loop",
    )
    return src


def _build_v6_192_fast_source(min_blks: int, eh_regs: int = 8, k_syn: int = 32) -> str:
    """Zero-atomic CSR + fused StepB/X + zb G2P multi-block kernel (`256t`, `192/K=32` or `192/K=8`)."""
    k_s = int(k_syn)
    if k_s not in (8, 32):
        raise ValueError(f"Unsupported k_syn={k_syn} for 192-node fast kernel")
    edges_per_t = 8 if k_s == 8 else 16
    mid_stride = 192 if k_s == 8 else 384
    fn_name = "mac_v6_192_k8_fast_chunk" if k_s == 8 else "mac_v6_192_fast_chunk"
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
#define INPUT_PULSE __PULSE__
#define K_SYN {k_s}
#define EDGES_PER_T {edges_per_t}
#define BLOCK_THREADS 256
#define MID_STRIDE {mid_stride}
#define MIN_BLKS ((COLLECT_DIAG || FROZEN_FLUID) ? 1 : {int(min_blks)})
#define MAX_TIS 196
#define MAX_MID 192
#define MAX_SRC 212
#define MAX_P 16
#define MAX_A 4
#if FROZEN_FLUID
#define EH_REGS 16
#else
#define EH_REGS {int(eh_regs)}
#endif
#define MAC_N 8
#define MAC_CELLS 512
#define FLD_STRIDE 520
#define INV_S16 (1.0f / 32767.0f)
#define ISQ8 0.35355339059327376f
#define C8_1 0.46193976625564338f
#define C8_3 0.19134171618254489f
#define C16_1 0.49039264020161522f
#define C16_3 0.41573480615127262f
#define C16_5 0.27778511650980111f
#define C16_7 0.09754516100806413f
"""
    helpers = r"""
__device__ __forceinline__ float fast_tanhf(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ int mac_idx(int ix, int iy, int iz) {
    return (ix << 6) | (iy << 3) | iz;
}

__device__ __forceinline__ float get_vx(const float* sh_vx, int ix, int iy, int iz) {
    if (ix <= 0 || ix >= 8) return 0.0f;
    return sh_vx[mac_idx(ix, min(7, max(0, iy)), min(7, max(0, iz)))];
}

__device__ __forceinline__ float get_vy(const float* sh_vy, int ix, int iy, int iz) {
    if (iy <= 0 || iy >= 8) return 0.0f;
    return sh_vy[mac_idx(min(7, max(0, ix)), iy, min(7, max(0, iz)))];
}

__device__ __forceinline__ float get_vz(const float* sh_vz, int ix, int iy, int iz) {
    if (iz <= 0 || iz >= 8) return 0.0f;
    return sh_vz[mac_idx(min(7, max(0, ix)), min(7, max(0, iy)), iz)];
}

__device__ __forceinline__ float sample_vx_zb_g(const float* sh_vx, float gx, float gy, float gz) {
    float sx = fminf(8.0f, fmaxf(0.0f, gx));
    int i0 = min(7, (int)sx); float tx = sx - (float)i0; int i1 = (i0 + 1) & 7;
    float sy = fminf(7.0f, fmaxf(0.0f, gy));
    int j0 = min(6, (int)sy); float ty = sy - (float)j0; int j1 = j0 + 1;
    float sz = fminf(7.0f, fmaxf(0.0f, gz));
    int k0 = min(6, (int)sz); float tz = sz - (float)k0; int k1 = k0 + 1;
    float wy0 = 1.0f - ty, wz0 = 1.0f - tz;
    int b0 = i0 << 6, b1 = i1 << 6, y0 = j0 << 3, y1 = j1 << 3;
    float v00 = wz0 * sh_vx[b0 | y0 | k0] + tz * sh_vx[b0 | y0 | k1];
    float v01 = wz0 * sh_vx[b0 | y1 | k0] + tz * sh_vx[b0 | y1 | k1];
    float v10 = wz0 * sh_vx[b1 | y0 | k0] + tz * sh_vx[b1 | y0 | k1];
    float v11 = wz0 * sh_vx[b1 | y1 | k0] + tz * sh_vx[b1 | y1 | k1];
    return (1.0f - tx) * (wy0 * v00 + ty * v01) + tx * (wy0 * v10 + ty * v11);
}

__device__ __forceinline__ float sample_vy_zb_g(const float* sh_vy, float gx, float gy, float gz) {
    float sx = fminf(7.0f, fmaxf(0.0f, gx));
    int i0 = min(6, (int)sx); float tx = sx - (float)i0; int i1 = i0 + 1;
    float sy = fminf(8.0f, fmaxf(0.0f, gy));
    int j0 = min(7, (int)sy); float ty = sy - (float)j0; int j1 = (j0 + 1) & 7;
    float sz = fminf(7.0f, fmaxf(0.0f, gz));
    int k0 = min(6, (int)sz); float tz = sz - (float)k0; int k1 = k0 + 1;
    float wx0 = 1.0f - tx, wz0 = 1.0f - tz;
    int x0 = i0 << 6, x1 = i1 << 6, y0 = j0 << 3, y1 = j1 << 3;
    float v00 = wz0 * sh_vy[x0 | y0 | k0] + tz * sh_vy[x0 | y0 | k1];
    float v10 = wz0 * sh_vy[x1 | y0 | k0] + tz * sh_vy[x1 | y0 | k1];
    float v01 = wz0 * sh_vy[x0 | y1 | k0] + tz * sh_vy[x0 | y1 | k1];
    float v11 = wz0 * sh_vy[x1 | y1 | k0] + tz * sh_vy[x1 | y1 | k1];
    return (1.0f - ty) * (wx0 * v00 + tx * v10) + ty * (wx0 * v01 + tx * v11);
}

__device__ __forceinline__ float sample_vz_zb_g(const float* sh_vz, float gx, float gy, float gz) {
    float sx = fminf(7.0f, fmaxf(0.0f, gx));
    int i0 = min(6, (int)sx); float tx = sx - (float)i0; int i1 = i0 + 1;
    float sy = fminf(7.0f, fmaxf(0.0f, gy));
    int j0 = min(6, (int)sy); float ty = sy - (float)j0; int j1 = j0 + 1;
    float sz = fminf(8.0f, fmaxf(0.0f, gz));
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

__device__ __forceinline__ void g2p_from_f4_v6(
    const float* sh_vx, const float* sh_vy, const float* sh_vz,
    const float4* __restrict__ g2p_f4_u, int g, int n_tis, int tid_tis,
    float &vx_out, float &vy_out, float &vz_out
) {
    float4 d = __ldg(&g2p_f4_u[g * n_tis + tid_tis]);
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

__device__ __forceinline__ float sample_p_pos8(
    const float* sh_p, const float* pos_src_u, int g, int n_src, int p_dim, int tid_tis
) {
    int ps = (g * n_src + p_dim + tid_tis) * 3;
    float sx = fminf(7.0f, fmaxf(0.0f, __ldg(&pos_src_u[ps + 0]) * 8.0f - 0.5f));
    float sy = fminf(7.0f, fmaxf(0.0f, __ldg(&pos_src_u[ps + 1]) * 8.0f - 0.5f));
    float sz = fminf(7.0f, fmaxf(0.0f, __ldg(&pos_src_u[ps + 2]) * 8.0f - 0.5f));
    int i0 = min(6, (int)sx); float tx = sx - (float)i0; int i1 = i0 + 1;
    int j0 = min(6, (int)sy); float ty = sy - (float)j0; int j1 = j0 + 1;
    int k0 = min(6, (int)sz); float tz = sz - (float)k0; int k1 = k0 + 1;
    float wx0 = 1.0f - tx, wy0 = 1.0f - ty, wz0 = 1.0f - tz;
    float v00 = wz0 * sh_p[mac_idx(i0, j0, k0)] + tz * sh_p[mac_idx(i0, j0, k1)];
    float v01 = wz0 * sh_p[mac_idx(i0, j1, k0)] + tz * sh_p[mac_idx(i0, j1, k1)];
    float v10 = wz0 * sh_p[mac_idx(i1, j0, k0)] + tz * sh_p[mac_idx(i1, j0, k1)];
    float v11 = wz0 * sh_p[mac_idx(i1, j1, k0)] + tz * sh_p[mac_idx(i1, j1, k1)];
    return wx0 * (wy0 * v00 + ty * v01) + tx * (wy0 * v10 + ty * v11);
}

__device__ __forceinline__ void step_b_face_vx8(
    int ix, int iy, int iz, float om_nu, float ma8, bool has_drag,
    const float* sh_vx, const float* sh_vy, const float* sh_vz,
    const float* sh_fc_x, const float* sh_fc_d,
    float &out_v
) {
    int c = mac_idx(ix, iy, iz), cm = c - 64;
    float ux = sh_vx[c];
    float uy = 0.25f * (get_vy(sh_vy, ix - 1, iy, iz)     + get_vy(sh_vy, ix, iy, iz)
                      + get_vy(sh_vy, ix - 1, iy + 1, iz) + get_vy(sh_vy, ix, iy + 1, iz));
    float uz = 0.25f * (get_vz(sh_vz, ix - 1, iy, iz)     + get_vz(sh_vz, ix, iy, iz)
                      + get_vz(sh_vz, ix - 1, iy, iz + 1) + get_vz(sh_vz, ix, iy, iz + 1));
    float avx = sample_vx_zb_g(sh_vx, (float)ix - ma8 * ux, (float)iy - ma8 * uy, (float)iz - ma8 * uz);
    float drag = has_drag ? __expf(-0.5f * (sh_fc_d[cm] + sh_fc_d[c])) : 1.0f;
    out_v = om_nu * drag * avx + 0.5f * (sh_fc_x[cm] + sh_fc_x[c]);
}

__device__ __forceinline__ void step_b_face_vy8(
    int ix, int iy, int iz, float om_nu, float ma8, bool has_drag,
    const float* sh_vx, const float* sh_vy, const float* sh_vz,
    const float* sh_fc_y, const float* sh_fc_d,
    float &out_v
) {
    int c = mac_idx(ix, iy, iz), cm = c - 8;
    float ux = 0.25f * (get_vx(sh_vx, ix, iy - 1, iz) + get_vx(sh_vx, ix + 1, iy - 1, iz)
                      + get_vx(sh_vx, ix, iy, iz)     + get_vx(sh_vx, ix + 1, iy, iz));
    float uy = sh_vy[c];
    float uz = 0.25f * (get_vz(sh_vz, ix, iy - 1, iz)     + get_vz(sh_vz, ix, iy, iz)
                      + get_vz(sh_vz, ix, iy - 1, iz + 1) + get_vz(sh_vz, ix, iy, iz + 1));
    float avy = sample_vy_zb_g(sh_vy, (float)ix - ma8 * ux, (float)iy - ma8 * uy, (float)iz - ma8 * uz);
    float drag = has_drag ? __expf(-0.5f * (sh_fc_d[cm] + sh_fc_d[c])) : 1.0f;
    out_v = om_nu * drag * avy + 0.5f * (sh_fc_y[cm] + sh_fc_y[c]);
}

__device__ __forceinline__ void step_b_face_vz8(
    int ix, int iy, int iz, float om_nu, float ma8, bool has_drag,
    const float* sh_vx, const float* sh_vy, const float* sh_vz,
    const float* sh_fc_z, const float* sh_fc_d,
    float &out_v
) {
    int c = mac_idx(ix, iy, iz), cm = c - 1;
    float ux = 0.25f * (get_vx(sh_vx, ix, iy, iz - 1) + get_vx(sh_vx, ix + 1, iy, iz - 1)
                      + get_vx(sh_vx, ix, iy, iz)     + get_vx(sh_vx, ix + 1, iy, iz));
    float uy = 0.25f * (get_vy(sh_vy, ix, iy, iz - 1) + get_vy(sh_vy, ix, iy + 1, iz - 1)
                      + get_vy(sh_vy, ix, iy, iz)     + get_vy(sh_vy, ix, iy + 1, iz));
    float uz = sh_vz[c];
    float avz = sample_vz_zb_g(sh_vz, (float)ix - ma8 * ux, (float)iy - ma8 * uy, (float)iz - ma8 * uz);
    float drag = has_drag ? __expf(-0.5f * (sh_fc_d[cm] + sh_fc_d[c])) : 1.0f;
    out_v = om_nu * drag * avz + 0.5f * (sh_fc_z[cm] + sh_fc_z[c]);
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

#if K_SYN == 8
__device__ __forceinline__ float step_a1_mid_k8_256(
    int b, int i, int n_mid, int n_tis, int g_eb, int b_eb,
    float calpha, float vsat2,
    float lam_u, float lam_th, float eta_th, float h_target, float lam_hb,
    const float* sh_h, const float* sh_vel_x, const float* sh_vel_y, const float* sh_vel_z,
    const short4* __restrict__ syn_u4_mL, float2* __restrict__ wk_mL,
    float* __restrict__ g_u, float* __restrict__ g_theta, float* __restrict__ g_hbar
#if PLASTIC
    , float2* __restrict__ ce_mL, float lam_c, float lam_e
#endif
#if !FROZEN_FLUID
    , float* sh_nfx, float* sh_nfy, float* sh_nfz, float* sh_nfd
    , float cfpos, float cfneg, float jsat2
#endif
) {
    float a2_sum = 0.0f, syn_raw = 0.0f;
#if !FROZEN_FLUID
    float jx_raw = 0.0f, jy_raw = 0.0f, jz_raw = 0.0f;
#endif
#if PLASTIC
    float eh_r[K_SYN];
#endif
    float vx_o = sh_vel_x[i], vy_o = sh_vel_y[i], vz_o = sh_vel_z[i];
    float sc_v = rsqrtf(vx_o * vx_o + vy_o * vy_o + vz_o * vz_o + vsat2) * (calpha * INV_S16);
    float vhx = vx_o * sc_v, vhy = vy_o * sc_v, vhz = vz_o * sc_v;
    float max_dot = 0.0f;
    if (fabsf(calpha) > 25.0f) {
        max_dot = -1e30f;
        #pragma unroll
        for (int r = 0; r < K_SYN; ++r) {
            short4 u4 = __ldg(&syn_u4_mL[g_eb + r * n_mid + i]);
            max_dot = fmaxf(max_dot, vhx * (float)u4.x + vhy * (float)u4.y + vhz * (float)u4.z);
        }
    }
    #pragma unroll
    for (int r = 0; r < K_SYN; ++r) {
        int off = r * n_mid + i;
        short4 u4 = __ldg(&syn_u4_mL[g_eb + off]);
        float2 wk = wk_mL[b_eb + off];
        float e_r = __expf((vhx * (float)u4.x + vhy * (float)u4.y + vhz * (float)u4.z) - max_dot);
        float eh = e_r * sh_h[(int)u4.w];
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
    int bt = b * n_tis + i;
    float u_i = (1.0f - lam_u) * g_u[bt] + lam_u * (syn_raw * inv_anorm);
    float th_i = g_theta[bt];
    float tu_i = fast_tanhf(u_i + th_i);
    float hp_i = fmaxf(tu_i, 0.0f);
    float hb_i = g_hbar[bt];
    g_u[bt] = u_i;
    g_theta[bt] = (1.0f - lam_th) * th_i + eta_th * (h_target - hp_i);
    g_hbar[bt] = (1.0f - lam_hb) * hb_i + lam_hb * hp_i;
#if !FROZEN_FLUID
    float hn_i = fmaxf(-tu_i, 0.0f);
    float push_i = (cfpos > 0.0f ? cfpos * hp_i : 0.0f) + (cfneg > 0.0f ? cfneg * hn_i : 0.0f);
    float fd_n   = (cfpos < 0.0f ? -cfpos * hp_i : 0.0f) + (cfneg < 0.0f ? -cfneg * hn_i : 0.0f);
    float fx_n = 0.0f, fy_n = 0.0f, fz_n = 0.0f;
    if (push_i > 0.0f) {
        float sc_j = inv_anorm * INV_S16;
        float jx = jx_raw * sc_j, jy = jy_raw * sc_j, jz = jz_raw * sc_j;
        float fs = push_i * rsqrtf(jx * jx + jy * jy + jz * jz + jsat2);
        fx_n = jx * fs; fy_n = jy * fs; fz_n = jz * fs;
    }
    sh_nfx[i] = fx_n;
    sh_nfy[i] = fy_n;
    sh_nfz[i] = fz_n;
    sh_nfd[i] = fd_n;
#endif
#if PLASTIC
    float s_trace_i = hp_i - hb_i;
    float om_lc = 1.0f - lam_c, sc_q = lam_c * s_trace_i * inv_anorm, om_le = 1.0f - lam_e;
    #pragma unroll
    for (int r = 0; r < K_SYN; ++r) {
        int bi = b_eb + r * n_mid + i;
        float2 ce = ce_mL[bi];
        float cx = om_lc * ce.x + sc_q * eh_r[r];
        float cy = om_le * ce.y + lam_e * cx;
        ce_mL[bi] = make_float2(cx, cy);
    }
#endif
    return hp_i;
}

__device__ __forceinline__ float step_a2_motor_k8_256(
    int b, int mtid, int n_mid, int n_tis, int g0_c, int p_dim, int a_dim,
    float calpha, float vsat2,
    float lam_u, float lam_th, float eta_th, float h_target, float lam_hb,
    const float* sh_h, const float* sh_vel_x, const float* sh_vel_y, const float* sh_vel_z,
    const float* sh_mw, float* sh_u_eff_m,
    const short4* __restrict__ syn_u4_aL, const float* __restrict__ k_syn_aL,
    float* __restrict__ g_u, float* __restrict__ g_theta, float* __restrict__ g_hbar
#if PLASTIC
    , float* sh_mcx, float* sh_mcy, float lam_c, float lam_e
#endif
#if !FROZEN_FLUID
    , float* sh_io_q, float cio_mp, float cio_mn
#endif
) {
    int am_i = mtid >> 3, l8 = mtid & 7, ni = n_mid + am_i;
    float vx_m = sh_vel_x[ni], vy_m = sh_vel_y[ni], vz_m = sh_vel_z[ni];
    float sc_m = rsqrtf(vx_m * vx_m + vy_m * vy_m + vz_m * vz_m + vsat2) * (calpha * INV_S16);
    short4 u4 = __ldg(&syn_u4_aL[g0_c * (a_dim * K_SYN) + mtid]);
    float ks = __ldg(&k_syn_aL[b * (a_dim * K_SYN) + mtid]);
    float dot_a = (vx_m * (float)u4.x + vy_m * (float)u4.y + vz_m * (float)u4.z) * sc_m;
    float md = dot_a;
    #pragma unroll
    for (int ow = 4; ow > 0; ow >>= 1) md = fmaxf(md, __shfl_xor_sync(0xffffffffu, md, ow));
    float e_r = __expf(dot_a - md);
    float eh = e_r * sh_h[(int)u4.w];
    float ke = ks * e_r;
    float a2m = ke * ke;
    float srm = ks * sh_mw[mtid] * eh;
    #pragma unroll
    for (int ow = 4; ow > 0; ow >>= 1) {
        a2m += __shfl_xor_sync(0xffffffffu, a2m, ow);
        srm += __shfl_xor_sync(0xffffffffu, srm, ow);
    }
    float inv_m = rsqrtf(fmaxf(a2m, 1e-12f));
    int bt = b * n_tis + ni;
    float um = (1.0f - lam_u) * g_u[bt] + lam_u * (srm * inv_m);
    float thm = g_theta[bt], uem = um + thm, tum = fast_tanhf(uem);
    float hpm = fmaxf(tum, 0.0f), hbm = g_hbar[bt];
    if (l8 == 0) {
        g_u[bt] = um;
        g_theta[bt] = (1.0f - lam_th) * thm + eta_th * (h_target - hpm);
        g_hbar[bt] = (1.0f - lam_hb) * hbm + lam_hb * hpm;
        sh_u_eff_m[am_i] = uem;
#if !FROZEN_FLUID
        float hnm = fmaxf(-tum, 0.0f);
        sh_io_q[p_dim + am_i] = cio_mp * hpm + cio_mn * hnm;
#endif
    }
#if PLASTIC
    float cx = (1.0f - lam_c) * sh_mcx[mtid] + (lam_c * (hpm - hbm) * inv_m) * eh;
    float cy = (1.0f - lam_e) * sh_mcy[mtid] + lam_e * cx;
    sh_mcx[mtid] = cx;
    sh_mcy[mtid] = cy;
#endif
    return hpm;
}

#if PLASTIC
__device__ __forceinline__ float plastic_mid_k8_256(
    int i, int n_mid, int b_eb_p, float dl, float bfpl_c, float ew_c, float p_ws, float vspl2_c,
    const float* sh_vel_x, const float* sh_vel_y, const float* sh_vel_z,
    float2* __restrict__ wk_mL, const float2* __restrict__ ce_mL
) {
    float vx = sh_vel_x[i], vy = sh_vel_y[i], vz = sh_vel_z[i];
    float v2 = vx * vx + vy * vy + vz * vz;
    float g_flow = (1.0f - bfpl_c) + bfpl_c * (sqrtf(v2) * rsqrtf(v2 + vspl2_c));
    float ew_eff = ew_c * g_flow;
    float lmw = 0.0f;
    #pragma unroll
    for (int r = 0; r < K_SYN; ++r) {
        int bi = b_eb_p + r * n_mid + i;
        float d_rew = dl * ce_mL[bi].y;
        float exp_g = __expf(-(ew_eff * fabsf(d_rew)));
        float sgn = (d_rew > 0.0f) ? 1.0f : ((d_rew < 0.0f) ? -1.0f : 0.0f);
        float2 wk = wk_mL[bi];
        float w_new = wk.x * exp_g + p_ws * sgn * (1.0f - exp_g);
        wk.x = w_new;
        wk_mL[bi] = wk;
#if COLLECT_DIAG
        lmw = fmaxf(lmw, fabsf(w_new));
#endif
    }
    return lmw;
}
#endif
#else
__device__ __forceinline__ float step_a1_mid_256(
    int b, int tid, int t_idx, int n_tis, int g_eb, int b_eb,
    float calpha, float vsat2,
    float lam_u, float lam_th, float eta_th, float h_target, float lam_hb,
    const float* sh_h, const float* sh_vel_x, const float* sh_vel_y, const float* sh_vel_z,
    const short4* __restrict__ syn_u4_mL, float2* __restrict__ wk_mL,
    float* __restrict__ g_u, float* __restrict__ g_theta, float* __restrict__ g_hbar
#if PLASTIC
    , float2* __restrict__ ce_mL, float lam_c, float lam_e
#endif
#if !FROZEN_FLUID
    , float* sh_nfx, float* sh_nfy, float* sh_nfz, float* sh_nfd, float* sh_fc_pool
    , float cfpos, float cfneg, float jsat2
#endif
) {
    int mid_i = t_idx >> 1;
    int lane2 = t_idx & 1;
    float a2_sum = 0.0f, syn_raw = 0.0f;
#if !FROZEN_FLUID
    float jx_raw = 0.0f, jy_raw = 0.0f, jz_raw = 0.0f;
#endif
#if PLASTIC
    float eh_r[EH_REGS];
#endif
    float vx_o = sh_vel_x[mid_i], vy_o = sh_vel_y[mid_i], vz_o = sh_vel_z[mid_i];
    float sc_v = rsqrtf(vx_o * vx_o + vy_o * vy_o + vz_o * vz_o + vsat2) * (calpha * INV_S16);
    float vhx = vx_o * sc_v, vhy = vy_o * sc_v, vhz = vz_o * sc_v;
    float max_dot = 0.0f;
    if (fabsf(calpha) > 25.0f) {
        max_dot = -1e30f;
        #pragma unroll 1
        for (int r = 0; r < EDGES_PER_T; ++r) {
            short4 u4 = __ldg(&syn_u4_mL[g_eb + r * MID_STRIDE + t_idx]);
            max_dot = fmaxf(max_dot, vhx * (float)u4.x + vhy * (float)u4.y + vhz * (float)u4.z);
        }
        max_dot = fmaxf(max_dot, __shfl_xor_sync(0xffffffffu, max_dot, 1));
    }
    #pragma unroll
    for (int r = 0; r < EDGES_PER_T; ++r) {
        int off = r * MID_STRIDE + t_idx;
        short4 u4 = __ldg(&syn_u4_mL[g_eb + off]);
        float2 wk = wk_mL[b_eb + off];
        float e_r = __expf((vhx * (float)u4.x + vhy * (float)u4.y + vhz * (float)u4.z) - max_dot);
        float eh = e_r * sh_h[(int)u4.w];
#if PLASTIC
        if (r < EH_REGS) eh_r[r] = eh;
#if !FROZEN_FLUID
        else sh_fc_pool[(r - EH_REGS) * BLOCK_THREADS + tid] = eh;
#endif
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
    a2_sum += __shfl_xor_sync(0xffffffffu, a2_sum, 1);
    syn_raw += __shfl_xor_sync(0xffffffffu, syn_raw, 1);
#if !FROZEN_FLUID
    jx_raw += __shfl_xor_sync(0xffffffffu, jx_raw, 1);
    jy_raw += __shfl_xor_sync(0xffffffffu, jy_raw, 1);
    jz_raw += __shfl_xor_sync(0xffffffffu, jz_raw, 1);
#endif
    float inv_anorm = rsqrtf(fmaxf(a2_sum, (fabsf(calpha) > 25.0f) ? 1e-12f : 1e-34f));
    int bt = b * n_tis + mid_i;
    float u_i = (1.0f - lam_u) * g_u[bt] + lam_u * (syn_raw * inv_anorm);
    float th_i = g_theta[bt];
    float tu_i = fast_tanhf(u_i + th_i);
    float hp_i = fmaxf(tu_i, 0.0f);
    float hb_i = g_hbar[bt];
    if (lane2 == 0) {
        g_u[bt] = u_i;
        g_theta[bt] = (1.0f - lam_th) * th_i + eta_th * (h_target - hp_i);
        g_hbar[bt] = (1.0f - lam_hb) * hb_i + lam_hb * hp_i;
#if !FROZEN_FLUID
        float hn_i = fmaxf(-tu_i, 0.0f);
        float push_i = (cfpos > 0.0f ? cfpos * hp_i : 0.0f) + (cfneg > 0.0f ? cfneg * hn_i : 0.0f);
        float fd_n   = (cfpos < 0.0f ? -cfpos * hp_i : 0.0f) + (cfneg < 0.0f ? -cfneg * hn_i : 0.0f);
        float fx_n = 0.0f, fy_n = 0.0f, fz_n = 0.0f;
        if (push_i > 0.0f) {
            float sc_j = inv_anorm * INV_S16;
            float jx = jx_raw * sc_j, jy = jy_raw * sc_j, jz = jz_raw * sc_j;
            float fs = push_i * rsqrtf(jx * jx + jy * jy + jz * jz + jsat2);
            fx_n = jx * fs; fy_n = jy * fs; fz_n = jz * fs;
        }
        sh_nfx[mid_i] = fx_n;
        sh_nfy[mid_i] = fy_n;
        sh_nfz[mid_i] = fz_n;
        sh_nfd[mid_i] = fd_n;
#endif
    }
#if PLASTIC
    float s_trace_i = hp_i - hb_i;
    float om_lc = 1.0f - lam_c, sc_q = lam_c * s_trace_i * inv_anorm, om_le = 1.0f - lam_e;
    #pragma unroll
    for (int r = 0; r < EDGES_PER_T; ++r) {
#if !FROZEN_FLUID
        float eh = (r < EH_REGS) ? eh_r[r] : sh_fc_pool[(r - EH_REGS) * BLOCK_THREADS + tid];
#else
        float eh = eh_r[r];
#endif
        int bi = b_eb + r * MID_STRIDE + t_idx;
        float2 ce = ce_mL[bi];
        float cx = om_lc * ce.x + sc_q * eh;
        float cy = om_le * ce.y + lam_e * cx;
        ce_mL[bi] = make_float2(cx, cy);
    }
#endif
    return hp_i;
}

__device__ __forceinline__ float step_a2_motor_256(
    int b, int mtid, int n_mid, int n_tis, int g0_c, int p_dim, int a_dim,
    float calpha, float vsat2,
    float lam_u, float lam_th, float eta_th, float h_target, float lam_hb,
    const float* sh_h, const float* sh_vel_x, const float* sh_vel_y, const float* sh_vel_z,
    const float* sh_mw, float* sh_u_eff_m,
    const short4* __restrict__ syn_u4_aL, const float* __restrict__ k_syn_aL,
    float* __restrict__ g_u, float* __restrict__ g_theta, float* __restrict__ g_hbar
#if PLASTIC
    , float* sh_mcx, float* sh_mcy, float lam_c, float lam_e
#endif
#if !FROZEN_FLUID
    , float* sh_io_q, float cio_mp, float cio_mn
#endif
) {
    int am_i = mtid >> 5, ni = n_mid + am_i, l32 = mtid & 31;
    float vx_m = sh_vel_x[ni], vy_m = sh_vel_y[ni], vz_m = sh_vel_z[ni];
    float sc_m = rsqrtf(vx_m * vx_m + vy_m * vy_m + vz_m * vz_m + vsat2) * (calpha * INV_S16);
    short4 u4 = __ldg(&syn_u4_aL[g0_c * (a_dim * 32) + mtid]);
    float ks = __ldg(&k_syn_aL[b * (a_dim * 32) + mtid]);
    float dot_a = (vx_m * (float)u4.x + vy_m * (float)u4.y + vz_m * (float)u4.z) * sc_m;
    float md = dot_a;
    #pragma unroll
    for (int ow = 16; ow > 0; ow >>= 1) md = fmaxf(md, __shfl_xor_sync(0xffffffffu, md, ow));
    float e_r = __expf(dot_a - md);
    float eh = e_r * sh_h[(int)u4.w];
    float ke = ks * e_r;
    float a2m = ke * ke;
    float srm = ks * sh_mw[mtid] * eh;
    #pragma unroll
    for (int ow = 16; ow > 0; ow >>= 1) {
        a2m += __shfl_xor_sync(0xffffffffu, a2m, ow);
        srm += __shfl_xor_sync(0xffffffffu, srm, ow);
    }
    float inv_m = rsqrtf(fmaxf(a2m, 1e-12f));
    int bt = b * n_tis + ni;
    float um = (1.0f - lam_u) * g_u[bt] + lam_u * (srm * inv_m);
    float thm = g_theta[bt], uem = um + thm, tum = fast_tanhf(uem);
    float hpm = fmaxf(tum, 0.0f), hbm = g_hbar[bt];
    if (l32 == 0) {
        g_u[bt] = um;
        g_theta[bt] = (1.0f - lam_th) * thm + eta_th * (h_target - hpm);
        g_hbar[bt] = (1.0f - lam_hb) * hbm + lam_hb * hpm;
        sh_u_eff_m[am_i] = uem;
#if !FROZEN_FLUID
        float hnm = fmaxf(-tum, 0.0f);
        sh_io_q[p_dim + am_i] = cio_mp * hpm + cio_mn * hnm;
#endif
    }
#if PLASTIC
    float cx = (1.0f - lam_c) * sh_mcx[mtid] + (lam_c * (hpm - hbm) * inv_m) * eh;
    float cy = (1.0f - lam_e) * sh_mcy[mtid] + lam_e * cx;
    sh_mcx[mtid] = cx;
    sh_mcy[mtid] = cy;
#endif
    return hpm;
}

#if PLASTIC
__device__ __forceinline__ float plastic_mid_256(
    int t_idx, int b_eb_p, float dl, float bfpl_c, float ew_c, float p_ws, float vspl2_c,
    const float* sh_vel_x, const float* sh_vel_y, const float* sh_vel_z,
    float2* __restrict__ wk_mL, const float2* __restrict__ ce_mL
) {
    int mid_i = t_idx >> 1;
    float vx = sh_vel_x[mid_i], vy = sh_vel_y[mid_i], vz = sh_vel_z[mid_i];
    float v2 = vx * vx + vy * vy + vz * vz;
    float g_flow = (1.0f - bfpl_c) + bfpl_c * (sqrtf(v2) * rsqrtf(v2 + vspl2_c));
    float ew_eff = ew_c * g_flow;
    float lmw = 0.0f;
    #pragma unroll
    for (int r = 0; r < EDGES_PER_T; ++r) {
        int bi = b_eb_p + r * MID_STRIDE + t_idx;
        float d_rew = dl * ce_mL[bi].y;
        float exp_g = __expf(-(ew_eff * fabsf(d_rew)));
        float sgn = (d_rew > 0.0f) ? 1.0f : ((d_rew < 0.0f) ? -1.0f : 0.0f);
        float2 wk = wk_mL[bi];
        float w_new = wk.x * exp_g + p_ws * sgn * (1.0f - exp_g);
        wk.x = w_new;
        wk_mL[bi] = wk;
#if COLLECT_DIAG
        lmw = fmaxf(lmw, fabsf(w_new));
#endif
    }
    return lmw;
}
#endif
#endif
"""
    kernel = r"""
extern "C" __global__ void __launch_bounds__(BLOCK_THREADS, MIN_BLKS) __V6_192_FN_NAME__(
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
    float* __restrict__ diag_max_w,
    const short* __restrict__ p2g_csr_off_u,
    const short* __restrict__ p2g_csr_n_u,
    const float* __restrict__ p2g_csr_w_u,
    const float4* __restrict__ g2p_f4_u,
    const float* __restrict__ c_io_s_pos_b,
    const float* __restrict__ c_io_s_neg_b,
    const float* __restrict__ c_io_m_pos_b,
    const float* __restrict__ c_io_m_neg_b,
    const signed char* __restrict__ io_cell_port_u,
    const float* __restrict__ io_cell_w_u
) {
    int b = (int)blockIdx.x;
    if (b >= B) return;
    int tid = (int)threadIdx.x;

    __shared__ float sh_h[MAX_SRC];
    __shared__ float sh_io_q[MAX_P + MAX_A];
    __shared__ float sh_vel_x[MAX_TIS];
    __shared__ float sh_vel_y[MAX_TIS];
    __shared__ float sh_vel_z[MAX_TIS];
    __shared__ float sh_u_eff_m[MAX_A];
    __shared__ float sh_mw[MAX_A * K_SYN];
#if PLASTIC
    __shared__ float sh_mcx[MAX_A * K_SYN];
    __shared__ float sh_mcy[MAX_A * K_SYN];
#endif

    __shared__ float sh_fields[4 * FLD_STRIDE];
    #define sh_vx     (sh_fields)
    #define sh_vy     (sh_fields + FLD_STRIDE)
    #define sh_vz     (sh_fields + 2 * FLD_STRIDE)
    #define sh_p_grid (sh_fields + 3 * FLD_STRIDE)

#if !FROZEN_FLUID
    __shared__ float sh_nfx[MAX_MID];
    __shared__ float sh_nfy[MAX_MID];
    __shared__ float sh_nfz[MAX_MID];
    __shared__ float sh_nfd[MAX_MID];
    __shared__ float sh_fc_pool[4 * MAC_CELLS];
    #define sh_fc_x (sh_fc_pool)
    #define sh_fc_y (sh_fc_pool + MAC_CELLS)
    #define sh_fc_z (sh_fc_pool + 2 * MAC_CELLS)
    #define sh_fc_d (sh_fc_pool + 3 * MAC_CELLS)
#endif

    __shared__ float sh_lam_u, sh_lam_c, sh_lam_e, sh_eta_w, sh_w_scale;
    __shared__ float sh_lam_hb, sh_h_target, sh_eta_th, sh_lam_th, sh_lam_r;
    __shared__ float sh_nu, sh_gp, sh_cs, sh_mv, sh_ma;
    __shared__ float sh_cfpos, sh_cfneg, sh_jsat2, sh_calpha, sh_vsat2, sh_vsatpl2, sh_bfpl;
    __shared__ float sh_cio_sp, sh_cio_sn, sh_cio_mp, sh_cio_mn;
    __shared__ float sh_r_bar, sh_delta, sh_r_sum, sh_score_sum;
    __shared__ int sh_dead_sum, sh_act_sum, sh_g, sh_g_ebase, sh_b_ebase, sh_ww, sh_dticks;
    __shared__ int sh_has_push, sh_has_drag;

#if COLLECT_DIAG
    __shared__ float sh_wred[8];
    __shared__ float sh_wred2[8];
    __shared__ float sh_wmax[8];
    __shared__ double sh_acc_vx;
    __shared__ double sh_acc_vn;
    __shared__ float sh_max_w_blk;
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
        float vs = v_sat_b[b], vs_pl = v_sat_pl_b[b];
        sh_vsat2 = vs * vs;
        sh_vsatpl2 = vs_pl * vs_pl;
        sh_bfpl = beta_flow_pl_b[b];
        sh_cio_sp = c_io_s_pos_b[b];
        sh_cio_sn = c_io_s_neg_b[b];
        sh_cio_mp = c_io_m_pos_b[b];
        sh_cio_mn = c_io_m_neg_b[b];
        sh_r_bar = g_r_bar[b];
        sh_r_sum = g_reward_sum[b];
        sh_score_sum = g_score_sum[b];
        sh_dead_sum = 0;
        sh_act_sum = 0;
        sh_delta = 0.0f;
        sh_g_ebase = g0 * (EDGES_PER_T * MID_STRIDE);
        sh_b_ebase = b * (EDGES_PER_T * MID_STRIDE);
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
        sh_vel_x[tid] = g_vel_x[bt];
        sh_vel_y[tid] = g_vel_y[bt];
        sh_vel_z[tid] = g_vel_z[bt];
        sh_h[p_dim + tid] = g_h[bt];
    }
    for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
        int bg = b * MAC_CELLS + c;
        int ix = c >> 6, iy = (c >> 3) & 7, iz = c & 7;
        sh_p_grid[c] = g_grid_p[bg];
        sh_vx[c] = (ix >= 1) ? g_grid_vx[bg] : 0.0f;
        sh_vy[c] = (iy >= 1) ? g_grid_vy[bg] : 0.0f;
        sh_vz[c] = (iz >= 1) ? g_grid_vz[bg] : 0.0f;
    }
    if (tid < a_dim * K_SYN) {
        int ai = b * (a_dim * K_SYN) + tid;
        sh_mw[tid] = W_aL[ai];
#if PLASTIC
        float2 ce = ce_aL[ai];
        sh_mcx[tid] = ce.x; sh_mcy[tid] = ce.y;
#endif
    }
    __syncthreads();

    #pragma unroll 1
    for (int k = k_start; k < k_end; ++k) {
        if (tid < p_dim) {
            float sv = omit_sensory ? 0.0f : obs_unit[(k * b_unit + sh_ww) * p_dim + tid];
            sh_h[tid] = sv;
            sh_io_q[tid] = sh_cio_sp * fmaxf(sv, 0.0f) + sh_cio_sn * fmaxf(-sv, 0.0f);
        }
        __syncthreads();

        #pragma unroll 1
        for (int tau = 0; tau < sh_dticks; ++tau) {
#if INPUT_PULSE
            if (tau == 1) {
                if (tid < p_dim) {
                    sh_h[tid] = 0.0f;
                    sh_io_q[tid] = 0.0f;
                }
                __syncthreads();
            }
#endif
#if K_SYN == 8
            float hp_local = 0.0f;
            if (tid < n_mid) {
                hp_local = step_a1_mid_k8_256(
                    b, tid, n_mid, n_tis, sh_g_ebase, sh_b_ebase,
                    sh_calpha, sh_vsat2, sh_lam_u, sh_lam_th, sh_eta_th, sh_h_target, sh_lam_hb,
                    sh_h, sh_vel_x, sh_vel_y, sh_vel_z,
                    syn_u4_mL, wk_mL, g_u, g_theta, g_hbar
#if PLASTIC
                    , ce_mL, sh_lam_c, sh_lam_e
#endif
#if !FROZEN_FLUID
                    , sh_nfx, sh_nfy, sh_nfz, sh_nfd
                    , sh_cfpos, sh_cfneg, sh_jsat2
#endif
                );
            } else if (tid < n_mid + a_dim * K_SYN) {
                hp_local = step_a2_motor_k8_256(
                    b, tid - n_mid, n_mid, n_tis, sh_g, p_dim, a_dim,
                    sh_calpha, sh_vsat2, sh_lam_u, sh_lam_th, sh_eta_th, sh_h_target, sh_lam_hb,
                    sh_h, sh_vel_x, sh_vel_y, sh_vel_z, sh_mw, sh_u_eff_m,
                    syn_u4_aL, k_syn_aL, g_u, g_theta, g_hbar
#if PLASTIC
                    , sh_mcx, sh_mcy, sh_lam_c, sh_lam_e
#endif
#if !FROZEN_FLUID
                    , sh_io_q, sh_cio_mp, sh_cio_mn
#endif
                );
            }
            __syncthreads();

            if (tid < n_mid) {
                sh_h[p_dim + tid] = hp_local;
            } else if (tid < n_mid + a_dim * K_SYN) {
                int mtid = tid - n_mid;
                if ((mtid & 7) == 0) sh_h[p_dim + n_mid + (mtid >> 3)] = hp_local;
            }
#else
            // --- Warp-aligned sequential Pass 0 + Pass 1 Step A1/A2 (256 threads = 100% active) ---
            float hp_mid0 = step_a1_mid_256(
                b, tid, tid, n_tis, sh_g_ebase, sh_b_ebase,
                sh_calpha, sh_vsat2, sh_lam_u, sh_lam_th, sh_eta_th, sh_h_target, sh_lam_hb,
                sh_h, sh_vel_x, sh_vel_y, sh_vel_z,
                syn_u4_mL, wk_mL, g_u, g_theta, g_hbar
#if PLASTIC
                , ce_mL, sh_lam_c, sh_lam_e
#endif
#if !FROZEN_FLUID
                , sh_nfx, sh_nfy, sh_nfz, sh_nfd, sh_fc_pool
                , sh_cfpos, sh_cfneg, sh_jsat2
#endif
            );
            float hp_pass1;
            if (tid < 128) {
                hp_pass1 = step_a1_mid_256(
                    b, tid, 256 + tid, n_tis, sh_g_ebase, sh_b_ebase,
                    sh_calpha, sh_vsat2, sh_lam_u, sh_lam_th, sh_eta_th, sh_h_target, sh_lam_hb,
                    sh_h, sh_vel_x, sh_vel_y, sh_vel_z,
                    syn_u4_mL, wk_mL, g_u, g_theta, g_hbar
#if PLASTIC
                    , ce_mL, sh_lam_c, sh_lam_e
#endif
#if !FROZEN_FLUID
                    , sh_nfx, sh_nfy, sh_nfz, sh_nfd, sh_fc_pool
                    , sh_cfpos, sh_cfneg, sh_jsat2
#endif
                );
            } else {
                hp_pass1 = step_a2_motor_256(
                    b, tid - 128, n_mid, n_tis, sh_g, p_dim, a_dim,
                    sh_calpha, sh_vsat2, sh_lam_u, sh_lam_th, sh_eta_th, sh_h_target, sh_lam_hb,
                    sh_h, sh_vel_x, sh_vel_y, sh_vel_z, sh_mw, sh_u_eff_m,
                    syn_u4_aL, k_syn_aL, g_u, g_theta, g_hbar
#if PLASTIC
                    , sh_mcx, sh_mcy, sh_lam_c, sh_lam_e
#endif
#if !FROZEN_FLUID
                    , sh_io_q, sh_cio_mp, sh_cio_mn
#endif
                );
            }
            __syncthreads();

            if ((tid & 1) == 0) sh_h[p_dim + (tid >> 1)] = hp_mid0;
            if (tid < 128) {
                if ((tid & 1) == 0) sh_h[p_dim + 128 + (tid >> 1)] = hp_pass1;
            } else {
                if (((tid - 128) & 31) == 0) sh_h[p_dim + n_mid + ((tid - 128) >> 5)] = hp_pass1;
            }
#endif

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
            // 1) Zero-Atomic Mid-Only P2G CSR Gather into sh_fc_pool
            {
                int g0_p = sh_g;
                bool has_push = (sh_has_push != 0), has_drag = (sh_has_drag != 0);
                int off_base = g0_p * (MAC_CELLS + 1);
                int csr_base = g0_p * (n_mid * 8);
                for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
                    if (!has_push && !has_drag) {
                        sh_fc_x[c] = 0.0f; sh_fc_y[c] = 0.0f; sh_fc_z[c] = 0.0f;
                        sh_fc_d[c] = 0.0f;
                    } else {
                        int e0 = (int)__ldg(&p2g_csr_off_u[off_base + c]);
                        int e1 = (int)__ldg(&p2g_csr_off_u[off_base + c + 1]);
                        float sx = 0.0f, sy = 0.0f, sz = 0.0f, sd = 0.0f;
                        for (int e = e0; e < e1; ++e) {
                            int nid = (int)__ldg(&p2g_csr_n_u[csr_base + e]);
                            float w = __ldg(&p2g_csr_w_u[csr_base + e]);
                            if (has_push) { sx += w * sh_nfx[nid]; sy += w * sh_nfy[nid]; sz += w * sh_nfz[nid]; }
                            if (has_drag) { sd += w * sh_nfd[nid]; }
                        }
                        sh_fc_x[c] = sx; sh_fc_y[c] = sy; sh_fc_z[c] = sz;
                        if (has_drag) sh_fc_d[c] = sd;
                    }
                }
            }
            __syncthreads();

            // 2) Fused Step B + z_fwd (256 threads, zero idle warps, float4)
            {
                float r_b[8];
                int f = tid >> 6, line = tid & 63, base = line << 3;
                float om_nu = 1.0f - sh_nu, ma8 = sh_ma * 8.0f;
                if (f == 3) {
                    float om_gp = 1.0f - sh_gp;
                    float4 v0 = *reinterpret_cast<const float4*>(&sh_p_grid[base]);
                    float4 v1 = *reinterpret_cast<const float4*>(&sh_p_grid[base + 4]);
                    r_b[0] = om_gp * v0.x; r_b[1] = om_gp * v0.y; r_b[2] = om_gp * v0.z; r_b[3] = om_gp * v0.w;
                    r_b[4] = om_gp * v1.x; r_b[5] = om_gp * v1.y; r_b[6] = om_gp * v1.z; r_b[7] = om_gp * v1.w;
                    int io_base = sh_g * MAC_CELLS + base;
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        signed char pid = __ldg(&io_cell_port_u[io_base + t]);
                        if (pid >= 0) r_b[t] += __ldg(&io_cell_w_u[io_base + t]) * sh_io_q[(int)pid];
                    }
                } else {
                    bool has_drag = (sh_has_drag != 0);
                    int ix = line >> 3, iy = line & 7;
                    if ((f == 0 && ix == 0) || (f == 1 && iy == 0)) {
                        #pragma unroll
                        for (int iz = 0; iz < 8; ++iz) r_b[iz] = 0.0f;
                    } else {
                        #pragma unroll
                        for (int iz = 0; iz < 8; ++iz) {
                            if (f == 2 && iz == 0) r_b[iz] = 0.0f;
                            else if (f == 0) step_b_face_vx8(ix, iy, iz, om_nu, ma8, has_drag, sh_vx, sh_vy, sh_vz, sh_fc_x, sh_fc_d, r_b[iz]);
                            else if (f == 1) step_b_face_vy8(ix, iy, iz, om_nu, ma8, has_drag, sh_vx, sh_vy, sh_vz, sh_fc_y, sh_fc_d, r_b[iz]);
                            else step_b_face_vz8(ix, iy, iz, om_nu, ma8, has_drag, sh_vx, sh_vy, sh_vz, sh_fc_z, sh_fc_d, r_b[iz]);
                        }
                    }
                }
                __syncthreads();
                float* dst_ptr = sh_fields + f * FLD_STRIDE + base;
                if (f == 2) { r_b[0] = 0.0f; dst1_sym(r_b); }
                else if (!(f == 0 && (line >> 3) == 0) && !(f == 1 && (line & 7) == 0)) { dct2_fwd(r_b); }
                *reinterpret_cast<float4*>(dst_ptr)     = make_float4(r_b[0], r_b[1], r_b[2], r_b[3]);
                *reinterpret_cast<float4*>(dst_ptr + 4) = make_float4(r_b[4], r_b[5], r_b[6], r_b[7]);
            }
            __syncthreads();

            // 3) y_fwd
            {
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

            // 4) Fused x_fwd + visc + warp-shuffle div/Helmholtz/grad + x_inv
            {
                int line = tid >> 2, f = tid & 3, ky = line >> 3, kz = line & 7;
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

            // 5) y_inv
            {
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

            // 6) z_inv + trial commit at tau == sh_dticks - 1
            {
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

            // --- Step E: Zero-branch Precomp f4 G2P Sampling ---
#if COLLECT_DIAG
            float dvx = 0.0f, dvn = 0.0f;
#endif
            if (tid < n_tis) {
                float vxn, vyn, vzn;
                g2p_from_f4_v6(sh_vx, sh_vy, sh_vz, g2p_f4_u, sh_g, n_tis, tid, vxn, vyn, vzn);
                sh_vel_x[tid] = vxn; sh_vel_y[tid] = vyn; sh_vel_z[tid] = vzn;
#if COLLECT_DIAG
                dvx = vxn; dvn = sqrtf(vxn * vxn + vyn * vyn + vzn * vzn);
#endif
            }
#if COLLECT_DIAG
            for (int off_w = 16; off_w > 0; off_w >>= 1) {
                dvx += __shfl_down_sync(0xffffffffu, dvx, off_w);
                dvn += __shfl_down_sync(0xffffffffu, dvn, off_w);
            }
            if ((tid & 31) == 0) { sh_wred[tid >> 5] = dvx; sh_wred2[tid >> 5] = dvn; }
            __syncthreads();
            if (tid == 0) {
                float svx = 0.0f, svn = 0.0f;
                for (int w = 0; w < 8; ++w) { svx += sh_wred[w]; svn += sh_wred2[w]; }
                float inv_n = 1.0f / (float)n_tis;
                sh_acc_vx += (double)(svx * inv_n); sh_acc_vn += (double)(svn * inv_n);
            }
#else
            __syncthreads();
#endif

#if PLASTIC
            if (tau == sh_dticks - 1) {
                float dl = sh_delta;
                if (dl != 0.0f) {
                    int b_eb_p = sh_b_ebase;
                    float bfpl_c = sh_bfpl, ew_c = sh_eta_w, p_ws = sh_w_scale, vspl2_c = sh_vsatpl2;
#if K_SYN == 8
                    float local_mw = 0.0f;
                    if (tid < n_mid) {
                        local_mw = plastic_mid_k8_256(
                            tid, n_mid, b_eb_p, dl, bfpl_c, ew_c, p_ws, vspl2_c,
                            sh_vel_x, sh_vel_y, sh_vel_z, wk_mL, ce_mL
                        );
                    } else if (tid < n_mid + a_dim * K_SYN) {
                        int mtid = tid - n_mid;
                        int ni = n_mid + (mtid >> 3);
                        float vx = sh_vel_x[ni], vy = sh_vel_y[ni], vz = sh_vel_z[ni];
                        float v2 = vx * vx + vy * vy + vz * vz;
                        float g_flow = (1.0f - bfpl_c) + bfpl_c * (sqrtf(v2) * rsqrtf(v2 + vspl2_c));
                        float ew_eff = ew_c * g_flow;
                        float d_rew = dl * sh_mcy[mtid];
                        float exp_g = __expf(-(ew_eff * fabsf(d_rew)));
                        float sgn = (d_rew > 0.0f) ? 1.0f : ((d_rew < 0.0f) ? -1.0f : 0.0f);
                        float w_new = sh_mw[mtid] * exp_g + p_ws * sgn * (1.0f - exp_g);
                        sh_mw[mtid] = w_new;
#if COLLECT_DIAG
                        local_mw = fabsf(w_new);
#endif
                    }
#else
                    float mw0 = plastic_mid_256(
                        tid, b_eb_p, dl, bfpl_c, ew_c, p_ws, vspl2_c,
                        sh_vel_x, sh_vel_y, sh_vel_z, wk_mL, ce_mL
                    );
                    float mw1 = 0.0f;
                    if (tid < 128) {
                        mw1 = plastic_mid_256(
                            256 + tid, b_eb_p, dl, bfpl_c, ew_c, p_ws, vspl2_c,
                            sh_vel_x, sh_vel_y, sh_vel_z, wk_mL, ce_mL
                        );
                    } else {
                        int mtid = tid - 128;
                        int ni = n_mid + (mtid >> 5);
                        float vx = sh_vel_x[ni], vy = sh_vel_y[ni], vz = sh_vel_z[ni];
                        float v2 = vx * vx + vy * vy + vz * vz;
                        float g_flow = (1.0f - bfpl_c) + bfpl_c * (sqrtf(v2) * rsqrtf(v2 + vspl2_c));
                        float ew_eff = ew_c * g_flow;
                        float d_rew = dl * sh_mcy[mtid];
                        float exp_g = __expf(-(ew_eff * fabsf(d_rew)));
                        float sgn = (d_rew > 0.0f) ? 1.0f : ((d_rew < 0.0f) ? -1.0f : 0.0f);
                        float w_new = sh_mw[mtid] * exp_g + p_ws * sgn * (1.0f - exp_g);
                        sh_mw[mtid] = w_new;
#if COLLECT_DIAG
                        mw1 = fabsf(w_new);
#endif
                    }
                    float local_mw = fmaxf(mw0, mw1);
#endif
#if COLLECT_DIAG
                    for (int off_w = 16; off_w > 0; off_w >>= 1) local_mw = fmaxf(local_mw, __shfl_down_sync(0xffffffffu, local_mw, off_w));
                    if ((tid & 31) == 0) sh_wmax[tid >> 5] = local_mw;
                    __syncthreads();
                    if (tid == 0) {
                        float mw = sh_max_w_blk;
                        for (int w = 0; w < 8; ++w) mw = fmaxf(mw, sh_wmax[w]);
                        sh_max_w_blk = mw;
                    }
#endif
                }
                __syncthreads();
            }
#endif
        }
    }

#if PLASTIC
    if (tid < a_dim * K_SYN) {
        int ai = b * (a_dim * K_SYN) + tid;
        W_aL[ai] = sh_mw[tid];
        ce_aL[ai] = make_float2(sh_mcx[tid], sh_mcy[tid]);
    }
#endif
    if (tid < n_tis) {
        int bt = b * n_tis + tid;
        g_h[bt] = sh_h[p_dim + tid];
        g_p[bt] = sample_p_pos8(sh_p_grid, pos_src_u, sh_g, n_src, p_dim, tid);
        g_vel_x[bt] = sh_vel_x[tid];
        g_vel_y[bt] = sh_vel_y[tid];
        g_vel_z[bt] = sh_vel_z[tid];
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
}
"""
    return (spec_consts + "\n" + defs + "\n" + helpers + "\n" + kernel).replace("__V6_192_FN_NAME__", fn_name)


def _build_v6_192_k8_fast_source(min_blks: int) -> str:
    """Zero-atomic CSR + fused StepB/X + zb G2P multi-block kernel (`256t`, `192/K=8`)."""
    return _build_v6_192_fast_source(min_blks, eh_regs=8, k_syn=8)


def _compile_v6_source(
    *,
    src_template: str,
    fn_name: str,
    pl: int,
    dg: int,
    fr: int,
    pu: int = 0,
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
        .replace("__PULSE__", str(pu))
    )
    cuda_ver = str(torch.version.cuda or "unknown")
    digest = hashlib.sha256(
        f"ns_mac_v6_ioflow|{tag}|{nvrtc_name}|{cuda_ver}|sm_{maj}{min_}|pl={pl}|dg={dg}|fr={fr}|pu={pu}|{src}".encode("utf-8")
    ).hexdigest()[:32]
    cache_dir = Path(tempfile.gettempdir()) / "agi_nvrtc_cache"
    raw_bytes: bytes | None = None
    for ext in (".cubin", ".ptx"):
        cpath = cache_dir / f"ns_mac_v6_{digest}{ext}"
        if cpath.is_file():
            raw_bytes = cpath.read_bytes()
            break

    if not raw_bytes:
        prog = ctypes.c_void_p()
        assert nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode("utf-8"), b"ns_mac_v6_ioflow.cu", 0, None, None) == 0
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
            assert nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode("utf-8"), b"ns_mac_v6_ioflow.cu", 0, None, None) == 0
            opts_p = (ctypes.c_char_p * 1)(f"--gpu-architecture=compute_{maj}{min_}".encode("utf-8"))
            if nvrtc.nvrtcCompileProgram(prog, 1, opts_p) != 0:
                lsz = ctypes.c_size_t()
                nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(lsz))
                lbuf = ctypes.create_string_buffer(max(1, lsz.value))
                nvrtc.nvrtcGetProgramLog(prog, ctypes.cast(lbuf, ctypes.c_void_p))
                nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
                raise RuntimeError(f"NVRTC compile failed for V6({tag}):\n{lbuf.value.decode('utf-8', errors='replace')}")
            sz = ctypes.c_size_t()
            assert nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(sz)) == 0
            buf = ctypes.create_string_buffer(sz.value)
            assert nvrtc.nvrtcGetPTX(prog, ctypes.cast(buf, ctypes.c_void_p)) == 0
            raw_bytes = buf.raw
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
        cache_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".tmp_nsmv6_{digest}_", dir=str(cache_dir))
        with os.fdopen(fd, "wb") as f:
            f.write(raw_bytes)
        os.replace(tmp_name, cache_dir / f"ns_mac_v6_{digest}{ext}")

    img = ctypes.create_string_buffer(raw_bytes, len(raw_bytes))
    mod, fn = ctypes.c_void_p(), ctypes.c_void_p()
    assert nvcuda.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(img, ctypes.c_void_p)) == 0
    assert nvcuda.cuModuleGetFunction(ctypes.byref(fn), mod, fn_name.encode("utf-8")) == 0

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
        assert attrs["local_spill_bytes"] == 0, f"Register spill in V6({tag}, pl={pl}, dg={dg}, fr={fr}): {attrs}"
    return mod, fn, attrs


def _resolve_v6_768_layout(layout: str, device: torch.device) -> str:
    """Resolve default V6 768-node kernel layout; sm_120 avoids sell32's 8 B spill via 3blk_x0."""
    if layout != "auto":
        return layout
    dev_idx = 0 if device.index is None else int(device.index)
    props = torch.cuda.get_device_properties(dev_idx)
    if (int(props.major), int(props.minor)) == (12, 0):
        return "t256_l2_3blk_x0"
    return v5.resolve_v5_layout(layout, device)


def _resolve_v6_layout(topo: str, layout: str, device: torch.device) -> str:
    n_mid, k_syn, _, _ = _get_topo_spec(topo)
    if n_mid == 192 and k_syn == 32:
        return "v6_192_legacy" if layout == "v6_192_legacy" else "v6_192_fast"
    if n_mid == 192 and k_syn == 8:
        return "v6_192_k8_fast"
    return _resolve_v6_768_layout(layout, device)


def _get_v6_kernel(
    *,
    topo: str,
    layout: str,
    plastic: bool,
    collect_diag: bool,
    frozen_fluid: bool,
    input_mode: str = "clamped",
    device: torch.device,
    allow_fallback: bool = True,
) -> tuple[ctypes.CDLL, ctypes.c_void_p, dict[str, Any]]:
    n_mid, k_syn, _, _ = _get_topo_spec(topo)
    im_norm = _normalize_input_mode(input_mode)
    eff_layout = _resolve_v6_layout(topo, layout, device)
    dev_idx = 0 if device.index is None else int(device.index)
    props = torch.cuda.get_device_properties(dev_idx)
    maj, min_ = int(props.major), int(props.minor)
    pl, dg, fr = int(bool(plastic)), int(bool(collect_diag)), int(bool(frozen_fluid))
    pu = 1 if im_norm == "pulse" else 0
    key = (maj, min_, n_mid, k_syn, eff_layout, pl, dg, fr, pu)

    nvrtc, nvcuda, nvrtc_name = _init_nvrtc()
    nvcuda.cuFuncSetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    nvcuda.cuFuncSetAttribute.restype = ctypes.c_int
    nvcuda.cuFuncGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_void_p]
    nvcuda.cuFuncGetAttribute.restype = ctypes.c_int
    nvcuda.cuOccupancyMaxActiveBlocksPerMultiprocessor.argtypes = [
        ctypes.POINTER(ctypes.c_int), ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t
    ]
    nvcuda.cuOccupancyMaxActiveBlocksPerMultiprocessor.restype = ctypes.c_int

    if key in _V6_KERNEL_CACHE:
        _, fn, attrs = _V6_KERNEL_CACHE[key]
        return nvcuda, fn, attrs

    if n_mid == 192 and k_syn == 32:
        if eff_layout == "v6_192_legacy":
            min_blks = 2 if (maj, min_) < (12, 0) else 1
            src_t = _patch_v6_192_source(min_blks)
            mod, fn, attrs = _compile_v6_source(
                src_template=src_t,
                fn_name="mac_v6_192_chunk",
                pl=pl, dg=dg, fr=fr, pu=pu, maj=maj, min_=min_, block_threads=384,
                tag=f"v6_192_mb{min_blks}", props=props, nvrtc=nvrtc, nvcuda=nvcuda, nvrtc_name=nvrtc_name,
                allow_spill_probe=allow_fallback,
            )
            if attrs["local_spill_bytes"] > 0 and allow_fallback and min_blks > 1:
                src_t = _patch_v6_192_source(1)
                mod, fn, attrs = _compile_v6_source(
                    src_template=src_t,
                    fn_name="mac_v6_192_chunk",
                    pl=pl, dg=dg, fr=fr, pu=pu, maj=maj, min_=min_, block_threads=384,
                    tag="v6_192_mb1", props=props, nvrtc=nvrtc, nvcuda=nvcuda, nvrtc_name=nvrtc_name,
                    allow_spill_probe=False,
                )
        else:
            # Prefer 4 blocks/SM (`4 * 256 = 1024` threads/SM, ~24.6KB SMEM -> <=98.4KB/SM on sm_120)
            try_blks = (4, 3, 2, 1)
            mod = fn = attrs = None
            for idx_mb, mb_try in enumerate(try_blks):
                is_last = idx_mb == len(try_blks) - 1
                src_t = _build_v6_192_fast_source(mb_try, k_syn=32)
                mod, fn, attrs = _compile_v6_source(
                    src_template=src_t,
                    fn_name="mac_v6_192_fast_chunk",
                    pl=pl, dg=dg, fr=fr, pu=pu, maj=maj, min_=min_, block_threads=256,
                    tag=f"v6_192_fast256_mb{mb_try}", props=props, nvrtc=nvrtc, nvcuda=nvcuda, nvrtc_name=nvrtc_name,
                    allow_spill_probe=not is_last,
                )
                if attrs["local_spill_bytes"] == 0 and (attrs["active_blks_per_sm"] >= mb_try or is_last):
                    break
            assert mod is not None and fn is not None and attrs is not None
        uses_reg_w = 0
    elif n_mid == 192 and k_syn == 8:
        try_blks = (4, 3, 2, 1)
        mod = fn = attrs = None
        for idx_mb, mb_try in enumerate(try_blks):
            is_last = idx_mb == len(try_blks) - 1
            src_t = _build_v6_192_k8_fast_source(mb_try)
            mod, fn, attrs = _compile_v6_source(
                src_template=src_t,
                fn_name="mac_v6_192_k8_fast_chunk",
                pl=pl, dg=dg, fr=fr, pu=pu, maj=maj, min_=min_, block_threads=256,
                tag=f"v6_192_k8_fast256_mb{mb_try}", props=props, nvrtc=nvrtc, nvcuda=nvcuda, nvrtc_name=nvrtc_name,
                allow_spill_probe=not is_last,
            )
            if attrs["local_spill_bytes"] == 0 and (attrs["active_blks_per_sm"] >= mb_try or is_last):
                break
        assert mod is not None and fn is not None and attrs is not None
        assert attrs["local_spill_bytes"] == 0, f"Register spill in V6 192/K=8: {attrs}"
        uses_reg_w = 0
    else:
        bt, mb, uses_reg_w_b, _, tag = v5._layout_params(eff_layout, maj, min_)
        assert eff_layout != "v5_naive", "V6 768 uses CSR/SELL-32 kernels"
        uses_reg_w = int(uses_reg_w_b)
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
        mod, fn, attrs = _compile_v6_source(
            src_template=_patch_v6_768_source(cfg),
            fn_name="mac_v6_768_chunk",
            pl=pl, dg=dg, fr=fr, pu=pu, maj=maj, min_=min_, block_threads=bt,
            tag=tag, props=props, nvrtc=nvrtc, nvcuda=nvcuda, nvrtc_name=nvrtc_name,
            allow_spill_probe=allow_fallback,
        )
        if attrs["local_spill_bytes"] > 0 and allow_fallback:
            if eff_layout in ("t256_l2_3blk_x0", "t256_l2_sell32_3blk") and mb > 2:
                cfg["min_blks"] = 2
            elif eff_layout in ("t256_regce_sell32", "t256_regw_sell32"):
                cfg["sell_unroll"] = 1
            mod, fn, attrs = _compile_v6_source(
                src_template=_patch_v6_768_source(cfg),
                fn_name="mac_v6_768_chunk",
                pl=pl, dg=dg, fr=fr, pu=pu, maj=maj, min_=min_, block_threads=bt,
                tag=f"{tag}_fb", props=props, nvrtc=nvrtc, nvcuda=nvcuda, nvrtc_name=nvrtc_name,
                allow_spill_probe=False,
            )

    attrs = dict(attrs)
    attrs["layout"] = eff_layout
    attrs["uses_reg_w"] = int(uses_reg_w)
    attrs["k_syn"] = int(k_syn)
    attrs["input_mode"] = im_norm
    _V6_KERNEL_CACHE[key] = (mod, fn, attrs)
    return nvcuda, fn, attrs


@torch.no_grad()
def run_mac_v6_rollout_cuda(
    *,
    b_size: int,
    k_start: int,
    k_end: int,
    plastic: bool,
    omit_sensory: bool,
    frozen_fluid: bool = False,
    layout: str = "auto",
    input_mode: str = "clamped",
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
    topo = str(param_bufs["topo"])
    n_mid = int(param_bufs["n_mid"])
    k_syn = int(param_bufs["k_syn"])
    n_tis = int(param_bufs["n_tis"])
    n_src = int(param_bufs["n_src"])
    p_dim = int(param_bufs["port_dim"])
    a_dim = int(param_bufs["action_dim"])
    im_norm = _normalize_input_mode(input_mode)

    collect_diag = (diag_acc is not None) or (diag_max_w is not None)
    nvcuda, fn, attrs = _get_v6_kernel(
        topo=topo,
        layout=layout,
        plastic=plastic,
        collect_diag=collect_diag,
        frozen_fluid=frozen_fluid,
        input_mode=im_norm,
        device=dev,
    )
    is_v6_768 = (n_mid == 768 and k_syn == 8)
    if is_v6_768:
        target_w_layout = "split" if int(attrs["uses_reg_w"]) == 1 else "interleaved"
        v5._ensure_w_layout_synced(state_bufs, target_w_layout)
    elif n_mid == 192 and k_syn == 8:
        v5._ensure_w_layout_synced(state_bufs, "interleaved")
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
        ]
        if is_v6_768:
            c_args.extend([
                ctypes.c_void_p(param_bufs["k_mL"].data_ptr()),
                ctypes.c_void_p(state_bufs["W_mL"].data_ptr()),
            ])
        c_args.extend([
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
        ])
        if is_v6_768:
            c_args.extend([
                ctypes.c_void_p(param_bufs["p2g_csr_off_u"].data_ptr()),
                ctypes.c_void_p(param_bufs["p2g_csr_n_u"].data_ptr()),
                ctypes.c_void_p(param_bufs["p2g_csr_w_u"].data_ptr()),
                ctypes.c_void_p(state_bufs["g_nforce"].data_ptr()),
                ctypes.c_void_p(param_bufs["p2g_sell_meta_u"].data_ptr()),
                ctypes.c_void_p(param_bufs["p2g_sell_n_u"].data_ptr()),
                ctypes.c_void_p(param_bufs["p2g_sell_w_u"].data_ptr()),
                ctypes.c_int(int(param_bufs["p2g_sell_stride"])),
                ctypes.c_void_p(param_bufs["g2p_f4_u"].data_ptr()),
            ])
        elif attrs["layout"] != "v6_192_legacy":
            c_args.extend([
                ctypes.c_void_p(param_bufs["p2g_csr_off_u"].data_ptr()),
                ctypes.c_void_p(param_bufs["p2g_csr_n_u"].data_ptr()),
                ctypes.c_void_p(param_bufs["p2g_csr_w_u"].data_ptr()),
                ctypes.c_void_p(param_bufs["g2p_f4_u"].data_ptr()),
            ])
        c_args.extend([
            ctypes.c_void_p(param_bufs["c_io_s_pos_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["c_io_s_neg_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["c_io_m_pos_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["c_io_m_neg_b"].data_ptr()),
            ctypes.c_void_p(io_port_c.data_ptr()),
            ctypes.c_void_p(io_w_c.data_ptr()),
        ])
        kparams = (ctypes.c_void_p * len(c_args))(*(ctypes.addressof(a) for a in c_args))
        rc = nvcuda.cuLaunchKernel(fn, b_size, 1, 1, block_threads, 1, 1, 0, stream, kparams, None)
        assert rc == 0, f"cuLaunchKernel failed with code {rc} (topo={topo}, layout={attrs['layout']})"
    if is_v6_768:
        state_bufs["_last_w_layout"] = "split" if int(attrs["uses_reg_w"]) == 1 else "interleaved"
    elif n_mid == 192 and k_syn == 8:
        state_bufs["_last_w_layout"] = "interleaved"
    return attrs


# ---------------------------------------------------------------------------
# Pure-FP32 PyTorch Reference (parity verification)
# ---------------------------------------------------------------------------

def mac_v6_step_torch(
    *,
    p_grid: torch.Tensor,
    vx: torch.Tensor,
    vy: torch.Tensor,
    vz: torch.Tensor,
    fc_x: torch.Tensor,
    fc_y: torch.Tensor,
    fc_z: torch.Tensor,
    fc_d: torch.Tensor,
    q_port_grid: torch.Tensor,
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

    uy_at_x = 0.25 * (vy_pad[:, :-1, :-1, :] + vy_pad[:, 1:, :-1, :] + vy_pad[:, :-1, 1:, :] + vy_pad[:, 1:, 1:, :])
    uz_at_x = 0.25 * (vz_pad[:, :-1, :, :-1] + vz_pad[:, 1:, :, :-1] + vz_pad[:, :-1, :, 1:] + vz_pad[:, 1:, :, 1:])
    adv_vx_int = v4._torch_sample_box_face(
        vx,
        torch.clamp(xf_3d[:, 64:] - ma * vx[:, 1:].reshape(b, 448), 0.0, 1.0),
        torch.clamp(yc_3d[:, 64:] - ma * uy_at_x.reshape(b, 448), 0.0, 1.0),
        torch.clamp(zc_3d[:, 64:] - ma * uz_at_x.reshape(b, 448), 0.0, 1.0),
        "x",
    ).reshape(b, 7, 8, 8)
    adv_vx = torch.cat(
        [
            torch.zeros((b, 1, 8, 8), dtype=vx.dtype, device=dev),
            om_nu * torch.exp(-0.5 * (fc_d[:, :-1] + fc_d[:, 1:])) * adv_vx_int + 0.5 * (fc_x[:, :-1] + fc_x[:, 1:]),
        ],
        dim=1,
    )

    ux_at_y = 0.25 * (vx_pad[:, :-1, :-1, :] + vx_pad[:, 1:, :-1, :] + vx_pad[:, :-1, 1:, :] + vx_pad[:, 1:, 1:, :])
    uz_at_y = 0.25 * (vz_pad[:, :, :-1, :-1] + vz_pad[:, :, 1:, :-1] + vz_pad[:, :, :-1, 1:] + vz_pad[:, :, 1:, 1:])
    adv_vy_int = v4._torch_sample_box_face(
        vy,
        torch.clamp(xc_3d.reshape(1, 8, 8, 8)[:, :, 1:, :].reshape(1, 448) - ma * ux_at_y.reshape(b, 448), 0.0, 1.0),
        torch.clamp(yf_3d.reshape(1, 8, 8, 8)[:, :, 1:, :].reshape(1, 448) - ma * vy[:, :, 1:].reshape(b, 448), 0.0, 1.0),
        torch.clamp(zc_3d.reshape(1, 8, 8, 8)[:, :, 1:, :].reshape(1, 448) - ma * uz_at_y.reshape(b, 448), 0.0, 1.0),
        "y",
    ).reshape(b, 8, 7, 8)
    adv_vy = torch.cat(
        [
            torch.zeros((b, 8, 1, 8), dtype=vy.dtype, device=dev),
            om_nu * torch.exp(-0.5 * (fc_d[:, :, :-1] + fc_d[:, :, 1:])) * adv_vy_int + 0.5 * (fc_y[:, :, :-1] + fc_y[:, :, 1:]),
        ],
        dim=2,
    )

    ux_at_z = 0.25 * (vx_pad[:, :-1, :, :-1] + vx_pad[:, 1:, :, :-1] + vx_pad[:, :-1, :, 1:] + vx_pad[:, 1:, :, 1:])
    uy_at_z = 0.25 * (vy_pad[:, :, :-1, :-1] + vy_pad[:, :, 1:, :-1] + vy_pad[:, :, :-1, 1:] + vy_pad[:, :, 1:, 1:])
    adv_vz_int = v4._torch_sample_box_face(
        vz,
        torch.clamp(xc_3d.reshape(1, 8, 8, 8)[:, :, :, 1:].reshape(1, 448) - ma * ux_at_z.reshape(b, 448), 0.0, 1.0),
        torch.clamp(yc_3d.reshape(1, 8, 8, 8)[:, :, :, 1:].reshape(1, 448) - ma * uy_at_z.reshape(b, 448), 0.0, 1.0),
        torch.clamp(zf_3d.reshape(1, 8, 8, 8)[:, :, :, 1:].reshape(1, 448) - ma * vz[:, :, :, 1:].reshape(b, 448), 0.0, 1.0),
        "z",
    ).reshape(b, 8, 8, 7)
    adv_vz = torch.cat(
        [
            torch.zeros((b, 8, 8, 1), dtype=vz.dtype, device=dev),
            om_nu * torch.exp(-0.5 * (fc_d[:, :, :, :-1] + fc_d[:, :, :, 1:])) * adv_vz_int + 0.5 * (fc_z[:, :, :, :-1] + fc_z[:, :, :, 1:]),
        ],
        dim=3,
    )

    mv = mu_visc[:, None, None, None]
    lam_vx = lam_d[None, :, None, None] + lam_n[None, None, :, None] + lam_n[None, None, None, :]
    lam_vy = lam_n[None, :, None, None] + lam_d[None, None, :, None] + lam_n[None, None, None, :]
    lam_vz = lam_n[None, :, None, None] + lam_n[None, None, :, None] + lam_d[None, None, None, :]
    lam_3d = lam_n[None, :, None, None] + lam_n[None, None, :, None] + lam_n[None, None, None, :]

    vx_h_int = torch.einsum("mi,nj,pk,bijk->bmnp", q_dst1, q_dct2, q_dct2, adv_vx[:, 1:]) / (1.0 + mv * lam_vx)
    vy_h_int = torch.einsum("mi,nj,pk,bijk->bmnp", q_dct2, q_dst1, q_dct2, adv_vy[:, :, 1:]) / (1.0 + mv * lam_vy)
    vz_h_int = torch.einsum("mi,nj,pk,bijk->bmnp", q_dct2, q_dct2, q_dst1, adv_vz[:, :, :, 1:]) / (1.0 + mv * lam_vz)

    p_star = (1.0 - gamma_p[:, None, None, None]) * p_grid + q_port_grid
    p_hat = torch.einsum("mi,nj,pk,bijk->bmnp", q_dct2, q_dct2, q_dct2, p_star)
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
    vx_new = torch.cat([z_x, torch.einsum("mi,nj,pk,bmnp->bijk", q_dst1, q_dct2, q_dct2, vx_hn)], dim=1)
    vy_new = torch.cat([z_y, torch.einsum("mi,nj,pk,bmnp->bijk", q_dct2, q_dst1, q_dct2, vy_hn)], dim=2)
    vz_new = torch.cat([z_z, torch.einsum("mi,nj,pk,bmnp->bijk", q_dct2, q_dct2, q_dst1, vz_hn)], dim=3)
    p_hat_out = torch.where(is_sm, q_hat, torch.where(is_dc, p_dc[:, None, None, None], q_hat * inv_cs))
    p_new = torch.einsum("mi,nj,pk,bmnp->bijk", q_dct2, q_dct2, q_dct2, p_hat_out)
    return p_new, vx_new, vy_new, vz_new


@torch.no_grad()
def run_mac_v6_rollout_torch(
    *,
    b_size: int,
    k_start: int,
    k_end: int,
    plastic: bool,
    omit_sensory: bool,
    frozen_fluid: bool = False,
    input_mode: str = "clamped",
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
    im_norm = _normalize_input_mode(input_mode)
    dev = state_bufs["h"].device
    p_dim = int(param_bufs["port_dim"])
    n_mid = int(param_bufs["n_mid"])
    n_tis = int(param_bufs["n_tis"])

    sync_v6_W_T_from_L(state_bufs, param_bufs)
    g_idx = param_bufs["geom_id_b"].long()
    pos_src = param_bufs["pos_src_u"].index_select(0, g_idx)
    pos_tis = pos_src[:, p_dim:, :]
    px_t, py_t, pz_t = pos_tis[..., 0], pos_tis[..., 1], pos_tis[..., 2]

    # P2G cell/weight ONLY for internal mid neurons (:n_mid)
    px_m, py_m, pz_m = px_t[:, :n_mid], py_t[:, :n_mid], pz_t[:, :n_mid]
    sx_p = torch.clamp(px_m * 8.0 - 0.5, 0.0, 7.0)
    sy_p = torch.clamp(py_m * 8.0 - 0.5, 0.0, 7.0)
    sz_p = torch.clamp(pz_m * 8.0 - 0.5, 0.0, 7.0)
    i0_p = torch.clamp(torch.floor(sx_p).to(torch.long), 0, 6); tx_p = sx_p - i0_p.to(torch.float32); i1_p = i0_p + 1
    j0_p = torch.clamp(torch.floor(sy_p).to(torch.long), 0, 6); ty_p = sy_p - j0_p.to(torch.float32); j1_p = j0_p + 1
    k0_p = torch.clamp(torch.floor(sz_p).to(torch.long), 0, 6); tz_p = sz_p - k0_p.to(torch.float32); k1_p = k0_p + 1
    wx0_p, wy0_p, wz0_p = 1.0 - tx_p, 1.0 - ty_p, 1.0 - tz_p
    p2g_idx_mid = torch.stack(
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
    p2g_w_mid = torch.stack(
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

    io_port_b = param_bufs["io_cell_port_u"].index_select(0, g_idx)
    io_w_b = param_bufs["io_cell_w_u"].index_select(0, g_idx)
    safe_io_pid = io_port_b.clamp_min(0).long()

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
    cio_sp = param_bufs["c_io_s_pos_b"][:, None]
    cio_sn = param_bufs["c_io_s_neg_b"][:, None]
    cio_mp = param_bufs["c_io_m_pos_b"][:, None]
    cio_mn = param_bufs["c_io_m_neg_b"][:, None]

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
            src = torch.cat([x_tau, h], dim=1)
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
                hp_mid, hn_mid = hp[:, :n_mid], hn[:, :n_mid]
                push_m = torch.clamp_min(cf_pos, 0.0) * hp_mid + torch.clamp_min(cf_neg, 0.0) * hn_mid
                damp_m = torch.clamp_min(-cf_pos, 0.0) * hp_mid + torch.clamp_min(-cf_neg, 0.0) * hn_mid
                jv_mid = j_vec[:, :n_mid, :]
                j_norm_inv = torch.rsqrt((jv_mid * jv_mid).sum(dim=-1) + jsat2[:, :1])
                f_neu = jv_mid * (push_m * j_norm_inv)[..., None]

                fc_x = torch.zeros((b_size, MAC_CELLS), dtype=torch.float32, device=dev)
                fc_y = torch.zeros((b_size, MAC_CELLS), dtype=torch.float32, device=dev)
                fc_z = torch.zeros((b_size, MAC_CELLS), dtype=torch.float32, device=dev)
                fc_d = torch.zeros((b_size, MAC_CELLS), dtype=torch.float32, device=dev)
                flat_idx = p2g_idx_mid.reshape(b_size, -1)
                fc_x.scatter_add_(1, flat_idx, (p2g_w_mid * f_neu[..., 0:1]).reshape(b_size, -1))
                fc_y.scatter_add_(1, flat_idx, (p2g_w_mid * f_neu[..., 1:2]).reshape(b_size, -1))
                fc_z.scatter_add_(1, flat_idx, (p2g_w_mid * f_neu[..., 2:3]).reshape(b_size, -1))
                fc_d.scatter_add_(1, flat_idx, (p2g_w_mid * damp_m[..., None]).reshape(b_size, -1))

                q_m = cio_mp * hp[:, n_mid:] + cio_mn * hn[:, n_mid:]
                io_q = torch.cat([q_s_tau, q_m], dim=1)
                q_port_flat = torch.where(io_port_b >= 0, io_w_b * io_q.gather(1, safe_io_pid), 0.0)

                p_n, vx_n, vy_n, vz_n = mac_v6_step_torch(
                    p_grid=grid_p, vx=grid_vx, vy=grid_vy, vz=grid_vz,
                    fc_x=fc_x.reshape(b_size, 8, 8, 8),
                    fc_y=fc_y.reshape(b_size, 8, 8, 8),
                    fc_z=fc_z.reshape(b_size, 8, 8, 8),
                    fc_d=fc_d.reshape(b_size, 8, 8, 8),
                    q_port_grid=q_port_flat.reshape(b_size, 8, 8, 8),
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

    state_bufs["W_T"].copy_(W.transpose(1, 2))
    state_bufs["ce_mat_T"][..., 0].copy_(c_mat.transpose(1, 2))
    state_bufs["ce_mat_T"][..., 1].copy_(e_mat.transpose(1, 2))
    pack_v6_coalesced_buffers(state_bufs, param_bufs)
    state_bufs["u"].copy_(u)
    state_bufs["h"].copy_(h)
    state_bufs["theta"].copy_(theta)
    state_bufs["h_bar"].copy_(h_bar)
    state_bufs["p"].copy_(
        v4._torch_sample_box_p(grid_p, px_t, py_t, pz_t)
    )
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
# Preflight Strict Verification (5 Variants x Parity x Perm x Null x Flow)
# ---------------------------------------------------------------------------

def preflight_verify(
    device: torch.device,
    *,
    topo: str = "all",
    layout: str = "auto",
    world_tag: str = "mirror_s_long",
    input_mode: str = "clamped",
) -> dict[str, Any]:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    im_norm = _normalize_input_mode(input_mode)
    topos = ALL_V6_TOPOS if topo == "all" else (topo,)
    all_res: dict[str, Any] = {}

    s_par = build_v6_stream(world_tag, [101, 202, 303, 404], split="dev", era_len=1200, device=device)
    b_par, k_par = 4, 40
    obs_par = s_par.obs_unit[:k_par].contiguous()
    tgt_par = s_par.target_unit[:k_par].contiguous()
    rdy_par = s_par.ready_unit[:k_par].contiguous()
    mask_par = v2.build_late_score_mask(k_par, (0, 12, 24, 40), device=device)
    b_seeds = [5111, 5112, 5113, 5114]

    if world_tag == "mirror_a":
        w_chk = TemporalXORDistractorWorld(
            [101, 202, 303, 404],
            split="dev",
            config=TemporalXORDistractorConfig(port_dim=16, action_dim=4, era_lengths=(1200, 1200, 1200), delay_choices=(1, 2)),
            device="cpu",
        )
        act_gen = torch.Generator(device="cpu").manual_seed(90909)
        obs_c = w_chk.reset()
        max_obs_diff = 0.0
        for tk in range(k_par):
            max_obs_diff = max(max_obs_diff, float((obs_c - obs_par[tk].cpu()).abs().max().item()))
            rand_a = torch.randint(0, 4, (b_par,), generator=act_gen, dtype=torch.long)
            obs_c, _, info_w = w_chk.step(rand_a)
            assert torch.equal(info_w["is_ready"], rdy_par[tk].cpu()), f"mirror_a ready mismatch at t={tk}"
            exp_hit = info_w["is_ready"] & (rand_a == tgt_par[tk].cpu())
            assert torch.equal(info_w["is_hit"], exp_hit), f"mirror_a target mismatch at t={tk}"
        assert max_obs_diff == 0.0, f"mirror_a obs mismatch: {max_obs_diff}"
        print(f"  stream_world_parity [{world_tag}]: 40-step bit-exact PASS (max_obs_diff={max_obs_diff:.1e})", flush=True)

    for tp in topos:
        n_mid, k_syn, _, _ = _get_topo_spec(tp)
        eff_layout = _resolve_v6_layout(tp, layout, device)
        print(
            f"\n=== PREFLIGHT V6 ({tp} {n_mid}/K={k_syn}/8^3, layout={eff_layout}, input={im_norm}, world={world_tag}, GPU={torch.cuda.get_device_name(0)}) ===",
            flush=True,
        )

        var_attrs: dict[str, Any] = {}
        for pl_k, dg_k, fr_k in ((True, False, False), (True, False, True), (True, True, False), (False, False, False), (False, True, False)):
            _, _, ka = _get_v6_kernel(
                topo=tp, layout=eff_layout, plastic=pl_k, collect_diag=dg_k, frozen_fluid=fr_k,
                input_mode=im_norm, device=device, allow_fallback=False,
            )
            tag = f"pl{int(pl_k)}_dg{int(dg_k)}_fr{int(fr_k)}"
            var_attrs[tag] = ka
            print(f"  kernel {eff_layout}_{tag}: regs={ka['num_regs']}, shm={ka['shared_bytes']}B, spill={ka['local_spill_bytes']}B, blks/SM={ka['active_blks_per_sm']}", flush=True)

        def _make_regime(ca_list, cfn_list, io_tuples):
            base = make_v6_init_center(tp)
            out = []
            for ci, (ca, cfn, iot) in enumerate(zip(ca_list, cfn_list, io_tuples)):
                g = base.clone()
                g[0] = math.log(float([6, 7, 13, 19][ci]))
                g[19] = float(cfn)
                g[21] = float(ca)
                g[25], g[26], g[27], g[28] = [float(x) for x in iot]
                out.append(g)
            return torch.stack(out, dim=0)

        io_mix = [
            (1.2, -0.6, -1.4, 0.5),
            (-0.7, 1.1, 0.9, -1.2),
            (2.1, 0.4, -2.2, -0.3),
            (0.0, 1.5, -0.8, 1.7),
        ]
        parity_out: dict[str, Any] = {}
        for rtag, ca_l, cfn_l in (
            ("pos_pos", [2.0, 2.2, 1.8, 2.5], [1.2, 1.6, 0.8, 1.4]),
            ("neg_neg", [-2.2, -1.8, -2.5, -1.5], [-1.5, -1.2, -2.0, -0.8]),
            ("mixed", [2.0, -2.0, 30.0, -30.0], [0.0, -1.5, 1.0, -0.8]),
        ):
            raw_r = _make_regime(ca_l, cfn_l, io_mix)
            sb_c, pb_c = init_mac_v6_box_batch(topo=tp, raw_genomes=raw_r, birth_seeds=b_seeds, port_dim=16, action_dim=4, device=device)
            sb_t, pb_t = init_mac_v6_box_batch(topo=tp, raw_genomes=raw_r, birth_seeds=b_seeds, port_dim=16, action_dim=4, device=device)
            rw_c = torch.zeros((k_par, b_par), dtype=torch.float32, device=device)
            cm_c = torch.zeros((k_par, b_par), dtype=torch.bool, device=device)
            ht_c = torch.zeros((k_par, b_par), dtype=torch.bool, device=device)
            rw_t, cm_t, ht_t = torch.zeros_like(rw_c), torch.zeros_like(cm_c), torch.zeros_like(ht_c)
            da_c = torch.zeros((b_par, 2), dtype=torch.float32, device=device)
            da_t = torch.zeros_like(da_c)
            dmw_c = torch.zeros((b_par,), dtype=torch.float32, device=device)
            dmw_t = torch.zeros_like(dmw_c)

            run_mac_v6_rollout_cuda(
                b_size=b_par, k_start=0, k_end=k_par, plastic=True, omit_sensory=False,
                layout=eff_layout, input_mode=im_norm,
                r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
                obs_unit=obs_par, tgt_unit=tgt_par, rdy_unit=rdy_par, score_mask=mask_par,
                shuffled_rewards=None, state_bufs=sb_c, param_bufs=pb_c,
                rec_rew=rw_c, rec_cm=cm_c, rec_ht=ht_c, diag_acc=da_c, diag_max_w=dmw_c, chunk_trials=8,
            )
            run_mac_v6_rollout_torch(
                b_size=b_par, k_start=0, k_end=k_par, plastic=True, omit_sensory=False,
                input_mode=im_norm,
                r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
                obs_unit=obs_par, tgt_unit=tgt_par, rdy_unit=rdy_par, score_mask=mask_par,
                shuffled_rewards=None, state_bufs=sb_t, param_bufs=pb_t,
                rec_rew=rw_t, rec_cm=cm_t, rec_ht=ht_t, diag_acc=da_t, diag_max_w=dmw_t, quantize_u_s16=True,
            )
            sync_v6_W_T_from_L(sb_c, pb_c)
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
            w_tol = 2.5e-4 if rtag == "mixed" else 5e-5
            assert s_hit == 0 and s_w < w_tol and s_vel < 5e-5 and s_gp < 5e-5 and s_gv < 5e-5 and s_sc < 1e-5 and s_da < 5e-4 and s_dw < 5e-5 and w_zero == 0.0, (
                tp, rtag, s_hit, s_w, s_vel, s_gp, s_gv, s_sc, s_da, s_dw, w_zero
            )
            parity_out[rtag] = {"hit": s_hit, "w": s_w, "vel": s_vel, "gp": s_gp, "gv": s_gv, "wall_zero": w_zero}
            print(f"  parity [{rtag:7s}]: hit={s_hit}, w={s_w:.2e}, vel={s_vel:.2e}, gp={s_gp:.2e}, gv={s_gv:.2e}, wall0={w_zero:.1e} PASS", flush=True)

        gs_p = _compute_graph_stats(pb_c["syn_nb_uT"][0].transpose(0, 1), 16, n_mid, 4)
        assert int(gs_p["unreachable_pairs"]) == 0 and int(gs_p["s_out_min"]) >= 1 and int(gs_p["s_to_m_shortcuts"]) == 0, gs_p
        print(
            f"  topology [{tp}]: hops={gs_p['sm_hops_min']}/{gs_p['sm_hops_med']}/{gs_p['sm_hops_max']}, "
            f"s_out={gs_p['s_out_min']}-{gs_p['s_out_max']}, unreach={gs_p['unreachable_pairs']}, sc={gs_p['s_to_m_shortcuts']} PASS",
            flush=True,
        )

        # (S + M) Permutation Equivariance
        rng = torch.Generator(device="cpu").manual_seed(20261207)
        raw_eq = _make_regime([1.5, -1.5, 2.2, 0.8], [-1.0, 1.2, -0.6, -1.4], io_mix)
        pp = torch.randperm(16, generator=rng).to(device)
        ap = torch.randperm(4, generator=rng).to(device)
        inv_ap = torch.argsort(ap)
        sb_a, pb_a = init_mac_v6_box_batch(topo=tp, raw_genomes=raw_eq, birth_seeds=b_seeds, port_dim=16, action_dim=4, device=device)
        sb_b, pb_b = permute_mac_v6_state_and_params(sb_a, pb_a, port_perm=pp, action_perm=ap)
        rh_a = torch.zeros((k_par, b_par), dtype=torch.bool, device=device)
        rh_b = torch.zeros_like(rh_a)
        run_mac_v6_rollout_cuda(
            b_size=b_par, k_start=0, k_end=k_par, plastic=True, omit_sensory=False, layout=eff_layout, input_mode=im_norm,
            r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
            obs_unit=obs_par, tgt_unit=tgt_par, rdy_unit=rdy_par, score_mask=mask_par, shuffled_rewards=None,
            state_bufs=sb_a, param_bufs=pb_a, rec_ht=rh_a, chunk_trials=8,
        )
        run_mac_v6_rollout_cuda(
            b_size=b_par, k_start=0, k_end=k_par, plastic=True, omit_sensory=False, layout=eff_layout, input_mode=im_norm,
            r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
            obs_unit=obs_par[:, :, pp].contiguous(), tgt_unit=inv_ap[tgt_par.long()].to(torch.int32).contiguous(),
            rdy_unit=rdy_par, score_mask=mask_par, shuffled_rewards=None,
            state_bufs=sb_b, param_bufs=pb_b, rec_ht=rh_b, chunk_trials=8,
        )
        sync_v6_W_T_from_L(sb_a, pb_a)
        sync_v6_W_T_from_L(sb_b, pb_b)
        tis_p = torch.cat([torch.arange(n_mid, dtype=torch.long, device=device), n_mid + ap], dim=0)
        dp_hit = int((rh_a ^ rh_b).sum().item())
        dp_w = float((sb_a["W_T"][:, :, tis_p] - sb_b["W_T"]).abs().max().item())
        dp_vel = max(float((sb_a[vk][:, tis_p] - sb_b[vk]).abs().max().item()) for vk in ("vel_x", "vel_y", "vel_z"))
        dp_g = max(float((sb_a[gk] - sb_b[gk]).abs().max().item()) for gk in ("grid_p", "grid_vx", "grid_vy", "grid_vz", "score_sum"))
        assert dp_hit == 0 and dp_w < 5e-5 and dp_vel < 5e-5 and dp_g < 5e-5, (tp, dp_hit, dp_w, dp_vel, dp_g)
        print(f"  dual_perm (S+M): hit={dp_hit}, w={dp_w:.2e}, vel={dp_vel:.2e}, grid={dp_g:.2e} PASS", flush=True)

        # Zero-Forcing Null Check (all 6 forcing/io genes = 0)
        raw_zero = make_v6_init_center(tp)[None, :].repeat(b_par, 1)
        for zi in (18, 19, 25, 26, 27, 28):
            raw_zero[:, zi] = 0.0
        sb_z, pb_z = init_mac_v6_box_batch(topo=tp, raw_genomes=raw_zero, birth_seeds=b_seeds, port_dim=16, action_dim=4, device=device)
        run_mac_v6_rollout_cuda(
            b_size=b_par, k_start=0, k_end=k_par, plastic=True, omit_sensory=False, layout=eff_layout, input_mode=im_norm,
            r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
            obs_unit=obs_par, tgt_unit=tgt_par, rdy_unit=rdy_par, score_mask=mask_par, shuffled_rewards=None,
            state_bufs=sb_z, param_bufs=pb_z, chunk_trials=8,
        )
        z_max = max(float(sb_z[k].abs().max().item()) for k in ("grid_p", "grid_vx", "grid_vy", "grid_vz", "vel_x", "vel_y", "vel_z"))
        assert z_max == 0.0, f"Zero-forcing leaked non-zero fluid ({tp}): {z_max}"
        print(f"  zero_forcing_null: max(|grid, vel|) = {z_max:.1e} PASS", flush=True)

        # Live 20-tick 3D flow + temporal stability + 40-tick silent drain
        flow_live = measure_live_box_flow(
            topo=tp, genome=make_v6_init_center(tp), layout=eff_layout, world_tag=world_tag, input_mode=im_norm, device=device
        )
        assert flow_live["v_front"] > 1e-4 and flow_live["v_mid"] > 1e-4 and flow_live["v_mot"] > 1e-4
        assert math.isfinite(flow_live["drain_max_h"]) and math.isfinite(flow_live["drain_max_v"]) and math.isfinite(flow_live["drain_max_p"])
        print(
            f"  untrained live 3D box: v(front/mid/mot)=({flow_live['v_front']:.4f}/{flow_live['v_mid']:.4f}/{flow_live['v_mot']:.4f}), "
            f"vx_mean={flow_live['vx_mean']:+.4f} (cv_t={flow_live['cv_vx']:.3f}), E(x/y/z)=({flow_live['ex']:.3f}/{flow_live['ey']:.3f}/{flow_live['ez']:.3f}), "
            f"sp_div={flow_live['sp_dir_div']:.4f}, curl={flow_live['curl_rms']:.4f}\n"
            f"    40-tick silent: max_h={flow_live['drain_max_h']:.4e}, max_v={flow_live['drain_max_v']:.4e}, max_p={flow_live['drain_max_p']:.4e} PASS",
            flush=True,
        )
        all_res[tp] = {"layout": eff_layout, "variants": var_attrs, "parity": parity_out, "live_flow": flow_live}
    return all_res


def measure_live_box_flow(
    *,
    topo: str,
    genome: torch.Tensor,
    layout: str,
    world_tag: str = "mirror_s_long",
    input_mode: str = "clamped",
    device: torch.device,
) -> dict[str, Any]:
    n_mid, _, _, _ = _get_topo_spec(topo)
    im_norm = _normalize_input_mode(input_mode)
    s_par = build_v6_stream(world_tag, [101, 202, 303, 404], split="dev", era_len=1200, device=device)
    b_seeds = [5111, 5112, 5113, 5114]
    raw_live = genome.to(torch.float32)[None, :].repeat(4, 1)
    sb_l, pb_l = init_mac_v6_box_batch(topo=topo, raw_genomes=raw_live, birth_seeds=b_seeds, port_dim=16, action_dim=4, device=device)
    vxs, vys, vzs, vels, vx_t_means = [], [], [], [], []
    for k_t in range(20):
        run_mac_v6_rollout_cuda(
            b_size=4, k_start=k_t, k_end=k_t + 1, plastic=True, omit_sensory=False, layout=layout, input_mode=im_norm,
            r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
            obs_unit=s_par.obs_unit[:20], tgt_unit=s_par.target_unit[:20], rdy_unit=s_par.ready_unit[:20],
            score_mask=None, shuffled_rewards=None, state_bufs=sb_l, param_bufs=pb_l, chunk_trials=1,
        )
        gvx = sb_l["grid_vx"].reshape(4, 8, 8, 8)
        vxs.append(gvx.clone())
        vys.append(sb_l["grid_vy"].reshape(4, 8, 8, 8).clone())
        vzs.append(sb_l["grid_vz"].reshape(4, 8, 8, 8).clone())
        vels.append(torch.stack([sb_l["vel_x"], sb_l["vel_y"], sb_l["vel_z"]], dim=-1).clone())
        vx_t_means.append(float(gvx[:, 1:, :, :].mean().item()))

    vx_ef, vy_ef, vz_ef, div_r, curl_r = v4._compute_box_vorticity_and_energy(
        torch.stack(vxs, 0), torch.stack(vys, 0), torch.stack(vzs, 0)
    )
    sp_div = v4._compute_spatial_dir_diversity(torch.stack(vels, 0))
    vn_l = torch.sqrt(sb_l["vel_x"] ** 2 + sb_l["vel_y"] ** 2 + sb_l["vel_z"] ** 2)
    pos_x_l = pb_l["pos_src_u"][pb_l["geom_id_b"].long(), 16:, 0]
    vn_front = float(vn_l[pos_x_l < 0.25].mean().item())
    vn_mid = float(vn_l[(pos_x_l >= 0.35) & (pos_x_l <= 0.65)].mean().item())
    vn_mot = float(vn_l[:, n_mid:].mean().item())
    vx_arr = np.array(vx_t_means, dtype=np.float64)
    vx_m = float(vx_arr.mean())
    vx_sd = float(vx_arr.std())
    cv_vx = vx_sd / (abs(vx_m) + 1e-6)

    obs_sil = torch.zeros((40, 4, 16), dtype=torch.float32, device=device)
    tgt_sil = s_par.target_unit[:40, :4].contiguous()
    rdy_sil = torch.zeros((40, 4), dtype=torch.uint8, device=device)
    run_mac_v6_rollout_cuda(
        b_size=4, k_start=0, k_end=40, plastic=False, omit_sensory=True, layout=layout, input_mode=im_norm,
        r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
        obs_unit=obs_sil, tgt_unit=tgt_sil, rdy_unit=rdy_sil, score_mask=None, shuffled_rewards=None,
        state_bufs=sb_l, param_bufs=pb_l, chunk_trials=40,
    )
    drain_h = float(sb_l["h"].abs().max().item())
    drain_v = float(torch.sqrt(sb_l["vel_x"] ** 2 + sb_l["vel_y"] ** 2 + sb_l["vel_z"] ** 2).max().item())
    drain_p = float(sb_l["grid_p"].abs().max().item())

    return {
        "v_front": round(vn_front, 5),
        "v_mid": round(vn_mid, 5),
        "v_mot": round(vn_mot, 5),
        "vx_mean": round(vx_m, 5),
        "vx_std_time": round(vx_sd, 5),
        "cv_vx": round(cv_vx, 4),
        "ex": round(vx_ef, 4),
        "ey": round(vy_ef, 4),
        "ez": round(vz_ef, 4),
        "sp_dir_div": round(sp_div, 4),
        "curl_rms": round(curl_r, 4),
        "div_rms": round(div_r, 4),
        "drain_max_h": drain_h,
        "drain_max_v": drain_v,
        "drain_max_p": drain_p,
    }


# ---------------------------------------------------------------------------
# Candidate Evaluation, Quick 3-Way Probe & Full Speciated SHADE Training
# ---------------------------------------------------------------------------

def eval_v6_candidates(
    *,
    topo: str,
    cand_vecs: torch.Tensor,
    birth_seeds_reps: list[int],
    stream_dev: Any,
    score_mask: torch.Tensor,
    chunk_trials: int,
    max_d_ticks: int,
    layout: str,
    input_mode: str = "clamped",
    device: torch.device,
) -> torch.Tensor:
    im_norm = _normalize_input_mode(input_mode)
    n_dev = int(stream_dev.b_unit)
    n_reps = len(birth_seeds_reps)
    c_tot = int(cand_vecs.shape[0])
    scores = torch.full((c_tot,), -1e6, dtype=torch.float32)

    dec = decode_v6_genome(cand_vecs)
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
    ready_cnt_u = (stream_dev.ready_unit & score_mask[:, None]).to(torch.float32).sum(dim=0).clamp_min(1.0)

    sub_scores: list[torch.Tensor] = []
    v_tot = int(sorted_idx.numel())
    for st in range(0, v_tot, max_cands_launch):
        c_sub = cand_sorted[st : min(v_tot, st + max_cands_launch)]
        k_c = int(c_sub.shape[0])
        b_tot = k_c * w_per_cand
        batched_g = c_sub[:, None, :].expand(k_c, w_per_cand, V6_DIM).reshape(b_tot, V6_DIM).contiguous()
        b_seeds_flat = [int(bs) * 31 + w_idx for _ in range(k_c) for bs in birth_seeds_reps for w_idx in range(n_dev)]
        sb, pb = init_mac_v6_box_batch(
            topo=topo, raw_genomes=batched_g, birth_seeds=b_seeds_flat,
            port_dim=int(stream_dev.port_dim), action_dim=int(stream_dev.action_dim), device=device,
        )
        run_mac_v6_rollout_cuda(
            b_size=b_tot, k_start=0, k_end=k_total, plastic=True, omit_sensory=False, layout=layout, input_mode=im_norm,
            r_hit=stream_dev.r_hit, r_miss=stream_dev.r_miss, r_off=stream_dev.r_off,
            obs_unit=stream_dev.obs_unit, tgt_unit=stream_dev.target_unit, rdy_unit=stream_dev.ready_unit,
            score_mask=score_mask, shuffled_rewards=None, state_bufs=sb, param_bufs=pb, chunk_trials=chunk_trials,
        )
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
    return scores


def train_v6_shade(
    *,
    topo: str,
    world_tag: str = "mirror_s_long",
    train_seed: int,
    evo_gens: int = 160,
    n_pop: int = 96,
    n_dev: int = 4,
    chunk_trials: int = 1200,
    max_d_ticks: int = 96,
    era_len: int = 1200,
    layout: str = "auto",
    input_mode: str = "clamped",
    device: torch.device,
    state_out: Path | None = None,
    log_every: int = 10,
) -> tuple[torch.Tensor, dict[str, Any]]:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    n_mid, k_syn, _, _ = _get_topo_spec(topo)
    im_norm = _normalize_input_mode(input_mode)
    eff_layout = _resolve_v6_layout(topo, layout, device)
    center_init = make_v6_init_center(topo)
    rng = torch.Generator(device="cpu").manual_seed(31_000 + int(train_seed) * 131 + 17)
    t_start = time.perf_counter()

    pop = center_init[None, :] + 0.45 * torch.randn((n_pop, V6_DIM), generator=rng, dtype=torch.float32)
    pop[0].copy_(center_init)
    phenos = v6_genome_to_phenotype_vec(pop)

    val_stream = build_v6_stream(world_tag, VAL_DEV_SEEDS, split="dev", era_len=era_len, device=device)
    score_mask = v2.build_late_score_mask(val_stream.total_ticks, val_stream.world_ref.era_bounds, device=device)

    seeds_0 = dynamic_dev_seeds(train_seed, 0, n_dev)
    stream_0 = build_v6_stream(world_tag, seeds_0, split="dev", era_len=era_len, device=device)
    b_seeds_0 = [6_000 + int(train_seed) * 100]
    scores = eval_v6_candidates(
        topo=topo, cand_vecs=pop, birth_seeds_reps=b_seeds_0, stream_dev=stream_0, score_mask=score_mask,
        chunk_trials=chunk_trials, max_d_ticks=max_d_ticks, layout=eff_layout, input_mode=im_norm, device=device,
    )
    ema_scores = scores.clone()
    p_scores = scores.clone()

    compat_thresh = 1.25 * math.sqrt(float(V6_DIM) / 20.0)
    species, compat_thresh = v2.speciate_population_scaled(phenos, ema_scores, compat_thresh, min_sp=6, max_sp=12)
    archive: list[tuple[torch.Tensor, torch.Tensor]] = []
    mem_f = torch.full((6,), 0.50, dtype=torch.float32)
    mem_cr = torch.full((6,), 0.70, dtype=torch.float32)
    mem_ptr = 0

    best_idx_0 = int(torch.argmax(scores).item())
    hof: list[tuple[float, torch.Tensor]] = [(float(scores[best_idx_0].item()), pop[best_idx_0].clone())]
    dev_trace: list[float] = [round(float(scores[best_idx_0].item()), 4)]
    gen0_stats = {
        "center": round(float(scores[0].item()), 5),
        "min": round(float(scores.min().item()), 5),
        "median": round(float(scores.median().item()), 5),
        "max": round(float(scores.max().item()), 5),
        "top5": [round(float(x), 5) for x in torch.topk(scores, min(5, n_pop)).values.tolist()],
    }
    gen_log: list[dict[str, Any]] = []
    species_counts: list[int] = [len(species)]
    gen_times: list[float] = []
    start_gen = 1

    if state_out is not None and state_out.is_file():
        st = torch.load(state_out, map_location="cpu", weights_only=False)
        if (
            st.get("arm") == V6_NAME
            and st.get("topo") == topo
            and st.get("world_tag", "mirror_s_long") == world_tag
            and st.get("input_mode", "clamped") == im_norm
            and int(st.get("train_seed", -1)) == int(train_seed)
        ):
            pop = st["pop"].clone()
            phenos = v6_genome_to_phenotype_vec(pop)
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
            print(f"\nResumed [{V6_NAME}:{topo} s{train_seed}] from gen {start_gen - 1}/{evo_gens}", flush=True)

    print(
        f"\n=== V6 SHADE [{V6_NAME}:{topo} | world={world_tag} | input={im_norm} | seed={train_seed} | layout={eff_layout}] (gens={evo_gens}, pop={n_pop}, N_mid={n_mid}, K={k_syn}, gpu={torch.cuda.get_device_name(0)}) ===",
        flush=True,
    )

    for gen_idx in range(start_gen, int(evo_gens) + 1):
        tg0 = time.perf_counter()
        offspring, f_used, cr_used = v2.generate_shade_offspring_blocks(
            pop=pop, phenos=phenos, species=species, archive=archive, mem_f=mem_f, mem_cr=mem_cr,
            compat_thresh=compat_thresh, rng=rng, block_slices=V6_BLOCKS,
        )
        w_seeds_g = dynamic_dev_seeds(train_seed, gen_idx, n_dev)
        stream_g = build_v6_stream(world_tag, w_seeds_g, split="dev", era_len=era_len, device=device)
        b_seeds_g = [6_000 + int(train_seed) * 100 + gen_idx * 17]
        joint_cands = torch.cat([pop, offspring], dim=0)
        joint_scores = eval_v6_candidates(
            topo=topo, cand_vecs=joint_cands, birth_seeds_reps=b_seeds_g, stream_dev=stream_g, score_mask=score_mask,
            chunk_trials=chunk_trials, max_d_ticks=max_d_ticks, layout=eff_layout, input_mode=im_norm, device=device,
        )
        p_scores = joint_scores[:n_pop]
        o_scores = joint_scores[n_pop:]

        phenos, species, compat_thresh, archive, mem_f, mem_cr, mem_ptr, hof = apply_v6_shade_selection(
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
            db = decode_v6_genome(pop[g_best_idx])
            p_abs_max = round(float(pop.abs().max().item()), 3)
            g_entry = {
                "gen": gen_idx,
                "sec_per_gen": round(float(gen_times[-1]), 2),
                "late_dyn": round(g_best_sc, 5),
                "species": len(species),
                "d_ticks": int(db["d_ticks"].item()),
                "mu_visc": round(float(db["mu_visc"].item()), 6),
                "l_syn": round(float(db["l_syn"].item()), 4),
                "c_f_pos": round(float(db["c_f_pos"].item()), 4),
                "c_f_neg": round(float(db["c_f_neg"].item()), 4),
                "c_alpha": round(float(db["c_alpha"].item()), 4),
                "c_io_s_pos": round(float(db["c_io_s_pos"].item()), 4),
                "c_io_s_neg": round(float(db["c_io_s_neg"].item()), 4),
                "c_io_m_pos": round(float(db["c_io_m_pos"].item()), 4),
                "c_io_m_neg": round(float(db["c_io_m_neg"].item()), 4),
                "pop_abs_max": p_abs_max,
            }
            gen_log.append(g_entry)
            print(
                f"  [V6:{topo} s{train_seed}] gen={gen_idx:3d}/{evo_gens} ({gen_times[-1]:.2f}s/gen) | late_dyn={g_best_sc:+.4f} "
                f"| sp={len(species):2d} | D={int(db['d_ticks'].item()):2d} | ls={float(db['l_syn'].item()):.2f} "
                f"| ioS=({float(db['c_io_s_pos'].item()):+.2f},{float(db['c_io_s_neg'].item()):+.2f}) "
                f"| ioM=({float(db['c_io_m_pos'].item()):+.2f},{float(db['c_io_m_neg'].item()):+.2f}) | pmax={p_abs_max:.1f}",
                flush=True,
            )
            if state_out is not None:
                state_out.parent.mkdir(parents=True, exist_ok=True)
                tmp_p = state_out.with_suffix(".tmp")
                torch.save(
                    {
                        "arm": V6_NAME, "topo": topo, "world_tag": world_tag, "input_mode": im_norm,
                        "train_seed": int(train_seed), "n_pop": int(n_pop),
                        "evo_gens": int(evo_gens), "last_gen": gen_idx, "layout": eff_layout,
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
    val_scores = eval_v6_candidates(
        topo=topo, cand_vecs=cand_stack, birth_seeds_reps=val_b_seeds, stream_dev=val_stream, score_mask=score_mask,
        chunk_trials=chunk_trials, max_d_ticks=max_d_ticks, layout=eff_layout, input_mode=im_norm, device=device,
    )
    win_idx = int(torch.argmax(val_scores).item())
    selected = cand_stack[win_idx].detach().cpu()
    dec_sel = decode_v6_genome(selected)
    t_end = time.perf_counter()

    return selected, {
        "arm": V6_NAME,
        "topo": topo,
        "world_tag": world_tag,
        "input_mode": im_norm,
        "train_seed": int(train_seed),
        "evo_gens": int(evo_gens),
        "layout": eff_layout,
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


def run_v6_probe(
    device: torch.device,
    *,
    topo: str = "all",
    layout: str = "auto",
    world_tag: str = "mirror_s_long",
    input_mode: str = "clamped",
    probe_gens: int = 15,
    probe_seed: int = 0,
    out_json: Path | None = None,
) -> dict[str, Any]:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    im_norm = _normalize_input_mode(input_mode)
    topos = ALL_V6_TOPOS if topo == "all" else (topo,)
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== V6 IO-FLOW PROBE (GPU={gpu_name}, world={world_tag}, input={im_norm}, gens={probe_gens}, seed={probe_seed}) ===", flush=True)

    probe_res: dict[str, Any] = {"gpu": gpu_name, "world_tag": world_tag, "input_mode": im_norm, "probe_gens": int(probe_gens), "topos": {}}
    for tp in topos:
        n_mid, k_syn, _, _ = _get_topo_spec(tp)
        eff_layout = _resolve_v6_layout(tp, layout, device)
        c0 = make_v6_init_center(tp)
        sb0, pb0 = init_mac_v6_box_batch(topo=tp, raw_genomes=c0[None, :], birth_seeds=[6000 * 31], port_dim=16, action_dim=4, device=device)
        gstats = _compute_graph_stats(pb0["syn_nb_uT"][0].transpose(0, 1), 16, n_mid, 4)
        init_flow = measure_live_box_flow(topo=tp, genome=c0, layout=eff_layout, world_tag=world_tag, input_mode=im_norm, device=device)

        sel_g, tlog = train_v6_shade(
            topo=tp, world_tag=world_tag, train_seed=probe_seed, evo_gens=probe_gens,
            n_pop=96, n_dev=4, chunk_trials=1200, max_d_ticks=96, era_len=1200,
            layout=eff_layout, input_mode=im_norm, device=device, state_out=None, log_every=5,
        )
        evolved_flow = measure_live_box_flow(topo=tp, genome=sel_g, layout=eff_layout, world_tag=world_tag, input_mode=im_norm, device=device)
        dec_sel = format_decoded_v6_genome(sel_g)
        probe_res["topos"][tp] = {
            "n_mid": n_mid,
            "k_syn": k_syn,
            "layout": eff_layout,
            "graph_stats": gstats,
            "init_live_flow": init_flow,
            "evolved_live_flow": evolved_flow,
            "train_log": tlog,
            "decoded_selected": dec_sel,
        }

    print("\n=== V6 PROBE SUMMARY TABLE ===", flush=True)
    for tp, r in probe_res["topos"].items():
        gs = r["graph_stats"]
        fl = r["evolved_live_flow"]
        tl = r["train_log"]
        d = r["decoded_selected"]
        print(
            f"  {tp:16s} | hops={gs['sm_hops_min']}/{gs['sm_hops_med']}/{gs['sm_hops_max']} sout={gs['s_out_min']}-{gs['s_out_max']} sc={gs['s_to_m_shortcuts']} "
            f"| gen0={tl['gen0_stats']['max']:+.4f} -> val={tl['final_val_dev_score']:+.4f} (D={d['d_ticks']}) "
            f"| ioS=({d['c_io_s_pos']:+.2f},{d['c_io_s_neg']:+.2f}) ioM=({d['c_io_m_pos']:+.2f},{d['c_io_m_neg']:+.2f}) "
            f"| v_mot={fl['v_mot']:.4f} vx={fl['vx_mean']:+.4f} cv_t={fl['cv_vx']:.3f} E(x/y/z)=({fl['ex']:.2f}/{fl['ey']:.2f}/{fl['ez']:.2f})",
            flush=True,
        )

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(probe_res, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved V6 probe results to {out_json}", flush=True)
    return probe_res


# ---------------------------------------------------------------------------
# Full Blind Evaluation & Causal Diagnostics
# ---------------------------------------------------------------------------

@torch.no_grad()
def _capture_steady_v6_fields(
    *,
    topo: str,
    genome: torch.Tensor,
    stream: Any,
    train_seed: int,
    layout: str,
    input_mode: str = "clamped",
    device: torch.device,
    k_snap: int = 100,
) -> dict[str, torch.Tensor]:
    im_norm = _normalize_input_mode(input_mode)
    b_snap = min(4, int(stream.b_unit))
    k_run = max(1, min(int(k_snap), int(stream.total_ticks)))
    g_batch = genome.to(device=device, dtype=torch.float32)[None, :].expand(b_snap, V6_DIM).contiguous()
    b_seeds = [90_000 + int(train_seed) * 100 + w for w in range(b_snap)]
    sb, pb = init_mac_v6_box_batch(
        topo=topo, raw_genomes=g_batch, birth_seeds=b_seeds,
        port_dim=int(stream.port_dim), action_dim=int(stream.action_dim), device=device,
    )
    run_mac_v6_rollout_cuda(
        b_size=b_snap, k_start=0, k_end=k_run, plastic=True, omit_sensory=False, layout=layout, input_mode=im_norm,
        r_hit=stream.r_hit, r_miss=stream.r_miss, r_off=stream.r_off,
        obs_unit=stream.obs_unit[:k_run, :b_snap].contiguous(),
        tgt_unit=stream.target_unit[:k_run, :b_snap].contiguous(),
        rdy_unit=stream.ready_unit[:k_run, :b_snap].contiguous(),
        score_mask=None, shuffled_rewards=None, state_bufs=sb, param_bufs=pb, chunk_trials=k_run,
    )
    return {fk: sb[fk].mean(dim=0).detach().cpu() for fk in ("grid_p", "grid_vx", "grid_vy", "grid_vz")}


def eval_v6_on_stream(
    *,
    topo: str,
    genome: torch.Tensor,
    stream: Any,
    train_seed: int,
    chunk_trials: int = 1200,
    n_reps: int = 4,
    layout: str = "auto",
    input_mode: str = "clamped",
    device: torch.device,
    plastic: bool = True,
    frozen_fluid: bool = False,
    frozen_fields: dict[str, torch.Tensor] | None = None,
    shuffled_rewards: torch.Tensor | None = None,
    omit_sensory: bool = False,
    omit_cue1: bool = False,
) -> tuple[dict[str, Any], list[dict[str, float]], torch.Tensor]:
    im_norm = _normalize_input_mode(input_mode)
    n_mid, _, _, _ = _get_topo_spec(topo)
    n_eval = int(stream.b_unit)
    b_eval = n_eval * n_reps
    k_total = int(stream.total_ticks)
    score_mask = v2.build_late_score_mask(k_total, stream.world_ref.era_bounds, device=device)

    g_batch = genome.to(device=device, dtype=torch.float32)[None, :].expand(b_eval, V6_DIM).contiguous()
    b_seeds = [100_000 + int(train_seed) * 10_000 + r * 1_000 + w_idx for r in range(n_reps) for w_idx in range(n_eval)]

    sb, pb = init_mac_v6_box_batch(
        topo=topo, raw_genomes=g_batch, birth_seeds=b_seeds,
        port_dim=int(stream.port_dim), action_dim=int(stream.action_dim), device=device,
    )
    if frozen_fluid and frozen_fields is not None:
        for fk in ("grid_p", "grid_vx", "grid_vy", "grid_vz"):
            sb[fk].copy_(frozen_fields[fk].to(device)[None, :].expand(b_eval, MAC_CELLS))

    eff_obs = stream.obs_unit
    phase_u = getattr(stream, "phase_unit", None)
    if omit_cue1 and phase_u is not None:
        eff_obs = torch.where(phase_u[:, :, None] == PHASE_CUE1, torch.zeros_like(eff_obs), eff_obs).contiguous()

    rec_rew = torch.zeros((k_total, b_eval), dtype=torch.float32, device=device)
    rec_cm = torch.zeros((k_total, b_eval), dtype=torch.bool, device=device)
    rec_ht = torch.zeros((k_total, b_eval), dtype=torch.bool, device=device)

    run_mac_v6_rollout_cuda(
        b_size=b_eval, k_start=0, k_end=k_total, plastic=plastic, omit_sensory=omit_sensory,
        frozen_fluid=frozen_fluid, layout=layout, input_mode=im_norm,
        r_hit=stream.r_hit, r_miss=stream.r_miss, r_off=stream.r_off,
        obs_unit=eff_obs, tgt_unit=stream.target_unit, rdy_unit=stream.ready_unit,
        score_mask=score_mask, shuffled_rewards=shuffled_rewards, state_bufs=sb, param_bufs=pb,
        rec_rew=rec_rew, rec_cm=rec_cm, rec_ht=rec_ht, chunk_trials=chunk_trials,
    )

    rows = stream.world_ref.compute_per_world_metrics({"reward": rec_rew, "is_commit": rec_cm, "is_hit": rec_ht})
    b0, b1, b2, b3 = stream.world_ref.era_bounds
    era_l = max(1, b1 - b0)
    tail300 = max(1, era_l // 4)
    tail100 = 100
    ht_f = rec_ht.float()
    cm_f = rec_cm.float()

    def _masked_acc(lo: int, hi: int, idxs: list[int]) -> float:
        num = float((ht_f[lo:hi, idxs] * cm_f[lo:hi, idxs]).sum().item())
        den = float(cm_f[lo:hi, idxs].sum().item())
        return num / den if den > 0.0 else 0.0

    def _first8_acc(ri: int) -> float:
        c_idx = torch.nonzero(rec_cm[b2:b3, ri], as_tuple=False).squeeze(-1)[:8]
        return float(ht_f[b2:b3, ri][c_idx].mean().item()) if c_idx.numel() > 0 else 0.0

    per_world: list[dict[str, float]] = []
    for wi in range(n_eval):
        rep_idxs = [r * n_eval + wi for r in range(n_reps)]
        row_d: dict[str, float] = {}
        for m in PROBE_METRICS:
            if all(m in rows[ri] for ri in rep_idxs):
                row_d[m] = float(np.mean([float(rows[ri][m]) for ri in rep_idxs]))
            elif m == "revisit_first8_acc":
                row_d[m] = float(np.mean([_first8_acc(ri) for ri in rep_idxs]))
            else:
                raise KeyError(f"Metric {m!r} missing from world metrics")
        e2_late = _masked_acc(max(b2, b3 - tail100), b3, rep_idxs)
        l3_300 = float(
            np.mean(
                [
                    _masked_acc(max(b0, b1 - tail300), b1, rep_idxs),
                    _masked_acc(max(b1, b2 - tail300), b2, rep_idxs),
                    _masked_acc(max(b2, b3 - tail300), b3, rep_idxs),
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


def evaluate_all_v6_runs(
    *,
    topo: str,
    world_tag: str = "mirror_s_long",
    runs_dir: Path,
    out_json: Path,
    chunk_trials: int = 1200,
    eval_reps: int = 4,
    layout: str = "auto",
    input_mode: str = "clamped",
    eval_seeds: tuple[int, ...] | list[int] | None = None,
    device: torch.device,
) -> dict[str, Any]:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    t0 = time.perf_counter()
    n_mid, k_syn, _, _ = _get_topo_spec(topo)
    im_norm = _normalize_input_mode(input_mode)
    eff_layout = _resolve_v6_layout(topo, layout, device)
    w_suf = "" if world_tag == "mirror_s_long" else f"_{world_tag}"
    im_suf = "" if im_norm == "clamped" else f"_{im_norm}"
    if eval_seeds is None:
        found: list[int] = []
        for p in runs_dir.glob(f"ioflow_{topo}{w_suf}{im_suf}_s*.pt"):
            m = re.fullmatch(rf"ioflow_{re.escape(topo)}{re.escape(w_suf)}{re.escape(im_suf)}_s(\d+)", p.stem)
            if m:
                found.append(int(m.group(1)))
        seeds_list = sorted(found) if found else [0, 1, 2]
    else:
        seeds_list = [int(x) for x in eval_seeds]

    eval_1200 = build_v6_stream(world_tag, EVAL_WORLD_SEEDS, split="eval", era_len=1200, device=device)
    eval_2400 = build_v6_stream(world_tag, EVAL_WORLD_SEEDS, split="eval", era_len=2400, device=device)
    per_seed_res: dict[str, Any] = {}
    pw12_by_seed: list[list[dict[str, float]]] = []
    pw24_by_seed: list[list[dict[str, float]]] = []
    evo_gens_obs = 160

    for s in seeds_list:
        ck_path = runs_dir / f"ioflow_{topo}{w_suf}{im_suf}_s{s}.pt"
        if not ck_path.is_file():
            raise FileNotFoundError(f"Missing trained V6 checkpoint: {ck_path}")
        tr_data = torch.load(ck_path, map_location="cpu", weights_only=False)
        g_champ = tr_data["genome"].clone()
        tlog = tr_data["tlog"]
        evo_gens_obs = int(tlog.get("evo_gens", evo_gens_obs))

        print(f"\n=== EVALUATING [{V6_NAME}:{topo} | world={world_tag} | input={im_norm} | seed={s} | layout={eff_layout}] ===", flush=True)
        ev12, pw12, rew12 = eval_v6_on_stream(
            topo=topo, genome=g_champ, stream=eval_1200, train_seed=s,
            chunk_trials=chunk_trials, n_reps=eval_reps, layout=eff_layout, input_mode=im_norm, device=device, plastic=True,
        )
        ev24, pw24, _ = eval_v6_on_stream(
            topo=topo, genome=g_champ, stream=eval_2400, train_seed=s,
            chunk_trials=chunk_trials, n_reps=eval_reps, layout=eff_layout, input_mode=im_norm, device=device, plastic=True,
        )
        np12, _, _ = eval_v6_on_stream(
            topo=topo, genome=g_champ, stream=eval_1200, train_seed=s,
            chunk_trials=chunk_trials, n_reps=2, layout=eff_layout, input_mode=im_norm, device=device, plastic=False,
        )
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
        shuf12, _, _ = eval_v6_on_stream(
            topo=topo, genome=g_champ, stream=eval_1200, train_seed=s,
            chunk_trials=chunk_trials, n_reps=2, layout=eff_layout, input_mode=im_norm, device=device, plastic=True, shuffled_rewards=shuf_r,
        )
        osens12, _, _ = eval_v6_on_stream(
            topo=topo, genome=g_champ, stream=eval_1200, train_seed=s,
            chunk_trials=chunk_trials, n_reps=2, layout=eff_layout, input_mode=im_norm, device=device, plastic=True, omit_sensory=True,
        )
        flow_diag = measure_live_box_flow(
            topo=topo, genome=g_champ, layout=eff_layout, world_tag=world_tag, input_mode=im_norm, device=device
        )

        mech_ab: dict[str, Any] = {}
        for ktag, idxs in (
            ("zero_all_forcing_1200", (18, 19, 25, 26, 27, 28)),
            ("zero_io_only_1200", (25, 26, 27, 28)),
            ("zero_mid_force_only_1200", (18, 19)),
        ):
            g_z = g_champ.clone()
            for gi in idxs:
                g_z[gi] = 0.0
            zk12, pw_zk12, _ = eval_v6_on_stream(
                topo=topo, genome=g_z, stream=eval_1200, train_seed=s,
                chunk_trials=chunk_trials, n_reps=eval_reps, layout=eff_layout, input_mode=im_norm, device=device, plastic=True,
            )
            mech_ab[ktag] = {
                "summary": zk12,
                "delta_vs_full": _paired_comparison(
                    [pw["late3_mean_acc_300"] for pw in pw_zk12],
                    [pw["late3_mean_acc_300"] for pw in pw12],
                ),
            }
        if world_tag in ("mirror_a", "mirror_a4"):
            steady_fields = _capture_steady_v6_fields(
                topo=topo, genome=g_champ, stream=eval_1200, train_seed=s, layout=eff_layout, input_mode=im_norm, device=device
            )
            frz12, pw_frz12, _ = eval_v6_on_stream(
                topo=topo, genome=g_champ, stream=eval_1200, train_seed=s,
                chunk_trials=chunk_trials, n_reps=eval_reps, layout=eff_layout, input_mode=im_norm, device=device,
                plastic=True, frozen_fluid=True, frozen_fields=steady_fields,
            )
            mech_ab["frozen_fluid_1200"] = {
                "summary": frz12,
                "delta_vs_full": _paired_comparison(
                    [pw["late3_mean_acc_300"] for pw in pw_frz12],
                    [pw["late3_mean_acc_300"] for pw in pw12],
                ),
            }
            oc1_12, pw_oc1_12, _ = eval_v6_on_stream(
                topo=topo, genome=g_champ, stream=eval_1200, train_seed=s,
                chunk_trials=chunk_trials, n_reps=eval_reps, layout=eff_layout, input_mode=im_norm, device=device,
                plastic=True, omit_cue1=True,
            )
            mech_ab["omit_cue1_1200"] = {
                "summary": oc1_12,
                "delta_vs_full": _paired_comparison(
                    [pw["late3_mean_acc_300"] for pw in pw_oc1_12],
                    [pw["late3_mean_acc_300"] for pw in pw12],
                ),
            }

        per_seed_res[str(s)] = {
            "train_log": tlog,
            "raw_genome": [round(float(x), 6) for x in g_champ.tolist()],
            "decoded_genome": format_decoded_v6_genome(g_champ),
            "eval_1200": ev12,
            "eval_2400": ev24,
            "causal_controls_1200_reps2": {"no_plasticity": np12, "shuffled_reward": shuf12, "omit_sensory": osens12},
            "mechanism_ablations_1200_reps4": mech_ab,
            "live_flow_diag": flow_diag,
        }
        pw12_by_seed.append(pw12)
        pw24_by_seed.append(pw24)
        extra_str = ""
        if "omit_cue1_1200" in mech_ab:
            extra_str += f" | omitC1={mech_ab['omit_cue1_1200']['delta_vs_full']['diff_mean']:+.4f}"
        if "frozen_fluid_1200" in mech_ab:
            extra_str += f" | frz={mech_ab['frozen_fluid_1200']['delta_vs_full']['diff_mean']:+.4f}"
        print(
            f"  [{V6_NAME}:{topo} s{s}] EVAL-1200={ev12['late3_mean_acc_300']['mean']:.4f} | EVAL-2400={ev24['late3_mean_acc_300']['mean']:.4f} "
            f"| omitSens={osens12['late3_mean_acc_300']['mean']:.4f} "
            f"| zIO={mech_ab['zero_io_only_1200']['delta_vs_full']['diff_mean']:+.4f} "
            f"| zAll={mech_ab['zero_all_forcing_1200']['delta_vs_full']['diff_mean']:+.4f}{extra_str}",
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

    payload = {
        "config": {
            "arm_name": V6_NAME,
            "topo": topo,
            "world_tag": world_tag,
            "input_mode": im_norm,
            "dim": V6_DIM,
            "n_mid": n_mid,
            "k_syn": k_syn,
            "mac_n": MAC_N,
            "evo_gens": evo_gens_obs,
            "seeds": seeds_list,
            "eval_gpu": torch.cuda.get_device_name(0),
            "eval_layout": eff_layout,
        },
        "per_seed": per_seed_res,
        "seed_stats_1200": seed_stats_12,
        "seed_stats_2400": seed_stats_24,
        "world_agg_1200": {m: _summarize_vector(v) for m, v in agg_pw_12.items()},
        "world_agg_2400": {m: _summarize_vector(v) for m, v in agg_pw_24.items()},
        "eval_wall_sec": round(time.perf_counter() - t0, 2),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved V6 results to {out_json} (eval_wall={payload['eval_wall_sec']:.1f}s)", flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, required=True, choices=["preflight", "probe", "train", "eval"])
    parser.add_argument("--topo", type=str, default="all", choices=["all", *ALL_V6_TOPOS])
    parser.add_argument("--world", type=str, default="mirror_s_long", choices=["mirror_s_long", "mirror_a", "mirror_a4"])
    parser.add_argument("--layout", type=str, default="auto", choices=["auto", *v5.ALL_V5_LAYOUTS])
    parser.add_argument("--input-mode", type=str, default="clamped", choices=list(ALL_INPUT_MODES))
    parser.add_argument("--train-seed", type=int, default=0)
    parser.add_argument("--evo-gens", type=int, default=160)
    parser.add_argument("--probe-gens", type=int, default=15)
    parser.add_argument("--n-pop", type=int, default=96)
    parser.add_argument("--n-dev", type=int, default=4)
    parser.add_argument("--era-len", type=int, default=1200)
    parser.add_argument("--eval-reps", type=int, default=4)
    parser.add_argument("--eval-seeds", type=str, default="auto")
    parser.add_argument("--chunk-trials", type=int, default=0, help="Override CUDA kernel chunk_trials (0 = platform default)")
    parser.add_argument("--runs-dir", type=str, default=str(DATA_DIR / "ioflow_v6_runs"))
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA device required"
    im_norm = _normalize_input_mode(args.input_mode)

    if args.mode == "preflight":
        preflight_verify(device, topo=args.topo, layout=args.layout, world_tag=args.world, input_mode=im_norm)
        print("V6 preflight passed cleanly.", flush=True)
        return

    w_suf = "" if args.world == "mirror_s_long" else f"_{args.world}"
    im_suf = "" if im_norm == "clamped" else f"_{im_norm}"

    if args.mode == "probe":
        out_j = Path(args.out_json) if args.out_json else (Path(args.runs_dir) / f"v6_ioflow{w_suf}{im_suf}_probe.json")
        run_v6_probe(
            device, topo=args.topo, layout=args.layout, world_tag=args.world, input_mode=im_norm,
            probe_gens=args.probe_gens, probe_seed=args.train_seed, out_json=out_j,
        )
        return

    assert args.topo != "all", "--topo must specify a concrete topology for train/eval"

    eff_chunk_cli = int(args.chunk_trials) if int(args.chunk_trials) > 0 else (int(args.era_len) * 3 if sys.platform != "win32" else 1200)

    if args.mode == "train":
        runs_dir = Path(args.runs_dir)
        runs_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = runs_dir / f"ioflow_{args.topo}{w_suf}{im_suf}_s{args.train_seed}.pt"
        state_path = runs_dir / f"ioflow_{args.topo}{w_suf}{im_suf}_s{args.train_seed}_gen{args.evo_gens}_state.pt"
        g_champ, tlog = train_v6_shade(
            topo=args.topo, world_tag=args.world, train_seed=args.train_seed,
            evo_gens=args.evo_gens, n_pop=args.n_pop, n_dev=args.n_dev,
            chunk_trials=eff_chunk_cli, max_d_ticks=96, era_len=args.era_len,
            layout=args.layout, input_mode=im_norm, device=device, state_out=state_path,
        )
        tmp_c = ckpt_path.with_suffix(".tmp")
        torch.save(
            {
                "arm": V6_NAME, "topo": args.topo, "world_tag": args.world, "input_mode": im_norm,
                "train_seed": int(args.train_seed), "genome": g_champ, "tlog": tlog,
            },
            tmp_c,
        )
        os.replace(tmp_c, ckpt_path)
        print(f"Saved trained V6 checkpoint to {ckpt_path} and resume state to {state_path}", flush=True)
        return

    if args.mode == "eval":
        out_j = Path(args.out_json) if args.out_json else (Path(args.runs_dir) / f"ns_mac_v6_{args.topo}{w_suf}{im_suf}_results.json")
        es_arg = str(args.eval_seeds).strip()
        eval_seeds_parsed = None if es_arg.lower() == "auto" else [int(x.strip()) for x in es_arg.split(",") if x.strip()]
        evaluate_all_v6_runs(
            topo=args.topo, world_tag=args.world, runs_dir=Path(args.runs_dir), out_json=out_j,
            chunk_trials=eff_chunk_cli, eval_reps=args.eval_reps, layout=args.layout, input_mode=im_norm,
            eval_seeds=eval_seeds_parsed, device=device,
        )
        return


if __name__ == "__main__":
    main()
