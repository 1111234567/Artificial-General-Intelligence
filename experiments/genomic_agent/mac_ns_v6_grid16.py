"""V6 High-Resolution 16x16x16 Closed-Box MAC Navier-Stokes (`768/K=8/16^3`, 29D).

Standalone 16^3 (`MAC_N=16`, `MAC_CELLS=4096`) closed-box extension of `mac_ns_v6_ioflow.py`
for `box768_k8_sw_g16` (`N_mid=768`, `K_SYN=8`, small-world 6 nearest + 2 long-range, 0 S->M):
  - Keeps the exact 29D V6 genome (`c_io_s_pos`, `c_io_s_neg`, `c_io_m_pos`, `c_io_m_neg`),
    disjoint cell-centered S/M volumetric void source/sink coupling, and mid-only P2G forces.
  - Solves exact 16x16x16 MAC spectral projection in dynamic shared memory (~82 KB dyn + ~4 KB static
    per block on `sm_120`, 512 threads/block, `__launch_bounds__(512, 1)`, 0 B register spill).
  - Pure FP32 (`allow_tf32 = False`) across PyTorch reference and NVRTC CUDA kernel.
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
from experiments.genomic_agent import mac_ns_v5_box768 as v5  # noqa: E402
from experiments.genomic_agent import mac_ns_v6_ioflow as v6  # noqa: E402
from experiments.genomic_agent.highres_fluid_genetics import (  # noqa: E402
    PROBE_METRICS,
    VAL_DEV_SEEDS,
    dynamic_dev_seeds,
)
from experiments.genomic_agent.litmus_worlds import (  # noqa: E402
    PHASE_CUE1,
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

MAC_N: int = 16
MAC_CELLS: int = 4096
N_MID: int = 768
K_SYN: int = 8
MAX_P: int = 16
MAX_A: int = 4
N_TIS: int = N_MID + MAX_A
N_SRC: int = MAX_P + N_TIS
V6_DIM: int = v6.V6_DIM
V6_BLOCKS: tuple[slice, slice, slice] = v6.V6_BLOCKS
TOPO_NAME: str = "box768_k8_sw_g16"
ALL_G16_TOPOS: tuple[str, ...] = ("box768_k8_sw_g16", "box768_k8_local_g16", "box768_k32_local_g16")
V6_G16_NAME: str = "mac_v6_ioflow_g16"


def _g16_base_topo(topo: str) -> str:
    if topo == "box768_k8_sw_g16":
        return "box768_k8_sw"
    if topo == "box768_k8_local_g16":
        return "box768_k8_local"
    if topo == "box768_k32_local_g16":
        return "box768_k32_local"
    raise ValueError(f"Unknown V6 G16 topo '{topo}', expected one of {ALL_G16_TOPOS}")


def _g16_k_syn(topo: str) -> int:
    return 32 if topo == "box768_k32_local_g16" else K_SYN

CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: int = 8
CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT: int = 9

_G16_KERNEL_CACHE: dict[tuple[Any, ...], tuple[ctypes.CDLL, ctypes.c_void_p, dict[str, Any]]] = {}
_G16_GEOM_CACHE: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
MAX_G16_GEOM_CACHE: int = 256


# ---------------------------------------------------------------------------
# Exact N=16 Spectral Tables & Split-Symmetry Constants
# ---------------------------------------------------------------------------

def _build_spectral_tables_16_np() -> dict[str, np.ndarray]:
    n = MAC_N
    inv_h2 = float(n * n)  # 256.0
    m = np.arange(n, dtype=np.float64)[:, None]
    i = np.arange(n, dtype=np.float64)[None, :]

    scale_n = np.where(m == 0, math.sqrt(1.0 / n), math.sqrt(2.0 / n))
    q_dct2 = (scale_n * np.cos(math.pi * m * (i + 0.5) / n)).astype(np.float32)
    lam_n = (4.0 * inv_h2 * (np.sin(math.pi * np.arange(n, dtype=np.float64) / (2.0 * n)) ** 2)).astype(np.float32)

    m15 = np.arange(1, n, dtype=np.float64)[:, None]
    k15 = np.arange(1, n, dtype=np.float64)[None, :]
    q_dst1 = (math.sqrt(2.0 / n) * np.sin(math.pi * m15 * k15 / n)).astype(np.float32)
    lam_d = (4.0 * inv_h2 * (np.sin(math.pi * np.arange(1, n, dtype=np.float64) / (2.0 * n)) ** 2)).astype(np.float32)
    dx_eig = (2.0 * float(n) * np.sin(math.pi * np.arange(1, n, dtype=np.float64) / (2.0 * n))).astype(np.float32)

    # 8x8 odd DCT-II block: Y[2*p+1] = sum_{i=0..7} dct2_odd16[p,i] * (r[i] - r[15-i])
    p_idx = np.arange(8, dtype=np.float64)[:, None]
    j_idx = np.arange(8, dtype=np.float64)[None, :]
    dct2_odd16 = (math.sqrt(2.0 / n) * np.cos(math.pi * (2.0 * p_idx + 1.0) * (j_idx + 0.5) / n)).astype(np.float32)
    dct2_odd16_t = np.ascontiguousarray(dct2_odd16.T).astype(np.float32)

    # 8x8 odd DST-I block: Y[2*p+1] = sum_{k=0..7} dst1_odd16[p,k] * s[k],
    # where s[0] = r[8], s[k>=1] = r[k] + r[16-k]
    k_odd = np.array([8, 1, 2, 3, 4, 5, 6, 7], dtype=np.float64)[None, :]
    dst1_odd16 = (math.sqrt(2.0 / n) * np.sin(math.pi * (2.0 * p_idx + 1.0) * k_odd / n)).astype(np.float32)

    return {
        "q_dct2": q_dct2,
        "q_dst1": q_dst1,
        "lam_n": lam_n,
        "lam_d": lam_d,
        "dx_eig": dx_eig,
        "dct2_odd16": dct2_odd16,
        "dct2_odd16_t": dct2_odd16_t,
        "dst1_odd16": dst1_odd16,
    }


_SPEC16_NP: dict[str, np.ndarray] = _build_spectral_tables_16_np()


def _format_c_2d(arr: np.ndarray, name: str) -> str:
    rows = []
    for row in arr:
        vals = ", ".join(v2._c_f32(float(x)) for x in row)
        rows.append(f"    {{{vals}}}")
    return f"__device__ __constant__ float {name}[{arr.shape[0]}][{arr.shape[1]}] = {{\n" + ",\n".join(rows) + "\n};"


# ---------------------------------------------------------------------------
# 16^3 Mid-Only P2G CSR + Disjoint S/M Port P2G Tables & Buffer Init
# ---------------------------------------------------------------------------

def _build_p2g16_csr_tables(pos_mid_u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build per-geometry cell->mid-neuron CSR gather tables over 4096 cells (`768*8=6144` entries)."""
    u_len, n_mid, _ = pos_mid_u.shape
    dev = pos_mid_u.device
    px_t, py_t, pz_t = pos_mid_u[..., 0], pos_mid_u[..., 1], pos_mid_u[..., 2]
    sx_p = torch.clamp(px_t * float(MAC_N) - 0.5, 0.0, float(MAC_N - 1))
    sy_p = torch.clamp(py_t * float(MAC_N) - 0.5, 0.0, float(MAC_N - 1))
    sz_p = torch.clamp(pz_t * float(MAC_N) - 0.5, 0.0, float(MAC_N - 1))
    i0_p = torch.clamp(torch.floor(sx_p).to(torch.long), 0, MAC_N - 2); tx_p = sx_p - i0_p.to(torch.float32); i1_p = i0_p + 1
    j0_p = torch.clamp(torch.floor(sy_p).to(torch.long), 0, MAC_N - 2); ty_p = sy_p - j0_p.to(torch.float32); j1_p = j0_p + 1
    k0_p = torch.clamp(torch.floor(sz_p).to(torch.long), 0, MAC_N - 2); tz_p = sz_p - k0_p.to(torch.float32); k1_p = k0_p + 1
    wx0_p, wy0_p, wz0_p = 1.0 - tx_p, 1.0 - ty_p, 1.0 - tz_p

    cells = torch.stack(
        [
            (i0_p << 8) | (j0_p << 4) | k0_p,
            (i0_p << 8) | (j0_p << 4) | k1_p,
            (i0_p << 8) | (j1_p << 4) | k0_p,
            (i0_p << 8) | (j1_p << 4) | k1_p,
            (i1_p << 8) | (j0_p << 4) | k0_p,
            (i1_p << 8) | (j0_p << 4) | k1_p,
            (i1_p << 8) | (j1_p << 4) | k0_p,
            (i1_p << 8) | (j1_p << 4) | k1_p,
        ],
        dim=-1,
    ).reshape(u_len, n_mid * 8)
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
    ).reshape(u_len, n_mid * 8)

    nids = torch.arange(n_mid, dtype=torch.long, device=dev)[None, :, None].expand(u_len, n_mid, 8).reshape(u_len, n_mid * 8)
    sort_key = cells * 1024 + nids
    order = torch.argsort(sort_key, dim=-1)
    cells_s = torch.gather(cells, 1, order)
    csr_n_u = torch.gather(nids, 1, order).to(torch.int16).contiguous()
    csr_w_u = torch.gather(weights, 1, order).to(torch.float32).contiguous()

    csr_off_u = torch.zeros((u_len, MAC_CELLS + 1), dtype=torch.int16, device=dev)
    cnt = torch.zeros((u_len, MAC_CELLS), dtype=torch.int32, device=dev)
    cnt.scatter_add_(1, cells_s, torch.ones_like(cells_s, dtype=torch.int32))
    csr_off_u[:, 1:] = torch.cumsum(cnt, dim=1).to(torch.int16)
    return csr_off_u.contiguous(), csr_n_u, csr_w_u


def _build_io_port_p2g16_tables(
    pos_src_u: torch.Tensor,
    port_dim: int,
    n_mid: int,
    action_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build `(U, 4096)` int8 port-id (`-1` if none) and `(U, 4096)` float32 weights for S and M ports."""
    u_len = int(pos_src_u.shape[0])
    dev = pos_src_u.device
    io_coords = torch.cat(
        [pos_src_u[:, :port_dim, :], pos_src_u[:, port_dim + n_mid : port_dim + n_mid + action_dim, :]],
        dim=1,
    )
    if u_len > 1 and bool((io_coords == io_coords[:1]).all().item()):
        p1, w1 = _build_io_port_p2g16_tables(pos_src_u[:1], port_dim, n_mid, action_dim)
        return p1.expand(u_len, MAC_CELLS).contiguous(), w1.expand(u_len, MAC_CELLS).contiguous()
    n_io = port_dim + action_dim
    port_id_u = torch.full((u_len, MAC_CELLS), -1, dtype=torch.int8, device="cpu")
    port_w_u = torch.zeros((u_len, MAC_CELLS), dtype=torch.float32, device="cpu")

    coords_cpu = io_coords.detach().cpu().numpy().astype(np.float32)
    for ui in range(u_len):
        for pid in range(n_io):
            px, py, pz = float(coords_cpu[ui, pid, 0]), float(coords_cpu[ui, pid, 1]), float(coords_cpu[ui, pid, 2])
            sx = min(float(MAC_N - 1), max(0.0, px * float(MAC_N) - 0.5))
            sy = min(float(MAC_N - 1), max(0.0, py * float(MAC_N) - 0.5))
            sz = min(float(MAC_N - 1), max(0.0, pz * float(MAC_N) - 0.5))
            i0 = min(MAC_N - 2, int(math.floor(sx)))
            j0 = min(MAC_N - 2, int(math.floor(sy)))
            k0 = min(MAC_N - 2, int(math.floor(sz)))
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
                        cell = ((i0 + di) << 8) | ((j0 + dj) << 4) | (k0 + dk)
                        existing = int(port_id_u[ui, cell].item())
                        assert existing == -1 or existing == pid, (
                            f"Port P2G-16 collision at cell={cell}: {existing} vs {pid}"
                        )
                        port_id_u[ui, cell] = pid
                        port_w_u[ui, cell] = float(port_w_u[ui, cell].item() + w)
    return port_id_u.to(dev).contiguous(), port_w_u.to(dev).contiguous()


def _build_g2p16_precomp_f4(pos_tis_u: torch.Tensor) -> torch.Tensor:
    """Precompute packed `(tx_c, ty_c, tz_c, bitcast(ijk))` float4 G2P table for 16^3."""
    pos_f = pos_tis_u.to(dtype=torch.float32)
    sx = torch.clamp(pos_f[..., 0] * 16.0 - 0.5, 0.0, 15.0)
    sy = torch.clamp(pos_f[..., 1] * 16.0 - 0.5, 0.0, 15.0)
    sz = torch.clamp(pos_f[..., 2] * 16.0 - 0.5, 0.0, 15.0)
    ic = torch.clamp(sx.to(torch.int32), max=14)
    jc = torch.clamp(sy.to(torch.int32), max=14)
    kc = torch.clamp(sz.to(torch.int32), max=14)
    i_f = torch.floor(sx + 0.5).to(torch.int32)
    j_f = torch.floor(sy + 0.5).to(torch.int32)
    k_f = torch.floor(sz + 0.5).to(torch.int32)
    pk = (1 << 29) | ic | (jc << 4) | (kc << 8) | (i_f << 12) | (j_f << 16) | (k_f << 20)
    return torch.stack(
        [
            sx - ic.to(torch.float32),
            sy - jc.to(torch.float32),
            sz - kc.to(torch.float32),
            pk.view(torch.float32),
        ],
        dim=-1,
    ).contiguous()


def pack_v6_g16_coalesced_buffers(sb: dict[str, Any], pb: dict[str, Any]) -> None:
    p_dim = int(pb["port_dim"])
    n_mid = int(pb["n_mid"])
    a_dim = int(pb["action_dim"])
    assert n_mid == N_MID

    pb["io_cell_port_u"], pb["io_cell_w_u"] = _build_io_port_p2g16_tables(
        pb["pos_src_u"], p_dim, n_mid, a_dim
    )
    pos_mid_u = pb["pos_src_u"][:, p_dim : p_dim + n_mid, :]
    pos_tis_u = pb["pos_src_u"][:, p_dim:, :]
    pb["p2g_csr_off_u"], pb["p2g_csr_n_u"], pb["p2g_csr_w_u"] = _build_p2g16_csr_tables(pos_mid_u)
    pb["g2p_f4_u"] = _build_g2p16_precomp_f4(pos_tis_u)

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

    w_mL = sb["W_T"][:, :, :n_mid].contiguous()
    sb["W_mL"] = w_mL
    sb["W_aL"] = sb["W_T"][:, :, n_mid:].permute(0, 2, 1).contiguous()
    sb["wk_mL"] = torch.stack([w_mL, k_mL], dim=-1).contiguous()

    sb["ce_mL"] = sb["ce_mat_T"][:, :, :n_mid, :].contiguous()
    sb["ce_aL"] = sb["ce_mat_T"][:, :, n_mid:, :].permute(0, 2, 1, 3).contiguous()
    sb["_last_w_layout"] = "interleaved"


def init_mac_v6_g16_batch(
    *,
    topo: str = TOPO_NAME,
    raw_genomes: torch.Tensor,
    birth_seeds: list[int],
    port_dim: int = MAX_P,
    action_dim: int = MAX_A,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any]]:
    base_topo = _g16_base_topo(topo)
    k_syn = _g16_k_syn(topo)
    g_dev = raw_genomes.to(device=device, dtype=torch.float32)
    b_size = int(g_dev.shape[0])
    if len(birth_seeds) != b_size:
        raise ValueError(f"Expected {b_size} birth_seeds, got {len(birth_seeds)}")
    p_dim, a_dim = int(port_dim), int(action_dim)
    assert p_dim == MAX_P and a_dim == MAX_A

    dec = v6.decode_v6_genome(g_dev)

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
    uncached_seeds = [sk for sk in uniq_seeds if (topo, p_dim, N_MID, a_dim, sk) not in _G16_GEOM_CACHE]
    for sk in uniq_seeds:
        ckey = (topo, p_dim, N_MID, a_dim, sk)
        if ckey in _G16_GEOM_CACHE:
            _G16_GEOM_CACHE.move_to_end(ckey)

    if uncached_seeds:
        ps_cpu = default_sensory_coords(p_dim, 3, cpu_dev)
        pm_cpu = default_motor_coords(a_dim, 3, cpu_dev)
        if base_topo in ("box768_k8_local", "box768_k32_local"):
            pos_s_1 = ps_cpu[None, :, :].contiguous()
            pos_m_1 = pm_cpu[None, :, :].contiguous()
            for sk in uncached_seeds:
                ckey = (topo, p_dim, N_MID, a_dim, sk)
                accepted = None
                for attempt in range(64):
                    eff_seed = sk if attempt == 0 else (sk + attempt * 1_000_003)
                    g = torch.Generator(device="cpu").manual_seed(eff_seed)
                    pos_mid_1 = torch.rand((1, N_MID, 3), generator=g, dtype=torch.float32)
                    zw_1 = torch.randn((N_TIS, k_syn), generator=g, dtype=torch.float32)
                    syn_nb_1u, syn_d2_1u, syn_u_1u = v6._build_v6_syn_geometry(
                        topo=base_topo,
                        pos_s_u=pos_s_1,
                        pos_mid_u=pos_mid_1,
                        pos_m_u=pos_m_1,
                        port_dim=p_dim,
                        n_mid=N_MID,
                        action_dim=a_dim,
                        long_range_scores_u=None,
                    )
                    syn_nb_1 = syn_nb_1u[0].contiguous()
                    sc_1 = int((syn_nb_1[N_MID:, :] < p_dim).sum().item())
                    gs = v6._compute_graph_stats(syn_nb_1, p_dim, N_MID, a_dim)
                    if sc_1 == 0 and int(gs["s_out_min"]) >= 1 and int(gs["unreachable_pairs"]) == 0:
                        accepted = {
                            "pos_mid": pos_mid_1[0].contiguous(),
                            "zw": zw_1.contiguous(),
                            "syn_nb": syn_nb_1,
                            "syn_d2": syn_d2_1u[0].contiguous(),
                            "syn_u": syn_u_1u[0].contiguous(),
                            "sc": sc_1,
                            "eff_seed": int(eff_seed),
                            "resample_attempts": int(attempt),
                            "gstats": gs,
                        }
                        break
                if accepted is None:
                    raise RuntimeError(f"Failed to sample fully reachable pure-local {k_syn}-NN graph in 64 attempts (seed={sk})")
                _G16_GEOM_CACHE[ckey] = accepted
                _G16_GEOM_CACHE.move_to_end(ckey)
                while len(_G16_GEOM_CACHE) > MAX_G16_GEOM_CACHE:
                    _G16_GEOM_CACHE.popitem(last=False)
        else:
            pos_mid_l, zw_l, sw_l = [], [], []
            for sk in uncached_seeds:
                g = torch.Generator(device="cpu").manual_seed(sk)
                pos_mid_l.append(torch.rand((N_MID, 3), generator=g, dtype=torch.float32))
                zw_l.append(torch.randn((N_TIS, k_syn), generator=g, dtype=torch.float32))
                sw_l.append(torch.rand((N_TIS, N_SRC), generator=g, dtype=torch.float32))
            pos_mid_cpu_u = torch.stack(pos_mid_l, dim=0)
            zw_cpu_u = torch.stack(zw_l, dim=0)
            sw_cpu_u = torch.stack(sw_l, dim=0)

            pos_s_cpu = ps_cpu[None, :, :].expand(len(uncached_seeds), p_dim, 3).contiguous()
            pos_m_cpu = pm_cpu[None, :, :].expand(len(uncached_seeds), a_dim, 3).contiguous()

            syn_nb_cpu, syn_d2_cpu, syn_u_cpu = v6._build_v6_syn_geometry(
                topo="box768_k8_sw",
                pos_s_u=pos_s_cpu,
                pos_mid_u=pos_mid_cpu_u,
                pos_m_u=pos_m_cpu,
                port_dim=p_dim,
                n_mid=N_MID,
                action_dim=a_dim,
                long_range_scores_u=sw_cpu_u,
            )
            for idx_u, sk in enumerate(uncached_seeds):
                ckey = (topo, p_dim, N_MID, a_dim, sk)
                syn_nb_1 = syn_nb_cpu[idx_u].contiguous()
                sc_1 = int((syn_nb_1[N_MID:, :] < p_dim).sum().item())
                assert sc_1 == 0, f"Unexpected S->M shortcut (seed={sk}): {sc_1}"
                gs = v6._compute_graph_stats(syn_nb_1, p_dim, N_MID, a_dim)
                _G16_GEOM_CACHE[ckey] = {
                    "pos_mid": pos_mid_cpu_u[idx_u].contiguous(),
                    "zw": zw_cpu_u[idx_u].contiguous(),
                    "syn_nb": syn_nb_1,
                    "syn_d2": syn_d2_cpu[idx_u].contiguous(),
                    "syn_u": syn_u_cpu[idx_u].contiguous(),
                    "sc": sc_1,
                    "eff_seed": int(sk),
                    "resample_attempts": 0,
                    "gstats": gs,
                }
                _G16_GEOM_CACHE.move_to_end(ckey)
                while len(_G16_GEOM_CACHE) > MAX_G16_GEOM_CACHE:
                    _G16_GEOM_CACHE.popitem(last=False)

    ps_base = default_sensory_coords(p_dim, 3, device)
    pm_base = default_motor_coords(a_dim, 3, device)
    u_len = len(uniq_seeds)
    pos_s_u = ps_base[None, :, :].expand(u_len, p_dim, 3).contiguous()
    pos_m_u = pm_base[None, :, :].expand(u_len, a_dim, 3).contiguous()

    entries = [_G16_GEOM_CACHE[(topo, p_dim, N_MID, a_dim, sk)] for sk in uniq_seeds]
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

    l_syn_t = _expand_node_param(dec["l_syn"], b_size, N_TIS, device, min_val=1e-6)
    k_syn_raw = torch.exp(-syn_d2 / (2.0 * l_syn_t[:, :, None] ** 2))
    k_syn_inv_z = torch.rsqrt((k_syn_raw * k_syn_raw).sum(dim=-1) + 1e-8).contiguous()
    k_syn_hat = k_syn_raw * k_syn_inv_z[:, :, None]

    w_scale_t = _expand_node_param(dec["w_scale"], b_size, N_TIS, device)
    z_std_v = _broadcast_vec(dec["z_init_std"], 0.55, b_size, device).contiguous()
    w_init = (w_scale_t[:, :, None] * torch.tanh(zw_b * z_std_v[:, None, None])).contiguous()
    w_T = w_init.transpose(1, 2).contiguous()
    d_ticks_t = dec["d_ticks"].to(device=device, dtype=torch.int32).reshape(b_size).clamp_min(1).contiguous()

    pb: dict[str, Any] = {
        "topo": topo,
        "k_syn": k_syn,
        "space_dim": 3,
        "port_dim": p_dim,
        "n_mid": N_MID,
        "action_dim": a_dim,
        "n_tis": N_TIS,
        "n_src": N_SRC,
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
        "ce_mat_T": torch.zeros((b_size, k_syn, N_TIS, 2), dtype=torch.float32, device=device),
        "u": torch.zeros((b_size, N_TIS), dtype=torch.float32, device=device),
        "h": torch.zeros((b_size, N_TIS), dtype=torch.float32, device=device),
        "theta": torch.zeros((b_size, N_TIS), dtype=torch.float32, device=device),
        "h_bar": torch.zeros((b_size, N_TIS), dtype=torch.float32, device=device),
        "p": torch.zeros((b_size, N_TIS), dtype=torch.float32, device=device),
        "vel_x": torch.zeros((b_size, N_TIS), dtype=torch.float32, device=device),
        "vel_y": torch.zeros((b_size, N_TIS), dtype=torch.float32, device=device),
        "vel_z": torch.zeros((b_size, N_TIS), dtype=torch.float32, device=device),
        "grid_p": torch.zeros((b_size, MAC_CELLS), dtype=torch.float32, device=device),
        "grid_vx": torch.zeros((b_size, MAC_CELLS), dtype=torch.float32, device=device),
        "grid_vy": torch.zeros((b_size, MAC_CELLS), dtype=torch.float32, device=device),
        "grid_vz": torch.zeros((b_size, MAC_CELLS), dtype=torch.float32, device=device),
        "r_bar": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "reward_sum": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "score_sum": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "dead_cnt": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "act_cnt": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "g_nforce": torch.zeros((b_size, N_TIS, 4), dtype=torch.float32, device=device),
        "g_fc": torch.zeros((b_size, MAC_CELLS, 4), dtype=torch.float32, device=device),
        "g_adv_xy": torch.zeros((b_size, 2, MAC_CELLS), dtype=torch.float32, device=device),
    }
    pack_v6_g16_coalesced_buffers(sb, pb)
    return sb, pb


def sync_v6_g16_W_T_from_L(sb: dict[str, Any], pb: dict[str, Any]) -> None:
    if sb.get("_last_w_layout", "interleaved") == "interleaved":
        w_m = sb["wk_mL"][..., 0].contiguous()
    else:
        w_m = sb["W_mL"].contiguous()
    w_a = sb["W_aL"].permute(0, 2, 1).contiguous()
    sb["W_T"] = torch.cat([w_m, w_a], dim=2).contiguous()
    ce_m = sb["ce_mL"].contiguous()
    ce_a = sb["ce_aL"].permute(0, 2, 1, 3).contiguous()
    sb["ce_mat_T"] = torch.cat([ce_m, ce_a], dim=2).contiguous()


def permute_mac_v6_g16_state_and_params(
    sb: dict[str, Any],
    pb: dict[str, Any],
    *,
    port_perm: torch.Tensor,
    action_perm: torch.Tensor,
) -> tuple[dict[str, Any], dict[str, Any]]:
    sync_v6_g16_W_T_from_L(sb, pb)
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

    pack_v6_g16_coalesced_buffers(sb_p, pb_p)
    return sb_p, pb_p


# ---------------------------------------------------------------------------
# NVRTC CUDA Kernel (16x16x16 Closed Box, Dynamic SMEM, 512 Threads/Blk, 0B Spill)
# ---------------------------------------------------------------------------

def _build_v6_g16_source(block_threads: int = 512, k_syn: int = 8) -> str:
    k_val = int(k_syn)
    if k_val not in (8, 32):
        raise ValueError(f"Unsupported g16 k_syn={k_val}, expected 8 or 32")
    k_shift = 3 if k_val == 8 else 5
    k_mask = k_val - 1
    k_red_init = k_val // 2
    spec_consts = "\n".join(
        [
            v2._format_c_1d(_SPEC16_NP["lam_n"], "c_lam_N"),
            v2._format_c_1d(_SPEC16_NP["lam_d"], "c_lam_D"),
            v2._format_c_1d(_SPEC16_NP["dx_eig"], "c_dx_eig"),
            _format_c_2d(_SPEC16_NP["dct2_odd16"], "c_dct2_odd16"),
            _format_c_2d(_SPEC16_NP["dct2_odd16_t"], "c_dct2_odd16_t"),
            _format_c_2d(_SPEC16_NP["dst1_odd16"], "c_dst1_odd16"),
        ]
    )
    defs = f"""
#define PLASTIC __PLASTIC__
#define COLLECT_DIAG __DIAG__
#define FROZEN_FLUID __FROZEN__
#define BLOCK_THREADS {int(block_threads)}
#define NUM_WARPS (BLOCK_THREADS >> 5)
#define MIN_BLKS 1
#define K_SYN {k_val}
#define K_SHIFT {k_shift}
#define K_MASK {k_mask}
#define K_RED_INIT {k_red_init}
#define MAX_TIS 772
#define MAX_MID 768
#define MAX_SRC 788
#define MAX_P 16
#define MAX_A 4
#define MAC_N 16
#define MAC_CELLS 4096
#define FLD_STRIDE 4096
#define INV_S16 (1.0f / 32767.0f)
#define INV_SQRT2 0.70710678118654752440f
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

__device__ __forceinline__ int mac_idx16(int ix, int iy, int iz) {
    return (ix << 8) | (iy << 4) | iz;
}

__device__ __forceinline__ float get_vx16(const float* sh_vx, int ix, int iy, int iz) {
    if (ix <= 0 || ix >= 16) return 0.0f;
    iy = min(15, max(0, iy));
    iz = min(15, max(0, iz));
    return sh_vx[mac_idx16(ix, iy, iz)];
}

__device__ __forceinline__ float get_vy16(const float* sh_vy, int ix, int iy, int iz) {
    if (iy <= 0 || iy >= 16) return 0.0f;
    ix = min(15, max(0, ix));
    iz = min(15, max(0, iz));
    return sh_vy[mac_idx16(ix, iy, iz)];
}

__device__ __forceinline__ float get_vz16(const float* sh_vz, int ix, int iy, int iz) {
    if (iz <= 0 || iz >= 16) return 0.0f;
    ix = min(15, max(0, ix));
    iy = min(15, max(0, iy));
    return sh_vz[mac_idx16(ix, iy, iz)];
}

__device__ __forceinline__ void dct2_fwd8(float r[8]) {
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

__device__ __forceinline__ void dct2_inv8(float r[8]) {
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

__device__ __forceinline__ void dst1_sym8(float r[8]) {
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

__device__ __forceinline__ void dct2_fwd16(float r[16]) {
    float ev[8], df[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float a = r[i], b = r[15 - i];
        ev[i] = a + b;
        df[i] = a - b;
    }
    dct2_fwd8(ev);
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        r[2 * p] = ev[p] * INV_SQRT2;
        float s = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) s += c_dct2_odd16[p][j] * df[j];
        r[2 * p + 1] = s;
    }
}

__device__ __forceinline__ void dct2_inv16(float r[16]) {
    float ev[8], od[8];
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        ev[p] = r[2 * p] * INV_SQRT2;
        od[p] = r[2 * p + 1];
    }
    dct2_inv8(ev);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float md = 0.0f;
        #pragma unroll
        for (int p = 0; p < 8; ++p) md += c_dct2_odd16_t[i][p] * od[p];
        r[i] = ev[i] + md;
        r[15 - i] = ev[i] - md;
    }
}

__device__ __forceinline__ void dst1_sym16(float r[16]) {
    float ev[8], s[8];
    ev[0] = 0.0f;
    s[0] = r[8];
    #pragma unroll
    for (int k = 1; k < 8; ++k) {
        float a = r[k], b = r[16 - k];
        ev[k] = a - b;
        s[k] = a + b;
    }
    dst1_sym8(ev);
    r[0] = 0.0f;
    #pragma unroll
    for (int p = 1; p < 8; ++p) r[2 * p] = ev[p] * INV_SQRT2;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) acc += c_dst1_odd16[p][k] * s[k];
        r[2 * p + 1] = acc;
    }
}

__device__ __forceinline__ float sample_vx16(const float* sh_vx, float gx, float gy, float gz) {
    float sx = fminf(16.0f, fmaxf(0.0f, gx));
    int i0 = min(15, (int)sx); float tx = sx - (float)i0; int i1 = (i0 + 1) & 15;
    float sy = fminf(15.0f, fmaxf(0.0f, gy));
    int j0 = min(14, (int)sy); float ty = sy - (float)j0; int j1 = j0 + 1;
    float sz = fminf(15.0f, fmaxf(0.0f, gz));
    int k0 = min(14, (int)sz); float tz = sz - (float)k0; int k1 = k0 + 1;
    float wy0 = 1.0f - ty, wz0 = 1.0f - tz;
    int b0 = i0 << 8, b1 = i1 << 8, y0 = j0 << 4, y1 = j1 << 4;
    float v00 = wz0 * sh_vx[b0 | y0 | k0] + tz * sh_vx[b0 | y0 | k1];
    float v01 = wz0 * sh_vx[b0 | y1 | k0] + tz * sh_vx[b0 | y1 | k1];
    float v10 = wz0 * sh_vx[b1 | y0 | k0] + tz * sh_vx[b1 | y0 | k1];
    float v11 = wz0 * sh_vx[b1 | y1 | k0] + tz * sh_vx[b1 | y1 | k1];
    return (1.0f - tx) * (wy0 * v00 + ty * v01) + tx * (wy0 * v10 + ty * v11);
}

__device__ __forceinline__ float sample_vy16(const float* sh_vy, float gx, float gy, float gz) {
    float sx = fminf(15.0f, fmaxf(0.0f, gx));
    int i0 = min(14, (int)sx); float tx = sx - (float)i0; int i1 = i0 + 1;
    float sy = fminf(16.0f, fmaxf(0.0f, gy));
    int j0 = min(15, (int)sy); float ty = sy - (float)j0; int j1 = (j0 + 1) & 15;
    float sz = fminf(15.0f, fmaxf(0.0f, gz));
    int k0 = min(14, (int)sz); float tz = sz - (float)k0; int k1 = k0 + 1;
    float wx0 = 1.0f - tx, wz0 = 1.0f - tz;
    int x0 = i0 << 8, x1 = i1 << 8, y0 = j0 << 4, y1 = j1 << 4;
    float v00 = wz0 * sh_vy[x0 | y0 | k0] + tz * sh_vy[x0 | y0 | k1];
    float v10 = wz0 * sh_vy[x1 | y0 | k0] + tz * sh_vy[x1 | y0 | k1];
    float v01 = wz0 * sh_vy[x0 | y1 | k0] + tz * sh_vy[x0 | y1 | k1];
    float v11 = wz0 * sh_vy[x1 | y1 | k0] + tz * sh_vy[x1 | y1 | k1];
    return (1.0f - ty) * (wx0 * v00 + tx * v10) + ty * (wx0 * v01 + tx * v11);
}

__device__ __forceinline__ float sample_vz16(const float* sh_vz, float gx, float gy, float gz) {
    float sx = fminf(15.0f, fmaxf(0.0f, gx));
    int i0 = min(14, (int)sx); float tx = sx - (float)i0; int i1 = i0 + 1;
    float sy = fminf(15.0f, fmaxf(0.0f, gy));
    int j0 = min(14, (int)sy); float ty = sy - (float)j0; int j1 = j0 + 1;
    float sz = fminf(16.0f, fmaxf(0.0f, gz));
    int k0 = min(15, (int)sz); float tz = sz - (float)k0; int k1 = (k0 + 1) & 15;
    float wx0 = 1.0f - tx, wy0 = 1.0f - ty, wz0 = 1.0f - tz;
    int b00 = (i0 << 8) | (j0 << 4), b01 = (i0 << 8) | (j1 << 4);
    int b10 = (i1 << 8) | (j0 << 4), b11 = (i1 << 8) | (j1 << 4);
    float v00 = wz0 * sh_vz[b00 | k0] + tz * sh_vz[b00 | k1];
    float v01 = wz0 * sh_vz[b01 | k0] + tz * sh_vz[b01 | k1];
    float v10 = wz0 * sh_vz[b10 | k0] + tz * sh_vz[b10 | k1];
    float v11 = wz0 * sh_vz[b11 | k0] + tz * sh_vz[b11 | k1];
    return wx0 * (wy0 * v00 + ty * v01) + tx * (wy0 * v10 + ty * v11);
}

__device__ __forceinline__ void g2p_from_f4_16(
    const float* sh_vx, const float* sh_vy, const float* sh_vz,
    const float4* __restrict__ g2p_f4_u, int g, int n_tis, int tid_tis,
    float &vx_out, float &vy_out, float &vz_out
) {
    float4 d = __ldg(&g2p_f4_u[g * n_tis + tid_tis]);
    int pk = __float_as_int(d.w);
    int i0_c = pk & 15, j0_c = (pk >> 4) & 15, k0_c = (pk >> 8) & 15;
    float tx_c = d.x, ty_c = d.y, tz_c = d.z;
    float wx0_c = 1.0f - tx_c, wy0_c = 1.0f - ty_c, wz0_c = 1.0f - tz_c;
    int y0_c = j0_c << 4, y1_c = (j0_c + 1) << 4;
    {
        int i0_f = (pk >> 12) & 15;
        float tx_f = tx_c + 0.5f - (float)(i0_f - i0_c);
        int b0 = (i0_f & 15) << 8, b1 = ((i0_f + 1) & 15) << 8;
        float v00 = wz0_c * sh_vx[b0 | y0_c | k0_c] + tz_c * sh_vx[b0 | y0_c | (k0_c + 1)];
        float v01 = wz0_c * sh_vx[b0 | y1_c | k0_c] + tz_c * sh_vx[b0 | y1_c | (k0_c + 1)];
        float v10 = wz0_c * sh_vx[b1 | y0_c | k0_c] + tz_c * sh_vx[b1 | y0_c | (k0_c + 1)];
        float v11 = wz0_c * sh_vx[b1 | y1_c | k0_c] + tz_c * sh_vx[b1 | y1_c | (k0_c + 1)];
        vx_out = (1.0f - tx_f) * (wy0_c * v00 + ty_c * v01) + tx_f * (wy0_c * v10 + ty_c * v11);
    }
    {
        int j0_f = (pk >> 16) & 15;
        float ty_f = ty_c + 0.5f - (float)(j0_f - j0_c);
        int x0 = i0_c << 8, x1 = (i0_c + 1) << 8, yf0 = (j0_f & 15) << 4, yf1 = ((j0_f + 1) & 15) << 4;
        float v00 = wz0_c * sh_vy[x0 | yf0 | k0_c] + tz_c * sh_vy[x0 | yf0 | (k0_c + 1)];
        float v10 = wz0_c * sh_vy[x1 | yf0 | k0_c] + tz_c * sh_vy[x1 | yf0 | (k0_c + 1)];
        float v01 = wz0_c * sh_vy[x0 | yf1 | k0_c] + tz_c * sh_vy[x0 | yf1 | (k0_c + 1)];
        float v11 = wz0_c * sh_vy[x1 | yf1 | k0_c] + tz_c * sh_vy[x1 | yf1 | (k0_c + 1)];
        vy_out = (1.0f - ty_f) * (wx0_c * v00 + tx_c * v10) + ty_f * (wx0_c * v01 + tx_c * v11);
    }
    {
        int k0_f = (pk >> 20) & 15;
        float tz_f = tz_c + 0.5f - (float)(k0_f - k0_c);
        float wz0_f = 1.0f - tz_f;
        int kf0 = k0_f & 15, kf1 = (k0_f + 1) & 15;
        int b00 = (i0_c << 8) | y0_c, b01 = (i0_c << 8) | y1_c;
        int b10 = ((i0_c + 1) << 8) | y0_c, b11 = ((i0_c + 1) << 8) | y1_c;
        float v00 = wz0_f * sh_vz[b00 | kf0] + tz_f * sh_vz[b00 | kf1];
        float v01 = wz0_f * sh_vz[b01 | kf0] + tz_f * sh_vz[b01 | kf1];
        float v10 = wz0_f * sh_vz[b10 | kf0] + tz_f * sh_vz[b10 | kf1];
        float v11 = wz0_f * sh_vz[b11 | kf0] + tz_f * sh_vz[b11 | kf1];
        vz_out = wx0_c * (wy0_c * v00 + ty_c * v01) + tx_c * (wy0_c * v10 + ty_c * v11);
    }
}

__device__ __forceinline__ float sample_p_from_pos16(
    const float* sh_p, const float* pos_src_u, int g, int n_src, int p_dim, int tid_tis
) {
    int ps = (g * n_src + p_dim + tid_tis) * 3;
    float sx_c = fminf(15.0f, fmaxf(0.0f, __ldg(&pos_src_u[ps + 0]) * 16.0f - 0.5f));
    float sy_c = fminf(15.0f, fmaxf(0.0f, __ldg(&pos_src_u[ps + 1]) * 16.0f - 0.5f));
    float sz_c = fminf(15.0f, fmaxf(0.0f, __ldg(&pos_src_u[ps + 2]) * 16.0f - 0.5f));
    int i0 = min(14, (int)sx_c); float tx = sx_c - (float)i0; int i1 = i0 + 1;
    int j0 = min(14, (int)sy_c); float ty = sy_c - (float)j0; int j1 = j0 + 1;
    int k0 = min(14, (int)sz_c); float tz = sz_c - (float)k0; int k1 = k0 + 1;
    float wx0 = 1.0f - tx, wy0 = 1.0f - ty, wz0 = 1.0f - tz;
    float v00 = wz0 * sh_p[mac_idx16(i0, j0, k0)] + tz * sh_p[mac_idx16(i0, j0, k1)];
    float v01 = wz0 * sh_p[mac_idx16(i0, j1, k0)] + tz * sh_p[mac_idx16(i0, j1, k1)];
    float v10 = wz0 * sh_p[mac_idx16(i1, j0, k0)] + tz * sh_p[mac_idx16(i1, j0, k1)];
    float v11 = wz0 * sh_p[mac_idx16(i1, j1, k0)] + tz * sh_p[mac_idx16(i1, j1, k1)];
    return wx0 * (wy0 * v00 + ty * v01) + tx * (wy0 * v10 + ty * v11);
}

__device__ __forceinline__ float step_b16_vx(
    int ix, int iy, int iz, float om_nu, float ma16, bool has_push, bool has_drag,
    const float* sh_vx, const float* sh_vy, const float* sh_vz,
    const float4* __restrict__ g_fc_b, float4 fc_c
) {
    int c = mac_idx16(ix, iy, iz), cm = c - 256;
    float ux = sh_vx[c];
    float uy = 0.25f * (get_vy16(sh_vy, ix - 1, iy, iz)     + get_vy16(sh_vy, ix, iy, iz)
                      + get_vy16(sh_vy, ix - 1, iy + 1, iz) + get_vy16(sh_vy, ix, iy + 1, iz));
    float uz = 0.25f * (get_vz16(sh_vz, ix - 1, iy, iz)     + get_vz16(sh_vz, ix, iy, iz)
                      + get_vz16(sh_vz, ix - 1, iy, iz + 1) + get_vz16(sh_vz, ix, iy, iz + 1));
    float avx = sample_vx16(sh_vx, (float)ix - ma16 * ux, (float)iy - ma16 * uy, (float)iz - ma16 * uz);
    float fx = 0.0f, drag = 1.0f;
    if (has_push || has_drag) {
        float4 fc_m = g_fc_b[cm];
        if (has_push) fx = 0.5f * (fc_m.x + fc_c.x);
        if (has_drag) drag = __expf(-0.5f * (fc_m.w + fc_c.w));
    }
    return om_nu * drag * avx + fx;
}

__device__ __forceinline__ float step_b16_vy(
    int ix, int iy, int iz, float om_nu, float ma16, bool has_push, bool has_drag,
    const float* sh_vx, const float* sh_vy, const float* sh_vz,
    const float4* __restrict__ g_fc_b, float4 fc_c
) {
    int c = mac_idx16(ix, iy, iz), cm = c - 16;
    float ux = 0.25f * (get_vx16(sh_vx, ix, iy - 1, iz) + get_vx16(sh_vx, ix + 1, iy - 1, iz)
                      + get_vx16(sh_vx, ix, iy, iz)     + get_vx16(sh_vx, ix + 1, iy, iz));
    float uy = sh_vy[c];
    float uz = 0.25f * (get_vz16(sh_vz, ix, iy - 1, iz)     + get_vz16(sh_vz, ix, iy, iz)
                      + get_vz16(sh_vz, ix, iy - 1, iz + 1) + get_vz16(sh_vz, ix, iy, iz + 1));
    float avy = sample_vy16(sh_vy, (float)ix - ma16 * ux, (float)iy - ma16 * uy, (float)iz - ma16 * uz);
    float fy = 0.0f, drag = 1.0f;
    if (has_push || has_drag) {
        float4 fc_m = g_fc_b[cm];
        if (has_push) fy = 0.5f * (fc_m.y + fc_c.y);
        if (has_drag) drag = __expf(-0.5f * (fc_m.w + fc_c.w));
    }
    return om_nu * drag * avy + fy;
}

__device__ __forceinline__ float step_b16_vz(
    int ix, int iy, int iz, float om_nu, float ma16, bool has_push, bool has_drag,
    const float* sh_vx, const float* sh_vy, const float* sh_vz,
    const float4* __restrict__ g_fc_b, float4 fc_c
) {
    int c = mac_idx16(ix, iy, iz), cm = c - 1;
    float ux = 0.25f * (get_vx16(sh_vx, ix, iy, iz - 1) + get_vx16(sh_vx, ix + 1, iy, iz - 1)
                      + get_vx16(sh_vx, ix, iy, iz)     + get_vx16(sh_vx, ix + 1, iy, iz));
    float uy = 0.25f * (get_vy16(sh_vy, ix, iy, iz - 1) + get_vy16(sh_vy, ix, iy + 1, iz - 1)
                      + get_vy16(sh_vy, ix, iy, iz)     + get_vy16(sh_vy, ix, iy + 1, iz));
    float uz = sh_vz[c];
    float avz = sample_vz16(sh_vz, (float)ix - ma16 * ux, (float)iy - ma16 * uy, (float)iz - ma16 * uz);
    float fz = 0.0f, drag = 1.0f;
    if (has_push || has_drag) {
        float4 fc_m = g_fc_b[cm];
        if (has_push) fz = 0.5f * (fc_m.z + fc_c.z);
        if (has_drag) drag = __expf(-0.5f * (fc_m.w + fc_c.w));
    }
    return om_nu * drag * avz + fz;
}

__device__ __forceinline__ float step_a1_mid_g16(
    int b, int i, int n_mid, int n_tis, int g_ebase, int b_ebase,
    float vx_o, float vy_o, float vz_o,
    float calpha, float vsat2,
    float lam_u, float lam_th, float eta_th, float h_target, float lam_hb,
    float lam_c, float lam_e, float cf_p, float cf_n, float jsat2,
    const float* sh_h,
    const short4* __restrict__ syn_u4_mL,
    const float2* __restrict__ wk_mL,
    float2* __restrict__ ce_mL,
    float* __restrict__ g_u, float* __restrict__ g_theta, float* __restrict__ g_hbar,
    float4* __restrict__ g_nforce
) {
    float a2_sum = 0.0f, syn_raw = 0.0f;
#if !FROZEN_FLUID
    float jx_raw = 0.0f, jy_raw = 0.0f, jz_raw = 0.0f;
#endif
#if PLASTIC && (K_SYN <= 8)
    float eh_r[K_SYN];
#endif
    float sc_v = rsqrtf(vx_o * vx_o + vy_o * vy_o + vz_o * vz_o + vsat2) * (calpha * INV_S16);
    float vhx = vx_o * sc_v, vhy = vy_o * sc_v, vhz = vz_o * sc_v;
    float max_dot = 0.0f;
    if (fabsf(calpha) > 25.0f) {
        max_dot = -1e30f;
#if K_SYN <= 8
        #pragma unroll
#else
        #pragma unroll 4
#endif
        for (int r = 0; r < K_SYN; ++r) {
            short4 u4 = __ldg(&syn_u4_mL[g_ebase + r * n_mid + i]);
            max_dot = fmaxf(max_dot, vhx * (float)u4.x + vhy * (float)u4.y + vhz * (float)u4.z);
        }
    }
#if K_SYN <= 8
    #pragma unroll
#else
    #pragma unroll 4
#endif
    for (int r = 0; r < K_SYN; ++r) {
        int off = r * n_mid + i;
        short4 u4 = __ldg(&syn_u4_mL[g_ebase + off]);
        float2 wk = wk_mL[b_ebase + off];
        float w_val = wk.x, k_val = wk.y;
        float e_r = __expf((vhx * (float)u4.x + vhy * (float)u4.y + vhz * (float)u4.z) - max_dot);
        float eh = e_r * sh_h[(int)u4.w];
#if PLASTIC && (K_SYN <= 8)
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
    int bt = b * n_tis + i;
    float u_i = (1.0f - lam_u) * g_u[bt] + lam_u * (syn_raw * inv_anorm);
    float th_i = g_theta[bt];
    float tu_i = fast_tanhf(u_i + th_i);
    float hp_i = fmaxf(tu_i, 0.0f);
    float hb_i = g_hbar[bt];
    g_u[bt] = u_i;
    g_theta[bt] = (1.0f - lam_th) * th_i + eta_th * (h_target - hp_i);
    g_hbar[bt] = (1.0f - lam_hb) * hb_i + lam_hb * hp_i;

#if PLASTIC
    float s_trace_i = hp_i - hb_i;
    float om_lc = 1.0f - lam_c, sc_q = lam_c * s_trace_i * inv_anorm, om_le = 1.0f - lam_e;
#if K_SYN <= 8
    #pragma unroll
    for (int r = 0; r < K_SYN; ++r) {
        int bi = b_ebase + r * n_mid + i;
        float2 ce = ce_mL[bi];
        float cx = om_lc * ce.x + sc_q * eh_r[r];
        float cy = om_le * ce.y + lam_e * cx;
        ce_mL[bi] = make_float2(cx, cy);
    }
#else
    #pragma unroll 4
    for (int r = 0; r < K_SYN; ++r) {
        int off = r * n_mid + i;
        short4 u4 = __ldg(&syn_u4_mL[g_ebase + off]);
        float e_r = __expf((vhx * (float)u4.x + vhy * (float)u4.y + vhz * (float)u4.z) - max_dot);
        float eh = e_r * sh_h[(int)u4.w];
        int bi = b_ebase + off;
        float2 ce = ce_mL[bi];
        float cx = om_lc * ce.x + sc_q * eh;
        float cy = om_le * ce.y + lam_e * cx;
        ce_mL[bi] = make_float2(cx, cy);
    }
#endif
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
    g_nforce[bt] = make_float4(fx_n, fy_n, fz_n, fd_n);
#endif
    return hp_i;
}

#if PLASTIC
__device__ __forceinline__ void plastic_update_mid_g16(
    int i, int n_mid, int b_ebase,
    float vx, float vy, float vz,
    float dl, float bfpl, float eta_w, float w_scale, float vspl2,
    float2* __restrict__ wk_mL, const float2* __restrict__ ce_mL
#if COLLECT_DIAG
    , float &local_mw
#endif
) {
    float v2 = vx * vx + vy * vy + vz * vz;
    float g_flow = (1.0f - bfpl) + bfpl * (sqrtf(v2) * rsqrtf(v2 + vspl2));
    float ew_eff = eta_w * g_flow;
#if K_SYN <= 8
    #pragma unroll
#else
    #pragma unroll 4
#endif
    for (int r = 0; r < K_SYN; ++r) {
        int bi = b_ebase + r * n_mid + i;
        float cyv = ce_mL[bi].y;
        float d_rew = dl * cyv;
        float exp_g = __expf(-(ew_eff * fabsf(d_rew)));
        float sgn = (d_rew > 0.0f) ? 1.0f : ((d_rew < 0.0f) ? -1.0f : 0.0f);
        float2 wk = wk_mL[bi];
        float w_new = wk.x * exp_g + w_scale * sgn * (1.0f - exp_g);
        wk.x = w_new;
        wk_mL[bi] = wk;
#if COLLECT_DIAG
        local_mw = fmaxf(local_mw, fabsf(w_new));
#endif
    }
}
#endif
"""
    kernel = r"""
extern "C" __global__ void __launch_bounds__(BLOCK_THREADS, MIN_BLKS) mac_v6_768_g16_chunk(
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
    float4* __restrict__ g_nforce,
    float4* __restrict__ g_fc,
    float* __restrict__ g_adv_xy,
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

    extern __shared__ float sh_dyn[];
    #define sh_vx     (sh_dyn)
    #define sh_vy     (sh_dyn + MAC_CELLS)
    #define sh_vz     (sh_dyn + 2 * MAC_CELLS)
    #define sh_p_grid (sh_dyn + 3 * MAC_CELLS)
#if !FROZEN_FLUID
    #define sh_tmp    (sh_dyn + 4 * MAC_CELLS)
#endif

    __shared__ float sh_h[MAX_SRC];
    __shared__ float sh_vel_x[MAX_TIS];
    __shared__ float sh_vel_y[MAX_TIS];
    __shared__ float sh_vel_z[MAX_TIS];
    __shared__ float sh_hp_next[MAX_TIS];
    __shared__ float sh_io_q[MAX_P + MAX_A];
    __shared__ float sh_mu[MAX_A];
    __shared__ float sh_mth[MAX_A];
    __shared__ float sh_mhb[MAX_A];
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
    __shared__ float sh_cio_sp, sh_cio_sn, sh_cio_mp, sh_cio_mn;
    __shared__ float sh_r_bar, sh_delta, sh_r_sum, sh_score_sum;
    __shared__ int sh_dead_sum, sh_act_sum, sh_g, sh_g_ebase, sh_b_ebase, sh_ww, sh_dticks;
    __shared__ int sh_has_push, sh_has_drag;

#if COLLECT_DIAG
    __shared__ float sh_wred[NUM_WARPS];
    __shared__ float sh_wred2[NUM_WARPS];
    __shared__ float sh_wmax[NUM_WARPS];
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

    for (int i = tid; i < n_tis; i += BLOCK_THREADS) {
        int bt = b * n_tis + i;
        sh_vel_x[i] = g_vel_x[bt];
        sh_vel_y[i] = g_vel_y[bt];
        sh_vel_z[i] = g_vel_z[bt];
        sh_h[p_dim + i] = g_h[bt];
    }
    if (tid < a_dim * K_SYN) {
        int ai = b * (a_dim * K_SYN) + tid;
        sh_mw[tid] = W_aL[ai];
#if PLASTIC
        float2 ce = ce_aL[ai];
        sh_mcx[tid] = ce.x; sh_mcy[tid] = ce.y;
#endif
        if ((tid & K_MASK) == 0) {
            int am_i = tid >> K_SHIFT, ni = n_mid + am_i, bt = b * n_tis + ni;
            sh_mu[am_i] = g_u[bt];
            sh_mth[am_i] = g_theta[bt];
            sh_mhb[am_i] = g_hbar[bt];
        }
    }

    for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
        int bg = b * MAC_CELLS + c;
        int ix = c >> 8, iy = (c >> 4) & 15, iz = c & 15;
        sh_p_grid[c] = g_grid_p[bg];
        sh_vx[c] = (ix >= 1) ? g_grid_vx[bg] : 0.0f;
        sh_vy[c] = (iy >= 1) ? g_grid_vy[bg] : 0.0f;
        sh_vz[c] = (iz >= 1) ? g_grid_vz[bg] : 0.0f;
    }
    __syncthreads();

    bool has_push = (sh_has_push != 0);
    bool has_drag = (sh_has_drag != 0);
    int g0_c = sh_g, g_eb_c = sh_g_ebase, b_eb_c = sh_b_ebase;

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
            #pragma unroll 1
            for (int i = tid; i < n_mid; i += BLOCK_THREADS) {
                sh_hp_next[i] = step_a1_mid_g16(
                    b, i, n_mid, n_tis, g_eb_c, b_eb_c,
                    sh_vel_x[i], sh_vel_y[i], sh_vel_z[i],
                    sh_calpha, sh_vsat2, sh_lam_u, sh_lam_th, sh_eta_th, sh_h_target, sh_lam_hb,
                    sh_lam_c, sh_lam_e, sh_cfpos, sh_cfneg, sh_jsat2,
                    sh_h, syn_u4_mL, wk_mL, ce_mL, g_u, g_theta, g_hbar, g_nforce
                );
            }

            if (tid < a_dim * K_SYN) {
                int am_i = tid >> K_SHIFT, l8 = tid & K_MASK, ni = n_mid + am_i;
                float vx_m = sh_vel_x[ni], vy_m = sh_vel_y[ni], vz_m = sh_vel_z[ni];
                float sc_m = rsqrtf(vx_m * vx_m + vy_m * vy_m + vz_m * vz_m + sh_vsat2) * (sh_calpha * INV_S16);
                short4 u4 = __ldg(&syn_u4_aL[g0_c * (a_dim * K_SYN) + tid]);
                float ks = __ldg(&k_syn_aL[b * (a_dim * K_SYN) + tid]);
                float dot_a = (vx_m * (float)u4.x + vy_m * (float)u4.y + vz_m * (float)u4.z) * sc_m;
                float md = dot_a;
                #pragma unroll
                for (int ow = K_RED_INIT; ow > 0; ow >>= 1) md = fmaxf(md, __shfl_xor_sync(0xffffffffu, md, ow));
                float e_r = __expf(dot_a - md);
                float eh = e_r * sh_h[(int)u4.w];
                float ke = ks * e_r;
                float a2m = ke * ke;
                float srm = ks * sh_mw[tid] * eh;
                #pragma unroll
                for (int ow = K_RED_INIT; ow > 0; ow >>= 1) {
                    a2m += __shfl_xor_sync(0xffffffffu, a2m, ow);
                    srm += __shfl_xor_sync(0xffffffffu, srm, ow);
                }
                float inv_m = rsqrtf(fmaxf(a2m, 1e-12f));
                float um = (1.0f - sh_lam_u) * sh_mu[am_i] + sh_lam_u * (srm * inv_m);
                float thm = sh_mth[am_i], uem = um + thm, tum = fast_tanhf(uem);
                float hpm = fmaxf(tum, 0.0f), hbm = sh_mhb[am_i];
                if (l8 == 0) {
                    sh_mu[am_i] = um;
                    sh_mth[am_i] = (1.0f - sh_lam_th) * thm + sh_eta_th * (sh_h_target - hpm);
                    sh_mhb[am_i] = (1.0f - sh_lam_hb) * hbm + sh_lam_hb * hpm;
                    sh_u_eff_m[am_i] = uem;
                    sh_hp_next[ni] = hpm;
#if !FROZEN_FLUID
                    float hnm = fmaxf(-tum, 0.0f);
                    sh_io_q[p_dim + am_i] = sh_cio_mp * hpm + sh_cio_mn * hnm;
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

            for (int i = tid; i < n_tis; i += BLOCK_THREADS) sh_h[p_dim + i] = sh_hp_next[i];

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
            // 1) Zero-atomic Mid-only P2G CSR over 4096 cells -> g_fc_b[c] (skip L2 writes if !push && !drag)
            if (has_push || has_drag) {
                float4* g_fc_b = g_fc + b * MAC_CELLS;
                int off_base = g0_c * (MAC_CELLS + 1);
                int csr_base = g0_c * 6144;
                for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
                    int e0 = (int)__ldg(&p2g_csr_off_u[off_base + c]);
                    int e1 = (int)__ldg(&p2g_csr_off_u[off_base + c + 1]);
                    float sx = 0.0f, sy = 0.0f, sz = 0.0f, sd = 0.0f;
                    for (int e = e0; e < e1; ++e) {
                        int nid = (int)__ldg(&p2g_csr_n_u[csr_base + e]);
                        float w = __ldg(&p2g_csr_w_u[csr_base + e]);
                        float4 nf = g_nforce[b * n_tis + nid];
                        if (has_push) { sx += w * nf.x; sy += w * nf.y; sz += w * nf.z; }
                        if (has_drag) { sd += w * nf.w; }
                    }
                    g_fc_b[c] = make_float4(sx, sy, sz, sd);
                }
            }
            __syncthreads();

            // 2) 100%-Coalesced Step B across c = 0..4095 -> g_advx_b, g_advy_b, sh_tmp, sh_p_grid (+ S/M io_qp)
            {
                const float4* g_fc_b = g_fc + b * MAC_CELLS;
                float* g_advx_b = g_adv_xy + (b * 2) * MAC_CELLS;
                float* g_advy_b = g_adv_xy + (b * 2 + 1) * MAC_CELLS;
                float om_nu = 1.0f - sh_nu, ma16 = sh_ma * 16.0f, om_gp = 1.0f - sh_gp;
                int io_base = g0_c * MAC_CELLS;
                for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
                    int ix = c >> 8, iy = (c >> 4) & 15, iz = c & 15;
                    float4 fc_c = (has_push || has_drag) ? g_fc_b[c] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    g_advx_b[c] = (ix >= 1) ? step_b16_vx(ix, iy, iz, om_nu, ma16, has_push, has_drag, sh_vx, sh_vy, sh_vz, g_fc_b, fc_c) : 0.0f;
                    g_advy_b[c] = (iy >= 1) ? step_b16_vy(ix, iy, iz, om_nu, ma16, has_push, has_drag, sh_vx, sh_vy, sh_vz, g_fc_b, fc_c) : 0.0f;
                    sh_tmp[c]   = (iz >= 1) ? step_b16_vz(ix, iy, iz, om_nu, ma16, has_push, has_drag, sh_vx, sh_vy, sh_vz, g_fc_b, fc_c) : 0.0f;
                    signed char pid = __ldg(&io_cell_port_u[io_base + c]);
                    float qp = (pid >= 0) ? (__ldg(&io_cell_w_u[io_base + c]) * sh_io_q[(int)pid]) : 0.0f;
                    sh_p_grid[c] = om_gp * sh_p_grid[c] + qp;
                }
            }
            __syncthreads();

            // 2b) z_fwd (float4 coalesced reads -> sh_vx, sh_vy, sh_vz, sh_p_grid in place)
            {
                const float* g_advx_b = g_adv_xy + (b * 2) * MAC_CELLS;
                const float* g_advy_b = g_adv_xy + (b * 2 + 1) * MAC_CELLS;
                for (int id = tid; id < 1024; id += BLOCK_THREADS) {
                    int f = id >> 8, line = id & 255, ix = line >> 4, iy = line & 15, base = line << 4;
                    const float* src = (f == 0) ? g_advx_b : ((f == 1) ? g_advy_b : ((f == 2) ? sh_tmp : sh_p_grid));
                    float* dst       = (f == 0) ? sh_vx    : ((f == 1) ? sh_vy    : ((f == 2) ? sh_vz  : sh_p_grid));
                    if ((f == 0 && ix == 0) || (f == 1 && iy == 0)) {
                        float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        *reinterpret_cast<float4*>(dst + base)      = z4;
                        *reinterpret_cast<float4*>(dst + base + 4)  = z4;
                        *reinterpret_cast<float4*>(dst + base + 8)  = z4;
                        *reinterpret_cast<float4*>(dst + base + 12) = z4;
                    } else {
                        float4 v0 = *reinterpret_cast<const float4*>(src + base);
                        float4 v1 = *reinterpret_cast<const float4*>(src + base + 4);
                        float4 v2 = *reinterpret_cast<const float4*>(src + base + 8);
                        float4 v3 = *reinterpret_cast<const float4*>(src + base + 12);
                        float r[16] = {
                            v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w,
                            v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w
                        };
                        if (f == 2) { r[0] = 0.0f; dst1_sym16(r); } else { dct2_fwd16(r); }
                        *reinterpret_cast<float4*>(dst + base)      = make_float4(r[0],  r[1],  r[2],  r[3]);
                        *reinterpret_cast<float4*>(dst + base + 4)  = make_float4(r[4],  r[5],  r[6],  r[7]);
                        *reinterpret_cast<float4*>(dst + base + 8)  = make_float4(r[8],  r[9],  r[10], r[11]);
                        *reinterpret_cast<float4*>(dst + base + 12) = make_float4(r[12], r[13], r[14], r[15]);
                    }
                }
            }
            __syncthreads();

            // 3) y_fwd
            for (int id = tid; id < 1024; id += BLOCK_THREADS) {
                int f = id >> 8, line = id & 255, ix = line >> 4, iz = line & 15;
                float* ptr = ((f == 0) ? sh_vx : ((f == 1) ? sh_vy : ((f == 2) ? sh_vz : sh_p_grid))) + ((ix << 8) | iz);
                if ((f == 0 && ix == 0) || (f == 2 && iz == 0)) {
                    #pragma unroll
                    for (int t = 0; t < 16; ++t) ptr[t << 4] = 0.0f;
                } else {
                    float r[16];
                    #pragma unroll
                    for (int t = 0; t < 16; ++t) r[t] = ptr[t << 4];
                    if (f == 1) { r[0] = 0.0f; dst1_sym16(r); } else { dct2_fwd16(r); }
                    #pragma unroll
                    for (int t = 0; t < 16; ++t) ptr[t << 4] = r[t];
                }
            }
            __syncthreads();

            // 4) Fused x_fwd + visc + warp-shuffle div/Helmholtz/grad + x_inv
            #pragma unroll 1
            for (int id = tid; id < 1024; id += BLOCK_THREADS) {
                int line = id >> 2, f = id & 3, ky = line >> 4, kz = line & 15;
                float* ptr = ((f == 0) ? sh_vx : ((f == 1) ? sh_vy : ((f == 2) ? sh_vz : sh_p_grid))) + line;
                float r[16];
                #pragma unroll
                for (int t = 0; t < 16; ++t) r[t] = ptr[t << 8];
                float mv = sh_mv, p_dc = 0.0f;
                if (f == 0) {
                    r[0] = 0.0f; dst1_sym16(r);
                    float lyz = c_lam_N[ky] + c_lam_N[kz];
                    #pragma unroll
                    for (int m = 1; m < 16; ++m) r[m] = __fdividef(r[m], 1.0f + mv * (c_lam_D[m - 1] + lyz));
                } else if (f == 1) {
                    if (ky == 0) {
                        #pragma unroll
                        for (int m = 0; m < 16; ++m) r[m] = 0.0f;
                    } else {
                        dct2_fwd16(r); float lyz = c_lam_D[ky - 1] + c_lam_N[kz];
                        #pragma unroll
                        for (int m = 0; m < 16; ++m) r[m] = __fdividef(r[m], 1.0f + mv * (c_lam_N[m] + lyz));
                    }
                } else if (f == 2) {
                    if (kz == 0) {
                        #pragma unroll
                        for (int m = 0; m < 16; ++m) r[m] = 0.0f;
                    } else {
                        dct2_fwd16(r); float lyz = c_lam_N[ky] + c_lam_D[kz - 1];
                        #pragma unroll
                        for (int m = 0; m < 16; ++m) r[m] = __fdividef(r[m], 1.0f + mv * (c_lam_N[m] + lyz));
                    }
                } else { dct2_fwd16(r); p_dc = r[0]; }

                int lane4_base = tid & 28;
                float cs = sh_cs, gsc = (cs <= 1.0f) ? cs : 1.0f;
                float inv_cs = (cs <= 1.0f) ? 1.0f : __fdividef(1.0f, cs);
                float lnyz = c_lam_N[ky] + c_lam_N[kz];
                float dy_vy = (ky >= 1) ? c_dx_eig[ky - 1] : 0.0f;
                float dz_vz = (kz >= 1) ? c_dx_eig[kz - 1] : 0.0f;
                #pragma unroll
                for (int m = 0; m < 16; ++m) {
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
                if (f == 0) dst1_sym16(r);
                else if (f == 1) { if (ky != 0) dct2_inv16(r); }
                else if (f == 2) { if (kz != 0) dct2_inv16(r); }
                else dct2_inv16(r);
                #pragma unroll
                for (int t = 0; t < 16; ++t) ptr[t << 8] = r[t];
            }
            __syncthreads();

            // 5) y_inv
            for (int id = tid; id < 1024; id += BLOCK_THREADS) {
                int f = id >> 8, line = id & 255, ix = line >> 4, iz = line & 15;
                float* ptr = ((f == 0) ? sh_vx : ((f == 1) ? sh_vy : ((f == 2) ? sh_vz : sh_p_grid))) + ((ix << 8) | iz);
                if ((f == 0 && ix == 0) || (f == 2 && iz == 0)) {
                    #pragma unroll
                    for (int t = 0; t < 16; ++t) ptr[t << 4] = 0.0f;
                } else {
                    float r[16];
                    #pragma unroll
                    for (int t = 0; t < 16; ++t) r[t] = ptr[t << 4];
                    if (f == 1) { r[0] = 0.0f; dst1_sym16(r); r[0] = 0.0f; } else { dct2_inv16(r); }
                    #pragma unroll
                    for (int t = 0; t < 16; ++t) ptr[t << 4] = r[t];
                }
            }
            __syncthreads();

            // 6) z_inv + trial commit at tau == sh_dticks - 1
            for (int id = tid; id < 1024; id += BLOCK_THREADS) {
                int f = id >> 8, line = id & 255, ix = line >> 4, iy = line & 15, base = line << 4;
                float* ptr = ((f == 0) ? sh_vx : ((f == 1) ? sh_vy : ((f == 2) ? sh_vz : sh_p_grid))) + base;
                if ((f == 0 && ix == 0) || (f == 1 && iy == 0)) {
                    float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    *reinterpret_cast<float4*>(ptr)      = z4;
                    *reinterpret_cast<float4*>(ptr + 4)  = z4;
                    *reinterpret_cast<float4*>(ptr + 8)  = z4;
                    *reinterpret_cast<float4*>(ptr + 12) = z4;
                } else {
                    float4 v0 = *reinterpret_cast<const float4*>(ptr);
                    float4 v1 = *reinterpret_cast<const float4*>(ptr + 4);
                    float4 v2 = *reinterpret_cast<const float4*>(ptr + 8);
                    float4 v3 = *reinterpret_cast<const float4*>(ptr + 12);
                    float r[16] = {
                        v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w,
                        v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w
                    };
                    if (f == 2) { r[0] = 0.0f; dst1_sym16(r); r[0] = 0.0f; } else { dct2_inv16(r); }
                    *reinterpret_cast<float4*>(ptr)      = make_float4(r[0],  r[1],  r[2],  r[3]);
                    *reinterpret_cast<float4*>(ptr + 4)  = make_float4(r[4],  r[5],  r[6],  r[7]);
                    *reinterpret_cast<float4*>(ptr + 8)  = make_float4(r[8],  r[9],  r[10], r[11]);
                    *reinterpret_cast<float4*>(ptr + 12) = make_float4(r[12], r[13], r[14], r[15]);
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

            // 7) Precomputed zero-branch G2P sampling
#if COLLECT_DIAG
            float dvx = 0.0f, dvn = 0.0f;
#endif
            for (int i = tid; i < n_tis; i += BLOCK_THREADS) {
                float vxn, vyn, vzn;
                g2p_from_f4_16(sh_vx, sh_vy, sh_vz, g2p_f4_u, g0_c, n_tis, i, vxn, vyn, vzn);
                sh_vel_x[i] = vxn; sh_vel_y[i] = vyn; sh_vel_z[i] = vzn;
#if COLLECT_DIAG
                dvx += vxn; dvn += sqrtf(vxn * vxn + vyn * vyn + vzn * vzn);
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
                for (int w = 0; w < NUM_WARPS; ++w) { svx += sh_wred[w]; svn += sh_wred2[w]; }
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
#if COLLECT_DIAG
                    float local_mw = 0.0f;
#endif
                    float p_bfpl = sh_bfpl, p_ew = sh_eta_w, p_ws = sh_w_scale, vspl2 = sh_vsatpl2;
                    #pragma unroll 1
                    for (int i = tid; i < n_mid; i += BLOCK_THREADS) {
                        plastic_update_mid_g16(
                            i, n_mid, b_eb_c, sh_vel_x[i], sh_vel_y[i], sh_vel_z[i],
                            dl, p_bfpl, p_ew, p_ws, vspl2, wk_mL, ce_mL
#if COLLECT_DIAG
                            , local_mw
#endif
                        );
                    }
                    if (tid < a_dim * K_SYN) {
                        int ni = n_mid + (tid >> K_SHIFT);
                        float vx_m = sh_vel_x[ni], vy_m = sh_vel_y[ni], vz_m = sh_vel_z[ni];
                        float v2 = vx_m * vx_m + vy_m * vy_m + vz_m * vz_m;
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
                        float mw = sh_max_w_blk;
                        for (int w = 0; w < NUM_WARPS; ++w) mw = fmaxf(mw, sh_wmax[w]);
                        sh_max_w_blk = mw;
                    }
#endif
                }
            }
#endif
        }
    }

    // Write back final state at chunk end
    for (int i = tid; i < n_tis; i += BLOCK_THREADS) {
        int bt = b * n_tis + i;
        g_h[bt] = sh_h[p_dim + i];
        g_p[bt] = sample_p_from_pos16(sh_p_grid, pos_src_u, g0_c, n_src, p_dim, i);
        g_vel_x[bt] = sh_vel_x[i];
        g_vel_y[bt] = sh_vel_y[i];
        g_vel_z[bt] = sh_vel_z[i];
    }
    if (tid < a_dim * K_SYN) {
        int ai = b * (a_dim * K_SYN) + tid;
#if PLASTIC
        W_aL[ai] = sh_mw[tid];
        ce_aL[ai] = make_float2(sh_mcx[tid], sh_mcy[tid]);
#endif
        if ((tid & K_MASK) == 0) {
            int am_i = tid >> K_SHIFT, ni = n_mid + am_i, bt = b * n_tis + ni;
            g_u[bt] = sh_mu[am_i];
            g_theta[bt] = sh_mth[am_i];
            g_hbar[bt] = sh_mhb[am_i];
        }
    }
    for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
        int bg = b * MAC_CELLS + c, ix = c >> 8, iy = (c >> 4) & 15, iz = c & 15;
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
    return spec_consts + "\n" + defs + "\n" + helpers + "\n" + kernel


def _get_v6_g16_kernel(
    *,
    k_syn: int = 8,
    plastic: bool,
    collect_diag: bool,
    frozen_fluid: bool,
    device: torch.device,
) -> tuple[ctypes.CDLL, ctypes.c_void_p, dict[str, Any]]:
    dev_idx = 0 if device.index is None else int(device.index)
    props = torch.cuda.get_device_properties(dev_idx)
    maj, min_ = int(props.major), int(props.minor)
    ks_val = int(k_syn)
    pl, dg, fr = int(bool(plastic)), int(bool(collect_diag)), int(bool(frozen_fluid))
    key = (maj, min_, ks_val, pl, dg, fr)

    nvrtc, nvcuda, nvrtc_name = _init_nvrtc()
    nvcuda.cuFuncSetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    nvcuda.cuFuncSetAttribute.restype = ctypes.c_int
    nvcuda.cuFuncGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_void_p]
    nvcuda.cuFuncGetAttribute.restype = ctypes.c_int
    nvcuda.cuOccupancyMaxActiveBlocksPerMultiprocessor.argtypes = [
        ctypes.POINTER(ctypes.c_int), ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t
    ]
    nvcuda.cuOccupancyMaxActiveBlocksPerMultiprocessor.restype = ctypes.c_int

    if key in _G16_KERNEL_CACHE:
        _, fn, attrs = _G16_KERNEL_CACHE[key]
        return nvcuda, fn, attrs

    cuda_ver = str(torch.version.cuda or "unknown")
    cache_dir = Path(tempfile.gettempdir()) / "agi_nvrtc_cache"
    dyn_smem_bytes = (4 if frozen_fluid else 5) * MAC_CELLS * 4
    max_optin = int(props.shared_memory_per_block_optin)

    mod = fn = attrs = None
    for bt_try in (512, 256):
        src_t = _build_v6_g16_source(bt_try, k_syn=ks_val)
        src = (
            src_t.replace("__PLASTIC__", str(pl))
            .replace("__DIAG__", str(dg))
            .replace("__FROZEN__", str(fr))
        )
        digest = hashlib.sha256(
            f"ns_mac_v6_g16|{nvrtc_name}|{cuda_ver}|sm_{maj}{min_}|k={ks_val}|bt={bt_try}|pl={pl}|dg={dg}|fr={fr}|{src}".encode("utf-8")
        ).hexdigest()[:32]
        raw_bytes: bytes | None = None
        for ext in (".cubin", ".ptx"):
            cpath = cache_dir / f"ns_mac_v6_g16_{digest}{ext}"
            if cpath.is_file():
                raw_bytes = cpath.read_bytes()
                break

        if not raw_bytes:
            prog = ctypes.c_void_p()
            assert nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode("utf-8"), b"ns_mac_v6_g16.cu", 0, None, None) == 0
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
                assert nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode("utf-8"), b"ns_mac_v6_g16.cu", 0, None, None) == 0
                opts_p = (ctypes.c_char_p * 1)(f"--gpu-architecture=compute_{maj}{min_}".encode("utf-8"))
                if nvrtc.nvrtcCompileProgram(prog, 1, opts_p) != 0:
                    lsz = ctypes.c_size_t()
                    nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(lsz))
                    lbuf = ctypes.create_string_buffer(max(1, lsz.value))
                    nvrtc.nvrtcGetProgramLog(prog, ctypes.cast(lbuf, ctypes.c_void_p))
                    nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
                    raise RuntimeError(f"NVRTC compile failed for V6_g16:\n{lbuf.value.decode('utf-8', errors='replace')}")
                sz = ctypes.c_size_t()
                assert nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(sz)) == 0
                buf = ctypes.create_string_buffer(sz.value)
                assert nvrtc.nvrtcGetPTX(prog, ctypes.cast(buf, ctypes.c_void_p)) == 0
                raw_bytes = buf.raw
            nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
            cache_dir.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(prefix=f".tmp_nsmv6g16_{digest}_", dir=str(cache_dir))
            with os.fdopen(fd, "wb") as f:
                f.write(raw_bytes)
            os.replace(tmp_name, cache_dir / f"ns_mac_v6_g16_{digest}{ext}")

        img = ctypes.create_string_buffer(raw_bytes, len(raw_bytes))
        mod, fn = ctypes.c_void_p(), ctypes.c_void_p()
        assert nvcuda.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(img, ctypes.c_void_p)) == 0
        assert nvcuda.cuModuleGetFunction(ctypes.byref(fn), mod, b"mac_v6_768_g16_chunk") == 0

        shm, loc, regs = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        assert nvcuda.cuFuncGetAttribute(ctypes.byref(shm), 1, fn) == 0
        assert nvcuda.cuFuncGetAttribute(ctypes.byref(loc), 3, fn) == 0
        assert nvcuda.cuFuncGetAttribute(ctypes.byref(regs), 4, fn) == 0
        assert nvcuda.cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, dyn_smem_bytes) == 0
        assert nvcuda.cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100) == 0
        blks_sm = ctypes.c_int()
        assert nvcuda.cuOccupancyMaxActiveBlocksPerMultiprocessor(
            ctypes.byref(blks_sm), fn, bt_try, ctypes.c_size_t(dyn_smem_bytes)
        ) == 0

        total_shm = int(shm.value) + dyn_smem_bytes
        attrs = {
            "static_shm_bytes": int(shm.value),
            "dyn_smem_bytes": int(dyn_smem_bytes),
            "shared_bytes": int(total_shm),
            "local_spill_bytes": int(loc.value),
            "num_regs": int(regs.value),
            "block_threads": int(bt_try),
            "active_blks_per_sm": int(blks_sm.value),
        }
        if total_shm <= max_optin and attrs["local_spill_bytes"] == 0 and attrs["active_blks_per_sm"] >= 1:
            break

    assert mod is not None and fn is not None and attrs is not None
    assert attrs["shared_bytes"] <= max_optin, f"G16 total smem {attrs['shared_bytes']} > optin {max_optin}: {attrs}"
    assert attrs["local_spill_bytes"] == 0, f"Register spill in V6_g16 (pl={pl}, dg={dg}, fr={fr}): {attrs}"
    assert attrs["active_blks_per_sm"] >= 1, f"Zero active blocks/SM in V6_g16: {attrs}"
    _G16_KERNEL_CACHE[key] = (mod, fn, attrs)
    return nvcuda, fn, attrs


@torch.no_grad()
def run_mac_v6_g16_rollout_cuda(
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
) -> dict[str, Any]:
    dev = state_bufs["h"].device
    b_unit = int(obs_unit.shape[1])
    k_syn = int(param_bufs.get("k_syn", K_SYN))
    collect_diag = (diag_acc is not None) or (diag_max_w is not None)
    nvcuda, fn, attrs = _get_v6_g16_kernel(
        k_syn=k_syn, plastic=plastic, collect_diag=collect_diag, frozen_fluid=frozen_fluid, device=dev
    )
    assert state_bufs.get("_last_w_layout", "interleaved") == "interleaved"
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

    stream = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
    eff_chunk = max(1, min(int(chunk_trials), int(k_end) - int(k_start)))
    for ks in range(int(k_start), int(k_end), eff_chunk):
        ke = min(int(k_end), ks + eff_chunk)
        c_args: list[Any] = [
            ctypes.c_int(ks),
            ctypes.c_int(ke),
            ctypes.c_int(b_size),
            ctypes.c_int(N_MID),
            ctypes.c_int(N_TIS),
            ctypes.c_int(N_SRC),
            ctypes.c_int(MAX_P),
            ctypes.c_int(MAX_A),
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
            ctypes.c_void_p(param_bufs["p2g_csr_off_u"].data_ptr()),
            ctypes.c_void_p(param_bufs["p2g_csr_n_u"].data_ptr()),
            ctypes.c_void_p(param_bufs["p2g_csr_w_u"].data_ptr()),
            ctypes.c_void_p(param_bufs["g2p_f4_u"].data_ptr()),
            ctypes.c_void_p(state_bufs["g_nforce"].data_ptr()),
            ctypes.c_void_p(state_bufs["g_fc"].data_ptr()),
            ctypes.c_void_p(state_bufs["g_adv_xy"].data_ptr()),
            ctypes.c_void_p(param_bufs["c_io_s_pos_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["c_io_s_neg_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["c_io_m_pos_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["c_io_m_neg_b"].data_ptr()),
            ctypes.c_void_p(io_port_c.data_ptr()),
            ctypes.c_void_p(io_w_c.data_ptr()),
        ]
        kparams = (ctypes.c_void_p * len(c_args))(*(ctypes.addressof(a) for a in c_args))
        rc = nvcuda.cuLaunchKernel(
            fn, b_size, 1, 1, block_threads, 1, 1, ctypes.c_uint(dyn_smem_bytes), stream, kparams, None
        )
        assert rc == 0, f"cuLaunchKernel failed with code {rc} (V6_g16)"
    return attrs


# ---------------------------------------------------------------------------
# Pure-FP32 16x16x16 PyTorch Reference (parity + sign checks)
# ---------------------------------------------------------------------------

def _torch_sample_box16_face(
    field: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    z: torch.Tensor,
    axis: str,
) -> torch.Tensor:
    b = field.shape[0]
    b_idx = torch.arange(b, device=field.device)[:, None]

    def _clamped_center(coord: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s = torch.clamp(coord * 16.0 - 0.5, 0.0, 15.0)
        i0 = torch.clamp(torch.floor(s).to(torch.long), 0, 14)
        return i0, i0 + 1, s - i0.to(torch.float32)

    def _clamped_face(coord: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s = torch.clamp(coord * 16.0, 0.0, 16.0)
        i0 = torch.clamp(torch.floor(s).to(torch.long), 0, 15)
        return i0, i0 + 1, s - i0.to(torch.float32)

    if axis == "x":
        i0, i1, tx = _clamped_face(x)
        j0, j1, ty = _clamped_center(y)
        k0, k1, tz = _clamped_center(z)
        zx = torch.zeros((b, 1, 16, 16), dtype=field.dtype, device=field.device)
        pad = torch.cat([zx, field[:, 1:, :, :], zx], dim=1)
    elif axis == "y":
        i0, i1, tx = _clamped_center(x)
        j0, j1, ty = _clamped_face(y)
        k0, k1, tz = _clamped_center(z)
        zy = torch.zeros((b, 16, 1, 16), dtype=field.dtype, device=field.device)
        pad = torch.cat([zy, field[:, :, 1:, :], zy], dim=2)
    elif axis == "z":
        i0, i1, tx = _clamped_center(x)
        j0, j1, ty = _clamped_center(y)
        k0, k1, tz = _clamped_face(z)
        zz = torch.zeros((b, 16, 16, 1), dtype=field.dtype, device=field.device)
        pad = torch.cat([zz, field[:, :, :, 1:], zz], dim=3)
    else:
        raise ValueError(f"Unknown axis {axis!r}")

    wx0, wy0, wz0 = 1.0 - tx, 1.0 - ty, 1.0 - tz
    v00 = wz0 * pad[b_idx, i0, j0, k0] + tz * pad[b_idx, i0, j0, k1]
    v01 = wz0 * pad[b_idx, i0, j1, k0] + tz * pad[b_idx, i0, j1, k1]
    v10 = wz0 * pad[b_idx, i1, j0, k0] + tz * pad[b_idx, i1, j0, k1]
    v11 = wz0 * pad[b_idx, i1, j1, k0] + tz * pad[b_idx, i1, j1, k1]
    return wx0 * (wy0 * v00 + ty * v01) + tx * (wy0 * v10 + ty * v11)


def mac_v6_g16_step_torch(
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
    q_dct2 = torch.from_numpy(_SPEC16_NP["q_dct2"]).to(dev)
    q_dst1 = torch.from_numpy(_SPEC16_NP["q_dst1"]).to(dev)
    lam_n = torch.from_numpy(_SPEC16_NP["lam_n"]).to(dev)
    lam_d = torch.from_numpy(_SPEC16_NP["lam_d"]).to(dev)
    dx_eig = torch.from_numpy(_SPEC16_NP["dx_eig"]).to(dev)

    dx = 1.0 / 16.0
    gx = torch.arange(16, dtype=torch.float32, device=dev)
    xc_3d = ((gx + 0.5) * dx)[:, None, None].expand(16, 16, 16).reshape(1, MAC_CELLS)
    yc_3d = ((gx + 0.5) * dx)[None, :, None].expand(16, 16, 16).reshape(1, MAC_CELLS)
    zc_3d = ((gx + 0.5) * dx)[None, None, :].expand(16, 16, 16).reshape(1, MAC_CELLS)
    xf_3d = (gx * dx)[:, None, None].expand(16, 16, 16).reshape(1, MAC_CELLS)
    yf_3d = (gx * dx)[None, :, None].expand(16, 16, 16).reshape(1, MAC_CELLS)
    zf_3d = (gx * dx)[None, None, :].expand(16, 16, 16).reshape(1, MAC_CELLS)

    ma = mu_adv[:, None]
    om_nu = (1.0 - nu)[:, None, None, None]

    vx_pad = torch.cat([vx, torch.zeros((b, 1, 16, 16), dtype=vx.dtype, device=dev)], dim=1)
    vy_pad = torch.cat([vy, torch.zeros((b, 16, 1, 16), dtype=vy.dtype, device=dev)], dim=2)
    vz_pad = torch.cat([vz, torch.zeros((b, 16, 16, 1), dtype=vz.dtype, device=dev)], dim=3)

    uy_at_x = 0.25 * (vy_pad[:, :-1, :-1, :] + vy_pad[:, 1:, :-1, :] + vy_pad[:, :-1, 1:, :] + vy_pad[:, 1:, 1:, :])
    uz_at_x = 0.25 * (vz_pad[:, :-1, :, :-1] + vz_pad[:, 1:, :, :-1] + vz_pad[:, :-1, :, 1:] + vz_pad[:, 1:, :, 1:])
    n_sl = 15 * 16 * 16  # 3840
    adv_vx_int = _torch_sample_box16_face(
        vx,
        torch.clamp(xf_3d[:, 256:] - ma * vx[:, 1:].reshape(b, n_sl), 0.0, 1.0),
        torch.clamp(yc_3d[:, 256:] - ma * uy_at_x.reshape(b, n_sl), 0.0, 1.0),
        torch.clamp(zc_3d[:, 256:] - ma * uz_at_x.reshape(b, n_sl), 0.0, 1.0),
        "x",
    ).reshape(b, 15, 16, 16)
    adv_vx = torch.cat(
        [
            torch.zeros((b, 1, 16, 16), dtype=vx.dtype, device=dev),
            om_nu * torch.exp(-0.5 * (fc_d[:, :-1] + fc_d[:, 1:])) * adv_vx_int + 0.5 * (fc_x[:, :-1] + fc_x[:, 1:]),
        ],
        dim=1,
    )

    ux_at_y = 0.25 * (vx_pad[:, :-1, :-1, :] + vx_pad[:, 1:, :-1, :] + vx_pad[:, :-1, 1:, :] + vx_pad[:, 1:, 1:, :])
    uz_at_y = 0.25 * (vz_pad[:, :, :-1, :-1] + vz_pad[:, :, 1:, :-1] + vz_pad[:, :, :-1, 1:] + vz_pad[:, :, 1:, 1:])
    adv_vy_int = _torch_sample_box16_face(
        vy,
        torch.clamp(xc_3d.reshape(1, 16, 16, 16)[:, :, 1:, :].reshape(1, n_sl) - ma * ux_at_y.reshape(b, n_sl), 0.0, 1.0),
        torch.clamp(yf_3d.reshape(1, 16, 16, 16)[:, :, 1:, :].reshape(1, n_sl) - ma * vy[:, :, 1:].reshape(b, n_sl), 0.0, 1.0),
        torch.clamp(zc_3d.reshape(1, 16, 16, 16)[:, :, 1:, :].reshape(1, n_sl) - ma * uz_at_y.reshape(b, n_sl), 0.0, 1.0),
        "y",
    ).reshape(b, 16, 15, 16)
    adv_vy = torch.cat(
        [
            torch.zeros((b, 16, 1, 16), dtype=vy.dtype, device=dev),
            om_nu * torch.exp(-0.5 * (fc_d[:, :, :-1] + fc_d[:, :, 1:])) * adv_vy_int + 0.5 * (fc_y[:, :, :-1] + fc_y[:, :, 1:]),
        ],
        dim=2,
    )

    ux_at_z = 0.25 * (vx_pad[:, :-1, :, :-1] + vx_pad[:, 1:, :, :-1] + vx_pad[:, :-1, :, 1:] + vx_pad[:, 1:, :, 1:])
    uy_at_z = 0.25 * (vy_pad[:, :, :-1, :-1] + vy_pad[:, :, 1:, :-1] + vy_pad[:, :, :-1, 1:] + vy_pad[:, :, 1:, 1:])
    adv_vz_int = _torch_sample_box16_face(
        vz,
        torch.clamp(xc_3d.reshape(1, 16, 16, 16)[:, :, :, 1:].reshape(1, n_sl) - ma * ux_at_z.reshape(b, n_sl), 0.0, 1.0),
        torch.clamp(yc_3d.reshape(1, 16, 16, 16)[:, :, :, 1:].reshape(1, n_sl) - ma * uy_at_z.reshape(b, n_sl), 0.0, 1.0),
        torch.clamp(zf_3d.reshape(1, 16, 16, 16)[:, :, :, 1:].reshape(1, n_sl) - ma * vz[:, :, :, 1:].reshape(b, n_sl), 0.0, 1.0),
        "z",
    ).reshape(b, 16, 16, 15)
    adv_vz = torch.cat(
        [
            torch.zeros((b, 16, 16, 1), dtype=vz.dtype, device=dev),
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
    is_dc = torch.zeros((1, 16, 16, 16), dtype=torch.bool, device=dev)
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

    z_x = torch.zeros((b, 1, 16, 16), dtype=vx.dtype, device=dev)
    z_y = torch.zeros((b, 16, 1, 16), dtype=vy.dtype, device=dev)
    z_z = torch.zeros((b, 16, 16, 1), dtype=vz.dtype, device=dev)
    vx_new = torch.cat([z_x, torch.einsum("mi,nj,pk,bmnp->bijk", q_dst1, q_dct2, q_dct2, vx_hn)], dim=1)
    vy_new = torch.cat([z_y, torch.einsum("mi,nj,pk,bmnp->bijk", q_dct2, q_dst1, q_dct2, vy_hn)], dim=2)
    vz_new = torch.cat([z_z, torch.einsum("mi,nj,pk,bmnp->bijk", q_dct2, q_dct2, q_dst1, vz_hn)], dim=3)
    p_hat_out = torch.where(is_sm, q_hat, torch.where(is_dc, p_dc[:, None, None, None], q_hat * inv_cs))
    p_new = torch.einsum("mi,nj,pk,bmnp->bijk", q_dct2, q_dct2, q_dct2, p_hat_out)
    return p_new, vx_new, vy_new, vz_new


@torch.no_grad()
def run_mac_v6_g16_rollout_torch(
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

    sync_v6_g16_W_T_from_L(state_bufs, param_bufs)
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
            (i0_p << 8) | (j0_p << 4) | k0_p,
            (i0_p << 8) | (j0_p << 4) | k1_p,
            (i0_p << 8) | (j1_p << 4) | k0_p,
            (i0_p << 8) | (j1_p << 4) | k1_p,
            (i1_p << 8) | (j0_p << 4) | k0_p,
            (i1_p << 8) | (j0_p << 4) | k1_p,
            (i1_p << 8) | (j1_p << 4) | k0_p,
            (i1_p << 8) | (j1_p << 4) | k1_p,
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

    grid_p = state_bufs["grid_p"].reshape(b_size, 16, 16, 16).clone()
    grid_vx = state_bufs["grid_vx"].reshape(b_size, 16, 16, 16).clone()
    grid_vy = state_bufs["grid_vy"].reshape(b_size, 16, 16, 16).clone()
    grid_vz = state_bufs["grid_vz"].reshape(b_size, 16, 16, 16).clone()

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

    px_c = torch.clamp(px_t, 0.03125, 0.96875)
    py_c = torch.clamp(py_t, 0.03125, 0.96875)
    pz_c = torch.clamp(pz_t, 0.03125, 0.96875)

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
                io_q = torch.cat([q_s, q_m], dim=1)
                q_port_flat = torch.where(io_port_b >= 0, io_w_b * io_q.gather(1, safe_io_pid), 0.0)

                p_n, vx_n, vy_n, vz_n = mac_v6_g16_step_torch(
                    p_grid=grid_p, vx=grid_vx, vy=grid_vy, vz=grid_vz,
                    fc_x=fc_x.reshape(b_size, 16, 16, 16),
                    fc_y=fc_y.reshape(b_size, 16, 16, 16),
                    fc_z=fc_z.reshape(b_size, 16, 16, 16),
                    fc_d=fc_d.reshape(b_size, 16, 16, 16),
                    q_port_grid=q_port_flat.reshape(b_size, 16, 16, 16),
                    nu=nu, gamma_p=gamma_p, c_s=c_s, mu_visc=mu_visc, mu_adv=mu_adv,
                )
                grid_p = torch.where(act4, p_n, grid_p)
                grid_vx = torch.where(act4, vx_n, grid_vx)
                grid_vy = torch.where(act4, vy_n, grid_vy)
                grid_vz = torch.where(act4, vz_n, grid_vz)

            vel_new = torch.stack(
                [
                    _torch_sample_box16_face(grid_vx, px_c, py_t, pz_t, "x"),
                    _torch_sample_box16_face(grid_vy, px_t, py_c, pz_t, "y"),
                    _torch_sample_box16_face(grid_vz, px_t, py_t, pz_c, "z"),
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
    pack_v6_g16_coalesced_buffers(state_bufs, param_bufs)
    state_bufs["u"].copy_(u)
    state_bufs["h"].copy_(h)
    state_bufs["theta"].copy_(theta)
    state_bufs["h_bar"].copy_(h_bar)
    state_bufs["p"].copy_(_torch_sample_box16_p(grid_p, px_t, py_t, pz_t))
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


def _torch_sample_box16_p(field: torch.Tensor, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    b = field.shape[0]
    b_idx = torch.arange(b, device=field.device)[:, None]
    sx = torch.clamp(x * 16.0 - 0.5, 0.0, 15.0)
    sy = torch.clamp(y * 16.0 - 0.5, 0.0, 15.0)
    sz = torch.clamp(z * 16.0 - 0.5, 0.0, 15.0)
    i0 = torch.clamp(torch.floor(sx).to(torch.long), 0, 14); tx = sx - i0.to(torch.float32); i1 = i0 + 1
    j0 = torch.clamp(torch.floor(sy).to(torch.long), 0, 14); ty = sy - j0.to(torch.float32); j1 = j0 + 1
    k0 = torch.clamp(torch.floor(sz).to(torch.long), 0, 14); tz = sz - k0.to(torch.float32); k1 = k0 + 1
    wx0, wy0, wz0 = 1.0 - tx, 1.0 - ty, 1.0 - tz
    v00 = wz0 * field[b_idx, i0, j0, k0] + tz * field[b_idx, i0, j0, k1]
    v01 = wz0 * field[b_idx, i0, j1, k0] + tz * field[b_idx, i0, j1, k1]
    v10 = wz0 * field[b_idx, i1, j0, k0] + tz * field[b_idx, i1, j0, k1]
    v11 = wz0 * field[b_idx, i1, j1, k0] + tz * field[b_idx, i1, j1, k1]
    return wx0 * (wy0 * v00 + ty * v01) + tx * (wy0 * v10 + ty * v11)


# ---------------------------------------------------------------------------
# 16^3 Vorticity/Energy, Preflight, Throughput Bench, SHADE Training & Eval
# ---------------------------------------------------------------------------

def _compute_box16_vorticity_and_energy(
    gvx: torch.Tensor,  # (..., 16, 16, 16)
    gvy: torch.Tensor,
    gvz: torch.Tensor,
) -> tuple[float, float, float, float, float]:
    """Return `(vx_efrac, vy_efrac, vz_efrac, div_rms, curl_rms)` for closed-box 16^3 MAC grid."""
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

    div_g = (
        (gvx_p[..., 1:, :, :] - gvx_p[..., :-1, :, :])
        + (gvy_p[..., :, 1:, :] - gvy_p[..., :, :-1, :])
        + (gvz_p[..., :, :, 1:] - gvz_p[..., :, :, :-1])
    ) * 16.0
    div_rms = float(div_g.pow(2).mean().sqrt().item())

    # Central-difference vorticity on interior 14x14x14 centers (dx = 1/16 => 1/(2*dx) = 8.0)
    dw_dy = (uz_c[..., 1:-1, 2:, 1:-1] - uz_c[..., 1:-1, :-2, 1:-1]) * 8.0
    dv_dz = (uy_c[..., 1:-1, 1:-1, 2:] - uy_c[..., 1:-1, 1:-1, :-2]) * 8.0
    du_dz = (ux_c[..., 1:-1, 1:-1, 2:] - ux_c[..., 1:-1, 1:-1, :-2]) * 8.0
    dw_dx = (uz_c[..., 2:, 1:-1, 1:-1] - uz_c[..., :-2, 1:-1, 1:-1]) * 8.0
    dv_dx = (uy_c[..., 2:, 1:-1, 1:-1] - uy_c[..., :-2, 1:-1, 1:-1]) * 8.0
    du_dy = (ux_c[..., 1:-1, 2:, 1:-1] - ux_c[..., 1:-1, :-2, 1:-1]) * 8.0
    cx = dw_dy - dv_dz
    cy = du_dz - dw_dx
    cz = dv_dx - du_dy
    curl_rms = float((cx * cx + cy * cy + cz * cz).mean().sqrt().item())
    return ex / etot, ey / etot, ez / etot, div_rms, curl_rms


def measure_live_box16_flow(
    *,
    topo: str = TOPO_NAME,
    world_tag: str = "mirror_s_long",
    genome: torch.Tensor,
    device: torch.device,
) -> dict[str, Any]:
    s_par = v6.build_v6_stream(world_tag, [101, 202, 303, 404], split="dev", era_len=1200, device=device)
    b_seeds = [5111, 5112, 5113, 5114]
    raw_live = genome.to(torch.float32)[None, :].repeat(4, 1)
    sb_l, pb_l = init_mac_v6_g16_batch(topo=topo, raw_genomes=raw_live, birth_seeds=b_seeds, port_dim=16, action_dim=4, device=device)
    vxs, vys, vzs, vels, vx_t_means = [], [], [], [], []
    for k_t in range(20):
        run_mac_v6_g16_rollout_cuda(
            b_size=4, k_start=k_t, k_end=k_t + 1, plastic=True, omit_sensory=False,
            r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
            obs_unit=s_par.obs_unit[:20], tgt_unit=s_par.target_unit[:20], rdy_unit=s_par.ready_unit[:20],
            score_mask=None, shuffled_rewards=None, state_bufs=sb_l, param_bufs=pb_l, chunk_trials=1,
        )
        gvx = sb_l["grid_vx"].reshape(4, 16, 16, 16)
        vxs.append(gvx.clone())
        vys.append(sb_l["grid_vy"].reshape(4, 16, 16, 16).clone())
        vzs.append(sb_l["grid_vz"].reshape(4, 16, 16, 16).clone())
        vels.append(torch.stack([sb_l["vel_x"], sb_l["vel_y"], sb_l["vel_z"]], dim=-1).clone())
        vx_t_means.append(float(gvx[:, 1:, :, :].mean().item()))

    vx_ef, vy_ef, vz_ef, div_r, curl_r = _compute_box16_vorticity_and_energy(
        torch.stack(vxs, 0), torch.stack(vys, 0), torch.stack(vzs, 0)
    )
    sp_div = v4._compute_spatial_dir_diversity(torch.stack(vels, 0))
    vn_l = torch.sqrt(sb_l["vel_x"] ** 2 + sb_l["vel_y"] ** 2 + sb_l["vel_z"] ** 2)
    pos_x_l = pb_l["pos_src_u"][pb_l["geom_id_b"].long(), 16:, 0]
    vn_front = float(vn_l[pos_x_l < 0.25].mean().item())
    vn_mid = float(vn_l[(pos_x_l >= 0.35) & (pos_x_l <= 0.65)].mean().item())
    vn_mot = float(vn_l[:, N_MID:].mean().item())
    vx_arr = np.array(vx_t_means, dtype=np.float64)
    vx_m = float(vx_arr.mean())
    vx_sd = float(vx_arr.std())
    cv_vx = vx_sd / (abs(vx_m) + 1e-6)

    obs_sil = torch.zeros((40, 4, 16), dtype=torch.float32, device=device)
    tgt_sil = s_par.target_unit[:40, :4].contiguous()
    rdy_sil = torch.zeros((40, 4), dtype=torch.uint8, device=device)
    run_mac_v6_g16_rollout_cuda(
        b_size=4, k_start=0, k_end=40, plastic=False, omit_sensory=True,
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


def eval_v6_g16_candidates(
    *,
    topo: str = TOPO_NAME,
    cand_vecs: torch.Tensor,
    birth_seeds_reps: list[int],
    stream_dev: Any,
    score_mask: torch.Tensor,
    chunk_trials: int,
    max_d_ticks: int,
    device: torch.device,
) -> torch.Tensor:
    n_dev = int(stream_dev.b_unit)
    n_reps = len(birth_seeds_reps)
    c_tot = int(cand_vecs.shape[0])
    scores = torch.full((c_tot,), -1e6, dtype=torch.float32)

    dec = v6.decode_v6_genome(cand_vecs)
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
    max_cands_launch = max(1, (512 if _g16_k_syn(topo) >= 32 else 1024) // w_per_cand)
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
        sb, pb = init_mac_v6_g16_batch(
            topo=topo, raw_genomes=batched_g, birth_seeds=b_seeds_flat,
            port_dim=int(stream_dev.port_dim), action_dim=int(stream_dev.action_dim), device=device,
        )
        run_mac_v6_g16_rollout_cuda(
            b_size=b_tot, k_start=0, k_end=k_total, plastic=True, omit_sensory=False,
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


def preflight_verify_g16(
    device: torch.device,
    *,
    topo: str = TOPO_NAME,
    world_tag: str = "mirror_s_long",
    bench_gen: bool = True,
) -> dict[str, Any]:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    base_topo = _g16_base_topo(topo)
    k_syn = _g16_k_syn(topo)
    print(f"\n=== PREFLIGHT V6 G16 ({topo} [{world_tag}] 768/K={k_syn}/16^3, GPU={torch.cuda.get_device_name(0)}) ===", flush=True)

    var_attrs: dict[str, Any] = {}
    for pl_k, dg_k, fr_k in ((True, False, False), (True, False, True), (True, True, False), (False, False, False), (False, True, False)):
        _, _, ka = _get_v6_g16_kernel(k_syn=k_syn, plastic=pl_k, collect_diag=dg_k, frozen_fluid=fr_k, device=device)
        tag = f"pl{int(pl_k)}_dg{int(dg_k)}_fr{int(fr_k)}"
        var_attrs[tag] = ka
        print(
            f"  kernel g16_{tag}: bt={ka['block_threads']}, regs={ka['num_regs']}, shm={ka['shared_bytes']}B "
            f"(static={ka['static_shm_bytes']}+dyn={ka['dyn_smem_bytes']}), spill={ka['local_spill_bytes']}B, blks/SM={ka['active_blks_per_sm']}",
            flush=True,
        )

    s_par = v6.build_v6_stream(world_tag, [101, 202, 303, 404], split="dev", era_len=1200, device=device)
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

    def _make_regime(ca_list, cfn_list, io_tuples):
        base = v6.make_v6_init_center(base_topo)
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
        sb_c, pb_c = init_mac_v6_g16_batch(topo=topo, raw_genomes=raw_r, birth_seeds=b_seeds, port_dim=16, action_dim=4, device=device)
        sb_t, pb_t = init_mac_v6_g16_batch(topo=topo, raw_genomes=raw_r, birth_seeds=b_seeds, port_dim=16, action_dim=4, device=device)
        rw_c = torch.zeros((k_par, b_par), dtype=torch.float32, device=device)
        cm_c = torch.zeros((k_par, b_par), dtype=torch.bool, device=device)
        ht_c = torch.zeros((k_par, b_par), dtype=torch.bool, device=device)
        rw_t, cm_t, ht_t = torch.zeros_like(rw_c), torch.zeros_like(cm_c), torch.zeros_like(ht_c)
        da_c = torch.zeros((b_par, 2), dtype=torch.float32, device=device)
        da_t = torch.zeros_like(da_c)
        dmw_c = torch.zeros((b_par,), dtype=torch.float32, device=device)
        dmw_t = torch.zeros_like(dmw_c)

        run_mac_v6_g16_rollout_cuda(
            b_size=b_par, k_start=0, k_end=k_par, plastic=True, omit_sensory=False,
            r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
            obs_unit=obs_par, tgt_unit=tgt_par, rdy_unit=rdy_par, score_mask=mask_par,
            shuffled_rewards=None, state_bufs=sb_c, param_bufs=pb_c,
            rec_rew=rw_c, rec_cm=cm_c, rec_ht=ht_c, diag_acc=da_c, diag_max_w=dmw_c, chunk_trials=8,
        )
        run_mac_v6_g16_rollout_torch(
            b_size=b_par, k_start=0, k_end=k_par, plastic=True, omit_sensory=False,
            r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
            obs_unit=obs_par, tgt_unit=tgt_par, rdy_unit=rdy_par, score_mask=mask_par,
            shuffled_rewards=None, state_bufs=sb_t, param_bufs=pb_t,
            rec_rew=rw_t, rec_cm=cm_t, rec_ht=ht_t, diag_acc=da_t, diag_max_w=dmw_t, quantize_u_s16=True,
        )
        sync_v6_g16_W_T_from_L(sb_c, pb_c)
        s_hit = int((ht_c ^ ht_t).sum().item())
        s_w = float((sb_c["W_T"] - sb_t["W_T"]).abs().max().item())
        s_vel = max(float((sb_c[vk] - sb_t[vk]).abs().max().item()) for vk in ("vel_x", "vel_y", "vel_z"))
        s_gp = float((sb_c["grid_p"] - sb_t["grid_p"]).abs().max().item())
        s_gv = max(float((sb_c[gk] - sb_t[gk]).abs().max().item()) for gk in ("grid_vx", "grid_vy", "grid_vz"))
        s_sc = float((sb_c["score_sum"] - sb_t["score_sum"]).abs().max().item())
        s_da = float((da_c - da_t).abs().max().item())
        s_dw = float((dmw_c - dmw_t).abs().max().item())

        vx3 = sb_c["grid_vx"].reshape(b_par, 16, 16, 16)
        vy3 = sb_c["grid_vy"].reshape(b_par, 16, 16, 16)
        vz3 = sb_c["grid_vz"].reshape(b_par, 16, 16, 16)
        w_zero = max(
            float(vx3[:, 0, :, :].abs().max().item()),
            float(vy3[:, :, 0, :].abs().max().item()),
            float(vz3[:, :, :, 0].abs().max().item()),
        )
        w_tol = 2.5e-4 if rtag == "mixed" else 5e-5
        assert s_hit == 0 and s_w < w_tol and s_vel < 5e-5 and s_gp < 5e-5 and s_gv < 5e-5 and s_sc < 1e-5 and s_da < 5e-4 and s_dw < 5e-5 and w_zero == 0.0, (
            rtag, s_hit, s_w, s_vel, s_gp, s_gv, s_sc, s_da, s_dw, w_zero
        )
        parity_out[rtag] = {"hit": s_hit, "w": s_w, "vel": s_vel, "gp": s_gp, "gv": s_gv, "wall_zero": w_zero}
        print(f"  parity [{rtag:7s}]: hit={s_hit}, w={s_w:.2e}, vel={s_vel:.2e}, gp={s_gp:.2e}, gv={s_gv:.2e}, wall0={w_zero:.1e} PASS", flush=True)

    g_entries = [_G16_GEOM_CACHE[(topo, 16, N_MID, 4, sk)] for sk in b_seeds]
    d_all = np.concatenate([np.sqrt(e["syn_d2"].numpy().ravel()) for e in g_entries])
    hops_med = [int(e["gstats"]["sm_hops_med"]) for e in g_entries]
    hops_min = [int(e["gstats"]["sm_hops_min"]) for e in g_entries]
    hops_max = [int(e["gstats"]["sm_hops_max"]) for e in g_entries]
    unreach_sum = sum(int(e["gstats"]["unreachable_pairs"]) for e in g_entries)
    sout_min = min(int(e["gstats"]["s_out_min"]) for e in g_entries)
    resamp_max = max(int(e["resample_attempts"]) for e in g_entries)
    assert unreach_sum == 0 and sout_min >= 1, (unreach_sum, sout_min)
    print(
        f"  topology [{topo}]: hops min={min(hops_min)} med={np.median(hops_med):.1f} max={max(hops_max)} | "
        f"s_out_min={sout_min} unreach={unreach_sum} resamples_max={resamp_max} | "
        f"edge d_med={np.median(d_all):.4f} d_p90={np.quantile(d_all, 0.9):.4f} d_max={d_all.max():.4f} PASS",
        flush=True,
    )

    # Dual (S + M) Permutation Equivariance
    rng = torch.Generator(device="cpu").manual_seed(20261207)
    raw_eq = _make_regime([1.5, -1.5, 2.2, 0.8], [-1.0, 1.2, -0.6, -1.4], io_mix)
    pp = torch.randperm(16, generator=rng).to(device)
    ap = torch.randperm(4, generator=rng).to(device)
    inv_ap = torch.argsort(ap)
    sb_a, pb_a = init_mac_v6_g16_batch(topo=topo, raw_genomes=raw_eq, birth_seeds=b_seeds, port_dim=16, action_dim=4, device=device)
    sb_b, pb_b = permute_mac_v6_g16_state_and_params(sb_a, pb_a, port_perm=pp, action_perm=ap)
    rh_a = torch.zeros((k_par, b_par), dtype=torch.bool, device=device)
    rh_b = torch.zeros_like(rh_a)
    run_mac_v6_g16_rollout_cuda(
        b_size=b_par, k_start=0, k_end=k_par, plastic=True, omit_sensory=False,
        r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
        obs_unit=obs_par, tgt_unit=tgt_par, rdy_unit=rdy_par, score_mask=mask_par, shuffled_rewards=None,
        state_bufs=sb_a, param_bufs=pb_a, rec_ht=rh_a, chunk_trials=8,
    )
    run_mac_v6_g16_rollout_cuda(
        b_size=b_par, k_start=0, k_end=k_par, plastic=True, omit_sensory=False,
        r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
        obs_unit=obs_par[:, :, pp].contiguous(), tgt_unit=inv_ap[tgt_par.long()].to(torch.int32).contiguous(),
        rdy_unit=rdy_par, score_mask=mask_par, shuffled_rewards=None,
        state_bufs=sb_b, param_bufs=pb_b, rec_ht=rh_b, chunk_trials=8,
    )
    sync_v6_g16_W_T_from_L(sb_a, pb_a)
    sync_v6_g16_W_T_from_L(sb_b, pb_b)
    tis_p = torch.cat([torch.arange(N_MID, dtype=torch.long, device=device), N_MID + ap], dim=0)
    dp_hit = int((rh_a ^ rh_b).sum().item())
    dp_w = float((sb_a["W_T"][:, :, tis_p] - sb_b["W_T"]).abs().max().item())
    dp_vel = max(float((sb_a[vk][:, tis_p] - sb_b[vk]).abs().max().item()) for vk in ("vel_x", "vel_y", "vel_z"))
    dp_g = max(float((sb_a[gk] - sb_b[gk]).abs().max().item()) for gk in ("grid_p", "grid_vx", "grid_vy", "grid_vz", "score_sum"))
    assert dp_hit == 0 and dp_w < 5e-5 and dp_vel < 5e-5 and dp_g < 5e-5, (dp_hit, dp_w, dp_vel, dp_g)
    print(f"  dual_perm (S+M): hit={dp_hit}, w={dp_w:.2e}, vel={dp_vel:.2e}, grid={dp_g:.2e} PASS", flush=True)

    # Zero-Forcing Null Check
    raw_zero = v6.make_v6_init_center(base_topo)[None, :].repeat(b_par, 1)
    for zi in (18, 19, 25, 26, 27, 28):
        raw_zero[:, zi] = 0.0
    sb_z, pb_z = init_mac_v6_g16_batch(topo=topo, raw_genomes=raw_zero, birth_seeds=b_seeds, port_dim=16, action_dim=4, device=device)
    run_mac_v6_g16_rollout_cuda(
        b_size=b_par, k_start=0, k_end=k_par, plastic=True, omit_sensory=False,
        r_hit=s_par.r_hit, r_miss=s_par.r_miss, r_off=s_par.r_off,
        obs_unit=obs_par, tgt_unit=tgt_par, rdy_unit=rdy_par, score_mask=mask_par, shuffled_rewards=None,
        state_bufs=sb_z, param_bufs=pb_z, chunk_trials=8,
    )
    z_max = max(float(sb_z[k].abs().max().item()) for k in ("grid_p", "grid_vx", "grid_vy", "grid_vz", "vel_x", "vel_y", "vel_z"))
    assert z_max == 0.0, f"Zero-forcing leaked non-zero fluid (g16): {z_max}"
    print(f"  zero_forcing_null: max(|grid, vel|) = {z_max:.1e} PASS", flush=True)

    # Live 3D flow + silent drain
    c0 = v6.make_v6_init_center(base_topo)
    flow_live = measure_live_box16_flow(topo=topo, world_tag=world_tag, genome=c0, device=device)
    assert flow_live["v_front"] > 1e-4 and flow_live["v_mid"] > 1e-4 and flow_live["v_mot"] > 1e-4
    assert math.isfinite(flow_live["drain_max_h"]) and math.isfinite(flow_live["drain_max_v"]) and math.isfinite(flow_live["drain_max_p"])
    print(
        f"  untrained live 16^3 box: v(front/mid/mot)=({flow_live['v_front']:.4f}/{flow_live['v_mid']:.4f}/{flow_live['v_mot']:.4f}), "
        f"vx_mean={flow_live['vx_mean']:+.4f} (cv_t={flow_live['cv_vx']:.3f}), E(x/y/z)=({flow_live['ex']:.3f}/{flow_live['ey']:.3f}/{flow_live['ez']:.3f}), "
        f"sp_div={flow_live['sp_dir_div']:.4f}, curl={flow_live['curl_rms']:.4f}\n"
        f"    40-tick silent: max_h={flow_live['drain_max_h']:.4e}, max_v={flow_live['drain_max_v']:.4e}, max_p={flow_live['drain_max_p']:.4e} PASS",
        flush=True,
    )

    sec_per_gen_est = None
    if bench_gen:
        # 1 full gen throughput check at pop=96, offspring=96 (192x4=768 rollouts, 1200 trials, era_len=1200)
        rng_b = torch.Generator(device="cpu").manual_seed(4242)
        pop_b = c0[None, :] + 0.45 * torch.randn((192, V6_DIM), generator=rng_b, dtype=torch.float32)
        pop_b[0].copy_(c0)
        st_b = v6.build_v6_stream(world_tag, dynamic_dev_seeds(0, 1, 4), split="dev", era_len=1200, device=device)
        sm_b = v2.build_late_score_mask(st_b.total_ticks, st_b.world_ref.era_bounds, device=device)
        for c_tr in (1200, 3600) if sys.platform != "win32" else (1200,):
            torch.cuda.synchronize(device)
            tb0 = time.perf_counter()
            _ = eval_v6_g16_candidates(
                topo=topo, cand_vecs=pop_b, birth_seeds_reps=[6117], stream_dev=st_b, score_mask=sm_b,
                chunk_trials=c_tr, max_d_ticks=96, device=device,
            )
            torch.cuda.synchronize(device)
            sec_per_gen_est = round(time.perf_counter() - tb0, 2)
            print(f"  bench 1-gen (pop=96+96, chunk={c_tr}): {sec_per_gen_est:.2f}s/gen (est 160 gens = {sec_per_gen_est*160/60.0:.1f} min)", flush=True)

    return {"variants": var_attrs, "parity": parity_out, "live_flow": flow_live, "sec_per_gen": sec_per_gen_est}


def train_v6_g16_shade(
    *,
    topo: str = TOPO_NAME,
    world_tag: str = "mirror_s_long",
    train_seed: int,
    evo_gens: int = 160,
    n_pop: int = 96,
    n_dev: int = 4,
    chunk_trials: int = 1200,
    max_d_ticks: int = 96,
    era_len: int = 1200,
    device: torch.device,
    state_out: Path | None = None,
    log_every: int = 10,
) -> tuple[torch.Tensor, dict[str, Any]]:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    k_syn = _g16_k_syn(topo)
    center_init = v6.make_v6_init_center(_g16_base_topo(topo))
    rng = torch.Generator(device="cpu").manual_seed(31_000 + int(train_seed) * 131 + 17)
    t_start = time.perf_counter()

    pop = center_init[None, :] + 0.45 * torch.randn((n_pop, V6_DIM), generator=rng, dtype=torch.float32)
    pop[0].copy_(center_init)
    phenos = v6.v6_genome_to_phenotype_vec(pop)

    val_stream = v6.build_v6_stream(world_tag, VAL_DEV_SEEDS, split="dev", era_len=era_len, device=device)
    score_mask = v2.build_late_score_mask(val_stream.total_ticks, val_stream.world_ref.era_bounds, device=device)

    w_seeds_0 = dynamic_dev_seeds(train_seed, 0, n_dev)
    stream_0 = v6.build_v6_stream(world_tag, w_seeds_0, split="dev", era_len=era_len, device=device)
    scores = eval_v6_g16_candidates(
        topo=topo, cand_vecs=pop, birth_seeds_reps=[6_000 + int(train_seed) * 100],
        stream_dev=stream_0, score_mask=score_mask,
        chunk_trials=chunk_trials, max_d_ticks=max_d_ticks, device=device,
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

    compat_thresh = 1.25 * math.sqrt(float(V6_DIM) / 20.0)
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
            and st.get("topo") == topo
            and st.get("world_tag", "mirror_s_long") == world_tag
            and int(st.get("train_seed", -1)) == train_seed
        ):
            pop = st["pop"].clone()
            phenos = v6.v6_genome_to_phenotype_vec(pop)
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
            print(f"\nResumed [{V6_G16_NAME}:{topo} | {world_tag} s{train_seed}] from gen {start_gen - 1}/{evo_gens}", flush=True)

    print(
        f"\n=== V6 G16 SHADE [{V6_G16_NAME}:{topo} | world={world_tag} | seed={train_seed}] (gens={evo_gens}, pop={n_pop}, N_mid={N_MID}, K={k_syn}, MAC=16^3, gpu={torch.cuda.get_device_name(0)}) ===",
        flush=True,
    )

    for gen_idx in range(start_gen, int(evo_gens) + 1):
        tg0 = time.perf_counter()
        offspring, f_used, cr_used = v2.generate_shade_offspring_blocks(
            pop=pop, phenos=phenos, species=species, archive=archive, mem_f=mem_f, mem_cr=mem_cr,
            compat_thresh=compat_thresh, rng=rng, block_slices=V6_BLOCKS,
        )
        w_seeds_g = dynamic_dev_seeds(train_seed, gen_idx, n_dev)
        stream_g = v6.build_v6_stream(world_tag, w_seeds_g, split="dev", era_len=era_len, device=device)
        b_seeds_g = [6_000 + int(train_seed) * 100 + gen_idx * 17]
        joint_cands = torch.cat([pop, offspring], dim=0)
        joint_scores = eval_v6_g16_candidates(
            topo=topo, cand_vecs=joint_cands, birth_seeds_reps=b_seeds_g, stream_dev=stream_g, score_mask=score_mask,
            chunk_trials=chunk_trials, max_d_ticks=max_d_ticks, device=device,
        )
        p_scores = joint_scores[:n_pop]
        o_scores = joint_scores[n_pop:]

        phenos, species, compat_thresh, archive, mem_f, mem_cr, mem_ptr, hof = v6.apply_v6_shade_selection(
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
            db = v6.decode_v6_genome(pop[g_best_idx])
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
                f"  [V6_G16:{topo} s{train_seed}] gen={gen_idx:3d}/{evo_gens} ({gen_times[-1]:.2f}s/gen) | late_dyn={g_best_sc:+.4f} "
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
                        "arm": V6_G16_NAME, "topo": topo, "world_tag": world_tag, "train_seed": int(train_seed), "n_pop": int(n_pop),
                        "evo_gens": int(evo_gens), "last_gen": gen_idx, "layout": "g16_512_dyn",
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
    val_scores = eval_v6_g16_candidates(
        topo=topo, cand_vecs=cand_stack, birth_seeds_reps=val_b_seeds, stream_dev=val_stream, score_mask=score_mask,
        chunk_trials=chunk_trials, max_d_ticks=max_d_ticks, device=device,
    )
    win_idx = int(torch.argmax(val_scores).item())
    selected = cand_stack[win_idx].detach().cpu()
    dec_sel = v6.decode_v6_genome(selected)
    t_end = time.perf_counter()

    return selected, {
        "arm": V6_G16_NAME,
        "topo": topo,
        "world_tag": world_tag,
        "train_seed": int(train_seed),
        "evo_gens": int(evo_gens),
        "layout": "g16_512_dyn",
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


@torch.no_grad()
def _capture_steady_v6_g16_fields(
    *,
    topo: str,
    genome: torch.Tensor,
    stream: Any,
    train_seed: int,
    device: torch.device,
    k_snap: int = 100,
) -> dict[str, torch.Tensor]:
    b_snap = min(4, int(stream.b_unit))
    k_run = max(1, min(int(k_snap), int(stream.total_ticks)))
    g_batch = genome.to(device=device, dtype=torch.float32)[None, :].expand(b_snap, V6_DIM).contiguous()
    b_seeds = [90_000 + int(train_seed) * 100 + w for w in range(b_snap)]
    sb, pb = init_mac_v6_g16_batch(
        topo=topo, raw_genomes=g_batch, birth_seeds=b_seeds,
        port_dim=int(stream.port_dim), action_dim=int(stream.action_dim), device=device,
    )
    run_mac_v6_g16_rollout_cuda(
        b_size=b_snap, k_start=0, k_end=k_run, plastic=True, omit_sensory=False,
        r_hit=stream.r_hit, r_miss=stream.r_miss, r_off=stream.r_off,
        obs_unit=stream.obs_unit[:k_run, :b_snap].contiguous(),
        tgt_unit=stream.target_unit[:k_run, :b_snap].contiguous(),
        rdy_unit=stream.ready_unit[:k_run, :b_snap].contiguous(),
        score_mask=None, shuffled_rewards=None, state_bufs=sb, param_bufs=pb, chunk_trials=k_run,
    )
    return {fk: sb[fk].mean(dim=0).detach().cpu() for fk in ("grid_p", "grid_vx", "grid_vy", "grid_vz")}


def eval_v6_g16_on_stream(
    *,
    topo: str = TOPO_NAME,
    genome: torch.Tensor,
    stream: Any,
    train_seed: int,
    chunk_trials: int = 1200,
    n_reps: int = 4,
    device: torch.device,
    plastic: bool = True,
    frozen_fluid: bool = False,
    frozen_fields: dict[str, torch.Tensor] | None = None,
    shuffled_rewards: torch.Tensor | None = None,
    omit_cue1: bool = False,
) -> tuple[dict[str, Any], list[dict[str, float]], torch.Tensor]:
    n_eval = int(stream.b_unit)
    b_eval = n_eval * n_reps
    k_total = int(stream.total_ticks)
    score_mask = v2.build_late_score_mask(k_total, stream.world_ref.era_bounds, device=device)

    g_batch = genome.to(device=device, dtype=torch.float32)[None, :].expand(b_eval, V6_DIM).contiguous()
    b_seeds = [100_000 + int(train_seed) * 10_000 + r * 1_000 + w_idx for r in range(n_reps) for w_idx in range(n_eval)]

    sb, pb = init_mac_v6_g16_batch(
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

    run_mac_v6_g16_rollout_cuda(
        b_size=b_eval, k_start=0, k_end=k_total, plastic=plastic, omit_sensory=False,
        frozen_fluid=frozen_fluid,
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


def evaluate_v6_g16_runs(
    *,
    topo: str = TOPO_NAME,
    world_tag: str = "mirror_s_long",
    runs_dir: Path,
    out_json: Path,
    chunk_trials: int = 1200,
    eval_reps: int = 4,
    eval_seeds: list[int] | None = None,
    device: torch.device,
) -> dict[str, Any]:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    t0 = time.perf_counter()
    w_suf = "" if world_tag == "mirror_s_long" else f"_{world_tag}"
    if eval_seeds is None:
        found: list[int] = []
        for p in runs_dir.glob(f"ioflow_{topo}{w_suf}_s*.pt"):
            m = re.fullmatch(rf"ioflow_{re.escape(topo)}{re.escape(w_suf)}_s(\d+)", p.stem)
            if m:
                found.append(int(m.group(1)))
        seeds_list = sorted(found) if found else [0]
    else:
        seeds_list = [int(x) for x in eval_seeds]

    eval_1200 = v6.build_v6_stream(world_tag, EVAL_WORLD_SEEDS, split="eval", era_len=1200, device=device)
    eval_2400 = v6.build_v6_stream(world_tag, EVAL_WORLD_SEEDS, split="eval", era_len=2400, device=device)
    per_seed_res: dict[str, Any] = {}
    pw12_by_seed: list[list[dict[str, float]]] = []
    pw24_by_seed: list[list[dict[str, float]]] = []
    evo_gens_obs = 160

    for s in seeds_list:
        ck_path = runs_dir / f"ioflow_{topo}{w_suf}_s{s}.pt"
        if not ck_path.is_file():
            raise FileNotFoundError(f"Missing trained V6_G16 checkpoint: {ck_path}")
        tr_data = torch.load(ck_path, map_location="cpu", weights_only=False)
        g_champ = tr_data["genome"].clone()
        tlog = tr_data["tlog"]
        evo_gens_obs = int(tlog.get("evo_gens", evo_gens_obs))

        print(f"\n=== EVALUATING [{V6_G16_NAME}:{topo} | world={world_tag} | seed={s}] ===", flush=True)
        ev12, pw12, rew12 = eval_v6_g16_on_stream(
            topo=topo, genome=g_champ, stream=eval_1200, train_seed=s, chunk_trials=chunk_trials, n_reps=eval_reps, device=device, plastic=True
        )
        ev24, pw24, _ = eval_v6_g16_on_stream(
            topo=topo, genome=g_champ, stream=eval_2400, train_seed=s, chunk_trials=chunk_trials, n_reps=eval_reps, device=device, plastic=True
        )
        np12, _, _ = eval_v6_g16_on_stream(
            topo=topo, genome=g_champ, stream=eval_1200, train_seed=s, chunk_trials=chunk_trials, n_reps=2, device=device, plastic=False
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
        shuf12, _, _ = eval_v6_g16_on_stream(
            topo=topo, genome=g_champ, stream=eval_1200, train_seed=s, chunk_trials=chunk_trials, n_reps=2, device=device, plastic=True, shuffled_rewards=shuf_r
        )
        flow_diag = measure_live_box16_flow(topo=topo, world_tag=world_tag, genome=g_champ, device=device)

        mech_ab: dict[str, Any] = {}
        for ktag, idxs in (
            ("zero_all_forcing_1200", (18, 19, 25, 26, 27, 28)),
            ("zero_io_only_1200", (25, 26, 27, 28)),
            ("zero_mid_force_only_1200", (18, 19)),
        ):
            g_z = g_champ.clone()
            for gi in idxs:
                g_z[gi] = 0.0
            zk12, pw_zk12, _ = eval_v6_g16_on_stream(
                topo=topo, genome=g_z, stream=eval_1200, train_seed=s, chunk_trials=chunk_trials, n_reps=eval_reps, device=device, plastic=True
            )
            mech_ab[ktag] = {
                "summary": zk12,
                "delta_vs_full": _paired_comparison(
                    [pw["late3_mean_acc_300"] for pw in pw_zk12],
                    [pw["late3_mean_acc_300"] for pw in pw12],
                ),
            }
        if world_tag == "mirror_a":
            steady_fields = _capture_steady_v6_g16_fields(
                topo=topo, genome=g_champ, stream=eval_1200, train_seed=s, device=device
            )
            frz12, pw_frz12, _ = eval_v6_g16_on_stream(
                topo=topo, genome=g_champ, stream=eval_1200, train_seed=s, chunk_trials=chunk_trials, n_reps=eval_reps,
                device=device, plastic=True, frozen_fluid=True, frozen_fields=steady_fields,
            )
            mech_ab["frozen_fluid_1200"] = {
                "summary": frz12,
                "delta_vs_full": _paired_comparison(
                    [pw["late3_mean_acc_300"] for pw in pw_frz12],
                    [pw["late3_mean_acc_300"] for pw in pw12],
                ),
            }
            oc1_12, pw_oc1_12, _ = eval_v6_g16_on_stream(
                topo=topo, genome=g_champ, stream=eval_1200, train_seed=s, chunk_trials=chunk_trials, n_reps=eval_reps,
                device=device, plastic=True, omit_cue1=True,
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
            "decoded_genome": v6.format_decoded_v6_genome(g_champ),
            "eval_1200": ev12,
            "eval_2400": ev24,
            "causal_controls_1200_reps2": {"no_plasticity": np12, "shuffled_reward": shuf12},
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
            f"  [{V6_G16_NAME}:{topo} s{s}] EVAL-1200={ev12['late3_mean_acc_300']['mean']:.4f} | EVAL-2400={ev24['late3_mean_acc_300']['mean']:.4f} "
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
            "arm_name": V6_G16_NAME,
            "topo": topo,
            "world_tag": world_tag,
            "dim": V6_DIM,
            "n_mid": N_MID,
            "k_syn": _g16_k_syn(topo),
            "mac_n": MAC_N,
            "evo_gens": evo_gens_obs,
            "seeds": seeds_list,
            "eval_gpu": torch.cuda.get_device_name(0),
            "eval_layout": "g16_512_dyn",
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
    print(f"\nSaved V6_G16 results to {out_json} (eval_wall={payload['eval_wall_sec']:.1f}s)", flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, required=True, choices=["preflight", "train", "eval"])
    parser.add_argument("--topo", type=str, default=TOPO_NAME, choices=[*ALL_G16_TOPOS])
    parser.add_argument("--world", type=str, default="mirror_s_long", choices=["mirror_s_long", "mirror_a"])
    parser.add_argument("--train-seed", type=int, default=0)
    parser.add_argument("--evo-gens", type=int, default=160)
    parser.add_argument("--n-pop", type=int, default=96)
    parser.add_argument("--n-dev", type=int, default=4)
    parser.add_argument("--era-len", type=int, default=1200)
    parser.add_argument("--eval-reps", type=int, default=4)
    parser.add_argument("--eval-seeds", type=str, default="auto")
    parser.add_argument("--chunk-trials", type=int, default=0, help="Override CUDA kernel chunk_trials (0 = platform default)")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--no-bench", action="store_true")
    parser.add_argument("--runs-dir", type=str, default=str(DATA_DIR / "ioflow_v6_runs"))
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA device required"

    if args.mode == "preflight":
        preflight_verify_g16(device, topo=args.topo, world_tag=args.world, bench_gen=not args.no_bench)
        print("V6 G16 preflight passed cleanly.", flush=True)
        return

    eff_chunk_cli = int(args.chunk_trials) if int(args.chunk_trials) > 0 else (int(args.era_len) * 3 if sys.platform != "win32" else 1200)
    w_suf = "" if args.world == "mirror_s_long" else f"_{args.world}"

    if args.mode == "train":
        runs_dir = Path(args.runs_dir)
        runs_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = runs_dir / f"ioflow_{args.topo}{w_suf}_s{args.train_seed}.pt"
        state_path = runs_dir / f"ioflow_{args.topo}{w_suf}_s{args.train_seed}_gen{args.evo_gens}_state.pt"
        g_champ, tlog = train_v6_g16_shade(
            topo=args.topo, world_tag=args.world, train_seed=args.train_seed,
            evo_gens=args.evo_gens, n_pop=args.n_pop, n_dev=args.n_dev,
            chunk_trials=eff_chunk_cli, max_d_ticks=96, era_len=args.era_len,
            device=device, state_out=state_path, log_every=args.log_every,
        )
        tmp_c = ckpt_path.with_suffix(".tmp")
        torch.save({"arm": V6_G16_NAME, "topo": args.topo, "world_tag": args.world, "train_seed": int(args.train_seed), "genome": g_champ, "tlog": tlog}, tmp_c)
        os.replace(tmp_c, ckpt_path)
        print(f"Saved trained V6_G16 checkpoint to {ckpt_path} and resume state to {state_path}", flush=True)
        return

    if args.mode == "eval":
        out_j = Path(args.out_json) if args.out_json else (Path(args.runs_dir) / f"ns_mac_v6_{args.topo}{w_suf}_results.json")
        es_arg = str(args.eval_seeds).strip()
        eval_seeds_parsed = None if es_arg.lower() == "auto" else [int(x.strip()) for x in es_arg.split(",") if x.strip()]
        evaluate_v6_g16_runs(
            topo=args.topo, world_tag=args.world, runs_dir=Path(args.runs_dir), out_json=out_j,
            chunk_trials=eff_chunk_cli, eval_reps=args.eval_reps, eval_seeds=eval_seeds_parsed, device=device,
        )
        return


if __name__ == "__main__":
    main()
