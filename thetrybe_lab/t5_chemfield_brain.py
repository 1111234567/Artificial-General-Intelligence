"""T5 Option A: 3D Dual-Channel Reaction-Diffusion Field x Compact 227D 4-GLU Brain on `pond_satiety`.

Key architectural design:
  1. Compact `227D` genome (vs 412D):
     - Block 0 (0:39):   Cell differentiation `g_cell (4 -> 4 -> 3)` + Dale Exc/Inhib classifier.
     - Block 1 (39:85):  Local wiring `f_wire (8 -> 4 -> 2)` over `cand32` spatial neighbors (`K_in=12`, zero `S->M`).
     - Block 2 (85:111): Per-type physiology (`raw_sw0, raw_sW, raw_lam_u`), `W_node (2x3)`, `lam_pre`,
                         and 13D 3D reaction-diffusion chemical field (`W_sec, b_sec, gamma_k, D_k, lam_rms`).
     - Block 3 (111:227): Shared-base `4-GLU` decoupled `(f, i)` plasticity (`W_a, W_b, b_b, W_f, W_i, W_h`),
                          per-type biases `[b_a, b_f, b_i, b_h]`, and spatial `W_film (4x3)`.
  2. True-tick embodied closed loop (`D_b === 1`) on `pond_satiety` (`7200` ticks, zero external `r_env`):
     - Ordinary tissue neurons at `N_mid..N_mid+3` directly drive `[fwd, back, left, right]`.
     - Zero-privilege Dale non-negative bounded synapses `w in [0, 1]` with `s_W` clamped in `[0.15, 6.05]`
       to prevent 48x silent-Inhib collapse.
  3. Continuous `8x8x8` 3D dual-channel Neumann reflecting reaction-diffusion chemical field:
     - Every tissue neuron secretes `q_k[j] = (512/N_tis) * s_sec[j, k] * p_new[j]` into cell-centered voxels.
     - Independent decay `gamma_k` and stable 6-neighbor Neumann diffusion `D_k in (0, 0.16) < 1/6`.
     - Cell-centered trilinear sampling + adaptive per-neuron `c_rms` normalization `tanh(c / sqrt(c_rms + 1e-6))`,
       preventing evolution from crushing field amplitude to zero.
  4. Surgical causal ablations (`frozen_field`, `no_diffusion`, `global_mean_only`, `no_ch0`, `no_ch1`,
     `no_plast`, `freeze_mid_plast`, `omit_sens`, `omit_satiety`, `omit_intero`, `shuf_intero`,
     `omit_body`, `zero_h_mid`, `ablate_inhib`, `euclid_topo`) + `brain_scaling`, `2x_lifetime`, `25%_lesion`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Callable, Sequence

import numpy as np
import torch

_LAB_DIR = Path(__file__).resolve().parent
if str(_LAB_DIR) not in sys.path:
    sys.path.insert(0, str(_LAB_DIR))

import t5_pond_satiety as pw  # noqa: E402
import t5_spatial_ga as sga  # noqa: E402


# ---------------------------------------------------------------------------
# Locked T5 Constants & 227D Genome Layout
# ---------------------------------------------------------------------------

T5_P_SENS: int = pw.T5_P_SENS  # 20
T5_A_PORTS: int = pw.T5_A_PORTS  # 4
T5_K_IN: int = 12
T5_CAND_POOL: int = 32
T5_DEFAULT_N_MID: int = 384
T5_GRID_N: int = 8
T5_GRID_CELLS: int = T5_GRID_N ** 3  # 512
T5_DIFF_STEPS: int = 2
T5_VAL_DEV_SEEDS: tuple[int, ...] = pw.VAL_DEV_SEEDS
T5_EVAL_WORLD_SEEDS: tuple[int, ...] = pw.EVAL_WORLD_SEEDS

T5_DIM: int = 227
T5_BLOCKS: tuple[slice, ...] = (
    slice(0, 39),     # Block 0: g_cell (4->4->3) + type classifier
    slice(39, 85),    # Block 1: f_wire (8->4->2)
    slice(85, 111),   # Block 2: physiology + 13D 3D chemical field
    slice(111, 227),  # Block 3: shared-base 4-GLU + per-type bias + W_film
)

# Right-wall fixed motor coordinates in [0.02, 0.98]^3 mapping to 4 distinct voxels:
# (7,1,1), (7,6,1), (7,1,6), (7,6,6)
T5_MOTOR_POS: tuple[tuple[float, float, float], ...] = (
    (0.98, 0.20, 0.20),
    (0.98, 0.80, 0.20),
    (0.98, 0.20, 0.80),
    (0.98, 0.80, 0.80),
)

T5_ABLATION_ORDER: tuple[str, ...] = (
    "frozen_field",
    "no_diffusion",
    "global_mean_only",
    "no_ch0",
    "no_ch1",
    "no_plast",
    "freeze_mid_plast",
    "omit_satiety",
    "omit_intero",
    "shuf_intero",
    "omit_body",
    "zero_h_mid",
    "ablate_inhib",
    "euclid_topo",
    "omit_sens",
)


def _normalize_act_mode(act_mode: str) -> str:
    key = str(act_mode).strip().lower()
    if key not in ("lif", "postanh"):
        raise ValueError(f"Unsupported T5 act_mode={act_mode!r}; expected 'lif' or 'postanh'")
    return key


def _left_wall_sens_coords() -> torch.Tensor:
    """5 rows x 4 cols sensory port positions at `x = 0.0`."""
    coords = []
    for p in range(T5_P_SENS):
        r = p // 4
        c = p % 4
        coords.append((0.0, (c + 0.5) / 4.0, (r + 0.5) / 5.0))
    return torch.tensor(coords, dtype=torch.float32)


_SENS_POS_CPU: torch.Tensor = _left_wall_sens_coords()
_MOT_POS_CPU: torch.Tensor = torch.tensor(T5_MOTOR_POS, dtype=torch.float32)
_GEOM_CACHE: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}


# ---------------------------------------------------------------------------
# 227D Genome Codec, Bounds & Canonicalization
# ---------------------------------------------------------------------------

def t5_init_bounds(act_mode: str = "lif") -> tuple[torch.Tensor, torch.Tensor]:
    """Return `[227]` `(low, high)` LHS bounds tuned for healthy `gen=0` Goldilocks dynamics."""
    am = _normalize_act_mode(act_mode)
    low = torch.full((T5_DIM,), -1.5, dtype=torch.float32)
    high = torch.full((T5_DIM,), 1.5, dtype=torch.float32)

    # Biases in Block 0 / Block 1 moderately narrower
    low[16:20], high[16:20] = -0.8, 0.8
    low[32:35], high[32:35] = -0.8, 0.8
    low[35:38], high[35:38] = -1.2, 1.2
    low[38], high[38] = -0.6, 0.6  # b_type balanced around 0 -> ~50/50 Exc/Inhib at gen=0
    low[71:75], high[71:75] = -0.8, 0.8
    low[83:85], high[83:85] = -1.0, 1.0

    # Block 2: physiology + 13D field
    # type_phys[0] = Exc, type_phys[1] = Inhib: [raw_sw0, raw_sW, raw_lam_u]
    for tp in range(2):
        off = 85 + tp * 3
        low[off + 0], high[off + 0] = -2.0, -0.3  # sigma_w0 ~ 0.14..0.74
        if am == "lif":
            low[off + 1], high[off + 1] = -0.9, 0.6   # s_W ~ 0.41..1.82
            low[off + 2], high[off + 2] = -1.2, 1.2   # lam_u ~ 0.23..0.77
        else:
            low[off + 1], high[off + 1] = -1.2, 0.5
            low[off + 2], high[off + 2] = -1.5, 1.5
    low[91:97], high[91:97] = -0.6, 0.6   # W_node (2x3)
    low[97], high[97] = -1.5, 1.5         # raw_lam_pre
    low[98:104], high[98:104] = -1.2, 1.2 # W_sec (2x3)
    low[104:106], high[104:106] = -0.8, 0.8  # b_sec (2)
    low[106:108], high[106:108] = -1.5, 2.5  # raw_gamma_0, raw_gamma_1 -> 0.59..0.96
    low[108:110], high[108:110] = -2.0, 2.0  # raw_D_0, raw_D_1 -> 0.019..0.141
    low[110], high[110] = -1.5, 1.5          # raw_lam_rms

    # Block 3: 116D compact shared-base 4-GLU + per-type biases + W_film
    # Shared weights already [-1.5, 1.5]
    low[191:195], high[191:195] = -0.8, 0.8  # b_b (4)
    # Per-type biases: [b_a(4), b_f(2), b_i(2), b_h(2)] x 2
    for tp in range(2):
        off = 195 + tp * 10
        low[off : off + 4], high[off : off + 4] = -0.8, 0.8       # b_a
        low[off + 4 : off + 6], high[off + 4 : off + 6] = 0.5, 3.0  # b_f positive retention base
        low[off + 6 : off + 8], high[off + 6 : off + 8] = -1.5, 1.0 # b_i
        low[off + 8 : off + 10], high[off + 8 : off + 10] = -0.8, 0.8 # b_h
    low[215:227], high[215:227] = -0.8, 0.8  # W_film (4x3)
    return low, high


def canonicalize_t5_genome(raw_genome: torch.Tensor) -> torch.Tensor:
    """Identity canonicalizer (T5 uses continuous 3D box coordinates without latent nuclei permutation)."""
    return raw_genome


def decode_t5_genome(raw_genomes: torch.Tensor) -> dict[str, torch.Tensor]:
    """Decode batch `[B, 227]` raw genomes into batched parameter tensors."""
    if raw_genomes.ndim == 1:
        g = raw_genomes[None, :]
    else:
        g = raw_genomes
    if int(g.shape[1]) != T5_DIM:
        raise ValueError(f"Expected T5 genome dim={T5_DIM}, got {tuple(g.shape)}")
    b = int(g.shape[0])

    # Block 0 (0:39)
    W1_cell = g[:, 0:16].reshape(b, 4, 4)
    b1_cell = g[:, 16:20]
    W2_cell = g[:, 20:32].reshape(b, 3, 4)
    b2_cell = g[:, 32:35]
    w_type = g[:, 35:38]
    b_type = g[:, 38]

    # Block 1 (39:85)
    W1_wire = g[:, 39:71].reshape(b, 4, 8)
    b1_wire = g[:, 71:75]
    W2_wire = g[:, 75:83].reshape(b, 2, 4)
    b2_wire = g[:, 83:85]

    # Block 2 (85:111)
    type_phys = g[:, 85:91].reshape(b, 2, 3)
    raw_sw0 = type_phys[:, :, 0]
    raw_sW = type_phys[:, :, 1]
    raw_lam_u = type_phys[:, :, 2]
    sigma_w0 = torch.exp(torch.clamp(raw_sw0, -4.0, 1.5))
    W_node = g[:, 91:97].reshape(b, 2, 3)
    lam_pre = torch.sigmoid(torch.clamp(g[:, 97], -4.0, 4.0))

    W_sec = g[:, 98:104].reshape(b, 2, 3)
    b_sec = g[:, 104:106]
    gamma_field = 0.50 + 0.495 * torch.sigmoid(torch.clamp(g[:, 106:108], -8.0, 8.0))
    D_field = 0.16 * torch.sigmoid(torch.clamp(g[:, 108:110], -8.0, 8.0))
    lam_rms = 0.005 + 0.195 * torch.sigmoid(torch.clamp(g[:, 110], -8.0, 8.0))

    # Block 3 (111:227)
    W_a = g[:, 111:139].reshape(b, 4, 7)
    W_b = g[:, 139:167].reshape(b, 4, 7)
    W_f = g[:, 167:175].reshape(b, 2, 4)
    W_i = g[:, 175:183].reshape(b, 2, 4)
    W_h = g[:, 183:191].reshape(b, 2, 4)
    b_b = g[:, 191:195]
    type_bias = g[:, 195:215].reshape(b, 2, 10)
    b_a = type_bias[:, :, 0:4]
    b_f = type_bias[:, :, 4:6]
    b_i = type_bias[:, :, 6:8]
    b_h = type_bias[:, :, 8:10]
    W_film = g[:, 215:227].reshape(b, 4, 3)

    return {
        "W1_cell": W1_cell, "b1_cell": b1_cell,
        "W2_cell": W2_cell, "b2_cell": b2_cell,
        "w_type": w_type, "b_type": b_type,
        "W1_wire": W1_wire, "b1_wire": b1_wire,
        "W2_wire": W2_wire, "b2_wire": b2_wire,
        "raw_sW": raw_sW, "raw_lam_u": raw_lam_u,
        "sigma_w0": sigma_w0, "W_node": W_node, "lam_pre": lam_pre,
        "W_sec": W_sec, "b_sec": b_sec,
        "gamma_field": gamma_field, "D_field": D_field, "lam_rms": lam_rms,
        "W_a": W_a, "W_b": W_b, "b_b": b_b,
        "W_f": W_f, "W_i": W_i, "W_h": W_h,
        "b_a": b_a, "b_f": b_f, "b_i": b_i, "b_h": b_h,
        "W_film": W_film,
    }


def make_t5_init_center(act_mode: str = "lif") -> torch.Tensor:
    """Midpoint of LHS bounds for deterministic smoke checks."""
    lo, hi = t5_init_bounds(act_mode)
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------------------
# 3D Spatial Geometry & Local Cand-32 Candidate Construction
# ---------------------------------------------------------------------------

def _build_single_t5_spatial_scaffold(
    n_mid: int,
    birth_seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministically sample neuron coordinates, symmetry-breaking `xi`, and `cand32` pool."""
    key = (int(n_mid), int(birth_seed))
    cached = _GEOM_CACHE.get(key)
    if cached is not None:
        return cached

    n_tis = int(n_mid) + T5_A_PORTS
    n_src = T5_P_SENS + n_tis
    rng = torch.Generator(device="cpu").manual_seed((int(birth_seed) * 0x9E3779B1 + 0xA5A55A5A) & 0x7FFFFFFF)

    pos_mid = 0.02 + 0.96 * torch.rand((int(n_mid), 3), generator=rng, dtype=torch.float32)
    pos_tis = torch.cat([pos_mid, _MOT_POS_CPU], dim=0).contiguous()  # [N_tis, 3]
    pos_src = torch.cat([_SENS_POS_CPU, pos_tis], dim=0).contiguous()  # [N_src, 3]
    xi = torch.randn((n_src,), generator=rng, dtype=torch.float32)
    eps_w = torch.randn((n_tis, T5_K_IN), generator=rng, dtype=torch.float32)

    # Spatial candidate pool of size 32 for each tissue node j = 0..N_tis-1
    cand32_idx = torch.empty((n_tis, T5_CAND_POOL), dtype=torch.int32)
    d2_all = ((pos_tis[:, None, :] - pos_src[None, :, :]) ** 2).sum(dim=-1)  # [N_tis, N_src]
    for j in range(n_tis):
        d2_row = d2_all[j].clone()
        d2_row[T5_P_SENS + j] = 1e9  # Exclude self-loop
        if j >= int(n_mid):
            # Strict anatomical rule: zero direct S -> M shortcuts!
            d2_row[:T5_P_SENS] = 1e9
        _, idx_sorted = torch.topk(d2_row, k=T5_CAND_POOL, largest=False, sorted=True)
        cand32_idx[j] = idx_sorted.to(dtype=torch.int32)

    entry = (pos_src.contiguous(), xi.contiguous(), cand32_idx.contiguous(), eps_w.contiguous())
    if len(_GEOM_CACHE) > 256:
        _GEOM_CACHE.clear()
    _GEOM_CACHE[key] = entry
    return entry


def develop_t5_batch(
    *,
    raw_genomes: torch.Tensor,
    birth_seeds: Sequence[int],
    n_mid: int = T5_DEFAULT_N_MID,
    euclid_topo: bool = False,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Develop a batch of `227D` genomes into ready-to-run T5 tissue buffers."""
    dev = torch.device(device)
    g_t = torch.as_tensor(raw_genomes, dtype=torch.float32, device=dev)
    if g_t.ndim == 1:
        g_t = g_t[None, :]
    b_size = int(g_t.shape[0])
    if len(birth_seeds) != b_size:
        raise ValueError(f"birth_seeds len ({len(birth_seeds)}) != batch ({b_size})")

    n_m = int(n_mid)
    n_tis = n_m + T5_A_PORTS
    n_src = T5_P_SENS + n_tis
    dec = decode_t5_genome(g_t)

    # Deduplicate birth scaffolds
    scaff_list = [_build_single_t5_spatial_scaffold(n_m, int(sd)) for sd in birth_seeds]
    pos_src = torch.stack([e[0] for e in scaff_list], dim=0).to(device=dev)  # [B, N_src, 3]
    xi = torch.stack([e[1] for e in scaff_list], dim=0).to(device=dev)       # [B, N_src]
    cand32_idx = torch.stack([e[2] for e in scaff_list], dim=0).to(device=dev)  # [B, N_tis, 32]
    eps_w = torch.stack([e[3] for e in scaff_list], dim=0).to(device=dev)    # [B, N_tis, 12]

    # Cell differentiation g_cell (4 -> 4 -> 3) across all N_src nodes
    c_in = torch.cat([2.0 * pos_src - 1.0, xi[..., None]], dim=-1)  # [B, N_src, 4]
    h_c = torch.tanh(torch.einsum("bnh,bkh->bnk", c_in, dec["W1_cell"]) + dec["b1_cell"][:, None, :])
    z_cell = torch.tanh(torch.einsum("bnh,bkh->bnk", h_c, dec["W2_cell"]) + dec["b2_cell"][:, None, :])  # [B, N_src, 3]

    z_tis = z_cell[:, T5_P_SENS:, :]  # [B, N_tis, 3]
    pos_tis = pos_src[:, T5_P_SENS:, :]  # [B, N_tis, 3]

    # Strictly Exc sensory inputs (0), Dale Exc/Inhib for tissue neurons (0 or 1)
    type_logits = torch.einsum("bnk,bk->bn", z_tis, dec["w_type"]) + dec["b_type"][:, None]
    node_type = (type_logits > 0.0).to(dtype=torch.int64)  # [B, N_tis], 0=Exc, 1=Inhib
    cell_type_src = torch.cat([torch.zeros((b_size, T5_P_SENS), dtype=torch.int64, device=dev), node_type], dim=1)

    # Local wiring f_wire (8 -> 4 -> 2) over [B, N_tis, 32]
    c32_l = cand32_idx.to(dtype=torch.long)
    b_ar = torch.arange(b_size, device=dev)[:, None, None]
    z_src_c = z_cell[b_ar, c32_l]  # [B, N_tis, 32, 3]
    pos_src_c = pos_src[b_ar, c32_l]  # [B, N_tis, 32, 3]
    z_dst_c = z_tis[:, :, None, :].expand(b_size, n_tis, T5_CAND_POOL, 3)
    dpos = pos_tis[:, :, None, :] - pos_src_c
    dist = torch.sqrt((dpos * dpos).sum(dim=-1, keepdim=True) + 1e-12)
    dx = dpos[..., 0:1]

    f_in = torch.cat([z_src_c, z_dst_c, dist, dx], dim=-1)  # [B, N_tis, 32, 8]
    hf = torch.tanh(torch.einsum("bnck,bhk->bnch", f_in, dec["W1_wire"]) + dec["b1_wire"][:, None, None, :])
    out_w = torch.einsum("bnch,bkh->bnck", hf, dec["W2_wire"]) + dec["b2_wire"][:, None, None, :]
    wire_logit = out_w[..., 0]  # [B, N_tis, 32]
    w_bias_c = out_w[..., 1]    # [B, N_tis, 32]

    if euclid_topo:
        nb_idx = c32_l[:, :, :T5_K_IN].contiguous()
        w_bias = torch.zeros((b_size, n_tis, T5_K_IN), dtype=torch.float32, device=dev)
    else:
        # Tie-breaking preserves candidate order
        top_vals, top_pos = torch.topk(wire_logit, k=T5_K_IN, dim=-1, largest=True, sorted=True)
        _ = top_vals
        nb_idx = torch.gather(c32_l, 2, top_pos).contiguous()
        w_bias = torch.gather(w_bias_c, 2, top_pos).contiguous()

    # Pack nb_pk: bits [0..11] = src_idx, bit 12 = is_inhib(src_idx)
    src_is_inhib = (cell_type_src[b_ar[:, :, :1], nb_idx] == 1).to(dtype=torch.int32)
    nb_pk = (nb_idx.to(dtype=torch.int32) | (src_is_inhib << 12)).contiguous()

    s_to_m_shortcuts = int((nb_idx[:, n_m:, :] < T5_P_SENS).sum().item())

    # Initial bounded non-negative weight w0 in [0, 1)
    sw0_node = torch.gather(dec["sigma_w0"], 1, node_type)  # [B, N_tis]
    W0 = torch.tanh(torch.abs(w_bias + sw0_node[:, :, None] * eps_w)).contiguous()

    # Per-node dynamics: s_W clamped in [0.15, 6.05], lam_u in (0, 1)
    raw_sW_node = torch.gather(dec["raw_sW"], 1, node_type) + torch.einsum("bnk,bk->bn", z_tis, dec["W_node"][:, 0, :])
    raw_lu_node = torch.gather(dec["raw_lam_u"], 1, node_type) + torch.einsum("bnk,bk->bn", z_tis, dec["W_node"][:, 1, :])
    s_W = torch.exp(torch.clamp(raw_sW_node, -1.9, 1.8)).contiguous()
    lam_u = torch.sigmoid(torch.clamp(raw_lu_node, -6.0, 6.0)).contiguous()
    n_dyn2 = torch.stack([lam_u, s_W], dim=-1).contiguous()  # [B, N_tis, 2]

    # Per-node FiLM bias added to branch a of 4-GLU: [B, N_tis, 4]
    n_film4 = torch.einsum("bnk,bmk->bnm", z_tis, dec["W_film"]).contiguous()

    # Secretion affinities s_sec[b, n_tis, 2] in (-1, 1)
    s_sec = torch.tanh(torch.einsum("bnk,bck->bnc", z_tis, dec["W_sec"]) + dec["b_sec"][:, None, :]).contiguous()

    # Cell voxel index for secretion scatter & continuous cell coords for trilinear sampling
    vx_i = torch.clamp((pos_tis[..., 0] * float(T5_GRID_N)).floor().to(dtype=torch.int32), 0, T5_GRID_N - 1)
    vy_i = torch.clamp((pos_tis[..., 1] * float(T5_GRID_N)).floor().to(dtype=torch.int32), 0, T5_GRID_N - 1)
    vz_i = torch.clamp((pos_tis[..., 2] * float(T5_GRID_N)).floor().to(dtype=torch.int32), 0, T5_GRID_N - 1)
    vox_idx = ((vx_i * T5_GRID_N + vy_i) * T5_GRID_N + vz_i).to(dtype=torch.int64).contiguous()

    # Flattened per-type plasticity params [B, 2, 58] for clean CUDA transfer:
    # Shared: W_a(28), W_b(28), W_f(8), W_i(8), W_h(8), b_b(4) -> 84
    # Per-type: b_a(2*4=8), b_f(2*2=4), b_i(2*2=4), b_h(2*2=4) -> 20
    plast_shared = torch.cat(
        [
            dec["W_a"].reshape(b_size, 28),
            dec["W_b"].reshape(b_size, 28),
            dec["W_f"].reshape(b_size, 8),
            dec["W_i"].reshape(b_size, 8),
            dec["W_h"].reshape(b_size, 8),
            dec["b_b"].reshape(b_size, 4),
        ],
        dim=1,
    ).contiguous()  # [B, 84]
    plast_type = torch.cat(
        [
            dec["b_a"].reshape(b_size, 8),
            dec["b_f"].reshape(b_size, 4),
            dec["b_i"].reshape(b_size, 4),
            dec["b_h"].reshape(b_size, 4),
        ],
        dim=1,
    ).contiguous()  # [B, 20]
    plast_all = torch.cat([plast_shared, plast_type], dim=1).contiguous()  # [B, 104]

    return {
        "b_size": b_size,
        "n_mid": n_m,
        "n_tis": n_tis,
        "n_src": n_src,
        "pos_src": pos_src,
        "pos_tis": pos_tis.contiguous(),
        "z_cell": z_cell,
        "cell_type_src": cell_type_src,
        "node_type": node_type,
        "nb_idx": nb_idx,
        "nb_pk": nb_pk,
        "W0": W0,
        "n_dyn2": n_dyn2,
        "lam_u": lam_u,
        "s_W": s_W,
        "n_film4": n_film4,
        "s_sec": s_sec,
        "vox_idx": vox_idx,
        "lam_pre": dec["lam_pre"].contiguous(),
        "gamma_field": dec["gamma_field"].contiguous(),
        "D_field": dec["D_field"].contiguous(),
        "lam_rms": dec["lam_rms"].contiguous(),
        "plast_all": plast_all,
        "W_a": dec["W_a"], "W_b": dec["W_b"], "b_b": dec["b_b"],
        "W_f": dec["W_f"], "W_i": dec["W_i"], "W_h": dec["W_h"],
        "b_a": dec["b_a"], "b_f": dec["b_f"], "b_i": dec["b_i"], "b_h": dec["b_h"],
        "s_to_m_shortcuts": s_to_m_shortcuts,
    }


def permute_t5_dev_bufs(
    dev_bufs: dict[str, Any],
    tau_s: torch.Tensor | Sequence[int],
    tau_m: torch.Tensor | Sequence[int],
) -> dict[str, Any]:
    """Permute sensory (`tau_s`) & motor (`tau_m`) ports leaving middle tissue fixed for exact `dual_perm == 0.0`."""
    dev = dev_bufs["nb_pk"].device
    n_mid = int(dev_bufs["n_mid"])
    ts = torch.as_tensor(tau_s, dtype=torch.long, device=dev).reshape(-1)
    tm = torch.as_tensor(tau_m, dtype=torch.long, device=dev).reshape(-1)
    if int(ts.numel()) != T5_P_SENS or int(tm.numel()) != T5_A_PORTS:
        raise ValueError(f"Expected tau_s({T5_P_SENS}) and tau_m({T5_A_PORTS}), got {ts.numel()}, {tm.numel()}")

    inv_ts = torch.argsort(ts)
    inv_tm = torch.argsort(tm)
    mid_ar = torch.arange(n_mid, dtype=torch.long, device=dev)
    tis_gather = torch.cat([mid_ar, n_mid + inv_tm], dim=0)
    src_gather = torch.cat([inv_ts, T5_P_SENS + tis_gather], dim=0)
    src_map = torch.cat([ts, T5_P_SENS + mid_ar, T5_P_SENS + n_mid + tm], dim=0).to(dtype=torch.int32)

    nb_old = dev_bufs["nb_pk"]
    src_old = (nb_old & 0xFFF).to(dtype=torch.long)
    hi_old = nb_old & (~0xFFF)
    nb_pk_new = (hi_old | src_map[src_old])[:, tis_gather, :].contiguous()
    nb_idx_new = (nb_pk_new & 0xFFF).to(dtype=torch.long).contiguous()

    n_dyn_p = dev_bufs["n_dyn2"][:, tis_gather, :].contiguous()
    out = dict(dev_bufs)
    out["pos_src"] = dev_bufs["pos_src"][:, src_gather, :].contiguous()
    out["pos_tis"] = dev_bufs["pos_tis"][:, tis_gather, :].contiguous()
    out["z_cell"] = dev_bufs["z_cell"][:, src_gather, :].contiguous()
    out["cell_type_src"] = dev_bufs["cell_type_src"][:, src_gather].contiguous()
    out["node_type"] = dev_bufs["node_type"][:, tis_gather].contiguous()
    out["nb_pk"] = nb_pk_new
    out["nb_idx"] = nb_idx_new
    out["W0"] = dev_bufs["W0"][:, tis_gather, :].contiguous()
    out["n_dyn2"] = n_dyn_p
    out["lam_u"] = n_dyn_p[..., 0]
    out["s_W"] = n_dyn_p[..., 1]
    out["n_film4"] = dev_bufs["n_film4"][:, tis_gather, :].contiguous()
    out["s_sec"] = dev_bufs["s_sec"][:, tis_gather, :].contiguous()
    out["vox_idx"] = dev_bufs["vox_idx"][:, tis_gather].contiguous()
    return out


# ---------------------------------------------------------------------------
# 3D Reaction-Diffusion Chemical Field Step & Trilinear Sampling
# ---------------------------------------------------------------------------

def step_reaction_diffusion_3d(
    *,
    c_grid: torch.Tensor,
    s_grid: torch.Tensor,
    gamma: torch.Tensor,
    d_coef: torch.Tensor,
    n_diff_steps: int = T5_DIFF_STEPS,
    no_diffusion: bool = False,
    global_mean_only: bool = False,
) -> torch.Tensor:
    """Advance one 3D chemical field channel `[B, 8, 8, 8]` under reflecting Neumann diffusion."""
    g_col = gamma[:, None, None, None]
    c_next = g_col * c_grid + (1.0 - g_col) * s_grid
    if not no_diffusion:
        dc = d_coef[:, None, None, None]
        for _ in range(int(n_diff_steps)):
            c_xm = torch.cat([c_next[:, 0:1, :, :], c_next[:, :-1, :, :]], dim=1)
            c_xp = torch.cat([c_next[:, 1:, :, :], c_next[:, -1:, :, :]], dim=1)
            c_ym = torch.cat([c_next[:, :, 0:1, :], c_next[:, :, :-1, :]], dim=2)
            c_yp = torch.cat([c_next[:, :, 1:, :], c_next[:, :, -1:, :]], dim=2)
            c_zm = torch.cat([c_next[:, :, :, 0:1], c_next[:, :, :, :-1]], dim=3)
            c_zp = torch.cat([c_next[:, :, :, 1:], c_next[:, :, :, -1:]], dim=3)
            lap = ((c_xm + c_xp) + (c_ym + c_yp)) + ((c_zm + c_zp) - 6.0 * c_next)
            c_next = c_next + dc * lap
    if global_mean_only:
        gm = c_next.mean(dim=(1, 2, 3), keepdim=True)
        c_next = gm.expand_as(c_next).contiguous()
    return c_next


def sample_box_cell_trilinear(field: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """Cell-centered trilinear interpolation on `[0, 1]^3` `8x8x8` grid (`field [B,8,8,8], pos [B,N,3]`)."""
    b = int(field.shape[0])
    b_idx = torch.arange(b, device=field.device)[:, None]

    def _c(coord: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s = torch.clamp(coord * float(T5_GRID_N) - 0.5, 0.0, float(T5_GRID_N - 1))
        i0 = torch.clamp(torch.floor(s).to(dtype=torch.long), 0, T5_GRID_N - 2)
        return i0, i0 + 1, s - i0.to(dtype=torch.float32)

    i0, i1, tx = _c(pos[..., 0])
    j0, j1, ty = _c(pos[..., 1])
    k0, k1, tz = _c(pos[..., 2])
    wx0, wy0, wz0 = 1.0 - tx, 1.0 - ty, 1.0 - tz
    v00 = wz0 * field[b_idx, i0, j0, k0] + tz * field[b_idx, i0, j0, k1]
    v01 = wz0 * field[b_idx, i0, j1, k0] + tz * field[b_idx, i0, j1, k1]
    v10 = wz0 * field[b_idx, i1, j0, k0] + tz * field[b_idx, i1, j0, k1]
    v11 = wz0 * field[b_idx, i1, j1, k0] + tz * field[b_idx, i1, j1, k1]
    return wx0 * (wy0 * v00 + ty * v01) + tx * (wy0 * v10 + ty * v11)


# ---------------------------------------------------------------------------
# PyTorch Reference T5 Rollout & Ablation Runner
# ---------------------------------------------------------------------------

def resolve_t5_backend(backend: str, *, device: torch.device, n_mid: int) -> str:
    req = str(backend).strip().lower()
    if req not in ("auto", "cuda", "pytorch"):
        raise ValueError(f"Unsupported backend={backend!r}; expected 'auto', 'cuda', or 'pytorch'")
    if req == "pytorch":
        return "pytorch"
    if req == "cuda":
        if device.type != "cuda":
            raise RuntimeError(f"backend='cuda' requested, but device is {device}")
        return "cuda"
    if device.type == "cuda" and int(n_mid) <= 768 and ((int(n_mid) + T5_A_PORTS) <= 800):
        return "cuda"
    return "pytorch"


def _ablate_flags_to_bitmask(flags_kw: dict[str, bool]) -> int:
    mask = 0
    for k, bit in pw.T5_ABLATE_FLAGS.items():
        if flags_kw.get(k, False):
            mask |= bit
    return mask


@torch.no_grad()
def run_t5_rollout(
    *,
    dev_bufs: dict[str, Any],
    world_batch: pw.PondSatietyBatch,
    act_mode: str = "lif",
    t_start: int = 0,
    t_end: int | None = None,
    no_plast: bool = False,
    freeze_mid_plast: bool = False,
    frozen_field: bool = False,
    no_diffusion: bool = False,
    global_mean_only: bool = False,
    no_ch0: bool = False,
    no_ch1: bool = False,
    omit_sens: bool = False,
    omit_satiety: bool = False,
    omit_intero: bool = False,
    omit_body: bool = False,
    zero_h_mid: bool = False,
    ablate_inhib: bool = False,
    shuf_intero_trace: torch.Tensor | None = None,
    lesion_mask: torch.Tensor | None = None,
    record_traces: bool = False,
    record_traj: bool = False,
    traj_stride: int = 10,
    step_callback: Callable[[int, dict[str, Any]], None] | None = None,
    backend: str = "auto",
    gpu_profile: str = "auto",
) -> dict[str, Any]:
    """Run T5 dual-channel reaction-diffusion brain inside `PondSatietyWorld`."""
    am = _normalize_act_mode(act_mode)
    b_size = int(dev_bufs["b_size"])
    n_mid = int(dev_bufs["n_mid"])
    n_tis = int(dev_bufs["n_tis"])
    n_src = int(dev_bufs["n_src"])
    dev = dev_bufs["W0"].device
    tot = world_batch.total_ticks if t_end is None else int(t_end)
    n_steps = max(0, tot - int(t_start))

    active_backend = resolve_t5_backend(backend, device=dev, n_mid=n_mid)
    if active_backend == "cuda" and step_callback is None and lesion_mask is None:
        import t5_nvrtc_kernel as t5_cuda  # lazy import to avoid circularity
        return t5_cuda.run_t5_rollout_cuda(
            dev_bufs=dev_bufs,
            world_batch=world_batch,
            act_mode=am,
            t_start=t_start,
            t_end=tot,
            no_plast=no_plast,
            freeze_mid_plast=freeze_mid_plast,
            frozen_field=frozen_field,
            no_diffusion=no_diffusion,
            global_mean_only=global_mean_only,
            no_ch0=no_ch0,
            no_ch1=no_ch1,
            omit_sens=omit_sens,
            omit_satiety=omit_satiety,
            omit_intero=omit_intero,
            omit_body=omit_body,
            zero_h_mid=zero_h_mid,
            ablate_inhib=ablate_inhib,
            shuf_intero_trace=shuf_intero_trace,
            record_traces=record_traces,
            record_traj=record_traj,
            traj_stride=traj_stride,
            gpu_profile=gpu_profile,
        )

    wb = world_batch if world_batch.batch_size == b_size else pw.repeat_pond_satiety_batch(world_batch, b_size // world_batch.batch_size)
    if wb.device != dev:
        wb = wb.to(dev)
    world = pw.PondSatietyWorld(wb)

    nb_idx = dev_bufs["nb_idx"]  # [B, N_tis, 12]
    nb_is_inhib = ((dev_bufs["nb_pk"] >> 12) & 1).to(dtype=torch.float32)
    nb_sign = 1.0 - 2.0 * nb_is_inhib  # [B, N_tis, 12], +1 Exc / -1 Inhib
    nb_flat = nb_idx.reshape(b_size, n_tis * T5_K_IN)

    w = dev_bufs["W0"].clone()
    e = torch.zeros((b_size, n_tis, T5_K_IN), dtype=torch.float32, device=dev)
    u = torch.zeros((b_size, n_tis), dtype=torch.float32, device=dev)
    h = torch.zeros((b_size, n_tis), dtype=torch.float32, device=dev)
    p = torch.zeros((b_size, n_tis), dtype=torch.float32, device=dev)
    p_sens = torch.zeros((b_size, T5_P_SENS), dtype=torch.float32, device=dev)

    c_grid_0 = torch.zeros((b_size, T5_GRID_N, T5_GRID_N, T5_GRID_N), dtype=torch.float32, device=dev)
    c_grid_1 = torch.zeros((b_size, T5_GRID_N, T5_GRID_N, T5_GRID_N), dtype=torch.float32, device=dev)
    c_rms = torch.zeros((b_size, n_tis, 2), dtype=torch.float32, device=dev)

    lam_u = dev_bufs["lam_u"]
    s_W = dev_bufs["s_W"]
    lam_pre = dev_bufs["lam_pre"][:, None]
    s_sec = dev_bufs["s_sec"]
    pos_tis = dev_bufs["pos_tis"]
    vox_idx = dev_bufs["vox_idx"]
    gamma0 = dev_bufs["gamma_field"][:, 0]
    gamma1 = dev_bufs["gamma_field"][:, 1]
    d0 = dev_bufs["D_field"][:, 0]
    d1 = dev_bufs["D_field"][:, 1]
    lam_rms = dev_bufs["lam_rms"][:, None, None]
    n_film4 = dev_bufs["n_film4"]

    node_type = dev_bufs["node_type"]  # [B, N_tis]
    inhib_mid_mask = (node_type[:, :n_mid] == 1)
    b_ar_n = torch.arange(b_size, device=dev)[:, None]
    b_a_n = dev_bufs["b_a"][b_ar_n, node_type]  # [B, N_tis, 4]
    b_f_n = dev_bufs["b_f"][b_ar_n, node_type]  # [B, N_tis, 2]
    b_i_n = dev_bufs["b_i"][b_ar_n, node_type]  # [B, N_tis, 2]
    b_h_n = dev_bufs["b_h"][b_ar_n, node_type]  # [B, N_tis, 2]
    W_a = dev_bufs["W_a"]
    W_b = dev_bufs["W_b"]
    b_b = dev_bufs["b_b"]
    W_f = dev_bufs["W_f"]
    W_i = dev_bufs["W_i"]
    W_h = dev_bufs["W_h"]

    b_a_eff = b_a_n + n_film4
    b_b_eff = b_b[:, None, :].expand(b_size, n_tis, 4)

    les_m = lesion_mask.to(device=dev, dtype=torch.bool) if lesion_mask is not None else None
    sec_scale = float(T5_GRID_CELLS) / float(n_tis)

    src_h = torch.empty((b_size, n_src), dtype=torch.float32, device=dev)
    src_p = torch.empty((b_size, n_src), dtype=torch.float32, device=dev)

    rec_rew = torch.empty((b_size, n_steps), dtype=torch.float32, device=dev) if record_traces else None
    rec_intero = torch.empty((b_size, n_steps, 4), dtype=torch.float32, device=dev) if record_traces else None
    rec_traj: list[dict[str, Any]] | None = [] if record_traj else None

    fire_acc = torch.zeros((b_size,), dtype=torch.float32, device=dev)
    always_1_mask = torch.ones((b_size, n_mid), dtype=torch.bool, device=dev)
    c0_mean_trace = []
    c1_mean_trace = []
    s_trace = []
    good_trace = []
    bad_trace = []
    dh_trace = []
    c0_spatial_acc = torch.zeros((), dtype=torch.float32, device=dev)
    c1_spatial_acc = torch.zeros((), dtype=torch.float32, device=dev)

    for step_idx, t in enumerate(range(int(t_start), tot)):
        shuf_val = shuf_intero_trace[:, step_idx, :] if shuf_intero_trace is not None else None
        x_t = world.obs(
            omit_sens=omit_sens,
            omit_satiety=omit_satiety,
            omit_intero=omit_intero,
            omit_body=omit_body,
            shuf_intero_val=shuf_val,
        )
        if am == "lif":
            p_sens = (1.0 - lam_pre) * p_sens + lam_pre * x_t
        else:
            p_sens = x_t

        h_eff = h
        if ablate_inhib:
            h_mid_ab = torch.where(inhib_mid_mask, torch.zeros_like(h[:, :n_mid]), h[:, :n_mid])
            h_eff = torch.cat([h_mid_ab, h[:, n_mid:]], dim=1)
        if les_m is not None:
            h_eff = torch.where(les_m, torch.zeros_like(h_eff), h_eff)

        src_h[:, :T5_P_SENS] = x_t
        src_h[:, T5_P_SENS:] = h_eff
        src_p[:, :T5_P_SENS] = p_sens
        src_p[:, T5_P_SENS:] = p

        # Forward synaptic accumulation (strictly non-negative w in [0,1], signed by source Exc/Inhib, scaled by soma s_W)
        in_h = torch.gather(src_h, 1, nb_flat).reshape(b_size, n_tis, T5_K_IN)
        z_drv = s_W * (nb_sign * w * in_h).sum(dim=-1)
        u_pre = (1.0 - lam_u) * u + z_drv

        if am == "lif":
            h_new = (u_pre > 1.0).to(dtype=torch.float32)
            u_new = u_pre - h_new
            p_new = (1.0 - lam_pre) * p + lam_pre * h_new
        else:
            h_new = torch.tanh(u_pre.clamp_min(0.0))
            u_new = u_pre
            p_new = h_new

        if ablate_inhib:
            h_new_mid = torch.where(inhib_mid_mask, torch.zeros_like(h_new[:, :n_mid]), h_new[:, :n_mid])
            h_new = torch.cat([h_new_mid, h_new[:, n_mid:]], dim=1)
            p_new_mid = torch.where(inhib_mid_mask, torch.zeros_like(p_new[:, :n_mid]), p_new[:, :n_mid])
            p_new = torch.cat([p_new_mid, p_new[:, n_mid:]], dim=1)
        if les_m is not None:
            h_new = torch.where(les_m, torch.zeros_like(h_new), h_new)
            p_new = torch.where(les_m, torch.zeros_like(p_new), p_new)

        dp = p_new - p
        fire_acc.add_(h_new[:, :n_mid].mean(dim=1))
        always_1_mask &= (h_new[:, :n_mid] > 0.5)

        # World physical step using ordinary right-wall neurons N_mid..N_mid+3
        dH, step_info = world.step(h_new[:, n_mid : n_mid + T5_A_PORTS])
        if rec_rew is not None:
            rec_rew[:, step_idx] = dH
        if rec_intero is not None:
            rec_intero[:, step_idx] = x_t[:, 16:20] if not (omit_sens or omit_intero or omit_body) else 0.0

        # 3D Dual-Channel Reaction-Diffusion Field update
        allow_ch0 = (not frozen_field) and (not no_ch0)
        allow_ch1 = (not frozen_field) and (not no_ch1)

        if allow_ch0:
            q0 = sec_scale * s_sec[:, :, 0] * p_new
            s_flat0 = torch.zeros((b_size, T5_GRID_CELLS), dtype=torch.float32, device=dev)
            s_flat0.scatter_add_(1, vox_idx, q0)
            c_grid_0 = step_reaction_diffusion_3d(
                c_grid=c_grid_0,
                s_grid=s_flat0.reshape(b_size, T5_GRID_N, T5_GRID_N, T5_GRID_N),
                gamma=gamma0,
                d_coef=d0,
                n_diff_steps=T5_DIFF_STEPS,
                no_diffusion=no_diffusion,
                global_mean_only=global_mean_only,
            )
            c0_node = sample_box_cell_trilinear(c_grid_0, pos_tis)
        else:
            c_grid_0.zero_()
            c0_node = torch.zeros((b_size, n_tis), dtype=torch.float32, device=dev)

        if allow_ch1:
            q1 = sec_scale * s_sec[:, :, 1] * p_new
            s_flat1 = torch.zeros((b_size, T5_GRID_CELLS), dtype=torch.float32, device=dev)
            s_flat1.scatter_add_(1, vox_idx, q1)
            c_grid_1 = step_reaction_diffusion_3d(
                c_grid=c_grid_1,
                s_grid=s_flat1.reshape(b_size, T5_GRID_N, T5_GRID_N, T5_GRID_N),
                gamma=gamma1,
                d_coef=d1,
                n_diff_steps=T5_DIFF_STEPS,
                no_diffusion=no_diffusion,
                global_mean_only=global_mean_only,
            )
            c1_node = sample_box_cell_trilinear(c_grid_1, pos_tis)
        else:
            c_grid_1.zero_()
            c1_node = torch.zeros((b_size, n_tis), dtype=torch.float32, device=dev)

        c_node = torch.stack([c0_node, c1_node], dim=-1)  # [B, N_tis, 2]
        c_rms = (1.0 - lam_rms) * c_rms + lam_rms * (c_node * c_node)
        c_hat = torch.tanh(c_node * torch.rsqrt(c_rms + 1e-6))
        if not allow_ch0:
            c_hat[:, :, 0].zero_()
        if not allow_ch1:
            c_hat[:, :, 1].zero_()

        c0_spatial_acc = c0_spatial_acc + c_grid_0.std(dim=(1, 2, 3)).mean()
        c1_spatial_acc = c1_spatial_acc + c_grid_1.std(dim=(1, 2, 3)).mean()

        if step_idx % 8 == 0:
            c0_mean_trace.append(c_grid_0.mean(dim=(1, 2, 3)))
            c1_mean_trace.append(c_grid_1.mean(dim=(1, 2, 3)))
            s_trace.append(step_info["s"])
            good_trace.append(step_info["g_good"])
            bad_trace.append(step_info["g_bad"])
            dh_trace.append(dH)

        # Compact Shared-Base 4-GLU Local Plasticity
        if not no_plast:
            in_p = torch.gather(src_p, 1, nb_flat).reshape(b_size, n_tis, T5_K_IN)  # v0
            # Node-invariant parts of v = [p_in, p_new, dp, c_hat0, c_hat1, e, w] -> indices 1,2,3,4
            v_node = torch.stack([p_new, dp, c_hat[:, :, 0], c_hat[:, :, 1]], dim=-1)  # [B, N_tis, 4]
            pre_inv_a = torch.einsum("bnv,bmv->bnm", v_node, W_a[:, :, 1:5]) + b_a_eff
            pre_inv_b = torch.einsum("bnv,bmv->bnm", v_node, W_b[:, :, 1:5]) + b_b_eff

            # Edge-dependent parts -> indices 0, 5, 6
            v_edge = torch.stack([in_p, e, w], dim=-1)  # [B, N_tis, K, 3]
            Wa_edge = W_a[:, :, [0, 5, 6]]  # [B, 4, 3]
            Wb_edge = W_b[:, :, [0, 5, 6]]
            a_act = torch.tanh(pre_inv_a[:, :, None, :] + torch.einsum("bnkv,bmv->bnkm", v_edge, Wa_edge))
            b_act = torch.tanh(pre_inv_b[:, :, None, :] + torch.einsum("bnkv,bmv->bnkm", v_edge, Wb_edge))
            q = a_act * b_act  # [B, N_tis, K, 4]

            f_gate = torch.sigmoid(torch.einsum("bnkm,bgm->bnkg", q, W_f) + b_f_n[:, :, None, :])
            i_gate = torch.sigmoid(torch.einsum("bnkm,bgm->bnkg", q, W_i) + b_i_n[:, :, None, :])
            s_tilde = torch.tanh(torch.einsum("bnkm,bgm->bnkg", q, W_h) + b_h_n[:, :, None, :])

            e_next = torch.clamp(f_gate[..., 0] * e + i_gate[..., 0] * s_tilde[..., 0], -1.0, 1.0)
            w_next = torch.clamp(f_gate[..., 1] * w + i_gate[..., 1] * s_tilde[..., 1], 0.0, 1.0)

            if freeze_mid_plast:
                e = torch.cat([e[:, :n_mid, :], e_next[:, n_mid:, :]], dim=1)
                w = torch.cat([w[:, :n_mid, :], w_next[:, n_mid:, :]], dim=1)
            else:
                e = e_next
                w = w_next

        # Advance state (with optional periodic working-memory zeroing)
        if zero_h_mid and t > 0 and (t % pw.T5_ZERO_H_PERIOD == 0):
            u = torch.cat([torch.zeros_like(u_new[:, :n_mid]), u_new[:, n_mid:]], dim=1)
            h = torch.cat([torch.zeros_like(h_new[:, :n_mid]), h_new[:, n_mid:]], dim=1)
            p = torch.cat([torch.zeros_like(p_new[:, :n_mid]), p_new[:, n_mid:]], dim=1)
        else:
            u, h, p = u_new, h_new, p_new

        if rec_traj is not None and (t % max(1, int(traj_stride)) == 0):
            rec_traj.append(
                {
                    "t": int(t),
                    "x": float(world.x[0].item()),
                    "y": float(world.y[0].item()),
                    "th": float(world.th[0].item()),
                    "s": float(world.s[0].item()),
                    "u_flip": float(step_info["u_flip"][0].item()),
                    "s0_val": float(world.batch.s0_val[0].item()),
                    "g_good": float(step_info["g_good"][0].item()),
                    "g_bad": float(step_info["g_bad"][0].item()),
                    "dH": float(dH[0].item()),
                    "cx": world.cx[0].detach().cpu().tolist(),
                    "cy": world.cy[0].detach().cpu().tolist(),
                    "E": world.E[0].detach().cpu().tolist(),
                    "mot": h[0, n_mid : n_mid + T5_A_PORTS].detach().cpu().tolist(),
                    "c_grid_0": c_grid_0[0].detach().cpu().tolist(),
                    "c_grid_1": c_grid_1[0].detach().cpu().tolist(),
                    "h_mid_sample": h[0, : min(96, n_mid)].detach().cpu().tolist(),
                }
            )
        if step_callback is not None:
            step_callback(t, {"x_t": x_t, "h": h, "c_grid_0": c_grid_0, "c_grid_1": c_grid_1, "s": step_info["s"], "dH": dH})

    summary = world.summary()
    inv_steps = 1.0 / float(max(1, n_steps))
    fire_frac = fire_acc * inv_steps
    always_1_frac = always_1_mask.to(dtype=torch.float32).mean(dim=1)
    inhib_frac = (node_type[:, :n_mid] == 1).to(dtype=torch.float32).mean(dim=1)

    def _safe_corr(xs: list[torch.Tensor], ys: list[torch.Tensor]) -> float:
        if len(xs) < 3:
            return 0.0
        xt = torch.stack(xs, dim=1)  # [B, L]
        yt = torch.stack(ys, dim=1)
        xm = xt - xt.mean(dim=1, keepdim=True)
        ym = yt - yt.mean(dim=1, keepdim=True)
        num = (xm * ym).sum(dim=1)
        den = torch.sqrt((xm * xm).sum(dim=1) * (ym * ym).sum(dim=1)).clamp_min(1e-8)
        valid = (xm.std(dim=1) > 1e-6) & (ym.std(dim=1) > 1e-6)
        if not bool(valid.any().item()):
            return 0.0
        return float(torch.where(valid, num / den, torch.zeros_like(num)).mean().item())

    diag = {
        "fire_frac": float(fire_frac.mean().item()),
        "always_1_frac": float(always_1_frac.mean().item()),
        "inhib_frac": float(inhib_frac.mean().item()),
        "w_mid_mean": float(w[:, :n_mid, :].mean().item()),
        "w_mid_max": float(w[:, :n_mid, :].max().item()),
        "e_mid_abs_max": float(e[:, :n_mid, :].abs().max().item()),
        "c0_spatial_std": float((c0_spatial_acc * inv_steps).item()),
        "c1_spatial_std": float((c1_spatial_acc * inv_steps).item()),
        "c0_vs_s_corr": _safe_corr(c0_mean_trace, s_trace),
        "c1_vs_s_corr": _safe_corr(c1_mean_trace, s_trace),
        "c0_vs_bad_corr": _safe_corr(c0_mean_trace, bad_trace),
        "c1_vs_bad_corr": _safe_corr(c1_mean_trace, bad_trace),
        "c0_vs_dh_corr": _safe_corr(c0_mean_trace, dh_trace),
        "c1_vs_dh_corr": _safe_corr(c1_mean_trace, dh_trace),
        "gamma0_mean": float(gamma0.mean().item()),
        "gamma1_mean": float(gamma1.mean().item()),
        "D0_mean": float(d0.mean().item()),
        "D1_mean": float(d1.mean().item()),
    }

    return {
        "summary": summary,
        "diag": diag,
        "rec_rew": rec_rew,
        "rec_intero": rec_intero,
        "traj": rec_traj,
        "w_final": w,
        "e_final": e,
        "c_grid_0": c_grid_0,
        "c_grid_1": c_grid_1,
        "backend": active_backend,
    }


# ---------------------------------------------------------------------------
# GA Evaluation, Smoke Health Check, Pairing & Extended Robustness Suite
# ---------------------------------------------------------------------------

def _paired_comparison(arm_vals: Sequence[float], base_vals: Sequence[float]) -> dict[str, Any]:
    """Exact paired mean difference & permutation p-value (`<= 20` worlds)."""
    a = np.asarray(list(arm_vals), dtype=np.float64)
    b = np.asarray(list(base_vals), dtype=np.float64)
    diff = a - b
    n = len(diff)
    mean_d = float(np.mean(diff))
    std_d = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    if n <= 16:
        # Exact paired sign-flip test
        obs = abs(mean_d)
        cnt = 0
        total = 1 << n
        for mask in range(total):
            s = 0.0
            for i in range(n):
                s += diff[i] if ((mask >> i) & 1) else -diff[i]
            if abs(s / float(n)) >= obs - 1e-12:
                cnt += 1
        p_val = float(cnt) / float(total)
    else:
        rng = np.random.default_rng(12345)
        signs = np.where(rng.random((4096, n)) < 0.5, 1.0, -1.0)
        perm_means = np.abs((signs * diff[None, :]).mean(axis=1))
        p_val = float((perm_means >= abs(mean_d) - 1e-12).mean())
    return {
        "diff_mean": round(mean_d, 6),
        "diff_std": round(std_d, 6),
        "p_exact": p_val,
        "n_pairs": int(n),
    }


def _summarize_vec(vals: Sequence[float]) -> dict[str, float]:
    arr = np.asarray(list(vals), dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 6),
        "std": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 6),
        "min": round(float(arr.min()), 6),
        "max": round(float(arr.max()), 6),
    }


def _chunk_eval_genomes(
    *,
    genomes: torch.Tensor,
    world_seeds: Sequence[int],
    birth_seeds: Sequence[int],
    act_mode: str,
    n_mid: int,
    total_ticks: int,
    device: torch.device,
    backend: str,
    gpu_profile: str,
    chunk_size: int = 0,
) -> torch.Tensor:
    """Evaluate `G` genomes over `len(world_seeds)` balanced worlds returning mean `J_life [G]`."""
    g_n = int(genomes.shape[0])
    w_n = len(world_seeds)
    pols = pw.balanced_polarities(w_n)
    base_batch = pw.build_pond_satiety_batch(world_seeds, total_ticks=total_ticks, polarities=pols, device=device)

    eff_chunk = g_n if chunk_size <= 0 else max(1, int(chunk_size))
    out_scores = torch.empty((g_n,), dtype=torch.float32, device="cpu")
    for s_idx in range(0, g_n, eff_chunk):
        e_idx = min(g_n, s_idx + eff_chunk)
        m = e_idx - s_idx
        sub_g = genomes[s_idx:e_idx].to(device=device, dtype=torch.float32)
        rep_g = sub_g[:, None, :].expand(m, w_n, T5_DIM).reshape(m * w_n, T5_DIM)
        b_seeds = [int(birth_seeds[wi % len(birth_seeds)]) for _ in range(m) for wi in range(w_n)]
        dev_bufs = develop_t5_batch(raw_genomes=rep_g, birth_seeds=b_seeds, n_mid=n_mid, device=device)
        wb = pw.repeat_pond_satiety_batch(base_batch, m)
        res = run_t5_rollout(
            dev_bufs=dev_bufs, world_batch=wb, act_mode=act_mode, backend=backend, gpu_profile=gpu_profile,
        )
        j_mat = res["summary"]["J_life"].reshape(m, w_n).mean(dim=1)
        out_scores[s_idx:e_idx] = j_mat.detach().cpu()
    return out_scores


@torch.no_grad()
def evaluate_t5_with_ablations(
    *,
    genome: torch.Tensor,
    act_mode: str = "lif",
    n_mid: int = T5_DEFAULT_N_MID,
    world_seeds: Sequence[int] = T5_EVAL_WORLD_SEEDS,
    total_ticks: int = pw.T5_T_TOTAL,
    eval_reps: int = 2,
    include_extended: bool = True,
    device: torch.device,
    backend: str = "auto",
    gpu_profile: str = "auto",
) -> dict[str, Any]:
    """Run full blind eval + 15 surgical ablations + scaling/longevity/lesion robustness checks."""
    am = _normalize_act_mode(act_mode)
    w_seeds = [int(s) for s in world_seeds]
    n_w = len(w_seeds)
    n_r = max(1, int(eval_reps))
    pols = pw.balanced_polarities(n_w)
    base_batch = pw.build_pond_satiety_batch(w_seeds, total_ticks=total_ticks, polarities=pols, device=device)
    wb = pw.repeat_pond_satiety_batch(base_batch, n_r)

    g_b = genome.to(device=device, dtype=torch.float32).reshape(1, T5_DIM).expand(n_w * n_r, T5_DIM)
    b_seeds = [71_000 + r * 1000 + i for r in range(n_r) for i in range(n_w)]

    dev_main = develop_t5_batch(raw_genomes=g_b, birth_seeds=b_seeds, n_mid=n_mid, euclid_topo=False, device=device)
    dev_euc = develop_t5_batch(raw_genomes=g_b, birth_seeds=b_seeds, n_mid=n_mid, euclid_topo=True, device=device)

    def _run_arm(
        *,
        db: dict[str, Any] = dev_main,
        world_b: pw.PondSatietyBatch = wb,
        reps_override: int | None = None,
        shuf_intero: bool = False,
        lesion_frac: float = 0.0,
        record_traces: bool = False,
        **kw: Any,
    ) -> tuple[dict[str, Any], list[float], dict[str, float]]:
        use_r = n_r if reps_override is None else int(reps_override)
        use_b = n_w * use_r
        if use_b != int(db["b_size"]):
            db_u = develop_t5_batch(raw_genomes=g_b[:use_b], birth_seeds=b_seeds[:use_b], n_mid=int(db["n_mid"]), device=device)
            wb_u = pw.repeat_pond_satiety_batch(
                pw.build_pond_satiety_batch(w_seeds, total_ticks=world_b.total_ticks, polarities=pols, device=device), use_r,
            )
        else:
            db_u, wb_u = db, world_b

        shuf_t = None
        if shuf_intero:
            res_ref = run_t5_rollout(dev_bufs=db_u, world_batch=wb_u, act_mode=am, record_traces=True, backend=backend, gpu_profile=gpu_profile)
            ri = res_ref["rec_intero"]
            assert ri is not None
            perm = torch.randperm(wb_u.total_ticks, generator=torch.Generator(device="cpu").manual_seed(98765)).to(device=device)
            shuf_t = ri[:, perm, :].contiguous()

        les_m = None
        if lesion_frac > 0.0:
            n_m_cur = int(db_u["n_mid"])
            n_t_cur = int(db_u["n_tis"])
            les_m = torch.zeros((use_b, n_t_cur), dtype=torch.bool, device=device)
            lg = torch.Generator(device="cpu").manual_seed(54321)
            k_drop = max(1, int(round(lesion_frac * n_m_cur)))
            for bi in range(use_b):
                drop_idx = torch.randperm(n_m_cur, generator=lg)[:k_drop]
                les_m[bi, drop_idx] = True

        res = run_t5_rollout(
            dev_bufs=db_u,
            world_batch=wb_u,
            act_mode=am,
            shuf_intero_trace=shuf_t,
            lesion_mask=les_m,
            record_traces=record_traces,
            backend=backend,
            gpu_profile=gpu_profile,
            **kw,
        )
        summ = res["summary"]
        pw_j = [float(x) for x in summ["J_life"].reshape(use_r, n_w).mean(dim=0).tolist()]
        metrics_out: dict[str, Any] = {}
        for mk in ("J_life", "min_epoch_score", "flip_240", "mean_s", "in_band_frac", "satiety_selectivity", "patches_depleted", "mean_speed", "wall_frac"):
            vec = [float(x) for x in summ[mk].reshape(use_r, n_w).mean(dim=0).tolist()]
            metrics_out[mk] = _summarize_vec(vec)
        return metrics_out, pw_j, res["diag"]

    full_m, full_pw, full_diag = _run_arm()
    ablations: dict[str, Any] = {"full": {**full_m, "diag": full_diag}}

    arm_kwargs: dict[str, dict[str, Any]] = {
        "frozen_field": {"frozen_field": True},
        "no_diffusion": {"no_diffusion": True},
        "global_mean_only": {"global_mean_only": True},
        "no_ch0": {"no_ch0": True},
        "no_ch1": {"no_ch1": True},
        "no_plast": {"no_plast": True},
        "freeze_mid_plast": {"freeze_mid_plast": True},
        "omit_satiety": {"omit_satiety": True},
        "omit_intero": {"omit_intero": True},
        "shuf_intero": {"shuf_intero": True},
        "omit_body": {"omit_body": True},
        "zero_h_mid": {"zero_h_mid": True},
        "ablate_inhib": {"ablate_inhib": True},
        "euclid_topo": {"db": dev_euc},
        "omit_sens": {"omit_sens": True, "reps_override": 1},
    }
    for name in T5_ABLATION_ORDER:
        m_a, pw_a, diag_a = _run_arm(**arm_kwargs[name])
        ablations[name] = {
            "summary": {**m_a, "diag": diag_a},
            "delta_vs_full": _paired_comparison(pw_a, full_pw),
        }

    out: dict[str, Any] = {"ablations": ablations}
    if include_extended:
        # 1. Zero-shot brain scaling (N_mid = 192, 384, 768)
        scaling: dict[str, Any] = {}
        for nm in (192, 384, 768):
            if nm == int(n_mid):
                scaling[f"N{nm}"] = {"J_life": full_m["J_life"], "in_band_frac": full_m["in_band_frac"]}
            else:
                db_s = develop_t5_batch(raw_genomes=g_b[:n_w], birth_seeds=b_seeds[:n_w], n_mid=nm, device=device)
                wb_s = pw.build_pond_satiety_batch(w_seeds, total_ticks=total_ticks, polarities=pols, device=device)
                m_s, _, d_s = _run_arm(db=db_s, world_b=wb_s, reps_override=1)
                scaling[f"N{nm}"] = {"J_life": m_s["J_life"], "in_band_frac": m_s["in_band_frac"], "diag": d_s}

        # 2. 2x lifetime longevity (T = 2 * total_ticks)
        wb_2x = pw.build_pond_satiety_batch(w_seeds, total_ticks=2 * int(total_ticks), polarities=pols, device=device)
        m_2x, _, _ = _run_arm(db=develop_t5_batch(raw_genomes=g_b[:n_w], birth_seeds=b_seeds[:n_w], n_mid=n_mid, device=device), world_b=wb_2x, reps_override=1)

        # 3. 25% random middle-neuron lesion
        m_les, pw_les, _ = _run_arm(lesion_frac=0.25)
        j_full_mean = max(1e-8, abs(float(full_m["J_life"]["mean"])))
        ret_pct = 100.0 * float(m_les["J_life"]["mean"]) / j_full_mean
        out["extended"] = {
            "brain_scaling": scaling,
            "lifetime_2x": m_2x,
            "lesion_25pct": {
                "summary": m_les,
                "retention_pct": round(ret_pct, 2),
                "delta_vs_full": _paired_comparison(pw_les, full_pw),
            },
        }
    return out


# ---------------------------------------------------------------------------
# Built-in Smoke Verification (Zero Dark, LIF Goldilocks, Dual-Perm === 0.0, Causal Field)
# ---------------------------------------------------------------------------

def run_t5_smoke_checks(
    *,
    act_mode: str = "lif",
    n_mid: int = T5_DEFAULT_N_MID,
    device: torch.device,
    backend: str = "auto",
    gpu_profile: str = "auto",
) -> dict[str, Any]:
    am = _normalize_act_mode(act_mode)
    active_backend = resolve_t5_backend(backend, device=device, n_mid=n_mid)
    lo, hi = t5_init_bounds(am)
    g16 = sga.sample_wide_lhs(16, lo, hi, rng=torch.Generator(device="cpu").manual_seed(2026)).to(device=device)

    # Check gen=0 LIF/PosTanh Goldilocks health over 16 LHS genomes on short rollout
    t0 = time.perf_counter()
    db16 = develop_t5_batch(raw_genomes=g16, birth_seeds=[5101 + i for i in range(16)], n_mid=n_mid, device=device)
    assert db16["s_to_m_shortcuts"] == 0, f"Unexpected S->M shortcuts: {db16['s_to_m_shortcuts']}"
    wb16 = pw.build_pond_satiety_batch([5101 + (i % 4) for i in range(16)], total_ticks=120, device=device)
    res16 = run_t5_rollout(dev_bufs=db16, world_batch=wb16, act_mode=am, backend=active_backend, gpu_profile=gpu_profile)
    smoke_sec = time.perf_counter() - t0

    assert res16["diag"]["c0_spatial_std"] > 0.0, "Expected non-zero 3D field C0 spatial activity"
    assert res16["diag"]["c1_spatial_std"] > 0.0, "Expected non-zero 3D field C1 spatial activity"
    assert res16["diag"]["e_mid_abs_max"] <= 1.0 + 1e-6
    assert 0.0 <= res16["diag"]["w_mid_max"] <= 1.0 + 1e-6
    if am == "lif":
        assert 0.005 <= res16["diag"]["fire_frac"] <= 0.85, f"LIF fire_frac out of Goldilocks: {res16['diag']}"
        assert res16["diag"]["always_1_frac"] < 0.50, f"LIF always_1_frac too high: {res16['diag']}"

    # Zero-dark check (`omit_sens=True`) -> scores & energies strictly 0.0
    res_os = run_t5_rollout(
        dev_bufs=develop_t5_batch(raw_genomes=g16[:2], birth_seeds=[5101, 5102], n_mid=n_mid, device=device),
        world_batch=pw.build_pond_satiety_batch([5101, 5102], total_ticks=60, device=device),
        act_mode=am,
        omit_sens=True,
        backend=active_backend,
        gpu_profile=gpu_profile,
    )
    omit_sens_abs = float(res_os["summary"]["mean_speed"].abs().max().item()) + float(res_os["summary"]["eff_mean"].abs().max().item())
    assert omit_sens_abs == 0.0, f"Zero-dark violation: omit_sens_abs={omit_sens_abs}"

    # Exact dual_perm == 0.0 verification
    db_dp = develop_t5_batch(raw_genomes=g16[:2], birth_seeds=[5101, 5102], n_mid=n_mid, device=device)
    wb_dp = pw.build_pond_satiety_batch([5101, 5102], total_ticks=80, device=device)
    tau_s = [(i * 7 + 3) % T5_P_SENS for i in range(T5_P_SENS)]
    tau_m = [2, 0, 3, 1]
    db_dp_p = permute_t5_dev_bufs(db_dp, tau_s, tau_m)
    wb_dp_p = pw.permute_pond_satiety_ports(wb_dp, tau_s, tau_m)
    r_a = run_t5_rollout(dev_bufs=db_dp, world_batch=wb_dp, act_mode=am, record_traces=True, backend=active_backend, gpu_profile=gpu_profile)
    r_b = run_t5_rollout(dev_bufs=db_dp_p, world_batch=wb_dp_p, act_mode=am, record_traces=True, backend=active_backend, gpu_profile=gpu_profile)
    dual_perm_diff = float((r_a["rec_rew"] - r_b["rec_rew"]).abs().max().item())
    assert dual_perm_diff == 0.0, f"dual_perm_diff={dual_perm_diff} != 0.0"

    return {
        "act_mode": am,
        "device": str(device),
        "backend": active_backend,
        "n_mid": int(n_mid),
        "smoke_sec": round(smoke_sec, 4),
        "s_to_m_shortcuts": int(db16["s_to_m_shortcuts"]),
        "omit_sens_abs": omit_sens_abs,
        "dual_perm_diff": dual_perm_diff,
        "diag_16": {k: round(v, 5) for k, v in res16["diag"].items()},
    }


def _build_stream_t5(gen_idx: int, world_seeds: list[int], split: str, total_ticks: int, device: torch.device) -> list[int]:
    _ = (gen_idx, split, total_ticks, device)
    return list(world_seeds)


def train_t5_arm(
    *,
    act_mode: str = "lif",
    seed: int = 0,
    gens: int = 5120,
    n_pop: int = 192,
    n_dev: int = 4,
    total_ticks: int = 7200,
    n_mid: int = T5_DEFAULT_N_MID,
    milestones: Sequence[int] = (640, 1280, 2560, 5120),
    out_dir: Path,
    resume: bool = True,
    log_every: int = 10,
    device: torch.device,
    backend: str = "auto",
    gpu_profile: str = "auto",
    eval_reps: int = 2,
    chunk_size: int = 0,
) -> tuple[Path, dict[str, Any]]:
    """Train a T5 arm (`lif` or `postanh`) with `ga_spatial` and run milestone + final ablations."""
    am = _normalize_act_mode(act_mode)
    out_dir.mkdir(parents=True, exist_ok=True)
    arm_tag = f"t5_fish_{am}_chem3d"
    state_path = out_dir / f"{arm_tag}_s{seed}_state.pt"
    json_path = out_dir / f"{arm_tag}_s{seed}.json"

    lo, hi = t5_init_bounds(am)
    ms_results: dict[str, Any] = {}

    def _eval_batch(pop_x: torch.Tensor, world_seeds: list[int], birth_seeds: list[int], gen_idx: int) -> torch.Tensor:
        _ = gen_idx
        return _chunk_eval_genomes(
            genomes=pop_x,
            world_seeds=world_seeds,
            birth_seeds=birth_seeds,
            act_mode=am,
            n_mid=n_mid,
            total_ticks=total_ticks,
            device=device,
            backend=backend,
            gpu_profile=gpu_profile,
            chunk_size=chunk_size,
        )

    def _decode_summary(rep_x: torch.Tensor, pop_x: torch.Tensor) -> tuple[dict[str, Any], str]:
        _ = pop_x
        dec = decode_t5_genome(rep_x.reshape(1, T5_DIM))
        g0 = float(dec["gamma_field"][0, 0].item())
        g1 = float(dec["gamma_field"][0, 1].item())
        d0 = float(dec["D_field"][0, 0].item())
        d1 = float(dec["D_field"][0, 1].item())
        return (
            {"g0": round(g0, 4), "g1": round(g1, 4), "D0": round(d0, 4), "D1": round(d1, 4)},
            f"g=({g0:.3f},{g1:.3f}) D=({d0:.3f},{d1:.3f})",
        )

    def _milestone_cb(gen_i: int, rep_x: torch.Tensor, ms_meta: dict[str, Any]) -> None:
        ev = evaluate_t5_with_ablations(
            genome=rep_x, act_mode=am, n_mid=n_mid, total_ticks=total_ticks,
            eval_reps=1, include_extended=False, device=device, backend=backend, gpu_profile=gpu_profile,
        )
        ms_results[f"m{gen_i}"] = {"meta": ms_meta, **ev}

    best_g, tlog = sga.run_t5_spatial_ga(
        arm_tag=arm_tag,
        banner_title=f"T5 ({am.upper()})",
        world_tag=pw.T5_WORLD_ID,
        train_seed=int(seed),
        evo_gens=int(gens),
        n_pop=int(n_pop),
        n_dev=int(n_dev),
        total_ticks=int(total_ticks),
        init_low=lo,
        init_high=hi,
        device=device,
        state_out=state_path,
        resume=resume,
        log_every=log_every,
        milestone_gens=milestones,
        milestone_cb=_milestone_cb,
        val_dev_seeds=T5_VAL_DEV_SEEDS[:8],
        eval_batch_fn=_eval_batch,
        decode_summary_fn=_decode_summary,
        canonicalize_fn=canonicalize_t5_genome,
        build_stream_fn=_build_stream_t5,
    )

    final_eval = evaluate_t5_with_ablations(
        genome=best_g,
        act_mode=am,
        n_mid=n_mid,
        total_ticks=total_ticks,
        eval_reps=eval_reps,
        include_extended=True,
        device=device,
        backend=backend,
        gpu_profile=gpu_profile,
    )

    payload = sga.json_sanitize_t5(
        {
            "schema": "thetrybe_t5_chemfield_v1",
            "config": {
                "arm": arm_tag,
                "act_mode": am,
                "seed": int(seed),
                "gens": int(gens),
                "n_pop": int(n_pop),
                "n_dev": int(n_dev),
                "total_ticks": int(total_ticks),
                "n_mid": int(n_mid),
                "k_in": T5_K_IN,
                "dim": T5_DIM,
                "backend": resolve_t5_backend(backend, device=device, n_mid=n_mid),
                "gpu_profile": gpu_profile,
            },
            "train": {
                "best_genome": best_g.detach().cpu().tolist(),
                "best_val_score": tlog.get("final_val_dev_score"),
                "train_wall_sec": tlog.get("train_sec"),
                "mean_sec_per_gen": tlog.get("mean_sec_per_gen"),
                "tlog": tlog,
            },
            "milestones": ms_results,
            "final": final_eval,
        }
    )
    tmp = json_path.with_name(f".{json_path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, json_path)
    return json_path, payload


def main() -> None:
    parser = argparse.ArgumentParser(description="T5 3D Dual-Channel Chemical Field x pond_satiety Runner")
    parser.add_argument("--mode", choices=["smoke", "parity", "fast", "train", "eval"], default="smoke")
    parser.add_argument("--act", choices=["lif", "postanh"], default="lif")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gens", type=int, default=0)
    parser.add_argument("--n-pop", type=int, default=0)
    parser.add_argument("--n-dev", type=int, default=4)
    parser.add_argument("--total-ticks", type=int, default=0)
    parser.add_argument("--n-mid", type=int, default=T5_DEFAULT_N_MID)
    parser.add_argument("--milestones", type=str, default="640,1280,2560,5120")
    parser.add_argument("--eval-reps", type=int, default=2)
    parser.add_argument("--chunk-size", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--backend", choices=["auto", "cuda", "pytorch"], default="auto")
    parser.add_argument("--gpu-profile", type=str, default="auto")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out-dir", type=str, default=str(_LAB_DIR / "runs_t5"))
    parser.add_argument("--checkpoint", type=str, default="")
    args = parser.parse_args()

    dev = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    if args.mode == "smoke":
        res = run_t5_smoke_checks(act_mode=args.act, n_mid=args.n_mid, device=dev, backend=args.backend, gpu_profile=args.gpu_profile)
        print("T5 SMOKE PASS:", json.dumps(res, ensure_ascii=False))
        return
    if args.mode == "parity":
        import t5_nvrtc_kernel as t5_cuda
        rep = t5_cuda.verify_t5_cuda_parity(n_mid=args.n_mid, gpu_profile=args.gpu_profile)
        bench = t5_cuda.bench_t5_cuda_gen(act_mode=args.act, n_mid=args.n_mid, gpu_profile=args.gpu_profile)
        print("T5 PARITY PASS:", json.dumps({"parity": rep, "bench": bench}, indent=2, ensure_ascii=False))
        return
    if args.mode == "eval":
        if not args.checkpoint:
            raise ValueError("--checkpoint is required for --mode eval")
        ckpt = json.loads(Path(args.checkpoint).read_text(encoding="utf-8"))
        g_t = torch.tensor(ckpt["train"]["best_genome"], dtype=torch.float32)
        am = ckpt.get("config", {}).get("act_mode", args.act)
        nm = int(ckpt.get("config", {}).get("n_mid", args.n_mid))
        ev = evaluate_t5_with_ablations(
            genome=g_t, act_mode=am, n_mid=nm, eval_reps=args.eval_reps,
            device=dev, backend=args.backend, gpu_profile=args.gpu_profile,
        )
        print(json.dumps(ev, indent=2, ensure_ascii=False))
        return

    is_fast = args.mode == "fast"
    gens = int(args.gens) if args.gens > 0 else (4 if is_fast else 5120)
    n_pop = int(args.n_pop) if args.n_pop > 0 else (24 if is_fast else 192)
    tot = int(args.total_ticks) if args.total_ticks > 0 else (600 if is_fast else pw.T5_T_TOTAL)
    ms = () if is_fast else tuple(int(x) for x in args.milestones.split(",") if x.strip())

    jpath, payload = train_t5_arm(
        act_mode=args.act,
        seed=args.seed,
        gens=gens,
        n_pop=n_pop,
        n_dev=args.n_dev,
        total_ticks=tot,
        n_mid=args.n_mid,
        milestones=ms,
        out_dir=Path(args.out_dir),
        resume=bool(args.resume),
        log_every=args.log_every,
        device=dev,
        backend=args.backend,
        gpu_profile=args.gpu_profile,
        eval_reps=1 if is_fast else args.eval_reps,
        chunk_size=args.chunk_size,
    )
    f_full = payload["final"]["ablations"]["full"]
    print(f"T5 {args.mode.upper()} DONE -> {jpath} | J_life={f_full['J_life']['mean']:+.5f}", flush=True)


if __name__ == "__main__":
    main()
