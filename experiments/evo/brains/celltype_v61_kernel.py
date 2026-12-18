"""Celltype Graph V6.1 (`celltype_v61`) 1,633D Decoder, Diamond K_cand=64 Wiring, and Zero-Spill NVRTC Engine.

Implements the locked `V6.1` specification (`docs/experiments/06-celltype-graph/celltype-graph-v61.md`):
- Symmetric diamond 4-region white matter (`R0 <-> {R1, R2} <-> R3` plus `R1 <-> R2`, NO direct
  `R0 <-> R3` link): `R0/R3` have `16 proj`, `16 IN-bus`, `174` free internals (`@N_mid=768`),
  `R1/R2` have `24 proj`, `24 IN-bus`, `166` free internals (`N_tis = N_mid + 4` = `388 / 772 / 1156`,
  `680` free internals `@768`, zero `< 6`-hop shortcuts, `min_hops == 6 / Delta t = 5 ticks`).
- Exact `1,633D` genome (`port_dyn [0:5]` + `4 x 407D`) on unified `[-1, 1]^1633` LHS, with ONLY 3
  physical zero-point anchors: `b_i - 3.0`, `b_type - 0.5`, `g_theta - 0.7` (shared by `theta_mot`,
  `theta_glob`, and region `Exc/Inhib` `g_theta`).
- Local receptive field `K_cand = 64` Euclidean nearest legal sources (`d_tilde` normalized over
  the 64 candidates) + `f_wire (10->5->2)` Top-12 + 10-line deterministic port repair (scoring
  ports `p -> j` with `d_tilde = d_{p->j} / max(d_bar_local(j), 1e-8)` even if outside `j`'s
  64 nearest candidates), implemented in both PyTorch and fused zero-spill NVRTC CUDA kernels.
- `w0_mode = "sigmoid"` initial weights (`w0 = sigmoid(Delta_mu + sigma_w * eps) in (0, 1)`) and
  single-sided zeroable 1-Gate GRU weight target `w_{t+1} = (1 - i_1)*w_t + i_1*max(0, tanh(z_{h,1}))`.
- Pure-FP32 PyTorch reference rollout (`run_v61_rollout_torch`, safe `traj` `'shadow'` capture),
  zero-spill NVRTC `--fmad=false` CUDA rollout (`run_v61_rollout_cuda`), `world_sens_diff` helper
  comparing worlds `5201` vs `5202`, bit-exact chunk resumption, and zero-sync multi-GPU sharding.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
import ctypes
import math
import sys
import threading
import time
from typing import Any, Sequence

import torch

from experiments.evo.nvrtc_utils import (
    ALL_GPU_PROFILES,
    CudaModulePool,
    detect_gpu_profile,
    enforce_pure_fp32,
    get_cuda_occupancy,
    get_nvrtc_cache_dir,
    launch_cuda_kernel,
)
from experiments.evo.worlds import pond_v61


# ---------------------------------------------------------------------------
# Locked V6.1 Architectural Constants
# ---------------------------------------------------------------------------

_KERNEL_VERSION_TAG: str = "v61_diamond_4reg_lif_1gate_gru_postanh_fp32_v1"
_DEV_WIRE_VERSION_TAG: str = "v61_diamond_k64_dev_wire_repair_fp32_v1"

V61_R: int = 4
V61_B_LINK: int = 8
V61_PARTNERS: tuple[tuple[int, ...], ...] = ((1, 2), (0, 2, 3), (0, 1, 3), (1, 2))
V61_N_PROJ_REG: tuple[int, ...] = tuple(len(p) * V61_B_LINK for p in V61_PARTNERS)   # (16, 24, 24, 16)
V61_N_INBUS_REG: tuple[int, ...] = tuple(len(p) * V61_B_LINK for p in V61_PARTNERS)  # (16, 24, 24, 16)
V61_N_LOC: int = 2
V61_N_MOT: int = 2
V61_N_GLOB: int = 2
V61_P_SENS: int = int(getattr(pond_v61, "V61_P_SENS", 17))
V61_A_PORTS: int = int(getattr(pond_v61, "V61_A_PORTS", 2))
V61_G_GLOB: int = 2
V61_N_OUT: int = V61_N_MOT + V61_N_GLOB  # 4
V61_K_CAND: int = 64
V61_K_IN: int = 12
V61_T_TOTAL: int = int(getattr(pond_v61, "V61_T_TOTAL", 3600))
V61_ZERO_H_PERIOD: int = int(getattr(pond_v61, "V61_ZERO_H_PERIOD", 600))

V61_TYPE_EXC: int = 0
V61_TYPE_INHIB: int = 1
V61_N_CELL_TYPES: int = 2

V61_CELL_DIM: int = 55     # W1_c(24) + b1_c(6) + W2_c(18) + b2_c(3) + w_type(3) + b_type(1)
V61_DYN_DIM: int = 10      # [g_lam, g_theta, g_lp, g_sw] + W_node(2x3)
V61_WIRE_DIM: int = 66     # W1_w(50) + b1_w(5) + w2_a(5) + w2_mu(5) + b2_mu(1)
V61_PLAST_DIM: int = 100   # W_a(36) + b_a(4) + W_b(36) + b_b(4) + W_i(8) + b_i(2) + W_h(8) + b_h(2)
V61_TYPE_DIM: int = V61_DYN_DIM + V61_WIRE_DIM + V61_PLAST_DIM  # 176
V61_REG_DIM: int = V61_CELL_DIM + 2 * V61_TYPE_DIM  # 407
V61_PORT_DYN_DIM: int = 5  # [g_lam_p_S, g_lam_mot, g_theta_mot, g_lam_glob, g_theta_glob]
V61_DIM: int = V61_PORT_DYN_DIM + V61_R * V61_REG_DIM  # 1,633

V61_ANCHOR_BI: float = -3.0
V61_ANCHOR_BTYPE: float = -0.5
V61_ANCHOR_GTHETA: float = -0.7

DEFAULT_N_MID: int = 768
V61_N_MIDS: tuple[int, ...] = (384, 768, 1152)
ALL_V61_GPU_PROFILES: tuple[str, ...] = ALL_GPU_PROFILES

_INV_SQRT3_F32: float = 1.0 / math.sqrt(3.0)
_INV_SQRT5_F32: float = 1.0 / math.sqrt(5.0)
_INV_SQRT6_F32: float = 1.0 / math.sqrt(6.0)
_INV_SQRT10_F32: float = 1.0 / math.sqrt(10.0)

_POOL_LOCK = threading.RLock()
_DEV_WIRE_POOL = CudaModulePool()
_ROLLOUT_POOL = CudaModulePool()
_DEV_WIRE_CACHE: dict[tuple[Any, ...], tuple[ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, dict[str, Any]]] = {}
_SELECTED_KERNEL_CACHE: dict[tuple[Any, ...], tuple[ctypes.c_void_p, ctypes.c_void_p, dict[str, Any]]] = {}
_WORLD_SNIPPET_META_CACHE: dict[tuple[int, bool], dict[str, Any]] = {}
_BIRTH_NOISE_CACHE: OrderedDict[tuple[int, int, int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = OrderedDict()
_BIRTH_CACHE_LOCK = threading.RLock()
_MAX_BIRTH_CACHE: int = 2048
_FIXED_GEOM_CACHE: dict[tuple[int, str], dict[str, Any]] = {}


def validate_v61_n_mid(n_mid: int) -> tuple[int, int, tuple[int, int, int, int], int]:
    """Validate `n_mid` for V6.1 diamond topology and return `(n_mid, n_per_reg, n_int_reg, n_tis)`.

    Verifies `n_mid % 4 == 0`, per-region free internals `n_int_reg[r] >= 6`, and
    `K_cand (64) <= min_legal_src` across all regions (at `N_mid = 384`, `n_per_reg = 96`,
    `n_int_reg = (78, 70, 70, 78)`, and `min_legal_src = 95 >= 64`).
    """
    nm = int(n_mid)
    if nm % V61_R != 0:
        raise ValueError(f"V6.1 requires n_mid divisible by R={V61_R}, got n_mid={n_mid}")
    n_per_reg = nm // V61_R
    n_int_reg = tuple(n_per_reg - V61_N_PROJ_REG[r] - V61_N_LOC for r in range(V61_R))
    if n_per_reg < 32 or min(n_int_reg) < 6:
        raise ValueError(
            f"V6.1 requires n_per_reg = n_mid//4 >= 32 (min n_int >= 6), got n_mid={n_mid}, n_int_reg={n_int_reg}"
        )
    min_legal_src = min(
        (n_per_reg + (V61_N_OUT if r == 3 else 0)) - 1 for r in range(V61_R)
    )
    if min_legal_src < V61_K_CAND:
        raise ValueError(
            f"V6.1 requires min_legal_src >= V61_K_CAND={V61_K_CAND}, got {min_legal_src} at n_mid={n_mid}"
        )
    n_tis = nm + V61_N_OUT
    return nm, n_per_reg, (n_int_reg[0], n_int_reg[1], n_int_reg[2], n_int_reg[3]), n_tis


def _get_world_snippet(*, no_abl: bool = False) -> dict[str, Any]:
    key = (1, bool(no_abl))
    cached = _WORLD_SNIPPET_META_CACHE.get(key)
    if cached is not None:
        return cached
    snip = pond_v61.get_v61_cuda_world_snippet(body_mode="fish", act_mode="lif", no_abl=bool(no_abl))
    _WORLD_SNIPPET_META_CACHE[key] = snip
    return snip


def _dev_index(device: torch.device | str | int | None) -> int:
    if device is None:
        return torch.cuda.current_device() if torch.cuda.is_available() else 0
    if isinstance(device, int):
        return int(device)
    dev = torch.device(device)
    if dev.type != "cuda":
        return 0
    return torch.cuda.current_device() if dev.index is None else int(dev.index)


def _ensure_cuda_context(dev: torch.device) -> int:
    idx = _dev_index(dev)
    with torch.cuda.device(idx):
        _ = torch.cuda.current_stream(idx)
    return idx


def suggest_v61_chunk_trials(
    *,
    gpu_profile: str = "auto",
    total_ticks: int = V61_T_TOTAL,
    b_size: int = 768,
    n_mid: int = DEFAULT_N_MID,
    platform: str | None = None,
) -> int:
    """Select ticks per kernel launch: full-horizon on Linux/4090/sm120, WDDM `< 1.0s` safe on Windows."""
    tot = max(1, int(total_ticks))
    plat = sys.platform if platform is None else str(platform)
    prof = detect_gpu_profile(gpu_profile)
    if plat != "win32" or prof in ("sm120", "4090"):
        return tot

    nm, _, _, _ = validate_v61_n_mid(n_mid)
    b_eff = max(1, int(b_size))
    n_scale = max(0.5, float(nm) / float(DEFAULT_N_MID))
    # N_mid >= 768 executes in coalesced reg_mode=0; apply 2x stride penalty to keep WDDM launches < 1.0s
    stride_pen = 2.0 if nm >= DEFAULT_N_MID else 1.0
    work_budget = 600_000.0 / (n_scale * stride_pen)
    chunk = int(work_budget // float(b_eff))
    return max(60, min(tot, chunk))


def suggest_v61_max_eval_b(
    *,
    gpu_profile: str = "auto",
    n_dev: int = 4,
    n_reps: int = 1,
    n_mid: int = DEFAULT_N_MID,
    platform: str | None = None,
) -> int:
    """Return hardware-aligned organism batch size capacity for V6.1 candidate evaluation."""
    plat = sys.platform if platform is None else str(platform)
    prof = detect_gpu_profile(gpu_profile)
    nm, _, _, _ = validate_v61_n_mid(n_mid)
    per_cand = max(1, int(n_dev) * int(n_reps))
    if prof in ("sm120", "4090"):
        cap = 3072 if nm <= DEFAULT_N_MID else 1536
    elif prof == "l4":
        cap = 1536 if nm <= DEFAULT_N_MID else 768
    elif prof == "sm89" or plat == "win32":
        cap = 768 if nm <= DEFAULT_N_MID else 384
    else:
        cap = 768
    if per_cand >= cap:
        return per_cand
    return max(per_cand, (cap // per_cand) * per_cand)


def get_v61_gpu_profile_info(
    gpu_profile: str = "auto",
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Return structured GPU profile and capacity summary for V6.1 preflight and logs."""
    cuda_ok = torch.cuda.is_available()
    props = None
    if cuda_ok:
        dev_idx = _dev_index(device)
        props = torch.cuda.get_device_properties(dev_idx)
    prof = detect_gpu_profile(gpu_profile, props=props)
    info: dict[str, Any] = {
        "profile": prof,
        "platform": sys.platform,
        "cuda_available": bool(cuda_ok),
        "kernel_version_tag": _KERNEL_VERSION_TAG,
        "cache_dir": str(get_nvrtc_cache_dir()),
        "max_eval_b_n768": suggest_v61_max_eval_b(gpu_profile=prof, n_dev=4, n_reps=1, n_mid=768),
        "max_eval_b_n1152": suggest_v61_max_eval_b(gpu_profile=prof, n_dev=4, n_reps=1, n_mid=1152),
        "chunk_trials_n768": suggest_v61_chunk_trials(gpu_profile=prof, total_ticks=V61_T_TOTAL, b_size=768, n_mid=768),
        "chunk_trials_n1152": suggest_v61_chunk_trials(gpu_profile=prof, total_ticks=V61_T_TOTAL, b_size=384, n_mid=1152),
    }
    if props is not None:
        info.update({
            "device_name": str(props.name),
            "arch": f"sm_{int(props.major)}{int(props.minor)}",
            "major": int(props.major),
            "minor": int(props.minor),
            "sm_count": int(props.multi_processor_count),
            "total_memory_gb": round(float(props.total_memory) / float(1024 ** 3), 2),
        })
    else:
        info.update({
            "device_name": "cpu",
            "arch": "cpu",
            "major": 0,
            "minor": 0,
            "sm_count": 0,
            "total_memory_gb": 0.0,
        })
    return info


# ---------------------------------------------------------------------------
# 1,633D Genome Decoding & Symmetric Diamond Region Geometry
# ---------------------------------------------------------------------------


def decode_v61_genomes(raw_g: torch.Tensor) -> dict[str, Any]:
    """Decode unconstrained 1,633D genomes (`[1633]` or `[B, 1633]`) with the 3 physical zero-point anchors.

    Anchors baked into decoding:
    - `g_theta - 0.7` on `theta_mot`, `theta_glob`, and each region/type `g_theta`
    - `b_type - 0.5` on each region's type classification head
    - `b_i - 3.0` on each of the 8 `9D 4-GLU + 1-Gate GRU` input-gate biases
    """
    if int(raw_g.shape[-1]) != V61_DIM:
        raise ValueError(f"Expected {V61_DIM}D V6.1 genome, got shape {tuple(raw_g.shape)}")
    squeeze_out = raw_g.ndim == 1
    g = raw_g.unsqueeze(0) if squeeze_out else raw_g.reshape(-1, V61_DIM)
    b_size = int(g.shape[0])

    port_raw = g[:, 0:V61_PORT_DYN_DIM]
    port_dyn = {
        "g_lam_p_S": port_raw[:, 0],
        "lam_p_S": torch.sigmoid(port_raw[:, 0]),
        "g_lam_mot": port_raw[:, 1],
        "lam_mot": torch.sigmoid(port_raw[:, 1]),
        "g_theta_mot": port_raw[:, 2] + V61_ANCHOR_GTHETA,
        "theta_mot": torch.exp(port_raw[:, 2] + V61_ANCHOR_GTHETA),
        "g_lam_glob": port_raw[:, 3],
        "lam_glob": torch.sigmoid(port_raw[:, 3]),
        "g_theta_glob": port_raw[:, 4] + V61_ANCHOR_GTHETA,
        "theta_glob": torch.exp(port_raw[:, 4] + V61_ANCHOR_GTHETA),
    }

    regions: list[dict[str, Any]] = []
    for r in range(V61_R):
        off = V61_PORT_DYN_DIM + r * V61_REG_DIM
        gr = g[:, off : off + V61_REG_DIM]
        p = 0
        W1_c = gr[:, p : p + 24].reshape(b_size, 6, 4)
        p += 24
        b1_c = gr[:, p : p + 6]
        p += 6
        W2_c = gr[:, p : p + 18].reshape(b_size, 3, 6)
        p += 18
        b2_c = gr[:, p : p + 3]
        p += 3
        w_type = gr[:, p : p + 3]
        p += 3
        b_type_raw = gr[:, p]
        b_type = b_type_raw + V61_ANCHOR_BTYPE
        p += 1
        assert p == V61_CELL_DIM

        types_list: list[dict[str, torch.Tensor]] = []
        for _c in range(V61_N_CELL_TYPES):
            gt = gr[:, p : p + V61_TYPE_DIM]
            p += V61_TYPE_DIM
            q = 0
            g_lam = gt[:, q]
            g_theta_raw = gt[:, q + 1]
            g_theta = g_theta_raw + V61_ANCHOR_GTHETA
            g_lp = gt[:, q + 2]
            g_sw = gt[:, q + 3]
            q += 4
            W_node = gt[:, q : q + 6].reshape(b_size, 2, 3)
            q += 6
            assert q == V61_DYN_DIM

            wire_raw = gt[:, q : q + V61_WIRE_DIM]
            W1_w = gt[:, q : q + 50].reshape(b_size, 5, 10)
            q += 50
            b1_w = gt[:, q : q + 5]
            q += 5
            w2_a = gt[:, q : q + 5]
            q += 5
            w2_mu = gt[:, q : q + 5]
            q += 5
            b2_mu = gt[:, q]
            q += 1
            assert q == V61_DYN_DIM + V61_WIRE_DIM

            W_a = gt[:, q : q + 36].reshape(b_size, 4, 9)
            q += 36
            b_a = gt[:, q : q + 4]
            q += 4
            W_b = gt[:, q : q + 36].reshape(b_size, 4, 9)
            q += 36
            b_b = gt[:, q : q + 4]
            q += 4
            W_i = gt[:, q : q + 8].reshape(b_size, 2, 4)
            q += 8
            b_i_raw = gt[:, q : q + 2]
            b_i = b_i_raw + V61_ANCHOR_BI
            q += 2
            W_h = gt[:, q : q + 8].reshape(b_size, 2, 4)
            q += 8
            b_h = gt[:, q : q + 2]
            q += 2
            assert q == V61_TYPE_DIM

            plast_vec = torch.cat(
                [
                    W_a.reshape(b_size, 36),
                    b_a,
                    W_b.reshape(b_size, 36),
                    b_b,
                    W_i.reshape(b_size, 8),
                    b_i,
                    W_h.reshape(b_size, 8),
                    b_h,
                ],
                dim=1,
            ).contiguous()

            types_list.append({
                "g_lam": g_lam,
                "g_theta": g_theta,
                "g_theta_raw": g_theta_raw,
                "lam_p": torch.sigmoid(g_lp),
                "sigma_w": torch.exp(g_sw),
                "W_node": W_node,
                "wire_raw": wire_raw,
                "W1_w": W1_w,
                "b1_w": b1_w,
                "w2_a": w2_a,
                "w2_mu": w2_mu,
                "b2_mu": b2_mu,
                "W_a": W_a,
                "b_a": b_a,
                "W_b": W_b,
                "b_b": b_b,
                "W_i": W_i,
                "b_i": b_i,
                "b_i_raw": b_i_raw,
                "W_h": W_h,
                "b_h": b_h,
                "plast_vec": plast_vec,
            })
        assert p == V61_REG_DIM
        regions.append({
            "W1_c": W1_c,
            "b1_c": b1_c,
            "W2_c": W2_c,
            "b2_c": b2_c,
            "w_type": w_type,
            "b_type": b_type,
            "b_type_raw": b_type_raw,
            "types": types_list,
        })

    if squeeze_out:
        return {
            "port_dyn": {k: v[0] for k, v in port_dyn.items()},
            "regions": [
                {
                    **{k: (v[0] if k != "types" else [{tk: tv[0] for tk, tv in td.items()} for td in v]) for k, v in rd.items()}
                }
                for rd in regions
            ],
        }
    return {"port_dyn": port_dyn, "regions": regions}


decode_v61_genome = decode_v61_genomes


def _build_region_fixed_coords(r: int, device: torch.device) -> dict[str, Any]:
    """Cached fixed symmetric diamond read-only & port coordinates in region `r in [0, 1]^3`."""
    key = (int(r), str(device))
    cached = _FIXED_GEOM_CACHE.get(key)
    if cached is not None:
        return cached

    s_other = list(V61_PARTNERS[int(r)])
    n_partners = len(s_other)
    in_pts = []
    proj_pts = []
    for b_idx in range(n_partners):
        for c in range(V61_B_LINK):
            x = ((c % 4) + 0.5) / 4.0
            z = (float(b_idx) + (math.floor(c / 4) + 0.5) / 2.0) / float(n_partners)
            in_pts.append((x, 0.0, z))
            proj_pts.append((x, 1.0, z))

    pos_in = torch.tensor(in_pts, dtype=torch.float32, device=device)
    pos_proj = torch.tensor(proj_pts, dtype=torch.float32, device=device)
    pos_loc = torch.tensor([[0.35, 0.50, 1.0], [0.65, 0.50, 1.0]], dtype=torch.float32, device=device)

    out: dict[str, Any] = {
        "s_other": s_other,
        "pos_in": pos_in,
        "pos_proj": pos_proj,
        "pos_loc": pos_loc,
    }
    if r == 0:
        s_pts = []
        for s in range(16):
            y = ((s % 4) + 0.5) / 4.0
            z = (math.floor(s / 4) + 0.5) / 5.0
            s_pts.append((0.0, y, z))
        s_pts.append((0.0, 0.50, 0.90))
        out["pos_s"] = torch.tensor(s_pts, dtype=torch.float32, device=device)
    if r == 3:
        out["pos_mot"] = torch.tensor([[1.0, 0.35, 0.25], [1.0, 0.65, 0.25]], dtype=torch.float32, device=device)
        out["pos_glob"] = torch.tensor([[1.0, 0.35, 0.75], [1.0, 0.65, 0.75]], dtype=torch.float32, device=device)
    _FIXED_GEOM_CACHE[key] = out
    return out


def _sample_region_birth_noise_cpu(
    birth_seeds: Sequence[int],
    r: int,
    n_int: int,
    n_tis_r: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample/cache deterministic `(pos_int [U, n_int, 3], xi_int [U, n_int], eps_w [U, n_tis_r, 12])` on CPU."""
    b_cnt = len(birth_seeds)
    pos_out = torch.empty((b_cnt, n_int, 3), dtype=torch.float32)
    xi_out = torch.empty((b_cnt, n_int), dtype=torch.float32)
    eps_out = torch.empty((b_cnt, n_tis_r, V61_K_IN), dtype=torch.float32)

    missing_indices: dict[int, list[int]] = {}
    with _BIRTH_CACHE_LOCK:
        for bi, sd_raw in enumerate(birth_seeds):
            sd = int(sd_raw)
            ck = (sd, int(r), int(n_int), int(n_tis_r))
            hit = _BIRTH_NOISE_CACHE.get(ck)
            if hit is not None:
                _BIRTH_NOISE_CACHE.move_to_end(ck)
                pos_out[bi] = hit[0]
                xi_out[bi] = hit[1]
                eps_out[bi] = hit[2]
            else:
                missing_indices.setdefault(sd, []).append(bi)

    if missing_indices:
        new_items: list[tuple[tuple[int, int, int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = []
        for sd, idx_list in missing_indices.items():
            gen = torch.Generator(device="cpu").manual_seed(sd * 1009 + int(r) * 97 + 13)
            p_i = (0.02 + 0.96 * torch.rand((n_int, 3), generator=gen, dtype=torch.float32)).contiguous()
            x_i = torch.randn((n_int,), generator=gen, dtype=torch.float32).contiguous()
            e_w = torch.randn((n_tis_r, V61_K_IN), generator=gen, dtype=torch.float32).contiguous()
            for bi in idx_list:
                pos_out[bi] = p_i
                xi_out[bi] = x_i
                eps_out[bi] = e_w
            new_items.append(((sd, int(r), int(n_int), int(n_tis_r)), (p_i, x_i, e_w)))

        with _BIRTH_CACHE_LOCK:
            for ck, val in new_items:
                _BIRTH_NOISE_CACHE[ck] = val
                _BIRTH_NOISE_CACHE.move_to_end(ck)
                while len(_BIRTH_NOISE_CACHE) > _MAX_BIRTH_CACHE:
                    _BIRTH_NOISE_CACHE.popitem(last=False)

    return pos_out, xi_out, eps_out


# ---------------------------------------------------------------------------
# Zero-Spill NVRTC Developmental K_cand=64 Wiring + Port Repair CUDA Kernels
# ---------------------------------------------------------------------------


def build_v61_dev_wire_cuda_source(*, block_threads: int = 256, min_blks_per_sm: int = 2) -> str:
    """Build pure-FP32 V6.1 `K_cand = 64` Euclidean + `f_wire` Top-12 + 10-line port repair CUDA kernels."""
    bt = int(block_threads)
    mb = max(1, int(min_blks_per_sm))
    assert bt >= 32 and (bt % 32) == 0
    return f"""// version={_DEV_WIRE_VERSION_TAG}
#define V61_DEV_BT          {bt}
#define V61_DEV_MB          {mb}
#define V61_DEV_WARPS       ({bt} / 32)
#define V61_DEV_K_CAND      {V61_K_CAND}
#define V61_DEV_K_IN        {V61_K_IN}
#define V61_WIRE_HID        5
#define V61_WIRE_IN         10
#define V61_WIRE_DIM        {V61_WIRE_DIM}
#define V61_INV_SQRT10_F    {repr(_INV_SQRT10_F32)}f
#define V61_INV_SQRT5_F     {repr(_INV_SQRT5_F32)}f

__device__ __forceinline__ bool v61_dist_better(float d_a, int i_a, float d_b, int i_b) {{
    return (d_a < d_b) || (d_a == d_b && i_a < i_b);
}}

__device__ __forceinline__ bool v61_score_better(float s_a, int i_a, float s_b, int i_b) {{
    return (s_a > s_b) || (s_a == s_b && i_a < i_b);
}}

__device__ __forceinline__ void v61_warp_cmp_dist(
    float& d, int& src, int stride, bool want_better
) {{
    float od = __shfl_xor_sync(0xFFFFFFFFu, d, stride);
    int oi   = __shfl_xor_sync(0xFFFFFFFFu, src, stride);
    bool take_other = want_better ? v61_dist_better(od, oi, d, src) : v61_dist_better(d, src, od, oi);
    if (take_other) {{
        d = od;
        src = oi;
    }}
}}

__device__ __forceinline__ void v61_warp_bitonic_sort32_asc(
    float& d, int& src, int lane
) {{
    {{
        bool asc = ((lane & 2) == 0);
        v61_warp_cmp_dist(d, src, 1, ((lane & 1) == 0) == asc);
    }}
    {{
        bool asc = ((lane & 4) == 0);
        v61_warp_cmp_dist(d, src, 2, ((lane & 2) == 0) == asc);
        v61_warp_cmp_dist(d, src, 1, ((lane & 1) == 0) == asc);
    }}
    {{
        bool asc = ((lane & 8) == 0);
        v61_warp_cmp_dist(d, src, 4, ((lane & 4) == 0) == asc);
        v61_warp_cmp_dist(d, src, 2, ((lane & 2) == 0) == asc);
        v61_warp_cmp_dist(d, src, 1, ((lane & 1) == 0) == asc);
    }}
    {{
        bool asc = ((lane & 16) == 0);
        v61_warp_cmp_dist(d, src, 8, ((lane & 8) == 0) == asc);
        v61_warp_cmp_dist(d, src, 4, ((lane & 4) == 0) == asc);
        v61_warp_cmp_dist(d, src, 2, ((lane & 2) == 0) == asc);
        v61_warp_cmp_dist(d, src, 1, ((lane & 1) == 0) == asc);
    }}
    {{
        v61_warp_cmp_dist(d, src, 16, (lane & 16) == 0);
        v61_warp_cmp_dist(d, src, 8,  (lane & 8)  == 0);
        v61_warp_cmp_dist(d, src, 4,  (lane & 4)  == 0);
        v61_warp_cmp_dist(d, src, 2,  (lane & 2)  == 0);
        v61_warp_cmp_dist(d, src, 1,  (lane & 1)  == 0);
    }}
}}

__device__ __forceinline__ void v61_warp_bitonic_merge32_asc(
    float& d, int& src, int lane
) {{
    v61_warp_cmp_dist(d, src, 16, (lane & 16) == 0);
    v61_warp_cmp_dist(d, src, 8,  (lane & 8)  == 0);
    v61_warp_cmp_dist(d, src, 4,  (lane & 4)  == 0);
    v61_warp_cmp_dist(d, src, 2,  (lane & 2)  == 0);
    v61_warp_cmp_dist(d, src, 1,  (lane & 1)  == 0);
}}

__device__ __forceinline__ void v61_warp_cmp_top(
    float& sc, int& src, float& mu, int stride, bool want_better
) {{
    float os = __shfl_xor_sync(0xFFFFFFFFu, sc, stride);
    int oi   = __shfl_xor_sync(0xFFFFFFFFu, src, stride);
    float om = __shfl_xor_sync(0xFFFFFFFFu, mu, stride);
    bool take_other = want_better ? v61_score_better(os, oi, sc, src) : v61_score_better(sc, src, os, oi);
    if (take_other) {{
        sc = os;
        src = oi;
        mu = om;
    }}
}}

__device__ __forceinline__ void v61_warp_bitonic_sort32_desc(
    float& sc, int& src, float& mu, int lane
) {{
    {{
        bool asc = ((lane & 2) == 0);
        v61_warp_cmp_top(sc, src, mu, 1, ((lane & 1) == 0) == asc);
    }}
    {{
        bool asc = ((lane & 4) == 0);
        v61_warp_cmp_top(sc, src, mu, 2, ((lane & 2) == 0) == asc);
        v61_warp_cmp_top(sc, src, mu, 1, ((lane & 1) == 0) == asc);
    }}
    {{
        bool asc = ((lane & 8) == 0);
        v61_warp_cmp_top(sc, src, mu, 4, ((lane & 4) == 0) == asc);
        v61_warp_cmp_top(sc, src, mu, 2, ((lane & 2) == 0) == asc);
        v61_warp_cmp_top(sc, src, mu, 1, ((lane & 1) == 0) == asc);
    }}
    {{
        bool asc = ((lane & 16) == 0);
        v61_warp_cmp_top(sc, src, mu, 8, ((lane & 8) == 0) == asc);
        v61_warp_cmp_top(sc, src, mu, 4, ((lane & 4) == 0) == asc);
        v61_warp_cmp_top(sc, src, mu, 2, ((lane & 2) == 0) == asc);
        v61_warp_cmp_top(sc, src, mu, 1, ((lane & 1) == 0) == asc);
    }}
    {{
        v61_warp_cmp_top(sc, src, mu, 16, (lane & 16) == 0);
        v61_warp_cmp_top(sc, src, mu, 8,  (lane & 8)  == 0);
        v61_warp_cmp_top(sc, src, mu, 4,  (lane & 4)  == 0);
        v61_warp_cmp_top(sc, src, mu, 2,  (lane & 2)  == 0);
        v61_warp_cmp_top(sc, src, mu, 1,  (lane & 1)  == 0);
    }}
}}

__device__ __forceinline__ void v61_warp_bitonic_merge32_desc(
    float& sc, int& src, float& mu, int lane
) {{
    v61_warp_cmp_top(sc, src, mu, 16, (lane & 16) == 0);
    v61_warp_cmp_top(sc, src, mu, 8,  (lane & 8)  == 0);
    v61_warp_cmp_top(sc, src, mu, 4,  (lane & 4)  == 0);
    v61_warp_cmp_top(sc, src, mu, 2,  (lane & 2)  == 0);
    v61_warp_cmp_top(sc, src, mu, 1,  (lane & 1)  == 0);
}}

__device__ __forceinline__ void v61_eval_fwire(
    int src,
    float px_j, float py_j, float pz_j,
    float zx_j, float zy_j, float zz_j,
    const float* __restrict__ s_px, const float* __restrict__ s_py, const float* __restrict__ s_pz,
    const float* __restrict__ s_zx, const float* __restrict__ s_zy, const float* __restrict__ s_zz,
    const float* __restrict__ w1_w, const float* __restrict__ b1_w,
    const float* __restrict__ w2_a, const float* __restrict__ w2_mu, float b2_mu,
    float d_bar,
    bool euclid_topo,
    bool zero_birth_mu,
    float& out_sc,
    float& out_mu
) {{
    float dx = px_j - s_px[src];
    float dy = py_j - s_py[src];
    float dz = pz_j - s_pz[src];
    float d2 = (dx * dx + dy * dy) + dz * dz;
    float dist = sqrtf(fmaxf(d2, 1e-12f));
    if (euclid_topo && zero_birth_mu) {{
        out_sc = -dist;
        out_mu = 0.0f;
        return;
    }}
    float inv_d = (d2 > 1e-12f) ? rsqrtf(fmaxf(d2, 1e-12f)) : 0.0f;
    float e0 = s_zx[src];
    float e1 = s_zy[src];
    float e2 = s_zz[src];
    float e3 = zx_j;
    float e4 = zy_j;
    float e5 = zz_j;
    float e6 = dx * inv_d;
    float e7 = dy * inv_d;
    float e8 = dz * inv_d;
    float e9 = dist / d_bar;

    float acc_a = 0.0f;
    float acc_mu = 0.0f;
    #pragma unroll
    for (int h = 0; h < V61_WIRE_HID; ++h) {{
        const float* wr = w1_w + h * V61_WIRE_IN;
        float lin = e0 * wr[0] + e1 * wr[1] + e2 * wr[2] + e3 * wr[3] + e4 * wr[4]
                  + e5 * wr[5] + e6 * wr[6] + e7 * wr[7] + e8 * wr[8] + e9 * wr[9];
        float q = tanhf(V61_INV_SQRT10_F * lin + b1_w[h]);
        acc_a  += q * w2_a[h];
        acc_mu += q * w2_mu[h];
    }}
    out_sc = euclid_topo ? (-dist) : (V61_INV_SQRT5_F * acc_a);
    out_mu = zero_birth_mu ? 0.0f : (V61_INV_SQRT5_F * acc_mu + b2_mu);
}}

extern "C" __global__ void __launch_bounds__(V61_DEV_BT, V61_DEV_MB) v61_develop_region_wire(
    int B,
    int n_int,
    int n_ports_local,
    int n_tis_r,
    int n_src_r,
    int dev_flags,
    const float* __restrict__ pos_src,
    const float* __restrict__ z_src,
    const int* __restrict__ tis_type,
    const float* __restrict__ wire_params,
    int* __restrict__ top_local_idx_out,
    float* __restrict__ top_mu_out,
    float* __restrict__ sc_int_ports_out,
    float* __restrict__ mu_int_ports_out,
    int* __restrict__ p_deg_out
) {{
    int b = (int)blockIdx.x;
    if (b >= B) return;
    int tid = (int)threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    extern __shared__ float smem[];
    float* s_px   = smem;
    float* s_py   = s_px + n_src_r;
    float* s_pz   = s_py + n_src_r;
    float* s_zx   = s_pz + n_src_r;
    float* s_zy   = s_zx + n_src_r;
    float* s_zz   = s_zy + n_src_r;
    float* s_wire = s_zz + n_src_r;  // 2 * 66 = 132 floats

    const float* bp = pos_src + (size_t)b * (size_t)n_src_r * 3u;
    const float* bz = z_src   + (size_t)b * (size_t)n_src_r * 3u;
    for (int i = tid; i < n_src_r; i += V61_DEV_BT) {{
        s_px[i] = __ldg(&bp[i * 3 + 0]);
        s_py[i] = __ldg(&bp[i * 3 + 1]);
        s_pz[i] = __ldg(&bp[i * 3 + 2]);
        s_zx[i] = __ldg(&bz[i * 3 + 0]);
        s_zy[i] = __ldg(&bz[i * 3 + 1]);
        s_zz[i] = __ldg(&bz[i * 3 + 2]);
    }}
    const float* bwp = wire_params + (size_t)b * (size_t)(2 * V61_WIRE_DIM);
    if (tid < 2 * V61_WIRE_DIM) {{
        s_wire[tid] = __ldg(&bwp[tid]);
    }}
    __syncthreads();

    bool euclid_topo = (dev_flags & 1) != 0;
    bool zero_birth_mu = (dev_flags & 2) != 0;
    const float pos_inf = __int_as_float(0x7f800000);
    const float neg_inf = __int_as_float(0xff800000);
    const int sentinel_i = 0x7fffffff;

    int ty = (int)blockIdx.y;
    int ny = (int)gridDim.y;
    int j_start = (ty * n_tis_r) / ny;
    int j_end   = ((ty + 1) * n_tis_r) / ny;

    for (int j = j_start + warp_id; j < j_end; j += V61_DEV_WARPS) {{
        int self_src = n_ports_local + j;
        bool is_port_recv = (j >= n_int);
        int recv_type = __ldg(&tis_type[(size_t)b * (size_t)n_tis_r + (size_t)j]) & 1;
        const float* wp = s_wire + recv_type * V61_WIRE_DIM;
        const float* w1_w = wp;
        const float* b1_w = wp + 50;
        const float* w2_a = wp + 55;
        const float* w2_mu = wp + 60;
        float b2_mu = wp[65];

        float px_j = s_px[self_src];
        float py_j = s_py[self_src];
        float pz_j = s_pz[self_src];
        float zx_j = s_zx[self_src];
        float zy_j = s_zy[self_src];
        float zz_j = s_zz[self_src];

        // Pass 1: Exact K_cand = 64 nearest legal Euclidean sources (lo[0..31], hi[32..63])
        float lo_d = pos_inf;
        int   lo_s = sentinel_i;
        float hi_d = pos_inf;
        int   hi_s = sentinel_i;

        for (int base = 0; base < n_src_r; base += 32) {{
            int src = base + lane;
            bool legal = (src < n_src_r) && (src != self_src) && !(is_port_recv && src < n_ports_local);
            float cand_d = pos_inf;
            int   cand_s = sentinel_i;
            if (legal) {{
                float dx = px_j - s_px[src];
                float dy = py_j - s_py[src];
                float dz = pz_j - s_pz[src];
                float d2 = (dx * dx + dy * dy) + dz * dz;
                cand_d = sqrtf(fmaxf(d2, 1e-12f));
                cand_s = src;
            }}
            v61_warp_bitonic_sort32_asc(cand_d, cand_s, lane);
            if (base == 0) {{
                lo_d = cand_d;
                lo_s = cand_s;
            }} else if (base == 32) {{
                float rev_d = __shfl_sync(0xFFFFFFFFu, cand_d, 31 - lane);
                int   rev_s = __shfl_sync(0xFFFFFFFFu, cand_s, 31 - lane);
                bool rev_better = v61_dist_better(rev_d, rev_s, lo_d, lo_s);
                hi_d = rev_better ? lo_d : rev_d;
                hi_s = rev_better ? lo_s : rev_s;
                if (rev_better) {{
                    lo_d = rev_d;
                    lo_s = rev_s;
                }}
                v61_warp_bitonic_merge32_asc(lo_d, lo_s, lane);
                v61_warp_bitonic_merge32_asc(hi_d, hi_s, lane);
            }} else {{
                float cut_d = __shfl_sync(0xFFFFFFFFu, hi_d, 31);
                int   cut_s = __shfl_sync(0xFFFFFFFFu, hi_s, 31);
                float top_d = __shfl_sync(0xFFFFFFFFu, cand_d, 0);
                int   top_s = __shfl_sync(0xFFFFFFFFu, cand_s, 0);
                if (v61_dist_better(top_d, top_s, cut_d, cut_s)) {{
                    float rev_d = __shfl_sync(0xFFFFFFFFu, cand_d, 31 - lane);
                    int   rev_s = __shfl_sync(0xFFFFFFFFu, cand_s, 31 - lane);
                    float m_d = hi_d;
                    int   m_s = hi_s;
                    if (v61_dist_better(rev_d, rev_s, m_d, m_s)) {{
                        m_d = rev_d;
                        m_s = rev_s;
                    }}
                    v61_warp_bitonic_merge32_asc(m_d, m_s, lane);

                    float mrev_d = __shfl_sync(0xFFFFFFFFu, m_d, 31 - lane);
                    int   mrev_s = __shfl_sync(0xFFFFFFFFu, m_s, 31 - lane);
                    bool m_better = v61_dist_better(mrev_d, mrev_s, lo_d, lo_s);
                    hi_d = m_better ? lo_d : mrev_d;
                    hi_s = m_better ? lo_s : mrev_s;
                    if (m_better) {{
                        lo_d = mrev_d;
                        lo_s = mrev_s;
                    }}
                    v61_warp_bitonic_merge32_asc(lo_d, lo_s, lane);
                    v61_warp_bitonic_merge32_asc(hi_d, hi_s, lane);
                }}
            }}
        }}

        // Local candidate mean distance d_bar_local(j) over the K_cand = 64 nearest legal sources
        float sum_d = (lo_s < n_src_r ? lo_d : 0.0f) + (hi_s < n_src_r ? hi_d : 0.0f);
        int   cnt_k = (lo_s < n_src_r ? 1 : 0) + (hi_s < n_src_r ? 1 : 0);
        sum_d += __shfl_xor_sync(0xFFFFFFFFu, sum_d, 16);
        sum_d += __shfl_xor_sync(0xFFFFFFFFu, sum_d, 8);
        sum_d += __shfl_xor_sync(0xFFFFFFFFu, sum_d, 4);
        sum_d += __shfl_xor_sync(0xFFFFFFFFu, sum_d, 2);
        sum_d += __shfl_xor_sync(0xFFFFFFFFu, sum_d, 1);
        cnt_k += __shfl_xor_sync(0xFFFFFFFFu, cnt_k, 16);
        cnt_k += __shfl_xor_sync(0xFFFFFFFFu, cnt_k, 8);
        cnt_k += __shfl_xor_sync(0xFFFFFFFFu, cnt_k, 4);
        cnt_k += __shfl_xor_sync(0xFFFFFFFFu, cnt_k, 2);
        cnt_k += __shfl_xor_sync(0xFFFFFFFFu, cnt_k, 1);
        float d_bar = fmaxf(sum_d / fmaxf((float)cnt_k, 1.0f), 1e-8f);

        // Pass 2: Evaluate f_wire on the 64 candidates and merge Top-12
        float sc0 = neg_inf;
        float mu0 = 0.0f;
        if (lo_s < n_src_r) {{
            v61_eval_fwire(
                lo_s, px_j, py_j, pz_j, zx_j, zy_j, zz_j,
                s_px, s_py, s_pz, s_zx, s_zy, s_zz,
                w1_w, b1_w, w2_a, w2_mu, b2_mu, d_bar, euclid_topo, zero_birth_mu,
                sc0, mu0
            );
        }}
        float sc1 = neg_inf;
        float mu1 = 0.0f;
        if (hi_s < n_src_r) {{
            v61_eval_fwire(
                hi_s, px_j, py_j, pz_j, zx_j, zy_j, zz_j,
                s_px, s_py, s_pz, s_zx, s_zy, s_zz,
                w1_w, b1_w, w2_a, w2_mu, b2_mu, d_bar, euclid_topo, zero_birth_mu,
                sc1, mu1
            );
        }}
        v61_warp_bitonic_sort32_desc(sc0, lo_s, mu0, lane);
        v61_warp_bitonic_sort32_desc(sc1, hi_s, mu1, lane);

        float cut_sc = __shfl_sync(0xFFFFFFFFu, sc0, 11);
        int cut_src  = __shfl_sync(0xFFFFFFFFu, lo_s, 11);
        float top_new_sc = __shfl_sync(0xFFFFFFFFu, sc1, 0);
        int top_new_src  = __shfl_sync(0xFFFFFFFFu, hi_s, 0);
        if (v61_score_better(top_new_sc, top_new_src, cut_sc, cut_src)) {{
            float rev_sc = __shfl_sync(0xFFFFFFFFu, sc1, 31 - lane);
            int rev_src  = __shfl_sync(0xFFFFFFFFu, hi_s, 31 - lane);
            float rev_mu = __shfl_sync(0xFFFFFFFFu, mu1, 31 - lane);
            if (lane >= 16) {{
                sc0 = rev_sc;
                lo_s = rev_src;
                mu0 = rev_mu;
            }} else if (lane >= 12) {{
                sc0 = neg_inf;
                lo_s = sentinel_i;
                mu0 = 0.0f;
            }}
            v61_warp_bitonic_merge32_desc(sc0, lo_s, mu0, lane);
        }}

        if (lane < V61_DEV_K_IN) {{
            size_t out_off = ((size_t)b * (size_t)n_tis_r + (size_t)j) * (size_t)V61_DEV_K_IN + (size_t)lane;
            top_local_idx_out[out_off] = lo_s;
            top_mu_out[out_off] = mu0;
            if (!is_port_recv && lo_s < n_ports_local) {{
                atomicAdd(&p_deg_out[(size_t)b * (size_t)n_ports_local + (size_t)lo_s], 1);
            }}
        }}

        // Pass 3: Score all local ports (S + IN-bus) for deterministic port repair using d_bar_local(j)
        if (!is_port_recv) {{
            for (int p = lane; p < n_ports_local; p += 32) {{
                float p_sc = neg_inf;
                float p_mu = 0.0f;
                v61_eval_fwire(
                    p, px_j, py_j, pz_j, zx_j, zy_j, zz_j,
                    s_px, s_py, s_pz, s_zx, s_zy, s_zz,
                    w1_w, b1_w, w2_a, w2_mu, b2_mu, d_bar, euclid_topo, zero_birth_mu,
                    p_sc, p_mu
                );
                size_t poff = ((size_t)b * (size_t)n_int + (size_t)j) * (size_t)n_ports_local + (size_t)p;
                sc_int_ports_out[poff] = p_sc;
                mu_int_ports_out[poff] = p_mu;
            }}
        }}
    }}
}}

extern "C" __global__ void __launch_bounds__(V61_DEV_BT, 1) v61_repair_missing_ports(
    int B,
    int n_int,
    int n_ports_local,
    int n_tis_r,
    int* __restrict__ top_local_idx,
    float* __restrict__ top_mu,
    const float* __restrict__ sc_int_ports,
    const float* __restrict__ mu_int_ports,
    int* __restrict__ p_deg,
    int* __restrict__ repair_cnt_out
) {{
    int b = (int)blockIdx.x;
    if (b >= B) return;
    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int warp_id = tid >> 5;

    extern __shared__ int sh_i[];
    int* s_pdeg = sh_i;                        // n_ports_local ints
    int* s_miss = s_pdeg + n_ports_local;      // 1 int flag
    int* s_nb   = s_miss + 1;                  // n_int * 12 ints
    float* s_red_sc = reinterpret_cast<float*>(s_nb + n_int * V61_DEV_K_IN);  // V61_DEV_WARPS floats
    int* s_red_j    = reinterpret_cast<int*>(s_red_sc + V61_DEV_WARPS);       // V61_DEV_WARPS ints
    int* s_chosen   = s_red_j + V61_DEV_WARPS;                                // 2 ints: (best_j, slot_best)

    int* g_pdeg = p_deg + (size_t)b * (size_t)n_ports_local;
    if (tid == 0) {{
        *s_miss = 0;
    }}
    __syncthreads();

    if (tid < n_ports_local) {{
        int d = g_pdeg[tid];
        s_pdeg[tid] = d;
        if (d == 0) {{
            atomicAdd(s_miss, 1);
        }}
    }}
    __syncthreads();

    if (*s_miss == 0) return;

    int* g_nb = top_local_idx + (size_t)b * (size_t)n_tis_r * (size_t)V61_DEV_K_IN;
    float* g_mu = top_mu + (size_t)b * (size_t)n_tis_r * (size_t)V61_DEV_K_IN;
    const float* g_scp = sc_int_ports + (size_t)b * (size_t)n_int * (size_t)n_ports_local;
    const float* g_mup = mu_int_ports + (size_t)b * (size_t)n_int * (size_t)n_ports_local;

    int total_int_edges = n_int * V61_DEV_K_IN;
    for (int i = tid; i < total_int_edges; i += V61_DEV_BT) {{
        s_nb[i] = g_nb[i];
    }}
    __syncthreads();

    const float neg_inf = __int_as_float(0xff800000);
    int local_repairs = 0;

    for (int p_id = 0; p_id < n_ports_local; ++p_id) {{
        if (s_pdeg[p_id] != 0) continue;
        if (tid == 0) {{
            ++local_repairs;
            s_chosen[0] = -1;
            s_chosen[1] = V61_DEV_K_IN - 1;
        }}

        for (int sl_try = V61_DEV_K_IN - 1; sl_try >= 0; --sl_try) {{
            float best_sc = neg_inf;
            int best_j = 0x7fffffff;
            for (int j = tid; j < n_int; j += V61_DEV_BT) {{
                const int* row = s_nb + j * V61_DEV_K_IN;
                bool has_p = false;
                #pragma unroll
                for (int k = 0; k < V61_DEV_K_IN; ++k) {{
                    if (row[k] == p_id) has_p = true;
                }}
                if (!has_p) {{
                    int old_s = row[sl_try];
                    if (old_s >= n_ports_local || s_pdeg[old_s] > 1) {{
                        float sc = __ldg(&g_scp[(size_t)j * (size_t)n_ports_local + (size_t)p_id]);
                        if (v61_score_better(sc, j, best_sc, best_j)) {{
                            best_sc = sc;
                            best_j = j;
                        }}
                    }}
                }}
            }}
            for (int off = 16; off >= 1; off >>= 1) {{
                float osc = __shfl_down_sync(0xFFFFFFFFu, best_sc, off);
                int oj    = __shfl_down_sync(0xFFFFFFFFu, best_j, off);
                if (v61_score_better(osc, oj, best_sc, best_j)) {{
                    best_sc = osc;
                    best_j = oj;
                }}
            }}
            if (lane == 0) {{
                s_red_sc[warp_id] = best_sc;
                s_red_j[warp_id] = best_j;
            }}
            __syncthreads();

            if (tid == 0) {{
                float g_sc = neg_inf;
                int g_j = 0x7fffffff;
                for (int w = 0; w < V61_DEV_WARPS; ++w) {{
                    if (v61_score_better(s_red_sc[w], s_red_j[w], g_sc, g_j)) {{
                        g_sc = s_red_sc[w];
                        g_j = s_red_j[w];
                    }}
                }}
                if (g_j < n_int) {{
                    s_chosen[0] = g_j;
                    s_chosen[1] = sl_try;
                }}
            }}
            __syncthreads();

            if (s_chosen[0] >= 0) break;
        }}

        if (s_chosen[0] < 0) {{
            float best_sc = neg_inf;
            int best_j = 0x7fffffff;
            for (int j = tid; j < n_int; j += V61_DEV_BT) {{
                float sc = __ldg(&g_scp[(size_t)j * (size_t)n_ports_local + (size_t)p_id]);
                if (v61_score_better(sc, j, best_sc, best_j)) {{
                    best_sc = sc;
                    best_j = j;
                }}
            }}
            for (int off = 16; off >= 1; off >>= 1) {{
                float osc = __shfl_down_sync(0xFFFFFFFFu, best_sc, off);
                int oj    = __shfl_down_sync(0xFFFFFFFFu, best_j, off);
                if (v61_score_better(osc, oj, best_sc, best_j)) {{
                    best_sc = osc;
                    best_j = oj;
                }}
            }}
            if (lane == 0) {{
                s_red_sc[warp_id] = best_sc;
                s_red_j[warp_id] = best_j;
            }}
            __syncthreads();
            if (tid == 0) {{
                float g_sc = neg_inf;
                int g_j = 0x7fffffff;
                for (int w = 0; w < V61_DEV_WARPS; ++w) {{
                    if (v61_score_better(s_red_sc[w], s_red_j[w], g_sc, g_j)) {{
                        g_sc = s_red_sc[w];
                        g_j = s_red_j[w];
                    }}
                }}
                s_chosen[0] = (g_j < n_int) ? g_j : 0;
                s_chosen[1] = V61_DEV_K_IN - 1;
            }}
            __syncthreads();
        }}

        if (tid == 0) {{
            int jb = s_chosen[0];
            int sb = s_chosen[1];
            int old_s = s_nb[jb * V61_DEV_K_IN + sb];
            if (old_s < n_ports_local) {{
                s_pdeg[old_s] -= 1;
            }}
            s_pdeg[p_id] += 1;
            s_nb[jb * V61_DEV_K_IN + sb] = p_id;
            g_mu[(size_t)jb * (size_t)V61_DEV_K_IN + (size_t)sb] =
                __ldg(&g_mup[(size_t)jb * (size_t)n_ports_local + (size_t)p_id]);
        }}
        __syncthreads();
    }}

    for (int i = tid; i < total_int_edges; i += V61_DEV_BT) {{
        g_nb[i] = s_nb[i];
    }}
    if (tid < n_ports_local) {{
        g_pdeg[tid] = s_pdeg[tid];
    }}
    if (tid == 0 && repair_cnt_out != nullptr) {{
        repair_cnt_out[b] = local_repairs;
    }}
}}
"""


def _get_or_compile_v61_dev_wire_kernels(
    device: torch.device,
) -> tuple[ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, dict[str, Any]]:
    dev_idx = _ensure_cuda_context(device)
    props = torch.cuda.get_device_properties(dev_idx)
    maj, min_ = int(props.major), int(props.minor)
    cache_key = (dev_idx, maj, min_)
    with _POOL_LOCK:
        cached = _DEV_WIRE_CACHE.get(cache_key)
        if cached is not None:
            return cached

        for bt_try, mb_try in ((256, 2), (256, 1), (128, 1)):
            src = build_v61_dev_wire_cuda_source(block_threads=bt_try, min_blks_per_sm=mb_try)
            with torch.cuda.device(dev_idx):
                mod_w, fn_wire, attrs_w = _DEV_WIRE_POOL.get_or_compile(
                    key=("v61_dev_wire", dev_idx, bt_try, mb_try),
                    src=src,
                    func_name="v61_develop_region_wire",
                    prefix=f"v61dw_d{dev_idx}",
                    cu_name="celltype_v61_dev_wire.cu",
                    device=device,
                )
                _, fn_rep, attrs_rep = _DEV_WIRE_POOL.get_or_compile(
                    key=("v61_dev_repair", dev_idx, bt_try, mb_try),
                    src=src,
                    func_name="v61_repair_missing_ports",
                    prefix=f"v61dw_d{dev_idx}",
                    cu_name="celltype_v61_dev_wire.cu",
                    device=device,
                )
            ok_w = attrs_w["local_spill_bytes"] == 0 and 0 < attrs_w["num_regs"] <= 255
            ok_r = attrs_rep["local_spill_bytes"] == 0 and 0 < attrs_rep["num_regs"] <= 255
            if ok_w and ok_r:
                blks_w = get_cuda_occupancy(fn_wire, bt_try, 0)
                blks_r = get_cuda_occupancy(fn_rep, bt_try, 0)
                info = {
                    "kernel_wire": "v61_develop_region_wire",
                    "kernel_repair": "v61_repair_missing_ports",
                    "version_tag": _DEV_WIRE_VERSION_TAG,
                    "block_threads": int(bt_try),
                    "min_blks_per_sm": int(mb_try),
                    "wire_attrs": {**attrs_w, "active_blks_per_sm": int(blks_w)},
                    "repair_attrs": {**attrs_rep, "active_blks_per_sm": int(blks_r)},
                    "local_spill_bytes": max(int(attrs_w["local_spill_bytes"]), int(attrs_rep["local_spill_bytes"])),
                }
                res = (mod_w, fn_wire, fn_rep, info)
                _DEV_WIRE_CACHE[cache_key] = res
                return res

    raise RuntimeError("V6.1 developmental wiring CUDA kernels failed zero-spill gate.")


def get_v61_dev_wire_attrs(device: torch.device | str = "cuda") -> dict[str, Any]:
    """Return compiled hardware attributes for V6.1 developmental wiring & repair CUDA kernels."""
    enforce_pure_fp32()
    _, _, _, info = _get_or_compile_v61_dev_wire_kernels(torch.device(device))
    return dict(info)


# ---------------------------------------------------------------------------
# Full Brain Development (`develop_v61_batch`) — GPU CUDA & PyTorch Reference
# ---------------------------------------------------------------------------


def _eval_fwire_edges_torch(
    d_vec: torch.Tensor,
    d2: torch.Tensor,
    dist: torch.Tensor,
    d_bar: torch.Tensor,
    z_send: torch.Tensor,
    z_recv: torch.Tensor,
    wp_c: torch.Tensor,
    tt_recv: torch.Tensor,
    *,
    euclid_topo: bool,
    zero_birth_mu: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate `f_wire (10->5->2)` on `[bc, M_recv, M_cand]` edge tensors."""
    bc, m_recv, m_cand = dist.shape
    if euclid_topo and zero_birth_mu:
        return -dist, torch.zeros_like(dist)

    inv_d = torch.where(d2 > 1e-12, torch.rsqrt(d2.clamp_min(1e-12)), torch.zeros_like(d2))
    u_ij = d_vec * inv_d[..., None]
    d_tilde = dist / d_bar

    e_in = torch.cat([z_send, z_recv, u_ij, d_tilde[..., None]], dim=-1)
    e_flat = e_in.reshape(bc, m_recv * m_cand, 10)

    scores_pair = []
    dmus_pair = []
    for c in range(V61_N_CELL_TYPES):
        wpc = wp_c[:, c, :]
        w1_w = wpc[:, 0:50].reshape(bc, 5, 10)
        b1_w = wpc[:, 50:55]
        w2_a = wpc[:, 55:60]
        w2_mu = wpc[:, 60:65]
        b2_mu = wpc[:, 65]
        h_w = torch.tanh(_INV_SQRT10_F32 * torch.bmm(e_flat, w1_w.transpose(1, 2)) + b1_w[:, None, :])
        sc_c = (_INV_SQRT5_F32 * torch.bmm(h_w, w2_a[:, :, None]).squeeze(-1)).reshape(bc, m_recv, m_cand)
        if zero_birth_mu:
            mu_c = torch.zeros_like(sc_c)
        else:
            mu_c = (_INV_SQRT5_F32 * torch.bmm(h_w, w2_mu[:, :, None]).squeeze(-1) + b2_mu[:, None]).reshape(bc, m_recv, m_cand)
        scores_pair.append(sc_c)
        dmus_pair.append(mu_c)

    is_inh_t = (tt_recv == 1)[:, :, None]
    sc_out = -dist if euclid_topo else torch.where(is_inh_t, scores_pair[1], scores_pair[0])
    mu_out = torch.where(is_inh_t, dmus_pair[1], dmus_pair[0])
    return sc_out, mu_out


def _develop_region_wire_v61_torch(
    *,
    pos_src: torch.Tensor,
    z_src: torch.Tensor,
    tis_type: torch.Tensor,
    wire_params: torch.Tensor,
    n_int: int,
    n_ports_local: int,
    n_tis_r: int,
    n_src_r: int,
    k_cand: int,
    euclid_topo: bool,
    zero_birth_mu: bool,
) -> tuple[torch.Tensor, torch.Tensor, int, int, int, int]:
    """Pure-FP32 PyTorch `K_cand` nearest legal sources + `f_wire` Top-12 + exact 10-line port repair."""
    b_tot = int(pos_src.shape[0])
    dev = pos_src.device

    pos_tis = pos_src[:, n_ports_local:, :]
    z_tis = z_src[:, n_ports_local:, :]

    legal_mask = torch.ones((n_tis_r, n_src_r), dtype=torch.bool, device=dev)
    ti_ar = torch.arange(n_tis_r, device=dev)
    legal_mask[ti_ar, n_ports_local + ti_ar] = False
    legal_mask[n_int:, :n_ports_local] = False
    kc = min(int(k_cand), int(legal_mask.sum(dim=-1).min().item()))

    chunk_b = min(b_tot, 64) if dev.type == "cuda" else b_tot
    top_idx_parts: list[torch.Tensor] = []
    top_mu_parts: list[torch.Tensor] = []
    sc_int_parts: list[torch.Tensor] = []
    mu_int_parts: list[torch.Tensor] = []

    for st in range(0, b_tot, chunk_b):
        ed = min(b_tot, st + chunk_b)
        bc = ed - st
        p_s = pos_src[st:ed]
        p_t = pos_tis[st:ed]
        z_s = z_src[st:ed]
        z_t = z_tis[st:ed]
        tt_c = tis_type[st:ed]
        wp_c = wire_params[st:ed]

        d_vec_full = p_t[:, :, None, :] - p_s[:, None, :, :]
        d2_full = (d_vec_full * d_vec_full).sum(dim=-1)
        dist_full = torch.sqrt(d2_full.clamp_min(1e-12))
        dist_masked = torch.where(legal_mask[None, :, :], dist_full, torch.full_like(dist_full, float("inf")))

        # Nearest kc Euclidean legal sources (stable sort breaks distance ties by smaller src idx)
        _, dist_order = torch.sort(dist_masked, dim=-1, descending=False, stable=True)
        cand_src_unsorted = dist_order[:, :, :kc]
        # Sort kc candidates by src idx ascending so stable sort on f_wire breaks ties by smaller src idx
        cand_src, _ = torch.sort(cand_src_unsorted, dim=-1, descending=False)

        cand_dist = torch.gather(dist_full, 2, cand_src)
        d_bar = cand_dist.mean(dim=-1, keepdim=True).clamp_min(1e-8)

        cand_src_3 = cand_src[..., None].expand(bc, n_tis_r, kc, 3)
        p_s_cand = torch.gather(p_s[:, None, :, :].expand(bc, n_tis_r, n_src_r, 3), 2, cand_src_3)
        d_vec_cand = p_t[:, :, None, :] - p_s_cand
        d2_cand = (d_vec_cand * d_vec_cand).sum(dim=-1)
        z_send_cand = torch.gather(z_s[:, None, :, :].expand(bc, n_tis_r, n_src_r, 3), 2, cand_src_3)
        z_recv_cand = z_t[:, :, None, :].expand(bc, n_tis_r, kc, 3)

        cand_sc, cand_mu = _eval_fwire_edges_torch(
            d_vec_cand, d2_cand, cand_dist, d_bar, z_send_cand, z_recv_cand, wp_c, tt_c,
            euclid_topo=euclid_topo, zero_birth_mu=zero_birth_mu,
        )

        _, top_pos = torch.sort(cand_sc, dim=-1, descending=True, stable=True)
        top_pos_12 = top_pos[:, :, :V61_K_IN]
        top_idx_c = torch.gather(cand_src, 2, top_pos_12).contiguous()
        top_mu_c = torch.gather(cand_mu, 2, top_pos_12).contiguous()

        top_idx_parts.append(top_idx_c)
        top_mu_parts.append(top_mu_c)

        # Evaluate f_wire(p -> j) for ALL local ports p on free internal j using d_bar_local(j)
        d_vec_p = d_vec_full[:, :n_int, :n_ports_local, :]
        d2_p = d2_full[:, :n_int, :n_ports_local]
        dist_p = dist_full[:, :n_int, :n_ports_local]
        d_bar_int = d_bar[:, :n_int, :]
        z_send_p = z_s[:, None, :n_ports_local, :].expand(bc, n_int, n_ports_local, 3)
        z_recv_p = z_t[:, :n_int, None, :].expand(bc, n_int, n_ports_local, 3)
        sc_p, mu_p = _eval_fwire_edges_torch(
            d_vec_p, d2_p, dist_p, d_bar_int, z_send_p, z_recv_p, wp_c, tt_c[:, :n_int],
            euclid_topo=euclid_topo, zero_birth_mu=zero_birth_mu,
        )
        sc_int_parts.append(sc_p.detach().cpu())
        mu_int_parts.append(mu_p.detach().cpu())

    top_idx = torch.cat(top_idx_parts, dim=0)
    top_mu = torch.cat(top_mu_parts, dim=0)
    shortcut_cnt = int((top_idx[:, n_int:, :] < n_ports_local).sum().item())

    top_idx_cpu = top_idx.detach().cpu()
    top_mu_cpu = top_mu.detach().cpu()
    sc_int_cpu = torch.cat(sc_int_parts, dim=0)
    mu_int_cpu = torch.cat(mu_int_parts, dim=0)

    port_repair_cnt = 0
    deg_min_p0 = 999
    deg_min_p1 = 999

    for bi in range(b_tot):
        nb_int = top_idx_cpu[bi, :n_int].tolist()
        p_deg = [0] * n_ports_local
        for j in range(n_int):
            for s_id in nb_int[j]:
                if s_id < n_ports_local:
                    p_deg[s_id] += 1
        missing = [p_i for p_i, d in enumerate(p_deg) if d == 0]
        if missing:
            port_repair_cnt += len(missing)
            for p_id in missing:
                order_j = torch.argsort(sc_int_cpu[bi, :, p_id], descending=True, stable=True).tolist()
                j_best, slot_best = order_j[0], V61_K_IN - 1
                found_rep = False
                for sl_try in range(V61_K_IN - 1, -1, -1):
                    for j in order_j:
                        row_j = nb_int[j]
                        if p_id in row_j:
                            continue
                        old_s = row_j[sl_try]
                        if old_s >= n_ports_local or p_deg[old_s] > 1:
                            j_best, slot_best, found_rep = j, sl_try, True
                            break
                    if found_rep:
                        break
                old_s = nb_int[j_best][slot_best]
                if old_s < n_ports_local:
                    p_deg[old_s] -= 1
                p_deg[p_id] += 1
                nb_int[j_best][slot_best] = p_id
                top_idx_cpu[bi, j_best, slot_best] = p_id
                top_mu_cpu[bi, j_best, slot_best] = mu_int_cpu[bi, j_best, p_id]

        if n_ports_local > max(V61_N_INBUS_REG):
            deg_min_p0 = min(deg_min_p0, min(p_deg[:V61_P_SENS]))
            deg_min_p1 = min(deg_min_p1, min(p_deg[V61_P_SENS:]))
        else:
            deg_min_p1 = min(deg_min_p1, min(p_deg))

    return (
        top_idx_cpu.to(device=dev, dtype=torch.int32),
        top_mu_cpu.to(device=dev, dtype=torch.float32),
        port_repair_cnt,
        shortcut_cnt,
        deg_min_p0,
        deg_min_p1,
    )


def _develop_region_wire_v61_cuda(
    *,
    pos_src: torch.Tensor,
    z_src: torch.Tensor,
    tis_type: torch.Tensor,
    wire_params: torch.Tensor,
    n_int: int,
    n_ports_local: int,
    n_tis_r: int,
    n_src_r: int,
    euclid_topo: bool,
    zero_birth_mu: bool,
) -> tuple[torch.Tensor, torch.Tensor, int, int, int, int]:
    """Run fused CUDA `v61_develop_region_wire` + `v61_repair_missing_ports` for one region."""
    b_tot = int(pos_src.shape[0])
    dev = pos_src.device
    dev_idx = _ensure_cuda_context(dev)
    _, fn_wire, fn_rep, info = _get_or_compile_v61_dev_wire_kernels(dev)
    bt = int(info["block_threads"])

    top_idx = torch.empty((b_tot, n_tis_r, V61_K_IN), dtype=torch.int32, device=dev)
    top_mu = torch.empty((b_tot, n_tis_r, V61_K_IN), dtype=torch.float32, device=dev)
    sc_int_ports = torch.empty((b_tot, n_int, n_ports_local), dtype=torch.float32, device=dev)
    mu_int_ports = torch.empty((b_tot, n_int, n_ports_local), dtype=torch.float32, device=dev)
    p_deg = torch.zeros((b_tot, n_ports_local), dtype=torch.int32, device=dev)
    repair_cnt = torch.zeros((b_tot,), dtype=torch.int32, device=dev)

    if b_tot > 0:
        pos_c = pos_src.contiguous()
        z_c = z_src.contiguous()
        tt_c = tis_type.to(dtype=torch.int32).contiguous()
        wp_c = wire_params.contiguous()
        dev_flags = (1 if euclid_topo else 0) | (2 if zero_birth_mu else 0)

        stream_h = int(torch.cuda.current_stream(dev_idx).cuda_stream)
        ny = 4 if n_tis_r >= 96 else 2

        c_B = ctypes.c_int(b_tot)
        c_n_int = ctypes.c_int(n_int)
        c_n_pl = ctypes.c_int(n_ports_local)
        c_n_tis = ctypes.c_int(n_tis_r)
        c_n_src = ctypes.c_int(n_src_r)
        c_dflags = ctypes.c_int(dev_flags)
        p_pos = ctypes.c_void_p(int(pos_c.data_ptr()))
        p_z = ctypes.c_void_p(int(z_c.data_ptr()))
        p_tt = ctypes.c_void_p(int(tt_c.data_ptr()))
        p_wp = ctypes.c_void_p(int(wp_c.data_ptr()))
        p_topi = ctypes.c_void_p(int(top_idx.data_ptr()))
        p_topm = ctypes.c_void_p(int(top_mu.data_ptr()))
        p_scp = ctypes.c_void_p(int(sc_int_ports.data_ptr()))
        p_mup = ctypes.c_void_p(int(mu_int_ports.data_ptr()))
        p_deg_ptr = ctypes.c_void_p(int(p_deg.data_ptr()))
        p_rep_ptr = ctypes.c_void_p(int(repair_cnt.data_ptr()))

        shm_wire = (6 * n_src_r + 2 * V61_WIRE_DIM) * 4
        w_args = (
            c_B, c_n_int, c_n_pl, c_n_tis, c_n_src, c_dflags,
            p_pos, p_z, p_tt, p_wp,
            p_topi, p_topm, p_scp, p_mup, p_deg_ptr,
        )
        w_params = (ctypes.c_void_p * len(w_args))(*(ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in w_args))
        with torch.cuda.device(dev_idx):
            launch_cuda_kernel(
                fn_wire,
                grid=(b_tot, ny, 1),
                block=(bt, 1, 1),
                kernel_params=w_params,
                shared_mem_bytes=shm_wire,
                stream=stream_h,
            )

        n_warps = bt // 32
        shm_rep = (n_ports_local + 1 + n_int * V61_K_IN + 2 * n_warps + 2) * 4
        r_args = (
            c_B, c_n_int, c_n_pl, c_n_tis,
            p_topi, p_topm, p_scp, p_mup, p_deg_ptr, p_rep_ptr,
        )
        r_params = (ctypes.c_void_p * len(r_args))(*(ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in r_args))
        with torch.cuda.device(dev_idx):
            launch_cuda_kernel(
                fn_rep,
                grid=(b_tot, 1, 1),
                block=(bt, 1, 1),
                kernel_params=r_params,
                shared_mem_bytes=shm_rep,
                stream=stream_h,
            )

    shortcut_cnt = int((top_idx[:, n_int:, :] < n_ports_local).sum().item())
    port_repair_cnt = int(repair_cnt.sum().item())
    if n_ports_local > max(V61_N_INBUS_REG):
        deg_min_p0 = int(p_deg[:, :V61_P_SENS].min().item()) if b_tot > 0 else 999
        deg_min_p1 = int(p_deg[:, V61_P_SENS:].min().item()) if b_tot > 0 else 999
    else:
        deg_min_p0 = 999
        deg_min_p1 = int(p_deg.min().item()) if b_tot > 0 else 999

    return top_idx, top_mu, port_repair_cnt, shortcut_cnt, deg_min_p0, deg_min_p1


@torch.no_grad()
def develop_v61_batch(
    genomes: torch.Tensor,
    *,
    birth_seeds: Sequence[int] | int = 42,
    n_mid: int = DEFAULT_N_MID,
    k_cand: int = V61_K_CAND,
    w0_mode: str = "sigmoid",
    euclid_topo: bool = False,
    zero_birth_mu: bool | None = None,
    device: torch.device | str | None = None,
    use_cuda_dev: bool = True,
) -> dict[str, Any]:
    """Develop `[B, 1633]` (or `[1633]`) genomes into V6.1 symmetric diamond 4-region tissue buffers."""
    enforce_pure_fp32()
    nm, n_per_reg, n_int_reg, n_tis = validate_v61_n_mid(n_mid)
    kc = int(k_cand)
    if kc < V61_K_IN:
        raise ValueError(f"V6.1 requires k_cand >= K_in={V61_K_IN}, got k_cand={kc}")
    wm = str(w0_mode).strip().lower()
    if wm not in ("sigmoid", "pos_tanh"):
        raise ValueError(f"Unsupported w0_mode={w0_mode!r}; expected 'sigmoid' or 'pos_tanh'")
    n_global_src = V61_P_SENS + n_tis

    g_in = genomes.unsqueeze(0) if genomes.ndim == 1 else genomes.reshape(-1, V61_DIM)
    b_tot = int(g_in.shape[0])
    if int(g_in.shape[-1]) != V61_DIM:
        raise ValueError(f"Expected {V61_DIM}D V6.1 genome, got shape {tuple(genomes.shape)}")

    dev = g_in.device if device is None else torch.device(device)
    g = g_in.to(device=dev, dtype=torch.float32).contiguous()

    if isinstance(birth_seeds, int):
        b_seeds_l = [int(birth_seeds) + i for i in range(b_tot)]
    else:
        b_seeds_l = [int(s) for s in birth_seeds]
        if len(b_seeds_l) == 1 and b_tot > 1:
            b_seeds_l = [b_seeds_l[0] for _ in range(b_tot)]
        elif len(b_seeds_l) != b_tot:
            raise ValueError(f"birth_seeds length {len(b_seeds_l)} != batch size {b_tot}")

    eff_zero_mu = bool(euclid_topo) if zero_birth_mu is None else bool(zero_birth_mu)
    dec = decode_v61_genomes(g)

    nb_src_global = torch.zeros((b_tot, n_tis, V61_K_IN), dtype=torch.int32, device=dev)
    nb_is_inh = torch.zeros((b_tot, n_tis, V61_K_IN), dtype=torch.bool, device=dev)
    nb_is_bus = torch.zeros((b_tot, n_tis, V61_K_IN), dtype=torch.bool, device=dev)
    W0 = torch.zeros((b_tot, n_tis, V61_K_IN), dtype=torch.float32, device=dev)
    lam_u = torch.zeros((b_tot, n_tis), dtype=torch.float32, device=dev)
    theta_u = torch.zeros((b_tot, n_tis), dtype=torch.float32, device=dev)
    lam_p_tis = torch.zeros((b_tot, n_tis), dtype=torch.float32, device=dev)
    node_reg = torch.zeros((n_tis,), dtype=torch.long, device=dev)
    node_type_all = torch.zeros((b_tot, n_tis), dtype=torch.int32, device=dev)
    is_free_int = torch.zeros((n_tis,), dtype=torch.bool, device=dev)

    port_repair_cnt = 0
    s_out_min_all = 999
    in_out_min_all = 999
    shortcut_cnt = 0
    run_cuda_wire = bool(use_cuda_dev) and (dev.type == "cuda") and (kc == V61_K_CAND)

    # Symmetric diamond white-matter mapping: proj(rp -> r) feeds IN-bus(r, slot_of(rp))
    inbus_to_global_src: list[list[int]] = []
    for r in range(V61_R):
        g_list: list[int] = []
        for rp in V61_PARTNERS[r]:
            b_out = V61_PARTNERS[rp].index(r)
            rp_n_int = n_int_reg[rp]
            for c in range(V61_B_LINK):
                tis_out_idx = rp * n_per_reg + rp_n_int + b_out * V61_B_LINK + c
                g_list.append(V61_P_SENS + tis_out_idx)
        inbus_to_global_src.append(g_list)

    for r in range(V61_R):
        reg_dec = dec["regions"][r]
        geom = _build_region_fixed_coords(r, dev)
        n_s_local = V61_P_SENS if r == 0 else 0
        n_inbus_local = V61_N_INBUS_REG[r]
        n_proj_local = V61_N_PROJ_REG[r]
        n_int = n_int_reg[r]
        n_ports_local = n_s_local + n_inbus_local
        n_tis_r = n_per_reg + (V61_N_OUT if r == 3 else 0)
        n_src_r = n_ports_local + n_tis_r

        pos_int_cpu, xi_int_cpu, eps_w_cpu = _sample_region_birth_noise_cpu(b_seeds_l, r, n_int, n_tis_r)
        pos_int = pos_int_cpu.to(device=dev)
        xi_int = xi_int_cpu.to(device=dev)
        eps_w = eps_w_cpu.to(device=dev)

        parts_pos: list[torch.Tensor] = []
        if r == 0:
            parts_pos.append(geom["pos_s"][None].expand(b_tot, V61_P_SENS, 3))
        parts_pos.append(geom["pos_in"][None].expand(b_tot, n_inbus_local, 3))
        parts_pos.append(pos_int)
        parts_pos.append(geom["pos_proj"][None].expand(b_tot, n_proj_local, 3))
        parts_pos.append(geom["pos_loc"][None].expand(b_tot, V61_N_LOC, 3))
        if r == 3:
            parts_pos.append(geom["pos_mot"][None].expand(b_tot, V61_N_MOT, 3))
            parts_pos.append(geom["pos_glob"][None].expand(b_tot, V61_N_GLOB, 3))
        pos_src = torch.cat(parts_pos, dim=1).contiguous()

        xi_src = torch.zeros((b_tot, n_src_r), dtype=torch.float32, device=dev)
        xi_src[:, n_ports_local : n_ports_local + n_int] = xi_int

        c_in = torch.cat([2.0 * pos_src - 1.0, xi_src[:, :, None]], dim=-1)
        h1 = torch.tanh(0.5 * torch.bmm(c_in, reg_dec["W1_c"].transpose(1, 2)) + reg_dec["b1_c"][:, None, :])
        z_src = torch.tanh(_INV_SQRT6_F32 * torch.bmm(h1, reg_dec["W2_c"].transpose(1, 2)) + reg_dec["b2_c"][:, None, :]).contiguous()

        z_int = z_src[:, n_ports_local : n_ports_local + n_int, :]
        type_logit = _INV_SQRT3_F32 * torch.bmm(z_int, reg_dec["w_type"][:, :, None]).squeeze(-1) + reg_dec["b_type"][:, None]
        type_int = (type_logit > 0.0).to(torch.int32)

        src_is_inh = torch.zeros((b_tot, n_src_r), dtype=torch.bool, device=dev)
        src_is_inh[:, n_ports_local : n_ports_local + n_int] = type_int == 1
        tis_type = torch.zeros((b_tot, n_tis_r), dtype=torch.int32, device=dev)
        tis_type[:, :n_int] = type_int

        wire_params = torch.stack(
            [reg_dec["types"][0]["wire_raw"], reg_dec["types"][1]["wire_raw"]],
            dim=1,
        ).contiguous()

        if run_cuda_wire:
            top_idx, top_mu, rep_r, sc_r, min_p0, min_p1 = _develop_region_wire_v61_cuda(
                pos_src=pos_src,
                z_src=z_src,
                tis_type=tis_type,
                wire_params=wire_params,
                n_int=n_int,
                n_ports_local=n_ports_local,
                n_tis_r=n_tis_r,
                n_src_r=n_src_r,
                euclid_topo=bool(euclid_topo),
                zero_birth_mu=eff_zero_mu,
            )
        else:
            top_idx, top_mu, rep_r, sc_r, min_p0, min_p1 = _develop_region_wire_v61_torch(
                pos_src=pos_src,
                z_src=z_src,
                tis_type=tis_type,
                wire_params=wire_params,
                n_int=n_int,
                n_ports_local=n_ports_local,
                n_tis_r=n_tis_r,
                n_src_r=n_src_r,
                k_cand=kc,
                euclid_topo=bool(euclid_topo),
                zero_birth_mu=eff_zero_mu,
            )

        port_repair_cnt += rep_r
        shortcut_cnt += sc_r
        if r == 0:
            s_out_min_all = min(s_out_min_all, min_p0)
        in_out_min_all = min(in_out_min_all, min_p1)

        local_to_global = torch.empty((n_src_r,), dtype=torch.int32, device=dev)
        if r == 0:
            local_to_global[:V61_P_SENS] = torch.arange(V61_P_SENS, dtype=torch.int32, device=dev)
        local_to_global[n_s_local : n_s_local + n_inbus_local] = torch.tensor(inbus_to_global_src[r], dtype=torch.int32, device=dev)
        g_tis_start = r * n_per_reg
        local_to_global[n_ports_local:] = V61_P_SENS + g_tis_start + torch.arange(n_tis_r, dtype=torch.int32, device=dev)

        top_idx_l = top_idx.to(torch.long)
        global_src_idx = local_to_global[top_idx_l]
        is_inh_edge = torch.gather(src_is_inh, 1, top_idx_l.reshape(b_tot, -1)).reshape(b_tot, n_tis_r, V61_K_IN)
        is_bus_edge = (top_idx >= n_s_local) & (top_idx < n_ports_local)

        td0, td1 = reg_dec["types"][0], reg_dec["types"][1]
        z_tis = z_src[:, n_ports_local:, :]
        is_inh_tis = tis_type == 1
        g_lam_t = torch.where(is_inh_tis, td1["g_lam"][:, None], td0["g_lam"][:, None])
        g_th_t = torch.where(is_inh_tis, td1["g_theta"][:, None], td0["g_theta"][:, None])
        W_node_t = torch.where(
            is_inh_tis[:, :, None, None],
            td1["W_node"][:, None, :, :].expand(b_tot, n_tis_r, 2, 3),
            td0["W_node"][:, None, :, :].expand(b_tot, n_tis_r, 2, 3),
        )
        node_mod = _INV_SQRT3_F32 * torch.einsum("bnij,bnj->bni", W_node_t, z_tis)
        lam_r = torch.sigmoid(g_lam_t + node_mod[:, :, 0])
        theta_r = torch.exp(g_th_t + node_mod[:, :, 1])
        lam_p_r = torch.where(is_inh_tis, td1["lam_p"][:, None], td0["lam_p"][:, None])
        sigma_w_r = torch.where(is_inh_tis, td1["sigma_w"][:, None], td0["sigma_w"][:, None])

        if r == 3:
            pd = dec["port_dyn"]
            mot_off = n_per_reg
            lam_r[:, mot_off : mot_off + V61_N_MOT] = pd["lam_mot"][:, None]
            theta_r[:, mot_off : mot_off + V61_N_MOT] = pd["theta_mot"][:, None]
            lam_r[:, mot_off + V61_N_MOT : mot_off + V61_N_OUT] = pd["lam_glob"][:, None]
            theta_r[:, mot_off + V61_N_MOT : mot_off + V61_N_OUT] = pd["theta_glob"][:, None]

        pre_w = top_mu + sigma_w_r[:, :, None] * eps_w
        if wm == "sigmoid":
            w0_r = torch.sigmoid(pre_w)
        else:
            w0_r = torch.tanh(pre_w).clamp_min(0.0)

        tis_sl = slice(r * n_per_reg, r * n_per_reg + n_tis_r)
        nb_src_global[:, tis_sl] = global_src_idx
        nb_is_inh[:, tis_sl] = is_inh_edge
        nb_is_bus[:, tis_sl] = is_bus_edge
        W0[:, tis_sl] = w0_r
        lam_u[:, tis_sl] = lam_r
        theta_u[:, tis_sl] = theta_r
        lam_p_tis[:, tis_sl] = lam_p_r
        node_reg[tis_sl] = r
        node_type_all[:, tis_sl] = tis_type
        is_free_int[r * n_per_reg : r * n_per_reg + n_int] = True

    nb_pk = (
        nb_src_global
        | (nb_is_bus.to(torch.int32) << 17)
        | (nb_is_inh.to(torch.int32) << 18)
    ).contiguous()
    n_dyn4 = torch.stack([1.0 - lam_u, theta_u, lam_p_tis, 1.0 - lam_p_tis], dim=-1).contiguous()
    plast_w = torch.stack(
        [dec["regions"][r]["types"][c]["plast_vec"] for r in range(V61_R) for c in range(V61_N_CELL_TYPES)],
        dim=1,
    ).contiguous()
    rule_idx = (node_reg[None, :].to(torch.int32) * 2 + node_type_all).contiguous()

    return {
        "B": b_tot,
        "n_mid": nm,
        "n_per_reg": n_per_reg,
        "n_int": sum(n_int_reg),
        "n_int_reg": n_int_reg,
        "n_proj_reg": V61_N_PROJ_REG,
        "n_inbus_reg": V61_N_INBUS_REG,
        "n_tis": n_tis,
        "n_src": n_global_src,
        "k_cand": kc,
        "w0_mode": wm,
        "nb_pk": nb_pk,
        "nb_src": nb_src_global,
        "nb_is_inh": nb_is_inh,
        "nb_is_bus": nb_is_bus,
        "W0": W0,
        "n_dyn4": n_dyn4,
        "lam_u": lam_u,
        "theta_u": theta_u,
        "lam_p_tis": lam_p_tis,
        "lam_p_S": dec["port_dyn"]["lam_p_S"],
        "node_reg": node_reg,
        "node_type": node_type_all,
        "is_free_int": is_free_int,
        "plast_w": plast_w,
        "rule_idx": rule_idx,
        "port_repair_cnt": port_repair_cnt,
        "s_out_min": s_out_min_all,
        "in_out_min": in_out_min_all,
        "shortcut_cnt": shortcut_cnt,
    }


def compute_s_to_motor_reachability(dev_bufs: dict[str, Any]) -> dict[str, Any]:
    """Compute exact BFS hop distances from `S (0..16)` to `motor (n_mid..n_mid+1)` on CPU."""
    b_tot = int(dev_bufs["B"])
    nm = int(dev_bufs["n_mid"])
    n_tis = int(dev_bufs["n_tis"])
    n_global_src = int(dev_bufs["n_src"])
    nb_cpu = dev_bufs["nb_src"].detach().cpu().tolist()

    min_hops_list: list[int] = []
    for bi in range(b_tot):
        adj: list[list[int]] = [[] for _ in range(n_global_src)]
        for j in range(n_tis):
            dst = V61_P_SENS + j
            for src in nb_cpu[bi][j]:
                adj[src].append(dst)
        dist_bfs = [-1] * n_global_src
        q_bfs: deque[int] = deque()
        for s_i in range(V61_P_SENS):
            dist_bfs[s_i] = 0
            q_bfs.append(s_i)
        while q_bfs:
            cur = q_bfs.popleft()
            d_cur = dist_bfs[cur]
            for nxt in adj[cur]:
                if dist_bfs[nxt] == -1:
                    dist_bfs[nxt] = d_cur + 1
                    q_bfs.append(nxt)
        dm0 = dist_bfs[V61_P_SENS + nm]
        dm1 = dist_bfs[V61_P_SENS + nm + 1]
        mh = min([d for d in (dm0, dm1) if d >= 0], default=999)
        min_hops_list.append(mh)

    reach = [d for d in min_hops_list if d < 999]
    return {
        "min_hops_list": min_hops_list,
        "min_hops_s_to_motor": min(reach) if reach else 999,
        "max_min_hops_s_to_motor": max(reach) if reach else 999,
        "reachable_count": len(reach),
        "reachable_s_to_motor_frac": len(reach) / float(max(1, b_tot)),
    }


def check_v61_diamond_topology(dev_bufs: dict[str, Any]) -> dict[str, Any]:
    """Verify V6.1 diamond white-matter invariants (`0` `R0<->R3` edges, `0` shortcuts, `min_hops >= 6`)."""
    nm = int(dev_bufs["n_mid"])
    n_per_reg = int(dev_bufs["n_per_reg"])
    nb_src = dev_bufs["nb_src"].detach().cpu()

    r0_src_lo = V61_P_SENS
    r0_src_hi = V61_P_SENS + n_per_reg
    r3_src_lo = V61_P_SENS + 3 * n_per_reg
    r3_src_hi = V61_P_SENS + nm + V61_N_OUT

    nb_r0 = nb_src[:, :n_per_reg, :]
    nb_r3 = nb_src[:, 3 * n_per_reg :, :]
    r3_to_r0_cnt = int(((nb_r0 >= r3_src_lo) & (nb_r0 < r3_src_hi)).sum().item())
    r0_to_r3_cnt = int(((nb_r3 >= r0_src_lo) & (nb_r3 < r0_src_hi)).sum().item())
    reach = compute_s_to_motor_reachability(dev_bufs)
    min_hops = int(reach["min_hops_s_to_motor"])
    passed = (
        r3_to_r0_cnt == 0
        and r0_to_r3_cnt == 0
        and int(dev_bufs["shortcut_cnt"]) == 0
        and int(dev_bufs["s_out_min"]) >= 1
        and int(dev_bufs["in_out_min"]) >= 1
        and (reach["reachable_count"] == 0 or min_hops >= 6)
    )
    return {
        "passed": passed,
        "r0_to_r3_edges": r0_to_r3_cnt,
        "r3_to_r0_edges": r3_to_r0_cnt,
        "shortcut_cnt": int(dev_bufs["shortcut_cnt"]),
        "s_out_min": int(dev_bufs["s_out_min"]),
        "in_out_min": int(dev_bufs["in_out_min"]),
        "min_hops_s_to_motor": min_hops,
        "max_min_hops_s_to_motor": int(reach["max_min_hops_s_to_motor"]),
        "reachable_s_to_motor_frac": float(reach["reachable_s_to_motor_frac"]),
    }


def compute_v61_r0_s_col_counts(dev_bufs: dict[str, Any]) -> dict[str, Any]:
    """Count `R0` incoming edges from `S` ports `0..16` by column `0..3` (`s2=p7`, `bite_prev=p11`)."""
    n_per_reg = int(dev_bufs["n_per_reg"])
    nb_src = dev_bufs["nb_src"][:, :n_per_reg, :]
    b_tot = max(1, int(nb_src.shape[0]))
    port_cnts = torch.zeros((V61_P_SENS,), dtype=torch.float64, device=nb_src.device)
    for s in range(V61_P_SENS):
        port_cnts[s] = float((nb_src == s).sum().item()) / float(b_tot)
    cols = [
        float(port_cnts[0] + port_cnts[4] + port_cnts[8] + port_cnts[12]),
        float(port_cnts[1] + port_cnts[5] + port_cnts[9] + port_cnts[13]),
        float(port_cnts[2] + port_cnts[6] + port_cnts[10] + port_cnts[14]),
        float(port_cnts[3] + port_cnts[7] + port_cnts[11] + port_cnts[15]),
    ]
    return {
        "cols_0_to_3_mean_per_brain": cols,
        "port16_mean_per_brain": float(port_cnts[16].item()),
        "per_port_mean_per_brain": [float(x) for x in port_cnts.tolist()],
        "s2_port7_mean": float(port_cnts[7].item()),
        "bite_port11_mean": float(port_cnts[11].item()),
    }


def permute_v61_dev_bufs(
    dev_bufs: dict[str, Any],
    tau_s: Sequence[int] | torch.Tensor,
    tau_m: Sequence[int] | torch.Tensor,
) -> dict[str, Any]:
    """Permute sensory ports `0..16` and `R3 motor` nodes in `dev_bufs` for exact `dual_perm == 0.0` verification."""
    dev = dev_bufs["nb_src"].device
    nm = int(dev_bufs["n_mid"])
    n_tis = int(dev_bufs["n_tis"])
    n_src = int(dev_bufs["n_src"])

    ts = torch.as_tensor(tau_s, dtype=torch.long, device=dev)
    tm = torch.as_tensor(tau_m, dtype=torch.long, device=dev)
    inv_tm = torch.argsort(tm)

    tis_gather = torch.arange(n_tis, dtype=torch.long, device=dev)
    tis_gather[nm : nm + V61_N_MOT] = nm + inv_tm

    src_map = torch.arange(n_src, dtype=torch.int32, device=dev)
    src_map[:V61_P_SENS] = ts.to(torch.int32)
    src_map[V61_P_SENS + nm : V61_P_SENS + nm + V61_N_MOT] = (V61_P_SENS + nm) + tm.to(torch.int32)

    nb_src_new = src_map[dev_bufs["nb_src"].to(torch.long)][:, tis_gather, :].contiguous()
    nb_inh_new = dev_bufs["nb_is_inh"][:, tis_gather, :].contiguous()
    nb_bus_new = dev_bufs["nb_is_bus"][:, tis_gather, :].contiguous()
    nb_pk_new = (nb_src_new | (nb_bus_new.to(torch.int32) << 17) | (nb_inh_new.to(torch.int32) << 18)).contiguous()

    out = dict(dev_bufs)
    out["nb_src"] = nb_src_new
    out["nb_is_inh"] = nb_inh_new
    out["nb_is_bus"] = nb_bus_new
    out["nb_pk"] = nb_pk_new
    for k in ("W0", "n_dyn4", "lam_u", "theta_u", "lam_p_tis", "node_type", "rule_idx"):
        if k in dev_bufs:
            out[k] = dev_bufs[k][:, tis_gather].contiguous()
    return out


_PER_BATCH_DEV_KEYS: frozenset[str] = frozenset({
    "nb_pk", "nb_src", "nb_is_inh", "nb_is_bus", "W0",
    "n_dyn4", "lam_u", "theta_u", "lam_p_tis", "lam_p_S",
    "node_type", "plast_w", "rule_idx",
})


def _repeat_v61_dev_bufs(dev_bufs: dict[str, Any], repeats: int) -> dict[str, Any]:
    r = int(repeats)
    if r == 1:
        return dev_bufs
    out = dict(dev_bufs)
    out["B"] = int(dev_bufs["B"]) * r
    for k in _PER_BATCH_DEV_KEYS:
        v = dev_bufs.get(k)
        if isinstance(v, torch.Tensor):
            out[k] = v.repeat_interleave(r, dim=0).contiguous()
    return out


def slice_v61_dev_bufs(dev_bufs: dict[str, Any], indices: Sequence[int] | torch.Tensor | slice) -> dict[str, Any]:
    """Slice `dev_bufs` along batch dimension `B`."""
    dev = dev_bufs["W0"].device
    if isinstance(indices, slice):
        idx_t = torch.arange(*indices.indices(int(dev_bufs["B"])), dtype=torch.long, device=dev)
    elif isinstance(indices, torch.Tensor):
        idx_t = indices.to(device=dev, dtype=torch.long)
    else:
        idx_t = torch.tensor([int(i) for i in indices], dtype=torch.long, device=dev)

    b_sub = int(idx_t.numel())
    out: dict[str, Any] = {}
    for k, v in dev_bufs.items():
        if k in _PER_BATCH_DEV_KEYS and isinstance(v, torch.Tensor):
            out[k] = v.index_select(0, idx_t).contiguous()
        elif k == "B":
            out[k] = b_sub
        else:
            out[k] = v
    return out


def move_v61_dev_bufs(dev_bufs: dict[str, Any], device: torch.device | str) -> dict[str, Any]:
    """Move all tensors in `dev_bufs` to `device` cleanly."""
    dev = torch.device(device)
    out: dict[str, Any] = {}
    for k, v in dev_bufs.items():
        if isinstance(v, torch.Tensor):
            out[k] = v if v.device == dev else v.to(device=dev).contiguous()
        else:
            out[k] = v
    return out


# ---------------------------------------------------------------------------
# Zero-Spill NVRTC Rollout CUDA Kernel (`v61_rollout_chunk`)
# ---------------------------------------------------------------------------


def _select_v61_launch_plan(n_mid: int) -> list[tuple[int, int, int, int]]:
    """Return ordered `(block_threads, reg_mode, max_iters, min_blks_per_sm)` plans."""
    _, _, _, n_tis = validate_v61_n_mid(n_mid)
    plans: list[tuple[int, int, int, int]] = []
    if n_tis + 32 <= 1024:
        n_neural_warps = (n_tis + 31) // 32
        bt_1 = (n_neural_warps + 1) * 32
        plans.append((bt_1, 1, 1, 1))

    t_tpn2 = ((n_tis + 1) // 2 + 31) // 32 * 32 + 32
    t_tpn2 = max(128, min(1024, t_tpn2))
    mi_tpn2 = (n_tis + t_tpn2 - 1) // t_tpn2
    plans.append((t_tpn2, 0, mi_tpn2, 2))
    plans.append((t_tpn2, 0, mi_tpn2, 1))
    if t_tpn2 != 512:
        mi_512 = (n_tis + 511) // 512
        plans.append((512, 0, mi_512, 1))
    return plans


def build_v61_stitched_cuda_source(
    *,
    n_mid: int,
    plastic_mode: bool = True,
    no_abl: bool = False,
    block_threads: int = 832,
    min_blks_per_sm: int = 1,
    reg_mode: int = 1,
    max_iters: int = 1,
) -> str:
    """Build zero-spill pure-FP32 V6.1 rollout CUDA C++ source stitched with `pond_v61`."""
    nm, n_per_reg, _, n_tis = validate_v61_n_mid(n_mid)
    n_src = V61_P_SENS + n_tis
    bt = int(block_threads)
    mb = max(1, int(min_blks_per_sm))
    rm = int(reg_mode)
    mi = max(1, int(max_iters))
    if rm == 1 and bt < n_tis + 32:
        raise ValueError(f"reg_mode=1 requires block_threads >= {n_tis + 32}, got {bt}")

    snippet = _get_world_snippet(no_abl=bool(no_abl))
    world_defines_cu = str(snippet["defines_cu"])
    world_helpers_cu = str(snippet["helpers_cu"])

    neural_defs = f"""// version={_KERNEL_VERSION_TAG}
#define P_DIM            {V61_P_SENS}
#define A_PORTS          {V61_A_PORTS}
#define G_GLOB           {V61_G_GLOB}
#define N_OUT            {V61_N_OUT}
#define N_LOC            {V61_N_LOC}
#define N_MID            {nm}
#define N_PER_REG        {n_per_reg}
#define N_TIS            {n_tis}
#define N_SRC            {n_src}
#define K_IN             {V61_K_IN}
#define PLAST_DIM        {V61_PLAST_DIM}
#define N_RULES          8
#define BODY_MODE        1
#define ACT_MODE         2
#define PLASTIC          {1 if plastic_mode else 0}
#define NO_ABL           {1 if no_abl else 0}
#define REG_MODE         {rm}
#define MAX_ITERS        {mi}
#define BLOCK_THREADS    {bt}
#define MIN_BLOCKS_PER_SM {mb}
#define POND_TID         (BLOCK_THREADS - 32)
"""

    neural_helpers = r"""
__device__ __forceinline__ float v61_fast_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

#if PLASTIC
__device__ __forceinline__ void v61_compute_pre_inv(
    float h_j,
    float p_j,
    float l0,
    float l1,
    float g0,
    float g1,
    const float* __restrict__ s_pl,
    float& pa0, float& pa1, float& pa2, float& pa3,
    float& pb0, float& pb1, float& pb2, float& pb3
) {
    const float* Wa = s_pl + 0;
    const float* ba = s_pl + 36;
    const float* Wb = s_pl + 40;
    const float* bb = s_pl + 76;
    const float inv3 = 1.0f / 3.0f;

    float sa0 = ((Wa[0 * 9 + 1] * h_j + Wa[0 * 9 + 2] * p_j) + (Wa[0 * 9 + 3] * l0 + Wa[0 * 9 + 4] * l1)) + (Wa[0 * 9 + 5] * g0 + Wa[0 * 9 + 6] * g1);
    float sa1 = ((Wa[1 * 9 + 1] * h_j + Wa[1 * 9 + 2] * p_j) + (Wa[1 * 9 + 3] * l0 + Wa[1 * 9 + 4] * l1)) + (Wa[1 * 9 + 5] * g0 + Wa[1 * 9 + 6] * g1);
    float sa2 = ((Wa[2 * 9 + 1] * h_j + Wa[2 * 9 + 2] * p_j) + (Wa[2 * 9 + 3] * l0 + Wa[2 * 9 + 4] * l1)) + (Wa[2 * 9 + 5] * g0 + Wa[2 * 9 + 6] * g1);
    float sa3 = ((Wa[3 * 9 + 1] * h_j + Wa[3 * 9 + 2] * p_j) + (Wa[3 * 9 + 3] * l0 + Wa[3 * 9 + 4] * l1)) + (Wa[3 * 9 + 5] * g0 + Wa[3 * 9 + 6] * g1);

    pa0 = inv3 * sa0 + ba[0];
    pa1 = inv3 * sa1 + ba[1];
    pa2 = inv3 * sa2 + ba[2];
    pa3 = inv3 * sa3 + ba[3];

    float sb0 = ((Wb[0 * 9 + 1] * h_j + Wb[0 * 9 + 2] * p_j) + (Wb[0 * 9 + 3] * l0 + Wb[0 * 9 + 4] * l1)) + (Wb[0 * 9 + 5] * g0 + Wb[0 * 9 + 6] * g1);
    float sb1 = ((Wb[1 * 9 + 1] * h_j + Wb[1 * 9 + 2] * p_j) + (Wb[1 * 9 + 3] * l0 + Wb[1 * 9 + 4] * l1)) + (Wb[1 * 9 + 5] * g0 + Wb[1 * 9 + 6] * g1);
    float sb2 = ((Wb[2 * 9 + 1] * h_j + Wb[2 * 9 + 2] * p_j) + (Wb[2 * 9 + 3] * l0 + Wb[2 * 9 + 4] * l1)) + (Wb[2 * 9 + 5] * g0 + Wb[2 * 9 + 6] * g1);
    float sb3 = ((Wb[3 * 9 + 1] * h_j + Wb[3 * 9 + 2] * p_j) + (Wb[3 * 9 + 3] * l0 + Wb[3 * 9 + 4] * l1)) + (Wb[3 * 9 + 5] * g0 + Wb[3 * 9 + 6] * g1);

    pb0 = inv3 * sb0 + bb[0];
    pb1 = inv3 * sb1 + bb[1];
    pb2 = inv3 * sb2 + bb[2];
    pb3 = inv3 * sb3 + bb[3];
}

__device__ __forceinline__ void v61_eval_1gate_gru_edge(
    float v0,
    float e_val,
    float w_val,
    float pa0, float pa1, float pa2, float pa3,
    float pb0, float pb1, float pb2, float pb3,
    const float* __restrict__ s_pl,
    float& e_out,
    float& w_out
) {
    const float* Wa = s_pl + 0;
    const float* Wb = s_pl + 40;
    const float* Wi = s_pl + 80;
    const float* bi = s_pl + 88;
    const float* Wh = s_pl + 90;
    const float* bh = s_pl + 98;
    const float inv3 = 1.0f / 3.0f;

    float ea0 = (Wa[0 * 9 + 0] * v0 + Wa[0 * 9 + 7] * e_val) + Wa[0 * 9 + 8] * w_val;
    float ea1 = (Wa[1 * 9 + 0] * v0 + Wa[1 * 9 + 7] * e_val) + Wa[1 * 9 + 8] * w_val;
    float ea2 = (Wa[2 * 9 + 0] * v0 + Wa[2 * 9 + 7] * e_val) + Wa[2 * 9 + 8] * w_val;
    float ea3 = (Wa[3 * 9 + 0] * v0 + Wa[3 * 9 + 7] * e_val) + Wa[3 * 9 + 8] * w_val;

    float eb0 = (Wb[0 * 9 + 0] * v0 + Wb[0 * 9 + 7] * e_val) + Wb[0 * 9 + 8] * w_val;
    float eb1 = (Wb[1 * 9 + 0] * v0 + Wb[1 * 9 + 7] * e_val) + Wb[1 * 9 + 8] * w_val;
    float eb2 = (Wb[2 * 9 + 0] * v0 + Wb[2 * 9 + 7] * e_val) + Wb[2 * 9 + 8] * w_val;
    float eb3 = (Wb[3 * 9 + 0] * v0 + Wb[3 * 9 + 7] * e_val) + Wb[3 * 9 + 8] * w_val;

    float q0 = tanhf(pa0 + inv3 * ea0) * tanhf(pb0 + inv3 * eb0);
    float q1 = tanhf(pa1 + inv3 * ea1) * tanhf(pb1 + inv3 * eb1);
    float q2 = tanhf(pa2 + inv3 * ea2) * tanhf(pb2 + inv3 * eb2);
    float q3 = tanhf(pa3 + inv3 * ea3) * tanhf(pb3 + inv3 * eb3);

    float pi0 = 0.5f * ((Wi[0] * q0 + Wi[1] * q1) + (Wi[2] * q2 + Wi[3] * q3)) + bi[0];
    float pi1 = 0.5f * ((Wi[4] * q0 + Wi[5] * q1) + (Wi[6] * q2 + Wi[7] * q3)) + bi[1];
    float i0 = v61_fast_sigmoid(pi0);
    float i1 = v61_fast_sigmoid(pi1);

    float ph0 = 0.5f * ((Wh[0] * q0 + Wh[1] * q1) + (Wh[2] * q2 + Wh[3] * q3)) + bh[0];
    float ph1 = 0.5f * ((Wh[4] * q0 + Wh[5] * q1) + (Wh[6] * q2 + Wh[7] * q3)) + bh[1];
    float zh0 = tanhf(ph0);
    float zh1 = fmaxf(0.0f, tanhf(ph1));

    e_out = (1.0f - i0) * e_val + i0 * zh0;
    w_out = (1.0f - i1) * w_val + i1 * zh1;
}
#endif
"""

    kernel = r"""
extern "C" __global__ void __launch_bounds__(BLOCK_THREADS, MIN_BLOCKS_PER_SM) v61_rollout_chunk(
    int t_start,
    int t_end,
    int t_rec_base,
    int rec_T,
    int t_traj_first,
    int traj_stride,
    int traj_S,
    int B,
    int B_pond,
    int flags,
    int shuf_B,
    int shuf_t_base,
    int shuf_T,
    EVO_WORLD_KERNEL_PARAMS_DECL,
    const float* __restrict__ g_lam_p_S,
    const float* __restrict__ g_plast_w,
    const int* __restrict__ g_rule_idx,
    const float* __restrict__ n_dyn4,
#if REG_MODE == 1
    const int* __restrict__ nb_pk,
    float* __restrict__ g_W,
    float* __restrict__ g_e,
#else
    const int* __restrict__ nb_pk_t,
    float* __restrict__ g_W_t,
    float* __restrict__ g_e_t,
#endif
    float* __restrict__ g_h,
    float* __restrict__ g_u,
    float* __restrict__ g_p_src,
    const float* __restrict__ shuf_intero_ext,
    const int* __restrict__ shuf_intero_perm,
    const unsigned char* __restrict__ g_lesion,
    float* __restrict__ rec_rew,
    float* __restrict__ rec_intero,
    float* __restrict__ traj_buf,
    int* __restrict__ g_spike_cnt,
    float* __restrict__ g_mot_max_abs
) {
    int b = (int)blockIdx.x;
    if (b >= B || t_start >= t_end) return;
    int tid = (int)threadIdx.x;

    __shared__ float s_h[2][N_SRC];
    __shared__ float s_p[2][N_SRC];
#if PLASTIC
    __shared__ float s_plast[N_RULES][PLAST_DIM];
#endif
    __shared__ PondSmem s_pond;
    __shared__ float s_xraw[P_DIM];

#if PLASTIC
    const float* b_pl = g_plast_w + (size_t)b * (size_t)(N_RULES * PLAST_DIM);
    for (int i = tid; i < N_RULES * PLAST_DIM; i += BLOCK_THREADS) {
        int r_id = i / PLAST_DIM;
        int k_id = i - r_id * PLAST_DIM;
        s_plast[r_id][k_id] = __ldg(&b_pl[i]);
    }
#endif

#if REG_MODE == 1
    if (tid == POND_TID) {
        evo_world_init_smem(b, B_pond, s_pond, g_mot_max_abs, EVO_WORLD_KERNEL_ARGS_PASS);
        float lp = __ldg(&g_lam_p_S[b]);
        s_pond.lam_pre = lp;
        s_pond.om_lam_pre = 1.0f - lp;
    }
    if (tid >= POND_TID) {
        int pond_lane = tid - POND_TID;
        if (pond_lane < P_DIM) {
            s_p[1][pond_lane] = g_p_src[(size_t)b * (size_t)N_SRC + (size_t)pond_lane];
        }
        __syncwarp(0xFFFFFFFFu);
        evo_world_write_obs_warp(
            pond_lane, b, t_start, flags, shuf_B, shuf_t_base, shuf_T,
            shuf_intero_ext, s_pond, s_xraw, s_h[0], s_p[0], s_p[1], shuf_intero_perm
        );
    }
#else
    if (tid < 32) {
        if (tid == 0) {
            evo_world_init_smem(b, B_pond, s_pond, g_mot_max_abs, EVO_WORLD_KERNEL_ARGS_PASS);
            float lp = __ldg(&g_lam_p_S[b]);
            s_pond.lam_pre = lp;
            s_pond.om_lam_pre = 1.0f - lp;
        }
        if (tid < P_DIM) {
            s_p[1][tid] = g_p_src[(size_t)b * (size_t)N_SRC + (size_t)tid];
        }
        __syncwarp(0xFFFFFFFFu);
        evo_world_write_obs_warp(
            tid, b, t_start, flags, shuf_B, shuf_t_base, shuf_T,
            shuf_intero_ext, s_pond, s_xraw, s_h[0], s_p[0], s_p[1], shuf_intero_perm
        );
    }
#endif

    for (int j = tid; j < N_TIS; j += BLOCK_THREADS) {
        size_t bj = (size_t)b * (size_t)N_TIS + (size_t)j;
        float hv = g_h[bj];
        float pv = g_p_src[(size_t)b * (size_t)N_SRC + (size_t)(P_DIM + j)];
#if !NO_ABL
        bool is_les = (g_lesion != nullptr) && (__ldg(&g_lesion[bj]) != 0u);
        bool is_hid_zero = ((flags & V61_ABL_ZERO_HIDDEN) != 0) && (j >= N_PER_REG && j < 3 * N_PER_REG);
        if (is_les || is_hid_zero) {
            hv = 0.0f;
            pv = 0.0f;
        }
#endif
        s_h[0][P_DIM + j] = hv;
        s_p[0][P_DIM + j] = pv;
    }
    __syncthreads();

    int buf = 0;
    const float4* n_dyn4_f4 = reinterpret_cast<const float4*>(n_dyn4);

#if REG_MODE == 1
    if (tid < POND_TID) {
        bool active = (tid < N_TIS);
        size_t bj = (size_t)b * (size_t)N_TIS + (size_t)tid;
        float u_reg = active ? g_u[bj] : 0.0f;
        float decay_u_j = 1.0f;
        float theta_j = 1.0f;
        float lam_p_j = 0.0f;
        float om_lam_p_j = 1.0f;
        unsigned int spike_cnt_j = 0u;
        int reg_j = 0;
        int loc0_idx = 0;
        int loc1_idx = 0;
        unsigned int node_flags = 0u;  // bits 0..2: rule_idx, bit 3: lesioned/zero_hid

        if (active) {
            float4 d4 = __ldg(&n_dyn4_f4[bj]);
            decay_u_j = d4.x;
            theta_j = d4.y;
            lam_p_j = d4.z;
            om_lam_p_j = d4.w;
            reg_j = (tid < N_MID) ? (tid / N_PER_REG) : 3;
            int loc_base = P_DIM + reg_j * N_PER_REG + (N_PER_REG - N_LOC);
            loc0_idx = loc_base + 0;
            loc1_idx = loc_base + 1;
#if PLASTIC
            int r_idx = __ldg(&g_rule_idx[bj]) & 7;
            node_flags |= (unsigned int)r_idx;
#endif
#if !NO_ABL
            bool is_les = (g_lesion != nullptr) && (__ldg(&g_lesion[bj]) != 0u);
            bool is_hid_zero = ((flags & V61_ABL_ZERO_HIDDEN) != 0) && (tid >= N_PER_REG && tid < 3 * N_PER_REG);
            if (is_les || is_hid_zero) {
                node_flags |= 8u;
                u_reg = 0.0f;
            }
#endif
        }

        float w[K_IN];
#if PLASTIC
        float e[K_IN];
#endif
        unsigned int pk6[K_IN / 2];

        if (active) {
            size_t base_e = bj * (size_t)K_IN;
            #pragma unroll
            for (int r = 0; r < K_IN; ++r) {
                w[r] = g_W[base_e + (size_t)r];
#if PLASTIC
                e[r] = g_e[base_e + (size_t)r];
#endif
            }
            #pragma unroll
            for (int p = 0; p < K_IN / 2; ++p) {
                unsigned int pk0 = (unsigned int)__ldg(&nb_pk[base_e + (size_t)(2 * p)]);
                unsigned int pk1 = (unsigned int)__ldg(&nb_pk[base_e + (size_t)(2 * p + 1)]);
                unsigned int h0 = (pk0 & 0x3FFFu) | (((pk0 >> 17) & 0x1u) << 14) | (((pk0 >> 18) & 0x1u) << 15);
                unsigned int h1 = (pk1 & 0x3FFFu) | (((pk1 >> 17) & 0x1u) << 14) | (((pk1 >> 18) & 0x1u) << 15);
                pk6[p] = h0 | (h1 << 16);
            }
        } else {
            #pragma unroll
            for (int r = 0; r < K_IN; ++r) {
                w[r] = 0.0f;
#if PLASTIC
                e[r] = 0.0f;
#endif
            }
            #pragma unroll
            for (int p = 0; p < K_IN / 2; ++p) {
                pk6[p] = 0u;
            }
        }

        #pragma unroll 1
        for (int t = t_start; t < t_end; ++t) {
            int nxt = buf ^ 1;
            const float* s_h_cur = s_h[buf];
            const float* s_p_cur = s_p[buf];

            // Phase A: Pure 2-line LIF forward + internal trace p
            if (active) {
#if !NO_ABL
                if ((node_flags & 8u) != 0u) {
                    u_reg = 0.0f;
                    s_h[nxt][P_DIM + tid] = 0.0f;
                    s_p[nxt][P_DIM + tid] = 0.0f;
                } else
#endif
                {
                    float p_prev_j = s_p_cur[P_DIM + tid];
                    float z_pos = 0.0f;
                    float z_inh = 0.0f;
                    #pragma unroll
                    for (int r = 0; r < K_IN; ++r) {
                        unsigned int h16 = (r & 1) ? (pk6[r >> 1] >> 16) : (pk6[r >> 1] & 0xFFFFu);
                        int src = (int)(h16 & 0x3FFFu);
#if NO_ABL
                        float h_pre = s_h_cur[src];
#else
                        bool is_bus = (h16 & 0x4000u) != 0u;
                        float h_pre = (is_bus && ((flags & V61_ABL_ZERO_INTER_BUS) != 0)) ? 0.0f : s_h_cur[src];
#endif
                        float m_wh = w[r] * h_pre;
                        if ((h16 & 0x8000u) != 0u) {
                            z_inh += m_wh;
                        } else {
                            z_pos += m_wh;
                        }
                    }
#if NO_ABL
                    float z_drv = z_pos - z_inh;
#else
                    float z_drv = ((flags & V61_ABL_INHIB) == 0) ? (z_pos - z_inh) : z_pos;
#endif
                    float u_pre = decay_u_j * u_reg + z_drv;
                    float h_next = (u_pre > theta_j) ? 1.0f : 0.0f;
                    u_reg = (1.0f - h_next) * u_pre;
                    float p_next = om_lam_p_j * p_prev_j + lam_p_j * h_next;
                    s_h[nxt][P_DIM + tid] = h_next;
                    s_p[nxt][P_DIM + tid] = p_next;
                    if (h_next > 0.5f) {
                        ++spike_cnt_j;
                    }
                }
            }

            // Sync #1: Commit s_h[nxt], s_p[nxt] so motor/loc/glob raw spikes are ready
            __syncthreads();

            // Phase C (concurrent with World Warp Stage 1 & 2)
#if PLASTIC
            if (active) {
#if NO_ABL
                bool do_upd = true;
#else
                bool is_mot = (tid >= N_MID) && (tid < N_MID + A_PORTS);
                bool do_upd = ((node_flags & 8u) == 0u) && (is_mot || ((flags & V61_ABL_FREEZE_MID_PLAST) == 0));
#endif
                if (do_upd) {
                    float h_t_val = s_h[nxt][P_DIM + tid];
                    float p_t_val = s_p[nxt][P_DIM + tid];
                    float l0 = s_h[nxt][loc0_idx];
                    float l1 = s_h[nxt][loc1_idx];
                    float g0 = s_h[nxt][P_DIM + N_MID + 2];
                    float g1 = s_h[nxt][P_DIM + N_MID + 3];
#if !NO_ABL
                    if ((flags & V61_ABL_ZERO_LOC) != 0) {
                        l0 = 0.0f;
                        l1 = 0.0f;
                    }
                    if ((flags & V61_ABL_ZERO_GLOB) != 0) {
                        g0 = 0.0f;
                        g1 = 0.0f;
                    }
#endif
                    const float* s_pl = s_plast[node_flags & 7u];
                    float pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3;
                    v61_compute_pre_inv(h_t_val, p_t_val, l0, l1, g0, g1, s_pl, pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3);

                    #pragma unroll
                    for (int r = 0; r < K_IN; ++r) {
                        unsigned int h16 = (r & 1) ? (pk6[r >> 1] >> 16) : (pk6[r >> 1] & 0xFFFFu);
                        int src = (int)(h16 & 0x3FFFu);
#if NO_ABL
                        float p_pre = s_p_cur[src];
#else
                        bool is_bus = (h16 & 0x4000u) != 0u;
                        float p_pre = (is_bus && ((flags & V61_ABL_ZERO_INTER_BUS) != 0)) ? 0.0f : s_p_cur[src];
#endif
                        float v0 = ((h16 & 0x8000u) != 0u) ? -p_pre : p_pre;
                        float e_upd, w_upd;
                        v61_eval_1gate_gru_edge(
                            v0, e[r], w[r], pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3, s_pl, e_upd, w_upd
                        );
                        e[r] = e_upd;
                        w[r] = w_upd;
                    }
                }
            }
#endif

#if !NO_ABL
            if (evo_world_zero_h_at_tick(t, flags, s_pond)) {
                if (active && (tid < N_MID || tid >= N_MID + A_PORTS)) {
                    u_reg = 0.0f;
                    s_h[nxt][P_DIM + tid] = 0.0f;
                    s_p[nxt][P_DIM + tid] = 0.0f;
                }
            }
#endif
            // Sync #2: Wait for World Stage 1 & 2 + Phase C + zero_h_at_tick
            __syncthreads();
            buf = nxt;
        }

        if (active) {
            g_u[bj] = u_reg;
            g_h[bj] = s_h[buf][P_DIM + tid];
            g_p_src[(size_t)b * (size_t)N_SRC + (size_t)(P_DIM + tid)] = s_p[buf][P_DIM + tid];
            if (g_spike_cnt != nullptr) {
                g_spike_cnt[bj] += (int)spike_cnt_j;
            }
            size_t base_e = bj * (size_t)K_IN;
            #pragma unroll
            for (int r = 0; r < K_IN; ++r) {
                g_W[base_e + (size_t)r] = w[r];
#if PLASTIC
                g_e[base_e + (size_t)r] = e[r];
#endif
            }
        }
    } else {
        // Dedicated 32-lane World Warp
        int pond_lane = tid - POND_TID;
        #pragma unroll 1
        for (int t = t_start; t < t_end; ++t) {
            int nxt = buf ^ 1;
            __syncthreads();
            evo_world_step_stage1_warp(
                pond_lane, b, t, t_rec_base, rec_T, flags,
                shuf_B, shuf_t_base, shuf_T, shuf_intero_ext, rec_intero,
                s_pond, s_xraw, s_h[nxt], shuf_intero_perm
            );
            evo_world_step_stage2_warp(
                pond_lane, b, t, t_end, t_rec_base, rec_T, t_traj_first, traj_stride, traj_S,
                flags, shuf_B, shuf_t_base, shuf_T, shuf_intero_ext,
                rec_rew, traj_buf, s_pond, s_xraw, s_h[nxt], s_p[nxt], s_p[buf], shuf_intero_perm
            );
            __syncthreads();
            buf = nxt;
        }
        if (pond_lane == 0) {
            #pragma unroll
            for (int s = 0; s < P_DIM; ++s) {
                g_p_src[(size_t)b * (size_t)N_SRC + (size_t)s] = s_p[buf][s];
            }
        }
    }
#else
    // REG_MODE == 0: Coalesced stride loop (handles N_MID = 1152 / arbitrary N_MID with 0B spill)
    int warp_id = tid >> 5;
    size_t b_edge_base = (size_t)b * (size_t)K_IN * (size_t)N_TIS;

    #pragma unroll 1
    for (int t = t_start; t < t_end; ++t) {
        int nxt = buf ^ 1;
        const float* s_h_cur = s_h[buf];
        const float* s_p_cur = s_p[buf];

        // Phase A
        #pragma unroll
        for (int it = 0; it < MAX_ITERS; ++it) {
            int j = tid + it * BLOCK_THREADS;
            if (j < N_TIS) {
                size_t bj = (size_t)b * (size_t)N_TIS + (size_t)j;
#if !NO_ABL
                bool is_les = (g_lesion != nullptr) && (__ldg(&g_lesion[bj]) != 0u);
                bool is_hid_zero = ((flags & V61_ABL_ZERO_HIDDEN) != 0) && (j >= N_PER_REG && j < 3 * N_PER_REG);
                if (is_les || is_hid_zero) {
                    g_u[bj] = 0.0f;
                    s_h[nxt][P_DIM + j] = 0.0f;
                    s_p[nxt][P_DIM + j] = 0.0f;
                } else
#endif
                {
                    float p_prev_j = s_p_cur[P_DIM + j];
                    float z_pos = 0.0f;
                    float z_inh = 0.0f;
                    #pragma unroll
                    for (int r = 0; r < K_IN; ++r) {
                        size_t eo = b_edge_base + (size_t)r * (size_t)N_TIS + (size_t)j;
                        unsigned int pk = (unsigned int)__ldg(&nb_pk_t[eo]);
                        int src = (int)(pk & 0x3FFFu);
#if NO_ABL
                        float h_pre = s_h_cur[src];
#else
                        bool is_bus = (pk & (1u << 17)) != 0u;
                        float h_pre = (is_bus && ((flags & V61_ABL_ZERO_INTER_BUS) != 0)) ? 0.0f : s_h_cur[src];
#endif
                        float m_wh = g_W_t[eo] * h_pre;
                        if ((pk & (1u << 18)) != 0u) {
                            z_inh += m_wh;
                        } else {
                            z_pos += m_wh;
                        }
                    }
                    float4 d4 = __ldg(&n_dyn4_f4[bj]);
#if NO_ABL
                    float z_drv = z_pos - z_inh;
#else
                    float z_drv = ((flags & V61_ABL_INHIB) == 0) ? (z_pos - z_inh) : z_pos;
#endif
                    float u_pre = d4.x * g_u[bj] + z_drv;
                    float h_next = (u_pre > d4.y) ? 1.0f : 0.0f;
                    g_u[bj] = (1.0f - h_next) * u_pre;
                    s_h[nxt][P_DIM + j] = h_next;
                    s_p[nxt][P_DIM + j] = d4.w * p_prev_j + d4.z * h_next;
                    if (h_next > 0.5f && g_spike_cnt != nullptr) {
                        g_spike_cnt[bj] += 1;
                    }
                }
            }
        }

        // Sync #1
        __syncthreads();

        // Phase B: Warp 0 drives PondWorld Stage 1 & Stage 2
        if (warp_id == 0) {
            evo_world_step_stage1_warp(
                tid, b, t, t_rec_base, rec_T, flags,
                shuf_B, shuf_t_base, shuf_T, shuf_intero_ext, rec_intero,
                s_pond, s_xraw, s_h[nxt], shuf_intero_perm
            );
            evo_world_step_stage2_warp(
                tid, b, t, t_end, t_rec_base, rec_T, t_traj_first, traj_stride, traj_S,
                flags, shuf_B, shuf_t_base, shuf_T, shuf_intero_ext,
                rec_rew, traj_buf, s_pond, s_xraw, s_h[nxt], s_p[nxt], s_p[buf], shuf_intero_perm
            );
        }

        // Sync #2
        __syncthreads();

        // Phase C: All threads compute 9D 4-GLU + 1-Gate GRU plasticity (zeroable weight target)
#if PLASTIC
        #pragma unroll
        for (int it = 0; it < MAX_ITERS; ++it) {
            int j = tid + it * BLOCK_THREADS;
            if (j < N_TIS) {
                size_t bj = (size_t)b * (size_t)N_TIS + (size_t)j;
#if NO_ABL
                bool do_upd = true;
#else
                bool is_les = (g_lesion != nullptr) && (__ldg(&g_lesion[bj]) != 0u);
                bool is_hid_zero = ((flags & V61_ABL_ZERO_HIDDEN) != 0) && (j >= N_PER_REG && j < 3 * N_PER_REG);
                bool is_mot = (j >= N_MID) && (j < N_MID + A_PORTS);
                bool do_upd = (!is_les) && (!is_hid_zero) && (is_mot || ((flags & V61_ABL_FREEZE_MID_PLAST) == 0));
#endif
                if (do_upd) {
                    int reg_j = (j < N_MID) ? (j / N_PER_REG) : 3;
                    int loc_base = P_DIM + reg_j * N_PER_REG + (N_PER_REG - N_LOC);
                    float h_t_val = s_h[nxt][P_DIM + j];
                    float p_t_val = s_p[nxt][P_DIM + j];
                    float l0 = s_h[nxt][loc_base + 0];
                    float l1 = s_h[nxt][loc_base + 1];
                    float g0 = s_h[nxt][P_DIM + N_MID + 2];
                    float g1 = s_h[nxt][P_DIM + N_MID + 3];
#if !NO_ABL
                    if ((flags & V61_ABL_ZERO_LOC) != 0) {
                        l0 = 0.0f;
                        l1 = 0.0f;
                    }
                    if ((flags & V61_ABL_ZERO_GLOB) != 0) {
                        g0 = 0.0f;
                        g1 = 0.0f;
                    }
#endif
                    int r_idx = __ldg(&g_rule_idx[bj]) & 7;
                    const float* s_pl = s_plast[r_idx];
                    float pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3;
                    v61_compute_pre_inv(h_t_val, p_t_val, l0, l1, g0, g1, s_pl, pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3);

                    #pragma unroll
                    for (int r = 0; r < K_IN; ++r) {
                        size_t eo = b_edge_base + (size_t)r * (size_t)N_TIS + (size_t)j;
                        unsigned int pk = (unsigned int)__ldg(&nb_pk_t[eo]);
                        int src = (int)(pk & 0x3FFFu);
#if NO_ABL
                        float p_pre = s_p_cur[src];
#else
                        bool is_bus = (pk & (1u << 17)) != 0u;
                        float p_pre = (is_bus && ((flags & V61_ABL_ZERO_INTER_BUS) != 0)) ? 0.0f : s_p_cur[src];
#endif
                        float v0 = ((pk & (1u << 18)) != 0u) ? -p_pre : p_pre;
                        float e_upd, w_upd;
                        v61_eval_1gate_gru_edge(
                            v0, g_e_t[eo], g_W_t[eo], pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3, s_pl, e_upd, w_upd
                        );
                        g_e_t[eo] = e_upd;
                        g_W_t[eo] = w_upd;
                    }
                }
            }
        }
#endif

#if !NO_ABL
        if (evo_world_zero_h_at_tick(t, flags, s_pond)) {
            #pragma unroll
            for (int it = 0; it < MAX_ITERS; ++it) {
                int j = tid + it * BLOCK_THREADS;
                if (j < N_TIS && (j < N_MID || j >= N_MID + A_PORTS)) {
                    g_u[(size_t)b * (size_t)N_TIS + (size_t)j] = 0.0f;
                    s_h[nxt][P_DIM + j] = 0.0f;
                    s_p[nxt][P_DIM + j] = 0.0f;
                }
            }
        }
#endif
        // Sync #3
        __syncthreads();
        buf = nxt;
    }

    if (tid < P_DIM) {
        g_p_src[(size_t)b * (size_t)N_SRC + (size_t)tid] = s_p[buf][tid];
    }
    for (int j = tid; j < N_TIS; j += BLOCK_THREADS) {
        g_h[(size_t)b * (size_t)N_TIS + (size_t)j] = s_h[buf][P_DIM + j];
        g_p_src[(size_t)b * (size_t)N_SRC + (size_t)(P_DIM + j)] = s_p[buf][P_DIM + j];
    }
#endif

    // Flush world state & accumulators
#if REG_MODE == 1
    if (tid == POND_TID) {
        evo_world_flush_smem(b, s_pond, g_mot_max_abs, EVO_WORLD_KERNEL_ARGS_PASS);
    }
#else
    if (tid == 0) {
        evo_world_flush_smem(b, s_pond, g_mot_max_abs, EVO_WORLD_KERNEL_ARGS_PASS);
    }
#endif
}
"""
    return neural_defs + "\n" + world_defines_cu + "\n" + world_helpers_cu + "\n" + neural_helpers + "\n" + kernel


def _compile_single_v61_variant(
    *,
    n_mid: int,
    plastic: bool,
    no_abl: bool,
    reg_mode: int,
    block_threads: int,
    min_blks_per_sm: int,
    max_iters: int,
    device: torch.device,
) -> tuple[ctypes.c_void_p, ctypes.c_void_p, dict[str, Any]]:
    dev_idx = _ensure_cuda_context(device)
    props = torch.cuda.get_device_properties(dev_idx)
    maj, min_ = int(props.major), int(props.minor)
    nm, _, _, n_tis = validate_v61_n_mid(n_mid)
    src = build_v61_stitched_cuda_source(
        n_mid=nm,
        plastic_mode=bool(plastic),
        no_abl=bool(no_abl),
        block_threads=int(block_threads),
        min_blks_per_sm=int(min_blks_per_sm),
        reg_mode=int(reg_mode),
        max_iters=int(max_iters),
    )
    key = ("v61_rollout", dev_idx, nm, int(bool(plastic)), int(bool(no_abl)), int(reg_mode), int(block_threads), int(min_blks_per_sm), int(max_iters))
    with torch.cuda.device(dev_idx):
        mod, fn, raw_attrs = _ROLLOUT_POOL.get_or_compile(
            key=key,
            src=src,
            func_name="v61_rollout_chunk",
            prefix=f"v61_d{dev_idx}",
            cu_name=f"celltype_v61_n{nm}.cu",
            device=device,
        )
        max_thr = int(raw_attrs["max_threads_per_block"])
        blks_sm = get_cuda_occupancy(fn, int(block_threads), 0) if max_thr >= int(block_threads) else 0
    attrs: dict[str, Any] = dict(raw_attrs)
    attrs.update({
        "kernel": "v61_rollout_chunk",
        "world_id": "pond_v61",
        "version_tag": _KERNEL_VERSION_TAG,
        "arch": f"sm_{maj}{min_}",
        "device_index": dev_idx,
        "n_mid": nm,
        "n_tis": n_tis,
        "n_src": V61_P_SENS + n_tis,
        "plastic": bool(plastic),
        "no_abl": bool(no_abl),
        "reg_mode": int(reg_mode),
        "block_threads": int(block_threads),
        "min_blks_per_sm": int(min_blks_per_sm),
        "max_iters": int(max_iters),
        "static_shm_bytes": int(raw_attrs["shared_size_bytes"]),
        "shared_bytes": int(raw_attrs["shared_size_bytes"]),
        "active_blks_per_sm": int(blks_sm),
    })
    return mod, fn, attrs


def _get_or_compile_v61_kernel(
    *,
    n_mid: int,
    plastic: bool,
    no_abl: bool,
    device: torch.device,
) -> tuple[ctypes.c_void_p, ctypes.c_void_p, dict[str, Any]]:
    dev_idx = _ensure_cuda_context(device)
    props = torch.cuda.get_device_properties(dev_idx)
    maj, min_ = int(props.major), int(props.minor)
    nm, _, _, _ = validate_v61_n_mid(n_mid)
    pl = bool(plastic)
    na = bool(no_abl)

    cache_key = (dev_idx, maj, min_, nm, int(pl), int(na))
    with _POOL_LOCK:
        cached = _SELECTED_KERNEL_CACHE.get(cache_key)
        if cached is not None:
            return cached

        plan = _select_v61_launch_plan(nm)
        last_attrs: dict[str, Any] | None = None
        chosen: tuple[ctypes.c_void_p, ctypes.c_void_p, dict[str, Any]] | None = None
        for bt_try, rm_try, mi_try, mb_try in plan:
            mod, fn, attrs = _compile_single_v61_variant(
                n_mid=nm,
                plastic=pl,
                no_abl=na,
                reg_mode=rm_try,
                block_threads=bt_try,
                min_blks_per_sm=mb_try,
                max_iters=mi_try,
                device=device,
            )
            last_attrs = attrs
            ok_spill = attrs["local_spill_bytes"] == 0
            ok_regs = 0 < attrs["num_regs"] <= 255
            ok_occ = attrs["active_blks_per_sm"] >= 1
            if ok_spill and ok_regs and ok_occ and attrs["active_blks_per_sm"] >= mb_try:
                chosen = (mod, fn, attrs)
                break
            if chosen is None and ok_spill and ok_regs and ok_occ:
                chosen = (mod, fn, attrs)

        if chosen is None:
            raise RuntimeError(
                f"V6.1 kernel failed constraints (0B spill, 0<regs<=255, >=1 blk/SM): {last_attrs}"
            )
        _SELECTED_KERNEL_CACHE[cache_key] = chosen
        return chosen


def probe_v61_kernel_attrs(
    *,
    n_mid: int = DEFAULT_N_MID,
    plastic: bool = True,
    no_abl: bool = False,
    gpu_profile: str = "auto",
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Compile/fetch V6.1 rollout kernel and return hardware resource attributes."""
    enforce_pure_fp32()
    dev = torch.device(device)
    _, _, attrs = _get_or_compile_v61_kernel(
        n_mid=int(n_mid),
        plastic=bool(plastic),
        no_abl=bool(no_abl),
        device=dev,
    )
    out = dict(attrs)
    out["gpu_profile"] = detect_gpu_profile(gpu_profile)
    return out


def probe_all_v61_kernels(
    *,
    n_mids: tuple[int, ...] = V61_N_MIDS,
    gpu_profile: str = "auto",
    device: torch.device | str = "cuda",
    verbose: bool = True,
) -> dict[str, Any]:
    """Verify `local_spill_bytes == 0 B` across `n_mid in {384, 768, 1152}` for dev_wire, repair, and rollout."""
    enforce_pure_fp32()
    dev = torch.device(device)
    dw_info = get_v61_dev_wire_attrs(dev)
    assert dw_info["local_spill_bytes"] == 0, f"dev_wire spill != 0: {dw_info}"

    variants: dict[str, dict[str, Any]] = {}
    max_spill = int(dw_info["local_spill_bytes"])
    max_regs = max(int(dw_info["wire_attrs"]["num_regs"]), int(dw_info["repair_attrs"]["num_regs"]))
    min_blks = min(int(dw_info["wire_attrs"]["active_blks_per_sm"]), int(dw_info["repair_attrs"]["active_blks_per_sm"]))

    for nm in n_mids:
        for pl in (True, False):
            for na in (True, False):
                vkey = f"pond_v61_n{nm}_pl{int(pl)}_na{int(na)}"
                at = probe_v61_kernel_attrs(
                    n_mid=nm,
                    plastic=pl,
                    no_abl=na,
                    gpu_profile=gpu_profile,
                    device=dev,
                )
                variants[vkey] = at
                max_spill = max(max_spill, int(at["local_spill_bytes"]))
                max_regs = max(max_regs, int(at["num_regs"]))
                min_blks = min(min_blks, int(at["active_blks_per_sm"]))
                assert at["local_spill_bytes"] == 0, f"Local spill in {vkey}: {at}"
                assert 0 < at["num_regs"] <= 255
                assert at["active_blks_per_sm"] >= 1
                if verbose:
                    print(
                        f"  [{vkey:27s}] rm={at['reg_mode']} bt={at['block_threads']:3d} "
                        f"regs={at['num_regs']:3d} spill={at['local_spill_bytes']}B "
                        f"shm={at['static_shm_bytes']:5d}B blk/sm={at['active_blks_per_sm']} ({at['image_kind']})",
                        flush=True,
                    )

    return {
        "passed": max_spill == 0,
        "all_zero_spill": max_spill == 0,
        "max_local_spill_bytes": max_spill,
        "max_num_regs": max_regs,
        "min_active_blks_per_sm": min_blks,
        "dev_wire_info": dw_info,
        "rollout_variants": variants,
    }


# ---------------------------------------------------------------------------
# Host State Packing, Ablation Flags, Live Stats & Output Assembly
# ---------------------------------------------------------------------------


def _pack_v61_ablate_flags(
    ablate_map: dict[str, int],
    *,
    flags: int = 0,
    plastic: bool = True,
    no_plast: bool = False,
    freeze_mid_plast: bool = False,
    omit_sens: bool = False,
    omit_satiety: bool = False,
    zero_h_mid: bool = False,
    ablate_inhib: bool = False,
    shuf_intero: bool = False,
    zero_glob: bool = False,
    zero_loc: bool = False,
    zero_hidden_regions: bool = False,
    omit_shadow: bool = False,
    zero_inter_bus: bool = False,
) -> int:
    out = int(flags)
    if (not bool(plastic) or bool(no_plast)) and ("no_plast" in ablate_map):
        out |= int(ablate_map["no_plast"])
    if freeze_mid_plast:
        out |= int(ablate_map["freeze_mid_plast"])
    if omit_sens:
        out |= int(ablate_map["omit_sens"])
    if omit_satiety:
        out |= int(ablate_map["omit_satiety"])
    if zero_h_mid:
        out |= int(ablate_map["zero_h_mid"])
    if ablate_inhib:
        out |= int(ablate_map["ablate_inhib"])
    if shuf_intero:
        out |= int(ablate_map["shuf_intero"])
    if zero_glob:
        out |= int(ablate_map["zero_glob"])
    if zero_loc:
        out |= int(ablate_map["zero_loc"])
    if zero_hidden_regions:
        out |= int(ablate_map["zero_hidden_regions"])
    if omit_shadow:
        out |= int(ablate_map["omit_shadow"])
    if zero_inter_bus:
        out |= int(ablate_map["zero_inter_bus"])
    return out


def _normalize_lesion_mask_v61(
    lesion_mask: torch.Tensor | None,
    B: int,
    n_mid: int,
    dev: torch.device,
) -> torch.Tensor | None:
    """Normalize lesion mask (`[B, sum(n_int_reg)]`, `[B, n_mid]`, or `[B, n_tis]`) to `bool[B, n_tis]`."""
    if lesion_mask is None:
        return None
    nm, n_per_reg, n_int_reg, n_tis = validate_v61_n_mid(n_mid)
    tot_int = sum(n_int_reg)
    lm = lesion_mask.to(device=dev) != 0
    if lm.ndim != 2 or int(lm.shape[0]) != B:
        raise ValueError(f"Expected lesion_mask batch {B}, got shape {tuple(lm.shape)}")

    out = torch.zeros((B, n_tis), dtype=torch.bool, device=dev)
    w_dim = int(lm.shape[1])
    if w_dim == tot_int:
        off = 0
        for r in range(V61_R):
            nr = n_int_reg[r]
            out[:, r * n_per_reg : r * n_per_reg + nr] = lm[:, off : off + nr]
            off += nr
    elif w_dim in (nm, n_tis):
        for r in range(V61_R):
            nr = n_int_reg[r]
            out[:, r * n_per_reg : r * n_per_reg + nr] = lm[:, r * n_per_reg : r * n_per_reg + nr]
    else:
        raise ValueError(
            f"Incompatible lesion_mask dim {w_dim}; expected {tot_int} (sum(n_int_reg)), {nm} (n_mid), or {n_tis} (n_tis)"
        )
    return out.contiguous()


def _compute_v61_live_stats(
    *,
    spike_cnt: torch.Tensor,
    node_type: torch.Tensor,
    W_final: torch.Tensor,
    W_init: torch.Tensor,
    n_mid: int,
    t_done: int,
) -> dict[str, torch.Tensor]:
    """Compute per-region firing rates (`174/166/166/174` internals @768), Inhib rates, motor/glob rates & weights."""
    nm, n_per_reg, n_int_reg, _ = validate_v61_n_mid(n_mid)
    b_tot = int(spike_cnt.shape[0])
    dev = spike_cnt.device
    t_f = float(max(1, int(t_done)))
    sc_f = spike_cnt.to(device=dev, dtype=torch.float32)
    nt = node_type.to(device=dev)

    reg_rates: list[torch.Tensor] = []
    int_rates: list[torch.Tensor] = []
    inh_rates: list[torch.Tensor] = []
    exc_rates: list[torch.Tensor] = []

    for r in range(V61_R):
        r0 = r * n_per_reg
        r1 = r0 + n_per_reg
        reg_rates.append(sc_f[:, r0:r1].mean(dim=1) / t_f)

        i1 = r0 + n_int_reg[r]
        sc_int = sc_f[:, r0:i1]
        nt_int = nt[:, r0:i1]
        int_rates.append(sc_int.mean(dim=1) / t_f)

        m_inh = (nt_int == V61_TYPE_INHIB).to(torch.float32)
        cnt_inh = m_inh.sum(dim=1)
        inh_r = torch.where(cnt_inh > 0.0, (sc_int * m_inh).sum(dim=1) / (cnt_inh.clamp_min(1.0) * t_f), torch.zeros((b_tot,), dtype=torch.float32, device=dev))
        inh_rates.append(inh_r)

        m_exc = (nt_int == V61_TYPE_EXC).to(torch.float32)
        cnt_exc = m_exc.sum(dim=1)
        exc_r = torch.where(cnt_exc > 0.0, (sc_int * m_exc).sum(dim=1) / (cnt_exc.clamp_min(1.0) * t_f), torch.zeros((b_tot,), dtype=torch.float32, device=dev))
        exc_rates.append(exc_r)

    reg_fire_rates = torch.stack(reg_rates, dim=1)       # [B, 4]
    int_fire_rates = torch.stack(int_rates, dim=1)       # [B, 4]
    inhib_fire_rates = torch.stack(inh_rates, dim=1)     # [B, 4]
    exc_fire_rates = torch.stack(exc_rates, dim=1)       # [B, 4]

    sc_mot = sc_f[:, nm : nm + V61_N_MOT]
    sc_glob = sc_f[:, nm + V61_N_MOT : nm + V61_N_OUT]
    mot_fire_rate = sc_mot.mean(dim=1) / t_f
    glob_fire_rate = sc_glob.mean(dim=1) / t_f
    mot_alive_frac = (sc_mot.sum(dim=1) > 0.0).to(torch.float32)
    mot_dead_port_frac = (sc_mot <= 0.0).to(torch.float32).mean(dim=1)

    sc_mid = sc_f[:, :nm]
    alive_frac = (sc_mid > 0.0).to(torch.float32).mean(dim=1)
    firing_density = sc_mid.mean(dim=1) / t_f
    always_1_frac = ((sc_mid / t_f) > 0.95).to(torch.float32).mean(dim=1)

    w_cur = W_final.to(device=dev, dtype=torch.float32)
    w_ref = W_init.to(device=dev, dtype=torch.float32)
    w_mean = w_cur.mean(dim=(1, 2))
    w_std = w_cur.std(dim=(1, 2), unbiased=False)
    w_zero_frac = (w_cur <= 1e-6).to(torch.float32).mean(dim=(1, 2))
    active_pos_frac = (w_cur > 0.0).to(torch.float32).mean(dim=(1, 2))
    dw_active_frac = ((w_cur - w_ref).abs() > 1e-4).to(torch.float32).mean(dim=(1, 2))

    return {
        "reg_fire_rates": reg_fire_rates,
        "int_fire_rates": int_fire_rates,
        "inhib_fire_rates": inhib_fire_rates,
        "exc_fire_rates": exc_fire_rates,
        "mot_fire_rate": mot_fire_rate,
        "glob_fire_rate": glob_fire_rate,
        "mot_alive_frac": mot_alive_frac,
        "mot_dead_port_frac": mot_dead_port_frac,
        "mot_fire_cnt": sc_mot,
        "alive_frac": alive_frac,
        "firing_density": firing_density,
        "always_1_frac": always_1_frac,
        "w_mean": w_mean,
        "w_std": w_std,
        "w_zero_frac": w_zero_frac,
        "active_pos_frac": active_pos_frac,
        "dw_active_frac": dw_active_frac,
    }


def _assemble_v61_output(
    *,
    snippet: dict[str, Any],
    B: int,
    nm: int,
    t_done: int,
    g_pond_pose: torch.Tensor,
    g_pond_blobs: torch.Tensor,
    g_pond_i32: torch.Tensor,
    g_pond_acc: torch.Tensor,
    g_u: torch.Tensor,
    g_h: torch.Tensor,
    g_p_src: torch.Tensor,
    W_init: torch.Tensor,
    W_final: torch.Tensor,
    e_final: torch.Tensor,
    node_type: torch.Tensor,
    g_spike_cnt: torch.Tensor | None,
    rec_rew: torch.Tensor | None,
    rec_intero: torch.Tensor | None,
    traj_stride: int,
    traj_S: int,
    traj_buf: torch.Tensor | None,
    return_final_state: bool,
    return_live_stats: bool,
    backend: str,
    dev: torch.device,
) -> dict[str, Any]:
    out = dict(snippet["unpack_summary_from_acc"](g_pond_acc, int(t_done)))
    out["backend"] = backend
    out["t_done"] = int(t_done)

    if rec_rew is not None:
        out["rew_trace"] = rec_rew
    if rec_intero is not None:
        out["intero_trace"] = rec_intero

    if traj_stride > 0:
        if traj_buf is not None and traj_S > 0:
            out["traj"] = {
                "x": traj_buf[:, :, 0].contiguous(),
                "y": traj_buf[:, :, 1].contiguous(),
                "th": traj_buf[:, :, 2].contiguous(),
                "cx": traj_buf[:, :, 3:9].contiguous(),
                "cy": traj_buf[:, :, 9:15].contiguous(),
                "E": traj_buf[:, :, 15:21].contiguous(),
                "shadow": traj_buf[:, :, 21].contiguous(),
                "shadow_tau": traj_buf[:, :, 22].contiguous(),
                "m_log": traj_buf[:, :, 23:25].contiguous(),
                "r": traj_buf[:, :, 25].contiguous(),
                "dH": traj_buf[:, :, 25].contiguous(),
                "s1": traj_buf[:, :, 26].contiguous(),
                "s2": traj_buf[:, :, 27].contiguous(),
                "u_rot": traj_buf[:, :, 28].contiguous(),
                "bite": traj_buf[:, :, 29].contiguous(),
            }
        else:
            out["traj"] = {
                "x": torch.empty((B, 0), dtype=torch.float32, device=dev),
                "y": torch.empty((B, 0), dtype=torch.float32, device=dev),
                "th": torch.empty((B, 0), dtype=torch.float32, device=dev),
                "cx": torch.empty((B, 0, 6), dtype=torch.float32, device=dev),
                "cy": torch.empty((B, 0, 6), dtype=torch.float32, device=dev),
                "E": torch.empty((B, 0, 6), dtype=torch.float32, device=dev),
                "shadow": torch.empty((B, 0), dtype=torch.float32, device=dev),
                "shadow_tau": torch.empty((B, 0), dtype=torch.float32, device=dev),
                "m_log": torch.empty((B, 0, 2), dtype=torch.float32, device=dev),
                "r": torch.empty((B, 0), dtype=torch.float32, device=dev),
                "dH": torch.empty((B, 0), dtype=torch.float32, device=dev),
                "s1": torch.empty((B, 0), dtype=torch.float32, device=dev),
                "s2": torch.empty((B, 0), dtype=torch.float32, device=dev),
                "u_rot": torch.empty((B, 0), dtype=torch.float32, device=dev),
                "bite": torch.empty((B, 0), dtype=torch.float32, device=dev),
            }

    if return_final_state:
        acc_keys: tuple[str, ...] = tuple(snippet["acc_keys"])
        acc_col = {k: g_pond_acc[:, idx] for idx, k in enumerate(acc_keys)}
        state_only = {"s1", "s2", "last_u1", "last_u2", "last_urot", "last_bite"}
        accum_dict = {k: acc_col[k].clone() for k in acc_keys if k not in state_only}
        ps_out: dict[str, Any] = {
            "x": g_pond_pose[:, 0].clone(),
            "y": g_pond_pose[:, 1].clone(),
            "vx": g_pond_pose[:, 2].clone(),
            "vy": g_pond_pose[:, 3].clone(),
            "th": g_pond_pose[:, 4].clone(),
            "om": g_pond_pose[:, 5].clone(),
            "cx": g_pond_blobs[:, 0:6].clone(),
            "cy": g_pond_blobs[:, 6:12].clone(),
            "E": g_pond_blobs[:, 12:18].clone(),
            "rng_cnt": g_pond_i32[:, 0].clone(),
            "shadow_rng_cnt": g_pond_i32[:, 1].clone(),
            "shadow": g_pond_i32[:, 2].clone(),
            "shadow_tau": g_pond_i32[:, 3].clone(),
            "s1": acc_col["s1"].clone(),
            "s2": acc_col["s2"].clone(),
            "last_u1": acc_col["last_u1"].clone(),
            "last_u2": acc_col["last_u2"].clone(),
            "last_urot": acc_col["last_urot"].clone(),
            "last_bite": acc_col["last_bite"].clone(),
            "t_done": int(t_done),
            "accum": accum_dict,
        }
        fs: dict[str, Any] = {
            "u": g_u,
            "h": g_h,
            "p": g_p_src,
            "e": e_final,
            "W": W_final,
            "pond_state": ps_out,
            "world_id": "pond_v61",
            "t_done": int(t_done),
        }
        if g_spike_cnt is not None:
            fs["spike_cnt"] = g_spike_cnt
        out["final_state"] = fs

    if return_live_stats and g_spike_cnt is not None:
        out["live_stats"] = _compute_v61_live_stats(
            spike_cnt=g_spike_cnt,
            node_type=node_type,
            W_final=W_final,
            W_init=W_init,
            n_mid=nm,
            t_done=int(t_done),
        )
    return out


# ---------------------------------------------------------------------------
# CUDA Rollout Launcher (`run_v61_rollout_cuda`)
# ---------------------------------------------------------------------------


def _read_ps_tensor(ps_in: dict[str, Any], acc_in: dict[str, Any] | None, key: str, default: float, B: int, dev: torch.device) -> torch.Tensor:
    if key in ps_in and ps_in[key] is not None:
        return torch.as_tensor(ps_in[key], dtype=torch.float32, device=dev).reshape(B).clone()
    if acc_in is not None and key in acc_in and acc_in[key] is not None:
        return torch.as_tensor(acc_in[key], dtype=torch.float32, device=dev).reshape(B).clone()
    return torch.full((B,), float(default), dtype=torch.float32, device=dev)


def _prepare_shuf_tensors(
    *,
    shuf_intero_ext: torch.Tensor | None,
    shuf_intero_perm: torch.Tensor | None,
    B: int,
    B_pond: int,
    t_start: int,
    t_end: int,
    run_ticks: int,
    dev: torch.device,
) -> tuple[torch.Tensor | None, torch.Tensor | None, int, int, int]:
    if shuf_intero_ext is None:
        if shuf_intero_perm is not None:
            raise ValueError("shuf_intero_perm requires shuf_intero_ext")
        return None, None, 0, 0, 0

    shuf_c = shuf_intero_ext.to(device=dev, dtype=torch.float32).contiguous()
    if shuf_c.ndim != 3 or int(shuf_c.shape[2]) != 4:
        raise ValueError(f"Expected shuf_intero_ext shape (B_or_1, T, 4), got {tuple(shuf_c.shape)}")
    shuf_B = int(shuf_c.shape[0])
    if shuf_B not in (1, B, B_pond) and (B % shuf_B) != 0:
        raise ValueError(f"Incompatible shuf_intero_ext batch {shuf_B} for B={B}, B_pond={B_pond}")
    shuf_T = int(shuf_c.shape[1])
    if shuf_T >= t_end:
        shuf_t_base = 0
    elif shuf_T == run_ticks:
        shuf_t_base = t_start
    else:
        raise ValueError(f"shuf_intero_ext length {shuf_T} insufficient for t_start={t_start}, t_end={t_end}")

    perm_c: torch.Tensor | None = None
    if shuf_intero_perm is not None:
        p_t = shuf_intero_perm.to(device=dev, dtype=torch.int32).contiguous()
        if p_t.ndim == 1:
            if int(p_t.shape[0]) != shuf_T:
                raise ValueError(f"shuf_intero_perm length {p_t.shape[0]} != shuf_T={shuf_T}")
            perm_c = p_t
        elif p_t.ndim == 2:
            shuf_c = pond_v61.apply_v61_shuf_intero_perm(shuf_c, p_t)
            perm_c = None
        else:
            raise ValueError(f"Expected 1D or 2D shuf_intero_perm, got shape {tuple(p_t.shape)}")
    return shuf_c, perm_c, shuf_B, shuf_t_base, shuf_T


def run_v61_rollout_cuda(
    pond_batch: pond_v61.PondV61CleanBatch,
    *,
    nb_pk: torch.Tensor,
    W_init: torch.Tensor,
    n_dyn4: torch.Tensor,
    rule_idx: torch.Tensor,
    node_type: torch.Tensor,
    plast_w: torch.Tensor | None,
    lam_p_S: torch.Tensor | float,
    n_mid: int = DEFAULT_N_MID,
    plastic: bool = True,
    flags: int = 0,
    no_plast: bool = False,
    freeze_mid_plast: bool = False,
    omit_sens: bool = False,
    omit_satiety: bool = False,
    zero_h_mid: bool = False,
    ablate_inhib: bool = False,
    shuf_intero: bool = False,
    zero_glob: bool = False,
    zero_loc: bool = False,
    zero_hidden_regions: bool = False,
    omit_shadow: bool = False,
    zero_inter_bus: bool = False,
    shuf_intero_ext: torch.Tensor | None = None,
    shuf_intero_perm: torch.Tensor | None = None,
    lesion_mask: torch.Tensor | None = None,
    total_ticks: int | None = None,
    chunk_trials: int | None = None,
    return_rew_trace: bool = False,
    return_intero_trace: bool = False,
    return_traj_stride: int = 0,
    return_final_state: bool = False,
    return_live_stats: bool = False,
    init_state: dict[str, Any] | None = None,
    gpu_profile: str = "auto",
) -> dict[str, Any]:
    """Run zero-spill pure-FP32 NVRTC CUDA rollout for `celltype_v61` on `pond_v61`."""
    enforce_pure_fp32()
    nm, _, _, n_tis = validate_v61_n_mid(n_mid)
    n_src = V61_P_SENS + n_tis
    B = int(nb_pk.shape[0])
    dev = W_init.device
    if dev.type != "cuda":
        raise ValueError(f"run_v61_rollout_cuda requires CUDA tensors, got {dev}")
    dev_idx = _ensure_cuda_context(dev)

    snippet = _get_world_snippet(no_abl=False)
    ablate_map: dict[str, int] = snippet["ablate_flags"]
    eff_flags = _pack_v61_ablate_flags(
        ablate_map,
        flags=int(flags),
        plastic=bool(plastic),
        no_plast=bool(no_plast),
        freeze_mid_plast=bool(freeze_mid_plast),
        omit_sens=bool(omit_sens),
        omit_satiety=bool(omit_satiety),
        zero_h_mid=bool(zero_h_mid),
        ablate_inhib=bool(ablate_inhib),
        shuf_intero=bool(shuf_intero or (shuf_intero_ext is not None)),
        zero_glob=bool(zero_glob),
        zero_loc=bool(zero_loc),
        zero_hidden_regions=bool(zero_hidden_regions),
        omit_shadow=bool(omit_shadow),
        zero_inter_bus=bool(zero_inter_bus),
    )
    eff_plastic = (eff_flags & int(ablate_map["no_plast"])) == 0

    pb_dev = pond_batch if pond_batch.device == dev else pond_batch.to(dev)
    B_pond = pb_dev.batch_size
    if B > 0 and (B_pond <= 0 or (B != B_pond and (B % B_pond) != 0)):
        raise ValueError(f"Incompatible PondBatch size B_pond={B_pond} for organism batch B={B}")

    plast_w_c: torch.Tensor | None = None
    if eff_plastic:
        if plast_w is None:
            raise ValueError("run_v61_rollout_cuda with plastic=True requires plast_w [B, 8, 100]")
        pw_t = plast_w.to(device=dev, dtype=torch.float32)
        if pw_t.ndim == 2 and int(pw_t.shape[1]) == 8 * V61_PLAST_DIM:
            pw_t = pw_t.view(B, 8, V61_PLAST_DIM)
        if tuple(pw_t.shape) != (B, 8, V61_PLAST_DIM):
            raise ValueError(f"Expected plast_w {(B, 8, V61_PLAST_DIM)}, got {tuple(plast_w.shape)}")
        plast_w_c = pw_t.contiguous()

    t_start = 0
    if init_state is not None:
        ps_in = init_state["pond_state"]
        t_start = int(ps_in.get("t_done", ps_in.get("t", 0)))
    if total_ticks is None:
        run_ticks = max(0, int(pb_dev.total_ticks) - t_start)
    else:
        run_ticks = max(0, int(total_ticks))
    t_end = t_start + run_ticks

    acc_keys: tuple[str, ...] = tuple(snippet["acc_keys"])
    acc_defaults: dict[str, float] = dict(snippet.get("acc_defaults", {}))
    n_pond_acc = len(acc_keys)

    if init_state is not None:
        ps_in = init_state["pond_state"]
        acc_in = ps_in.get("accum")
        g_u = init_state["u"].to(device=dev, dtype=torch.float32).clone().contiguous()
        g_h = init_state["h"].to(device=dev, dtype=torch.float32).clone().contiguous()
        g_p_src = init_state["p"].to(device=dev, dtype=torch.float32).clone().contiguous()
        w_start_t = init_state["W"].to(device=dev, dtype=torch.float32)
        e_start_t = init_state["e"].to(device=dev, dtype=torch.float32)
        g_pond_pose = torch.stack(
            [ps_in[k].to(device=dev, dtype=torch.float32) for k in ("x", "y", "vx", "vy", "th", "om")],
            dim=-1,
        ).contiguous()
        g_pond_blobs = torch.cat(
            [ps_in[k].to(device=dev, dtype=torch.float32) for k in ("cx", "cy", "E")],
            dim=-1,
        ).contiguous()
        g_pond_i32 = torch.stack(
            [ps_in[k].to(device=dev, dtype=torch.int32) for k in ("rng_cnt", "shadow_rng_cnt", "shadow", "shadow_tau")],
            dim=-1,
        ).contiguous()
        g_pond_acc = torch.stack(
            [_read_ps_tensor(ps_in, acc_in, k, acc_defaults.get(k, 0.0), B, dev) for k in acc_keys],
            dim=-1,
        ).contiguous()
        spike_in = init_state.get("spike_cnt")
    else:
        g_u = torch.zeros((B, n_tis), dtype=torch.float32, device=dev)
        g_h = torch.zeros((B, n_tis), dtype=torch.float32, device=dev)
        g_p_src = torch.zeros((B, n_src), dtype=torch.float32, device=dev)
        w_start_t = W_init.to(device=dev, dtype=torch.float32)
        e_start_t = torch.zeros((B, n_tis, V61_K_IN), dtype=torch.float32, device=dev)
        g_pond_pose = torch.zeros((B, 6), dtype=torch.float32, device=dev)
        if B > 0:
            if B == B_pond:
                g_pond_pose[:, 4].copy_(pb_dev.init_theta)
                g_pond_blobs = torch.cat([pb_dev.init_cx, pb_dev.init_cy, pb_dev.init_E], dim=-1).contiguous()
            else:
                w_idx = torch.arange(B, dtype=torch.long, device=dev) % B_pond
                g_pond_pose[:, 4].copy_(pb_dev.init_theta.index_select(0, w_idx))
                g_pond_blobs = torch.cat(
                    [
                        pb_dev.init_cx.index_select(0, w_idx),
                        pb_dev.init_cy.index_select(0, w_idx),
                        pb_dev.init_E.index_select(0, w_idx),
                    ],
                    dim=-1,
                ).contiguous()
        else:
            g_pond_blobs = torch.zeros((0, 18), dtype=torch.float32, device=dev)
        g_pond_i32 = torch.zeros((B, 4), dtype=torch.int32, device=dev)
        g_pond_acc = torch.zeros((B, n_pond_acc), dtype=torch.float32, device=dev)
        for col_i, k in enumerate(acc_keys):
            if k in acc_defaults:
                g_pond_acc[:, col_i].fill_(float(acc_defaults[k]))
        spike_in = None

    need_spikes = bool(return_live_stats or (return_final_state and spike_in is not None))
    if need_spikes:
        if spike_in is not None:
            g_spike_cnt: torch.Tensor | None = spike_in.to(device=dev, dtype=torch.int32).clone().contiguous()
        else:
            g_spike_cnt = torch.zeros((B, n_tis), dtype=torch.int32, device=dev)
    else:
        g_spike_cnt = None

    g_mot_max_abs = torch.zeros((B, V61_A_PORTS), dtype=torch.float32, device=dev) if return_live_stats else None

    rec_rew = torch.empty((B, run_ticks), dtype=torch.float32, device=dev) if return_rew_trace else None
    rec_intero = torch.empty((B, run_ticks, 4), dtype=torch.float32, device=dev) if return_intero_trace else None

    traj_stride = max(0, int(return_traj_stride))
    if traj_stride > 0 and run_ticks > 0:
        t_traj_first = ((t_start + traj_stride - 1) // traj_stride) * traj_stride
        traj_S = 0 if t_traj_first >= t_end else ((t_end - 1 - t_traj_first) // traj_stride + 1)
    else:
        t_traj_first = 0
        traj_S = 0
    traj_buf = torch.empty((B, traj_S, int(snippet["traj_pack_dim"])), dtype=torch.float32, device=dev) if traj_S > 0 else None

    shuf_c, perm_c, shuf_B, shuf_t_base, shuf_T = _prepare_shuf_tensors(
        shuf_intero_ext=shuf_intero_ext,
        shuf_intero_perm=shuf_intero_perm,
        B=B,
        B_pond=B_pond,
        t_start=t_start,
        t_end=t_end,
        run_ticks=run_ticks,
        dev=dev,
    )
    lesion_b = _normalize_lesion_mask_v61(lesion_mask, B, nm, dev)
    lesion_c = lesion_b.to(torch.uint8).contiguous() if lesion_b is not None else None

    if B == 0 or run_ticks == 0:
        return _assemble_v61_output(
            snippet=snippet,
            B=B,
            nm=nm,
            t_done=t_end,
            g_pond_pose=g_pond_pose,
            g_pond_blobs=g_pond_blobs,
            g_pond_i32=g_pond_i32,
            g_pond_acc=g_pond_acc,
            g_u=g_u,
            g_h=g_h,
            g_p_src=g_p_src,
            W_init=W_init,
            W_final=w_start_t.clone().contiguous(),
            e_final=e_start_t.clone().contiguous(),
            node_type=node_type,
            g_spike_cnt=g_spike_cnt,
            rec_rew=rec_rew,
            rec_intero=rec_intero,
            traj_stride=traj_stride,
            traj_S=traj_S,
            traj_buf=traj_buf,
            return_final_state=return_final_state,
            return_live_stats=return_live_stats,
            backend="cuda",
            dev=dev,
        )

    flags_for_noabl = eff_flags & (~int(ablate_map["no_plast"]))
    eff_no_abl = (
        (flags_for_noabl == 0)
        and (shuf_c is None)
        and (perm_c is None)
        and (lesion_c is None)
        and (not return_intero_trace)
    )

    _, fn, attrs = _get_or_compile_v61_kernel(
        n_mid=nm,
        plastic=eff_plastic,
        no_abl=eff_no_abl,
        device=dev,
    )
    reg_mode = int(attrs["reg_mode"])
    bt = int(attrs["block_threads"])

    nb_i32 = nb_pk.to(device=dev, dtype=torch.int32).contiguous()
    dyn4_c = n_dyn4.to(device=dev, dtype=torch.float32).contiguous()
    ridx_c = rule_idx.to(device=dev, dtype=torch.int32).contiguous()
    if isinstance(lam_p_S, (int, float)):
        lam_ps_c = torch.full((B,), float(lam_p_S), dtype=torch.float32, device=dev)
    else:
        lam_ps_c = lam_p_S.to(device=dev, dtype=torch.float32).reshape(B).contiguous()

    if reg_mode == 1:
        nb_arg = nb_i32
        W_work = w_start_t.clone().contiguous()
        e_work: torch.Tensor | None = e_start_t.clone().contiguous() if eff_plastic else None
    else:
        nb_arg = nb_i32.transpose(1, 2).contiguous()
        W_work = w_start_t.transpose(1, 2).contiguous()
        e_work = e_start_t.transpose(1, 2).contiguous() if eff_plastic else None

    if chunk_trials is None or int(chunk_trials) <= 0:
        c_trials = suggest_v61_chunk_trials(
            gpu_profile=gpu_profile,
            total_ticks=run_ticks,
            b_size=B,
            n_mid=nm,
        )
    else:
        c_trials = max(1, min(run_ticks, int(chunk_trials)))

    world_tensor_args = snippet["pack_cuda_args"](
        pb_dev, g_pond_pose, g_pond_blobs, g_pond_i32, g_pond_acc,
    )
    world_arg_ptrs = tuple(ctypes.c_void_p(int(t.data_ptr())) for t in world_tensor_args)

    def _ptr(t: torch.Tensor | None) -> ctypes.c_void_p:
        return ctypes.c_void_p(int(t.data_ptr()) if t is not None else 0)

    c_t_rec_base = ctypes.c_int(t_start)
    c_rec_T = ctypes.c_int(run_ticks)
    c_t_traj_first = ctypes.c_int(t_traj_first)
    c_traj_stride = ctypes.c_int(traj_stride)
    c_traj_S = ctypes.c_int(traj_S)
    c_B = ctypes.c_int(B)
    c_B_pond = ctypes.c_int(B_pond)
    c_flags = ctypes.c_int(eff_flags)
    c_shuf_B = ctypes.c_int(shuf_B)
    c_shuf_base = ctypes.c_int(shuf_t_base)
    c_shuf_T = ctypes.c_int(shuf_T)

    neural_arg_ptrs = (
        _ptr(lam_ps_c),
        _ptr(plast_w_c),
        _ptr(ridx_c),
        _ptr(dyn4_c),
        _ptr(nb_arg),
        _ptr(W_work),
        _ptr(e_work),
        _ptr(g_h),
        _ptr(g_u),
        _ptr(g_p_src),
        _ptr(shuf_c),
        _ptr(perm_c),
        _ptr(lesion_c),
        _ptr(rec_rew),
        _ptr(rec_intero),
        _ptr(traj_buf),
        _ptr(g_spike_cnt),
        _ptr(g_mot_max_abs),
    )

    stream_h = int(torch.cuda.current_stream(dev_idx).cuda_stream)
    with torch.cuda.device(dev_idx):
        for t0 in range(t_start, t_end, c_trials):
            t1 = min(t_end, t0 + c_trials)
            args = (
                ctypes.c_int(t0),
                ctypes.c_int(t1),
                c_t_rec_base,
                c_rec_T,
                c_t_traj_first,
                c_traj_stride,
                c_traj_S,
                c_B,
                c_B_pond,
                c_flags,
                c_shuf_B,
                c_shuf_base,
                c_shuf_T,
                *world_arg_ptrs,
                *neural_arg_ptrs,
            )
            params = (ctypes.c_void_p * len(args))(*(ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args))
            launch_cuda_kernel(
                fn,
                grid=(B, 1, 1),
                block=(bt, 1, 1),
                kernel_params=params,
                shared_mem_bytes=0,
                stream=stream_h,
            )

    W_final = W_work.transpose(1, 2).contiguous() if reg_mode == 0 else W_work
    if e_work is not None:
        e_final = e_work.transpose(1, 2).contiguous() if reg_mode == 0 else e_work
    else:
        e_final = e_start_t.clone().contiguous()

    return _assemble_v61_output(
        snippet=snippet,
        B=B,
        nm=nm,
        t_done=t_end,
        g_pond_pose=g_pond_pose,
        g_pond_blobs=g_pond_blobs,
        g_pond_i32=g_pond_i32,
        g_pond_acc=g_pond_acc,
        g_u=g_u,
        g_h=g_h,
        g_p_src=g_p_src,
        W_init=W_init,
        W_final=W_final,
        e_final=e_final,
        node_type=node_type,
        g_spike_cnt=g_spike_cnt,
        rec_rew=rec_rew,
        rec_intero=rec_intero,
        traj_stride=traj_stride,
        traj_S=traj_S,
        traj_buf=traj_buf,
        return_final_state=return_final_state,
        return_live_stats=return_live_stats,
        backend="cuda",
        dev=dev,
    )


# ---------------------------------------------------------------------------
# Pure-FP32 PyTorch Reference Rollout (`run_v61_rollout_torch`)
# ---------------------------------------------------------------------------


@torch.no_grad()
def run_v61_rollout_torch(
    pond_batch: pond_v61.PondV61CleanBatch,
    *,
    nb_pk: torch.Tensor,
    W_init: torch.Tensor,
    n_dyn4: torch.Tensor,
    rule_idx: torch.Tensor,
    node_type: torch.Tensor,
    plast_w: torch.Tensor | None,
    lam_p_S: torch.Tensor | float,
    n_mid: int = DEFAULT_N_MID,
    plastic: bool = True,
    flags: int = 0,
    no_plast: bool = False,
    freeze_mid_plast: bool = False,
    omit_sens: bool = False,
    omit_satiety: bool = False,
    zero_h_mid: bool = False,
    ablate_inhib: bool = False,
    shuf_intero: bool = False,
    zero_glob: bool = False,
    zero_loc: bool = False,
    zero_hidden_regions: bool = False,
    omit_shadow: bool = False,
    zero_inter_bus: bool = False,
    shuf_intero_ext: torch.Tensor | None = None,
    shuf_intero_perm: torch.Tensor | None = None,
    lesion_mask: torch.Tensor | None = None,
    total_ticks: int | None = None,
    return_rew_trace: bool = False,
    return_intero_trace: bool = False,
    return_traj_stride: int = 0,
    return_final_state: bool = False,
    return_live_stats: bool = False,
    init_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Pure-FP32 PyTorch reference rollout 1:1 matching `run_v61_rollout_cuda`."""
    enforce_pure_fp32()
    nm, n_per_reg, _, n_tis = validate_v61_n_mid(n_mid)
    n_src = V61_P_SENS + n_tis
    B = int(nb_pk.shape[0])
    dev = W_init.device

    snippet = _get_world_snippet(no_abl=False)
    ablate_map: dict[str, int] = snippet["ablate_flags"]
    eff_flags = _pack_v61_ablate_flags(
        ablate_map,
        flags=int(flags),
        plastic=bool(plastic),
        no_plast=bool(no_plast),
        freeze_mid_plast=bool(freeze_mid_plast),
        omit_sens=bool(omit_sens),
        omit_satiety=bool(omit_satiety),
        zero_h_mid=bool(zero_h_mid),
        ablate_inhib=bool(ablate_inhib),
        shuf_intero=bool(shuf_intero or (shuf_intero_ext is not None)),
        zero_glob=bool(zero_glob),
        zero_loc=bool(zero_loc),
        zero_hidden_regions=bool(zero_hidden_regions),
        omit_shadow=bool(omit_shadow),
        zero_inter_bus=bool(zero_inter_bus),
    )

    f_no_plast = (eff_flags & int(ablate_map["no_plast"])) != 0
    f_freeze_mid = (eff_flags & int(ablate_map["freeze_mid_plast"])) != 0
    f_omit_sens = (eff_flags & int(ablate_map["omit_sens"])) != 0
    f_omit_satiety = (eff_flags & int(ablate_map["omit_satiety"])) != 0
    f_zero_h_mid = (eff_flags & int(ablate_map["zero_h_mid"])) != 0
    f_ablate_inhib = (eff_flags & int(ablate_map["ablate_inhib"])) != 0
    f_shuf_intero = (eff_flags & int(ablate_map["shuf_intero"])) != 0
    f_zero_glob = (eff_flags & int(ablate_map["zero_glob"])) != 0
    f_zero_loc = (eff_flags & int(ablate_map["zero_loc"])) != 0
    f_zero_hidden = (eff_flags & int(ablate_map["zero_hidden_regions"])) != 0
    f_omit_shadow = (eff_flags & int(ablate_map["omit_shadow"])) != 0
    f_zero_bus = (eff_flags & int(ablate_map["zero_inter_bus"])) != 0
    eff_plastic = not f_no_plast

    pb_dev = pond_batch if pond_batch.device == dev else pond_batch.to(dev)
    B_pond = pb_dev.batch_size
    if B == 0 or B == B_pond:
        pb_exp = pb_dev
    else:
        pb_exp = pond_v61.index_select_v61_pond_batch(pb_dev, torch.arange(B, dtype=torch.long, device=dev) % B_pond)
    pw = pond_v61.PondWorldV61Clean(pb_exp)

    if init_state is not None:
        ps_in = init_state["pond_state"]
        t_done0 = int(ps_in.get("t_done", ps_in.get("t", 0)))
        pw.load_state(ps_in)
        u = init_state["u"].to(device=dev, dtype=torch.float32).clone()
        h = init_state["h"].to(device=dev, dtype=torch.float32).clone()
        p_src = init_state["p"].to(device=dev, dtype=torch.float32).clone()
        W = init_state["W"].to(device=dev, dtype=torch.float32).clone()
        e = init_state["e"].to(device=dev, dtype=torch.float32).clone()
        spike_in = init_state.get("spike_cnt")
    else:
        t_done0 = 0
        u = torch.zeros((B, n_tis), dtype=torch.float32, device=dev)
        h = torch.zeros((B, n_tis), dtype=torch.float32, device=dev)
        p_src = torch.zeros((B, n_src), dtype=torch.float32, device=dev)
        W = W_init.to(device=dev, dtype=torch.float32).clone()
        e = torch.zeros((B, n_tis, V61_K_IN), dtype=torch.float32, device=dev)
        spike_in = None

    run_ticks = int(total_ticks) if total_ticks is not None else max(0, int(pb_exp.total_ticks) - t_done0)
    t_end = t_done0 + run_ticks

    shuf_c, perm_c, shuf_B, shuf_t_base, _ = _prepare_shuf_tensors(
        shuf_intero_ext=shuf_intero_ext,
        shuf_intero_perm=shuf_intero_perm,
        B=B,
        B_pond=B_pond,
        t_start=t_done0,
        t_end=t_end,
        run_ticks=run_ticks,
        dev=dev,
    )

    lesion_b = _normalize_lesion_mask_v61(lesion_mask, B, nm, dev)
    zero_hid_tis = torch.zeros((n_tis,), dtype=torch.bool, device=dev)
    if f_zero_hidden:
        zero_hid_tis[n_per_reg : 3 * n_per_reg] = True
    silent_tis = zero_hid_tis[None, :].expand(B, n_tis).clone()
    if lesion_b is not None:
        silent_tis = silent_tis | lesion_b
    if bool(silent_tis.any().item()):
        u = torch.where(silent_tis, 0.0, u)
        h = torch.where(silent_tis, 0.0, h)
        p_src[:, V61_P_SENS:] = torch.where(silent_tis, 0.0, p_src[:, V61_P_SENS:])

    decay_u = n_dyn4[..., 0]
    theta_u = n_dyn4[..., 1]
    lam_p_tis = n_dyn4[..., 2]
    om_lam_p_tis = n_dyn4[..., 3]
    if isinstance(lam_p_S, (int, float)):
        lam_ps_c = torch.full((B, 1), float(lam_p_S), dtype=torch.float32, device=dev)
    else:
        lam_ps_c = lam_p_S.to(device=dev, dtype=torch.float32).reshape(B, 1)
    om_lam_ps = 1.0 - lam_ps_c

    nb_i32 = nb_pk.to(device=dev, dtype=torch.int32)
    nb_src = (nb_i32 & 0x3FFF).to(torch.long)
    nb_bus = (nb_i32 & (1 << 17)) != 0
    nb_inh = (nb_i32 & (1 << 18)) != 0
    nb_src_flat = nb_src.reshape(B, n_tis * V61_K_IN)

    if eff_plastic:
        if plast_w is None:
            raise ValueError("run_v61_rollout_torch with plastic=True requires plast_w [B, 8, 100]")
        pw_t = plast_w.to(device=dev, dtype=torch.float32).view(B, 8, V61_PLAST_DIM)
        ri_l = rule_idx.to(device=dev, dtype=torch.long)
        pl_node = torch.gather(pw_t, 1, ri_l[:, :, None].expand(B, n_tis, V61_PLAST_DIM))
        W_a = pl_node[..., 0:36].view(B, n_tis, 4, 9)
        b_a = pl_node[..., 36:40]
        W_b = pl_node[..., 40:76].view(B, n_tis, 4, 9)
        b_b = pl_node[..., 76:80]
        W_i = pl_node[..., 80:88].view(B, n_tis, 2, 4)
        b_i = pl_node[..., 88:90]
        W_h = pl_node[..., 90:98].view(B, n_tis, 2, 4)
        b_h = pl_node[..., 98:100]

        upd_mask = ~silent_tis
        if f_freeze_mid:
            mot_only = torch.zeros((n_tis,), dtype=torch.bool, device=dev)
            mot_only[nm : nm + V61_N_MOT] = True
            upd_mask = upd_mask & mot_only[None, :]

    # V6.1: `loc` sits at `r * n_per_reg + (n_per_reg - 2)` across ALL 4 regions!
    loc0_idx = torch.tensor(
        [r * n_per_reg + (n_per_reg - V61_N_LOC) for r in range(V61_R)],
        dtype=torch.long,
        device=dev,
    )
    loc1_idx = loc0_idx + 1
    node_reg_l = torch.empty((n_tis,), dtype=torch.long, device=dev)
    for r in range(V61_R):
        node_reg_l[r * n_per_reg : (r + 1) * n_per_reg] = r
    node_reg_l[nm:] = 3
    loc0_per_node = loc0_idx[node_reg_l]
    loc1_per_node = loc1_idx[node_reg_l]

    need_spikes = bool(return_live_stats or (return_final_state and spike_in is not None))
    if need_spikes:
        spike_cnt: torch.Tensor | None = (
            spike_in.to(device=dev, dtype=torch.int32).clone()
            if spike_in is not None
            else torch.zeros((B, n_tis), dtype=torch.int32, device=dev)
        )
    else:
        spike_cnt = None

    rew_trace = torch.empty((B, run_ticks), dtype=torch.float32, device=dev) if return_rew_trace else None
    intero_trace = torch.empty((B, run_ticks, 4), dtype=torch.float32, device=dev) if return_intero_trace else None

    traj_stride = max(0, int(return_traj_stride))
    traj_recs: list[dict[str, torch.Tensor]] = []
    t_traj_first = ((t_done0 + traj_stride - 1) // traj_stride) * traj_stride if traj_stride > 0 else 0

    inv3 = 1.0 / 3.0
    m_non_mot = torch.ones((n_tis,), dtype=torch.bool, device=dev)
    m_non_mot[nm : nm + V61_N_MOT] = False

    for step_i in range(run_ticks):
        t = t_done0 + step_i

        shuf_step: torch.Tensor | None = None
        if shuf_c is not None:
            t_rel = t - shuf_t_base
            if perm_c is not None and f_shuf_intero:
                t_rel = int(perm_c[t_rel].item())
            if shuf_B == 1:
                shuf_step = shuf_c[0, t_rel].unsqueeze(0).expand(B, 4)
            elif shuf_B == B:
                shuf_step = shuf_c[:, t_rel]
            else:
                shuf_step = shuf_c[torch.arange(B, device=dev) % shuf_B, t_rel]

        if intero_trace is not None:
            if f_omit_sens:
                intero_trace[:, step_i] = 0.0
            elif shuf_step is not None:
                intero_trace[:, step_i] = shuf_step
            else:
                intero_trace[:, step_i] = pw.raw_intero()

        x_t = pw.obs(
            omit_sens=f_omit_sens,
            omit_satiety=f_omit_satiety,
            omit_shadow=f_omit_shadow,
            shuf_intero_val=shuf_step,
        )

        h_in = torch.cat([x_t, h], dim=1)
        p_s_new = om_lam_ps * p_src[:, :V61_P_SENS] + lam_ps_c * x_t
        p_in = torch.cat([p_s_new, p_src[:, V61_P_SENS:]], dim=1)

        h_i = torch.gather(h_in, 1, nb_src_flat).view(B, n_tis, V61_K_IN)
        p_i = torch.gather(p_in, 1, nb_src_flat).view(B, n_tis, V61_K_IN)
        if f_zero_bus:
            h_i = torch.where(nb_bus, 0.0, h_i)
            p_i = torch.where(nb_bus, 0.0, p_i)

        # Phase A: Pure 2-line LIF forward matching CUDA unroll order
        wh = W * h_i
        z_pos = torch.zeros((B, n_tis), dtype=torch.float32, device=dev)
        z_inh = torch.zeros((B, n_tis), dtype=torch.float32, device=dev)
        for r_k in range(V61_K_IN):
            wh_k = wh[:, :, r_k]
            inh_k = nb_inh[:, :, r_k]
            z_pos = z_pos + torch.where(~inh_k, wh_k, 0.0)
            z_inh = z_inh + torch.where(inh_k, wh_k, 0.0)
        z_drv = z_pos if f_ablate_inhib else (z_pos - z_inh)
        u_pre = decay_u * u + z_drv
        h_next = (u_pre > theta_u).to(dtype=torch.float32)
        u_next = (1.0 - h_next) * u_pre
        p_tis_next = om_lam_p_tis * p_src[:, V61_P_SENS:] + lam_p_tis * h_next

        if bool(silent_tis.any().item()):
            u_next = torch.where(silent_tis, 0.0, u_next)
            h_next = torch.where(silent_tis, 0.0, h_next)
            p_tis_next = torch.where(silent_tis, 0.0, p_tis_next)

        if spike_cnt is not None:
            spike_cnt.add_((h_next > 0.5).to(torch.int32))

        u = u_next
        h = h_next
        p_src = torch.cat([p_s_new, p_tis_next], dim=1)

        # Phase B: PondWorld-V6.1 Step
        m_phys = h_next[:, nm : nm + V61_N_MOT]
        r_t, step_info = pw.step(m_phys)
        if rew_trace is not None:
            rew_trace[:, step_i] = r_t

        if traj_stride > 0 and t >= t_traj_first and ((t - t_traj_first) % traj_stride) == 0:
            sh_val = step_info.get("shadow", pw.shadow)
            sht_val = step_info.get("shadow_tau", pw.shadow_tau)
            traj_recs.append({
                "x": pw.x.clone(),
                "y": pw.y.clone(),
                "th": pw.th.clone(),
                "cx": pw.cx.clone(),
                "cy": pw.cy.clone(),
                "E": pw.E.clone(),
                "shadow": sh_val.to(torch.float32).clone(),
                "shadow_tau": sht_val.to(torch.float32).clone(),
                "m_log": step_info["m_log"].clone(),
                "r": r_t.clone(),
                "dH": step_info["dH"].clone(),
                "s1": step_info["s1"].clone(),
                "s2": step_info["s2"].clone(),
                "u_rot": step_info["u_rot"].clone(),
                "bite": step_info["bite"].clone(),
            })

        # Phase C: 9D 4-GLU + 1-Gate GRU plasticity with zeroable weight target max(0, tanh(z_h1))
        if eff_plastic:
            l0 = torch.zeros((B, n_tis), dtype=torch.float32, device=dev) if f_zero_loc else h_next[:, loc0_per_node]
            l1 = torch.zeros((B, n_tis), dtype=torch.float32, device=dev) if f_zero_loc else h_next[:, loc1_per_node]
            g0 = torch.zeros((B, n_tis), dtype=torch.float32, device=dev) if f_zero_glob else h_next[:, nm + 2 : nm + 3].expand(B, n_tis)
            g1 = torch.zeros((B, n_tis), dtype=torch.float32, device=dev) if f_zero_glob else h_next[:, nm + 3 : nm + 4].expand(B, n_tis)

            def _pre_branch(W_br: torch.Tensor, b_br: torch.Tensor) -> torch.Tensor:
                s01 = W_br[..., 1] * h_next[:, :, None] + W_br[..., 2] * p_tis_next[:, :, None]
                s23 = W_br[..., 3] * l0[:, :, None] + W_br[..., 4] * l1[:, :, None]
                s45 = W_br[..., 5] * g0[:, :, None] + W_br[..., 6] * g1[:, :, None]
                return inv3 * ((s01 + s23) + s45) + b_br

            pre_a = _pre_branch(W_a, b_a)
            pre_b = _pre_branch(W_b, b_b)

            v0_all = torch.where(nb_inh, -p_i, p_i)
            ea = (W_a[:, :, None, :, 0] * v0_all[..., None] + W_a[:, :, None, :, 7] * e[..., None]) + W_a[:, :, None, :, 8] * W[..., None]
            eb = (W_b[:, :, None, :, 0] * v0_all[..., None] + W_b[:, :, None, :, 7] * e[..., None]) + W_b[:, :, None, :, 8] * W[..., None]
            q = torch.tanh(pre_a[:, :, None, :] + inv3 * ea) * torch.tanh(pre_b[:, :, None, :] + inv3 * eb)

            pi0 = 0.5 * ((W_i[:, :, None, 0, 0] * q[..., 0] + W_i[:, :, None, 0, 1] * q[..., 1]) + (W_i[:, :, None, 0, 2] * q[..., 2] + W_i[:, :, None, 0, 3] * q[..., 3])) + b_i[:, :, None, 0]
            pi1 = 0.5 * ((W_i[:, :, None, 1, 0] * q[..., 0] + W_i[:, :, None, 1, 1] * q[..., 1]) + (W_i[:, :, None, 1, 2] * q[..., 2] + W_i[:, :, None, 1, 3] * q[..., 3])) + b_i[:, :, None, 1]
            i0 = torch.sigmoid(pi0)
            i1 = torch.sigmoid(pi1)

            ph0 = 0.5 * ((W_h[:, :, None, 0, 0] * q[..., 0] + W_h[:, :, None, 0, 1] * q[..., 1]) + (W_h[:, :, None, 0, 2] * q[..., 2] + W_h[:, :, None, 0, 3] * q[..., 3])) + b_h[:, :, None, 0]
            ph1 = 0.5 * ((W_h[:, :, None, 1, 0] * q[..., 0] + W_h[:, :, None, 1, 1] * q[..., 1]) + (W_h[:, :, None, 1, 2] * q[..., 2] + W_h[:, :, None, 1, 3] * q[..., 3])) + b_h[:, :, None, 1]
            zh0 = torch.tanh(ph0)
            zh1 = torch.tanh(ph1).clamp_min(0.0)

            e_upd = (1.0 - i0) * e + i0 * zh0
            w_upd = (1.0 - i1) * W + i1 * zh1
            e = torch.where(upd_mask[:, :, None], e_upd, e)
            W = torch.where(upd_mask[:, :, None], w_upd, W)

        if f_zero_h_mid and t > 0 and (t % V61_ZERO_H_PERIOD) == 0:
            u = torch.where(m_non_mot[None, :], 0.0, u)
            h = torch.where(m_non_mot[None, :], 0.0, h)
            p_src[:, V61_P_SENS:] = torch.where(m_non_mot[None, :], 0.0, p_src[:, V61_P_SENS:])

    out: dict[str, Any] = dict(pw.summary())
    out["backend"] = "torch"
    out["t_done"] = int(t_end)
    if rew_trace is not None:
        out["rew_trace"] = rew_trace
    if intero_trace is not None:
        out["intero_trace"] = intero_trace
    if traj_stride > 0:
        if traj_recs:
            out["traj"] = {k: torch.stack([row[k] for row in traj_recs], dim=1).contiguous() for k in traj_recs[0]}
        else:
            out["traj"] = {
                "x": torch.empty((B, 0), dtype=torch.float32, device=dev),
                "y": torch.empty((B, 0), dtype=torch.float32, device=dev),
                "th": torch.empty((B, 0), dtype=torch.float32, device=dev),
                "cx": torch.empty((B, 0, 6), dtype=torch.float32, device=dev),
                "cy": torch.empty((B, 0, 6), dtype=torch.float32, device=dev),
                "E": torch.empty((B, 0, 6), dtype=torch.float32, device=dev),
                "shadow": torch.empty((B, 0), dtype=torch.float32, device=dev),
                "shadow_tau": torch.empty((B, 0), dtype=torch.float32, device=dev),
                "m_log": torch.empty((B, 0, 2), dtype=torch.float32, device=dev),
                "r": torch.empty((B, 0), dtype=torch.float32, device=dev),
                "dH": torch.empty((B, 0), dtype=torch.float32, device=dev),
                "s1": torch.empty((B, 0), dtype=torch.float32, device=dev),
                "s2": torch.empty((B, 0), dtype=torch.float32, device=dev),
                "u_rot": torch.empty((B, 0), dtype=torch.float32, device=dev),
                "bite": torch.empty((B, 0), dtype=torch.float32, device=dev),
            }
    if return_final_state:
        fs: dict[str, Any] = {
            "u": u,
            "h": h,
            "p": p_src,
            "e": e,
            "W": W,
            "pond_state": pw.get_state(),
            "world_id": "pond_v61",
            "t_done": int(t_end),
        }
        if spike_cnt is not None:
            fs["spike_cnt"] = spike_cnt
        out["final_state"] = fs
    if return_live_stats and spike_cnt is not None:
        out["live_stats"] = _compute_v61_live_stats(
            spike_cnt=spike_cnt,
            node_type=node_type,
            W_final=W,
            W_init=W_init,
            n_mid=nm,
            t_done=int(t_end),
        )
    return out


# ---------------------------------------------------------------------------
# Multi-GPU Zero-Sync Sharding Dispatch (`run_v61_rollout_multi_gpu`)
# ---------------------------------------------------------------------------


def _shard_bounds(total: int, n_shards: int) -> list[tuple[int, int]]:
    k = max(1, min(int(n_shards), int(total)))
    base = total // k
    rem = total % k
    out: list[tuple[int, int]] = []
    cur = 0
    for i in range(k):
        nxt = cur + base + (1 if i < rem else 0)
        out.append((cur, nxt))
        cur = nxt
    return out


def _concat_dict_results(parts: list[dict[str, Any]], primary_dev: torch.device) -> dict[str, Any]:
    if len(parts) == 1:
        return parts[0]
    merged: dict[str, Any] = {}
    ref = parts[0]
    for k, v in ref.items():
        if isinstance(v, torch.Tensor):
            merged[k] = torch.cat([p[k].to(device=primary_dev) for p in parts], dim=0).contiguous()
        elif isinstance(v, dict):
            if k == "final_state":
                fs: dict[str, Any] = {}
                for fk, fv in v.items():
                    if isinstance(fv, torch.Tensor):
                        fs[fk] = torch.cat([p[k][fk].to(device=primary_dev) for p in parts], dim=0).contiguous()
                    elif fk == "pond_state":
                        ps_m: dict[str, Any] = {}
                        for pk, pv in fv.items():
                            if isinstance(pv, torch.Tensor):
                                ps_m[pk] = torch.cat([p[k][fk][pk].to(device=primary_dev) for p in parts], dim=0).contiguous()
                            elif pk == "accum" and isinstance(pv, dict):
                                ps_m["accum"] = {
                                    ak: torch.cat([p[k][fk]["accum"][ak].to(device=primary_dev) for p in parts], dim=0).contiguous()
                                    for ak in pv
                                }
                            else:
                                ps_m[pk] = pv
                        fs["pond_state"] = ps_m
                    else:
                        fs[fk] = fv
                merged[k] = fs
            else:
                merged[k] = {
                    sk: (
                        torch.cat([p[k][sk].to(device=primary_dev) for p in parts], dim=0).contiguous()
                        if isinstance(sv, torch.Tensor)
                        else sv
                    )
                    for sk, sv in v.items()
                }
        else:
            merged[k] = v
    return merged


def run_v61_rollout_multi_gpu(
    dev_bufs: dict[str, Any],
    pond_batch: pond_v61.PondV61CleanBatch,
    *,
    eval_devices: Sequence[torch.device | str] | None = None,
    backend: str = "auto",
    gpu_profile: str = "auto",
    chunk_trials: int | None = None,
    shuf_intero_ext: torch.Tensor | None = None,
    shuf_intero_perm: torch.Tensor | None = None,
    lesion_mask: torch.Tensor | None = None,
    init_state: dict[str, Any] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run V6.1 rollout on single device or zero-sync sharded across `eval_devices` via `ThreadPoolExecutor`."""
    enforce_pure_fp32()
    B = int(dev_bufs["B"])
    nm_buf = int(dev_bufs["n_mid"])
    kw = dict(kwargs)
    n_mid_arg = kw.pop("n_mid", None)
    if n_mid_arg is not None and int(n_mid_arg) != nm_buf:
        raise ValueError(f"n_mid={int(n_mid_arg)} disagrees with dev_bufs['n_mid']={nm_buf}")
    devs_raw = [torch.device(d) for d in (eval_devices or ())]
    cuda_devs = [d for d in devs_raw if d.type == "cuda"]
    bk = str(backend).strip().lower()

    if bk == "torch" or len(cuda_devs) < 2 or B < len(cuda_devs) or init_state is not None:
        target_dev = devs_raw[0] if devs_raw else dev_bufs["W0"].device
        use_cuda = (bk == "cuda") or (bk == "auto" and target_dev.type == "cuda")
        db_use = move_v61_dev_bufs(dev_bufs, target_dev)
        pb_use = pond_batch if pond_batch.device == target_dev else pond_batch.to(target_dev)
        common = {
            "nb_pk": db_use["nb_pk"],
            "W_init": db_use["W0"],
            "n_dyn4": db_use["n_dyn4"],
            "rule_idx": db_use["rule_idx"],
            "node_type": db_use["node_type"],
            "plast_w": db_use.get("plast_w"),
            "lam_p_S": db_use["lam_p_S"],
            "n_mid": nm_buf,
            "shuf_intero_ext": shuf_intero_ext,
            "shuf_intero_perm": shuf_intero_perm,
            "lesion_mask": lesion_mask,
            "init_state": init_state,
            **kw,
        }
        if use_cuda:
            return run_v61_rollout_cuda(pb_use, gpu_profile=gpu_profile, chunk_trials=chunk_trials, **common)
        return run_v61_rollout_torch(pb_use, **common)

    shards = _shard_bounds(B, len(cuda_devs))
    B_pond = pond_batch.batch_size
    primary_dev = cuda_devs[0]

    seen_idx: set[int] = set()
    for d in cuda_devs:
        di = _dev_index(d)
        if di not in seen_idx:
            seen_idx.add(di)
            _ensure_cuda_context(d)

    def _run_shard(shard_idx: int) -> dict[str, Any]:
        s, e = shards[shard_idx]
        d_i = cuda_devs[shard_idx]
        d_idx = _dev_index(d_i)
        stream_i = torch.cuda.Stream(device=d_idx)
        with torch.cuda.device(d_idx):
            with torch.cuda.stream(stream_i):
                idx_b = torch.arange(s, e, dtype=torch.long)
                db_s = move_v61_dev_bufs(slice_v61_dev_bufs(dev_bufs, idx_b), d_i)
                idx_p = (idx_b % B_pond).to(device=pond_batch.device)
                pb_s = pond_v61.index_select_v61_pond_batch(pond_batch, idx_p).to(d_i)

                shuf_s = None
                if shuf_intero_ext is not None:
                    sb_tot = int(shuf_intero_ext.shape[0])
                    if sb_tot == 1:
                        shuf_s = shuf_intero_ext.to(device=d_i)
                    else:
                        shuf_s = shuf_intero_ext.index_select(0, (idx_b % sb_tot).to(shuf_intero_ext.device)).to(device=d_i)

                perm_s = shuf_intero_perm.to(device=d_i) if (shuf_intero_perm is not None and shuf_intero_perm.ndim == 1) else (
                    shuf_intero_perm.index_select(0, idx_b.to(shuf_intero_perm.device)).to(device=d_i)
                    if shuf_intero_perm is not None
                    else None
                )
                les_s = lesion_mask.index_select(0, idx_b.to(lesion_mask.device)).to(device=d_i) if lesion_mask is not None else None

                res_s = run_v61_rollout_cuda(
                    pb_s,
                    nb_pk=db_s["nb_pk"],
                    W_init=db_s["W0"],
                    n_dyn4=db_s["n_dyn4"],
                    rule_idx=db_s["rule_idx"],
                    node_type=db_s["node_type"],
                    plast_w=db_s.get("plast_w"),
                    lam_p_S=db_s["lam_p_S"],
                    n_mid=nm_buf,
                    shuf_intero_ext=shuf_s,
                    shuf_intero_perm=perm_s,
                    lesion_mask=les_s,
                    chunk_trials=chunk_trials,
                    gpu_profile=gpu_profile,
                    **kw,
                )
            stream_i.synchronize()
        return res_s

    with ThreadPoolExecutor(max_workers=len(shards)) as ex:
        futs = [ex.submit(_run_shard, si) for si in range(len(shards))]
        parts = [f.result() for f in futs]

    return _concat_dict_results(parts, primary_dev)


# ---------------------------------------------------------------------------
# Sensory World Differentiation Helper (`world_sens_diff`: 5201 vs 5202)
# ---------------------------------------------------------------------------


def compute_world_sens_diff_from_m_log(
    m_log_a: torch.Tensor,
    m_log_b: torch.Tensor,
) -> torch.Tensor:
    """Compute `mean_{t, a} |m_log_a - m_log_b|` over time & 2 fins (`[..., T, 2] -> [...]`)."""
    diff = (m_log_a.to(dtype=torch.float32) - m_log_b.to(dtype=torch.float32)).abs()
    if diff.ndim <= 2:
        return diff.mean()
    return diff.mean(dim=(-2, -1))


@torch.no_grad()
def compute_v61_world_sens_diff(
    genomes: torch.Tensor,
    *,
    birth_seeds: Sequence[int] | int = 42,
    world_seeds: tuple[int, int] = (5201, 5202),
    n_mid: int = DEFAULT_N_MID,
    total_ticks: int = V61_T_TOTAL,
    polarities: Sequence[float] | torch.Tensor | None = None,
    chunk_trials: int | None = None,
    gpu_profile: str = "auto",
    backend: str = "auto",
    device: torch.device | str | None = None,
    euclid_topo: bool = False,
) -> dict[str, Any]:
    """Compare motor outputs `m_log` between worlds `5201` and `5202` under identical birth seeds."""
    enforce_pure_fp32()
    if len(world_seeds) != 2:
        raise ValueError(f"Expected 2 world seeds for world_sens_diff, got {world_seeds!r}")
    g_in = genomes.unsqueeze(0) if genomes.ndim == 1 else genomes.reshape(-1, V61_DIM)
    b_g = int(g_in.shape[0])
    if int(g_in.shape[-1]) != V61_DIM:
        raise ValueError(f"Expected {V61_DIM}D V6.1 genome, got shape {tuple(genomes.shape)}")

    dev = g_in.device if device is None else torch.device(device)
    g = g_in.to(device=dev, dtype=torch.float32)
    t_ticks = int(total_ticks)

    dev_bufs = develop_v61_batch(
        g,
        birth_seeds=birth_seeds,
        n_mid=int(n_mid),
        euclid_topo=bool(euclid_topo),
        device=dev,
    )
    dev_pair = _repeat_v61_dev_bufs(dev_bufs, 2)
    pb = pond_v61.build_v61_pond_batch(
        [int(world_seeds[0]), int(world_seeds[1])],
        total_ticks=t_ticks,
        polarities=polarities,
        body_mode="fish",
        device=dev,
    )

    bk = str(backend).strip().lower()
    use_cuda = (bk == "cuda") or (bk == "auto" and dev.type == "cuda")
    common_kw = dict(
        nb_pk=dev_pair["nb_pk"],
        W_init=dev_pair["W0"],
        n_dyn4=dev_pair["n_dyn4"],
        rule_idx=dev_pair["rule_idx"],
        node_type=dev_pair["node_type"],
        plast_w=dev_pair["plast_w"],
        lam_p_S=dev_pair["lam_p_S"],
        n_mid=int(n_mid),
        total_ticks=t_ticks,
        return_traj_stride=1,
        return_live_stats=True,
    )
    if use_cuda:
        out = run_v61_rollout_cuda(pb, chunk_trials=chunk_trials, gpu_profile=gpu_profile, **common_kw)
    else:
        out = run_v61_rollout_torch(pb, **common_kw)

    m_log = out["traj"]["m_log"].reshape(b_g, 2, t_ticks, V61_A_PORTS)
    per_genome = compute_world_sens_diff_from_m_log(m_log[:, 0], m_log[:, 1])
    mot_cnt = out["live_stats"]["mot_fire_cnt"].reshape(b_g, 2, V61_A_PORTS).sum(dim=(1, 2))
    alive_mask = mot_cnt > 0
    alive_cnt = int(alive_mask.sum().item())

    return {
        "world_sens_diff": float(per_genome.mean().item()) if b_g > 0 else 0.0,
        "world_sens_diff_alive": float(per_genome[alive_mask].mean().item()) if alive_cnt > 0 else 0.0,
        "world_sens_diff_per_genome": per_genome,
        "mot_alive_mask": alive_mask,
        "mot_alive_count": alive_cnt,
        "world_seeds": (int(world_seeds[0]), int(world_seeds[1])),
        "total_ticks": t_ticks,
        "j_life": out["J_life"].reshape(b_g, 2),
    }


world_sens_diff = compute_v61_world_sens_diff


# ---------------------------------------------------------------------------
# Comprehensive Kernel Parity, Zero-Spill, Diamond, Zeroable-W & Multi-GPU Verification
# ---------------------------------------------------------------------------


def _make_synthetic_v61_problem(
    *,
    B: int = 4,
    n_mid: int = 768,
    T: int = 64,
    seed: int = 42,
    device: torch.device = torch.device("cuda"),
    euclid_topo: bool = False,
) -> dict[str, Any]:
    rng = torch.Generator(device="cpu").manual_seed(int(seed))
    genomes = (-1.0 + 2.0 * torch.rand((B, V61_DIM), generator=rng, dtype=torch.float32)).to(device)
    pb = pond_v61.build_v61_pond_batch(
        [int(seed) * 100 + i for i in range(B)],
        total_ticks=max(int(T), 300),
        polarities=pond_v61.balanced_polarities(B),
        device=device,
    )
    b_seeds = [1000 + int(seed) * 17 + i for i in range(B)]
    dev_bufs = develop_v61_batch(
        genomes,
        birth_seeds=b_seeds,
        n_mid=int(n_mid),
        euclid_topo=euclid_topo,
        device=device,
    )
    return {"genomes": genomes, "pond_batch": pb, "dev_bufs": dev_bufs}


def verify_v61_cuda_parity(
    *,
    device: torch.device | str = "cuda",
    n_mid: int = DEFAULT_N_MID,
    n_ticks: int = 96,
    gpu_profile: str = "auto",
    verbose: bool = True,
) -> dict[str, Any]:
    """Verify V6.1 zero spill (`384/768/1152`), K64 dev_wire parity, diamond min_hops=6, zeroable GRU, ablations, dual_perm==0.0, and multi-GPU."""
    enforce_pure_fp32()
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("verify_v61_cuda_parity requires CUDA")
    t0 = time.perf_counter()

    # 1. Zero-spill across n_mid in {384, 768, 1152}
    probe_rep = probe_all_v61_kernels(n_mids=V61_N_MIDS, gpu_profile=gpu_profile, device=dev, verbose=verbose)
    assert probe_rep["all_zero_spill"], f"Zero-spill gate failed: {probe_rep}"

    # 2. Developmental K_cand=64 wiring CUDA vs PyTorch parity + diamond invariants across {384, 768, 1152}
    max_dev_w0_diff = 0.0
    max_dev_nb_diff = 0
    min_hops_by_nmid: dict[int, int] = {}
    for nm_d in V61_N_MIDS:
        rng_d = torch.Generator(device="cpu").manual_seed(9100 + nm_d)
        g_d = (-1.0 + 2.0 * torch.rand((8, V61_DIM), generator=rng_d, dtype=torch.float32)).to(dev)
        bs_d = [5000 + nm_d + i for i in range(8)]
        db_cu = develop_v61_batch(g_d, birth_seeds=bs_d, n_mid=nm_d, device=dev, use_cuda_dev=True)
        db_pt = develop_v61_batch(g_d, birth_seeds=bs_d, n_mid=nm_d, device=dev, use_cuda_dev=False)
        nb_diff = int((db_cu["nb_pk"] - db_pt["nb_pk"]).abs().max().item())
        w0_diff = float((db_cu["W0"] - db_pt["W0"]).abs().max().item())
        assert nb_diff == 0, f"dev_wire nb_pk mismatch at n_mid={nm_d}: max_diff={nb_diff}"
        assert w0_diff < 1e-5, f"dev_wire W0 mismatch at n_mid={nm_d}: max_diff={w0_diff}"
        assert db_cu["port_repair_cnt"] == db_pt["port_repair_cnt"]
        topo_rep = check_v61_diamond_topology(db_cu)
        assert topo_rep["passed"], f"Diamond invariant failed at n_mid={nm_d}: {topo_rep}"
        min_hops_by_nmid[nm_d] = int(topo_rep["min_hops_s_to_motor"])
        max_dev_nb_diff = max(max_dev_nb_diff, nb_diff)
        max_dev_w0_diff = max(max_dev_w0_diff, w0_diff)

    # Check exact min_hops == 6 on default N_mid=768 across a 32-genome LHS sample
    rng_h6 = torch.Generator(device="cpu").manual_seed(42)
    g_h6 = (-1.0 + 2.0 * torch.rand((32, V61_DIM), generator=rng_h6, dtype=torch.float32)).to(dev)
    db_h6 = develop_v61_batch(g_h6, birth_seeds=list(range(42, 74)), n_mid=DEFAULT_N_MID, device=dev, use_cuda_dev=True)
    topo_h6 = check_v61_diamond_topology(db_h6)
    assert topo_h6["passed"] and topo_h6["min_hops_s_to_motor"] == 6, f"Expected min_hops==6, got {topo_h6}"

    # 3. Rollout parity (including return_traj_stride=1 & shadow key) + chunk==0.0 across {384, 768, 1152}
    scale_max_diff = 0.0
    max_chunk_diff = 0.0
    for nm_s in V61_N_MIDS:
        prob = _make_synthetic_v61_problem(B=4, n_mid=nm_s, T=n_ticks, seed=1200 + nm_s, device=dev)
        db, pb = prob["dev_bufs"], prob["pond_batch"]
        common_kw = dict(
            nb_pk=db["nb_pk"],
            W_init=db["W0"],
            n_dyn4=db["n_dyn4"],
            rule_idx=db["rule_idx"],
            node_type=db["node_type"],
            plast_w=db["plast_w"],
            lam_p_S=db["lam_p_S"],
            n_mid=nm_s,
            total_ticks=n_ticks,
            return_rew_trace=True,
            return_intero_trace=True,
            return_traj_stride=1,
            return_final_state=True,
            return_live_stats=True,
        )
        r_pt = run_v61_rollout_torch(pb, **common_kw)
        r_cu = run_v61_rollout_cuda(pb, gpu_profile=gpu_profile, **common_kw)

        fs_pt, fs_cu = r_pt["final_state"], r_cu["final_state"]
        ps_pt, ps_cu = fs_pt["pond_state"], fs_cu["pond_state"]
        d_sc = max(
            float((r_pt["rew_trace"] - r_cu["rew_trace"]).abs().max().item()),
            float((r_pt["intero_trace"] - r_cu["intero_trace"]).abs().max().item()),
            float((r_pt["traj"]["shadow"] - r_cu["traj"]["shadow"]).abs().max().item()),
            float((r_pt["traj"]["shadow_tau"] - r_cu["traj"]["shadow_tau"]).abs().max().item()),
            float((r_pt["traj"]["m_log"] - r_cu["traj"]["m_log"]).abs().max().item()),
            float((fs_pt["W"] - fs_cu["W"]).abs().max().item()),
            float((fs_pt["e"] - fs_cu["e"]).abs().max().item()),
            float((fs_pt["u"] - fs_cu["u"]).abs().max().item()),
            float((fs_pt["h"] - fs_cu["h"]).abs().max().item()),
            float((fs_pt["p"] - fs_cu["p"]).abs().max().item()),
            float((ps_pt["x"] - ps_cu["x"]).abs().max().item()),
            float((ps_pt["s1"] - ps_cu["s1"]).abs().max().item()),
            float((ps_pt["s2"] - ps_cu["s2"]).abs().max().item()),
            float((r_pt["j_life"] - r_cu["j_life"]).abs().max().item()),
        )
        d_live = max(
            float((r_pt["live_stats"][lk] - r_cu["live_stats"][lk]).abs().max().item())
            for lk in r_pt["live_stats"]
        )
        assert d_sc < 1e-5 and d_live < 1e-5, f"Parity FAIL n_mid={nm_s}: state={d_sc}, live={d_live}"
        scale_max_diff = max(scale_max_diff, d_sc, d_live)

        k_half = n_ticks // 2
        c1 = run_v61_rollout_cuda(
            pb,
            nb_pk=db["nb_pk"], W_init=db["W0"], n_dyn4=db["n_dyn4"], rule_idx=db["rule_idx"],
            node_type=db["node_type"], plast_w=db["plast_w"], lam_p_S=db["lam_p_S"],
            n_mid=nm_s, total_ticks=k_half, return_final_state=True, return_live_stats=True,
            gpu_profile=gpu_profile,
        )
        c2 = run_v61_rollout_cuda(
            pb,
            nb_pk=db["nb_pk"], W_init=db["W0"], n_dyn4=db["n_dyn4"], rule_idx=db["rule_idx"],
            node_type=db["node_type"], plast_w=db["plast_w"], lam_p_S=db["lam_p_S"],
            n_mid=nm_s, total_ticks=n_ticks - k_half, init_state=c1["final_state"],
            return_final_state=True, return_live_stats=True, gpu_profile=gpu_profile,
        )
        ps_c2 = c2["final_state"]["pond_state"]
        d_chk = max(
            float((c2["j_life"] - r_cu["j_life"]).abs().max().item()),
            float((c2["final_state"]["W"] - fs_cu["W"]).abs().max().item()),
            float((c2["final_state"]["e"] - fs_cu["e"]).abs().max().item()),
            float((c2["final_state"]["u"] - fs_cu["u"]).abs().max().item()),
            float((c2["final_state"]["h"] - fs_cu["h"]).abs().max().item()),
            float((c2["final_state"]["p"] - fs_cu["p"]).abs().max().item()),
            float((ps_c2["x"] - ps_cu["x"]).abs().max().item()),
            float((ps_c2["s1"] - ps_cu["s1"]).abs().max().item()),
            float((ps_c2["s2"] - ps_cu["s2"]).abs().max().item()),
            float((c2["live_stats"]["reg_fire_rates"] - r_cu["live_stats"]["reg_fire_rates"]).abs().max().item()),
        )
        assert d_chk == 0.0, f"Chunk parity FAIL n_mid={nm_s}: diff={d_chk}"
        max_chunk_diff = max(max_chunk_diff, d_chk)

    # 3b. Forced z_h1 < 0 weight decay toward 0 (1-Gate GRU zeroable target check)
    g_decay = torch.zeros((2, V61_DIM), dtype=torch.float32, device=dev)
    for r in range(V61_R):
        off = V61_PORT_DYN_DIM + r * V61_REG_DIM
        for c_off in (V61_CELL_DIM + V61_DYN_DIM + V61_WIRE_DIM, V61_CELL_DIM + V61_TYPE_DIM + V61_DYN_DIM + V61_WIRE_DIM):
            g_decay[:, off + c_off + 89] = 0.5   # b_i[1] = -3.0 + 0.5 = -2.5
            g_decay[:, off + c_off + 99] = -2.0  # b_h[1] = -2.0 -> max(0, tanh(-2)) = 0
    db_dec = develop_v61_batch(g_decay, birth_seeds=[77, 78], n_mid=DEFAULT_N_MID, device=dev)
    pb_dec = pond_v61.build_v61_pond_batch([5201, 5202], total_ticks=300, device=dev)
    r_dec_cu = run_v61_rollout_cuda(
        pb_dec,
        nb_pk=db_dec["nb_pk"], W_init=db_dec["W0"], n_dyn4=db_dec["n_dyn4"], rule_idx=db_dec["rule_idx"],
        node_type=db_dec["node_type"], plast_w=db_dec["plast_w"], lam_p_S=db_dec["lam_p_S"],
        n_mid=DEFAULT_N_MID, total_ticks=300, return_final_state=True, gpu_profile=gpu_profile,
    )
    r_dec_pt = run_v61_rollout_torch(
        pb_dec,
        nb_pk=db_dec["nb_pk"], W_init=db_dec["W0"], n_dyn4=db_dec["n_dyn4"], rule_idx=db_dec["rule_idx"],
        node_type=db_dec["node_type"], plast_w=db_dec["plast_w"], lam_p_S=db_dec["lam_p_S"],
        n_mid=DEFAULT_N_MID, total_ticks=300, return_final_state=True,
    )
    w_dec_cu = r_dec_cu["final_state"]["W"]
    w_dec_pt = r_dec_pt["final_state"]["W"]
    expected_factor = (1.0 - (1.0 / (1.0 + math.exp(2.5)))) ** 300
    decay_err = max(
        float((w_dec_cu - expected_factor * db_dec["W0"]).abs().max().item()),
        float((w_dec_cu - w_dec_pt).abs().max().item()),
    )
    decay_zero_frac = float((w_dec_cu <= 1e-6).to(torch.float32).mean().item())
    assert decay_zero_frac == 1.0 and decay_err < 1e-6, f"Zeroable decay failed: zero_frac={decay_zero_frac}, err={decay_err}"

    # 4. All 11 core ablations + omit_sens + zero_inter_bus + lesion_25 + zero_h_mid@600 boundary parity
    prob_ab = _make_synthetic_v61_problem(B=4, n_mid=int(n_mid), T=n_ticks, seed=777, device=dev)
    db_ab, pb_ab = prob_ab["dev_bufs"], prob_ab["pond_batch"]
    rng_ab = torch.Generator(device="cpu").manual_seed(20261218)
    shuf_ext = torch.rand((4, n_ticks, 4), generator=rng_ab, dtype=torch.float32).to(dev) * 0.4
    shuf_perm = pond_v61.build_v61_shuf_intero_perm(2026, n_ticks, device=dev)
    n_int_tot = int(db_ab["n_int"])
    les_m = (torch.rand((4, n_int_tot), generator=rng_ab) < 0.25).to(dev)

    abl_cases: list[dict[str, Any]] = [
        dict(no_plast=True),
        dict(freeze_mid_plast=True),
        dict(omit_sens=True),
        dict(omit_satiety=True),
        dict(ablate_inhib=True),
        dict(zero_glob=True),
        dict(zero_loc=True),
        dict(zero_hidden_regions=True),
        dict(omit_shadow=True),
        dict(zero_inter_bus=True),
        dict(shuf_intero_ext=shuf_ext, shuf_intero_perm=shuf_perm),
        dict(lesion_mask=les_m),
    ]
    max_abl_diff = 0.0
    for sw_kw in abl_cases:
        kw_run = dict(
            nb_pk=db_ab["nb_pk"], W_init=db_ab["W0"], n_dyn4=db_ab["n_dyn4"], rule_idx=db_ab["rule_idx"],
            node_type=db_ab["node_type"], plast_w=db_ab["plast_w"], lam_p_S=db_ab["lam_p_S"],
            n_mid=int(n_mid), total_ticks=n_ticks, return_rew_trace=True, return_final_state=True,
            return_live_stats=True, **sw_kw,
        )
        rp = run_v61_rollout_torch(pb_ab, **kw_run)
        rc = run_v61_rollout_cuda(pb_ab, gpu_profile=gpu_profile, **kw_run)
        d_ab = max(
            float((rp["rew_trace"] - rc["rew_trace"]).abs().max().item()),
            float((rp["final_state"]["W"] - rc["final_state"]["W"]).abs().max().item()),
            float((rp["final_state"]["e"] - rc["final_state"]["e"]).abs().max().item()),
            float((rp["final_state"]["pond_state"]["x"] - rc["final_state"]["pond_state"]["x"]).abs().max().item()),
        )
        assert d_ab < 1e-5, f"Ablation parity FAIL ({list(sw_kw.keys())}): diff={d_ab}"
        if sw_kw.get("omit_sens"):
            assert float(rc["live_stats"]["mot_fire_rate"].max().item()) == 0.0
        if sw_kw.get("zero_inter_bus"):
            assert float(rc["live_stats"]["reg_fire_rates"][:, 1:].max().item()) == 0.0
        if sw_kw.get("zero_hidden_regions"):
            npr_ab = int(db_ab["n_per_reg"])
            assert float(rc["final_state"]["h"][:, npr_ab : 3 * npr_ab].abs().max().item()) == 0.0
            assert float(rc["live_stats"]["reg_fire_rates"][:, 1:3].max().item()) == 0.0
        max_abl_diff = max(max_abl_diff, d_ab)

    # Zero_h_mid across t = 600 boundary
    pb_620 = pond_v61.build_v61_pond_batch([11, 22, 33, 44], total_ticks=620, polarities=pond_v61.balanced_polarities(4), device=dev)
    st_590 = run_v61_rollout_cuda(
        pb_620,
        nb_pk=db_ab["nb_pk"], W_init=db_ab["W0"], n_dyn4=db_ab["n_dyn4"], rule_idx=db_ab["rule_idx"],
        node_type=db_ab["node_type"], plast_w=db_ab["plast_w"], lam_p_S=db_ab["lam_p_S"],
        n_mid=int(n_mid), total_ticks=590, return_final_state=True, gpu_profile=gpu_profile,
    )["final_state"]
    kw_z = dict(
        nb_pk=db_ab["nb_pk"], W_init=db_ab["W0"], n_dyn4=db_ab["n_dyn4"], rule_idx=db_ab["rule_idx"],
        node_type=db_ab["node_type"], plast_w=db_ab["plast_w"], lam_p_S=db_ab["lam_p_S"],
        n_mid=int(n_mid), total_ticks=25, init_state=st_590, zero_h_mid=True,
        return_rew_trace=True, return_final_state=True,
    )
    rp_z = run_v61_rollout_torch(pb_620, **kw_z)
    rc_z = run_v61_rollout_cuda(pb_620, gpu_profile=gpu_profile, **kw_z)
    d_z600 = max(
        float((rp_z["rew_trace"] - rc_z["rew_trace"]).abs().max().item()),
        float((rp_z["final_state"]["u"] - rc_z["final_state"]["u"]).abs().max().item()),
        float((rp_z["final_state"]["h"] - rc_z["final_state"]["h"]).abs().max().item()),
        float((rp_z["final_state"]["p"] - rc_z["final_state"]["p"]).abs().max().item()),
        float((rp_z["final_state"]["W"] - rc_z["final_state"]["W"]).abs().max().item()),
    )
    assert d_z600 < 1e-5, f"zero_h_mid@600 parity FAIL: {d_z600}"
    max_abl_diff = max(max_abl_diff, d_z600)

    # 5. Dual port-permutation equivariance (17 sensory x 2 motor == 0.0 on BOTH PyTorch and CUDA)
    rng_dp = torch.Generator(device="cpu").manual_seed(515151)
    tau_s = torch.randperm(V61_P_SENS, generator=rng_dp, dtype=torch.long).to(dev)
    tau_m = torch.tensor([1, 0], dtype=torch.long, device=dev)
    pb_dp_perm = pond_v61.permute_v61_pond_ports(pb_ab, tau_s, tau_m)
    db_dp_perm = permute_v61_dev_bufs(db_ab, tau_s, tau_m)
    dp_ticks = min(240, int(pb_ab.total_ticks))

    dp_diffs: dict[str, float] = {}
    for bk_name, fn_roll in (("torch", run_v61_rollout_torch), ("cuda", run_v61_rollout_cuda)):
        r_a = fn_roll(
            pb_ab,
            nb_pk=db_ab["nb_pk"], W_init=db_ab["W0"], n_dyn4=db_ab["n_dyn4"], rule_idx=db_ab["rule_idx"],
            node_type=db_ab["node_type"], plast_w=db_ab["plast_w"], lam_p_S=db_ab["lam_p_S"],
            n_mid=int(n_mid), total_ticks=dp_ticks, return_rew_trace=True, return_final_state=True,
        )
        r_b = fn_roll(
            pb_dp_perm,
            nb_pk=db_dp_perm["nb_pk"], W_init=db_dp_perm["W0"], n_dyn4=db_dp_perm["n_dyn4"], rule_idx=db_dp_perm["rule_idx"],
            node_type=db_dp_perm["node_type"], plast_w=db_dp_perm["plast_w"], lam_p_S=db_dp_perm["lam_p_S"],
            n_mid=int(n_mid), total_ticks=dp_ticks, return_rew_trace=True, return_final_state=True,
        )
        d_dp = max(
            float((r_a["j_life"] - r_b["j_life"]).abs().max().item()),
            float((r_a["rew_trace"] - r_b["rew_trace"]).abs().max().item()),
            float((r_a["final_state"]["pond_state"]["x"] - r_b["final_state"]["pond_state"]["x"]).abs().max().item()),
        )
        assert d_dp == 0.0, f"dual_perm_max_diff != 0.0 on {bk_name}: {d_dp}"
        dp_diffs[bk_name] = d_dp

    # 6. Multi-GPU / 2-stream sharding bit-exact check
    prob_mg = _make_synthetic_v61_problem(B=16, n_mid=DEFAULT_N_MID, T=64, seed=2026, device=dev)
    db_mg, pb_mg = prob_mg["dev_bufs"], prob_mg["pond_batch"]
    r_single = run_v61_rollout_cuda(
        pb_mg,
        nb_pk=db_mg["nb_pk"], W_init=db_mg["W0"], n_dyn4=db_mg["n_dyn4"], rule_idx=db_mg["rule_idx"],
        node_type=db_mg["node_type"], plast_w=db_mg["plast_w"], lam_p_S=db_mg["lam_p_S"],
        n_mid=DEFAULT_N_MID, total_ticks=64, return_rew_trace=True, return_final_state=True,
        return_live_stats=True, gpu_profile=gpu_profile,
    )
    dev_list_2 = [f"cuda:{dev.index or 0}", f"cuda:{(dev.index or 0) if torch.cuda.device_count() < 2 else 1}"]
    r_multi = run_v61_rollout_multi_gpu(
        db_mg,
        pb_mg,
        eval_devices=dev_list_2,
        total_ticks=64,
        return_rew_trace=True,
        return_final_state=True,
        return_live_stats=True,
        gpu_profile=gpu_profile,
    )
    mg_diff = max(
        float((r_single["j_life"] - r_multi["j_life"]).abs().max().item()),
        float((r_single["rew_trace"] - r_multi["rew_trace"]).abs().max().item()),
        float((r_single["final_state"]["W"] - r_multi["final_state"]["W"]).abs().max().item()),
        float((r_single["live_stats"]["reg_fire_rates"] - r_multi["live_stats"]["reg_fire_rates"]).abs().max().item()),
    )
    assert mg_diff == 0.0, f"multi_gpu_sharding diff != 0.0: {mg_diff}"

    # 7. Warm benchmark: CUDA vs PyTorch speedup + WDDM single-chunk launch wall time
    prob_bm = _make_synthetic_v61_problem(B=16, n_mid=DEFAULT_N_MID, T=120, seed=888, device=dev)
    db_bm, pb_bm = prob_bm["dev_bufs"], prob_bm["pond_batch"]
    bm_kw = dict(
        nb_pk=db_bm["nb_pk"], W_init=db_bm["W0"], n_dyn4=db_bm["n_dyn4"], rule_idx=db_bm["rule_idx"],
        node_type=db_bm["node_type"], plast_w=db_bm["plast_w"], lam_p_S=db_bm["lam_p_S"],
        n_mid=DEFAULT_N_MID, total_ticks=120,
    )
    _ = run_v61_rollout_cuda(pb_bm, gpu_profile=gpu_profile, **bm_kw)
    torch.cuda.synchronize(dev)
    tc0 = time.perf_counter()
    _ = run_v61_rollout_cuda(pb_bm, gpu_profile=gpu_profile, **bm_kw)
    torch.cuda.synchronize(dev)
    cuda_sec = max(1e-6, time.perf_counter() - tc0)

    tp0 = time.perf_counter()
    _ = run_v61_rollout_torch(pb_bm, **bm_kw)
    torch.cuda.synchronize(dev)
    torch_sec = max(1e-6, time.perf_counter() - tp0)
    speedup = torch_sec / cuda_sec

    wddm_b = 768
    wddm_chunk = suggest_v61_chunk_trials(gpu_profile=gpu_profile, total_ticks=V61_T_TOTAL, b_size=wddm_b, n_mid=DEFAULT_N_MID)
    g_wddm = torch.zeros((wddm_b, V61_DIM), dtype=torch.float32, device=dev)
    db_wddm = develop_v61_batch(g_wddm, birth_seeds=42, n_mid=DEFAULT_N_MID, device=dev)
    pb_wddm = pond_v61.repeat_v61_pond_batch(
        pond_v61.build_v61_pond_batch([1, 2, 3, 4], total_ticks=V61_T_TOTAL, device=dev),
        wddm_b // 4,
    )
    torch.cuda.synchronize(dev)
    tw0 = time.perf_counter()
    _ = run_v61_rollout_cuda(
        pb_wddm,
        nb_pk=db_wddm["nb_pk"], W_init=db_wddm["W0"], n_dyn4=db_wddm["n_dyn4"], rule_idx=db_wddm["rule_idx"],
        node_type=db_wddm["node_type"], plast_w=db_wddm["plast_w"], lam_p_S=db_wddm["lam_p_S"],
        n_mid=DEFAULT_N_MID, total_ticks=wddm_chunk, chunk_trials=wddm_chunk, gpu_profile=gpu_profile,
    )
    torch.cuda.synchronize(dev)
    wddm_launch_sec = time.perf_counter() - tw0
    if sys.platform == "win32":
        assert wddm_launch_sec < 1.0, f"WDDM single chunk launch took {wddm_launch_sec:.3f}s >= 1.0s (chunk={wddm_chunk})"

    del g_wddm, db_wddm, pb_wddm

    # 8. world_sens_diff smoke check on gen=0 LHS genomes
    ws_rep = compute_v61_world_sens_diff(
        g_h6, birth_seeds=list(range(42, 74)), n_mid=DEFAULT_N_MID, total_ticks=300, device=dev, backend="cuda"
    )

    return {
        "passed": True,
        "all_zero_spill": bool(probe_rep["all_zero_spill"]),
        "max_local_spill_bytes": int(probe_rep["max_local_spill_bytes"]),
        "dev_nb_max_diff": max_dev_nb_diff,
        "dev_w0_max_diff": max_dev_w0_diff,
        "min_hops_by_nmid": min_hops_by_nmid,
        "min_hops_n768": int(topo_h6["min_hops_s_to_motor"]),
        "scale_max_diff": scale_max_diff,
        "max_ablation_diff": max_abl_diff,
        "chunk_state_diff": max_chunk_diff,
        "zeroable_decay_err": decay_err,
        "zeroable_decay_zero_frac": decay_zero_frac,
        "dual_perm_torch_diff": dp_diffs["torch"],
        "dual_perm_cuda_diff": dp_diffs["cuda"],
        "dual_perm_max_diff": max(dp_diffs["torch"], dp_diffs["cuda"]),
        "multi_gpu_diff": mg_diff,
        "world_sens_diff_smoke": float(ws_rep["world_sens_diff"]),
        "world_sens_diff_smoke_alive": float(ws_rep["world_sens_diff_alive"]),
        "benchmark": {
            "B": 16,
            "n_mid": DEFAULT_N_MID,
            "ticks": 120,
            "torch_sec": round(torch_sec, 4),
            "cuda_sec": round(cuda_sec, 4),
            "speedup_x": round(speedup, 2),
        },
        "wddm_check": {
            "B": wddm_b,
            "n_mid": DEFAULT_N_MID,
            "chunk_trials": int(wddm_chunk),
            "launch_sec": round(wddm_launch_sec, 4),
            "under_1s": bool(wddm_launch_sec < 1.0),
        },
        "probe_summary": {k: v for k, v in probe_rep.items() if k != "rollout_variants"},
        "rollout_variants": {
            k: {ak: av for ak, av in v.items() if ak in ("reg_mode", "block_threads", "num_regs", "local_spill_bytes", "static_shm_bytes", "active_blks_per_sm", "image_kind")}
            for k, v in probe_rep["rollout_variants"].items()
        },
        "wall_sec": round(time.perf_counter() - t0, 2),
    }


__all__ = [
    "V61_R",
    "V61_B_LINK",
    "V61_PARTNERS",
    "V61_N_PROJ_REG",
    "V61_N_INBUS_REG",
    "V61_N_LOC",
    "V61_N_MOT",
    "V61_N_GLOB",
    "V61_P_SENS",
    "V61_A_PORTS",
    "V61_G_GLOB",
    "V61_N_OUT",
    "V61_K_CAND",
    "V61_K_IN",
    "V61_T_TOTAL",
    "V61_ZERO_H_PERIOD",
    "V61_TYPE_EXC",
    "V61_TYPE_INHIB",
    "V61_N_CELL_TYPES",
    "V61_CELL_DIM",
    "V61_DYN_DIM",
    "V61_WIRE_DIM",
    "V61_PLAST_DIM",
    "V61_TYPE_DIM",
    "V61_REG_DIM",
    "V61_PORT_DYN_DIM",
    "V61_DIM",
    "V61_ANCHOR_BI",
    "V61_ANCHOR_BTYPE",
    "V61_ANCHOR_GTHETA",
    "DEFAULT_N_MID",
    "V61_N_MIDS",
    "ALL_V61_GPU_PROFILES",
    "enforce_pure_fp32",
    "validate_v61_n_mid",
    "suggest_v61_chunk_trials",
    "suggest_v61_max_eval_b",
    "get_v61_gpu_profile_info",
    "decode_v61_genomes",
    "decode_v61_genome",
    "build_v61_dev_wire_cuda_source",
    "get_v61_dev_wire_attrs",
    "develop_v61_batch",
    "compute_s_to_motor_reachability",
    "check_v61_diamond_topology",
    "compute_v61_r0_s_col_counts",
    "permute_v61_dev_bufs",
    "slice_v61_dev_bufs",
    "move_v61_dev_bufs",
    "build_v61_stitched_cuda_source",
    "probe_v61_kernel_attrs",
    "probe_all_v61_kernels",
    "run_v61_rollout_cuda",
    "run_v61_rollout_torch",
    "run_v61_rollout_multi_gpu",
    "compute_world_sens_diff_from_m_log",
    "compute_v61_world_sens_diff",
    "world_sens_diff",
    "verify_v61_cuda_parity",
]
