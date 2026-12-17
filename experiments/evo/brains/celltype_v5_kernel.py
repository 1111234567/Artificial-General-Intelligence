"""Unified Celltype Graph V5 / V5.1 / V5.2 NVRTC Stitched Kernel Engine (Zero-Spill FP32).

Unifies the shared 412D 4-GLU + ``u_rew`` + ``p_nuc`` + ``2x4`` global-broadcast
brain engine with compile-time Warp-25 world snippets fetched dynamically from
``experiments.evo.worlds.get_world(world_id).get_cuda_world_snippet(...)``.

Supports ``pond_v5`` (V5 jelly/fish 12-arm macro-seasons + fog),
``pond_homeostat`` (V5.1 fish dual-nutrient homeostatic world), and
``pond_satiety`` (V5.2 fish 2-variable satiety-health world) while preserving:
- 4 unified fused developmental wiring kernels (``v5_develop_wire_fused``),
- Zero-spill NVRTC ``--fmad=false`` compilation via ``experiments.evo.nvrtc_utils``,
- Full source-SHA-256 atomic caching in ``data/evo/_nvrtc_cache``,
- Unified PyTorch FP32 reference rollout (``run_v5_rollout_torch``), and
- Multi-world hardware resource, chunk-continuation, dual-perm, and ablation parity gates.
"""

from __future__ import annotations

import ctypes
import importlib
import math
import time
from typing import Any

import torch

from experiments.evo.nvrtc_utils import (
    ALL_GPU_PROFILES,
    CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
    CU_FUNC_ATTRIBUTE_NUM_REGS,
    CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
    CudaModulePool,
    detect_gpu_profile,
    enforce_pure_fp32,
    get_cuda_occupancy,
    get_nvrtc_cache_dir,
    init_nvrtc,
    launch_cuda_kernel,
)
from experiments.evo.worlds import get_world


def _try_import_world(mod_name: str) -> Any | None:
    """Import sibling world module, returning `None` if omitted from a trimmed bundle."""
    full_mod = f"experiments.evo.worlds.{mod_name}"
    try:
        return importlib.import_module(full_mod)
    except ModuleNotFoundError as exc:
        if exc.name in (full_mod, mod_name):
            return None
        raise


_POND_V5_MOD = _try_import_world("pond_v5")
_POND_HOMEOSTAT_MOD = _try_import_world("pond_homeostat")
_POND_SATIETY_MOD = _try_import_world("pond_satiety")

# ---------------------------------------------------------------------------
# Public Constants (strictly aligned with 412D V5 / V5.1 spec)
# ---------------------------------------------------------------------------

_KERNEL_VERSION_TAG: str = "v5_unified_stitched_k12_fp32_4glu_2sync"
_DEV_WIRE_VERSION_TAG: str = "v5_dev_wire_fused_k32_k12_fp32"

P_DIM: int = 20
A_PORTS: int = 4
G_GLOB: int = 4
N_OUT: int = A_PORTS + G_GLOB  # 8
K_IN: int = 12
K_CAND: int = 32
N_BLOBS: int = 6
T_TOTAL: int = 7200
SEASON_LEN: int = 2400
FOG_PERIOD: int = 120

TYPE_EXC: int = 0
TYPE_INHIB: int = 1
N_CELL_TYPES: int = 2
PLAST_DIM: int = 105
DEFAULT_N_MID: int = 768
DEV_WIRE_MAX_N_SRC: int = 1920
DEV_WIRE_SMEM_WEIGHT_FLOATS: int = 67

BODY_JELLY: int = 0
BODY_FISH: int = 1
BODY_MAP: dict[str, int] = {
    "jelly": BODY_JELLY,
    "fish": BODY_FISH,
}

ACT_BITANH: int = 0
ACT_POSTANH: int = 1
ACT_LIF: int = 2
ACT_MAP: dict[str, int] = {
    "bitanh": ACT_BITANH,
    "postanh": ACT_POSTANH,
    "lif": ACT_LIF,
}

WIRE_STATIC: int = 0
WIRE_REWIRE: int = 1
WIRE_MAP: dict[str, int] = {
    "static": WIRE_STATIC,
    "rewire": WIRE_REWIRE,
}

V5_N_MIDS: tuple[int, ...] = (192, 384, 768, 1152)
V51_N_MIDS: tuple[int, ...] = (192, 384, 768, 1152)
V52_N_MIDS: tuple[int, ...] = (192, 384, 768, 1152)

# PondV5 runtime ablation bits (canonical V5 bit layout)
ABL_OMIT_SENS: int = 1 << 0
ABL_OMIT_CTX: int = 1 << 1
ABL_NO_FOG: int = 1 << 2
ABL_ZERO_H_FOG: int = 1 << 3
ABL_FREEZE_MID_PLAST: int = 1 << 4
ABL_INHIB: int = 1 << 5
ABL_OMIT_INTERO: int = 1 << 6
ABL_ZERO_GLOB: int = 1 << 7
ABL_ZERO_SEMI: int = 1 << 8
ABL_NO_PLAST: int = 1 << 9
ABL_NO_REWIRE: int = 1 << 10

# PondWorld-V5.1 (pond_homeostat) runtime ablation bits
V51_ABL_NO_PLAST: int = 1 << 0
V51_ABL_FREEZE_MID: int = 1 << 1
V51_ABL_OMIT_SENS: int = 1 << 2
V51_ABL_OMIT_CTX: int = 1 << 3
V51_ABL_ZERO_H_MID: int = 1 << 4
V51_ABL_NO_REWIRE: int = 1 << 5
V51_ABL_INHIB: int = 1 << 6
V51_ABL_OMIT_INTERO: int = 1 << 7
V51_ABL_ZERO_GLOB: int = 1 << 8
V51_ABL_ZERO_SEMI: int = 1 << 9
V51_ABL_OMIT_BODY: int = 1 << 10
V51_ABL_FREEZE_MID_PLAST: int = V51_ABL_FREEZE_MID
V51_ZERO_H_PERIOD: int = 600
V51_CUDA_POND_ACC_DIM: int = 26

# PondWorld-V5.2 (pond_satiety) runtime ablation bits
V52_ABL_NO_PLAST: int = int(getattr(_POND_SATIETY_MOD, "V52_ABL_NO_PLAST", 1 << 0))
V52_ABL_FREEZE_MID: int = int(getattr(_POND_SATIETY_MOD, "V52_ABL_FREEZE_MID", 1 << 1))
V52_ABL_OMIT_SENS: int = int(getattr(_POND_SATIETY_MOD, "V52_ABL_OMIT_SENS", 1 << 2))
V52_ABL_OMIT_SATIETY: int = int(getattr(_POND_SATIETY_MOD, "V52_ABL_OMIT_SATIETY", 1 << 3))
V52_ABL_OMIT_CTX: int = V52_ABL_OMIT_SATIETY
V52_ABL_ZERO_H_MID: int = int(getattr(_POND_SATIETY_MOD, "V52_ABL_ZERO_H_MID", 1 << 4))
V52_ABL_NO_REWIRE: int = int(getattr(_POND_SATIETY_MOD, "V52_ABL_NO_REWIRE", 1 << 5))
V52_ABL_INHIB: int = int(getattr(_POND_SATIETY_MOD, "V52_ABL_INHIB", 1 << 6))
V52_ABL_OMIT_INTERO: int = int(getattr(_POND_SATIETY_MOD, "V52_ABL_OMIT_INTERO", 1 << 7))
V52_ABL_ZERO_GLOB: int = int(getattr(_POND_SATIETY_MOD, "V52_ABL_ZERO_GLOB", 1 << 8))
V52_ABL_ZERO_SEMI: int = int(getattr(_POND_SATIETY_MOD, "V52_ABL_ZERO_SEMI", 1 << 9))
V52_ABL_OMIT_BODY: int = int(getattr(_POND_SATIETY_MOD, "V52_ABL_OMIT_BODY", 1 << 10))
V52_ABL_FREEZE_MID_PLAST: int = V52_ABL_FREEZE_MID
V52_ZERO_H_PERIOD: int = int(getattr(_POND_SATIETY_MOD, "V52_ZERO_H_PERIOD", 600))
V52_CUDA_POND_ACC_DIM: int = len(getattr(_POND_SATIETY_MOD, "V52_CUDA_ACC_KEYS", ())) or 28

ALL_V5_GPU_PROFILES: tuple[str, ...] = ALL_GPU_PROFILES

_DEV_WIRE_POOL = CudaModulePool()
_ROLLOUT_POOL = CudaModulePool()
_DEV_WIRE_ATTRS: dict[tuple[int, int, int], dict[str, Any]] = {}
_SELECTED_KERNEL_CACHE: dict[tuple[Any, ...], tuple[ctypes.c_void_p, ctypes.c_void_p, dict[str, Any]]] = {}
_WORLD_SNIPPET_META_CACHE: dict[tuple[str, int, int, bool], dict[str, Any]] = {}


# ---------------------------------------------------------------------------
# Mode Normalization & GPU Launch Sizing Helpers
# ---------------------------------------------------------------------------


def normalize_body_mode(body_mode: int | str) -> int:
    """Normalize body selector (`'jelly'`/`0` or `'fish'`/`1`)."""
    if isinstance(body_mode, bool):
        raise ValueError(f"Unsupported body_mode={body_mode!r}")
    if isinstance(body_mode, int):
        if body_mode not in (BODY_JELLY, BODY_FISH):
            raise ValueError(f"Unknown body_mode={body_mode}; expected 0 (jelly) or 1 (fish)")
        return int(body_mode)
    key = str(body_mode).strip().lower()
    if key not in BODY_MAP:
        raise ValueError(f"Unknown body_mode={body_mode!r}; expected one of {tuple(BODY_MAP.keys())}")
    return int(BODY_MAP[key])


def normalize_act_mode(act_mode: int | str) -> int:
    """Normalize somatic nonlinearity selector (`'bitanh'`/`0`, `'postanh'`/`1`, `'lif'`/`2`)."""
    if isinstance(act_mode, bool):
        raise ValueError(f"Unsupported act_mode={act_mode!r}")
    if isinstance(act_mode, int):
        if act_mode not in (ACT_BITANH, ACT_POSTANH, ACT_LIF):
            raise ValueError(f"Unknown act_mode={act_mode}; expected 0 (bitanh), 1 (postanh), or 2 (lif)")
        return int(act_mode)
    key = str(act_mode).strip().lower()
    if key not in ACT_MAP:
        raise ValueError(f"Unknown act_mode={act_mode!r}; expected one of {tuple(ACT_MAP.keys())}")
    return int(ACT_MAP[key])


def normalize_v51_act_mode(act_mode: int | str) -> int:
    """Backward-compatible alias normalizing V5.1 activation selector."""
    return normalize_act_mode(act_mode)


def normalize_v52_act_mode(act_mode: int | str) -> int:
    """Normalize V5.2 activation selector."""
    return normalize_act_mode(act_mode)


def normalize_rewire_mode(rewire_mode: bool | int | str) -> bool:
    """Normalize rewiring selector (`False`/`'static'` -> `False`, `True`/`'rewire'` -> `True`)."""
    if isinstance(rewire_mode, bool):
        return bool(rewire_mode)
    if isinstance(rewire_mode, int):
        if rewire_mode not in (WIRE_STATIC, WIRE_REWIRE):
            raise ValueError(f"Unknown rewire_mode={rewire_mode}; expected 0 (static) or 1 (rewire)")
        return bool(rewire_mode)
    key = str(rewire_mode).strip().lower()
    if key in ("static", "0", "false", "no", "none", "off"):
        return False
    if key in ("rewire", "1", "true", "yes", "on"):
        return True
    raise ValueError(f"Unknown rewire_mode={rewire_mode!r}")


def v5_detect_gpu_profile(gpu_profile: str = "auto", props: Any | None = None) -> str:
    """Resolve hardware profile tag (`'sm89'`, `'4090'`, `'l4'`, `'sm120'`, `'generic'`)."""
    return detect_gpu_profile(gpu_profile, props=props)


def suggest_v5_chunk_trials(
    *,
    gpu_profile: str = "auto",
    total_ticks: int = T_TOTAL,
    b_size: int = 768,
    n_mid: int = DEFAULT_N_MID,
    body_mode: int | str = BODY_JELLY,
    act_mode: int | str = ACT_BITANH,
    rewire_mode: bool | int | str = True,
    platform: str | None = None,
) -> int:
    """Select ticks per kernel launch: full-horizon on Linux/4090/sm120, WDDM-safe on Windows."""
    import sys

    tot = max(1, int(total_ticks))
    plat = sys.platform if platform is None else str(platform)
    prof = v5_detect_gpu_profile(gpu_profile)
    if plat != "win32" or prof in ("sm120", "4090"):
        return tot

    am = normalize_act_mode(act_mode)
    _ = normalize_body_mode(body_mode)
    rw = normalize_rewire_mode(rewire_mode)
    b_eff = max(1, int(b_size))
    n_scale = max(1.0, float(n_mid) / float(DEFAULT_N_MID))
    stride_pen = 2.6 if int(n_mid) > 984 else 1.0
    lif_pen = 1.15 if am == ACT_LIF else 1.0
    rw_pen = 1.15 if rw else 1.0
    work_budget = 950_000.0 / (n_scale * stride_pen * lif_pen * rw_pen)
    chunk = int(work_budget // float(b_eff))
    return max(60, min(tot, chunk))


def suggest_v51_chunk_trials(**kwargs: Any) -> int:
    """Backward-compatible alias for `suggest_v5_chunk_trials`."""
    kwargs.setdefault("body_mode", BODY_FISH)
    return suggest_v5_chunk_trials(**kwargs)


def suggest_v52_chunk_trials(**kwargs: Any) -> int:
    """Convenience wrapper for `suggest_v5_chunk_trials` targeting fish-only V5.2."""
    kwargs.setdefault("body_mode", BODY_FISH)
    return suggest_v5_chunk_trials(**kwargs)


def suggest_v5_max_eval_b(
    *,
    gpu_profile: str = "auto",
    n_dev: int = 4,
    n_reps: int = 1,
    n_mid: int = DEFAULT_N_MID,
    platform: str | None = None,
) -> int:
    """Return hardware-aligned organism batch size capacity for V5/V5.1 candidate evaluation."""
    import sys

    plat = sys.platform if platform is None else str(platform)
    prof = v5_detect_gpu_profile(gpu_profile)
    per_cand = max(1, int(n_dev) * int(n_reps))
    if prof in ("sm120", "4090"):
        cap = 3072 if int(n_mid) <= DEFAULT_N_MID else 1536
    elif prof == "l4":
        cap = 1536 if int(n_mid) <= DEFAULT_N_MID else 768
    elif prof == "sm89" or plat == "win32":
        cap = 768 if int(n_mid) <= DEFAULT_N_MID else 384
    else:
        cap = 768
    if per_cand >= cap:
        return per_cand
    return max(per_cand, (cap // per_cand) * per_cand)


def get_v5_gpu_profile_info(
    gpu_profile: str = "auto",
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Return structured GPU profile & hardware capacity summary for logging and preflight."""
    import sys

    cuda_ok = torch.cuda.is_available()
    props = None
    if cuda_ok:
        dev = torch.device(device)
        dev_idx = 0 if (dev.type != "cuda" or dev.index is None) else int(dev.index)
        props = torch.cuda.get_device_properties(dev_idx)
    prof = v5_detect_gpu_profile(gpu_profile, props=props)
    info: dict[str, Any] = {
        "profile": prof,
        "platform": sys.platform,
        "cuda_available": bool(cuda_ok),
        "kernel_version_tag": _KERNEL_VERSION_TAG,
        "cache_dir": str(get_nvrtc_cache_dir()),
        "dev_wire_max_n_src": DEV_WIRE_MAX_N_SRC,
        "max_eval_b_n768": suggest_v5_max_eval_b(gpu_profile=prof, n_dev=4, n_reps=1, n_mid=768),
        "max_eval_b_n1152": suggest_v5_max_eval_b(gpu_profile=prof, n_dev=4, n_reps=1, n_mid=1152),
        "chunk_trials_n768": suggest_v5_chunk_trials(
            gpu_profile=prof, total_ticks=T_TOTAL, b_size=768, n_mid=768
        ),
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


def get_v51_gpu_profile_info(
    gpu_profile: str = "auto",
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Backward-compatible alias for `get_v5_gpu_profile_info`."""
    return get_v5_gpu_profile_info(gpu_profile=gpu_profile, device=device)


def get_v52_gpu_profile_info(
    gpu_profile: str = "auto",
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Convenience wrapper for `get_v5_gpu_profile_info`."""
    return get_v5_gpu_profile_info(gpu_profile=gpu_profile, device=device)


# ---------------------------------------------------------------------------
# Unified Developmental Wiring CUDA Kernels (shared by V5 and V5.1)
# ---------------------------------------------------------------------------


def build_v5_dev_wire_cuda_source(*, block_threads: int = 256, min_blks_per_sm: int = 2) -> str:
    """Build pure-FP32 warp-per-node fused development wiring kernel (`v5_develop_wire_fused`).

    Exports ``cand32_pk [B, N_tis, 32]`` (``(edge_kind << 12) | src_idx``),
    ``nb_pk [B, N_tis, 12]`` (``(edge_kind << 18) | (cand_slot << 12) | src_idx``),
    and ``mu0 [B, N_tis, 12]``. Masks ``src < 20`` for ALL ``j >= n_mid`` (4 motors + 4 global ports)
    and excludes self-loops ``src == 20 + j``.
    """
    bt = int(block_threads)
    mb = max(1, int(min_blks_per_sm))
    assert bt >= 32 and (bt % 32) == 0
    return f"""// version={_DEV_WIRE_VERSION_TAG}
#define DEV_BLOCK_THREADS {bt}
#define DEV_MIN_BLKS_SM   {mb}
#define DEV_NUM_WARPS     ({bt} / 32)
#define DEV_P_DIM         {P_DIM}
#define DEV_N_OUT         {N_OUT}
#define DEV_K_IN          {K_IN}
#define DEV_K_CAND        {K_CAND}
#define DEV_WIRE_HID      5
#define DEV_WIRE_IN       10

__device__ __forceinline__ bool v5_pair_lt(float d_a, int i_a, float d_b, int i_b) {{
    return (d_a < d_b) || (d_a == d_b && i_a < i_b);
}}

__device__ __forceinline__ void v5_warp_cmp_dist(float& d, int& idx, int stride, bool want_min) {{
    float od = __shfl_xor_sync(0xFFFFFFFFu, d, stride);
    int oi = __shfl_xor_sync(0xFFFFFFFFu, idx, stride);
    bool take_other = want_min ? v5_pair_lt(od, oi, d, idx) : v5_pair_lt(d, idx, od, oi);
    if (take_other) {{
        d = od;
        idx = oi;
    }}
}}

__device__ __forceinline__ void v5_warp_bitonic_sort_dist32(float& d, int& idx, int lane, bool desc_all) {{
    {{
        bool asc = ((lane & 2) == 0) ^ desc_all;
        v5_warp_cmp_dist(d, idx, 1, ((lane & 1) == 0) == asc);
    }}
    {{
        bool asc = ((lane & 4) == 0) ^ desc_all;
        v5_warp_cmp_dist(d, idx, 2, ((lane & 2) == 0) == asc);
        v5_warp_cmp_dist(d, idx, 1, ((lane & 1) == 0) == asc);
    }}
    {{
        bool asc = ((lane & 8) == 0) ^ desc_all;
        v5_warp_cmp_dist(d, idx, 4, ((lane & 4) == 0) == asc);
        v5_warp_cmp_dist(d, idx, 2, ((lane & 2) == 0) == asc);
        v5_warp_cmp_dist(d, idx, 1, ((lane & 1) == 0) == asc);
    }}
    {{
        bool asc = ((lane & 16) == 0) ^ desc_all;
        v5_warp_cmp_dist(d, idx, 8, ((lane & 8) == 0) == asc);
        v5_warp_cmp_dist(d, idx, 4, ((lane & 4) == 0) == asc);
        v5_warp_cmp_dist(d, idx, 2, ((lane & 2) == 0) == asc);
        v5_warp_cmp_dist(d, idx, 1, ((lane & 1) == 0) == asc);
    }}
    {{
        bool asc = !desc_all;
        v5_warp_cmp_dist(d, idx, 16, ((lane & 16) == 0) == asc);
        v5_warp_cmp_dist(d, idx, 8,  ((lane & 8)  == 0) == asc);
        v5_warp_cmp_dist(d, idx, 4,  ((lane & 4)  == 0) == asc);
        v5_warp_cmp_dist(d, idx, 2,  ((lane & 2)  == 0) == asc);
        v5_warp_cmp_dist(d, idx, 1,  ((lane & 1)  == 0) == asc);
    }}
}}

__device__ __forceinline__ void v5_warp_bitonic_merge_dist32_asc(float& d, int& idx, int lane) {{
    v5_warp_cmp_dist(d, idx, 16, (lane & 16) == 0);
    v5_warp_cmp_dist(d, idx, 8,  (lane & 8)  == 0);
    v5_warp_cmp_dist(d, idx, 4,  (lane & 4)  == 0);
    v5_warp_cmp_dist(d, idx, 2,  (lane & 2)  == 0);
    v5_warp_cmp_dist(d, idx, 1,  (lane & 1)  == 0);
}}

__device__ __forceinline__ bool v5_score_better(float s_a, int l_a, float s_b, int l_b) {{
    return (s_a > s_b) || (s_a == s_b && l_a < l_b);
}}

__device__ __forceinline__ void v5_warp_cmp_score(float& sc, int& ln, int stride, bool want_better) {{
    float os = __shfl_xor_sync(0xFFFFFFFFu, sc, stride);
    int ol = __shfl_xor_sync(0xFFFFFFFFu, ln, stride);
    bool take_other = want_better ? v5_score_better(os, ol, sc, ln) : v5_score_better(sc, ln, os, ol);
    if (take_other) {{
        sc = os;
        ln = ol;
    }}
}}

__device__ __forceinline__ void v5_warp_bitonic_sort_score32(float& sc, int& ln, int lane) {{
    {{
        bool asc = ((lane & 2) == 0);
        v5_warp_cmp_score(sc, ln, 1, ((lane & 1) == 0) == asc);
    }}
    {{
        bool asc = ((lane & 4) == 0);
        v5_warp_cmp_score(sc, ln, 2, ((lane & 2) == 0) == asc);
        v5_warp_cmp_score(sc, ln, 1, ((lane & 1) == 0) == asc);
    }}
    {{
        bool asc = ((lane & 8) == 0);
        v5_warp_cmp_score(sc, ln, 4, ((lane & 4) == 0) == asc);
        v5_warp_cmp_score(sc, ln, 2, ((lane & 2) == 0) == asc);
        v5_warp_cmp_score(sc, ln, 1, ((lane & 1) == 0) == asc);
    }}
    {{
        bool asc = ((lane & 16) == 0);
        v5_warp_cmp_score(sc, ln, 8, ((lane & 8) == 0) == asc);
        v5_warp_cmp_score(sc, ln, 4, ((lane & 4) == 0) == asc);
        v5_warp_cmp_score(sc, ln, 2, ((lane & 2) == 0) == asc);
        v5_warp_cmp_score(sc, ln, 1, ((lane & 1) == 0) == asc);
    }}
    {{
        v5_warp_cmp_score(sc, ln, 16, (lane & 16) == 0);
        v5_warp_cmp_score(sc, ln, 8,  (lane & 8)  == 0);
        v5_warp_cmp_score(sc, ln, 4,  (lane & 4)  == 0);
        v5_warp_cmp_score(sc, ln, 2,  (lane & 2)  == 0);
        v5_warp_cmp_score(sc, ln, 1,  (lane & 1)  == 0);
    }}
}}

extern "C" __global__ void __launch_bounds__(DEV_BLOCK_THREADS, DEV_MIN_BLKS_SM) v5_develop_wire_fused(
    int B,
    int n_mid,
    int dev_flags,
    int kind_is_tis,
    const float* __restrict__ pos_src,
    const float* __restrict__ z_emb,
    const float* __restrict__ gamma_d_b,
    const float* __restrict__ wire_w1,
    const float* __restrict__ wire_b1,
    const float* __restrict__ wire_w2_a,
    const float* __restrict__ wire_w2_mu,
    const float* __restrict__ wire_b2,
    const int* __restrict__ kind_ptr,
    int* __restrict__ nb_pk_out,
    int* __restrict__ cand32_pk_out,
    float* __restrict__ top_mu_out
) {{
    int b = (int)blockIdx.x;
    if (b >= B) return;
    int tid = (int)threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    int n_tis = n_mid + DEV_N_OUT;
    int n_src = DEV_P_DIM + n_tis;

    extern __shared__ float smem[];
    float* s_px    = smem;
    float* s_py    = s_px + n_src;
    float* s_pz    = s_py + n_src;
    float* s_zx    = s_pz + n_src;
    float* s_zy    = s_zx + n_src;
    float* s_zz    = s_zy + n_src;
    float* s_w1    = s_zz + n_src;
    float* s_b1    = s_w1 + 50;
    float* s_w2_a  = s_b1 + 5;
    float* s_w2_mu = s_w2_a + 5;
    float* s_b2    = s_w2_mu + 5;

    const float* bp = pos_src + (size_t)b * (size_t)n_src * 3u;
    const float* bz = z_emb   + (size_t)b * (size_t)n_src * 3u;
    for (int i = tid; i < n_src; i += DEV_BLOCK_THREADS) {{
        s_px[i] = __ldg(&bp[i * 3 + 0]);
        s_py[i] = __ldg(&bp[i * 3 + 1]);
        s_pz[i] = __ldg(&bp[i * 3 + 2]);
        s_zx[i] = __ldg(&bz[i * 3 + 0]);
        s_zy[i] = __ldg(&bz[i * 3 + 1]);
        s_zz[i] = __ldg(&bz[i * 3 + 2]);
    }}

    bool euclid_topo = (dev_flags & 1) != 0;
    bool zero_birth_mu = (dev_flags & 2) != 0;
    if (!(euclid_topo && zero_birth_mu)) {{
        const float* bw1   = wire_w1    + (size_t)b * 50u;
        const float* bb1   = wire_b1    + (size_t)b * 5u;
        const float* bw2a  = wire_w2_a  + (size_t)b * 5u;
        const float* bw2mu = wire_w2_mu + (size_t)b * 5u;
        const float* bb2   = wire_b2    + (size_t)b * 2u;
        if (tid < 50) {{
            s_w1[tid] = __ldg(&bw1[tid]);
        }}
        if (tid < 5) {{
            s_b1[tid] = __ldg(&bb1[tid]);
            s_w2_a[tid] = __ldg(&bw2a[tid]);
            s_w2_mu[tid] = __ldg(&bw2mu[tid]);
        }}
        if (tid < 2) {{
            s_b2[tid] = __ldg(&bb2[tid]);
        }}
    }}
    __syncthreads();

    float gamma_d = __ldg(&gamma_d_b[b]);
    int ty = (int)blockIdx.y;
    int ny = (int)gridDim.y;
    int j_start = (ty * n_tis) / ny;
    int j_end = ((ty + 1) * n_tis) / ny;

    const float pos_inf = __int_as_float(0x7f800000);
    const int sentinel_i = 0x7fffffff;

    for (int j = j_start + warp_id; j < j_end; j += DEV_NUM_WARPS) {{
        int self_src = DEV_P_DIM + j;
        bool is_out = (j >= n_mid);
        float px_j = s_px[self_src];
        float py_j = s_py[self_src];
        float pz_j = s_pz[self_src];

        float best_d2 = pos_inf;
        int best_i = sentinel_i;

        for (int base = 0; base < n_src; base += 32) {{
            int src = base + lane;
            float cand_d2 = pos_inf;
            int cand_i = sentinel_i;
            if (src < n_src && src != self_src && !(is_out && src < DEV_P_DIM)) {{
                float dx = px_j - s_px[src];
                float dy = py_j - s_py[src];
                float dz = pz_j - s_pz[src];
                cand_d2 = (dx * dx + dy * dy) + dz * dz;
                cand_i = src;
            }}
            if (base == 0) {{
                v5_warp_bitonic_sort_dist32(cand_d2, cand_i, lane, false);
                best_d2 = cand_d2;
                best_i = cand_i;
            }} else {{
                float cut_d2 = __shfl_sync(0xFFFFFFFFu, best_d2, 31);
                int cut_i = __shfl_sync(0xFFFFFFFFu, best_i, 31);
                bool beats = v5_pair_lt(cand_d2, cand_i, cut_d2, cut_i);
                unsigned int bmask = __ballot_sync(0xFFFFFFFFu, beats);
                if (bmask != 0u) {{
                    int k_new = __popc(bmask);
                    if (k_new <= 6) {{
                        while (bmask != 0u) {{
                            int sl = __ffs((int)bmask) - 1;
                            bmask &= (bmask - 1u);
                            float wd = __shfl_sync(0xFFFFFFFFu, cand_d2, sl);
                            int wi = __shfl_sync(0xFFFFFFFFu, cand_i, sl);
                            unsigned int gt_m = __ballot_sync(0xFFFFFFFFu, v5_pair_lt(wd, wi, best_d2, best_i));
                            if (gt_m != 0u) {{
                                int pos = __ffs((int)gt_m) - 1;
                                float pd = __shfl_up_sync(0xFFFFFFFFu, best_d2, 1);
                                int pi = __shfl_up_sync(0xFFFFFFFFu, best_i, 1);
                                if (lane == pos) {{
                                    best_d2 = wd;
                                    best_i = wi;
                                }} else if (lane > pos) {{
                                    best_d2 = pd;
                                    best_i = pi;
                                }}
                            }}
                        }}
                    }} else {{
                        v5_warp_bitonic_sort_dist32(cand_d2, cand_i, lane, true);
                        if (v5_pair_lt(cand_d2, cand_i, best_d2, best_i)) {{
                            best_d2 = cand_d2;
                            best_i = cand_i;
                        }}
                        v5_warp_bitonic_merge_dist32_asc(best_d2, best_i, lane);
                    }}
                }}
            }}
        }}

        int knd = 0;
        if (kind_ptr != nullptr && best_i < n_src) {{
            if (kind_is_tis == 0) {{
                knd = __ldg(&kind_ptr[(size_t)b * (size_t)n_src + (size_t)best_i]) & 1;
            }} else if (best_i >= DEV_P_DIM) {{
                knd = __ldg(&kind_ptr[(size_t)b * (size_t)n_tis + (size_t)(best_i - DEV_P_DIM)]) & 1;
            }}
        }}

        size_t cand_base = ((size_t)b * (size_t)n_tis + (size_t)j) * (size_t)DEV_K_CAND;
        cand32_pk_out[cand_base + (size_t)lane] = (knd << 12) | best_i;

        size_t out_base = ((size_t)b * (size_t)n_tis + (size_t)j) * (size_t)DEV_K_IN;
        if (euclid_topo && zero_birth_mu) {{
            if (lane < DEV_K_IN) {{
                nb_pk_out[out_base + (size_t)lane] = (knd << 18) | (lane << 12) | best_i;
                top_mu_out[out_base + (size_t)lane] = 0.0f;
            }}
            continue;
        }}

        float dist = sqrtf(best_d2);
        float sum_d = dist;
        sum_d += __shfl_xor_sync(0xFFFFFFFFu, sum_d, 16);
        sum_d += __shfl_xor_sync(0xFFFFFFFFu, sum_d, 8);
        sum_d += __shfl_xor_sync(0xFFFFFFFFu, sum_d, 4);
        sum_d += __shfl_xor_sync(0xFFFFFFFFu, sum_d, 2);
        sum_d += __shfl_xor_sync(0xFFFFFFFFu, sum_d, 1);
        float d_bar = fmaxf(sum_d * (1.0f / 32.0f), 1e-8f);
        float d_tilde = dist / d_bar;

        float dx = px_j - s_px[best_i];
        float dy = py_j - s_py[best_i];
        float dz = pz_j - s_pz[best_i];
        float inv_d = (best_d2 > 1e-12f) ? rsqrtf(best_d2) : 0.0f;

        float e0 = s_zx[best_i];
        float e1 = s_zy[best_i];
        float e2 = s_zz[best_i];
        float e3 = s_zx[self_src];
        float e4 = s_zy[self_src];
        float e5 = s_zz[self_src];
        float e6 = dx * inv_d;
        float e7 = dy * inv_d;
        float e8 = dz * inv_d;
        float e9 = d_tilde;

        float delta_a = s_b2[0];
        float delta_mu = s_b2[1];
        #pragma unroll
        for (int h = 0; h < DEV_WIRE_HID; ++h) {{
            const float* wrow = s_w1 + h * DEV_WIRE_IN;
            float acc = s_b1[h];
            acc += e0 * wrow[0];
            acc += e1 * wrow[1];
            acc += e2 * wrow[2];
            acc += e3 * wrow[3];
            acc += e4 * wrow[4];
            acc += e5 * wrow[5];
            acc += e6 * wrow[6];
            acc += e7 * wrow[7];
            acc += e8 * wrow[8];
            acc += e9 * wrow[9];
            float q = tanhf(acc);
            delta_a  += q * s_w2_a[h];
            delta_mu += q * s_w2_mu[h];
        }}

        if (euclid_topo) {{
            if (lane < DEV_K_IN) {{
                nb_pk_out[out_base + (size_t)lane] = (knd << 18) | (lane << 12) | best_i;
                top_mu_out[out_base + (size_t)lane] = zero_birth_mu ? 0.0f : delta_mu;
            }}
        }} else {{
            float sc = -gamma_d * d_tilde + delta_a - (float)lane * (1e-5f / 32.0f);
            int ln = lane;
            v5_warp_bitonic_sort_score32(sc, ln, lane);
            int win_src = __shfl_sync(0xFFFFFFFFu, best_i, ln);
            int win_knd = __shfl_sync(0xFFFFFFFFu, knd, ln);
            float win_mu = __shfl_sync(0xFFFFFFFFu, delta_mu, ln);
            if (lane < DEV_K_IN) {{
                nb_pk_out[out_base + (size_t)lane] = (win_knd << 18) | (ln << 12) | win_src;
                top_mu_out[out_base + (size_t)lane] = zero_birth_mu ? 0.0f : win_mu;
            }}
        }}
    }}
}}
"""


def _get_or_compile_v5_dev_wire_kernel(
    device: torch.device,
) -> tuple[ctypes.c_void_p, ctypes.c_void_p, dict[str, Any]]:
    dev_idx = 0 if device.index is None else int(device.index)
    props = torch.cuda.get_device_properties(dev_idx)
    maj, min_ = int(props.major), int(props.minor)

    for bt_try, mb_try in ((256, 2), (256, 1), (128, 2), (128, 1)):
        key = (maj, min_, bt_try, mb_try)
        src = build_v5_dev_wire_cuda_source(block_threads=bt_try, min_blks_per_sm=mb_try)
        mod, fn, raw_attrs = _DEV_WIRE_POOL.get_or_compile(
            key=("v5_dev_wire", bt_try, mb_try),
            src=src,
            func_name="v5_develop_wire_fused",
            prefix="v5dw",
            cu_name="celltype_v5_dev_wire.cu",
            device=device,
        )
        max_thr = int(raw_attrs["max_threads_per_block"])
        blks_sm = get_cuda_occupancy(fn, bt_try, 0) if max_thr >= bt_try else 0
        attrs = dict(raw_attrs)
        attrs.update({
            "kernel": "v5_develop_wire_fused",
            "version_tag": _DEV_WIRE_VERSION_TAG,
            "block_threads": int(bt_try),
            "min_blks_per_sm": int(mb_try),
            "sm_count": int(props.multi_processor_count),
            "active_blks_per_sm": int(blks_sm),
            "shared_bytes": int(raw_attrs["shared_size_bytes"]),
        })
        if attrs["local_spill_bytes"] == 0 and 0 < attrs["num_regs"] <= 255 and blks_sm >= 1:
            _DEV_WIRE_ATTRS[(maj, min_, bt_try)] = attrs
            return mod, fn, attrs

    raise RuntimeError("v5_develop_wire_fused failed zero-spill/register/occupancy gate.")


def get_v5_dev_wire_attrs(device: torch.device | str = "cuda") -> dict[str, Any]:
    """Return compiled hardware attributes for the unified `v5_develop_wire_fused` kernel."""
    enforce_pure_fp32()
    dev = torch.device(device)
    _, _, attrs = _get_or_compile_v5_dev_wire_kernel(dev)
    return dict(attrs)


def probe_v5_dev_wire_attrs(device: torch.device | str = "cuda") -> dict[str, Any]:
    """Alias for `get_v5_dev_wire_attrs`."""
    return get_v5_dev_wire_attrs(device=device)


def _as_batch_vec_f32(val: torch.Tensor | float, B: int, dev: torch.device, name: str) -> torch.Tensor:
    if isinstance(val, (int, float)):
        return torch.full((B,), float(val), dtype=torch.float32, device=dev)
    t = val.to(device=dev, dtype=torch.float32).reshape(-1)
    if int(t.numel()) == 1 and B != 1:
        return t.expand(B).contiguous()
    if int(t.numel()) != B:
        raise ValueError(f"Expected {name} length {B} or 1, got {int(t.numel())}")
    return t.contiguous()


def run_v5_develop_wire_cuda(
    pos: torch.Tensor,
    z_emb: torch.Tensor,
    gamma_d: torch.Tensor | float,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2_a: torch.Tensor,
    w2_mu: torch.Tensor,
    b2: torch.Tensor,
    edge_kind_src: torch.Tensor | None = None,
    *,
    node_type: torch.Tensor | None = None,
    n_mid: int,
    k_cand: int = K_CAND,
    k_in: int = K_IN,
    euclid_topo: bool = False,
    zero_birth_mu: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-spill NVRTC fused 32-NN + `f_wire (10->5->2)` + Top-12 developmental wiring kernel.

    Returns ``(nb_pk [B, N_tis, 12] int32, cand32_pk [B, N_tis, 32] int32, mu0 [B, N_tis, 12] float32)``.
    """
    enforce_pure_fp32()
    if int(k_cand) != K_CAND or int(k_in) != K_IN:
        raise ValueError(f"run_v5_develop_wire_cuda requires k_cand={K_CAND}, k_in={K_IN}; got ({k_cand}, {k_in})")
    if not pos.is_cuda:
        raise ValueError("run_v5_develop_wire_cuda requires CUDA tensors.")
    dev = pos.device
    B = int(pos.shape[0])
    nm = int(n_mid)
    n_tis = nm + N_OUT
    n_src = P_DIM + n_tis
    if tuple(pos.shape) != (B, n_src, 3):
        raise ValueError(f"Expected pos {(B, n_src, 3)}, got {tuple(pos.shape)}")
    if tuple(z_emb.shape) != (B, n_src, 3):
        raise ValueError(f"Expected z_emb {(B, n_src, 3)}, got {tuple(z_emb.shape)}")
    if tuple(w1.shape) != (B, 5, 10) or tuple(b1.shape) != (B, 5):
        raise ValueError(f"Expected w1 {(B, 5, 10)} & b1 {(B, 5)}, got {tuple(w1.shape)} & {tuple(b1.shape)}")
    if tuple(w2_a.shape) != (B, 5) or tuple(w2_mu.shape) != (B, 5) or tuple(b2.shape) != (B, 2):
        raise ValueError(
            f"Expected w2_a {(B, 5)}, w2_mu {(B, 5)}, b2 {(B, 2)}, "
            f"got {tuple(w2_a.shape)}, {tuple(w2_mu.shape)}, {tuple(b2.shape)}"
        )
    if n_src > DEV_WIRE_MAX_N_SRC:
        raise ValueError(f"n_src={n_src} exceeds DEV_WIRE_MAX_N_SRC={DEV_WIRE_MAX_N_SRC}")
    if nm < K_CAND:
        raise ValueError(f"n_mid={nm} must be >= k_cand={K_CAND}")

    nb_pk_out = torch.empty((B, n_tis, K_IN), dtype=torch.int32, device=dev)
    cand32_pk_out = torch.empty((B, n_tis, K_CAND), dtype=torch.int32, device=dev)
    mu0_out = torch.empty((B, n_tis, K_IN), dtype=torch.float32, device=dev)
    if B == 0:
        return nb_pk_out, cand32_pk_out, mu0_out

    kind_c: torch.Tensor | None = None
    kind_is_tis = 0
    if edge_kind_src is not None:
        if tuple(edge_kind_src.shape) != (B, n_src):
            raise ValueError(f"Expected edge_kind_src {(B, n_src)}, got {tuple(edge_kind_src.shape)}")
        kind_c = edge_kind_src.to(device=dev, dtype=torch.int32).contiguous()
        kind_is_tis = 0
    elif node_type is not None:
        if tuple(node_type.shape) != (B, n_tis):
            raise ValueError(f"Expected node_type {(B, n_tis)}, got {tuple(node_type.shape)}")
        kind_c = node_type.to(device=dev, dtype=torch.int32).contiguous()
        kind_is_tis = 1

    pos_c = pos.to(device=dev, dtype=torch.float32).contiguous()
    z_c = z_emb.to(device=dev, dtype=torch.float32).contiguous()
    gd_c = _as_batch_vec_f32(gamma_d, B, dev, "gamma_d")
    w1_c = w1.to(device=dev, dtype=torch.float32).contiguous()
    b1_c = b1.to(device=dev, dtype=torch.float32).contiguous()
    w2a_c = w2_a.to(device=dev, dtype=torch.float32).contiguous()
    w2mu_c = w2_mu.to(device=dev, dtype=torch.float32).contiguous()
    b2_c = b2.to(device=dev, dtype=torch.float32).contiguous()

    _, fn, attrs = _get_or_compile_v5_dev_wire_kernel(dev)
    bt = int(attrs["block_threads"])
    sm_count = max(1, int(attrs["sm_count"]))
    dyn_smem = (6 * n_src + DEV_WIRE_SMEM_WEIGHT_FLOATS) * 4

    if B >= 2 * sm_count:
        tiles_y = 1
    else:
        tiles_y = min(4, max(1, (2 * sm_count + B - 1) // B))
        tiles_y = min(tiles_y, max(1, n_tis // 32))

    dev_flags = (1 if euclid_topo else 0) | (2 if zero_birth_mu else 0)

    args = (
        ctypes.c_int(B),
        ctypes.c_int(nm),
        ctypes.c_int(dev_flags),
        ctypes.c_int(kind_is_tis),
        ctypes.c_void_p(int(pos_c.data_ptr())),
        ctypes.c_void_p(int(z_c.data_ptr())),
        ctypes.c_void_p(int(gd_c.data_ptr())),
        ctypes.c_void_p(int(w1_c.data_ptr())),
        ctypes.c_void_p(int(b1_c.data_ptr())),
        ctypes.c_void_p(int(w2a_c.data_ptr())),
        ctypes.c_void_p(int(w2mu_c.data_ptr())),
        ctypes.c_void_p(int(b2_c.data_ptr())),
        ctypes.c_void_p(int(kind_c.data_ptr()) if kind_c is not None else 0),
        ctypes.c_void_p(int(nb_pk_out.data_ptr())),
        ctypes.c_void_p(int(cand32_pk_out.data_ptr())),
        ctypes.c_void_p(int(mu0_out.data_ptr())),
    )
    params = (ctypes.c_void_p * len(args))(*(ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args))
    launch_cuda_kernel(
        fn,
        grid=(B, tiles_y, 1),
        block=(bt, 1, 1),
        kernel_params=params,
        shared_mem_bytes=dyn_smem,
        stream=int(torch.cuda.current_stream(dev).cuda_stream),
    )
    return nb_pk_out, cand32_pk_out, mu0_out


# ---------------------------------------------------------------------------
# Stitched 412D Brain + World NVRTC CUDA Source Template
# ---------------------------------------------------------------------------


def _select_launch_plan(n_mid: int) -> list[tuple[int, int, int, int]]:
    """Return ordered `(block_threads, reg_mode, max_iters, min_blks_per_sm)` attempts for `n_mid`."""
    nm = int(n_mid)
    nt = nm + N_OUT
    if nm < 1 or nt + P_DIM > 4096:
        raise ValueError(
            f"n_mid={nm} (n_tis={nt}) out of 12-bit src_idx range (expected 1 <= n_mid <= {4096 - P_DIM - N_OUT})"
        )
    n_src = P_DIM + nt
    if nt <= 992 and n_src <= 1024:
        bt_neural = max(64, ((nt + 31) // 32) * 32)
        bt = bt_neural + 32
        if bt <= 448:
            return [
                (bt, 1, 1, 2),
                (bt, 2, 1, 2),
                (bt, 1, 1, 1),
                (bt, 2, 1, 1),
                (min(768, bt_neural), 0, max(2, (nt + min(768, bt_neural) - 1) // min(768, bt_neural)), 1),
            ]
        attempts_mid: list[tuple[int, int, int, int]] = [
            (bt, 1, 1, 1),
            (bt, 2, 1, 1),
        ]
        for bt_fb in (768, 640, 512, 384):
            if bt_fb <= bt_neural:
                attempts_mid.append((bt_fb, 0, max(2, (nt + bt_fb - 1) // bt_fb), 1))
        return attempts_mid
    attempts: list[tuple[int, int, int, int]] = []
    for bt in (768, 640, 512, 384):
        max_iters = max(2, (nt + bt - 1) // bt)
        if max_iters <= 6:
            attempts.append((bt, 0, max_iters, 1))
    if not attempts:
        bt = 1024
        attempts.append((bt, 0, max(2, (nt + bt - 1) // bt), 1))
    return attempts


def _infer_reg_mode_and_iters(n_mid: int, block_threads: int) -> tuple[int, int]:
    """Infer default `(reg_mode, max_iters)` matching `n_mid` and `block_threads`."""
    nm = int(n_mid)
    nt = nm + N_OUT
    bt = int(block_threads)
    n_src = P_DIM + nt
    if bt % 32 != 0 or bt < 32:
        raise ValueError(f"block_threads must be a positive multiple of 32, got {bt}")
    bt_neural_req = max(64, ((nt + 31) // 32) * 32)
    if nt <= 992 and n_src <= 1024 and bt >= bt_neural_req + 32:
        return 1, 1
    return 0, max(1, (nt + bt - 1) // bt)


def _get_world_snippet(
    *,
    world_id: str,
    body_mode: int | str,
    act_mode: int | str,
    no_abl: bool,
) -> dict[str, Any]:
    wid = str(world_id).strip()
    bm = normalize_body_mode(body_mode)
    am = normalize_act_mode(act_mode)
    na = bool(no_abl)
    cache_key = (wid, bm, am, na)
    cached = _WORLD_SNIPPET_META_CACHE.get(cache_key)
    if cached is not None:
        return cached
    world_entry = get_world(wid)
    snippet = world_entry.get_cuda_world_snippet(body_mode=bm, act_mode=am, no_abl=na)
    _WORLD_SNIPPET_META_CACHE[cache_key] = snippet
    return snippet


def build_v5_stitched_cuda_source(
    *,
    world_id: str = "pond_v5",
    body_mode: int | str = BODY_JELLY,
    act_mode: int | str = ACT_BITANH,
    rewire_mode: bool | int | str = False,
    plastic_mode: bool = True,
    n_mid: int = DEFAULT_N_MID,
    no_abl: bool = False,
    block_threads: int = 832,
    min_blks_per_sm: int = 1,
    reg_mode: int | None = None,
    max_iters: int | None = None,
) -> str:
    """Assemble the unified 412D brain + Warp-25 world NVRTC CUDA source by compile-time stitching.

    Args:
        world_id: Registered target world ID (e.g. ``"pond_v5"`` or ``"pond_homeostat"``).
        body_mode: ``0``/``"jelly"`` or ``1``/``"fish"``.
        act_mode: ``0``/``"bitanh"``, ``1``/``"postanh"``, or ``2``/``"lif"``.
        rewire_mode: Enables structural rewiring (``u_rew > 0`` circular 32-slot mask).
        plastic_mode: Enables 4-GLU + ``p_nuc`` + ``2x4`` global broadcast plasticity.
        n_mid: Middle interneuron count (e.g. ``192, 384, 768, 1152``).
        no_abl: Compile away runtime ablation/trace checks when ``True``.
        block_threads: Threads per block (e.g. ``bt_neural + 32`` in ``REG_MODE >= 1``).
        min_blks_per_sm: ``__launch_bounds__`` minimum blocks per SM.
        reg_mode: Optional explicit register mode (``1``/``2`` warp-specialized, ``0`` stride).
        max_iters: Optional explicit stride iterations when ``reg_mode == 0``.

    Returns:
        Complete CUDA C++ source string ready for NVRTC ``--fmad=false`` compilation.
    """
    nm = int(n_mid)
    bm = normalize_body_mode(body_mode)
    am = normalize_act_mode(act_mode)
    pl = 1 if bool(plastic_mode) else 0
    rw = 1 if (bool(plastic_mode) and normalize_rewire_mode(rewire_mode)) else 0
    na = 1 if bool(no_abl) else 0
    bt = int(block_threads)
    mb = max(1, int(min_blks_per_sm))
    if reg_mode is None or max_iters is None:
        rm_auto, mi_auto = _infer_reg_mode_and_iters(nm, bt)
        rm = rm_auto if reg_mode is None else int(reg_mode)
        mi = mi_auto if max_iters is None else int(max_iters)
    else:
        rm = int(reg_mode)
        mi = int(max_iters)
    num_mid_warps = (nm + 31) // 32

    snippet = _get_world_snippet(
        world_id=str(world_id),
        body_mode=bm,
        act_mode=am,
        no_abl=bool(no_abl),
    )
    world_defines_cu = str(snippet["defines_cu"])
    world_helpers_cu = str(snippet["helpers_cu"])

    # Neural defines MUST precede `world_defines_cu` so `#ifndef N_MID` keeps our exact `n_mid`!
    neural_defs = f"""// version={_KERNEL_VERSION_TAG} world={world_id} nm={nm} bm={bm} am={am} pl={pl} rw={rw} rm={rm} bt={bt} mb={mb} mi={mi} na={na}
#define N_MID {nm}
#define A_PORTS {A_PORTS}
#define G_GLOB {G_GLOB}
#define N_OUT {N_OUT}
#define P_DIM {P_DIM}
#define K_IN {K_IN}
#define K_CAND {K_CAND}
#define N_BLOBS {N_BLOBS}
#define N_TIS (N_MID + N_OUT)
#define N_SRC (P_DIM + N_TIS)
#define PLAST_DIM {PLAST_DIM}
#define NUM_MID_WARPS {num_mid_warps}

#define BODY_MODE {bm}
#define ACT_MODE {am}
#define PLASTIC {pl}
#define REWIRE_MODE {rw}
#define REG_MODE {rm}
#define BLOCK_THREADS {bt}
#define POND_TID ((REG_MODE >= 1) ? (BLOCK_THREADS - 32) : 0)
#define MIN_BLOCKS_PER_SM {mb}
#define MAX_ITERS {mi}
#define NO_ABL {na}

#define BODY_JELLY {BODY_JELLY}
#define BODY_FISH  {BODY_FISH}

#define TYPE_EXC   {TYPE_EXC}
#define TYPE_INHIB {TYPE_INHIB}

#define ACT_BITANH  {ACT_BITANH}
#define ACT_POSTANH {ACT_POSTANH}
#define ACT_LIF     {ACT_LIF}
"""

    neural_helpers = r"""
#if PLASTIC
__device__ __forceinline__ float v5_fast_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ void v5_compute_pre_inv(
    float h_t,
    float dh,
    float m_semi,
    float g0,
    float g1,
    float4 beta4,
    const float* __restrict__ s_pl,
    float& pa0, float& pa1, float& pa2, float& pa3,
    float& pb0, float& pb1, float& pb2, float& pb3
) {
    const float* W_a = s_pl;
    const float* b_a = s_pl + 32;
    const float* W_b = s_pl + 36;
    const float* b_b = s_pl + 68;

    pa0 = ((W_a[1]  * h_t + W_a[2]  * dh) + (W_a[3]  * m_semi + (W_a[4]  * g0 + W_a[5]  * g1))) + (b_a[0] + beta4.x);
    pa1 = ((W_a[9]  * h_t + W_a[10] * dh) + (W_a[11] * m_semi + (W_a[12] * g0 + W_a[13] * g1))) + (b_a[1] + beta4.y);
    pa2 = ((W_a[17] * h_t + W_a[18] * dh) + (W_a[19] * m_semi + (W_a[20] * g0 + W_a[21] * g1))) + (b_a[2] + beta4.z);
    pa3 = ((W_a[25] * h_t + W_a[26] * dh) + (W_a[27] * m_semi + (W_a[28] * g0 + W_a[29] * g1))) + (b_a[3] + beta4.w);

    pb0 = ((W_b[1]  * h_t + W_b[2]  * dh) + (W_b[3]  * m_semi + (W_b[4]  * g0 + W_b[5]  * g1))) + b_b[0];
    pb1 = ((W_b[9]  * h_t + W_b[10] * dh) + (W_b[11] * m_semi + (W_b[12] * g0 + W_b[13] * g1))) + b_b[1];
    pb2 = ((W_b[17] * h_t + W_b[18] * dh) + (W_b[19] * m_semi + (W_b[20] * g0 + W_b[21] * g1))) + b_b[2];
    pb3 = ((W_b[25] * h_t + W_b[26] * dh) + (W_b[27] * m_semi + (W_b[28] * g0 + W_b[29] * g1))) + b_b[3];
}

__device__ __forceinline__ void v5_eval_4glu_edge(
    float v0,
    float e_cur,
    float w_cur,
    float b_fe_j,
    float b_fW_j,
    float pa0, float pa1, float pa2, float pa3,
    float pb0, float pb1, float pb2, float pb3,
    const float* __restrict__ s_pl,
    float& f0_out,
    float& f1_out,
    float& i0_out,
    float& i1_out,
    float& s0_out,
    float& s1_out
#if REWIRE_MODE
    , float& u_rew_out
#endif
) {
    const float* W_a = s_pl;
    const float* W_b = s_pl + 36;

    float q0 = tanhf(pa0 + ((W_a[0]  * v0 + W_a[6]  * e_cur) + W_a[7]  * w_cur))
             * tanhf(pb0 + ((W_b[0]  * v0 + W_b[6]  * e_cur) + W_b[7]  * w_cur));
    float q1 = tanhf(pa1 + ((W_a[8]  * v0 + W_a[14] * e_cur) + W_a[15] * w_cur))
             * tanhf(pb1 + ((W_b[8]  * v0 + W_b[14] * e_cur) + W_b[15] * w_cur));
    float q2 = tanhf(pa2 + ((W_a[16] * v0 + W_a[22] * e_cur) + W_a[23] * w_cur))
             * tanhf(pb2 + ((W_b[16] * v0 + W_b[22] * e_cur) + W_b[23] * w_cur));
    float q3 = tanhf(pa3 + ((W_a[24] * v0 + W_a[30] * e_cur) + W_a[31] * w_cur))
             * tanhf(pb3 + ((W_b[24] * v0 + W_b[30] * e_cur) + W_b[31] * w_cur));

    const float* W_f = s_pl + 72;
    const float* W_i = s_pl + 80;
    const float* b_i = s_pl + 88;
    const float* W_h = s_pl + 90;
    const float* b_h = s_pl + 98;

    float pf0 = ((W_f[0] * q0 + W_f[1] * q1) + (W_f[2] * q2 + W_f[3] * q3)) + b_fe_j;
    float pf1 = ((W_f[4] * q0 + W_f[5] * q1) + (W_f[6] * q2 + W_f[7] * q3)) + b_fW_j;
    f0_out = v5_fast_sigmoid(pf0);
    f1_out = v5_fast_sigmoid(pf1);

    float pi0 = ((W_i[0] * q0 + W_i[1] * q1) + (W_i[2] * q2 + W_i[3] * q3)) + b_i[0];
    float pi1 = ((W_i[4] * q0 + W_i[5] * q1) + (W_i[6] * q2 + W_i[7] * q3)) + b_i[1];
    i0_out = v5_fast_sigmoid(pi0);
    i1_out = v5_fast_sigmoid(pi1);

    float ph0 = ((W_h[0] * q0 + W_h[1] * q1) + (W_h[2] * q2 + W_h[3] * q3)) + b_h[0];
    float ph1 = ((W_h[4] * q0 + W_h[5] * q1) + (W_h[6] * q2 + W_h[7] * q3)) + b_h[1];
    s0_out = tanhf(ph0);
    s1_out = tanhf(ph1);

#if REWIRE_MODE
    const float* w_rew = s_pl + 100;
    u_rew_out = ((w_rew[0] * q0 + w_rew[1] * q1) + (w_rew[2] * q2 + w_rew[3] * q3)) + s_pl[104];
#endif
}

__device__ __forceinline__ void v5_reduce_pnuc_warp(
    int lane,
    const float s_warp_semi[NUM_MID_WARPS][4],
    const float s_inv_pi_sum[4],
    float& pn0,
    float& pn1,
    float& pn2,
    float& pn3
) {
    float v0 = (lane < NUM_MID_WARPS) ? s_warp_semi[lane][0] : 0.0f;
    float v1 = (lane < NUM_MID_WARPS) ? s_warp_semi[lane][1] : 0.0f;
    float v2 = (lane < NUM_MID_WARPS) ? s_warp_semi[lane][2] : 0.0f;
    float v3 = (lane < NUM_MID_WARPS) ? s_warp_semi[lane][3] : 0.0f;
#if NUM_MID_WARPS > 32
    if (lane + 32 < NUM_MID_WARPS) {
        v0 += s_warp_semi[lane + 32][0];
        v1 += s_warp_semi[lane + 32][1];
        v2 += s_warp_semi[lane + 32][2];
        v3 += s_warp_semi[lane + 32][3];
    }
#endif
    v0 += __shfl_down_sync(0xFFFFFFFFu, v0, 16);
    v1 += __shfl_down_sync(0xFFFFFFFFu, v1, 16);
    v2 += __shfl_down_sync(0xFFFFFFFFu, v2, 16);
    v3 += __shfl_down_sync(0xFFFFFFFFu, v3, 16);
    v0 += __shfl_down_sync(0xFFFFFFFFu, v0, 8);
    v1 += __shfl_down_sync(0xFFFFFFFFu, v1, 8);
    v2 += __shfl_down_sync(0xFFFFFFFFu, v2, 8);
    v3 += __shfl_down_sync(0xFFFFFFFFu, v3, 8);
    v0 += __shfl_down_sync(0xFFFFFFFFu, v0, 4);
    v1 += __shfl_down_sync(0xFFFFFFFFu, v1, 4);
    v2 += __shfl_down_sync(0xFFFFFFFFu, v2, 4);
    v3 += __shfl_down_sync(0xFFFFFFFFu, v3, 4);
    v0 += __shfl_down_sync(0xFFFFFFFFu, v0, 2);
    v1 += __shfl_down_sync(0xFFFFFFFFu, v1, 2);
    v2 += __shfl_down_sync(0xFFFFFFFFu, v2, 2);
    v3 += __shfl_down_sync(0xFFFFFFFFu, v3, 2);
    v0 += __shfl_down_sync(0xFFFFFFFFu, v0, 1);
    v1 += __shfl_down_sync(0xFFFFFFFFu, v1, 1);
    v2 += __shfl_down_sync(0xFFFFFFFFu, v2, 1);
    v3 += __shfl_down_sync(0xFFFFFFFFu, v3, 1);
    if (lane == 0) {
        v0 *= s_inv_pi_sum[0];
        v1 *= s_inv_pi_sum[1];
        v2 *= s_inv_pi_sum[2];
        v3 *= s_inv_pi_sum[3];
    }
    pn0 = __shfl_sync(0xFFFFFFFFu, v0, 0);
    pn1 = __shfl_sync(0xFFFFFFFFu, v1, 0);
    pn2 = __shfl_sync(0xFFFFFFFFu, v2, 0);
    pn3 = __shfl_sync(0xFFFFFFFFu, v3, 0);
}
#endif
"""

    kernel = r"""
extern "C" __global__ void __launch_bounds__(BLOCK_THREADS, MIN_BLOCKS_PER_SM) v5_rollout_chunk(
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
    int live_a1_use_t0,
    EVO_WORLD_KERNEL_PARAMS_DECL,
    const float* __restrict__ g_lam_pre,
    const float* __restrict__ g_plast_w,
    const int* __restrict__ g_node_type,
    const float* __restrict__ g_inv_pi_sum,
    const float* __restrict__ n_dyn4,
    const float* __restrict__ n_film4,
    const float* __restrict__ pi_nuc4,
#if REG_MODE == 1
    int* __restrict__ nb_pk,
    const int* __restrict__ cand32_pk,
    float* __restrict__ g_W,
    float* __restrict__ g_e,
#elif REG_MODE == 2
    int* __restrict__ nb_pk_t,
    const int* __restrict__ cand32_pk,
    float* __restrict__ g_W,
    float* __restrict__ g_e,
#else
    int* __restrict__ nb_pk_t,
    const int* __restrict__ cand32_pk,
    float* __restrict__ g_W_t,
    float* __restrict__ g_e_t,
#endif
    float* __restrict__ g_h,
    float* __restrict__ g_u,
    float* __restrict__ g_p_src,
    const float* __restrict__ shuf_intero_ext,
    const unsigned char* __restrict__ g_lesion,
    float* __restrict__ rec_rew,
    float* __restrict__ rec_intero,
    float* __restrict__ rec_g0,
    float* __restrict__ rec_g1,
    float* __restrict__ rec_pnuc,
    float* __restrict__ traj_buf,
    unsigned long long* __restrict__ g_live_acc,
    unsigned char* __restrict__ g_live_ever,
    int* __restrict__ g_live_a1_cnt,
    float* __restrict__ g_mot_max_abs,
    int* __restrict__ g_rew_tick
) {
    int b = (int)blockIdx.x;
    if (b >= B || t_start >= t_end) return;
    int tid = (int)threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    __shared__ float s_h[2][N_SRC];
#if ACT_MODE == ACT_LIF
    __shared__ float s_p[2][N_SRC];
#endif
#if PLASTIC
    __shared__ float s_plast[2][PLAST_DIM];
    __shared__ float s_warp_semi[NUM_MID_WARPS][4];
    __shared__ float s_inv_pi_sum[4];
    __shared__ float s_glob_p[G_GLOB];
#endif
    __shared__ PondSmem s_pond;
    __shared__ float s_xraw[P_DIM];
#if !NO_ABL
    __shared__ unsigned int s_live_acc[8];
#endif

#if PLASTIC
    if (tid < 2 * PLAST_DIM) {
        int c = (tid < PLAST_DIM) ? 0 : 1;
        int k = (tid < PLAST_DIM) ? tid : (tid - PLAST_DIM);
        s_plast[c][k] = __ldg(&g_plast_w[((size_t)b * 2u + (size_t)c) * (size_t)PLAST_DIM + (size_t)k]);
    }
    if (tid < 4) {
        s_inv_pi_sum[tid] = __ldg(&g_inv_pi_sum[(size_t)b * 4u + (size_t)tid]);
    }
#endif
#if !NO_ABL
    if (tid < 8) {
        s_live_acc[tid] = 0u;
    }
#endif

    if (tid == POND_TID) {
        evo_world_init_smem(b, B_pond, s_pond, g_mot_max_abs, EVO_WORLD_KERNEL_ARGS_PASS);
#if ACT_MODE == ACT_LIF
        float lp = __ldg(&g_lam_pre[b]);
        s_pond.lam_pre = lp;
        s_pond.om_lam_pre = 1.0f - lp;
#endif
    }

#if REG_MODE >= 1
  #if ACT_MODE == ACT_LIF
    if (tid >= POND_TID) {
        int pond_lane = tid - POND_TID;
        if (pond_lane < P_DIM) {
            s_p[1][pond_lane] = g_p_src[(size_t)b * (size_t)N_SRC + (size_t)pond_lane];
        }
    }
  #endif
    if (tid >= POND_TID) {
        int pond_lane = tid - POND_TID;
        __syncwarp(0xFFFFFFFFu);
  #if ACT_MODE == ACT_LIF
        evo_world_write_obs_warp(
            pond_lane, b, t_start, flags, shuf_B, shuf_t_base, shuf_T,
            shuf_intero_ext, s_pond, s_xraw, s_h[0], s_p[0], s_p[1]
        );
  #else
        evo_world_write_obs_warp(
            pond_lane, b, t_start, flags, shuf_B, shuf_t_base, shuf_T,
            shuf_intero_ext, s_pond, s_xraw, s_h[0], nullptr, nullptr
        );
  #endif
    }
#else
    if (tid < 32) {
  #if ACT_MODE == ACT_LIF
        if (tid < P_DIM) {
            s_p[1][tid] = g_p_src[(size_t)b * (size_t)N_SRC + (size_t)tid];
        }
  #endif
        __syncwarp(0xFFFFFFFFu);
  #if ACT_MODE == ACT_LIF
        evo_world_write_obs_warp(
            tid, b, t_start, flags, shuf_B, shuf_t_base, shuf_T,
            shuf_intero_ext, s_pond, s_xraw, s_h[0], s_p[0], s_p[1]
        );
  #else
        evo_world_write_obs_warp(
            tid, b, t_start, flags, shuf_B, shuf_t_base, shuf_T,
            shuf_intero_ext, s_pond, s_xraw, s_h[0], nullptr, nullptr
        );
  #endif
    }
#endif

#if !NO_ABL
    int wp_init = (B_pond == B) ? b : (b % B_pond);
    bool zero_h_start = (t_start == 0) && evo_world_zero_h_at_start(wp_init, flags, EVO_WORLD_KERNEL_ARGS_PASS);
#endif
#if REG_MODE >= 1
    if (tid < N_TIS) {
        int j = tid;
        float hv = g_h[b * N_TIS + j];
  #if ACT_MODE == ACT_LIF
        float pv = g_p_src[(size_t)b * (size_t)N_SRC + (size_t)(P_DIM + j)];
  #endif
  #if !NO_ABL
        bool les_j = (j < N_MID) && (g_lesion != nullptr) && (__ldg(&g_lesion[b * N_MID + j]) != 0u);
        if (les_j || (zero_h_start && (j < N_MID || j >= N_MID + A_PORTS))) {
            hv = 0.0f;
    #if ACT_MODE == ACT_LIF
            pv = 0.0f;
    #endif
        }
  #endif
        s_h[0][P_DIM + j] = hv;
  #if ACT_MODE == ACT_LIF
        s_p[0][P_DIM + j] = pv;
  #endif
    }
#else
    for (int j = tid; j < N_TIS; j += BLOCK_THREADS) {
        float hv = g_h[b * N_TIS + j];
  #if ACT_MODE == ACT_LIF
        float pv = g_p_src[(size_t)b * (size_t)N_SRC + (size_t)(P_DIM + j)];
  #endif
  #if !NO_ABL
        bool les_j = (j < N_MID) && (g_lesion != nullptr) && (__ldg(&g_lesion[b * N_MID + j]) != 0u);
        if (les_j || (zero_h_start && (j < N_MID || j >= N_MID + A_PORTS))) {
            hv = 0.0f;
    #if ACT_MODE == ACT_LIF
            pv = 0.0f;
    #endif
        }
  #endif
        s_h[0][P_DIM + j] = hv;
  #if ACT_MODE == ACT_LIF
        s_p[0][P_DIM + j] = pv;
  #endif
    }
#endif
    __syncthreads();

    int buf = 0;
    const float4* n_dyn4_f4 = reinterpret_cast<const float4*>(n_dyn4);
    const float4* n_film4_f4 = reinterpret_cast<const float4*>(n_film4);
    const float4* pi_nuc4_f4 = reinterpret_cast<const float4*>(pi_nuc4);

#if REG_MODE >= 1
    if (tid < POND_TID) {
        bool active = (tid < N_TIS);
        int bj = b * N_TIS + tid;
        float u_reg = active ? g_u[bj] : 0.0f;
        float decay_u_j = 1.0f;
        float s_W_j = 1.0f;
        unsigned int node_flags = 0u;
        if (active) {
            float4 d4 = __ldg(&n_dyn4_f4[bj]);
            decay_u_j = 1.0f - d4.x;
            s_W_j = d4.y;
  #if PLASTIC
            if ((__ldg(&g_node_type[bj]) & 1) != 0) node_flags |= 1u;
  #endif
  #if !NO_ABL
            bool les_t = (tid < N_MID) && (g_lesion != nullptr) && (__ldg(&g_lesion[b * N_MID + tid]) != 0u);
            if (les_t) {
                node_flags |= 2u;
                u_reg = 0.0f;
            } else if (zero_h_start && (tid < N_MID || tid >= N_MID + A_PORTS)) {
                u_reg = 0.0f;
            }
  #endif
        }

        float w[K_IN];
  #if PLASTIC
        float e[K_IN];
  #endif
  #if REG_MODE == 1
        unsigned int pk6[K_IN / 2];
    #if REWIRE_MODE
        unsigned int occ_mask = 0u;
    #endif
  #else
    #if REWIRE_MODE
        unsigned int occ_mask = 0u;
    #endif
  #endif

        if (active) {
            int base_e = bj * K_IN;
            #pragma unroll
            for (int r = 0; r < K_IN; ++r) {
                w[r] = g_W[base_e + r];
  #if PLASTIC
                e[r] = g_e[base_e + r];
  #endif
            }
  #if REG_MODE == 1
            #pragma unroll
            for (int p = 0; p < K_IN / 2; ++p) {
                unsigned int pk0 = (unsigned int)__ldg(&nb_pk[base_e + 2 * p]);
                unsigned int pk1 = (unsigned int)__ldg(&nb_pk[base_e + 2 * p + 1]);
                unsigned int s0 = pk0 & 0x3FFu;
                unsigned int c0 = (pk0 >> 12) & 0x1Fu;
                unsigned int k0 = (pk0 >> 18) & 0x1u;
                unsigned int s1 = pk1 & 0x3FFu;
                unsigned int c1 = (pk1 >> 12) & 0x1Fu;
                unsigned int k1 = (pk1 >> 18) & 0x1u;
    #if REWIRE_MODE
                occ_mask |= (1u << c0) | (1u << c1);
    #endif
                pk6[p] = (s0 | (c0 << 10) | (k0 << 15)) | ((s1 | (c1 << 10) | (k1 << 15)) << 16);
            }
  #else
    #if REWIRE_MODE
            int b_tbase_init = b * K_IN * N_TIS + tid;
            #pragma unroll
            for (int r = 0; r < K_IN; ++r) {
                unsigned int pk = (unsigned int)__ldg(&nb_pk_t[b_tbase_init + r * N_TIS]);
                occ_mask |= (1u << ((pk >> 12) & 0x1Fu));
            }
    #endif
  #endif
        } else {
            #pragma unroll
            for (int r = 0; r < K_IN; ++r) {
                w[r] = 0.0f;
  #if PLASTIC
                e[r] = 0.0f;
  #endif
            }
  #if REG_MODE == 1
            #pragma unroll
            for (int p = 0; p < K_IN / 2; ++p) pk6[p] = 0u;
  #endif
        }

        #pragma unroll 1
        for (int t = t_start; t < t_end; ++t) {
            int nxt = buf ^ 1;
            const float* s_h_cur = s_h[buf];
  #if ACT_MODE == ACT_LIF
            const float* s_p_cur = s_p[buf];
  #endif
  #if !NO_ABL
            float rho_reg = 0.0f;
  #endif
  #if PLASTIC
            float semi0 = 0.0f, semi1 = 0.0f, semi2 = 0.0f, semi3 = 0.0f;
  #endif

            // Phase A: Forward RC + activation + semi-local warp reduction
            if (active) {
  #if !NO_ABL
                if ((node_flags & 2u) != 0u) {
                    u_reg = 0.0f;
                    s_h[nxt][P_DIM + tid] = 0.0f;
    #if ACT_MODE == ACT_LIF
                    s_p[nxt][P_DIM + tid] = 0.0f;
    #endif
    #if PLASTIC
                    #pragma unroll
                    for (int r = 0; r < K_IN; ++r) e[r] = 0.0f;
                    if (tid >= N_MID + A_PORTS) {
                        s_glob_p[tid - (N_MID + A_PORTS)] = 0.0f;
                    }
    #endif
                } else
  #endif
                {
  #if ACT_MODE == ACT_LIF
                    float p_prev_j = s_p_cur[P_DIM + tid];
  #endif
  #if REG_MODE == 2
                    int b_tbase = b * K_IN * N_TIS + tid;
  #endif
                    float z_pos = 0.0f;
                    float z_inh = 0.0f;
                    #pragma unroll
                    for (int r = 0; r < K_IN; ++r) {
  #if REG_MODE == 1
                        unsigned int h16 = (r & 1) ? (pk6[r >> 1] >> 16) : (pk6[r >> 1] & 0xFFFFu);
                        int src = (int)(h16 & 0x3FFu);
                        float m_wh = w[r] * s_h_cur[src];
                        if ((h16 & 0x8000u) != 0u) {
                            z_inh += m_wh;
                        } else {
                            z_pos += m_wh;
                        }
  #else
                        unsigned int pk = (unsigned int)__ldg(&nb_pk_t[b_tbase + r * N_TIS]);
                        int src = (int)(pk & 0xFFFu);
                        float m_wh = w[r] * s_h_cur[src];
                        if ((pk & (1u << 18)) != 0u) {
                            z_inh += m_wh;
                        } else {
                            z_pos += m_wh;
                        }
  #endif
                    }
  #if NO_ABL
                    float z_drv = s_W_j * (z_pos - z_inh);
  #else
                    float z_drv = s_W_j * (((flags & ABL_INHIB) == 0) ? (z_pos - z_inh) : z_pos);
  #endif

                    float u_pre = decay_u_j * u_reg + z_drv;
                    float u_next;
                    float h_next;
                    float p_next;
  #if ACT_MODE == ACT_BITANH
                    u_next = u_pre;
                    h_next = tanhf(u_next);
                    p_next = h_next;
  #elif ACT_MODE == ACT_POSTANH
                    u_next = u_pre;
                    h_next = (u_next > 0.0f) ? tanhf(u_next) : 0.0f;
                    p_next = h_next;
  #else
                    h_next = (u_pre > 1.0f) ? 1.0f : 0.0f;
                    u_next = (h_next > 0.5f) ? 0.0f : u_pre;
                    p_next = s_pond.om_lam_pre * p_prev_j + s_pond.lam_pre * h_next;
                    s_p[nxt][P_DIM + tid] = p_next;
  #endif
                    u_reg = u_next;
                    s_h[nxt][P_DIM + tid] = h_next;
  #if !NO_ABL
                    rho_reg = h_next;
  #endif
  #if PLASTIC
                    if (tid < N_MID) {
                        float4 pi4 = __ldg(&pi_nuc4_f4[bj]);
                        semi0 = pi4.x * p_next;
                        semi1 = pi4.y * p_next;
                        semi2 = pi4.z * p_next;
                        semi3 = pi4.w * p_next;
                    } else if (tid >= N_MID + A_PORTS) {
                        s_glob_p[tid - (N_MID + A_PORTS)] = p_next;
                    }
  #endif
                }
            }

  #if PLASTIC
            if (warp_id < NUM_MID_WARPS) {
                semi0 += __shfl_down_sync(0xFFFFFFFFu, semi0, 16);
                semi1 += __shfl_down_sync(0xFFFFFFFFu, semi1, 16);
                semi2 += __shfl_down_sync(0xFFFFFFFFu, semi2, 16);
                semi3 += __shfl_down_sync(0xFFFFFFFFu, semi3, 16);
                semi0 += __shfl_down_sync(0xFFFFFFFFu, semi0, 8);
                semi1 += __shfl_down_sync(0xFFFFFFFFu, semi1, 8);
                semi2 += __shfl_down_sync(0xFFFFFFFFu, semi2, 8);
                semi3 += __shfl_down_sync(0xFFFFFFFFu, semi3, 8);
                semi0 += __shfl_down_sync(0xFFFFFFFFu, semi0, 4);
                semi1 += __shfl_down_sync(0xFFFFFFFFu, semi1, 4);
                semi2 += __shfl_down_sync(0xFFFFFFFFu, semi2, 4);
                semi3 += __shfl_down_sync(0xFFFFFFFFu, semi3, 4);
                semi0 += __shfl_down_sync(0xFFFFFFFFu, semi0, 2);
                semi1 += __shfl_down_sync(0xFFFFFFFFu, semi1, 2);
                semi2 += __shfl_down_sync(0xFFFFFFFFu, semi2, 2);
                semi3 += __shfl_down_sync(0xFFFFFFFFu, semi3, 2);
                semi0 += __shfl_down_sync(0xFFFFFFFFu, semi0, 1);
                semi1 += __shfl_down_sync(0xFFFFFFFFu, semi1, 1);
                semi2 += __shfl_down_sync(0xFFFFFFFFu, semi2, 1);
                semi3 += __shfl_down_sync(0xFFFFFFFFu, semi3, 1);
                if (lane == 0) {
                    s_warp_semi[warp_id][0] = semi0;
                    s_warp_semi[warp_id][1] = semi1;
                    s_warp_semi[warp_id][2] = semi2;
                    s_warp_semi[warp_id][3] = semi3;
                }
            }
  #endif

  #if !NO_ABL
            if (g_live_acc != nullptr) {
                bool is_mid_live = (tid < N_MID);
                float hm = is_mid_live ? rho_reg : 0.0f;
                float hma = fabsf(hm);
                if (is_mid_live) {
                    if (hma > 1e-4f) g_live_ever[b * N_MID + tid] = 1u;
                    if ((live_a1_use_t0 || t >= 1) && (hm > 0.99f)) {
                        g_live_a1_cnt[b * N_MID + tid] += 1;
                    }
                }
                unsigned int fm = __ballot_sync(0xFFFFFFFFu, is_mid_live && (hma > 1e-3f));
                unsigned int sm = __ballot_sync(0xFFFFFFFFu, is_mid_live && (hma > 0.95f));
                int nn_l = 0;
                int ap_l = 0;
                if (is_mid_live && (hma > 1e-3f)) {
                    bool post_neg = (hm < -1e-3f);
    #if REG_MODE == 2
                    int b_tbase_l = b * K_IN * N_TIS + tid;
    #endif
                    #pragma unroll
                    for (int r = 0; r < K_IN; ++r) {
    #if REG_MODE == 1
                        int src = (r & 1) ? (int)((pk6[r >> 1] >> 16) & 0x3FFu) : (int)(pk6[r >> 1] & 0x3FFu);
    #else
                        unsigned int pk = (unsigned int)__ldg(&nb_pk_t[b_tbase_l + r * N_TIS]);
                        int src = (int)(pk & 0xFFFu);
    #endif
                        float h_pre = s_h_cur[src];
                        if (fabsf(h_pre) > 1e-3f) {
                            ++ap_l;
                            if (post_neg && (h_pre < -1e-3f)) ++nn_l;
                        }
                    }
                }
                nn_l += __shfl_xor_sync(0xFFFFFFFFu, nn_l, 16);
                nn_l += __shfl_xor_sync(0xFFFFFFFFu, nn_l, 8);
                nn_l += __shfl_xor_sync(0xFFFFFFFFu, nn_l, 4);
                nn_l += __shfl_xor_sync(0xFFFFFFFFu, nn_l, 2);
                nn_l += __shfl_xor_sync(0xFFFFFFFFu, nn_l, 1);
                ap_l += __shfl_xor_sync(0xFFFFFFFFu, ap_l, 16);
                ap_l += __shfl_xor_sync(0xFFFFFFFFu, ap_l, 8);
                ap_l += __shfl_xor_sync(0xFFFFFFFFu, ap_l, 4);
                ap_l += __shfl_xor_sync(0xFFFFFFFFu, ap_l, 2);
                ap_l += __shfl_xor_sync(0xFFFFFFFFu, ap_l, 1);
                if (lane == 0) {
                    atomicAdd(&s_live_acc[0], (unsigned int)__popc(fm));
                    atomicAdd(&s_live_acc[1], (unsigned int)__popc(sm));
                    atomicAdd(&s_live_acc[2], (unsigned int)nn_l);
                    atomicAdd(&s_live_acc[3], (unsigned int)ap_l);
                }
            }
  #endif

            // Sync #1: Commit s_h[nxt], s_p[nxt], s_warp_semi, s_glob_p
            __syncthreads();

            // Phase C (concurrent with World Warp Stage 1 & Stage 2)
  #if PLASTIC
            float pn0, pn1, pn2, pn3;
            v5_reduce_pnuc_warp(lane, s_warp_semi, s_inv_pi_sum, pn0, pn1, pn2, pn3);
            float g0 = 0.5f * (s_glob_p[0] + s_glob_p[1]);
            float g1 = 0.5f * (s_glob_p[2] + s_glob_p[3]);
    #if !NO_ABL
            if ((flags & ABL_ZERO_SEMI) != 0) {
                pn0 = 0.0f; pn1 = 0.0f; pn2 = 0.0f; pn3 = 0.0f;
            }
            if ((flags & ABL_ZERO_GLOB) != 0) {
                g0 = 0.0f; g1 = 0.0f;
            }
            if (tid == 0) {
                if (rec_g0 != nullptr) rec_g0[(size_t)b * (size_t)rec_T + (size_t)(t - t_rec_base)] = g0;
                if (rec_g1 != nullptr) rec_g1[(size_t)b * (size_t)rec_T + (size_t)(t - t_rec_base)] = g1;
                if (rec_pnuc != nullptr) {
                    size_t po = ((size_t)b * (size_t)rec_T + (size_t)(t - t_rec_base)) * 4u;
                    rec_pnuc[po + 0u] = pn0;
                    rec_pnuc[po + 1u] = pn1;
                    rec_pnuc[po + 2u] = pn2;
                    rec_pnuc[po + 3u] = pn3;
                }
            }
    #endif
            if (active) {
    #if NO_ABL
                bool do_upd = true;
    #else
                bool do_upd = ((node_flags & 2u) == 0u)
                           && (((tid >= N_MID) && (tid < N_MID + A_PORTS)) || ((flags & ABL_FREEZE_MID_PLAST) == 0));
    #endif
                if (do_upd) {
                    float h_t_val = s_h[nxt][P_DIM + tid];
                    float dh_val = h_t_val - s_h_cur[P_DIM + tid];
                    float4 d4_p = __ldg(&n_dyn4_f4[bj]);
                    float b_fe_j = d4_p.z;
                    float b_fW_j = d4_p.w;
                    float4 pi4 = __ldg(&pi_nuc4_f4[bj]);
                    float m_semi = (pi4.x * pn0 + pi4.y * pn1) + (pi4.z * pn2 + pi4.w * pn3);
                    float4 beta4 = __ldg(&n_film4_f4[bj]);
                    const float* s_pl = s_plast[node_flags & 1u];
                    float pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3;
                    v5_compute_pre_inv(h_t_val, dh_val, m_semi, g0, g1, beta4, s_pl, pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3);

    #if REG_MODE == 2
                    int b_tbase = b * K_IN * N_TIS + tid;
    #endif
                    #pragma unroll
                    for (int r = 0; r < K_IN; ++r) {
    #if REG_MODE == 1
                        unsigned int h16 = (r & 1) ? (pk6[r >> 1] >> 16) : (pk6[r >> 1] & 0xFFFFu);
                        int src = (int)(h16 & 0x3FFu);
                        bool is_inh = (h16 & 0x8000u) != 0u;
    #else
                        unsigned int pk = (unsigned int)__ldg(&nb_pk_t[b_tbase + r * N_TIS]);
                        int src = (int)(pk & 0xFFFu);
                        bool is_inh = (pk & (1u << 18)) != 0u;
    #endif
    #if ACT_MODE == ACT_LIF
                        float pi_raw = s_p_cur[src];
    #else
                        float pi_raw = s_h_cur[src];
    #endif
                        float v0 = is_inh ? -pi_raw : pi_raw;
                        float f0, f1, i0, i1, s0, s1;
    #if REWIRE_MODE
                        float u_rew = 0.0f;
                        v5_eval_4glu_edge(
                            v0, e[r], w[r], b_fe_j, b_fW_j, pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3, s_pl,
                            f0, f1, i0, i1, s0, s1, u_rew
                        );
      #if NO_ABL
                        bool do_rew = (u_rew > 0.0f);
      #else
                        bool do_rew = ((flags & ABL_NO_REWIRE) == 0) && (u_rew > 0.0f);
      #endif
                        if (do_rew) {
      #if REG_MODE == 1
                            unsigned int c_old = (h16 >> 10) & 0x1Fu;
      #else
                            unsigned int c_old = (pk >> 12) & 0x1Fu;
      #endif
                            unsigned int rot = (c_old + 1u) & 31u;
                            unsigned int unocc = ~occ_mask;
                            unsigned int rotated = (rot == 0u) ? unocc : ((unocc >> rot) | (unocc << (32u - rot)));
                            int off = __ffs((int)rotated) - 1;
                            unsigned int c_new = (rot + (unsigned int)off) & 31u;
                            occ_mask = (occ_mask & ~(1u << c_old)) | (1u << c_new);
                            unsigned int cpk = (unsigned int)__ldg(&cand32_pk[(size_t)bj * 32u + (size_t)c_new]);
      #if REG_MODE == 1
                            unsigned int new_h16 = (cpk & 0x3FFu) | (c_new << 10) | (((cpk >> 12) & 0x1u) << 15);
                            if (r & 1) {
                                pk6[r >> 1] = (pk6[r >> 1] & 0x0000FFFFu) | (new_h16 << 16);
                            } else {
                                pk6[r >> 1] = (pk6[r >> 1] & 0xFFFF0000u) | new_h16;
                            }
      #else
                            nb_pk_t[b_tbase + r * N_TIS] = (int)((cpk & 0xFFFu) | (c_new << 12) | (((cpk >> 12) & 0x1u) << 18));
      #endif
                            e[r] = 0.0f;
                            w[r] = 0.0f;
      #if !NO_ABL
                            if (g_rew_tick != nullptr) {
                                g_rew_tick[bj * K_IN + r] = t;
                            }
      #endif
                        } else {
                            float e_new = fminf(1.0f, fmaxf(-1.0f, f0 * e[r] + i0 * s0));
                            float w_new = fminf(1.0f, fmaxf(0.0f, f1 * w[r] + i1 * s1));
                            e[r] = e_new;
                            w[r] = w_new;
                        }
    #else
                        v5_eval_4glu_edge(
                            v0, e[r], w[r], b_fe_j, b_fW_j, pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3, s_pl,
                            f0, f1, i0, i1, s0, s1
                        );
                        e[r] = fminf(1.0f, fmaxf(-1.0f, f0 * e[r] + i0 * s0));
                        w[r] = fminf(1.0f, fmaxf(0.0f, f1 * w[r] + i1 * s1));
    #endif
                        asm volatile("");
                    }
                }
            }
  #endif

  #if !NO_ABL
            if (g_live_acc != nullptr) {
                int rew_c_l = 0;
                int rew_a_l = 0;
                int pos_l = 0;
                int sil_l = 0;
                if (active) {
                    #pragma unroll
                    for (int r = 0; r < K_IN; ++r) {
                        float wr = w[r];
                        if (wr > 0.0f) {
                            ++pos_l;
                        } else {
                            ++sil_l;
                        }
    #if PLASTIC && REWIRE_MODE
                        if (g_rew_tick != nullptr) {
                            int rtk = g_rew_tick[bj * K_IN + r];
                            if (rtk == t) {
                                ++rew_c_l;
                            } else if (rtk >= 0) {
                                if ((t - rtk) <= 200) {
                                    if (wr > 0.0f) {
                                        ++rew_a_l;
                                        g_rew_tick[bj * K_IN + r] = -1;
                                    }
                                } else {
                                    g_rew_tick[bj * K_IN + r] = -1;
                                }
                            }
                        }
    #endif
                    }
                }
                rew_c_l += __shfl_xor_sync(0xFFFFFFFFu, rew_c_l, 16);
                rew_c_l += __shfl_xor_sync(0xFFFFFFFFu, rew_c_l, 8);
                rew_c_l += __shfl_xor_sync(0xFFFFFFFFu, rew_c_l, 4);
                rew_c_l += __shfl_xor_sync(0xFFFFFFFFu, rew_c_l, 2);
                rew_c_l += __shfl_xor_sync(0xFFFFFFFFu, rew_c_l, 1);
                rew_a_l += __shfl_xor_sync(0xFFFFFFFFu, rew_a_l, 16);
                rew_a_l += __shfl_xor_sync(0xFFFFFFFFu, rew_a_l, 8);
                rew_a_l += __shfl_xor_sync(0xFFFFFFFFu, rew_a_l, 4);
                rew_a_l += __shfl_xor_sync(0xFFFFFFFFu, rew_a_l, 2);
                rew_a_l += __shfl_xor_sync(0xFFFFFFFFu, rew_a_l, 1);
                pos_l += __shfl_xor_sync(0xFFFFFFFFu, pos_l, 16);
                pos_l += __shfl_xor_sync(0xFFFFFFFFu, pos_l, 8);
                pos_l += __shfl_xor_sync(0xFFFFFFFFu, pos_l, 4);
                pos_l += __shfl_xor_sync(0xFFFFFFFFu, pos_l, 2);
                pos_l += __shfl_xor_sync(0xFFFFFFFFu, pos_l, 1);
                sil_l += __shfl_xor_sync(0xFFFFFFFFu, sil_l, 16);
                sil_l += __shfl_xor_sync(0xFFFFFFFFu, sil_l, 8);
                sil_l += __shfl_xor_sync(0xFFFFFFFFu, sil_l, 4);
                sil_l += __shfl_xor_sync(0xFFFFFFFFu, sil_l, 2);
                sil_l += __shfl_xor_sync(0xFFFFFFFFu, sil_l, 1);
                if (lane == 0) {
                    atomicAdd(&s_live_acc[4], (unsigned int)rew_c_l);
                    atomicAdd(&s_live_acc[5], (unsigned int)rew_a_l);
                    atomicAdd(&s_live_acc[6], (unsigned int)pos_l);
                    atomicAdd(&s_live_acc[7], (unsigned int)sil_l);
                }
            }
            if (evo_world_zero_h_at_tick(t, flags, s_pond)) {
                if (active && (tid < N_MID || tid >= N_MID + A_PORTS)) {
                    u_reg = 0.0f;
                    s_h[nxt][P_DIM + tid] = 0.0f;
    #if ACT_MODE == ACT_LIF
                    s_p[nxt][P_DIM + tid] = 0.0f;
    #endif
                }
            }
  #endif

            // Sync #2: Wait for World Stage 1 & 2 (sensory(t+1)) + Phase C + zero_h_at_tick
            __syncthreads();
            buf = nxt;
        }

        if (active) {
            g_u[bj] = u_reg;
            g_h[bj] = s_h[buf][P_DIM + tid];
            int base_e = bj * K_IN;
            #pragma unroll
            for (int r = 0; r < K_IN; ++r) {
                g_W[base_e + r] = w[r];
  #if PLASTIC
                g_e[base_e + r] = e[r];
  #endif
            }
  #if REG_MODE == 1 && REWIRE_MODE
            #pragma unroll
            for (int p = 0; p < K_IN / 2; ++p) {
                unsigned int packed = pk6[p];
                unsigned int h0 = packed & 0xFFFFu;
                unsigned int h1 = packed >> 16;
                nb_pk[base_e + 2 * p]     = (int)((h0 & 0x3FFu) | (((h0 >> 10) & 0x1Fu) << 12) | (((h0 >> 15) & 0x1u) << 18));
                nb_pk[base_e + 2 * p + 1] = (int)((h1 & 0x3FFu) | (((h1 >> 10) & 0x1Fu) << 12) | (((h1 >> 15) & 0x1u) << 18));
            }
  #endif
  #if ACT_MODE == ACT_LIF
            g_p_src[(size_t)b * (size_t)N_SRC + (size_t)(P_DIM + tid)] = s_p[buf][P_DIM + tid];
  #else
            if (g_p_src != nullptr) {
                g_p_src[(size_t)b * (size_t)N_SRC + (size_t)(P_DIM + tid)] = s_h[buf][P_DIM + tid];
            }
  #endif
        }
    } else {
        // Dedicated 32-lane Warp-25 (World Stage 1 & Stage 2)
        int pond_lane = tid - POND_TID;
        #pragma unroll 1
        for (int t = t_start; t < t_end; ++t) {
            int nxt = buf ^ 1;
            // Sync #1: Wait for neural Phase A
            __syncthreads();

            evo_world_step_stage1_warp(
                pond_lane, b, t, t_rec_base, rec_T, flags,
                shuf_B, shuf_t_base, shuf_T, shuf_intero_ext, rec_intero,
                s_pond, s_xraw, s_h[nxt]
            );
  #if ACT_MODE == ACT_LIF
            evo_world_step_stage2_warp(
                pond_lane, b, t, t_end, t_rec_base, rec_T, t_traj_first, traj_stride, traj_S,
                flags, shuf_B, shuf_t_base, shuf_T, shuf_intero_ext,
                rec_rew, traj_buf, s_pond, s_xraw, s_h[nxt], s_p[nxt], s_p[buf]
            );
  #else
            evo_world_step_stage2_warp(
                pond_lane, b, t, t_end, t_rec_base, rec_T, t_traj_first, traj_stride, traj_S,
                flags, shuf_B, shuf_t_base, shuf_T, shuf_intero_ext,
                rec_rew, traj_buf, s_pond, s_xraw, s_h[nxt], nullptr, nullptr
            );
  #endif

            // Sync #2: Commit sensory(t+1) alongside neural Phase C
            __syncthreads();
            buf = nxt;
        }

        if (pond_lane == 0) {
  #if ACT_MODE == ACT_LIF
            #pragma unroll
            for (int s = 0; s < P_DIM; ++s) {
                g_p_src[(size_t)b * (size_t)N_SRC + (size_t)s] = s_p[buf][s];
            }
  #else
            if (g_p_src != nullptr) {
                int last_sens_buf = buf ^ 1;
                #pragma unroll
                for (int s = 0; s < P_DIM; ++s) {
                    g_p_src[(size_t)b * (size_t)N_SRC + (size_t)s] = s_h[last_sens_buf][s];
                }
            }
  #endif
        }
    }

#else
    // REG_MODE == 0: Large-brain stride path (3 barriers per tick)
    int b_edge_base = b * K_IN * N_TIS;

  #if !NO_ABL
    #pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
        int j = tid + it * BLOCK_THREADS;
        if (j < N_TIS) {
            bool les_j = (j < N_MID) && (g_lesion != nullptr) && (__ldg(&g_lesion[b * N_MID + j]) != 0u);
            if (les_j || (zero_h_start && (j < N_MID || j >= N_MID + A_PORTS))) {
                g_u[b * N_TIS + j] = 0.0f;
            }
        }
    }
  #endif

    #pragma unroll 1
    for (int t = t_start; t < t_end; ++t) {
        int nxt = buf ^ 1;
        const float* s_h_cur = s_h[buf];
  #if ACT_MODE == ACT_LIF
        const float* s_p_cur = s_p[buf];
  #endif

        // Phase A
        #pragma unroll
        for (int it = 0; it < MAX_ITERS; ++it) {
            int j = tid + it * BLOCK_THREADS;
  #if PLASTIC
            float semi0 = 0.0f, semi1 = 0.0f, semi2 = 0.0f, semi3 = 0.0f;
  #endif
            if (j < N_TIS) {
                int bj = b * N_TIS + j;
  #if !NO_ABL
                bool is_les = (j < N_MID) && (g_lesion != nullptr) && (__ldg(&g_lesion[b * N_MID + j]) != 0u);
                if (is_les) {
                    g_u[bj] = 0.0f;
                    s_h[nxt][P_DIM + j] = 0.0f;
    #if ACT_MODE == ACT_LIF
                    s_p[nxt][P_DIM + j] = 0.0f;
    #endif
    #if PLASTIC
                    #pragma unroll
                    for (int r = 0; r < K_IN; ++r) {
                        g_e_t[b_edge_base + r * N_TIS + j] = 0.0f;
                    }
                    if (j >= N_MID + A_PORTS) {
                        s_glob_p[j - (N_MID + A_PORTS)] = 0.0f;
                    }
    #endif
                } else
  #endif
                {
  #if ACT_MODE == ACT_LIF
                    float p_prev_j = s_p_cur[P_DIM + j];
  #endif
                    float z_pos = 0.0f;
                    float z_inh = 0.0f;
                    #pragma unroll
                    for (int r = 0; r < K_IN; ++r) {
                        int eo = b_edge_base + r * N_TIS + j;
                        unsigned int pk = (unsigned int)__ldg(&nb_pk_t[eo]);
                        int src = (int)(pk & 0xFFFu);
                        float m_wh = g_W_t[eo] * s_h_cur[src];
                        if ((pk & (1u << 18)) != 0u) {
                            z_inh += m_wh;
                        } else {
                            z_pos += m_wh;
                        }
                    }
                    float4 d4 = __ldg(&n_dyn4_f4[bj]);
  #if NO_ABL
                    float z_drv = d4.y * (z_pos - z_inh);
  #else
                    float z_drv = d4.y * (((flags & ABL_INHIB) == 0) ? (z_pos - z_inh) : z_pos);
  #endif
                    float u_pre = (1.0f - d4.x) * g_u[bj] + z_drv;
                    float u_next;
                    float h_next;
                    float p_next;
  #if ACT_MODE == ACT_BITANH
                    u_next = u_pre;
                    h_next = tanhf(u_next);
                    p_next = h_next;
  #elif ACT_MODE == ACT_POSTANH
                    u_next = u_pre;
                    h_next = (u_next > 0.0f) ? tanhf(u_next) : 0.0f;
                    p_next = h_next;
  #else
                    h_next = (u_pre > 1.0f) ? 1.0f : 0.0f;
                    u_next = (h_next > 0.5f) ? 0.0f : u_pre;
                    p_next = s_pond.om_lam_pre * p_prev_j + s_pond.lam_pre * h_next;
                    s_p[nxt][P_DIM + j] = p_next;
  #endif
                    g_u[bj] = u_next;
                    s_h[nxt][P_DIM + j] = h_next;
  #if PLASTIC
                    if (j < N_MID) {
                        float4 pi4 = __ldg(&pi_nuc4_f4[bj]);
                        semi0 = pi4.x * p_next;
                        semi1 = pi4.y * p_next;
                        semi2 = pi4.z * p_next;
                        semi3 = pi4.w * p_next;
                    } else if (j >= N_MID + A_PORTS) {
                        s_glob_p[j - (N_MID + A_PORTS)] = p_next;
                    }
  #endif
                }
            }
  #if PLASTIC
            int chunk_idx = j >> 5;
            if ((j - lane) < N_MID && chunk_idx < NUM_MID_WARPS) {
                semi0 += __shfl_down_sync(0xFFFFFFFFu, semi0, 16);
                semi1 += __shfl_down_sync(0xFFFFFFFFu, semi1, 16);
                semi2 += __shfl_down_sync(0xFFFFFFFFu, semi2, 16);
                semi3 += __shfl_down_sync(0xFFFFFFFFu, semi3, 16);
                semi0 += __shfl_down_sync(0xFFFFFFFFu, semi0, 8);
                semi1 += __shfl_down_sync(0xFFFFFFFFu, semi1, 8);
                semi2 += __shfl_down_sync(0xFFFFFFFFu, semi2, 8);
                semi3 += __shfl_down_sync(0xFFFFFFFFu, semi3, 8);
                semi0 += __shfl_down_sync(0xFFFFFFFFu, semi0, 4);
                semi1 += __shfl_down_sync(0xFFFFFFFFu, semi1, 4);
                semi2 += __shfl_down_sync(0xFFFFFFFFu, semi2, 4);
                semi3 += __shfl_down_sync(0xFFFFFFFFu, semi3, 4);
                semi0 += __shfl_down_sync(0xFFFFFFFFu, semi0, 2);
                semi1 += __shfl_down_sync(0xFFFFFFFFu, semi1, 2);
                semi2 += __shfl_down_sync(0xFFFFFFFFu, semi2, 2);
                semi3 += __shfl_down_sync(0xFFFFFFFFu, semi3, 2);
                semi0 += __shfl_down_sync(0xFFFFFFFFu, semi0, 1);
                semi1 += __shfl_down_sync(0xFFFFFFFFu, semi1, 1);
                semi2 += __shfl_down_sync(0xFFFFFFFFu, semi2, 1);
                semi3 += __shfl_down_sync(0xFFFFFFFFu, semi3, 1);
                if (lane == 0) {
                    s_warp_semi[chunk_idx][0] = semi0;
                    s_warp_semi[chunk_idx][1] = semi1;
                    s_warp_semi[chunk_idx][2] = semi2;
                    s_warp_semi[chunk_idx][3] = semi3;
                }
            }
  #endif
        }

  #if !NO_ABL
        if (g_live_acc != nullptr) {
            #pragma unroll
            for (int it = 0; it < MAX_ITERS; ++it) {
                int j = tid + it * BLOCK_THREADS;
                bool is_mid_live = (j < N_MID);
                float hm = is_mid_live ? s_h[nxt][P_DIM + j] : 0.0f;
                float hma = fabsf(hm);
                if (is_mid_live) {
                    if (hma > 1e-4f) g_live_ever[b * N_MID + j] = 1u;
                    if ((live_a1_use_t0 || t >= 1) && (hm > 0.99f)) {
                        g_live_a1_cnt[b * N_MID + j] += 1;
                    }
                }
                unsigned int fm = __ballot_sync(0xFFFFFFFFu, is_mid_live && (hma > 1e-3f));
                unsigned int sm = __ballot_sync(0xFFFFFFFFu, is_mid_live && (hma > 0.95f));
                int nn_l = 0;
                int ap_l = 0;
                if (is_mid_live && (hma > 1e-3f)) {
                    bool post_neg = (hm < -1e-3f);
                    #pragma unroll
                    for (int r = 0; r < K_IN; ++r) {
                        int eo = b_edge_base + r * N_TIS + j;
                        unsigned int pk = (unsigned int)__ldg(&nb_pk_t[eo]);
                        int src = (int)(pk & 0xFFFu);
                        float h_pre = s_h_cur[src];
                        if (fabsf(h_pre) > 1e-3f) {
                            ++ap_l;
                            if (post_neg && (h_pre < -1e-3f)) ++nn_l;
                        }
                    }
                }
                nn_l += __shfl_xor_sync(0xFFFFFFFFu, nn_l, 16);
                nn_l += __shfl_xor_sync(0xFFFFFFFFu, nn_l, 8);
                nn_l += __shfl_xor_sync(0xFFFFFFFFu, nn_l, 4);
                nn_l += __shfl_xor_sync(0xFFFFFFFFu, nn_l, 2);
                nn_l += __shfl_xor_sync(0xFFFFFFFFu, nn_l, 1);
                ap_l += __shfl_xor_sync(0xFFFFFFFFu, ap_l, 16);
                ap_l += __shfl_xor_sync(0xFFFFFFFFu, ap_l, 8);
                ap_l += __shfl_xor_sync(0xFFFFFFFFu, ap_l, 4);
                ap_l += __shfl_xor_sync(0xFFFFFFFFu, ap_l, 2);
                ap_l += __shfl_xor_sync(0xFFFFFFFFu, ap_l, 1);
                if (lane == 0) {
                    atomicAdd(&s_live_acc[0], (unsigned int)__popc(fm));
                    atomicAdd(&s_live_acc[1], (unsigned int)__popc(sm));
                    atomicAdd(&s_live_acc[2], (unsigned int)nn_l);
                    atomicAdd(&s_live_acc[3], (unsigned int)ap_l);
                }
            }
        }
  #endif

        // Sync #1
        __syncthreads();

        // Phase B: Warp 0 runs World Stage 1 & Stage 2
        if (warp_id == 0) {
            evo_world_step_stage1_warp(
                lane, b, t, t_rec_base, rec_T, flags,
                shuf_B, shuf_t_base, shuf_T, shuf_intero_ext, rec_intero,
                s_pond, s_xraw, s_h[nxt]
            );
  #if ACT_MODE == ACT_LIF
            evo_world_step_stage2_warp(
                lane, b, t, t_end, t_rec_base, rec_T, t_traj_first, traj_stride, traj_S,
                flags, shuf_B, shuf_t_base, shuf_T, shuf_intero_ext,
                rec_rew, traj_buf, s_pond, s_xraw, s_h[nxt], s_p[nxt], s_p[buf]
            );
  #else
            evo_world_step_stage2_warp(
                lane, b, t, t_end, t_rec_base, rec_T, t_traj_first, traj_stride, traj_S,
                flags, shuf_B, shuf_t_base, shuf_T, shuf_intero_ext,
                rec_rew, traj_buf, s_pond, s_xraw, s_h[nxt], nullptr, nullptr
            );
  #endif
        }

        // Sync #2
        __syncthreads();

        // Phase C: All warps converged -> p_nuc + 4-GLU + rewire + zero_h_at_tick
  #if PLASTIC
        {
            float pn0, pn1, pn2, pn3;
            v5_reduce_pnuc_warp(lane, s_warp_semi, s_inv_pi_sum, pn0, pn1, pn2, pn3);
            float g0 = 0.5f * (s_glob_p[0] + s_glob_p[1]);
            float g1 = 0.5f * (s_glob_p[2] + s_glob_p[3]);
    #if !NO_ABL
            if ((flags & ABL_ZERO_SEMI) != 0) {
                pn0 = 0.0f; pn1 = 0.0f; pn2 = 0.0f; pn3 = 0.0f;
            }
            if ((flags & ABL_ZERO_GLOB) != 0) {
                g0 = 0.0f; g1 = 0.0f;
            }
            if (tid == 0) {
                if (rec_g0 != nullptr) rec_g0[(size_t)b * (size_t)rec_T + (size_t)(t - t_rec_base)] = g0;
                if (rec_g1 != nullptr) rec_g1[(size_t)b * (size_t)rec_T + (size_t)(t - t_rec_base)] = g1;
                if (rec_pnuc != nullptr) {
                    size_t po = ((size_t)b * (size_t)rec_T + (size_t)(t - t_rec_base)) * 4u;
                    rec_pnuc[po + 0u] = pn0;
                    rec_pnuc[po + 1u] = pn1;
                    rec_pnuc[po + 2u] = pn2;
                    rec_pnuc[po + 3u] = pn3;
                }
            }
    #endif
            #pragma unroll
            for (int it = 0; it < MAX_ITERS; ++it) {
                int j = tid + it * BLOCK_THREADS;
                if (j < N_TIS) {
    #if NO_ABL
                    bool do_upd = true;
    #else
                    bool is_les = (j < N_MID) && (g_lesion != nullptr) && (__ldg(&g_lesion[b * N_MID + j]) != 0u);
                    bool do_upd = (!is_les) && (((j >= N_MID) && (j < N_MID + A_PORTS)) || ((flags & ABL_FREEZE_MID_PLAST) == 0));
    #endif
                    if (do_upd) {
                        int bj = b * N_TIS + j;
                        float h_t_val = s_h[nxt][P_DIM + j];
                        float dh_val = h_t_val - s_h_cur[P_DIM + j];
                        float4 d4 = __ldg(&n_dyn4_f4[bj]);
                        float b_fe_j = d4.z;
                        float b_fW_j = d4.w;
                        float4 pi4 = __ldg(&pi_nuc4_f4[bj]);
                        float m_semi = (pi4.x * pn0 + pi4.y * pn1) + (pi4.z * pn2 + pi4.w * pn3);
                        float4 beta4 = __ldg(&n_film4_f4[bj]);
                        int nt_j = __ldg(&g_node_type[bj]) & 1;
                        const float* s_pl = s_plast[nt_j];
                        float pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3;
                        v5_compute_pre_inv(h_t_val, dh_val, m_semi, g0, g1, beta4, s_pl, pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3);

    #if REWIRE_MODE
                        unsigned int occ_mask = 0u;
                        #pragma unroll
                        for (int rr = 0; rr < K_IN; ++rr) {
                            unsigned int pk_o = (unsigned int)nb_pk_t[b_edge_base + rr * N_TIS + j];
                            occ_mask |= (1u << ((pk_o >> 12) & 0x1Fu));
                        }
    #endif
                        #pragma unroll
                        for (int r = 0; r < K_IN; ++r) {
                            int eo = b_edge_base + r * N_TIS + j;
                            unsigned int pk = (unsigned int)nb_pk_t[eo];
                            int src = (int)(pk & 0xFFFu);
                            bool is_inh = (pk & (1u << 18)) != 0u;
    #if ACT_MODE == ACT_LIF
                            float pi_raw = s_p_cur[src];
    #else
                            float pi_raw = s_h_cur[src];
    #endif
                            float v0 = is_inh ? -pi_raw : pi_raw;
                            float er = g_e_t[eo];
                            float wr = g_W_t[eo];
                            float f0, f1, i0, i1, s0, s1;
    #if REWIRE_MODE
                            float u_rew = 0.0f;
                            v5_eval_4glu_edge(
                                v0, er, wr, b_fe_j, b_fW_j, pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3, s_pl,
                                f0, f1, i0, i1, s0, s1, u_rew
                            );
      #if NO_ABL
                            bool do_rew = (u_rew > 0.0f);
      #else
                            bool do_rew = ((flags & ABL_NO_REWIRE) == 0) && (u_rew > 0.0f);
      #endif
                            if (do_rew) {
                                unsigned int c_old = (pk >> 12) & 0x1Fu;
                                unsigned int rot = (c_old + 1u) & 31u;
                                unsigned int unocc = ~occ_mask;
                                unsigned int rotated = (rot == 0u) ? unocc : ((unocc >> rot) | (unocc << (32u - rot)));
                                int off = __ffs((int)rotated) - 1;
                                unsigned int c_new = (rot + (unsigned int)off) & 31u;
                                occ_mask = (occ_mask & ~(1u << c_old)) | (1u << c_new);
                                unsigned int cpk = (unsigned int)__ldg(&cand32_pk[(size_t)bj * 32u + (size_t)c_new]);
                                nb_pk_t[eo] = (int)((cpk & 0xFFFu) | (c_new << 12) | (((cpk >> 12) & 0x1u) << 18));
                                g_e_t[eo] = 0.0f;
                                g_W_t[eo] = 0.0f;
      #if !NO_ABL
                                if (g_rew_tick != nullptr) {
                                    g_rew_tick[bj * K_IN + r] = t;
                                }
      #endif
                            } else {
                                g_e_t[eo] = fminf(1.0f, fmaxf(-1.0f, f0 * er + i0 * s0));
                                g_W_t[eo] = fminf(1.0f, fmaxf(0.0f, f1 * wr + i1 * s1));
                            }
    #else
                            v5_eval_4glu_edge(
                                v0, er, wr, b_fe_j, b_fW_j, pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3, s_pl,
                                f0, f1, i0, i1, s0, s1
                            );
                            g_e_t[eo] = fminf(1.0f, fmaxf(-1.0f, f0 * er + i0 * s0));
                            g_W_t[eo] = fminf(1.0f, fmaxf(0.0f, f1 * wr + i1 * s1));
    #endif
                            asm volatile("");
                        }
                    }
                }
            }
        }
  #endif

  #if !NO_ABL
        if (g_live_acc != nullptr) {
            #pragma unroll
            for (int it = 0; it < MAX_ITERS; ++it) {
                int j = tid + it * BLOCK_THREADS;
                int rew_c_l = 0;
                int rew_a_l = 0;
                int pos_l = 0;
                int sil_l = 0;
                if (j < N_TIS) {
                    int bj = b * N_TIS + j;
                    #pragma unroll 1
                    for (int r = 0; r < K_IN; ++r) {
                        int eo = b_edge_base + r * N_TIS + j;
                        float wr = g_W_t[eo];
                        if (wr > 0.0f) {
                            ++pos_l;
                        } else {
                            ++sil_l;
                        }
    #if PLASTIC && REWIRE_MODE
                        if (g_rew_tick != nullptr) {
                            int rtk = g_rew_tick[bj * K_IN + r];
                            if (rtk == t) {
                                ++rew_c_l;
                            } else if (rtk >= 0) {
                                if ((t - rtk) <= 200) {
                                    if (wr > 0.0f) {
                                        ++rew_a_l;
                                        g_rew_tick[bj * K_IN + r] = -1;
                                    }
                                } else {
                                    g_rew_tick[bj * K_IN + r] = -1;
                                }
                            }
                        }
    #endif
                    }
                }
                rew_c_l += __shfl_xor_sync(0xFFFFFFFFu, rew_c_l, 16);
                rew_c_l += __shfl_xor_sync(0xFFFFFFFFu, rew_c_l, 8);
                rew_c_l += __shfl_xor_sync(0xFFFFFFFFu, rew_c_l, 4);
                rew_c_l += __shfl_xor_sync(0xFFFFFFFFu, rew_c_l, 2);
                rew_c_l += __shfl_xor_sync(0xFFFFFFFFu, rew_c_l, 1);
                rew_a_l += __shfl_xor_sync(0xFFFFFFFFu, rew_a_l, 16);
                rew_a_l += __shfl_xor_sync(0xFFFFFFFFu, rew_a_l, 8);
                rew_a_l += __shfl_xor_sync(0xFFFFFFFFu, rew_a_l, 4);
                rew_a_l += __shfl_xor_sync(0xFFFFFFFFu, rew_a_l, 2);
                rew_a_l += __shfl_xor_sync(0xFFFFFFFFu, rew_a_l, 1);
                pos_l += __shfl_xor_sync(0xFFFFFFFFu, pos_l, 16);
                pos_l += __shfl_xor_sync(0xFFFFFFFFu, pos_l, 8);
                pos_l += __shfl_xor_sync(0xFFFFFFFFu, pos_l, 4);
                pos_l += __shfl_xor_sync(0xFFFFFFFFu, pos_l, 2);
                pos_l += __shfl_xor_sync(0xFFFFFFFFu, pos_l, 1);
                sil_l += __shfl_xor_sync(0xFFFFFFFFu, sil_l, 16);
                sil_l += __shfl_xor_sync(0xFFFFFFFFu, sil_l, 8);
                sil_l += __shfl_xor_sync(0xFFFFFFFFu, sil_l, 4);
                sil_l += __shfl_xor_sync(0xFFFFFFFFu, sil_l, 2);
                sil_l += __shfl_xor_sync(0xFFFFFFFFu, sil_l, 1);
                if (lane == 0) {
                    atomicAdd(&s_live_acc[4], (unsigned int)rew_c_l);
                    atomicAdd(&s_live_acc[5], (unsigned int)rew_a_l);
                    atomicAdd(&s_live_acc[6], (unsigned int)pos_l);
                    atomicAdd(&s_live_acc[7], (unsigned int)sil_l);
                }
            }
        }
        if (evo_world_zero_h_at_tick(t, flags, s_pond)) {
            #pragma unroll
            for (int it = 0; it < MAX_ITERS; ++it) {
                int j = tid + it * BLOCK_THREADS;
                if (j < N_TIS && (j < N_MID || j >= N_MID + A_PORTS)) {
                    g_u[b * N_TIS + j] = 0.0f;
                    s_h[nxt][P_DIM + j] = 0.0f;
    #if ACT_MODE == ACT_LIF
                    s_p[nxt][P_DIM + j] = 0.0f;
    #endif
                }
            }
        }
  #endif

        // Sync #3
        __syncthreads();
        buf = nxt;
    }

    for (int j = tid; j < N_TIS; j += BLOCK_THREADS) {
        g_h[b * N_TIS + j] = s_h[buf][P_DIM + j];
    }
  #if ACT_MODE == ACT_LIF
    if (tid < P_DIM) {
        g_p_src[(size_t)b * (size_t)N_SRC + (size_t)tid] = s_p[buf][tid];
    }
    for (int j = tid; j < N_TIS; j += BLOCK_THREADS) {
        g_p_src[(size_t)b * (size_t)N_SRC + (size_t)(P_DIM + j)] = s_p[buf][P_DIM + j];
    }
  #else
    if (g_p_src != nullptr) {
        int last_sens_buf = buf ^ 1;
        if (tid < P_DIM) g_p_src[(size_t)b * (size_t)N_SRC + (size_t)tid] = s_h[last_sens_buf][tid];
        for (int j = tid; j < N_TIS; j += BLOCK_THREADS) {
            g_p_src[(size_t)b * (size_t)N_SRC + (size_t)(P_DIM + j)] = s_h[buf][P_DIM + j];
        }
    }
  #endif
#endif

    // Writeback World state, accumulators & live counters
    if (tid == POND_TID) {
        evo_world_flush_smem(b, s_pond, g_mot_max_abs, EVO_WORLD_KERNEL_ARGS_PASS);
#if !NO_ABL
        if (g_live_acc != nullptr) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                g_live_acc[(size_t)b * 8u + (size_t)i] += (unsigned long long)s_live_acc[i];
            }
        }
#endif
    }
}
"""
    return neural_defs + "\n" + world_defines_cu + "\n" + world_helpers_cu + "\n" + neural_helpers + "\n" + kernel


def build_v5_cuda_source(
    *,
    n_mid: int,
    body_mode: int | str = BODY_JELLY,
    act_mode: int | str = ACT_BITANH,
    rewire_mode: bool | int | str = False,
    plastic: bool = True,
    reg_mode: int = 1,
    block_threads: int = 832,
    min_blks_per_sm: int = 1,
    max_iters: int = 1,
    no_abl: bool = False,
    world_id: str = "pond_v5",
) -> str:
    """Backward-compatible wrapper around `build_v5_stitched_cuda_source` for `pond_v5`."""
    return build_v5_stitched_cuda_source(
        world_id=str(world_id),
        body_mode=body_mode,
        act_mode=act_mode,
        rewire_mode=rewire_mode,
        plastic_mode=bool(plastic),
        n_mid=int(n_mid),
        no_abl=bool(no_abl),
        block_threads=int(block_threads),
        min_blks_per_sm=int(min_blks_per_sm),
        reg_mode=int(reg_mode),
        max_iters=int(max_iters),
    )


def build_v51_cuda_source(
    *,
    n_mid: int,
    body_mode: int | str = BODY_FISH,
    act_mode: int | str = ACT_POSTANH,
    rewire_mode: bool | int | str = True,
    plastic: bool = True,
    reg_mode: int = 1,
    block_threads: int = 832,
    min_blks_per_sm: int = 1,
    max_iters: int = 1,
    no_abl: bool = False,
    world_id: str = "pond_homeostat",
) -> str:
    """Backward-compatible alias around `build_v5_stitched_cuda_source` for `pond_homeostat`."""
    return build_v5_stitched_cuda_source(
        world_id=str(world_id),
        body_mode=body_mode,
        act_mode=act_mode,
        rewire_mode=rewire_mode,
        plastic_mode=bool(plastic),
        n_mid=int(n_mid),
        no_abl=bool(no_abl),
        block_threads=int(block_threads),
        min_blks_per_sm=int(min_blks_per_sm),
        reg_mode=int(reg_mode),
        max_iters=int(max_iters),
    )


def build_v52_cuda_source(
    *,
    n_mid: int,
    body_mode: int | str = BODY_FISH,
    act_mode: int | str = ACT_POSTANH,
    rewire_mode: bool | int | str = True,
    plastic: bool = True,
    reg_mode: int = 1,
    block_threads: int = 832,
    min_blks_per_sm: int = 1,
    max_iters: int = 1,
    no_abl: bool = False,
    world_id: str = "pond_satiety",
) -> str:
    """Convenience wrapper around `build_v5_stitched_cuda_source` for `pond_satiety`."""
    return build_v5_stitched_cuda_source(
        world_id=str(world_id),
        body_mode=body_mode,
        act_mode=act_mode,
        rewire_mode=rewire_mode,
        plastic_mode=bool(plastic),
        n_mid=int(n_mid),
        no_abl=bool(no_abl),
        block_threads=int(block_threads),
        min_blks_per_sm=int(min_blks_per_sm),
        reg_mode=int(reg_mode),
        max_iters=int(max_iters),
    )


# ---------------------------------------------------------------------------
# NVRTC Compilation Pool & Hardware Attribute Probes
# ---------------------------------------------------------------------------


def _compile_single_v5_variant(
    *,
    world_id: str,
    n_mid: int,
    body_mode: int,
    act_mode: int,
    rewire_mode: bool,
    plastic: bool,
    reg_mode: int,
    block_threads: int,
    min_blks_per_sm: int,
    max_iters: int,
    no_abl: bool = False,
    device: torch.device,
) -> tuple[ctypes.c_void_p, ctypes.c_void_p, dict[str, Any]]:
    dev_idx = 0 if device.index is None else int(device.index)
    props = torch.cuda.get_device_properties(dev_idx)
    maj, min_ = int(props.major), int(props.minor)
    eff_rw = bool(plastic) and bool(rewire_mode)
    wid = str(world_id).strip()
    src = build_v5_stitched_cuda_source(
        world_id=wid,
        body_mode=body_mode,
        act_mode=act_mode,
        rewire_mode=eff_rw,
        plastic_mode=plastic,
        n_mid=n_mid,
        no_abl=no_abl,
        block_threads=block_threads,
        min_blks_per_sm=min_blks_per_sm,
        reg_mode=reg_mode,
        max_iters=max_iters,
    )
    key = (wid, int(n_mid), int(body_mode), int(act_mode), int(eff_rw), int(plastic), int(no_abl), int(reg_mode), int(block_threads), int(min_blks_per_sm), int(max_iters))
    mod, fn, raw_attrs = _ROLLOUT_POOL.get_or_compile(
        key=key,
        src=src,
        func_name="v5_rollout_chunk",
        prefix=f"v5_{wid}",
        cu_name=f"celltype_v5_{wid}.cu",
        device=device,
    )
    max_thr = int(raw_attrs["max_threads_per_block"])
    blks_sm = get_cuda_occupancy(fn, int(block_threads), 0) if max_thr >= int(block_threads) else 0
    attrs: dict[str, Any] = dict(raw_attrs)
    attrs.update({
        "kernel": "v5_rollout_chunk",
        "world_id": wid,
        "version_tag": _KERNEL_VERSION_TAG,
        "arch": f"sm_{maj}{min_}",
        "n_mid": int(n_mid),
        "n_tis": int(n_mid) + N_OUT,
        "n_src": P_DIM + int(n_mid) + N_OUT,
        "body_mode": int(body_mode),
        "act_mode": int(act_mode),
        "rewire_mode": bool(eff_rw),
        "plastic": bool(plastic),
        "no_abl": bool(no_abl),
        "reg_mode": int(reg_mode),
        "block_threads": int(block_threads),
        "min_blks_per_sm": int(min_blks_per_sm),
        "max_iters": int(max_iters),
        "static_shm_bytes": int(raw_attrs["shared_size_bytes"]),
        "dyn_smem_bytes": 0,
        "shared_bytes": int(raw_attrs["shared_size_bytes"]),
        "active_blks_per_sm": int(blks_sm),
    })
    return mod, fn, attrs


def _get_or_compile_v5_kernel(
    *,
    world_id: str = "pond_v5",
    n_mid: int,
    body_mode: int | str,
    act_mode: int | str,
    rewire_mode: bool | int | str,
    plastic: bool,
    no_abl: bool = False,
    device: torch.device,
) -> tuple[ctypes.c_void_p, ctypes.c_void_p, dict[str, Any]]:
    dev_idx = 0 if device.index is None else int(device.index)
    props = torch.cuda.get_device_properties(dev_idx)
    maj, min_ = int(props.major), int(props.minor)
    wid = str(world_id).strip()
    nm = int(n_mid)
    bm = normalize_body_mode(body_mode)
    am = normalize_act_mode(act_mode)
    pl = bool(plastic)
    rw = bool(pl and normalize_rewire_mode(rewire_mode))
    na = bool(no_abl)

    cache_key = (maj, min_, wid, nm, bm, am, int(rw), int(pl), int(na))
    cached = _SELECTED_KERNEL_CACHE.get(cache_key)
    if cached is not None:
        return cached

    plan = _select_launch_plan(nm)
    last_attrs: dict[str, Any] | None = None
    chosen: tuple[ctypes.c_void_p, ctypes.c_void_p, dict[str, Any]] | None = None

    for bt_try, rm_try, mi_try, mb_try in plan:
        mod, fn, attrs = _compile_single_v5_variant(
            world_id=wid,
            n_mid=nm,
            body_mode=bm,
            act_mode=am,
            rewire_mode=rw,
            plastic=pl,
            reg_mode=rm_try,
            block_threads=bt_try,
            min_blks_per_sm=mb_try,
            max_iters=mi_try,
            no_abl=na,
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
            f"Stitched V5 kernel failed constraints (0 B spill, 0<regs<=255, >=1 blk/SM): {last_attrs}"
        )
    mod, fn, attrs = chosen
    if attrs["local_spill_bytes"] != 0:
        raise RuntimeError(f"Stitched V5 kernel register spill forbidden: {attrs}")
    if not (0 < attrs["num_regs"] <= 255):
        raise RuntimeError(f"Stitched V5 kernel invalid num_regs: {attrs}")
    if attrs["active_blks_per_sm"] < 1:
        raise RuntimeError(f"Stitched V5 kernel zero active blocks/SM: {attrs}")

    _SELECTED_KERNEL_CACHE[cache_key] = (mod, fn, attrs)
    return mod, fn, attrs


def probe_v5_kernel_attrs(
    *,
    world_id: str = "pond_v5",
    n_mid: int = DEFAULT_N_MID,
    body_mode: int | str = BODY_JELLY,
    act_mode: int | str = ACT_BITANH,
    rewire_mode: bool | int | str = True,
    plastic: bool = True,
    no_abl: bool = False,
    gpu_profile: str = "auto",
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Compile (or fetch cached) stitched V5 CUDA rollout kernel and return hardware attributes."""
    enforce_pure_fp32()
    wid = str(world_id).strip()
    bm = normalize_body_mode(body_mode)
    am = normalize_act_mode(act_mode)
    rw = normalize_rewire_mode(rewire_mode)
    dev = torch.device(device)
    _, _, attrs = _get_or_compile_v5_kernel(
        world_id=wid,
        n_mid=int(n_mid),
        body_mode=bm,
        act_mode=am,
        rewire_mode=rw,
        plastic=bool(plastic),
        no_abl=bool(no_abl),
        device=dev,
    )
    out = dict(attrs)
    out["rewire_mode_requested"] = bool(rw)
    out["gpu_profile"] = v5_detect_gpu_profile(gpu_profile)
    return out


def probe_v51_kernel_attrs(
    *,
    n_mid: int = DEFAULT_N_MID,
    act_mode: int | str = ACT_POSTANH,
    rewire_mode: bool | int | str = True,
    plastic: bool = True,
    no_abl: bool = False,
    gpu_profile: str = "auto",
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Backward-compatible probe alias for `pond_homeostat`."""
    return probe_v5_kernel_attrs(
        world_id="pond_homeostat",
        n_mid=n_mid,
        body_mode=BODY_FISH,
        act_mode=act_mode,
        rewire_mode=rewire_mode,
        plastic=plastic,
        no_abl=no_abl,
        gpu_profile=gpu_profile,
        device=device,
    )


def probe_v52_kernel_attrs(
    *,
    n_mid: int = DEFAULT_N_MID,
    act_mode: int | str = ACT_POSTANH,
    rewire_mode: bool | int | str = True,
    plastic: bool = True,
    no_abl: bool = False,
    gpu_profile: str = "auto",
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Convenience probe wrapper for `pond_satiety`."""
    return probe_v5_kernel_attrs(
        world_id="pond_satiety",
        n_mid=n_mid,
        body_mode=BODY_FISH,
        act_mode=act_mode,
        rewire_mode=rewire_mode,
        plastic=plastic,
        no_abl=no_abl,
        gpu_profile=gpu_profile,
        device=device,
    )


def probe_all_v5_kernels(
    *,
    world_id: str = "pond_v5",
    n_mids: tuple[int, ...] = (192, 384, 768, 1152),
    gpu_profile: str = "auto",
    device: torch.device | str = "cuda",
    verbose: bool = True,
) -> dict[str, Any]:
    """Probe stitched kernels + dev_wire across representative variants for `world_id`."""
    enforce_pure_fp32()
    dev = torch.device(device)
    wid = str(world_id).strip()
    world_entry = get_world(wid)
    supported_bodies = [BODY_MAP[b] for b in world_entry.spec.supported_bodies if b in BODY_MAP]

    dw_attrs: dict[str, dict[str, Any]] = {}
    for nm in n_mids:
        a = get_v5_dev_wire_attrs(dev)
        assert a["local_spill_bytes"] == 0, f"dev_wire spill != 0 at n_mid={nm}: {a}"
        assert 0 < a["num_regs"] <= 255
        assert a["active_blks_per_sm"] >= 1
        dw_attrs[f"n{int(nm)}"] = a

    variants: dict[str, dict[str, Any]] = {}
    max_spill = 0
    max_regs = 0
    min_blks = 999

    combos: list[tuple[int, bool, bool]]
    if wid in ("pond_homeostat", "pond_satiety"):
        combos = [
            (am_id, pl, pl)
            for am_id in (ACT_POSTANH, ACT_LIF)
            for pl in (True, False)
        ]
    else:
        combos = [
            (am_id, rw, pl)
            for am_id in (ACT_BITANH, ACT_POSTANH, ACT_LIF)
            for (rw, pl) in ((False, False), (False, True), (True, True))
        ]

    for nm in n_mids:
        for bm_id in supported_bodies:
            for am_id, rw, pl in combos:
                for na in (True, False):
                    b_str = "fish" if bm_id == BODY_FISH else "jelly"
                    a_str = ("bitanh", "postanh", "lif")[am_id]
                    rw_str = "rewire" if rw else ("static" if pl else "noplast")
                    vkey = f"{wid}_n{nm}_{b_str}_{a_str}_{rw_str}_na{int(na)}"
                    at = probe_v5_kernel_attrs(
                        world_id=wid,
                        n_mid=nm,
                        body_mode=bm_id,
                        act_mode=am_id,
                        rewire_mode=rw,
                        plastic=pl,
                        no_abl=na,
                        gpu_profile=gpu_profile,
                        device=dev,
                    )
                    variants[vkey] = at
                    max_spill = max(max_spill, int(at["local_spill_bytes"]))
                    max_regs = max(max_regs, int(at["num_regs"]))
                    min_blks = min(min_blks, int(at["active_blks_per_sm"]))
                    assert at["local_spill_bytes"] == 0, f"Local spill detected in {vkey}: {at}"
                    assert 0 < at["num_regs"] <= 255
                    assert at["active_blks_per_sm"] >= 1
                    if verbose:
                        print(
                            f"  [{vkey:46s}] rm={at['reg_mode']} bt={at['block_threads']:4d} "
                            f"regs={at['num_regs']:3d} spill={at['local_spill_bytes']}B "
                            f"blk/sm={at['active_blks_per_sm']} ({at['image_kind']})",
                            flush=True,
                        )

    return {
        "world_id": wid,
        "all_zero_spill": max_spill == 0,
        "n_rollout_variants": len(variants),
        "max_local_spill_bytes": max_spill,
        "max_num_regs": max_regs,
        "min_active_blks_per_sm": 0 if min_blks == 999 else min_blks,
        "dev_wire_attrs": dw_attrs,
        "rollout_variants": variants,
    }


def compile_all_v51_kernels(
    *,
    n_mids: tuple[int, ...] = V51_N_MIDS,
    gpu_profile: str = "auto",
    device: torch.device | str = "cuda",
    verbose: bool = True,
) -> dict[str, Any]:
    """Compile and return resource reports for all `pond_homeostat` rollout variants + dev_wire."""
    return probe_all_v5_kernels(
        world_id="pond_homeostat",
        n_mids=n_mids,
        gpu_profile=gpu_profile,
        device=device,
        verbose=verbose,
    )


def verify_v51_kernel_resources(
    *,
    n_mids: tuple[int, ...] = V51_N_MIDS,
    gpu_profile: str = "auto",
    device: torch.device | str = "cuda",
    verbose: bool = True,
) -> dict[str, Any]:
    """Assert all `pond_homeostat` rollout kernels + dev_wire kernels have 0 B spill and >=1 blk/SM."""
    rep = compile_all_v51_kernels(n_mids=n_mids, gpu_profile=gpu_profile, device=device, verbose=verbose)
    assert rep["all_zero_spill"], f"Zero-spill gate failed: {rep}"
    rep["passed"] = True
    return rep


def compile_all_v52_kernels(
    *,
    n_mids: tuple[int, ...] = V52_N_MIDS,
    gpu_profile: str = "auto",
    device: torch.device | str = "cuda",
    verbose: bool = True,
) -> dict[str, Any]:
    """Compile and return resource reports for all `pond_satiety` rollout variants + dev_wire."""
    return probe_all_v5_kernels(
        world_id="pond_satiety",
        n_mids=n_mids,
        gpu_profile=gpu_profile,
        device=device,
        verbose=verbose,
    )


def verify_v52_kernel_resources(
    *,
    n_mids: tuple[int, ...] = V52_N_MIDS,
    gpu_profile: str = "auto",
    device: torch.device | str = "cuda",
    verbose: bool = True,
) -> dict[str, Any]:
    """Assert all `pond_satiety` rollout kernels + dev_wire kernels have 0 B spill and >=1 blk/SM."""
    rep = compile_all_v52_kernels(n_mids=n_mids, gpu_profile=gpu_profile, device=device, verbose=verbose)
    assert rep["all_zero_spill"], f"Zero-spill gate failed: {rep}"
    rep["passed"] = True
    return rep


# ---------------------------------------------------------------------------
# Host State Packing, Rollout Launcher & Unified Output Assembly
# ---------------------------------------------------------------------------


def _pack_ablate_flags(
    ablate_map: dict[str, int],
    *,
    flags: int = 0,
    plastic: bool = True,
    omit_sens: bool = False,
    omit_ctx: bool = False,
    omit_satiety: bool = False,
    omit_intero: bool = False,
    no_fog: bool = False,
    zero_h_fog: bool = False,
    zero_h_mid: bool = False,
    omit_body: bool = False,
    freeze_mid_plast: bool = False,
    ablate_inhib: bool = False,
    zero_glob: bool = False,
    zero_semi: bool = False,
    no_rewire: bool = False,
) -> int:
    out = int(flags)
    if (not bool(plastic)) and ("no_plast" in ablate_map):
        out |= int(ablate_map["no_plast"])
    if omit_sens and ("omit_sens" in ablate_map):
        out |= int(ablate_map["omit_sens"])
    if omit_ctx or omit_satiety:
        if "omit_satiety" in ablate_map:
            out |= int(ablate_map["omit_satiety"])
        elif "omit_ctx" in ablate_map:
            out |= int(ablate_map["omit_ctx"])
    if omit_intero and ("omit_intero" in ablate_map):
        out |= int(ablate_map["omit_intero"])
    if no_fog and ("no_fog" in ablate_map):
        out |= int(ablate_map["no_fog"])
    if zero_h_fog and ("zero_h_fog" in ablate_map):
        out |= int(ablate_map["zero_h_fog"])
    if zero_h_mid and ("zero_h_mid" in ablate_map):
        out |= int(ablate_map["zero_h_mid"])
    if omit_body and ("omit_body" in ablate_map):
        out |= int(ablate_map["omit_body"])
    if freeze_mid_plast and ("freeze_mid_plast" in ablate_map):
        out |= int(ablate_map["freeze_mid_plast"])
    if ablate_inhib and ("ablate_inhib" in ablate_map):
        out |= int(ablate_map["ablate_inhib"])
    if zero_glob and ("zero_glob" in ablate_map):
        out |= int(ablate_map["zero_glob"])
    if zero_semi and ("zero_semi" in ablate_map):
        out |= int(ablate_map["zero_semi"])
    if no_rewire and ("no_rewire" in ablate_map):
        out |= int(ablate_map["no_rewire"])
    return out


def _read_pond_state_scalar(
    ps_in: dict[str, Any],
    acc_in: dict[str, Any] | None,
    key: str,
    default: float,
    B: int,
    dev: torch.device,
) -> torch.Tensor:
    if key in ps_in and ps_in[key] is not None:
        return torch.as_tensor(ps_in[key], dtype=torch.float32, device=dev).reshape(B).clone()
    if acc_in is not None and key in acc_in and acc_in[key] is not None:
        return torch.as_tensor(acc_in[key], dtype=torch.float32, device=dev).reshape(B).clone()
    return torch.full((B,), float(default), dtype=torch.float32, device=dev)


def _assemble_v5_output(
    *,
    world_id: str,
    snippet: dict[str, Any],
    B: int,
    nm: int,
    t_done: int,
    run_ticks: int,
    g_pond_pose: torch.Tensor,
    g_pond_blobs: torch.Tensor,
    g_pond_i32: torch.Tensor,
    g_pond_acc: torch.Tensor,
    g_u: torch.Tensor,
    g_h: torch.Tensor,
    g_p_src: torch.Tensor | None,
    W_init_orig: torch.Tensor,
    W_final: torch.Tensor | None,
    e_final: torch.Tensor | None,
    nb_final: torch.Tensor | None,
    rew_last_tick: torch.Tensor | None,
    rec_rew: torch.Tensor | None,
    rec_intero: torch.Tensor | None,
    rec_g0: torch.Tensor | None,
    rec_g1: torch.Tensor | None,
    rec_pnuc: torch.Tensor | None,
    traj_stride: int,
    traj_S: int,
    traj_buf: torch.Tensor | None,
    return_final_state: bool,
    return_live_stats: bool,
    g_live_acc: torch.Tensor | None,
    g_live_ever: torch.Tensor | None,
    g_live_a1_cnt: torch.Tensor | None,
    g_mot_max_abs: torch.Tensor | None,
    dev: torch.device,
) -> dict[str, Any]:
    denom_t = float(max(1, int(t_done)))
    zero_b = torch.zeros((B,), dtype=torch.float32, device=dev)

    def _safe_mean(s: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return torch.where(c > 0.0, s / c.clamp_min(1.0), zero_b)

    acc_keys: tuple[str, ...] = tuple(snippet["acc_keys"])
    acc_col = {k: g_pond_acc[:, idx] for idx, k in enumerate(acc_keys)}
    pose_dim = int(snippet["pose_dim"])
    traj_pack_dim = int(snippet["traj_pack_dim"])

    unpack_fn = snippet.get("unpack_summary_from_acc")
    if callable(unpack_fn):
        out = dict(unpack_fn(g_pond_acc, int(t_done)))
        out["backend"] = "cuda"
    else:
        r_sum = acc_col["r_sum"]
        s0_score = _safe_mean(acc_col["s0_sum"], acc_col["s0_cnt"])
        s1_score = _safe_mean(acc_col["s1_sum"], acc_col["s1_cnt"])
        rev240_score = _safe_mean(acc_col["rev_sum"], acc_col["rev_cnt"])
        food_sum = acc_col["food_sum"]
        pois_sum = acc_col["pois_sum"]
        eff_mean = (acc_col["eff_sum"] / denom_t) if t_done > 0 else zero_b.clone()
        wall_frac = (acc_col["wall_cnt"] / denom_t) if t_done > 0 else zero_b.clone()
        mean_speed = (acc_col["speed_sum"] / denom_t) if t_done > 0 else zero_b.clone()
        mot_sat_frac = (acc_col["mot_sat_cnt"] / (float(A_PORTS) * denom_t)) if t_done > 0 else zero_b.clone()
        j_life = (r_sum / denom_t) if t_done > 0 else zero_b.clone()

        out = {
            "j_life": j_life,
            "s0_score": s0_score,
            "s1_score": s1_score,
            "revisit_240": rev240_score,
            "food_sum": food_sum.clone(),
            "pois_sum": pois_sum.clone(),
            "eff_mean": eff_mean,
            "wall_frac": wall_frac,
            "patches_depleted": acc_col["resp_cnt"].clone(),
            "mean_speed": mean_speed,
            "max_abs_p": acc_col["max_abs_p"].clone(),
            "mot_sat_frac": mot_sat_frac,
            "backend": "cuda",
        }
        if "s2_sum" in acc_col:
            out["s2_score"] = _safe_mean(acc_col["s2_sum"], acc_col["s2_cnt"])
        if "fog_sum" in acc_col:
            out["fog_score"] = _safe_mean(acc_col["fog_sum"], acc_col["fog_cnt"])
        if "clr_sum" in acc_col:
            out["clear_score"] = _safe_mean(acc_col["clr_sum"], acc_col["clr_cnt"])
        if "min_res_sum" in acc_col:
            mean_min_res = (acc_col["min_res_sum"] / denom_t) if t_done > 0 else zero_b.clone()
            mean_res_bal = (acc_col["res_bal_sum"] / denom_t) if t_done > 0 else zero_b.clone()
            nm_den = acc_col["need_match_den"]
            nm_sel = torch.where(nm_den > 1e-8, acc_col["need_match_num"] / nm_den.clamp_min(1e-8), zero_b)
            min_season_score = torch.where(acc_col["s1_cnt"] > 0.0, torch.minimum(s0_score, s1_score), s0_score)
            out.update({
                "J_life": j_life.clone(),
                "r_sum": r_sum.clone(),
                "rev240_score": rev240_score.clone(),
                "min_season_score": min_season_score,
                "mean_min_reserve": mean_min_res,
                "mean_reserve_balance": mean_res_bal,
                "reserve_balance": mean_res_bal.clone(),
                "bloat_total": acc_col["bloat_sum"].clone(),
                "need_switches": acc_col["need_sw_cnt"].clone(),
                "need_match_selectivity": nm_sel,
                "relief_sum": food_sum.clone(),
                "distress_sum": pois_sum.clone(),
                "effort_mean": eff_mean.clone(),
            })

    if rec_rew is not None:
        out["rew_trace"] = rec_rew
    if rec_intero is not None:
        out["intero_trace"] = rec_intero
    if rec_g0 is not None:
        out["g0_trace"] = rec_g0
    if rec_g1 is not None:
        out["g1_trace"] = rec_g1
    if rec_pnuc is not None:
        out["p_nuc_trace"] = rec_pnuc

    if traj_stride > 0:
        if traj_buf is not None and traj_S > 0:
            traj_d: dict[str, torch.Tensor] = {
                "x": traj_buf[:, :, 0].contiguous(),
                "y": traj_buf[:, :, 1].contiguous(),
                "th": traj_buf[:, :, 2].contiguous(),
                "cx": traj_buf[:, :, 3:9].contiguous(),
                "cy": traj_buf[:, :, 9:15].contiguous(),
                "E": traj_buf[:, :, 15:21].contiguous(),
                "v_fog": traj_buf[:, :, 21].contiguous(),
                "u_season": traj_buf[:, :, 22].contiguous(),
                "m_log": traj_buf[:, :, 23:27].contiguous(),
                "r": traj_buf[:, :, 27].contiguous(),
            }
            if traj_pack_dim >= 30:
                if str(world_id).strip() == "pond_satiety":
                    traj_d["s"] = traj_buf[:, :, 28].contiguous()
                    traj_d["dH"] = traj_buf[:, :, 29].contiguous()
                else:
                    traj_d["s1"] = traj_buf[:, :, 28].contiguous()
                    traj_d["s2"] = traj_buf[:, :, 29].contiguous()
        else:
            traj_d = {
                "x": torch.empty((B, 0), dtype=torch.float32, device=dev),
                "y": torch.empty((B, 0), dtype=torch.float32, device=dev),
                "th": torch.empty((B, 0), dtype=torch.float32, device=dev),
                "cx": torch.empty((B, 0, N_BLOBS), dtype=torch.float32, device=dev),
                "cy": torch.empty((B, 0, N_BLOBS), dtype=torch.float32, device=dev),
                "E": torch.empty((B, 0, N_BLOBS), dtype=torch.float32, device=dev),
                "v_fog": torch.empty((B, 0), dtype=torch.float32, device=dev),
                "u_season": torch.empty((B, 0), dtype=torch.float32, device=dev),
                "m_log": torch.empty((B, 0, A_PORTS), dtype=torch.float32, device=dev),
                "r": torch.empty((B, 0), dtype=torch.float32, device=dev),
            }
            if traj_pack_dim >= 30:
                if str(world_id).strip() == "pond_satiety":
                    traj_d["s"] = torch.empty((B, 0), dtype=torch.float32, device=dev)
                    traj_d["dH"] = torch.empty((B, 0), dtype=torch.float32, device=dev)
                else:
                    traj_d["s1"] = torch.empty((B, 0), dtype=torch.float32, device=dev)
                    traj_d["s2"] = torch.empty((B, 0), dtype=torch.float32, device=dev)
        out["traj"] = traj_d

    if return_final_state:
        assert W_final is not None and e_final is not None and nb_final is not None
        p_out = (
            g_p_src
            if g_p_src is not None
            else torch.cat([torch.zeros((B, P_DIM), dtype=torch.float32, device=dev), g_h], dim=1)
        )
        state_only_keys = {
            "s1", "s2", "last_relief", "last_distress", "prev_need_dir",
            "s", "last_good", "last_bad",
        }
        accum_dict = {k: acc_col[k].clone() for k in acc_keys if k not in state_only_keys}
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
            "grow_mask": g_pond_i32[:, 0].clone(),
            "rng_cnt": g_pond_i32[:, 1].clone(),
            "t_done": int(t_done),
            "accum": accum_dict,
        }
        if pose_dim >= 8:
            ps_out["last_food"] = g_pond_pose[:, 6].clone()
            ps_out["last_poison"] = g_pond_pose[:, 7].clone()
        if "s1" in acc_col:
            ps_out["s1"] = acc_col["s1"].clone()
            ps_out["s2"] = acc_col["s2"].clone()
            ps_out["last_relief"] = acc_col["last_relief"].clone()
            ps_out["last_distress"] = acc_col["last_distress"].clone()
            ps_out["prev_need_dir"] = torch.where(
                acc_col["prev_need_dir"] >= 0.0,
                torch.ones((B,), dtype=torch.int32, device=dev),
                -torch.ones((B,), dtype=torch.int32, device=dev),
            )
        if "s" in acc_col:
            ps_out["s"] = acc_col["s"].clone()
            ps_out["last_good"] = acc_col["last_good"].clone()
            ps_out["last_bad"] = acc_col["last_bad"].clone()

        fs: dict[str, Any] = {
            "u": g_u,
            "h": g_h,
            "p": p_out,
            "e": e_final,
            "W": W_final,
            "nb_pk": nb_final,
            "pond_state": ps_out,
            "world_id": str(world_id),
        }
        if rew_last_tick is not None:
            fs["rew_last_tick"] = rew_last_tick
        out["final_state"] = fs

    if return_live_stats:
        assert (
            g_live_acc is not None
            and g_live_ever is not None
            and g_live_a1_cnt is not None
            and g_mot_max_abs is not None
            and W_final is not None
        )
        n_tis = nm + N_OUT
        denom_tn = float(max(1, run_ticks * nm))
        denom_edges_t = float(max(1, run_ticks * n_tis * K_IN))
        a1_ticks = 1 if (t_done == 1 and run_ticks == 1) else max(1, run_ticks - (1 if t_done == run_ticks else 0))
        fire_f = g_live_acc[:, 0].to(torch.float32) / denom_tn
        sat_f = g_live_acc[:, 1].to(torch.float32) / denom_tn
        nn_f = g_live_acc[:, 2].to(torch.float32) / g_live_acc[:, 3].to(torch.float32).clamp_min(1.0)
        rew_cnt = g_live_acc[:, 4].to(torch.float32)
        rew_act = g_live_acc[:, 5].to(torch.float32)
        rew_rate = torch.where(rew_cnt > 0.0, rew_act / rew_cnt.clamp_min(1.0), zero_b)
        act_pos = g_live_acc[:, 6].to(torch.float32) / denom_edges_t
        sil_zero = g_live_acc[:, 7].to(torch.float32) / denom_edges_t
        alive_f = g_live_ever.to(torch.float32).mean(dim=1)
        a1_f = ((g_live_a1_cnt.to(torch.float32) / float(a1_ticks)) > 0.95).to(torch.float32).mean(dim=1)
        dw_f = ((W_final - W_init_orig.to(device=dev, dtype=torch.float32)).abs() > 1e-4).to(torch.float32).mean(dim=(1, 2))
        mot_dead_f = (g_mot_max_abs <= 1e-4).to(torch.float32).mean(dim=1)
        mot_alive_f = (g_mot_max_abs.amax(dim=1) > 1e-4).to(torch.float32)
        out["live_stats"] = {
            "alive_frac": alive_f,
            "firing_density": fire_f,
            "always_1_frac": a1_f,
            "sat_frac": sat_f,
            "neg_neg_frac": nn_f,
            "dw_active_frac": dw_f,
            "mot_dead_port_frac": mot_dead_f,
            "mot_alive_frac": mot_alive_f,
            "rewire_cnt": rew_cnt,
            "rewire_to_active": rew_act,
            "rewire_to_active_rate": rew_rate,
            "active_pos": act_pos,
            "silent_zero": sil_zero,
            "final_active_pos": (W_final > 0.0).to(torch.float32).mean(dim=(1, 2)),
            "final_silent_zero": (W_final == 0.0).to(torch.float32).mean(dim=(1, 2)),
        }

    return out


def run_v5_rollout_cuda(
    pond_batch: Any,
    *,
    nb_pk: torch.Tensor,
    cand32_pk: torch.Tensor | None = None,
    node_type: torch.Tensor,
    W_init: torch.Tensor,
    n_dyn4: torch.Tensor,
    n_film4: torch.Tensor,
    pi_nuc4: torch.Tensor,
    inv_pi_sum: torch.Tensor,
    plast_w: torch.Tensor | None = None,
    g_lam_pre: torch.Tensor | float,
    n_mid: int,
    body_mode: int | str = BODY_JELLY,
    act_mode: int | str = ACT_BITANH,
    rewire_mode: bool | int | str = False,
    plastic: bool = True,
    world_id: str = "pond_v5",
    flags: int = 0,
    omit_sens: bool = False,
    omit_ctx: bool = False,
    omit_satiety: bool = False,
    omit_intero: bool = False,
    no_fog: bool = False,
    zero_h_fog: bool = False,
    zero_h_mid: bool = False,
    omit_body: bool = False,
    freeze_mid_plast: bool = False,
    ablate_inhib: bool = False,
    zero_glob: bool = False,
    zero_semi: bool = False,
    no_rewire: bool = False,
    shuf_intero_ext: torch.Tensor | None = None,
    lesion_mask: torch.Tensor | None = None,
    total_ticks: int | None = None,
    chunk_trials: int | None = None,
    return_rew_trace: bool = False,
    return_intero_trace: bool = False,
    return_mod_trace: bool = False,
    return_traj_stride: int = 0,
    return_final_state: bool = False,
    return_live_stats: bool = False,
    init_state: dict[str, Any] | None = None,
    gpu_profile: str = "auto",
) -> dict[str, Any]:
    """Execute pure-FP32 stitched NVRTC 2-sync fused brain+world rollout on CUDA."""
    enforce_pure_fp32()
    wid = str(world_id).strip()
    bm = normalize_body_mode(body_mode)
    am = normalize_act_mode(act_mode)
    rw_req = normalize_rewire_mode(rewire_mode)

    snippet_meta = _get_world_snippet(world_id=wid, body_mode=bm, act_mode=am, no_abl=False)
    ablate_map: dict[str, int] = snippet_meta["ablate_flags"]
    eff_flags = _pack_ablate_flags(
        ablate_map,
        flags=int(flags),
        plastic=bool(plastic),
        omit_sens=bool(omit_sens),
        omit_ctx=bool(omit_ctx),
        omit_satiety=bool(omit_satiety),
        omit_intero=bool(omit_intero),
        no_fog=bool(no_fog),
        zero_h_fog=bool(zero_h_fog),
        zero_h_mid=bool(zero_h_mid),
        omit_body=bool(omit_body),
        freeze_mid_plast=bool(freeze_mid_plast),
        ablate_inhib=bool(ablate_inhib),
        zero_glob=bool(zero_glob),
        zero_semi=bool(zero_semi),
        no_rewire=bool(no_rewire),
    )

    no_plast_bit = int(ablate_map.get("no_plast", 0))
    no_rew_bit = int(ablate_map.get("no_rewire", 0))
    eff_plastic = bool(plastic) and ((eff_flags & no_plast_bit) == 0)
    # In pond_v5, no_rewire drops to static REWIRE_MODE=0 cubins; in pond_homeostat/pond_satiety, keep REWIRE_MODE=1 + runtime bit.
    eff_rewire = bool(
        eff_plastic
        and rw_req
        and (cand32_pk is not None)
        and ((eff_flags & no_rew_bit) == 0)
    )
    compile_rewire = bool(
        eff_rewire
        or (eff_plastic and rw_req and (cand32_pk is not None) and (wid in ("pond_homeostat", "pond_satiety")))
    )

    if not W_init.is_cuda:
        raise ValueError("run_v5_rollout_cuda requires CUDA tensors.")
    dev = W_init.device
    pond_batch = _move_pond_batch_to_device(pond_batch, dev)

    if nb_pk.ndim != 3 or int(nb_pk.shape[2]) != K_IN:
        raise ValueError(f"Expected nb_pk [B, N_tis, {K_IN}], got {tuple(nb_pk.shape)}")
    B = int(nb_pk.shape[0])
    n_tis = int(nb_pk.shape[1])
    nm = int(n_mid)
    if n_tis != nm + N_OUT:
        raise ValueError(f"Expected nb_pk.shape[1]={nm + N_OUT} for n_mid={nm}, got {n_tis}")
    n_src = P_DIM + n_tis

    for name, ten, exp_sh in (
        ("W_init", W_init, (B, n_tis, K_IN)),
        ("node_type", node_type, (B, n_tis)),
        ("n_dyn4", n_dyn4, (B, n_tis, 4)),
        ("n_film4", n_film4, (B, n_tis, 4)),
        ("pi_nuc4", pi_nuc4, (B, n_tis, 4)),
        ("inv_pi_sum", inv_pi_sum, (B, 4)),
    ):
        if tuple(ten.shape) != exp_sh:
            raise ValueError(f"Expected {name} {exp_sh}, got {tuple(ten.shape)}")

    cand32_c: torch.Tensor | None = None
    if compile_rewire:
        if cand32_pk is None:
            raise ValueError("run_v5_rollout_cuda with rewire_mode=True requires cand32_pk [B, N_tis, 32].")
        if tuple(cand32_pk.shape) != (B, n_tis, K_CAND):
            raise ValueError(f"Expected cand32_pk {(B, n_tis, K_CAND)}, got {tuple(cand32_pk.shape)}")
        cand32_c = cand32_pk.to(device=dev, dtype=torch.int32).contiguous()

    pb_init_cx = pond_batch.init_cx.to(device=dev, dtype=torch.float32).contiguous()
    pb_init_cy = pond_batch.init_cy.to(device=dev, dtype=torch.float32).contiguous()
    pb_init_E = pond_batch.init_E.to(device=dev, dtype=torch.float32).contiguous()
    pb_init_theta = pond_batch.init_theta.to(device=dev, dtype=torch.float32).contiguous()
    B_pond = int(pb_init_cx.shape[0])
    if B > 0 and (B_pond <= 0 or (B != B_pond and (B % B_pond) != 0)):
        raise ValueError(f"Incompatible PondBatch size B_pond={B_pond} for organism batch B={B}")

    plast_w_c: torch.Tensor | None = None
    if eff_plastic:
        if plast_w is None:
            raise ValueError(f"run_v5_rollout_cuda with plastic=True requires plast_w [B, 2, {PLAST_DIM}].")
        pw_t = plast_w.to(device=dev, dtype=torch.float32)
        if pw_t.ndim == 2 and int(pw_t.shape[1]) == 2 * PLAST_DIM:
            pw_t = pw_t.view(B, 2, PLAST_DIM)
        if tuple(pw_t.shape) != (B, 2, PLAST_DIM):
            raise ValueError(f"Expected plast_w {(B, 2, PLAST_DIM)}, got {tuple(plast_w.shape)}")
        plast_w_c = pw_t.contiguous()

    t_start = 0
    if init_state is not None:
        ps_in = init_state.get("pond_state", {})
        t_start = int(ps_in.get("t_done", ps_in.get("t", 0)))
    if total_ticks is None:
        pb_tot = int(getattr(pond_batch, "total_ticks", T_TOTAL))
        run_ticks = max(0, pb_tot - t_start)
    else:
        run_ticks = max(0, int(total_ticks))
    t_end = t_start + run_ticks

    pose_dim = int(snippet_meta["pose_dim"])
    traj_pack_dim = int(snippet_meta["traj_pack_dim"])
    acc_keys: tuple[str, ...] = tuple(snippet_meta["acc_keys"])
    acc_defaults: dict[str, float] = dict(snippet_meta.get("acc_defaults", {}))
    n_pond_acc = len(acc_keys)

    if init_state is not None:
        ps_in = init_state["pond_state"]
        acc_in = ps_in.get("accum")
        g_u = init_state["u"].to(device=dev, dtype=torch.float32).clone().contiguous()
        g_h = init_state["h"].to(device=dev, dtype=torch.float32).clone().contiguous()
        g_p_src: torch.Tensor | None = init_state["p"].to(device=dev, dtype=torch.float32).clone().contiguous()
        w_start_t = init_state["W"].to(device=dev, dtype=torch.float32)
        e_start_t: torch.Tensor | None = init_state["e"].to(device=dev, dtype=torch.float32)
        nb_start_t = init_state.get("nb_pk", nb_pk).to(device=dev, dtype=torch.int32)
        rew_tick_in = init_state.get("rew_last_tick")

        pose_cols = [
            ps_in["x"].to(device=dev, dtype=torch.float32),
            ps_in["y"].to(device=dev, dtype=torch.float32),
            ps_in["vx"].to(device=dev, dtype=torch.float32),
            ps_in["vy"].to(device=dev, dtype=torch.float32),
            ps_in["th"].to(device=dev, dtype=torch.float32),
            ps_in["om"].to(device=dev, dtype=torch.float32),
        ]
        if pose_dim >= 8:
            zeros_b = torch.zeros((B,), dtype=torch.float32, device=dev)
            lf = ps_in.get("last_food")
            lp = ps_in.get("last_poison")
            pose_cols.append(lf.to(device=dev, dtype=torch.float32) if lf is not None else zeros_b)
            pose_cols.append(lp.to(device=dev, dtype=torch.float32) if lp is not None else zeros_b)
        g_pond_pose = torch.stack(pose_cols, dim=-1).contiguous()
        g_pond_blobs = torch.cat(
            [
                ps_in["cx"].to(device=dev, dtype=torch.float32),
                ps_in["cy"].to(device=dev, dtype=torch.float32),
                ps_in["E"].to(device=dev, dtype=torch.float32),
            ],
            dim=-1,
        ).contiguous()
        g_pond_i32 = torch.stack(
            [
                ps_in["grow_mask"].to(device=dev, dtype=torch.int32),
                ps_in["rng_cnt"].to(device=dev, dtype=torch.int32),
            ],
            dim=-1,
        ).contiguous()
        g_pond_acc = torch.stack(
            [_read_pond_state_scalar(ps_in, acc_in, k, acc_defaults.get(k, 0.0), B, dev) for k in acc_keys],
            dim=-1,
        ).contiguous()
    else:
        g_u = torch.zeros((B, n_tis), dtype=torch.float32, device=dev)
        g_h = torch.zeros((B, n_tis), dtype=torch.float32, device=dev)
        need_p_buf = (am == ACT_LIF) or bool(return_final_state)
        g_p_src = torch.zeros((B, n_src), dtype=torch.float32, device=dev) if need_p_buf else None
        w_start_t = W_init.to(device=dev, dtype=torch.float32)
        e_start_t = None
        nb_start_t = nb_pk.to(device=dev, dtype=torch.int32)
        rew_tick_in = None

        g_pond_pose = torch.zeros((B, pose_dim), dtype=torch.float32, device=dev)
        if B > 0:
            if B == B_pond:
                if bm == BODY_FISH:
                    g_pond_pose[:, 4].copy_(pb_init_theta)
                g_pond_blobs = torch.cat([pb_init_cx, pb_init_cy, pb_init_E], dim=-1).contiguous()
            else:
                w_idx = torch.arange(B, dtype=torch.long, device=dev) % B_pond
                if bm == BODY_FISH:
                    g_pond_pose[:, 4].copy_(pb_init_theta.index_select(0, w_idx))
                g_pond_blobs = torch.cat(
                    [
                        pb_init_cx.index_select(0, w_idx),
                        pb_init_cy.index_select(0, w_idx),
                        pb_init_E.index_select(0, w_idx),
                    ],
                    dim=-1,
                ).contiguous()
        else:
            g_pond_blobs = torch.zeros((0, 18), dtype=torch.float32, device=dev)
        g_pond_i32 = torch.zeros((B, 2), dtype=torch.int32, device=dev)
        g_pond_acc = torch.zeros((B, n_pond_acc), dtype=torch.float32, device=dev)
        for col_i, k in enumerate(acc_keys):
            if k in acc_defaults:
                g_pond_acc[:, col_i].fill_(float(acc_defaults[k]))

    rec_rew = torch.empty((B, run_ticks), dtype=torch.float32, device=dev) if return_rew_trace else None
    rec_intero = torch.empty((B, run_ticks, 4), dtype=torch.float32, device=dev) if return_intero_trace else None
    rec_g0 = torch.empty((B, run_ticks), dtype=torch.float32, device=dev) if return_mod_trace else None
    rec_g1 = torch.empty((B, run_ticks), dtype=torch.float32, device=dev) if return_mod_trace else None
    rec_pnuc = torch.empty((B, run_ticks, 4), dtype=torch.float32, device=dev) if return_mod_trace else None

    traj_stride = max(0, int(return_traj_stride))
    if traj_stride > 0 and run_ticks > 0:
        t_traj_first = ((t_start + traj_stride - 1) // traj_stride) * traj_stride
        traj_S = 0 if t_traj_first >= t_end else ((t_end - 1 - t_traj_first) // traj_stride + 1)
    else:
        t_traj_first = 0
        traj_S = 0
    traj_buf = (
        torch.empty((B, traj_S, traj_pack_dim), dtype=torch.float32, device=dev)
        if (traj_stride > 0 and traj_S > 0)
        else None
    )

    g_live_acc: torch.Tensor | None = None
    g_live_ever: torch.Tensor | None = None
    g_live_a1_cnt: torch.Tensor | None = None
    g_mot_max_abs: torch.Tensor | None = None
    g_rew_tick: torch.Tensor | None = None
    if return_live_stats:
        g_live_acc = torch.zeros((B, 8), dtype=torch.int64, device=dev)
        g_live_ever = torch.zeros((B, nm), dtype=torch.uint8, device=dev)
        g_live_a1_cnt = torch.zeros((B, nm), dtype=torch.int32, device=dev)
        g_mot_max_abs = torch.zeros((B, A_PORTS), dtype=torch.float32, device=dev)
        if eff_rewire:
            if rew_tick_in is not None:
                g_rew_tick = rew_tick_in.to(device=dev, dtype=torch.int32).clone().contiguous()
            else:
                g_rew_tick = torch.full((B, n_tis, K_IN), -1, dtype=torch.int32, device=dev)

    shuf_c: torch.Tensor | None = None
    shuf_B = 0
    shuf_t_base = 0
    shuf_T = 0
    if shuf_intero_ext is not None:
        shuf_c = shuf_intero_ext.to(device=dev, dtype=torch.float32).contiguous()
        if shuf_c.ndim != 3 or int(shuf_c.shape[2]) != 4:
            raise ValueError(f"Expected shuf_intero_ext shape (B_or_Bpond, T, 4), got {tuple(shuf_c.shape)}")
        shuf_B = int(shuf_c.shape[0])
        if shuf_B not in (1, B, B_pond) and (B % shuf_B) != 0:
            raise ValueError(f"Incompatible shuf_intero_ext batch {shuf_B} for B={B}, B_pond={B_pond}")
        shuf_T = int(shuf_c.shape[1])
        if shuf_T >= t_end:
            shuf_t_base = 0
        elif shuf_T == run_ticks:
            shuf_t_base = t_start
        else:
            raise ValueError(
                f"shuf_intero_ext length {shuf_T} insufficient for t_start={t_start}, t_end={t_end} (run_ticks={run_ticks})"
            )

    lesion_c: torch.Tensor | None = None
    if lesion_mask is not None:
        if tuple(lesion_mask.shape) != (B, nm):
            raise ValueError(f"Expected lesion_mask shape ({B}, {nm}), got {tuple(lesion_mask.shape)}")
        lesion_c = (lesion_mask.to(device=dev) != 0).to(torch.uint8).contiguous()

    if B == 0 or run_ticks == 0:
        W_ret = w_start_t.clone().contiguous()
        e_ret = (
            e_start_t.clone().contiguous()
            if e_start_t is not None
            else torch.zeros((B, n_tis, K_IN), dtype=torch.float32, device=dev)
        )
        nb_ret = nb_start_t.clone().contiguous()
        if return_mod_trace and not eff_plastic:
            rec_g0 = torch.zeros((B, run_ticks), dtype=torch.float32, device=dev)
            rec_g1 = torch.zeros((B, run_ticks), dtype=torch.float32, device=dev)
            rec_pnuc = torch.zeros((B, run_ticks, 4), dtype=torch.float32, device=dev)
        return _assemble_v5_output(
            world_id=wid,
            snippet=snippet_meta,
            B=B,
            nm=nm,
            t_done=t_end,
            run_ticks=run_ticks,
            g_pond_pose=g_pond_pose,
            g_pond_blobs=g_pond_blobs,
            g_pond_i32=g_pond_i32,
            g_pond_acc=g_pond_acc,
            g_u=g_u,
            g_h=g_h,
            g_p_src=g_p_src,
            W_init_orig=W_init,
            W_final=W_ret,
            e_final=e_ret,
            nb_final=nb_ret,
            rew_last_tick=g_rew_tick,
            rec_rew=rec_rew,
            rec_intero=rec_intero,
            rec_g0=rec_g0,
            rec_g1=rec_g1,
            rec_pnuc=rec_pnuc,
            traj_stride=traj_stride,
            traj_S=traj_S,
            traj_buf=traj_buf,
            return_final_state=return_final_state,
            return_live_stats=return_live_stats,
            g_live_acc=g_live_acc,
            g_live_ever=g_live_ever,
            g_live_a1_cnt=g_live_a1_cnt,
            g_mot_max_abs=g_mot_max_abs,
            dev=dev,
        )

    flags_for_noabl = eff_flags & (~no_plast_bit)
    if not compile_rewire:
        flags_for_noabl &= ~no_rew_bit
    eff_no_abl = (
        (flags_for_noabl == 0)
        and (shuf_c is None)
        and (lesion_c is None)
        and (not return_live_stats)
        and (not return_intero_trace)
        and (not return_mod_trace)
    )

    _, fn, attrs = _get_or_compile_v5_kernel(
        world_id=wid,
        n_mid=nm,
        body_mode=bm,
        act_mode=am,
        rewire_mode=compile_rewire,
        plastic=eff_plastic,
        no_abl=eff_no_abl,
        device=dev,
    )
    reg_mode = int(attrs["reg_mode"])
    bt = int(attrs["block_threads"])

    nb_i32 = nb_start_t.to(device=dev, dtype=torch.int32).contiguous()
    nt_c = node_type.to(device=dev, dtype=torch.int32).contiguous()
    dyn4_c = n_dyn4.to(device=dev, dtype=torch.float32).contiguous()
    film4_c = n_film4.to(device=dev, dtype=torch.float32).contiguous()
    pi4_c = pi_nuc4.to(device=dev, dtype=torch.float32).contiguous()
    inv_pi_c = inv_pi_sum.to(device=dev, dtype=torch.float32).contiguous()
    lam_pre_c = _as_batch_vec_f32(g_lam_pre, B, dev, "g_lam_pre")

    if reg_mode == 1:
        nb_arg = nb_i32.clone() if compile_rewire else nb_i32
        W_work = w_start_t.clone().contiguous()
        e_work: torch.Tensor | None = (
            (e_start_t.clone().contiguous() if e_start_t is not None else torch.zeros((B, n_tis, K_IN), dtype=torch.float32, device=dev))
            if eff_plastic
            else None
        )
    elif reg_mode == 2:
        nb_arg = nb_i32.transpose(1, 2).contiguous()
        W_work = w_start_t.clone().contiguous()
        e_work = (
            (e_start_t.clone().contiguous() if e_start_t is not None else torch.zeros((B, n_tis, K_IN), dtype=torch.float32, device=dev))
            if eff_plastic
            else None
        )
    else:
        nb_arg = nb_i32.transpose(1, 2).contiguous()
        W_work = w_start_t.transpose(1, 2).contiguous()
        e_work = (
            (e_start_t.transpose(1, 2).contiguous() if e_start_t is not None else torch.zeros((B, K_IN, n_tis), dtype=torch.float32, device=dev))
            if eff_plastic
            else None
        )

    if chunk_trials is None or int(chunk_trials) <= 0:
        c_trials = suggest_v5_chunk_trials(
            gpu_profile=gpu_profile,
            total_ticks=run_ticks,
            b_size=B,
            n_mid=nm,
            body_mode=bm,
            act_mode=am,
            rewire_mode=compile_rewire,
        )
    else:
        c_trials = max(1, min(run_ticks, int(chunk_trials)))

    world_tensor_args = snippet_meta["pack_cuda_args"](
        pond_batch,
        g_pond_pose,
        g_pond_blobs,
        g_pond_i32,
        g_pond_acc,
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
    c_live_t0 = ctypes.c_int(1 if (t_start == 0 and run_ticks == 1) else 0)

    neural_arg_ptrs = (
        _ptr(lam_pre_c),
        _ptr(plast_w_c),
        _ptr(nt_c),
        _ptr(inv_pi_c),
        _ptr(dyn4_c),
        _ptr(film4_c),
        _ptr(pi4_c),
        _ptr(nb_arg),
        _ptr(cand32_c),
        _ptr(W_work),
        _ptr(e_work),
        _ptr(g_h),
        _ptr(g_u),
        _ptr(g_p_src),
        _ptr(shuf_c),
        _ptr(lesion_c),
        _ptr(rec_rew),
        _ptr(rec_intero),
        _ptr(rec_g0),
        _ptr(rec_g1),
        _ptr(rec_pnuc),
        _ptr(traj_buf),
        _ptr(g_live_acc),
        _ptr(g_live_ever),
        _ptr(g_live_a1_cnt),
        _ptr(g_mot_max_abs),
        _ptr(g_rew_tick),
    )

    stream_h = int(torch.cuda.current_stream(dev).cuda_stream)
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
            c_live_t0,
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

    W_final: torch.Tensor | None = None
    e_final: torch.Tensor | None = None
    nb_final: torch.Tensor | None = None
    if return_final_state or return_live_stats:
        W_final = W_work.transpose(1, 2).contiguous() if reg_mode == 0 else W_work
    if return_final_state:
        if e_work is not None:
            e_final = e_work.transpose(1, 2).contiguous() if reg_mode == 0 else e_work
        elif e_start_t is not None:
            e_final = e_start_t.clone().contiguous()
        else:
            e_final = torch.zeros((B, n_tis, K_IN), dtype=torch.float32, device=dev)
        if eff_rewire:
            nb_final = nb_arg if reg_mode == 1 else nb_arg.transpose(1, 2).contiguous()
        else:
            nb_final = nb_i32.clone().contiguous()

    if return_mod_trace and not eff_plastic:
        rec_g0 = torch.zeros((B, run_ticks), dtype=torch.float32, device=dev)
        rec_g1 = torch.zeros((B, run_ticks), dtype=torch.float32, device=dev)
        rec_pnuc = torch.zeros((B, run_ticks, 4), dtype=torch.float32, device=dev)

    return _assemble_v5_output(
        world_id=wid,
        snippet=snippet_meta,
        B=B,
        nm=nm,
        t_done=t_end,
        run_ticks=run_ticks,
        g_pond_pose=g_pond_pose,
        g_pond_blobs=g_pond_blobs,
        g_pond_i32=g_pond_i32,
        g_pond_acc=g_pond_acc,
        g_u=g_u,
        g_h=g_h,
        g_p_src=g_p_src,
        W_init_orig=W_init,
        W_final=W_final,
        e_final=e_final,
        nb_final=nb_final,
        rew_last_tick=g_rew_tick,
        rec_rew=rec_rew,
        rec_intero=rec_intero,
        rec_g0=rec_g0,
        rec_g1=rec_g1,
        rec_pnuc=rec_pnuc,
        traj_stride=traj_stride,
        traj_S=traj_S,
        traj_buf=traj_buf,
        return_final_state=return_final_state,
        return_live_stats=return_live_stats,
        g_live_acc=g_live_acc,
        g_live_ever=g_live_ever,
        g_live_a1_cnt=g_live_a1_cnt,
        g_mot_max_abs=g_mot_max_abs,
        dev=dev,
    )


def run_v51_rollout_cuda(
    pond_batch: Any,
    *,
    body_mode: int | str = BODY_FISH,
    world_id: str = "pond_homeostat",
    **kwargs: Any,
) -> dict[str, Any]:
    """Backward-compatible alias running `run_v5_rollout_cuda` against `pond_homeostat`."""
    return run_v5_rollout_cuda(
        pond_batch,
        body_mode=body_mode,
        world_id=str(world_id),
        **kwargs,
    )


def run_v52_rollout_cuda(
    pond_batch: Any,
    *,
    body_mode: int | str = BODY_FISH,
    world_id: str = "pond_satiety",
    **kwargs: Any,
) -> dict[str, Any]:
    """Convenience wrapper running `run_v5_rollout_cuda` against `pond_satiety`."""
    return run_v5_rollout_cuda(
        pond_batch,
        body_mode=body_mode,
        world_id=str(world_id),
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Unified Pure-FP32 PyTorch Reference (Delegates World Physics to `worlds`)
# ---------------------------------------------------------------------------


def _reduce_pnuc_tree_torch(
    pi_mid: torch.Tensor,
    p_mid: torch.Tensor,
    inv_pi_sum: torch.Tensor,
) -> torch.Tensor:
    """Deterministic binary-tree reduction matching CUDA warp reduction for `p_nuc [B, 4]`."""
    terms = pi_mid * p_mid[:, :, None]  # (B, n_mid, 4)
    nm = int(terms.shape[1])
    num_warps = (nm + 31) // 32
    pad = num_warps * 32 - nm
    if pad > 0:
        terms = torch.cat(
            [terms, torch.zeros((terms.shape[0], pad, 4), dtype=torch.float32, device=terms.device)],
            dim=1,
        )
    w = terms.view(terms.shape[0], num_warps, 32, 4)
    for step in (16, 8, 4, 2, 1):
        w = w[:, :, :step, :] + w[:, :, step : 2 * step, :]
    w_sums = w[:, :, 0, :]
    pad_w = 32 - (num_warps % 32 if num_warps > 32 else 0)
    if num_warps < 32:
        w_sums = torch.cat(
            [w_sums, torch.zeros((w_sums.shape[0], 32 - num_warps, 4), dtype=torch.float32, device=w_sums.device)],
            dim=1,
        )
    elif num_warps > 32:
        first32 = w_sums[:, :32, :]
        rest = w_sums[:, 32:, :]
        rem = int(rest.shape[1])
        first32 = torch.cat([first32[:, :rem, :] + rest, first32[:, rem:, :]], dim=1)
        w_sums = first32
    for step in (16, 8, 4, 2, 1):
        w_sums = w_sums[:, :step, :] + w_sums[:, step : 2 * step, :]
    return w_sums[:, 0, :] * inv_pi_sum


def _slice_pond_batch_to_size(world_entry: Any, pond_batch: Any, B: int, dev: torch.device) -> Any:
    """Move PondBatch tensors to `dev` and tile with `idx % B_pond` when `B != B_pond`."""
    B_pond = int(pond_batch.init_cx.shape[0])
    if B == 0:
        return pond_batch
    idx_p = torch.arange(B, dtype=torch.long, device=pond_batch.init_cx.device) % B_pond
    if B == B_pond and pond_batch.init_cx.device == dev:
        return pond_batch
    if world_entry.index_select_batch is not None:
        pb = world_entry.index_select_batch(pond_batch, idx_p)
        if pb.init_cx.device != dev:
            pb = world_entry.index_select_batch(
                pb.to(dev) if hasattr(pb, "to") else pb,
                torch.arange(B, dtype=torch.long, device=dev),
            )
        return pb
    return world_entry.repeat_batch(pond_batch, max(1, B // B_pond))


def _move_pond_batch_to_device(pond_batch: Any, dev: torch.device) -> Any:
    """Return a shallow copy of `pond_batch` with all tensor fields placed on `dev`."""
    import dataclasses

    if not dataclasses.is_dataclass(pond_batch):
        return pond_batch
    updates: dict[str, Any] = {}
    for f in dataclasses.fields(pond_batch):
        val = getattr(pond_batch, f.name)
        if isinstance(val, torch.Tensor) and val.device != dev:
            updates[f.name] = val.to(device=dev)
    return dataclasses.replace(pond_batch, **updates) if updates else pond_batch


def _summarize_v5_gate_samples(
    samples: dict[str, list[torch.Tensor]],
    mask_bn: torch.Tensor | None,
) -> dict[str, dict[str, float | int | None]]:
    gate_names = ("f_e", "f_W", "i_e", "i_W", "u_rew")
    if not samples["f_e"] or (mask_bn is not None and not bool(mask_bn.any().item())):
        return {gn: {"p10": None, "med": None, "p90": None, "mean": None, "std": None, "n_samples": 0} for gn in gate_names}
    q_probs = torch.tensor([0.10, 0.50, 0.90], dtype=torch.float32)
    mask_cpu = mask_bn.detach().cpu() if mask_bn is not None else None
    out: dict[str, dict[str, float | int | None]] = {}
    for gn in gate_names:
        stacked = torch.stack(samples[gn], dim=0).detach().cpu()
        flat = (stacked[:, mask_cpu, :] if mask_cpu is not None else stacked).reshape(-1).to(torch.float32)
        n_samp = int(flat.numel())
        if n_samp == 0:
            out[gn] = {"p10": None, "med": None, "p90": None, "mean": None, "std": None, "n_samples": 0}
            continue
        mean_v = float(flat.mean().item())
        std_v = float(flat.std(unbiased=False).item())
        if n_samp > 1_000_000:
            step_q = (n_samp + 999_999) // 1_000_000
            q_vec = torch.quantile(flat[::step_q], q_probs)
        else:
            q_vec = torch.quantile(flat, q_probs)
        out[gn] = {
            "p10": round(float(q_vec[0].item()), 5),
            "med": round(float(q_vec[1].item()), 5),
            "p90": round(float(q_vec[2].item()), 5),
            "mean": round(mean_v, 5),
            "std": round(std_v, 5),
            "n_samples": n_samp,
        }
    return out


@torch.no_grad()
def run_v5_rollout_torch(
    pond_batch: Any,
    *,
    nb_pk: torch.Tensor,
    cand32_pk: torch.Tensor | None = None,
    node_type: torch.Tensor,
    W_init: torch.Tensor,
    n_dyn4: torch.Tensor,
    n_film4: torch.Tensor,
    pi_nuc4: torch.Tensor,
    inv_pi_sum: torch.Tensor,
    plast_w: torch.Tensor | None = None,
    g_lam_pre: torch.Tensor | float,
    n_mid: int,
    body_mode: int | str = BODY_JELLY,
    act_mode: int | str = ACT_BITANH,
    rewire_mode: bool | int | str = False,
    plastic: bool = True,
    world_id: str = "pond_v5",
    flags: int = 0,
    omit_sens: bool = False,
    omit_ctx: bool = False,
    omit_satiety: bool = False,
    omit_intero: bool = False,
    no_fog: bool = False,
    zero_h_fog: bool = False,
    zero_h_mid: bool = False,
    omit_body: bool = False,
    freeze_mid_plast: bool = False,
    ablate_inhib: bool = False,
    zero_glob: bool = False,
    zero_semi: bool = False,
    no_rewire: bool = False,
    shuf_intero_ext: torch.Tensor | None = None,
    lesion_mask: torch.Tensor | None = None,
    total_ticks: int | None = None,
    return_rew_trace: bool = False,
    return_intero_trace: bool = False,
    return_mod_trace: bool = False,
    return_traj_stride: int = 0,
    return_final_state: bool = False,
    return_live_stats: bool = False,
    return_gate_stats: bool = False,
    gate_sample_stride: int = 8,
    init_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Pure-FP32 PyTorch reference brain rollout delegating Pond physics to `experiments.evo.worlds`."""
    enforce_pure_fp32()
    wid = str(world_id).strip()
    bm = normalize_body_mode(body_mode)
    am = normalize_act_mode(act_mode)
    rw_req = normalize_rewire_mode(rewire_mode)

    snippet_meta = _get_world_snippet(world_id=wid, body_mode=bm, act_mode=am, no_abl=False)
    ablate_map: dict[str, int] = snippet_meta["ablate_flags"]
    eff_flags = _pack_ablate_flags(
        ablate_map,
        flags=int(flags),
        plastic=bool(plastic),
        omit_sens=bool(omit_sens),
        omit_ctx=bool(omit_ctx),
        omit_satiety=bool(omit_satiety),
        omit_intero=bool(omit_intero),
        no_fog=bool(no_fog),
        zero_h_fog=bool(zero_h_fog),
        zero_h_mid=bool(zero_h_mid),
        omit_body=bool(omit_body),
        freeze_mid_plast=bool(freeze_mid_plast),
        ablate_inhib=bool(ablate_inhib),
        zero_glob=bool(zero_glob),
        zero_semi=bool(zero_semi),
        no_rewire=bool(no_rewire),
    )

    f_no_plast = (eff_flags & int(ablate_map.get("no_plast", 0))) != 0
    f_no_rew = (eff_flags & int(ablate_map.get("no_rewire", 0))) != 0
    f_omit_sens = (eff_flags & int(ablate_map.get("omit_sens", 0))) != 0
    f_omit_ctx = (eff_flags & int(ablate_map.get("omit_satiety", ablate_map.get("omit_ctx", 0)))) != 0
    f_omit_intero = (eff_flags & int(ablate_map.get("omit_intero", 0))) != 0
    f_omit_body = (eff_flags & int(ablate_map.get("omit_body", 0))) != 0
    f_no_fog = (eff_flags & int(ablate_map.get("no_fog", 0))) != 0
    f_zero_h_fog = (eff_flags & int(ablate_map.get("zero_h_fog", 0))) != 0
    f_zero_h_mid = (eff_flags & int(ablate_map.get("zero_h_mid", 0))) != 0
    f_freeze_mid = (eff_flags & int(ablate_map.get("freeze_mid_plast", 0))) != 0
    f_ablate_inhib = (eff_flags & int(ablate_map.get("ablate_inhib", 0))) != 0
    f_zero_glob = (eff_flags & int(ablate_map.get("zero_glob", 0))) != 0
    f_zero_semi = (eff_flags & int(ablate_map.get("zero_semi", 0))) != 0

    eff_plastic = bool(plastic) and (not f_no_plast)
    eff_rewire = bool(eff_plastic and rw_req and (not f_no_rew) and (cand32_pk is not None))

    B = int(nb_pk.shape[0])
    nm = int(n_mid)
    n_tis = nm + N_OUT
    n_src = P_DIM + n_tis
    k_in = int(nb_pk.shape[2])
    dev = W_init.device

    world_entry = get_world(wid)
    pb_dev = _move_pond_batch_to_device(pond_batch, dev)
    B_pond = int(pb_dev.init_cx.shape[0])
    pb_exp = pb_dev if (B == B_pond or B == 0) else world_entry.index_select_batch(pb_dev, torch.arange(B, dtype=torch.long, device=dev) % B_pond)
    pw = world_entry.world_cls(pb_exp)

    if init_state is not None:
        ps_in = init_state["pond_state"]
        t_done0 = int(ps_in.get("t_done", ps_in.get("t", 0)))
        pw.load_state(ps_in)
        u = init_state["u"].to(device=dev, dtype=torch.float32).clone()
        h = init_state["h"].to(device=dev, dtype=torch.float32).clone()
        p_src = init_state["p"].to(device=dev, dtype=torch.float32).clone()
        W = init_state["W"].to(device=dev, dtype=torch.float32).clone()
        e = init_state["e"].to(device=dev, dtype=torch.float32).clone()
        nb_cur = init_state.get("nb_pk", nb_pk).to(device=dev, dtype=torch.int32).clone()
    else:
        t_done0 = 0
        u = torch.zeros((B, n_tis), dtype=torch.float32, device=dev)
        h = torch.zeros((B, n_tis), dtype=torch.float32, device=dev)
        p_src = torch.zeros((B, n_src), dtype=torch.float32, device=dev)
        W = W_init.to(device=dev, dtype=torch.float32).clone()
        e = torch.zeros((B, n_tis, k_in), dtype=torch.float32, device=dev)
        nb_cur = nb_pk.to(device=dev, dtype=torch.int32).clone()

    run_ticks = int(total_ticks) if total_ticks is not None else max(0, int(pb_exp.total_ticks) - t_done0)
    t_end = t_done0 + run_ticks

    lam_u = n_dyn4[..., 0]
    decay_u = 1.0 - lam_u
    s_W = n_dyn4[..., 1]
    b_fe = n_dyn4[..., 2][:, :, None]
    b_fW = n_dyn4[..., 3][:, :, None]
    beta_node = n_film4
    lam_pre_c = _as_batch_vec_f32(g_lam_pre, B, dev, "g_lam_pre")[:, None]
    om_lam_pre = 1.0 - lam_pre_c

    nt_l = node_type.to(torch.long)
    if eff_plastic:
        assert plast_w is not None
        pw_t = plast_w.to(device=dev, dtype=torch.float32).view(B, 2, PLAST_DIM)
        pl_node = torch.gather(pw_t, 1, nt_l[:, :, None].expand(B, n_tis, PLAST_DIM))
        W_a = pl_node[..., 0:32].view(B, n_tis, 4, 8)
        b_a = pl_node[..., 32:36]
        W_b = pl_node[..., 36:68].view(B, n_tis, 4, 8)
        b_b = pl_node[..., 68:72]
        W_f = pl_node[..., 72:80].view(B, n_tis, 2, 4)
        W_i = pl_node[..., 80:88].view(B, n_tis, 2, 4)
        b_i = pl_node[..., 88:90]
        W_h = pl_node[..., 90:98].view(B, n_tis, 2, 4)
        b_h = pl_node[..., 98:100]
        w_rew = pl_node[..., 100:104]
        b_rew = pl_node[..., 104]

    les_tis: torch.Tensor | None = None
    if lesion_mask is not None:
        lm_b = lesion_mask.to(device=dev, dtype=torch.bool)
        les_tis = torch.cat([lm_b, torch.zeros((B, N_OUT), dtype=torch.bool, device=dev)], dim=1)
        u = torch.where(les_tis, 0.0, u)
        h = torch.where(les_tis, 0.0, h)
        p_src[:, P_DIM:] = torch.where(les_tis, 0.0, p_src[:, P_DIM:])
        e = torch.where(les_tis[:, :, None], 0.0, e)

    if wid == "pond_v5" and t_done0 == 0 and f_zero_h_fog and (not f_no_fog):
        phi_fog = pb_exp.phi_fog.to(torch.int64)
        hit0 = (phi_fog % 120) == 80
        if bool(hit0.any().item()):
            m_fog = torch.ones((n_tis,), dtype=torch.bool, device=dev)
            m_fog[nm : nm + A_PORTS] = False
            mask2 = hit0[:, None] & m_fog[None, :]
            u = torch.where(mask2, 0.0, u)
            h = torch.where(mask2, 0.0, h)
            p_src[:, P_DIM:] = torch.where(mask2, 0.0, p_src[:, P_DIM:])

    upd_node_mask = torch.ones((B, n_tis), dtype=torch.bool, device=dev)
    if f_freeze_mid:
        upd_node_mask[:, :nm] = False
        upd_node_mask[:, nm + A_PORTS :] = False
    if les_tis is not None:
        upd_node_mask = upd_node_mask & (~les_tis)

    shuf_c = shuf_intero_ext.to(device=dev, dtype=torch.float32) if shuf_intero_ext is not None else None
    shuf_B = int(shuf_c.shape[0]) if shuf_c is not None else 0
    shuf_base = 0 if (shuf_c is not None and int(shuf_c.shape[1]) >= t_end) else t_done0

    rew_trace = torch.empty((B, run_ticks), dtype=torch.float32, device=dev) if return_rew_trace else None
    intero_trace = torch.empty((B, run_ticks, 4), dtype=torch.float32, device=dev) if return_intero_trace else None
    g0_trace = torch.empty((B, run_ticks), dtype=torch.float32, device=dev) if return_mod_trace else None
    g1_trace = torch.empty((B, run_ticks), dtype=torch.float32, device=dev) if return_mod_trace else None
    pnuc_trace = torch.empty((B, run_ticks, 4), dtype=torch.float32, device=dev) if return_mod_trace else None

    traj_stride = max(0, int(return_traj_stride))
    traj_recs: list[dict[str, torch.Tensor]] = []
    t_traj_first = ((t_done0 + traj_stride - 1) // traj_stride) * traj_stride if traj_stride > 0 else 0

    g_stride = max(1, run_ticks // 24) if gate_sample_stride is None else max(1, int(gate_sample_stride))
    gate_samples: dict[str, list[torch.Tensor]] | None = (
        {"f_e": [], "f_W": [], "i_e": [], "i_W": [], "u_rew": []} if return_gate_stats else None
    )

    if return_live_stats:
        w_ref_init = W_init.to(device=dev, dtype=torch.float32)
        ever_active = torch.zeros((B, nm), dtype=torch.bool, device=dev)
        fire_cnt = torch.zeros((B, nm), dtype=torch.float32, device=dev)
        sat_cnt = torch.zeros((B, nm), dtype=torch.float32, device=dev)
        hi99_cnt = torch.zeros((B, nm), dtype=torch.float32, device=dev)
        hi99_ticks = 0
        act_pair_cnt = torch.zeros((B,), dtype=torch.float32, device=dev)
        nn_pair_cnt = torch.zeros((B,), dtype=torch.float32, device=dev)
        mot_max_abs = torch.zeros((B, A_PORTS), dtype=torch.float32, device=dev)
        rewire_cnt = torch.zeros((B,), dtype=torch.float32, device=dev)
        rewire_to_active = torch.zeros((B,), dtype=torch.float32, device=dev)
        pos_edge_sum = torch.zeros((B,), dtype=torch.float32, device=dev)
        sil_edge_sum = torch.zeros((B,), dtype=torch.float32, device=dev)
        rew_last_tick = (
            init_state["rew_last_tick"].to(device=dev, dtype=torch.int32).clone()
            if (init_state is not None and "rew_last_tick" in init_state)
            else torch.full((B, n_tis, k_in), -1, dtype=torch.int32, device=dev)
        )

    occ_mask: torch.Tensor | None = None
    if eff_rewire:
        slots = ((nb_cur >> 12) & 0x1F).to(torch.int64)
        occ_mask = (1 << slots).sum(dim=-1).to(torch.int64)

    for step_i in range(run_ticks):
        t = t_done0 + step_i

        # 1) Observation(t)
        shuf_step: torch.Tensor | None = None
        if shuf_c is not None:
            if shuf_B == 1:
                shuf_step = shuf_c[0, t - shuf_base].unsqueeze(0).expand(B, 4)
            elif shuf_B == B:
                shuf_step = shuf_c[:, t - shuf_base]
            else:
                shuf_step = shuf_c[torch.arange(B, device=dev) % shuf_B, t - shuf_base]

        if intero_trace is not None:
            if f_omit_sens or f_omit_intero or f_omit_body:
                z4_rec = torch.zeros((B, 4), dtype=torch.float32, device=dev)
            elif shuf_step is not None:
                z4_rec = shuf_step
            elif wid == "pond_v5":
                z4_rec = torch.stack([pw.last_food, pw.last_food, pw.last_poison, pw.last_poison], dim=1)
            elif wid == "pond_satiety":
                z4_rec = torch.stack([pw.last_good, pw.last_good, pw.last_bad, pw.last_bad], dim=1)
            else:
                z4_rec = torch.stack([pw.last_relief, pw.last_relief, pw.last_distress, pw.last_distress], dim=1)
            intero_trace[:, step_i] = z4_rec

        if wid == "pond_v5":
            x_t = pw.obs(
                omit_sens=f_omit_sens,
                omit_ctx=f_omit_ctx,
                omit_intero=f_omit_intero,
                shuf_intero_val=shuf_step,
                no_fog=f_no_fog,
            )
        elif wid == "pond_satiety":
            x_t = pw.obs(
                omit_sens=f_omit_sens,
                omit_satiety=f_omit_ctx,
                omit_ctx=f_omit_ctx,
                omit_intero=f_omit_intero,
                omit_body=f_omit_body,
                shuf_intero_val=shuf_step,
            )
        else:
            x_t = pw.obs(
                omit_sens=f_omit_sens,
                omit_ctx=f_omit_ctx,
                omit_intero=f_omit_intero,
                omit_body=f_omit_body,
                shuf_intero_val=shuf_step,
            )

        # 2) Forward Brain Step
        h_in = torch.cat([x_t, h], dim=1)
        if am == ACT_LIF:
            p_s_new = om_lam_pre * p_src[:, :P_DIM] + lam_pre_c * x_t
            p_in = torch.cat([p_s_new, p_src[:, P_DIM:]], dim=1)
        else:
            p_s_new = None
            p_in = h_in

        nb_src = (nb_cur & 0xFFF).to(torch.long)
        nb_src_flat = nb_src.reshape(B, n_tis * k_in)
        is_inh = (nb_cur & (1 << 18)) != 0
        h_i = torch.gather(h_in, 1, nb_src_flat).view(B, n_tis, k_in)
        p_i = torch.gather(p_in, 1, nb_src_flat).view(B, n_tis, k_in) if am == ACT_LIF else h_i

        wh = W * h_i
        z_pos = torch.zeros((B, n_tis), dtype=torch.float32, device=dev)
        z_inh = torch.zeros((B, n_tis), dtype=torch.float32, device=dev)
        for r_i in range(k_in):
            wh_r = wh[:, :, r_i]
            z_pos = z_pos + torch.where(~is_inh[:, :, r_i], wh_r, 0.0)
            z_inh = z_inh + torch.where(is_inh[:, :, r_i], wh_r, 0.0)
        z_drv = s_W * (z_pos if f_ablate_inhib else (z_pos - z_inh))
        u_pre = decay_u * u + z_drv

        if am == ACT_BITANH:
            u_next = u_pre
            h_next = torch.tanh(u_next)
            p_tis_next = h_next
        elif am == ACT_POSTANH:
            u_next = u_pre
            h_next = torch.where(u_next > 0.0, torch.tanh(u_next), 0.0)
            p_tis_next = h_next
        else:
            h_next = (u_pre > 1.0).to(torch.float32)
            u_next = (1.0 - h_next) * u_pre
            p_tis_next = om_lam_pre * p_src[:, P_DIM:] + lam_pre_c * h_next

        if les_tis is not None:
            u_next = torch.where(les_tis, 0.0, u_next)
            h_next = torch.where(les_tis, 0.0, h_next)
            p_tis_next = torch.where(les_tis, 0.0, p_tis_next)

        dh = h_next - h
        u = u_next
        h = h_next
        p_src = torch.cat([p_s_new if p_s_new is not None else x_t, p_tis_next], dim=1)

        if return_live_stats:
            h_m = h[:, :nm]
            h_ma = h_m.abs()
            ever_active |= h_ma > 1e-4
            fire_cnt += (h_ma > 1e-3).to(torch.float32)
            sat_cnt += (h_ma > 0.95).to(torch.float32)
            if t >= 1 or (t_done0 == 0 and run_ticks == 1):
                hi99_cnt += (h_m > 0.99).to(torch.float32)
                hi99_ticks += 1
            h_pre_m = h_i[:, :nm, :]
            act_pair_cnt += ((h_ma[:, :, None] > 1e-3) & (h_pre_m.abs() > 1e-3)).to(torch.float32).sum(dim=(1, 2))
            nn_pair_cnt += ((h_m[:, :, None] < -1e-3) & (h_pre_m < -1e-3)).to(torch.float32).sum(dim=(1, 2))
            mot_max_abs = torch.maximum(mot_max_abs, h[:, nm : nm + A_PORTS].abs())

        # 3) World Physics Step
        m_phys = h[:, nm : nm + A_PORTS]
        if wid == "pond_v5":
            r_true, step_info = pw.step(m_phys, no_fog=f_no_fog)
        else:
            r_true, step_info = pw.step(m_phys)
        if rew_trace is not None:
            rew_trace[:, step_i] = r_true

        if traj_stride > 0 and t >= t_traj_first and ((t - t_traj_first) % traj_stride) == 0:
            rec_row: dict[str, torch.Tensor] = {
                "x": pw.x.clone(),
                "y": pw.y.clone(),
                "th": pw.th.clone(),
                "cx": pw.cx.clone(),
                "cy": pw.cy.clone(),
                "E": pw.E.clone(),
                "v_fog": step_info["v_fog"].clone(),
                "u_season": step_info["u_season"].clone(),
                "m_log": step_info["m_log"].clone(),
                "r": r_true.clone(),
            }
            if int(snippet_meta["traj_pack_dim"]) >= 30:
                if wid == "pond_satiety":
                    rec_row["s"] = step_info["s"].clone()
                    rec_row["dH"] = step_info["dH"].clone()
                else:
                    rec_row["s1"] = step_info["s1"].clone()
                    rec_row["s2"] = step_info["s2"].clone()
            traj_recs.append(rec_row)

        # 4) 4-GLU + p_nuc + Rewiring Plasticity
        if eff_plastic:
            p_nuc = _reduce_pnuc_tree_torch(pi_nuc4[:, :nm, :], p_tis_next[:, :nm], inv_pi_sum)
            g0 = 0.5 * (p_tis_next[:, nm + 4] + p_tis_next[:, nm + 5])
            g1 = 0.5 * (p_tis_next[:, nm + 6] + p_tis_next[:, nm + 7])
            if f_zero_semi:
                p_nuc = torch.zeros_like(p_nuc)
            if f_zero_glob:
                g0 = torch.zeros_like(g0)
                g1 = torch.zeros_like(g1)
            if g0_trace is not None:
                g0_trace[:, step_i] = g0
                g1_trace[:, step_i] = g1
                pnuc_trace[:, step_i] = p_nuc

            m_semi = (
                pi_nuc4[..., 0] * p_nuc[:, 0:1] + pi_nuc4[..., 1] * p_nuc[:, 1:2]
            ) + (
                pi_nuc4[..., 2] * p_nuc[:, 2:3] + pi_nuc4[..., 3] * p_nuc[:, 3:4]
            )
            t12a = W_a[..., 1] * h_next[:, :, None] + W_a[..., 2] * dh[:, :, None]
            t45a = W_a[..., 4] * g0[:, None, None] + W_a[..., 5] * g1[:, None, None]
            pre_inv_a = (t12a + (W_a[..., 3] * m_semi[:, :, None] + t45a)) + (b_a + beta_node)

            t12b = W_b[..., 1] * h_next[:, :, None] + W_b[..., 2] * dh[:, :, None]
            t45b = W_b[..., 4] * g0[:, None, None] + W_b[..., 5] * g1[:, None, None]
            pre_inv_b = (t12b + (W_b[..., 3] * m_semi[:, :, None] + t45b)) + b_b

            sample_gate_now = (gate_samples is not None) and ((t % g_stride) == 0)
            if sample_gate_now:
                tick_fe: list[torch.Tensor] = []
                tick_fw: list[torch.Tensor] = []
                tick_ie: list[torch.Tensor] = []
                tick_iw: list[torch.Tensor] = []
                tick_ur: list[torch.Tensor] = []

            for r in range(k_in):
                pk_r = nb_cur[:, :, r]
                src_r = (pk_r & 0xFFF).to(torch.long)
                inh_r = (pk_r & (1 << 18)) != 0
                pi_r = torch.gather(p_in, 1, src_r)
                v0 = torch.where(inh_r, -pi_r, pi_r)
                er = e[:, :, r]
                wr = W[:, :, r]

                pea = (W_a[..., 0] * v0[:, :, None] + W_a[..., 6] * er[:, :, None]) + W_a[..., 7] * wr[:, :, None]
                peb = (W_b[..., 0] * v0[:, :, None] + W_b[..., 6] * er[:, :, None]) + W_b[..., 7] * wr[:, :, None]
                q = torch.tanh(pre_inv_a + pea) * torch.tanh(pre_inv_b + peb)

                pf0 = ((W_f[..., 0, 0] * q[..., 0] + W_f[..., 0, 1] * q[..., 1]) + (W_f[..., 0, 2] * q[..., 2] + W_f[..., 0, 3] * q[..., 3])) + b_fe[:, :, 0]
                pf1 = ((W_f[..., 1, 0] * q[..., 0] + W_f[..., 1, 1] * q[..., 1]) + (W_f[..., 1, 2] * q[..., 2] + W_f[..., 1, 3] * q[..., 3])) + b_fW[:, :, 0]
                f0 = torch.sigmoid(pf0)
                f1 = torch.sigmoid(pf1)

                pi0 = ((W_i[..., 0, 0] * q[..., 0] + W_i[..., 0, 1] * q[..., 1]) + (W_i[..., 0, 2] * q[..., 2] + W_i[..., 0, 3] * q[..., 3])) + b_i[..., 0]
                pi1 = ((W_i[..., 1, 0] * q[..., 0] + W_i[..., 1, 1] * q[..., 1]) + (W_i[..., 1, 2] * q[..., 2] + W_i[..., 1, 3] * q[..., 3])) + b_i[..., 1]
                i0 = torch.sigmoid(pi0)
                i1 = torch.sigmoid(pi1)

                ph0 = ((W_h[..., 0, 0] * q[..., 0] + W_h[..., 0, 1] * q[..., 1]) + (W_h[..., 0, 2] * q[..., 2] + W_h[..., 0, 3] * q[..., 3])) + b_h[..., 0]
                ph1 = ((W_h[..., 1, 0] * q[..., 0] + W_h[..., 1, 1] * q[..., 1]) + (W_h[..., 1, 2] * q[..., 2] + W_h[..., 1, 3] * q[..., 3])) + b_h[..., 1]
                s0 = torch.tanh(ph0)
                s1 = torch.tanh(ph1)

                e_upd = (f0 * er + i0 * s0).clamp(-1.0, 1.0)
                w_upd = (f1 * wr + i1 * s1).clamp(0.0, 1.0)

                u_rew_r: torch.Tensor | None = None
                if eff_rewire or sample_gate_now:
                    u_rew_r = ((w_rew[..., 0] * q[..., 0] + w_rew[..., 1] * q[..., 1]) + (w_rew[..., 2] * q[..., 2] + w_rew[..., 3] * q[..., 3])) + b_rew
                if sample_gate_now:
                    assert u_rew_r is not None
                    tick_fe.append(f0)
                    tick_fw.append(f1)
                    tick_ie.append(i0)
                    tick_iw.append(i1)
                    tick_ur.append(u_rew_r)

                if eff_rewire:
                    assert cand32_pk is not None and occ_mask is not None and u_rew_r is not None
                    do_rew = upd_node_mask & (u_rew_r > 0.0)
                    if bool(do_rew.any().item()):
                        b_l, j_l = torch.nonzero(do_rew, as_tuple=True)
                        c_old = ((pk_r[b_l, j_l] >> 12) & 0x1F).to(torch.int64)
                        occ_v = occ_mask[b_l, j_l]
                        ks = torch.arange(1, 32, dtype=torch.int64, device=dev)[None, :]
                        c_cands = (c_old[:, None] + ks) & 31
                        is_free = ((occ_v[:, None] >> c_cands) & 1) == 0
                        first_idx = torch.argmax(is_free.to(torch.int64), dim=1)
                        c_new = c_cands[torch.arange(len(b_l), device=dev), first_idx]
                        occ_mask[b_l, j_l] = (occ_v & (~(1 << c_old))) | (1 << c_new)
                        cpk = cand32_pk[b_l, j_l, c_new]
                        nb_cur[b_l, j_l, r] = (cpk & 0xFFF) | (c_new.to(torch.int32) << 12) | (((cpk >> 12) & 0x1) << 18)
                        e_upd = torch.where(do_rew, 0.0, e_upd)
                        w_upd = torch.where(do_rew, 0.0, w_upd)
                        if return_live_stats:
                            rew_last_tick[b_l, j_l, r] = t

                e[:, :, r] = torch.where(upd_node_mask, e_upd, er)
                W[:, :, r] = torch.where(upd_node_mask, w_upd, wr)

                if return_live_stats and eff_rewire:
                    rtk = rew_last_tick[:, :, r]
                    is_now = rtk == t
                    rewire_cnt += is_now.to(torch.float32).sum(dim=1)
                    in_win = (rtk >= 0) & (~is_now) & ((t - rtk) <= 200)
                    turned = in_win & (W[:, :, r] > 0.0)
                    rewire_to_active += turned.to(torch.float32).sum(dim=1)
                    rew_last_tick[:, :, r] = torch.where(
                        turned | ((rtk >= 0) & (~is_now) & ((t - rtk) > 200)),
                        -1,
                        rtk,
                    )
            if sample_gate_now:
                assert gate_samples is not None
                gate_samples["f_e"].append(torch.stack(tick_fe, dim=-1).detach().cpu())
                gate_samples["f_W"].append(torch.stack(tick_fw, dim=-1).detach().cpu())
                gate_samples["i_e"].append(torch.stack(tick_ie, dim=-1).detach().cpu())
                gate_samples["i_W"].append(torch.stack(tick_iw, dim=-1).detach().cpu())
                gate_samples["u_rew"].append(torch.stack(tick_ur, dim=-1).detach().cpu())
        else:
            if g0_trace is not None:
                g0_trace[:, step_i] = 0.0
                g1_trace[:, step_i] = 0.0
                pnuc_trace[:, step_i] = 0.0

        if return_live_stats:
            pos_edge_sum += (W > 0.0).to(torch.float32).sum(dim=(1, 2))
            sil_edge_sum += (W == 0.0).to(torch.float32).sum(dim=(1, 2))

        # 5) End-of-tick zero_h ablation hook
        hit_zero_h: torch.Tensor | None = None
        if wid == "pond_v5" and f_zero_h_fog and (not f_no_fog):
            phi_fog = pb_exp.phi_fog.to(torch.int64)
            hit_zero_h = ((t + 1 + phi_fog) % 120) == 80
        elif wid in ("pond_homeostat", "pond_satiety") and f_zero_h_mid and t > 0 and (t % (V52_ZERO_H_PERIOD if wid == "pond_satiety" else V51_ZERO_H_PERIOD)) == 0:
            hit_zero_h = torch.ones((B,), dtype=torch.bool, device=dev)

        if hit_zero_h is not None and bool(hit_zero_h.any().item()):
            m_hid = torch.ones((n_tis,), dtype=torch.bool, device=dev)
            m_hid[nm : nm + A_PORTS] = False
            mask2 = hit_zero_h[:, None] & m_hid[None, :]
            u = torch.where(mask2, 0.0, u)
            h = torch.where(mask2, 0.0, h)
            p_src[:, P_DIM:] = torch.where(mask2, 0.0, p_src[:, P_DIM:])

    out: dict[str, Any] = dict(pw.summary())
    out["backend"] = "torch"
    if rew_trace is not None:
        out["rew_trace"] = rew_trace
    if intero_trace is not None:
        out["intero_trace"] = intero_trace
    if g0_trace is not None:
        out["g0_trace"] = g0_trace
        out["g1_trace"] = g1_trace
        out["p_nuc_trace"] = pnuc_trace
    if traj_stride > 0:
        if traj_recs:
            out["traj"] = {k: torch.stack([row[k] for row in traj_recs], dim=1).contiguous() for k in traj_recs[0]}
        else:
            traj_empty: dict[str, torch.Tensor] = {
                "x": torch.empty((B, 0), dtype=torch.float32, device=dev),
                "y": torch.empty((B, 0), dtype=torch.float32, device=dev),
                "th": torch.empty((B, 0), dtype=torch.float32, device=dev),
                "cx": torch.empty((B, 0, N_BLOBS), dtype=torch.float32, device=dev),
                "cy": torch.empty((B, 0, N_BLOBS), dtype=torch.float32, device=dev),
                "E": torch.empty((B, 0, N_BLOBS), dtype=torch.float32, device=dev),
                "v_fog": torch.empty((B, 0), dtype=torch.float32, device=dev),
                "u_season": torch.empty((B, 0), dtype=torch.float32, device=dev),
                "m_log": torch.empty((B, 0, A_PORTS), dtype=torch.float32, device=dev),
                "r": torch.empty((B, 0), dtype=torch.float32, device=dev),
            }
            if int(snippet_meta["traj_pack_dim"]) >= 30:
                if wid == "pond_satiety":
                    traj_empty["s"] = torch.empty((B, 0), dtype=torch.float32, device=dev)
                    traj_empty["dH"] = torch.empty((B, 0), dtype=torch.float32, device=dev)
                else:
                    traj_empty["s1"] = torch.empty((B, 0), dtype=torch.float32, device=dev)
                    traj_empty["s2"] = torch.empty((B, 0), dtype=torch.float32, device=dev)
            out["traj"] = traj_empty
    if return_final_state:
        fs: dict[str, Any] = {
            "u": u,
            "h": h,
            "p": p_src,
            "e": e,
            "W": W,
            "nb_pk": nb_cur,
            "pond_state": pw.get_state(),
            "world_id": wid,
        }
        if return_live_stats and eff_rewire:
            fs["rew_last_tick"] = rew_last_tick
        out["final_state"] = fs
    if return_live_stats:
        denom_tn = float(max(1, run_ticks * nm))
        denom_et = float(max(1, run_ticks * n_tis * k_in))
        denom_h99 = float(max(1, hi99_ticks))
        out["live_stats"] = {
            "alive_frac": ever_active.to(torch.float32).mean(dim=1),
            "firing_density": fire_cnt.sum(dim=1) / denom_tn,
            "always_1_frac": ((hi99_cnt / denom_h99) > 0.95).to(torch.float32).mean(dim=1),
            "sat_frac": sat_cnt.sum(dim=1) / denom_tn,
            "neg_neg_frac": nn_pair_cnt / act_pair_cnt.clamp_min(1.0),
            "dw_active_frac": ((W - w_ref_init).abs() > 1e-4).to(torch.float32).mean(dim=(1, 2)),
            "mot_dead_port_frac": (mot_max_abs <= 1e-4).to(torch.float32).mean(dim=1),
            "mot_alive_frac": (mot_max_abs.amax(dim=1) > 1e-4).to(torch.float32),
            "rewire_cnt": rewire_cnt,
            "rewire_to_active": rewire_to_active,
            "rewire_to_active_rate": torch.where(rewire_cnt > 0.0, rewire_to_active / rewire_cnt.clamp_min(1.0), torch.zeros_like(rewire_cnt)),
            "active_pos": pos_edge_sum / denom_et,
            "silent_zero": sil_edge_sum / denom_et,
            "final_active_pos": (W > 0.0).to(torch.float32).mean(dim=(1, 2)),
            "final_silent_zero": (W == 0.0).to(torch.float32).mean(dim=(1, 2)),
        }
    if gate_samples is not None:
        n_samp_ticks = len(gate_samples["f_e"])
        if not eff_plastic or n_samp_ticks == 0:
            out["gate_stats"] = {
                "n_sampled_ticks": 0,
                "gate_sample_stride": int(g_stride),
                "overall": {},
                "exc": {},
                "inhib": {},
            }
        else:
            overall_s = _summarize_v5_gate_samples(gate_samples, upd_node_mask)
            nt_t = node_type.to(device=dev, dtype=torch.int32)
            exc_m = upd_node_mask & (nt_t == TYPE_EXC)
            inh_m = upd_node_mask & (nt_t == TYPE_INHIB)
            out["gate_stats"] = {
                "n_sampled_ticks": int(n_samp_ticks),
                "gate_sample_stride": int(g_stride),
                "overall": overall_s,
                "exc": _summarize_v5_gate_samples(gate_samples, exc_m),
                "inhib": _summarize_v5_gate_samples(gate_samples, inh_m),
            }
    return out


def _run_v5_rollout_torch_standalone_ref(
    pond_batch: Any,
    *,
    world_id: str = "pond_v5",
    **kwargs: Any,
) -> dict[str, Any]:
    """Backward-compatible alias delegating to unified `run_v5_rollout_torch`."""
    return run_v5_rollout_torch(pond_batch, world_id=str(world_id), **kwargs)


def _run_v51_rollout_torch_standalone_ref(
    pond_batch: Any,
    *,
    body_mode: int | str = BODY_FISH,
    world_id: str = "pond_homeostat",
    **kwargs: Any,
) -> dict[str, Any]:
    """Backward-compatible alias running `run_v5_rollout_torch` against `pond_homeostat`."""
    return run_v5_rollout_torch(pond_batch, body_mode=body_mode, world_id=str(world_id), **kwargs)


def _run_v52_rollout_torch_standalone_ref(
    pond_batch: Any,
    *,
    body_mode: int | str = BODY_FISH,
    world_id: str = "pond_satiety",
    **kwargs: Any,
) -> dict[str, Any]:
    """Convenience wrapper running `run_v5_rollout_torch` against `pond_satiety`."""
    return run_v5_rollout_torch(pond_batch, body_mode=body_mode, world_id=str(world_id), **kwargs)


# ---------------------------------------------------------------------------
# Synthetic Parity & Dual-Perm Verification Suite (Both Worlds)
# ---------------------------------------------------------------------------


def _make_synthetic_v5_problem(
    *,
    world_id: str = "pond_v5",
    B: int = 4,
    n_mid: int = 192,
    T: int = 64,
    body_mode: int = BODY_FISH,
    act_mode: int = ACT_BITANH,
    rewire_mode: bool = True,
    seed: int = 42,
    device: torch.device = torch.device("cuda"),
) -> dict[str, Any]:
    """Build deterministic synthetic brain+world rollout problem on `device` for `world_id`."""
    rng = torch.Generator(device="cpu").manual_seed(int(seed))
    wid = str(world_id).strip()
    bm_str = "fish" if int(body_mode) == BODY_FISH else "jelly"
    world_entry = get_world(wid)
    pb = world_entry.build_batch(
        [int(seed) * 100 + i for i in range(B)],
        body_mode=bm_str,
        total_ticks=max(int(T), 4000 if wid in ("pond_homeostat", "pond_satiety") else int(T)),
        device=device,
    )
    n_tis = int(n_mid) + N_OUT
    n_src = P_DIM + n_tis

    nt = (torch.rand((B, n_tis), generator=rng) < 0.25).to(torch.int32)
    nt[:, n_mid:] = 0
    ek_src = torch.cat([torch.zeros((B, P_DIM), dtype=torch.int32), nt], dim=1)

    pos = torch.randn((B, n_src, 3), generator=rng, dtype=torch.float32) * 0.4
    z_emb = torch.randn((B, n_src, 3), generator=rng, dtype=torch.float32) * 0.5
    gd = torch.full((B,), 0.8, dtype=torch.float32)
    w1 = torch.randn((B, 5, 10), generator=rng, dtype=torch.float32) * 0.15
    b1 = torch.randn((B, 5), generator=rng, dtype=torch.float32) * 0.05
    w2a = torch.randn((B, 5), generator=rng, dtype=torch.float32) * 0.1
    w2mu = torch.randn((B, 5), generator=rng, dtype=torch.float32) * 0.15
    b2 = torch.randn((B, 2), generator=rng, dtype=torch.float32) * 0.05

    nb_pk, cand32_pk, mu0 = run_v5_develop_wire_cuda(
        pos.to(device), z_emb.to(device), gd.to(device),
        w1.to(device), b1.to(device), w2a.to(device), w2mu.to(device), b2.to(device),
        ek_src.to(device), n_mid=n_mid,
    )

    W_init = (mu0 + 0.15 * torch.randn((B, n_tis, K_IN), generator=rng, dtype=torch.float32).to(device)).clamp(0.0, 1.0)
    lam_u = torch.empty((B, n_tis), dtype=torch.float32).uniform_(0.15, 0.55, generator=rng)
    s_W = torch.empty((B, n_tis), dtype=torch.float32).uniform_(0.60, 1.15, generator=rng)
    b_fe = torch.randn((B, n_tis), generator=rng, dtype=torch.float32) * 0.2
    b_fW = torch.randn((B, n_tis), generator=rng, dtype=torch.float32) * 0.2
    n_dyn4 = torch.stack([lam_u, s_W, b_fe, b_fW], dim=-1).to(device)
    n_film4 = (torch.randn((B, n_tis, 4), generator=rng, dtype=torch.float32) * 0.2).to(device)

    pi_logits = torch.randn((B, n_tis, 4), generator=rng, dtype=torch.float32) * 1.1
    pi_nuc4 = torch.softmax(pi_logits, dim=-1).to(device)
    inv_pi_sum = 1.0 / pi_nuc4[:, :n_mid, :].sum(dim=1).clamp_min(1e-6)

    plast_w = (torch.randn((B, 2, PLAST_DIM), generator=rng, dtype=torch.float32) * 0.25).to(device)
    if rewire_mode:
        # Bias u_rew above zero slightly on early ticks so synthetic tests actively exercise rewiring
        plast_w[:, :, 104] = 0.65

    g_lam_pre = torch.empty((B,), dtype=torch.float32).uniform_(0.15, 0.45, generator=rng).to(device)
    return {
        "pond_batch": pb,
        "nb_pk": nb_pk,
        "cand32_pk": cand32_pk,
        "node_type": nt.to(device),
        "W_init": W_init,
        "n_dyn4": n_dyn4,
        "n_film4": n_film4,
        "pi_nuc4": pi_nuc4,
        "inv_pi_sum": inv_pi_sum,
        "plast_w": plast_w,
        "g_lam_pre": g_lam_pre,
        "n_mid": int(n_mid),
        "body_mode": int(body_mode),
        "act_mode": int(act_mode),
        "rewire_mode": bool(rewire_mode),
    }


def _verify_dev_wire_parity(dev: torch.device, n_mids: tuple[int, ...]) -> float:
    """Verify fused CUDA dev-wire output matches FP32 PyTorch exact Euclidean/f_wire reference."""
    max_dw_mu_diff = 0.0
    for nm_dw in n_mids:
        rng_dw = torch.Generator(device="cpu").manual_seed(9000 + nm_dw)
        b_dw = 3
        n_tis_dw = nm_dw + N_OUT
        n_src_dw = P_DIM + n_tis_dw
        pos_cpu = torch.randn((b_dw, n_src_dw, 3), generator=rng_dw, dtype=torch.float32)
        z_cpu = torch.randn((b_dw, n_src_dw, 3), generator=rng_dw, dtype=torch.float32)
        gd_cpu = torch.full((b_dw,), 0.85, dtype=torch.float32)
        w1_cpu = torch.randn((b_dw, 5, 10), generator=rng_dw, dtype=torch.float32) * 0.2
        b1_cpu = torch.randn((b_dw, 5), generator=rng_dw, dtype=torch.float32) * 0.1
        w2a_cpu = torch.randn((b_dw, 5), generator=rng_dw, dtype=torch.float32) * 0.2
        w2mu_cpu = torch.randn((b_dw, 5), generator=rng_dw, dtype=torch.float32) * 0.2
        b2_cpu = torch.randn((b_dw, 2), generator=rng_dw, dtype=torch.float32) * 0.05
        ek_cpu = (torch.rand((b_dw, n_src_dw), generator=rng_dw) < 0.25).to(torch.int32)
        ek_cpu[:, :P_DIM] = 0
        ek_cpu[:, P_DIM + nm_dw :] = 0

        d2_ref = ((pos_cpu[:, P_DIM:, None, :] - pos_cpu[:, None, :, :]) ** 2).sum(dim=-1)
        idx_j = torch.arange(n_tis_dw)[:, None]
        idx_s = torch.arange(n_src_dw)[None, :]
        d2_ref[:, idx_s == (P_DIM + idx_j)] = float("inf")
        d2_ref[:, (idx_j >= nm_dw) & (idx_s < P_DIM)] = float("inf")
        rb32 = torch.arange(n_src_dw, dtype=torch.float32) * 1e-12
        _, cand_src_ref = torch.topk(d2_ref + rb32[None, None, :], K_CAND, dim=-1, largest=False, sorted=True)
        cand_kind_ref = torch.gather(ek_cpu[:, None, :].expand(b_dw, n_tis_dw, n_src_dw), 2, cand_src_ref)
        cand32_ref = (cand_kind_ref << 12) | cand_src_ref.to(torch.int32)

        cand_d2_ref = torch.gather(d2_ref, 2, cand_src_ref)
        cand_d_ref = torch.sqrt(cand_d2_ref)
        d_tilde = cand_d_ref / cand_d_ref.mean(dim=-1, keepdim=True).clamp_min(1e-8)
        c_ar = torch.arange(b_dw)[:, None, None]
        dx_ref = pos_cpu[:, P_DIM:, None, :] - pos_cpu[c_ar, cand_src_ref]
        inv_d = torch.where(cand_d2_ref > 1e-12, torch.rsqrt(cand_d2_ref.clamp_min(1e-12)), torch.zeros_like(cand_d2_ref))
        u_cand = dx_ref * inv_d[..., None]
        e_cand = torch.cat(
            [z_cpu[c_ar, cand_src_ref], z_cpu[:, P_DIM:, None, :].expand(b_dw, n_tis_dw, K_CAND, 3), u_cand, d_tilde[..., None]],
            dim=-1,
        )
        hid = torch.tanh(torch.einsum("bnki,bhi->bnkh", e_cand, w1_cpu) + b1_cpu[:, None, None, :])
        da_ref = torch.einsum("bnkh,bh->bnk", hid, w2a_cpu) + b2_cpu[:, 0][:, None, None]
        dmu_ref = torch.einsum("bnkh,bh->bnk", hid, w2mu_cpu) + b2_cpu[:, 1][:, None, None]
        rb = torch.arange(K_CAND, dtype=torch.float32) * (1e-5 / float(K_CAND))
        sc_ref = -gd_cpu[:, None, None] * d_tilde + da_ref - rb[None, None, :]
        _, sel_ref = torch.topk(sc_ref, K_IN, dim=-1, largest=True, sorted=True)
        win_src_ref = torch.gather(cand_src_ref, 2, sel_ref).to(torch.int32)
        win_kind_ref = torch.gather(cand_kind_ref, 2, sel_ref).to(torch.int32)
        nb_ref = (win_kind_ref << 18) | (sel_ref.to(torch.int32) << 12) | win_src_ref
        mu_ref = torch.gather(dmu_ref, 2, sel_ref)

        nb_cu, c32_cu, mu_cu = run_v5_develop_wire_cuda(
            pos_cpu.to(dev), z_cpu.to(dev), gd_cpu.to(dev),
            w1_cpu.to(dev), b1_cpu.to(dev), w2a_cpu.to(dev), w2mu_cpu.to(dev), b2_cpu.to(dev),
            ek_cpu.to(dev), n_mid=nm_dw,
        )
        assert torch.equal(c32_cu.cpu(), cand32_ref), f"cand32_pk mismatch at n_mid={nm_dw}"
        assert torch.equal(nb_cu.cpu(), nb_ref), f"nb_pk mismatch at n_mid={nm_dw}"
        mu_d = float((mu_cu.cpu() - mu_ref).abs().max().item())
        assert mu_d < 1e-5, f"dev_wire mu diff={mu_d:.3e} at n_mid={nm_dw}"
        max_dw_mu_diff = max(max_dw_mu_diff, mu_d)
    return max_dw_mu_diff


def _verify_dual_perm_world(
    *,
    world_id: str,
    n_mid: int,
    dev: torch.device,
    gpu_profile: str,
    act_modes: tuple[int, ...],
) -> float:
    """Assert exact `0.0` dual port-permutation invariance across bodies/activations in `world_id`."""
    wid = str(world_id).strip()
    world_entry = get_world(wid)
    supported_bodies = [BODY_MAP[b] for b in world_entry.spec.supported_bodies if b in BODY_MAP]

    rng_dp = torch.Generator(device="cpu").manual_seed(515151)
    tau_s = torch.randperm(P_DIM, generator=rng_dp, dtype=torch.long).to(dev)
    tau_m = torch.randperm(A_PORTS, generator=rng_dp, dtype=torch.long).to(dev)

    n_tis = int(n_mid) + N_OUT
    src_remap = torch.arange(P_DIM + n_tis, dtype=torch.int32, device=dev)
    src_remap[:P_DIM] = tau_s.to(torch.int32)
    src_remap[P_DIM + int(n_mid) : P_DIM + int(n_mid) + A_PORTS] = (P_DIM + int(n_mid)) + tau_m.to(torch.int32)
    row_perm = torch.arange(n_tis, dtype=torch.long, device=dev)
    row_perm[int(n_mid) : int(n_mid) + A_PORTS] = int(n_mid) + tau_m
    inv_row_perm = torch.empty_like(row_perm)
    inv_row_perm[row_perm] = torch.arange(n_tis, dtype=torch.long, device=dev)

    def _remap_pk(pk: torch.Tensor) -> torch.Tensor:
        src = (pk & 0xFFF).to(torch.long)
        tags = pk & (~0xFFF)
        return (src_remap[src] | tags).index_select(1, inv_row_perm).contiguous()

    max_dp = 0.0
    for bm_id in supported_bodies:
        bm_str = "fish" if bm_id == BODY_FISH else "jelly"
        pb = world_entry.build_batch(
            [101, 202, 303, 404],
            body_mode=bm_str,
            total_ticks=4000 if wid in ("pond_homeostat", "pond_satiety") else 240,
            device=dev,
        )
        pb_perm = world_entry.permute_ports(pb, tau_s, tau_m)
        for am_id in act_modes:
            prob_dp = _make_synthetic_v5_problem(
                world_id=wid, B=4, n_mid=n_mid, T=240,
                body_mode=bm_id, act_mode=am_id, rewire_mode=True, seed=9200 + bm_id * 13 + am_id, device=dev,
            )
            prob_dp["pond_batch"] = pb
            prob_dp_p = dict(prob_dp)
            prob_dp_p["pond_batch"] = pb_perm
            prob_dp_p["nb_pk"] = _remap_pk(prob_dp["nb_pk"])
            prob_dp_p["cand32_pk"] = _remap_pk(prob_dp["cand32_pk"])
            for tkey in ("W_init", "node_type", "n_dyn4", "n_film4", "pi_nuc4"):
                prob_dp_p[tkey] = prob_dp[tkey].index_select(1, inv_row_perm).contiguous()

            out_a = run_v5_rollout_cuda(
                **prob_dp, world_id=wid, total_ticks=240, plastic=True, return_rew_trace=True, gpu_profile=gpu_profile
            )
            out_b = run_v5_rollout_cuda(
                **prob_dp_p, world_id=wid, total_ticks=240, plastic=True, return_rew_trace=True, gpu_profile=gpu_profile
            )
            d_dp = max(
                float((out_a["j_life"] - out_b["j_life"]).abs().max().item()),
                float((out_a["rew_trace"] - out_b["rew_trace"]).abs().max().item()),
            )
            assert d_dp == 0.0, f"dual_perm_diff != 0.0 on {wid} body={bm_id} act={am_id}: {d_dp}"
            max_dp = max(max_dp, d_dp)
    return max_dp


def verify_v5_cuda_parity(
    *,
    world_id: str = "pond_v5",
    device: torch.device | str = "cuda",
    n_mid: int = 192,
    n_ticks: int = 96,
    gpu_profile: str = "auto",
    verbose: bool = True,
) -> dict[str, Any]:
    """Verify stitched NVRTC CUDA rollout parity (`< 1e-5`), zero spill, chunk==0.0, and dual-perm==0.0.

    Supports ``world_id="pond_v5"``, ``"pond_homeostat"``, ``"pond_satiety"``, ``"both"``, or ``"all"``.
    """
    enforce_pure_fp32()
    dev = torch.device(device)
    assert dev.type == "cuda" and torch.cuda.is_available(), "verify_v5_cuda_parity requires CUDA"
    t0 = time.perf_counter()

    req_wid = str(world_id).strip()
    if req_wid == "both":
        rep_v5 = verify_v5_cuda_parity(
            world_id="pond_v5", device=dev, n_mid=n_mid, n_ticks=n_ticks, gpu_profile=gpu_profile, verbose=verbose
        )
        rep_v51 = verify_v5_cuda_parity(
            world_id="pond_homeostat", device=dev, n_mid=n_mid, n_ticks=n_ticks, gpu_profile=gpu_profile, verbose=verbose
        )
        return {
            "passed": bool(rep_v5["passed"] and rep_v51["passed"]),
            "world_id": "both",
            "pond_v5": rep_v5,
            "pond_homeostat": rep_v51,
            "max_diff": max(rep_v5["max_diff"], rep_v51["max_diff"]),
            "dual_perm_max_diff": max(rep_v5["dual_perm_max_diff"], rep_v51["dual_perm_max_diff"]),
            "chunk_state_diff": max(rep_v5["chunk_state_diff"], rep_v51["chunk_state_diff"]),
            "wall_sec": round(time.perf_counter() - t0, 2),
        }
    if req_wid == "all":
        rep_v5 = verify_v5_cuda_parity(
            world_id="pond_v5", device=dev, n_mid=n_mid, n_ticks=n_ticks, gpu_profile=gpu_profile, verbose=verbose
        )
        rep_v51 = verify_v5_cuda_parity(
            world_id="pond_homeostat", device=dev, n_mid=n_mid, n_ticks=n_ticks, gpu_profile=gpu_profile, verbose=verbose
        )
        rep_v52 = verify_v5_cuda_parity(
            world_id="pond_satiety", device=dev, n_mid=n_mid, n_ticks=n_ticks, gpu_profile=gpu_profile, verbose=verbose
        )
        return {
            "passed": bool(rep_v5["passed"] and rep_v51["passed"] and rep_v52["passed"]),
            "world_id": "all",
            "pond_v5": rep_v5,
            "pond_homeostat": rep_v51,
            "pond_satiety": rep_v52,
            "max_diff": max(rep_v5["max_diff"], rep_v51["max_diff"], rep_v52["max_diff"]),
            "dual_perm_max_diff": max(
                rep_v5["dual_perm_max_diff"], rep_v51["dual_perm_max_diff"], rep_v52["dual_perm_max_diff"]
            ),
            "chunk_state_diff": max(
                rep_v5["chunk_state_diff"], rep_v51["chunk_state_diff"], rep_v52["chunk_state_diff"]
            ),
            "wall_sec": round(time.perf_counter() - t0, 2),
        }

    wid = req_wid
    probe_rep = probe_all_v5_kernels(world_id=wid, n_mids=V5_N_MIDS, gpu_profile=gpu_profile, device=dev, verbose=verbose)
    assert probe_rep["all_zero_spill"], f"Zero-spill gate failed on {wid}"

    max_dw_mu_diff = _verify_dev_wire_parity(dev, V5_N_MIDS)
    world_entry = get_world(wid)
    supported_bodies = [BODY_MAP[b] for b in world_entry.spec.supported_bodies if b in BODY_MAP]
    act_list = (ACT_POSTANH, ACT_LIF) if wid in ("pond_homeostat", "pond_satiety") else (ACT_BITANH, ACT_POSTANH, ACT_LIF)
    wire_list = (True,) if wid in ("pond_homeostat", "pond_satiety") else (False, True)

    max_pos_diff = 0.0
    max_rew_diff = 0.0
    max_w_diff = 0.0
    max_e_diff = 0.0
    max_chunk_diff = 0.0
    max_mod_diff = 0.0
    arm_reports: dict[str, dict[str, float]] = {}

    for bm_id in supported_bodies:
        bm_name = "fish" if bm_id == BODY_FISH else "jelly"
        for am_id in act_list:
            am_name = ("bitanh", "postanh", "lif")[am_id]
            for rw_flag in wire_list:
                rw_name = "rewire" if rw_flag else "static"
                arm_name = f"{wid}_{bm_name}_{am_name}_{rw_name}"
                prob = _make_synthetic_v5_problem(
                    world_id=wid, B=4, n_mid=n_mid, T=n_ticks,
                    body_mode=bm_id, act_mode=am_id, rewire_mode=rw_flag,
                    seed=1000 + bm_id * 31 + am_id * 7 + int(rw_flag), device=dev,
                )
                r_pt = run_v5_rollout_torch(
                    **prob, world_id=wid, total_ticks=n_ticks, plastic=True,
                    return_rew_trace=True, return_intero_trace=True, return_mod_trace=True,
                    return_final_state=True, return_live_stats=True,
                )
                r_cu = run_v5_rollout_cuda(
                    **prob, world_id=wid, total_ticks=n_ticks, plastic=True,
                    return_rew_trace=True, return_intero_trace=True, return_mod_trace=True,
                    return_final_state=True, return_live_stats=True, gpu_profile=gpu_profile,
                )

                fs_pt, fs_cu = r_pt["final_state"], r_cu["final_state"]
                ps_pt, ps_cu = fs_pt["pond_state"], fs_cu["pond_state"]
                d_pos = max(
                    float((ps_pt["x"] - ps_cu["x"]).abs().max().item()),
                    float((ps_pt["y"] - ps_cu["y"]).abs().max().item()),
                )
                if "s1" in ps_pt and "s1" in ps_cu:
                    d_pos = max(
                        d_pos,
                        float((ps_pt["s1"] - ps_cu["s1"]).abs().max().item()),
                        float((ps_pt["s2"] - ps_cu["s2"]).abs().max().item()),
                    )
                if "s" in ps_pt and "s" in ps_cu:
                    d_pos = max(
                        d_pos,
                        float((ps_pt["s"] - ps_cu["s"]).abs().max().item()),
                        float((r_pt["j_life"] - r_cu["j_life"]).abs().max().item()),
                    )
                d_rew = float((r_pt["rew_trace"] - r_cu["rew_trace"]).abs().max().item())
                d_w = float((fs_pt["W"] - fs_cu["W"]).abs().max().item())
                d_e = float((fs_pt["e"] - fs_cu["e"]).abs().max().item())
                d_int = float((r_pt["intero_trace"] - r_cu["intero_trace"]).abs().max().item())
                d_mod = max(
                    float((r_pt["g0_trace"] - r_cu["g0_trace"]).abs().max().item()),
                    float((r_pt["g1_trace"] - r_cu["g1_trace"]).abs().max().item()),
                    float((r_pt["p_nuc_trace"] - r_cu["p_nuc_trace"]).abs().max().item()),
                )
                d_live = max(
                    float((r_pt["live_stats"][lk] - r_cu["live_stats"][lk]).abs().max().item())
                    for lk in r_pt["live_stats"]
                )
                assert torch.equal(fs_pt["nb_pk"], fs_cu["nb_pk"]), f"nb_pk mismatch on {arm_name}"
                if rw_flag:
                    assert float(r_cu["live_stats"]["rewire_cnt"].sum().item()) > 0.0, (
                        f"Expected active rewiring (>0) on {arm_name}"
                    )

                k_half = n_ticks // 2
                c1 = run_v5_rollout_cuda(
                    **prob, world_id=wid, total_ticks=k_half, plastic=True,
                    return_final_state=True, return_live_stats=True, gpu_profile=gpu_profile,
                )
                c2 = run_v5_rollout_cuda(
                    **prob, world_id=wid, total_ticks=n_ticks - k_half, plastic=True,
                    init_state=c1["final_state"], return_final_state=True, return_live_stats=True,
                    gpu_profile=gpu_profile,
                )
                ps_c2 = c2["final_state"]["pond_state"]
                chk_diffs = [
                    float((c2["j_life"] - r_cu["j_life"]).abs().max().item()),
                    float((c2["final_state"]["W"] - fs_cu["W"]).abs().max().item()),
                    float((c2["final_state"]["e"] - fs_cu["e"]).abs().max().item()),
                    float((ps_c2["x"] - ps_cu["x"]).abs().max().item()),
                    float((c2["final_state"]["nb_pk"] - fs_cu["nb_pk"]).abs().max().item()),
                ]
                for extra_k in (
                    "last_food", "last_poison", "s1", "s2", "last_relief", "last_distress",
                    "s", "last_good", "last_bad",
                ):
                    if extra_k in ps_c2 and extra_k in ps_cu:
                        chk_diffs.append(float((ps_c2[extra_k] - ps_cu[extra_k]).abs().max().item()))
                d_chk = max(chk_diffs)

                assert d_pos < 1e-5, f"PARITY FAIL {arm_name}: pos={d_pos}"
                assert d_rew < 1e-5, f"PARITY FAIL {arm_name}: rew={d_rew}"
                assert d_w < 1e-5, f"PARITY FAIL {arm_name}: W={d_w}"
                assert d_e < 1e-5, f"PARITY FAIL {arm_name}: e={d_e}"
                assert d_int < 1e-5, f"PARITY FAIL {arm_name}: intero={d_int}"
                assert d_mod < 1e-5, f"PARITY FAIL {arm_name}: mod={d_mod}"
                assert d_live < 1e-5, f"PARITY FAIL {arm_name}: live={d_live}"
                assert d_chk == 0.0, f"CHUNK FAIL {arm_name}: chk={d_chk}"

                max_pos_diff = max(max_pos_diff, d_pos)
                max_rew_diff = max(max_rew_diff, d_rew)
                max_w_diff = max(max_w_diff, d_w)
                max_e_diff = max(max_e_diff, d_e)
                max_mod_diff = max(max_mod_diff, d_mod)
                max_chunk_diff = max(max_chunk_diff, d_chk)
                arm_reports[arm_name] = {
                    "pos_diff": d_pos, "rew_diff": d_rew, "w_diff": d_w,
                    "e_diff": d_e, "mod_diff": d_mod, "live_diff": d_live, "chunk_diff": d_chk,
                }
                if verbose:
                    print(
                        f"  [PARITY {arm_name:34s}] pos={d_pos:.1e} rew={d_rew:.1e} "
                        f"W={d_w:.1e} e={d_e:.1e} mod={d_mod:.1e} chk={d_chk:.1e}",
                        flush=True,
                    )

    scale_max_diff = 0.0
    for nm_sc in V5_N_MIDS:
        prob_sc = _make_synthetic_v5_problem(
            world_id=wid, B=2, n_mid=nm_sc, T=40,
            body_mode=BODY_FISH, act_mode=ACT_LIF, rewire_mode=True, seed=3300 + nm_sc, device=dev,
        )
        rp_sc = run_v5_rollout_torch(
            **prob_sc, world_id=wid, total_ticks=40, plastic=True,
            return_rew_trace=True, return_mod_trace=True, return_final_state=True,
        )
        rc_sc = run_v5_rollout_cuda(
            **prob_sc, world_id=wid, total_ticks=40, plastic=True,
            return_rew_trace=True, return_mod_trace=True, return_final_state=True,
            chunk_trials=17, gpu_profile=gpu_profile,
        )
        d_sc = max(
            float((rp_sc["rew_trace"] - rc_sc["rew_trace"]).abs().max().item()),
            float((rp_sc["final_state"]["W"] - rc_sc["final_state"]["W"]).abs().max().item()),
            float((rp_sc["final_state"]["e"] - rc_sc["final_state"]["e"]).abs().max().item()),
            float((rp_sc["p_nuc_trace"] - rc_sc["p_nuc_trace"]).abs().max().item()),
        )
        assert torch.equal(rp_sc["final_state"]["nb_pk"], rc_sc["final_state"]["nb_pk"]), f"scale n={nm_sc} nb_pk mismatch"
        assert d_sc < 1e-5, f"Multi-scale parity FAIL {wid} n_mid={nm_sc}: diff={d_sc}"
        scale_max_diff = max(scale_max_diff, d_sc)

    abl_max_diff = 0.0
    rng_ab = torch.Generator(device="cpu").manual_seed(20261216)
    ablate_cases: list[dict[str, Any]] = [
        dict(plastic=False),
        dict(omit_sens=True),
        dict(omit_satiety=True) if wid == "pond_satiety" else dict(omit_ctx=True),
        dict(omit_intero=True),
        dict(freeze_mid_plast=True),
        dict(ablate_inhib=True),
        dict(zero_glob=True),
        dict(zero_semi=True),
        dict(no_rewire=True),
    ]
    if wid == "pond_v5":
        ablate_cases.extend([dict(no_fog=True), dict(zero_h_fog=True)])
    else:
        ablate_cases.extend([dict(omit_body=True), dict(zero_h_mid=True)])

    shuf_ext = torch.rand((4, n_ticks, 4), generator=rng_ab, dtype=torch.float32).to(dev) * 0.3
    les_m = (torch.rand((4, n_mid), generator=rng_ab) < 0.25).to(dev)
    ablate_cases.extend([dict(shuf_intero_ext=shuf_ext), dict(lesion_mask=les_m)])

    for am_id in (ACT_POSTANH, ACT_LIF):
        prob_ab = _make_synthetic_v5_problem(
            world_id=wid, B=4, n_mid=n_mid, T=n_ticks,
            body_mode=BODY_FISH, act_mode=am_id, rewire_mode=True, seed=700 + am_id, device=dev,
        )
        for sw_kw in ablate_cases:
            rp = run_v5_rollout_torch(
                **prob_ab, world_id=wid, total_ticks=n_ticks, return_rew_trace=True, return_final_state=True, **sw_kw
            )
            rc = run_v5_rollout_cuda(
                **prob_ab, world_id=wid, total_ticks=n_ticks, return_rew_trace=True, return_final_state=True,
                gpu_profile=gpu_profile, **sw_kw
            )
            d_ab = max(
                float((rp["rew_trace"] - rc["rew_trace"]).abs().max().item()),
                float((rp["final_state"]["W"] - rc["final_state"]["W"]).abs().max().item()),
                float((rp["final_state"]["e"] - rc["final_state"]["e"]).abs().max().item()),
                float((rp["final_state"]["pond_state"]["x"] - rc["final_state"]["pond_state"]["x"]).abs().max().item()),
            )
            assert torch.equal(rp["final_state"]["nb_pk"], rc["final_state"]["nb_pk"]), f"abl {sw_kw.keys()} nb_pk mismatch"
            assert d_ab < 1e-5, f"Ablation parity FAIL {wid} ({list(sw_kw.keys())}): diff={d_ab}"
            abl_max_diff = max(abl_max_diff, d_ab)

        if wid in ("pond_homeostat", "pond_satiety"):
            boundary_windows = (
                ((590, 25, True), (1780, 40, False), (3580, 40, False))
                if wid == "pond_satiety"
                else ((590, 25, True), (3580, 40, False))
            )
            for t0_win, len_win, z_flag in boundary_windows:
                st_pre = run_v5_rollout_cuda(
                    **prob_ab, world_id=wid, total_ticks=t0_win, return_final_state=True, gpu_profile=gpu_profile
                )["final_state"]
                rp_w = run_v5_rollout_torch(
                    **prob_ab, world_id=wid, total_ticks=len_win, init_state=st_pre,
                    zero_h_mid=z_flag, return_rew_trace=True, return_final_state=True,
                )
                rc_w = run_v5_rollout_cuda(
                    **prob_ab, world_id=wid, total_ticks=len_win, init_state=st_pre,
                    zero_h_mid=z_flag, return_rew_trace=True, return_final_state=True, gpu_profile=gpu_profile,
                )
                d_w = max(
                    float((rp_w["rew_trace"] - rc_w["rew_trace"]).abs().max().item()),
                    float((rp_w["final_state"]["u"] - rc_w["final_state"]["u"]).abs().max().item()),
                    float((rp_w["final_state"]["h"] - rc_w["final_state"]["h"]).abs().max().item()),
                    float((rp_w["final_state"]["p"] - rc_w["final_state"]["p"]).abs().max().item()),
                    float((rp_w["final_state"]["W"] - rc_w["final_state"]["W"]).abs().max().item()),
                )
                assert d_w < 1e-5, f"Boundary parity FAIL (t0={t0_win}, act={am_id}): diff={d_w}"
                abl_max_diff = max(abl_max_diff, d_w)

    dual_perm_diff = _verify_dual_perm_world(
        world_id=wid, n_mid=n_mid, dev=dev, gpu_profile=gpu_profile, act_modes=act_list,
    )

    return {
        "passed": True,
        "world_id": wid,
        "dev_wire_mu_diff": max_dw_mu_diff,
        "max_pos_diff": max_pos_diff,
        "max_rew_diff": max_rew_diff,
        "max_W_diff": max_w_diff,
        "max_e_diff": max_e_diff,
        "max_mod_diff": max_mod_diff,
        "scale_max_diff": scale_max_diff,
        "max_ablation_diff": abl_max_diff,
        "chunk_state_diff": max_chunk_diff,
        "dual_perm_max_diff": dual_perm_diff,
        "max_diff": max(
            max_dw_mu_diff, max_pos_diff, max_rew_diff, max_w_diff, max_e_diff,
            max_mod_diff, scale_max_diff, abl_max_diff,
        ),
        "wall_sec": round(time.perf_counter() - t0, 2),
        "arms": arm_reports,
        "probe_summary": {k: v for k, v in probe_rep.items() if k not in ("rollout_variants", "dev_wire_attrs")},
    }


def verify_v51_cuda_parity(
    *,
    device: torch.device | str = "cuda",
    n_mid: int = 192,
    n_ticks: int = 96,
    gpu_profile: str = "auto",
    verbose: bool = True,
) -> dict[str, Any]:
    """Backward-compatible parity alias verifying `pond_homeostat` CUDA vs PyTorch."""
    return verify_v5_cuda_parity(
        world_id="pond_homeostat",
        device=device,
        n_mid=n_mid,
        n_ticks=n_ticks,
        gpu_profile=gpu_profile,
        verbose=verbose,
    )


def verify_v52_cuda_parity(
    *,
    device: torch.device | str = "cuda",
    n_mid: int = 192,
    n_ticks: int = 96,
    gpu_profile: str = "auto",
    verbose: bool = True,
) -> dict[str, Any]:
    """Convenience parity wrapper verifying `pond_satiety` CUDA vs PyTorch."""
    return verify_v5_cuda_parity(
        world_id="pond_satiety",
        device=device,
        n_mid=n_mid,
        n_ticks=n_ticks,
        gpu_profile=gpu_profile,
        verbose=verbose,
    )


__all__ = [
    "P_DIM",
    "A_PORTS",
    "G_GLOB",
    "N_OUT",
    "K_IN",
    "K_CAND",
    "N_BLOBS",
    "T_TOTAL",
    "SEASON_LEN",
    "FOG_PERIOD",
    "TYPE_EXC",
    "TYPE_INHIB",
    "N_CELL_TYPES",
    "PLAST_DIM",
    "DEFAULT_N_MID",
    "DEV_WIRE_MAX_N_SRC",
    "BODY_JELLY",
    "BODY_FISH",
    "BODY_MAP",
    "ACT_BITANH",
    "ACT_POSTANH",
    "ACT_LIF",
    "ACT_MAP",
    "WIRE_STATIC",
    "WIRE_REWIRE",
    "WIRE_MAP",
    "V5_N_MIDS",
    "V51_N_MIDS",
    "V52_N_MIDS",
    "ABL_OMIT_SENS",
    "ABL_OMIT_CTX",
    "ABL_NO_FOG",
    "ABL_ZERO_H_FOG",
    "ABL_FREEZE_MID_PLAST",
    "ABL_INHIB",
    "ABL_OMIT_INTERO",
    "ABL_ZERO_GLOB",
    "ABL_ZERO_SEMI",
    "ABL_NO_PLAST",
    "ABL_NO_REWIRE",
    "V51_ABL_NO_PLAST",
    "V51_ABL_FREEZE_MID",
    "V51_ABL_FREEZE_MID_PLAST",
    "V51_ABL_OMIT_SENS",
    "V51_ABL_OMIT_CTX",
    "V51_ABL_ZERO_H_MID",
    "V51_ABL_NO_REWIRE",
    "V51_ABL_INHIB",
    "V51_ABL_OMIT_INTERO",
    "V51_ABL_ZERO_GLOB",
    "V51_ABL_ZERO_SEMI",
    "V51_ABL_OMIT_BODY",
    "V51_ZERO_H_PERIOD",
    "V51_CUDA_POND_ACC_DIM",
    "V52_ABL_NO_PLAST",
    "V52_ABL_FREEZE_MID",
    "V52_ABL_FREEZE_MID_PLAST",
    "V52_ABL_OMIT_SENS",
    "V52_ABL_OMIT_SATIETY",
    "V52_ABL_OMIT_CTX",
    "V52_ABL_ZERO_H_MID",
    "V52_ABL_NO_REWIRE",
    "V52_ABL_INHIB",
    "V52_ABL_OMIT_INTERO",
    "V52_ABL_ZERO_GLOB",
    "V52_ABL_ZERO_SEMI",
    "V52_ABL_OMIT_BODY",
    "V52_ZERO_H_PERIOD",
    "V52_CUDA_POND_ACC_DIM",
    "ALL_V5_GPU_PROFILES",
    "enforce_pure_fp32",
    "normalize_body_mode",
    "normalize_act_mode",
    "normalize_v51_act_mode",
    "normalize_v52_act_mode",
    "normalize_rewire_mode",
    "v5_detect_gpu_profile",
    "suggest_v5_chunk_trials",
    "suggest_v51_chunk_trials",
    "suggest_v52_chunk_trials",
    "suggest_v5_max_eval_b",
    "get_v5_gpu_profile_info",
    "get_v51_gpu_profile_info",
    "get_v52_gpu_profile_info",
    "build_v5_dev_wire_cuda_source",
    "get_v5_dev_wire_attrs",
    "probe_v5_dev_wire_attrs",
    "run_v5_develop_wire_cuda",
    "build_v5_stitched_cuda_source",
    "build_v5_cuda_source",
    "build_v51_cuda_source",
    "build_v52_cuda_source",
    "probe_v5_kernel_attrs",
    "probe_v51_kernel_attrs",
    "probe_v52_kernel_attrs",
    "probe_all_v5_kernels",
    "compile_all_v51_kernels",
    "verify_v51_kernel_resources",
    "compile_all_v52_kernels",
    "verify_v52_kernel_resources",
    "run_v5_rollout_cuda",
    "run_v51_rollout_cuda",
    "run_v52_rollout_cuda",
    "run_v5_rollout_torch",
    "_run_v5_rollout_torch_standalone_ref",
    "_run_v51_rollout_torch_standalone_ref",
    "_run_v52_rollout_torch_standalone_ref",
    "_reduce_pnuc_tree_torch",
    "verify_v5_cuda_parity",
    "verify_v51_cuda_parity",
    "verify_v52_cuda_parity",
]
