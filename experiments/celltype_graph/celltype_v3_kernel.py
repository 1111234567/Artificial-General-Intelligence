"""Pure-FP32 zero-dependency NVRTC CUDA C++ kernel backend for Celltype Graph V3 (06-celltype-graph).

Implements the locked 24-arm (`2 body x 3 act x 2 trace x 2 plast`) V3 PondWorld on-chip physics
fused rollout architecture (`D_b === 1`, zero microstep splitting, zero motor privilege):
  - Pure 2 cell types (`node_type in {0: Exc, 1: Inhib}`) across ALL `N_tis = N_mid + 4` tissue
    neurons including the right-wall motor ports (`j >= N_mid`). Only left-wall sensory inputs
    (`0..15`) carry `edge_kind = 2 (Sens)`; all tissue-to-tissue edges (including `M->I`, `M->M`)
    obey strict source Dale non-negativity (`edge_kind in {0, 1}`).
  - Zero `j >= N_mid` privilege branches in the neural hot loop: identical RC leaky integrator,
    identical activation (`BiTanh=0`, `PosTanh=1`, `LIF=2`), identical true-tick Dale eligibility
    trace `e[12]`, identical scalar local credit `L_j === delta(t)`, and identical 2-type
    plasticity (`HAND=0` or 2-type `MLP=1` loaded into `160 B` SMEM by threads `0..39`).
  - Re-exports and forwards the fused `v2_develop_wire_fused` development kernel
    (`run_v2_develop_wire_cuda`, `get_v2_dev_wire_attrs`, `DEV_WIRE_MAX_N_SRC = 1920`).
  - On-chip pure-FP32 `PondWorld` (`s_pond` in SMEM) driven by `tid == 0` between exactly
    2 `__syncthreads()` barriers per true tick:
      * Sync #1: all `N_tis` neurons commit `h_t` (and LIF `p_t`) into `s_h[nxt]` / `s_p[nxt]`.
      * `tid == 0` reads `s_h[nxt][P + N_mid .. P + N_mid + 3]`, reorders via `inv_mot_perm` into
        canonical `m_log[0..3]` (pure-FP32 `dual_perm == 0.0`), advances `jelly` or `fish` symplectic
        Euler physics with soft elastic walls + hard reflection fallback, evaluates C^1 compact
        quartic feeding/consumption kernel (`R_eat = 0.48`, `kappa_eat = 0.030`), executes
        bit-exact uint32 SplitMix32 16-candidate remote patch respawn, updates first-tick-anchored
        linear RPE `r_bar(0) = r_plast(0)`, and computes next-tick sensory `s_h[nxt][0..15]`
        (and LIF `s_p[nxt][0..15]`).
      * In parallel before Sync #2 (when `!NO_ABL && zero_h_fog`), middle threads `j < N_mid`
        clear `u_reg`, `s_h[nxt][P+j]`, `s_p[nxt][P+j]` when `phi(t+1) == 80` (race-free).
      * Sync #2: broadcasts `s_pond.delta` and next-tick sensory into unified plasticity update.
  - Strict IEEE-754 FP32 (`allow_tf32=False`, `--fmad=false`, zero `--use_fast_math`),
    `ctypes.c_void_p` binary buffers, atomic SHA-256 `.cubin`/`.ptx` disk cache, and mandatory
    `local_spill_bytes == 0`, `0 < num_regs <= 255`, `active_blks_per_sm >= 1` enforcement
    across all 388 kernels (`384` rollout variants -> `240` `.cubin` + `4` `dev_wire`).
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import sys
import time
from typing import Any

import torch

from experiments.celltype_graph.celltype_v2_kernel import (
    CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,
    CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
    CU_FUNC_ATTRIBUTE_NUM_REGS,
    CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
    DEV_WIRE_MAX_N_SRC,
    _compile_nvrtc_image,
    _init_nvrtc,
    enforce_pure_fp32,
    get_v2_dev_wire_attrs,
    probe_v2_dev_wire_kernel_attrs,
    run_v2_develop_wire_cuda,
)

# ---------------------------------------------------------------------------
# Public Constants (strictly locked 1:1 with celltype_v3_pond.py & V3 spec)
# ---------------------------------------------------------------------------

_KERNEL_VERSION_TAG: str = "v3_pond_k12_fp32_v2_warp_pipe"

P_DIM: int = 16
A_PORTS: int = 4
K_IN: int = 12
K_CAND: int = 32
N_BLOBS: int = 6
T_TOTAL: int = 7200
SEASON_LEN: int = 2400
FOG_PERIOD: int = 120

TYPE_EXC: int = 0
TYPE_INHIB: int = 1
EDGE_KIND_SENS: int = 2
N_CELL_TYPES: int = 2
N_PLAST_TYPES: int = 2  # Unified 2-type plasticity: 0=Exc, 1=Inhib (zero Motor privilege)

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

TRACE_STATE: int = 0
TRACE_DIFF: int = 1
TRACE_MAP: dict[str, int] = {
    "state": TRACE_STATE,
    "diff": TRACE_DIFF,
}

PLAST_HAND: int = 0
PLAST_MLP: int = 1
PLAST_MAP: dict[str, int] = {
    "hand": PLAST_HAND,
    "mlp": PLAST_MLP,
}

# Runtime ablation bitmask (packed inside kernel when NO_ABL == 0)
ABL_OMIT_SENS: int = 1 << 0
ABL_OMIT_CTX: int = 1 << 1
ABL_NO_FOG: int = 1 << 2
ABL_ZERO_H_FOG: int = 1 << 3
ABL_FREEZE_MID_PLAST: int = 1 << 4
ABL_INHIB: int = 1 << 5

ALL_V3_GPU_PROFILES: tuple[str, ...] = ("auto", "sm89", "4060ti", "l4", "sm120", "g4", "generic")

# Canonical order of the 21 PondWorld scalar accumulators in `g_pond_acc[B, 21]` & `pond_state["accum"]`
_POND_ACC_KEYS: tuple[str, ...] = (
    "r_sum",
    "s0_sum",
    "s1_sum",
    "s2_sum",
    "rev_sum",
    "fog_sum",
    "clr_sum",
    "food_sum",
    "pois_sum",
    "eff_sum",
    "wall_cnt",
    "resp_cnt",
    "speed_sum",
    "max_abs_p",
    "mot_sat_cnt",
    "s0_cnt",
    "s1_cnt",
    "s2_cnt",
    "rev_cnt",
    "fog_cnt",
    "clr_cnt",
)
_N_POND_ACC: int = len(_POND_ACC_KEYS)
_TRAJ_PACK_DIM: int = 28  # x,y,th(3) + cx(6) + cy(6) + E(6) + v_fog,u_season(2) + m_log(4) + r(1)

_V3_KERNEL_CACHE: dict[tuple[Any, ...], tuple[ctypes.c_void_p, ctypes.c_void_p, dict[str, Any]]] = {}


# ---------------------------------------------------------------------------
# Mode Normalization & GPU Profile Helpers
# ---------------------------------------------------------------------------

def normalize_body_mode(body_mode: int | str) -> int:
    if isinstance(body_mode, int):
        if body_mode not in (BODY_JELLY, BODY_FISH):
            raise ValueError(f"Unsupported body_mode int: {body_mode} (expected 0 or 1)")
        return int(body_mode)
    key = str(body_mode).strip().lower()
    if key not in BODY_MAP:
        raise ValueError(f"Unsupported body_mode: {body_mode!r} (expected one of {tuple(BODY_MAP)})")
    return BODY_MAP[key]


def normalize_act_mode(act_mode: int | str) -> int:
    if isinstance(act_mode, int):
        if act_mode not in (ACT_BITANH, ACT_POSTANH, ACT_LIF):
            raise ValueError(f"Unsupported act_mode int: {act_mode} (expected 0, 1, or 2)")
        return int(act_mode)
    key = str(act_mode).strip().lower()
    if key not in ACT_MAP:
        raise ValueError(f"Unsupported act_mode: {act_mode!r} (expected one of {tuple(ACT_MAP)})")
    return ACT_MAP[key]


def normalize_trace_mode(trace_mode: int | str) -> int:
    if isinstance(trace_mode, int):
        if trace_mode not in (TRACE_STATE, TRACE_DIFF):
            raise ValueError(f"Unsupported trace_mode int: {trace_mode} (expected 0 or 1)")
        return int(trace_mode)
    key = str(trace_mode).strip().lower()
    if key not in TRACE_MAP:
        raise ValueError(f"Unsupported trace_mode: {trace_mode!r} (expected one of {tuple(TRACE_MAP)})")
    return TRACE_MAP[key]


def normalize_plast_mode(plast_mode: int | str) -> int:
    if isinstance(plast_mode, int):
        if plast_mode not in (PLAST_HAND, PLAST_MLP):
            raise ValueError(f"Unsupported plast_mode int: {plast_mode} (expected 0 or 1)")
        return int(plast_mode)
    key = str(plast_mode).strip().lower()
    if key not in PLAST_MAP:
        raise ValueError(f"Unsupported plast_mode: {plast_mode!r} (expected one of {tuple(PLAST_MAP)})")
    return PLAST_MAP[key]


def v3_detect_gpu_profile(gpu_profile: str = "auto", props: Any | None = None) -> str:
    """Resolve requested GPU profile ('sm89', 'sm120', 'l4', or generic 'sm{maj}{min}')."""
    req = str(gpu_profile).strip().lower()
    if req in ("sm89", "4060ti"):
        return "sm89"
    if req in ("sm120", "g4"):
        return "sm120"
    if req == "l4":
        return "l4"
    if req == "generic":
        return "generic"
    if req != "auto":
        raise ValueError(f"Unsupported gpu_profile: {gpu_profile!r} (expected one of {ALL_V3_GPU_PROFILES})")
    if props is None:
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(torch.cuda.current_device())
        else:
            return "sm89" if sys.platform == "win32" else "generic"
    maj = int(getattr(props, "major", 0))
    min_ = int(getattr(props, "minor", 0))
    sms = int(getattr(props, "multi_processor_count", 0))
    name = str(getattr(props, "name", "")).lower()
    if maj >= 12 or sms >= 100:
        return "sm120"
    if "l4" in name or (maj == 8 and min_ == 9 and sms >= 50):
        return "l4"
    if maj == 8 and min_ == 9:
        return "sm89"
    return f"sm{maj}{min_}"


resolve_v3_gpu_profile = v3_detect_gpu_profile


def suggest_v3_chunk_trials(
    *,
    gpu_profile: str = "auto",
    total_ticks: int = T_TOTAL,
    b_size: int = 768,
    n_mid: int = 768,
    body_mode: int | str = BODY_JELLY,
    act_mode: int | str = ACT_BITANH,
    plast_mode: int | str = PLAST_HAND,
    platform: str | None = None,
) -> int:
    """Select ticks per kernel launch: full-horizon (7200) on Linux/G4, WDDM TDR-safe on Windows."""
    tot = max(1, int(total_ticks))
    plat = sys.platform if platform is None else str(platform)
    prof = v3_detect_gpu_profile(gpu_profile)
    if plat != "win32" or prof == "sm120":
        return tot

    am = normalize_act_mode(act_mode)
    pm = normalize_plast_mode(plast_mode)
    _ = normalize_body_mode(body_mode)
    b_eff = max(1, int(b_size))
    n_scale = max(1.0, float(n_mid) / 768.0)
    stride_pen = 2.6 if int(n_mid) > 1020 else 1.0
    lif_pen = 1.15 if am == ACT_LIF else 1.0
    mlp_pen = 1.45 if pm == PLAST_MLP else 1.0
    # V3 runs D_b === 1 true ticks; keep each Windows WDDM launch <= ~0.55 s (well below 2.0 s TDR)
    # Measured on RTX 4060 Ti (34 SMs): B=768 N=768 T=7200 takes ~1.5-1.6s (hand) / ~2.7-2.8s (mlp).
    work_budget = 2_000_000.0 / (n_scale * stride_pen * lif_pen * mlp_pen)
    chunk = int(work_budget // float(b_eff))
    return max(60, min(tot, chunk))


def suggest_v3_max_eval_b(
    *,
    gpu_profile: str = "auto",
    n_dev: int = 4,
    n_reps: int = 1,
    n_mid: int = 768,
    platform: str | None = None,
) -> int:
    """Return hardware-aligned organism batch size capacity for V3 candidate rollout evaluation."""
    plat = sys.platform if platform is None else str(platform)
    prof = v3_detect_gpu_profile(gpu_profile)
    per_cand = max(1, int(n_dev) * int(n_reps))
    if prof == "sm120":
        cap = 3072 if int(n_mid) <= 768 else 1536
    elif prof == "l4":
        cap = 1536 if int(n_mid) <= 768 else 768
    elif prof == "sm89" or plat == "win32":
        cap = 768 if int(n_mid) <= 768 else 384
    else:
        cap = 768
    if per_cand >= cap:
        return per_cand
    return max(per_cand, (cap // per_cand) * per_cand)


def get_v3_gpu_profile_info(
    gpu_profile: str = "auto",
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Return structured GPU profile & hardware capacity summary for V3 logging and preflight."""
    cuda_ok = torch.cuda.is_available()
    props = None
    if cuda_ok:
        dev = torch.device(device)
        dev_idx = 0 if (dev.type != "cuda" or dev.index is None) else int(dev.index)
        props = torch.cuda.get_device_properties(dev_idx)
    prof = v3_detect_gpu_profile(gpu_profile, props=props)
    info: dict[str, Any] = {
        "profile": prof,
        "platform": sys.platform,
        "cuda_available": bool(cuda_ok),
        "kernel_version_tag": _KERNEL_VERSION_TAG,
        "dev_wire_max_n_src": DEV_WIRE_MAX_N_SRC,
        "max_eval_b_n768": suggest_v3_max_eval_b(gpu_profile=prof, n_dev=4, n_reps=1, n_mid=768),
        "max_eval_b_n1152": suggest_v3_max_eval_b(gpu_profile=prof, n_dev=4, n_reps=1, n_mid=1152),
        "chunk_trials_n768_hand": suggest_v3_chunk_trials(
            gpu_profile=prof, total_ticks=T_TOTAL, b_size=768, n_mid=768, plast_mode=PLAST_HAND
        ),
        "chunk_trials_n768_mlp": suggest_v3_chunk_trials(
            gpu_profile=prof, total_ticks=T_TOTAL, b_size=768, n_mid=768, plast_mode=PLAST_MLP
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


# ---------------------------------------------------------------------------
# CUDA C++ Source Generator — V3 PondWorld On-Chip Fused Rollout Kernel
# ---------------------------------------------------------------------------

def build_v3_cuda_source(
    *,
    n_mid: int,
    body_mode: int | str,
    act_mode: int | str,
    trace_mode: int | str,
    plast_mode: int | str = PLAST_HAND,
    plastic: bool = True,
    reg_mode: int = 1,
    block_threads: int = 800,
    min_blks_per_sm: int = 1,
    max_iters: int = 1,
    no_abl: bool = False,
) -> str:
    """Build specialized pure-FP32 CUDA C++ source for Celltype Graph V3 PondWorld rollout.

    Features:
      - Zero `j >= N_mid` privilege branches in neural forward, activation, trace, and plasticity.
      - 2-type (`0=Exc, 1=Inhib`) `f_plast` weights in `160 B` SMEM (`s_w1_pl[32] + s_w2_pl[8]`),
        collaboratively loaded by threads `0..39`.
      - On-chip pure-FP32 `PondWorld` (`s_pond` in SMEM + `s_xraw[16]` scratchpad, zero local array
        indexing -> guaranteed 0 B local spill).
      - Strictly 2 `__syncthreads()` barriers per true tick across the entire 7,200-tick horizon.
      - Exact bit-identical chunking (`chunk_state_diff == 0.0`) including LIF `p_sens` persistence,
        `zero_h_fog` boundary handling, `lesion_mask` clamping, and `live_stats` instrumentation.
    """
    nm = int(n_mid)
    bm = normalize_body_mode(body_mode)
    am = normalize_act_mode(act_mode)
    tm = normalize_trace_mode(trace_mode)
    pm = normalize_plast_mode(plast_mode)
    pl = 1 if plastic else 0
    rm = int(reg_mode)
    bt = int(block_threads)
    mb = max(1, int(min_blks_per_sm))
    mi = max(1, int(max_iters))
    na = 1 if no_abl else 0

    defs = f"""
#define N_MID {nm}
#define A_PORTS {A_PORTS}
#define P_DIM {P_DIM}
#define K_IN {K_IN}
#define N_BLOBS {N_BLOBS}
#define N_TIS (N_MID + A_PORTS)
#define N_SRC (P_DIM + N_TIS)

#define BODY_MODE {bm}
#define ACT_MODE {am}
#define TRACE_MODE {tm}
#define PLAST_MODE {pm}
#define PLASTIC {pl}
#define REG_MODE {rm}
#define BLOCK_THREADS {bt}
#define POND_TID ((REG_MODE >= 1) ? (BLOCK_THREADS - 32) : 0)
#define MIN_BLOCKS_PER_SM {mb}
#define MAX_ITERS {mi}
#define NO_ABL {na}

#define BODY_JELLY {BODY_JELLY}
#define BODY_FISH  {BODY_FISH}

#define TYPE_EXC       {TYPE_EXC}
#define TYPE_INHIB     {TYPE_INHIB}
#define EDGE_KIND_SENS {EDGE_KIND_SENS}

#define ACT_BITANH  {ACT_BITANH}
#define ACT_POSTANH {ACT_POSTANH}
#define ACT_LIF     {ACT_LIF}

#define TRACE_STATE {TRACE_STATE}
#define TRACE_DIFF  {TRACE_DIFF}

#define PLAST_HAND  {PLAST_HAND}
#define PLAST_MLP   {PLAST_MLP}

#define ABL_OMIT_SENS        {ABL_OMIT_SENS}
#define ABL_OMIT_CTX         {ABL_OMIT_CTX}
#define ABL_NO_FOG           {ABL_NO_FOG}
#define ABL_ZERO_H_FOG       {ABL_ZERO_H_FOG}
#define ABL_FREEZE_MID_PLAST {ABL_FREEZE_MID_PLAST}
#define ABL_INHIB            {ABL_INHIB}

#define POND_ACC_DIM  {_N_POND_ACC}
#define TRAJ_PACK_DIM {_TRAJ_PACK_DIM}

#define V3_PI_F      3.14159265358979323846f
#define V3_TWO_PI_F  6.28318530717958647692f
"""

    helpers = r"""
struct PondSmem {
    // Dynamic pose & velocity (6 * 4 = 24 B)
    float x, y, vx, vy, th, om;
    // 6 patches + grow_mask + rng_cnt (20 * 4 = 80 B)
    float cx[N_BLOBS];
    float cy[N_BLOBS];
    float E[N_BLOBS];
    unsigned int grow_mask;
    unsigned int rng_cnt;
    // World constants (38 * 4 = 152 B)
    float cos_th_w, sin_th_w, cos_psi_w, sin_psi_w, s0_val;
    int phi_fog;
    unsigned int world_seed;
    int inv_mot_perm[A_PORTS];
    int sens_perm[P_DIM];
    int s2_bounds[11];
    // Per-tick communication, scalars & 21 accumulators
    float r_bar;
    float delta;
    float lam_r;
#if ACT_MODE == ACT_LIF
    float lam_pre;
    float om_lam_pre;
#endif
    // Per-tick cache & Stage-1 -> Stage-2 pipeline scratch
    float us_cur;
    float vf_cur;
    float r_true_cur;
    float s_val_cur;
    float e_eff_cur;
    float us_stage1;
    int s2_cursor;
#if BODY_MODE == BODY_FISH
    float sin_th_cur;
    float cos_th_cur;
#endif
    float r_sum;
    float s0_sum;
    float s1_sum;
    float s2_sum;
    float rev_sum;
    float fog_sum;
    float clr_sum;
    float food_sum;
    float pois_sum;
    float eff_sum;
    float speed_sum;
    float max_abs_p;
    int wall_cnt;
    int resp_cnt;
    int fog_cnt;
    int clr_cnt;
    int s0_cnt;
    int s1_cnt;
    int s2_cnt;
    int rev_cnt;
    int mot_sat_cnt;
#if !NO_ABL
    float mot_max_abs[A_PORTS];
#endif
};

__device__ __forceinline__ float v3_eval_fplast(
    float er,
    float wr,
    float L_j,
    float rho_sq,
    bool has_L,
    const float4* __restrict__ s_w1_v4,
    float4 w2v
) {
    float x3 = rho_sq * wr;
    float z0, z1, z2, z3;
    if (er == 0.0f) {
        if (x3 == 0.0f) return 0.0f;
        const float* s_w1_f = reinterpret_cast<const float*>(s_w1_v4);
        z0 = s_w1_f[3] * x3;
        z1 = s_w1_f[7] * x3;
        z2 = s_w1_f[11] * x3;
        z3 = s_w1_f[15] * x3;
    } else if (has_L) {
        float4 r0 = s_w1_v4[0];
        float4 r1 = s_w1_v4[1];
        float4 r2 = s_w1_v4[2];
        float4 r3 = s_w1_v4[3];
        float x0 = L_j * er;
        float x2 = fabsf(er) * wr;
        z0 = ((r0.x * x0 + r0.y * er) + r0.z * x2) + r0.w * x3;
        z1 = ((r1.x * x0 + r1.y * er) + r1.z * x2) + r1.w * x3;
        z2 = ((r2.x * x0 + r2.y * er) + r2.z * x2) + r2.w * x3;
        z3 = ((r3.x * x0 + r3.y * er) + r3.z * x2) + r3.w * x3;
    } else {
        float4 r0 = s_w1_v4[0];
        float4 r1 = s_w1_v4[1];
        float4 r2 = s_w1_v4[2];
        float4 r3 = s_w1_v4[3];
        float x2 = fabsf(er) * wr;
        z0 = (r0.y * er + r0.z * x2) + r0.w * x3;
        z1 = (r1.y * er + r1.z * x2) + r1.w * x3;
        z2 = (r2.y * er + r2.z * x2) + r2.w * x3;
        z3 = (r3.y * er + r3.z * x2) + r3.w * x3;
    }
    return ((w2v.x * tanhf(z0) + w2v.y * tanhf(z1)) + w2v.z * tanhf(z2)) + w2v.w * tanhf(z3);
}

__device__ __forceinline__ float v3_splitmix32_next(unsigned int world_seed, unsigned int& rng_cnt) {
    unsigned int c = rng_cnt;
    rng_cnt = c + 1u;
    unsigned int z = world_seed * 0x9E3779B9u + c * 0x7F4A7C15u;
    z = (z ^ (z >> 16)) * 0x85EBCA6Bu;
    z = (z ^ (z >> 13)) * 0xC2B2AE35u;
    z = z ^ (z >> 16);
    return (float)(z >> 8) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ void v3_sincos_pi(float x, float& s_out, float& c_out) {
    // Exact <=0.5 ULP pure IEEE-754 FP32 sin/cos for x in [-pi, pi] with 0 B local stack
    float qf = rintf(x * 0.63661977236758134308f);
    int q = (int)qf;
    float r = (x - qf * 1.57079637050628662109375f) - qf * (-4.37113900018624283e-8f);
    float r2 = r * r;
    float sr = r + (r * r2) * (-1.6666654611e-1f + r2 * (8.3321608736e-3f + r2 * (-1.9515295891e-4f)));
    float cr = (1.0f - 0.5f * r2) + (r2 * r2) * (4.166664568298827e-2f + r2 * (-1.388731625493765e-3f + r2 * 2.443315711809948e-5f));
    float s = (q & 1) ? cr : sr;
    float c = (q & 1) ? -sr : cr;
    if (q & 2) { s = -s; c = -c; }
    s_out = s;
    c_out = c;
}

__device__ __forceinline__ float v3_cos_pi(float x) {
    float s_unused, c_out;
    v3_sincos_pi(x, s_unused, c_out);
    return c_out;
}

__device__ __forceinline__ float v3_u_season_fast(int ts, const int* bnd, int& cursor) {
    if (ts == 0 || cursor < 1 || ts < bnd[cursor] - 15) cursor = 1;
    if (ts < bnd[1] - 15) return 1.0f;
    #pragma unroll 1
    while (cursor <= 9 && ts >= bnd[cursor] + 15) {
        ++cursor;
    }
    if (cursor > 9) return -1.0f;
    int bk = bnd[cursor];
    if (ts >= bk - 15) {
        float hit_sgn = (cursor & 1) ? 1.0f : -1.0f;
        return hit_sgn * v3_cos_pi(V3_PI_F * ((float)(ts - (bk - 15)) + 0.5f) / 30.0f);
    }
    return ((cursor - 1) & 1) ? -1.0f : 1.0f;
}

__device__ __forceinline__ float v3_v_fog_at(int phi, bool no_fog) {
    if (no_fog || phi < 72) return 1.0f;
    if (phi < 80) {
        return 0.5f * (1.0f + v3_cos_pi(V3_PI_F * ((float)(phi - 72) + 0.5f) / 8.0f));
    }
    if (phi < 112) return 0.0f;
    return 0.5f * (1.0f - v3_cos_pi(V3_PI_F * ((float)(phi - 112) + 0.5f) / 8.0f));
}

__device__ __forceinline__ void v3_compute_sensory_t0(
    int t,
    int flags,
    PondSmem& sp,
    float* s_xraw,
    float* s_h_dst
#if ACT_MODE == ACT_LIF
    , float* s_p_dst,
    const float* s_p_prev
#endif
) {
#if !NO_ABL
    if ((flags & ABL_OMIT_SENS) != 0) {
        #pragma unroll
        for (int s = 0; s < P_DIM; ++s) {
            s_h_dst[s] = 0.0f;
#if ACT_MODE == ACT_LIF
            s_p_dst[s] = sp.om_lam_pre * s_p_prev[s];
#endif
        }
        return;
    }
#endif
    int phi = (t + sp.phi_fog) % 120;
#if NO_ABL
    float vf = v3_v_fog_at(phi, false);
#else
    float vf = v3_v_fog_at(phi, (flags & ABL_NO_FOG) != 0);
#endif
    int ts = t % 7200;
    float us = v3_u_season_fast(ts, sp.s2_bounds, sp.s2_cursor);

    float px = sp.x;
    float py = sp.y;
#if BODY_MODE == BODY_JELLY
    float ca = sp.cos_psi_w;
    float sa = sp.sin_psi_w;
#else
    float sa, ca;
    v3_sincos_pi(sp.th, sa, ca);
#endif

    // 4 orthogonal antenna directions: (ca,sa), (-ca,-sa), (-sa,ca), (sa,-ca)
    #pragma unroll 1
    for (int q = 0; q < 4; ++q) {
        float sx, sy;
        if (q == 0) { sx = ca; sy = sa; }
        else if (q == 1) { sx = -ca; sy = -sa; }
        else if (q == 2) { sx = -sa; sy = ca; }
        else { sx = sa; sy = -ca; }

        float qx = px + 0.18f * sx;
        float qy = py + 0.18f * sy;

        float o_a = 0.0f;
        #pragma unroll 1
        for (int m = 0; m < 3; ++m) {
            float dx = qx - sp.cx[m];
            float dy = qy - sp.cy[m];
            float d2 = dx * dx + dy * dy;
            o_a = o_a + sp.E[m] * expf(-d2 / 0.605f);
        }
        float o_b = 0.0f;
        #pragma unroll 1
        for (int m = 3; m < 6; ++m) {
            float dx = qx - sp.cx[m];
            float dy = qy - sp.cy[m];
            float d2 = dx * dx + dy * dy;
            o_b = o_b + sp.E[m] * expf(-d2 / 0.605f);
        }

        s_xraw[q] = vf * tanhf(0.60f * o_a);
        s_xraw[4 + q] = vf * tanhf(0.60f * o_b);

        float dx_w = 1e9f;
        if (sx > 1e-6f) dx_w = (1.0f - px) / sx;
        else if (sx < -1e-6f) dx_w = (1.0f + px) / (-sx);
        float dy_w = 1e9f;
        if (sy > 1e-6f) dy_w = (1.0f - py) / sy;
        else if (sy < -1e-6f) dy_w = (1.0f + py) / (-sy);
        float d_wall = fmaxf(0.0f, fminf(dx_w, dy_w));
        s_xraw[8 + q] = expf(-(d_wall * d_wall) * 8.0f);
    }

#if NO_ABL
    float p_a = 0.5f * (1.0f + us);
    float p_b = 1.0f - p_a;
    s_xraw[12] = p_a;
    s_xraw[13] = p_a;
    s_xraw[14] = p_b;
    s_xraw[15] = p_b;
#else
    if ((flags & ABL_OMIT_CTX) != 0) {
        s_xraw[12] = 0.0f;
        s_xraw[13] = 0.0f;
        s_xraw[14] = 0.0f;
        s_xraw[15] = 0.0f;
    } else {
        float p_a = 0.5f * (1.0f + us);
        float p_b = 1.0f - p_a;
        s_xraw[12] = p_a;
        s_xraw[13] = p_a;
        s_xraw[14] = p_b;
        s_xraw[15] = p_b;
    }
#endif

    #pragma unroll
    for (int s = 0; s < P_DIM; ++s) {
        float sv = s_xraw[sp.sens_perm[s]];
        s_h_dst[s] = sv;
#if ACT_MODE == ACT_LIF
        s_p_dst[s] = sp.om_lam_pre * s_p_prev[s] + sp.lam_pre * sv;
#endif
    }
}

__device__ __forceinline__ void v3_step_pond_t0(
    int b,
    int t,
    int t_end,
    int t_rec_base,
    int rec_T,
    int t_traj_first,
    int traj_stride,
    int traj_S,
    int flags,
    float tax_offset,
    int shuf_t_base,
    int shuf_T,
    const float* __restrict__ r_shuf_ext,
    float* __restrict__ rec_rew,
    float* __restrict__ traj_buf,
    PondSmem& sp,
    float* s_xraw,
    float* s_h_nxt
#if ACT_MODE == ACT_LIF
    , float* s_p_nxt,
    const float* s_p_cur
#endif
) {
    // 1) Read right-wall motor neurons (ordinary neurons at P_DIM + N_MID + 0..3)
#if !NO_ABL
    #pragma unroll
    for (int k = 0; k < A_PORTS; ++k) {
        float mp = fabsf(s_h_nxt[P_DIM + N_MID + k]);
        if (mp > sp.mot_max_abs[k]) sp.mot_max_abs[k] = mp;
    }
#endif
    float m0 = s_h_nxt[P_DIM + N_MID + sp.inv_mot_perm[0]];
    float m1 = s_h_nxt[P_DIM + N_MID + sp.inv_mot_perm[1]];
    float m2 = s_h_nxt[P_DIM + N_MID + sp.inv_mot_perm[2]];
    float m3 = s_h_nxt[P_DIM + N_MID + sp.inv_mot_perm[3]];

    int sat_c = (fabsf(m0) > 0.95f ? 1 : 0)
              + (fabsf(m1) > 0.95f ? 1 : 0)
              + (fabsf(m2) > 0.95f ? 1 : 0)
              + (fabsf(m3) > 0.95f ? 1 : 0);
    sp.mot_sat_cnt += sat_c;

    // Exact canonical parenthesization for dual_perm == 0.0
    float e_eff = 0.010f * ((m0 * m0 + m1 * m1) + (m2 * m2 + m3 * m3));

    // 2) Soft elastic wall force & symplectic Euler body dynamics
    float px = sp.x;
    float py = sp.y;
    float vx = sp.vx;
    float vy = sp.vy;
    float fw_x = -0.25f * (fmaxf(0.0f, px - 0.85f) - fmaxf(0.0f, -0.85f - px));
    float fw_y = -0.25f * (fmaxf(0.0f, py - 0.85f) - fmaxf(0.0f, -0.85f - py));

#if BODY_MODE == BODY_JELLY
    float f_par = 0.0080f * (m0 - m1);
    float f_perp = 0.0080f * (m2 - m3);
    float fx = f_par * sp.cos_th_w - f_perp * sp.sin_th_w;
    float fy = f_par * sp.sin_th_w + f_perp * sp.cos_th_w;
    vx = (1.0f - 0.12f) * vx + fx + fw_x;
    vy = (1.0f - 0.12f) * vy + fy + fw_y;
    px = px + vx;
    py = py + vy;
#else
    float th = sp.th;
    float om = sp.om;
    float st, ct;
    v3_sincos_pi(th, st, ct);
    float v_par = vx * ct + vy * st;
    float v_perp = -vx * st + vy * ct;
    float f_fwd = 0.0080f * (m0 - m1);
    float tau_yaw = 0.055f * (m2 - m3);
    float v_par_n = (1.0f - 0.12f) * v_par + f_fwd;
    float v_perp_n = (1.0f - 0.48f) * v_perp;
    vx = (v_par_n * ct - v_perp_n * st) + fw_x;
    vy = (v_par_n * st + v_perp_n * ct) + fw_y;
    px = px + vx;
    py = py + vy;
    om = (1.0f - 0.25f) * om + tau_yaw;
    th = th + om;
    while (th > V3_PI_F) th -= V3_TWO_PI_F;
    while (th <= -V3_PI_F) th += V3_TWO_PI_F;
    sp.th = th;
    sp.om = om;
#endif

    // 3) Hard boundary reflection safety fallback
    if (px > 1.0f) { px = 1.0f; vx = -0.5f * vx; }
    else if (px < -1.0f) { px = -1.0f; vx = -0.5f * vx; }
    if (py > 1.0f) { py = 1.0f; vy = -0.5f * vy; }
    else if (py < -1.0f) { py = -1.0f; vy = -0.5f * vy; }
    sp.x = px;
    sp.y = py;
    sp.vx = vx;
    sp.vy = vy;

    // 4) Compact C^1 quartic feeding kernel & paired canonical reward
    int ts = t % 7200;
    float us = v3_u_season_fast(ts, sp.s2_bounds, sp.s2_cursor);
    float s_val = sp.s0_val * us;
    int phi = (t + sp.phi_fog) % 120;

    #pragma unroll 1
    for (int m = 0; m < N_BLOBS; ++m) {
        float dx = px - sp.cx[m];
        float dy = py - sp.cy[m];
        float d2 = dx * dx + dy * dy;
        float q = fmaxf(0.0f, 1.0f - d2 / 0.2304f);
        s_xraw[m] = sp.E[m] * (q * q);
    }

    float r_field = s_val * (((s_xraw[0] - s_xraw[3]) + (s_xraw[1] - s_xraw[4])) + (s_xraw[2] - s_xraw[5]));
    float r_true = r_field - e_eff;

    // 5) Accumulators (strictly post hard-wall bounce, fixed window bucketing)
    sp.r_sum += r_true;
    if (ts < 2400) {
        sp.s0_sum += r_true;
        sp.s0_cnt += 1;
    } else if (ts < 4800) {
        sp.s1_sum += r_true;
        sp.s1_cnt += 1;
    } else {
        sp.s2_sum += r_true;
        sp.s2_cnt += 1;
        if (ts < 5040) {
            sp.rev_sum += r_true;
            sp.rev_cnt += 1;
        }
    }
    if (phi < 72) {
        sp.clr_sum += r_true;
        sp.clr_cnt += 1;
    } else if (phi >= 80 && phi < 112) {
        sp.fog_sum += r_true;
        sp.fog_cnt += 1;
    }

    float pos_s = fmaxf(0.0f, s_val);
    float neg_s = fmaxf(0.0f, -s_val);
    float r_a = (s_xraw[0] + s_xraw[1]) + s_xraw[2];
    float r_b = (s_xraw[3] + s_xraw[4]) + s_xraw[5];
    sp.food_sum += pos_s * r_a + neg_s * r_b;
    sp.pois_sum += neg_s * r_a + pos_s * r_b;
    sp.eff_sum += e_eff;

    float abs_p = fmaxf(fabsf(px), fabsf(py));
    if (abs_p > 0.85f) sp.wall_cnt += 1;
    if (abs_p > sp.max_abs_p) sp.max_abs_p = abs_p;
    sp.speed_sum += sqrtf(vx * vx + vy * vy);

    if (rec_rew != nullptr) {
        rec_rew[(size_t)b * (size_t)rec_T + (size_t)(t - t_rec_base)] = r_true;
    }

    // 6) Symmetric patch consumption, growth & deterministic SplitMix32 remote respawn (m = 0..5)
    for (int m = 0; m < N_BLOBS; ++m) {
        unsigned int bit = 1u << m;
        if (sp.grow_mask & bit) {
            float e_new = sp.E[m] + 0.05f;
            if (e_new >= 1.0f) {
                sp.E[m] = 1.0f;
                sp.grow_mask &= ~bit;
            } else {
                sp.E[m] = e_new;
            }
        } else {
            float e_new = sp.E[m] - 0.030f * s_xraw[m];
            if (e_new < 0.15f) {
                sp.resp_cnt += 1;
                float best_x = 0.0f;
                float best_y = 0.0f;
                float best_margin = -1e9f;
                for (int cand = 0; cand < 16; ++cand) {
                    float ux = v3_splitmix32_next(sp.world_seed, sp.rng_cnt);
                    float uy = v3_splitmix32_next(sp.world_seed, sp.rng_cnt);
                    float cx_c = -0.74f + 1.48f * ux;
                    float cy_c = -0.74f + 1.48f * uy;
                    float dx_s = cx_c - px;
                    float dy_s = cy_c - py;
                    float d_self = sqrtf(dx_s * dx_s + dy_s * dy_s);
                    float min_other = 1e9f;
                    for (int o = 0; o < N_BLOBS; ++o) {
                        if (o == m) continue;
                        float dx_o = cx_c - sp.cx[o];
                        float dy_o = cy_c - sp.cy[o];
                        float d_o = sqrtf(dx_o * dx_o + dy_o * dy_o);
                        if (d_o < min_other) min_other = d_o;
                    }
                    if (d_self >= 0.75f && min_other >= 0.36f) {
                        best_x = cx_c;
                        best_y = cy_c;
                        break;
                    }
                    float margin = fminf(d_self - 0.75f, min_other - 0.36f);
                    if (cand == 0 || margin > best_margin) {
                        best_margin = margin;
                        best_x = cx_c;
                        best_y = cy_c;
                    }
                }
                sp.cx[m] = best_x;
                sp.cy[m] = best_y;
                sp.E[m] = 0.15f;
                sp.grow_mask |= bit;
            } else {
                sp.E[m] = e_new;
            }
        }
    }

    // 7) Optional trajectory snapshot (post-step state + tick-t v_fog, u_season, m_log, r)
    if (traj_buf != nullptr && traj_stride > 0 && t >= t_traj_first && ((t - t_traj_first) % traj_stride) == 0) {
        int s_idx = (t - t_traj_first) / traj_stride;
        if (s_idx < traj_S) {
#if NO_ABL
            float vf_t = v3_v_fog_at(phi, false);
#else
            float vf_t = v3_v_fog_at(phi, (flags & ABL_NO_FOG) != 0);
#endif
            float* dst = traj_buf + (((size_t)b * (size_t)traj_S + (size_t)s_idx) * (size_t)TRAJ_PACK_DIM);
            dst[0] = px;
            dst[1] = py;
            dst[2] = sp.th;
            #pragma unroll
            for (int m = 0; m < N_BLOBS; ++m) {
                dst[3 + m] = sp.cx[m];
                dst[9 + m] = sp.cy[m];
                dst[15 + m] = sp.E[m];
            }
            dst[21] = vf_t;
            dst[22] = us;
            dst[23] = m0;
            dst[24] = m1;
            dst[25] = m2;
            dst[26] = m3;
            dst[27] = r_true;
        }
    }

    // 8) First-tick-anchored linear RPE (`r_bar(0) = r_plast(0)`)
#if PLASTIC
    float r_plast = r_true;
#if !NO_ABL
    if (r_shuf_ext != nullptr) {
        r_plast = __ldg(&r_shuf_ext[(size_t)b * (size_t)shuf_T + (size_t)(t - shuf_t_base)]);
    }
    if (tax_offset != 0.0f) {
        r_plast = r_plast + tax_offset;
    }
#endif
    if (t == 0) {
        sp.r_bar = r_plast;
    }
    float delta = r_plast - sp.r_bar;
    sp.delta = delta;
    sp.r_bar = sp.r_bar + sp.lam_r * delta;
#else
    if (t == 0) {
        float r_plast0 = r_true;
#if !NO_ABL
        if (r_shuf_ext != nullptr) {
            r_plast0 = __ldg(&r_shuf_ext[(size_t)b * (size_t)shuf_T + (size_t)(t - shuf_t_base)]);
        }
        if (tax_offset != 0.0f) {
            r_plast0 = r_plast0 + tax_offset;
        }
#endif
        sp.r_bar = r_plast0;
    }
#endif

    // 9) Compute next-tick sensory into s_h[nxt][0..15] (or preserve LIF p_sens on final tick)
    if (t + 1 < t_end) {
        v3_compute_sensory_t0(
            t + 1, flags, sp, s_xraw, s_h_nxt
#if ACT_MODE == ACT_LIF
            , s_p_nxt, s_p_cur
#endif
        );
    } else {
#if ACT_MODE == ACT_LIF
        #pragma unroll
        for (int s = 0; s < P_DIM; ++s) {
            s_p_nxt[s] = s_p_cur[s];
        }
#endif
    }
}

#if REG_MODE >= 1
// ---------------------------------------------------------------------------
// 32-Lane Warp-Parallel Sensory + 2-Stage Pipelined PondWorld (`REG_MODE >= 1`)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void v3_compute_sensory_warp(
    int lane,
    int t,
    int flags,
    PondSmem& sp,
    float* s_xraw,
    float* s_h_dst
#if ACT_MODE == ACT_LIF
    , float* s_p_dst,
    const float* s_p_prev
#endif
) {
#if !NO_ABL
    if ((flags & ABL_OMIT_SENS) != 0) {
        if (lane < P_DIM) {
            s_h_dst[lane] = 0.0f;
#if ACT_MODE == ACT_LIF
            s_p_dst[lane] = sp.om_lam_pre * s_p_prev[lane];
#endif
        }
        __syncwarp(0xFFFFFFFFu);
        return;
    }
#endif
    float vf = 0.0f, us = 0.0f, px = 0.0f, py = 0.0f, ca = 0.0f, sa = 0.0f;
    if (lane == 0) {
        int phi = (t + sp.phi_fog) % 120;
#if NO_ABL
        vf = v3_v_fog_at(phi, false);
#else
        vf = v3_v_fog_at(phi, (flags & ABL_NO_FOG) != 0);
#endif
        int ts = t % 7200;
        us = v3_u_season_fast(ts, sp.s2_bounds, sp.s2_cursor);
        sp.vf_cur = vf;
        sp.us_cur = us;
        px = sp.x;
        py = sp.y;
#if BODY_MODE == BODY_JELLY
        ca = sp.cos_psi_w;
        sa = sp.sin_psi_w;
#else
        v3_sincos_pi(sp.th, sa, ca);
        sp.sin_th_cur = sa;
        sp.cos_th_cur = ca;
#endif
    }
    vf = __shfl_sync(0xFFFFFFFFu, vf, 0);
    us = __shfl_sync(0xFFFFFFFFu, us, 0);
    px = __shfl_sync(0xFFFFFFFFu, px, 0);
    py = __shfl_sync(0xFFFFFFFFu, py, 0);
    ca = __shfl_sync(0xFFFFFFFFu, ca, 0);
    sa = __shfl_sync(0xFFFFFFFFu, sa, 0);

    // Lanes 0..23: all 4 antennas x 6 patches expf() concurrently, with exact (t0+t1)+t2 reduction
    float term = 0.0f;
    int q_o = lane / 6;
    int m_o = lane - q_o * 6;
    if (lane < 24) {
        float sx = (q_o == 0) ? ca : ((q_o == 1) ? -ca : ((q_o == 2) ? -sa : sa));
        float sy = (q_o == 0) ? sa : ((q_o == 1) ? -sa : ((q_o == 2) ? ca : -ca));
        float qx = px + 0.18f * sx;
        float qy = py + 0.18f * sy;
        float dx = qx - sp.cx[m_o];
        float dy = qy - sp.cy[m_o];
        float d2 = dx * dx + dy * dy;
        term = sp.E[m_o] * expf(-d2 / 0.605f);
    }
    float t1 = __shfl_down_sync(0xFFFFFFFFu, term, 1);
    float t2 = __shfl_down_sync(0xFFFFFFFFu, term, 2);
    if (lane < 24 && (m_o == 0 || m_o == 3)) {
        float o_sum = (term + t1) + t2;
        int dst_q = (m_o == 0) ? q_o : (4 + q_o);
        s_xraw[dst_q] = vf * tanhf(0.60f * o_sum);
    }

    // Lanes 24..27: 4 orthogonal wall distances concurrently
    if (lane >= 24 && lane < 28) {
        int q_w = lane - 24;
        float sx = (q_w == 0) ? ca : ((q_w == 1) ? -ca : ((q_w == 2) ? -sa : sa));
        float sy = (q_w == 0) ? sa : ((q_w == 1) ? -sa : ((q_w == 2) ? ca : -ca));
        float dx_w = 1e9f;
        if (sx > 1e-6f) dx_w = (1.0f - px) / sx;
        else if (sx < -1e-6f) dx_w = (1.0f + px) / (-sx);
        float dy_w = 1e9f;
        if (sy > 1e-6f) dy_w = (1.0f - py) / sy;
        else if (sy < -1e-6f) dy_w = (1.0f + py) / (-sy);
        float d_wall = fmaxf(0.0f, fminf(dx_w, dy_w));
        s_xraw[8 + q_w] = expf(-(d_wall * d_wall) * 8.0f);
    }

    // Lane 28: context ports 12..15
    if (lane == 28) {
#if NO_ABL
        float p_a = 0.5f * (1.0f + us);
        float p_b = 1.0f - p_a;
        s_xraw[12] = p_a;
        s_xraw[13] = p_a;
        s_xraw[14] = p_b;
        s_xraw[15] = p_b;
#else
        if ((flags & ABL_OMIT_CTX) != 0) {
            s_xraw[12] = 0.0f;
            s_xraw[13] = 0.0f;
            s_xraw[14] = 0.0f;
            s_xraw[15] = 0.0f;
        } else {
            float p_a = 0.5f * (1.0f + us);
            float p_b = 1.0f - p_a;
            s_xraw[12] = p_a;
            s_xraw[13] = p_a;
            s_xraw[14] = p_b;
            s_xraw[15] = p_b;
        }
#endif
    }
    __syncwarp(0xFFFFFFFFu);

    // Lanes 0..15: permute sensory ports into s_h_dst (and LIF s_p_dst)
    if (lane < P_DIM) {
        float sv = s_xraw[sp.sens_perm[lane]];
        s_h_dst[lane] = sv;
#if ACT_MODE == ACT_LIF
        s_p_dst[lane] = sp.om_lam_pre * s_p_prev[lane] + sp.lam_pre * sv;
#endif
    }
}

__device__ __forceinline__ void v3_step_pond_stage1_warp(
    int lane,
    int b,
    int t,
    int flags,
    float tax_offset,
    int shuf_t_base,
    int shuf_T,
    const float* __restrict__ r_shuf_ext,
    PondSmem& sp,
    float* s_xraw,
    const float* s_h_nxt
) {
    float px_b = 0.0f, py_b = 0.0f;
    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
    float e_eff = 0.0f, s_val = 0.0f, us_cur = 0.0f;

    if (lane == 0) {
#if !NO_ABL
        #pragma unroll
        for (int k = 0; k < A_PORTS; ++k) {
            float mp = fabsf(s_h_nxt[P_DIM + N_MID + k]);
            if (mp > sp.mot_max_abs[k]) sp.mot_max_abs[k] = mp;
        }
#endif
        m0 = s_h_nxt[P_DIM + N_MID + sp.inv_mot_perm[0]];
        m1 = s_h_nxt[P_DIM + N_MID + sp.inv_mot_perm[1]];
        m2 = s_h_nxt[P_DIM + N_MID + sp.inv_mot_perm[2]];
        m3 = s_h_nxt[P_DIM + N_MID + sp.inv_mot_perm[3]];

        int sat_c = (fabsf(m0) > 0.95f ? 1 : 0)
                  + (fabsf(m1) > 0.95f ? 1 : 0)
                  + (fabsf(m2) > 0.95f ? 1 : 0)
                  + (fabsf(m3) > 0.95f ? 1 : 0);
        sp.mot_sat_cnt += sat_c;

        e_eff = 0.010f * ((m0 * m0 + m1 * m1) + (m2 * m2 + m3 * m3));

        float px = sp.x;
        float py = sp.y;
        float vx = sp.vx;
        float vy = sp.vy;
        float fw_x = -0.25f * (fmaxf(0.0f, px - 0.85f) - fmaxf(0.0f, -0.85f - px));
        float fw_y = -0.25f * (fmaxf(0.0f, py - 0.85f) - fmaxf(0.0f, -0.85f - py));

#if NO_ABL
        us_cur = sp.us_cur;
  #if BODY_MODE == BODY_FISH
        float st = sp.sin_th_cur;
        float ct = sp.cos_th_cur;
  #endif
#else
        us_cur = ((flags & ABL_OMIT_SENS) == 0)
            ? sp.us_cur
            : v3_u_season_fast(t % 7200, sp.s2_bounds, sp.s2_cursor);
  #if BODY_MODE == BODY_FISH
        float st, ct;
        if ((flags & ABL_OMIT_SENS) == 0) {
            st = sp.sin_th_cur;
            ct = sp.cos_th_cur;
        } else {
            v3_sincos_pi(sp.th, st, ct);
        }
  #endif
#endif
        sp.us_stage1 = us_cur;
        s_val = sp.s0_val * us_cur;

#if BODY_MODE == BODY_JELLY
        float f_par = 0.0080f * (m0 - m1);
        float f_perp = 0.0080f * (m2 - m3);
        float fx = f_par * sp.cos_th_w - f_perp * sp.sin_th_w;
        float fy = f_par * sp.sin_th_w + f_perp * sp.cos_th_w;
        vx = (1.0f - 0.12f) * vx + fx + fw_x;
        vy = (1.0f - 0.12f) * vy + fy + fw_y;
        px = px + vx;
        py = py + vy;
#else
        float th = sp.th;
        float om = sp.om;
        float v_par = vx * ct + vy * st;
        float v_perp = -vx * st + vy * ct;
        float f_fwd = 0.0080f * (m0 - m1);
        float tau_yaw = 0.055f * (m2 - m3);
        float v_par_n = (1.0f - 0.12f) * v_par + f_fwd;
        float v_perp_n = (1.0f - 0.48f) * v_perp;
        vx = (v_par_n * ct - v_perp_n * st) + fw_x;
        vy = (v_par_n * st + v_perp_n * ct) + fw_y;
        px = px + vx;
        py = py + vy;
        om = (1.0f - 0.25f) * om + tau_yaw;
        th = th + om;
        while (th > V3_PI_F) th -= V3_TWO_PI_F;
        while (th <= -V3_PI_F) th += V3_TWO_PI_F;
        sp.th = th;
        sp.om = om;
#endif
        if (px > 1.0f) { px = 1.0f; vx = -0.5f * vx; }
        else if (px < -1.0f) { px = -1.0f; vx = -0.5f * vx; }
        if (py > 1.0f) { py = 1.0f; vy = -0.5f * vy; }
        else if (py < -1.0f) { py = -1.0f; vy = -0.5f * vy; }
        sp.x = px;
        sp.y = py;
        sp.vx = vx;
        sp.vy = vy;
        px_b = px;
        py_b = py;
    }
    px_b = __shfl_sync(0xFFFFFFFFu, px_b, 0);
    py_b = __shfl_sync(0xFFFFFFFFu, py_b, 0);

    // 6 lanes compute quartic feeding kernel concurrently
    if (lane < N_BLOBS) {
        float dx = px_b - sp.cx[lane];
        float dy = py_b - sp.cy[lane];
        float d2 = dx * dx + dy * dy;
        float q = fmaxf(0.0f, 1.0f - d2 / 0.2304f);
        s_xraw[lane] = sp.E[lane] * (q * q);
    }
    __syncwarp(0xFFFFFFFFu);

    if (lane == 0) {
        float r_field = s_val * (((s_xraw[0] - s_xraw[3]) + (s_xraw[1] - s_xraw[4])) + (s_xraw[2] - s_xraw[5]));
        float r_true = r_field - e_eff;
        sp.r_true_cur = r_true;
        sp.s_val_cur = s_val;
        sp.e_eff_cur = e_eff;

#if PLASTIC
        float r_plast = r_true;
  #if !NO_ABL
        if (r_shuf_ext != nullptr) {
            r_plast = __ldg(&r_shuf_ext[(size_t)b * (size_t)shuf_T + (size_t)(t - shuf_t_base)]);
        }
        if (tax_offset != 0.0f) {
            r_plast = r_plast + tax_offset;
        }
  #endif
        if (t == 0) {
            sp.r_bar = r_plast;
        }
        float delta = r_plast - sp.r_bar;
        sp.delta = delta;
        sp.r_bar = sp.r_bar + sp.lam_r * delta;
#else
        if (t == 0) {
            float r_plast0 = r_true;
  #if !NO_ABL
            if (r_shuf_ext != nullptr) {
                r_plast0 = __ldg(&r_shuf_ext[(size_t)b * (size_t)shuf_T + (size_t)(t - shuf_t_base)]);
            }
            if (tax_offset != 0.0f) {
                r_plast0 = r_plast0 + tax_offset;
            }
  #endif
            sp.r_bar = r_plast0;
        }
#endif
    }
}

__device__ __forceinline__ void v3_step_pond_stage2_warp(
    int lane,
    int b,
    int t,
    int t_end,
    int t_rec_base,
    int rec_T,
    int t_traj_first,
    int traj_stride,
    int traj_S,
    int flags,
    float* __restrict__ rec_rew,
    float* __restrict__ traj_buf,
    PondSmem& sp,
    float* s_xraw,
    float* s_h_nxt
#if ACT_MODE == ACT_LIF
    , float* s_p_nxt,
    const float* s_p_cur
#endif
) {
    int phi = (t + sp.phi_fog) % 120;
    if (lane == 0) {
        int ts = t % 7200;
        float r_true = sp.r_true_cur;
        float s_val = sp.s_val_cur;
        float e_eff = sp.e_eff_cur;

        sp.r_sum += r_true;
        if (ts < 2400) {
            sp.s0_sum += r_true;
            sp.s0_cnt += 1;
        } else if (ts < 4800) {
            sp.s1_sum += r_true;
            sp.s1_cnt += 1;
        } else {
            sp.s2_sum += r_true;
            sp.s2_cnt += 1;
            if (ts < 5040) {
                sp.rev_sum += r_true;
                sp.rev_cnt += 1;
            }
        }
        if (phi < 72) {
            sp.clr_sum += r_true;
            sp.clr_cnt += 1;
        } else if (phi >= 80 && phi < 112) {
            sp.fog_sum += r_true;
            sp.fog_cnt += 1;
        }

        float pos_s = fmaxf(0.0f, s_val);
        float neg_s = fmaxf(0.0f, -s_val);
        float r_a = (s_xraw[0] + s_xraw[1]) + s_xraw[2];
        float r_b = (s_xraw[3] + s_xraw[4]) + s_xraw[5];
        sp.food_sum += pos_s * r_a + neg_s * r_b;
        sp.pois_sum += neg_s * r_a + pos_s * r_b;
        sp.eff_sum += e_eff;

        float abs_p = fmaxf(fabsf(sp.x), fabsf(sp.y));
        if (abs_p > 0.85f) sp.wall_cnt += 1;
        if (abs_p > sp.max_abs_p) sp.max_abs_p = abs_p;
        sp.speed_sum += sqrtf(sp.vx * sp.vx + sp.vy * sp.vy);

        if (rec_rew != nullptr) {
            rec_rew[(size_t)b * (size_t)rec_T + (size_t)(t - t_rec_base)] = r_true;
        }
    }
    __syncwarp(0xFFFFFFFFu);

    // 6-lane parallel blob consumption/growth; rare respawn ticks fall back to exact lane-0 m=0..5 order
    bool is_blob = (lane < N_BLOBS);
    bool is_grow = false;
    bool need_resp = false;
    bool grow_done = false;
    float e_upd = 0.0f;
    if (is_blob) {
        unsigned int bit = 1u << lane;
        is_grow = (sp.grow_mask & bit) != 0u;
        if (is_grow) {
            float e_n = sp.E[lane] + 0.05f;
            if (e_n >= 1.0f) {
                e_upd = 1.0f;
                grow_done = true;
            } else {
                e_upd = e_n;
            }
        } else {
            float e_n = sp.E[lane] - 0.030f * s_xraw[lane];
            if (e_n < 0.15f) {
                need_resp = true;
            } else {
                e_upd = e_n;
            }
        }
    }
    unsigned int resp_mask = __ballot_sync(0xFFFFFFFFu, is_blob && need_resp);
    unsigned int clear_grow_mask = __ballot_sync(0xFFFFFFFFu, is_blob && grow_done);

    if (resp_mask == 0u) {
        if (is_blob) {
            sp.E[lane] = e_upd;
        }
        if (lane == 0 && clear_grow_mask != 0u) {
            sp.grow_mask &= ~clear_grow_mask;
        }
    } else if (lane == 0) {
        float px = sp.x;
        float py = sp.y;
        for (int m = 0; m < N_BLOBS; ++m) {
            unsigned int bit = 1u << m;
            if (sp.grow_mask & bit) {
                float e_new = sp.E[m] + 0.05f;
                if (e_new >= 1.0f) {
                    sp.E[m] = 1.0f;
                    sp.grow_mask &= ~bit;
                } else {
                    sp.E[m] = e_new;
                }
            } else {
                float e_new = sp.E[m] - 0.030f * s_xraw[m];
                if (e_new < 0.15f) {
                    sp.resp_cnt += 1;
                    float best_x = 0.0f;
                    float best_y = 0.0f;
                    float best_margin = -1e9f;
                    for (int cand = 0; cand < 16; ++cand) {
                        float ux = v3_splitmix32_next(sp.world_seed, sp.rng_cnt);
                        float uy = v3_splitmix32_next(sp.world_seed, sp.rng_cnt);
                        float cx_c = -0.74f + 1.48f * ux;
                        float cy_c = -0.74f + 1.48f * uy;
                        float dx_s = cx_c - px;
                        float dy_s = cy_c - py;
                        float d_self = sqrtf(dx_s * dx_s + dy_s * dy_s);
                        float min_other = 1e9f;
                        for (int o = 0; o < N_BLOBS; ++o) {
                            if (o == m) continue;
                            float dx_o = cx_c - sp.cx[o];
                            float dy_o = cy_c - sp.cy[o];
                            float d_o = sqrtf(dx_o * dx_o + dy_o * dy_o);
                            if (d_o < min_other) min_other = d_o;
                        }
                        if (d_self >= 0.75f && min_other >= 0.36f) {
                            best_x = cx_c;
                            best_y = cy_c;
                            break;
                        }
                        float margin = fminf(d_self - 0.75f, min_other - 0.36f);
                        if (cand == 0 || margin > best_margin) {
                            best_margin = margin;
                            best_x = cx_c;
                            best_y = cy_c;
                        }
                    }
                    sp.cx[m] = best_x;
                    sp.cy[m] = best_y;
                    sp.E[m] = 0.15f;
                    sp.grow_mask |= bit;
                } else {
                    sp.E[m] = e_new;
                }
            }
        }
    }
    __syncwarp(0xFFFFFFFFu);

    if (lane == 0 && traj_buf != nullptr && traj_stride > 0 && t >= t_traj_first && ((t - t_traj_first) % traj_stride) == 0) {
        int s_idx = (t - t_traj_first) / traj_stride;
        if (s_idx < traj_S) {
#if NO_ABL
            float vf_t = sp.vf_cur;
#else
            float vf_t = ((flags & ABL_OMIT_SENS) == 0)
                ? sp.vf_cur
                : v3_v_fog_at(phi, (flags & ABL_NO_FOG) != 0);
#endif
            float* dst = traj_buf + (((size_t)b * (size_t)traj_S + (size_t)s_idx) * (size_t)TRAJ_PACK_DIM);
            dst[0] = sp.x;
            dst[1] = sp.y;
            dst[2] = sp.th;
            #pragma unroll
            for (int m = 0; m < N_BLOBS; ++m) {
                dst[3 + m] = sp.cx[m];
                dst[9 + m] = sp.cy[m];
                dst[15 + m] = sp.E[m];
            }
            dst[21] = vf_t;
            dst[22] = sp.us_stage1;
            dst[23] = s_h_nxt[P_DIM + N_MID + sp.inv_mot_perm[0]];
            dst[24] = s_h_nxt[P_DIM + N_MID + sp.inv_mot_perm[1]];
            dst[25] = s_h_nxt[P_DIM + N_MID + sp.inv_mot_perm[2]];
            dst[26] = s_h_nxt[P_DIM + N_MID + sp.inv_mot_perm[3]];
            dst[27] = sp.r_true_cur;
        }
    }

    if (t + 1 < t_end) {
        v3_compute_sensory_warp(
            lane, t + 1, flags, sp, s_xraw, s_h_nxt
#if ACT_MODE == ACT_LIF
            , s_p_nxt, s_p_cur
#endif
        );
    } else {
#if ACT_MODE == ACT_LIF
        if (lane < P_DIM) {
            s_p_nxt[lane] = s_p_cur[lane];
        }
#endif
    }
}
#endif
"""

    kernel = r"""
extern "C" __global__ void __launch_bounds__(BLOCK_THREADS, MIN_BLOCKS_PER_SM) v3_rollout_chunk(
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
    float tax_offset,
    int shuf_t_base,
    int shuf_T,
    int live_a1_use_t0,
    // PondBatch read-only world constants
    const float* __restrict__ g_cos_th_w,
    const float* __restrict__ g_sin_th_w,
    const float* __restrict__ g_cos_psi_w,
    const float* __restrict__ g_sin_psi_w,
    const float* __restrict__ g_s0_val,
    const int* __restrict__ g_phi_fog,
    const int* __restrict__ g_world_seed,
    const int* __restrict__ g_inv_mot_perm,
    const int* __restrict__ g_sens_perm,
    const int* __restrict__ g_s2_bounds,
    // PondWorld dynamic state & accumulators (persisted across chunks)
    float* __restrict__ g_pond_pose,
    float* __restrict__ g_pond_blobs,
    int* __restrict__ g_pond_i32,
    float* __restrict__ g_pond_acc,
    // Neural parameters & weights
    const float* __restrict__ g_lam_r,
    const float* __restrict__ g_lam_pre,
    const float* __restrict__ g_w1_pl,
    const float* __restrict__ g_w2_pl,
    const unsigned char* __restrict__ g_node_type,
#if REG_MODE == 1
    const int* __restrict__ nb_pk,
    float* __restrict__ g_W,
    float* __restrict__ g_e,
#elif REG_MODE == 2
    const unsigned short* __restrict__ nb_pk_t,
    float* __restrict__ g_W,
    float* __restrict__ g_e,
#else
    const unsigned short* __restrict__ nb_pk_t,
    float* __restrict__ g_W_t,
    float* __restrict__ g_e_t,
#endif
    const float* __restrict__ n_p4,
    float* __restrict__ g_h,
    float* __restrict__ g_u,
    float* __restrict__ g_p_src,
    float* __restrict__ g_r_bar,
    // Optional ablations, traces & live diagnostics
    const float* __restrict__ r_shuf_ext,
    const unsigned char* __restrict__ g_lesion,
    float* __restrict__ rec_rew,
    float* __restrict__ traj_buf,
    unsigned long long* __restrict__ g_live_acc,
    unsigned char* __restrict__ g_live_ever,
    int* __restrict__ g_live_a1_cnt,
    float* __restrict__ g_mot_max_abs
) {
    int b = (int)blockIdx.x;
    if (b >= B || t_start >= t_end) return;
    int tid = (int)threadIdx.x;

    __shared__ float s_h[2][N_SRC];
#if ACT_MODE == ACT_LIF
    __shared__ float s_p[2][N_SRC];
#endif
#if PLASTIC && (PLAST_MODE == PLAST_MLP)
    __shared__ float4 s_w1_pl_v4[8];  // 2 * 4 float4s = 128 B
    __shared__ float4 s_w2_pl_v4[2];  // 2 * 1 float4  =  32 B  -> total 160 B
#endif
    __shared__ PondSmem s_pond;
    __shared__ float s_xraw[P_DIM];
#if !NO_ABL
    __shared__ unsigned int s_live_acc[4];
#endif

    // Collaborative setup before initial barrier
#if PLASTIC && (PLAST_MODE == PLAST_MLP)
    if (tid < 8) {
        s_w1_pl_v4[tid] = __ldg(&(reinterpret_cast<const float4*>(g_w1_pl))[b * 8 + tid]);
    } else if (tid < 10) {
        s_w2_pl_v4[tid - 8] = __ldg(&(reinterpret_cast<const float4*>(g_w2_pl))[b * 2 + (tid - 8)]);
    }
#endif
#if !NO_ABL
    if (tid < 4) {
        s_live_acc[tid] = 0u;
    }
#endif

    if (tid == POND_TID) {
        int wp = (B_pond == B) ? b : (b % B_pond);
        // Load world constants
        s_pond.s2_cursor = 1;
        s_pond.cos_th_w = __ldg(&g_cos_th_w[wp]);
        s_pond.sin_th_w = __ldg(&g_sin_th_w[wp]);
        s_pond.cos_psi_w = __ldg(&g_cos_psi_w[wp]);
        s_pond.sin_psi_w = __ldg(&g_sin_psi_w[wp]);
        s_pond.s0_val = __ldg(&g_s0_val[wp]);
        s_pond.phi_fog = __ldg(&g_phi_fog[wp]);
        s_pond.world_seed = (unsigned int)__ldg(&g_world_seed[wp]);
        #pragma unroll
        for (int a = 0; a < A_PORTS; ++a) {
            s_pond.inv_mot_perm[a] = __ldg(&g_inv_mot_perm[wp * A_PORTS + a]);
        }
        #pragma unroll
        for (int s = 0; s < P_DIM; ++s) {
            s_pond.sens_perm[s] = __ldg(&g_sens_perm[wp * P_DIM + s]);
        }
        #pragma unroll
        for (int k = 0; k < 11; ++k) {
            s_pond.s2_bounds[k] = __ldg(&g_s2_bounds[wp * 11 + k]);
        }

        // Load dynamic pond pose, patches & counters
        const float* bp = g_pond_pose + (size_t)b * 6u;
        s_pond.x = bp[0];
        s_pond.y = bp[1];
        s_pond.vx = bp[2];
        s_pond.vy = bp[3];
        s_pond.th = bp[4];
        s_pond.om = bp[5];

        const float* bb = g_pond_blobs + (size_t)b * 18u;
        #pragma unroll
        for (int m = 0; m < N_BLOBS; ++m) {
            s_pond.cx[m] = bb[m];
            s_pond.cy[m] = bb[6 + m];
            s_pond.E[m] = bb[12 + m];
        }
        s_pond.grow_mask = (unsigned int)g_pond_i32[b * 2 + 0];
        s_pond.rng_cnt = (unsigned int)g_pond_i32[b * 2 + 1];

        // Load organism scalars & accumulators
        s_pond.r_bar = g_r_bar[b];
        s_pond.delta = 0.0f;
        s_pond.lam_r = __ldg(&g_lam_r[b]);
#if ACT_MODE == ACT_LIF
        float lp = __ldg(&g_lam_pre[b]);
        s_pond.lam_pre = lp;
        s_pond.om_lam_pre = 1.0f - lp;
#endif
        const float* ba = g_pond_acc + (size_t)b * (size_t)POND_ACC_DIM;
        s_pond.r_sum = ba[0];
        s_pond.s0_sum = ba[1];
        s_pond.s1_sum = ba[2];
        s_pond.s2_sum = ba[3];
        s_pond.rev_sum = ba[4];
        s_pond.fog_sum = ba[5];
        s_pond.clr_sum = ba[6];
        s_pond.food_sum = ba[7];
        s_pond.pois_sum = ba[8];
        s_pond.eff_sum = ba[9];
        s_pond.wall_cnt = (int)ba[10];
        s_pond.resp_cnt = (int)ba[11];
        s_pond.speed_sum = ba[12];
        s_pond.max_abs_p = ba[13];
        s_pond.mot_sat_cnt = (int)ba[14];
        s_pond.s0_cnt = (int)ba[15];
        s_pond.s1_cnt = (int)ba[16];
        s_pond.s2_cnt = (int)ba[17];
        s_pond.rev_cnt = (int)ba[18];
        s_pond.fog_cnt = (int)ba[19];
        s_pond.clr_cnt = (int)ba[20];

#if !NO_ABL
        if (g_mot_max_abs != nullptr) {
            #pragma unroll
            for (int k = 0; k < A_PORTS; ++k) {
                s_pond.mot_max_abs[k] = g_mot_max_abs[b * A_PORTS + k];
            }
        } else {
            #pragma unroll
            for (int k = 0; k < A_PORTS; ++k) {
                s_pond.mot_max_abs[k] = 0.0f;
            }
        }
#endif

        // Compute initial sensory x_{t_start} (and LIF p_sens(t_start)) directly into buf 0
#if REG_MODE >= 1
  #if ACT_MODE == ACT_LIF
        #pragma unroll
        for (int s = 0; s < P_DIM; ++s) {
            s_p[1][s] = g_p_src[(size_t)b * (size_t)N_SRC + (size_t)s];
        }
  #endif
    }
    if (tid >= POND_TID) {
        int pond_lane = tid - POND_TID;
        __syncwarp(0xFFFFFFFFu);
  #if ACT_MODE == ACT_LIF
        v3_compute_sensory_warp(pond_lane, t_start, flags, s_pond, s_xraw, s_h[0], s_p[0], s_p[1]);
  #else
        v3_compute_sensory_warp(pond_lane, t_start, flags, s_pond, s_xraw, s_h[0]);
  #endif
    }
#else
  #if ACT_MODE == ACT_LIF
        #pragma unroll
        for (int s = 0; s < P_DIM; ++s) {
            s_p[1][s] = g_p_src[(size_t)b * (size_t)N_SRC + (size_t)s];
        }
        v3_compute_sensory_t0(t_start, flags, s_pond, s_xraw, s_h[0], s_p[0], s_p[1]);
  #else
        v3_compute_sensory_t0(t_start, flags, s_pond, s_xraw, s_h[0]);
  #endif
    }
#endif

    // Load tissue states into buf 0 (honoring zero_h_fog on t_start and lesion_mask)
#if !NO_ABL
    int wp_init = (B_pond == B) ? b : (b % B_pond);
    bool zero_h_start = (t_start == 0)
                     && ((flags & ABL_ZERO_H_FOG) != 0)
                     && ((flags & ABL_NO_FOG) == 0)
                     && ((__ldg(&g_phi_fog[wp_init]) % 120) == 80);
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
        if (les_j || (zero_h_start && j < N_MID)) {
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
        if (les_j || (zero_h_start && j < N_MID)) {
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
    const float4* n_p4_f4 = reinterpret_cast<const float4*>(n_p4);

#if REG_MODE >= 1
    // Warp-specialized execution:
    //   - Warps [0 .. POND_TID/32 - 1]: neural tissue nodes ONLY (w[12], e[12], pk6[6] in regs).
    //   - Last warp [POND_TID .. BLOCK_THREADS - 1]: PondWorld physics & sensory ONLY (zero overlap!).
    // Both paths are 100% warp-uniform and hit exactly 2 * (t_end - t_start) __syncthreads().
    if (tid < POND_TID) {
        bool active = (tid < N_TIS);
        int bj = b * N_TIS + tid;
        float u_reg = active ? g_u[bj] : 0.0f;
        float decay_u_j = 1.0f;
  #if PLASTIC
        float eta_w_j = 0.0f;
        float decay_e_j = 1.0f;
    #if PLAST_MODE == PLAST_HAND
        float lam_w_j = 0.0f;
    #endif
  #endif
        // Packed flags:
        //   REG_MODE == 1: bits [0..11]=inh_mask, [12]=lesioned, [15]=pl_id (0=Exc,1=Inhib), [16..27]=dale_mask
        //   REG_MODE == 2: bit [12]=lesioned, [15]=pl_id
        unsigned int edge_flags = 0u;
        if (active) {
            float4 p4 = __ldg(&n_p4_f4[bj]);
            decay_u_j = 1.0f - p4.x;
  #if PLASTIC
            eta_w_j = p4.y;
            decay_e_j = 1.0f - p4.z;
    #if PLAST_MODE == PLAST_HAND
            lam_w_j = p4.w;
    #else
            if (g_node_type != nullptr && __ldg(&g_node_type[bj]) == TYPE_INHIB) {
                edge_flags |= (1u << 15);
            }
    #endif
  #endif
  #if !NO_ABL
            bool les_t = (tid < N_MID) && (g_lesion != nullptr) && (__ldg(&g_lesion[b * N_MID + tid]) != 0u);
            if (les_t) {
                edge_flags |= (1u << 12);
                u_reg = 0.0f;
            } else if (zero_h_start && tid < N_MID) {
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
                unsigned int k0 = (pk0 >> 12) & 0x7u;
                unsigned int k1 = (pk1 >> 12) & 0x7u;
                if (k0 == TYPE_INHIB) edge_flags |= (1u << (2 * p));
                if (k1 == TYPE_INHIB) edge_flags |= (1u << (2 * p + 1));
                if (k0 == TYPE_EXC || k0 == TYPE_INHIB) edge_flags |= (1u << (16 + 2 * p));
                if (k1 == TYPE_EXC || k1 == TYPE_INHIB) edge_flags |= (1u << (16 + 2 * p + 1));
                pk6[p] = (pk0 & 0xFFFu) | ((pk1 & 0xFFFu) << 16);
            }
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
  #if PLASTIC || !NO_ABL
            float rho_reg = 0.0f;
  #endif

            // Phase A: Unified neural forward RC + activation + eligibility trace (ZERO j >= N_MID branch!)
            if (active) {
  #if !NO_ABL
                bool is_les = (edge_flags & (1u << 12)) != 0u;
                if (is_les) {
                    u_reg = 0.0f;
                    s_h[nxt][P_DIM + tid] = 0.0f;
    #if ACT_MODE == ACT_LIF
                    s_p[nxt][P_DIM + tid] = 0.0f;
    #endif
    #if PLASTIC
                    #pragma unroll
                    for (int r = 0; r < K_IN; ++r) {
                        e[r] = 0.0f;
                    }
    #endif
                } else
  #endif
                {
  #if PLASTIC && (TRACE_MODE == TRACE_DIFF)
                    float h_prev_j = s_h_cur[P_DIM + tid];
  #endif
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
                        int src = (r & 1) ? (int)(pk6[r >> 1] >> 16) : (int)(pk6[r >> 1] & 0xFFFFu);
                        float m_wh = w[r] * s_h_cur[src];
                        if (edge_flags & (1u << r)) {
                            z_inh += m_wh;
                        } else {
                            z_pos += m_wh;
                        }
  #else
                        unsigned int pk = (unsigned int)__ldg(&nb_pk_t[b_tbase + r * N_TIS]);
                        int src = (int)(pk & 0xFFFu);
                        float m_wh = w[r] * s_h_cur[src];
                        if ((pk & 0x7000u) == (TYPE_INHIB << 12)) {
                            z_inh += m_wh;
                        } else {
                            z_pos += m_wh;
                        }
  #endif
                    }
  #if NO_ABL
                    float z_drv = z_pos - z_inh;
  #else
                    float z_drv = ((flags & ABL_INHIB) == 0) ? (z_pos - z_inh) : z_pos;
  #endif

                    float u_pre = decay_u_j * u_reg + z_drv;
                    float u_next;
                    float h_next;
  #if ACT_MODE == ACT_BITANH
                    u_next = u_pre;
                    h_next = tanhf(u_next);
  #elif ACT_MODE == ACT_POSTANH
                    u_next = u_pre;
                    h_next = (u_next > 0.0f) ? tanhf(u_next) : 0.0f;
  #else
                    h_next = (u_pre > 1.0f) ? 1.0f : 0.0f;
                    u_next = (h_next > 0.5f) ? 0.0f : u_pre;
                    float p_next = s_pond.om_lam_pre * p_prev_j + s_pond.lam_pre * h_next;
                    s_p[nxt][P_DIM + tid] = p_next;
  #endif
                    u_reg = u_next;
                    s_h[nxt][P_DIM + tid] = h_next;
  #if PLASTIC || !NO_ABL
                    rho_reg = h_next;
  #endif

  #if PLASTIC
    #if TRACE_MODE == TRACE_STATE
                    float psi = h_next;
    #else
                    float psi = h_next - h_prev_j;
    #endif
                    if (psi != 0.0f) {
                        #pragma unroll
                        for (int r = 0; r < K_IN; ++r) {
    #if REG_MODE == 1
                            int src = (r & 1) ? (int)(pk6[r >> 1] >> 16) : (int)(pk6[r >> 1] & 0xFFFFu);
                            bool is_inh = (edge_flags & (1u << r)) != 0u;
    #else
                            unsigned int pk = (unsigned int)__ldg(&nb_pk_t[b_tbase + r * N_TIS]);
                            int src = (int)(pk & 0xFFFu);
                            bool is_inh = ((pk & 0x7000u) == (TYPE_INHIB << 12));
    #endif
    #if ACT_MODE == ACT_LIF
                            float pi = s_p_cur[src];
    #else
                            float pi = s_h_cur[src];
    #endif
                            float term = psi * pi;
                            if (is_inh) term = -term;
                            e[r] = e[r] * decay_e_j + term;
                        }
                    } else {
                        #pragma unroll
                        for (int r = 0; r < K_IN; ++r) {
                            e[r] = e[r] * decay_e_j;
                        }
                    }
  #endif
                }
            }

  #if !NO_ABL
            // Optional live neural stats (warp-converged within neural warps, zero persistent regs)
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
                        int src = (r & 1) ? (int)(pk6[r >> 1] >> 16) : (int)(pk6[r >> 1] & 0xFFFFu);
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
                if ((tid & 31) == 0) {
                    atomicAdd(&s_live_acc[0], (unsigned int)__popc(fm));
                    atomicAdd(&s_live_acc[1], (unsigned int)__popc(sm));
                    atomicAdd(&s_live_acc[2], (unsigned int)nn_l);
                    atomicAdd(&s_live_acc[3], (unsigned int)ap_l);
                }
            }
  #endif

            // Sync #1: Commit h_t to s_h[nxt], wake PondWorld warp
            __syncthreads();

  #if !NO_ABL
            if (((flags & ABL_ZERO_H_FOG) != 0) && ((flags & ABL_NO_FOG) == 0)) {
                if (((t + 1 + s_pond.phi_fog) % 120) == 80) {
                    if (tid < N_MID) {
                        u_reg = 0.0f;
                        s_h[nxt][P_DIM + tid] = 0.0f;
    #if ACT_MODE == ACT_LIF
                        s_p[nxt][P_DIM + tid] = 0.0f;
    #endif
                    }
                }
            }
  #endif

            // Sync #2: Wait for PondWorld warp to broadcast s_pond.delta & next sensory
            __syncthreads();

            // Phase C: Unified local plasticity across ALL N_tis neurons (ZERO motor privilege!)
  #if PLASTIC
            if (active) {
    #if NO_ABL
                bool do_upd = true;
    #else
                bool do_upd = ((edge_flags & (1u << 12)) == 0u)
                           && ((tid >= N_MID) || ((flags & ABL_FREEZE_MID_PLAST) == 0));
    #endif
                if (do_upd) {
                    float delta_val = s_pond.delta;
                    float rho_sq = rho_reg * rho_reg;
    #if REG_MODE == 2
                    int b_tbase = b * K_IN * N_TIS + tid;
    #endif
    #if PLAST_MODE == PLAST_HAND
                    float w_dec = 1.0f - lam_w_j * rho_sq;
                    #pragma unroll
                    for (int r = 0; r < K_IN; ++r) {
                        float er = e[r];
                        float w_new = (delta_val != 0.0f && er != 0.0f)
                            ? (w_dec * w[r] + eta_w_j * tanhf(delta_val * er))
                            : (w_dec * w[r]);
      #if REG_MODE == 1
                        if (edge_flags & (1u << (16 + r))) {
                            w_new = fmaxf(0.0f, w_new);
                        }
      #else
                        unsigned int pk = (unsigned int)__ldg(&nb_pk_t[b_tbase + r * N_TIS]);
                        unsigned int knd = (pk >> 12) & 0x7u;
                        if (knd == TYPE_EXC || knd == TYPE_INHIB) {
                            w_new = fmaxf(0.0f, w_new);
                        }
      #endif
                        w[r] = w_new;
                    }
    #else
                    bool has_L = (delta_val != 0.0f);
                    int pl_id = (int)((edge_flags >> 15) & 1u);
                    const float4* my_w1_v4 = s_w1_pl_v4 + pl_id * 4;
                    float4 my_w2_v4 = s_w2_pl_v4[pl_id];
                    #pragma unroll
                    for (int r = 0; r < K_IN; ++r) {
                        float er = e[r];
                        float wr = w[r];
                        if (er == 0.0f && (rho_sq == 0.0f || wr == 0.0f)) continue;
                        float y = v3_eval_fplast(er, wr, delta_val, rho_sq, has_L, my_w1_v4, my_w2_v4);
                        float w_new = (y != 0.0f) ? (wr + eta_w_j * tanhf(y)) : wr;
      #if REG_MODE == 1
                        if (edge_flags & (1u << (16 + r))) {
                            w_new = fmaxf(0.0f, w_new);
                        }
      #else
                        unsigned int pk = (unsigned int)__ldg(&nb_pk_t[b_tbase + r * N_TIS]);
                        unsigned int knd = (pk >> 12) & 0x7u;
                        if (knd == TYPE_EXC || knd == TYPE_INHIB) {
                            w_new = fmaxf(0.0f, w_new);
                        }
      #endif
                        w[r] = w_new;
                    }
    #endif
                }
            }
  #endif
            // Sync #3: wait for Stage-2 PondWorld (sensory(t+1)) + Phase C before next tick
            __syncthreads();
            buf = nxt;
        }

        // Writeback neural state (exact chunk persistence)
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
  #if ACT_MODE == ACT_LIF
            g_p_src[(size_t)b * (size_t)N_SRC + (size_t)(P_DIM + tid)] = s_p[buf][P_DIM + tid];
  #else
            if (g_p_src != nullptr) {
                g_p_src[(size_t)b * (size_t)N_SRC + (size_t)(P_DIM + tid)] = s_h[buf][P_DIM + tid];
            }
  #endif
        }
    } else {
        // Dedicated 32-lane PondWorld worker warp (`tid >= POND_TID`, pipelined Stage-1 / Stage-2!)
        int lane = tid - POND_TID;
        #pragma unroll 1
        for (int t = t_start; t < t_end; ++t) {
            int nxt = buf ^ 1;
            // Sync #1: Wait for neural warps to commit h_t
            __syncthreads();

            v3_step_pond_stage1_warp(
                lane, b, t, flags, tax_offset, shuf_t_base, shuf_T,
                r_shuf_ext, s_pond, s_xraw, s_h[nxt]
            );

            // Sync #2: Broadcast s_pond.delta -> neural Phase C runs concurrently with Stage 2!
            __syncthreads();

            v3_step_pond_stage2_warp(
                lane, b, t, t_end, t_rec_base, rec_T, t_traj_first, traj_stride, traj_S,
                flags, rec_rew, traj_buf, s_pond, s_xraw, s_h[nxt]
  #if ACT_MODE == ACT_LIF
                , s_p[nxt], s_p[buf]
  #endif
            );

            // Sync #3: Commit sensory(t+1) in s_h[nxt][0..15] before next tick
            __syncthreads();
            buf = nxt;
        }

        if (lane == 0) {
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
    // REG_MODE == 0: Large-brain stride path (`N_TIS > 1024`, e.g. n_mid=1152),
    // coalesced `[B, K_IN, N_TIS]` L2-resident weights & traces + 2 syncs/tick.
    int b_edge_base = b * K_IN * N_TIS;

  #if !NO_ABL
    #pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
        int j = tid + it * BLOCK_THREADS;
        if (j < N_MID) {
            bool les_j = (g_lesion != nullptr) && (__ldg(&g_lesion[b * N_MID + j]) != 0u);
            if (les_j || zero_h_start) {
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
  #if PLASTIC && !NO_ABL
        float rho_arr[MAX_ITERS];
        #pragma unroll
        for (int it = 0; it < MAX_ITERS; ++it) rho_arr[it] = 0.0f;
  #endif

        // Phase A: Unified neural forward RC + activation + eligibility trace
        #pragma unroll
        for (int it = 0; it < MAX_ITERS; ++it) {
            int j = tid + it * BLOCK_THREADS;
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
    #endif
                } else
  #endif
                {
  #if PLASTIC && (TRACE_MODE == TRACE_DIFF)
                    float h_prev_j = s_h_cur[P_DIM + j];
  #endif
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
                        if ((pk & 0x7000u) == (TYPE_INHIB << 12)) {
                            z_inh += m_wh;
                        } else {
                            z_pos += m_wh;
                        }
                    }
  #if NO_ABL
                    float z_drv = z_pos - z_inh;
  #else
                    float z_drv = ((flags & ABL_INHIB) == 0) ? (z_pos - z_inh) : z_pos;
  #endif
                    float4 p4 = __ldg(&n_p4_f4[bj]);
                    float u_pre = (1.0f - p4.x) * g_u[bj] + z_drv;
                    float u_next;
                    float h_next;
  #if ACT_MODE == ACT_BITANH
                    u_next = u_pre;
                    h_next = tanhf(u_next);
  #elif ACT_MODE == ACT_POSTANH
                    u_next = u_pre;
                    h_next = (u_next > 0.0f) ? tanhf(u_next) : 0.0f;
  #else
                    h_next = (u_pre > 1.0f) ? 1.0f : 0.0f;
                    u_next = (h_next > 0.5f) ? 0.0f : u_pre;
                    s_p[nxt][P_DIM + j] = s_pond.om_lam_pre * p_prev_j + s_pond.lam_pre * h_next;
  #endif
                    g_u[bj] = u_next;
                    s_h[nxt][P_DIM + j] = h_next;
  #if PLASTIC && !NO_ABL
                    rho_arr[it] = h_next;
  #endif

  #if PLASTIC
                    float decay_e_j = 1.0f - p4.z;
    #if TRACE_MODE == TRACE_STATE
                    float psi = h_next;
    #else
                    float psi = h_next - h_prev_j;
    #endif
                    if (psi != 0.0f) {
                        #pragma unroll
                        for (int r = 0; r < K_IN; ++r) {
                            int eo = b_edge_base + r * N_TIS + j;
                            unsigned int pk = (unsigned int)__ldg(&nb_pk_t[eo]);
                            int src = (int)(pk & 0xFFFu);
                            bool is_inh = ((pk & 0x7000u) == (TYPE_INHIB << 12));
    #if ACT_MODE == ACT_LIF
                            float pi = s_p_cur[src];
    #else
                            float pi = s_h_cur[src];
    #endif
                            float term = psi * pi;
                            if (is_inh) term = -term;
                            g_e_t[eo] = g_e_t[eo] * decay_e_j + term;
                        }
                    } else {
                        #pragma unroll
                        for (int r = 0; r < K_IN; ++r) {
                            int eo = b_edge_base + r * N_TIS + j;
                            g_e_t[eo] = g_e_t[eo] * decay_e_j;
                        }
                    }
  #endif
                }
            }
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
                if ((tid & 31) == 0) {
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

        // Phase B: tid == 0 PondWorld + RPE + next sensory; parallel zero_h_fog for j < N_MID
        if (tid == 0) {
            v3_step_pond_t0(
                b, t, t_end, t_rec_base, rec_T, t_traj_first, traj_stride, traj_S,
                flags, tax_offset, shuf_t_base, shuf_T,
                r_shuf_ext, rec_rew, traj_buf,
                s_pond, s_xraw, s_h[nxt]
  #if ACT_MODE == ACT_LIF
                , s_p[nxt], s_p[buf]
  #endif
            );
        }
  #if !NO_ABL
        if (((flags & ABL_ZERO_H_FOG) != 0) && ((flags & ABL_NO_FOG) == 0)) {
            if (((t + 1 + s_pond.phi_fog) % 120) == 80) {
                #pragma unroll
                for (int it = 0; it < MAX_ITERS; ++it) {
                    int j = tid + it * BLOCK_THREADS;
                    if (j < N_MID) {
                        g_u[b * N_TIS + j] = 0.0f;
                        s_h[nxt][P_DIM + j] = 0.0f;
    #if ACT_MODE == ACT_LIF
                        s_p[nxt][P_DIM + j] = 0.0f;
    #endif
                    }
                }
            }
        }
  #endif

        // Sync #2
        __syncthreads();

        // Phase C: Unified local plasticity across ALL N_tis neurons
  #if PLASTIC
        {
            float delta_val = s_pond.delta;
    #if PLAST_MODE == PLAST_MLP
            bool has_L = (delta_val != 0.0f);
    #endif
            #pragma unroll
            for (int it = 0; it < MAX_ITERS; ++it) {
                int j = tid + it * BLOCK_THREADS;
                if (j < N_TIS) {
    #if NO_ABL
                    bool do_upd = true;
    #else
                    bool is_les = (j < N_MID) && (g_lesion != nullptr) && (__ldg(&g_lesion[b * N_MID + j]) != 0u);
                    bool do_upd = (!is_les) && ((j >= N_MID) || ((flags & ABL_FREEZE_MID_PLAST) == 0));
    #endif
                    if (do_upd) {
                        int bj = b * N_TIS + j;
    #if NO_ABL
                        float rho_j = s_h[nxt][P_DIM + j];
    #else
                        float rho_j = rho_arr[it];
    #endif
                        float rho_sq = rho_j * rho_j;
    #if PLAST_MODE == PLAST_HAND
                        float4 p4 = __ldg(&n_p4_f4[bj]);
                        float eta_j = p4.y;
                        float w_dec = 1.0f - p4.w * rho_sq;
                        #pragma unroll
                        for (int r = 0; r < K_IN; ++r) {
                            int eo = b_edge_base + r * N_TIS + j;
                            unsigned int pk = (unsigned int)__ldg(&nb_pk_t[eo]);
                            unsigned int knd = (pk >> 12) & 0x7u;
                            float er = g_e_t[eo];
                            float wr = g_W_t[eo];
                            float w_new = (delta_val != 0.0f && er != 0.0f)
                                ? (w_dec * wr + eta_j * tanhf(delta_val * er))
                                : (w_dec * wr);
                            if (knd == TYPE_EXC || knd == TYPE_INHIB) {
                                w_new = fmaxf(0.0f, w_new);
                            }
                            g_W_t[eo] = w_new;
                        }
    #else
                        float eta_j = __ldg(&n_p4[bj * 4 + 1]);
                        int pl_id = (g_node_type != nullptr && __ldg(&g_node_type[bj]) == TYPE_INHIB) ? 1 : 0;
                        const float4* my_w1_v4 = s_w1_pl_v4 + pl_id * 4;
                        float4 my_w2_v4 = s_w2_pl_v4[pl_id];
                        #pragma unroll
                        for (int r = 0; r < K_IN; ++r) {
                            int eo = b_edge_base + r * N_TIS + j;
                            float er = g_e_t[eo];
                            if (er == 0.0f && rho_sq == 0.0f) continue;
                            float wr = g_W_t[eo];
                            if (er == 0.0f && wr == 0.0f) continue;
                            float y = v3_eval_fplast(er, wr, delta_val, rho_sq, has_L, my_w1_v4, my_w2_v4);
                            float w_new = (y != 0.0f) ? (wr + eta_j * tanhf(y)) : wr;
                            unsigned int pk = (unsigned int)__ldg(&nb_pk_t[eo]);
                            unsigned int knd = (pk >> 12) & 0x7u;
                            if (knd == TYPE_EXC || knd == TYPE_INHIB) {
                                w_new = fmaxf(0.0f, w_new);
                            }
                            g_W_t[eo] = w_new;
                        }
    #endif
                    }
                }
            }
        }
  #endif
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

    // Writeback PondWorld state, accumulators & live counters (tid == POND_TID)
    if (tid == POND_TID) {
        float* bp = g_pond_pose + (size_t)b * 6u;
        bp[0] = s_pond.x;
        bp[1] = s_pond.y;
        bp[2] = s_pond.vx;
        bp[3] = s_pond.vy;
        bp[4] = s_pond.th;
        bp[5] = s_pond.om;

        float* bb = g_pond_blobs + (size_t)b * 18u;
        #pragma unroll
        for (int m = 0; m < N_BLOBS; ++m) {
            bb[m] = s_pond.cx[m];
            bb[6 + m] = s_pond.cy[m];
            bb[12 + m] = s_pond.E[m];
        }
        g_pond_i32[b * 2 + 0] = (int)s_pond.grow_mask;
        g_pond_i32[b * 2 + 1] = (int)s_pond.rng_cnt;
        g_r_bar[b] = s_pond.r_bar;

        float* ba = g_pond_acc + (size_t)b * (size_t)POND_ACC_DIM;
        ba[0] = s_pond.r_sum;
        ba[1] = s_pond.s0_sum;
        ba[2] = s_pond.s1_sum;
        ba[3] = s_pond.s2_sum;
        ba[4] = s_pond.rev_sum;
        ba[5] = s_pond.fog_sum;
        ba[6] = s_pond.clr_sum;
        ba[7] = s_pond.food_sum;
        ba[8] = s_pond.pois_sum;
        ba[9] = s_pond.eff_sum;
        ba[10] = (float)s_pond.wall_cnt;
        ba[11] = (float)s_pond.resp_cnt;
        ba[12] = s_pond.speed_sum;
        ba[13] = s_pond.max_abs_p;
        ba[14] = (float)s_pond.mot_sat_cnt;
        ba[15] = (float)s_pond.s0_cnt;
        ba[16] = (float)s_pond.s1_cnt;
        ba[17] = (float)s_pond.s2_cnt;
        ba[18] = (float)s_pond.rev_cnt;
        ba[19] = (float)s_pond.fog_cnt;
        ba[20] = (float)s_pond.clr_cnt;

#if !NO_ABL
        if (g_live_acc != nullptr) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                g_live_acc[(size_t)b * 4u + (size_t)i] += (unsigned long long)s_live_acc[i];
            }
        }
        if (g_mot_max_abs != nullptr) {
            #pragma unroll
            for (int k = 0; k < A_PORTS; ++k) {
                g_mot_max_abs[b * A_PORTS + k] = s_pond.mot_max_abs[k];
            }
        }
#endif
    }
}
"""
    return defs + "\n" + helpers + "\n" + kernel


# ---------------------------------------------------------------------------
# Compilation, Atomic Disk Cache & Zero-Spill Enforcement
# ---------------------------------------------------------------------------

def _select_launch_plan(n_mid: int) -> list[tuple[int, int, int, int]]:
    """Return ordered `(block_threads, reg_mode, max_iters, min_blks_per_sm)` attempts for any `n_mid`."""
    nm = int(n_mid)
    nt = nm + A_PORTS
    if nm < 1 or nt + P_DIM > 4096:
        raise ValueError(
            f"n_mid={nm} (n_tis={nt}) out of 12-bit src_idx range (expected 1 <= n_mid <= {4096 - P_DIM - A_PORTS})"
        )
    if nt <= 992:
        # Reserve 1 dedicated warp (+32 threads) for warp-specialized PondWorld physics/sensory
        # so neural warps (`w[12], e[12], pk6[6]`) never share register live ranges with PondWorld.
        bt_neural = max(64, ((nt + 31) // 32) * 32)
        bt = bt_neural + 32
        if bt <= 448:
            return [
                (bt, 1, 1, 2),   # 2 blk/SM full reg residency (warp-specialized)
                (bt, 2, 1, 2),   # 2 blk/SM reg-lean (__ldg nb_pk_t)
                (bt, 1, 1, 1),   # 1 blk/SM full reg residency
                (bt, 2, 1, 1),   # 1 blk/SM reg-lean
                (min(768, bt_neural), 0, max(2, (nt + min(768, bt_neural) - 1) // min(768, bt_neural)), 1),
            ]
        attempts_mid: list[tuple[int, int, int, int]] = [
            (bt, 1, 1, 1),   # Full register residency: w[12] + e[12] + pk6[6] (warp-specialized)
            (bt, 2, 1, 1),   # Register-lean fallback: w[12] + e[12], nb_pk_t via __ldg
        ]
        for bt_fb in (768, 640, 512, 384):
            if bt_fb <= bt_neural:
                attempts_mid.append((bt_fb, 0, max(2, (nt + bt_fb - 1) // bt_fb), 1))
        return attempts_mid
    # Expanded brain (`n_tis > 1024`, e.g. n_mid=1152 -> n_tis=1156): bt=(768,640,512,384) ladder
    attempts: list[tuple[int, int, int, int]] = []
    for bt in (768, 640, 512, 384):
        max_iters = max(2, (nt + bt - 1) // bt)
        if max_iters <= 6:
            attempts.append((bt, 0, max_iters, 1))
    if not attempts:
        bt = 1024
        attempts.append((bt, 0, max(2, (nt + bt - 1) // bt), 1))
    return attempts


def _compile_single_v3_variant(
    *,
    n_mid: int,
    body_mode: int,
    act_mode: int,
    trace_mode: int,
    plast_mode: int,
    plastic: bool,
    reg_mode: int,
    block_threads: int,
    min_blks_per_sm: int,
    max_iters: int,
    no_abl: bool = False,
    props: Any,
    nvrtc: ctypes.CDLL,
    nvcuda: ctypes.CDLL,
    nvrtc_name: str,
) -> tuple[ctypes.c_void_p, ctypes.c_void_p, dict[str, Any]]:
    maj, min_ = int(props.major), int(props.minor)
    src = build_v3_cuda_source(
        n_mid=n_mid,
        body_mode=body_mode,
        act_mode=act_mode,
        trace_mode=trace_mode,
        plast_mode=plast_mode,
        plastic=plastic,
        reg_mode=reg_mode,
        block_threads=block_threads,
        min_blks_per_sm=min_blks_per_sm,
        max_iters=max_iters,
        no_abl=no_abl,
    )
    cuda_ver = str(torch.version.cuda or "unknown")
    digest = hashlib.sha256(
        f"{_KERNEL_VERSION_TAG}|{nvrtc_name}|{cuda_ver}|sm_{maj}{min_}|flags=--fmad=false|"
        f"nm={n_mid}|bm={body_mode}|am={act_mode}|tm={trace_mode}|pm={plast_mode}|pl={int(plastic)}|"
        f"na={int(no_abl)}|rm={reg_mode}|bt={block_threads}|mb={min_blks_per_sm}|mi={max_iters}|{src}".encode("utf-8")
    ).hexdigest()[:32]

    raw_bytes, used_ext = _compile_nvrtc_image(
        src=src,
        cu_name=b"celltype_v3.cu",
        cache_prefix="v3ct",
        digest=digest,
        maj=maj,
        min_=min_,
        nvrtc=nvrtc,
        err_ctx=(
            f"v3_rollout_chunk(nm={n_mid},bm={body_mode},am={act_mode},tm={trace_mode},"
            f"pm={plast_mode},pl={int(plastic)},na={int(no_abl)},rm={reg_mode},bt={block_threads})"
        ),
    )

    img = ctypes.create_string_buffer(raw_bytes, len(raw_bytes))
    mod = ctypes.c_void_p()
    fn = ctypes.c_void_p()
    rc = nvcuda.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(img, ctypes.c_void_p))
    if rc != 0:
        raise RuntimeError(f"cuModuleLoadData(v3_rollout_chunk) failed with rc={rc}")
    rc = nvcuda.cuModuleGetFunction(ctypes.byref(fn), mod, b"v3_rollout_chunk")
    if rc != 0:
        raise RuntimeError(f"cuModuleGetFunction(v3_rollout_chunk) failed with rc={rc}")

    shm, loc, regs, max_thr = ctypes.c_int(), ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    assert nvcuda.cuFuncGetAttribute(ctypes.byref(max_thr), CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, fn) == 0
    assert nvcuda.cuFuncGetAttribute(ctypes.byref(shm), CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, fn) == 0
    assert nvcuda.cuFuncGetAttribute(ctypes.byref(loc), CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, fn) == 0
    assert nvcuda.cuFuncGetAttribute(ctypes.byref(regs), CU_FUNC_ATTRIBUTE_NUM_REGS, fn) == 0

    blks_sm = ctypes.c_int(0)
    if int(max_thr.value) >= int(block_threads):
        nvcuda.cuOccupancyMaxActiveBlocksPerMultiprocessor(
            ctypes.byref(blks_sm), fn, int(block_threads), ctypes.c_size_t(0)
        )

    attrs: dict[str, Any] = {
        "kernel": "v3_rollout_chunk",
        "version_tag": _KERNEL_VERSION_TAG,
        "arch": f"sm_{maj}{min_}",
        "image_kind": used_ext.lstrip("."),
        "n_mid": int(n_mid),
        "n_tis": int(n_mid) + A_PORTS,
        "n_src": P_DIM + int(n_mid) + A_PORTS,
        "body_mode": int(body_mode),
        "act_mode": int(act_mode),
        "trace_mode": int(trace_mode),
        "plast_mode": int(plast_mode),
        "plastic": bool(plastic),
        "no_abl": bool(no_abl),
        "reg_mode": int(reg_mode),
        "block_threads": int(block_threads),
        "min_blks_per_sm": int(min_blks_per_sm),
        "max_iters": int(max_iters),
        "static_shm_bytes": int(shm.value),
        "dyn_smem_bytes": 0,
        "shared_bytes": int(shm.value),
        "local_spill_bytes": int(loc.value),
        "num_regs": int(regs.value),
        "max_threads_per_block": int(max_thr.value),
        "active_blks_per_sm": int(blks_sm.value),
        "fmad_disabled": True,
    }
    return mod, fn, attrs


def _get_or_compile_v3_kernel(
    *,
    n_mid: int,
    body_mode: int | str,
    act_mode: int | str,
    trace_mode: int | str,
    plast_mode: int | str,
    plastic: bool,
    no_abl: bool = False,
    device: torch.device,
) -> tuple[ctypes.c_void_p, ctypes.c_void_p, dict[str, Any]]:
    dev_idx = 0 if device.index is None else int(device.index)
    props = torch.cuda.get_device_properties(dev_idx)
    maj, min_ = int(props.major), int(props.minor)
    nm = int(n_mid)
    bm = normalize_body_mode(body_mode)
    am = normalize_act_mode(act_mode)
    pl = bool(plastic)
    # When plastic=False, trace_mode & plast_mode are dead code -> fold to canonical (0, 0) (384 -> 240 cubins)
    tm = normalize_trace_mode(trace_mode) if pl else TRACE_STATE
    pm = normalize_plast_mode(plast_mode) if pl else PLAST_HAND
    na = bool(no_abl)

    cache_key = (maj, min_, nm, bm, am, tm, pm, int(pl), int(na))
    if cache_key in _V3_KERNEL_CACHE:
        return _V3_KERNEL_CACHE[cache_key]

    plan = _select_launch_plan(nm)
    nvrtc, nvcuda, nvrtc_name = _init_nvrtc()
    last_attrs: dict[str, Any] | None = None
    chosen: tuple[ctypes.c_void_p, ctypes.c_void_p, dict[str, Any]] | None = None

    for bt_try, rm_try, mi_try, mb_try in plan:
        mod, fn, attrs = _compile_single_v3_variant(
            n_mid=nm,
            body_mode=bm,
            act_mode=am,
            trace_mode=tm,
            plast_mode=pm,
            plastic=pl,
            reg_mode=rm_try,
            block_threads=bt_try,
            min_blks_per_sm=mb_try,
            max_iters=mi_try,
            no_abl=na,
            props=props,
            nvrtc=nvrtc,
            nvcuda=nvcuda,
            nvrtc_name=nvrtc_name,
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
            f"Celltype V3 NVRTC kernel failed hard constraints (0 B spill, 0<regs<=255, >=1 blk/SM): {last_attrs}"
        )
    mod, fn, attrs = chosen
    if attrs["local_spill_bytes"] != 0:
        raise RuntimeError(f"Celltype V3 NVRTC local register spill forbidden: {attrs}")
    if not (0 < attrs["num_regs"] <= 255):
        raise RuntimeError(f"Celltype V3 NVRTC invalid num_regs: {attrs}")
    if attrs["active_blks_per_sm"] < 1:
        raise RuntimeError(f"Celltype V3 NVRTC zero active blocks/SM: {attrs}")

    _V3_KERNEL_CACHE[cache_key] = (mod, fn, attrs)
    return mod, fn, attrs


def probe_v3_kernel_attrs(
    *,
    n_mid: int = 768,
    body_mode: int | str = BODY_JELLY,
    act_mode: int | str = ACT_BITANH,
    trace_mode: int | str = TRACE_DIFF,
    plast_mode: int | str = PLAST_HAND,
    plastic: bool = True,
    no_abl: bool = False,
    gpu_profile: str = "auto",
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Compile (or fetch cached) Celltype V3 CUDA rollout kernel and return exact hardware attributes."""
    enforce_pure_fp32()
    bm = normalize_body_mode(body_mode)
    am = normalize_act_mode(act_mode)
    tm = normalize_trace_mode(trace_mode)
    pm = normalize_plast_mode(plast_mode)
    dev = torch.device(device)
    _, _, attrs = _get_or_compile_v3_kernel(
        n_mid=int(n_mid),
        body_mode=bm,
        act_mode=am,
        trace_mode=tm,
        plast_mode=pm,
        plastic=bool(plastic),
        no_abl=bool(no_abl),
        device=dev,
    )
    out = dict(attrs)
    out["trace_mode_requested"] = int(tm)
    out["plast_mode_requested"] = int(pm)
    out["gpu_profile"] = v3_detect_gpu_profile(gpu_profile)
    return out


get_v3_kernel_attrs = probe_v3_kernel_attrs


def probe_all_v3_kernels(
    *,
    n_mids: tuple[int, ...] = (192, 384, 768, 1152),
    gpu_profile: str = "auto",
    device: torch.device | str = "cuda",
    verbose: bool = True,
) -> dict[str, Any]:
    """Probe all 384 rollout variants (240 unique .cubins) + 4 dev_wire kernels and enforce 0 B spill."""
    enforce_pure_fp32()
    dev = torch.device(device)
    t0 = time.perf_counter()

    rollout_variants: dict[str, dict[str, Any]] = {}
    unique_cubins: dict[tuple[Any, ...], dict[str, Any]] = {}
    dev_wire_attrs: dict[str, dict[str, Any]] = {}

    max_regs = 0
    max_regs_n768 = 0
    max_smem_n768_hand = 0
    max_smem_n768_mlp = 0
    max_smem_n768_lif_mlp = 0
    zero_spill_count = 0

    for nm in n_mids:
        for bm_name, bm_id in BODY_MAP.items():
            for am_name, am_id in ACT_MAP.items():
                for tm_name, tm_id in TRACE_MAP.items():
                    for pm_name, pm_id in PLAST_MAP.items():
                        for pl in (True, False):
                            for na in (False, True):
                                attrs = probe_v3_kernel_attrs(
                                    n_mid=nm,
                                    body_mode=bm_id,
                                    act_mode=am_id,
                                    trace_mode=tm_id,
                                    plast_mode=pm_id,
                                    plastic=pl,
                                    no_abl=na,
                                    gpu_profile=gpu_profile,
                                    device=dev,
                                )
                                assert attrs["local_spill_bytes"] == 0, f"Spill detected: {attrs}"
                                assert 0 < attrs["num_regs"] <= 255, f"Invalid regs: {attrs}"
                                assert attrs["active_blks_per_sm"] >= 1, f"Zero occupancy: {attrs}"
                                zero_spill_count += 1

                                vkey = f"n{nm}_{bm_name}_{am_name}_{tm_name}_{pm_name}_pl{int(pl)}_na{int(na)}"
                                rollout_variants[vkey] = attrs

                                ckey = (
                                    attrs["n_mid"],
                                    attrs["body_mode"],
                                    attrs["act_mode"],
                                    attrs["trace_mode"],
                                    attrs["plast_mode"],
                                    attrs["plastic"],
                                    attrs["no_abl"],
                                )
                                unique_cubins[ckey] = attrs

                                nr = int(attrs["num_regs"])
                                max_regs = max(max_regs, nr)
                                if nm == 768:
                                    max_regs_n768 = max(max_regs_n768, nr)
                                    shm = int(attrs["shared_bytes"])
                                    if am_id == ACT_LIF and pm_id == PLAST_MLP and pl:
                                        max_smem_n768_lif_mlp = max(max_smem_n768_lif_mlp, shm)
                                    elif pm_id == PLAST_MLP and pl:
                                        max_smem_n768_mlp = max(max_smem_n768_mlp, shm)
                                    elif am_id != ACT_LIF and (not pl or pm_id == PLAST_HAND):
                                        max_smem_n768_hand = max(max_smem_n768_hand, shm)

    for nm in n_mids:
        dw_a = get_v2_dev_wire_attrs(n_mid=nm, device=dev)
        assert dw_a["local_spill_bytes"] == 0, f"dev_wire spill detected: {dw_a}"
        assert 0 < dw_a["num_regs"] <= 255, f"dev_wire invalid regs: {dw_a}"
        assert dw_a["active_blks_per_sm"] >= 1, f"dev_wire zero occupancy at n_mid={nm}: {dw_a}"
        zero_spill_count += 1
        max_regs = max(max_regs, int(dw_a["num_regs"]))
        dev_wire_attrs[f"n{nm}"] = dw_a

    total_checked = len(rollout_variants) + len(dev_wire_attrs)
    wall_s = time.perf_counter() - t0
    arch = next(iter(unique_cubins.values()))["arch"] if unique_cubins else "unknown"
    rep: dict[str, Any] = {
        "arch": arch,
        "version_tag": _KERNEL_VERSION_TAG,
        "total_variants_checked": total_checked,
        "rollout_variants_checked": len(rollout_variants),
        "unique_rollout_cubins": len(unique_cubins),
        "dev_wire_checked": len(dev_wire_attrs),
        "zero_spill_count": zero_spill_count,
        "all_zero_spill": zero_spill_count == total_checked,
        "max_regs": max_regs,
        "max_regs_n768": max_regs_n768,
        "smem_n768_hand_bytes": max_smem_n768_hand,
        "smem_n768_mlp_bytes": max_smem_n768_mlp,
        "smem_n768_lif_mlp_bytes": max_smem_n768_lif_mlp,
        "wall_s": round(wall_s, 3),
        "rollout_variants": rollout_variants,
        "dev_wire_attrs": dev_wire_attrs,
    }
    if verbose:
        print(
            f"[Celltype V3 Kernel Gate PASS] arch={arch} "
            f"zero_spill={zero_spill_count}/{total_checked} "
            f"(rollout={len(rollout_variants)} -> {len(unique_cubins)} cubins, dev_wire={len(dev_wire_attrs)}) | "
            f"max_regs={max_regs} (n768={max_regs_n768}) | "
            f"smem_n768: hand={max_smem_n768_hand}B mlp={max_smem_n768_mlp}B lif_mlp={max_smem_n768_lif_mlp}B | "
            f"wall={wall_s:.2f}s",
            flush=True,
        )
    return rep


# ---------------------------------------------------------------------------
# Main CUDA Rollout Entry Point (`run_v3_rollout_cuda`)
# ---------------------------------------------------------------------------

def _as_batch_vec_f32(x: torch.Tensor | float, B: int, device: torch.device, name: str) -> torch.Tensor:
    if isinstance(x, (int, float)):
        return torch.full((B,), float(x), dtype=torch.float32, device=device)
    t = x.to(device=device, dtype=torch.float32)
    if t.ndim == 0:
        return t.expand(B).contiguous()
    if t.ndim != 1 or int(t.shape[0]) != B:
        raise ValueError(f"Expected {name} shape ({B},), got {tuple(t.shape)}")
    return t.contiguous()


def _pack_v3_ablate_flags(
    *,
    omit_sens: bool,
    omit_ctx: bool,
    no_fog: bool,
    zero_h_fog: bool,
    freeze_mid_plast: bool,
    ablate_inhib: bool,
) -> int:
    flags = 0
    if omit_sens:
        flags |= ABL_OMIT_SENS
    if omit_ctx:
        flags |= ABL_OMIT_CTX
    if no_fog:
        flags |= ABL_NO_FOG
    if zero_h_fog:
        flags |= ABL_ZERO_H_FOG
    if freeze_mid_plast:
        flags |= ABL_FREEZE_MID_PLAST
    if ablate_inhib:
        flags |= ABL_INHIB
    return flags


def run_v3_rollout_cuda(
    pond_batch: Any,
    *,
    nb_pk: torch.Tensor,         # int32[B, N_tis, 12]
    node_type: torch.Tensor,     # int32[B, N_tis] in {0, 1}
    W_init: torch.Tensor,        # float32[B, N_tis, 12]
    n_p4: torch.Tensor,          # float32[B, N_tis, 4] = [lam_u, eta_w, lam_e, lam_w]
    g_lam_r: torch.Tensor,       # float32[B]
    g_lam_pre: torch.Tensor,     # float32[B]
    w1_pl: torch.Tensor | None = None,  # float32[B, 2, 4, 4] or None
    w2_pl: torch.Tensor | None = None,  # float32[B, 2, 4] or None
    n_mid: int,
    body_mode: int | str,        # 0=jelly, 1=fish
    act_mode: int | str,         # 0=bitanh, 1=postanh, 2=lif
    trace_mode: int | str,       # 0=state, 1=diff
    plast_mode: int | str,       # 0=hand, 1=mlp
    plastic: bool = True,
    omit_sens: bool = False,
    omit_ctx: bool = False,
    no_fog: bool = False,
    zero_h_fog: bool = False,
    freeze_mid_plast: bool = False,
    ablate_inhib: bool = False,
    tax_offset: float = 0.0,
    r_shuf_ext: torch.Tensor | None = None,  # float32[B, T] when used
    lesion_mask: torch.Tensor | None = None, # uint8/bool[B, N_mid] (1=lesioned/clamped to 0) or None
    total_ticks: int | None = None,
    chunk_trials: int | None = None,
    return_rew_trace: bool = False,
    return_traj_stride: int = 0,
    return_final_state: bool = False,
    return_live_stats: bool = False,
    init_state: dict[str, Any] | None = None,
    gpu_profile: str = "auto",
) -> dict[str, Any]:
    """Execute pure-FP32 Celltype Graph V3 PondWorld on-chip fused rollout on CUDA via zero-spill NVRTC.

    `W_init` and `init_state` are never mutated in-place. Supports dynamic `n_mid` (`192/384/768/1152`
    and any `1..4076`), both bodies (`jelly`, `fish`), all 3 unified activation modes (`BiTanh`,
    `PosTanh`, `LIF`), both traces (`state`, `diff`), both plasticity modes (`hand`, 2-type `mlp`),
    all V3 ablations, `lesion_mask`, `return_rew_trace`, `return_traj_stride`, `return_live_stats`,
    and exact bit-identical `chunk_trials` / `init_state` continuation (`chunk_state_diff == 0.0`).
    """
    enforce_pure_fp32()
    bm = normalize_body_mode(body_mode)
    am = normalize_act_mode(act_mode)
    tm = normalize_trace_mode(trace_mode)
    pm = normalize_plast_mode(plast_mode)
    eff_plastic = bool(plastic)

    if not W_init.is_cuda:
        raise ValueError("run_v3_rollout_cuda requires CUDA tensors.")
    dev = W_init.device

    if nb_pk.ndim != 3 or int(nb_pk.shape[2]) != K_IN:
        raise ValueError(f"Expected nb_pk [B, N_tis, {K_IN}], got {tuple(nb_pk.shape)}")
    B = int(nb_pk.shape[0])
    n_tis = int(nb_pk.shape[1])
    nm = int(n_mid)
    if n_tis != nm + A_PORTS:
        raise ValueError(f"Expected nb_pk.shape[1]={nm + A_PORTS} for n_mid={nm}, got {n_tis}")
    n_src = P_DIM + n_tis
    if tuple(W_init.shape) != (B, n_tis, K_IN):
        raise ValueError(f"Expected W_init {(B, n_tis, K_IN)}, got {tuple(W_init.shape)}")
    if tuple(n_p4.shape) != (B, n_tis, 4):
        raise ValueError(f"Expected n_p4 {(B, n_tis, 4)}, got {tuple(n_p4.shape)}")
    if tuple(node_type.shape) != (B, n_tis):
        raise ValueError(f"Expected node_type {(B, n_tis)}, got {tuple(node_type.shape)}")

    # Validate PondBatch tensors & batch alignment
    pb_init_cx = pond_batch.init_cx.to(device=dev, dtype=torch.float32).contiguous()
    pb_init_cy = pond_batch.init_cy.to(device=dev, dtype=torch.float32).contiguous()
    pb_init_E = pond_batch.init_E.to(device=dev, dtype=torch.float32).contiguous()
    pb_cos_th_w = pond_batch.cos_th_w.to(device=dev, dtype=torch.float32).contiguous()
    pb_sin_th_w = pond_batch.sin_th_w.to(device=dev, dtype=torch.float32).contiguous()
    pb_cos_psi_w = pond_batch.cos_psi_w.to(device=dev, dtype=torch.float32).contiguous()
    pb_sin_psi_w = pond_batch.sin_psi_w.to(device=dev, dtype=torch.float32).contiguous()
    pb_init_theta = pond_batch.init_theta.to(device=dev, dtype=torch.float32).contiguous()
    pb_s0_val = pond_batch.s0_val.to(device=dev, dtype=torch.float32).contiguous()
    pb_phi_fog = pond_batch.phi_fog.to(device=dev, dtype=torch.int32).contiguous()
    pb_world_seed = pond_batch.world_seed.to(device=dev, dtype=torch.int32).contiguous()
    pb_inv_mot_perm = pond_batch.inv_mot_perm.to(device=dev, dtype=torch.int32).contiguous()
    pb_sens_perm = pond_batch.sens_perm.to(device=dev, dtype=torch.int32).contiguous()
    pb_s2_bounds = pond_batch.s2_bounds.to(device=dev, dtype=torch.int32).contiguous()

    B_pond = int(pb_init_cx.shape[0])
    if B > 0 and (B_pond <= 0 or (B != B_pond and (B % B_pond) != 0)):
        raise ValueError(f"Incompatible PondBatch size B_pond={B_pond} for organism batch B={B}")

    # Validate 2-type plasticity MLP tensors when PLAST_MLP & eff_plastic
    w1_pl_c: torch.Tensor | None = None
    w2_pl_c: torch.Tensor | None = None
    node_type_c: torch.Tensor | None = None
    if pm == PLAST_MLP and eff_plastic:
        if w1_pl is None or w2_pl is None:
            raise ValueError(
                "run_v3_rollout_cuda with plast_mode=PLAST_MLP requires "
                "w1_pl (B,2,4,4)|(B,32) and w2_pl (B,2,4)|(B,8)."
            )
        w1_t = w1_pl.to(device=dev, dtype=torch.float32)
        if tuple(w1_t.shape) == (B, N_PLAST_TYPES, 4, 4):
            w1_t = w1_t.reshape(B, N_PLAST_TYPES * 16)
        elif tuple(w1_t.shape) != (B, N_PLAST_TYPES * 16):
            raise ValueError(
                f"Expected w1_pl {(B, N_PLAST_TYPES, 4, 4)} or {(B, N_PLAST_TYPES * 16)}, got {tuple(w1_pl.shape)}"
            )
        w2_t = w2_pl.to(device=dev, dtype=torch.float32)
        if tuple(w2_t.shape) == (B, N_PLAST_TYPES, 4):
            w2_t = w2_t.reshape(B, N_PLAST_TYPES * 4)
        elif tuple(w2_t.shape) != (B, N_PLAST_TYPES * 4):
            raise ValueError(
                f"Expected w2_pl {(B, N_PLAST_TYPES, 4)} or {(B, N_PLAST_TYPES * 4)}, got {tuple(w2_pl.shape)}"
            )
        w1_pl_c = w1_t.contiguous()
        w2_pl_c = w2_t.contiguous()
        node_type_c = (node_type.to(device=dev) != 0).to(torch.uint8).contiguous()

    # Resolve tick range (`init_state` continuation semantics)
    t_start = 0
    if init_state is not None:
        ps_in = init_state.get("pond_state", {})
        t_start = int(ps_in.get("t_done", 0))
    if total_ticks is None:
        pb_tot = int(getattr(pond_batch, "total_ticks", T_TOTAL))
        run_ticks = max(0, pb_tot - t_start)
    else:
        run_ticks = max(0, int(total_ticks))
    t_end = t_start + run_ticks

    # Prepare dynamic neural & PondWorld state buffers (never mutating caller's tensors)
    if init_state is not None:
        ps_in = init_state["pond_state"]
        g_u = init_state["u"].to(device=dev, dtype=torch.float32).clone().contiguous()
        g_h = init_state["h"].to(device=dev, dtype=torch.float32).clone().contiguous()
        g_r_bar = init_state["r_bar"].to(device=dev, dtype=torch.float32).clone().contiguous()
        g_p_src: torch.Tensor | None = init_state["p"].to(device=dev, dtype=torch.float32).clone().contiguous()
        w_start_t = init_state["W"].to(device=dev, dtype=torch.float32)
        e_start_t: torch.Tensor | None = init_state["e"].to(device=dev, dtype=torch.float32)

        g_pond_pose = torch.stack(
            [
                ps_in["x"].to(device=dev, dtype=torch.float32),
                ps_in["y"].to(device=dev, dtype=torch.float32),
                ps_in["vx"].to(device=dev, dtype=torch.float32),
                ps_in["vy"].to(device=dev, dtype=torch.float32),
                ps_in["th"].to(device=dev, dtype=torch.float32),
                ps_in["om"].to(device=dev, dtype=torch.float32),
            ],
            dim=-1,
        ).contiguous()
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
        acc_in = ps_in.get("accum")
        if acc_in is not None:
            g_pond_acc = torch.stack(
                [acc_in[k].to(device=dev, dtype=torch.float32) for k in _POND_ACC_KEYS],
                dim=-1,
            ).contiguous()
        else:
            g_pond_acc = torch.zeros((B, _N_POND_ACC), dtype=torch.float32, device=dev)
    else:
        g_u = torch.zeros((B, n_tis), dtype=torch.float32, device=dev)
        g_h = torch.zeros((B, n_tis), dtype=torch.float32, device=dev)
        g_r_bar = torch.zeros((B,), dtype=torch.float32, device=dev)
        need_p_buf = (am == ACT_LIF) or bool(return_final_state)
        g_p_src = torch.zeros((B, n_src), dtype=torch.float32, device=dev) if need_p_buf else None
        w_start_t = W_init.to(device=dev, dtype=torch.float32)
        e_start_t = None

        g_pond_pose = torch.zeros((B, 6), dtype=torch.float32, device=dev)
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
        g_pond_acc = torch.zeros((B, _N_POND_ACC), dtype=torch.float32, device=dev)

    # Optional trace, trajectory & live stats allocations
    rec_rew = torch.empty((B, run_ticks), dtype=torch.float32, device=dev) if return_rew_trace else None
    traj_stride = max(0, int(return_traj_stride))
    if traj_stride > 0 and run_ticks > 0:
        t_traj_first = ((t_start + traj_stride - 1) // traj_stride) * traj_stride
        traj_S = 0 if t_traj_first >= t_end else ((t_end - 1 - t_traj_first) // traj_stride + 1)
    else:
        t_traj_first = 0
        traj_S = 0
    traj_buf = (
        torch.empty((B, traj_S, _TRAJ_PACK_DIM), dtype=torch.float32, device=dev)
        if (traj_stride > 0 and traj_S > 0)
        else None
    )

    g_live_acc: torch.Tensor | None = None
    g_live_ever: torch.Tensor | None = None
    g_live_a1_cnt: torch.Tensor | None = None
    g_mot_max_abs: torch.Tensor | None = None
    if return_live_stats:
        g_live_acc = torch.zeros((B, 4), dtype=torch.int64, device=dev)
        g_live_ever = torch.zeros((B, nm), dtype=torch.uint8, device=dev)
        g_live_a1_cnt = torch.zeros((B, nm), dtype=torch.int32, device=dev)
        g_mot_max_abs = torch.zeros((B, A_PORTS), dtype=torch.float32, device=dev)

    # Optional external shuffled reward & lesion mask
    shuf_c: torch.Tensor | None = None
    shuf_t_base = 0
    shuf_T = 0
    if r_shuf_ext is not None:
        shuf_c = r_shuf_ext.to(device=dev, dtype=torch.float32).contiguous()
        if shuf_c.ndim != 2 or int(shuf_c.shape[0]) != B:
            raise ValueError(f"Expected r_shuf_ext shape ({B}, T), got {tuple(shuf_c.shape)}")
        shuf_T = int(shuf_c.shape[1])
        if shuf_T >= t_end:
            shuf_t_base = 0
        elif shuf_T == run_ticks:
            shuf_t_base = t_start
        else:
            raise ValueError(
                f"r_shuf_ext length {shuf_T} insufficient for t_start={t_start}, t_end={t_end} (run_ticks={run_ticks})"
            )

    lesion_c: torch.Tensor | None = None
    if lesion_mask is not None:
        if tuple(lesion_mask.shape) != (B, nm):
            raise ValueError(f"Expected lesion_mask shape ({B}, {nm}), got {tuple(lesion_mask.shape)}")
        lesion_c = (lesion_mask.to(device=dev) != 0).to(torch.uint8).contiguous()

    # Early exit if B == 0 or run_ticks == 0
    if B == 0 or run_ticks == 0:
        W_ret = w_start_t.clone().contiguous()
        e_ret = (
            e_start_t.clone().contiguous()
            if e_start_t is not None
            else torch.zeros((B, n_tis, K_IN), dtype=torch.float32, device=dev)
        )
        return _assemble_v3_output(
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
            g_r_bar=g_r_bar,
            W_init_orig=W_init,
            W_final=W_ret,
            e_final=e_ret,
            rec_rew=rec_rew,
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

    flags = _pack_v3_ablate_flags(
        omit_sens=bool(omit_sens),
        omit_ctx=bool(omit_ctx),
        no_fog=bool(no_fog),
        zero_h_fog=bool(zero_h_fog),
        freeze_mid_plast=bool(freeze_mid_plast),
        ablate_inhib=bool(ablate_inhib),
    )
    tax_f = float(tax_offset)
    eff_no_abl = (
        (flags == 0)
        and (tax_f == 0.0)
        and (shuf_c is None)
        and (lesion_c is None)
        and (not return_live_stats)
    )

    _, fn, attrs = _get_or_compile_v3_kernel(
        n_mid=nm,
        body_mode=bm,
        act_mode=am,
        trace_mode=tm,
        plast_mode=pm,
        plastic=eff_plastic,
        no_abl=eff_no_abl,
        device=dev,
    )
    reg_mode = int(attrs["reg_mode"])
    bt = int(attrs["block_threads"])

    nb_pk_i32 = nb_pk.to(device=dev, dtype=torch.int32).contiguous()
    n_p4_c = n_p4.to(device=dev, dtype=torch.float32).contiguous()
    lam_r_c = _as_batch_vec_f32(g_lam_r, B, dev, "g_lam_r")
    lam_pre_c = _as_batch_vec_f32(g_lam_pre, B, dev, "g_lam_pre")

    if reg_mode == 1:
        nb_arg = nb_pk_i32
        W_work = w_start_t.clone().contiguous()
        if eff_plastic:
            e_work: torch.Tensor | None = (
                e_start_t.clone().contiguous()
                if e_start_t is not None
                else torch.zeros((B, n_tis, K_IN), dtype=torch.float32, device=dev)
            )
        else:
            e_work = None
    elif reg_mode == 2:
        nb_arg = nb_pk_i32.transpose(1, 2).contiguous().to(torch.uint16)
        W_work = w_start_t.clone().contiguous()
        if eff_plastic:
            e_work = (
                e_start_t.clone().contiguous()
                if e_start_t is not None
                else torch.zeros((B, n_tis, K_IN), dtype=torch.float32, device=dev)
            )
        else:
            e_work = None
    else:
        nb_arg = nb_pk_i32.transpose(1, 2).contiguous().to(torch.uint16)
        W_work = w_start_t.transpose(1, 2).contiguous()
        if eff_plastic:
            e_work = (
                e_start_t.transpose(1, 2).contiguous()
                if e_start_t is not None
                else torch.zeros((B, K_IN, n_tis), dtype=torch.float32, device=dev)
            )
        else:
            e_work = None

    if chunk_trials is None or int(chunk_trials) <= 0:
        c_trials = suggest_v3_chunk_trials(
            gpu_profile=gpu_profile,
            total_ticks=run_ticks,
            b_size=B,
            n_mid=nm,
            body_mode=bm,
            act_mode=am,
            plast_mode=pm,
        )
    else:
        c_trials = max(1, min(run_ticks, int(chunk_trials)))

    _, nvcuda, _ = _init_nvrtc()
    stream_h = ctypes.c_void_p(int(torch.cuda.current_stream(dev).cuda_stream))

    def _ptr(t: torch.Tensor | None) -> ctypes.c_void_p:
        return ctypes.c_void_p(int(t.data_ptr()) if t is not None else 0)

    c_t_rec_base = ctypes.c_int(t_start)
    c_rec_T = ctypes.c_int(run_ticks)
    c_t_traj_first = ctypes.c_int(t_traj_first)
    c_traj_stride = ctypes.c_int(traj_stride)
    c_traj_S = ctypes.c_int(traj_S)
    c_B = ctypes.c_int(B)
    c_B_pond = ctypes.c_int(B_pond)
    c_flags = ctypes.c_int(flags)
    c_tax = ctypes.c_float(tax_f)
    c_shuf_base = ctypes.c_int(shuf_t_base)
    c_shuf_T = ctypes.c_int(shuf_T)
    c_live_t0 = ctypes.c_int(1 if (t_start == 0 and run_ticks == 1) else 0)

    p_ctw = _ptr(pb_cos_th_w)
    p_stw = _ptr(pb_sin_th_w)
    p_cpw = _ptr(pb_cos_psi_w)
    p_spw = _ptr(pb_sin_psi_w)
    p_s0 = _ptr(pb_s0_val)
    p_pfog = _ptr(pb_phi_fog)
    p_wseed = _ptr(pb_world_seed)
    p_imp = _ptr(pb_inv_mot_perm)
    p_sp = _ptr(pb_sens_perm)
    p_s2b = _ptr(pb_s2_bounds)

    p_pose = _ptr(g_pond_pose)
    p_blobs = _ptr(g_pond_blobs)
    p_pi32 = _ptr(g_pond_i32)
    p_pacc = _ptr(g_pond_acc)

    p_lr = _ptr(lam_r_c)
    p_lp = _ptr(lam_pre_c)
    p_w1pl = _ptr(w1_pl_c)
    p_w2pl = _ptr(w2_pl_c)
    p_nt = _ptr(node_type_c)
    p_nb = _ptr(nb_arg)
    p_W = _ptr(W_work)
    p_e = _ptr(e_work)
    p_np4 = _ptr(n_p4_c)
    p_h = _ptr(g_h)
    p_u = _ptr(g_u)
    p_psrc = _ptr(g_p_src)
    p_rbar = _ptr(g_r_bar)

    p_shuf = _ptr(shuf_c)
    p_les = _ptr(lesion_c)
    p_rrew = _ptr(rec_rew)
    p_traj = _ptr(traj_buf)
    p_lacc = _ptr(g_live_acc)
    p_lever = _ptr(g_live_ever)
    p_la1 = _ptr(g_live_a1_cnt)
    p_mmax = _ptr(g_mot_max_abs)

    for t0 in range(t_start, t_end, c_trials):
        t1 = min(t_end, t0 + c_trials)
        c_t0 = ctypes.c_int(t0)
        c_t1 = ctypes.c_int(t1)
        args = (
            c_t0, c_t1, c_t_rec_base, c_rec_T, c_t_traj_first, c_traj_stride, c_traj_S,
            c_B, c_B_pond, c_flags, c_tax, c_shuf_base, c_shuf_T, c_live_t0,
            p_ctw, p_stw, p_cpw, p_spw, p_s0, p_pfog, p_wseed, p_imp, p_sp, p_s2b,
            p_pose, p_blobs, p_pi32, p_pacc,
            p_lr, p_lp, p_w1pl, p_w2pl, p_nt,
            p_nb, p_W, p_e, p_np4,
            p_h, p_u, p_psrc, p_rbar,
            p_shuf, p_les, p_rrew, p_traj,
            p_lacc, p_lever, p_la1, p_mmax,
        )
        params = (ctypes.c_void_p * len(args))(*(ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args))
        rc = nvcuda.cuLaunchKernel(
            fn,
            B, 1, 1,
            bt, 1, 1,
            0,
            stream_h,
            params,
            None,
        )
        if rc != 0:
            raise RuntimeError(
                f"cuLaunchKernel(v3_rollout_chunk) failed with rc={rc} "
                f"(t={t0}..{t1}, B={B}, n_mid={nm}, body={bm}, act={am}, trace={tm}, plast={pm}, bt={bt})"
            )

    W_final: torch.Tensor | None = None
    e_final: torch.Tensor | None = None
    if return_final_state or return_live_stats:
        W_final = W_work.transpose(1, 2).contiguous() if reg_mode == 0 else W_work
    if return_final_state:
        if e_work is not None:
            e_final = e_work.transpose(1, 2).contiguous() if reg_mode == 0 else e_work
        elif e_start_t is not None:
            e_final = e_start_t.clone().contiguous()
        else:
            e_final = torch.zeros((B, n_tis, K_IN), dtype=torch.float32, device=dev)

    return _assemble_v3_output(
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
        g_r_bar=g_r_bar,
        W_init_orig=W_init,
        W_final=W_final,
        e_final=e_final,
        rec_rew=rec_rew,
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


def _assemble_v3_output(
    *,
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
    g_r_bar: torch.Tensor,
    W_init_orig: torch.Tensor,
    W_final: torch.Tensor | None,
    e_final: torch.Tensor | None,
    rec_rew: torch.Tensor | None,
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

    r_sum = g_pond_acc[:, 0]
    s0_sum = g_pond_acc[:, 1]
    s1_sum = g_pond_acc[:, 2]
    s2_sum = g_pond_acc[:, 3]
    rev_sum = g_pond_acc[:, 4]
    fog_sum = g_pond_acc[:, 5]
    clr_sum = g_pond_acc[:, 6]
    food_sum = g_pond_acc[:, 7]
    pois_sum = g_pond_acc[:, 8]
    eff_sum = g_pond_acc[:, 9]
    wall_cnt = g_pond_acc[:, 10]
    resp_cnt = g_pond_acc[:, 11]
    speed_sum = g_pond_acc[:, 12]
    max_abs_p = g_pond_acc[:, 13]
    mot_sat_cnt = g_pond_acc[:, 14]
    s0_cnt = g_pond_acc[:, 15]
    s1_cnt = g_pond_acc[:, 16]
    s2_cnt = g_pond_acc[:, 17]
    rev_cnt = g_pond_acc[:, 18]
    fog_cnt = g_pond_acc[:, 19]
    clr_cnt = g_pond_acc[:, 20]

    out: dict[str, Any] = {
        "j_life": (r_sum / denom_t) if t_done > 0 else zero_b.clone(),
        "s0_score": _safe_mean(s0_sum, s0_cnt),
        "s1_score": _safe_mean(s1_sum, s1_cnt),
        "s2_score": _safe_mean(s2_sum, s2_cnt),
        "revisit_240": _safe_mean(rev_sum, rev_cnt),
        "fog_score": _safe_mean(fog_sum, fog_cnt),
        "clear_score": _safe_mean(clr_sum, clr_cnt),
        "food_sum": food_sum.clone(),
        "pois_sum": pois_sum.clone(),
        "eff_mean": (eff_sum / denom_t) if t_done > 0 else zero_b.clone(),
        "wall_frac": (wall_cnt / denom_t) if t_done > 0 else zero_b.clone(),
        "patches_depleted": resp_cnt.clone(),
        "mean_speed": (speed_sum / denom_t) if t_done > 0 else zero_b.clone(),
        "max_abs_p": max_abs_p.clone(),
        "mot_sat_frac": (mot_sat_cnt / (4.0 * denom_t)) if t_done > 0 else zero_b.clone(),
        "backend": "cuda",
    }

    if rec_rew is not None:
        out["rew_trace"] = rec_rew

    if traj_stride > 0:
        if traj_buf is not None and traj_S > 0:
            out["traj"] = {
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
        else:
            out["traj"] = {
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

    if return_final_state:
        assert W_final is not None and e_final is not None
        p_out = (
            g_p_src
            if g_p_src is not None
            else torch.cat([torch.zeros((B, P_DIM), dtype=torch.float32, device=dev), g_h], dim=1)
        )
        accum_dict = {k: g_pond_acc[:, i].clone() for i, k in enumerate(_POND_ACC_KEYS)}
        out["final_state"] = {
            "u": g_u,
            "h": g_h,
            "p": p_out,
            "e": e_final,
            "W": W_final,
            "r_bar": g_r_bar,
            "pond_state": {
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
            },
        }

    if return_live_stats:
        assert (
            g_live_acc is not None
            and g_live_ever is not None
            and g_live_a1_cnt is not None
            and g_mot_max_abs is not None
            and W_final is not None
        )
        denom_tn = float(max(1, run_ticks * nm))
        a1_ticks = 1 if (t_done == 1 and run_ticks == 1) else max(1, run_ticks - (1 if t_done == run_ticks else 0))
        fire_f = g_live_acc[:, 0].to(torch.float32) / denom_tn
        sat_f = g_live_acc[:, 1].to(torch.float32) / denom_tn
        nn_f = g_live_acc[:, 2].to(torch.float32) / g_live_acc[:, 3].to(torch.float32).clamp_min(1.0)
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
        }

    return out


__all__ = [
    "_KERNEL_VERSION_TAG",
    "P_DIM",
    "A_PORTS",
    "K_IN",
    "K_CAND",
    "N_BLOBS",
    "T_TOTAL",
    "SEASON_LEN",
    "FOG_PERIOD",
    "TYPE_EXC",
    "TYPE_INHIB",
    "EDGE_KIND_SENS",
    "N_CELL_TYPES",
    "N_PLAST_TYPES",
    "BODY_JELLY",
    "BODY_FISH",
    "BODY_MAP",
    "ACT_BITANH",
    "ACT_POSTANH",
    "ACT_LIF",
    "ACT_MAP",
    "TRACE_STATE",
    "TRACE_DIFF",
    "TRACE_MAP",
    "PLAST_HAND",
    "PLAST_MLP",
    "PLAST_MAP",
    "ABL_OMIT_SENS",
    "ABL_OMIT_CTX",
    "ABL_NO_FOG",
    "ABL_ZERO_H_FOG",
    "ABL_FREEZE_MID_PLAST",
    "ABL_INHIB",
    "ALL_V3_GPU_PROFILES",
    "DEV_WIRE_MAX_N_SRC",
    "enforce_pure_fp32",
    "normalize_body_mode",
    "normalize_act_mode",
    "normalize_trace_mode",
    "normalize_plast_mode",
    "v3_detect_gpu_profile",
    "resolve_v3_gpu_profile",
    "get_v3_gpu_profile_info",
    "suggest_v3_chunk_trials",
    "suggest_v3_max_eval_b",
    "build_v3_cuda_source",
    "probe_v3_kernel_attrs",
    "get_v3_kernel_attrs",
    "probe_all_v3_kernels",
    "run_v3_rollout_cuda",
    "run_v2_develop_wire_cuda",
    "get_v2_dev_wire_attrs",
    "probe_v2_dev_wire_kernel_attrs",
]


if __name__ == "__main__":
    rep = probe_all_v3_kernels(verbose=True)
    for nm in (192, 384, 768, 1152):
        dw = rep["dev_wire_attrs"][f"n{nm}"]
        print(
            f"  dev_wire_n{nm:4d}: bt={dw['block_threads']:4d} regs={dw['num_regs']:2d} "
            f"spill={dw['local_spill_bytes']}B smem={dw['shared_bytes']:5d}B blk/sm={dw['active_blks_per_sm']}"
        )
