"""V8 NVRTC CUDA kernel & profile backend for 51D MultiNuclei local credit arms (A/B/C).

Shared zero-drift physics optimizations (bit-identical math, pure FP32, zero spill):
  - Exact 2-slice (ix=0, 15) forward q_io spectral projection (skipping p_grid inside microstep loop).
  - Exact 1-slice (ix=15) closed-box Poisson Green's function inside already-allocated sh_adv_x (0 B extra SMEM)
    for Arms B & C zero-net-flux motor-wall reward echo (v_fb).
  - Bank-free SMEM velocity layout (PAD_X = 272, PAD_FIELD = 4356) & on-chip sh_adv_x / sh_adv_y.
  - Per-neuron L1 __ldg parameter tables & L1-resident trace/nudge state (0 B extra SMEM).
  - 5-comparator sorting network sorted_sum4 for bit-exact S_4 dual-permutation equivariant Softmax.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

import numpy as np
import torch

from experiments.genomic_agent import mac_ns_v2_abc as v2
from experiments.genomic_agent import mac_ns_v6_grid16 as g16
from experiments.genomic_agent import mac_ns_v7_kernel_sm89 as k89

MAC_N: int = 16
MAC_CELLS: int = 4096
N_MID: int = 768
K_SYN: int = 8
MAX_P: int = 16
MAX_A: int = 4
N_TIS: int = N_MID + MAX_A
N_SRC: int = MAX_P + N_TIS
K_NUDGE: int = 3

PAD_X: int = 272
PAD_FIELD: int = 4356

CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: int = 8
CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT: int = 9

ALL_V8_ARMS: tuple[str, ...] = ("a", "b", "c")
ALL_V8_GPU_PROFILES: tuple[str, ...] = ("auto", "sm89", "sm120", "4060ti", "l4", "g4")


def normalize_v8_arm(arm: str) -> str:
    val = str(arm).strip().lower()
    if val not in ALL_V8_ARMS:
        raise ValueError(f"Unsupported V8 arm: {arm!r} (expected one of {ALL_V8_ARMS})")
    return val


def resolve_v8_gpu_profile(gpu_profile: str, props: Any | None = None) -> str:
    """Resolve requested V8 gpu_profile ('auto' inspects GPU compute capability, name, and SM count)."""
    req = str(gpu_profile).strip().lower()
    if req in ("sm89", "sm120", "4060ti", "l4", "g4"):
        return req
    if req != "auto":
        raise ValueError(f"Unsupported V8 gpu_profile: {gpu_profile!r} (expected one of {ALL_V8_GPU_PROFILES})")
    if props is None:
        return "4060ti" if sys.platform == "win32" else "sm89"
    maj = int(getattr(props, "major", 0))
    min_ = int(getattr(props, "minor", 0))
    sms = int(getattr(props, "multi_processor_count", 0))
    name = str(getattr(props, "name", "")).lower()
    if maj >= 12 or sms >= 100:
        return "g4"
    if "l4" in name or (maj == 8 and min_ == 9 and sms >= 50):
        return "l4"
    if maj == 8 and min_ == 9:
        return "4060ti"
    return "sm89"


def _effective_v8_profile_no_props(gpu_profile: str, platform: str | None = None) -> str:
    req = str(gpu_profile).strip().lower()
    if req != "auto":
        return resolve_v8_gpu_profile(req, None)
    if torch.cuda.is_available():
        idx = torch.cuda.current_device()
        return resolve_v8_gpu_profile("auto", torch.cuda.get_device_properties(idx))
    plat = sys.platform if platform is None else str(platform)
    return "4060ti" if plat == "win32" else "sm89"


def suggest_v8_chunk_trials(
    max_d_ticks: int,
    *,
    arm: str,
    gpu_profile: str = "auto",
    b_size: int = 136,
    platform: str | None = None,
    total_ticks: int = 3600,
    fast_neural: bool = False,
) -> int:
    """Dispatch WDDM-safe chunk sizing vs full-rollout Linux execution by resolved GPU profile."""
    plat = sys.platform if platform is None else str(platform)
    prof = _effective_v8_profile_no_props(gpu_profile, platform=plat)
    if prof == "4060ti":
        from experiments.genomic_agent.mac_ns_v8_kernel_4060ti import suggest_4060ti_chunk_trials

        return suggest_4060ti_chunk_trials(
            max_d_ticks, arm=arm, b_size=b_size, platform=plat, total_ticks=total_ticks, fast_neural=fast_neural
        )
    if prof in ("g4", "sm120"):
        from experiments.genomic_agent.mac_ns_v8_kernel_g4 import suggest_g4_chunk_trials

        return suggest_g4_chunk_trials(
            max_d_ticks, arm=arm, b_size=b_size, platform=plat, total_ticks=total_ticks, fast_neural=fast_neural
        )
    if prof == "l4":
        from experiments.genomic_agent.mac_ns_v8_kernel_l4 import suggest_l4_chunk_trials

        return suggest_l4_chunk_trials(
            max_d_ticks, arm=arm, b_size=b_size, platform=plat, total_ticks=total_ticks, fast_neural=fast_neural
        )
    if plat != "win32":
        return int(total_ticks)
    from experiments.genomic_agent.mac_ns_v8_kernel_4060ti import suggest_4060ti_chunk_trials

    return suggest_4060ti_chunk_trials(
        max_d_ticks, arm=arm, b_size=b_size, platform=plat, total_ticks=total_ticks, fast_neural=fast_neural
    )


def suggest_v8_max_eval_b(
    max_d_ticks: int,
    *,
    gpu_profile: str = "auto",
    n_dev: int = 4,
    n_reps: int = 1,
    platform: str | None = None,
    fast_neural: bool = False,
) -> int:
    """Return hardware-aligned candidate evaluation batch capacity."""
    plat = sys.platform if platform is None else str(platform)
    prof = _effective_v8_profile_no_props(gpu_profile, platform=plat)
    if prof in ("g4", "sm120"):
        from experiments.genomic_agent.mac_ns_v8_kernel_g4 import suggest_g4_max_eval_b

        return suggest_g4_max_eval_b(max_d_ticks, n_dev=n_dev, n_reps=n_reps, platform=plat, fast_neural=fast_neural)
    if prof == "l4":
        from experiments.genomic_agent.mac_ns_v8_kernel_l4 import suggest_l4_max_eval_b

        return suggest_l4_max_eval_b(max_d_ticks, n_dev=n_dev, n_reps=n_reps, platform=plat, fast_neural=fast_neural)
    if prof == "4060ti" or plat == "win32":
        from experiments.genomic_agent.mac_ns_v8_kernel_4060ti import suggest_4060ti_max_eval_b

        return suggest_4060ti_max_eval_b(max_d_ticks, n_dev=n_dev, n_reps=n_reps, fast_neural=fast_neural)
    per_cand = max(1, int(n_dev) * int(n_reps))
    cap = 768 if (fast_neural or prof == "sm120") else 384
    if per_cand >= cap:
        return per_cand
    return max(per_cand, (cap // per_cand) * per_cand)


def compute_v8_dyn_smem_bytes(*, frozen_fluid: bool) -> int:
    """Dynamic SMEM bytes matching V7 bank-free layout (0 B extra SMEM for V8)."""
    return k89.compute_opt_v7_dyn_smem_bytes(frozen_fluid=frozen_fluid)


_COMMON_V8_DEVICE_HELPERS: str = r"""
__device__ __forceinline__ float fast_tanhf(float x) {
    return tanhf(x);
}

__device__ __forceinline__ float sorted_sum4(float a, float b, float c, float d) {
    float t;
    if (a > b) { t = a; a = b; b = t; }
    if (c > d) { t = c; c = d; d = t; }
    if (a > c) { t = a; a = c; c = t; }
    if (b > d) { t = b; b = d; d = t; }
    if (b > c) { t = b; b = c; c = t; }
    return (a + b) + (c + d);
}
"""


def _spectral_butterfly_consts_cuda() -> str:
    isq8 = 1.0 / math.sqrt(8.0)
    pre_c = [math.cos((4 * m + 1) * math.pi / 32.0) * isq8 for m in range(4)]
    pre_s = [math.sin((4 * m + 1) * math.pi / 32.0) * isq8 for m in range(4)]
    post_c1 = math.cos(math.pi / 8.0)
    post_s1 = math.sin(math.pi / 8.0)
    d8_s = math.sin(math.pi / 8.0) * isq8
    d8_c = math.cos(math.pi / 8.0) * isq8
    s16 = [math.sin((2 * k + 1) * math.pi / 16.0) * isq8 for k in range(4)]
    lines = [
        *(f"#define DCT4_C{m} {pre_c[m]:.9g}f" for m in range(4)),
        *(f"#define DCT4_S{m} {pre_s[m]:.9g}f" for m in range(4)),
        f"#define DCT4_PC1 {post_c1:.9g}f",
        f"#define DCT4_PS1 {post_s1:.9g}f",
        f"#define DST_D8S {d8_s:.9g}f",
        f"#define DST_D8C {d8_c:.9g}f",
        f"#define DST_S1 {s16[0]:.9g}f",
        f"#define DST_S3 {s16[1]:.9g}f",
        f"#define DST_S5 {s16[2]:.9g}f",
        f"#define DST_S7 {s16[3]:.9g}f",
    ]
    return "\n".join(lines)


def build_v8_g16_source(block_threads: int = 512) -> str:
    """Build pure-FP32 V8 multi-arm (A/B/C) 16^3 MAC-NS + local credit CUDA source."""
    q_dct2 = g16._SPEC16_NP["q_dct2"]
    col0 = np.ascontiguousarray(q_dct2[:, 0], dtype=np.float32)
    col15 = np.ascontiguousarray(q_dct2[:, 15], dtype=np.float32)
    spec_consts = "\n".join(
        [
            v2._format_c_1d(g16._SPEC16_NP["lam_n"], "c_lam_N"),
            v2._format_c_1d(g16._SPEC16_NP["lam_d"], "c_lam_D"),
            v2._format_c_1d(g16._SPEC16_NP["dx_eig"], "c_dx_eig"),
            v2._format_c_1d(col0, "c_dct2_col0"),
            v2._format_c_1d(col15, "c_dct2_col15"),
            _spectral_butterfly_consts_cuda(),
        ]
    )
    defs = f"""
#define V8_ARM __ARM__
#define PLASTIC __PLASTIC__
#define COLLECT_DIAG __DIAG__
#define FROZEN_FLUID __FROZEN__
#define ZERO_FB_FLOW __ZFB__
#define INPUT_PULSE __PULSE__
#define BLOCK_THREADS {int(block_threads)}
#define NUM_WARPS (BLOCK_THREADS >> 5)
#define MIN_BLKS 1
#define ARM0_REG_MID ((V8_ARM == 0) && (BLOCK_THREADS == 384))
#define USE_SMEM_NFORCE ((!FROZEN_FLUID) && (V8_ARM == 0))
#define K_SYN 8
#define K_SHIFT 3
#define K_MASK 7
#define K_RED_INIT 4
#define K_NUDGE 3
#define MAX_TIS 772
#define MAX_MID 768
#define MAX_SRC 788
#define MAX_P 16
#define MAX_A 4
#define MAC_N 16
#define MAC_CELLS 4096
#define PAD_X {PAD_X}
#define PAD_FIELD {PAD_FIELD}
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
    helpers = _COMMON_V8_DEVICE_HELPERS + r"""
__device__ __forceinline__ int mac_idx16(int ix, int iy, int iz) {
    return (ix << 8) | (iy << 4) | iz;
}

__device__ __forceinline__ int mac_idx16_pad(int ix, int iy, int iz) {
    return ix * PAD_X + ((iy << 4) | iz);
}

__device__ __forceinline__ float get_vx16(const float* sh_vx, int ix, int iy, int iz) {
    if (ix <= 0 || ix >= 16) return 0.0f;
    iy = min(15, max(0, iy));
    iz = min(15, max(0, iz));
    return sh_vx[mac_idx16_pad(ix, iy, iz)];
}

__device__ __forceinline__ float get_vy16(const float* sh_vy, int ix, int iy, int iz) {
    if (iy <= 0 || iy >= 16) return 0.0f;
    ix = min(15, max(0, ix));
    iz = min(15, max(0, iz));
    return sh_vy[mac_idx16_pad(ix, iy, iz)];
}

__device__ __forceinline__ float get_vz16(const float* sh_vz, int ix, int iy, int iz) {
    if (iz <= 0 || iz >= 16) return 0.0f;
    ix = min(15, max(0, ix));
    iy = min(15, max(0, iy));
    return sh_vz[mac_idx16_pad(ix, iy, iz)];
}

__device__ __forceinline__ void dct2_fwd8(float e[8]) {
    float y0 = e[0] + e[7], y1 = e[1] + e[6], y2 = e[2] + e[5], y3 = e[3] + e[4];
    float d0 = e[0] - e[7], d1 = e[1] - e[6], d2 = e[2] - e[5], d3 = e[3] - e[4];
    float z0 = y0 + y3, z1 = y1 + y2, a0 = y0 - y3, a1 = y1 - y2;
    e[0] = (z0 + z1) * ISQ8;
    e[4] = (z0 - z1) * ISQ8;
    e[2] = C8_1 * a0 + C8_3 * a1;
    e[6] = C8_3 * a0 - C8_1 * a1;
    e[1] = C16_1 * d0 + C16_3 * d1 + C16_5 * d2 + C16_7 * d3;
    e[3] = C16_3 * d0 - C16_7 * d1 - C16_1 * d2 - C16_5 * d3;
    e[5] = C16_5 * d0 - C16_1 * d1 + C16_7 * d2 + C16_3 * d3;
    e[7] = C16_7 * d0 - C16_5 * d1 + C16_3 * d2 - C16_1 * d3;
}

__device__ __forceinline__ void dct2_inv8(float X[8]) {
    float z0 = (X[0] + X[4]) * ISQ8, z1 = (X[0] - X[4]) * ISQ8;
    float a0 = C8_1 * X[2] + C8_3 * X[6], a1 = C8_3 * X[2] - C8_1 * X[6];
    float y0 = z0 + a0, y3 = z0 - a0;
    float y1 = z1 + a1, y2 = z1 - a1;
    float d0 = C16_1 * X[1] + C16_3 * X[3] + C16_5 * X[5] + C16_7 * X[7];
    float d1 = C16_3 * X[1] - C16_7 * X[3] - C16_1 * X[5] - C16_5 * X[7];
    float d2 = C16_5 * X[1] - C16_1 * X[3] + C16_7 * X[5] + C16_3 * X[7];
    float d3 = C16_7 * X[1] - C16_5 * X[3] + C16_3 * X[5] - C16_1 * X[7];
    X[0] = y0 + d0; X[7] = y0 - d0; X[1] = y1 + d1; X[6] = y1 - d1;
    X[2] = y2 + d2; X[5] = y2 - d2; X[3] = y3 + d3; X[4] = y3 - d3;
}

__device__ __forceinline__ void dst1_sym8(float a[8]) {
    float x1 = a[1], x2 = a[2], x3 = a[3], x4 = a[4], x5 = a[5], x6 = a[6], x7 = a[7];
    float o0 = x1 + x7, o1 = x3 + x5, e0 = x1 - x7, e1 = x3 - x5;
    float t17 = C8_3 * o0 + C8_1 * o1, t26_17 = ISQ8 * (x2 + x6), h4 = 0.5f * x4;
    float t35 = C8_1 * o0 - C8_3 * o1, s26_e = ISQ8 * (e0 + e1), h26 = 0.5f * (x2 - x6);
    a[1] = t17 + t26_17 + h4;
    a[2] = s26_e + h26;
    a[3] = t35 + t26_17 - h4;
    a[4] = 0.5f * (e0 - e1);
    a[5] = t35 - t26_17 + h4;
    a[6] = s26_e - h26;
    a[7] = t17 - t26_17 - h4;
}

__device__ __forceinline__ void fast_dct4_8(const float d[8], float out[8]) {
    float u0r = d[0] * DCT4_C0 + d[7] * DCT4_S0, u0i = d[7] * DCT4_C0 - d[0] * DCT4_S0;
    float u1r = d[2] * DCT4_C1 + d[5] * DCT4_S1, u1i = d[5] * DCT4_C1 - d[2] * DCT4_S1;
    float u2r = d[4] * DCT4_C2 + d[3] * DCT4_S2, u2i = d[3] * DCT4_C2 - d[4] * DCT4_S2;
    float u3r = d[6] * DCT4_C3 + d[1] * DCT4_S3, u3i = d[1] * DCT4_C3 - d[6] * DCT4_S3;
    float ar0 = u0r + u2r, ai0 = u0i + u2i, ar2 = u0r - u2r, ai2 = u0i - u2i;
    float ar1 = u1r + u3r, ai1 = u1i + u3i, ar3 = u1r - u3r, ai3 = u1i - u3i;
    float v0r = ar0 + ar1, v0i = ai0 + ai1;
    float v2r = ar0 - ar1, v2i = ai0 - ai1;
    float v1r = ar2 + ai3, v1i = ai2 - ar3;
    float v3r = ar2 - ai3, v3i = ai2 + ar3;
    out[0] = v0r;
    out[7] = -v0i;
    out[2] = v1r * DCT4_PC1 + v1i * DCT4_PS1;
    out[5] = v1r * DCT4_PS1 - v1i * DCT4_PC1;
    out[4] = (v2r + v2i) * INV_SQRT2;
    out[3] = (v2r - v2i) * INV_SQRT2;
    out[6] = v3r * DCT4_PS1 + v3i * DCT4_PC1;
    out[1] = v3r * DCT4_PC1 - v3i * DCT4_PS1;
}

__device__ __forceinline__ void fast_dst1_odd8(const float s[8], float out[8]) {
    float t0 = ISQ8 * s[0], t4 = 0.25f * s[4];
    float a = DST_D8S * s[2] + DST_D8C * s[6], b = DST_D8C * s[2] - DST_D8S * s[6];
    float e0 = (t0 + t4) + a, e1 = (-t0 + t4) + b, e2 = (t0 - t4) + b, e3 = (-t0 - t4) + a;
    float o0 = DST_S1 * s[1] + DST_S3 * s[3] + DST_S5 * s[5] + DST_S7 * s[7];
    float o1 = DST_S3 * s[1] + DST_S7 * s[3] + DST_S1 * s[5] - DST_S5 * s[7];
    float o2 = DST_S5 * s[1] + DST_S1 * s[3] - DST_S7 * s[5] + DST_S3 * s[7];
    float o3 = DST_S7 * s[1] - DST_S5 * s[3] + DST_S3 * s[5] - DST_S1 * s[7];
    out[0] = o0 + e0; out[7] = o0 - e0;
    out[1] = o1 + e1; out[6] = o1 - e1;
    out[2] = o2 + e2; out[5] = o2 - e2;
    out[3] = o3 + e3; out[4] = o3 - e3;
}

__device__ __forceinline__ void dct2_fwd16(float r[16]) {
    float ev[8], df[8], od[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float a = r[i], b = r[15 - i];
        ev[i] = a + b;
        df[i] = a - b;
    }
    dct2_fwd8(ev);
    fast_dct4_8(df, od);
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        r[2 * p] = ev[p] * INV_SQRT2;
        r[2 * p + 1] = od[p];
    }
}

__device__ __forceinline__ void dct2_inv16(float r[16]) {
    float ev[8], od[8], md[8];
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        ev[p] = r[2 * p] * INV_SQRT2;
        od[p] = r[2 * p + 1];
    }
    dct2_inv8(ev);
    fast_dct4_8(od, md);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        r[i] = ev[i] + md[i];
        r[15 - i] = ev[i] - md[i];
    }
}

__device__ __forceinline__ void dst1_sym16(float r[16]) {
    float ev[8], s[8], od[8];
    ev[0] = 0.0f;
    s[0] = r[8];
    #pragma unroll
    for (int k = 1; k < 8; ++k) {
        float a = r[k], b = r[16 - k];
        ev[k] = a - b;
        s[k] = a + b;
    }
    dst1_sym8(ev);
    fast_dst1_odd8(s, od);
    r[0] = 0.0f;
    #pragma unroll
    for (int p = 1; p < 8; ++p) r[2 * p] = ev[p] * INV_SQRT2;
    #pragma unroll
    for (int p = 0; p < 8; ++p) r[2 * p + 1] = od[p];
}

__device__ __forceinline__ float sample_vx16(const float* sh_vx, float gx, float gy, float gz) {
    float sx = fminf(16.0f, fmaxf(0.0f, gx));
    int i0 = min(15, (int)sx); float tx = sx - (float)i0; int i1 = (i0 + 1) & 15;
    float sy = fminf(15.0f, fmaxf(0.0f, gy));
    int j0 = min(14, (int)sy); float ty = sy - (float)j0; int j1 = j0 + 1;
    float sz = fminf(15.0f, fmaxf(0.0f, gz));
    int k0 = min(14, (int)sz); float tz = sz - (float)k0; int k1 = k0 + 1;
    float wy0 = 1.0f - ty, wz0 = 1.0f - tz;
    int b0 = i0 * PAD_X, b1 = i1 * PAD_X, y0 = j0 << 4, y1 = j1 << 4;
    float v00 = wz0 * sh_vx[b0 + (y0 | k0)] + tz * sh_vx[b0 + (y0 | k1)];
    float v01 = wz0 * sh_vx[b0 + (y1 | k0)] + tz * sh_vx[b0 + (y1 | k1)];
    float v10 = wz0 * sh_vx[b1 + (y0 | k0)] + tz * sh_vx[b1 + (y0 | k1)];
    float v11 = wz0 * sh_vx[b1 + (y1 | k0)] + tz * sh_vx[b1 + (y1 | k1)];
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
    int x0 = i0 * PAD_X, x1 = i1 * PAD_X, y0 = j0 << 4, y1 = j1 << 4;
    float v00 = wz0 * sh_vy[x0 + (y0 | k0)] + tz * sh_vy[x0 + (y0 | k1)];
    float v10 = wz0 * sh_vy[x1 + (y0 | k0)] + tz * sh_vy[x1 + (y0 | k1)];
    float v01 = wz0 * sh_vy[x0 + (y1 | k0)] + tz * sh_vy[x0 + (y1 | k1)];
    float v11 = wz0 * sh_vy[x1 + (y1 | k0)] + tz * sh_vy[x1 + (y1 | k1)];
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
    int b00 = i0 * PAD_X + (j0 << 4), b01 = i0 * PAD_X + (j1 << 4);
    int b10 = i1 * PAD_X + (j0 << 4), b11 = i1 * PAD_X + (j1 << 4);
    float v00 = wz0 * sh_vz[b00 + k0] + tz * sh_vz[b00 + k1];
    float v01 = wz0 * sh_vz[b01 + k0] + tz * sh_vz[b01 + k1];
    float v10 = wz0 * sh_vz[b10 + k0] + tz * sh_vz[b10 + k1];
    float v11 = wz0 * sh_vz[b11 + k0] + tz * sh_vz[b11 + k1];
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
        int b0 = (i0_f & 15) * PAD_X, b1 = ((i0_f + 1) & 15) * PAD_X;
        float v00 = wz0_c * sh_vx[b0 + y0_c + k0_c] + tz_c * sh_vx[b0 + y0_c + (k0_c + 1)];
        float v01 = wz0_c * sh_vx[b0 + y1_c + k0_c] + tz_c * sh_vx[b0 + y1_c + (k0_c + 1)];
        float v10 = wz0_c * sh_vx[b1 + y0_c + k0_c] + tz_c * sh_vx[b1 + y0_c + (k0_c + 1)];
        float v11 = wz0_c * sh_vx[b1 + y1_c + k0_c] + tz_c * sh_vx[b1 + y1_c + (k0_c + 1)];
        vx_out = (1.0f - tx_f) * (wy0_c * v00 + ty_c * v01) + tx_f * (wy0_c * v10 + ty_c * v11);
    }
    {
        int j0_f = (pk >> 16) & 15;
        float ty_f = ty_c + 0.5f - (float)(j0_f - j0_c);
        int x0 = i0_c * PAD_X, x1 = (i0_c + 1) * PAD_X, yf0 = (j0_f & 15) << 4, yf1 = ((j0_f + 1) & 15) << 4;
        float v00 = wz0_c * sh_vy[x0 + yf0 + k0_c] + tz_c * sh_vy[x0 + yf0 + (k0_c + 1)];
        float v10 = wz0_c * sh_vy[x1 + yf0 + k0_c] + tz_c * sh_vy[x1 + yf0 + (k0_c + 1)];
        float v01 = wz0_c * sh_vy[x0 + yf1 + k0_c] + tz_c * sh_vy[x0 + yf1 + (k0_c + 1)];
        float v11 = wz0_c * sh_vy[x1 + yf1 + k0_c] + tz_c * sh_vy[x1 + yf1 + (k0_c + 1)];
        vy_out = (1.0f - ty_f) * (wx0_c * v00 + tx_c * v10) + ty_f * (wx0_c * v01 + tx_c * v11);
    }
    {
        int k0_f = (pk >> 20) & 15;
        float tz_f = tz_c + 0.5f - (float)(k0_f - k0_c);
        float wz0_f = 1.0f - tz_f;
        int kf0 = k0_f & 15, kf1 = (k0_f + 1) & 15;
        int b00 = i0_c * PAD_X + y0_c, b01 = i0_c * PAD_X + y1_c;
        int b10 = (i0_c + 1) * PAD_X + y0_c, b11 = (i0_c + 1) * PAD_X + y1_c;
        float v00 = wz0_f * sh_vz[b00 + kf0] + tz_f * sh_vz[b00 + kf1];
        float v01 = wz0_f * sh_vz[b01 + kf0] + tz_f * sh_vz[b01 + kf1];
        float v10 = wz0_f * sh_vz[b10 + kf0] + tz_f * sh_vz[b10 + kf1];
        float v11 = wz0_f * sh_vz[b11 + kf0] + tz_f * sh_vz[b11 + kf1];
        vz_out = wx0_c * (wy0_c * v00 + ty_c * v01) + tx_c * (wy0_c * v10 + ty_c * v11);
    }
}

__device__ __forceinline__ float g2p_axis_unpadded16(
    const float* grid_f, const float4* __restrict__ g2p_f4_u, int g, int n_tis, int tid_tis, int axis
) {
    float4 d = __ldg(&g2p_f4_u[g * n_tis + tid_tis]);
    int pk = __float_as_int(d.w);
    int i0_c = pk & 15, j0_c = (pk >> 4) & 15, k0_c = (pk >> 8) & 15;
    float tx_c = d.x, ty_c = d.y, tz_c = d.z;
    float wx0_c = 1.0f - tx_c, wy0_c = 1.0f - ty_c, wz0_c = 1.0f - tz_c;
    int y0_c = j0_c << 4, y1_c = (j0_c + 1) << 4;
    if (axis == 0) {
        int i0_f = (pk >> 12) & 15;
        float tx_f = tx_c + 0.5f - (float)(i0_f - i0_c);
        int b0 = (i0_f & 15) << 8, b1 = ((i0_f + 1) & 15) << 8;
        float v00 = wz0_c * grid_f[b0 + y0_c + k0_c] + tz_c * grid_f[b0 + y0_c + (k0_c + 1)];
        float v01 = wz0_c * grid_f[b0 + y1_c + k0_c] + tz_c * grid_f[b0 + y1_c + (k0_c + 1)];
        float v10 = wz0_c * grid_f[b1 + y0_c + k0_c] + tz_c * grid_f[b1 + y0_c + (k0_c + 1)];
        float v11 = wz0_c * grid_f[b1 + y1_c + k0_c] + tz_c * grid_f[b1 + y1_c + (k0_c + 1)];
        return (1.0f - tx_f) * (wy0_c * v00 + ty_c * v01) + tx_f * (wy0_c * v10 + ty_c * v11);
    } else if (axis == 1) {
        int j0_f = (pk >> 16) & 15;
        float ty_f = ty_c + 0.5f - (float)(j0_f - j0_c);
        int x0 = i0_c << 8, x1 = (i0_c + 1) << 8, yf0 = (j0_f & 15) << 4, yf1 = ((j0_f + 1) & 15) << 4;
        float v00 = wz0_c * grid_f[x0 + yf0 + k0_c] + tz_c * grid_f[x0 + yf0 + (k0_c + 1)];
        float v10 = wz0_c * grid_f[x1 + yf0 + k0_c] + tz_c * grid_f[x1 + yf0 + (k0_c + 1)];
        float v01 = wz0_c * grid_f[x0 + yf1 + k0_c] + tz_c * grid_f[x0 + yf1 + (k0_c + 1)];
        float v11 = wz0_c * grid_f[x1 + yf1 + k0_c] + tz_c * grid_f[x1 + yf1 + (k0_c + 1)];
        return (1.0f - ty_f) * (wx0_c * v00 + tx_c * v10) + ty_f * (wx0_c * v01 + tx_c * v11);
    } else {
        int k0_f = (pk >> 20) & 15;
        float tz_f = tz_c + 0.5f - (float)(k0_f - k0_c);
        float wz0_f = 1.0f - tz_f;
        int kf0 = k0_f & 15, kf1 = (k0_f + 1) & 15;
        int b00 = (i0_c << 8) + y0_c, b01 = (i0_c << 8) + y1_c;
        int b10 = ((i0_c + 1) << 8) + y0_c, b11 = ((i0_c + 1) << 8) + y1_c;
        float v00 = wz0_f * grid_f[b00 + kf0] + tz_f * grid_f[b00 + kf1];
        float v01 = wz0_f * grid_f[b01 + kf0] + tz_f * grid_f[b01 + kf1];
        float v10 = wz0_f * grid_f[b10 + kf0] + tz_f * grid_f[b10 + kf1];
        float v11 = wz0_f * grid_f[b11 + kf0] + tz_f * grid_f[b11 + kf1];
        return wx0_c * (wy0_c * v00 + ty_c * v01) + tx_c * (wy0_c * v10 + ty_c * v11);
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
    int ix, int iy, int iz, float damp_v, float dt, float dt16, bool has_push,
    const float* sh_vx, const float* sh_vy, const float* sh_vz,
    const float4* __restrict__ g_fc_b, float4 fc_c
) {
    int cm = mac_idx16(ix, iy, iz) - 256;
    float ux = sh_vx[mac_idx16_pad(ix, iy, iz)];
    float uy = 0.25f * (get_vy16(sh_vy, ix - 1, iy, iz) + get_vy16(sh_vy, ix, iy, iz)
                      + get_vy16(sh_vy, ix - 1, iy + 1, iz) + get_vy16(sh_vy, ix, iy + 1, iz));
    float uz = 0.25f * (get_vz16(sh_vz, ix - 1, iy, iz) + get_vz16(sh_vz, ix, iy, iz)
                      + get_vz16(sh_vz, ix - 1, iy, iz + 1) + get_vz16(sh_vz, ix, iy, iz + 1));
    float avx = sample_vx16(sh_vx, (float)ix - dt16 * ux, (float)iy - dt16 * uy, (float)iz - dt16 * uz);
    float fx = has_push ? (0.5f * dt * (g_fc_b[cm].x + fc_c.x)) : 0.0f;
    return damp_v * avx + fx;
}

__device__ __forceinline__ float step_b16_vy(
    int ix, int iy, int iz, float damp_v, float dt, float dt16, bool has_push,
    const float* sh_vx, const float* sh_vy, const float* sh_vz,
    const float4* __restrict__ g_fc_b, float4 fc_c
) {
    int cm = mac_idx16(ix, iy, iz) - 16;
    float ux = 0.25f * (get_vx16(sh_vx, ix, iy - 1, iz) + get_vx16(sh_vx, ix + 1, iy - 1, iz)
                      + get_vx16(sh_vx, ix, iy, iz)     + get_vx16(sh_vx, ix + 1, iy, iz));
    float uy = sh_vy[mac_idx16_pad(ix, iy, iz)];
    float uz = 0.25f * (get_vz16(sh_vz, ix, iy - 1, iz) + get_vz16(sh_vz, ix, iy, iz)
                      + get_vz16(sh_vz, ix, iy - 1, iz + 1) + get_vz16(sh_vz, ix, iy, iz + 1));
    float avy = sample_vy16(sh_vy, (float)ix - dt16 * ux, (float)iy - dt16 * uy, (float)iz - dt16 * uz);
    float fy = has_push ? (0.5f * dt * (g_fc_b[cm].y + fc_c.y)) : 0.0f;
    return damp_v * avy + fy;
}

__device__ __forceinline__ float step_b16_vz(
    int ix, int iy, int iz, float damp_v, float dt, float dt16, bool has_push,
    const float* sh_vx, const float* sh_vy, const float* sh_vz,
    const float4* __restrict__ g_fc_b, float4 fc_c
) {
    int cm = mac_idx16(ix, iy, iz) - 1;
    float ux = 0.25f * (get_vx16(sh_vx, ix, iy, iz - 1) + get_vx16(sh_vx, ix + 1, iy, iz - 1)
                      + get_vx16(sh_vx, ix, iy, iz)     + get_vx16(sh_vx, ix + 1, iy, iz));
    float uy = 0.25f * (get_vy16(sh_vy, ix, iy, iz - 1) + get_vy16(sh_vy, ix, iy + 1, iz - 1)
                      + get_vy16(sh_vy, ix, iy, iz)     + get_vy16(sh_vy, ix, iy + 1, iz));
    float uz = sh_vz[mac_idx16_pad(ix, iy, iz)];
    float avz = sample_vz16(sh_vz, (float)ix - dt16 * ux, (float)iy - dt16 * uy, (float)iz - dt16 * uz);
    float fz = has_push ? (0.5f * dt * (g_fc_b[cm].z + fc_c.z)) : 0.0f;
    return damp_v * avz + fz;
}

__device__ __forceinline__ float step_neural_mid_v8(
    int b, int i, int tau, int dticks, int n_mid, int n_tis, int g_ebase, int b_ebase,
    float a_act, float c_f, float om_lu, float lam_e_tick, float lam_ubar,
    float* sh_u, const float* sh_h,
    const short4* __restrict__ syn_u4_mL,
    const float* __restrict__ W_mL,
    float* __restrict__ e_mL,
    float* __restrict__ g_u_bar,
#if USE_SMEM_NFORCE
    float* sh_nfx, float* sh_nfy, float* sh_nfz
#else
    float4* __restrict__ g_nforce
#endif
) {
    float z_i = 0.0f;
#if !FROZEN_FLUID
    float jx = 0.0f, jy = 0.0f, jz = 0.0f;
#endif
#if PLASTIC
    float hnb_r[K_SYN];
#endif
    #pragma unroll
    for (int r = 0; r < K_SYN; ++r) {
        int off = r * n_mid + i;
        short4 u4 = __ldg(&syn_u4_mL[g_ebase + off]);
        float h_nb = sh_h[(int)u4.w];
#if PLASTIC
        hnb_r[r] = h_nb;
#endif
        float m_r = W_mL[b_ebase + off] * h_nb;
        z_i += m_r;
#if !FROZEN_FLUID
        jx += m_r * (float)u4.x;
        jy += m_r * (float)u4.y;
        jz += m_r * (float)u4.z;
#endif
    }
    float u_i = om_lu * sh_u[i] + z_i;
    sh_u[i] = u_i;
    float hp_i = fast_tanhf(a_act * u_i);
#if PLASTIC
    float inv_D = 1.0f / (float)dticks;
    float decay = (tau == 0) ? (1.0f - lam_e_tick) : 1.0f;
#if V8_ARM < 2
    float u_bar = g_u_bar[b * n_mid + i];
    float psi_i = fast_tanhf(a_act * (u_i - u_bar));
    float scale_inc = inv_D * psi_i;
    if (tau == dticks - 1) {
        g_u_bar[b * n_mid + i] = (1.0f - lam_ubar) * u_bar + lam_ubar * u_i;
    }
#else
    float scale_inc = inv_D;
#endif
    #pragma unroll
    for (int r = 0; r < K_SYN; ++r) {
        int bi = b_ebase + r * n_mid + i;
        e_mL[bi] = decay * e_mL[bi] + scale_inc * hnb_r[r];
    }
#endif
#if !FROZEN_FLUID
    float fx_n = 0.0f, fy_n = 0.0f, fz_n = 0.0f;
    if (hp_i != 0.0f && c_f != 0.0f) {
        float jx_s = jx * INV_S16, jy_s = jy * INV_S16, jz_s = jz * INV_S16;
        float jn = sqrtf(jx_s * jx_s + jy_s * jy_s + jz_s * jz_s);
        if (jn > 0.0f) {
            float fs = (c_f * hp_i) / (jn + 1e-8f);
            fx_n = jx_s * fs; fy_n = jy_s * fs; fz_n = jz_s * fs;
        }
    }
#if USE_SMEM_NFORCE
    sh_nfx[i] = fx_n; sh_nfy[i] = fy_n; sh_nfz[i] = fz_n;
#else
    g_nforce[b * n_tis + i] = make_float4(fx_n, fy_n, fz_n, 0.0f);
#endif
#endif
    return hp_i;
}

#if ARM0_REG_MID
__device__ __forceinline__ float step_neural_mid_v8_reg(
    int b, int i, int tau, int dticks, int n_mid, int n_tis, int g_ebase,
    float a_act, float c_f, float om_lu, float lam_e_tick, float lam_ubar, float inv_D,
    bool has_push, uint4 nb_pk, float &u_i, float &u_bar,
    const float w[K_SYN], float e[K_SYN], const float* sh_h,
    const short4* __restrict__ syn_u4_mL,
#if USE_SMEM_NFORCE
    float* sh_nfx, float* sh_nfy, float* sh_nfz
#else
    float4* __restrict__ g_nforce
#endif
) {
    int nbs[K_SYN] = {
        (int)(nb_pk.x & 0xFFFFu), (int)(nb_pk.x >> 16),
        (int)(nb_pk.y & 0xFFFFu), (int)(nb_pk.y >> 16),
        (int)(nb_pk.z & 0xFFFFu), (int)(nb_pk.z >> 16),
        (int)(nb_pk.w & 0xFFFFu), (int)(nb_pk.w >> 16),
    };
    float z_i = 0.0f;
#if !FROZEN_FLUID
    float jx = 0.0f, jy = 0.0f, jz = 0.0f;
    bool calc_nf = has_push && (c_f != 0.0f);
#endif
#if PLASTIC
    float hnb_r[K_SYN];
#endif
    #pragma unroll
    for (int r = 0; r < K_SYN; ++r) {
        float h_nb = sh_h[nbs[r]];
#if PLASTIC
        hnb_r[r] = h_nb;
#endif
        float m_r = w[r] * h_nb;
        z_i += m_r;
#if !FROZEN_FLUID
        if (calc_nf) {
            short4 u4 = __ldg(&syn_u4_mL[g_ebase + r * n_mid + i]);
            jx += m_r * (float)u4.x;
            jy += m_r * (float)u4.y;
            jz += m_r * (float)u4.z;
        }
#endif
    }
    u_i = om_lu * u_i + z_i;
    float hp_i = fast_tanhf(a_act * u_i);
#if PLASTIC
    float psi_i = fast_tanhf(a_act * (u_i - u_bar));
    float scale_inc = inv_D * psi_i;
    float decay = (tau == 0) ? (1.0f - lam_e_tick) : 1.0f;
    #pragma unroll
    for (int r = 0; r < K_SYN; ++r) {
        e[r] = decay * e[r] + scale_inc * hnb_r[r];
    }
    if (tau == dticks - 1) {
        u_bar = (1.0f - lam_ubar) * u_bar + lam_ubar * u_i;
    }
#endif
#if !FROZEN_FLUID
    if (has_push) {
        float fx_n = 0.0f, fy_n = 0.0f, fz_n = 0.0f;
        if (calc_nf && hp_i != 0.0f) {
            float jx_s = jx * INV_S16, jy_s = jy * INV_S16, jz_s = jz * INV_S16;
            float jn = sqrtf(jx_s * jx_s + jy_s * jy_s + jz_s * jz_s);
            if (jn > 0.0f) {
                float fs = (c_f * hp_i) / (jn + 1e-8f);
                fx_n = jx_s * fs; fy_n = jy_s * fs; fz_n = jz_s * fs;
            }
        }
#if USE_SMEM_NFORCE
        sh_nfx[i] = fx_n; sh_nfy[i] = fy_n; sh_nfz[i] = fz_n;
#else
        g_nforce[b * n_tis + i] = make_float4(fx_n, fy_n, fz_n, 0.0f);
#endif
    }
#endif
    return hp_i;
}
#endif

#if !FROZEN_FLUID && !ZERO_FB_FLOW && (V8_ARM >= 1)
__device__ __forceinline__ void add_poisson_fb_vel_16(
    int tid, int b, int g0_c, int n_tis,
    const float* sh_dm, float delta_c, float c_fb_c,
    float* sh_adv_x, float* sh_q_yz,
    float* sh_vx, float* sh_vy, float* sh_vz,
    const signed char* __restrict__ io_cell_port_u,
    const float* __restrict__ io_cell_w_u,
    const float4* __restrict__ g2p_f4_u,
    float4* __restrict__ g_vel_fb
) {
    // 1) Build ix=15 slice motor feedback flux into sh_q_yz[256..511]
    {
        int io_base = g0_c * MAC_CELLS + (15 << 8);
        for (int i = tid; i < 256; i += BLOCK_THREADS) {
            int pid = (int)__ldg(&io_cell_port_u[io_base + i]);
            float val = 0.0f;
            if (pid >= MAX_P) {
                int am = pid - MAX_P;
                val = __ldg(&io_cell_w_u[io_base + i]) * (c_fb_c * delta_c * sh_dm[am]);
            }
            sh_q_yz[256 + i] = val;
        }
    }
    __syncthreads();

    // 2) 2D DCT-II on ix=15 slice (z_fwd then y_fwd)
    if (tid < 16) {
        float* qptr = sh_q_yz + 256 + (tid << 4);
        float4 v0 = *reinterpret_cast<const float4*>(qptr);
        float4 v1 = *reinterpret_cast<const float4*>(qptr + 4);
        float4 v2 = *reinterpret_cast<const float4*>(qptr + 8);
        float4 v3 = *reinterpret_cast<const float4*>(qptr + 12);
        float r[16] = {
            v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w,
            v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w
        };
        dct2_fwd16(r);
        *reinterpret_cast<float4*>(qptr)      = make_float4(r[0],  r[1],  r[2],  r[3]);
        *reinterpret_cast<float4*>(qptr + 4)  = make_float4(r[4],  r[5],  r[6],  r[7]);
        *reinterpret_cast<float4*>(qptr + 8)  = make_float4(r[8],  r[9],  r[10], r[11]);
        *reinterpret_cast<float4*>(qptr + 12) = make_float4(r[12], r[13], r[14], r[15]);
    }
    __syncthreads();
    if (tid < 16) {
        float* qptr = sh_q_yz + 256 + tid;
        float r[16];
        #pragma unroll
        for (int t = 0; t < 16; ++t) r[t] = qptr[t << 4];
        dct2_fwd16(r);
        #pragma unroll
        for (int t = 0; t < 16; ++t) qptr[t << 4] = r[t];
    }
    __syncthreads();

    // 3) Sequential exact 3D inverse Poisson transforms inside sh_adv_x (0 B extra SMEM)
    // Axis 0: vx_fb (x_inv=DST1, y_inv=DCT2, z_inv=DCT2)
    for (int line = tid; line < 256; line += BLOCK_THREADS) {
        int ky = line >> 4, kz = line & 15;
        float lnyz = c_lam_N[ky] + c_lam_N[kz];
        float q15h = sh_q_yz[256 + line];
        float r[16];
        r[0] = 0.0f;
        #pragma unroll
        for (int m = 1; m < 16; ++m) {
            r[m] = c_dx_eig[m - 1] * __fdividef(c_dct2_col15[m] * q15h, c_lam_N[m] + lnyz);
        }
        dst1_sym16(r);
        r[0] = 0.0f;
        #pragma unroll
        for (int ix = 0; ix < 16; ++ix) sh_adv_x[(ix << 8) | line] = r[ix];
    }
    __syncthreads();
    for (int line = tid; line < 256; line += BLOCK_THREADS) {
        int ix = line >> 4, iz = line & 15;
        if (ix == 0) continue;
        float* ptr = sh_adv_x + ((ix << 8) | iz);
        float r[16];
        #pragma unroll
        for (int t = 0; t < 16; ++t) r[t] = ptr[t << 4];
        dct2_inv16(r);
        #pragma unroll
        for (int t = 0; t < 16; ++t) ptr[t << 4] = r[t];
    }
    __syncthreads();
    for (int line = tid; line < 256; line += BLOCK_THREADS) {
        int ix = line >> 4;
        if (ix == 0) continue;
        float* ptr = sh_adv_x + (line << 4);
        float4 v0 = *reinterpret_cast<const float4*>(ptr);
        float4 v1 = *reinterpret_cast<const float4*>(ptr + 4);
        float4 v2 = *reinterpret_cast<const float4*>(ptr + 8);
        float4 v3 = *reinterpret_cast<const float4*>(ptr + 12);
        float r[16] = {
            v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w,
            v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w
        };
        dct2_inv16(r);
        *reinterpret_cast<float4*>(ptr)      = make_float4(r[0],  r[1],  r[2],  r[3]);
        *reinterpret_cast<float4*>(ptr + 4)  = make_float4(r[4],  r[5],  r[6],  r[7]);
        *reinterpret_cast<float4*>(ptr + 8)  = make_float4(r[8],  r[9],  r[10], r[11]);
        *reinterpret_cast<float4*>(ptr + 12) = make_float4(r[12], r[13], r[14], r[15]);
    }
    __syncthreads();
    for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
        int ix = c >> 8;
        if (ix >= 1) sh_vx[mac_idx16_pad(ix, (c >> 4) & 15, c & 15)] += sh_adv_x[c];
    }
    for (int i = tid; i < n_tis; i += BLOCK_THREADS) {
        g_vel_fb[b * n_tis + i].x = g2p_axis_unpadded16(sh_adv_x, g2p_f4_u, g0_c, n_tis, i, 0);
    }
    __syncthreads();

    // Axis 1: vy_fb (x_inv=DCT2, y_inv=DST1, z_inv=DCT2)
    for (int line = tid; line < 256; line += BLOCK_THREADS) {
        int ky = line >> 4, kz = line & 15;
        if (ky == 0) {
            #pragma unroll
            for (int ix = 0; ix < 16; ++ix) sh_adv_x[(ix << 8) | line] = 0.0f;
        } else {
            float lnyz = c_lam_N[ky] + c_lam_N[kz];
            float q15h = sh_q_yz[256 + line];
            float dx_y = c_dx_eig[ky - 1];
            float r[16];
            #pragma unroll
            for (int m = 0; m < 16; ++m) {
                r[m] = dx_y * __fdividef(c_dct2_col15[m] * q15h, c_lam_N[m] + lnyz);
            }
            dct2_inv16(r);
            #pragma unroll
            for (int ix = 0; ix < 16; ++ix) sh_adv_x[(ix << 8) | line] = r[ix];
        }
    }
    __syncthreads();
    for (int line = tid; line < 256; line += BLOCK_THREADS) {
        int ix = line >> 4, iz = line & 15;
        float* ptr = sh_adv_x + ((ix << 8) | iz);
        float r[16];
        #pragma unroll
        for (int t = 0; t < 16; ++t) r[t] = ptr[t << 4];
        r[0] = 0.0f;
        dst1_sym16(r);
        r[0] = 0.0f;
        #pragma unroll
        for (int t = 0; t < 16; ++t) ptr[t << 4] = r[t];
    }
    __syncthreads();
    for (int line = tid; line < 256; line += BLOCK_THREADS) {
        int iy = line & 15;
        if (iy == 0) continue;
        float* ptr = sh_adv_x + (line << 4);
        float4 v0 = *reinterpret_cast<const float4*>(ptr);
        float4 v1 = *reinterpret_cast<const float4*>(ptr + 4);
        float4 v2 = *reinterpret_cast<const float4*>(ptr + 8);
        float4 v3 = *reinterpret_cast<const float4*>(ptr + 12);
        float r[16] = {
            v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w,
            v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w
        };
        dct2_inv16(r);
        *reinterpret_cast<float4*>(ptr)      = make_float4(r[0],  r[1],  r[2],  r[3]);
        *reinterpret_cast<float4*>(ptr + 4)  = make_float4(r[4],  r[5],  r[6],  r[7]);
        *reinterpret_cast<float4*>(ptr + 8)  = make_float4(r[8],  r[9],  r[10], r[11]);
        *reinterpret_cast<float4*>(ptr + 12) = make_float4(r[12], r[13], r[14], r[15]);
    }
    __syncthreads();
    for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
        int iy = (c >> 4) & 15;
        if (iy >= 1) sh_vy[mac_idx16_pad(c >> 8, iy, c & 15)] += sh_adv_x[c];
    }
    for (int i = tid; i < n_tis; i += BLOCK_THREADS) {
        g_vel_fb[b * n_tis + i].y = g2p_axis_unpadded16(sh_adv_x, g2p_f4_u, g0_c, n_tis, i, 1);
    }
    __syncthreads();

    // Axis 2: vz_fb (x_inv=DCT2, y_inv=DCT2, z_inv=DST1)
    for (int line = tid; line < 256; line += BLOCK_THREADS) {
        int ky = line >> 4, kz = line & 15;
        if (kz == 0) {
            #pragma unroll
            for (int ix = 0; ix < 16; ++ix) sh_adv_x[(ix << 8) | line] = 0.0f;
        } else {
            float lnyz = c_lam_N[ky] + c_lam_N[kz];
            float q15h = sh_q_yz[256 + line];
            float dx_z = c_dx_eig[kz - 1];
            float r[16];
            #pragma unroll
            for (int m = 0; m < 16; ++m) {
                r[m] = dx_z * __fdividef(c_dct2_col15[m] * q15h, c_lam_N[m] + lnyz);
            }
            dct2_inv16(r);
            #pragma unroll
            for (int ix = 0; ix < 16; ++ix) sh_adv_x[(ix << 8) | line] = r[ix];
        }
    }
    __syncthreads();
    for (int line = tid; line < 256; line += BLOCK_THREADS) {
        int ix = line >> 4, iz = line & 15;
        if (iz == 0) continue;
        float* ptr = sh_adv_x + ((ix << 8) | iz);
        float r[16];
        #pragma unroll
        for (int t = 0; t < 16; ++t) r[t] = ptr[t << 4];
        dct2_inv16(r);
        #pragma unroll
        for (int t = 0; t < 16; ++t) ptr[t << 4] = r[t];
    }
    __syncthreads();
    for (int line = tid; line < 256; line += BLOCK_THREADS) {
        float* ptr = sh_adv_x + (line << 4);
        float4 v0 = *reinterpret_cast<const float4*>(ptr);
        float4 v1 = *reinterpret_cast<const float4*>(ptr + 4);
        float4 v2 = *reinterpret_cast<const float4*>(ptr + 8);
        float4 v3 = *reinterpret_cast<const float4*>(ptr + 12);
        float r[16] = {
            v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w,
            v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w
        };
        r[0] = 0.0f;
        dst1_sym16(r);
        r[0] = 0.0f;
        *reinterpret_cast<float4*>(ptr)      = make_float4(r[0],  r[1],  r[2],  r[3]);
        *reinterpret_cast<float4*>(ptr + 4)  = make_float4(r[4],  r[5],  r[6],  r[7]);
        *reinterpret_cast<float4*>(ptr + 8)  = make_float4(r[8],  r[9],  r[10], r[11]);
        *reinterpret_cast<float4*>(ptr + 12) = make_float4(r[12], r[13], r[14], r[15]);
    }
    __syncthreads();
    for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
        int iz = c & 15;
        if (iz >= 1) sh_vz[mac_idx16_pad(c >> 8, (c >> 4) & 15, iz)] += sh_adv_x[c];
    }
    for (int i = tid; i < n_tis; i += BLOCK_THREADS) {
        g_vel_fb[b * n_tis + i].z = g2p_axis_unpadded16(sh_adv_x, g2p_f4_u, g0_c, n_tis, i, 2);
    }
    __syncthreads();
}
#endif
"""
    kernel = r"""
extern "C" __global__ void __launch_bounds__(BLOCK_THREADS, MIN_BLKS) mac_v8_credit_g16_chunk(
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
    const float* __restrict__ gumbel_unit,
    int b_unit,
    const float* __restrict__ shuf_r,
    const int* __restrict__ geom_id_b,
    const float* __restrict__ pos_src_u,
    const short4* __restrict__ syn_u4_mL,
    float* __restrict__ W_mL,
    float* __restrict__ e_mL,
    const short4* __restrict__ syn_u4_aL,
    float* __restrict__ W_aL,
    float* __restrict__ e_aL,
    const float* __restrict__ dt_b,
    const float* __restrict__ mu_visc_b,
    const float* __restrict__ nu_b,
    const float* __restrict__ c_io_s_pos_b,
    const float* __restrict__ c_io_s_neg_b,
    const float* __restrict__ c_io_m_b,
    const float* __restrict__ lam_r_b,
    const float* __restrict__ temp_act_b,
    const float* __restrict__ aux_p2_b,
    const float* __restrict__ aux_p3_b,
    const float* __restrict__ aux_p4_b,
    const float* __restrict__ aux_p5_b,
    float* __restrict__ g_h,
    float* __restrict__ g_u,
    float* __restrict__ g_u_bar,
    float* __restrict__ g_e_rms,
    float* __restrict__ g_u_free,
    float* __restrict__ g_h_free,
    float4* __restrict__ g_vel_fb,
    float* __restrict__ g_z_mot,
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
    const signed char* __restrict__ io_cell_port_u,
    const float* __restrict__ io_cell_w_u,
    const float4* __restrict__ n_p4_b,
    const float2* __restrict__ n_p2_b
) {
    int b = (int)blockIdx.x;
    if (b >= B) return;
    int tid = (int)threadIdx.x;

    extern __shared__ float sh_dyn[];
    #define sh_vx (sh_dyn)
    #define sh_vy (sh_dyn + PAD_FIELD)
    #define sh_vz (sh_dyn + 2 * PAD_FIELD)
#if !FROZEN_FLUID
    #define sh_adv_x   (sh_dyn + 3 * PAD_FIELD)
    #define sh_p_last  (sh_adv_x)
#if USE_SMEM_NFORCE
    #define sh_nfx     (sh_adv_x)
    #define sh_nfy     (sh_adv_x + MAX_MID)
    #define sh_nfz     (sh_adv_x + 2 * MAX_MID)
#endif
    #define sh_adv_y   (sh_adv_x + MAC_CELLS)
    #define sh_vel_x   (sh_adv_y)
    #define sh_vel_y   (sh_adv_y + MAX_TIS)
    #define sh_vel_z   (sh_adv_y + 2 * MAX_TIS)
    #define sh_hp_next (sh_adv_y + 3 * MAX_TIS)
    #define sh_q_yz    (sh_adv_y + MAC_CELLS)
#else
    #define sh_p_last  (sh_dyn + 3 * PAD_FIELD)
    #define sh_vel_x   (sh_p_last + MAC_CELLS)
    #define sh_vel_y   (sh_vel_x + MAX_TIS)
    #define sh_vel_z   (sh_vel_x + 2 * MAX_TIS)
    #define sh_hp_next (sh_vel_x + 3 * MAX_TIS)
#endif

    __shared__ float sh_h[MAX_SRC];
    __shared__ float sh_u[MAX_TIS];
    __shared__ float sh_io_q[MAX_P + MAX_A];
    __shared__ float sh_mz[MAX_A];
    __shared__ float sh_lam_N[16], sh_lam_D[16], sh_dx_eig[16], sh_col0[16], sh_col15[16];
    __shared__ float sh_dm[MAX_A];
    __shared__ float sh_mw[MAX_A * K_SYN];
#if PLASTIC
    __shared__ float sh_me[MAX_A * K_SYN];
    __shared__ float sh_merms[MAX_A];
#endif

    __shared__ float sh_dt, sh_mu_visc, sh_nu, sh_cio_sp, sh_cio_sn, sh_cio_m;
    __shared__ float sh_lam_r, sh_temp, sh_aux2, sh_aux3, sh_aux4, sh_aux5;
    __shared__ float sh_r_bar, sh_delta, sh_r_sum, sh_score_sum;
    __shared__ int sh_dead_sum, sh_act_sum, sh_g, sh_g_ebase, sh_b_ebase, sh_ww, sh_dticks, sh_has_push, sh_saved_p;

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
        float mcf = 0.0f;
        for (int ii = 0; ii < n_mid; ++ii) mcf = fmaxf(mcf, fabsf(n_p4_b[b * n_tis + ii].y));
        sh_has_push = (mcf != 0.0f) ? 1 : 0;
        sh_dt = dt_b[b];
        sh_mu_visc = mu_visc_b[b];
        sh_nu = nu_b[b];
        sh_cio_sp = c_io_s_pos_b[b];
        sh_cio_sn = c_io_s_neg_b[b];
        sh_cio_m = c_io_m_b[b];
        sh_lam_r = lam_r_b[b];
        sh_temp = temp_act_b[b];
        sh_aux2 = aux_p2_b[b];
        sh_aux3 = aux_p3_b[b];
        sh_aux4 = aux_p4_b ? aux_p4_b[b] : 0.0f;
        sh_aux5 = aux_p5_b ? aux_p5_b[b] : 0.0f;
        sh_r_bar = g_r_bar[b];
        sh_r_sum = g_reward_sum[b];
        sh_score_sum = g_score_sum[b];
        sh_dead_sum = 0;
        sh_act_sum = 0;
        sh_delta = 0.0f;
        sh_saved_p = 0;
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
        sh_h[p_dim + i] = g_h[bt];
#if !ARM0_REG_MID
        sh_u[i] = g_u[bt];
#else
        if (i >= n_mid) sh_u[i] = g_u[bt];
#endif
        if (i >= n_mid) {
            int am = i - n_mid;
            sh_mz[am] = g_z_mot[b * a_dim + am];
        }
    }
    __syncthreads();
    if (tid < 16) {
        sh_lam_N[tid] = c_lam_N[tid];
        sh_col0[tid] = c_dct2_col0[tid];
        sh_col15[tid] = c_dct2_col15[tid];
        if (tid < 15) {
            sh_lam_D[tid] = c_lam_D[tid];
            sh_dx_eig[tid] = c_dx_eig[tid];
        }
    }
    if (tid < a_dim) {
        sh_io_q[p_dim + tid] = sh_cio_m * sh_h[p_dim + n_mid + tid];
#if PLASTIC
        sh_merms[tid] = g_e_rms[b * n_tis + n_mid + tid];
#endif
    }
    if (tid < a_dim * K_SYN) {
        int ai = b * (a_dim * K_SYN) + tid;
        sh_mw[tid] = W_aL[ai];
#if PLASTIC
        sh_me[tid] = e_aL[ai];
#endif
    }
    for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
        int bg = b * MAC_CELLS + c;
        int ix = c >> 8, iy = (c >> 4) & 15, iz = c & 15;
        int cp = mac_idx16_pad(ix, iy, iz);
        sh_vx[cp] = (ix >= 1) ? g_grid_vx[bg] : 0.0f;
        sh_vy[cp] = (iy >= 1) ? g_grid_vy[bg] : 0.0f;
        sh_vz[cp] = (iz >= 1) ? g_grid_vz[bg] : 0.0f;
#if FROZEN_FLUID
        sh_p_last[c] = g_grid_p[bg];
#endif
    }
    __syncthreads();

    bool has_push = (sh_has_push != 0);
    int g0_c = sh_g, g_eb_c = sh_g_ebase, b_eb_c = sh_b_ebase;
    float mv_dt = sh_mu_visc * sh_dt, damp_v = __expf(-(sh_nu * sh_dt)), dt16 = sh_dt * 16.0f;
#if USE_SMEM_NFORCE
    if (has_push && (k_start < k_end)) {
        for (int i = tid; i < n_mid; i += BLOCK_THREADS) {
            float4 nf = g_nforce[b * n_tis + i];
            sh_nfx[i] = nf.x; sh_nfy[i] = nf.y; sh_nfz[i] = nf.z;
        }
    }
    __syncthreads();
#endif

#if ARM0_REG_MID
    float u_m0, u_m1;
    uint4 nb_pk0, nb_pk1;
    float w_m0[K_SYN], w_m1[K_SYN];
#if PLASTIC
    float e_m0[K_SYN], e_m1[K_SYN];
    float ub_0, ub_1;
#else
    float e_m0[K_SYN] = {}, e_m1[K_SYN] = {};
    float ub_0 = 0.0f, ub_1 = 0.0f;
#endif
    {
        int bt_0 = b * n_tis + tid;
        int b_eb_0 = b_eb_c + tid;
        int g_eb_0 = g_eb_c + tid;
        u_m0 = g_u[bt_0]; u_m1 = g_u[bt_0 + 384];
        nb_pk0 = make_uint4(
            ((unsigned int)__ldg(&syn_u4_mL[g_eb_0 + 0 * n_mid]).w & 0xFFFFu) | (((unsigned int)__ldg(&syn_u4_mL[g_eb_0 + 1 * n_mid]).w & 0xFFFFu) << 16),
            ((unsigned int)__ldg(&syn_u4_mL[g_eb_0 + 2 * n_mid]).w & 0xFFFFu) | (((unsigned int)__ldg(&syn_u4_mL[g_eb_0 + 3 * n_mid]).w & 0xFFFFu) << 16),
            ((unsigned int)__ldg(&syn_u4_mL[g_eb_0 + 4 * n_mid]).w & 0xFFFFu) | (((unsigned int)__ldg(&syn_u4_mL[g_eb_0 + 5 * n_mid]).w & 0xFFFFu) << 16),
            ((unsigned int)__ldg(&syn_u4_mL[g_eb_0 + 6 * n_mid]).w & 0xFFFFu) | (((unsigned int)__ldg(&syn_u4_mL[g_eb_0 + 7 * n_mid]).w & 0xFFFFu) << 16)
        );
        nb_pk1 = make_uint4(
            ((unsigned int)__ldg(&syn_u4_mL[g_eb_0 + 384 + 0 * n_mid]).w & 0xFFFFu) | (((unsigned int)__ldg(&syn_u4_mL[g_eb_0 + 384 + 1 * n_mid]).w & 0xFFFFu) << 16),
            ((unsigned int)__ldg(&syn_u4_mL[g_eb_0 + 384 + 2 * n_mid]).w & 0xFFFFu) | (((unsigned int)__ldg(&syn_u4_mL[g_eb_0 + 384 + 3 * n_mid]).w & 0xFFFFu) << 16),
            ((unsigned int)__ldg(&syn_u4_mL[g_eb_0 + 384 + 4 * n_mid]).w & 0xFFFFu) | (((unsigned int)__ldg(&syn_u4_mL[g_eb_0 + 384 + 5 * n_mid]).w & 0xFFFFu) << 16),
            ((unsigned int)__ldg(&syn_u4_mL[g_eb_0 + 384 + 6 * n_mid]).w & 0xFFFFu) | (((unsigned int)__ldg(&syn_u4_mL[g_eb_0 + 384 + 7 * n_mid]).w & 0xFFFFu) << 16)
        );
        #pragma unroll
        for (int r = 0; r < K_SYN; ++r) {
            w_m0[r] = W_mL[b_eb_0 + r * n_mid];
            w_m1[r] = W_mL[b_eb_0 + 384 + r * n_mid];
        }
#if PLASTIC
        #pragma unroll
        for (int r = 0; r < K_SYN; ++r) {
            e_m0[r] = e_mL[b_eb_0 + r * n_mid];
            e_m1[r] = e_mL[b_eb_0 + 384 + r * n_mid];
        }
        ub_0 = g_u_bar[b * n_mid + tid]; ub_1 = g_u_bar[b * n_mid + tid + 384];
#endif
    }
#endif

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
#if !FROZEN_FLUID
            bool need_p = (k == k_end - 1) && (tau == sh_dticks - 1);
            float* g_fc_f = reinterpret_cast<float*>(g_fc + b * MAC_CELLS);
            if (has_push) {
                int off_base = g0_c * (MAC_CELLS + 1);
                int csr_base = g0_c * 6144;
                for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
                    int e0 = (int)__ldg(&p2g_csr_off_u[off_base + c]);
                    int e1 = (int)__ldg(&p2g_csr_off_u[off_base + c + 1]);
                    float sx = 0.0f, sy = 0.0f, sz = 0.0f;
                    for (int e = e0; e < e1; ++e) {
                        int nid = (int)__ldg(&p2g_csr_n_u[csr_base + e]);
                        float w = __ldg(&p2g_csr_w_u[csr_base + e]);
#if USE_SMEM_NFORCE
                        sx += w * sh_nfx[nid]; sy += w * sh_nfy[nid]; sz += w * sh_nfz[nid];
#else
                        float4 nf = g_nforce[b * n_tis + nid];
                        sx += w * nf.x; sy += w * nf.y; sz += w * nf.z;
#endif
                    }
                    g_fc_f[c] = sx; g_fc_f[MAC_CELLS + c] = sy; g_fc_f[2 * MAC_CELLS + c] = sz;
                }
            }
            __syncthreads();

            {
                float* g_advz_b = g_adv_xy + (b * 2) * MAC_CELLS;
                int io_base = g0_c * MAC_CELLS;
                float hdt = 0.5f * sh_dt;
                for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
                    int ix = c >> 8, iy = (c >> 4) & 15, iz = c & 15;
                    int cp = ix * PAD_X + ((iy << 4) | iz);
                    float vx0 = sh_vx[cp], vy0 = sh_vy[cp], vz0 = sh_vz[cp];
                    float vx_xp = (ix < 15) ? sh_vx[cp + PAD_X] : 0.0f;
                    float vy_yp = (iy < 15) ? sh_vy[cp + 16] : 0.0f;
                    float vz_zp = (iz < 15) ? sh_vz[cp + 1] : 0.0f;
                    float fcx_c = has_push ? g_fc_f[c] : 0.0f;
                    float fcy_c = has_push ? g_fc_f[MAC_CELLS + c] : 0.0f;
                    float fcz_c = has_push ? g_fc_f[2 * MAC_CELLS + c] : 0.0f;
                    float fcz_prev = has_push ? __shfl_up_sync(0xffffffffu, fcz_c, 1) : 0.0f;
                    if (ix >= 1) {
                        int c_xm = cp - PAD_X;
                        float uy = 0.25f * (sh_vy[c_xm] + vy0 + ((iy < 15) ? sh_vy[c_xm + 16] : 0.0f) + vy_yp);
                        float uz = 0.25f * (sh_vz[c_xm] + vz0 + ((iz < 15) ? sh_vz[c_xm + 1] : 0.0f) + vz_zp);
                        sh_adv_x[c] = damp_v * sample_vx16(sh_vx, (float)ix - dt16 * vx0, (float)iy - dt16 * uy, (float)iz - dt16 * uz)
                                    + (has_push ? (hdt * (g_fc_f[c - 256] + fcx_c)) : 0.0f);
                    } else {
                        sh_adv_x[c] = 0.0f;
                    }
                    if (iy >= 1) {
                        int c_ym = cp - 16;
                        float ux = 0.25f * (sh_vx[c_ym] + ((ix < 15) ? sh_vx[c_ym + PAD_X] : 0.0f) + vx0 + vx_xp);
                        float uz = 0.25f * (sh_vz[c_ym] + vz0 + ((iz < 15) ? sh_vz[c_ym + 1] : 0.0f) + vz_zp);
                        sh_adv_y[c] = damp_v * sample_vy16(sh_vy, (float)ix - dt16 * ux, (float)iy - dt16 * vy0, (float)iz - dt16 * uz)
                                    + (has_push ? (hdt * (g_fc_f[MAC_CELLS + c - 16] + fcy_c)) : 0.0f);
                    } else {
                        sh_adv_y[c] = 0.0f;
                    }
                    if (iz >= 1) {
                        int c_zm = cp - 1;
                        float ux = 0.25f * (sh_vx[c_zm] + ((ix < 15) ? sh_vx[c_zm + PAD_X] : 0.0f) + vx0 + vx_xp);
                        float uy = 0.25f * (sh_vy[c_zm] + ((iy < 15) ? sh_vy[c_zm + 16] : 0.0f) + vy0 + vy_yp);
                        float fzm = ((tid & 31) != 0) ? fcz_prev : (has_push ? g_fc_f[2 * MAC_CELLS + c - 1] : 0.0f);
                        g_advz_b[c] = damp_v * sample_vz16(sh_vz, (float)ix - dt16 * ux, (float)iy - dt16 * uy, (float)iz - dt16 * vz0)
                                    + (has_push ? (hdt * (fzm + fcz_c)) : 0.0f);
                    } else {
                        g_advz_b[c] = 0.0f;
                    }
                }
                for (int i = tid; i < 512; i += BLOCK_THREADS) {
                    int c_io = ((i < 256) ? 0 : (15 << 8)) | (i & 255);
                    signed char pid = __ldg(&io_cell_port_u[io_base + c_io]);
                    sh_q_yz[i] = (pid >= 0) ? (__ldg(&io_cell_w_u[io_base + c_io]) * sh_io_q[(int)pid]) : 0.0f;
                }
            }
            __syncthreads();

            {
                const float* g_advz_b = g_adv_xy + (b * 2) * MAC_CELLS;
                for (int id = tid; id < 768; id += BLOCK_THREADS) {
                    int f = id >> 8, line = id & 255, ix = line >> 4, iy = line & 15;
                    int src_base = line << 4, dst_base = ix * PAD_X + (iy << 4);
                    const float* src = (f == 0) ? sh_adv_x : ((f == 1) ? sh_adv_y : g_advz_b);
                    float* dst       = (f == 0) ? sh_vx    : ((f == 1) ? sh_vy    : sh_vz);
                    if ((f == 0 && ix == 0) || (f == 1 && iy == 0)) {
                        float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        *reinterpret_cast<float4*>(dst + dst_base)      = z4;
                        *reinterpret_cast<float4*>(dst + dst_base + 4)  = z4;
                        *reinterpret_cast<float4*>(dst + dst_base + 8)  = z4;
                        *reinterpret_cast<float4*>(dst + dst_base + 12) = z4;
                    } else {
                        float4 v0 = *reinterpret_cast<const float4*>(src + src_base);
                        float4 v1 = *reinterpret_cast<const float4*>(src + src_base + 4);
                        float4 v2 = *reinterpret_cast<const float4*>(src + src_base + 8);
                        float4 v3 = *reinterpret_cast<const float4*>(src + src_base + 12);
                        float r[16] = {
                            v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w,
                            v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w
                        };
                        if (f == 2) { r[0] = 0.0f; dst1_sym16(r); } else { dct2_fwd16(r); }
                        *reinterpret_cast<float4*>(dst + dst_base)      = make_float4(r[0],  r[1],  r[2],  r[3]);
                        *reinterpret_cast<float4*>(dst + dst_base + 4)  = make_float4(r[4],  r[5],  r[6],  r[7]);
                        *reinterpret_cast<float4*>(dst + dst_base + 8)  = make_float4(r[8],  r[9],  r[10], r[11]);
                        *reinterpret_cast<float4*>(dst + dst_base + 12) = make_float4(r[12], r[13], r[14], r[15]);
                    }
                }
                if (tid < 32) {
                    float* qptr = sh_q_yz + (tid << 4);
                    float4 v0 = *reinterpret_cast<const float4*>(qptr);
                    float4 v1 = *reinterpret_cast<const float4*>(qptr + 4);
                    float4 v2 = *reinterpret_cast<const float4*>(qptr + 8);
                    float4 v3 = *reinterpret_cast<const float4*>(qptr + 12);
                    float r[16] = {
                        v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w,
                        v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w
                    };
                    dct2_fwd16(r);
                    *reinterpret_cast<float4*>(qptr)      = make_float4(r[0],  r[1],  r[2],  r[3]);
                    *reinterpret_cast<float4*>(qptr + 4)  = make_float4(r[4],  r[5],  r[6],  r[7]);
                    *reinterpret_cast<float4*>(qptr + 8)  = make_float4(r[8],  r[9],  r[10], r[11]);
                    *reinterpret_cast<float4*>(qptr + 12) = make_float4(r[12], r[13], r[14], r[15]);
                }
            }
            __syncthreads();

            for (int id = tid; id < 768; id += BLOCK_THREADS) {
                int f = id >> 8, line = id & 255, ix = line >> 4, iz = line & 15;
                float* ptr = ((f == 0) ? sh_vx : ((f == 1) ? sh_vy : sh_vz)) + (ix * PAD_X + iz);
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
            if (tid < 32) {
                int s = tid >> 4, iz = tid & 15;
                float* qptr = sh_q_yz + ((s << 8) | iz);
                float r[16];
                #pragma unroll
                for (int t = 0; t < 16; ++t) r[t] = qptr[t << 4];
                dct2_fwd16(r);
                #pragma unroll
                for (int t = 0; t < 16; ++t) qptr[t << 4] = r[t];
            }
            __syncthreads();

            #pragma unroll 1
            for (int id = tid; id < 768; id += BLOCK_THREADS) {
                int f = id >> 8, line = id & 255, ky = line >> 4, kz = line & 15;
                if (f == 0) {
                    float* ptr = sh_vx + line;
                    float r[16];
                    #pragma unroll
                    for (int t = 0; t < 16; ++t) r[t] = ptr[t * PAD_X];
                    r[0] = 0.0f; dst1_sym16(r);
                    float lyz = sh_lam_N[ky] + sh_lam_N[kz];
                    #pragma unroll
                    for (int m = 1; m < 16; ++m) r[m] = __fdividef(r[m], 1.0f + mv_dt * (sh_lam_D[m - 1] + lyz));
                    #pragma unroll
                    for (int t = 0; t < 16; ++t) ptr[t * PAD_X] = r[t];
                } else if (f == 1) {
                    float* ptr = sh_vy + line;
                    if (ky == 0) {
                        #pragma unroll
                        for (int t = 0; t < 16; ++t) ptr[t * PAD_X] = 0.0f;
                    } else {
                        float r[16];
                        #pragma unroll
                        for (int t = 0; t < 16; ++t) r[t] = ptr[t * PAD_X];
                        dct2_fwd16(r); float lyz = sh_lam_D[ky - 1] + sh_lam_N[kz];
                        #pragma unroll
                        for (int m = 0; m < 16; ++m) r[m] = __fdividef(r[m], 1.0f + mv_dt * (sh_lam_N[m] + lyz));
                        #pragma unroll
                        for (int t = 0; t < 16; ++t) ptr[t * PAD_X] = r[t];
                    }
                } else {
                    float* ptr = sh_vz + line;
                    if (kz == 0) {
                        #pragma unroll
                        for (int t = 0; t < 16; ++t) ptr[t * PAD_X] = 0.0f;
                    } else {
                        float r[16];
                        #pragma unroll
                        for (int t = 0; t < 16; ++t) r[t] = ptr[t * PAD_X];
                        dct2_fwd16(r); float lyz = sh_lam_N[ky] + sh_lam_D[kz - 1];
                        #pragma unroll
                        for (int m = 0; m < 16; ++m) r[m] = __fdividef(r[m], 1.0f + mv_dt * (sh_lam_N[m] + lyz));
                        #pragma unroll
                        for (int t = 0; t < 16; ++t) ptr[t * PAD_X] = r[t];
                    }
                }
            }
            __syncthreads();

            float inv_dt_p = need_p ? (1.0f / fmaxf(sh_dt, 1e-12f)) : 0.0f;
            for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
                int m = c >> 8, line = c & 255, ky = line >> 4, kz = line & 15;
                int cp = m * PAD_X + line;
                float mvx = sh_vx[cp], mvy = sh_vy[cp], mvz = sh_vz[cp];
                float q_io_h = sh_col0[m] * sh_q_yz[line] + sh_col15[m] * sh_q_yz[256 + line];
                float dx_vx = (m >= 1) ? sh_dx_eig[m - 1] : 0.0f;
                float dy_vy = (ky >= 1) ? sh_dx_eig[ky - 1] : 0.0f;
                float dz_vz = (kz >= 1) ? sh_dx_eig[kz - 1] : 0.0f;
                float dv = dx_vx * mvx + dy_vy * mvy + dz_vz * mvz;
                float phi_h = (!(m == 0 && line == 0)) ? __fdividef(q_io_h - dv, sh_lam_N[m] + sh_lam_N[ky] + sh_lam_N[kz]) : 0.0f;
                sh_vx[cp] = (m == 0) ? 0.0f : (mvx + dx_vx * phi_h);
                sh_vy[cp] = (ky == 0) ? 0.0f : (mvy + dy_vy * phi_h);
                sh_vz[cp] = (kz == 0) ? 0.0f : (mvz + dz_vz * phi_h);
                if (need_p) sh_p_last[c] = phi_h * inv_dt_p;
            }
            __syncthreads();

            int x_inv_limit = need_p ? 1024 : 768;
            #pragma unroll 1
            for (int id = tid; id < x_inv_limit; id += BLOCK_THREADS) {
                int f = id >> 8, line = id & 255, ky = line >> 4, kz = line & 15;
                if (f == 0) {
                    float* ptr = sh_vx + line;
                    float r[16];
                    #pragma unroll
                    for (int t = 0; t < 16; ++t) r[t] = ptr[t * PAD_X];
                    dst1_sym16(r);
                    #pragma unroll
                    for (int t = 0; t < 16; ++t) ptr[t * PAD_X] = r[t];
                } else if (f == 1) {
                    if (ky != 0) {
                        float* ptr = sh_vy + line;
                        float r[16];
                        #pragma unroll
                        for (int t = 0; t < 16; ++t) r[t] = ptr[t * PAD_X];
                        dct2_inv16(r);
                        #pragma unroll
                        for (int t = 0; t < 16; ++t) ptr[t * PAD_X] = r[t];
                    }
                } else if (f == 2) {
                    if (kz != 0) {
                        float* ptr = sh_vz + line;
                        float r[16];
                        #pragma unroll
                        for (int t = 0; t < 16; ++t) r[t] = ptr[t * PAD_X];
                        dct2_inv16(r);
                        #pragma unroll
                        for (int t = 0; t < 16; ++t) ptr[t * PAD_X] = r[t];
                    }
                } else {
                    float* pptr = sh_p_last + line;
                    float r[16];
                    #pragma unroll
                    for (int t = 0; t < 16; ++t) r[t] = pptr[t << 8];
                    dct2_inv16(r);
                    #pragma unroll
                    for (int t = 0; t < 16; ++t) pptr[t << 8] = r[t];
                }
            }
            __syncthreads();

            int yz_limit = need_p ? 1024 : 768;
            for (int id = tid; id < yz_limit; id += BLOCK_THREADS) {
                int f = id >> 8, line = id & 255, ix = line >> 4, iz = line & 15;
                float* ptr = (f == 3)
                    ? (sh_p_last + ((ix << 8) | iz))
                    : (((f == 0) ? sh_vx : ((f == 1) ? sh_vy : sh_vz)) + (ix * PAD_X + iz));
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

            for (int id = tid; id < yz_limit; id += BLOCK_THREADS) {
                int f = id >> 8, line = id & 255, ix = line >> 4, iy = line & 15;
                float* ptr = (f == 3)
                    ? (sh_p_last + (line << 4))
                    : (((f == 0) ? sh_vx : ((f == 1) ? sh_vy : sh_vz)) + (ix * PAD_X + (iy << 4)));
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
            __syncthreads();
            if (need_p) {
                for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
                    g_grid_p[b * MAC_CELLS + c] = sh_p_last[c];
                }
                for (int i = tid; i < n_tis; i += BLOCK_THREADS) {
                    g_p[b * n_tis + i] = sample_p_from_pos16(sh_p_last, pos_src_u, g0_c, n_src, p_dim, i);
                }
                if (tid == 0) sh_saved_p = 1;
                __syncthreads();
            }
#endif

            // 7) G2P sampling (skip intermediate microsteps when COLLECT_DIAG=0)
#if COLLECT_DIAG
            float dvx = 0.0f, dvn = 0.0f;
            for (int i = tid; i < n_tis; i += BLOCK_THREADS) {
                float vxn, vyn, vzn;
                g2p_from_f4_16(sh_vx, sh_vy, sh_vz, g2p_f4_u, g0_c, n_tis, i, vxn, vyn, vzn);
                sh_vel_x[i] = vxn; sh_vel_y[i] = vyn; sh_vel_z[i] = vzn;
                dvx += vxn; dvn += sqrtf(vxn * vxn + vyn * vyn + vzn * vzn);
            }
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
            if (tau == sh_dticks - 1) {
                for (int i = tid; i < n_tis; i += BLOCK_THREADS) {
                    float vxn, vyn, vzn;
                    g2p_from_f4_16(sh_vx, sh_vy, sh_vz, g2p_f4_u, g0_c, n_tis, i, vxn, vyn, vzn);
                    sh_vel_x[i] = vxn; sh_vel_y[i] = vyn; sh_vel_z[i] = vzn;
                }
                __syncthreads();
            }
#endif

            // 8) Clean bipolar leaky forward + outer-tick decoupled trace (no forward flow dot gating)
#if ARM0_REG_MID
            {
                int bt_0 = b * n_tis + tid;
                float inv_D_c = 1.0f / (float)sh_dticks;
                float4 np4_0 = __ldg(&n_p4_b[bt_0]);
                float4 np4_1 = __ldg(&n_p4_b[bt_0 + 384]);
                sh_hp_next[tid] = step_neural_mid_v8_reg(
                    b, tid, tau, sh_dticks, n_mid, n_tis, g_eb_c,
                    np4_0.x, np4_0.y, np4_0.z, np4_0.w, sh_aux2, inv_D_c,
                    has_push, nb_pk0, u_m0, ub_0, w_m0, e_m0, sh_h, syn_u4_mL,
#if USE_SMEM_NFORCE
                    sh_nfx, sh_nfy, sh_nfz
#else
                    g_nforce
#endif
                );
                sh_hp_next[tid + 384] = step_neural_mid_v8_reg(
                    b, tid + 384, tau, sh_dticks, n_mid, n_tis, g_eb_c,
                    np4_1.x, np4_1.y, np4_1.z, np4_1.w, sh_aux2, inv_D_c,
                    has_push, nb_pk1, u_m1, ub_1, w_m1, e_m1, sh_h, syn_u4_mL,
#if USE_SMEM_NFORCE
                    sh_nfx, sh_nfy, sh_nfz
#else
                    g_nforce
#endif
                );
            }
#else
            #pragma unroll 1
            for (int i = tid; i < n_mid; i += BLOCK_THREADS) {
                float4 np4 = __ldg(&n_p4_b[b * n_tis + i]);
                sh_hp_next[i] = step_neural_mid_v8(
                    b, i, tau, sh_dticks, n_mid, n_tis, g_eb_c, b_eb_c,
                    np4.x, np4.y, np4.z, np4.w,
                    (V8_ARM < 2) ? sh_aux2 : 0.0f,
                    sh_u, sh_h, syn_u4_mL, W_mL, e_mL, g_u_bar,
#if USE_SMEM_NFORCE
                    sh_nfx, sh_nfy, sh_nfz
#else
                    g_nforce
#endif
                );
            }
#endif
            if (tid < a_dim * K_SYN) {
                int am_i = tid >> K_SHIFT, ni = n_mid + am_i;
                float4 np4m = __ldg(&n_p4_b[b * n_tis + ni]);
                short4 u4 = __ldg(&syn_u4_aL[g0_c * (a_dim * K_SYN) + tid]);
                float h_nb = sh_h[(int)u4.w];
                float zm = sh_mw[tid] * h_nb;
                #pragma unroll
                for (int ow = K_RED_INIT; ow > 0; ow >>= 1) zm += __shfl_xor_sync(0xffffffffu, zm, ow);
                float u_m = np4m.z * sh_u[ni] + zm;
                float hpm = fast_tanhf(np4m.x * u_m);
                __syncwarp(0xffffffffu);
                if ((tid & K_MASK) == 0) {
                    sh_u[ni] = u_m;
                    sh_mz[am_i] = u_m;
                    sh_hp_next[ni] = hpm;
                    sh_io_q[p_dim + am_i] = sh_cio_m * hpm;
                }
#if PLASTIC
                float inv_D = 1.0f / (float)sh_dticks;
                float decay = (tau == 0) ? (1.0f - np4m.w) : 1.0f;
                sh_me[tid] = decay * sh_me[tid] + inv_D * h_nb;
#endif
            }
            __syncthreads();

            for (int i = tid; i < n_tis; i += BLOCK_THREADS) sh_h[p_dim + i] = sh_hp_next[i];
            __syncthreads();

            if (tau == sh_dticks - 1 && tid == 0) {
                int ww = sh_ww, rdy = (int)rdy_unit[k * b_unit + ww];
                float l0 = sh_mz[0], l1 = sh_mz[1], l2 = sh_mz[2], l3 = sh_mz[3];
                float max_abs_l = fmaxf(fmaxf(fabsf(l0), fabsf(l1)), fmaxf(fabsf(l2), fabsf(l3)));
                int dead = (max_abs_l == 0.0f) ? 1 : 0;
                int hit = 0;
                sh_dm[0] = 0.0f; sh_dm[1] = 0.0f; sh_dm[2] = 0.0f; sh_dm[3] = 0.0f;
                if (rdy) {
                    if (dead) {
                        ++sh_dead_sum;
                    } else {
                        float inv_t = 1.0f / fmaxf(sh_temp, 1e-4f);
                        float s0 = l0 * inv_t, s1 = l1 * inv_t, s2 = l2 * inv_t, s3 = l3 * inv_t;
                        float s_max = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
                        float ex0 = expf(s0 - s_max), ex1 = expf(s1 - s_max);
                        float ex2 = expf(s2 - s_max), ex3 = expf(s3 - s_max);
                        float z4 = sorted_sum4(ex0, ex1, ex2, ex3);
                        float inv_z = 1.0f / z4;
                        float pi0 = ex0 * inv_z, pi1 = ex1 * inv_z, pi2 = ex2 * inv_z, pi3 = ex3 * inv_z;
                        float lz = logf(z4);
                        int goff = (k * b_unit + ww) * a_dim;
                        float q[4] = {
                            (s0 - s_max - lz) + (gumbel_unit ? gumbel_unit[goff + 0] : 0.0f),
                            (s1 - s_max - lz) + (gumbel_unit ? gumbel_unit[goff + 1] : 0.0f),
                            (s2 - s_max - lz) + (gumbel_unit ? gumbel_unit[goff + 2] : 0.0f),
                            (s3 - s_max - lz) + (gumbel_unit ? gumbel_unit[goff + 3] : 0.0f)
                        };
                        int best_a = 0; float best_q = q[0]; int tie_cnt = 1;
                        for (int a = 1; a < 4; ++a) {
                            if (q[a] > best_q) { best_q = q[a]; best_a = a; tie_cnt = 1; }
                            else if (q[a] == best_q) { ++tie_cnt; }
                        }
                        hit = (tie_cnt == 1 && best_a == tgt_unit[k * b_unit + ww]) ? 1 : 0;
                        float pis[4] = { pi0, pi1, pi2, pi3 };
                        for (int a = 0; a < 4; ++a) sh_dm[a] = ((a == best_a) ? 1.0f : 0.0f) - pis[a];
                        int pos_c = ((l0 > 0.0f) ? 1 : 0) + ((l1 > 0.0f) ? 1 : 0) + ((l2 > 0.0f) ? 1 : 0) + ((l3 > 0.0f) ? 1 : 0);
                        sh_act_sum += pos_c;
                    }
                }
                float r_env = rdy ? (hit ? r_hit : r_miss) : r_off;
                sh_r_sum += r_env;
                if (score_mask && score_mask[k]) sh_score_sum += r_env;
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

#if PLASTIC
            if (tau == sh_dticks - 1 && sh_delta != 0.0f) {
                float dl = sh_delta;
#if !FROZEN_FLUID && !ZERO_FB_FLOW && (V8_ARM >= 1)
                add_poisson_fb_vel_16(
                    tid, b, g0_c, n_tis, sh_dm, dl, sh_aux4,
                    sh_adv_x, sh_q_yz, sh_vx, sh_vy, sh_vz,
                    io_cell_port_u, io_cell_w_u, g2p_f4_u, g_vel_fb
                );
#endif

#if V8_ARM == 2
                // Arm C: snapshot free phase & perform K_NUDGE=3 nudged steps
                for (int i = tid; i < n_tis; i += BLOCK_THREADS) {
                    int bt = b * n_tis + i;
                    g_u_free[bt] = sh_u[i];
                    g_h_free[bt] = sh_h[p_dim + i];
                }
                if (tid < p_dim) sh_h[tid] = 0.0f;
                __syncthreads();

                float kap = sh_aux2;
                if (kap != 0.0f) {
                    for (int ns = 0; ns < K_NUDGE; ++ns) {
                        #pragma unroll 1
                        for (int i = tid; i < n_mid; i += BLOCK_THREADS) {
                            float4 np4 = __ldg(&n_p4_b[b * n_tis + i]);
#if !FROZEN_FLUID && !ZERO_FB_FLOW
                            float4 vf = g_vel_fb[b * n_tis + i];
                            float ivf = rsqrtf(vf.x * vf.x + vf.y * vf.y + vf.z * vf.z + 1.0f);
                            float vfx = vf.x * ivf * INV_S16, vfy = vf.y * ivf * INV_S16, vfz = vf.z * ivf * INV_S16;
#else
                            float vfx = 0.0f, vfy = 0.0f, vfz = 0.0f;
#endif
                            float zn = 0.0f;
                            #pragma unroll
                            for (int r = 0; r < K_SYN; ++r) {
                                int off = r * n_mid + i;
                                short4 u4 = __ldg(&syn_u4_mL[g_eb_c + off]);
                                float afb = vfx * (float)u4.x + vfy * (float)u4.y + vfz * (float)u4.z;
                                zn += (W_mL[b_eb_c + off] + kap * afb) * sh_h[(int)u4.w];
                            }
                            float un = np4.z * sh_u[i] + zn;
                            sh_u[i] = un;
                            sh_hp_next[i] = fast_tanhf(np4.x * un);
                        }
                        if (tid < a_dim * K_SYN) {
                            int am_i = tid >> K_SHIFT, ni = n_mid + am_i;
                            float4 np4m = __ldg(&n_p4_b[b * n_tis + ni]);
                            short4 u4 = __ldg(&syn_u4_aL[g0_c * (a_dim * K_SYN) + tid]);
                            float zm = sh_mw[tid] * sh_h[(int)u4.w];
                            #pragma unroll
                            for (int ow = K_RED_INIT; ow > 0; ow >>= 1) zm += __shfl_xor_sync(0xffffffffu, zm, ow);
                            if ((tid & K_MASK) == 0) {
                                float un = np4m.z * sh_u[ni] + (zm + kap * dl * sh_dm[am_i]);
                                sh_u[ni] = un;
                                sh_hp_next[ni] = fast_tanhf(np4m.x * un);
                            }
                        }
                        __syncthreads();
                        for (int i = tid; i < n_tis; i += BLOCK_THREADS) sh_h[p_dim + i] = sh_hp_next[i];
                        __syncthreads();
                    }
                }
#endif

#if COLLECT_DIAG
                float local_mw = 0.0f;
#endif
                // Hidden layer plastic update (i < n_mid)
#if ARM0_REG_MID
                {
                    int bt_0 = b * n_tis + tid;
                    int g_eb_0 = g_eb_c + tid;
                    float2 np2_0 = __ldg(&n_p2_b[bt_0]);
                    float2 np2_1 = __ldg(&n_p2_b[bt_0 + 384]);
                    float hp0 = sh_h[p_dim + tid], hp1 = sh_h[p_dim + tid + 384];
                    float ms0 = 0.0f, ms1 = 0.0f;
                    #pragma unroll
                    for (int r = 0; r < K_SYN; ++r) {
                        ms0 += e_m0[r] * e_m0[r];
                        ms1 += e_m1[r] * e_m1[r];
                    }
                    float erms_0 = (1.0f - sh_lam_r) * g_e_rms[bt_0] + sh_lam_r * (ms0 * (1.0f / (float)K_SYN));
                    float erms_1 = (1.0f - sh_lam_r) * g_e_rms[bt_0 + 384] + sh_lam_r * (ms1 * (1.0f / (float)K_SYN));
                    g_e_rms[bt_0] = erms_0;
                    g_e_rms[bt_0 + 384] = erms_1;
                    float inv_rms0 = 1.0f / (sqrtf(erms_0) + 1e-6f);
                    float inv_rms1 = 1.0f / (sqrtf(erms_1) + 1e-6f);
                    float vx0 = sh_vel_x[tid], vy0 = sh_vel_y[tid], vz0 = sh_vel_z[tid];
                    float iv0 = rsqrtf(vx0 * vx0 + vy0 * vy0 + vz0 * vz0 + 1.0f) * INV_S16;
                    float ux0 = vx0 * iv0, uy0 = vy0 * iv0, uz0 = vz0 * iv0;
                    float vx1 = sh_vel_x[tid + 384], vy1 = sh_vel_y[tid + 384], vz1 = sh_vel_z[tid + 384];
                    float iv1 = rsqrtf(vx1 * vx1 + vy1 * vy1 + vz1 * vz1 + 1.0f) * INV_S16;
                    float ux1 = vx1 * iv1, uy1 = vy1 * iv1, uz1 = vz1 * iv1;
                    float bflow = sh_aux3;
                    float dec0 = 1.0f - np2_0.y * (hp0 * hp0);
                    float dec1 = 1.0f - np2_1.y * (hp1 * hp1);
                    #pragma unroll
                    for (int r = 0; r < K_SYN; ++r) {
                        short4 u40 = __ldg(&syn_u4_mL[g_eb_0 + r * n_mid]);
                        float af0 = ux0 * (float)u40.x + uy0 * (float)u40.y + uz0 * (float)u40.z;
                        float wn0 = dec0 * w_m0[r] + np2_0.x * fast_tanhf(dl * (1.0f + bflow * af0) * (e_m0[r] * inv_rms0));
                        w_m0[r] = wn0;
                        short4 u41 = __ldg(&syn_u4_mL[g_eb_0 + 384 + r * n_mid]);
                        float af1 = ux1 * (float)u41.x + uy1 * (float)u41.y + uz1 * (float)u41.z;
                        float wn1 = dec1 * w_m1[r] + np2_1.x * fast_tanhf(dl * (1.0f + bflow * af1) * (e_m1[r] * inv_rms1));
                        w_m1[r] = wn1;
#if COLLECT_DIAG
                        local_mw = fmaxf(local_mw, fmaxf(fabsf(wn0), fabsf(wn1)));
#endif
                    }
                }
#else
                #pragma unroll 1
                for (int i = tid; i < n_mid; i += BLOCK_THREADS) {
                    float2 np2 = __ldg(&n_p2_b[b * n_tis + i]);
                    float eta_i = np2.x, lam_wi = np2.y;
#if V8_ARM == 2
                    float h_free_i = g_h_free[b * n_tis + i];
                    float L_nudge = sh_h[p_dim + i] - h_free_i;
                    float h_post = h_free_i;
#else
                    float h_post = sh_h[p_dim + i];
#endif
                    float e_r[K_SYN];
                    float ms = 0.0f;
                    #pragma unroll
                    for (int r = 0; r < K_SYN; ++r) {
                        float ev = e_mL[b_eb_c + r * n_mid + i];
                        e_r[r] = ev;
                        ms += ev * ev;
                    }
                    ms *= (1.0f / (float)K_SYN);
                    float v_new = (1.0f - sh_lam_r) * g_e_rms[b * n_tis + i] + sh_lam_r * ms;
                    g_e_rms[b * n_tis + i] = v_new;
                    float inv_rms = 1.0f / (sqrtf(v_new) + 1e-6f);
#if V8_ARM == 0
                    float vx_i = sh_vel_x[i], vy_i = sh_vel_y[i], vz_i = sh_vel_z[i];
                    float iv = rsqrtf(vx_i * vx_i + vy_i * vy_i + vz_i * vz_i + 1.0f) * INV_S16;
                    float ux_s = vx_i * iv, uy_s = vy_i * iv, uz_s = vz_i * iv;
                    float bflow = sh_aux3;
#elif V8_ARM == 1
#if !FROZEN_FLUID && !ZERO_FB_FLOW
                    float4 vf = g_vel_fb[b * n_tis + i];
                    float iv = rsqrtf(vf.x * vf.x + vf.y * vf.y + vf.z * vf.z + 1.0f) * INV_S16;
                    float ux_s = vf.x * iv, uy_s = vf.y * iv, uz_s = vf.z * iv;
#else
                    float ux_s = 0.0f, uy_s = 0.0f, uz_s = 0.0f;
#endif
                    float bflow = sh_aux3, bglob_dl = sh_aux5 * dl;
#else
                    float head_sig = sh_aux5 * dl * h_post + sh_aux3 * L_nudge;
#endif
                    float decay_oja = 1.0f - lam_wi * (h_post * h_post);
                    #pragma unroll
                    for (int r = 0; r < K_SYN; ++r) {
                        int off = r * n_mid + i;
                        float ehat = e_r[r] * inv_rms;
#if V8_ARM == 0
                        short4 u4 = __ldg(&syn_u4_mL[g_eb_c + off]);
                        float af = ux_s * (float)u4.x + uy_s * (float)u4.y + uz_s * (float)u4.z;
                        float drv = dl * (1.0f + bflow * af) * ehat;
#elif V8_ARM == 1
                        short4 u4 = __ldg(&syn_u4_mL[g_eb_c + off]);
                        float af = ux_s * (float)u4.x + uy_s * (float)u4.y + uz_s * (float)u4.z;
                        float drv = (bglob_dl + bflow * af) * ehat;
#else
                        float drv = head_sig * ehat;
#endif
                        float w_new = decay_oja * W_mL[b_eb_c + off] + eta_i * fast_tanhf(drv);
                        W_mL[b_eb_c + off] = w_new;
#if COLLECT_DIAG
                        local_mw = fmaxf(local_mw, fabsf(w_new));
#endif
                    }
                }
#endif

                // Motor layer unified REINFORCE update (tid < 32 == 1 warp)
                if (tid < a_dim * K_SYN) {
                    int am_i = tid >> K_SHIFT, ni = n_mid + am_i;
                    float2 np2m = __ldg(&n_p2_b[b * n_tis + ni]);
#if V8_ARM == 2
                    float h_post_m = g_h_free[b * n_tis + ni];
#else
                    float h_post_m = sh_h[p_dim + ni];
#endif
                    float e_tilde = sh_dm[am_i] * sh_me[tid];
                    float sq = e_tilde * e_tilde;
                    #pragma unroll
                    for (int ow = K_RED_INIT; ow > 0; ow >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, ow);
                    float ms_m = sq * (1.0f / (float)K_SYN);
                    float vm_new = (1.0f - sh_lam_r) * sh_merms[am_i] + sh_lam_r * ms_m;
                    if ((tid & K_MASK) == 0) sh_merms[am_i] = vm_new;
                    float ehat_m = e_tilde / (sqrtf(vm_new) + 1e-6f);
                    float drv_m = dl * ehat_m;
                    float w_new_m = (1.0f - np2m.y * (h_post_m * h_post_m)) * sh_mw[tid] + np2m.x * fast_tanhf(drv_m);
                    sh_mw[tid] = w_new_m;
#if COLLECT_DIAG
                    local_mw = fmaxf(local_mw, fabsf(w_new_m));
#endif
                }
                __syncthreads();

#if V8_ARM == 2
                // Restore exact free phase state before continuing stream
                for (int i = tid; i < n_tis; i += BLOCK_THREADS) {
                    int bt = b * n_tis + i;
                    sh_u[i] = g_u_free[bt];
                    sh_h[p_dim + i] = g_h_free[bt];
                }
                __syncthreads();
#endif

#if COLLECT_DIAG
                for (int off_w = 16; off_w > 0; off_w >>= 1) local_mw = fmaxf(local_mw, __shfl_down_sync(0xffffffffu, local_mw, off_w));
                if ((tid & 31) == 0) sh_wmax[tid >> 5] = local_mw;
                __syncthreads();
                if (tid == 0) {
                    float mw = sh_max_w_blk;
                    for (int w = 0; w < NUM_WARPS; ++w) mw = fmaxf(mw, sh_wmax[w]);
                    sh_max_w_blk = mw;
                }
                __syncthreads();
#endif
            }
#endif
        }
    }

#if USE_SMEM_NFORCE
    if (has_push && (k_start < k_end)) {
        for (int i = tid; i < n_mid; i += BLOCK_THREADS) {
            g_nforce[b * n_tis + i] = make_float4(sh_nfx[i], sh_nfy[i], sh_nfz[i], 0.0f);
        }
    }
#endif
    for (int i = tid; i < n_tis; i += BLOCK_THREADS) {
        int bt = b * n_tis + i;
        g_h[bt] = sh_h[p_dim + i];
#if !ARM0_REG_MID
        g_u[bt] = sh_u[i];
#else
        if (i >= n_mid) g_u[bt] = sh_u[i];
#endif
        if (!sh_saved_p) {
            g_p[bt] = sample_p_from_pos16(sh_p_last, pos_src_u, g0_c, n_src, p_dim, i);
        }
        g_vel_x[bt] = sh_vel_x[i];
        g_vel_y[bt] = sh_vel_y[i];
        g_vel_z[bt] = sh_vel_z[i];
        if (i >= n_mid) g_z_mot[b * a_dim + (i - n_mid)] = sh_mz[i - n_mid];
    }
#if ARM0_REG_MID
    {
        int bt_0 = b * n_tis + tid;
        int b_eb_0 = b_eb_c + tid;
        g_u[bt_0] = u_m0;
        g_u[bt_0 + 384] = u_m1;
        #pragma unroll
        for (int r = 0; r < K_SYN; ++r) {
            W_mL[b_eb_0 + r * n_mid] = w_m0[r];
            W_mL[b_eb_0 + 384 + r * n_mid] = w_m1[r];
        }
#if PLASTIC
        g_u_bar[b * n_mid + tid] = ub_0;
        g_u_bar[b * n_mid + tid + 384] = ub_1;
        #pragma unroll
        for (int r = 0; r < K_SYN; ++r) {
            e_mL[b_eb_0 + r * n_mid] = e_m0[r];
            e_mL[b_eb_0 + 384 + r * n_mid] = e_m1[r];
        }
#endif
    }
#endif
#if PLASTIC
    if (tid < a_dim) {
        g_e_rms[b * n_tis + n_mid + tid] = sh_merms[tid];
    }
#endif
    if (tid < a_dim * K_SYN) {
        int ai = b * (a_dim * K_SYN) + tid;
        W_aL[ai] = sh_mw[tid];
#if PLASTIC
        e_aL[ai] = sh_me[tid];
#endif
    }
    for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
        int bg = b * MAC_CELLS + c, ix = c >> 8, iy = (c >> 4) & 15, iz = c & 15;
        int cp = mac_idx16_pad(ix, iy, iz);
        if (!sh_saved_p) g_grid_p[bg] = sh_p_last[c];
        g_grid_vx[bg] = (ix >= 1) ? sh_vx[cp] : 0.0f;
        g_grid_vy[bg] = (iy >= 1) ? sh_vy[cp] : 0.0f;
        g_grid_vz[bg] = (iz >= 1) ? sh_vz[cp] : 0.0f;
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


def build_v8_fast_neural_source(block_threads: int = 768) -> str:
    """Build 768-thread register-resident Arms B/C fast neural kernel with exact 4-port Poisson basis."""
    assert int(block_threads) == N_MID
    defs = f"""
#define V8_ARM __ARM__
#define PLASTIC __PLASTIC__
#define FROZEN_FLUID __FROZEN__
#define ZERO_FB_FLOW __ZFB__
#define INPUT_PULSE __PULSE__
#define BLOCK_THREADS {int(block_threads)}
#define MIN_BLKS 1
#define K_SYN 8
#define K_SHIFT 3
#define K_MASK 7
#define K_RED_INIT 4
#define K_NUDGE 3
#define MAX_TIS 772
#define MAX_MID 768
#define MAX_SRC 788
#define MAX_P 16
#define MAX_A 4
#define INV_S16 (1.0f / 32767.0f)
"""
    kernel = r"""
extern "C" __global__ void __launch_bounds__(BLOCK_THREADS, MIN_BLKS) mac_v8_fast_neural_chunk(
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
    const float* __restrict__ gumbel_unit,
    int b_unit,
    const float* __restrict__ shuf_r,
    const int* __restrict__ geom_id_b,
    const uint4* __restrict__ syn_nb_m_u32,
    const short4* __restrict__ syn_u4_mL,
    float* __restrict__ W_mL,
    float* __restrict__ e_mL,
    const short4* __restrict__ syn_u4_aL,
    float* __restrict__ W_aL,
    float* __restrict__ e_aL,
    const float4* __restrict__ fb_basis_u,
    const float* __restrict__ lam_r_b,
    const float* __restrict__ temp_act_b,
    const float* __restrict__ aux_p2_b,
    const float* __restrict__ aux_p3_b,
    const float* __restrict__ aux_p4_b,
    const float* __restrict__ aux_p5_b,
    float* __restrict__ g_h,
    float* __restrict__ g_u,
    float* __restrict__ g_u_bar,
    float* __restrict__ g_e_rms,
    float* __restrict__ g_z_mot,
    float* __restrict__ g_r_bar,
    float* __restrict__ g_reward_sum,
    float* __restrict__ g_score_sum,
    float* __restrict__ g_dead_cnt,
    float* __restrict__ g_act_cnt,
    float* __restrict__ rec_rew,
    unsigned char* __restrict__ rec_cm,
    unsigned char* __restrict__ rec_ht,
    const float4* __restrict__ n_p4_b,
    const float2* __restrict__ n_p2_b
) {
    int b = (int)blockIdx.x;
    if (b >= B) return;
    int tid = (int)threadIdx.x;

    __shared__ float sh_h[MAX_SRC];
#if (V8_ARM == 2) && PLASTIC
    __shared__ float sh_h_sum[MAX_SRC];
    __shared__ float sh_u_mot_free[MAX_A];
    __shared__ float sh_h_mot_free[MAX_A];
#endif
    __shared__ float sh_u_mot[MAX_A];
    __shared__ float sh_mz[MAX_A];
    __shared__ float sh_dm[MAX_A];
    __shared__ float sh_hpm[MAX_A];
    __shared__ float sh_mw[MAX_A * K_SYN];
    __shared__ int   sh_m_nb[MAX_A * K_SYN];
    __shared__ float sh_m_a_act[MAX_A];
    __shared__ float sh_m_om_lu[MAX_A];
#if PLASTIC
    __shared__ float sh_me[MAX_A * K_SYN];
    __shared__ float sh_merms[MAX_A];
    __shared__ float sh_m_lam_e[MAX_A];
    __shared__ float sh_m_eta[MAX_A];
    __shared__ float sh_m_lam_w[MAX_A];
#endif
    __shared__ float sh_r_bar, sh_delta, sh_r_sum, sh_score_sum;
    __shared__ int sh_dead_sum, sh_act_sum;

    int g0_c = __ldg(&geom_id_b[b]);
    int g_eb_c = g0_c * (K_SYN * n_mid);
    int b_eb_c = b * (K_SYN * n_mid);
    int ww_c = b % b_unit;
    int dticks_c = __ldg(&d_ticks_b[b]);

    if (tid == 0) {
        sh_r_bar = g_r_bar[b];
        sh_r_sum = g_reward_sum[b];
        sh_score_sum = g_score_sum[b];
        sh_dead_sum = 0;
        sh_act_sum = 0;
        sh_delta = 0.0f;
    }

    int bt_h = b * n_tis + tid;
    sh_h[p_dim + tid] = g_h[bt_h];
    float u_i = g_u[bt_h];
    float4 np4 = __ldg(&n_p4_b[bt_h]);
    float a_act = np4.x;
    float om_lu = np4.z;
#if PLASTIC
    float e_rms_i = g_e_rms[bt_h];
#if V8_ARM < 2
    float lam_e_tick = np4.w;
    float u_bar_i = g_u_bar[b * n_mid + tid];
#endif
#endif

    uint4 nb_pk = __ldg(&syn_nb_m_u32[g0_c * n_mid + tid]);
    float w0 = W_mL[b_eb_c + 0 * n_mid + tid];
    float w1 = W_mL[b_eb_c + 1 * n_mid + tid];
    float w2 = W_mL[b_eb_c + 2 * n_mid + tid];
    float w3 = W_mL[b_eb_c + 3 * n_mid + tid];
    float w4 = W_mL[b_eb_c + 4 * n_mid + tid];
    float w5 = W_mL[b_eb_c + 5 * n_mid + tid];
    float w6 = W_mL[b_eb_c + 6 * n_mid + tid];
    float w7 = W_mL[b_eb_c + 7 * n_mid + tid];
#if PLASTIC
    float e0 = e_mL[b_eb_c + 0 * n_mid + tid];
    float e1 = e_mL[b_eb_c + 1 * n_mid + tid];
    float e2 = e_mL[b_eb_c + 2 * n_mid + tid];
    float e3 = e_mL[b_eb_c + 3 * n_mid + tid];
    float e4 = e_mL[b_eb_c + 4 * n_mid + tid];
    float e5 = e_mL[b_eb_c + 5 * n_mid + tid];
    float e6 = e_mL[b_eb_c + 6 * n_mid + tid];
    float e7 = e_mL[b_eb_c + 7 * n_mid + tid];
#endif

    if (tid < a_dim) {
        int ni = n_mid + tid;
        int btm = b * n_tis + ni;
        sh_h[p_dim + ni] = g_h[btm];
        sh_u_mot[tid] = g_u[btm];
        sh_mz[tid] = g_z_mot[b * a_dim + tid];
        float4 np4m = __ldg(&n_p4_b[btm]);
        sh_m_a_act[tid] = np4m.x;
        sh_m_om_lu[tid] = np4m.z;
#if PLASTIC
        sh_merms[tid] = g_e_rms[btm];
        sh_m_lam_e[tid] = np4m.w;
        float2 np2m = __ldg(&n_p2_b[btm]);
        sh_m_eta[tid] = np2m.x;
        sh_m_lam_w[tid] = np2m.y;
#endif
    }
    if (tid < a_dim * K_SYN) {
        int ai = b * (a_dim * K_SYN) + tid;
        sh_mw[tid] = W_aL[ai];
        sh_m_nb[tid] = (int)__ldg(&syn_u4_aL[g0_c * (a_dim * K_SYN) + tid]).w;
#if PLASTIC
        sh_me[tid] = e_aL[ai];
#endif
    }
    __syncthreads();

    float inv_D = 1.0f / (float)dticks_c;

    #pragma unroll 1
    for (int k = k_start; k < k_end; ++k) {
        if (tid < p_dim) {
            sh_h[tid] = omit_sensory ? 0.0f : __ldg(&obs_unit[(k * b_unit + ww_c) * p_dim + tid]);
        }
        __syncthreads();

        #pragma unroll 1
        for (int tau = 0; tau < dticks_c; ++tau) {
#if INPUT_PULSE
            if (tau == 1) {
                if (tid < p_dim) sh_h[tid] = 0.0f;
                __syncthreads();
            }
#endif
#if (V8_ARM == 2) && PLASTIC
            if (tau == 0) {
                sh_h_sum[tid] = sh_h[tid];
                if (tid < (MAX_SRC - MAX_MID)) sh_h_sum[MAX_MID + tid] = sh_h[MAX_MID + tid];
            } else {
                sh_h_sum[tid] += sh_h[tid];
                if (tid < (MAX_SRC - MAX_MID)) sh_h_sum[MAX_MID + tid] += sh_h[MAX_MID + tid];
            }
#endif
            float h0 = sh_h[(int)(nb_pk.x & 0xFFFFu)];
            float h1 = sh_h[(int)(nb_pk.x >> 16)];
            float h2 = sh_h[(int)(nb_pk.y & 0xFFFFu)];
            float h3 = sh_h[(int)(nb_pk.y >> 16)];
            float h4 = sh_h[(int)(nb_pk.z & 0xFFFFu)];
            float h5 = sh_h[(int)(nb_pk.z >> 16)];
            float h6 = sh_h[(int)(nb_pk.w & 0xFFFFu)];
            float h7 = sh_h[(int)(nb_pk.w >> 16)];
            float z_i = w0 * h0 + w1 * h1 + w2 * h2 + w3 * h3 + w4 * h4 + w5 * h5 + w6 * h6 + w7 * h7;
            u_i = om_lu * u_i + z_i;
            float hp_i = fast_tanhf(a_act * u_i);

#if PLASTIC && (V8_ARM < 2)
            float psi_i = fast_tanhf(a_act * (u_i - u_bar_i));
            float scale_inc = inv_D * psi_i;
            float dc = (tau == 0) ? (1.0f - lam_e_tick) : 1.0f;
            e0 = dc * e0 + scale_inc * h0; e1 = dc * e1 + scale_inc * h1;
            e2 = dc * e2 + scale_inc * h2; e3 = dc * e3 + scale_inc * h3;
            e4 = dc * e4 + scale_inc * h4; e5 = dc * e5 + scale_inc * h5;
            e6 = dc * e6 + scale_inc * h6; e7 = dc * e7 + scale_inc * h7;
            if (tau == dticks_c - 1) {
                float lam_ub = __ldg(&aux_p2_b[b]);
                u_bar_i = (1.0f - lam_ub) * u_bar_i + lam_ub * u_i;
            }
#endif
            if (tid < a_dim * K_SYN) {
                int am_i = tid >> K_SHIFT;
                float h_nb_m = sh_h[sh_m_nb[tid]];
                float zm = sh_mw[tid] * h_nb_m;
                #pragma unroll
                for (int ow = K_RED_INIT; ow > 0; ow >>= 1) zm += __shfl_xor_sync(0xffffffffu, zm, ow);
                float u_m = sh_m_om_lu[am_i] * sh_u_mot[am_i] + zm;
                float hpm = fast_tanhf(sh_m_a_act[am_i] * u_m);
                __syncwarp(0xffffffffu);
                if ((tid & K_MASK) == 0) {
                    sh_u_mot[am_i] = u_m;
                    sh_mz[am_i] = u_m;
                    sh_hpm[am_i] = hpm;
                }
#if PLASTIC
                float decay_m = (tau == 0) ? (1.0f - sh_m_lam_e[am_i]) : 1.0f;
                sh_me[tid] = decay_m * sh_me[tid] + inv_D * h_nb_m;
#endif
            }
            __syncthreads();
            sh_h[p_dim + tid] = hp_i;
            if (tid < a_dim) sh_h[p_dim + n_mid + tid] = sh_hpm[tid];
            __syncthreads();

            if (tau == dticks_c - 1) {
                if (tid == 0) {
                    int rdy = (int)rdy_unit[k * b_unit + ww_c];
                    float l0 = sh_mz[0], l1 = sh_mz[1], l2 = sh_mz[2], l3 = sh_mz[3];
                    float max_abs_l = fmaxf(fmaxf(fabsf(l0), fabsf(l1)), fmaxf(fabsf(l2), fabsf(l3)));
                    int dead = (max_abs_l == 0.0f) ? 1 : 0;
                    int hit = 0;
                    sh_dm[0] = 0.0f; sh_dm[1] = 0.0f; sh_dm[2] = 0.0f; sh_dm[3] = 0.0f;
                    if (rdy) {
                        if (dead) {
                            ++sh_dead_sum;
                        } else {
                            float inv_t = 1.0f / fmaxf(__ldg(&temp_act_b[b]), 1e-4f);
                            float s0 = l0 * inv_t, s1 = l1 * inv_t, s2 = l2 * inv_t, s3 = l3 * inv_t;
                            float s_max = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
                            float ex0 = expf(s0 - s_max), ex1 = expf(s1 - s_max);
                            float ex2 = expf(s2 - s_max), ex3 = expf(s3 - s_max);
                            float z4 = sorted_sum4(ex0, ex1, ex2, ex3);
                            float inv_z = 1.0f / z4;
                            float pi0 = ex0 * inv_z, pi1 = ex1 * inv_z, pi2 = ex2 * inv_z, pi3 = ex3 * inv_z;
                            float lz = logf(z4);
                            int goff = (k * b_unit + ww_c) * a_dim;
                            float q[4] = {
                                (s0 - s_max - lz) + (gumbel_unit ? gumbel_unit[goff + 0] : 0.0f),
                                (s1 - s_max - lz) + (gumbel_unit ? gumbel_unit[goff + 1] : 0.0f),
                                (s2 - s_max - lz) + (gumbel_unit ? gumbel_unit[goff + 2] : 0.0f),
                                (s3 - s_max - lz) + (gumbel_unit ? gumbel_unit[goff + 3] : 0.0f)
                            };
                            int best_a = 0; float best_q = q[0]; int tie_cnt = 1;
                            for (int a = 1; a < 4; ++a) {
                                if (q[a] > best_q) { best_q = q[a]; best_a = a; tie_cnt = 1; }
                                else if (q[a] == best_q) { ++tie_cnt; }
                            }
                            hit = (tie_cnt == 1 && best_a == tgt_unit[k * b_unit + ww_c]) ? 1 : 0;
                            float pis[4] = { pi0, pi1, pi2, pi3 };
                            for (int a = 0; a < 4; ++a) sh_dm[a] = ((a == best_a) ? 1.0f : 0.0f) - pis[a];
                            int pos_c = ((l0 > 0.0f) ? 1 : 0) + ((l1 > 0.0f) ? 1 : 0) + ((l2 > 0.0f) ? 1 : 0) + ((l3 > 0.0f) ? 1 : 0);
                            sh_act_sum += pos_c;
                        }
                    }
                    float r_env = rdy ? (hit ? r_hit : r_miss) : r_off;
                    sh_r_sum += r_env;
                    if (score_mask && score_mask[k]) sh_score_sum += r_env;
                    if (rec_rew) rec_rew[k * B + b] = r_env;
                    if (rec_cm) rec_cm[k * B + b] = (unsigned char)(rdy ? 1 : 0);
                    if (rec_ht) rec_ht[k * B + b] = (unsigned char)hit;
                    sh_delta = 0.0f;
                    if (PLASTIC && rdy) {
                        float r_eff = shuf_mode ? shuf_r[k * B + b] : r_env;
                        float lr0 = __ldg(&lam_r_b[b]);
                        sh_delta = r_eff - sh_r_bar;
                        sh_r_bar = (1.0f - lr0) * sh_r_bar + lr0 * r_eff;
                    }
                }
                __syncthreads();

#if (V8_ARM == 2) && PLASTIC
                float dc_c = 1.0f - __ldg(&n_p4_b[bt_h]).w;
                e0 = dc_c * e0 + inv_D * sh_h_sum[(int)(nb_pk.x & 0xFFFFu)];
                e1 = dc_c * e1 + inv_D * sh_h_sum[(int)(nb_pk.x >> 16)];
                e2 = dc_c * e2 + inv_D * sh_h_sum[(int)(nb_pk.y & 0xFFFFu)];
                e3 = dc_c * e3 + inv_D * sh_h_sum[(int)(nb_pk.y >> 16)];
                e4 = dc_c * e4 + inv_D * sh_h_sum[(int)(nb_pk.z & 0xFFFFu)];
                e5 = dc_c * e5 + inv_D * sh_h_sum[(int)(nb_pk.z >> 16)];
                e6 = dc_c * e6 + inv_D * sh_h_sum[(int)(nb_pk.w & 0xFFFFu)];
                e7 = dc_c * e7 + inv_D * sh_h_sum[(int)(nb_pk.w >> 16)];
#endif

#if PLASTIC
                if (sh_delta != 0.0f) {
                    float dl = sh_delta;
#if !FROZEN_FLUID && !ZERO_FB_FLOW
                    float aux4_c = aux_p4_b ? __ldg(&aux_p4_b[b]) : 0.0f;
                    float wfb0 = aux4_c * dl * sh_dm[0], wfb1 = aux4_c * dl * sh_dm[1];
                    float wfb2 = aux4_c * dl * sh_dm[2], wfb3 = aux4_c * dl * sh_dm[3];
                    int fb_base = (g0_c * n_mid + tid) * 4;
                    float4 fb0 = __ldg(&fb_basis_u[fb_base + 0]);
                    float4 fb1 = __ldg(&fb_basis_u[fb_base + 1]);
                    float4 fb2 = __ldg(&fb_basis_u[fb_base + 2]);
                    float4 fb3 = __ldg(&fb_basis_u[fb_base + 3]);
                    float vfx_r = sorted_sum4(wfb0 * fb0.x, wfb1 * fb1.x, wfb2 * fb2.x, wfb3 * fb3.x);
                    float vfy_r = sorted_sum4(wfb0 * fb0.y, wfb1 * fb1.y, wfb2 * fb2.y, wfb3 * fb3.y);
                    float vfz_r = sorted_sum4(wfb0 * fb0.z, wfb1 * fb1.z, wfb2 * fb2.z, wfb3 * fb3.z);
                    float iv = rsqrtf(vfx_r * vfx_r + vfy_r * vfy_r + vfz_r * vfz_r + 1.0f) * INV_S16;
                    float ux_s = vfx_r * iv, uy_s = vfy_r * iv, uz_s = vfz_r * iv;
#else
                    float ux_s = 0.0f, uy_s = 0.0f, uz_s = 0.0f;
#endif

#if V8_ARM == 2
                    float u_free_i = u_i;
                    float h_free_i = sh_h[p_dim + tid];
                    if (tid < a_dim) {
                        sh_u_mot_free[tid] = sh_u_mot[tid];
                        sh_h_mot_free[tid] = sh_h[p_dim + n_mid + tid];
                    }
                    if (tid < p_dim) sh_h[tid] = 0.0f;
                    __syncthreads();

                    float L_nudge = 0.0f;
                    float kap = __ldg(&aux_p2_b[b]);
                    if (kap != 0.0f) {
                        #pragma unroll 1
                        for (int ns = 0; ns < K_NUDGE; ++ns) {
                            short4 u4 = __ldg(&syn_u4_mL[g_eb_c + 0 * n_mid + tid]);
                            float zn = (w0 + kap * (ux_s * (float)u4.x + uy_s * (float)u4.y + uz_s * (float)u4.z)) * sh_h[(int)(nb_pk.x & 0xFFFFu)];
                            u4 = __ldg(&syn_u4_mL[g_eb_c + 1 * n_mid + tid]);
                            zn += (w1 + kap * (ux_s * (float)u4.x + uy_s * (float)u4.y + uz_s * (float)u4.z)) * sh_h[(int)(nb_pk.x >> 16)];
                            u4 = __ldg(&syn_u4_mL[g_eb_c + 2 * n_mid + tid]);
                            zn += (w2 + kap * (ux_s * (float)u4.x + uy_s * (float)u4.y + uz_s * (float)u4.z)) * sh_h[(int)(nb_pk.y & 0xFFFFu)];
                            u4 = __ldg(&syn_u4_mL[g_eb_c + 3 * n_mid + tid]);
                            zn += (w3 + kap * (ux_s * (float)u4.x + uy_s * (float)u4.y + uz_s * (float)u4.z)) * sh_h[(int)(nb_pk.y >> 16)];
                            u4 = __ldg(&syn_u4_mL[g_eb_c + 4 * n_mid + tid]);
                            zn += (w4 + kap * (ux_s * (float)u4.x + uy_s * (float)u4.y + uz_s * (float)u4.z)) * sh_h[(int)(nb_pk.z & 0xFFFFu)];
                            u4 = __ldg(&syn_u4_mL[g_eb_c + 5 * n_mid + tid]);
                            zn += (w5 + kap * (ux_s * (float)u4.x + uy_s * (float)u4.y + uz_s * (float)u4.z)) * sh_h[(int)(nb_pk.z >> 16)];
                            u4 = __ldg(&syn_u4_mL[g_eb_c + 6 * n_mid + tid]);
                            zn += (w6 + kap * (ux_s * (float)u4.x + uy_s * (float)u4.y + uz_s * (float)u4.z)) * sh_h[(int)(nb_pk.w & 0xFFFFu)];
                            u4 = __ldg(&syn_u4_mL[g_eb_c + 7 * n_mid + tid]);
                            zn += (w7 + kap * (ux_s * (float)u4.x + uy_s * (float)u4.y + uz_s * (float)u4.z)) * sh_h[(int)(nb_pk.w >> 16)];
                            u_i = om_lu * u_i + zn;
                            float hn = fast_tanhf(a_act * u_i);
                            if (tid < a_dim * K_SYN) {
                                int am_i = tid >> K_SHIFT;
                                float zm = sh_mw[tid] * sh_h[sh_m_nb[tid]];
                                #pragma unroll
                                for (int ow = K_RED_INIT; ow > 0; ow >>= 1) zm += __shfl_xor_sync(0xffffffffu, zm, ow);
                                __syncwarp(0xffffffffu);
                                if ((tid & K_MASK) == 0) {
                                    float un = sh_m_om_lu[am_i] * sh_u_mot[am_i] + (zm + kap * dl * sh_dm[am_i]);
                                    sh_u_mot[am_i] = un;
                                    sh_hpm[am_i] = fast_tanhf(sh_m_a_act[am_i] * un);
                                }
                            }
                            __syncthreads();
                            sh_h[p_dim + tid] = hn;
                            if (tid < a_dim) sh_h[p_dim + n_mid + tid] = sh_hpm[tid];
                            __syncthreads();
                        }
                        L_nudge = sh_h[p_dim + tid] - h_free_i;
                    }
                    u_i = u_free_i;
                    sh_h[p_dim + tid] = h_free_i;
                    if (tid < a_dim) {
                        sh_u_mot[tid] = sh_u_mot_free[tid];
                        sh_h[p_dim + n_mid + tid] = sh_h_mot_free[tid];
                    }
                    float h_post = h_free_i;
#else
                    float h_post = sh_h[p_dim + tid];
#endif

                    float2 np2 = __ldg(&n_p2_b[bt_h]);
                    float eta_i = np2.x, lam_wi = np2.y;
                    float ms = (e0 * e0 + e1 * e1 + e2 * e2 + e3 * e3 + e4 * e4 + e5 * e5 + e6 * e6 + e7 * e7) * (1.0f / (float)K_SYN);
                    float lam_r_c = __ldg(&lam_r_b[b]);
                    float om_lam_r = 1.0f - lam_r_c;
                    e_rms_i = om_lam_r * e_rms_i + lam_r_c * ms;
                    float inv_rms = 1.0f / (sqrtf(e_rms_i) + 1e-6f);
                    float decay_oja = 1.0f - lam_wi * (h_post * h_post);

#if V8_ARM == 1
                    float bflow = __ldg(&aux_p3_b[b]), bglob_dl = (aux_p5_b ? __ldg(&aux_p5_b[b]) : 0.0f) * dl;
                    short4 u4_0 = __ldg(&syn_u4_mL[g_eb_c + 0 * n_mid + tid]);
                    short4 u4_1 = __ldg(&syn_u4_mL[g_eb_c + 1 * n_mid + tid]);
                    short4 u4_2 = __ldg(&syn_u4_mL[g_eb_c + 2 * n_mid + tid]);
                    short4 u4_3 = __ldg(&syn_u4_mL[g_eb_c + 3 * n_mid + tid]);
                    short4 u4_4 = __ldg(&syn_u4_mL[g_eb_c + 4 * n_mid + tid]);
                    short4 u4_5 = __ldg(&syn_u4_mL[g_eb_c + 5 * n_mid + tid]);
                    short4 u4_6 = __ldg(&syn_u4_mL[g_eb_c + 6 * n_mid + tid]);
                    short4 u4_7 = __ldg(&syn_u4_mL[g_eb_c + 7 * n_mid + tid]);
                    w0 = decay_oja * w0 + eta_i * fast_tanhf((bglob_dl + bflow * (ux_s * (float)u4_0.x + uy_s * (float)u4_0.y + uz_s * (float)u4_0.z)) * (e0 * inv_rms));
                    w1 = decay_oja * w1 + eta_i * fast_tanhf((bglob_dl + bflow * (ux_s * (float)u4_1.x + uy_s * (float)u4_1.y + uz_s * (float)u4_1.z)) * (e1 * inv_rms));
                    w2 = decay_oja * w2 + eta_i * fast_tanhf((bglob_dl + bflow * (ux_s * (float)u4_2.x + uy_s * (float)u4_2.y + uz_s * (float)u4_2.z)) * (e2 * inv_rms));
                    w3 = decay_oja * w3 + eta_i * fast_tanhf((bglob_dl + bflow * (ux_s * (float)u4_3.x + uy_s * (float)u4_3.y + uz_s * (float)u4_3.z)) * (e3 * inv_rms));
                    w4 = decay_oja * w4 + eta_i * fast_tanhf((bglob_dl + bflow * (ux_s * (float)u4_4.x + uy_s * (float)u4_4.y + uz_s * (float)u4_4.z)) * (e4 * inv_rms));
                    w5 = decay_oja * w5 + eta_i * fast_tanhf((bglob_dl + bflow * (ux_s * (float)u4_5.x + uy_s * (float)u4_5.y + uz_s * (float)u4_5.z)) * (e5 * inv_rms));
                    w6 = decay_oja * w6 + eta_i * fast_tanhf((bglob_dl + bflow * (ux_s * (float)u4_6.x + uy_s * (float)u4_6.y + uz_s * (float)u4_6.z)) * (e6 * inv_rms));
                    w7 = decay_oja * w7 + eta_i * fast_tanhf((bglob_dl + bflow * (ux_s * (float)u4_7.x + uy_s * (float)u4_7.y + uz_s * (float)u4_7.z)) * (e7 * inv_rms));
#else
                    float aux3_c = __ldg(&aux_p3_b[b]);
                    float aux5_c = aux_p5_b ? __ldg(&aux_p5_b[b]) : 0.0f;
                    float hs_ir = (aux5_c * dl * h_post + aux3_c * L_nudge) * inv_rms;
                    w0 = decay_oja * w0 + eta_i * fast_tanhf(hs_ir * e0);
                    w1 = decay_oja * w1 + eta_i * fast_tanhf(hs_ir * e1);
                    w2 = decay_oja * w2 + eta_i * fast_tanhf(hs_ir * e2);
                    w3 = decay_oja * w3 + eta_i * fast_tanhf(hs_ir * e3);
                    w4 = decay_oja * w4 + eta_i * fast_tanhf(hs_ir * e4);
                    w5 = decay_oja * w5 + eta_i * fast_tanhf(hs_ir * e5);
                    w6 = decay_oja * w6 + eta_i * fast_tanhf(hs_ir * e6);
                    w7 = decay_oja * w7 + eta_i * fast_tanhf(hs_ir * e7);
#endif

                    if (tid < a_dim * K_SYN) {
                        int am_i = tid >> K_SHIFT;
#if V8_ARM == 2
                        float h_post_m = sh_h_mot_free[am_i];
#else
                        float h_post_m = sh_h[p_dim + n_mid + am_i];
#endif
                        float e_tilde = sh_dm[am_i] * sh_me[tid];
                        float sq = e_tilde * e_tilde;
                        #pragma unroll
                        for (int ow = K_RED_INIT; ow > 0; ow >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, ow);
                        float ms_m = sq * (1.0f / (float)K_SYN);
                        float vm_new = om_lam_r * sh_merms[am_i] + lam_r_c * ms_m;
                        if ((tid & K_MASK) == 0) sh_merms[am_i] = vm_new;
                        float ehat_m = e_tilde / (sqrtf(vm_new) + 1e-6f);
                        sh_mw[tid] = (1.0f - sh_m_lam_w[am_i] * (h_post_m * h_post_m)) * sh_mw[tid] + sh_m_eta[am_i] * fast_tanhf(dl * ehat_m);
                    }
                    __syncthreads();
                }
#endif
            }
        }
    }

    g_h[bt_h] = sh_h[p_dim + tid];
    g_u[bt_h] = u_i;
#if PLASTIC
    g_e_rms[bt_h] = e_rms_i;
#if V8_ARM < 2
    g_u_bar[b * n_mid + tid] = u_bar_i;
#endif
    e_mL[b_eb_c + 0 * n_mid + tid] = e0;
    e_mL[b_eb_c + 1 * n_mid + tid] = e1;
    e_mL[b_eb_c + 2 * n_mid + tid] = e2;
    e_mL[b_eb_c + 3 * n_mid + tid] = e3;
    e_mL[b_eb_c + 4 * n_mid + tid] = e4;
    e_mL[b_eb_c + 5 * n_mid + tid] = e5;
    e_mL[b_eb_c + 6 * n_mid + tid] = e6;
    e_mL[b_eb_c + 7 * n_mid + tid] = e7;
#endif
    W_mL[b_eb_c + 0 * n_mid + tid] = w0;
    W_mL[b_eb_c + 1 * n_mid + tid] = w1;
    W_mL[b_eb_c + 2 * n_mid + tid] = w2;
    W_mL[b_eb_c + 3 * n_mid + tid] = w3;
    W_mL[b_eb_c + 4 * n_mid + tid] = w4;
    W_mL[b_eb_c + 5 * n_mid + tid] = w5;
    W_mL[b_eb_c + 6 * n_mid + tid] = w6;
    W_mL[b_eb_c + 7 * n_mid + tid] = w7;

    if (tid < a_dim) {
        int ni = n_mid + tid;
        int btm = b * n_tis + ni;
        g_h[btm] = sh_h[p_dim + ni];
        g_u[btm] = sh_u_mot[tid];
        g_z_mot[b * a_dim + tid] = sh_mz[tid];
#if PLASTIC
        g_e_rms[btm] = sh_merms[tid];
#endif
    }
    if (tid < a_dim * K_SYN) {
        int ai = b * (a_dim * K_SYN) + tid;
        W_aL[ai] = sh_mw[tid];
#if PLASTIC
        e_aL[ai] = sh_me[tid];
#endif
    }
    if (tid == 0) {
        g_r_bar[b] = sh_r_bar;
        g_reward_sum[b] = sh_r_sum;
        g_score_sum[b] = sh_score_sum;
        g_dead_cnt[b] += (float)sh_dead_sum;
        g_act_cnt[b] += (float)sh_act_sum;
    }
}
"""
    return defs + "\n" + _COMMON_V8_DEVICE_HELPERS + "\n" + kernel


_V8_KERNEL_CACHE: dict[tuple[Any, ...], tuple[Any, Any, dict[str, Any]]] = {}


def compile_v8_kernel_profile(
    *,
    arm: str,
    plastic: bool,
    collect_diag: bool,
    frozen_fluid: bool,
    zero_fb_flow: bool,
    input_mode: str,
    fast_neural: bool = False,
    profile_tag: str,
    bt_candidates: tuple[int, ...],
    nvrtc: Any,
    nvcuda: Any,
    nvrtc_name: str,
    props: Any,
) -> tuple[Any, Any, dict[str, Any]]:
    """Compile or load cached pure-FP32 V8 NVRTC cubin/ptx kernel with 0 B spill enforcement."""
    arm_n = normalize_v8_arm(arm)
    arm_id = {"a": 0, "b": 1, "c": 2}[arm_n]
    use_fast = bool(fast_neural) and (arm_id >= 1) and (not bool(collect_diag))
    pl = int(bool(plastic))
    dg = 0 if use_fast else int(bool(collect_diag))
    fr = int(bool(frozen_fluid))
    zfb = int(bool(zero_fb_flow))
    pu = 1 if str(input_mode).strip().lower() == "pulse" else 0
    prof = str(profile_tag).strip().lower()

    maj, min_ = int(props.major), int(props.minor)
    key = (maj, min_, arm_id, pl, dg, fr, zfb, pu, int(use_fast), prof)
    if key in _V8_KERNEL_CACHE:
        _, fn, attrs = _V8_KERNEL_CACHE[key]
        return nvcuda, fn, attrs

    cuda_ver = str(torch.version.cuda or "unknown")
    cache_dir = Path(tempfile.gettempdir()) / "agi_nvrtc_cache"
    dyn_smem_bytes = 0 if use_fast else compute_v8_dyn_smem_bytes(frozen_fluid=bool(fr))
    carveout_pct = 25 if use_fast else 100
    fn_symbol = b"mac_v8_fast_neural_chunk" if use_fast else b"mac_v8_credit_g16_chunk"
    cache_tag = f"ns_mac_v8_fast_{prof}" if use_fast else f"ns_mac_v8_{prof}"
    bt_list = (N_MID,) if use_fast else tuple(bt_candidates)
    max_optin = int(props.shared_memory_per_block_optin)

    mod = fn = attrs = None
    for bt_try in bt_list:
        src_t = build_v8_fast_neural_source(N_MID) if use_fast else build_v8_g16_source(int(bt_try))
        src = (
            src_t.replace("__ARM__", str(arm_id))
            .replace("__PLASTIC__", str(pl))
            .replace("__DIAG__", str(dg))
            .replace("__FROZEN__", str(fr))
            .replace("__ZFB__", str(zfb))
            .replace("__PULSE__", str(pu))
        )
        digest = hashlib.sha256(
            f"{cache_tag}|{nvrtc_name}|{cuda_ver}|sm_{maj}{min_}|bt={bt_try}|arm={arm_id}|pl={pl}|dg={dg}|fr={fr}|zfb={zfb}|pu={pu}|fast={int(use_fast)}|{src}".encode("utf-8")
        ).hexdigest()[:32]
        raw_bytes: bytes | None = None
        for ext in (".cubin", ".ptx"):
            cpath = cache_dir / f"{cache_tag}_{digest}{ext}"
            if cpath.is_file():
                raw_bytes = cpath.read_bytes()
                break

        if not raw_bytes:
            prog = ctypes.c_void_p()
            assert nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode("utf-8"), b"ns_mac_v8.cu", 0, None, None) == 0
            opts = (ctypes.c_char_p * 1)(f"--gpu-architecture=sm_{maj}{min_}".encode("utf-8"))
            ext = ".cubin"
            if nvrtc.nvrtcCompileProgram(prog, 1, opts) == 0:
                sz = ctypes.c_size_t()
                if nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(sz)) == 0 and sz.value > 0:
                    buf = ctypes.create_string_buffer(sz.value)
                    assert nvrtc.nvrtcGetCUBIN(prog, ctypes.cast(buf, ctypes.c_void_p)) == 0
                    raw_bytes = buf.raw
            if not raw_bytes:
                ext = ".ptx"
                nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
                prog = ctypes.c_void_p()
                assert nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode("utf-8"), b"ns_mac_v8.cu", 0, None, None) == 0
                opts_p = (ctypes.c_char_p * 1)(f"--gpu-architecture=compute_{maj}{min_}".encode("utf-8"))
                if nvrtc.nvrtcCompileProgram(prog, 1, opts_p) != 0:
                    lsz = ctypes.c_size_t()
                    nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(lsz))
                    lbuf = ctypes.create_string_buffer(max(1, lsz.value))
                    nvrtc.nvrtcGetProgramLog(prog, ctypes.cast(lbuf, ctypes.c_void_p))
                    nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
                    raise RuntimeError(f"NVRTC compile failed for V8 {arm_n} {prof} (fast={use_fast}):\n{lbuf.value.decode('utf-8', errors='replace')}")
                sz = ctypes.c_size_t()
                assert nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(sz)) == 0
                buf = ctypes.create_string_buffer(sz.value)
                assert nvrtc.nvrtcGetPTX(prog, ctypes.cast(buf, ctypes.c_void_p)) == 0
                raw_bytes = buf.raw
            nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
            cache_dir.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(prefix=f".tmp_nsmv8_{prof}_{digest}_", dir=str(cache_dir))
            with os.fdopen(fd, "wb") as f:
                f.write(raw_bytes)
            os.replace(tmp_name, cache_dir / f"{cache_tag}_{digest}{ext}")

        img = ctypes.create_string_buffer(raw_bytes, len(raw_bytes))
        mod, fn = ctypes.c_void_p(), ctypes.c_void_p()
        assert nvcuda.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(img, ctypes.c_void_p)) == 0
        assert nvcuda.cuModuleGetFunction(ctypes.byref(fn), mod, fn_symbol) == 0

        shm, loc, regs = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        assert nvcuda.cuFuncGetAttribute(ctypes.byref(shm), 1, fn) == 0
        assert nvcuda.cuFuncGetAttribute(ctypes.byref(loc), 3, fn) == 0
        assert nvcuda.cuFuncGetAttribute(ctypes.byref(regs), 4, fn) == 0
        assert nvcuda.cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, dyn_smem_bytes) == 0
        assert nvcuda.cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, carveout_pct) == 0
        blks_sm = ctypes.c_int()
        assert nvcuda.cuOccupancyMaxActiveBlocksPerMultiprocessor(
            ctypes.byref(blks_sm), fn, int(bt_try), ctypes.c_size_t(dyn_smem_bytes)
        ) == 0

        total_shm = int(shm.value) + dyn_smem_bytes
        attrs = {
            "profile": prof,
            "arm": arm_n,
            "fast_neural": bool(use_fast),
            "kernel_name": fn_symbol.decode("ascii"),
            "static_shm_bytes": int(shm.value),
            "dyn_smem_bytes": int(dyn_smem_bytes),
            "shared_bytes": int(total_shm),
            "local_spill_bytes": int(loc.value),
            "num_regs": int(regs.value),
            "block_threads": int(bt_try),
            "active_blks_per_sm": int(blks_sm.value),
            "input_mode": str(input_mode),
            "zero_fb_flow": bool(zero_fb_flow),
        }
        if total_shm <= max_optin and attrs["local_spill_bytes"] == 0 and attrs["active_blks_per_sm"] >= 1:
            break

    assert mod is not None and fn is not None and attrs is not None
    assert attrs["shared_bytes"] <= max_optin, f"V8 total smem {attrs['shared_bytes']} > optin {max_optin}: {attrs}"
    assert attrs["local_spill_bytes"] == 0, f"Register spill in V8 (arm={arm_n}, fast={use_fast}, pl={pl}, fr={fr}): {attrs}"
    assert attrs["active_blks_per_sm"] >= 1, f"Zero active blocks/SM in V8: {attrs}"
    _V8_KERNEL_CACHE[key] = (mod, fn, attrs)
    return nvcuda, fn, attrs


def get_v8_nvrtc_kernel(
    *,
    arm: str,
    plastic: bool,
    collect_diag: bool,
    frozen_fluid: bool,
    zero_fb_flow: bool,
    input_mode: str,
    gpu_profile: str,
    fast_neural: bool = False,
    nvrtc: Any,
    nvcuda: Any,
    nvrtc_name: str,
    props: Any,
) -> tuple[Any, Any, dict[str, Any]]:
    """Dispatch hardware-specific V8 kernel compilation and cache lookup by resolved GPU profile."""
    prof = resolve_v8_gpu_profile(gpu_profile, props)
    if prof == "4060ti":
        from experiments.genomic_agent.mac_ns_v8_kernel_4060ti import compile_v8_4060ti_kernel

        return compile_v8_4060ti_kernel(
            arm=arm,
            plastic=plastic,
            collect_diag=collect_diag,
            frozen_fluid=frozen_fluid,
            zero_fb_flow=zero_fb_flow,
            input_mode=input_mode,
            fast_neural=fast_neural,
            nvrtc=nvrtc,
            nvcuda=nvcuda,
            nvrtc_name=nvrtc_name,
            props=props,
        )
    if prof == "l4":
        from experiments.genomic_agent.mac_ns_v8_kernel_l4 import compile_v8_l4_kernel

        return compile_v8_l4_kernel(
            arm=arm,
            plastic=plastic,
            collect_diag=collect_diag,
            frozen_fluid=frozen_fluid,
            zero_fb_flow=zero_fb_flow,
            input_mode=input_mode,
            fast_neural=fast_neural,
            nvrtc=nvrtc,
            nvcuda=nvcuda,
            nvrtc_name=nvrtc_name,
            props=props,
        )
    if prof in ("g4", "sm120"):
        from experiments.genomic_agent.mac_ns_v8_kernel_g4 import compile_v8_g4_kernel

        return compile_v8_g4_kernel(
            arm=arm,
            plastic=plastic,
            collect_diag=collect_diag,
            frozen_fluid=frozen_fluid,
            zero_fb_flow=zero_fb_flow,
            input_mode=input_mode,
            fast_neural=fast_neural,
            nvrtc=nvrtc,
            nvcuda=nvcuda,
            nvrtc_name=nvrtc_name,
            props=props,
        )
    bt_cands = (512, 384, 256)
    return compile_v8_kernel_profile(
        arm=arm,
        plastic=plastic,
        collect_diag=collect_diag,
        frozen_fluid=frozen_fluid,
        zero_fb_flow=zero_fb_flow,
        input_mode=input_mode,
        fast_neural=fast_neural,
        profile_tag=prof,
        bt_candidates=bt_cands,
        nvrtc=nvrtc,
        nvcuda=nvcuda,
        nvrtc_name=nvrtc_name,
        props=props,
    )
