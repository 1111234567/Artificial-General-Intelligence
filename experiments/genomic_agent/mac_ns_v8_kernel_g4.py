"""Colab gpu-g4 (RTX PRO 6000 Blackwell sm_120, 188 SMs, 95 GB VRAM) high-speed kernel profile for V8 MAC-NS.

Implements pure IEEE-754 FP32 zero-drift optimizations for Arm A (`V8_ARM == 0`) preserving the exact
`mac_v8_credit_g16_chunk` signature and mathematical equivalence:
  1. `PAD_Y = 17, PAD_X = 272, PAD_FIELD = 4352` + 32-bank XOR-swizzled `sh_adv_x/y` (0 SMEM bank conflicts).
  2. Zero-atomic `USE_SMEM_NFORCE` (`sh_nfx/y/z`) + coalesced CSR P2G + fused advection & force integration.
  3. Precomputed global L1 LUT `d_inv_lap_4096[4096]` + pre-scaled viscosity eigenvalues in `sh_lam_N/D`.
  4. Lazy G2P velocity sampling (skipped during intermediate microsteps when `!COLLECT_DIAG`).
  5. `ARM0_REG_MID` (`bt=384`) keeping all 768 middle neurons' weights/traces/membranes/u_bar in registers (0B spill).
Arms B & C continue routing through the verified 48x `fast_neural` kernel during train/eval.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

import numpy as np
import torch

from experiments.genomic_agent import mac_ns_v2_abc as v2
from experiments.genomic_agent import mac_ns_v6_grid16 as g16

GPU_PROFILE: str = "g4"
GPU_DISPLAY_NAME: str = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
SM_COUNT: int = 188
VRAM_GB: int = 95
L2_CACHE_MB: int = 128
BT_CANDIDATES: tuple[int, ...] = (384, 512, 256)

MAC_N: int = 16
MAC_CELLS: int = 4096
N_MID: int = 768
MAX_P: int = 16
MAX_A: int = 4
N_TIS: int = N_MID + MAX_A
N_SRC: int = MAX_P + N_TIS
PAD_Y: int = 17
PAD_X: int = 16 * PAD_Y
PAD_FIELD: int = 16 * PAD_X

CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: int = 8
CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT: int = 9

_V8_G4_KERNEL_CACHE: dict[tuple[Any, ...], tuple[Any, Any, dict[str, Any]]] = {}


def suggest_g4_chunk_trials(
    max_d_ticks: int,
    *,
    arm: str,
    b_size: int = 768,
    platform: str | None = None,
    total_ticks: int = 3600,
    fast_neural: bool = False,
) -> int:
    """Use full single-launch rollout on headless Linux G4; fall back safely on Windows WDDM."""
    plat = sys.platform if platform is None else str(platform)
    if plat != "win32":
        return max(1, int(total_ticks))
    from experiments.genomic_agent.mac_ns_v8_kernel_4060ti import suggest_4060ti_chunk_trials

    return suggest_4060ti_chunk_trials(
        max_d_ticks, arm=arm, b_size=b_size, platform=plat, total_ticks=total_ticks, fast_neural=fast_neural
    )


def suggest_g4_max_eval_b(
    max_d_ticks: int,
    *,
    n_dev: int = 4,
    n_reps: int = 1,
    platform: str | None = None,
    fast_neural: bool = False,
) -> int:
    """Align candidate batch capacity to 188 SMs & 95 GB VRAM on Linux G4 (or 4060 Ti on Windows)."""
    plat = sys.platform if platform is None else str(platform)
    if plat == "win32":
        from experiments.genomic_agent.mac_ns_v8_kernel_4060ti import suggest_4060ti_max_eval_b

        return suggest_4060ti_max_eval_b(max_d_ticks, n_dev=n_dev, n_reps=n_reps, fast_neural=fast_neural)
    per_cand = max(1, int(n_dev) * int(n_reps))
    cap = 1536
    if per_cand >= cap:
        return per_cand
    return max(per_cand, (cap // per_cand) * per_cand)


def compute_v8_g4_arm0_dyn_smem_bytes(*, frozen_fluid: bool) -> int:
    """Exact dynamic shared memory bytes for PAD_Y=17, PAD_FIELD=4352 layout."""
    if not frozen_fluid:
        floats_tot = 3 * PAD_FIELD + MAC_CELLS + MAC_CELLS + 2 * PAD_X
    else:
        floats_tot = 3 * PAD_FIELD + MAC_CELLS + 4 * N_TIS
    return floats_tot * 4


def build_v8_g4_arm0_source(block_threads: int = 384) -> str:
    """Build high-speed pure-FP32 V8 Arm A (V8_ARM=0) G4 kernel source with 0-conflict SMEM & warp P2G."""
    from experiments.genomic_agent import mac_ns_v8_kernel as k8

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
            k8._spectral_butterfly_consts_cuda(),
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
#define USE_SMEM_NFORCE (!FROZEN_FLUID)
#define K_SYN 8
#define K_SHIFT 3
#define K_MASK 7
#define K_RED_INIT 4
#define MAX_TIS {N_TIS}
#define MAX_MID {N_MID}
#define MAX_SRC {N_SRC}
#define MAX_P {MAX_P}
#define MAX_A {MAX_A}
#define MAC_N {MAC_N}
#define MAC_CELLS {MAC_CELLS}
#define PAD_Y {PAD_Y}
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
{spec_consts}
"""
    helpers = r"""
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

__device__ __forceinline__ int mac_idx16(int ix, int iy, int iz) {
    return (ix << 8) | (iy << 4) | iz;
}

__device__ __forceinline__ int mac_idx16_pad(int ix, int iy, int iz) {
    return ix * PAD_X + iy * PAD_Y + iz;
}

__device__ __forceinline__ int adv_swz(int c) {
    return ((c & 15) ^ ((c >> 4) & 15)) | (c & ~15);
}

__device__ __forceinline__ int adv_swz_lz(int line, int iz) {
    return (line << 4) | (iz ^ (line & 15));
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
    int b0 = i0 * PAD_X, b1 = i1 * PAD_X, y0 = j0 * PAD_Y, y1 = j1 * PAD_Y;
    float v00 = wz0 * sh_vx[b0 + y0 + k0] + tz * sh_vx[b0 + y0 + k1];
    float v01 = wz0 * sh_vx[b0 + y1 + k0] + tz * sh_vx[b0 + y1 + k1];
    float v10 = wz0 * sh_vx[b1 + y0 + k0] + tz * sh_vx[b1 + y0 + k1];
    float v11 = wz0 * sh_vx[b1 + y1 + k0] + tz * sh_vx[b1 + y1 + k1];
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
    int x0 = i0 * PAD_X, x1 = i1 * PAD_X, y0 = j0 * PAD_Y, y1 = j1 * PAD_Y;
    float v00 = wz0 * sh_vy[x0 + y0 + k0] + tz * sh_vy[x0 + y0 + k1];
    float v10 = wz0 * sh_vy[x1 + y0 + k0] + tz * sh_vy[x1 + y0 + k1];
    float v01 = wz0 * sh_vy[x0 + y1 + k0] + tz * sh_vy[x0 + y1 + k1];
    float v11 = wz0 * sh_vy[x1 + y1 + k0] + tz * sh_vy[x1 + y1 + k1];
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
    int b00 = i0 * PAD_X + j0 * PAD_Y, b01 = i0 * PAD_X + j1 * PAD_Y;
    int b10 = i1 * PAD_X + j0 * PAD_Y, b11 = i1 * PAD_X + j1 * PAD_Y;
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
    int y0_c = j0_c * PAD_Y, y1_c = (j0_c + 1) * PAD_Y;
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
        int x0 = i0_c * PAD_X, x1 = (i0_c + 1) * PAD_X;
        int yf0 = (j0_f & 15) * PAD_Y, yf1 = ((j0_f + 1) & 15) * PAD_Y;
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

__device__ float d_inv_lap_4096[4096];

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
    float u_bar = g_u_bar[b * n_mid + i];
    float psi_i = fast_tanhf(a_act * (u_i - u_bar));
    float scale_inc = inv_D * psi_i;
    if (tau == dticks - 1) {
        g_u_bar[b * n_mid + i] = (1.0f - lam_ubar) * u_bar + lam_ubar * u_i;
    }
    #pragma unroll
    for (int r = 0; r < K_SYN; ++r) {
        int bi = b_ebase + r * n_mid + i;
        e_mL[bi] = decay * e_mL[bi] + scale_inc * hnb_r[r];
    }
#endif
#if USE_SMEM_NFORCE
    float fx_n = 0.0f, fy_n = 0.0f, fz_n = 0.0f;
    if (hp_i != 0.0f && c_f != 0.0f) {
        float jx_s = jx * INV_S16, jy_s = jy * INV_S16, jz_s = jz * INV_S16;
        float jn = sqrtf(jx_s * jx_s + jy_s * jy_s + jz_s * jz_s);
        if (jn > 0.0f) {
            float fs = (c_f * hp_i) / (jn + 1e-8f);
            fx_n = jx_s * fs; fy_n = jy_s * fs; fz_n = jz_s * fs;
        }
    }
    sh_nfx[i] = fx_n; sh_nfy[i] = fy_n; sh_nfz[i] = fz_n;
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
#if USE_SMEM_NFORCE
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
        sh_nfx[i] = fx_n; sh_nfy[i] = fy_n; sh_nfz[i] = fz_n;
    }
#endif
    return hp_i;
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
        float mv_dt_init = sh_mu_visc * sh_dt;
        sh_lam_N[tid] = mv_dt_init * c_lam_N[tid];
        sh_col0[tid] = c_dct2_col0[tid];
        sh_col15[tid] = c_dct2_col15[tid];
        if (tid < 15) {
            sh_lam_D[tid] = mv_dt_init * c_lam_D[tid];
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
#if USE_SMEM_NFORCE
    for (int i = tid; i < n_mid; i += BLOCK_THREADS) {
        float4 nf = g_nforce[b * n_tis + i];
        sh_nfx[i] = nf.x; sh_nfy[i] = nf.y; sh_nfz[i] = nf.z;
    }
#endif
    __syncthreads();

    bool has_push = (sh_has_push != 0);
    int g0_c = sh_g, g_eb_c = sh_g_ebase, b_eb_c = sh_b_ebase;
    float dt_c = sh_dt, damp_v = __expf(-(sh_nu * dt_c)), dt16 = dt_c * 16.0f;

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
            float sv = omit_sensory ? 0.0f : __ldg(&obs_unit[(k * b_unit + sh_ww) * p_dim + tid]);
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

            // 1) Zero-atomic CSR P2G -> planar g_fc_f in L2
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
                        sx += w * sh_nfx[nid]; sy += w * sh_nfy[nid]; sz += w * sh_nfz[nid];
                    }
                    g_fc_f[c] = sx; g_fc_f[MAC_CELLS + c] = sy; g_fc_f[2 * MAC_CELLS + c] = sz;
                }
            }
            __syncthreads();

            // 2) Fused semi-Lagrangian advection + force integration -> swizzled sh_adv_x/y & L2 g_advz_b, + padded sh_q_yz
            {
                float* g_advz_b = g_adv_xy + b * MAC_CELLS;
                int io_base = g0_c * MAC_CELLS;
                float hdt = 0.5f * dt_c;
                for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
                    int ix = c >> 8, iy = (c >> 4) & 15, iz = c & 15;
                    int cp = mac_idx16_pad(ix, iy, iz);
                    int sw = adv_swz(c);
                    float vx0 = sh_vx[cp], vy0 = sh_vy[cp], vz0 = sh_vz[cp];
                    float vx_xp = (ix < 15) ? sh_vx[cp + PAD_X] : 0.0f;
                    float vy_yp = (iy < 15) ? sh_vy[cp + PAD_Y] : 0.0f;
                    float vz_zp = (iz < 15) ? sh_vz[cp + 1] : 0.0f;
                    float fcx_c = has_push ? g_fc_f[c] : 0.0f;
                    float fcy_c = has_push ? g_fc_f[MAC_CELLS + c] : 0.0f;
                    float fcz_c = has_push ? g_fc_f[2 * MAC_CELLS + c] : 0.0f;
                    float fcz_prev = has_push ? __shfl_up_sync(0xffffffffu, fcz_c, 1) : 0.0f;
                    if (ix >= 1) {
                        int c_xm = cp - PAD_X;
                        float uy = 0.25f * (sh_vy[c_xm] + vy0 + ((iy < 15) ? sh_vy[c_xm + PAD_Y] : 0.0f) + vy_yp);
                        float uz = 0.25f * (sh_vz[c_xm] + vz0 + ((iz < 15) ? sh_vz[c_xm + 1] : 0.0f) + vz_zp);
                        sh_adv_x[sw] = damp_v * sample_vx16(sh_vx, (float)ix - dt16 * vx0, (float)iy - dt16 * uy, (float)iz - dt16 * uz)
                                     + (has_push ? (hdt * (g_fc_f[c - 256] + fcx_c)) : 0.0f);
                    } else {
                        sh_adv_x[sw] = 0.0f;
                    }
                    if (iy >= 1) {
                        int c_ym = cp - PAD_Y;
                        float ux = 0.25f * (sh_vx[c_ym] + ((ix < 15) ? sh_vx[c_ym + PAD_X] : 0.0f) + vx0 + vx_xp);
                        float uz = 0.25f * (sh_vz[c_ym] + vz0 + ((iz < 15) ? sh_vz[c_ym + 1] : 0.0f) + vz_zp);
                        sh_adv_y[sw] = damp_v * sample_vy16(sh_vy, (float)ix - dt16 * ux, (float)iy - dt16 * vy0, (float)iz - dt16 * uz)
                                     + (has_push ? (hdt * (g_fc_f[MAC_CELLS + c - 16] + fcy_c)) : 0.0f);
                    } else {
                        sh_adv_y[sw] = 0.0f;
                    }
                    if (iz >= 1) {
                        int c_zm = cp - 1;
                        float ux = 0.25f * (sh_vx[c_zm] + ((ix < 15) ? sh_vx[c_zm + PAD_X] : 0.0f) + vx0 + vx_xp);
                        float uy = 0.25f * (sh_vy[c_zm] + ((iy < 15) ? sh_vy[c_zm + PAD_Y] : 0.0f) + vy0 + vy_yp);
                        float fzm = ((tid & 31) != 0) ? fcz_prev : (has_push ? g_fc_f[2 * MAC_CELLS + c - 1] : 0.0f);
                        g_advz_b[c] = damp_v * sample_vz16(sh_vz, (float)ix - dt16 * ux, (float)iy - dt16 * uy, (float)iz - dt16 * vz0)
                                    + (has_push ? (hdt * (fzm + fcz_c)) : 0.0f);
                    } else {
                        g_advz_b[c] = 0.0f;
                    }
                }
                for (int i = tid; i < 512; i += BLOCK_THREADS) {
                    int s = i >> 8, iy = (i >> 4) & 15, iz = i & 15;
                    int c_io = ((s == 0) ? 0 : (15 << 8)) | (i & 255);
                    signed char pid = __ldg(&io_cell_port_u[io_base + c_io]);
                    sh_q_yz[s * PAD_X + iy * PAD_Y + iz] = (pid >= 0) ? (__ldg(&io_cell_w_u[io_base + c_io]) * sh_io_q[(int)pid]) : 0.0f;
                }
            }
            __syncthreads();

            // 2b) z_fwd (0-bank-conflict swizzled reads -> PAD_Y=17 SMEM writes)
            {
                const float* g_advz_b = g_adv_xy + b * MAC_CELLS;
                for (int id = tid; id < 768; id += BLOCK_THREADS) {
                    int f = id >> 8, line = id & 255, ix = line >> 4, iy = line & 15;
                    int dst_base = ix * PAD_X + iy * PAD_Y;
                    float* dst = (f == 0) ? sh_vx : ((f == 1) ? sh_vy : sh_vz);
                    if ((f == 0 && ix == 0) || (f == 1 && iy == 0)) {
                        #pragma unroll
                        for (int t = 0; t < 16; ++t) dst[dst_base + t] = 0.0f;
                    } else {
                        float r[16];
                        if (f < 2) {
                            const float* src = (f == 0) ? sh_adv_x : sh_adv_y;
                            #pragma unroll
                            for (int t = 0; t < 16; ++t) r[t] = src[adv_swz_lz(line, t)];
                            dct2_fwd16(r);
                        } else {
                            int src_base = line << 4;
                            float4 v0 = *reinterpret_cast<const float4*>(g_advz_b + src_base);
                            float4 v1 = *reinterpret_cast<const float4*>(g_advz_b + src_base + 4);
                            float4 v2 = *reinterpret_cast<const float4*>(g_advz_b + src_base + 8);
                            float4 v3 = *reinterpret_cast<const float4*>(g_advz_b + src_base + 12);
                            r[0] = 0.0f;  r[1] = v0.y;  r[2] = v0.z;  r[3] = v0.w;
                            r[4] = v1.x;  r[5] = v1.y;  r[6] = v1.z;  r[7] = v1.w;
                            r[8] = v2.x;  r[9] = v2.y;  r[10] = v2.z; r[11] = v2.w;
                            r[12] = v3.x; r[13] = v3.y; r[14] = v3.z; r[15] = v3.w;
                            dst1_sym16(r);
                        }
                        #pragma unroll
                        for (int t = 0; t < 16; ++t) dst[dst_base + t] = r[t];
                    }
                }
                if (tid < 32) {
                    int s = tid >> 4, iy = tid & 15;
                    float* qptr = sh_q_yz + (s * PAD_X + iy * PAD_Y);
                    float r[16];
                    #pragma unroll
                    for (int t = 0; t < 16; ++t) r[t] = qptr[t];
                    dct2_fwd16(r);
                    #pragma unroll
                    for (int t = 0; t < 16; ++t) qptr[t] = r[t];
                }
            }
            __syncthreads();

            // 3) y_fwd
            for (int id = tid; id < 768; id += BLOCK_THREADS) {
                int f = id >> 8, line = id & 255, ix = line >> 4, iz = line & 15;
                float* ptr = ((f == 0) ? sh_vx : ((f == 1) ? sh_vy : sh_vz)) + (ix * PAD_X + iz);
                if ((f == 0 && ix == 0) || (f == 2 && iz == 0)) {
                    #pragma unroll
                    for (int t = 0; t < 16; ++t) ptr[t * PAD_Y] = 0.0f;
                } else {
                    float r[16];
                    #pragma unroll
                    for (int t = 0; t < 16; ++t) r[t] = ptr[t * PAD_Y];
                    if (f == 1) { r[0] = 0.0f; dst1_sym16(r); } else { dct2_fwd16(r); }
                    #pragma unroll
                    for (int t = 0; t < 16; ++t) ptr[t * PAD_Y] = r[t];
                }
            }
            if (tid < 32) {
                int s = tid >> 4, iz = tid & 15;
                float* qptr = sh_q_yz + (s * PAD_X + iz);
                float r[16];
                #pragma unroll
                for (int t = 0; t < 16; ++t) r[t] = qptr[t * PAD_Y];
                dct2_fwd16(r);
                #pragma unroll
                for (int t = 0; t < 16; ++t) qptr[t * PAD_Y] = r[t];
            }
            __syncthreads();

            // 4a) x_fwd + spectral viscosity
            #pragma unroll 1
            for (int id = tid; id < 768; id += BLOCK_THREADS) {
                int f = id >> 8, line = id & 255, ky = line >> 4, kz = line & 15;
                int yz_pad = ky * PAD_Y + kz;
                if (f == 0) {
                    float* ptr = sh_vx + yz_pad;
                    float r[16];
                    #pragma unroll
                    for (int t = 0; t < 16; ++t) r[t] = ptr[t * PAD_X];
                    r[0] = 0.0f; dst1_sym16(r);
                    float lyz = sh_lam_N[ky] + sh_lam_N[kz];
                    #pragma unroll
                    for (int m = 1; m < 16; ++m) r[m] = __fdividef(r[m], 1.0f + sh_lam_D[m - 1] + lyz);
                    #pragma unroll
                    for (int t = 0; t < 16; ++t) ptr[t * PAD_X] = r[t];
                } else if (f == 1) {
                    float* ptr = sh_vy + yz_pad;
                    if (ky == 0) {
                        #pragma unroll
                        for (int t = 0; t < 16; ++t) ptr[t * PAD_X] = 0.0f;
                    } else {
                        float r[16];
                        #pragma unroll
                        for (int t = 0; t < 16; ++t) r[t] = ptr[t * PAD_X];
                        dct2_fwd16(r); float lyz = sh_lam_D[ky - 1] + sh_lam_N[kz];
                        #pragma unroll
                        for (int m = 0; m < 16; ++m) r[m] = __fdividef(r[m], 1.0f + sh_lam_N[m] + lyz);
                        #pragma unroll
                        for (int t = 0; t < 16; ++t) ptr[t * PAD_X] = r[t];
                    }
                } else {
                    float* ptr = sh_vz + yz_pad;
                    if (kz == 0) {
                        #pragma unroll
                        for (int t = 0; t < 16; ++t) ptr[t * PAD_X] = 0.0f;
                    } else {
                        float r[16];
                        #pragma unroll
                        for (int t = 0; t < 16; ++t) r[t] = ptr[t * PAD_X];
                        dct2_fwd16(r); float lyz = sh_lam_N[ky] + sh_lam_D[kz - 1];
                        #pragma unroll
                        for (int m = 0; m < 16; ++m) r[m] = __fdividef(r[m], 1.0f + sh_lam_N[m] + lyz);
                        #pragma unroll
                        for (int t = 0; t < 16; ++t) ptr[t * PAD_X] = r[t];
                    }
                }
            }
            __syncthreads();

            // 4b) Chorin projection using global L1 LUT d_inv_lap_4096
            float inv_dt_p = need_p ? (1.0f / fmaxf(dt_c, 1e-12f)) : 0.0f;
            for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
                int m = c >> 8, line = c & 255, ky = line >> 4, kz = line & 15;
                int yz_pad = ky * PAD_Y + kz;
                int cp = m * PAD_X + yz_pad;
                float mvx = sh_vx[cp], mvy = sh_vy[cp], mvz = sh_vz[cp];
                float q_io_h = sh_col0[m] * sh_q_yz[yz_pad] + sh_col15[m] * sh_q_yz[PAD_X + yz_pad];
                float dx_vx = (m >= 1) ? sh_dx_eig[m - 1] : 0.0f;
                float dy_vy = (ky >= 1) ? sh_dx_eig[ky - 1] : 0.0f;
                float dz_vz = (kz >= 1) ? sh_dx_eig[kz - 1] : 0.0f;
                float dv = dx_vx * mvx + dy_vy * mvy + dz_vz * mvz;
                float phi_h = (q_io_h - dv) * __ldg(&d_inv_lap_4096[c]);
                sh_vx[cp] = (m == 0) ? 0.0f : (mvx + dx_vx * phi_h);
                sh_vy[cp] = (ky == 0) ? 0.0f : (mvy + dy_vy * phi_h);
                sh_vz[cp] = (kz == 0) ? 0.0f : (mvz + dz_vz * phi_h);
                if (need_p) sh_p_last[c] = phi_h * inv_dt_p;
            }
            __syncthreads();

            // 4c) x_inv
            int x_inv_limit = need_p ? 1024 : 768;
            #pragma unroll 1
            for (int id = tid; id < x_inv_limit; id += BLOCK_THREADS) {
                int f = id >> 8, line = id & 255, ky = line >> 4, kz = line & 15;
                int yz_pad = ky * PAD_Y + kz;
                if (f == 0) {
                    float* ptr = sh_vx + yz_pad;
                    float r[16];
                    #pragma unroll
                    for (int t = 0; t < 16; ++t) r[t] = ptr[t * PAD_X];
                    dst1_sym16(r);
                    #pragma unroll
                    for (int t = 0; t < 16; ++t) ptr[t * PAD_X] = r[t];
                } else if (f == 1) {
                    if (ky != 0) {
                        float* ptr = sh_vy + yz_pad;
                        float r[16];
                        #pragma unroll
                        for (int t = 0; t < 16; ++t) r[t] = ptr[t * PAD_X];
                        dct2_inv16(r);
                        #pragma unroll
                        for (int t = 0; t < 16; ++t) ptr[t * PAD_X] = r[t];
                    }
                } else if (f == 2) {
                    if (kz != 0) {
                        float* ptr = sh_vz + yz_pad;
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

            // 5) y_inv
            int yz_limit = need_p ? 1024 : 768;
            for (int id = tid; id < yz_limit; id += BLOCK_THREADS) {
                int f = id >> 8, line = id & 255, ix = line >> 4, iz = line & 15;
                if (f == 3) {
                    float* pptr = sh_p_last + ((ix << 8) | iz);
                    float r[16];
                    #pragma unroll
                    for (int t = 0; t < 16; ++t) r[t] = pptr[t << 4];
                    dct2_inv16(r);
                    #pragma unroll
                    for (int t = 0; t < 16; ++t) pptr[t << 4] = r[t];
                } else {
                    float* ptr = ((f == 0) ? sh_vx : ((f == 1) ? sh_vy : sh_vz)) + (ix * PAD_X + iz);
                    if ((f == 0 && ix == 0) || (f == 2 && iz == 0)) {
                        #pragma unroll
                        for (int t = 0; t < 16; ++t) ptr[t * PAD_Y] = 0.0f;
                    } else {
                        float r[16];
                        #pragma unroll
                        for (int t = 0; t < 16; ++t) r[t] = ptr[t * PAD_Y];
                        if (f == 1) { r[0] = 0.0f; dst1_sym16(r); r[0] = 0.0f; } else { dct2_inv16(r); }
                        #pragma unroll
                        for (int t = 0; t < 16; ++t) ptr[t * PAD_Y] = r[t];
                    }
                }
            }
            __syncthreads();

            // 6) z_inv
            for (int id = tid; id < yz_limit; id += BLOCK_THREADS) {
                int f = id >> 8, line = id & 255, ix = line >> 4, iy = line & 15;
                if (f == 3) {
                    float* pptr = sh_p_last + (line << 4);
                    float4 v0 = *reinterpret_cast<const float4*>(pptr);
                    float4 v1 = *reinterpret_cast<const float4*>(pptr + 4);
                    float4 v2 = *reinterpret_cast<const float4*>(pptr + 8);
                    float4 v3 = *reinterpret_cast<const float4*>(pptr + 12);
                    float r[16] = {
                        v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w,
                        v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w
                    };
                    dct2_inv16(r);
                    *reinterpret_cast<float4*>(pptr)      = make_float4(r[0],  r[1],  r[2],  r[3]);
                    *reinterpret_cast<float4*>(pptr + 4)  = make_float4(r[4],  r[5],  r[6],  r[7]);
                    *reinterpret_cast<float4*>(pptr + 8)  = make_float4(r[8],  r[9],  r[10], r[11]);
                    *reinterpret_cast<float4*>(pptr + 12) = make_float4(r[12], r[13], r[14], r[15]);
                } else {
                    float* ptr = ((f == 0) ? sh_vx : ((f == 1) ? sh_vy : sh_vz)) + (ix * PAD_X + iy * PAD_Y);
                    if ((f == 0 && ix == 0) || (f == 1 && iy == 0)) {
                        #pragma unroll
                        for (int t = 0; t < 16; ++t) ptr[t] = 0.0f;
                    } else {
                        float r[16];
                        #pragma unroll
                        for (int t = 0; t < 16; ++t) r[t] = ptr[t];
                        if (f == 2) { r[0] = 0.0f; dst1_sym16(r); r[0] = 0.0f; } else { dct2_inv16(r); }
                        #pragma unroll
                        for (int t = 0; t < 16; ++t) ptr[t] = r[t];
                    }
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

            // 7) Lazy G2P sampling (skip intermediate microsteps unless COLLECT_DIAG=1)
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
#endif

            // 8) Clean bipolar leaky forward + outer-tick decoupled trace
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
                    np4.x, np4.y, np4.z, np4.w, sh_aux2,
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
#if COLLECT_DIAG
                float local_mw = 0.0f;
#endif
                // 9) Hidden layer plastic update (lazy G2P directly into registers when !COLLECT_DIAG)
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
                    float vx0, vy0, vz0, vx1, vy1, vz1;
#if COLLECT_DIAG
                    vx0 = sh_vel_x[tid]; vy0 = sh_vel_y[tid]; vz0 = sh_vel_z[tid];
                    vx1 = sh_vel_x[tid + 384]; vy1 = sh_vel_y[tid + 384]; vz1 = sh_vel_z[tid + 384];
#else
                    g2p_from_f4_16(sh_vx, sh_vy, sh_vz, g2p_f4_u, g0_c, n_tis, tid, vx0, vy0, vz0);
                    g2p_from_f4_16(sh_vx, sh_vy, sh_vz, g2p_f4_u, g0_c, n_tis, tid + 384, vx1, vy1, vz1);
#endif
                    float iv0 = rsqrtf(vx0 * vx0 + vy0 * vy0 + vz0 * vz0 + 1.0f) * INV_S16;
                    float ux0 = vx0 * iv0, uy0 = vy0 * iv0, uz0 = vz0 * iv0;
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
                    float h_post = sh_h[p_dim + i];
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
                    float vx_i, vy_i, vz_i;
#if COLLECT_DIAG
                    vx_i = sh_vel_x[i]; vy_i = sh_vel_y[i]; vz_i = sh_vel_z[i];
#else
                    g2p_from_f4_16(sh_vx, sh_vy, sh_vz, g2p_f4_u, g0_c, n_tis, i, vx_i, vy_i, vz_i);
#endif
                    float iv = rsqrtf(vx_i * vx_i + vy_i * vy_i + vz_i * vz_i + 1.0f) * INV_S16;
                    float ux_s = vx_i * iv, uy_s = vy_i * iv, uz_s = vz_i * iv;
                    float bflow = sh_aux3;
                    float decay_oja = 1.0f - lam_wi * (h_post * h_post);
                    #pragma unroll
                    for (int r = 0; r < K_SYN; ++r) {
                        int off = r * n_mid + i;
                        float ehat = e_r[r] * inv_rms;
                        short4 u4 = __ldg(&syn_u4_mL[g_eb_c + off]);
                        float af = ux_s * (float)u4.x + uy_s * (float)u4.y + uz_s * (float)u4.z;
                        float drv = dl * (1.0f + bflow * af) * ehat;
                        float w_new = decay_oja * W_mL[b_eb_c + off] + eta_i * fast_tanhf(drv);
                        W_mL[b_eb_c + off] = w_new;
#if COLLECT_DIAG
                        local_mw = fmaxf(local_mw, fabsf(w_new));
#endif
                    }
                }
#endif

                if (tid < a_dim * K_SYN) {
                    int am_i = tid >> K_SHIFT, ni = n_mid + am_i;
                    float2 np2m = __ldg(&n_p2_b[b * n_tis + ni]);
                    float h_post_m = sh_h[p_dim + ni];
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
#if COLLECT_DIAG
        g_vel_x[bt] = sh_vel_x[i];
        g_vel_y[bt] = sh_vel_y[i];
        g_vel_z[bt] = sh_vel_z[i];
#else
        float vxe, vye, vze;
        g2p_from_f4_16(sh_vx, sh_vy, sh_vz, g2p_f4_u, g0_c, n_tis, i, vxe, vye, vze);
        g_vel_x[bt] = vxe;
        g_vel_y[bt] = vye;
        g_vel_z[bt] = vze;
#endif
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
#if USE_SMEM_NFORCE
    for (int i = tid; i < n_mid; i += BLOCK_THREADS) {
        g_nforce[b * n_tis + i] = make_float4(sh_nfx[i], sh_nfy[i], sh_nfz[i], 0.0f);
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
        int bg = b * MAC_CELLS + c;
        int ix = c >> 8, iy = (c >> 4) & 15, iz = c & 15;
        int cp = mac_idx16_pad(ix, iy, iz);
        g_grid_vx[bg] = sh_vx[cp];
        g_grid_vy[bg] = sh_vy[cp];
        g_grid_vz[bg] = sh_vz[cp];
    }
    if (tid == 0) {
        g_r_bar[b] = sh_r_bar;
        g_reward_sum[b] = sh_r_sum;
        g_score_sum[b] = sh_score_sum;
        g_dead_cnt[b] += (float)sh_dead_sum;
        g_act_cnt[b] += (float)sh_act_sum;
#if COLLECT_DIAG
        if (diag_acc) {
            diag_acc[b * 2 + 0] += (float)sh_acc_vx;
            diag_acc[b * 2 + 1] += (float)sh_acc_vn;
        }
        if (diag_max_w) diag_max_w[b] = sh_max_w_blk;
#endif
    }
}

extern "C" __global__ void init_v8_g4_inv_lap_4096() {
    int c = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (c >= 4096) return;
    int m = c >> 8, line = c & 255, ky = line >> 4, kz = line & 15;
    if (m == 0 && ky == 0 && kz == 0) {
        d_inv_lap_4096[0] = 0.0f;
    } else {
        d_inv_lap_4096[c] = 1.0f / (c_lam_N[m] + c_lam_N[ky] + c_lam_N[kz]);
    }
}
"""
    return defs + "\n" + helpers + "\n" + kernel


def compile_v8_g4_kernel(
    *,
    arm: str,
    plastic: bool,
    collect_diag: bool,
    frozen_fluid: bool,
    zero_fb_flow: bool,
    input_mode: str,
    fast_neural: bool = False,
    nvrtc: Any,
    nvcuda: Any,
    nvrtc_name: str,
    props: Any,
) -> tuple[Any, Any, dict[str, Any]]:
    """Compile or load cached high-speed G4 kernel for V8 Arms A/B/C with 0 B spill guard."""
    from experiments.genomic_agent import mac_ns_v8_kernel as k8

    arm_n = k8.normalize_v8_arm(arm)
    use_fast = bool(fast_neural) and (arm_n in ("b", "c")) and (not bool(collect_diag))
    if arm_n != "a" or use_fast:
        return k8.compile_v8_kernel_profile(
            arm=arm_n,
            plastic=plastic,
            collect_diag=collect_diag,
            frozen_fluid=frozen_fluid,
            zero_fb_flow=zero_fb_flow,
            input_mode=input_mode,
            fast_neural=use_fast,
            profile_tag=GPU_PROFILE,
            bt_candidates=BT_CANDIDATES,
            nvrtc=nvrtc,
            nvcuda=nvcuda,
            nvrtc_name=nvrtc_name,
            props=props,
        )

    pl = int(bool(plastic))
    dg = int(bool(collect_diag))
    fr = int(bool(frozen_fluid))
    zfb = int(bool(zero_fb_flow))
    pu = 1 if str(input_mode).strip().lower() == "pulse" else 0
    maj, min_ = int(props.major), int(props.minor)
    key = (maj, min_, pl, dg, fr, zfb, pu)
    if key in _V8_G4_KERNEL_CACHE:
        _, fn, attrs = _V8_G4_KERNEL_CACHE[key]
        return nvcuda, fn, attrs

    cuda_ver = str(torch.version.cuda or "unknown")
    cache_dir = Path(tempfile.gettempdir()) / "agi_nvrtc_cache"
    dyn_smem_bytes = compute_v8_g4_arm0_dyn_smem_bytes(frozen_fluid=bool(fr))
    max_optin = int(props.shared_memory_per_block_optin)
    fn_symbol = b"mac_v8_credit_g16_chunk"

    mod = fn = attrs = None
    for bt_try in BT_CANDIDATES:
        src_t = build_v8_g4_arm0_source(int(bt_try))
        src = (
            src_t.replace("__ARM__", "0")
            .replace("__PLASTIC__", str(pl))
            .replace("__DIAG__", str(dg))
            .replace("__FROZEN__", str(fr))
            .replace("__ZFB__", str(zfb))
            .replace("__PULSE__", str(pu))
        )
        digest = hashlib.sha256(
            f"ns_mac_v8_g4_arm0|{nvrtc_name}|{cuda_ver}|sm_{maj}{min_}|bt={bt_try}|pl={pl}|dg={dg}|fr={fr}|zfb={zfb}|pu={pu}|{src}".encode("utf-8")
        ).hexdigest()[:32]
        raw_bytes: bytes | None = None
        for ext in (".cubin", ".ptx"):
            cpath = cache_dir / f"ns_mac_v8_g4_arm0_{digest}{ext}"
            if cpath.is_file():
                raw_bytes = cpath.read_bytes()
                break

        if not raw_bytes:
            prog = ctypes.c_void_p()
            assert nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode("utf-8"), b"ns_mac_v8_g4_arm0.cu", 0, None, None) == 0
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
                assert nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode("utf-8"), b"ns_mac_v8_g4_arm0.cu", 0, None, None) == 0
                opts_p = (ctypes.c_char_p * 1)(f"--gpu-architecture=compute_{maj}{min_}".encode("utf-8"))
                if nvrtc.nvrtcCompileProgram(prog, 1, opts_p) != 0:
                    lsz = ctypes.c_size_t()
                    nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(lsz))
                    lbuf = ctypes.create_string_buffer(max(1, lsz.value))
                    nvrtc.nvrtcGetProgramLog(prog, ctypes.cast(lbuf, ctypes.c_void_p))
                    nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
                    raise RuntimeError(f"NVRTC compile failed for V8 G4 Arm A:\n{lbuf.value.decode('utf-8', errors='replace')}")
                sz = ctypes.c_size_t()
                assert nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(sz)) == 0
                buf = ctypes.create_string_buffer(sz.value)
                assert nvrtc.nvrtcGetPTX(prog, ctypes.cast(buf, ctypes.c_void_p)) == 0
                raw_bytes = buf.raw
            nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
            cache_dir.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(prefix=f".tmp_nsmv8g4_{digest}_", dir=str(cache_dir))
            with os.fdopen(fd, "wb") as f:
                f.write(raw_bytes)
            os.replace(tmp_name, cache_dir / f"ns_mac_v8_g4_arm0_{digest}{ext}")

        img = ctypes.create_string_buffer(raw_bytes, len(raw_bytes))
        mod, fn, init_fn = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
        assert nvcuda.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(img, ctypes.c_void_p)) == 0
        assert nvcuda.cuModuleGetFunction(ctypes.byref(fn), mod, fn_symbol) == 0
        assert nvcuda.cuModuleGetFunction(ctypes.byref(init_fn), mod, b"init_v8_g4_inv_lap_4096") == 0

        shm, loc, regs = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        assert nvcuda.cuFuncGetAttribute(ctypes.byref(shm), 1, fn) == 0
        assert nvcuda.cuFuncGetAttribute(ctypes.byref(loc), 3, fn) == 0
        assert nvcuda.cuFuncGetAttribute(ctypes.byref(regs), 4, fn) == 0
        assert nvcuda.cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, dyn_smem_bytes) == 0
        assert nvcuda.cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100) == 0
        blks_sm = ctypes.c_int()
        assert nvcuda.cuOccupancyMaxActiveBlocksPerMultiprocessor(
            ctypes.byref(blks_sm), fn, int(bt_try), ctypes.c_size_t(dyn_smem_bytes)
        ) == 0

        total_shm = int(shm.value) + dyn_smem_bytes
        attrs = {
            "profile": GPU_PROFILE,
            "arm": "a",
            "fast_neural": False,
            "reg_mid": int(int(bt_try) == 384),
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
            rc_i = nvcuda.cuLaunchKernel(init_fn, 16, 1, 1, 256, 1, 1, 0, None, None, None)
            assert rc_i == 0, f"init_v8_g4_inv_lap_4096 failed: rc={rc_i}"
            break

    assert mod is not None and fn is not None and attrs is not None
    assert attrs["shared_bytes"] <= max_optin, f"V8 G4 total smem {attrs['shared_bytes']} > optin {max_optin}: {attrs}"
    assert attrs["local_spill_bytes"] == 0, f"Register spill in V8 G4 Arm A (pl={pl}, fr={fr}): {attrs}"
    assert attrs["active_blks_per_sm"] >= 1, f"Zero active blocks/SM in V8 G4 Arm A: {attrs}"
    _V8_G4_KERNEL_CACHE[key] = (mod, fn, attrs)
    return nvcuda, fn, attrs
