"""RTX 4060 Ti (`sm_89`) optimized NVRTC CUDA kernel & profile backend for V7 MAC-NS.

Shared zero-drift physics optimizations (bit-identical math, pure FP32):
  1. Exact 2-slice `(ix=0, 15)` 2D `q_io` spectral projection (`c_dct2_col0/15`), cutting
     internal `f==3` (`p_grid`) transforms, loads, and stores inside the microstep loop;
     `p_grid` is reconstructed only on the final microstep of each chunk (`need_p`).
  2. Bank-conflict-free shared-memory layout (`PAD_X = 272`, `PAD_FIELD = 4356`) preserving
     16-byte `float4` alignment while eliminating 3-way `x_fwd/x_inv` and 2-way `y_fwd/y_inv` collisions.
  3. On-chip `sh_adv_x` / `sh_adv_y` intermediates (eliminating 2/3 of `g_adv_xy` DRAM traffic)
     and 768-line (3-field) spectral loops for `z_fwd`, `y_fwd`, `y_inv`, `z_inv`.

Hardware tuning (`sm_89`, 34 SMs / Windows WDDM):
  - Preferred block sizes `(512, 384, 256)` to align `768`-neuron/spectral loops (`2x384` / `3x256`).
  - Windows TDR-safe adaptive chunking helper `suggest_sm89_chunk_trials`.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
import torch

from experiments.genomic_agent import mac_ns_v2_abc as v2
from experiments.genomic_agent import mac_ns_v6_grid16 as g16

MAC_N: int = 16
MAC_CELLS: int = 4096
N_MID: int = 768
K_SYN: int = 8
MAX_P: int = 16
MAX_A: int = 4
N_TIS: int = N_MID + MAX_A
N_SRC: int = MAX_P + N_TIS

PAD_X: int = 272
PAD_FIELD: int = 4356

CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: int = 8
CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT: int = 9


def suggest_sm89_chunk_trials(max_d_ticks: int, *, total_ticks: int = 3600) -> int:
    """Choose Windows WDDM TDR-safe chunk size on RTX 4060 Ti."""
    d_m = max(1, int(max_d_ticks))
    if d_m <= 16:
        return min(int(total_ticks), 24)
    if d_m <= 48:
        return min(int(total_ticks), 12)
    return min(int(total_ticks), 10)


def compute_opt_v7_dyn_smem_bytes(*, frozen_fluid: bool) -> int:
    """Dynamic SMEM bytes for padded 3-component velocity + on-chip advection / q_yz buffers."""
    if frozen_fluid:
        return (3 * PAD_FIELD + MAC_CELLS + 4 * N_TIS) * 4
    return (3 * PAD_FIELD + 2 * MAC_CELLS + 512) * 4


def build_optimized_v7_g16_source(block_threads: int = 384) -> str:
    """Build bank-free 2-slice optimized V7 CUDA source (exact pure-FP32 math)."""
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
            g16._format_c_2d(g16._SPEC16_NP["dct2_odd16"], "c_dct2_odd16"),
            g16._format_c_2d(g16._SPEC16_NP["dct2_odd16_t"], "c_dct2_odd16_t"),
            g16._format_c_2d(g16._SPEC16_NP["dst1_odd16"], "c_dst1_odd16"),
        ]
    )
    defs = f"""
#define PLASTIC __PLASTIC__
#define COLLECT_DIAG __DIAG__
#define FROZEN_FLUID __FROZEN__
#define INPUT_PULSE __PULSE__
#define USE_LEAKY_MEM __LEAKY__
#define PER_NEURON_PARAMS __PER_NEURON__
#define BLOCK_THREADS {int(block_threads)}
#define NUM_WARPS (BLOCK_THREADS >> 5)
#define MIN_BLKS 1
#define K_SYN 8
#define K_SHIFT 3
#define K_MASK 7
#define K_RED_INIT 4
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
    helpers = r"""
__device__ __forceinline__ float fast_tanhf(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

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

__device__ __forceinline__ float step_neural_mid_v7(
    int b, int i, int n_mid, int n_tis, int g_ebase, int b_ebase,
    float vx_o, float vy_o, float vz_o,
    float a_act, float c_f, float lam_e,
#if USE_LEAKY_MEM
    float om_lu, float* sh_u,
#endif
    const float* sh_h,
    const short4* __restrict__ syn_u4_mL,
    const float* __restrict__ W_mL,
    float* __restrict__ e_mL,
    float4* __restrict__ g_nforce
) {
    float v_dot_x = vx_o * INV_S16, v_dot_y = vy_o * INV_S16, v_dot_z = vz_o * INV_S16;
    float z_i = 0.0f;
#if !FROZEN_FLUID
    float jx = 0.0f, jy = 0.0f, jz = 0.0f;
#endif
#if PLASTIC
    float gh_r[K_SYN];
#endif
    #pragma unroll
    for (int r = 0; r < K_SYN; ++r) {
        int off = r * n_mid + i;
        short4 u4 = __ldg(&syn_u4_mL[g_ebase + off]);
        float g_r = fmaxf(0.0f, v_dot_x * (float)u4.x + v_dot_y * (float)u4.y + v_dot_z * (float)u4.z);
        float gh = g_r * sh_h[(int)u4.w];
#if PLASTIC
        gh_r[r] = gh;
#endif
        float m_r = W_mL[b_ebase + off] * gh;
        z_i += m_r;
#if !FROZEN_FLUID
        jx += m_r * (float)u4.x;
        jy += m_r * (float)u4.y;
        jz += m_r * (float)u4.z;
#endif
    }
#if USE_LEAKY_MEM
    float u_i = om_lu * sh_u[i] + z_i;
    sh_u[i] = u_i;
    float hp_i = fmaxf(0.0f, fast_tanhf(a_act * u_i));
#else
    float hp_i = fmaxf(0.0f, fast_tanhf(a_act * z_i));
#endif
#if PLASTIC
    float om_le = 1.0f - lam_e, le_h = lam_e * hp_i;
    #pragma unroll
    for (int r = 0; r < K_SYN; ++r) {
        int bi = b_ebase + r * n_mid + i;
        e_mL[bi] = om_le * e_mL[bi] + le_h * gh_r[r];
    }
#endif
#if !FROZEN_FLUID
    float fx_n = 0.0f, fy_n = 0.0f, fz_n = 0.0f;
    if (hp_i > 0.0f && c_f != 0.0f) {
        float jx_s = jx * INV_S16, jy_s = jy * INV_S16, jz_s = jz * INV_S16;
        float jn = sqrtf(jx_s * jx_s + jy_s * jy_s + jz_s * jz_s);
        if (jn > 0.0f) {
            float fs = (c_f * hp_i) / (jn + 1e-8f);
            fx_n = jx_s * fs; fy_n = jy_s * fs; fz_n = jz_s * fs;
        }
    }
    g_nforce[b * n_tis + i] = make_float4(fx_n, fy_n, fz_n, 0.0f);
#endif
    return hp_i;
}

#if PLASTIC
__device__ __forceinline__ void plastic_update_mid_v7(
    int i, int n_mid, int b_ebase,
    float eta_dl, float om_lw,
    float* __restrict__ W_mL, const float* __restrict__ e_mL
#if COLLECT_DIAG
    , float &local_mw
#endif
) {
    #pragma unroll
    for (int r = 0; r < K_SYN; ++r) {
        int bi = b_ebase + r * n_mid + i;
        float w_new = om_lw * W_mL[bi] + eta_dl * e_mL[bi];
        W_mL[bi] = w_new;
#if COLLECT_DIAG
        local_mw = fmaxf(local_mw, fabsf(w_new));
#endif
    }
}
#endif
"""
    kernel = r"""
extern "C" __global__ void __launch_bounds__(BLOCK_THREADS, MIN_BLKS) mac_v7_pure_g16_chunk(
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
    float* __restrict__ W_mL,
    float* __restrict__ e_mL,
    const short4* __restrict__ syn_u4_aL,
    float* __restrict__ W_aL,
    float* __restrict__ e_aL,
    const float* __restrict__ a_act_b,
    const float* __restrict__ c_f_b,
    const float* __restrict__ dt_b,
    const float* __restrict__ mu_visc_b,
    const float* __restrict__ nu_b,
    const float* __restrict__ c_io_s_pos_b,
    const float* __restrict__ c_io_s_neg_b,
    const float* __restrict__ c_io_m_b,
    const float* __restrict__ eta_w_b,
    const float* __restrict__ lam_e_b,
    const float* __restrict__ lam_r_b,
    const float* __restrict__ lam_w_b,
    const float* __restrict__ lam_u_b,
    float* __restrict__ g_h,
    float* __restrict__ g_u,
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
#if USE_LEAKY_MEM
    __shared__ float sh_u[MAX_TIS];
    __shared__ float sh_om_lu;
#endif
    __shared__ float sh_io_q[MAX_P + MAX_A];
    __shared__ float sh_mz[MAX_A];
    __shared__ float sh_mw[MAX_A * K_SYN];
#if PLASTIC
    __shared__ float sh_me[MAX_A * K_SYN];
#endif

    __shared__ float sh_a_act, sh_c_f, sh_dt, sh_mu_visc, sh_nu, sh_cio_sp, sh_cio_sn, sh_cio_m;
    __shared__ float sh_eta_w, sh_lam_e, sh_lam_r, sh_lam_w;
    __shared__ float sh_r_bar, sh_delta, sh_r_sum, sh_score_sum;
    __shared__ int sh_dead_sum, sh_act_sum, sh_g, sh_g_ebase, sh_b_ebase, sh_ww, sh_dticks, sh_has_push;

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
        sh_a_act = a_act_b[b];
        float cf = c_f_b[b];
        sh_c_f = cf;
        sh_has_push = (cf != 0.0f) ? 1 : 0;
        sh_dt = dt_b[b];
        sh_mu_visc = mu_visc_b[b];
        sh_nu = nu_b[b];
        sh_cio_sp = c_io_s_pos_b[b];
        sh_cio_sn = c_io_s_neg_b[b];
        sh_cio_m = c_io_m_b[b];
        sh_eta_w = eta_w_b[b];
        sh_lam_e = lam_e_b[b];
        sh_lam_r = lam_r_b[b];
        sh_lam_w = lam_w_b[b];
#if USE_LEAKY_MEM
        sh_om_lu = 1.0f - lam_u_b[b];
#endif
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
        sh_h[p_dim + i] = g_h[bt];
#if USE_LEAKY_MEM
        sh_u[i] = g_u[bt];
#endif
        if (i >= n_mid) {
            int am = i - n_mid;
            sh_mz[am] = g_z_mot[b * a_dim + am];
        }
    }
    __syncthreads();
    if (tid < a_dim) {
        sh_io_q[p_dim + tid] = sh_cio_m * sh_h[p_dim + n_mid + tid];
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
    float dt_c = sh_dt, mv_dt = sh_mu_visc * dt_c, damp_v = __expf(-(sh_nu * dt_c)), dt16 = dt_c * 16.0f;
    float inv_dt_p = 1.0f / fmaxf(dt_c, 1e-12f);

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
            // 1) Zero-atomic Mid P2G CSR
            if (has_push) {
                float4* g_fc_b = g_fc + b * MAC_CELLS;
                int off_base = g0_c * (MAC_CELLS + 1);
                int csr_base = g0_c * 6144;
                for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
                    int e0 = (int)__ldg(&p2g_csr_off_u[off_base + c]);
                    int e1 = (int)__ldg(&p2g_csr_off_u[off_base + c + 1]);
                    float sx = 0.0f, sy = 0.0f, sz = 0.0f;
                    for (int e = e0; e < e1; ++e) {
                        int nid = (int)__ldg(&p2g_csr_n_u[csr_base + e]);
                        float w = __ldg(&p2g_csr_w_u[csr_base + e]);
                        float4 nf = g_nforce[b * n_tis + nid];
                        sx += w * nf.x; sy += w * nf.y; sz += w * nf.z;
                    }
                    g_fc_b[c] = make_float4(sx, sy, sz, 0.0f);
                }
            }
            __syncthreads();

            // 2) Step B (adv + damp + mid push) into on-chip sh_adv_x/y + L1-hot adv_z, + 2-slice q_io
            {
                const float4* g_fc_b = g_fc + b * MAC_CELLS;
                float* g_advz_b = g_adv_xy + (b * 2) * MAC_CELLS;
                int io_base = g0_c * MAC_CELLS;
                for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
                    int ix = c >> 8, iy = (c >> 4) & 15, iz = c & 15;
                    float4 fc_c = has_push ? g_fc_b[c] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    sh_adv_x[c] = (ix >= 1) ? step_b16_vx(ix, iy, iz, damp_v, dt_c, dt16, has_push, sh_vx, sh_vy, sh_vz, g_fc_b, fc_c) : 0.0f;
                    sh_adv_y[c] = (iy >= 1) ? step_b16_vy(ix, iy, iz, damp_v, dt_c, dt16, has_push, sh_vx, sh_vy, sh_vz, g_fc_b, fc_c) : 0.0f;
                    g_advz_b[c] = (iz >= 1) ? step_b16_vz(ix, iy, iz, damp_v, dt_c, dt16, has_push, sh_vx, sh_vy, sh_vz, g_fc_b, fc_c) : 0.0f;
                }
                for (int i = tid; i < 512; i += BLOCK_THREADS) {
                    int c_io = ((i < 256) ? 0 : (15 << 8)) | (i & 255);
                    signed char pid = __ldg(&io_cell_port_u[io_base + c_io]);
                    sh_q_yz[i] = (pid >= 0) ? (__ldg(&io_cell_w_u[io_base + c_io]) * sh_io_q[(int)pid]) : 0.0f;
                }
            }
            __syncthreads();

            // 2b) z_fwd on 3 velocity fields (bank-free dst) + 2-slice q_yz z_fwd
            {
                const float* g_advz_b = g_adv_xy + (b * 2) * MAC_CELLS;
                for (int id = tid; id < 768; id += BLOCK_THREADS) {
                    int f = id >> 8, line = id & 255, ix = line >> 4, iy = line & 15;
                    int src_base = line << 4;
                    int dst_base = ix * PAD_X + (iy << 4);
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

            // 3) y_fwd on 3 padded velocity fields + 2-slice q_yz y_fwd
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

            // 4) Fused x_fwd + exact viscosity + 2-slice q_io Chorin projection + x_inv (p only if need_p)
            #pragma unroll 1
            for (int id = tid; id < 1024; id += BLOCK_THREADS) {
                int line = id >> 2, f = id & 3, ky = line >> 4, kz = line & 15;
                float r[16];
                float* ptr = nullptr;
                if (f < 3) {
                    ptr = ((f == 0) ? sh_vx : ((f == 1) ? sh_vy : sh_vz)) + line;
                    #pragma unroll
                    for (int t = 0; t < 16; ++t) r[t] = ptr[t * PAD_X];
                }
                if (f == 0) {
                    r[0] = 0.0f; dst1_sym16(r);
                    float lyz = c_lam_N[ky] + c_lam_N[kz];
                    #pragma unroll
                    for (int m = 1; m < 16; ++m) r[m] = __fdividef(r[m], 1.0f + mv_dt * (c_lam_D[m - 1] + lyz));
                } else if (f == 1) {
                    if (ky == 0) {
                        #pragma unroll
                        for (int m = 0; m < 16; ++m) r[m] = 0.0f;
                    } else {
                        dct2_fwd16(r); float lyz = c_lam_D[ky - 1] + c_lam_N[kz];
                        #pragma unroll
                        for (int m = 0; m < 16; ++m) r[m] = __fdividef(r[m], 1.0f + mv_dt * (c_lam_N[m] + lyz));
                    }
                } else if (f == 2) {
                    if (kz == 0) {
                        #pragma unroll
                        for (int m = 0; m < 16; ++m) r[m] = 0.0f;
                    } else {
                        dct2_fwd16(r); float lyz = c_lam_N[ky] + c_lam_D[kz - 1];
                        #pragma unroll
                        for (int m = 0; m < 16; ++m) r[m] = __fdividef(r[m], 1.0f + mv_dt * (c_lam_N[m] + lyz));
                    }
                } else {
                    float q0 = sh_q_yz[line], q15 = sh_q_yz[256 + line];
                    #pragma unroll
                    for (int m = 0; m < 16; ++m) r[m] = c_dct2_col0[m] * q0 + c_dct2_col15[m] * q15;
                }

                int lane4_base = tid & 28;
                float lnyz = c_lam_N[ky] + c_lam_N[kz];
                float dy_vy = (ky >= 1) ? c_dx_eig[ky - 1] : 0.0f;
                float dz_vz = (kz >= 1) ? c_dx_eig[kz - 1] : 0.0f;
                #pragma unroll
                for (int m = 0; m < 16; ++m) {
                    float mvx = __shfl_sync(0xffffffffu, r[m], lane4_base | 0);
                    float mvy = __shfl_sync(0xffffffffu, r[m], lane4_base | 1);
                    float mvz = __shfl_sync(0xffffffffu, r[m], lane4_base | 2);
                    float q_io_h = __shfl_sync(0xffffffffu, r[m], lane4_base | 3);
                    float dx_vx = (m >= 1) ? c_dx_eig[m - 1] : 0.0f;
                    float dv = dx_vx * mvx + dy_vy * mvy + dz_vz * mvz;
                    float phi_h = 0.0f;
                    if (!(m == 0 && line == 0)) {
                        float lam = c_lam_N[m] + lnyz;
                        phi_h = __fdividef(q_io_h - dv, lam);
                    }
                    if (f == 0)      r[m] = (m == 0) ? 0.0f : (r[m] + dx_vx * phi_h);
                    else if (f == 1) r[m] = (ky == 0) ? 0.0f : (r[m] + dy_vy * phi_h);
                    else if (f == 2) r[m] = (kz == 0) ? 0.0f : (r[m] + dz_vz * phi_h);
                    else if (need_p) r[m] = phi_h * inv_dt_p;
                }
                if (f < 3) {
                    if (f == 0) dst1_sym16(r);
                    else if (f == 1) { if (ky != 0) dct2_inv16(r); }
                    else { if (kz != 0) dct2_inv16(r); }
                    #pragma unroll
                    for (int t = 0; t < 16; ++t) ptr[t * PAD_X] = r[t];
                } else if (need_p) {
                    dct2_inv16(r);
                    float* pptr = sh_p_last + line;
                    #pragma unroll
                    for (int t = 0; t < 16; ++t) pptr[t << 8] = r[t];
                }
            }
            __syncthreads();

            // 5) y_inv (768 lines, 1024 only on need_p)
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

            // 6) z_inv (768 lines, 1024 only on need_p)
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
#endif

            // 7) G2P sampling (sh_adv_y holds sh_vel_* + sh_hp_next in !FROZEN_FLUID)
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

            // 8) Neural step (mid + motor): zero-bias max(0, tanh(a_act * u_or_z)) & max(0, v . u) dot weighting
            #pragma unroll 1
            for (int i = tid; i < n_mid; i += BLOCK_THREADS) {
#if PER_NEURON_PARAMS
                float4 np4 = __ldg(&n_p4_b[b * n_tis + i]);
                sh_hp_next[i] = step_neural_mid_v7(
                    b, i, n_mid, n_tis, g_eb_c, b_eb_c,
                    sh_vel_x[i], sh_vel_y[i], sh_vel_z[i],
                    np4.x, np4.y, np4.w,
#if USE_LEAKY_MEM
                    np4.z, sh_u,
#endif
                    sh_h, syn_u4_mL, W_mL, e_mL, g_nforce
                );
#else
                sh_hp_next[i] = step_neural_mid_v7(
                    b, i, n_mid, n_tis, g_eb_c, b_eb_c,
                    sh_vel_x[i], sh_vel_y[i], sh_vel_z[i],
                    sh_a_act, sh_c_f, sh_lam_e,
#if USE_LEAKY_MEM
                    sh_om_lu, sh_u,
#endif
                    sh_h, syn_u4_mL, W_mL, e_mL, g_nforce
                );
#endif
            }
            if (tid < a_dim * K_SYN) {
                int am_i = tid >> K_SHIFT, l8 = tid & K_MASK, ni = n_mid + am_i;
#if PER_NEURON_PARAMS
                float4 np4m = __ldg(&n_p4_b[b * n_tis + ni]);
                float a_act_m = np4m.x, lam_e_m = np4m.w;
#if USE_LEAKY_MEM
                float om_lu_m = np4m.z;
#endif
#else
                float a_act_m = sh_a_act, lam_e_m = sh_lam_e;
#if USE_LEAKY_MEM
                float om_lu_m = sh_om_lu;
#endif
#endif
#if USE_LEAKY_MEM
                float u_prev = sh_u[ni];
#endif
                float vdx = sh_vel_x[ni] * INV_S16, vdy = sh_vel_y[ni] * INV_S16, vdz = sh_vel_z[ni] * INV_S16;
                short4 u4 = __ldg(&syn_u4_aL[g0_c * (a_dim * K_SYN) + tid]);
                float g_r = fmaxf(0.0f, vdx * (float)u4.x + vdy * (float)u4.y + vdz * (float)u4.z);
                float gh = g_r * sh_h[(int)u4.w];
                float zm = sh_mw[tid] * gh;
                #pragma unroll
                for (int ow = K_RED_INIT; ow > 0; ow >>= 1) zm += __shfl_xor_sync(0xffffffffu, zm, ow);
#if USE_LEAKY_MEM
                float u_m = om_lu_m * u_prev + zm;
                float hpm = fmaxf(0.0f, fast_tanhf(a_act_m * u_m));
                __syncwarp(0xffffffffu);
                if (l8 == 0) {
                    sh_u[ni] = u_m;
                    sh_mz[am_i] = u_m;
                    sh_hp_next[ni] = hpm;
                    sh_io_q[p_dim + am_i] = sh_cio_m * hpm;
                }
#else
                float hpm = fmaxf(0.0f, fast_tanhf(a_act_m * zm));
                if (l8 == 0) {
                    sh_mz[am_i] = zm;
                    sh_hp_next[ni] = hpm;
                    sh_io_q[p_dim + am_i] = sh_cio_m * hpm;
                }
#endif
#if PLASTIC
                sh_me[tid] = (1.0f - lam_e_m) * sh_me[tid] + lam_e_m * hpm * gh;
#endif
            }
            __syncthreads();

            for (int i = tid; i < n_tis; i += BLOCK_THREADS) sh_h[p_dim + i] = sh_hp_next[i];

            if (tau == sh_dticks - 1 && tid == 0) {
                int ww = sh_ww, rdy = (int)rdy_unit[k * b_unit + ww];
                int best_a = 0; float best_v = sh_mz[0];
                int tie_cnt = 1;
                int pos_cnt = (best_v > 0.0f) ? 1 : 0;
                for (int a = 1; a < a_dim; ++a) {
                    float val = sh_mz[a];
                    if (val > 0.0f) ++pos_cnt;
                    if (val > best_v) { best_v = val; best_a = a; tie_cnt = 1; }
                    else if (val == best_v) { ++tie_cnt; }
                }
                int hit = (rdy && (best_v > 0.0f) && (tie_cnt == 1) && (best_a == tgt_unit[k * b_unit + ww])) ? 1 : 0;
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

#if PLASTIC
            if (tau == sh_dticks - 1) {
                float dl = sh_delta;
                if (dl != 0.0f) {
#if !PER_NEURON_PARAMS
                    float eta_dl = sh_eta_w * dl, om_lw = 1.0f - sh_lam_w;
#endif
#if COLLECT_DIAG
                    float local_mw = 0.0f;
#endif
                    #pragma unroll 1
                    for (int i = tid; i < n_mid; i += BLOCK_THREADS) {
#if PER_NEURON_PARAMS
                        float2 np2 = __ldg(&n_p2_b[b * n_tis + i]);
                        float eta_dl_i = np2.x * dl, om_lw_i = np2.y;
#else
                        float eta_dl_i = eta_dl, om_lw_i = om_lw;
#endif
                        plastic_update_mid_v7(
                            i, n_mid, b_eb_c, eta_dl_i, om_lw_i, W_mL, e_mL
#if COLLECT_DIAG
                            , local_mw
#endif
                        );
                    }
                    if (tid < a_dim * K_SYN) {
#if PER_NEURON_PARAMS
                        float2 np2m = __ldg(&n_p2_b[b * n_tis + n_mid + (tid >> K_SHIFT)]);
                        float w_new = np2m.y * sh_mw[tid] + (np2m.x * dl) * sh_me[tid];
#else
                        float w_new = om_lw * sh_mw[tid] + eta_dl * sh_me[tid];
#endif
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
                __syncthreads();
            }
#endif
        }
    }

    for (int i = tid; i < n_tis; i += BLOCK_THREADS) {
        int bt = b * n_tis + i;
        g_h[bt] = sh_h[p_dim + i];
#if USE_LEAKY_MEM
        g_u[bt] = sh_u[i];
#endif
        g_p[bt] = sample_p_from_pos16(sh_p_last, pos_src_u, g0_c, n_src, p_dim, i);
        g_vel_x[bt] = sh_vel_x[i];
        g_vel_y[bt] = sh_vel_y[i];
        g_vel_z[bt] = sh_vel_z[i];
        if (i >= n_mid) g_z_mot[b * a_dim + (i - n_mid)] = sh_mz[i - n_mid];
    }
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
        g_grid_p[bg] = sh_p_last[c];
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


def compile_v7_opt_kernel(
    *,
    profile_tag: str = "sm89",
    bt_candidates: tuple[int, ...] = (384, 256, 512),
    extra_nvrtc_opts: tuple[str, ...] = (),
    plastic: bool,
    collect_diag: bool,
    frozen_fluid: bool,
    input_mode: str,
    mem_mode: str,
    per_neuron_params: bool = False,
    nvrtc: Any,
    nvcuda: Any,
    nvrtc_name: str,
    props: Any,
) -> tuple[Any, Any, dict[str, Any]]:
    """Compile optimized V7 kernel (with atomic disk caching and 0 B spill guard)."""
    maj, min_ = int(props.major), int(props.minor)
    pl, dg, fr = int(bool(plastic)), int(bool(collect_diag)), int(bool(frozen_fluid))
    pu = 1 if input_mode == "pulse" else 0
    lk = 1 if mem_mode == "leaky" else 0
    pn = 1 if per_neuron_params else 0

    cuda_ver = str(torch.version.cuda or "unknown")
    cache_dir = Path(tempfile.gettempdir()) / "agi_nvrtc_cache"
    dyn_smem_bytes = compute_opt_v7_dyn_smem_bytes(frozen_fluid=frozen_fluid)
    max_optin = int(props.shared_memory_per_block_optin)

    mod = fn = attrs = None
    for bt_try in bt_candidates:
        src_t = build_optimized_v7_g16_source(int(bt_try))
        src = (
            src_t.replace("__PLASTIC__", str(pl))
            .replace("__DIAG__", str(dg))
            .replace("__FROZEN__", str(fr))
            .replace("__PULSE__", str(pu))
            .replace("__LEAKY__", str(lk))
            .replace("__PER_NEURON__", str(pn))
        )
        opts_tag = ",".join(extra_nvrtc_opts)
        digest = hashlib.sha256(
            f"ns_mac_v7_{profile_tag}|{nvrtc_name}|{cuda_ver}|sm_{maj}{min_}|opts={opts_tag}|bt={bt_try}|pl={pl}|dg={dg}|fr={fr}|pu={pu}|lk={lk}|pn={pn}|{src}".encode("utf-8")
        ).hexdigest()[:32]
        raw_bytes: bytes | None = None
        for ext in (".cubin", ".ptx"):
            cpath = cache_dir / f"ns_mac_v7_{profile_tag}_{digest}{ext}"
            if cpath.is_file():
                raw_bytes = cpath.read_bytes()
                break

        if not raw_bytes:
            prog = ctypes.c_void_p()
            assert nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode("utf-8"), b"ns_mac_v7_opt.cu", 0, None, None) == 0
            opts_list = [f"--gpu-architecture=sm_{maj}{min_}".encode("utf-8"), *(o.encode("utf-8") for o in extra_nvrtc_opts)]
            opts = (ctypes.c_char_p * len(opts_list))(*opts_list)
            ext = ".cubin"
            if nvrtc.nvrtcCompileProgram(prog, len(opts_list), opts) == 0:
                sz = ctypes.c_size_t()
                if nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(sz)) == 0 and sz.value > 0:
                    buf = ctypes.create_string_buffer(sz.value)
                    assert nvrtc.nvrtcGetCUBIN(prog, ctypes.cast(buf, ctypes.c_void_p)) == 0
                    raw_bytes = buf.raw
            if not raw_bytes:
                nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
                assert nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode("utf-8"), b"ns_mac_v7_opt.cu", 0, None, None) == 0
                opts_p_list = [f"--gpu-architecture=compute_{maj}{min_}".encode("utf-8"), *(o.encode("utf-8") for o in extra_nvrtc_opts)]
                opts_p = (ctypes.c_char_p * len(opts_p_list))(*opts_p_list)
                if nvrtc.nvrtcCompileProgram(prog, len(opts_p_list), opts_p) != 0:
                    lsz = ctypes.c_size_t()
                    nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(lsz))
                    lbuf = ctypes.create_string_buffer(max(1, lsz.value))
                    nvrtc.nvrtcGetProgramLog(prog, ctypes.cast(lbuf, ctypes.c_void_p))
                    nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
                    raise RuntimeError(f"NVRTC compile failed for V7 {profile_tag}:\n{lbuf.value.decode('utf-8', errors='replace')}")
                sz = ctypes.c_size_t()
                assert nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(sz)) == 0
                buf = ctypes.create_string_buffer(sz.value)
                assert nvrtc.nvrtcGetPTX(prog, ctypes.cast(buf, ctypes.c_void_p)) == 0
                raw_bytes = buf.raw
                ext = ".ptx"
            nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
            cache_dir.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(prefix=f".tmp_nsmv7_{profile_tag}_{digest}_", dir=str(cache_dir))
            with os.fdopen(fd, "wb") as f:
                f.write(raw_bytes)
            os.replace(tmp_name, cache_dir / f"ns_mac_v7_{profile_tag}_{digest}{ext}")

        img = ctypes.create_string_buffer(raw_bytes, len(raw_bytes))
        mod, fn = ctypes.c_void_p(), ctypes.c_void_p()
        assert nvcuda.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(img, ctypes.c_void_p)) == 0
        assert nvcuda.cuModuleGetFunction(ctypes.byref(fn), mod, b"mac_v7_pure_g16_chunk") == 0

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
            "profile": profile_tag,
            "static_shm_bytes": int(shm.value),
            "dyn_smem_bytes": int(dyn_smem_bytes),
            "shared_bytes": int(total_shm),
            "local_spill_bytes": int(loc.value),
            "num_regs": int(regs.value),
            "block_threads": int(bt_try),
            "active_blks_per_sm": int(blks_sm.value),
            "input_mode": input_mode,
            "mem_mode": mem_mode,
            "per_neuron_params": bool(per_neuron_params),
        }
        if total_shm <= max_optin and attrs["local_spill_bytes"] == 0 and attrs["active_blks_per_sm"] >= 1:
            break

    assert mod is not None and fn is not None and attrs is not None
    assert attrs["shared_bytes"] <= max_optin, f"V7 {profile_tag} total smem {attrs['shared_bytes']} > optin {max_optin}: {attrs}"
    assert attrs["local_spill_bytes"] == 0, f"Register spill in V7 {profile_tag} (pl={pl}, dg={dg}, fr={fr}): {attrs}"
    assert attrs["active_blks_per_sm"] >= 1, f"Zero active blocks/SM in V7 {profile_tag}: {attrs}"
    return mod, fn, attrs


def build_v7_sm89_kernel(
    *,
    plastic: bool,
    collect_diag: bool,
    frozen_fluid: bool,
    input_mode: str,
    mem_mode: str,
    per_neuron_params: bool = False,
    nvrtc: Any,
    nvcuda: Any,
    nvrtc_name: str,
    props: Any,
    bt_candidates: tuple[int, ...] = (512, 384, 256),
) -> tuple[Any, Any, dict[str, Any]]:
    """Compile RTX 4060 Ti (`sm_89`) tuned V7 NVRTC kernel."""
    return compile_v7_opt_kernel(
        profile_tag="sm89",
        bt_candidates=bt_candidates,
        extra_nvrtc_opts=(),
        plastic=plastic,
        collect_diag=collect_diag,
        frozen_fluid=frozen_fluid,
        input_mode=input_mode,
        mem_mode=mem_mode,
        per_neuron_params=per_neuron_params,
        nvrtc=nvrtc,
        nvcuda=nvcuda,
        nvrtc_name=nvrtc_name,
        props=props,
    )
