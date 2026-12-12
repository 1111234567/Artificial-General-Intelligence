"""Hardware-tuned pure-FP32 NVRTC CUDA kernel backend for V9 MAC-NS (`mac_ns_v9_outgoing`).

Architecture (strictly 51D V7 MultiNuclei base, zero unapproved creep):
  - Pure local Euclidean 8-NN outgoing graph (`N_SEND=784`, `N_TIS=770` receivers,
    `N_SRC=786`, `K_SYN=8`, `A_PORTS=2` symmetric motor outputs on `x=1`).
  - Zero fluid gating in neural forward: outgoing `atomicAdd` scatter into on-chip `sh_z`,
    zero-bias bipolar membrane update `u^+ = (1 - lam_u)*u + z`, `h^+ = tanhf(a_act * u^+)` (exact IEEE FP32).
  - Exact 16^3 Chorin incompressible MAC-NS projection with radix-2 16-pt DCT/DST butterflies,
    `d_inv_lap_4096[4096]` global L1 inverse-Laplacian LUT (`init_v9_inv_lap_4096`), 2-slice `(ix=0, 15)` `q_io`,
    0-bank-conflict SMEM (`PAD_Y=17, PAD_X=272, PAD_FIELD=4352` + 32-bank XOR-swizzled `sh_adv_x/y`),
    and `__match_any_sync` warp-aggregated SMEM P2G (`dup_thresh=4`) + `float4` clearing reusing dead
    velocity SMEM after advection (eliminating CSR P2G and `g_fc` global DRAM completely).
  - On-chip weight & trace residency: `REG_MID_OUT` keeps all `768` middle neurons' outgoing
    weights, traces, destinations, and membrane state in registers (`bt=384`, 2 senders/thread,
    `0 B` spill) and sensory outgoing edges in SMEM, eliminating DRAM `W_out`/`e_out` traffic.
  - Lazy G2P velocity sampling: skipped completely inside intermediate microsteps when `!COLLECT_DIAG`,
    computed directly into registers at committing RPE updates (`tau == D - 1 && delta != 0`) and exit.
  - Fluid participates exclusively in outgoing local plasticity (`g_flow = max(0, v_hat . u)`
    unfreezing learning and decay along flow-aligned outgoing synapses, freezing counter/still
    synapses in place), with A/B motor output wall fluid control (`act` vs `rpe`).
"""

from __future__ import annotations

import ctypes
import hashlib
import math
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
P_DIM: int = 16
N_MID: int = 768
A_PORTS: int = 2
K_SYN: int = 8
N_TIS: int = N_MID + A_PORTS          # 770 (Mid + M)
N_SEND: int = P_DIM + N_MID           # 784 (S + Mid)
N_SRC: int = P_DIM + N_MID + A_PORTS  # 786 (S + Mid + M)

PAD_Y: int = 17
PAD_X: int = 272                      # 16 * PAD_Y
PAD_FIELD: int = 4352                 # 16 * PAD_X
Q_YZ_FLOATS: int = 544                # 2 * PAD_X

CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: int = 8
CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT: int = 9


def compute_v9_dyn_smem_bytes(*, frozen_fluid: bool, reg_mid: bool = True) -> int:
    """Dynamic SMEM bytes for 0-bank-conflict 3-component velocity + overlapped forward/advection buffers."""
    if frozen_fluid:
        extra_z = 0 if reg_mid else N_TIS
        return (3 * PAD_FIELD + MAC_CELLS + N_TIS + extra_z + 3 * N_SRC) * 4
    return (3 * PAD_FIELD + 2 * MAC_CELLS + Q_YZ_FLOATS) * 4


def suggest_v9_chunk_trials(gpu_profile: str, max_d_ticks: int, *, total_ticks: int = 3600) -> int:
    """Choose execution chunk size matching platform WDDM TDR or Linux full-horizon limits."""
    prof = str(gpu_profile).strip().lower()
    if os.name != "nt" or prof == "sm120":
        return max(1, int(total_ticks))
    d_m = max(1, int(max_d_ticks))
    if d_m <= 16:
        return min(int(total_ticks), 24)
    if d_m <= 48:
        return min(int(total_ticks), 12)
    return min(int(total_ticks), 10)


def _v9_butterfly_consts_cuda() -> str:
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


def build_v9_g16_source(block_threads: int = 384, *, reg_mid: bool = True) -> str:
    """Build hardware-tuned pure-FP32 bank-free V9 outgoing CUDA C++ source."""
    eff_reg_mid = 1 if (reg_mid and int(block_threads) == 384) else 0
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
            _v9_butterfly_consts_cuda(),
        ]
    )
    defs = f"""
#define PLASTIC __PLASTIC__
#define COLLECT_DIAG __DIAG__
#define FROZEN_FLUID __FROZEN__
#define INPUT_PULSE __PULSE__
#define OUTPUT_FLOW_RPE __OUT_RPE__
#define REG_MID_OUT {eff_reg_mid}
#define BLOCK_THREADS {int(block_threads)}
#define NUM_WARPS (BLOCK_THREADS >> 5)
#define MIN_BLKS 1
#define K_SYN {K_SYN}
#define MAX_P {P_DIM}
#define MAX_MID {N_MID}
#define MAX_A {A_PORTS}
#define MAX_TIS {N_TIS}
#define MAX_SEND {N_SEND}
#define MAX_SRC {N_SRC}
#define MAC_N 16
#define MAC_CELLS 4096
#define PAD_Y {PAD_Y}
#define PAD_X {PAD_X}
#define PAD_FIELD {PAD_FIELD}
#define Q_YZ_FLOATS {Q_YZ_FLOATS}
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
    return tanhf(x);
}

__device__ __forceinline__ int mac_idx16(int ix, int iy, int iz) {
    return (ix << 8) | (iy << 4) | iz;
}

__device__ __forceinline__ int mac_idx16_pad(int ix, int iy, int iz) {
    return ix * PAD_X + iy * PAD_Y + iz;
}

__device__ __forceinline__ int adv_swz_lz(int line, int z) {
    return (line << 4) | (z ^ (line & 15) ^ ((line >> 4) & 1));
}

__device__ __forceinline__ int adv_swz(int c) {
    return adv_swz_lz(c >> 4, c & 15);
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
    const float4* __restrict__ g2p_f4_u, int g, int stride_n, int idx_n,
    float &vx_out, float &vy_out, float &vz_out
) {
    float4 d = __ldg(&g2p_f4_u[g * stride_n + idx_n]);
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
    const float* sh_p, const float* pos_src_u, int g, int n_src, int tid_src
) {
    int ps = (g * n_src + tid_src) * 3;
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

#if !FROZEN_FLUID
__device__ float d_inv_lap_4096[4096];
#endif

#if REG_MID_OUT
__device__ __forceinline__ uint4 pack_v9_dst8(
    const short4* __restrict__ syn_u4_out, int g_ob_c, int s_idx
) {
    return make_uint4(
        ((unsigned int)__ldg(&syn_u4_out[g_ob_c + 0 * MAX_SEND + s_idx]).w & 0xFFFFu)
            | (((unsigned int)__ldg(&syn_u4_out[g_ob_c + 1 * MAX_SEND + s_idx]).w & 0xFFFFu) << 16),
        ((unsigned int)__ldg(&syn_u4_out[g_ob_c + 2 * MAX_SEND + s_idx]).w & 0xFFFFu)
            | (((unsigned int)__ldg(&syn_u4_out[g_ob_c + 3 * MAX_SEND + s_idx]).w & 0xFFFFu) << 16),
        ((unsigned int)__ldg(&syn_u4_out[g_ob_c + 4 * MAX_SEND + s_idx]).w & 0xFFFFu)
            | (((unsigned int)__ldg(&syn_u4_out[g_ob_c + 5 * MAX_SEND + s_idx]).w & 0xFFFFu) << 16),
        ((unsigned int)__ldg(&syn_u4_out[g_ob_c + 6 * MAX_SEND + s_idx]).w & 0xFFFFu)
            | (((unsigned int)__ldg(&syn_u4_out[g_ob_c + 7 * MAX_SEND + s_idx]).w & 0xFFFFu) << 16)
    );
}

__device__ __forceinline__ void step_v9_mid_fwd_reg(
    int b, int mi, int g_ob_c, bool has_push,
    const uint4& dst_pk, const float w_m[K_SYN],
    const float* sh_h, float* sh_z,
    const short4* __restrict__ syn_u4_out,
    const float4* __restrict__ n_send_p4_b,
    float4* __restrict__ g_nforce
) {
    int s_idx = MAX_P + mi;
    float hi = sh_h[s_idx];
#if !FROZEN_FLUID
    float fx_n = 0.0f, fy_n = 0.0f, fz_n = 0.0f;
#endif
    if (hi != 0.0f) {
        int dsts[K_SYN] = {
            (int)(dst_pk.x & 0xFFFFu), (int)(dst_pk.x >> 16),
            (int)(dst_pk.y & 0xFFFFu), (int)(dst_pk.y >> 16),
            (int)(dst_pk.z & 0xFFFFu), (int)(dst_pk.z >> 16),
            (int)(dst_pk.w & 0xFFFFu), (int)(dst_pk.w >> 16),
        };
#if !FROZEN_FLUID
        float c_f_m = has_push ? __ldg(&n_send_p4_b[b * MAX_SEND + s_idx]).x : 0.0f;
        bool calc_nf = has_push && (c_f_m != 0.0f);
        float jx = 0.0f, jy = 0.0f, jz = 0.0f;
#endif
        #pragma unroll
        for (int r = 0; r < K_SYN; ++r) {
            float msg = w_m[r] * hi;
            if (msg != 0.0f) {
                atomicAdd(&sh_z[dsts[r]], msg);
            }
#if !FROZEN_FLUID
            if (calc_nf) {
                short4 u4 = __ldg(&syn_u4_out[g_ob_c + r * MAX_SEND + s_idx]);
                jx += msg * (float)u4.x;
                jy += msg * (float)u4.y;
                jz += msg * (float)u4.z;
            }
#endif
        }
#if !FROZEN_FLUID
        if (calc_nf) {
            float jx_s = jx * INV_S16, jy_s = jy * INV_S16, jz_s = jz * INV_S16;
            float jn = sqrtf(jx_s * jx_s + jy_s * jy_s + jz_s * jz_s);
            if (jn > 0.0f) {
                float fs = __fdividef(c_f_m * fabsf(hi), jn + 1e-8f);
                fx_n = jx_s * fs; fy_n = jy_s * fs; fz_n = jz_s * fs;
            }
        }
#endif
    }
#if !FROZEN_FLUID
    if (has_push) {
        g_nforce[b * MAX_MID + mi] = make_float4(fx_n, fy_n, fz_n, 0.0f);
    }
#endif
}

#if PLASTIC
__device__ __forceinline__ void step_v9_mid_elig_reg(
    int b, int mi, float hi, float hp_next_val,
    const uint4& dst_pk, float e_m[K_SYN],
    float* sh_h, const float* sh_hp_next,
    const float4* __restrict__ n_send_p4_b
) {
    int s_idx = MAX_P + mi;
    float lam_e_i = __ldg(&n_send_p4_b[b * MAX_SEND + s_idx]).z;
    float om_le = 1.0f - lam_e_i;
    if (hi != 0.0f) {
        float le_hi = lam_e_i * hi;
        int dsts[K_SYN] = {
            (int)(dst_pk.x & 0xFFFFu), (int)(dst_pk.x >> 16),
            (int)(dst_pk.y & 0xFFFFu), (int)(dst_pk.y >> 16),
            (int)(dst_pk.z & 0xFFFFu), (int)(dst_pk.z >> 16),
            (int)(dst_pk.w & 0xFFFFu), (int)(dst_pk.w >> 16),
        };
        #pragma unroll
        for (int r = 0; r < K_SYN; ++r) {
            e_m[r] = om_le * e_m[r] + le_hi * sh_hp_next[dsts[r]];
        }
    } else {
        #pragma unroll
        for (int r = 0; r < K_SYN; ++r) {
            e_m[r] *= om_le;
        }
    }
    sh_h[s_idx] = hp_next_val;
}

__device__ __forceinline__ void step_v9_mid_plast_reg(
    int b, int mi, int g0_c, int g_ob_c, float dl,
    float w_m[K_SYN], const float e_m[K_SYN],
    const float* sh_vx, const float* sh_vy, const float* sh_vz,
    const float* sh_vel_x, const float* sh_vel_y, const float* sh_vel_z,
    const float4* __restrict__ g2p_f4_u,
    const short4* __restrict__ syn_u4_out,
    const float4* __restrict__ n_send_p4_b,
    float &local_mw
) {
    int s_idx = MAX_P + mi;
    float vx, vy, vz;
#if COLLECT_DIAG
    vx = sh_vel_x[s_idx]; vy = sh_vel_y[s_idx]; vz = sh_vel_z[s_idx];
#else
    g2p_from_f4_16(sh_vx, sh_vy, sh_vz, g2p_f4_u, g0_c, MAX_SRC, s_idx, vx, vy, vz);
#endif
    float inv_vn = rsqrtf(vx * vx + vy * vy + vz * vz + 1.0f) * INV_S16;
    float vhx = vx * inv_vn, vhy = vy * inv_vn, vhz = vz * inv_vn;
    float4 np4 = __ldg(&n_send_p4_b[b * MAX_SEND + s_idx]);
    float eta_dl = np4.y * dl, lam_w_i = np4.w;
    #pragma unroll
    for (int r = 0; r < K_SYN; ++r) {
        short4 u4 = __ldg(&syn_u4_out[g_ob_c + r * MAX_SEND + s_idx]);
        float gf = fmaxf(0.0f, vhx * (float)u4.x + vhy * (float)u4.y + vhz * (float)u4.z);
        float w_new = (1.0f - lam_w_i * gf) * w_m[r] + (eta_dl * gf) * e_m[r];
        w_m[r] = w_new;
#if COLLECT_DIAG
        local_mw = fmaxf(local_mw, fabsf(w_new));
#endif
    }
}
#endif
#endif
"""
    kernel = r"""
extern "C" __global__ void __launch_bounds__(BLOCK_THREADS, MIN_BLKS) mac_v9_outgoing_g16_chunk(
    int k_start,
    int k_end,
    int B,
    int omit_sensory,
    int shuf_mode,
    float r_hit,
    float r_miss,
    float r_off,
    const int* __restrict__ d_ticks_b,
    const float* __restrict__ obs_unit,
    const int* __restrict__ tgt_unit,
    const unsigned char* __restrict__ rdy_unit,
    const unsigned char* __restrict__ score_mask,
    int b_unit,
    const float* __restrict__ shuf_r,
    const int* __restrict__ geom_id_b,
    const float* __restrict__ pos_src_u,
    const short4* __restrict__ syn_u4_out,
    float* __restrict__ W_out,
    float* __restrict__ e_out,
    const float* __restrict__ c_f_max_b,
    const float* __restrict__ dt_b,
    const float* __restrict__ mu_visc_b,
    const float* __restrict__ nu_b,
    const float* __restrict__ c_io_s_pos_b,
    const float* __restrict__ c_io_s_neg_b,
    const float* __restrict__ c_io_m_b,
    const float* __restrict__ lam_r_b,
    const float4* __restrict__ n_send_p4_b,
    const float2* __restrict__ n_tis_p2_b,
    float* __restrict__ g_h,
    float* __restrict__ g_u,
    float* __restrict__ g_h_mot,
    float* __restrict__ g_q_mot,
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
    const float4* __restrict__ g2p_f4_u,
    float4* __restrict__ g_nforce,
    float* __restrict__ g_adv_xy,
    const signed char* __restrict__ io_cell_port_u,
    const float* __restrict__ io_cell_w_u
) {
    int b = (int)blockIdx.x;
    if (b >= B || k_start >= k_end) return;
    int tid = (int)threadIdx.x;

    extern __shared__ float sh_dyn[];
    #define sh_vx (sh_dyn)
    #define sh_vy (sh_dyn + PAD_FIELD)
    #define sh_vz (sh_dyn + 2 * PAD_FIELD)
#if !FROZEN_FLUID
    #define sh_adv_x   (sh_dyn + 3 * PAD_FIELD)
    #define sh_p_last  (sh_adv_x)
    #define sh_adv_y   (sh_adv_x + MAC_CELLS)
    #define sh_hp_next (sh_adv_y)
  #if REG_MID_OUT
    #define sh_vel_x   (sh_adv_y + MAX_TIS)
  #else
    #define sh_z       (sh_adv_y + MAX_TIS)
    #define sh_vel_x   (sh_z + MAX_TIS)
  #endif
    #define sh_vel_y   (sh_vel_x + MAX_SRC)
    #define sh_vel_z   (sh_vel_x + 2 * MAX_SRC)
    #define sh_q_yz    (sh_adv_y + MAC_CELLS)
#else
    #define sh_p_last  (sh_dyn + 3 * PAD_FIELD)
    #define sh_hp_next (sh_p_last + MAC_CELLS)
  #if REG_MID_OUT
    #define sh_vel_x   (sh_hp_next + MAX_TIS)
  #else
    #define sh_z       (sh_hp_next + MAX_TIS)
    #define sh_vel_x   (sh_z + MAX_TIS)
  #endif
    #define sh_vel_y   (sh_vel_x + MAX_SRC)
    #define sh_vel_z   (sh_vel_x + 2 * MAX_SRC)
#endif

    __shared__ float sh_h[MAX_SRC];
#if REG_MID_OUT
    __shared__ float sh_z[MAX_TIS];
    __shared__ float sh_u_mot[MAX_A];
    __shared__ float sh_w_s[K_SYN * MAX_P];
    __shared__ unsigned short sh_dst_s[K_SYN * MAX_P];
  #if PLASTIC
    __shared__ float sh_e_s[K_SYN * MAX_P];
  #endif
#else
    __shared__ float sh_u[MAX_TIS];
#endif
    __shared__ float sh_io_q[MAX_P + MAX_A];
    __shared__ float sh_hm[MAX_A];
    __shared__ float sh_lam_N[16], sh_lam_D[16], sh_dx_eig[16], sh_col0[16], sh_col15[16];

    __shared__ float sh_dt, sh_mu_visc, sh_nu, sh_cio_sp, sh_cio_sn, sh_cio_m, sh_lam_r;
    __shared__ float sh_r_bar, sh_delta, sh_r_sum, sh_score_sum;
    __shared__ int sh_dead_sum, sh_act_sum, sh_g, sh_g_obase, sh_b_obase, sh_ww, sh_dticks, sh_has_push, sh_saved_p;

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
        sh_has_push = (c_f_max_b[b] != 0.0f) ? 1 : 0;
        sh_dt = dt_b[b];
        sh_mu_visc = mu_visc_b[b];
        sh_nu = nu_b[b];
        sh_cio_sp = c_io_s_pos_b[b];
        sh_cio_sn = c_io_s_neg_b[b];
        sh_cio_m = c_io_m_b[b];
        sh_lam_r = lam_r_b[b];
        sh_r_bar = g_r_bar[b];
        sh_r_sum = g_reward_sum[b];
        sh_score_sum = g_score_sum[b];
        sh_dead_sum = 0;
        sh_act_sum = 0;
        sh_delta = 0.0f;
        sh_saved_p = 0;
        sh_g_obase = g0 * (K_SYN * MAX_SEND);
        sh_b_obase = b * (K_SYN * MAX_SEND);
        sh_ww = b % b_unit;
        sh_dticks = d_ticks_b[b];
#if COLLECT_DIAG
        sh_acc_vx = 0.0;
        sh_acc_vn = 0.0;
        sh_max_w_blk = diag_max_w ? diag_max_w[b] : 0.0f;
#endif
    }

    if (tid < 16) {
        sh_lam_N[tid] = c_lam_N[tid];
        sh_col0[tid] = c_dct2_col0[tid];
        sh_col15[tid] = c_dct2_col15[tid];
        if (tid < 15) {
            sh_lam_D[tid] = c_lam_D[tid];
            sh_dx_eig[tid] = c_dx_eig[tid];
        }
    }
    for (int k = tid; k < MAX_TIS; k += BLOCK_THREADS) {
        int bt = b * MAX_TIS + k;
        sh_h[MAX_P + k] = g_h[bt];
#if REG_MID_OUT
        sh_z[k] = 0.0f;
        if (k >= MAX_MID) {
            int am = k - MAX_MID;
            sh_u_mot[am] = g_u[bt];
            sh_hm[am] = g_h_mot[b * MAX_A + am];
        }
#else
        sh_u[k] = g_u[bt];
        if (k >= MAX_MID) {
            int am = k - MAX_MID;
            sh_hm[am] = g_h_mot[b * MAX_A + am];
        }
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
    int g0_c = sh_g, g_ob_c = sh_g_obase, b_ob_c = sh_b_obase;
    float dt_c = sh_dt, mv_dt = sh_mu_visc * dt_c, damp_v = __expf(-(sh_nu * dt_c)), dt16 = dt_c * 16.0f;

    if (tid < MAX_A) {
#if OUTPUT_FLOW_RPE
        sh_io_q[MAX_P + tid] = g_q_mot[b * MAX_A + tid];
#else
        sh_io_q[MAX_P + tid] = sh_cio_m * sh_h[MAX_P + MAX_MID + tid];
#endif
    }

#if REG_MID_OUT
    if (tid < MAX_P) {
        #pragma unroll
        for (int r = 0; r < K_SYN; ++r) {
            int so = r * MAX_P + tid;
            int go = g_ob_c + r * MAX_SEND + tid;
            int bo = b_ob_c + r * MAX_SEND + tid;
            sh_dst_s[so] = (unsigned short)__ldg(&syn_u4_out[go]).w;
            sh_w_s[so] = W_out[bo];
  #if PLASTIC
            sh_e_s[so] = e_out[bo];
  #endif
        }
    }
    float u_m0 = g_u[b * MAX_TIS + tid];
    float u_m1 = g_u[b * MAX_TIS + tid + 384];
    int s_m0 = MAX_P + tid, s_m1 = MAX_P + tid + 384;
    uint4 dst_pk0 = pack_v9_dst8(syn_u4_out, g_ob_c, s_m0);
    uint4 dst_pk1 = pack_v9_dst8(syn_u4_out, g_ob_c, s_m1);
    float w_m0[K_SYN], w_m1[K_SYN];
    #pragma unroll
    for (int r = 0; r < K_SYN; ++r) {
        w_m0[r] = W_out[b_ob_c + r * MAX_SEND + s_m0];
        w_m1[r] = W_out[b_ob_c + r * MAX_SEND + s_m1];
    }
  #if PLASTIC
    float e_m0[K_SYN], e_m1[K_SYN];
    #pragma unroll
    for (int r = 0; r < K_SYN; ++r) {
        e_m0[r] = e_out[b_ob_c + r * MAX_SEND + s_m0];
        e_m1[r] = e_out[b_ob_c + r * MAX_SEND + s_m1];
    }
  #endif
#endif
    __syncthreads();

    #pragma unroll 1
    for (int k = k_start; k < k_end; ++k) {
        if (tid < MAX_P) {
            float sv = omit_sensory ? 0.0f : __ldg(&obs_unit[(k * b_unit + sh_ww) * MAX_P + tid]);
            sh_h[tid] = sv;
            sh_io_q[tid] = sh_cio_sp * fmaxf(sv, 0.0f) + sh_cio_sn * fmaxf(-sv, 0.0f);
        }
        __syncthreads();

        #pragma unroll 1
        for (int tau = 0; tau < sh_dticks; ++tau) {
#if INPUT_PULSE
            if (tau == 1) {
                if (tid < MAX_P) {
                    sh_h[tid] = 0.0f;
                    sh_io_q[tid] = 0.0f;
                }
                __syncthreads();
            }
#endif
#if !FROZEN_FLUID
            bool need_p = (k == k_end - 1) && (tau == sh_dticks - 1);

            // 1) Pure semi-Lagrangian advection + damp -> bank-free swizzled sh_adv_x/y & L2 g_advz_b, + padded sh_q_yz
            {
                float* g_advz_b = g_adv_xy + b * MAC_CELLS;
                int io_base = g0_c * MAC_CELLS;
                for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
                    int ix = c >> 8, iy = (c >> 4) & 15, iz = c & 15;
                    int cp = mac_idx16_pad(ix, iy, iz);
                    int sw = adv_swz(c);
                    float vx0 = sh_vx[cp], vy0 = sh_vy[cp], vz0 = sh_vz[cp];
                    float vx_xp = (ix < 15) ? sh_vx[cp + PAD_X] : 0.0f;
                    float vy_yp = (iy < 15) ? sh_vy[cp + PAD_Y] : 0.0f;
                    float vz_zp = (iz < 15) ? sh_vz[cp + 1] : 0.0f;
                    if (ix >= 1) {
                        int c_xm = cp - PAD_X;
                        float uy = 0.25f * (sh_vy[c_xm] + vy0 + ((iy < 15) ? sh_vy[c_xm + PAD_Y] : 0.0f) + vy_yp);
                        float uz = 0.25f * (sh_vz[c_xm] + vz0 + ((iz < 15) ? sh_vz[c_xm + 1] : 0.0f) + vz_zp);
                        sh_adv_x[sw] = damp_v * sample_vx16(sh_vx, (float)ix - dt16 * vx0, (float)iy - dt16 * uy, (float)iz - dt16 * uz);
                    } else {
                        sh_adv_x[sw] = 0.0f;
                    }
                    if (iy >= 1) {
                        int c_ym = cp - PAD_Y;
                        float ux = 0.25f * (sh_vx[c_ym] + ((ix < 15) ? sh_vx[c_ym + PAD_X] : 0.0f) + vx0 + vx_xp);
                        float uz = 0.25f * (sh_vz[c_ym] + vz0 + ((iz < 15) ? sh_vz[c_ym + 1] : 0.0f) + vz_zp);
                        sh_adv_y[sw] = damp_v * sample_vy16(sh_vy, (float)ix - dt16 * ux, (float)iy - dt16 * vy0, (float)iz - dt16 * uz);
                    } else {
                        sh_adv_y[sw] = 0.0f;
                    }
                    if (iz >= 1) {
                        int c_zm = cp - 1;
                        float ux = 0.25f * (sh_vx[c_zm] + ((ix < 15) ? sh_vx[c_zm + PAD_X] : 0.0f) + vx0 + vx_xp);
                        float uy = 0.25f * (sh_vy[c_zm] + ((iy < 15) ? sh_vy[c_zm + PAD_Y] : 0.0f) + vy0 + vy_yp);
                        g_advz_b[c] = damp_v * sample_vz16(sh_vz, (float)ix - dt16 * ux, (float)iy - dt16 * uy, (float)iz - dt16 * vz0);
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

            // 2) Warp-aggregated __match_any_sync SMEM P2G (thresh=4) + float4 SMEM zeroing
            if (has_push) {
                float4* sh_v4 = reinterpret_cast<float4*>(sh_vx);
                const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for (int q = tid; q < (3 * PAD_FIELD) / 4; q += BLOCK_THREADS) {
                    sh_v4[q] = z4;
                }
                __syncthreads();

                for (int mi = tid; mi < MAX_MID; mi += BLOCK_THREADS) {
                    float4 nf = g_nforce[b * MAX_MID + mi];
                    bool active = (nf.x != 0.0f || nf.y != 0.0f || nf.z != 0.0f);
                    if (!__any_sync(0xffffffffu, active)) continue;
                    int lane = tid & 31;
                    int p00 = -1 - lane;
                    float tx = 0.0f, ty = 0.0f, tz = 0.0f;
                    if (active) {
                        float4 d = __ldg(&g2p_f4_u[g0_c * MAX_SRC + MAX_P + mi]);
                        int pk = __float_as_int(d.w);
                        int i0 = pk & 15, j0 = (pk >> 4) & 15, k0 = (pk >> 8) & 15;
                        p00 = i0 * PAD_X + j0 * PAD_Y + k0;
                        tx = d.x; ty = d.y; tz = d.z;
                    }
                    unsigned peers = __match_any_sync(0xffffffffu, p00);
                    bool fast_direct = !__any_sync(0xffffffffu, __popc(peers) >= 4);
                    if (fast_direct) {
                        if (active) {
                            float wx0 = 1.0f - tx, wy0 = 1.0f - ty, wz0 = 1.0f - tz;
                            float w00 = wx0 * wy0, w01 = wx0 * ty, w10 = tx * wy0, w11 = tx * ty;
                            float c0 = w00 * wz0, c1 = w00 * tz, c2 = w01 * wz0, c3 = w01 * tz;
                            float c4 = w10 * wz0, c5 = w10 * tz, c6 = w11 * wz0, c7 = w11 * tz;
                            if (nf.x != 0.0f) {
                                atomicAdd(&sh_vx[p00],                 nf.x * c0);
                                atomicAdd(&sh_vx[p00 + 1],             nf.x * c1);
                                atomicAdd(&sh_vx[p00 + PAD_Y],         nf.x * c2);
                                atomicAdd(&sh_vx[p00 + PAD_Y + 1],     nf.x * c3);
                                atomicAdd(&sh_vx[p00 + PAD_X],         nf.x * c4);
                                atomicAdd(&sh_vx[p00 + PAD_X + 1],     nf.x * c5);
                                atomicAdd(&sh_vx[p00 + PAD_X + PAD_Y], nf.x * c6);
                                atomicAdd(&sh_vx[p00 + PAD_X + PAD_Y + 1], nf.x * c7);
                            }
                            if (nf.y != 0.0f) {
                                atomicAdd(&sh_vy[p00],                 nf.y * c0);
                                atomicAdd(&sh_vy[p00 + 1],             nf.y * c1);
                                atomicAdd(&sh_vy[p00 + PAD_Y],         nf.y * c2);
                                atomicAdd(&sh_vy[p00 + PAD_Y + 1],     nf.y * c3);
                                atomicAdd(&sh_vy[p00 + PAD_X],         nf.y * c4);
                                atomicAdd(&sh_vy[p00 + PAD_X + 1],     nf.y * c5);
                                atomicAdd(&sh_vy[p00 + PAD_X + PAD_Y], nf.y * c6);
                                atomicAdd(&sh_vy[p00 + PAD_X + PAD_Y + 1], nf.y * c7);
                            }
                            if (nf.z != 0.0f) {
                                atomicAdd(&sh_vz[p00],                 nf.z * c0);
                                atomicAdd(&sh_vz[p00 + 1],             nf.z * c1);
                                atomicAdd(&sh_vz[p00 + PAD_Y],         nf.z * c2);
                                atomicAdd(&sh_vz[p00 + PAD_Y + 1],     nf.z * c3);
                                atomicAdd(&sh_vz[p00 + PAD_X],         nf.z * c4);
                                atomicAdd(&sh_vz[p00 + PAD_X + 1],     nf.z * c5);
                                atomicAdd(&sh_vz[p00 + PAD_X + PAD_Y], nf.z * c6);
                                atomicAdd(&sh_vz[p00 + PAD_X + PAD_Y + 1], nf.z * c7);
                            }
                        }
                    } else {
                        float cw[8];
                        if (active) {
                            float wx0 = 1.0f - tx, wy0 = 1.0f - ty, wz0 = 1.0f - tz;
                            float w00 = wx0 * wy0, w01 = wx0 * ty, w10 = tx * wy0, w11 = tx * ty;
                            cw[0] = w00 * wz0; cw[1] = w00 * tz; cw[2] = w01 * wz0; cw[3] = w01 * tz;
                            cw[4] = w10 * wz0; cw[5] = w10 * tz; cw[6] = w11 * wz0; cw[7] = w11 * tz;
                        } else {
                            #pragma unroll
                            for (int c = 0; c < 8; ++c) cw[c] = 0.0f;
                        }
                        unsigned rem = peers;
                        unsigned packed_p = 0u;
                        int n_steps = 0;
                        for (int s = 0; s < 5; ++s) {
                            if (!__any_sync(0xffffffffu, (rem & (rem - 1u)) != 0u)) break;
                            int partner = lane;
                            bool has_work = ((rem & (rem - 1u)) != 0u);
                            bool is_receiver = false;
                            if (rem & (1u << lane)) {
                                if (has_work) {
                                    int my_rank = __popc(rem & ((1u << lane) - 1u));
                                    if ((my_rank & 1) == 0) {
                                        unsigned hi = (lane < 31) ? (rem >> (lane + 1)) : 0u;
                                        if (hi != 0u) partner = lane + __ffs(hi);
                                        is_receiver = true;
                                    }
                                } else {
                                    is_receiver = true;
                                }
                            }
                            packed_p |= ((unsigned)partner << (6 * s));
                            unsigned keep_mask = __ballot_sync(0xffffffffu, is_receiver);
                            rem &= keep_mask;
                            ++n_steps;
                        }
                        bool is_leader = active && (lane == (__ffs(peers) - 1));
                        #pragma unroll 1
                        for (int axis = 0; axis < 3; ++axis) {
                            float f_ax = (axis == 0) ? nf.x : ((axis == 1) ? nf.y : nf.z);
                            float* dst_v = (axis == 0) ? sh_vx : ((axis == 1) ? sh_vy : sh_vz);
                            float v0 = f_ax * cw[0], v1 = f_ax * cw[1], v2 = f_ax * cw[2], v3 = f_ax * cw[3];
                            float v4 = f_ax * cw[4], v5 = f_ax * cw[5], v6 = f_ax * cw[6], v7 = f_ax * cw[7];
                            for (int s = 0; s < n_steps; ++s) {
                                int partner = (int)((packed_p >> (6 * s)) & 63u);
                                float q0 = __shfl_sync(0xffffffffu, v0, partner);
                                float q1 = __shfl_sync(0xffffffffu, v1, partner);
                                float q2 = __shfl_sync(0xffffffffu, v2, partner);
                                float q3 = __shfl_sync(0xffffffffu, v3, partner);
                                float q4 = __shfl_sync(0xffffffffu, v4, partner);
                                float q5 = __shfl_sync(0xffffffffu, v5, partner);
                                float q6 = __shfl_sync(0xffffffffu, v6, partner);
                                float q7 = __shfl_sync(0xffffffffu, v7, partner);
                                if (partner != lane) {
                                    v0 += q0; v1 += q1; v2 += q2; v3 += q3;
                                    v4 += q4; v5 += q5; v6 += q6; v7 += q7;
                                }
                            }
                            if (is_leader) {
                                if (v0 != 0.0f) atomicAdd(&dst_v[p00],                 v0);
                                if (v1 != 0.0f) atomicAdd(&dst_v[p00 + 1],             v1);
                                if (v2 != 0.0f) atomicAdd(&dst_v[p00 + PAD_Y],         v2);
                                if (v3 != 0.0f) atomicAdd(&dst_v[p00 + PAD_Y + 1],     v3);
                                if (v4 != 0.0f) atomicAdd(&dst_v[p00 + PAD_X],         v4);
                                if (v5 != 0.0f) atomicAdd(&dst_v[p00 + PAD_X + 1],     v5);
                                if (v6 != 0.0f) atomicAdd(&dst_v[p00 + PAD_X + PAD_Y], v6);
                                if (v7 != 0.0f) atomicAdd(&dst_v[p00 + PAD_X + PAD_Y + 1], v7);
                            }
                        }
                    }
                }
                __syncthreads();

                float* g_advz_b = g_adv_xy + b * MAC_CELLS;
                float hdt = 0.5f * dt_c;
                for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
                    int ix = c >> 8, iy = (c >> 4) & 15, iz = c & 15;
                    int cp = mac_idx16_pad(ix, iy, iz);
                    int sw = adv_swz(c);
                    if (ix >= 1) sh_adv_x[sw] += hdt * (sh_vx[cp - PAD_X] + sh_vx[cp]);
                    if (iy >= 1) sh_adv_y[sw] += hdt * (sh_vy[cp - PAD_Y] + sh_vy[cp]);
                    if (iz >= 1) g_advz_b[c]  += hdt * (sh_vz[cp - 1]     + sh_vz[cp]);
                }
                __syncthreads();
            }

            // 2b) z_fwd (0-bank-conflict scalar swizzled reads -> PAD_Y=17 padded SMEM writes)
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
                    float* qptr = sh_q_yz + tid * PAD_Y;
                    float r[16];
                    #pragma unroll
                    for (int t = 0; t < 16; ++t) r[t] = qptr[t];
                    dct2_fwd16(r);
                    #pragma unroll
                    for (int t = 0; t < 16; ++t) qptr[t] = r[t];
                }
            }
            __syncthreads();

            // 3) y_fwd on 3 padded velocity fields (PAD_Y=17 -> 0 conflict) + 2-slice q_yz y_fwd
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

            // 4a) x_fwd + exact spectral viscosity (warp-uniform)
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
                    for (int m = 1; m < 16; ++m) r[m] = __fdividef(r[m], 1.0f + mv_dt * (sh_lam_D[m - 1] + lyz));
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
                        for (int m = 0; m < 16; ++m) r[m] = __fdividef(r[m], 1.0f + mv_dt * (sh_lam_N[m] + lyz));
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
                        for (int m = 0; m < 16; ++m) r[m] = __fdividef(r[m], 1.0f + mv_dt * (sh_lam_N[m] + lyz));
                        #pragma unroll
                        for (int t = 0; t < 16; ++t) ptr[t * PAD_X] = r[t];
                    }
                }
            }
            __syncthreads();

            // 4b) Exact 2-slice q_io Chorin projection (zero warp shuffles)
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

            // 5) y_inv (PAD_Y=17 -> 0 conflict for f < 3)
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

            // 6) z_inv (0-bank-conflict scalar reads/writes on PAD_Y=17 sh_v)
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
                for (int i = tid; i < MAX_SRC; i += BLOCK_THREADS) {
                    g_p[b * MAX_SRC + i] = sample_p_from_pos16(sh_p_last, pos_src_u, g0_c, MAX_SRC, i);
                }
                if (tid == 0) sh_saved_p = 1;
                __syncthreads();
            }
#endif

            // 7) Lazy G2P: skip intermediate microsteps unless COLLECT_DIAG=1
#if COLLECT_DIAG
            float dvx = 0.0f, dvn = 0.0f;
            for (int i = tid; i < MAX_SRC; i += BLOCK_THREADS) {
                float vxn, vyn, vzn;
                g2p_from_f4_16(sh_vx, sh_vy, sh_vz, g2p_f4_u, g0_c, MAX_SRC, i, vxn, vyn, vzn);
                sh_vel_x[i] = vxn; sh_vel_y[i] = vyn; sh_vel_z[i] = vzn;
                dvx += vxn; dvn += sqrtf(vxn * vxn + vyn * vyn + vzn * vzn);
  #if !REG_MID_OUT
                if (i < MAX_TIS) sh_z[i] = 0.0f;
  #endif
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
                float inv_n = 1.0f / (float)MAX_SRC;
                sh_acc_vx += (double)(svx * inv_n); sh_acc_vn += (double)(svn * inv_n);
            }
#elif !REG_MID_OUT
            for (int kt = tid; kt < MAX_TIS; kt += BLOCK_THREADS) sh_z[kt] = 0.0f;
            __syncthreads();
#endif

            // 8) Pure local outgoing forward (zero fluid gating) + float4 Mid body force -> L2 g_nforce
#if REG_MID_OUT
            if (tid < MAX_P) {
                float hs = sh_h[tid];
                if (hs != 0.0f) {
                    #pragma unroll
                    for (int r = 0; r < K_SYN; ++r) {
                        int so = r * MAX_P + tid;
                        float msg = sh_w_s[so] * hs;
                        if (msg != 0.0f) {
                            atomicAdd(&sh_z[(int)sh_dst_s[so]], msg);
                        }
                    }
                }
            }
            step_v9_mid_fwd_reg(
                b, tid, g_ob_c, has_push, dst_pk0, w_m0, sh_h, sh_z, syn_u4_out, n_send_p4_b, g_nforce
            );
            step_v9_mid_fwd_reg(
                b, tid + 384, g_ob_c, has_push, dst_pk1, w_m1, sh_h, sh_z, syn_u4_out, n_send_p4_b, g_nforce
            );
            __syncthreads();

            // 8b) Receiver leaky membrane update + bipolar fast_tanhf (inline clear sh_z)
            float hp0, hp1;
            {
                float z0 = sh_z[tid]; sh_z[tid] = 0.0f;
                float2 np2_0 = __ldg(&n_tis_p2_b[b * MAX_TIS + tid]);
                u_m0 = np2_0.y * u_m0 + z0;
                hp0 = fast_tanhf(np2_0.x * u_m0);

                int mi1 = tid + 384;
                float z1 = sh_z[mi1]; sh_z[mi1] = 0.0f;
                float2 np2_1 = __ldg(&n_tis_p2_b[b * MAX_TIS + mi1]);
                u_m1 = np2_1.y * u_m1 + z1;
                hp1 = fast_tanhf(np2_1.x * u_m1);
  #if PLASTIC
                sh_hp_next[tid] = hp0;
                sh_hp_next[mi1] = hp1;
  #else
                sh_h[MAX_P + tid] = hp0;
                sh_h[MAX_P + mi1] = hp1;
  #endif
            }
            if (tid < MAX_A) {
                int kt = MAX_MID + tid;
                float zm = sh_z[kt]; sh_z[kt] = 0.0f;
                float2 np2m = __ldg(&n_tis_p2_b[b * MAX_TIS + kt]);
                float um = np2m.y * sh_u_mot[tid] + zm;
                sh_u_mot[tid] = um;
                float hpm = fast_tanhf(np2m.x * um);
                sh_hm[tid] = hpm;
  #if !OUTPUT_FLOW_RPE
                sh_io_q[MAX_P + tid] = sh_cio_m * hpm;
  #endif
  #if PLASTIC
                sh_hp_next[kt] = hpm;
  #else
                sh_h[MAX_P + kt] = hpm;
  #endif
            }
            __syncthreads();

            // 8c+8d) Fused causal eligibility trace + advance sh_h + 9) readout (single barrier)
  #if PLASTIC
            if (tid < MAX_P) {
                float hs = sh_h[tid];
                float le_i = __ldg(&n_send_p4_b[b * MAX_SEND + tid]).z;
                float om_le = 1.0f - le_i;
                if (hs != 0.0f) {
                    float le_hs = le_i * hs;
                    #pragma unroll
                    for (int r = 0; r < K_SYN; ++r) {
                        int so = r * MAX_P + tid;
                        sh_e_s[so] = om_le * sh_e_s[so] + le_hs * sh_hp_next[(int)sh_dst_s[so]];
                    }
                } else {
                    #pragma unroll
                    for (int r = 0; r < K_SYN; ++r) {
                        int so = r * MAX_P + tid;
                        sh_e_s[so] *= om_le;
                    }
                }
            }
            step_v9_mid_elig_reg(b, tid, sh_h[s_m0], hp0, dst_pk0, e_m0, sh_h, sh_hp_next, n_send_p4_b);
            step_v9_mid_elig_reg(b, tid + 384, sh_h[s_m1], hp1, dst_pk1, e_m1, sh_h, sh_hp_next, n_send_p4_b);
            if (tid < MAX_A) sh_h[MAX_P + MAX_MID + tid] = sh_hm[tid];
  #endif
#else
            #pragma unroll 1
            for (int i = tid; i < MAX_SEND; i += BLOCK_THREADS) {
                float hi = sh_h[i];
  #if !FROZEN_FLUID
                float jx = 0.0f, jy = 0.0f, jz = 0.0f;
                float c_f_m = (has_push && i >= MAX_P) ? __ldg(&n_send_p4_b[b * MAX_SEND + i]).x : 0.0f;
                bool calc_nf = has_push && (i >= MAX_P) && (c_f_m != 0.0f);
  #endif
                if (hi != 0.0f) {
                    #pragma unroll
                    for (int r = 0; r < K_SYN; ++r) {
                        int off = r * MAX_SEND + i;
                        short4 u4 = __ldg(&syn_u4_out[g_ob_c + off]);
                        float msg = W_out[b_ob_c + off] * hi;
                        if (msg != 0.0f) {
                            atomicAdd(&sh_z[(int)u4.w], msg);
                        }
  #if !FROZEN_FLUID
                        if (calc_nf) {
                            jx += msg * (float)u4.x;
                            jy += msg * (float)u4.y;
                            jz += msg * (float)u4.z;
                        }
  #endif
                    }
                }
  #if !FROZEN_FLUID
                if (has_push && i >= MAX_P) {
                    int mi = i - MAX_P;
                    float fx_n = 0.0f, fy_n = 0.0f, fz_n = 0.0f;
                    if (hi != 0.0f && calc_nf) {
                        float jx_s = jx * INV_S16, jy_s = jy * INV_S16, jz_s = jz * INV_S16;
                        float jn = sqrtf(jx_s * jx_s + jy_s * jy_s + jz_s * jz_s);
                        if (jn > 0.0f) {
                            float fs = __fdividef(c_f_m * fabsf(hi), jn + 1e-8f);
                            fx_n = jx_s * fs; fy_n = jy_s * fs; fz_n = jz_s * fs;
                        }
                    }
                    g_nforce[b * MAX_MID + mi] = make_float4(fx_n, fy_n, fz_n, 0.0f);
                }
  #endif
            }
            __syncthreads();

            for (int kt = tid; kt < MAX_TIS; kt += BLOCK_THREADS) {
                float2 np2 = __ldg(&n_tis_p2_b[b * MAX_TIS + kt]);
                float uk = np2.y * sh_u[kt] + sh_z[kt];
                sh_u[kt] = uk;
                float hpk = fast_tanhf(np2.x * uk);
  #if PLASTIC
                sh_hp_next[kt] = hpk;
  #else
                sh_h[MAX_P + kt] = hpk;
  #endif
                if (kt >= MAX_MID) {
                    int am = kt - MAX_MID;
                    sh_hm[am] = hpk;
  #if !OUTPUT_FLOW_RPE
                    sh_io_q[MAX_P + am] = sh_cio_m * hpk;
  #endif
                }
            }
            __syncthreads();

  #if PLASTIC
            #pragma unroll 1
            for (int i = tid; i < MAX_SEND; i += BLOCK_THREADS) {
                float hi = sh_h[i];
                float lam_e_i = __ldg(&n_send_p4_b[b * MAX_SEND + i]).z;
                float om_le = 1.0f - lam_e_i;
                if (hi != 0.0f) {
                    float le_hi = lam_e_i * hi;
                    #pragma unroll
                    for (int r = 0; r < K_SYN; ++r) {
                        int off = r * MAX_SEND + i;
                        int dst = (int)__ldg(&syn_u4_out[g_ob_c + off]).w;
                        int bi = b_ob_c + off;
                        e_out[bi] = om_le * e_out[bi] + le_hi * sh_hp_next[dst];
                    }
                } else {
                    #pragma unroll
                    for (int r = 0; r < K_SYN; ++r) {
                        e_out[b_ob_c + r * MAX_SEND + i] *= om_le;
                    }
                }
            }
            __syncthreads();
            for (int kt = tid; kt < MAX_TIS; kt += BLOCK_THREADS) {
                sh_h[MAX_P + kt] = sh_hp_next[kt];
            }
  #endif
#endif

            // 9) Direct 2-port dual-sign readout at tau == sh_dticks - 1
            if (tau == sh_dticks - 1 && tid == 0) {
                int ww = sh_ww, rdy = (int)rdy_unit[k * b_unit + ww];
                float h0 = sh_hm[0], h1 = sh_hm[1];
                bool valid = isfinite(h0) && isfinite(h1) && (h0 != 0.0f) && (h1 != 0.0f);
                int act = valid ? (((h0 > 0.0f) ? 2 : 0) | ((h1 > 0.0f) ? 1 : 0)) : -1;
                int hit = (rdy && valid && (act == tgt_unit[k * b_unit + ww])) ? 1 : 0;
                float r_env = rdy ? (hit ? r_hit : r_miss) : r_off;
                sh_r_sum += r_env;
                if (score_mask && score_mask[k]) sh_score_sum += r_env;
                if (rdy) {
                    if (!valid) ++sh_dead_sum;
                    sh_act_sum += ((isfinite(h0) && h0 != 0.0f) ? 1 : 0) + ((isfinite(h1) && h1 != 0.0f) ? 1 : 0);
                }
                if (rec_rew) rec_rew[k * B + b] = r_env;
                if (rec_cm) rec_cm[k * B + b] = (unsigned char)(rdy ? 1 : 0);
                if (rec_ht) rec_ht[k * B + b] = (unsigned char)hit;
                sh_delta = 0.0f;
                if (PLASTIC && rdy) {
                    float r_eff = shuf_mode ? shuf_r[k * B + b] : r_env;
                    sh_delta = r_eff - sh_r_bar;
                    sh_r_bar = (1.0f - sh_lam_r) * sh_r_bar + sh_lam_r * r_eff;
                }
#if OUTPUT_FLOW_RPE
                sh_io_q[MAX_P + 0] = (isfinite(h0) ? h0 : 0.0f) * sh_cio_m * sh_delta;
                sh_io_q[MAX_P + 1] = (isfinite(h1) ? h1 : 0.0f) * sh_cio_m * sh_delta;
#endif
            }
#if PLASTIC || (!REG_MID_OUT)
            __syncthreads();
#else
            if (tau == sh_dticks - 1) {
                __syncthreads();
            }
#endif

            // 10) Fluid flow-gated outgoing plasticity update at commit (lazy G2P when !COLLECT_DIAG)
#if PLASTIC
            if (tau == sh_dticks - 1) {
                float dl = sh_delta;
                if (dl != 0.0f) {
                    float local_mw = 0.0f;
  #if REG_MID_OUT
                    if (tid < MAX_P) {
                        float vx, vy, vz;
    #if COLLECT_DIAG
                        vx = sh_vel_x[tid]; vy = sh_vel_y[tid]; vz = sh_vel_z[tid];
    #else
                        g2p_from_f4_16(sh_vx, sh_vy, sh_vz, g2p_f4_u, g0_c, MAX_SRC, tid, vx, vy, vz);
    #endif
                        float inv_vn = rsqrtf(vx * vx + vy * vy + vz * vz + 1.0f) * INV_S16;
                        float vhx = vx * inv_vn, vhy = vy * inv_vn, vhz = vz * inv_vn;
                        float4 np4 = __ldg(&n_send_p4_b[b * MAX_SEND + tid]);
                        float eta_dl = np4.y * dl, lam_w_i = np4.w;
                        #pragma unroll
                        for (int r = 0; r < K_SYN; ++r) {
                            int so = r * MAX_P + tid;
                            short4 u4 = __ldg(&syn_u4_out[g_ob_c + r * MAX_SEND + tid]);
                            float gf = fmaxf(0.0f, vhx * (float)u4.x + vhy * (float)u4.y + vhz * (float)u4.z);
                            float w_new = (1.0f - lam_w_i * gf) * sh_w_s[so] + (eta_dl * gf) * sh_e_s[so];
                            sh_w_s[so] = w_new;
    #if COLLECT_DIAG
                            local_mw = fmaxf(local_mw, fabsf(w_new));
    #endif
                        }
                    }
                    step_v9_mid_plast_reg(
                        b, tid, g0_c, g_ob_c, dl, w_m0, e_m0,
                        sh_vx, sh_vy, sh_vz, sh_vel_x, sh_vel_y, sh_vel_z,
                        g2p_f4_u, syn_u4_out, n_send_p4_b, local_mw
                    );
                    step_v9_mid_plast_reg(
                        b, tid + 384, g0_c, g_ob_c, dl, w_m1, e_m1,
                        sh_vx, sh_vy, sh_vz, sh_vel_x, sh_vel_y, sh_vel_z,
                        g2p_f4_u, syn_u4_out, n_send_p4_b, local_mw
                    );
  #else
                    #pragma unroll 1
                    for (int i = tid; i < MAX_SEND; i += BLOCK_THREADS) {
                        float vx, vy, vz;
    #if COLLECT_DIAG
                        vx = sh_vel_x[i]; vy = sh_vel_y[i]; vz = sh_vel_z[i];
    #else
                        g2p_from_f4_16(sh_vx, sh_vy, sh_vz, g2p_f4_u, g0_c, MAX_SRC, i, vx, vy, vz);
    #endif
                        float inv_vn = rsqrtf(vx * vx + vy * vy + vz * vz + 1.0f) * INV_S16;
                        float vhx = vx * inv_vn, vhy = vy * inv_vn, vhz = vz * inv_vn;
                        float4 np4 = __ldg(&n_send_p4_b[b * MAX_SEND + i]);
                        float eta_dl = np4.y * dl, lam_w_i = np4.w;
                        #pragma unroll
                        for (int r = 0; r < K_SYN; ++r) {
                            int off = r * MAX_SEND + i;
                            short4 u4 = __ldg(&syn_u4_out[g_ob_c + off]);
                            float gf = fmaxf(0.0f, vhx * (float)u4.x + vhy * (float)u4.y + vhz * (float)u4.z);
                            int bi = b_ob_c + off;
                            float w_new = (1.0f - lam_w_i * gf) * W_out[bi] + (eta_dl * gf) * e_out[bi];
                            W_out[bi] = w_new;
    #if COLLECT_DIAG
                            local_mw = fmaxf(local_mw, fabsf(w_new));
    #endif
                        }
                    }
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
  #endif
                    __syncthreads();
                }
            }
#endif
        }
    }

#if REG_MID_OUT
    if (tid < MAX_P) {
        #pragma unroll
        for (int r = 0; r < K_SYN; ++r) {
            int so = r * MAX_P + tid;
            int bo = b_ob_c + r * MAX_SEND + tid;
            W_out[bo] = sh_w_s[so];
  #if PLASTIC
            e_out[bo] = sh_e_s[so];
  #endif
        }
    }
    #pragma unroll
    for (int r = 0; r < K_SYN; ++r) {
        W_out[b_ob_c + r * MAX_SEND + s_m0] = w_m0[r];
        W_out[b_ob_c + r * MAX_SEND + s_m1] = w_m1[r];
    }
  #if PLASTIC
    #pragma unroll
    for (int r = 0; r < K_SYN; ++r) {
        e_out[b_ob_c + r * MAX_SEND + s_m0] = e_m0[r];
        e_out[b_ob_c + r * MAX_SEND + s_m1] = e_m1[r];
    }
  #endif
    g_u[b * MAX_TIS + tid] = u_m0;
    g_u[b * MAX_TIS + tid + 384] = u_m1;
#endif

    for (int kt = tid; kt < MAX_TIS; kt += BLOCK_THREADS) {
        int bt = b * MAX_TIS + kt;
        g_h[bt] = sh_h[MAX_P + kt];
#if REG_MID_OUT
        if (kt >= MAX_MID) g_u[bt] = sh_u_mot[kt - MAX_MID];
#else
        g_u[bt] = sh_u[kt];
#endif
    }
    for (int i = tid; i < MAX_SRC; i += BLOCK_THREADS) {
        int bs = b * MAX_SRC + i;
        if (!sh_saved_p) {
            g_p[bs] = sample_p_from_pos16(sh_p_last, pos_src_u, g0_c, MAX_SRC, i);
        }
#if COLLECT_DIAG
        g_vel_x[bs] = sh_vel_x[i];
        g_vel_y[bs] = sh_vel_y[i];
        g_vel_z[bs] = sh_vel_z[i];
#else
        float vxe, vye, vze;
        g2p_from_f4_16(sh_vx, sh_vy, sh_vz, g2p_f4_u, g0_c, MAX_SRC, i, vxe, vye, vze);
        g_vel_x[bs] = vxe;
        g_vel_y[bs] = vye;
        g_vel_z[bs] = vze;
#endif
    }
    if (tid < MAX_A) {
        g_h_mot[b * MAX_A + tid] = sh_hm[tid];
        g_q_mot[b * MAX_A + tid] = sh_io_q[MAX_P + tid];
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

#if !FROZEN_FLUID
extern "C" __global__ void init_v9_inv_lap_4096() {
    int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (idx >= MAC_CELLS) return;
    if (idx == 0) {
        d_inv_lap_4096[0] = 0.0f;
        return;
    }
    int m = idx >> 8, ky = (idx >> 4) & 15, kz = idx & 15;
    d_inv_lap_4096[idx] = 1.0f / (c_lam_N[m] + c_lam_N[ky] + c_lam_N[kz]);
}
#endif
"""
    return spec_consts + "\n" + defs + "\n" + helpers + "\n" + kernel


def compile_v9_kernel(
    *,
    profile_tag: str,
    bt_candidates: tuple[int, ...] = (384, 256, 512),
    extra_nvrtc_opts: tuple[str, ...] = (),
    plastic: bool,
    collect_diag: bool,
    frozen_fluid: bool,
    input_mode: str,
    output_flow_mode: str,
    nvrtc: Any,
    nvcuda: Any,
    nvrtc_name: str,
    props: Any,
) -> tuple[Any, Any, dict[str, Any]]:
    """Compile V9 outgoing NVRTC kernel with atomic disk caching and 0 B spill enforcement."""
    maj, min_ = int(props.major), int(props.minor)
    pl = int(bool(plastic))
    dg = int(bool(collect_diag))
    fr = int(bool(frozen_fluid))
    pu = 1 if input_mode == "pulse" else 0
    rpe = 1 if output_flow_mode == "rpe" else 0

    cuda_ver = str(torch.version.cuda or "unknown")
    cache_dir = Path(tempfile.gettempdir()) / "agi_nvrtc_cache"
    max_optin = int(props.shared_memory_per_block_optin)

    attempts: list[tuple[int, bool]] = []
    for bt_try in bt_candidates:
        bt_i = int(bt_try)
        if bt_i == 384:
            attempts.append((bt_i, True))
            attempts.append((bt_i, False))
        else:
            attempts.append((bt_i, False))

    mod = fn = attrs = None
    for bt_try, reg_mid_try in attempts:
        dyn_smem_bytes = compute_v9_dyn_smem_bytes(frozen_fluid=frozen_fluid, reg_mid=reg_mid_try)
        src_t = build_v9_g16_source(bt_try, reg_mid=reg_mid_try)
        src = (
            src_t.replace("__PLASTIC__", str(pl))
            .replace("__DIAG__", str(dg))
            .replace("__FROZEN__", str(fr))
            .replace("__PULSE__", str(pu))
            .replace("__OUT_RPE__", str(rpe))
        )
        opts_tag = ",".join(extra_nvrtc_opts)
        digest = hashlib.sha256(
            f"ns_mac_v9_opt2_{profile_tag}|{nvrtc_name}|{cuda_ver}|sm_{maj}{min_}|opts={opts_tag}|bt={bt_try}|rm={int(reg_mid_try)}|pl={pl}|dg={dg}|fr={fr}|pu={pu}|rpe={rpe}|{src}".encode("utf-8")
        ).hexdigest()[:32]
        raw_bytes: bytes | None = None
        for ext in (".cubin", ".ptx"):
            cpath = cache_dir / f"ns_mac_v9_{profile_tag}_{digest}{ext}"
            if cpath.is_file():
                raw_bytes = cpath.read_bytes()
                break

        if not raw_bytes:
            prog = ctypes.c_void_p()
            assert nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode("utf-8"), b"ns_mac_v9.cu", 0, None, None) == 0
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
                prog = ctypes.c_void_p()
                assert nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode("utf-8"), b"ns_mac_v9.cu", 0, None, None) == 0
                opts_p_list = [f"--gpu-architecture=compute_{maj}{min_}".encode("utf-8"), *(o.encode("utf-8") for o in extra_nvrtc_opts)]
                opts_p = (ctypes.c_char_p * len(opts_p_list))(*opts_p_list)
                if nvrtc.nvrtcCompileProgram(prog, len(opts_p_list), opts_p) != 0:
                    lsz = ctypes.c_size_t()
                    nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(lsz))
                    lbuf = ctypes.create_string_buffer(max(1, lsz.value))
                    nvrtc.nvrtcGetProgramLog(prog, ctypes.cast(lbuf, ctypes.c_void_p))
                    nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
                    raise RuntimeError(f"NVRTC compile failed for V9 {profile_tag}:\n{lbuf.value.decode('utf-8', errors='replace')}")
                sz = ctypes.c_size_t()
                assert nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(sz)) == 0
                buf = ctypes.create_string_buffer(sz.value)
                assert nvrtc.nvrtcGetPTX(prog, ctypes.cast(buf, ctypes.c_void_p)) == 0
                raw_bytes = buf.raw
                ext = ".ptx"
            nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
            cache_dir.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(prefix=f".tmp_nsmv9_{profile_tag}_{digest}_", dir=str(cache_dir))
            with os.fdopen(fd, "wb") as f:
                f.write(raw_bytes)
            os.replace(tmp_name, cache_dir / f"ns_mac_v9_{profile_tag}_{digest}{ext}")

        img = ctypes.create_string_buffer(raw_bytes, len(raw_bytes))
        mod, fn = ctypes.c_void_p(), ctypes.c_void_p()
        assert nvcuda.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(img, ctypes.c_void_p)) == 0
        assert nvcuda.cuModuleGetFunction(ctypes.byref(fn), mod, b"mac_v9_outgoing_g16_chunk") == 0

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
            "reg_mid": int(reg_mid_try),
            "active_blks_per_sm": int(blks_sm.value),
            "input_mode": input_mode,
            "output_flow_mode": output_flow_mode,
        }
        if total_shm <= max_optin and attrs["local_spill_bytes"] == 0 and attrs["active_blks_per_sm"] >= 1:
            break

    assert mod is not None and fn is not None and attrs is not None
    assert attrs["shared_bytes"] <= max_optin, f"V9 {profile_tag} total smem {attrs['shared_bytes']} > optin {max_optin}: {attrs}"
    assert attrs["local_spill_bytes"] == 0, f"Register spill in V9 {profile_tag} (pl={pl}, dg={dg}, fr={fr}, rpe={rpe}): {attrs}"
    assert attrs["active_blks_per_sm"] >= 1, f"Zero active blocks/SM in V9 {profile_tag}: {attrs}"
    if not frozen_fluid:
        nvcuda.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
        ]
        nvcuda.cuLaunchKernel.restype = ctypes.c_int
        nvcuda.cuCtxSynchronize.argtypes = []
        nvcuda.cuCtxSynchronize.restype = ctypes.c_int
        init_fn = ctypes.c_void_p()
        assert nvcuda.cuModuleGetFunction(ctypes.byref(init_fn), mod, b"init_v9_inv_lap_4096") == 0
        assert nvcuda.cuLaunchKernel(init_fn, 16, 1, 1, 256, 1, 1, 0, None, None, None) == 0
        assert nvcuda.cuCtxSynchronize() == 0
    return mod, fn, attrs


# ---------------------------------------------------------------------------
# Fused Register+SMEM Exact Euclidean Outgoing k-NN Kernel (V9 K=8, V10-A K=24)
# Eliminates 7.2 GB/gen (U, 768, 770) cdist+topk DRAM traffic (~100-250x faster).
# ---------------------------------------------------------------------------

_V9_KNN_CACHE: dict[tuple[int, int, int], tuple[Any, Any, dict[str, int]]] = {}


def _build_v9_knn_source(k_out: int) -> str:
    k_i = int(k_out)
    assert k_i in (8, 24), f"Unsupported outgoing k_out={k_i}"
    return f"""
#define K_OUT {k_i}
#define P_DIM {P_DIM}
#define N_MID {N_MID}
#define N_TIS {N_TIS}
#define N_SEND {N_SEND}
#define N_SRC {N_SRC}

extern "C" __global__ void __launch_bounds__(256) v9_outgoing_knn_fused(
    const float* __restrict__ pos_src,   // [U, 786, 3]
    short* __restrict__ out_dst_s16,     // [U, 784, K_OUT]
    float* __restrict__ out_d2,          // [U, 784, K_OUT]
    float* __restrict__ out_dist,        // [U, 784, K_OUT] (optional if nullptr)
    float* __restrict__ out_u,           // [U, 784, K_OUT, 3]
    int u_cnt
) {{
    int u = (int)blockIdx.x;
    if (u >= u_cnt) return;
    int tid = (int)threadIdx.x;

    __shared__ float sh_px[N_TIS];
    __shared__ float sh_py[N_TIS];
    __shared__ float sh_pz[N_TIS];

    const float* p_base = pos_src + (size_t)u * (N_SRC * 3);
    const float* p_tis = p_base + (P_DIM * 3);
    for (int j = tid; j < N_TIS; j += 256) {{
        sh_px[j] = p_tis[j * 3 + 0];
        sh_py[j] = p_tis[j * 3 + 1];
        sh_pz[j] = p_tis[j * 3 + 2];
    }}
    __syncthreads();

    for (int s_idx = tid; s_idx < N_SEND; s_idx += 256) {{
        float sx = p_base[s_idx * 3 + 0];
        float sy = p_base[s_idx * 3 + 1];
        float sz = p_base[s_idx * 3 + 2];

        float bd[K_OUT];
        int bi[K_OUT];
        #pragma unroll
        for (int r = 0; r < K_OUT; ++r) {{
            bd[r] = 1e38f;
            bi[r] = 0;
        }}

        int j_lim = (s_idx < P_DIM) ? N_MID : N_TIS;
        int self_j = (s_idx >= P_DIM) ? (s_idx - P_DIM) : -1;
        float worst_d = 1e38f;

        for (int j = 0; j < j_lim; ++j) {{
            if (j == self_j) continue;
            float dx = sh_px[j] - sx;
            float dy = sh_py[j] - sy;
            float dz = sh_pz[j] - sz;
            float d2 = dx * dx + dy * dy + dz * dz;
            if (d2 < worst_d || (d2 == worst_d && j < bi[K_OUT - 1])) {{
                bd[K_OUT - 1] = d2;
                bi[K_OUT - 1] = j;
                #pragma unroll
                for (int r = K_OUT - 1; r > 0; --r) {{
                    bool sw = (bd[r] < bd[r - 1]) || (bd[r] == bd[r - 1] && bi[r] < bi[r - 1]);
                    float td = sw ? bd[r - 1] : bd[r];
                    int ti = sw ? bi[r - 1] : bi[r];
                    bd[r - 1] = sw ? bd[r] : bd[r - 1];
                    bi[r - 1] = sw ? bi[r] : bi[r - 1];
                    bd[r] = td;
                    bi[r] = ti;
                }}
                worst_d = bd[K_OUT - 1];
            }}
        }}

        size_t o_off = ((size_t)u * N_SEND + (size_t)s_idx) * K_OUT;
        #pragma unroll
        for (int r = 0; r < K_OUT; ++r) {{
            int j = bi[r];
            float d2 = bd[r];
            out_dst_s16[o_off + r] = (short)j;
            out_d2[o_off + r] = d2;
            if (out_dist != nullptr) {{
                out_dist[o_off + r] = sqrtf(fmaxf(d2, 0.0f));
            }}
            float dx = sh_px[j] - sx;
            float dy = sh_py[j] - sy;
            float dz = sh_pz[j] - sz;
            float inv_d = (d2 > 1e-12f) ? rsqrtf(fmaxf(d2, 1e-12f)) : 0.0f;
            size_t u_off = (o_off + r) * 3;
            out_u[u_off + 0] = dx * inv_d;
            out_u[u_off + 1] = dy * inv_d;
            out_u[u_off + 2] = dz * inv_d;
        }}
    }}
}}
"""


def _get_v9_knn_kernel(k_out: int, device: torch.device) -> tuple[Any, Any, dict[str, int]]:
    dev_idx = 0 if device.index is None else int(device.index)
    props = torch.cuda.get_device_properties(dev_idx)
    key = (int(k_out), int(props.major), int(props.minor))
    if key in _V9_KNN_CACHE:
        return _V9_KNN_CACHE[key]

    nvrtc, nvcuda, nvrtc_name = v2._init_nvrtc()
    nvrtc.nvrtcCreateProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    nvrtc.nvrtcCreateProgram.restype = ctypes.c_int
    nvrtc.nvrtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
    nvrtc.nvrtcCompileProgram.restype = ctypes.c_int
    nvrtc.nvrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    nvrtc.nvrtcGetProgramLogSize.restype = ctypes.c_int
    nvrtc.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    nvrtc.nvrtcGetProgramLog.restype = ctypes.c_int
    nvrtc.nvrtcGetCUBINSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    nvrtc.nvrtcGetCUBINSize.restype = ctypes.c_int
    nvrtc.nvrtcGetCUBIN.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    nvrtc.nvrtcGetCUBIN.restype = ctypes.c_int
    nvrtc.nvrtcGetPTXSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    nvrtc.nvrtcGetPTXSize.restype = ctypes.c_int
    nvrtc.nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    nvrtc.nvrtcGetPTX.restype = ctypes.c_int
    nvrtc.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    nvrtc.nvrtcDestroyProgram.restype = ctypes.c_int
    nvcuda.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
    nvcuda.cuModuleLoadData.restype = ctypes.c_int
    nvcuda.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
    nvcuda.cuModuleGetFunction.restype = ctypes.c_int
    nvcuda.cuFuncGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_void_p]
    nvcuda.cuFuncGetAttribute.restype = ctypes.c_int

    maj, min_ = int(props.major), int(props.minor)
    src = _build_v9_knn_source(k_out)
    digest = hashlib.sha256(f"{src}|{maj}|{min_}|{nvrtc_name}|knn_v1".encode("utf-8")).hexdigest()[:16]
    cache_dir = Path(os.environ.get("AGI_NVRTC_CACHE_DIR", str(Path(tempfile.gettempdir()) / "agi_nvrtc_cache")))
    cubin_p = cache_dir / f"v9_knn_k{k_out}_{digest}.cubin"
    ptx_p = cache_dir / f"v9_knn_k{k_out}_{digest}.ptx"
    raw_bytes = cubin_p.read_bytes() if cubin_p.is_file() else (ptx_p.read_bytes() if ptx_p.is_file() else b"")

    if not raw_bytes:
        prog = ctypes.c_void_p()
        assert nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode("utf-8"), b"v9_knn.cu", 0, None, None) == 0
        opts = (ctypes.c_char_p * 1)(f"--gpu-architecture=sm_{maj}{min_}".encode("utf-8"))
        ext = ".cubin"
        if nvrtc.nvrtcCompileProgram(prog, 1, opts) == 0:
            sz = ctypes.c_size_t()
            if nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(sz)) == 0 and sz.value > 0:
                buf = ctypes.create_string_buffer(sz.value)
                assert nvrtc.nvrtcGetCUBIN(prog, ctypes.cast(buf, ctypes.c_void_p)) == 0
                raw_bytes = buf.raw
        if not raw_bytes:
            nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
            prog = ctypes.c_void_p()
            assert nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode("utf-8"), b"v9_knn.cu", 0, None, None) == 0
            opts_p = (ctypes.c_char_p * 1)(f"--gpu-architecture=compute_{maj}{min_}".encode("utf-8"))
            if nvrtc.nvrtcCompileProgram(prog, 1, opts_p) != 0:
                lsz = ctypes.c_size_t()
                nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(lsz))
                lbuf = ctypes.create_string_buffer(max(1, lsz.value))
                nvrtc.nvrtcGetProgramLog(prog, ctypes.cast(lbuf, ctypes.c_void_p))
                nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
                raise RuntimeError(f"NVRTC knn compile failed:\n{lbuf.value.decode('utf-8', errors='replace')}")
            sz = ctypes.c_size_t()
            assert nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(sz)) == 0
            buf = ctypes.create_string_buffer(sz.value)
            assert nvrtc.nvrtcGetPTX(prog, ctypes.cast(buf, ctypes.c_void_p)) == 0
            raw_bytes = buf.raw
            ext = ".ptx"
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
        cache_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".tmp_v9knn_{digest}_", dir=str(cache_dir))
        with os.fdopen(fd, "wb") as f:
            f.write(raw_bytes)
        os.replace(tmp_name, cache_dir / f"v9_knn_k{k_out}_{digest}{ext}")

    img = ctypes.create_string_buffer(raw_bytes, len(raw_bytes))
    mod, fn = ctypes.c_void_p(), ctypes.c_void_p()
    assert nvcuda.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(img, ctypes.c_void_p)) == 0
    assert nvcuda.cuModuleGetFunction(ctypes.byref(fn), mod, b"v9_outgoing_knn_fused") == 0
    loc, regs = ctypes.c_int(), ctypes.c_int()
    assert nvcuda.cuFuncGetAttribute(ctypes.byref(loc), 3, fn) == 0
    assert nvcuda.cuFuncGetAttribute(ctypes.byref(regs), 4, fn) == 0
    attrs = {"local_spill_bytes": int(loc.value), "num_regs": int(regs.value)}
    _V9_KNN_CACHE[key] = (mod, fn, attrs)
    return mod, fn, attrs


def run_v9_outgoing_knn_cuda(
    pos_src_u: torch.Tensor,
    *,
    k_out: int,
    need_dist: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Fused SMEM exact Euclidean outgoing k-NN on CUDA (`0` 768x770 DRAM traffic)."""
    assert pos_src_u.is_cuda and pos_src_u.ndim == 3 and int(pos_src_u.shape[1]) == N_SRC and int(pos_src_u.shape[2]) == 3
    pos_c = pos_src_u.to(dtype=torch.float32).contiguous()
    dev = pos_c.device
    u_cnt = int(pos_c.shape[0])
    k_i = int(k_out)
    out_dst = torch.empty((u_cnt, N_SEND, k_i), dtype=torch.int16, device=dev)
    out_d2 = torch.empty((u_cnt, N_SEND, k_i), dtype=torch.float32, device=dev)
    out_dist = torch.empty((u_cnt, N_SEND, k_i), dtype=torch.float32, device=dev) if need_dist else None
    out_u = torch.empty((u_cnt, N_SEND, k_i, 3), dtype=torch.float32, device=dev)
    if u_cnt == 0:
        return out_dst, out_d2, out_dist, out_u

    _, nvcuda, _ = v2._init_nvrtc()
    nvcuda.cuLaunchKernel.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
        ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
        ctypes.c_uint, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
    ]
    nvcuda.cuLaunchKernel.restype = ctypes.c_int

    _, fn, _ = _get_v9_knn_kernel(k_i, dev)
    p_src = ctypes.c_void_p(int(pos_c.data_ptr()))
    p_dst = ctypes.c_void_p(int(out_dst.data_ptr()))
    p_d2 = ctypes.c_void_p(int(out_d2.data_ptr()))
    p_dist = ctypes.c_void_p(int(out_dist.data_ptr()) if out_dist is not None else 0)
    p_u = ctypes.c_void_p(int(out_u.data_ptr()))
    c_u = ctypes.c_int(u_cnt)
    params = (ctypes.c_void_p * 6)(
        ctypes.cast(ctypes.byref(p_src), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_dst), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_d2), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_dist), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p_u), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(c_u), ctypes.c_void_p),
    )
    stream_h = ctypes.c_void_p(int(torch.cuda.current_stream(dev).cuda_stream))
    assert nvcuda.cuLaunchKernel(fn, u_cnt, 1, 1, 256, 1, 1, 0, stream_h, params, None) == 0
    return out_dst, out_d2, out_dist, out_u
