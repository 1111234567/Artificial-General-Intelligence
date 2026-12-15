"""Pure-FP32 NVRTC CUDA kernel & GPU backend for T4 Vascular-Router Fluid.

Bit-faithful IEEE-754 FP32 implementation of `t4_vascular_router.run_t4_rollout`:
  - Strict pure FP32 (`allow_tf32=False`, `--fmad=false`, IEEE `tanhf`/`expf`/`logf`/`rsqrtf`).
  - LPT-sorted single-launch block-per-organism rollout on Linux/Colab and WDDM-safe chunking on Windows.
  - Option 2 topology support (`k_syn in (8, 16, 32)`, prioritizing `k_syn=16` with 2 blocks/SM).
  - Full surgical runtime ablation switches (`frozen_fluid`, `no_read_gate`, `no_write_gate`,
    `no_fwd_flow`, `no_modulator`, `no_advect_c`, `zero_force`, `omit_sensory`, `input_pulse`).
"""

from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import torch

_LAB_DIR = Path(__file__).resolve().parent
if str(_LAB_DIR) not in sys.path:
    sys.path.insert(0, str(_LAB_DIR))

from t3_nvrtc_kernel import (  # noqa: E402
    ACTION_DIM,
    ALL_T3_GPU_PROFILES as ALL_T4_GPU_PROFILES,
    CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,
    CU_FUNC_ATTRIBUTE_NUM_REGS,
    CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
    CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
    MAC_CELLS,
    MAC_N,
    PORT_DIM,
    _format_c_1d,
    _init_nvrtc,
    _pack_state_mL_aL,
    _spectral_tables_np,
    _unpack_state_mL_aL,
    build_t3_gumbel_stream as build_t4_gumbel_stream,
    enforce_pure_fp32,
    query_max_shared_optin,
    recommended_parallel_seeds,
    resolve_t3_gpu_profile as resolve_t4_gpu_profile,
    suggest_t3_chunk_trials as suggest_t4_chunk_trials,
)


_T4_KERNEL_CACHE: dict[tuple[Any, ...], tuple[ctypes.c_void_p, ctypes.c_void_p, dict[str, Any]]] = {}


def _t4_layout_candidates(n_mid: int, k_syn: int) -> list[tuple[int, int, int, int]]:
    """Return ordered `(tpn, reg_wek, block_threads, min_blks)` candidates for `(n_mid, k_syn)`."""
    if k_syn not in (8, 16, 32):
        raise ValueError(f"Unsupported k_syn={k_syn} for T4 CUDA kernel (expected 8, 16, or 32)")
    cands: list[tuple[int, int, int, int]] = []
    if k_syn == 32:
        if (n_mid * 4) % 32 == 0 and n_mid * 4 <= 1024:
            cands.append((4, 1, max(256, n_mid * 4), 1))
        if (n_mid * 2) % 32 == 0 and n_mid * 2 <= 1024:
            cands.append((2, 1, max(256, n_mid * 2), 1))
            cands.append((2, 0, max(256, n_mid * 2), 2))
            cands.append((2, 0, max(256, n_mid * 2), 1))
        if n_mid % 32 == 0 and n_mid <= 1024:
            cands.append((1, 0, max(256, n_mid), 1))
    elif k_syn == 16:
        if (n_mid * 2) % 32 == 0 and n_mid * 2 <= 1024:
            cands.append((2, 1, max(256, n_mid * 2), 2))
            cands.append((2, 1, max(256, n_mid * 2), 1))
            cands.append((2, 0, max(256, n_mid * 2), 2))
            cands.append((2, 0, max(256, n_mid * 2), 1))
        if n_mid % 32 == 0 and n_mid <= 1024:
            cands.append((1, 0, max(256, n_mid), 2))
            cands.append((1, 0, max(256, n_mid), 1))
    else:  # k_syn == 8
        if n_mid % 32 == 0 and n_mid <= 1024:
            cands.append((1, 1, max(256, n_mid), 2))
        if (n_mid * 2) % 32 == 0 and n_mid * 2 <= 1024:
            cands.append((2, 1, max(256, n_mid * 2), 1))
        if n_mid % 32 == 0 and n_mid <= 1024:
            cands.append((1, 0, max(256, n_mid), 2))
            cands.append((1, 0, max(256, n_mid), 1))
    if not cands:
        raise ValueError(f"Cannot tile n_mid={n_mid}, k_syn={k_syn} cleanly into 32-thread warps")
    return cands


def build_t4_cuda_source(
    *,
    max_mid: int = 192,
    k_syn: int = 16,
    tpn: int = 2,
    reg_wek: int = 1,
    block_threads: int = 384,
    min_blks: int = 2,
    plastic: int = 1,
    frozen_fluid: int = 0,
) -> str:
    """Build pure-FP32 CUDA C++ source for `t4_rollout_chunk`."""
    assert k_syn % tpn == 0
    assert (max_mid * tpn) % 32 == 0
    assert (ACTION_DIM * k_syn) % 32 == 0
    assert block_threads >= max(256, max_mid * tpn, ACTION_DIM * k_syn)
    edges_per_t = k_syn // tpn
    max_tis = max_mid + ACTION_DIM
    max_src = PORT_DIM + max_tis

    sp = _spectral_tables_np()
    spec_consts = "\n".join(
        [
            _format_c_1d(sp["lam_n"], "c_lam_N"),
            _format_c_1d(sp["lam_d"], "c_lam_D"),
            _format_c_1d(sp["dx_eig"], "c_dx_eig"),
        ]
    )

    defs = f"""
#define PLASTIC {int(bool(plastic))}
#define FROZEN_FLUID {int(bool(frozen_fluid))}
#define REG_WEK {int(bool(reg_wek))}
#define MAX_MID {int(max_mid)}
#define K_SYN {int(k_syn)}
#define TPN {int(tpn)}
#define EDGES_PER_T {int(edges_per_t)}
#define BLOCK_THREADS {int(block_threads)}
#define MIN_BLKS {int(min_blks)}
#define NUM_WARPS (BLOCK_THREADS >> 5)
#define PORT_DIM 16
#define ACTION_DIM 4
#define MAX_TIS {int(max_tis)}
#define MAX_SRC {int(max_src)}
#define MAC_N 8
#define MAC_CELLS 512

#define FIXED_C_S 1.0f
#define FIXED_GAMMA_P 0.05f
#define FIXED_J_SAT 0.1f
#define FIXED_V_SAT 0.05f

#define ISQ8 0.35355339059327376f
#define C8_1 0.46193976625564338f
#define C8_3 0.19134171618254489f
#define C16_1 0.49039264020161522f
#define C16_3 0.41573480615127262f
#define C16_5 0.27778511650980111f
#define C16_7 0.09754516100806413f
"""

    helpers = r"""
__device__ __forceinline__ int mac_idx(int ix, int iy, int iz) {
    return (ix << 6) | (iy << 3) | iz;
}

__device__ __forceinline__ float get_vx(const float* sh_vx, int ix, int iy, int iz) {
    if (ix <= 0 || ix >= 8) return 0.0f;
    iy = min(7, max(0, iy));
    iz = min(7, max(0, iz));
    return sh_vx[mac_idx(ix, iy, iz)];
}

__device__ __forceinline__ float get_vy(const float* sh_vy, int ix, int iy, int iz) {
    if (iy <= 0 || iy >= 8) return 0.0f;
    ix = min(7, max(0, ix));
    iz = min(7, max(0, iz));
    return sh_vy[mac_idx(ix, iy, iz)];
}

__device__ __forceinline__ float get_vz(const float* sh_vz, int ix, int iy, int iz) {
    if (iz <= 0 || iz >= 8) return 0.0f;
    ix = min(7, max(0, ix));
    iy = min(7, max(0, iy));
    return sh_vz[mac_idx(ix, iy, iz)];
}

__device__ __forceinline__ float sample_vx(const float* sh_vx, float x, float y, float z) {
    float sx = fminf(8.0f, fmaxf(0.0f, x * 8.0f));
    int i0 = min(7, max(0, (int)floorf(sx)));
    float tx = sx - (float)i0;
    int i1 = i0 + 1;

    float sy = fminf(7.0f, fmaxf(0.0f, y * 8.0f - 0.5f));
    int j0 = min(6, max(0, (int)floorf(sy)));
    float ty = sy - (float)j0;
    int j1 = j0 + 1;

    float sz = fminf(7.0f, fmaxf(0.0f, z * 8.0f - 0.5f));
    int k0 = min(6, max(0, (int)floorf(sz)));
    float tz = sz - (float)k0;
    int k1 = k0 + 1;

    float wx0 = 1.0f - tx, wy0 = 1.0f - ty, wz0 = 1.0f - tz;
    float v00 = wz0 * get_vx(sh_vx, i0, j0, k0) + tz * get_vx(sh_vx, i0, j0, k1);
    float v01 = wz0 * get_vx(sh_vx, i0, j1, k0) + tz * get_vx(sh_vx, i0, j1, k1);
    float v10 = wz0 * get_vx(sh_vx, i1, j0, k0) + tz * get_vx(sh_vx, i1, j0, k1);
    float v11 = wz0 * get_vx(sh_vx, i1, j1, k0) + tz * get_vx(sh_vx, i1, j1, k1);
    return wx0 * (wy0 * v00 + ty * v01) + tx * (wy0 * v10 + ty * v11);
}

__device__ __forceinline__ float sample_vy(const float* sh_vy, float x, float y, float z) {
    float sx = fminf(7.0f, fmaxf(0.0f, x * 8.0f - 0.5f));
    int i0 = min(6, max(0, (int)floorf(sx)));
    float tx = sx - (float)i0;
    int i1 = i0 + 1;

    float sy = fminf(8.0f, fmaxf(0.0f, y * 8.0f));
    int j0 = min(7, max(0, (int)floorf(sy)));
    float ty = sy - (float)j0;
    int j1 = j0 + 1;

    float sz = fminf(7.0f, fmaxf(0.0f, z * 8.0f - 0.5f));
    int k0 = min(6, max(0, (int)floorf(sz)));
    float tz = sz - (float)k0;
    int k1 = k0 + 1;

    float wx0 = 1.0f - tx, wy0 = 1.0f - ty, wz0 = 1.0f - tz;
    float v00 = wz0 * get_vy(sh_vy, i0, j0, k0) + tz * get_vy(sh_vy, i0, j0, k1);
    float v01 = wz0 * get_vy(sh_vy, i0, j1, k0) + tz * get_vy(sh_vy, i0, j1, k1);
    float v10 = wz0 * get_vy(sh_vy, i1, j0, k0) + tz * get_vy(sh_vy, i1, j0, k1);
    float v11 = wz0 * get_vy(sh_vy, i1, j1, k0) + tz * get_vy(sh_vy, i1, j1, k1);
    return wx0 * (wy0 * v00 + ty * v01) + tx * (wy0 * v10 + ty * v11);
}

__device__ __forceinline__ float sample_vz(const float* sh_vz, float x, float y, float z) {
    float sx = fminf(7.0f, fmaxf(0.0f, x * 8.0f - 0.5f));
    int i0 = min(6, max(0, (int)floorf(sx)));
    float tx = sx - (float)i0;
    int i1 = i0 + 1;

    float sy = fminf(7.0f, fmaxf(0.0f, y * 8.0f - 0.5f));
    int j0 = min(6, max(0, (int)floorf(sy)));
    float ty = sy - (float)j0;
    int j1 = j0 + 1;

    float sz = fminf(8.0f, fmaxf(0.0f, z * 8.0f));
    int k0 = min(7, max(0, (int)floorf(sz)));
    float tz = sz - (float)k0;
    int k1 = k0 + 1;

    float wx0 = 1.0f - tx, wy0 = 1.0f - ty, wz0 = 1.0f - tz;
    float v00 = wz0 * get_vz(sh_vz, i0, j0, k0) + tz * get_vz(sh_vz, i0, j0, k1);
    float v01 = wz0 * get_vz(sh_vz, i0, j1, k0) + tz * get_vz(sh_vz, i0, j1, k1);
    float v10 = wz0 * get_vz(sh_vz, i1, j0, k0) + tz * get_vz(sh_vz, i1, j0, k1);
    float v11 = wz0 * get_vz(sh_vz, i1, j1, k0) + tz * get_vz(sh_vz, i1, j1, k1);
    return wx0 * (wy0 * v00 + ty * v01) + tx * (wy0 * v10 + ty * v11);
}

__device__ __forceinline__ float sample_cell_c(const float* sh_c, float x, float y, float z) {
    float sx = fminf(7.0f, fmaxf(0.0f, x * 8.0f - 0.5f));
    int i0 = min(6, max(0, (int)floorf(sx)));
    float tx = sx - (float)i0;
    int i1 = i0 + 1;

    float sy = fminf(7.0f, fmaxf(0.0f, y * 8.0f - 0.5f));
    int j0 = min(6, max(0, (int)floorf(sy)));
    float ty = sy - (float)j0;
    int j1 = j0 + 1;

    float sz = fminf(7.0f, fmaxf(0.0f, z * 8.0f - 0.5f));
    int k0 = min(6, max(0, (int)floorf(sz)));
    float tz = sz - (float)k0;
    int k1 = k0 + 1;

    float wx0 = 1.0f - tx, wy0 = 1.0f - ty, wz0 = 1.0f - tz;
    float v00 = wz0 * sh_c[mac_idx(i0, j0, k0)] + tz * sh_c[mac_idx(i0, j0, k1)];
    float v01 = wz0 * sh_c[mac_idx(i0, j1, k0)] + tz * sh_c[mac_idx(i0, j1, k1)];
    float v10 = wz0 * sh_c[mac_idx(i1, j0, k0)] + tz * sh_c[mac_idx(i1, j0, k1)];
    float v11 = wz0 * sh_c[mac_idx(i1, j1, k0)] + tz * sh_c[mac_idx(i1, j1, k1)];
    return wx0 * (wy0 * v00 + ty * v01) + tx * (wy0 * v10 + ty * v11);
}

__device__ __forceinline__ void p2g_scalar_cell(
    float px, float py, float pz,
    float q,
    float* sh_dst
) {
    float sx = fminf(7.0f, fmaxf(0.0f, px * 8.0f - 0.5f));
    int i0 = min(6, max(0, (int)floorf(sx)));
    float tx = sx - (float)i0;
    int i1 = i0 + 1;

    float sy = fminf(7.0f, fmaxf(0.0f, py * 8.0f - 0.5f));
    int j0 = min(6, max(0, (int)floorf(sy)));
    float ty = sy - (float)j0;
    int j1 = j0 + 1;

    float sz = fminf(7.0f, fmaxf(0.0f, pz * 8.0f - 0.5f));
    int k0 = min(6, max(0, (int)floorf(sz)));
    float tz = sz - (float)k0;
    int k1 = k0 + 1;

    float wx0 = 1.0f - tx, wy0 = 1.0f - ty, wz0 = 1.0f - tz;
    float w00 = wx0 * wy0, w01 = wx0 * ty, w10 = tx * wy0, w11 = tx * ty;
    atomicAdd(&sh_dst[mac_idx(i0, j0, k0)], (w00 * wz0) * q);
    atomicAdd(&sh_dst[mac_idx(i0, j0, k1)], (w00 * tz)  * q);
    atomicAdd(&sh_dst[mac_idx(i0, j1, k0)], (w01 * wz0) * q);
    atomicAdd(&sh_dst[mac_idx(i0, j1, k1)], (w01 * tz)  * q);
    atomicAdd(&sh_dst[mac_idx(i1, j0, k0)], (w10 * wz0) * q);
    atomicAdd(&sh_dst[mac_idx(i1, j0, k1)], (w10 * tz)  * q);
    atomicAdd(&sh_dst[mac_idx(i1, j1, k0)], (w11 * wz0) * q);
    atomicAdd(&sh_dst[mac_idx(i1, j1, k1)], (w11 * tz)  * q);
}

__device__ __forceinline__ void p2g_force_cell(
    float px, float py, float pz,
    float fx, float fy, float fz,
    float* sh_fc_x, float* sh_fc_y, float* sh_fc_z
) {
    float sx = fminf(7.0f, fmaxf(0.0f, px * 8.0f - 0.5f));
    int i0 = min(6, max(0, (int)floorf(sx)));
    float tx = sx - (float)i0;
    int i1 = i0 + 1;

    float sy = fminf(7.0f, fmaxf(0.0f, py * 8.0f - 0.5f));
    int j0 = min(6, max(0, (int)floorf(sy)));
    float ty = sy - (float)j0;
    int j1 = j0 + 1;

    float sz = fminf(7.0f, fmaxf(0.0f, pz * 8.0f - 0.5f));
    int k0 = min(6, max(0, (int)floorf(sz)));
    float tz = sz - (float)k0;
    int k1 = k0 + 1;

    float wx0 = 1.0f - tx, wy0 = 1.0f - ty, wz0 = 1.0f - tz;
    float w00 = wx0 * wy0, w01 = wx0 * ty, w10 = tx * wy0, w11 = tx * ty;
    float ws[8] = {
        w00 * wz0, w00 * tz, w01 * wz0, w01 * tz,
        w10 * wz0, w10 * tz, w11 * wz0, w11 * tz
    };
    int idxs[8] = {
        mac_idx(i0, j0, k0), mac_idx(i0, j0, k1),
        mac_idx(i0, j1, k0), mac_idx(i0, j1, k1),
        mac_idx(i1, j0, k0), mac_idx(i1, j0, k1),
        mac_idx(i1, j1, k0), mac_idx(i1, j1, k1)
    };
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        float w = ws[c];
        int id = idxs[c];
        atomicAdd(&sh_fc_x[id], w * fx);
        atomicAdd(&sh_fc_y[id], w * fy);
        atomicAdd(&sh_fc_z[id], w * fz);
    }
}

__device__ __forceinline__ void dct2_fwd(float r[8]) {
    float p0 = r[0] + r[7], p1 = r[1] + r[6], p2 = r[2] + r[5], p3 = r[3] + r[4];
    float m0 = r[0] - r[7], m1 = r[1] - r[6], m2 = r[2] - r[5], m3 = r[3] - r[4];
    float ep0 = p0 + p3, ep1 = p1 + p2, em0 = p0 - p3, em1 = p1 - p2;
    r[0] = (ep0 + ep1) * ISQ8;
    r[4] = (ep0 - ep1) * ISQ8;
    r[2] = C8_1 * em0 + C8_3 * em1;
    r[6] = C8_3 * em0 - C8_1 * em1;
    r[1] = C16_1 * m0 + C16_3 * m1 + C16_5 * m2 + C16_7 * m3;
    r[3] = C16_3 * m0 - C16_7 * m1 - C16_1 * m2 - C16_5 * m3;
    r[5] = C16_5 * m0 - C16_1 * m1 + C16_7 * m2 + C16_3 * m3;
    r[7] = C16_7 * m0 - C16_5 * m1 + C16_3 * m2 - C16_1 * m3;
}

__device__ __forceinline__ void dct2_inv(float r[8]) {
    float ep0 = (r[0] + r[4]) * ISQ8;
    float ep1 = (r[0] - r[4]) * ISQ8;
    float em0 = C8_1 * r[2] + C8_3 * r[6];
    float em1 = C8_3 * r[2] - C8_1 * r[6];
    float p0 = ep0 + em0, p3 = ep0 - em0;
    float p1 = ep1 + em1, p2 = ep1 - em1;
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

__device__ __noinline__ void mac_box_spectral_solve(
    int tid,
    float mv,
    float* sh_tmp_x,
    float* sh_tmp_y,
    float* sh_tmp_z,
    float* sh_vx,
    float* sh_vy,
    float* sh_vz,
    float* sh_p
) {
    if (tid < 256) {
        int f = tid >> 6;
        int line = tid & 63;
        int base = line << 3;
        const float* src_ptr = (f == 0) ? sh_tmp_x : ((f == 1) ? sh_tmp_y : ((f == 2) ? sh_tmp_z : sh_p));
        float*       dst_ptr = (f == 0) ? sh_vx    : ((f == 1) ? sh_vy    : ((f == 2) ? sh_vz    : sh_p));
        float r[8];
        #pragma unroll
        for (int t = 0; t < 8; ++t) r[t] = src_ptr[base | t];
        if (f == 2) { r[0] = 0.0f; dst1_sym(r); } else { dct2_fwd(r); }
        #pragma unroll
        for (int t = 0; t < 8; ++t) dst_ptr[base | t] = r[t];
    }
    __syncthreads();

    if (tid < 256) {
        int f = tid >> 6;
        int line = tid & 63;
        int base = ((line >> 3) << 6) | (line & 7);
        float* ptr = (f == 0) ? sh_vx : ((f == 1) ? sh_vy : ((f == 2) ? sh_vz : sh_p));
        float r[8];
        #pragma unroll
        for (int t = 0; t < 8; ++t) r[t] = ptr[base | (t << 3)];
        if (f == 1) { r[0] = 0.0f; dst1_sym(r); } else { dct2_fwd(r); }
        #pragma unroll
        for (int t = 0; t < 8; ++t) ptr[base | (t << 3)] = r[t];
    }
    __syncthreads();

    if (tid < 256) {
        int f = tid >> 6;
        int line = tid & 63;
        int ky = line >> 3, kz = line & 7;
        float* ptr = (f == 0) ? sh_vx : ((f == 1) ? sh_vy : ((f == 2) ? sh_vz : sh_p));
        float r[8];
        #pragma unroll
        for (int t = 0; t < 8; ++t) r[t] = ptr[(t << 6) | line];
        if (f == 0) {
            r[0] = 0.0f;
            dst1_sym(r);
            float base_l = c_lam_N[ky] + c_lam_N[kz];
            #pragma unroll
            for (int m = 1; m < 8; ++m) r[m] = r[m] / (1.0f + mv * (c_lam_D[m - 1] + base_l));
        } else if (f == 1) {
            dct2_fwd(r);
            if (ky == 0) {
                #pragma unroll
                for (int m = 0; m < 8; ++m) r[m] = 0.0f;
            } else {
                float base_l = c_lam_D[ky - 1] + c_lam_N[kz];
                #pragma unroll
                for (int m = 0; m < 8; ++m) r[m] = r[m] / (1.0f + mv * (c_lam_N[m] + base_l));
            }
        } else if (f == 2) {
            dct2_fwd(r);
            if (kz == 0) {
                #pragma unroll
                for (int m = 0; m < 8; ++m) r[m] = 0.0f;
            } else {
                float base_l = c_lam_N[ky] + c_lam_D[kz - 1];
                #pragma unroll
                for (int m = 0; m < 8; ++m) r[m] = r[m] / (1.0f + mv * (c_lam_N[m] + base_l));
            }
        } else {
            dct2_fwd(r);
        }
        #pragma unroll
        for (int t = 0; t < 8; ++t) ptr[(t << 6) | line] = r[t];
    }
    __syncthreads();

    for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
        int kx = c >> 6, ky = (c >> 3) & 7, kz = c & 7;
        float dv = (kx >= 1 ? c_dx_eig[kx - 1] * sh_vx[c] : 0.0f)
                 + (ky >= 1 ? c_dx_eig[ky - 1] * sh_vy[c] : 0.0f)
                 + (kz >= 1 ? c_dx_eig[kz - 1] * sh_vz[c] : 0.0f);
        float ap = sh_p[c];
        float q_h;
        if (c == 0) {
            q_h = ap;
        } else {
            float lam = c_lam_N[kx] + c_lam_N[ky] + c_lam_N[kz];
            q_h = (ap - FIXED_C_S * dv) / (1.0f + (FIXED_C_S * FIXED_C_S) * lam);
        }
        sh_tmp_x[c] = q_h;
    }
    __syncthreads();

    if (tid < 256) {
        int f = tid >> 6;
        int line = tid & 63;
        int ky = line >> 3, kz = line & 7;
        float* ptr = (f == 0) ? sh_vx : ((f == 1) ? sh_vy : ((f == 2) ? sh_vz : sh_p));
        float r[8];
        if (f == 0) {
            r[0] = 0.0f;
            #pragma unroll
            for (int m = 1; m < 8; ++m) {
                int idx = (m << 6) | line;
                r[m] = ptr[idx] + FIXED_C_S * c_dx_eig[m - 1] * sh_tmp_x[idx];
            }
            dst1_sym(r);
        } else if (f == 1) {
            if (ky == 0) {
                #pragma unroll
                for (int m = 0; m < 8; ++m) r[m] = 0.0f;
            } else {
                float gky = FIXED_C_S * c_dx_eig[ky - 1];
                #pragma unroll
                for (int m = 0; m < 8; ++m) {
                    int idx = (m << 6) | line;
                    r[m] = ptr[idx] + gky * sh_tmp_x[idx];
                }
                dct2_inv(r);
            }
        } else if (f == 2) {
            if (kz == 0) {
                #pragma unroll
                for (int m = 0; m < 8; ++m) r[m] = 0.0f;
            } else {
                float gkz = FIXED_C_S * c_dx_eig[kz - 1];
                #pragma unroll
                for (int m = 0; m < 8; ++m) {
                    int idx = (m << 6) | line;
                    r[m] = ptr[idx] + gkz * sh_tmp_x[idx];
                }
                dct2_inv(r);
            }
        } else {
            #pragma unroll
            for (int m = 0; m < 8; ++m) r[m] = sh_tmp_x[(m << 6) | line];
            dct2_inv(r);
        }
        #pragma unroll
        for (int t = 0; t < 8; ++t) ptr[(t << 6) | line] = r[t];
    }
    __syncthreads();

    if (tid < 256) {
        int f = tid >> 6;
        int line = tid & 63;
        int base = ((line >> 3) << 6) | (line & 7);
        float* ptr = (f == 0) ? sh_vx : ((f == 1) ? sh_vy : ((f == 2) ? sh_vz : sh_p));
        float r[8];
        #pragma unroll
        for (int t = 0; t < 8; ++t) r[t] = ptr[base | (t << 3)];
        if (f == 1) {
            r[0] = 0.0f;
            dst1_sym(r);
            r[0] = 0.0f;
        } else {
            dct2_inv(r);
            if ((f == 0 && (line >> 3) == 0) || (f == 2 && (line & 7) == 0)) {
                #pragma unroll
                for (int t = 0; t < 8; ++t) r[t] = 0.0f;
            }
        }
        #pragma unroll
        for (int t = 0; t < 8; ++t) ptr[base | (t << 3)] = r[t];
    }
    __syncthreads();

    if (tid < 256) {
        int f = tid >> 6;
        int line = tid & 63;
        int base = line << 3;
        float* ptr = (f == 0) ? sh_vx : ((f == 1) ? sh_vy : ((f == 2) ? sh_vz : sh_p));
        float r[8];
        #pragma unroll
        for (int t = 0; t < 8; ++t) r[t] = ptr[base | t];
        if (f == 2) {
            r[0] = 0.0f;
            dst1_sym(r);
            r[0] = 0.0f;
        } else {
            dct2_inv(r);
            if ((f == 0 && (line >> 3) == 0) || (f == 1 && (line & 7) == 0)) {
                #pragma unroll
                for (int t = 0; t < 8; ++t) r[t] = 0.0f;
            }
        }
        #pragma unroll
        for (int t = 0; t < 8; ++t) ptr[base | t] = r[t];
    }
    __syncthreads();
}

__device__ __noinline__ void mac_box_modulator_step_dev(
    int tid,
    bool advect,
    float ma,
    float mu_diff_c,
    float gamma_step,
    bool has_inj,
    float* sh_grid_c,
    const float* sh_vx,
    const float* sh_vy,
    const float* sh_vz,
    const float* sh_inj,
    float* sh_tmp_c
) {
    for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
        if (advect) {
            int ix = c >> 6, iy = (c >> 3) & 7, iz = c & 7;
            float xc = ((float)ix + 0.5f) * 0.125f;
            float yc = ((float)iy + 0.5f) * 0.125f;
            float zc = ((float)iz + 0.5f) * 0.125f;
            float vx_c = 0.5f * (get_vx(sh_vx, ix, iy, iz) + get_vx(sh_vx, ix + 1, iy, iz));
            float vy_c = 0.5f * (get_vy(sh_vy, ix, iy, iz) + get_vy(sh_vy, ix, iy + 1, iz));
            float vz_c = 0.5f * (get_vz(sh_vz, ix, iy, iz) + get_vz(sh_vz, ix, iy, iz + 1));
            float xs = fminf(0.9375f, fmaxf(0.0625f, xc - ma * vx_c));
            float ys = fminf(0.9375f, fmaxf(0.0625f, yc - ma * vy_c));
            float zs = fminf(0.9375f, fmaxf(0.0625f, zc - ma * vz_c));
            sh_tmp_c[c] = sample_cell_c(sh_grid_c, xs, ys, zs);
        } else {
            sh_tmp_c[c] = sh_grid_c[c];
        }
    }
    __syncthreads();

    float om_g = 1.0f - gamma_step;
    for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
        int ix = c >> 6, iy = (c >> 3) & 7, iz = c & 7;
        float cc = sh_tmp_c[c];
        float cxm = sh_tmp_c[mac_idx(max(0, ix - 1), iy, iz)];
        float cxp = sh_tmp_c[mac_idx(min(7, ix + 1), iy, iz)];
        float cym = sh_tmp_c[mac_idx(ix, max(0, iy - 1), iz)];
        float cyp = sh_tmp_c[mac_idx(ix, min(7, iy + 1), iz)];
        float czm = sh_tmp_c[mac_idx(ix, iy, max(0, iz - 1))];
        float czp = sh_tmp_c[mac_idx(ix, iy, min(7, iz + 1))];
        float c_diff = cc + mu_diff_c * (cxm + cxp + cym + cyp + czm + czp - 6.0f * cc);
        sh_grid_c[c] = om_g * c_diff + (has_inj ? sh_inj[c] : 0.0f);
    }
    __syncthreads();
}
"""

    kernel = r"""
extern "C" __global__ void __launch_bounds__(BLOCK_THREADS, MIN_BLKS) t4_rollout_chunk(
    int k_start,
    int k_end,
    int k_offset,
    int B,
    int n_mid,
    int n_tis,
    int b_unit,
    int input_pulse,
    int omit_sensory,
    int no_read_gate,
    int no_write_gate,
    int no_fwd_flow,
    int no_modulator,
    int no_advect_c,
    int zero_force,
    int use_gumbel,
    int g_b,
    int paired_halves,
    int has_shuf,
    int fluid_substeps,
    int mod_steps,
    float r_hit,
    float r_miss,
    float r_off,
    float mid_glob_weight,
    const int* __restrict__ blk_order,
    const int* __restrict__ geom_id_b,
    const int* __restrict__ d_ticks_b,
    const float* __restrict__ obs_eff,
    const int* __restrict__ tgt_unit,
    const unsigned char* __restrict__ rdy_unit,
    const unsigned char* __restrict__ rdy_any_k,
    const float* __restrict__ gumbel_all,
    const float* __restrict__ shuf_r,
    const float* __restrict__ pos_tis_u,
    const float4* __restrict__ syn_u4_mL,
    const float* __restrict__ k_syn_mL,
    const float4* __restrict__ syn_u4_aL,
    const float* __restrict__ k_syn_aL,
    const float* __restrict__ a_act_b,
    const float* __restrict__ lam_u_b,
    const float* __restrict__ temp_act_b,
    const float* __restrict__ eta_w_b,
    const float* __restrict__ lam_w_b,
    const float* __restrict__ lam_e_trial_b,
    const float* __restrict__ lam_ubar_b,
    const float* __restrict__ lam_r_b,
    const float* __restrict__ nu_b,
    const float* __restrict__ mu_visc_b,
    const float* __restrict__ mu_adv_b,
    const float* __restrict__ c_f_b,
    const float* __restrict__ c_v2u_b,
    const float* __restrict__ alpha_read_b,
    const float* __restrict__ beta_read_b,
    const float* __restrict__ beta_write_b,
    const float* __restrict__ gamma_c_b,
    const float* __restrict__ mu_diff_c_b,
    const float* __restrict__ beta_mod_b,
    float* __restrict__ W_mL,
    float* __restrict__ e_mL,
    float* __restrict__ W_aL,
    float* __restrict__ e_aL,
    float* __restrict__ g_u,
    float* __restrict__ g_h,
    float* __restrict__ g_u_bar,
    float* __restrict__ g_v_rms,
    float* __restrict__ g_c_rms,
    float* __restrict__ g_vel_x,
    float* __restrict__ g_vel_y,
    float* __restrict__ g_vel_z,
    float* __restrict__ g_c_node,
    float* __restrict__ g_grid_p,
    float* __restrict__ g_grid_vx,
    float* __restrict__ g_grid_vy,
    float* __restrict__ g_grid_vz,
    float* __restrict__ g_grid_c,
    float* __restrict__ g_r_bar,
    float* __restrict__ g_r_sum,
    float* __restrict__ g_rdy_cnt,
    float* __restrict__ g_dead_cnt,
    double* __restrict__ g_c_rms_sum,
    float* __restrict__ rec_rew,
    unsigned char* __restrict__ rec_cm,
    unsigned char* __restrict__ rec_ht
) {
    int blk = (int)blockIdx.x;
    if (blk >= B) return;
    int b = blk_order ? blk_order[blk] : blk;
    int tid = (int)threadIdx.x;

    __shared__ float sh_src[2][MAX_SRC];
    __shared__ float sh_u[MAX_TIS];
    __shared__ float sh_h[MAX_TIS];
    __shared__ float sh_u_bar[MAX_TIS];
    __shared__ float sh_v_rms[MAX_TIS];
    __shared__ float sh_c_rms[MAX_TIS];
    __shared__ float sh_vel_x[MAX_TIS];
    __shared__ float sh_vel_y[MAX_TIS];
    __shared__ float sh_vel_z[MAX_TIS];
    __shared__ float sh_c_node[MAX_TIS];
    __shared__ float sh_u_flow[MAX_TIS];
    __shared__ float sh_f_acc_x[MAX_TIS];
    __shared__ float sh_f_acc_y[MAX_TIS];
    __shared__ float sh_f_acc_z[MAX_TIS];
    __shared__ float sh_ms_i[MAX_TIS];
    __shared__ int   sh_has_drive[MAX_TIS];
    __shared__ float sh_red_w[NUM_WARPS];

    __shared__ float sh_mw[ACTION_DIM * K_SYN];
    __shared__ float sh_mk[ACTION_DIM * K_SYN];
    __shared__ float sh_me[ACTION_DIM * K_SYN];
    __shared__ float sh_mc[ACTION_DIM * K_SYN];
    __shared__ float sh_mgr[ACTION_DIM * K_SYN];
    __shared__ float sh_mgw[ACTION_DIM * K_SYN];

#if !FROZEN_FLUID
    __shared__ float sh_grid_p[MAC_CELLS];
    __shared__ float sh_grid_vx[MAC_CELLS];
    __shared__ float sh_grid_vy[MAC_CELLS];
    __shared__ float sh_grid_vz[MAC_CELLS];
    __shared__ float sh_grid_c[MAC_CELLS];
    __shared__ float sh_fcx[MAC_CELLS];
    __shared__ float sh_fcy[MAC_CELLS];
    __shared__ float sh_fcz[MAC_CELLS];
    __shared__ float sh_tmp_pool[3 * MAC_CELLS];
    #define sh_tmp_x (sh_tmp_pool)
    #define sh_tmp_y (sh_tmp_pool + MAC_CELLS)
    #define sh_tmp_z (sh_tmp_pool + 2 * MAC_CELLS)
#endif

    __shared__ float sh_a_act, sh_lam_u, sh_temp_act, sh_eta_w, sh_lam_w;
    __shared__ float sh_lam_e_trial, sh_lam_ubar, sh_lam_r;
    __shared__ float sh_nu, sh_mu_visc, sh_mu_adv, sh_c_f, sh_c_v2u;
    __shared__ float sh_alpha_read, sh_beta_read, sh_beta_write;
    __shared__ float sh_gamma_c, sh_mu_diff_c, sh_beta_mod;
    __shared__ float sh_inv_dticks;
    __shared__ float sh_r_bar, sh_r_sum, sh_rdy_cnt, sh_dead_cnt;
    __shared__ float sh_delta;
    __shared__ float sh_dm[ACTION_DIM];
    __shared__ int sh_act, sh_valid_rdy, sh_do_upd, sh_g, sh_ww, sh_dticks;
    __shared__ double sh_c_rms_sum;

    if (tid == 0) {
        sh_g = geom_id_b[b];
        sh_ww = b % b_unit;
        int dt = d_ticks_b[b];
        sh_dticks = dt;
        sh_inv_dticks = 1.0f / (float)dt;
        sh_a_act = a_act_b[b];
        sh_lam_u = lam_u_b[b];
        sh_temp_act = temp_act_b[b];
        sh_eta_w = eta_w_b[b];
        sh_lam_w = lam_w_b[b];
        sh_lam_e_trial = lam_e_trial_b[b];
        sh_lam_ubar = lam_ubar_b[b];
        sh_lam_r = lam_r_b[b];
        sh_nu = nu_b[b];
        sh_mu_visc = mu_visc_b[b];
        sh_mu_adv = mu_adv_b[b];
        sh_c_f = c_f_b[b];
        sh_c_v2u = c_v2u_b[b];
        sh_alpha_read = alpha_read_b[b];
        sh_beta_read = beta_read_b[b];
        sh_beta_write = beta_write_b[b];
        sh_gamma_c = gamma_c_b[b];
        sh_mu_diff_c = mu_diff_c_b[b];
        sh_beta_mod = beta_mod_b[b];
        sh_r_bar = g_r_bar[b];
        sh_r_sum = 0.0f;
        sh_rdy_cnt = 0.0f;
        sh_dead_cnt = 0.0f;
        sh_c_rms_sum = 0.0;
    }
    __syncthreads();

    int g = sh_g;
    int ww = sh_ww;
    int my_d_ticks = sh_dticks;
    int n_mid_t = n_mid * TPN;
    int a_edges = ACTION_DIM * K_SYN;
    int g_mbase = g * (EDGES_PER_T * n_mid_t);
    int b_mbase = b * (EDGES_PER_T * n_mid_t);
    int g_abase = g * a_edges;
    int b_abase = b * a_edges;

    if (tid < n_tis) {
        int bt = b * n_tis + tid;
        sh_u[tid] = g_u[bt];
        float h0 = g_h[bt];
        sh_h[tid] = h0;
        sh_src[0][PORT_DIM + tid] = h0;
        sh_src[1][PORT_DIM + tid] = h0;
        sh_u_bar[tid] = g_u_bar[bt];
        sh_v_rms[tid] = g_v_rms[bt];
        sh_c_rms[tid] = g_c_rms[bt];
        sh_vel_x[tid] = g_vel_x[bt];
        sh_vel_y[tid] = g_vel_y[bt];
        sh_vel_z[tid] = g_vel_z[bt];
        sh_c_node[tid] = no_modulator ? 0.0f : g_c_node[bt];
        sh_u_flow[tid] = 0.0f;
    }
    if (tid < a_edges) {
        int ai = b_abase + tid;
        sh_mw[tid] = W_aL[ai];
        sh_mk[tid] = __ldg(&k_syn_aL[ai]);
#if PLASTIC
        sh_me[tid] = e_aL[ai];
#else
        sh_me[tid] = 0.0f;
#endif
        sh_mc[tid] = 0.0f;
        sh_mgr[tid] = 1.0f;
        sh_mgw[tid] = 1.0f;
    }

#if !FROZEN_FLUID
    for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
        int bg = b * MAC_CELLS + c;
        int ix = c >> 6, iy = (c >> 3) & 7, iz = c & 7;
        sh_grid_p[c] = g_grid_p[bg];
        sh_grid_vx[c] = (ix >= 1) ? g_grid_vx[bg] : 0.0f;
        sh_grid_vy[c] = (iy >= 1) ? g_grid_vy[bg] : 0.0f;
        sh_grid_vz[c] = (iz >= 1) ? g_grid_vz[bg] : 0.0f;
        sh_grid_c[c] = no_modulator ? 0.0f : g_grid_c[bg];
    }
#endif

#if REG_WEK
    float w_r[EDGES_PER_T];
#if PLASTIC
    float e_r[EDGES_PER_T];
#endif
#endif
#if PLASTIC
    float c_r[EDGES_PER_T];
#if MAX_SRC <= 255
    unsigned int nb_pack[(EDGES_PER_T + 3) / 4];
#endif
#endif
    float weff_r[EDGES_PER_T];

    if (tid < n_mid_t) {
#if PLASTIC && (MAX_SRC <= 255)
        #pragma unroll
        for (int p = 0; p < (EDGES_PER_T + 3) / 4; ++p) nb_pack[p] = 0u;
#endif
        #pragma unroll
        for (int r = 0; r < EDGES_PER_T; ++r) {
            int bo = b_mbase + r * n_mid_t + tid;
#if REG_WEK
            w_r[r] = W_mL[bo];
#if PLASTIC
            e_r[r] = e_mL[bo];
#endif
#endif
#if PLASTIC
            c_r[r] = 0.0f;
#if MAX_SRC <= 255
            float4 u4_init = __ldg(&syn_u4_mL[g_mbase + r * n_mid_t + tid]);
            int nb_init = __float_as_int(u4_init.w);
            nb_pack[r >> 2] |= ((unsigned int)nb_init & 0xFFu) << ((r & 3) * 8);
#endif
#endif
            weff_r[r] = 0.0f;
        }
    }
    __syncthreads();

    float jsat2 = FIXED_J_SAT * FIXED_J_SAT;
    float vsat2 = FIXED_V_SAT * FIXED_V_SAT;
    bool need_fwd_force = (!FROZEN_FLUID) && (!zero_force);
    bool allow_read_gate = (!FROZEN_FLUID) && (!no_read_gate);
    bool allow_write_gate = (!FROZEN_FLUID) && (!no_write_gate);
    bool allow_fwd_flow = (!FROZEN_FLUID) && (!no_fwd_flow);
    bool allow_modulator = (!FROZEN_FLUID) && (!no_modulator);

    int cur = 0;

    #pragma unroll 1
    for (int k = k_start; k < k_end; ++k) {
        bool is_rdy_tick = (rdy_any_k[k] != 0);

        if (tid < PORT_DIM) {
            float sv = omit_sensory ? 0.0f : obs_eff[(k * b_unit + ww) * PORT_DIM + tid];
            sh_src[cur][tid] = sv;
            sh_src[cur ^ 1][tid] = input_pulse ? 0.0f : sv;
        }
        if (tid < n_tis) {
            sh_f_acc_x[tid] = 0.0f;
            sh_f_acc_y[tid] = 0.0f;
            sh_f_acc_z[tid] = 0.0f;
            sh_ms_i[tid] = 0.0f;
            sh_has_drive[tid] = 0;
        }

        // 1. Role A directional alignment -> g_read, W_eff, u_flow + e_mat decay
        if (tid < n_mid_t) {
            int i = tid / TPN;
            int lane_m = tid & (TPN - 1);
            float vx = sh_vel_x[i], vy = sh_vel_y[i], vz = sh_vel_z[i];
            float v_inv = rsqrtf(vx * vx + vy * vy + vz * vz + vsat2);
            float vhx = vx * v_inv, vhy = vy * v_inv, vhz = vz * v_inv;
            float mx = 0.0f, my = 0.0f, mz = 0.0f;
            float om_le = 1.0f - sh_lam_e_trial;
            #pragma unroll
            for (int r = 0; r < EDGES_PER_T; ++r) {
                int go = g_mbase + r * n_mid_t + tid;
                float4 u4 = __ldg(&syn_u4_mL[go]);
                float sik = vhx * u4.x + vhy * u4.y + vhz * u4.z;
                float gr = allow_read_gate ? (1.0f + sh_alpha_read * tanhf(sh_beta_read * sik)) : 1.0f;
                int bo = b_mbase + r * n_mid_t + tid;
#if REG_WEK
                float kw_v = __ldg(&k_syn_mL[bo]) * gr * w_r[r];
#if PLASTIC
                e_r[r] *= om_le;
#endif
#else
                float kw_v = __ldg(&k_syn_mL[bo]) * gr * W_mL[bo];
#if PLASTIC
                e_mL[bo] *= om_le;
#endif
#endif
                weff_r[r] = kw_v;
#if PLASTIC
                c_r[r] = 0.0f;
#endif
                if (allow_fwd_flow) {
                    mx += kw_v * u4.x;
                    my += kw_v * u4.y;
                    mz += kw_v * u4.z;
                }
            }
            if (allow_fwd_flow) {
                #pragma unroll
                for (int off = (TPN >> 1); off > 0; off >>= 1) {
                    mx += __shfl_xor_sync(0xffffffffu, mx, off);
                    my += __shfl_xor_sync(0xffffffffu, my, off);
                    mz += __shfl_xor_sync(0xffffffffu, mz, off);
                }
                if (lane_m == 0) {
                    float m_inv = rsqrtf(mx * mx + my * my + mz * mz + jsat2);
                    sh_u_flow[i] = sh_c_v2u * (vhx * mx + vhy * my + vhz * mz) * m_inv;
                }
            } else if (lane_m == 0) {
                sh_u_flow[i] = 0.0f;
            }
        }

        if (tid < a_edges) {
            int am = tid / K_SYN;
            int ni = n_mid + am;
            int lane_a = tid & (K_SYN - 1);
            float vx = sh_vel_x[ni], vy = sh_vel_y[ni], vz = sh_vel_z[ni];
            float v_inv = rsqrtf(vx * vx + vy * vy + vz * vz + vsat2);
            float vhx = vx * v_inv, vhy = vy * v_inv, vhz = vz * v_inv;
            float4 u4 = __ldg(&syn_u4_aL[g_abase + tid]);
            float sik = vhx * u4.x + vhy * u4.y + vhz * u4.z;
            float gr = allow_read_gate ? (1.0f + sh_alpha_read * tanhf(sh_beta_read * sik)) : 1.0f;
            float gw = allow_write_gate ? (2.0f / (1.0f + expf(-(sh_beta_write * sik)))) : 1.0f;
            sh_mgr[tid] = gr;
            sh_mgw[tid] = gw;
            float kw_v = sh_mk[tid] * gr * sh_mw[tid];
#if PLASTIC
            sh_me[tid] *= (1.0f - sh_lam_e_trial);
            sh_mc[tid] = 0.0f;
#endif
            float mx = kw_v * u4.x, my = kw_v * u4.y, mz = kw_v * u4.z;
            #pragma unroll
            for (int off = (K_SYN >> 1); off > 0; off >>= 1) {
                mx += __shfl_xor_sync(0xffffffffu, mx, off);
                my += __shfl_xor_sync(0xffffffffu, my, off);
                mz += __shfl_xor_sync(0xffffffffu, mz, off);
            }
            if (lane_a == 0) {
                if (allow_fwd_flow) {
                    float m_inv = rsqrtf(mx * mx + my * my + mz * mz + jsat2);
                    sh_u_flow[ni] = sh_c_v2u * (vhx * mx + vhy * my + vhz * mz) * m_inv;
                } else {
                    sh_u_flow[ni] = 0.0f;
                }
            }
        }
        __syncthreads();

        // 2. Fast bipolar neural settling loop
        #pragma unroll 1
        for (int tau = 0; tau < my_d_ticks; ++tau) {
            int nxt = cur ^ 1;
            if (tid < n_mid_t) {
                int i = tid / TPN;
                int lane_m = tid & (TPN - 1);
                float z_sum = 0.0f;
                float jx = 0.0f, jy = 0.0f, jz = 0.0f;
                #pragma unroll
                for (int r = 0; r < EDGES_PER_T; ++r) {
                    int go = g_mbase + r * n_mid_t + tid;
                    float4 u4 = __ldg(&syn_u4_mL[go]);
                    int nb = __float_as_int(u4.w);
                    float wke = weff_r[r] * sh_src[cur][nb];
                    z_sum += wke;
                    if (need_fwd_force) {
                        jx += wke * u4.x;
                        jy += wke * u4.y;
                        jz += wke * u4.z;
                    }
                }
                #pragma unroll
                for (int off = (TPN >> 1); off > 0; off >>= 1) {
                    z_sum += __shfl_xor_sync(0xffffffffu, z_sum, off);
                    if (need_fwd_force) {
                        jx += __shfl_xor_sync(0xffffffffu, jx, off);
                        jy += __shfl_xor_sync(0xffffffffu, jy, off);
                        jz += __shfl_xor_sync(0xffffffffu, jz, off);
                    }
                }
                float u_new = sh_u[i];
                if (lane_m == 0) {
                    float z_tot = allow_fwd_flow ? (z_sum + sh_u_flow[i]) : z_sum;
                    u_new = (1.0f - sh_lam_u) * u_new + sh_lam_u * z_tot;
                    float hp = tanhf(sh_a_act * u_new);
                    sh_u[i] = u_new;
                    sh_h[i] = hp;
                    sh_src[nxt][PORT_DIM + i] = hp;
                    if (need_fwd_force) {
                        float j_ninv = rsqrtf(jx * jx + jy * jy + jz * jz + jsat2);
                        float fs = sh_c_f * hp * j_ninv;
                        sh_f_acc_x[i] += jx * fs;
                        sh_f_acc_y[i] += jy * fs;
                        sh_f_acc_z[i] += jz * fs;
                    }
                }
#if PLASTIC
                u_new = __shfl_sync(0xffffffffu, u_new, tid & ~(TPN - 1));
                float psi_m = tanhf(sh_a_act * (u_new - sh_u_bar[i]));
                #pragma unroll
                for (int r = 0; r < EDGES_PER_T; ++r) {
#if MAX_SRC <= 255
                    int nb = (int)((nb_pack[r >> 2] >> ((r & 3) * 8)) & 0xFFu);
#else
                    int go = g_mbase + r * n_mid_t + tid;
                    float4 u4 = __ldg(&syn_u4_mL[go]);
                    int nb = __float_as_int(u4.w);
#endif
                    c_r[r] += psi_m * sh_src[cur][nb];
                }
#endif
            }

            if (tid < a_edges) {
                int am = tid / K_SYN;
                int ni = n_mid + am;
                int lane_a = tid & (K_SYN - 1);
                float4 u4 = __ldg(&syn_u4_aL[g_abase + tid]);
                int nb = __float_as_int(u4.w);
                float s_val = sh_src[cur][nb];
                float wke = (sh_mk[tid] * sh_mgr[tid] * sh_mw[tid]) * s_val;
                float z_sum = wke;
                float jx = need_fwd_force ? (wke * u4.x) : 0.0f;
                float jy = need_fwd_force ? (wke * u4.y) : 0.0f;
                float jz = need_fwd_force ? (wke * u4.z) : 0.0f;
                #pragma unroll
                for (int off = (K_SYN >> 1); off > 0; off >>= 1) {
                    z_sum += __shfl_xor_sync(0xffffffffu, z_sum, off);
                    if (need_fwd_force) {
                        jx += __shfl_xor_sync(0xffffffffu, jx, off);
                        jy += __shfl_xor_sync(0xffffffffu, jy, off);
                        jz += __shfl_xor_sync(0xffffffffu, jz, off);
                    }
                }
                if (lane_a == 0) {
                    float z_tot = allow_fwd_flow ? (z_sum + sh_u_flow[ni]) : z_sum;
                    float u_new = (1.0f - sh_lam_u) * sh_u[ni] + sh_lam_u * z_tot;
                    float hp = tanhf(sh_a_act * u_new);
                    sh_u[ni] = u_new;
                    sh_h[ni] = hp;
                    sh_src[nxt][PORT_DIM + ni] = hp;
                    if (need_fwd_force) {
                        float j_ninv = rsqrtf(jx * jx + jy * jy + jz * jz + jsat2);
                        float fs = sh_c_f * hp * j_ninv;
                        sh_f_acc_x[ni] += jx * fs;
                        sh_f_acc_y[ni] += jy * fs;
                        sh_f_acc_z[ni] += jz * fs;
                    }
                }
#if PLASTIC
                sh_mc[tid] += s_val;
#endif
            }
            if (input_pulse && tau == 0 && tid < PORT_DIM) {
                sh_src[cur][tid] = 0.0f;
            }
            __syncthreads();
            cur = nxt;
        }

        // 3. Slow traces + equivariant Softmax/Gumbel motor readout
        if (tid < n_tis) {
            sh_u_bar[tid] = (1.0f - sh_lam_ubar) * sh_u_bar[tid] + sh_u[tid] * sh_lam_ubar;
        }
#if PLASTIC
        if (tid < n_mid_t) {
            float sc = sh_inv_dticks * sh_lam_e_trial;
            #pragma unroll
            for (int r = 0; r < EDGES_PER_T; ++r) {
#if REG_WEK
                e_r[r] += (c_r[r] * sc);
#else
                e_mL[b_mbase + r * n_mid_t + tid] += (c_r[r] * sc);
#endif
            }
        }
        if (tid < a_edges) {
            sh_me[tid] += (sh_mc[tid] * sh_inv_dticks) * sh_lam_e_trial;
        }
#endif
        __syncthreads();

        if (tid == 0) {
            float ml[ACTION_DIM];
            float amax = 0.0f;
            #pragma unroll
            for (int m = 0; m < ACTION_DIM; ++m) {
                float v = sh_u[n_mid + m];
                ml[m] = v;
                amax = fmaxf(amax, fabsf(v));
            }
            bool is_dead = (amax < 1e-12f);

            float s[ACTION_DIM];
            float s_max = -1e30f;
            #pragma unroll
            for (int m = 0; m < ACTION_DIM; ++m) {
                s[m] = ml[m] / sh_temp_act;
                if (s[m] > s_max) s_max = s[m];
            }
            float ex[ACTION_DIM];
            float ex_sum = 0.0f;
            #pragma unroll
            for (int m = 0; m < ACTION_DIM; ++m) {
                ex[m] = expf(s[m] - s_max);
                ex_sum += ex[m];
            }
            float denom = fmaxf(ex_sum, 1e-12f);
            float pi[ACTION_DIM];
            #pragma unroll
            for (int m = 0; m < ACTION_DIM; ++m) {
                pi[m] = ex[m] / denom;
            }

            int act = 0;
            if (use_gumbel) {
                int idx_k = k - k_offset;
                int g_idx = (paired_halves && b >= g_b) ? (b - g_b) : b;
                int g_base = (idx_k * g_b + g_idx) * ACTION_DIM;
                float best_q = -1e30f;
                #pragma unroll
                for (int m = 0; m < ACTION_DIM; ++m) {
                    float qv = logf(fmaxf(pi[m], 1e-12f)) + gumbel_all[g_base + m];
                    if (m == 0 || qv > best_q) {
                        best_q = qv;
                        act = m;
                    }
                }
            } else {
                float best_m = ml[0];
                act = 0;
                #pragma unroll
                for (int m = 1; m < ACTION_DIM; ++m) {
                    if (ml[m] > best_m) {
                        best_m = ml[m];
                        act = m;
                    }
                }
            }

            int kb = k * b_unit + ww;
            bool rdy = (rdy_unit[kb] != 0);
            int tgt = tgt_unit[kb];
            bool hit = rdy && (!is_dead) && (act == tgt);
            float r_env = rdy ? (hit ? r_hit : r_miss) : r_off;

            sh_r_sum += r_env;
            if (rdy) {
                sh_rdy_cnt += 1.0f;
                if (is_dead) sh_dead_cnt += 1.0f;
            }
            if (rec_rew) {
                int r_off_idx = (k - k_offset) * B + b;
                rec_rew[r_off_idx] = r_env;
                rec_cm[r_off_idx] = rdy ? (unsigned char)1 : (unsigned char)0;
                rec_ht[r_off_idx] = hit ? (unsigned char)1 : (unsigned char)0;
            }

            sh_act = act;
            sh_valid_rdy = 0;
            sh_do_upd = 0;
            sh_delta = 0.0f;
            #pragma unroll
            for (int m = 0; m < ACTION_DIM; ++m) sh_dm[m] = 0.0f;

            if (PLASTIC && is_rdy_tick) {
                bool valid_rdy = rdy && (!is_dead);
                sh_valid_rdy = valid_rdy ? 1 : 0;
                float r_eff = has_shuf ? shuf_r[kb] : r_env;
                float delta = valid_rdy ? (r_eff - sh_r_bar) : 0.0f;
                if (rdy) {
                    sh_r_bar = (1.0f - sh_lam_r) * sh_r_bar + sh_lam_r * r_eff;
                }
                sh_delta = delta;
                sh_do_upd = (valid_rdy && (delta != 0.0f)) ? 1 : 0;
                if (valid_rdy) {
                    #pragma unroll
                    for (int m = 0; m < ACTION_DIM; ++m) {
                        sh_dm[m] = (m == act ? 1.0f : 0.0f) - pi[m];
                    }
                }
            }
        }
        __syncthreads();

        // 4. Role B Vascular Neuromodulator + Write-Locked RMS Oja Plasticity
#if !FROZEN_FLUID
        if (allow_modulator) {
#if PLASTIC
            if (is_rdy_tick) {
                for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
                    sh_tmp_y[c] = 0.0f;
                }
                __syncthreads();

                if (sh_valid_rdy != 0 && sh_delta != 0.0f && tid < ACTION_DIM) {
                    float q_m = sh_delta * sh_dm[tid];
                    if (q_m != 0.0f) {
                        int p_off = (g * n_tis + n_mid + tid) * 3;
                        p2g_scalar_cell(
                            __ldg(&pos_tis_u[p_off + 0]),
                            __ldg(&pos_tis_u[p_off + 1]),
                            __ldg(&pos_tis_u[p_off + 2]),
                            q_m,
                            sh_tmp_y
                        );
                    }
                }
                __syncthreads();

                for (int es = 0; es < mod_steps; ++es) {
                    mac_box_modulator_step_dev(
                        tid,
                        (!no_advect_c),
                        sh_mu_adv,
                        sh_mu_diff_c,
                        (es == 0) ? sh_gamma_c : 0.0f,
                        (es == 0),
                        sh_grid_c,
                        sh_grid_vx,
                        sh_grid_vy,
                        sh_grid_vz,
                        sh_tmp_y,
                        sh_tmp_x
                    );
                }

                float cabs_i = 0.0f;
                if (tid < n_tis) {
                    int p_off = (g * n_tis + tid) * 3;
                    float cn = sample_cell_c(
                        sh_grid_c,
                        __ldg(&pos_tis_u[p_off + 0]),
                        __ldg(&pos_tis_u[p_off + 1]),
                        __ldg(&pos_tis_u[p_off + 2])
                    );
                    sh_c_node[tid] = cn;
                    if (sh_do_upd != 0) {
                        sh_c_rms[tid] = (1.0f - sh_lam_r) * sh_c_rms[tid] + sh_lam_r * (cn * cn);
                    }
                    cabs_i = fabsf(cn);
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    cabs_i += __shfl_down_sync(0xffffffffu, cabs_i, off);
                }
                if ((tid & 31) == 0) sh_red_w[tid >> 5] = cabs_i;
                __syncthreads();
                if (tid == 0) {
                    float tot_ca = 0.0f;
                    for (int w = 0; w < NUM_WARPS; ++w) tot_ca += sh_red_w[w];
                    sh_c_rms_sum += (double)tot_ca;
                }
                __syncthreads();
            } else {
                mac_box_modulator_step_dev(
                    tid,
                    (!no_advect_c),
                    sh_mu_adv,
                    sh_mu_diff_c,
                    sh_gamma_c,
                    false,
                    sh_grid_c,
                    sh_grid_vx,
                    sh_grid_vy,
                    sh_grid_vz,
                    sh_tmp_y,
                    sh_tmp_x
                );
                if (tid < n_tis) {
                    int p_off = (g * n_tis + tid) * 3;
                    sh_c_node[tid] = sample_cell_c(
                        sh_grid_c,
                        __ldg(&pos_tis_u[p_off + 0]),
                        __ldg(&pos_tis_u[p_off + 1]),
                        __ldg(&pos_tis_u[p_off + 2])
                    );
                }
                __syncthreads();
            }
#else
            mac_box_modulator_step_dev(
                tid,
                (!no_advect_c),
                sh_mu_adv,
                sh_mu_diff_c,
                sh_gamma_c,
                false,
                sh_grid_c,
                sh_grid_vx,
                sh_grid_vy,
                sh_grid_vz,
                sh_tmp_y,
                sh_tmp_x
            );
            if (tid < n_tis) {
                int p_off = (g * n_tis + tid) * 3;
                sh_c_node[tid] = sample_cell_c(
                    sh_grid_c,
                    __ldg(&pos_tis_u[p_off + 0]),
                    __ldg(&pos_tis_u[p_off + 1]),
                    __ldg(&pos_tis_u[p_off + 2])
                );
            }
            __syncthreads();
#endif
        } else if (no_modulator) {
            if (tid < n_tis) sh_c_node[tid] = 0.0f;
            __syncthreads();
        }
#endif

#if PLASTIC
        if (is_rdy_tick && sh_do_upd != 0) {
            if (tid < n_mid_t) {
                int i = tid / TPN;
                int lane_m = tid & (TPN - 1);
                float ss = 0.0f;
                #pragma unroll
                for (int r = 0; r < EDGES_PER_T; ++r) {
#if REG_WEK
                    float ev = e_r[r];
#else
                    float ev = e_mL[b_mbase + r * n_mid_t + tid];
#endif
                    ss += ev * ev;
                }
                #pragma unroll
                for (int off = (TPN >> 1); off > 0; off >>= 1) {
                    ss += __shfl_xor_sync(0xffffffffu, ss, off);
                }
                if (lane_m == 0) {
                    sh_ms_i[i] = ss * (1.0f / (float)K_SYN);
                }
            }
            if (tid < a_edges) {
                int am = tid / K_SYN;
                int ni = n_mid + am;
                int lane_a = tid & (K_SYN - 1);
                float et = sh_dm[am] * sh_me[tid];
                float ss = et * et;
                #pragma unroll
                for (int off = (K_SYN >> 1); off > 0; off >>= 1) {
                    ss += __shfl_xor_sync(0xffffffffu, ss, off);
                }
                if (lane_a == 0) {
                    sh_ms_i[ni] = ss * (1.0f / (float)K_SYN);
                }
            }
            __syncthreads();

            if (tid < n_tis) {
                sh_v_rms[tid] = (1.0f - sh_lam_r) * sh_v_rms[tid] + sh_lam_r * sh_ms_i[tid];
            }
            __syncthreads();

            if (tid < n_mid_t) {
                int i = tid / TPN;
                float inv_rms = rsqrtf(sh_v_rms[i] + 1e-8f);
                float c_hat = allow_modulator ? (sh_c_node[i] * rsqrtf(sh_c_rms[i] + 1e-8f)) : 0.0f;
                float mid_sig = sh_beta_mod * c_hat + mid_glob_weight * sh_delta;

                float max_a = 0.0f;
                #pragma unroll
                for (int r = 0; r < EDGES_PER_T; ++r) {
#if REG_WEK
                    float ev = e_r[r];
#else
                    float ev = e_mL[b_mbase + r * n_mid_t + tid];
#endif
                    float dv = mid_sig * (ev * inv_rms);
                    max_a = fmaxf(max_a, fabsf(dv));
                }
                #pragma unroll
                for (int off = (TPN >> 1); off > 0; off >>= 1) {
                    max_a = fmaxf(max_a, __shfl_xor_sync(0xffffffffu, max_a, off));
                }
                if (max_a > 0.0f) {
                    float h2 = sh_h[i] * sh_h[i];
                    float vhx = 0.0f, vhy = 0.0f, vhz = 0.0f;
                    if (allow_write_gate) {
                        float vx = sh_vel_x[i], vy = sh_vel_y[i], vz = sh_vel_z[i];
                        float v_inv = rsqrtf(vx * vx + vy * vy + vz * vz + vsat2);
                        vhx = vx * v_inv;
                        vhy = vy * v_inv;
                        vhz = vz * v_inv;
                    }
                    #pragma unroll
                    for (int r = 0; r < EDGES_PER_T; ++r) {
                        float gw = 1.0f;
                        if (allow_write_gate) {
                            float4 u4 = __ldg(&syn_u4_mL[g_mbase + r * n_mid_t + tid]);
                            float sik = vhx * u4.x + vhy * u4.y + vhz * u4.z;
                            gw = 2.0f / (1.0f + expf(-(sh_beta_write * sik)));
                        }
#if REG_WEK
                        float dv = mid_sig * (e_r[r] * inv_rms);
                        float delta_term = sh_eta_w * tanhf(dv);
                        w_r[r] = w_r[r] + gw * (delta_term - sh_lam_w * (h2 * w_r[r]));
#else
                        int bo = b_mbase + r * n_mid_t + tid;
                        float dv = mid_sig * (e_mL[bo] * inv_rms);
                        float delta_term = sh_eta_w * tanhf(dv);
                        float wv = W_mL[bo];
                        W_mL[bo] = wv + gw * (delta_term - sh_lam_w * (h2 * wv));
#endif
                    }
                }
            }

            if (tid < a_edges) {
                int am = tid / K_SYN;
                int ni = n_mid + am;
                float inv_rms = rsqrtf(sh_v_rms[ni] + 1e-8f);
                float drv = sh_delta * (sh_dm[am] * sh_me[tid] * inv_rms);
                float max_a = fabsf(drv);
                #pragma unroll
                for (int off = (K_SYN >> 1); off > 0; off >>= 1) {
                    max_a = fmaxf(max_a, __shfl_xor_sync(0xffffffffu, max_a, off));
                }
                if (max_a > 0.0f) {
                    float h2 = sh_h[ni] * sh_h[ni];
                    float gw = sh_mgw[tid];
                    float wv = sh_mw[tid];
                    sh_mw[tid] = wv + gw * (sh_eta_w * tanhf(drv) - sh_lam_w * (h2 * wv));
                }
            }
            __syncthreads();
        }
#endif

        // 5. Role A: Slow Closed-Box Forward Fluid Macro-Step
#if !FROZEN_FLUID
        {
            for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
                sh_fcx[c] = 0.0f;
                sh_fcy[c] = 0.0f;
                sh_fcz[c] = 0.0f;
            }
            __syncthreads();

            if (!zero_force && tid < n_tis) {
                float fx = sh_f_acc_x[tid] * sh_inv_dticks;
                float fy = sh_f_acc_y[tid] * sh_inv_dticks;
                float fz = sh_f_acc_z[tid] * sh_inv_dticks;
                int p_off = (g * n_tis + tid) * 3;
                p2g_force_cell(
                    __ldg(&pos_tis_u[p_off + 0]),
                    __ldg(&pos_tis_u[p_off + 1]),
                    __ldg(&pos_tis_u[p_off + 2]),
                    fx, fy, fz,
                    sh_fcx, sh_fcy, sh_fcz
                );
            }
            __syncthreads();

            float om_nu = 1.0f - sh_nu;
            float ma = sh_mu_adv;
            for (int ss = 0; ss < fluid_substeps; ++ss) {
                for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
                    int ix = c >> 6, iy = (c >> 3) & 7, iz = c & 7;
                    float xc = ((float)ix + 0.5f) * 0.125f;
                    float yc = ((float)iy + 0.5f) * 0.125f;
                    float zc = ((float)iz + 0.5f) * 0.125f;

                    float vx_out = 0.0f;
                    if (ix >= 1) {
                        float ux = sh_grid_vx[c];
                        float uy = 0.25f * (get_vy(sh_grid_vy, ix - 1, iy, iz)     + get_vy(sh_grid_vy, ix, iy, iz)
                                          + get_vy(sh_grid_vy, ix - 1, iy + 1, iz) + get_vy(sh_grid_vy, ix, iy + 1, iz));
                        float uz = 0.25f * (get_vz(sh_grid_vz, ix - 1, iy, iz)     + get_vz(sh_grid_vz, ix, iy, iz)
                                          + get_vz(sh_grid_vz, ix - 1, iy, iz + 1) + get_vz(sh_grid_vz, ix, iy, iz + 1));
                        float avx = sample_vx(
                            sh_grid_vx,
                            fminf(1.0f, fmaxf(0.0f, (float)ix * 0.125f - ma * ux)),
                            fminf(1.0f, fmaxf(0.0f, yc - ma * uy)),
                            fminf(1.0f, fmaxf(0.0f, zc - ma * uz))
                        );
                        vx_out = om_nu * avx + 0.5f * (sh_fcx[mac_idx(ix - 1, iy, iz)] + sh_fcx[c]);
                    }
                    sh_tmp_x[c] = vx_out;

                    float vy_out = 0.0f;
                    if (iy >= 1) {
                        float ux = 0.25f * (get_vx(sh_grid_vx, ix, iy - 1, iz) + get_vx(sh_grid_vx, ix + 1, iy - 1, iz)
                                          + get_vx(sh_grid_vx, ix, iy, iz)     + get_vx(sh_grid_vx, ix + 1, iy, iz));
                        float uy = sh_grid_vy[c];
                        float uz = 0.25f * (get_vz(sh_grid_vz, ix, iy - 1, iz)     + get_vz(sh_grid_vz, ix, iy, iz)
                                          + get_vz(sh_grid_vz, ix, iy - 1, iz + 1) + get_vz(sh_grid_vz, ix, iy, iz + 1));
                        float avy = sample_vy(
                            sh_grid_vy,
                            fminf(1.0f, fmaxf(0.0f, xc - ma * ux)),
                            fminf(1.0f, fmaxf(0.0f, (float)iy * 0.125f - ma * uy)),
                            fminf(1.0f, fmaxf(0.0f, zc - ma * uz))
                        );
                        vy_out = om_nu * avy + 0.5f * (sh_fcy[mac_idx(ix, iy - 1, iz)] + sh_fcy[c]);
                    }
                    sh_tmp_y[c] = vy_out;

                    float vz_out = 0.0f;
                    if (iz >= 1) {
                        float ux = 0.25f * (get_vx(sh_grid_vx, ix, iy, iz - 1) + get_vx(sh_grid_vx, ix + 1, iy, iz - 1)
                                          + get_vx(sh_grid_vx, ix, iy, iz)     + get_vx(sh_grid_vx, ix + 1, iy, iz));
                        float uy = 0.25f * (get_vy(sh_grid_vy, ix, iy, iz - 1) + get_vy(sh_grid_vy, ix, iy + 1, iz - 1)
                                          + get_vy(sh_grid_vy, ix, iy, iz)     + get_vy(sh_grid_vy, ix, iy + 1, iz));
                        float uz = sh_grid_vz[c];
                        float avz = sample_vz(
                            sh_grid_vz,
                            fminf(1.0f, fmaxf(0.0f, xc - ma * ux)),
                            fminf(1.0f, fmaxf(0.0f, yc - ma * uy)),
                            fminf(1.0f, fmaxf(0.0f, (float)iz * 0.125f - ma * uz))
                        );
                        vz_out = om_nu * avz + 0.5f * (sh_fcz[mac_idx(ix, iy, iz - 1)] + sh_fcz[c]);
                    }
                    sh_tmp_z[c] = vz_out;

                    sh_grid_p[c] = (1.0f - FIXED_GAMMA_P) * sh_grid_p[c];
                }
                __syncthreads();

                mac_box_spectral_solve(
                    tid, sh_mu_visc,
                    sh_tmp_x, sh_tmp_y, sh_tmp_z,
                    sh_grid_vx, sh_grid_vy, sh_grid_vz, sh_grid_p
                );
            }

            if (tid < n_tis) {
                int p_off = (g * n_tis + tid) * 3;
                float px = __ldg(&pos_tis_u[p_off + 0]);
                float py = __ldg(&pos_tis_u[p_off + 1]);
                float pz = __ldg(&pos_tis_u[p_off + 2]);
                float pxc = fminf(0.9375f, fmaxf(0.0625f, px));
                float pyc = fminf(0.9375f, fmaxf(0.0625f, py));
                float pzc = fminf(0.9375f, fmaxf(0.0625f, pz));
                sh_vel_x[tid] = sample_vx(sh_grid_vx, pxc, py, pz);
                sh_vel_y[tid] = sample_vy(sh_grid_vy, px, pyc, pz);
                sh_vel_z[tid] = sample_vz(sh_grid_vz, px, py, pzc);
            }
            __syncthreads();
        }
#endif
    }

    // Write back persistent state
    if (tid < n_tis) {
        int bt = b * n_tis + tid;
        g_u[bt] = sh_u[tid];
        g_h[bt] = sh_h[tid];
        g_u_bar[bt] = sh_u_bar[tid];
        g_v_rms[bt] = sh_v_rms[tid];
        g_c_rms[bt] = sh_c_rms[tid];
        g_vel_x[bt] = sh_vel_x[tid];
        g_vel_y[bt] = sh_vel_y[tid];
        g_vel_z[bt] = sh_vel_z[tid];
        g_c_node[bt] = sh_c_node[tid];
    }
#if PLASTIC
    if (tid < n_mid_t) {
        #pragma unroll
        for (int r = 0; r < EDGES_PER_T; ++r) {
            int bo = b_mbase + r * n_mid_t + tid;
#if REG_WEK
            W_mL[bo] = w_r[r];
            e_mL[bo] = e_r[r];
#endif
        }
    }
    if (tid < a_edges) {
        int ai = b_abase + tid;
        W_aL[ai] = sh_mw[tid];
        e_aL[ai] = sh_me[tid];
    }
#endif
#if !FROZEN_FLUID
    for (int c = tid; c < MAC_CELLS; c += BLOCK_THREADS) {
        int bg = b * MAC_CELLS + c;
        int ix = c >> 6, iy = (c >> 3) & 7, iz = c & 7;
        g_grid_p[bg] = sh_grid_p[c];
        g_grid_vx[bg] = (ix >= 1) ? sh_grid_vx[c] : 0.0f;
        g_grid_vy[bg] = (iy >= 1) ? sh_grid_vy[c] : 0.0f;
        g_grid_vz[bg] = (iz >= 1) ? sh_grid_vz[c] : 0.0f;
        g_grid_c[bg] = no_modulator ? 0.0f : sh_grid_c[c];
    }
#endif
    if (tid == 0) {
        g_r_bar[b] = sh_r_bar;
        g_r_sum[b] += sh_r_sum;
        g_rdy_cnt[b] += sh_rdy_cnt;
        g_dead_cnt[b] += sh_dead_cnt;
        if (g_c_rms_sum) g_c_rms_sum[b] += sh_c_rms_sum;
    }
}
"""
    return spec_consts + "\n" + defs + "\n" + helpers + "\n" + kernel


# ---------------------------------------------------------------------------
# Compiler + Disk Cache + Zero-Spill Selector
# ---------------------------------------------------------------------------

def compile_t4_nvrtc_kernel(
    *,
    n_mid: int,
    k_syn: int,
    plastic: bool,
    frozen_fluid: bool,
    gpu_profile: str = "auto",
    strict_fp32: bool = True,
) -> tuple[ctypes.CDLL, ctypes.c_void_p, dict[str, Any]]:
    """Compile and cache zero-spill pure-FP32 NVRTC kernel for T4."""
    nvrtc, nvcuda, nvrtc_name = _init_nvrtc()
    dev_idx = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(dev_idx)
    maj, min_ = int(props.major), int(props.minor)
    prof = resolve_t4_gpu_profile(gpu_profile, props)
    pl = int(bool(plastic))
    fr = int(bool(frozen_fluid))
    sf = int(bool(strict_fp32))

    key = (maj, min_, prof, int(n_mid), int(k_syn), pl, fr, sf)
    if key in _T4_KERNEL_CACHE:
        _, fn, attrs = _T4_KERNEL_CACHE[key]
        return nvcuda, fn, attrs

    cuda_ver = str(torch.version.cuda or "unknown")
    cache_dir_str = os.environ.get("AGI_NVRTC_CACHE_DIR", "").strip()
    cache_dir: Path | None = None
    if os.environ.get("AGI_NVRTC_DISABLE_CACHE", "").strip() != "1":
        cache_dir = Path(cache_dir_str) if cache_dir_str else (Path(tempfile.gettempdir()) / "agi_nvrtc_cache")

    cands = _t4_layout_candidates(int(n_mid), int(k_syn))
    max_optin = query_max_shared_optin(nvcuda, props, dev_idx=dev_idx)
    base_opts = ("--fmad=false",) if strict_fp32 else ()

    arch_attempts: list[tuple[str, str]] = [
        (f"--gpu-architecture=sm_{maj}{min_}", ".cubin"),
        (f"--gpu-architecture=compute_{maj}{min_}", ".ptx"),
    ]
    if maj >= 10:
        for fallback_sm in ("90", "89", "80"):
            arch_attempts.append((f"--gpu-architecture=compute_{fallback_sm}", ".ptx"))

    best_tuple: tuple[ctypes.c_void_p, ctypes.c_void_p, dict[str, Any]] | None = None
    last_tuple: tuple[ctypes.c_void_p, ctypes.c_void_p, dict[str, Any]] | None = None

    for tpn, reg_wek, bt, min_blks in cands:
        src = build_t4_cuda_source(
            max_mid=int(n_mid),
            k_syn=int(k_syn),
            tpn=tpn,
            reg_wek=reg_wek,
            block_threads=bt,
            min_blks=min_blks,
            plastic=pl,
            frozen_fluid=fr,
        )
        digest = hashlib.sha256(
            f"t4_nvrtc_v2|{prof}|{nvrtc_name}|{cuda_ver}|sm_{maj}{min_}|"
            f"nm={n_mid}|k={k_syn}|tpn={tpn}|rw={reg_wek}|bt={bt}|mb={min_blks}|pl={pl}|fr={fr}|sf={sf}|{src}".encode("utf-8")
        ).hexdigest()[:32]

        raw_bytes: bytes | None = None
        if cache_dir is not None:
            for ext in (".cubin", ".ptx"):
                cpath = cache_dir / f"t4_nvrtc_{prof}_{digest}{ext}"
                if cpath.is_file():
                    raw_bytes = cpath.read_bytes()
                    break

        if not raw_bytes:
            last_err = ""
            chosen_ext = ".ptx"
            for arch_flag, ext in arch_attempts:
                prog = ctypes.c_void_p()
                rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode("utf-8"), b"t4_rollout.cu", 0, None, None)
                if rc != 0:
                    raise RuntimeError(f"nvrtcCreateProgram failed: rc={rc}")
                opts_l = [arch_flag.encode("utf-8"), *(o.encode("utf-8") for o in base_opts)]
                opts_arr = (ctypes.c_char_p * len(opts_l))(*opts_l)
                if nvrtc.nvrtcCompileProgram(prog, len(opts_l), opts_arr) == 0:
                    sz = ctypes.c_size_t()
                    if ext == ".cubin":
                        if nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(sz)) == 0 and sz.value > 0:
                            buf = ctypes.create_string_buffer(sz.value)
                            if nvrtc.nvrtcGetCUBIN(prog, ctypes.cast(buf, ctypes.c_void_p)) == 0:
                                raw_bytes = buf.raw
                                chosen_ext = ".cubin"
                    else:
                        if nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(sz)) == 0 and sz.value > 0:
                            buf = ctypes.create_string_buffer(sz.value)
                            if nvrtc.nvrtcGetPTX(prog, ctypes.cast(buf, ctypes.c_void_p)) == 0:
                                raw_bytes = buf.raw
                                chosen_ext = ".ptx"
                    nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
                    if raw_bytes:
                        break
                else:
                    lsz = ctypes.c_size_t()
                    nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(lsz))
                    lbuf = ctypes.create_string_buffer(max(1, lsz.value))
                    nvrtc.nvrtcGetProgramLog(prog, ctypes.cast(lbuf, ctypes.c_void_p))
                    last_err = lbuf.value.decode("utf-8", errors="replace")
                    nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

            if not raw_bytes:
                raise RuntimeError(f"NVRTC compile failed for T4 {prof} (tpn={tpn}, rw={reg_wek}):\n{last_err}")

            if cache_dir is not None:
                cache_dir.mkdir(parents=True, exist_ok=True)
                fd, tmp_name = tempfile.mkstemp(prefix=f".tmp_t4nv_{prof}_{digest}_", dir=str(cache_dir))
                with os.fdopen(fd, "wb") as f:
                    f.write(raw_bytes)
                os.replace(tmp_name, cache_dir / f"t4_nvrtc_{prof}_{digest}{chosen_ext}")

        img = ctypes.create_string_buffer(raw_bytes, len(raw_bytes))
        mod, fn = ctypes.c_void_p(), ctypes.c_void_p()
        rc_load = nvcuda.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(img, ctypes.c_void_p))
        if rc_load != 0:
            raise RuntimeError(f"cuModuleLoadData failed: rc={rc_load}")
        rc_fn = nvcuda.cuModuleGetFunction(ctypes.byref(fn), mod, b"t4_rollout_chunk")
        if rc_fn != 0:
            raise RuntimeError(f"cuModuleGetFunction failed: rc={rc_fn}")

        shm, loc, regs = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        nvcuda.cuFuncGetAttribute(ctypes.byref(shm), CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, fn)
        nvcuda.cuFuncGetAttribute(ctypes.byref(loc), CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, fn)
        nvcuda.cuFuncGetAttribute(ctypes.byref(regs), CU_FUNC_ATTRIBUTE_NUM_REGS, fn)
        nvcuda.cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100)

        blks_sm = ctypes.c_int()
        nvcuda.cuOccupancyMaxActiveBlocksPerMultiprocessor(
            ctypes.byref(blks_sm), fn, int(bt), ctypes.c_size_t(0)
        )

        attrs = {
            "profile": prof,
            "sm": f"sm_{maj}{min_}",
            "sm_count": int(props.multi_processor_count),
            "tpn": int(tpn),
            "reg_wek": int(reg_wek),
            "block_threads": int(bt),
            "shared_bytes": int(shm.value),
            "local_spill_bytes": int(loc.value),
            "num_regs": int(regs.value),
            "active_blks_per_sm": int(blks_sm.value),
            "strict_fp32": bool(strict_fp32),
            "plastic": bool(plastic),
            "frozen_fluid": bool(frozen_fluid),
        }
        cand_tuple = (mod, fn, attrs)
        last_tuple = cand_tuple
        if int(shm.value) <= max_optin and int(loc.value) == 0 and int(blks_sm.value) >= 1:
            if best_tuple is None or int(blks_sm.value) > int(best_tuple[2]["active_blks_per_sm"]):
                best_tuple = cand_tuple
            if int(blks_sm.value) >= int(min_blks):
                best_tuple = cand_tuple
                break

    if best_tuple is None:
        best_tuple = last_tuple
    assert best_tuple is not None
    _, _, final_attrs = best_tuple
    assert final_attrs["shared_bytes"] <= max_optin, f"T4 SMEM {final_attrs['shared_bytes']} > {max_optin}: {final_attrs}"
    assert final_attrs["local_spill_bytes"] == 0, f"T4 register spill detected: {final_attrs}"
    assert final_attrs["active_blks_per_sm"] >= 1, f"T4 zero active blocks/SM: {final_attrs}"

    _T4_KERNEL_CACHE[key] = best_tuple
    return nvcuda, best_tuple[1], final_attrs


def _pack_t4_coalesced_geometry(
    *,
    geom: dict[str, Any],
    n_mid: int,
    k_syn: int,
    tpn: int,
) -> dict[str, Any]:
    """Pack `(U, ...)` geometry into coalesced float4/float buffers cached on `geom`."""
    cache: dict[int, dict[str, Any]] = geom.setdefault("_nvrtc_packed", {})
    if tpn in cache:
        return cache[tpn]

    if geom.get("_t4_geom_dedup_valid", False):
        geom_id_b = geom["_geom_id_b"]
        pos_tis_u = geom["_pos_tis_u"].contiguous()
        syn_nb_u = geom["_syn_nb_u"]
        u_ji_u = geom["_u_ji_u"]
    else:
        b_size = int(geom["pos_tis"].shape[0])
        dev = geom["pos_tis"].device
        geom_id_b = torch.arange(b_size, dtype=torch.int32, device=dev)
        pos_tis_u = geom["pos_tis"].contiguous()
        syn_nb_u = geom["syn_nb"]
        u_ji_u = geom["u_ji"]

    u_cnt = int(pos_tis_u.shape[0])
    edges_per_t = k_syn // tpn
    n_mid_t = n_mid * tpn

    u_mid = u_ji_u[:, :n_mid, :, :].reshape(u_cnt, n_mid, tpn, edges_per_t, 3).permute(0, 3, 1, 2, 4)
    nb_mid = syn_nb_u[:, :n_mid, :].to(torch.int32).reshape(u_cnt, n_mid, tpn, edges_per_t).permute(0, 3, 1, 2)
    nb_mid_f = nb_mid.view(torch.float32).unsqueeze(-1)
    syn_u4_mL = torch.cat([u_mid, nb_mid_f], dim=-1).reshape(u_cnt, edges_per_t, n_mid_t, 4).contiguous()

    k_syn_mL, k_syn_aL = _pack_state_mL_aL(geom["k_syn_hat"], n_mid=n_mid, k_syn=k_syn, tpn=tpn)

    u_a = u_ji_u[:, n_mid:, :, :]
    nb_a_f = syn_nb_u[:, n_mid:, :].to(torch.int32).view(torch.float32).unsqueeze(-1)
    syn_u4_aL = torch.cat([u_a, nb_a_f], dim=-1).reshape(u_cnt, ACTION_DIM * k_syn, 4).contiguous()

    packed = {
        "geom_id_b": geom_id_b.to(torch.int32).contiguous(),
        "pos_tis_u": pos_tis_u.to(torch.float32).contiguous(),
        "syn_u4_mL": syn_u4_mL,
        "k_syn_mL": k_syn_mL.to(torch.float32).contiguous(),
        "syn_u4_aL": syn_u4_aL,
        "k_syn_aL": k_syn_aL.to(torch.float32).contiguous(),
    }
    cache[tpn] = packed
    return packed


# ---------------------------------------------------------------------------
# CUDA Rollout Launcher
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_t4_rollout_cuda(
    *,
    state: dict[str, torch.Tensor],
    geom: dict[str, Any],
    stream: Any,
    k_start: int = 0,
    k_end: int | None = None,
    input_mode: str = "clamped",
    plastic: bool = True,
    frozen_fluid: bool = False,
    no_read_gate: bool = False,
    no_write_gate: bool = False,
    no_fwd_flow: bool = False,
    no_modulator: bool = False,
    no_advect_c: bool = False,
    zero_force: bool = False,
    omit_ctx: bool = False,
    omit_cue1: bool = False,
    omit_sensory: bool = False,
    use_gumbel: bool = True,
    gumbel_seed: int = 12345,
    paired_halves: bool = False,
    shuffled_rewards: torch.Tensor | None = None,
    fluid_substeps: int = 1,
    mod_steps: int = 3,
    mid_glob_weight: float = 0.0,
    record_traces: bool = False,
    gpu_profile: str = "auto",
) -> dict[str, Any]:
    """Execute T4 rollout via pure-FP32 NVRTC CUDA kernel and update `state` in-place."""
    from experiments.genomic_agent.litmus_worlds import PHASE_CUE1
    from t1_slow_vortex import compute_box_flow_diagnostics

    PHASE_CTX = 4
    im_norm = str(input_mode).strip().lower()
    if im_norm not in ("clamped", "pulse"):
        raise ValueError(f"Unsupported input_mode={input_mode!r}")
    input_pulse = (im_norm == "pulse")

    enforce_pure_fp32()
    dev = state["W"].device
    if dev.type != "cuda":
        raise RuntimeError(f"run_t4_rollout_cuda requires CUDA device, got {dev}")

    b_size = int(state["W"].shape[0])
    n_mid = int(geom["n_mid"])
    n_tis = int(geom["n_tis"])
    k_syn = int(geom["k_syn"])
    t_end = int(stream.total_ticks if k_end is None else k_end)
    n_k = t_end - int(k_start)

    if paired_halves and b_size % 2 != 0:
        raise ValueError(f"paired_halves=True requires even batch size, got {b_size}")

    nvcuda, fn, attrs = compile_t4_nvrtc_kernel(
        n_mid=n_mid,
        k_syn=k_syn,
        plastic=plastic,
        frozen_fluid=frozen_fluid,
        gpu_profile=gpu_profile,
        strict_fp32=True,
    )
    tpn = int(attrs["tpn"])
    bt = int(attrs["block_threads"])
    packed_g = _pack_t4_coalesced_geometry(geom=geom, n_mid=n_mid, k_syn=k_syn, tpn=tpn)

    W_mL, W_aL = _pack_state_mL_aL(state["W"], n_mid=n_mid, k_syn=k_syn, tpn=tpn)
    e_mL, e_aL = _pack_state_mL_aL(state["e_mat"], n_mid=n_mid, k_syn=k_syn, tpn=tpn)

    u = state["u"].to(torch.float32).contiguous().clone()
    h = state["h"].to(torch.float32).contiguous().clone()
    u_bar = state["u_bar"].to(torch.float32).contiguous().clone()
    v_rms = state["v_rms"].to(torch.float32).contiguous().clone()
    c_rms = state["c_rms"].to(torch.float32).contiguous().clone()
    vel_x = state["vel"][..., 0].to(torch.float32).contiguous().clone()
    vel_y = state["vel"][..., 1].to(torch.float32).contiguous().clone()
    vel_z = state["vel"][..., 2].to(torch.float32).contiguous().clone()
    c_node = state["c_node"].to(torch.float32).contiguous().clone()
    grid_p = state["grid_p"].to(torch.float32).contiguous().clone()
    grid_vx = state["grid_vx"].to(torch.float32).contiguous().clone()
    grid_vy = state["grid_vy"].to(torch.float32).contiguous().clone()
    grid_vz = state["grid_vz"].to(torch.float32).contiguous().clone()
    grid_c = state["grid_c"].to(torch.float32).contiguous().clone()
    r_bar = state["r_bar"].to(torch.float32).contiguous().clone()

    d_ticks_i = geom["d_ticks"].reshape(b_size).to(device=dev, dtype=torch.int32).contiguous()
    max_d = int(d_ticks_i.max().item())
    blk_order = torch.argsort(d_ticks_i, descending=True).to(torch.int32).contiguous()

    obs_eff = stream.obs_unit.to(device=dev, dtype=torch.float32)
    if (not omit_sensory) and omit_ctx and stream.phase_unit is not None:
        obs_eff = torch.where((stream.phase_unit == PHASE_CTX)[..., None], torch.zeros_like(obs_eff), obs_eff)
    if (not omit_sensory) and omit_cue1 and stream.phase_unit is not None:
        obs_eff = torch.where((stream.phase_unit == PHASE_CUE1)[..., None], torch.zeros_like(obs_eff), obs_eff)
    obs_eff = obs_eff.contiguous()

    tgt_unit_i = stream.target_unit.to(device=dev, dtype=torch.int32).contiguous()
    rdy_unit_u8 = stream.ready_unit.to(device=dev, dtype=torch.uint8).contiguous()
    rdy_any_k_u8 = stream.ready_unit.any(dim=1).to(device=dev, dtype=torch.uint8).contiguous()

    if use_gumbel and n_k > 0:
        gumbel_all = build_t4_gumbel_stream(
            n_k=n_k, b_size=b_size, gumbel_seed=gumbel_seed, paired_halves=paired_halves, device=dev
        ).contiguous()
    else:
        gumbel_all = torch.zeros((1,), dtype=torch.float32, device=dev)
    g_b = (b_size // 2) if paired_halves else b_size

    has_shuf = shuffled_rewards is not None
    shuf_r = (
        shuffled_rewards.to(device=dev, dtype=torch.float32).contiguous()
        if has_shuf
        else torch.zeros((1,), dtype=torch.float32, device=dev)
    )

    param_keys = (
        "a_act", "lam_u", "temp_act", "eta_w", "lam_w", "lam_e_trial", "lam_ubar", "lam_r",
        "nu", "mu_visc", "mu_adv", "c_f", "c_v2u", "alpha_read", "beta_read",
        "beta_write", "gamma_c", "mu_diff_c", "beta_mod",
    )
    p_bufs = [geom[pk].reshape(b_size).to(device=dev, dtype=torch.float32).contiguous() for pk in param_keys]

    r_sum = torch.zeros((b_size,), dtype=torch.float32, device=dev)
    rdy_cnt = torch.zeros((b_size,), dtype=torch.float32, device=dev)
    dead_cnt = torch.zeros((b_size,), dtype=torch.float32, device=dev)
    c_rms_sum = torch.zeros((b_size,), dtype=torch.float64, device=dev)

    rec_rew = torch.empty((max(1, n_k), b_size), dtype=torch.float32, device=dev) if record_traces else None
    rec_cm = torch.empty((max(1, n_k), b_size), dtype=torch.uint8, device=dev) if record_traces else None
    rec_ht = torch.empty((max(1, n_k), b_size), dtype=torch.uint8, device=dev) if record_traces else None

    chunk_trials = suggest_t4_chunk_trials(
        max_d,
        b_size=b_size,
        total_ticks=max(1, n_k),
        gpu_profile=gpu_profile,
        sm_count=int(attrs["sm_count"]),
    )
    stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)

    def _p_i(val: int) -> ctypes.c_int:
        return ctypes.c_int(int(val))

    def _p_f(val: float) -> ctypes.c_float:
        return ctypes.c_float(float(val))

    def _p_ptr(t: torch.Tensor | None) -> ctypes.c_void_p:
        return ctypes.c_void_p(0 if t is None else t.data_ptr())

    allow_modulator = plastic and (not frozen_fluid) and (not no_modulator)
    mod_cnt = int(rdy_any_k_u8[int(k_start) : t_end].sum().item()) if (allow_modulator and n_k > 0) else 0

    for ck_start in range(int(k_start), t_end, chunk_trials):
        ck_end = min(t_end, ck_start + chunk_trials)
        args = [
            _p_i(ck_start),
            _p_i(ck_end),
            _p_i(int(k_start)),
            _p_i(b_size),
            _p_i(n_mid),
            _p_i(n_tis),
            _p_i(int(stream.b_unit)),
            _p_i(int(input_pulse)),
            _p_i(int(omit_sensory)),
            _p_i(int(no_read_gate)),
            _p_i(int(no_write_gate)),
            _p_i(int(no_fwd_flow)),
            _p_i(int(no_modulator)),
            _p_i(int(no_advect_c)),
            _p_i(int(zero_force)),
            _p_i(int(use_gumbel)),
            _p_i(g_b),
            _p_i(int(paired_halves)),
            _p_i(int(has_shuf)),
            _p_i(max(1, int(fluid_substeps))),
            _p_i(max(1, int(mod_steps))),
            _p_f(float(stream.r_hit)),
            _p_f(float(stream.r_miss)),
            _p_f(float(stream.r_off)),
            _p_f(float(mid_glob_weight)),
            _p_ptr(blk_order),
            _p_ptr(packed_g["geom_id_b"]),
            _p_ptr(d_ticks_i),
            _p_ptr(obs_eff),
            _p_ptr(tgt_unit_i),
            _p_ptr(rdy_unit_u8),
            _p_ptr(rdy_any_k_u8),
            _p_ptr(gumbel_all),
            _p_ptr(shuf_r),
            _p_ptr(packed_g["pos_tis_u"]),
            _p_ptr(packed_g["syn_u4_mL"]),
            _p_ptr(packed_g["k_syn_mL"]),
            _p_ptr(packed_g["syn_u4_aL"]),
            _p_ptr(packed_g["k_syn_aL"]),
            *[_p_ptr(pb) for pb in p_bufs],
            _p_ptr(W_mL),
            _p_ptr(e_mL),
            _p_ptr(W_aL),
            _p_ptr(e_aL),
            _p_ptr(u),
            _p_ptr(h),
            _p_ptr(u_bar),
            _p_ptr(v_rms),
            _p_ptr(c_rms),
            _p_ptr(vel_x),
            _p_ptr(vel_y),
            _p_ptr(vel_z),
            _p_ptr(c_node),
            _p_ptr(grid_p),
            _p_ptr(grid_vx),
            _p_ptr(grid_vy),
            _p_ptr(grid_vz),
            _p_ptr(grid_c),
            _p_ptr(r_bar),
            _p_ptr(r_sum),
            _p_ptr(rdy_cnt),
            _p_ptr(dead_cnt),
            _p_ptr(c_rms_sum),
            _p_ptr(rec_rew),
            _p_ptr(rec_cm),
            _p_ptr(rec_ht),
        ]
        kparams = (ctypes.c_void_p * len(args))(*(ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args))
        rc = nvcuda.cuLaunchKernel(
            fn,
            b_size, 1, 1,
            bt, 1, 1,
            0, stream_ptr,
            kparams, None,
        )
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel failed for T4 chunk [{ck_start}, {ck_end}): rc={rc}")

    W_out = _unpack_state_mL_aL(W_mL, W_aL, n_mid=n_mid, k_syn=k_syn, tpn=tpn)
    e_out = _unpack_state_mL_aL(e_mL, e_aL, n_mid=n_mid, k_syn=k_syn, tpn=tpn)

    state["W"].copy_(W_out)
    state["e_mat"].copy_(e_out)
    state["u"].copy_(u)
    state["h"].copy_(h)
    state["u_bar"].copy_(u_bar)
    state["v_rms"].copy_(v_rms)
    state["c_rms"].copy_(c_rms)
    state["vel"].copy_(torch.stack([vel_x, vel_y, vel_z], dim=-1))
    state["c_node"].copy_(c_node)
    state["grid_p"].copy_(grid_p)
    state["grid_vx"].copy_(grid_vx)
    state["grid_vy"].copy_(grid_vy)
    state["grid_vz"].copy_(grid_vz)
    state["grid_c"].copy_(grid_c)
    state["r_bar"].copy_(r_bar)

    flow_diag = compute_box_flow_diagnostics(state["grid_vx"], state["grid_vy"], state["grid_vz"], state["vel"])
    if mod_cnt > 0:
        flow_diag["c_rms_mean"] = float((c_rms_sum.sum().item()) / float(b_size * n_tis * mod_cnt))
    else:
        flow_diag["c_rms_mean"] = 0.0

    # Report end-of-horizon read/write gate dispersion without extra inner-loop host syncs
    vel_cur = state["vel"]
    vh_cur = vel_cur * torch.rsqrt((vel_cur * vel_cur).sum(dim=-1, keepdim=True) + 0.05 * 0.05)
    s_cur = (vh_cur[:, :, None, :] * geom["u_ji"]).sum(dim=-1)
    if (not frozen_fluid) and (not no_read_gate):
        g_rd = 1.0 + geom["alpha_read"][:, None, None] * torch.tanh(geom["beta_read"][:, None, None] * s_cur)
        flow_diag["g_read_std"] = float(g_rd.std().item())
    else:
        flow_diag["g_read_std"] = 0.0
    if (not frozen_fluid) and (not no_write_gate):
        g_wr = 2.0 * torch.sigmoid(geom["beta_write"][:, None, None] * s_cur)
        flow_diag["g_write_std"] = float(g_wr.std().item())
    else:
        flow_diag["g_write_std"] = 0.0

    out: dict[str, Any] = {
        "mean_return_per_ready": (r_sum / rdy_cnt.clamp_min(1.0)),
        "dead_motor_frac": float((dead_cnt / rdy_cnt.clamp_min(1.0)).mean().item()),
        "flow_diag": flow_diag,
        "cuda_attrs": attrs,
    }
    if record_traces:
        out["rec_rew"] = rec_rew
        out["rec_cm"] = rec_cm.bool()
        out["rec_ht"] = rec_ht.bool()
    return out


# ---------------------------------------------------------------------------
# Pure-FP32 CUDA vs PyTorch Parity Audit + 1-Gen Benchmark
# ---------------------------------------------------------------------------

def verify_t4_cuda_parity(
    *,
    era_len: int = 12,
    n_mid: int = 192,
    k_syn: int = 16,
    max_d: int = 24,
    mod_steps: int = 3,
    tol: float = 2e-3,
    gpu_profile: str = "auto",
) -> dict[str, Any]:
    """Verify IEEE-754 FP32 parity across all T4 worlds and surgical ablation switches."""
    import t4_vascular_router as t4

    enforce_pure_fp32()
    if not torch.cuda.is_available():
        raise RuntimeError("verify_t4_cuda_parity requires a CUDA GPU.")
    dev = torch.device("cuda")

    base = t4.make_t4_init_center()
    rng = torch.Generator(device="cpu").manual_seed(20261214)
    randn_raw = torch.randn((4, t4.T4_DIM), generator=rng, dtype=torch.float32)
    raw = (base[None, :] + 0.20 * randn_raw).to(dev)
    raw[0] = base.to(dev)
    raw_stress = (base[None, :] + 0.45 * randn_raw).to(dev)
    raw_stress[0] = base.to(dev)
    b_seeds = [5101, 5102, 5101, 5103]

    cases_by_world: dict[str, list[tuple[str, dict[str, Any]]]] = {
        "ep3_a4": [
            ("full_clamped", {}),
            ("full_pulse", {"input_mode": "pulse"}),
            ("frozen_fluid", {"frozen_fluid": True}),
            ("no_read_gate", {"no_read_gate": True}),
            ("no_write_gate", {"no_write_gate": True}),
            ("no_fwd_flow", {"no_fwd_flow": True}),
            ("no_modulator", {"no_modulator": True}),
            ("no_advect_c", {"no_advect_c": True}),
            ("zero_force", {"zero_force": True}),
            ("no_plasticity", {"plastic": False}),
            ("shuffled_reward", {"shuffled": True}),
            ("omit_ctx", {"omit_ctx": True}),
            ("omit_cue1", {"omit_cue1": True}),
            ("omit_sensory", {"omit_sensory": True}),
            ("paired_halves_gumbel", {"paired_halves": True, "gumbel_seed": 777}),
        ],
        "mirror_a4": [
            ("full_clamped", {}),
            ("frozen_fluid", {"frozen_fluid": True}),
            ("no_read_gate", {"no_read_gate": True}),
            ("no_write_gate", {"no_write_gate": True}),
            ("no_modulator", {"no_modulator": True}),
        ],
    }
    stress_cases_by_world: dict[str, list[tuple[str, dict[str, Any]]]] = {
        "ep3_a4": [
            ("full_clamped", {}),
            ("full_pulse", {"input_mode": "pulse"}),
            ("no_advect_c", {"no_advect_c": True}),
        ],
    }
    long_cases_by_world: dict[str, list[tuple[str, dict[str, Any]]]] = {
        "ep3_a4": [
            ("frozen_fluid", {"frozen_fluid": True}),
        ],
    }

    strict_keys = frozenset(
        {
            "ep3_a4/frozen_fluid",
            "ep3_a4/zero_force",
            "ep3_a4/omit_sensory",
            "mirror_a4/frozen_fluid",
        }
    )
    report: dict[str, Any] = {}
    state_keys = (
        "W", "e_mat", "u", "h", "u_bar", "v_rms", "c_rms", "vel", "c_node",
        "grid_p", "grid_vx", "grid_vy", "grid_vz", "grid_c", "r_bar",
    )

    def _run_parity_pass(
        suite_cases: dict[str, list[tuple[str, dict[str, Any]]]],
        *,
        raw_genomes: torch.Tensor,
        pass_era_len: int,
        pass_tol: float,
        key_prefix: str,
    ) -> None:
        for w_tag, cases in suite_cases.items():
            stream = t4.build_t4_stream(w_tag, [101, 202], split="dev", era_len=pass_era_len, device=dev)
            shuf_t = torch.full((stream.total_ticks, stream.b_unit), stream.r_miss, dtype=torch.float32, device=dev)
            for cname, kw in cases:
                kw_run = dict(kw)
                if kw_run.pop("shuffled", False):
                    kw_run["shuffled_rewards"] = shuf_t

                st_py, gm_py = t4.init_t4_batch(
                    raw_genomes=raw_genomes, birth_seeds=b_seeds, n_mid=n_mid, k_syn=k_syn, max_d=max_d, device=dev
                )
                st_cu, gm_cu = t4.init_t4_batch(
                    raw_genomes=raw_genomes, birth_seeds=b_seeds, n_mid=n_mid, k_syn=k_syn, max_d=max_d, device=dev
                )

                res_py = t4.run_t4_rollout(
                    state=st_py, geom=gm_py, stream=stream, mod_steps=mod_steps, record_traces=True, backend="pytorch", **kw_run
                )
                res_cu = run_t4_rollout_cuda(
                    state=st_cu, geom=gm_cu, stream=stream, mod_steps=mod_steps, record_traces=True, gpu_profile=gpu_profile, **kw_run
                )

                hit_diff = int((res_py["rec_ht"] != res_cu["rec_ht"]).sum().item())
                cm_diff = int((res_py["rec_cm"] != res_cu["rec_cm"]).sum().item())
                rew_diff = float((res_py["rec_rew"] - res_cu["rec_rew"]).abs().max().item())
                crms_diff = abs(float(res_py["flow_diag"]["c_rms_mean"]) - float(res_cu["flow_diag"]["c_rms_mean"]))
                diffs = {k: float((st_py[k] - st_cu[k]).abs().max().item()) for k in state_keys}
                max_diff = max(rew_diff, crms_diff, *diffs.values())

                key = f"{key_prefix}{w_tag}/{cname}"
                case_tol = min(pass_tol, 1e-5) if key in strict_keys else pass_tol
                assert hit_diff == 0 and cm_diff == 0, f"{key}: hit_diff={hit_diff}, cm_diff={cm_diff}"
                assert max_diff <= case_tol, f"{key}: max_diff={max_diff:.3e} > tol={case_tol:.3e} | diffs={diffs}"

                report[key] = {
                    "hit_diff": hit_diff,
                    "max_diff": round(max_diff, 10),
                    "spill_bytes": int(res_cu["cuda_attrs"]["local_spill_bytes"]),
                    "active_blks_per_sm": int(res_cu["cuda_attrs"]["active_blks_per_sm"]),
                }
                print(
                    f"  [T4 PARITY] {key:32s} | hit_diff={hit_diff} | max_diff={max_diff:.3e} "
                    f"| spill={res_cu['cuda_attrs']['local_spill_bytes']}B "
                    f"blks/sm={res_cu['cuda_attrs']['active_blks_per_sm']} PASS",
                    flush=True,
                )

    w_era = max(2, int(era_len) // 3)
    _run_parity_pass(cases_by_world, raw_genomes=raw, pass_era_len=w_era, pass_tol=float(tol), key_prefix="")
    _run_parity_pass(stress_cases_by_world, raw_genomes=raw_stress, pass_era_len=2, pass_tol=5e-4, key_prefix="stress6/")
    _run_parity_pass(long_cases_by_world, raw_genomes=raw, pass_era_len=80, pass_tol=5e-4, key_prefix="long240/")
    return report


def bench_t4_cuda_gen(
    *,
    world_tag: str = "ep3_a4",
    n_pop: int = 96,
    n_dev: int = 4,
    era_len: int = 2400,
    n_mid: int = 192,
    k_syn: int = 16,
    max_d: int = 24,
    mod_steps: int = 3,
    gpu_profile: str = "auto",
) -> dict[str, Any]:
    """Benchmark 1 full GA generation (`B = 2 * n_pop * n_dev`, `7,200` ticks)."""
    import t4_vascular_router as t4

    enforce_pure_fp32()
    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    prof = resolve_t4_gpu_profile(gpu_profile, props)
    par_seeds = recommended_parallel_seeds(props, gpu_profile=prof)

    rng = torch.Generator(device="cpu").manual_seed(123)
    center = t4.make_t4_init_center()
    pop = (center[None, :] + 0.55 * torch.randn((2 * n_pop, t4.T4_DIM), generator=rng, dtype=torch.float32)).to(dev)
    rep_pop = pop.repeat_interleave(n_dev, dim=0)
    dev_seeds = list(t4.dynamic_dev_seeds(0, 1, n_dev))
    b_seeds = [1009 + w for _ in range(2 * n_pop) for w in range(n_dev)]

    stream = t4.build_t4_stream(world_tag, dev_seeds, split="dev", era_len=era_len, device=dev)
    st0, gm0 = t4.init_t4_batch(raw_genomes=rep_pop, birth_seeds=b_seeds, n_mid=n_mid, k_syn=k_syn, max_d=max_d, device=dev)
    run_t4_rollout_cuda(state=st0, geom=gm0, stream=stream, mod_steps=mod_steps, record_traces=True, gpu_profile=gpu_profile)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    st, gm = t4.init_t4_batch(raw_genomes=rep_pop, birth_seeds=b_seeds, n_mid=n_mid, k_syn=k_syn, max_d=max_d, device=dev)
    res = run_t4_rollout_cuda(state=st, geom=gm, stream=stream, mod_steps=mod_steps, record_traces=True, gpu_profile=gpu_profile)
    torch.cuda.synchronize()
    gen_sec = time.perf_counter() - t0

    attrs = res["cuda_attrs"]
    est_360g_min = (360.0 * gen_sec) / 60.0
    print(
        f"[T4 BENCH] GPU={props.name} (prof={prof}, SMs={props.multi_processor_count}) "
        f"| B={rep_pop.shape[0]} ticks={stream.total_ticks} k_syn={k_syn} "
        f"| bt={attrs['block_threads']} tpn={attrs['tpn']} rw={attrs['reg_wek']} "
        f"regs={attrs['num_regs']} shm={attrs['shared_bytes']}B spill={attrs['local_spill_bytes']}B "
        f"blks/sm={attrs['active_blks_per_sm']} "
        f"| 1-gen={gen_sec:.2f}s | est 360g(1seed)~{est_360g_min:.1f}m | par_seeds={par_seeds}",
        flush=True,
    )
    return {
        "gpu": props.name,
        "profile": prof,
        "sm_count": int(props.multi_processor_count),
        "recommended_parallel_seeds": par_seeds,
        "gen_sec": round(gen_sec, 3),
        "est_360g_1seed_min": round(est_360g_min, 2),
        "cuda_attrs": attrs,
    }
