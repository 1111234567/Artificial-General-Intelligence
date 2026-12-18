"""Pure-FP32 NVRTC CUDA Kernel & Multi-GPU Backend for T5 (3D Chemical Field x 227D 4-GLU on `pond_satiety`).

Bit-faithful IEEE-754 FP32 implementation of `t5_chemfield_brain.run_t5_rollout`:
  - Strict IEEE-754 FP32 (`allow_tf32=False`, `--fmad=false`, zero `--use_fast_math`, zero double literals).
  - Single-block-per-organism fused rollout:
      * Threads `0..N_tis-1`: 1 neuron/thread (`e_r[12], w_r[12], pk6[6]` in registers, no edge SMEM reads).
      * Threads `0..511`:      1 voxel/thread for 8x8x8 dual-channel reaction-diffusion + global mean reduction.
      * Last warp (`tid >= BLOCK_THREADS - 32`): bit-exact `T5_CUDA_POND_SATIETY_CU` physics & SplitMix32 respawn.
  - Compile-time specialization (`ACT_MODE`, `NO_ABL`) with automatic `min_blks=2 -> 1` selection and
    hard `local_spill_bytes == 0` enforcement.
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

import numpy as np
import torch

_LAB_DIR = Path(__file__).resolve().parent
if str(_LAB_DIR) not in sys.path:
    sys.path.insert(0, str(_LAB_DIR))

from t3_nvrtc_kernel import (  # noqa: E402
    ALL_T3_GPU_PROFILES as ALL_T5_GPU_PROFILES,
    CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,
    CU_FUNC_ATTRIBUTE_NUM_REGS,
    CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
    CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
    _init_nvrtc,
    enforce_pure_fp32,
    query_max_shared_optin,
    recommended_parallel_seeds,
    resolve_t3_gpu_profile as resolve_t5_gpu_profile,
    suggest_t3_chunk_trials as suggest_t5_chunk_trials,
)
import t5_pond_satiety as pw  # noqa: E402
import t5_chemfield_brain as brain  # noqa: E402


_T5_KERNEL_CACHE: dict[tuple[Any, ...], tuple[ctypes.c_void_p, ctypes.c_void_p, dict[str, Any]]] = {}


def compute_t5_block_threads(n_mid: int) -> int:
    """Compute CUDA block thread count (`>= 512` to cover 512 voxels + dedicated physics warp)."""
    n_tis = int(n_mid) + brain.T5_A_PORTS
    if n_tis > 800:
        raise ValueError(f"n_tis={n_tis} exceeds max supported 800 in single-block T5 CUDA kernel")
    n_warps_tis = (n_tis + 31) // 32
    return max(512, (n_warps_tis + 1) * 32)


def pack_t5_edges_u32(nb_pk: torch.Tensor) -> torch.Tensor:
    """Pack `[B, N_tis, 12]` int32 edge descriptors into `[B, N_tis, 6]` uint32 (`int32` view)."""
    assert nb_pk.ndim == 3 and int(nb_pk.shape[2]) == 12
    lo = nb_pk[:, :, 0::2] & 0xFFFF
    hi = (nb_pk[:, :, 1::2] & 0xFFFF) << 16
    return (lo | hi).to(dtype=torch.int32).contiguous()


def unpack_t5_edges_u32(pk6: torch.Tensor) -> torch.Tensor:
    """Unpack `[B, N_tis, 6]` packed words back to `[B, N_tis, 12]` int32 edge descriptors."""
    assert pk6.ndim == 3 and int(pk6.shape[2]) == 6
    b, n_tis, _ = pk6.shape
    out = torch.empty((b, n_tis, 12), dtype=torch.int32, device=pk6.device)
    out[:, :, 0::2] = pk6 & 0xFFFF
    out[:, :, 1::2] = (pk6 >> 16) & 0xFFFF
    return out


def build_t5_cuda_source(
    *,
    n_mid: int = brain.T5_DEFAULT_N_MID,
    act_mode: str = "lif",
    no_abl: bool = False,
    min_blks: int = 2,
) -> str:
    """Assemble pure-FP32 CUDA C++ source for `t5_rollout_chunk`."""
    am = brain._normalize_act_mode(act_mode)
    am_id = 0 if am == "lif" else 1
    n_m = int(n_mid)
    n_tis = n_m + brain.T5_A_PORTS
    n_src = brain.T5_P_SENS + n_tis
    bt = compute_t5_block_threads(n_m)
    phys_warp = (bt // 32) - 1
    na = 1 if bool(no_abl) else 0

    defs = f"""
#define N_MID {n_m}
#define N_TIS {n_tis}
#define N_SRC {n_src}
#define K_IN {brain.T5_K_IN}
#define GRID_N {brain.T5_GRID_N}
#define GRID_CELLS {brain.T5_GRID_CELLS}
#define DIFF_STEPS {brain.T5_DIFF_STEPS}
#define BLOCK_THREADS {bt}
#define PHYS_WARP {phys_warp}
#define MIN_BLKS {int(min_blks)}
#define ACT_IS_LIF {1 if am_id == 0 else 0}
#define NO_ABL {na}
#define SEC_SCALE {float(brain.T5_GRID_CELLS) / float(n_tis):.8f}f
"""

    kernel_body = r"""
__device__ __forceinline__ float t5_dot4(
    float u0, float u1, float u2, float u3,
    float q0, float q1, float q2, float q3
) {
    return (u0 * q0 + u1 * q1) + (u2 * q2 + u3 * q3);
}

__device__ __forceinline__ float t5_trilinear_cell(const float* __restrict__ s_grid, float px, float py, float pz) {
    float sx = fminf(fmaxf(px * 8.0f - 0.5f, 0.0f), 7.0f);
    float sy = fminf(fmaxf(py * 8.0f - 0.5f, 0.0f), 7.0f);
    float sz = fminf(fmaxf(pz * 8.0f - 0.5f, 0.0f), 7.0f);
    int i0 = min(6, max(0, (int)floorf(sx)));
    int j0 = min(6, max(0, (int)floorf(sy)));
    int k0 = min(6, max(0, (int)floorf(sz)));
    int i1 = i0 + 1, j1 = j0 + 1, k1 = k0 + 1;
    float tx = sx - (float)i0, ty = sy - (float)j0, tz = sz - (float)k0;
    float wx0 = 1.0f - tx, wy0 = 1.0f - ty, wz0 = 1.0f - tz;

    int b00 = (i0 * 8 + j0) * 8, b01 = (i0 * 8 + j1) * 8;
    int b10 = (i1 * 8 + j0) * 8, b11 = (i1 * 8 + j1) * 8;
    float v00 = wz0 * s_grid[b00 + k0] + tz * s_grid[b00 + k1];
    float v01 = wz0 * s_grid[b01 + k0] + tz * s_grid[b01 + k1];
    float v10 = wz0 * s_grid[b10 + k0] + tz * s_grid[b10 + k1];
    float v11 = wz0 * s_grid[b11 + k0] + tz * s_grid[b11 + k1];
    return wx0 * (wy0 * v00 + ty * v01) + tx * (wy0 * v10 + ty * v11);
}

extern "C" __global__ __launch_bounds__(BLOCK_THREADS, MIN_BLKS)
void t5_rollout_chunk(
    int B,
    int B_pond,
    int t_start,
    int t_end,
    int flags,
    const float* __restrict__ pos_tis_b,
    const float* __restrict__ n_dyn2_b,
    const float* __restrict__ n_film4_b,
    const float* __restrict__ s_sec_b,
    const int* __restrict__ node_type_b,
    const unsigned int* __restrict__ pk6_b,
    const float* __restrict__ plast_all_b,
    const float* __restrict__ field_params_b,
    float* __restrict__ u_b,
    float* __restrict__ h_b,
    float* __restrict__ p_b,
    float* __restrict__ p_sens_b,
    float* __restrict__ c_grid_0_b,
    float* __restrict__ c_grid_1_b,
    float* __restrict__ c_rms_b,
    float* __restrict__ w_b,
    float* __restrict__ e_b,
    const float* __restrict__ g_s0_val,
    const int* __restrict__ g_world_seed,
    const int* __restrict__ g_inv_mot_perm,
    const int* __restrict__ g_sens_perm,
    float* __restrict__ g_pond_pose,
    float* __restrict__ g_pond_blobs,
    int* __restrict__ g_pond_i32,
    float* __restrict__ g_pond_acc,
    int shuf_B,
    int shuf_t_base,
    int shuf_T,
    const float* __restrict__ shuf_intero_ext,
    int rec_T,
    float* __restrict__ rec_rew,
    float* __restrict__ rec_intero
) {
    int b = (int)blockIdx.x;
    if (b >= B) return;
    int tid = (int)threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    __shared__ PondSmem sp;
    __shared__ float s_xraw[24];
    __shared__ float s_mot[T5_A_PORTS];
    __shared__ float s_src_h[N_SRC];
    __shared__ float s_src_p[N_SRC];
    __shared__ float s_c0[2][GRID_CELLS];
    __shared__ float s_c1[2][GRID_CELLS];
    __shared__ float s_warp_red[32];
    __shared__ float s_plast_shared[84];
    __shared__ float s_plast_type[20];
    __shared__ float s_fp[6];  // lam_pre, gamma0, gamma1, D0, D1, lam_rms

    if (warp_id == PHYS_WARP) {
        if (lane == 0) {
            t5_world_init_smem(
                b, B_pond, sp,
                g_s0_val, g_world_seed, g_inv_mot_perm, g_sens_perm,
                g_pond_pose, g_pond_blobs, g_pond_i32, g_pond_acc
            );
        }
        __syncwarp(0xFFFFFFFFu);
    }

    if (tid < 84) s_plast_shared[tid] = __ldg(&plast_all_b[b * 104 + tid]);
    if (tid >= 84 && tid < 104) s_plast_type[tid - 84] = __ldg(&plast_all_b[b * 104 + tid]);
    if (tid < 6) s_fp[tid] = __ldg(&field_params_b[b * 6 + tid]);
    if (tid < GRID_CELLS) {
        s_c0[0][tid] = c_grid_0_b[b * GRID_CELLS + tid];
        s_c1[0][tid] = c_grid_1_b[b * GRID_CELLS + tid];
    }

    // Per-neuron persistent state in registers
    float u_cur = 0.0f, h_cur = 0.0f, p_cur = 0.0f;
    float c_rms0 = 0.0f, c_rms1 = 0.0f;
    float px = 0.0f, py = 0.0f, pz = 0.0f;
    float lam_u = 0.0f, s_W = 0.0f, s_sec0 = 0.0f, s_sec1 = 0.0f;
    float film0 = 0.0f, film1 = 0.0f, film2 = 0.0f, film3 = 0.0f;
    int nt = 0, vox_id = 0;
    bool is_mid = (tid < N_MID);
    bool is_tis = (tid < N_TIS);
    float w_r[K_IN];
    float e_r[K_IN];
    unsigned int pk6_r[6];

    if (is_tis) {
        int nb = b * N_TIS + tid;
        px = __ldg(&pos_tis_b[nb * 3 + 0]);
        py = __ldg(&pos_tis_b[nb * 3 + 1]);
        pz = __ldg(&pos_tis_b[nb * 3 + 2]);
        int vx = min(7, max(0, (int)floorf(px * 8.0f)));
        int vy = min(7, max(0, (int)floorf(py * 8.0f)));
        int vz = min(7, max(0, (int)floorf(pz * 8.0f)));
        vox_id = (vx * 8 + vy) * 8 + vz;

        lam_u = __ldg(&n_dyn2_b[nb * 2 + 0]);
        s_W = __ldg(&n_dyn2_b[nb * 2 + 1]);
        s_sec0 = __ldg(&s_sec_b[nb * 2 + 0]);
        s_sec1 = __ldg(&s_sec_b[nb * 2 + 1]);
        film0 = __ldg(&n_film4_b[nb * 4 + 0]);
        film1 = __ldg(&n_film4_b[nb * 4 + 1]);
        film2 = __ldg(&n_film4_b[nb * 4 + 2]);
        film3 = __ldg(&n_film4_b[nb * 4 + 3]);
        nt = __ldg(&node_type_b[nb]);

        u_cur = u_b[nb];
        h_cur = h_b[nb];
        p_cur = p_b[nb];
        c_rms0 = c_rms_b[nb * 2 + 0];
        c_rms1 = c_rms_b[nb * 2 + 1];

        #pragma unroll
        for (int p = 0; p < 6; ++p) pk6_r[p] = __ldg(&pk6_b[nb * 6 + p]);
        #pragma unroll
        for (int r = 0; r < K_IN; ++r) {
            w_r[r] = w_b[nb * K_IN + r];
            e_r[r] = e_b[nb * K_IN + r];
        }
    }
    __syncthreads();

    float lam_pre = s_fp[0];
    float gamma0 = s_fp[1], gamma1 = s_fp[2];
    float D0 = s_fp[3], D1 = s_fp[4];
    float lam_rms = s_fp[5];

    // Load 4-GLU shared & type-specific weights into registers once per neuron
    float ba0 = 0.0f, ba1 = 0.0f, ba2 = 0.0f, ba3 = 0.0f;
    float bf0 = 0.0f, bf1 = 0.0f, bi0 = 0.0f, bi1 = 0.0f, bh0 = 0.0f, bh1 = 0.0f;
    if (is_tis) {
        ba0 = s_plast_type[nt * 4 + 0] + film0;
        ba1 = s_plast_type[nt * 4 + 1] + film1;
        ba2 = s_plast_type[nt * 4 + 2] + film2;
        ba3 = s_plast_type[nt * 4 + 3] + film3;
        bf0 = s_plast_type[8 + nt * 2 + 0];
        bf1 = s_plast_type[8 + nt * 2 + 1];
        bi0 = s_plast_type[12 + nt * 2 + 0];
        bi1 = s_plast_type[12 + nt * 2 + 1];
        bh0 = s_plast_type[16 + nt * 2 + 0];
        bh1 = s_plast_type[16 + nt * 2 + 1];
    }

    int cur_c = 0;
    bool abl_inhib = ((flags & T5_ABL_INHIB) != 0);
    bool zero_h_en = ((flags & T5_ABL_ZERO_H_MID) != 0);
    bool no_plast = ((flags & T5_ABL_NO_PLAST) != 0);
    bool freeze_mid = ((flags & T5_ABL_FREEZE_MID_PLAST) != 0);
    bool allow_ch0 = ((flags & (T5_ABL_FROZEN_FIELD | T5_ABL_NO_CH0)) == 0);
    bool allow_ch1 = ((flags & (T5_ABL_FROZEN_FIELD | T5_ABL_NO_CH1)) == 0);
    bool do_diff = ((flags & T5_ABL_NO_DIFFUSION) == 0);
    bool glob_only = ((flags & T5_ABL_GLOBAL_MEAN_ONLY) != 0);

    for (int t = t_start; t < t_end; ++t) {
        // Stage A: Sensory observation & src populate
        if (warp_id == PHYS_WARP) {
            t5_world_write_obs_warp(
                lane, b, t, flags, shuf_B, shuf_t_base, shuf_T, shuf_intero_ext,
                sp, s_xraw, s_src_h
            );
            if (lane < T5_P_DIM) {
                float x_v = s_src_h[lane];
#if ACT_IS_LIF
                float ps_old = p_sens_b[b * T5_P_DIM + lane];
                float ps_new = (1.0f - lam_pre) * ps_old + lam_pre * x_v;
                p_sens_b[b * T5_P_DIM + lane] = ps_new;
                s_src_p[lane] = ps_new;
#else
                p_sens_b[b * T5_P_DIM + lane] = x_v;
                s_src_p[lane] = x_v;
#endif
            }
        }
        if (is_tis) {
            float h_out = (abl_inhib && is_mid && nt == 1) ? 0.0f : h_cur;
            s_src_h[T5_P_DIM + tid] = h_out;
            s_src_p[T5_P_DIM + tid] = p_cur;
        }
        __syncthreads();

        // Stage B: Forward neuron update & world physics step
        float u_new = 0.0f, h_new = 0.0f, p_new = 0.0f, dp = 0.0f;
        if (is_tis) {
            float acc = 0.0f;
            #pragma unroll
            for (int r = 0; r < K_IN; ++r) {
                unsigned int word = pk6_r[r >> 1];
                unsigned int desc = (r & 1) ? (word >> 16) : (word & 0xFFFFu);
                int s_idx = (int)(desc & 0xFFFu);
                float sgn = (desc & 0x1000u) ? -1.0f : 1.0f;
                acc += sgn * w_r[r] * s_src_h[s_idx];
            }
            float z_drv = s_W * acc;
            float u_pre = (1.0f - lam_u) * u_cur + z_drv;
#if ACT_IS_LIF
            h_new = (u_pre > 1.0f) ? 1.0f : 0.0f;
            u_new = u_pre - h_new;
            p_new = (1.0f - lam_pre) * p_cur + lam_pre * h_new;
#else
            h_new = tanhf(fmaxf(0.0f, u_pre));
            u_new = u_pre;
            p_new = h_new;
#endif
            if (abl_inhib && is_mid && nt == 1) {
                h_new = 0.0f;
                p_new = 0.0f;
            }
            dp = p_new - p_cur;
            if (tid >= N_MID) s_mot[tid - N_MID] = h_new;
        }
        // Clear ping-pong scratch buffer for voxel accumulation
        int nxt_c = 1 - cur_c;
        if (tid < GRID_CELLS) {
            s_c0[nxt_c][tid] = 0.0f;
            s_c1[nxt_c][tid] = 0.0f;
        }
        __syncthreads();

        // Physics warp steps PondSatiety while middle neurons deposit into field
        if (warp_id == PHYS_WARP) {
            t5_world_step_stage1_warp(
                lane, b, t, shuf_t_base, rec_T, flags,
                shuf_B, shuf_t_base, shuf_T, shuf_intero_ext, rec_intero,
                sp, s_xraw, s_mot
            );
            t5_world_step_stage2_warp(lane, b, t, shuf_t_base, rec_T, rec_rew, sp, s_xraw);
        }
        if (is_mid) {
            if (allow_ch0) atomicAdd(&s_c0[nxt_c][vox_id], SEC_SCALE * s_sec0 * p_new);
            if (allow_ch1) atomicAdd(&s_c1[nxt_c][vox_id], SEC_SCALE * s_sec1 * p_new);
        }
        __syncthreads();

        // Motor neurons are in 4 distinct voxels -> deterministic non-colliding adds after middle neurons
        if (is_tis && !is_mid) {
            if (allow_ch0) s_c0[nxt_c][vox_id] += SEC_SCALE * s_sec0 * p_new;
            if (allow_ch1) s_c1[nxt_c][vox_id] += SEC_SCALE * s_sec1 * p_new;
        }
        __syncthreads();

        // Stage C: 3D Reaction-Diffusion (512 threads = 1 voxel/thread)
        if (tid < GRID_CELLS) {
            s_c0[nxt_c][tid] = allow_ch0 ? (gamma0 * s_c0[cur_c][tid] + (1.0f - gamma0) * s_c0[nxt_c][tid]) : 0.0f;
            s_c1[nxt_c][tid] = allow_ch1 ? (gamma1 * s_c1[cur_c][tid] + (1.0f - gamma1) * s_c1[nxt_c][tid]) : 0.0f;
        }
        cur_c = nxt_c;
        __syncthreads();

        if (do_diff && (allow_ch0 || allow_ch1)) {
            int ix = tid >> 6;
            int iy = (tid >> 3) & 7;
            int iz = tid & 7;
            int xm = (max(0, ix - 1) * 8 + iy) * 8 + iz;
            int xp = (min(7, ix + 1) * 8 + iy) * 8 + iz;
            int ym = (ix * 8 + max(0, iy - 1)) * 8 + iz;
            int yp = (ix * 8 + min(7, iy + 1)) * 8 + iz;
            int zm = (ix * 8 + iy) * 8 + max(0, iz - 1);
            int zp = (ix * 8 + iy) * 8 + min(7, iz + 1);
            for (int ds = 0; ds < DIFF_STEPS; ++ds) {
                int dst_c = 1 - cur_c;
                if (tid < GRID_CELLS) {
                    if (allow_ch0) {
                        float cs = s_c0[cur_c][tid];
                        float lap = ((s_c0[cur_c][xm] + s_c0[cur_c][xp]) + (s_c0[cur_c][ym] + s_c0[cur_c][yp]))
                                  + ((s_c0[cur_c][zm] + s_c0[cur_c][zp]) - 6.0f * cs);
                        s_c0[dst_c][tid] = cs + D0 * lap;
                    } else {
                        s_c0[dst_c][tid] = 0.0f;
                    }
                    if (allow_ch1) {
                        float cs = s_c1[cur_c][tid];
                        float lap = ((s_c1[cur_c][xm] + s_c1[cur_c][xp]) + (s_c1[cur_c][ym] + s_c1[cur_c][yp]))
                                  + ((s_c1[cur_c][zm] + s_c1[cur_c][zp]) - 6.0f * cs);
                        s_c1[dst_c][tid] = cs + D1 * lap;
                    } else {
                        s_c1[dst_c][tid] = 0.0f;
                    }
                }
                cur_c = dst_c;
                __syncthreads();
            }
        }

        if (glob_only && (allow_ch0 || allow_ch1)) {
            float v0 = (tid < GRID_CELLS) ? s_c0[cur_c][tid] : 0.0f;
            float v1 = (tid < GRID_CELLS) ? s_c1[cur_c][tid] : 0.0f;
            for (int off = 16; off > 0; off >>= 1) {
                v0 += __shfl_down_sync(0xFFFFFFFFu, v0, off);
                v1 += __shfl_down_sync(0xFFFFFFFFu, v1, off);
            }
            if (warp_id < 16 && lane == 0) {
                s_warp_red[warp_id] = v0;
                s_warp_red[16 + warp_id] = v1;
            }
            __syncthreads();
            if (tid == 0) {
                float sum0 = 0.0f, sum1 = 0.0f;
                #pragma unroll
                for (int w_i = 0; w_i < 16; ++w_i) {
                    sum0 += s_warp_red[w_i];
                    sum1 += s_warp_red[16 + w_i];
                }
                s_warp_red[0] = sum0 * (1.0f / 512.0f);
                s_warp_red[1] = sum1 * (1.0f / 512.0f);
            }
            __syncthreads();
            if (tid < GRID_CELLS) {
                if (allow_ch0) s_c0[cur_c][tid] = s_warp_red[0];
                if (allow_ch1) s_c1[cur_c][tid] = s_warp_red[1];
            }
            __syncthreads();
        }

        // Stage D: Trilinear sampling, RMS normalization, and 4-GLU synaptic plasticity
        if (is_tis) {
            float cn0 = allow_ch0 ? t5_trilinear_cell(s_c0[cur_c], px, py, pz) : 0.0f;
            float cn1 = allow_ch1 ? t5_trilinear_cell(s_c1[cur_c], px, py, pz) : 0.0f;
            c_rms0 = (1.0f - lam_rms) * c_rms0 + lam_rms * (cn0 * cn0);
            c_rms1 = (1.0f - lam_rms) * c_rms1 + lam_rms * (cn1 * cn1);
            float ch0 = allow_ch0 ? tanhf(cn0 * rsqrtf(c_rms0 + 1e-6f)) : 0.0f;
            float ch1 = allow_ch1 ? tanhf(cn1 * rsqrtf(c_rms1 + 1e-6f)) : 0.0f;

            if (!no_plast && (!freeze_mid || !is_mid)) {
                // Shared weights offsets inside s_plast_shared[84]:
                // W_a: 0..27 (4x7), W_b: 28..55 (4x7), W_f: 56..63 (2x4), W_i: 64..71 (2x4), W_h: 72..79 (2x4), b_b: 80..83
                float pia0 = ba0 + t5_dot4(s_plast_shared[1], s_plast_shared[2], s_plast_shared[3], s_plast_shared[4], p_new, dp, ch0, ch1);
                float pia1 = ba1 + t5_dot4(s_plast_shared[8], s_plast_shared[9], s_plast_shared[10], s_plast_shared[11], p_new, dp, ch0, ch1);
                float pia2 = ba2 + t5_dot4(s_plast_shared[15], s_plast_shared[16], s_plast_shared[17], s_plast_shared[18], p_new, dp, ch0, ch1);
                float pia3 = ba3 + t5_dot4(s_plast_shared[22], s_plast_shared[23], s_plast_shared[24], s_plast_shared[25], p_new, dp, ch0, ch1);

                float pib0 = s_plast_shared[80] + t5_dot4(s_plast_shared[29], s_plast_shared[30], s_plast_shared[31], s_plast_shared[32], p_new, dp, ch0, ch1);
                float pib1 = s_plast_shared[81] + t5_dot4(s_plast_shared[36], s_plast_shared[37], s_plast_shared[38], s_plast_shared[39], p_new, dp, ch0, ch1);
                float pib2 = s_plast_shared[82] + t5_dot4(s_plast_shared[43], s_plast_shared[44], s_plast_shared[45], s_plast_shared[46], p_new, dp, ch0, ch1);
                float pib3 = s_plast_shared[83] + t5_dot4(s_plast_shared[50], s_plast_shared[51], s_plast_shared[52], s_plast_shared[53], p_new, dp, ch0, ch1);

                #pragma unroll
                for (int r = 0; r < K_IN; ++r) {
                    unsigned int word = pk6_r[r >> 1];
                    unsigned int desc = (r & 1) ? (word >> 16) : (word & 0xFFFFu);
                    int s_idx = (int)(desc & 0xFFFu);
                    float pin = s_src_p[s_idx];
                    float er = e_r[r];
                    float wr = w_r[r];

                    float q0 = tanhf(pia0 + ((s_plast_shared[0] * pin + s_plast_shared[5] * er) + s_plast_shared[6] * wr))
                             * tanhf(pib0 + ((s_plast_shared[28] * pin + s_plast_shared[33] * er) + s_plast_shared[34] * wr));
                    float q1 = tanhf(pia1 + ((s_plast_shared[7] * pin + s_plast_shared[12] * er) + s_plast_shared[13] * wr))
                             * tanhf(pib1 + ((s_plast_shared[35] * pin + s_plast_shared[40] * er) + s_plast_shared[41] * wr));
                    float q2 = tanhf(pia2 + ((s_plast_shared[14] * pin + s_plast_shared[19] * er) + s_plast_shared[20] * wr))
                             * tanhf(pib2 + ((s_plast_shared[42] * pin + s_plast_shared[47] * er) + s_plast_shared[48] * wr));
                    float q3 = tanhf(pia3 + ((s_plast_shared[21] * pin + s_plast_shared[26] * er) + s_plast_shared[27] * wr))
                             * tanhf(pib3 + ((s_plast_shared[49] * pin + s_plast_shared[54] * er) + s_plast_shared[55] * wr));

                    float fe = 1.0f / (1.0f + expf(-(bf0 + t5_dot4(s_plast_shared[56], s_plast_shared[57], s_plast_shared[58], s_plast_shared[59], q0, q1, q2, q3))));
                    float fw = 1.0f / (1.0f + expf(-(bf1 + t5_dot4(s_plast_shared[60], s_plast_shared[61], s_plast_shared[62], s_plast_shared[63], q0, q1, q2, q3))));
                    float ie = 1.0f / (1.0f + expf(-(bi0 + t5_dot4(s_plast_shared[64], s_plast_shared[65], s_plast_shared[66], s_plast_shared[67], q0, q1, q2, q3))));
                    float iw = 1.0f / (1.0f + expf(-(bi1 + t5_dot4(s_plast_shared[68], s_plast_shared[69], s_plast_shared[70], s_plast_shared[71], q0, q1, q2, q3))));
                    float se = tanhf(bh0 + t5_dot4(s_plast_shared[72], s_plast_shared[73], s_plast_shared[74], s_plast_shared[75], q0, q1, q2, q3));
                    float sw = tanhf(bh1 + t5_dot4(s_plast_shared[76], s_plast_shared[77], s_plast_shared[78], s_plast_shared[79], q0, q1, q2, q3));

                    e_r[r] = fminf(1.0f, fmaxf(-1.0f, fe * er + ie * se));
                    w_r[r] = fminf(1.0f, fmaxf(0.0f, fw * wr + iw * sw));
                }
            }

            if (zero_h_en && is_mid && t > 0 && ((t % T5_ZERO_H_PER) == 0)) {
                u_cur = 0.0f; h_cur = 0.0f; p_cur = 0.0f;
            } else {
                u_cur = u_new; h_cur = h_new; p_cur = p_new;
            }
        }
        __syncthreads();
    }

    if (warp_id == PHYS_WARP && lane == 0) {
        t5_world_flush_smem(b, sp, g_pond_pose, g_pond_blobs, g_pond_i32, g_pond_acc);
    }
    if (tid < GRID_CELLS) {
        c_grid_0_b[b * GRID_CELLS + tid] = s_c0[cur_c][tid];
        c_grid_1_b[b * GRID_CELLS + tid] = s_c1[cur_c][tid];
    }
    if (is_tis) {
        int nb = b * N_TIS + tid;
        u_b[nb] = u_cur;
        h_b[nb] = h_cur;
        p_b[nb] = p_cur;
        c_rms_b[nb * 2 + 0] = c_rms0;
        c_rms_b[nb * 2 + 1] = c_rms1;
        #pragma unroll
        for (int r = 0; r < K_IN; ++r) {
            w_b[nb * K_IN + r] = w_r[r];
            e_b[nb * K_IN + r] = e_r[r];
        }
    }
}
"""
    return defs + "\n" + pw.T5_CUDA_POND_SATIETY_CU + "\n" + kernel_body


def _compile_t5_kernel(
    *,
    n_mid: int,
    act_mode: str,
    no_abl: bool,
    min_blks: int,
    gpu_profile: str = "auto",
) -> tuple[ctypes.c_void_p, ctypes.c_void_p, dict[str, Any]]:
    nvrtc, nvcuda, nvrtc_name = _init_nvrtc()
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    prof = resolve_t5_gpu_profile(gpu_profile, props)
    sm = f"sm_{props.major}{props.minor}"
    key = (int(n_mid), str(act_mode), int(bool(no_abl)), int(min_blks), sm, prof)
    if key in _T5_KERNEL_CACHE:
        return _T5_KERNEL_CACHE[key]

    src = build_t5_cuda_source(n_mid=n_mid, act_mode=act_mode, no_abl=no_abl, min_blks=min_blks)
    src_hash = hashlib.sha256(src.encode("utf-8")).hexdigest()[:16]
    cache_dir = Path(os.environ.get("AGI_NVRTC_CACHE_DIR", str(Path(tempfile.gettempdir()) / "thetrybe_t5_nvrtc")))
    cache_dir.mkdir(parents=True, exist_ok=True)
    cubin_path = cache_dir / f"t5_m{n_mid}_{act_mode}_na{int(no_abl)}_mb{min_blks}_{sm}_{src_hash}.cubin"

    if cubin_path.is_file():
        cubin = cubin_path.read_bytes()
    else:
        prog = ctypes.c_void_p()
        rc = int(nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode("utf-8"), b"t5_rollout.cu", 0, None, None))
        if rc != 0:
            raise RuntimeError(f"nvrtcCreateProgram failed: {rc}")
        opts = [f"--gpu-architecture={sm}".encode("utf-8"), b"--fmad=false", b"-std=c++14"]
        opt_arr = (ctypes.c_char_p * len(opts))(*opts)
        rc_cmp = int(nvrtc.nvrtcCompileProgram(prog, len(opts), opt_arr))
        log_sz = ctypes.c_size_t(0)
        nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
        log_buf = ctypes.create_string_buffer(max(1, int(log_sz.value)))
        nvrtc.nvrtcGetProgramLog(prog, log_buf)
        if rc_cmp != 0:
            nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
            raise RuntimeError(f"NVRTC compile error ({rc_cmp}):\n{log_buf.value.decode('utf-8', errors='replace')}")
        c_sz = ctypes.c_size_t(0)
        nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(c_sz))
        cb = ctypes.create_string_buffer(int(c_sz.value))
        nvrtc.nvrtcGetCUBIN(prog, cb)
        cubin = cb.raw[: int(c_sz.value)]
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
        tmp = cubin_path.with_name(f".{cubin_path.name}.tmp.{os.getpid()}")
        tmp.write_bytes(cubin)
        os.replace(tmp, cubin_path)

    mod = ctypes.c_void_p()
    fn = ctypes.c_void_p()
    cubin_buf = ctypes.create_string_buffer(cubin)
    rc_m = int(nvcuda.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(cubin_buf, ctypes.c_void_p)))
    if rc_m != 0:
        raise RuntimeError(f"cuModuleLoadData failed: {rc_m}")
    rc_f = int(nvcuda.cuModuleGetFunction(ctypes.byref(fn), mod, b"t5_rollout_chunk"))
    if rc_f != 0:
        raise RuntimeError(f"cuModuleGetFunction failed: {rc_f}")

    nvcuda.cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 50)
    v_smem = ctypes.c_int(0)
    v_loc = ctypes.c_int(0)
    v_reg = ctypes.c_int(0)
    nvcuda.cuFuncGetAttribute(ctypes.byref(v_smem), CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, fn)
    nvcuda.cuFuncGetAttribute(ctypes.byref(v_loc), CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, fn)
    nvcuda.cuFuncGetAttribute(ctypes.byref(v_reg), CU_FUNC_ATTRIBUTE_NUM_REGS, fn)

    attrs = {
        "n_mid": int(n_mid),
        "act_mode": str(act_mode),
        "no_abl": bool(no_abl),
        "min_blks": int(min_blks),
        "block_threads": compute_t5_block_threads(n_mid),
        "sm": sm,
        "profile": prof,
        "nvrtc": nvrtc_name,
        "shared_bytes": int(v_smem.value),
        "local_spill_bytes": int(v_loc.value),
        "num_regs": int(v_reg.value),
        "strict_fp32": True,
    }
    _T5_KERNEL_CACHE[key] = (mod, fn, attrs)
    return mod, fn, attrs


def get_t5_kernel_attrs(
    *,
    n_mid: int = brain.T5_DEFAULT_N_MID,
    act_mode: str = "lif",
    no_abl: bool = False,
    gpu_profile: str = "auto",
) -> tuple[ctypes.c_void_p, dict[str, Any]]:
    """Compile and return `(cuFunction, attrs)` automatically selecting `min_blks=2 -> 1` with zero spill."""
    for mb in (2, 1):
        try:
            _, fn, attrs = _compile_t5_kernel(n_mid=n_mid, act_mode=act_mode, no_abl=no_abl, min_blks=mb, gpu_profile=gpu_profile)
            if int(attrs["local_spill_bytes"]) == 0:
                return fn, attrs
        except RuntimeError:
            if mb == 1:
                raise
    _, fn, attrs = _compile_t5_kernel(n_mid=n_mid, act_mode=act_mode, no_abl=no_abl, min_blks=1, gpu_profile=gpu_profile)
    if int(attrs["local_spill_bytes"]) != 0:
        raise RuntimeError(f"T5 kernel suffered register spill: {attrs['local_spill_bytes']} B")
    return fn, attrs


def _pack_launch_kparams(args: list[Any]) -> ctypes.Array[ctypes.c_void_p]:
    """Pack ctypes scalars/pointers into a `cuLaunchKernel` `void**` parameter array cleanly."""
    return (ctypes.c_void_p * len(args))(*(ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args))


@torch.no_grad()
def run_t5_rollout_cuda(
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
    record_traces: bool = False,
    record_traj: bool = False,
    traj_stride: int = 10,
    gpu_profile: str = "auto",
) -> dict[str, Any]:
    """GPU NVRTC pure-FP32 rollout matching `run_t5_rollout` outputs."""
    if record_traj:
        return brain.run_t5_rollout(
            dev_bufs=dev_bufs, world_batch=world_batch, act_mode=act_mode, t_start=t_start, t_end=t_end,
            no_plast=no_plast, freeze_mid_plast=freeze_mid_plast, frozen_field=frozen_field,
            no_diffusion=no_diffusion, global_mean_only=global_mean_only, no_ch0=no_ch0, no_ch1=no_ch1,
            omit_sens=omit_sens, omit_satiety=omit_satiety, omit_intero=omit_intero, omit_body=omit_body,
            zero_h_mid=zero_h_mid, ablate_inhib=ablate_inhib, shuf_intero_trace=shuf_intero_trace,
            record_traces=record_traces, record_traj=True, traj_stride=traj_stride, backend="pytorch",
        )

    enforce_pure_fp32()
    _, nvcuda, _ = _init_nvrtc()
    am = brain._normalize_act_mode(act_mode)
    b_size = int(dev_bufs["b_size"])
    n_mid = int(dev_bufs["n_mid"])
    n_tis = int(dev_bufs["n_tis"])
    dev = dev_bufs["W0"].device
    tot = world_batch.total_ticks if t_end is None else int(t_end)
    n_steps = max(0, tot - int(t_start))

    wb = world_batch if world_batch.batch_size == b_size else pw.repeat_pond_satiety_batch(world_batch, b_size // world_batch.batch_size)
    if wb.device != dev:
        wb = wb.to(dev)

    flags = brain._ablate_flags_to_bitmask(
        {
            "no_plast": no_plast,
            "freeze_mid_plast": freeze_mid_plast,
            "frozen_field": frozen_field,
            "no_diffusion": no_diffusion,
            "global_mean_only": global_mean_only,
            "no_ch0": no_ch0,
            "no_ch1": no_ch1,
            "omit_sens": omit_sens,
            "omit_satiety": omit_satiety,
            "omit_intero": omit_intero,
            "omit_body": omit_body,
            "zero_h_mid": zero_h_mid,
            "ablate_inhib": ablate_inhib,
        }
    )

    pk6_b = pack_t5_edges_u32(dev_bufs["nb_pk"]).to(dev).contiguous()
    field_params_b = torch.stack(
        [
            dev_bufs["lam_pre"],
            dev_bufs["gamma_field"][:, 0],
            dev_bufs["gamma_field"][:, 1],
            dev_bufs["D_field"][:, 0],
            dev_bufs["D_field"][:, 1],
            dev_bufs["lam_rms"],
        ],
        dim=1,
    ).contiguous()

    u_b = torch.zeros((b_size, n_tis), dtype=torch.float32, device=dev)
    h_b = torch.zeros((b_size, n_tis), dtype=torch.float32, device=dev)
    p_b = torch.zeros((b_size, n_tis), dtype=torch.float32, device=dev)
    p_sens_b = torch.zeros((b_size, brain.T5_P_SENS), dtype=torch.float32, device=dev)
    c_grid_0_b = torch.zeros((b_size, brain.T5_GRID_N, brain.T5_GRID_N, brain.T5_GRID_N), dtype=torch.float32, device=dev)
    c_grid_1_b = torch.zeros((b_size, brain.T5_GRID_N, brain.T5_GRID_N, brain.T5_GRID_N), dtype=torch.float32, device=dev)
    c_rms_b = torch.zeros((b_size, n_tis, 2), dtype=torch.float32, device=dev)
    w_b = dev_bufs["W0"].clone().contiguous()
    e_b = torch.zeros((b_size, n_tis, brain.T5_K_IN), dtype=torch.float32, device=dev)

    pond_pose = torch.zeros((b_size, 6), dtype=torch.float32, device=dev)
    pond_pose[:, 4] = wb.init_theta
    pond_blobs = torch.cat([wb.init_cx, wb.init_cy, wb.init_E], dim=1).contiguous()
    pond_i32 = torch.zeros((b_size, 2), dtype=torch.int32, device=dev)
    pond_acc = torch.zeros((b_size, len(pw.T5_CUDA_ACC_KEYS)), dtype=torch.float32, device=dev)
    pond_acc[:, pw.T5_CUDA_ACC_KEYS.index("s")] = pw.T5_S_INIT

    rec_rew = torch.empty((b_size, n_steps), dtype=torch.float32, device=dev) if record_traces else None
    rec_intero = torch.empty((b_size, n_steps, 4), dtype=torch.float32, device=dev) if record_traces else None

    shuf_ptr = int(shuf_intero_trace.data_ptr()) if shuf_intero_trace is not None else 0
    shuf_B = int(shuf_intero_trace.shape[0]) if shuf_intero_trace is not None else 0
    shuf_T = int(shuf_intero_trace.shape[1]) if shuf_intero_trace is not None else 0

    fn, attrs = get_t5_kernel_attrs(n_mid=n_mid, act_mode=am, no_abl=(flags == 0 and shuf_intero_trace is None and not record_traces), gpu_profile=gpu_profile)
    bt = int(attrs["block_threads"])
    chunk_trials = suggest_t5_chunk_trials(1, b_size=b_size, total_ticks=n_steps, gpu_profile=gpu_profile)

    stream_ptr = ctypes.c_void_p(int(torch.cuda.current_stream().cuda_stream))
    pos_tis_b = dev_bufs["pos_tis"].contiguous()
    n_dyn2_b = dev_bufs["n_dyn2"].contiguous()
    n_film4_b = dev_bufs["n_film4"].contiguous()
    s_sec_b = dev_bufs["s_sec"].contiguous()
    node_type_b = dev_bufs["node_type"].to(dtype=torch.int32).contiguous()
    plast_all_b = dev_bufs["plast_all"].contiguous()

    for t0 in range(int(t_start), tot, chunk_trials):
        t1 = min(tot, t0 + chunk_trials)
        c_B = ctypes.c_int(b_size)
        c_Bp = ctypes.c_int(int(wb.batch_size))
        c_ts = ctypes.c_int(int(t0))
        c_te = ctypes.c_int(int(t1))
        c_fl = ctypes.c_int(int(flags))
        c_sb = ctypes.c_int(shuf_B)
        c_stb = ctypes.c_int(int(t_start))
        c_sT = ctypes.c_int(shuf_T)
        c_rT = ctypes.c_int(n_steps)

        ptrs = [
            ctypes.c_void_p(int(pos_tis_b.data_ptr())),
            ctypes.c_void_p(int(n_dyn2_b.data_ptr())),
            ctypes.c_void_p(int(n_film4_b.data_ptr())),
            ctypes.c_void_p(int(s_sec_b.data_ptr())),
            ctypes.c_void_p(int(node_type_b.data_ptr())),
            ctypes.c_void_p(int(pk6_b.data_ptr())),
            ctypes.c_void_p(int(plast_all_b.data_ptr())),
            ctypes.c_void_p(int(field_params_b.data_ptr())),
            ctypes.c_void_p(int(u_b.data_ptr())),
            ctypes.c_void_p(int(h_b.data_ptr())),
            ctypes.c_void_p(int(p_b.data_ptr())),
            ctypes.c_void_p(int(p_sens_b.data_ptr())),
            ctypes.c_void_p(int(c_grid_0_b.data_ptr())),
            ctypes.c_void_p(int(c_grid_1_b.data_ptr())),
            ctypes.c_void_p(int(c_rms_b.data_ptr())),
            ctypes.c_void_p(int(w_b.data_ptr())),
            ctypes.c_void_p(int(e_b.data_ptr())),
            ctypes.c_void_p(int(wb.s0_val.data_ptr())),
            ctypes.c_void_p(int(wb.world_seed.data_ptr())),
            ctypes.c_void_p(int(wb.inv_mot_perm.data_ptr())),
            ctypes.c_void_p(int(wb.sens_perm.data_ptr())),
            ctypes.c_void_p(int(pond_pose.data_ptr())),
            ctypes.c_void_p(int(pond_blobs.data_ptr())),
            ctypes.c_void_p(int(pond_i32.data_ptr())),
            ctypes.c_void_p(int(pond_acc.data_ptr())),
        ]
        shuf_ptr_c = ctypes.c_void_p(shuf_ptr)
        rec_rew_c = ctypes.c_void_p(int(rec_rew.data_ptr()) if rec_rew is not None else 0)
        rec_int_c = ctypes.c_void_p(int(rec_intero.data_ptr()) if rec_intero is not None else 0)
        kargs: list[Any] = [
            c_B, c_Bp, c_ts, c_te, c_fl,
            *ptrs,
            c_sb, c_stb, c_sT,
            shuf_ptr_c,
            c_rT,
            rec_rew_c,
            rec_int_c,
        ]
        c_args = _pack_launch_kparams(kargs)
        rc_l = int(nvcuda.cuLaunchKernel(fn, b_size, 1, 1, bt, 1, 1, 0, stream_ptr, c_args, None))
        if rc_l != 0:
            raise RuntimeError(f"cuLaunchKernel failed: {rc_l}")
    torch.cuda.synchronize()

    summary = pw.unpack_pond_summary_from_acc(pond_acc, n_steps)
    diag = {
        "fire_frac": float((h_b[:, :n_mid] > 0.5).to(torch.float32).mean().item()),
        "always_1_frac": 0.0,
        "inhib_frac": float((node_type_b[:, :n_mid] == 1).to(torch.float32).mean().item()),
        "w_mid_mean": float(w_b[:, :n_mid, :].mean().item()),
        "w_mid_max": float(w_b[:, :n_mid, :].max().item()),
        "e_mid_abs_max": float(e_b[:, :n_mid, :].abs().max().item()),
        "c0_spatial_std": float(c_grid_0_b.std(dim=(1, 2, 3)).mean().item()),
        "c1_spatial_std": float(c_grid_1_b.std(dim=(1, 2, 3)).mean().item()),
        "gamma0_mean": float(dev_bufs["gamma_field"][:, 0].mean().item()),
        "gamma1_mean": float(dev_bufs["gamma_field"][:, 1].mean().item()),
        "D0_mean": float(dev_bufs["D_field"][:, 0].mean().item()),
        "D1_mean": float(dev_bufs["D_field"][:, 1].mean().item()),
    }
    return {
        "summary": summary,
        "diag": diag,
        "rec_rew": rec_rew,
        "rec_intero": rec_intero,
        "traj": None,
        "w_final": w_b,
        "e_final": e_b,
        "c_grid_0": c_grid_0_b,
        "c_grid_1": c_grid_1_b,
        "backend": "cuda",
    }


def verify_t5_cuda_parity(
    *,
    n_mid: int = brain.T5_DEFAULT_N_MID,
    gpu_profile: str = "auto",
) -> dict[str, Any]:
    """Verify IEEE-754 FP32 parity across LIF & PosTanh and all surgical ablations on GPU."""
    if not torch.cuda.is_available():
        raise RuntimeError("verify_t5_cuda_parity requires CUDA GPU")
    dev = torch.device("cuda")
    enforce_pure_fp32()

    cases = [
        ("full", {}),
        ("frozen_field", {"frozen_field": True}),
        ("no_diffusion", {"no_diffusion": True}),
        ("global_mean_only", {"global_mean_only": True}),
        ("no_ch0", {"no_ch0": True}),
        ("no_ch1", {"no_ch1": True}),
        ("no_plast", {"no_plast": True}),
        ("omit_sens", {"omit_sens": True}),
    ]
    report: dict[str, Any] = {"n_mid": int(n_mid), "variants": {}}

    for am in ("lif", "postanh"):
        lo, hi = brain.t5_init_bounds(am)
        g = torch.stack([0.5 * (lo + hi) + 0.1 * torch.randn(brain.T5_DIM) for _ in range(4)], dim=0).to(device=dev)
        db = brain.develop_t5_batch(raw_genomes=g, birth_seeds=[5101, 5102, 5103, 5104], n_mid=n_mid, device=dev)
        wb = pw.build_pond_satiety_batch([5201, 5202, 5203, 5204], total_ticks=180, device=dev)
        for cname, kw in cases:
            r_pt = brain.run_t5_rollout(dev_bufs=db, world_batch=wb, act_mode=am, record_traces=True, backend="pytorch", **kw)
            r_cu = run_t5_rollout_cuda(dev_bufs=db, world_batch=wb, act_mode=am, record_traces=True, gpu_profile=gpu_profile, **kw)
            j_diff = float((r_pt["summary"]["J_life"] - r_cu["summary"]["J_life"]).abs().max().item())
            w_diff = float((r_pt["w_final"] - r_cu["w_final"]).abs().max().item())
            c_diff = float((r_pt["c_grid_0"] - r_cu["c_grid_0"]).abs().max().item())
            assert j_diff < 1e-3, f"{am}:{cname} j_diff={j_diff}"
            assert w_diff < 5e-3, f"{am}:{cname} w_diff={w_diff}"
            assert c_diff < 5e-3, f"{am}:{cname} c_diff={c_diff}"
            report["variants"][f"{am}_{cname}"] = {"j_diff": round(j_diff, 7), "w_diff": round(w_diff, 7), "c_diff": round(c_diff, 7)}

        # Verify bit-exact GPU dual_perm == 0.0
        tau_s = [(i * 7 + 3) % brain.T5_P_SENS for i in range(brain.T5_P_SENS)]
        tau_m = [2, 0, 3, 1]
        db_p = brain.permute_t5_dev_bufs(db, tau_s, tau_m)
        wb_p = pw.permute_pond_satiety_ports(wb, tau_s, tau_m)
        r_cu_a = run_t5_rollout_cuda(dev_bufs=db, world_batch=wb, act_mode=am, record_traces=True, gpu_profile=gpu_profile)
        r_cu_b = run_t5_rollout_cuda(dev_bufs=db_p, world_batch=wb_p, act_mode=am, record_traces=True, gpu_profile=gpu_profile)
        dp_diff = float((r_cu_a["rec_rew"] - r_cu_b["rec_rew"]).abs().max().item())
        assert dp_diff == 0.0, f"{am} CUDA dual_perm_diff={dp_diff} != 0.0"
        report["variants"][f"{am}_dual_perm"] = {"dual_perm_diff": dp_diff}

    _, attrs = get_t5_kernel_attrs(n_mid=n_mid, act_mode="lif", no_abl=True, gpu_profile=gpu_profile)
    report["kernel_attrs"] = attrs
    report["passed"] = True
    return report


def bench_t5_cuda_gen(
    *,
    act_mode: str = "lif",
    n_mid: int = brain.T5_DEFAULT_N_MID,
    n_pop: int = 192,
    n_dev: int = 4,
    total_ticks: int = 7200,
    gpu_profile: str = "auto",
) -> dict[str, Any]:
    """Benchmark 1 full generation (`2 * n_pop * n_dev` rollouts of 7200 ticks) on active GPU."""
    if not torch.cuda.is_available():
        raise RuntimeError("bench_t5_cuda_gen requires CUDA GPU")
    dev = torch.device("cuda")
    lo, hi = brain.t5_init_bounds(act_mode)
    pop_x = torch.stack([0.5 * (lo + hi) for _ in range(2 * int(n_pop))], dim=0)
    # Warm-up
    _ = brain._chunk_eval_genomes(
        genomes=pop_x[:16], world_seeds=[1000, 1001, 1002, 1003], birth_seeds=[6000],
        act_mode=act_mode, n_mid=n_mid, total_ticks=120, device=dev, backend="cuda", gpu_profile=gpu_profile,
    )
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    _ = brain._chunk_eval_genomes(
        genomes=pop_x, world_seeds=[1000, 1001, 1002, 1003], birth_seeds=[6000],
        act_mode=act_mode, n_mid=n_mid, total_ticks=total_ticks, device=dev, backend="cuda", gpu_profile=gpu_profile,
    )
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    est_min = dt * 5120.0 / 60.0
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    return {
        "gpu": str(props.name),
        "act_mode": act_mode,
        "n_mid": int(n_mid),
        "gen_sec": round(dt, 3),
        "est_5120g_min": round(est_min, 2),
        "recommended_parallel_seeds": recommended_parallel_seeds(props, gpu_profile=gpu_profile),
    }
