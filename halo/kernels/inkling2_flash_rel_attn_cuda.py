"""Native CUDA SM120 FlashRelAttn forward & backward kernels with warp-private SMEM rel_bias skew.

Eliminates Triton's 63 MiB global scratch buffer, L2 cache thrashing, and CTA-wide debug_barrier()
stalls by keeping rel_bias (10 KiB) in warp-private shared memory with 1-cycle __syncwarp() and
running 2 CTAs/SM (46-48 KiB SMEM on SM120's 101 KiB SMEM/SM).
"""

from __future__ import annotations

import logging
import os

import torch

from halo.env import env_flag

logger = logging.getLogger(__name__)

FUSE_FLASH_REL_CUDA = env_flag("HALO_INKLING_FLASH_REL_CUDA", True)

_EXT = None
_EXT_FAILED = False

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define LOG2E 1.4426950408889634f
#define LN2   0.6931471805599453f

__device__ __forceinline__ uint32_t pack_bf16(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&v);
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ uint32_t smem_ptr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t& r0, uint32_t& r1, const void* addr) {
    uint32_t s = smem_ptr(addr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(s));
}

__device__ __forceinline__ void cp_async_16(void* dst, const void* src) {
    uint32_t s = smem_ptr(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(src));
}

__device__ __forceinline__ int swz128(int row, int col) {
    return (row << 7) | (col ^ ((row & 7) << 3));
}

// =========================================================================
// 1. FWD kernel (BLOCK_M=64, BLOCK_N=64, D=128, D_REL=16, 46 KiB SMEM -> 2 CTAs/SM)
// =========================================================================
template <bool HAS_VALID>
__global__ void __launch_bounds__(128, 2)
flash_rel_attn_fwd_cuda_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ REL,
    const __nv_bfloat16* __restrict__ PROJ,
    const __nv_bfloat16* __restrict__ SINKS,
    const int32_t* __restrict__ FIRST_K,
    const int32_t* __restrict__ VALID,
    const int32_t* __restrict__ BLOCK_MIN_K,
    __nv_bfloat16* __restrict__ OUT,
    float* __restrict__ LSE,
    int64_t stride_qb, int64_t stride_qh, int64_t stride_qm,
    int64_t stride_kb, int64_t stride_kh, int64_t stride_kn,
    int64_t stride_vb, int64_t stride_vh, int64_t stride_vn,
    int64_t stride_rb, int64_t stride_rm, int64_t stride_rh,
    int64_t stride_pr,
    int64_t stride_sb, int64_t stride_sh, int64_t stride_sm,
    int64_t stride_fb, int64_t stride_fm,
    int64_t stride_vb_m, int64_t stride_vn_m,
    int64_t stride_bmk_b, int64_t stride_bmk_m,
    int64_t stride_ob, int64_t stride_oh, int64_t stride_om,
    int64_t stride_lb, int64_t stride_lh, int64_t stride_lm,
    int seq_len,
    int rel_extent,
    float sm_scale,
    int H,
    int GQA_GROUP
) {
    const int pid_m = blockIdx.x;
    const int pid_bh = blockIdx.y;
    const int b = pid_bh / H;
    const int h = pid_bh % H;
    const int kv_h = h / GQA_GROUP;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int gid = lane_id >> 2;
    const int t4  = lane_id & 3;

    const int q_start = pid_m * 64;
    const int w_q_start = q_start + warp_id * 16;
    const int row0 = w_q_start + gid;
    const int row1 = w_q_start + gid + 8;

    extern __shared__ __align__(128) uint8_t smem[];
    __nv_bfloat16* sK = reinterpret_cast<__nv_bfloat16*>(smem);
    __nv_bfloat16* sV = sK + 64 * 128;
    __nv_bfloat16* sP = sV + 64 * 128;                   // [128, 16]
    __nv_bfloat16* sBias = sP + 128 * 16;                // [4, 16, 80]
    __nv_bfloat16* sBias_w = sBias + warp_id * (16 * 80);
    int32_t* sValid = reinterpret_cast<int32_t*>(sBias + 4 * 16 * 80); // [64]

    uint32_t q_reg[8][4];
    const __nv_bfloat16* q_base = Q + b * stride_qb + h * stride_qh;
    #pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        int c0 = kt * 16 + t4 * 2;
        int c1 = c0 + 8;
        q_reg[kt][0] = (row0 < seq_len) ? *reinterpret_cast<const uint32_t*>(q_base + row0 * stride_qm + c0) : 0u;
        q_reg[kt][1] = (row1 < seq_len) ? *reinterpret_cast<const uint32_t*>(q_base + row1 * stride_qm + c0) : 0u;
        q_reg[kt][2] = (row0 < seq_len) ? *reinterpret_cast<const uint32_t*>(q_base + row0 * stride_qm + c1) : 0u;
        q_reg[kt][3] = (row1 < seq_len) ? *reinterpret_cast<const uint32_t*>(q_base + row1 * stride_qm + c1) : 0u;
    }

    const __nv_bfloat16* r_base = REL + b * stride_rb + h * stride_rh;
    int rc0 = t4 * 2, rc1 = rc0 + 8;
    uint32_t rq0 = (row0 < seq_len) ? *reinterpret_cast<const uint32_t*>(r_base + row0 * stride_rm + rc0) : 0u;
    uint32_t rq1 = (row1 < seq_len) ? *reinterpret_cast<const uint32_t*>(r_base + row1 * stride_rm + rc0) : 0u;
    uint32_t rq2 = (row0 < seq_len) ? *reinterpret_cast<const uint32_t*>(r_base + row0 * stride_rm + rc1) : 0u;
    uint32_t rq3 = (row1 < seq_len) ? *reinterpret_cast<const uint32_t*>(r_base + row1 * stride_rm + rc1) : 0u;

    const int32_t* fk_base = FIRST_K + b * stride_fb;
    int fk0 = (row0 < seq_len) ? fk_base[row0 * stride_fm] : seq_len;
    int fk1 = (row1 < seq_len) ? fk_base[row1 * stride_fm] : seq_len;

    const __nv_bfloat16* s_base = SINKS + b * stride_sb + h * stride_sh;
    float m0 = (row0 < seq_len) ? (__bfloat162float(s_base[row0 * stride_sm]) * LOG2E) : -1e30f;
    float m1 = (row1 < seq_len) ? (__bfloat162float(s_base[row1 * stride_sm]) * LOG2E) : -1e30f;
    float l0 = 1.0f, l1 = 1.0f;

    float acc[16][4];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        acc[j][0] = 0.0f; acc[j][1] = 0.0f; acc[j][2] = 0.0f; acc[j][3] = 0.0f;
    }

    int block_min_k = BLOCK_MIN_K[b * stride_bmk_b + pid_m * stride_bmk_m];
    int k_start_min = (block_min_k / 64) * 64;
    int k_end_max = min(seq_len, q_start + 64);

    const __nv_bfloat16* k_base = K + b * stride_kb + kv_h * stride_kh;
    const __nv_bfloat16* v_base = V + b * stride_vb + kv_h * stride_vh;
    const int32_t* val_base = HAS_VALID ? (VALID + b * stride_vb_m) : nullptr;
    const float qk_scale = sm_scale * LOG2E;

    auto load_kv_tile = [&](__nv_bfloat16* sDst, const __nv_bfloat16* gBase, int64_t gStride, int k_st) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int idx = tid + i * 128;
            int r = idx >> 4;
            int c = (idx & 15) << 3;
            int gn = k_st + r;
            if (gn < seq_len) {
                cp_async_16(&sDst[swz128(r, c)], gBase + gn * gStride + c);
            } else {
                *reinterpret_cast<uint4*>(&sDst[swz128(r, c)]) = make_uint4(0, 0, 0, 0);
            }
        }
    };

    if (k_start_min < k_end_max) {
        load_kv_tile(sK, k_base, stride_kn, k_start_min);
        asm volatile("cp.async.commit_group;\n");
    }

    for (int k_start = k_start_min; k_start < k_end_max; k_start += 64) {
        int next_k = k_start + 64;
        asm volatile("cp.async.wait_group 0;\n");

        if constexpr (HAS_VALID) {
            if (tid < 64) {
                int gn = k_start + tid;
                sValid[tid] = (gn < seq_len) ? val_base[gn * stride_vn_m] : 0;
            }
        }

        int d_lo = q_start - (k_start + 63);
        int d_hi = (q_start + 63) - k_start;
        bool has_rel = (d_hi >= 0) && (d_lo < rel_extent);
        if (has_rel) {
            int w = tid;
            int dist = d_lo + w;
            bool w_ok = (w < 127) && (dist >= 0) && (dist < rel_extent);
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                sP[w * 16 + r] = w_ok ? PROJ[r * stride_pr + dist] : __float2bfloat16(0.0f);
            }
        }
        __syncthreads();

        load_kv_tile(sV, v_base, stride_vn, k_start);
        asm volatile("cp.async.commit_group;\n");

        float qk[8][4];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            qk[j][0] = 0.0f; qk[j][1] = 0.0f; qk[j][2] = 0.0f; qk[j][3] = 0.0f;
        }
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            int c0 = kt * 16 + t4 * 2;
            int c1 = c0 + 8;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int kn = j * 8 + gid;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK[swz128(kn, c0)]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK[swz128(kn, c1)]);
                mma_m16n8k16_bf16(
                    qk[j][0], qk[j][1], qk[j][2], qk[j][3],
                    q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3],
                    b0, b1
                );
            }
        }

        if (has_rel) {
            int w_base = warp_id * 16;
            #pragma unroll
            for (int t = 0; t < 10; ++t) {
                int p_row = w_base + t * 8 + gid;
                uint32_t b0 = (p_row < 127) ? *reinterpret_cast<const uint32_t*>(&sP[p_row * 16 + t4 * 2]) : 0u;
                uint32_t b1 = (p_row < 127) ? *reinterpret_cast<const uint32_t*>(&sP[p_row * 16 + t4 * 2 + 8]) : 0u;
                float bd0 = 0.0f, bd1 = 0.0f, bd2 = 0.0f, bd3 = 0.0f;
                mma_m16n8k16_bf16(bd0, bd1, bd2, bd3, rq0, rq1, rq2, rq3, b0, b1);
                int col = t * 8 + t4 * 2;
                *reinterpret_cast<uint32_t*>(&sBias_w[gid * 80 + col]) = pack_bf16(bd0, bd1);
                *reinterpret_cast<uint32_t*>(&sBias_w[(gid + 8) * 80 + col]) = pack_bf16(bd2, bd3);
            }
            __syncwarp();
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int c0 = j * 8 + t4 * 2;
                int c1 = c0 + 1;
                qk[j][0] = qk[j][0] * qk_scale + __bfloat162float(sBias_w[gid * 80 + (gid - c0 + 63)]) * LOG2E;
                qk[j][1] = qk[j][1] * qk_scale + __bfloat162float(sBias_w[gid * 80 + (gid - c1 + 63)]) * LOG2E;
                qk[j][2] = qk[j][2] * qk_scale + __bfloat162float(sBias_w[(gid + 8) * 80 + (gid + 8 - c0 + 63)]) * LOG2E;
                qk[j][3] = qk[j][3] * qk_scale + __bfloat162float(sBias_w[(gid + 8) * 80 + (gid + 8 - c1 + 63)]) * LOG2E;
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                qk[j][0] *= qk_scale; qk[j][1] *= qk_scale;
                qk[j][2] *= qk_scale; qk[j][3] *= qk_scale;
            }
        }

        float m0_new = m0, m1_new = m1;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int ln0 = j * 8 + t4 * 2;
            int ln1 = ln0 + 1;
            int n0 = k_start + ln0;
            int n1 = k_start + ln1;
            bool vk0 = HAS_VALID ? (sValid[ln0] > 0) : true;
            bool vk1 = HAS_VALID ? (sValid[ln1] > 0) : true;
            if (!(vk0 && n0 <= row0 && n0 >= fk0 && n0 < seq_len)) qk[j][0] = -1e30f;
            if (!(vk1 && n1 <= row0 && n1 >= fk0 && n1 < seq_len)) qk[j][1] = -1e30f;
            if (!(vk0 && n0 <= row1 && n0 >= fk1 && n0 < seq_len)) qk[j][2] = -1e30f;
            if (!(vk1 && n1 <= row1 && n1 >= fk1 && n1 < seq_len)) qk[j][3] = -1e30f;
            m0_new = fmaxf(m0_new, fmaxf(qk[j][0], qk[j][1]));
            m1_new = fmaxf(m1_new, fmaxf(qk[j][2], qk[j][3]));
        }
        m0_new = fmaxf(m0_new, __shfl_xor_sync(0xffffffff, m0_new, 1));
        m0_new = fmaxf(m0_new, __shfl_xor_sync(0xffffffff, m0_new, 2));
        m1_new = fmaxf(m1_new, __shfl_xor_sync(0xffffffff, m1_new, 1));
        m1_new = fmaxf(m1_new, __shfl_xor_sync(0xffffffff, m1_new, 2));

        float alpha0 = exp2f(m0 - m0_new);
        float alpha1 = exp2f(m1 - m1_new);
        l0 *= alpha0;
        l1 *= alpha1;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            acc[j][0] *= alpha0; acc[j][1] *= alpha0;
            acc[j][2] *= alpha1; acc[j][3] *= alpha1;
        }

        uint32_t p_reg[4][4];
        float psum0 = 0.0f, psum1 = 0.0f;
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            int j0 = kt * 2, j1 = j0 + 1;
            float p00 = (qk[j0][0] > -1e29f) ? exp2f(qk[j0][0] - m0_new) : 0.0f;
            float p01 = (qk[j0][1] > -1e29f) ? exp2f(qk[j0][1] - m0_new) : 0.0f;
            float p10 = (qk[j0][2] > -1e29f) ? exp2f(qk[j0][2] - m1_new) : 0.0f;
            float p11 = (qk[j0][3] > -1e29f) ? exp2f(qk[j0][3] - m1_new) : 0.0f;
            float q00 = (qk[j1][0] > -1e29f) ? exp2f(qk[j1][0] - m0_new) : 0.0f;
            float q01 = (qk[j1][1] > -1e29f) ? exp2f(qk[j1][1] - m0_new) : 0.0f;
            float q10 = (qk[j1][2] > -1e29f) ? exp2f(qk[j1][2] - m1_new) : 0.0f;
            float q11 = (qk[j1][3] > -1e29f) ? exp2f(qk[j1][3] - m1_new) : 0.0f;
            psum0 += (p00 + p01) + (q00 + q01);
            psum1 += (p10 + p11) + (q10 + q11);
            p_reg[kt][0] = pack_bf16(p00, p01);
            p_reg[kt][1] = pack_bf16(p10, p11);
            p_reg[kt][2] = pack_bf16(q00, q01);
            p_reg[kt][3] = pack_bf16(q10, q11);
        }
        psum0 += __shfl_xor_sync(0xffffffff, psum0, 1);
        psum0 += __shfl_xor_sync(0xffffffff, psum0, 2);
        psum1 += __shfl_xor_sync(0xffffffff, psum1, 1);
        psum1 += __shfl_xor_sync(0xffffffff, psum1, 2);
        l0 += psum0;
        l1 += psum1;
        m0 = m0_new;
        m1 = m1_new;

        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        if (next_k < k_end_max) {
            load_kv_tile(sK, k_base, stride_kn, next_k);
            asm volatile("cp.async.commit_group;\n");
        }

        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            int vr = kt * 16 + (lane_id & 15);
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                uint32_t vb0, vb1;
                ldmatrix_x2_trans(vb0, vb1, &sV[swz128(vr, j * 8)]);
                mma_m16n8k16_bf16(
                    acc[j][0], acc[j][1], acc[j][2], acc[j][3],
                    p_reg[kt][0], p_reg[kt][1], p_reg[kt][2], p_reg[kt][3],
                    vb0, vb1
                );
            }
        }
    }

    float inv_l0 = 1.0f / l0;
    float inv_l1 = 1.0f / l1;
    __nv_bfloat16* o_base = OUT + b * stride_ob + h * stride_oh;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        int c0 = j * 8 + t4 * 2;
        if (row0 < seq_len) {
            *reinterpret_cast<uint32_t*>(o_base + row0 * stride_om + c0) =
                pack_bf16(acc[j][0] * inv_l0, acc[j][1] * inv_l0);
        }
        if (row1 < seq_len) {
            *reinterpret_cast<uint32_t*>(o_base + row1 * stride_om + c0) =
                pack_bf16(acc[j][2] * inv_l1, acc[j][3] * inv_l1);
        }
    }
    if (t4 == 0) {
        float* l_base = LSE + b * stride_lb + h * stride_lh;
        if (row0 < seq_len) l_base[row0 * stride_lm] = (m0 + log2f(l0)) * LN2;
        if (row1 < seq_len) l_base[row1 * stride_lm] = (m1 + log2f(l1)) * LN2;
    }
}

// =========================================================================
// 2. BWD dQ + dRel kernel (46 KiB SMEM -> 2 CTAs/SM)
// =========================================================================
template <bool HAS_VALID, bool NEEDS_DREL>
__global__ void __launch_bounds__(128, 2)
flash_rel_attn_bwd_dq_drel_cuda_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ DO,
    const float* __restrict__ LSE,
    const float* __restrict__ DELTA,
    const __nv_bfloat16* __restrict__ REL,
    const __nv_bfloat16* __restrict__ PROJ,
    const int32_t* __restrict__ FIRST_K,
    const int32_t* __restrict__ VALID,
    const int32_t* __restrict__ BLOCK_MIN_K,
    __nv_bfloat16* __restrict__ DQ,
    __nv_bfloat16* __restrict__ DREL,
    int64_t stride_qb, int64_t stride_qh, int64_t stride_qm,
    int64_t stride_kb, int64_t stride_kh, int64_t stride_kn,
    int64_t stride_vb, int64_t stride_vh, int64_t stride_vn,
    int64_t stride_dob, int64_t stride_doh, int64_t stride_dom,
    int64_t stride_lb, int64_t stride_lh, int64_t stride_lm,
    int64_t stride_rb, int64_t stride_rm, int64_t stride_rh,
    int64_t stride_pr,
    int64_t stride_fb, int64_t stride_fm,
    int64_t stride_vb_m, int64_t stride_vn_m,
    int64_t stride_bmk_b, int64_t stride_bmk_m,
    int64_t stride_dqb, int64_t stride_dqh, int64_t stride_dqm,
    int64_t stride_drb, int64_t stride_drm, int64_t stride_drh,
    int seq_len,
    int rel_extent,
    float sm_scale,
    int H,
    int GQA_GROUP
) {
    const int pid_m = blockIdx.x;
    const int pid_bh = blockIdx.y;
    const int b = pid_bh / H;
    const int h = pid_bh % H;
    const int kv_h = h / GQA_GROUP;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int gid = lane_id >> 2;
    const int t4  = lane_id & 3;

    const int q_start = pid_m * 64;
    const int w_q_start = q_start + warp_id * 16;
    const int row0 = w_q_start + gid;
    const int row1 = w_q_start + gid + 8;

    extern __shared__ __align__(128) uint8_t smem[];
    __nv_bfloat16* sK = reinterpret_cast<__nv_bfloat16*>(smem);
    __nv_bfloat16* sV = sK + 64 * 128;
    __nv_bfloat16* sP = sV + 64 * 128;
    __nv_bfloat16* sBias = sP + 128 * 16;
    __nv_bfloat16* sBias_w = sBias + warp_id * (16 * 80);
    int32_t* sValid = reinterpret_cast<int32_t*>(sBias + 4 * 16 * 80);

    uint32_t q_reg[8][4], do_reg[8][4];
    const __nv_bfloat16* q_base = Q + b * stride_qb + h * stride_qh;
    const __nv_bfloat16* do_base = DO + b * stride_dob + h * stride_doh;
    #pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        int c0 = kt * 16 + t4 * 2;
        int c1 = c0 + 8;
        q_reg[kt][0]  = (row0 < seq_len) ? *reinterpret_cast<const uint32_t*>(q_base + row0 * stride_qm + c0) : 0u;
        q_reg[kt][1]  = (row1 < seq_len) ? *reinterpret_cast<const uint32_t*>(q_base + row1 * stride_qm + c0) : 0u;
        q_reg[kt][2]  = (row0 < seq_len) ? *reinterpret_cast<const uint32_t*>(q_base + row0 * stride_qm + c1) : 0u;
        q_reg[kt][3]  = (row1 < seq_len) ? *reinterpret_cast<const uint32_t*>(q_base + row1 * stride_qm + c1) : 0u;
        do_reg[kt][0] = (row0 < seq_len) ? *reinterpret_cast<const uint32_t*>(do_base + row0 * stride_dom + c0) : 0u;
        do_reg[kt][1] = (row1 < seq_len) ? *reinterpret_cast<const uint32_t*>(do_base + row1 * stride_dom + c0) : 0u;
        do_reg[kt][2] = (row0 < seq_len) ? *reinterpret_cast<const uint32_t*>(do_base + row0 * stride_dom + c1) : 0u;
        do_reg[kt][3] = (row1 < seq_len) ? *reinterpret_cast<const uint32_t*>(do_base + row1 * stride_dom + c1) : 0u;
    }

    const __nv_bfloat16* r_base = REL + b * stride_rb + h * stride_rh;
    int rc0 = t4 * 2, rc1 = rc0 + 8;
    uint32_t rq0 = (row0 < seq_len) ? *reinterpret_cast<const uint32_t*>(r_base + row0 * stride_rm + rc0) : 0u;
    uint32_t rq1 = (row1 < seq_len) ? *reinterpret_cast<const uint32_t*>(r_base + row1 * stride_rm + rc0) : 0u;
    uint32_t rq2 = (row0 < seq_len) ? *reinterpret_cast<const uint32_t*>(r_base + row0 * stride_rm + rc1) : 0u;
    uint32_t rq3 = (row1 < seq_len) ? *reinterpret_cast<const uint32_t*>(r_base + row1 * stride_rm + rc1) : 0u;

    const int32_t* fk_base = FIRST_K + b * stride_fb;
    int fk0 = (row0 < seq_len) ? fk_base[row0 * stride_fm] : seq_len;
    int fk1 = (row1 < seq_len) ? fk_base[row1 * stride_fm] : seq_len;

    const float* l_base = LSE + b * stride_lb + h * stride_lh;
    const float* d_base = DELTA + b * stride_lb + h * stride_lh;
    float lse0 = (row0 < seq_len) ? (l_base[row0 * stride_lm] * LOG2E) : 0.0f;
    float lse1 = (row1 < seq_len) ? (l_base[row1 * stride_lm] * LOG2E) : 0.0f;
    float del0 = (row0 < seq_len) ? d_base[row0 * stride_lm] : 0.0f;
    float del1 = (row1 < seq_len) ? d_base[row1 * stride_lm] : 0.0f;

    float dq_acc[16][4];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        dq_acc[j][0] = 0.0f; dq_acc[j][1] = 0.0f; dq_acc[j][2] = 0.0f; dq_acc[j][3] = 0.0f;
    }
    float drel_acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

    int block_min_k = BLOCK_MIN_K[b * stride_bmk_b + pid_m * stride_bmk_m];
    int k_start_min = (block_min_k / 64) * 64;
    int k_end_max = min(seq_len, q_start + 64);

    const __nv_bfloat16* k_base = K + b * stride_kb + kv_h * stride_kh;
    const __nv_bfloat16* v_base = V + b * stride_vb + kv_h * stride_vh;
    const int32_t* val_base = HAS_VALID ? (VALID + b * stride_vb_m) : nullptr;
    const float qk_scale = sm_scale * LOG2E;

    auto load_kv_tile = [&](__nv_bfloat16* sDst, const __nv_bfloat16* gBase, int64_t gStride, int k_st) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int idx = tid + i * 128;
            int r = idx >> 4;
            int c = (idx & 15) << 3;
            int gn = k_st + r;
            if (gn < seq_len) {
                cp_async_16(&sDst[swz128(r, c)], gBase + gn * gStride + c);
            } else {
                *reinterpret_cast<uint4*>(&sDst[swz128(r, c)]) = make_uint4(0, 0, 0, 0);
            }
        }
    };

    if (k_start_min < k_end_max) {
        load_kv_tile(sK, k_base, stride_kn, k_start_min);
        asm volatile("cp.async.commit_group;\n");
    }

    for (int k_start = k_start_min; k_start < k_end_max; k_start += 64) {
        int next_k = k_start + 64;
        asm volatile("cp.async.wait_group 0;\n");

        if constexpr (HAS_VALID) {
            if (tid < 64) {
                int gn = k_start + tid;
                sValid[tid] = (gn < seq_len) ? val_base[gn * stride_vn_m] : 0;
            }
        }

        int d_lo = q_start - (k_start + 63);
        int d_hi = (q_start + 63) - k_start;
        bool has_rel = (d_hi >= 0) && (d_lo < rel_extent);
        if (has_rel) {
            int w = tid;
            int dist = d_lo + w;
            bool w_ok = (w < 127) && (dist >= 0) && (dist < rel_extent);
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                sP[w * 16 + r] = w_ok ? PROJ[r * stride_pr + dist] : __float2bfloat16(0.0f);
            }
        }
        __syncthreads();

        load_kv_tile(sV, v_base, stride_vn, k_start);
        asm volatile("cp.async.commit_group;\n");

        float qk[8][4];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            qk[j][0] = 0.0f; qk[j][1] = 0.0f; qk[j][2] = 0.0f; qk[j][3] = 0.0f;
        }
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            int c0 = kt * 16 + t4 * 2;
            int c1 = c0 + 8;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int kn = j * 8 + gid;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK[swz128(kn, c0)]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK[swz128(kn, c1)]);
                mma_m16n8k16_bf16(
                    qk[j][0], qk[j][1], qk[j][2], qk[j][3],
                    q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3],
                    b0, b1
                );
            }
        }

        if (has_rel) {
            int w_base = warp_id * 16;
            #pragma unroll
            for (int t = 0; t < 10; ++t) {
                int p_row = w_base + t * 8 + gid;
                uint32_t b0 = (p_row < 127) ? *reinterpret_cast<const uint32_t*>(&sP[p_row * 16 + t4 * 2]) : 0u;
                uint32_t b1 = (p_row < 127) ? *reinterpret_cast<const uint32_t*>(&sP[p_row * 16 + t4 * 2 + 8]) : 0u;
                float bd0 = 0.0f, bd1 = 0.0f, bd2 = 0.0f, bd3 = 0.0f;
                mma_m16n8k16_bf16(bd0, bd1, bd2, bd3, rq0, rq1, rq2, rq3, b0, b1);
                int col = t * 8 + t4 * 2;
                *reinterpret_cast<uint32_t*>(&sBias_w[gid * 80 + col]) = pack_bf16(bd0, bd1);
                *reinterpret_cast<uint32_t*>(&sBias_w[(gid + 8) * 80 + col]) = pack_bf16(bd2, bd3);
            }
            __syncwarp();
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int c0 = j * 8 + t4 * 2;
                int c1 = c0 + 1;
                qk[j][0] = qk[j][0] * qk_scale + __bfloat162float(sBias_w[gid * 80 + (gid - c0 + 63)]) * LOG2E;
                qk[j][1] = qk[j][1] * qk_scale + __bfloat162float(sBias_w[gid * 80 + (gid - c1 + 63)]) * LOG2E;
                qk[j][2] = qk[j][2] * qk_scale + __bfloat162float(sBias_w[(gid + 8) * 80 + (gid + 8 - c0 + 63)]) * LOG2E;
                qk[j][3] = qk[j][3] * qk_scale + __bfloat162float(sBias_w[(gid + 8) * 80 + (gid + 8 - c1 + 63)]) * LOG2E;
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                qk[j][0] *= qk_scale; qk[j][1] *= qk_scale;
                qk[j][2] *= qk_scale; qk[j][3] *= qk_scale;
            }
        }

        float p_val[8][4];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int ln0 = j * 8 + t4 * 2;
            int ln1 = ln0 + 1;
            int n0 = k_start + ln0;
            int n1 = k_start + ln1;
            bool vk0 = HAS_VALID ? (sValid[ln0] > 0) : true;
            bool vk1 = HAS_VALID ? (sValid[ln1] > 0) : true;
            p_val[j][0] = (vk0 && n0 <= row0 && n0 >= fk0 && n0 < seq_len) ? exp2f(qk[j][0] - lse0) : 0.0f;
            p_val[j][1] = (vk1 && n1 <= row0 && n1 >= fk0 && n1 < seq_len) ? exp2f(qk[j][1] - lse0) : 0.0f;
            p_val[j][2] = (vk0 && n0 <= row1 && n0 >= fk1 && n0 < seq_len) ? exp2f(qk[j][2] - lse1) : 0.0f;
            p_val[j][3] = (vk1 && n1 <= row1 && n1 >= fk1 && n1 < seq_len) ? exp2f(qk[j][3] - lse1) : 0.0f;
        }

        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        float dp[8][4];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            dp[j][0] = 0.0f; dp[j][1] = 0.0f; dp[j][2] = 0.0f; dp[j][3] = 0.0f;
        }
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            int c0 = kt * 16 + t4 * 2;
            int c1 = c0 + 8;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int kn = j * 8 + gid;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sV[swz128(kn, c0)]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sV[swz128(kn, c1)]);
                mma_m16n8k16_bf16(
                    dp[j][0], dp[j][1], dp[j][2], dp[j][3],
                    do_reg[kt][0], do_reg[kt][1], do_reg[kt][2], do_reg[kt][3],
                    b0, b1
                );
            }
        }

        float ds[8][4];
        uint32_t ds_reg[4][4];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            ds[j][0] = p_val[j][0] * (dp[j][0] - del0);
            ds[j][1] = p_val[j][1] * (dp[j][1] - del0);
            ds[j][2] = p_val[j][2] * (dp[j][2] - del1);
            ds[j][3] = p_val[j][3] * (dp[j][3] - del1);
        }
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            int j0 = kt * 2, j1 = j0 + 1;
            ds_reg[kt][0] = pack_bf16(ds[j0][0], ds[j0][1]);
            ds_reg[kt][1] = pack_bf16(ds[j0][2], ds[j0][3]);
            ds_reg[kt][2] = pack_bf16(ds[j1][0], ds[j1][1]);
            ds_reg[kt][3] = pack_bf16(ds[j1][2], ds[j1][3]);
        }

        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            int kr = kt * 16 + (lane_id & 15);
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                uint32_t kb0, kb1;
                ldmatrix_x2_trans(kb0, kb1, &sK[swz128(kr, j * 8)]);
                mma_m16n8k16_bf16(
                    dq_acc[j][0], dq_acc[j][1], dq_acc[j][2], dq_acc[j][3],
                    ds_reg[kt][0], ds_reg[kt][1], ds_reg[kt][2], ds_reg[kt][3],
                    kb0, kb1
                );
            }
        }

        if constexpr (NEEDS_DREL) {
            if (has_rel) {
                uint32_t* sb_u32 = reinterpret_cast<uint32_t*>(sBias_w);
                #pragma unroll
                for (int i = 0; i < 20; ++i) {
                    sb_u32[lane_id + i * 32] = 0u;
                }
                __syncwarp();
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int c0 = j * 8 + t4 * 2;
                    int c1 = c0 + 1;
                    sBias_w[gid * 80 + (gid - c0 + 63)] = __float2bfloat16(ds[j][0]);
                    sBias_w[gid * 80 + (gid - c1 + 63)] = __float2bfloat16(ds[j][1]);
                    sBias_w[(gid + 8) * 80 + (gid + 8 - c0 + 63)] = __float2bfloat16(ds[j][2]);
                    sBias_w[(gid + 8) * 80 + (gid + 8 - c1 + 63)] = __float2bfloat16(ds[j][3]);
                }
                __syncwarp();
                int w_base = warp_id * 16;
                #pragma unroll
                for (int kt = 0; kt < 5; ++kt) {
                    int c0 = kt * 16 + t4 * 2;
                    int c1 = c0 + 8;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sBias_w[gid * 80 + c0]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sBias_w[(gid + 8) * 80 + c0]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sBias_w[gid * 80 + c1]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sBias_w[(gid + 8) * 80 + c1]);
                    int pr = w_base + kt * 16 + (lane_id & 15);
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        uint32_t pb0, pb1;
                        ldmatrix_x2_trans(pb0, pb1, &sP[pr * 16 + j * 8]);
                        mma_m16n8k16_bf16(
                            drel_acc[j][0], drel_acc[j][1], drel_acc[j][2], drel_acc[j][3],
                            a0, a1, a2, a3, pb0, pb1
                        );
                    }
                }
            }
        }

        __syncthreads();
        if (next_k < k_end_max) {
            load_kv_tile(sK, k_base, stride_kn, next_k);
            asm volatile("cp.async.commit_group;\n");
        }
    }

    __nv_bfloat16* dq_base = DQ + b * stride_dqb + h * stride_dqh;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        int c0 = j * 8 + t4 * 2;
        if (row0 < seq_len) {
            *reinterpret_cast<uint32_t*>(dq_base + row0 * stride_dqm + c0) =
                pack_bf16(dq_acc[j][0] * sm_scale, dq_acc[j][1] * sm_scale);
        }
        if (row1 < seq_len) {
            *reinterpret_cast<uint32_t*>(dq_base + row1 * stride_dqm + c0) =
                pack_bf16(dq_acc[j][2] * sm_scale, dq_acc[j][3] * sm_scale);
        }
    }
    if constexpr (NEEDS_DREL) {
        __nv_bfloat16* dr_base = DREL + b * stride_drb + h * stride_drh;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            int c0 = j * 8 + t4 * 2;
            if (row0 < seq_len) {
                *reinterpret_cast<uint32_t*>(dr_base + row0 * stride_drm + c0) =
                    pack_bf16(drel_acc[j][0], drel_acc[j][1]);
            }
            if (row1 < seq_len) {
                *reinterpret_cast<uint32_t*>(dr_base + row1 * stride_drm + c0) =
                    pack_bf16(drel_acc[j][2], drel_acc[j][3]);
            }
        }
    }
}

// =========================================================================
// 3. BWD dK + dV kernel (48 KiB SMEM -> 2 CTAs/SM + early doc-boundary skip!)
// =========================================================================
template <bool HAS_VALID, bool PER_HEAD>
__global__ void __launch_bounds__(128, 2)
flash_rel_attn_bwd_dkdv_cuda_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ DO,
    const float* __restrict__ LSE,
    const float* __restrict__ DELTA,
    const __nv_bfloat16* __restrict__ REL,
    const __nv_bfloat16* __restrict__ PROJ,
    const int32_t* __restrict__ FIRST_K,
    const int32_t* __restrict__ VALID,
    __nv_bfloat16* __restrict__ DK,
    __nv_bfloat16* __restrict__ DV,
    int64_t stride_qb, int64_t stride_qh, int64_t stride_qm,
    int64_t stride_kb, int64_t stride_kh, int64_t stride_kn,
    int64_t stride_vb, int64_t stride_vh, int64_t stride_vn,
    int64_t stride_dob, int64_t stride_doh, int64_t stride_dom,
    int64_t stride_lb, int64_t stride_lh, int64_t stride_lm,
    int64_t stride_rb, int64_t stride_rm, int64_t stride_rh,
    int64_t stride_pr,
    int64_t stride_fb, int64_t stride_fm,
    int64_t stride_vb_m, int64_t stride_vn_m,
    int64_t stride_dkb, int64_t stride_dkh, int64_t stride_dkn,
    int64_t stride_dvb, int64_t stride_dvh, int64_t stride_dvn,
    int seq_len,
    int rel_extent,
    int window_size,
    float sm_scale,
    int H_OR_KVH,
    int GQA_GROUP
) {
    const int pid_n = blockIdx.x;
    const int pid_bh = blockIdx.y;
    const int b = pid_bh / H_OR_KVH;
    const int h_idx = pid_bh % H_OR_KVH;
    const int kv_h = PER_HEAD ? (h_idx / GQA_GROUP) : h_idx;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int gid = lane_id >> 2;
    const int t4  = lane_id & 3;

    const int k_start = pid_n * 64;
    const int w_k_start = k_start + warp_id * 16;
    const int krow0 = w_k_start + gid;
    const int krow1 = w_k_start + gid + 8;

    extern __shared__ __align__(128) uint8_t smem[];
    __nv_bfloat16* sQ = reinterpret_cast<__nv_bfloat16*>(smem);
    __nv_bfloat16* sdO = sQ + 64 * 128;
    __nv_bfloat16* sP = sdO + 64 * 128;
    __nv_bfloat16* sBias = sP + 128 * 16;
    float* sLse = reinterpret_cast<float*>(sBias + 64 * 80);
    float* sDel = sLse + 64;
    int32_t* sFk = reinterpret_cast<int32_t*>(sDel + 64);

    bool vk0 = true, vk1 = true;
    if constexpr (HAS_VALID) {
        const int32_t* val_base = VALID + b * stride_vb_m;
        vk0 = (krow0 < seq_len) && (val_base[krow0 * stride_vn_m] > 0);
        vk1 = (krow1 < seq_len) && (val_base[krow1 * stride_vn_m] > 0);
    }

    uint32_t k_reg[8][4], v_reg[8][4];
    const __nv_bfloat16* k_base = K + b * stride_kb + kv_h * stride_kh;
    const __nv_bfloat16* v_base = V + b * stride_vb + kv_h * stride_vh;
    #pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        int c0 = kt * 16 + t4 * 2;
        int c1 = c0 + 8;
        k_reg[kt][0] = (krow0 < seq_len) ? *reinterpret_cast<const uint32_t*>(k_base + krow0 * stride_kn + c0) : 0u;
        k_reg[kt][1] = (krow1 < seq_len) ? *reinterpret_cast<const uint32_t*>(k_base + krow1 * stride_kn + c0) : 0u;
        k_reg[kt][2] = (krow0 < seq_len) ? *reinterpret_cast<const uint32_t*>(k_base + krow0 * stride_kn + c1) : 0u;
        k_reg[kt][3] = (krow1 < seq_len) ? *reinterpret_cast<const uint32_t*>(k_base + krow1 * stride_kn + c1) : 0u;
        v_reg[kt][0] = (krow0 < seq_len) ? *reinterpret_cast<const uint32_t*>(v_base + krow0 * stride_vn + c0) : 0u;
        v_reg[kt][1] = (krow1 < seq_len) ? *reinterpret_cast<const uint32_t*>(v_base + krow1 * stride_vn + c0) : 0u;
        v_reg[kt][2] = (krow0 < seq_len) ? *reinterpret_cast<const uint32_t*>(v_base + krow0 * stride_vn + c1) : 0u;
        v_reg[kt][3] = (krow1 < seq_len) ? *reinterpret_cast<const uint32_t*>(v_base + krow1 * stride_vn + c1) : 0u;
    }

    float dk_acc[16][4], dv_acc[16][4];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        dk_acc[j][0] = 0.0f; dk_acc[j][1] = 0.0f; dk_acc[j][2] = 0.0f; dk_acc[j][3] = 0.0f;
        dv_acc[j][0] = 0.0f; dv_acc[j][1] = 0.0f; dv_acc[j][2] = 0.0f; dv_acc[j][3] = 0.0f;
    }

    int q_start_min = (k_start / 64) * 64;
    int q_end_max = (window_size > 0) ? min(seq_len, k_start + 64 + window_size) : seq_len;
    const float qk_scale = sm_scale * LOG2E;
    const int32_t* fk_base = FIRST_K + b * stride_fb;

    auto load_q_tile = [&](__nv_bfloat16* sDst, const __nv_bfloat16* gBase, int64_t gStride, int q_st) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int idx = tid + i * 128;
            int r = idx >> 4;
            int c = (idx & 15) << 3;
            int gm = q_st + r;
            if (gm < seq_len) {
                cp_async_16(&sDst[swz128(r, c)], gBase + gm * gStride + c);
            } else {
                *reinterpret_cast<uint4*>(&sDst[swz128(r, c)]) = make_uint4(0, 0, 0, 0);
            }
        }
    };

    int g_count = PER_HEAD ? 1 : GQA_GROUP;
    for (int g = 0; g < g_count; ++g) {
        int h = PER_HEAD ? h_idx : (kv_h * GQA_GROUP + g);
        const __nv_bfloat16* q_base = Q + b * stride_qb + h * stride_qh;
        const __nv_bfloat16* do_base = DO + b * stride_dob + h * stride_doh;
        const float* l_base = LSE + b * stride_lb + h * stride_lh;
        const float* d_base = DELTA + b * stride_lb + h * stride_lh;
        const __nv_bfloat16* r_base = REL + b * stride_rb + h * stride_rh;

        for (int q_start = q_start_min; q_start < q_end_max; q_start += 64) {
            // Early doc-boundary / window skip via hardware bar.red.or!
            int fk_t = seq_len;
            if (tid < 64) {
                int gm = q_start + tid;
                fk_t = (gm < seq_len) ? fk_base[gm * stride_fm] : seq_len;
                sFk[tid] = fk_t;
            }
            if (!__syncthreads_or(tid < 64 && fk_t < k_start + 64)) {
                continue;
            }

            if (tid < 64) {
                int gm = q_start + tid;
                sLse[tid] = (gm < seq_len) ? (l_base[gm * stride_lm] * LOG2E) : 0.0f;
                sDel[tid] = (gm < seq_len) ? d_base[gm * stride_lm] : 0.0f;
            }
            load_q_tile(sQ, q_base, stride_qm, q_start);
            load_q_tile(sdO, do_base, stride_dom, q_start);
            asm volatile("cp.async.commit_group;\n");

            int d_lo = q_start - (k_start + 63);
            int d_hi = (q_start + 63) - k_start;
            bool has_rel = (d_hi >= 0) && (d_lo < rel_extent);
            if (has_rel) {
                int w = tid;
                int dist = d_lo + w;
                bool w_ok = (w < 127) && (dist >= 0) && (dist < rel_extent);
                #pragma unroll
                for (int r = 0; r < 16; ++r) {
                    sP[w * 16 + r] = w_ok ? PROJ[r * stride_pr + dist] : __float2bfloat16(0.0f);
                }
            }
            __syncthreads();

            if (has_rel) {
                int qrow0 = q_start + warp_id * 16 + gid;
                int qrow1 = qrow0 + 8;
                int rc0 = t4 * 2, rc1 = rc0 + 8;
                uint32_t rq0 = (qrow0 < seq_len) ? *reinterpret_cast<const uint32_t*>(r_base + qrow0 * stride_rm + rc0) : 0u;
                uint32_t rq1 = (qrow1 < seq_len) ? *reinterpret_cast<const uint32_t*>(r_base + qrow1 * stride_rm + rc0) : 0u;
                uint32_t rq2 = (qrow0 < seq_len) ? *reinterpret_cast<const uint32_t*>(r_base + qrow0 * stride_rm + rc1) : 0u;
                uint32_t rq3 = (qrow1 < seq_len) ? *reinterpret_cast<const uint32_t*>(r_base + qrow1 * stride_rm + rc1) : 0u;
                __nv_bfloat16* sBias_w = sBias + warp_id * (16 * 80);
                int w_base = warp_id * 16;
                #pragma unroll
                for (int t = 0; t < 10; ++t) {
                    int p_row = w_base + t * 8 + gid;
                    uint32_t b0 = (p_row < 127) ? *reinterpret_cast<const uint32_t*>(&sP[p_row * 16 + t4 * 2]) : 0u;
                    uint32_t b1 = (p_row < 127) ? *reinterpret_cast<const uint32_t*>(&sP[p_row * 16 + t4 * 2 + 8]) : 0u;
                    float bd0 = 0.0f, bd1 = 0.0f, bd2 = 0.0f, bd3 = 0.0f;
                    mma_m16n8k16_bf16(bd0, bd1, bd2, bd3, rq0, rq1, rq2, rq3, b0, b1);
                    int col = t * 8 + t4 * 2;
                    *reinterpret_cast<uint32_t*>(&sBias_w[gid * 80 + col]) = pack_bf16(bd0, bd1);
                    *reinterpret_cast<uint32_t*>(&sBias_w[(gid + 8) * 80 + col]) = pack_bf16(bd2, bd3);
                }
            }
            asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();

            float ktq[8][4];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                ktq[j][0] = 0.0f; ktq[j][1] = 0.0f; ktq[j][2] = 0.0f; ktq[j][3] = 0.0f;
            }
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                int c0 = kt * 16 + t4 * 2;
                int c1 = c0 + 8;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int qm = j * 8 + gid;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sQ[swz128(qm, c0)]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sQ[swz128(qm, c1)]);
                    mma_m16n8k16_bf16(
                        ktq[j][0], ktq[j][1], ktq[j][2], ktq[j][3],
                        k_reg[kt][0], k_reg[kt][1], k_reg[kt][2], k_reg[kt][3],
                        b0, b1
                    );
                }
            }

            int k_loc0 = warp_id * 16 + gid;
            int k_loc1 = k_loc0 + 8;
            float pt[8][4];
            uint32_t pt_reg[4][4];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int m0 = j * 8 + t4 * 2;
                int m1 = m0 + 1;
                int gm0 = q_start + m0;
                int gm1 = q_start + m1;
                float b00 = 0.0f, b01 = 0.0f, b10 = 0.0f, b11 = 0.0f;
                if (has_rel) {
                    int m0_in_w = m0 & 15;
                    int m1_in_w = m1 & 15;
                    b00 = __bfloat162float(sBias[m0 * 80 + (m0_in_w - k_loc0 + 63)]) * LOG2E;
                    b01 = __bfloat162float(sBias[m1 * 80 + (m1_in_w - k_loc0 + 63)]) * LOG2E;
                    b10 = __bfloat162float(sBias[m0 * 80 + (m0_in_w - k_loc1 + 63)]) * LOG2E;
                    b11 = __bfloat162float(sBias[m1 * 80 + (m1_in_w - k_loc1 + 63)]) * LOG2E;
                }
                int fk_m0 = sFk[m0], fk_m1 = sFk[m1];
                float lse_m0 = sLse[m0], lse_m1 = sLse[m1];
                bool v00 = vk0 && (krow0 <= gm0) && (krow0 >= fk_m0) && (gm0 < seq_len) && (krow0 < seq_len);
                bool v01 = vk0 && (krow0 <= gm1) && (krow0 >= fk_m1) && (gm1 < seq_len) && (krow0 < seq_len);
                bool v10 = vk1 && (krow1 <= gm0) && (krow1 >= fk_m0) && (gm0 < seq_len) && (krow1 < seq_len);
                bool v11 = vk1 && (krow1 <= gm1) && (krow1 >= fk_m1) && (gm1 < seq_len) && (krow1 < seq_len);
                pt[j][0] = v00 ? exp2f(ktq[j][0] * qk_scale + b00 - lse_m0) : 0.0f;
                pt[j][1] = v01 ? exp2f(ktq[j][1] * qk_scale + b01 - lse_m1) : 0.0f;
                pt[j][2] = v10 ? exp2f(ktq[j][2] * qk_scale + b10 - lse_m0) : 0.0f;
                pt[j][3] = v11 ? exp2f(ktq[j][3] * qk_scale + b11 - lse_m1) : 0.0f;
            }
            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                int j0 = kt * 2, j1 = j0 + 1;
                pt_reg[kt][0] = pack_bf16(pt[j0][0], pt[j0][1]);
                pt_reg[kt][1] = pack_bf16(pt[j0][2], pt[j0][3]);
                pt_reg[kt][2] = pack_bf16(pt[j1][0], pt[j1][1]);
                pt_reg[kt][3] = pack_bf16(pt[j1][2], pt[j1][3]);
            }

            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                int mr = kt * 16 + (lane_id & 15);
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    uint32_t db0, db1;
                    ldmatrix_x2_trans(db0, db1, &sdO[swz128(mr, j * 8)]);
                    mma_m16n8k16_bf16(
                        dv_acc[j][0], dv_acc[j][1], dv_acc[j][2], dv_acc[j][3],
                        pt_reg[kt][0], pt_reg[kt][1], pt_reg[kt][2], pt_reg[kt][3],
                        db0, db1
                    );
                }
            }

            float vtd[8][4];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                vtd[j][0] = 0.0f; vtd[j][1] = 0.0f; vtd[j][2] = 0.0f; vtd[j][3] = 0.0f;
            }
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                int c0 = kt * 16 + t4 * 2;
                int c1 = c0 + 8;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int qm = j * 8 + gid;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sdO[swz128(qm, c0)]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sdO[swz128(qm, c1)]);
                    mma_m16n8k16_bf16(
                        vtd[j][0], vtd[j][1], vtd[j][2], vtd[j][3],
                        v_reg[kt][0], v_reg[kt][1], v_reg[kt][2], v_reg[kt][3],
                        b0, b1
                    );
                }
            }

            uint32_t dst_reg[4][4];
            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                int j0 = kt * 2, j1 = j0 + 1;
                int m00 = j0 * 8 + t4 * 2, m01 = m00 + 1;
                int m10 = j1 * 8 + t4 * 2, m11 = m10 + 1;
                float d00 = sDel[m00], d01 = sDel[m01], d10 = sDel[m10], d11 = sDel[m11];
                dst_reg[kt][0] = pack_bf16(pt[j0][0] * (vtd[j0][0] - d00), pt[j0][1] * (vtd[j0][1] - d01));
                dst_reg[kt][1] = pack_bf16(pt[j0][2] * (vtd[j0][2] - d00), pt[j0][3] * (vtd[j0][3] - d01));
                dst_reg[kt][2] = pack_bf16(pt[j1][0] * (vtd[j1][0] - d10), pt[j1][1] * (vtd[j1][1] - d11));
                dst_reg[kt][3] = pack_bf16(pt[j1][2] * (vtd[j1][2] - d10), pt[j1][3] * (vtd[j1][3] - d11));
            }

            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                int mr = kt * 16 + (lane_id & 15);
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    uint32_t qb0, qb1;
                    ldmatrix_x2_trans(qb0, qb1, &sQ[swz128(mr, j * 8)]);
                    mma_m16n8k16_bf16(
                        dk_acc[j][0], dk_acc[j][1], dk_acc[j][2], dk_acc[j][3],
                        dst_reg[kt][0], dst_reg[kt][1], dst_reg[kt][2], dst_reg[kt][3],
                        qb0, qb1
                    );
                }
            }
            __syncthreads();
        }
    }

    __nv_bfloat16* dk_base = DK + b * stride_dkb + h_idx * stride_dkh;
    __nv_bfloat16* dv_base = DV + b * stride_dvb + h_idx * stride_dvh;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        int c0 = j * 8 + t4 * 2;
        if (krow0 < seq_len) {
            *reinterpret_cast<uint32_t*>(dk_base + krow0 * stride_dkn + c0) =
                pack_bf16(dk_acc[j][0] * sm_scale, dk_acc[j][1] * sm_scale);
            *reinterpret_cast<uint32_t*>(dv_base + krow0 * stride_dvn + c0) =
                pack_bf16(dv_acc[j][0], dv_acc[j][1]);
        }
        if (krow1 < seq_len) {
            *reinterpret_cast<uint32_t*>(dk_base + krow1 * stride_dkn + c0) =
                pack_bf16(dk_acc[j][2] * sm_scale, dk_acc[j][3] * sm_scale);
            *reinterpret_cast<uint32_t*>(dv_base + krow1 * stride_dvn + c0) =
                pack_bf16(dv_acc[j][2], dv_acc[j][3]);
        }
    }
}

// =========================================================================
// 4. Fused vectorized GQA reduction: dk_h, dv_h [B, KV_H, G, S*D] -> dk, dv [B, KV_H, S*D]
// =========================================================================
__global__ void gqa_reduce_dkdv_cuda_kernel(
    const __nv_bfloat16* __restrict__ DK_H,
    const __nv_bfloat16* __restrict__ DV_H,
    __nv_bfloat16* __restrict__ DK,
    __nv_bfloat16* __restrict__ DV,
    int64_t sd_vec, // (S * D) / 8
    int gqa_group,
    int64_t total_vec // B * KV_H * sd_vec
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_vec) return;
    int64_t bkv = idx / sd_vec;
    int64_t rem = idx - bkv * sd_vec;
    int64_t in_base = bkv * gqa_group * sd_vec + rem;

    float ak[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float av[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const uint4* dkh4 = reinterpret_cast<const uint4*>(DK_H);
    const uint4* dvh4 = reinterpret_cast<const uint4*>(DV_H);
    for (int g = 0; g < gqa_group; ++g) {
        uint4 vk = dkh4[in_base + g * sd_vec];
        uint4 vv = dvh4[in_base + g * sd_vec];
        const __nv_bfloat162* pk = reinterpret_cast<const __nv_bfloat162*>(&vk);
        const __nv_bfloat162* pv = reinterpret_cast<const __nv_bfloat162*>(&vv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fk = __bfloat1622float2(pk[i]);
            float2 fv = __bfloat1622float2(pv[i]);
            ak[2 * i] += fk.x; ak[2 * i + 1] += fk.y;
            av[2 * i] += fv.x; av[2 * i + 1] += fv.y;
        }
    }
    uint4 ok, ov;
    __nv_bfloat162* pok = reinterpret_cast<__nv_bfloat162*>(&ok);
    __nv_bfloat162* pov = reinterpret_cast<__nv_bfloat162*>(&ov);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        pok[i] = __floats2bfloat162_rn(ak[2 * i], ak[2 * i + 1]);
        pov[i] = __floats2bfloat162_rn(av[2 * i], av[2 * i + 1]);
    }
    reinterpret_cast<uint4*>(DK)[idx] = ok;
    reinterpret_cast<uint4*>(DV)[idx] = ov;
}

void gqa_reduce_dkdv_cuda(
    torch::Tensor dk_h, torch::Tensor dv_h,
    torch::Tensor dk, torch::Tensor dv,
    int gqa_group
) {
    int64_t sd = dk.size(2) * dk.size(3);
    int64_t sd_vec = sd / 8;
    int64_t total_vec = dk.size(0) * dk.size(1) * sd_vec;
    int threads = 256;
    int blocks = static_cast<int>((total_vec + threads - 1) / threads);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    gqa_reduce_dkdv_cuda_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(dk_h.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(dv_h.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(dk.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(dv.data_ptr()),
        sd_vec, gqa_group, total_vec
    );
}

void flash_rel_attn_fwd_cuda(
    torch::Tensor q, torch::Tensor k, torch::Tensor v,
    torch::Tensor rel, torch::Tensor proj, torch::Tensor sinks,
    torch::Tensor first_key, torch::Tensor valid, torch::Tensor block_min_k,
    torch::Tensor out, torch::Tensor lse,
    double sm_scale, bool has_valid
) {
    int b = q.size(0), h = q.size(1), s = q.size(2);
    int gqa = h / k.size(1);
    int rel_extent = proj.size(1);
    dim3 grid((s + 63) / 64, b * h);
    dim3 block(128);
    size_t smem_bytes = (64 * 128 * 2 + 64 * 128 * 2 + 128 * 16 * 2 + 4 * 16 * 80 * 2 + 64 * 4);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto launch = [&](auto tag) {
        constexpr bool HV = decltype(tag)::value;
        static bool configured = false;
        if (!configured) {
            cudaFuncSetAttribute(flash_rel_attn_fwd_cuda_kernel<HV>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
            configured = true;
        }
        flash_rel_attn_fwd_cuda_kernel<HV><<<grid, block, smem_bytes, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(k.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(v.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(rel.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(proj.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(sinks.data_ptr()),
            first_key.data_ptr<int32_t>(),
            valid.data_ptr<int32_t>(),
            block_min_k.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            lse.data_ptr<float>(),
            q.stride(0), q.stride(1), q.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            rel.stride(0), rel.stride(1), rel.stride(2),
            proj.stride(0),
            sinks.stride(0), sinks.stride(1), sinks.stride(2),
            first_key.stride(0), first_key.stride(1),
            valid.stride(0), valid.stride(1),
            block_min_k.stride(0), block_min_k.stride(1),
            out.stride(0), out.stride(1), out.stride(2),
            lse.stride(0), lse.stride(1), lse.stride(2),
            s, rel_extent, static_cast<float>(sm_scale), h, gqa
        );
    };
    if (has_valid) launch(std::true_type{});
    else launch(std::false_type{});
}

void flash_rel_attn_bwd_dq_drel_cuda(
    torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor grad_out,
    torch::Tensor lse, torch::Tensor delta, torch::Tensor rel, torch::Tensor proj,
    torch::Tensor first_key, torch::Tensor valid, torch::Tensor block_min_k,
    torch::Tensor dq, torch::Tensor drel,
    double sm_scale, bool has_valid, bool needs_drel
) {
    int b = q.size(0), h = q.size(1), s = q.size(2);
    int gqa = h / k.size(1);
    int rel_extent = proj.size(1);
    dim3 grid((s + 63) / 64, b * h);
    dim3 block(128);
    size_t smem_bytes = (64 * 128 * 2 + 64 * 128 * 2 + 128 * 16 * 2 + 4 * 16 * 80 * 2 + 64 * 4);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto launch = [&](auto hv_tag, auto dr_tag) {
        constexpr bool HV = decltype(hv_tag)::value;
        constexpr bool DR = decltype(dr_tag)::value;
        static bool configured = false;
        if (!configured) {
            cudaFuncSetAttribute(flash_rel_attn_bwd_dq_drel_cuda_kernel<HV, DR>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
            configured = true;
        }
        flash_rel_attn_bwd_dq_drel_cuda_kernel<HV, DR><<<grid, block, smem_bytes, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(k.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(v.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(grad_out.data_ptr()),
            lse.data_ptr<float>(), delta.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(rel.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(proj.data_ptr()),
            first_key.data_ptr<int32_t>(), valid.data_ptr<int32_t>(), block_min_k.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(dq.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(drel.data_ptr()),
            q.stride(0), q.stride(1), q.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            grad_out.stride(0), grad_out.stride(1), grad_out.stride(2),
            lse.stride(0), lse.stride(1), lse.stride(2),
            rel.stride(0), rel.stride(1), rel.stride(2),
            proj.stride(0),
            first_key.stride(0), first_key.stride(1),
            valid.stride(0), valid.stride(1),
            block_min_k.stride(0), block_min_k.stride(1),
            dq.stride(0), dq.stride(1), dq.stride(2),
            drel.stride(0), drel.stride(1), drel.stride(2),
            s, rel_extent, static_cast<float>(sm_scale), h, gqa
        );
    };
    if (has_valid) {
        if (needs_drel) launch(std::true_type{}, std::true_type{});
        else launch(std::true_type{}, std::false_type{});
    } else {
        if (needs_drel) launch(std::false_type{}, std::true_type{});
        else launch(std::false_type{}, std::false_type{});
    }
}

void flash_rel_attn_bwd_dkdv_cuda(
    torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor grad_out,
    torch::Tensor lse, torch::Tensor delta, torch::Tensor rel, torch::Tensor proj,
    torch::Tensor first_key, torch::Tensor valid,
    torch::Tensor dk, torch::Tensor dv,
    double sm_scale, int window_size, bool has_valid, bool per_head
) {
    int b = q.size(0), h = q.size(1), s = q.size(2);
    int kv_h = k.size(1);
    int gqa = h / kv_h;
    int rel_extent = proj.size(1);
    int h_or_kvh = per_head ? h : kv_h;
    dim3 grid((s + 63) / 64, b * h_or_kvh);
    dim3 block(128);
    size_t smem_bytes = (64 * 128 * 2 + 64 * 128 * 2 + 128 * 16 * 2 + 64 * 80 * 2 + 64 * 4 * 3);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto launch = [&](auto hv_tag, auto ph_tag) {
        constexpr bool HV = decltype(hv_tag)::value;
        constexpr bool PH = decltype(ph_tag)::value;
        static bool configured = false;
        if (!configured) {
            cudaFuncSetAttribute(flash_rel_attn_bwd_dkdv_cuda_kernel<HV, PH>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
            configured = true;
        }
        flash_rel_attn_bwd_dkdv_cuda_kernel<HV, PH><<<grid, block, smem_bytes, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(k.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(v.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(grad_out.data_ptr()),
            lse.data_ptr<float>(), delta.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(rel.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(proj.data_ptr()),
            first_key.data_ptr<int32_t>(), valid.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(dk.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(dv.data_ptr()),
            q.stride(0), q.stride(1), q.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            grad_out.stride(0), grad_out.stride(1), grad_out.stride(2),
            lse.stride(0), lse.stride(1), lse.stride(2),
            rel.stride(0), rel.stride(1), rel.stride(2),
            proj.stride(0),
            first_key.stride(0), first_key.stride(1),
            valid.stride(0), valid.stride(1),
            dk.stride(0), dk.stride(1), dk.stride(2),
            dv.stride(0), dv.stride(1), dv.stride(2),
            s, rel_extent, window_size, static_cast<float>(sm_scale), h_or_kvh, gqa
        );
    };
    if (has_valid) {
        if (per_head) launch(std::true_type{}, std::true_type{});
        else launch(std::true_type{}, std::false_type{});
    } else {
        if (per_head) launch(std::false_type{}, std::true_type{});
        else launch(std::false_type{}, std::false_type{});
    }
}
"""

_CPP_SRC = r"""
// =========================================================================
// 4. Fused vectorized GQA reduction: dk_h, dv_h [B, KV_H, G, S*D] -> dk, dv [B, KV_H, S*D]
// =========================================================================
__global__ void gqa_reduce_dkdv_cuda_kernel(
    const __nv_bfloat16* __restrict__ DK_H,
    const __nv_bfloat16* __restrict__ DV_H,
    __nv_bfloat16* __restrict__ DK,
    __nv_bfloat16* __restrict__ DV,
    int64_t sd_vec, // (S * D) / 8
    int gqa_group,
    int64_t total_vec // B * KV_H * sd_vec
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_vec) return;
    int64_t bkv = idx / sd_vec;
    int64_t rem = idx - bkv * sd_vec;
    int64_t in_base = bkv * gqa_group * sd_vec + rem;

    float ak[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float av[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const uint4* dkh4 = reinterpret_cast<const uint4*>(DK_H);
    const uint4* dvh4 = reinterpret_cast<const uint4*>(DV_H);
    for (int g = 0; g < gqa_group; ++g) {
        uint4 vk = dkh4[in_base + g * sd_vec];
        uint4 vv = dvh4[in_base + g * sd_vec];
        const __nv_bfloat162* pk = reinterpret_cast<const __nv_bfloat162*>(&vk);
        const __nv_bfloat162* pv = reinterpret_cast<const __nv_bfloat162*>(&vv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fk = __bfloat1622float2(pk[i]);
            float2 fv = __bfloat1622float2(pv[i]);
            ak[2 * i] += fk.x; ak[2 * i + 1] += fk.y;
            av[2 * i] += fv.x; av[2 * i + 1] += fv.y;
        }
    }
    uint4 ok, ov;
    __nv_bfloat162* pok = reinterpret_cast<__nv_bfloat162*>(&ok);
    __nv_bfloat162* pov = reinterpret_cast<__nv_bfloat162*>(&ov);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        pok[i] = __floats2bfloat162_rn(ak[2 * i], ak[2 * i + 1]);
        pov[i] = __floats2bfloat162_rn(av[2 * i], av[2 * i + 1]);
    }
    reinterpret_cast<uint4*>(DK)[idx] = ok;
    reinterpret_cast<uint4*>(DV)[idx] = ov;
}

void gqa_reduce_dkdv_cuda(
    torch::Tensor dk_h, torch::Tensor dv_h,
    torch::Tensor dk, torch::Tensor dv,
    int gqa_group
) {
    int64_t sd = dk.size(2) * dk.size(3);
    int64_t sd_vec = sd / 8;
    int64_t total_vec = dk.size(0) * dk.size(1) * sd_vec;
    int threads = 256;
    int blocks = static_cast<int>((total_vec + threads - 1) / threads);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    gqa_reduce_dkdv_cuda_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(dk_h.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(dv_h.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(dk.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(dv.data_ptr()),
        sd_vec, gqa_group, total_vec
    );
}

void flash_rel_attn_fwd_cuda(
    torch::Tensor q, torch::Tensor k, torch::Tensor v,
    torch::Tensor rel, torch::Tensor proj, torch::Tensor sinks,
    torch::Tensor first_key, torch::Tensor valid, torch::Tensor block_min_k,
    torch::Tensor out, torch::Tensor lse,
    double sm_scale, bool has_valid
);
void flash_rel_attn_bwd_dq_drel_cuda(
    torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor grad_out,
    torch::Tensor lse, torch::Tensor delta, torch::Tensor rel, torch::Tensor proj,
    torch::Tensor first_key, torch::Tensor valid, torch::Tensor block_min_k,
    torch::Tensor dq, torch::Tensor drel,
    double sm_scale, bool has_valid, bool needs_drel
);
void flash_rel_attn_bwd_dkdv_cuda(
    torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor grad_out,
    torch::Tensor lse, torch::Tensor delta, torch::Tensor rel, torch::Tensor proj,
    torch::Tensor first_key, torch::Tensor valid,
    torch::Tensor dk, torch::Tensor dv,
    double sm_scale, int window_size, bool has_valid, bool per_head
);
void gqa_reduce_dkdv_cuda(
    torch::Tensor dk_h, torch::Tensor dv_h,
    torch::Tensor dk, torch::Tensor dv,
    int gqa_group
);
"""


def get_flash_rel_cuda_ext(device: torch.device):
    global _EXT, _EXT_FAILED
    if not FUSE_FLASH_REL_CUDA or _EXT_FAILED:
        return None
    if _EXT is not None:
        return _EXT
    if device.type != "cuda" or torch.cuda.get_device_capability(device) != (12, 0):
        _EXT_FAILED = True
        return None
    try:
        from torch.utils.cpp_extension import load_inline  # noqa: PLC0415

        build_dir = os.environ.get("HALO_CUDA_EXT_BUILD_DIR", "/tmp/halo_flash_rel_sm120_ext")
        os.makedirs(build_dir, exist_ok=True)
        _EXT = load_inline(
            name="halo_flash_rel_attn_sm120",
            cpp_sources=_CPP_SRC,
            cuda_sources=_CUDA_SRC,
            functions=[
                "flash_rel_attn_fwd_cuda",
                "flash_rel_attn_bwd_dq_drel_cuda",
                "flash_rel_attn_bwd_dkdv_cuda",
                "gqa_reduce_dkdv_cuda",
            ],
            extra_cuda_cflags=["-O3", "--use_fast_math", "-arch=sm_120"],
            build_directory=build_dir,
            verbose=False,
        )
        logger.info("Loaded native SM120 CUDA FlashRelAttn extension (46 KiB SMEM, 2 CTAs/SM)")
        return _EXT
    except Exception as exc:
        logger.warning(f"Failed to compile SM120 CUDA FlashRelAttn extension, falling back to Triton: {exc}")
        _EXT_FAILED = True
        return None
