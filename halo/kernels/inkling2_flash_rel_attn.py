"""Fused FlashAttention with low-rank relative position bias and attention sinks for Inkling 2.

Eliminates materialization of the ``[B, H, S, rel_extent]`` relative position bias tensor
(480 MiB/layer at 2048x5) by computing ``rel_states @ proj[:, q - k]`` on Tensor Cores
inside the attention tiles via a small per-CTA L1-resident scratch buffer, and fuses
the per-token attention sinks directly into online softmax.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl

from halo.env import env_flag
from halo.kernels.inkling2_flash_rel_attn_cuda import get_flash_rel_cuda_ext

FUSE_FLASH_REL_ATTN = env_flag("HALO_INKLING_FLASH_REL_ATTN", True)

_LOG2E = tl.constexpr(1.4426950408889634)
_LN2 = tl.constexpr(0.6931471805599453)


class LowRankRelativeBias(NamedTuple):
    """Unmaterialized low-rank relative bias factors ``relative_states`` ``[B, S, H, d_rel]`` and ``proj`` ``[d_rel, extent]``."""

    relative_states: torch.Tensor
    proj: torch.Tensor

    def materialize(self) -> torch.Tensor:
        return (self.relative_states @ self.proj).transpose(1, 2)


def supports_flash_rel_attn(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    rel_states: torch.Tensor,
    proj: torch.Tensor,
    sinks: torch.Tensor,
) -> bool:
    if not FUSE_FLASH_REL_ATTN:
        return False
    if not (query.is_cuda and key.is_cuda and value.is_cuda and rel_states.is_cuda and proj.is_cuda and sinks.is_cuda):
        return False
    if query.dtype not in (torch.bfloat16, torch.float16):
        return False
    if not (key.dtype == value.dtype == rel_states.dtype == proj.dtype == query.dtype):
        return False
    if proj.requires_grad:
        return False
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4 or rel_states.ndim != 4 or proj.ndim != 2:
        return False
    b, h, s, d = query.shape
    kv_h = key.shape[1]
    d_rel = rel_states.shape[-1]
    if d not in (64, 128) or kv_h <= 0 or h % kv_h != 0:
        return False
    if d_rel < 16 or (d_rel & (d_rel - 1)) != 0:
        return False
    if rel_states.shape != (b, s, h, d_rel) or proj.shape[0] != d_rel or proj.shape[1] <= 0:
        return False
    if torch.compiler.is_compiling() or torch._C._are_functorch_transforms_active():
        return False
    return True


@triton.jit
def _flash_rel_attn_fwd(
    Q_ptr,
    K_ptr,
    V_ptr,
    REL_ptr,
    PROJ_ptr,
    SINKS_ptr,
    FIRST_K_ptr,
    VALID_ptr,
    BLOCK_MIN_K_ptr,
    OUT_ptr,
    LSE_ptr,
    SCRATCH_ptr,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_rb, stride_rm, stride_rh, stride_rr,
    stride_pr, stride_pd,
    stride_sb, stride_sh, stride_sm,
    stride_fb, stride_fm,
    stride_vb_m, stride_vn_m,
    stride_bmk_b, stride_bmk_m,
    stride_ob, stride_oh, stride_om, stride_od,
    stride_lb, stride_lh, stride_lm,
    seq_len,
    rel_extent,
    sm_scale,
    H: tl.constexpr,
    GQA_GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    D_REL: tl.constexpr,
    HAS_VALID: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    W_SCRATCH: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H
    kv_h = h // GQA_GROUP

    q_start = pid_m * BLOCK_M
    offs_m = q_start + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_n_local = tl.arange(0, BLOCK_N)
    offs_m_local = tl.arange(0, BLOCK_M)
    offs_r = tl.arange(0, D_REL)
    offs_w = tl.arange(0, W_SCRATCH)
    m_mask = offs_m < seq_len

    q = tl.load(
        Q_ptr + b * stride_qb + h * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd,
        mask=m_mask[:, None],
        other=0.0,
    )
    rel_q = tl.load(
        REL_ptr + b * stride_rb + offs_m[:, None] * stride_rm + h * stride_rh + offs_r[None, :] * stride_rr,
        mask=m_mask[:, None],
        other=0.0,
    )
    fk = tl.load(FIRST_K_ptr + b * stride_fb + offs_m * stride_fm, mask=m_mask, other=seq_len)
    sink = tl.load(SINKS_ptr + b * stride_sb + h * stride_sh + offs_m * stride_sm, mask=m_mask, other=0.0).to(tl.float32)

    qk_scale = sm_scale * _LOG2E
    m_i = sink * _LOG2E
    l_i = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    cta_id = pid_bh * tl.num_programs(0) + pid_m
    scratch_base = SCRATCH_ptr + cta_id.to(tl.int64) * (BLOCK_M * W_SCRATCH)
    gather_col = offs_m_local[:, None] - offs_n_local[None, :] + (BLOCK_N - 1)
    w_valid_col = offs_w < (BLOCK_M + BLOCK_N - 1)

    block_min_k = tl.load(BLOCK_MIN_K_ptr + b * stride_bmk_b + pid_m * stride_bmk_m)
    k_start_min = (block_min_k // BLOCK_N) * BLOCK_N
    k_end_max = tl.minimum(seq_len, q_start + BLOCK_M)

    k_base = K_ptr + b * stride_kb + kv_h * stride_kh
    v_base = V_ptr + b * stride_vb + kv_h * stride_vh

    for k_start in range(k_start_min, k_end_max, BLOCK_N):
        offs_n = k_start + offs_n_local
        n_mask = offs_n < seq_len

        k = tl.load(
            k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd,
            mask=n_mask[:, None],
            other=0.0,
        )
        qk = tl.dot(q, tl.trans(k)) * qk_scale

        d_lo = q_start - (k_start + BLOCK_N - 1)
        d_hi = (q_start + BLOCK_M - 1) - k_start
        if (d_hi >= 0) & (d_lo < rel_extent):
            w_dist = d_lo + offs_w
            w_mask = w_valid_col & (w_dist >= 0) & (w_dist < rel_extent)
            p_tile = tl.load(
                PROJ_ptr + offs_r[:, None] * stride_pr + w_dist[None, :] * stride_pd,
                mask=w_mask[None, :],
                other=0.0,
            )
            bias_wide = tl.dot(rel_q, p_tile).to(SCRATCH_ptr.dtype.element_ty)
            tl.store(scratch_base + offs_m_local[:, None] * W_SCRATCH + offs_w[None, :], bias_wide)
            tl.debug_barrier()
            bias = tl.load(scratch_base + offs_m_local[:, None] * W_SCRATCH + gather_col).to(tl.float32)
            qk = qk + bias * _LOG2E

        valid_qk = (offs_n[None, :] <= offs_m[:, None]) & (offs_n[None, :] >= fk[:, None]) & n_mask[None, :]
        if HAS_VALID:
            vk = tl.load(VALID_ptr + b * stride_vb_m + offs_n * stride_vn_m, mask=n_mask, other=0)
            valid_qk = valid_qk & (vk[None, :] > 0)

        qk = tl.where(valid_qk, qk, float("-inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        alpha = tl.math.exp2(m_i - m_ij)
        p = tl.math.exp2(qk - m_ij[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]

        v = tl.load(
            v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd,
            mask=n_mask[:, None],
            other=0.0,
        )
        acc = tl.dot(p.to(v.dtype), v, acc)
        m_i = m_ij

    out = acc / l_i[:, None]
    lse = (m_i + tl.math.log2(l_i)) * _LN2

    tl.store(
        OUT_ptr + b * stride_ob + h * stride_oh + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od,
        out.to(OUT_ptr.dtype.element_ty),
        mask=m_mask[:, None],
    )
    tl.store(
        LSE_ptr + b * stride_lb + h * stride_lh + offs_m * stride_lm,
        lse,
        mask=m_mask,
    )


@triton.jit
def _flash_rel_attn_bwd_prep(
    O_ptr,
    DO_ptr,
    LSE_ptr,
    SINKS_ptr,
    DELTA_ptr,
    DSINKS_ptr,
    stride_ob, stride_oh, stride_om, stride_od,
    stride_dob, stride_doh, stride_dom, stride_dod,
    stride_lb, stride_lh, stride_lm,
    stride_sb, stride_sh, stride_sm,
    stride_dsb, stride_dsh, stride_dsm,
    seq_len,
    H: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    COMPUTE_DSINKS: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    m_mask = offs_m < seq_len

    o = tl.load(
        O_ptr + b * stride_ob + h * stride_oh + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od,
        mask=m_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    do = tl.load(
        DO_ptr + b * stride_dob + h * stride_doh + offs_m[:, None] * stride_dom + offs_d[None, :] * stride_dod,
        mask=m_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    delta = tl.sum(o * do, 1)
    tl.store(DELTA_ptr + b * stride_lb + h * stride_lh + offs_m * stride_lm, delta, mask=m_mask)

    if COMPUTE_DSINKS:
        lse = tl.load(LSE_ptr + b * stride_lb + h * stride_lh + offs_m * stride_lm, mask=m_mask, other=0.0)
        sink = tl.load(SINKS_ptr + b * stride_sb + h * stride_sh + offs_m * stride_sm, mask=m_mask, other=0.0).to(tl.float32)
        dsink = -tl.exp(sink - lse) * delta
        tl.store(
            DSINKS_ptr + b * stride_dsb + h * stride_dsh + offs_m * stride_dsm,
            dsink.to(DSINKS_ptr.dtype.element_ty),
            mask=m_mask,
        )


@triton.jit
def _flash_rel_attn_bwd_dq_drel(
    Q_ptr,
    K_ptr,
    V_ptr,
    DO_ptr,
    LSE_ptr,
    DELTA_ptr,
    REL_ptr,
    PROJ_ptr,
    FIRST_K_ptr,
    VALID_ptr,
    BLOCK_MIN_K_ptr,
    DQ_ptr,
    DREL_ptr,
    SCRATCH_ptr,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_dob, stride_doh, stride_dom, stride_dod,
    stride_lb, stride_lh, stride_lm,
    stride_rb, stride_rm, stride_rh, stride_rr,
    stride_pr, stride_pd,
    stride_fb, stride_fm,
    stride_vb_m, stride_vn_m,
    stride_bmk_b, stride_bmk_m,
    stride_dqb, stride_dqh, stride_dqm, stride_dqd,
    stride_drb, stride_drm, stride_drh, stride_drr,
    seq_len,
    rel_extent,
    sm_scale,
    H: tl.constexpr,
    GQA_GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    D_REL: tl.constexpr,
    HAS_VALID: tl.constexpr,
    NEEDS_DREL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    W_SCRATCH: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H
    kv_h = h // GQA_GROUP

    q_start = pid_m * BLOCK_M
    offs_m = q_start + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_m_local = tl.arange(0, BLOCK_M)
    offs_n_local = tl.arange(0, BLOCK_N)
    offs_r = tl.arange(0, D_REL)
    offs_w = tl.arange(0, W_SCRATCH)
    m_mask = offs_m < seq_len

    q = tl.load(Q_ptr + b * stride_qb + h * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd, mask=m_mask[:, None], other=0.0)
    do = tl.load(DO_ptr + b * stride_dob + h * stride_doh + offs_m[:, None] * stride_dom + offs_d[None, :] * stride_dod, mask=m_mask[:, None], other=0.0)
    rel_q = tl.load(REL_ptr + b * stride_rb + offs_m[:, None] * stride_rm + h * stride_rh + offs_r[None, :] * stride_rr, mask=m_mask[:, None], other=0.0)
    lse = tl.load(LSE_ptr + b * stride_lb + h * stride_lh + offs_m * stride_lm, mask=m_mask, other=0.0)
    delta = tl.load(DELTA_ptr + b * stride_lb + h * stride_lh + offs_m * stride_lm, mask=m_mask, other=0.0)
    fk = tl.load(FIRST_K_ptr + b * stride_fb + offs_m * stride_fm, mask=m_mask, other=seq_len)

    dq = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    drel_acc = tl.zeros([BLOCK_M, D_REL], dtype=tl.float32)

    cta_id = pid_bh * tl.num_programs(0) + pid_m
    scratch_base = SCRATCH_ptr + cta_id.to(tl.int64) * (BLOCK_M * W_SCRATCH)
    gather_col = offs_m_local[:, None] - offs_n_local[None, :] + (BLOCK_N - 1)
    w_valid_col = offs_w < (BLOCK_M + BLOCK_N - 1)
    in_band_w = (offs_w[None, :] >= offs_m_local[:, None]) & (offs_w[None, :] < offs_m_local[:, None] + BLOCK_N)

    k_base = K_ptr + b * stride_kb + kv_h * stride_kh
    v_base = V_ptr + b * stride_vb + kv_h * stride_vh

    block_min_k = tl.load(BLOCK_MIN_K_ptr + b * stride_bmk_b + pid_m * stride_bmk_m)
    k_start_min = (block_min_k // BLOCK_N) * BLOCK_N
    k_end_max = tl.minimum(seq_len, q_start + BLOCK_M)

    qk_scale = sm_scale * _LOG2E
    lse_log2 = lse * _LOG2E

    for k_start in range(k_start_min, k_end_max, BLOCK_N):
        offs_n = k_start + offs_n_local
        n_mask = offs_n < seq_len

        k = tl.load(k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd, mask=n_mask[:, None], other=0.0)
        v = tl.load(v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd, mask=n_mask[:, None], other=0.0)

        qk = tl.dot(q, tl.trans(k)) * qk_scale

        d_lo = q_start - (k_start + BLOCK_N - 1)
        d_hi = (q_start + BLOCK_M - 1) - k_start
        has_rel = (d_hi >= 0) & (d_lo < rel_extent)
        if has_rel:
            w_dist = d_lo + offs_w
            w_mask = w_valid_col & (w_dist >= 0) & (w_dist < rel_extent)
            p_tile = tl.load(
                PROJ_ptr + offs_r[:, None] * stride_pr + w_dist[None, :] * stride_pd,
                mask=w_mask[None, :],
                other=0.0,
            )
            bias_wide = tl.dot(rel_q, p_tile).to(SCRATCH_ptr.dtype.element_ty)
            tl.store(scratch_base + offs_m_local[:, None] * W_SCRATCH + offs_w[None, :], bias_wide)
            tl.debug_barrier()
            bias = tl.load(scratch_base + offs_m_local[:, None] * W_SCRATCH + gather_col).to(tl.float32)
            qk = qk + bias * _LOG2E

        valid_qk = (offs_n[None, :] <= offs_m[:, None]) & (offs_n[None, :] >= fk[:, None]) & n_mask[None, :]
        if HAS_VALID:
            vk = tl.load(VALID_ptr + b * stride_vb_m + offs_n * stride_vn_m, mask=n_mask, other=0)
            valid_qk = valid_qk & (vk[None, :] > 0)

        p = tl.where(valid_qk, tl.math.exp2(qk - lse_log2[:, None]), 0.0)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])

        dq = tl.dot(ds.to(k.dtype), k, dq)

        if NEEDS_DREL & has_rel:
            tl.debug_barrier()
            tl.store(scratch_base + offs_m_local[:, None] * W_SCRATCH + gather_col, ds.to(SCRATCH_ptr.dtype.element_ty))
            tl.debug_barrier()
            ds_wide = tl.load(scratch_base + offs_m_local[:, None] * W_SCRATCH + offs_w[None, :])
            ds_wide = tl.where(in_band_w, ds_wide, 0.0).to(PROJ_ptr.dtype.element_ty)
            w_dist = d_lo + offs_w
            w_mask = w_valid_col & (w_dist >= 0) & (w_dist < rel_extent)
            p_tile_bwd = tl.load(
                PROJ_ptr + offs_r[:, None] * stride_pr + w_dist[None, :] * stride_pd,
                mask=w_mask[None, :],
                other=0.0,
            )
            drel_acc = tl.dot(ds_wide, tl.trans(p_tile_bwd), drel_acc)

    dq = dq * sm_scale
    tl.store(
        DQ_ptr + b * stride_dqb + h * stride_dqh + offs_m[:, None] * stride_dqm + offs_d[None, :] * stride_dqd,
        dq.to(DQ_ptr.dtype.element_ty),
        mask=m_mask[:, None],
    )
    if NEEDS_DREL:
        tl.store(
            DREL_ptr + b * stride_drb + offs_m[:, None] * stride_drm + h * stride_drh + offs_r[None, :] * stride_drr,
            drel_acc.to(DREL_ptr.dtype.element_ty),
            mask=m_mask[:, None],
        )


@triton.jit
def _flash_rel_attn_bwd_dkdv(
    Q_ptr,
    K_ptr,
    V_ptr,
    DO_ptr,
    LSE_ptr,
    DELTA_ptr,
    REL_ptr,
    PROJ_ptr,
    FIRST_K_ptr,
    VALID_ptr,
    DK_ptr,
    DV_ptr,
    SCRATCH_ptr,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_dob, stride_doh, stride_dom, stride_dod,
    stride_lb, stride_lh, stride_lm,
    stride_rb, stride_rm, stride_rh, stride_rr,
    stride_pr, stride_pd,
    stride_fb, stride_fm,
    stride_vb_m, stride_vn_m,
    stride_dkb, stride_dkh, stride_dkn, stride_dkd,
    stride_dvb, stride_dvh, stride_dvn, stride_dvd,
    seq_len,
    rel_extent,
    window_size,
    sm_scale,
    KV_H: tl.constexpr,
    GQA_GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    D_REL: tl.constexpr,
    HAS_VALID: tl.constexpr,
    HAS_WINDOW: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    W_SCRATCH: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_bkv = tl.program_id(1)
    b = pid_bkv // KV_H
    kv_h = pid_bkv % KV_H

    k_start = pid_n * BLOCK_N
    offs_n = k_start + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_m_local = tl.arange(0, BLOCK_M)
    offs_n_local = tl.arange(0, BLOCK_N)
    offs_r = tl.arange(0, D_REL)
    offs_w = tl.arange(0, W_SCRATCH)
    n_mask = offs_n < seq_len

    k = tl.load(K_ptr + b * stride_kb + kv_h * stride_kh + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd, mask=n_mask[:, None], other=0.0)
    v = tl.load(V_ptr + b * stride_vb + kv_h * stride_vh + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd, mask=n_mask[:, None], other=0.0)

    if HAS_VALID:
        vk = tl.load(VALID_ptr + b * stride_vb_m + offs_n * stride_vn_m, mask=n_mask, other=0)

    dk = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
    dv = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)

    cta_id = pid_bkv * tl.num_programs(0) + pid_n
    scratch_base = SCRATCH_ptr + cta_id.to(tl.int64) * (BLOCK_M * W_SCRATCH)
    gather_col = offs_m_local[:, None] - offs_n_local[None, :] + (BLOCK_N - 1)
    w_valid_col = offs_w < (BLOCK_M + BLOCK_N - 1)

    q_start_min = (k_start // BLOCK_M) * BLOCK_M
    if HAS_WINDOW:
        q_end_max = tl.minimum(seq_len, k_start + BLOCK_N + window_size)
    else:
        q_end_max = seq_len

    qk_scale = sm_scale * _LOG2E

    for g in range(GQA_GROUP):
        h = kv_h * GQA_GROUP + g
        q_base = Q_ptr + b * stride_qb + h * stride_qh
        do_base = DO_ptr + b * stride_dob + h * stride_doh
        lse_base = LSE_ptr + b * stride_lb + h * stride_lh
        delta_base = DELTA_ptr + b * stride_lb + h * stride_lh
        rel_h_base = REL_ptr + b * stride_rb + h * stride_rh

        for q_start in range(q_start_min, q_end_max, BLOCK_M):
            offs_m = q_start + offs_m_local
            m_mask = offs_m < seq_len

            fk = tl.load(FIRST_K_ptr + b * stride_fb + offs_m * stride_fm, mask=m_mask, other=seq_len)
            if tl.min(fk, 0) < k_start + BLOCK_N:
                q = tl.load(q_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd, mask=m_mask[:, None], other=0.0)
                do = tl.load(do_base + offs_m[:, None] * stride_dom + offs_d[None, :] * stride_dod, mask=m_mask[:, None], other=0.0)
                lse = tl.load(lse_base + offs_m * stride_lm, mask=m_mask, other=0.0)
                delta = tl.load(delta_base + offs_m * stride_lm, mask=m_mask, other=0.0)

                qk = tl.dot(q, tl.trans(k)) * qk_scale

                d_lo = q_start - (k_start + BLOCK_N - 1)
                d_hi = (q_start + BLOCK_M - 1) - k_start
                if (d_hi >= 0) & (d_lo < rel_extent):
                    rel_q = tl.load(
                        rel_h_base + offs_m[:, None] * stride_rm + offs_r[None, :] * stride_rr,
                        mask=m_mask[:, None],
                        other=0.0,
                    )
                    w_dist = d_lo + offs_w
                    w_mask = w_valid_col & (w_dist >= 0) & (w_dist < rel_extent)
                    p_tile = tl.load(
                        PROJ_ptr + offs_r[:, None] * stride_pr + w_dist[None, :] * stride_pd,
                        mask=w_mask[None, :],
                        other=0.0,
                    )
                    bias_wide = tl.dot(rel_q, p_tile).to(SCRATCH_ptr.dtype.element_ty)
                    tl.store(scratch_base + offs_m_local[:, None] * W_SCRATCH + offs_w[None, :], bias_wide)
                    tl.debug_barrier()
                    bias = tl.load(scratch_base + offs_m_local[:, None] * W_SCRATCH + gather_col).to(tl.float32)
                    qk = qk + bias * _LOG2E

                valid_qk = (offs_n[None, :] <= offs_m[:, None]) & (offs_n[None, :] >= fk[:, None]) & m_mask[:, None] & n_mask[None, :]
                if HAS_VALID:
                    valid_qk = valid_qk & (vk[None, :] > 0)

                p = tl.where(valid_qk, tl.math.exp2(qk - lse[:, None] * _LOG2E), 0.0)
                dv = tl.dot(tl.trans(p.to(do.dtype)), do, dv)

                dp = tl.dot(do, tl.trans(v))
                ds = p * (dp - delta[:, None])
                dk = tl.dot(tl.trans(ds.to(q.dtype)), q, dk)

    dk = dk * sm_scale
    tl.store(
        DK_ptr + b * stride_dkb + kv_h * stride_dkh + offs_n[:, None] * stride_dkn + offs_d[None, :] * stride_dkd,
        dk.to(DK_ptr.dtype.element_ty),
        mask=n_mask[:, None],
    )
    tl.store(
        DV_ptr + b * stride_dvb + kv_h * stride_dvh + offs_n[:, None] * stride_dvn + offs_d[None, :] * stride_dvd,
        dv.to(DV_ptr.dtype.element_ty),
        mask=n_mask[:, None],
    )


@triton.jit
def _flash_rel_attn_bwd_dkdv_per_head(
    Q_ptr,
    K_ptr,
    V_ptr,
    DO_ptr,
    LSE_ptr,
    DELTA_ptr,
    REL_ptr,
    PROJ_ptr,
    FIRST_K_ptr,
    VALID_ptr,
    DK_H_ptr,
    DV_H_ptr,
    SCRATCH_ptr,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_dob, stride_doh, stride_dom, stride_dod,
    stride_lb, stride_lh, stride_lm,
    stride_rb, stride_rm, stride_rh, stride_rr,
    stride_pr, stride_pd,
    stride_fb, stride_fm,
    stride_vb_m, stride_vn_m,
    stride_dkb, stride_dkh, stride_dkn, stride_dkd,
    stride_dvb, stride_dvh, stride_dvn, stride_dvd,
    seq_len,
    rel_extent,
    window_size,
    sm_scale,
    H: tl.constexpr,
    GQA_GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    D_REL: tl.constexpr,
    HAS_VALID: tl.constexpr,
    HAS_WINDOW: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    W_SCRATCH: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H
    kv_h = h // GQA_GROUP

    k_start = pid_n * BLOCK_N
    offs_n = k_start + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_m_local = tl.arange(0, BLOCK_M)
    offs_n_local = tl.arange(0, BLOCK_N)
    offs_r = tl.arange(0, D_REL)
    offs_w = tl.arange(0, W_SCRATCH)
    n_mask = offs_n < seq_len

    k = tl.load(K_ptr + b * stride_kb + kv_h * stride_kh + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd, mask=n_mask[:, None], other=0.0)
    v = tl.load(V_ptr + b * stride_vb + kv_h * stride_vh + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd, mask=n_mask[:, None], other=0.0)

    if HAS_VALID:
        vk = tl.load(VALID_ptr + b * stride_vb_m + offs_n * stride_vn_m, mask=n_mask, other=0)

    dk = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
    dv = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)

    cta_id = pid_bh * tl.num_programs(0) + pid_n
    scratch_base = SCRATCH_ptr + cta_id.to(tl.int64) * (BLOCK_M * W_SCRATCH)
    gather_col = offs_m_local[:, None] - offs_n_local[None, :] + (BLOCK_N - 1)
    w_valid_col = offs_w < (BLOCK_M + BLOCK_N - 1)

    q_start_min = (k_start // BLOCK_M) * BLOCK_M
    if HAS_WINDOW:
        q_end_max = tl.minimum(seq_len, k_start + BLOCK_N + window_size)
    else:
        q_end_max = seq_len

    qk_scale = sm_scale * _LOG2E
    q_base = Q_ptr + b * stride_qb + h * stride_qh
    do_base = DO_ptr + b * stride_dob + h * stride_doh
    lse_base = LSE_ptr + b * stride_lb + h * stride_lh
    delta_base = DELTA_ptr + b * stride_lb + h * stride_lh
    rel_h_base = REL_ptr + b * stride_rb + h * stride_rh

    for q_start in range(q_start_min, q_end_max, BLOCK_M):
        offs_m = q_start + offs_m_local
        m_mask = offs_m < seq_len

        fk = tl.load(FIRST_K_ptr + b * stride_fb + offs_m * stride_fm, mask=m_mask, other=seq_len)
        if tl.min(fk, 0) < k_start + BLOCK_N:
            q = tl.load(q_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd, mask=m_mask[:, None], other=0.0)
            do = tl.load(do_base + offs_m[:, None] * stride_dom + offs_d[None, :] * stride_dod, mask=m_mask[:, None], other=0.0)
            lse = tl.load(lse_base + offs_m * stride_lm, mask=m_mask, other=0.0)
            delta = tl.load(delta_base + offs_m * stride_lm, mask=m_mask, other=0.0)

            qk = tl.dot(q, tl.trans(k)) * qk_scale

            d_lo = q_start - (k_start + BLOCK_N - 1)
            d_hi = (q_start + BLOCK_M - 1) - k_start
            if (d_hi >= 0) & (d_lo < rel_extent):
                rel_q = tl.load(
                    rel_h_base + offs_m[:, None] * stride_rm + offs_r[None, :] * stride_rr,
                    mask=m_mask[:, None],
                    other=0.0,
                )
                w_dist = d_lo + offs_w
                w_mask = w_valid_col & (w_dist >= 0) & (w_dist < rel_extent)
                p_tile = tl.load(
                    PROJ_ptr + offs_r[:, None] * stride_pr + w_dist[None, :] * stride_pd,
                    mask=w_mask[None, :],
                    other=0.0,
                )
                bias_wide = tl.dot(rel_q, p_tile).to(SCRATCH_ptr.dtype.element_ty)
                tl.store(scratch_base + offs_m_local[:, None] * W_SCRATCH + offs_w[None, :], bias_wide)
                tl.debug_barrier()
                bias = tl.load(scratch_base + offs_m_local[:, None] * W_SCRATCH + gather_col).to(tl.float32)
                qk = qk + bias * _LOG2E

            valid_qk = (offs_n[None, :] <= offs_m[:, None]) & (offs_n[None, :] >= fk[:, None]) & m_mask[:, None] & n_mask[None, :]
            if HAS_VALID:
                valid_qk = valid_qk & (vk[None, :] > 0)

            p = tl.where(valid_qk, tl.math.exp2(qk - lse[:, None] * _LOG2E), 0.0)
            dv = tl.dot(tl.trans(p.to(do.dtype)), do, dv)

            dp = tl.dot(do, tl.trans(v))
            ds = p * (dp - delta[:, None])
            dk = tl.dot(tl.trans(ds.to(q.dtype)), q, dk)

    dk = dk * sm_scale
    tl.store(
        DK_H_ptr + b * stride_dkb + h * stride_dkh + offs_n[:, None] * stride_dkn + offs_d[None, :] * stride_dkd,
        dk.to(DK_H_ptr.dtype.element_ty),
        mask=n_mask[:, None],
    )
    tl.store(
        DV_H_ptr + b * stride_dvb + h * stride_dvh + offs_n[:, None] * stride_dvn + offs_d[None, :] * stride_dvd,
        dv.to(DV_H_ptr.dtype.element_ty),
        mask=n_mask[:, None],
    )


def _block_min_first_key(first_key: torch.Tensor, block_m: int) -> torch.Tensor:
    b, s = first_key.shape
    pad = (-s) % block_m
    if pad:
        fk_pad = torch.nn.functional.pad(first_key, (0, pad), value=s)
    else:
        fk_pad = first_key
    return fk_pad.view(b, -1, block_m).amin(dim=-1).contiguous()


class _FlashRelAttnFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        rel_states: torch.Tensor,
        proj: torch.Tensor,
        sinks: torch.Tensor,
        first_key: torch.Tensor,
        valid: torch.Tensor | None,
        scaling: float,
        sliding_window: int | None,
    ) -> torch.Tensor:
        b, h, s, d = q.shape
        kv_h = k.shape[1]
        d_rel = rel_states.shape[-1]
        rel_extent = proj.shape[-1]
        gqa_group = h // kv_h

        if q.stride(-1) != 1:
            q = q.contiguous()
        if k.stride(-1) != 1:
            k = k.contiguous()
        if v.stride(-1) != 1:
            v = v.contiguous()
        if proj.stride(-1) != 1:
            proj = proj.contiguous()
        sinks_3d = sinks.expand(b, h, s, 1).squeeze(-1)
        if first_key.stride(-1) != 1:
            first_key = first_key.contiguous()
        has_valid = valid is not None
        valid_t = (valid if valid.stride(-1) == 1 else valid.contiguous()) if has_valid else first_key

        block_m = 64
        block_n = 64
        w_scratch = 128
        block_min_k = _block_min_first_key(first_key, block_m)

        # Write output directly in [B, S, H, D] contiguous layout to avoid post-attention transpose copy!
        out_bshd = torch.empty((b, s, h, d), device=q.device, dtype=q.dtype)
        out_bhsd = out_bshd.transpose(1, 2)
        lse = torch.empty((b, h, s), device=q.device, dtype=torch.float32)

        num_m = triton.cdiv(s, block_m)
        cuda_ext = (
            get_flash_rel_cuda_ext(q.device)
            if (
                d == 128
                and d_rel == 16
                and q.dtype == torch.bfloat16
                and first_key.dtype == torch.int32
                and valid_t.dtype == torch.int32
            )
            else None
        )
        if cuda_ext is not None:
            cuda_ext.flash_rel_attn_fwd_cuda(
                q, k, v, rel_states, proj, sinks_3d, first_key, valid_t, block_min_k, out_bhsd, lse,
                scaling, has_valid,
            )
        else:
            scratch = torch.empty((b * h * num_m, block_m, w_scratch), device=q.device, dtype=q.dtype)

            _flash_rel_attn_fwd[(num_m, b * h)](
                q, k, v, rel_states, proj, sinks_3d, first_key, valid_t, block_min_k, out_bhsd, lse, scratch,
                *q.stride(),
                *k.stride(),
                *v.stride(),
                *rel_states.stride(),
                *proj.stride(),
                *sinks_3d.stride(),
                *first_key.stride(),
                *valid_t.stride(),
                *block_min_k.stride(),
                *out_bhsd.stride(),
                *lse.stride(),
                s, rel_extent, scaling,
                H=h, GQA_GROUP=gqa_group, HEAD_DIM=d, D_REL=d_rel,
                HAS_VALID=has_valid,
                BLOCK_M=block_m, BLOCK_N=block_n, W_SCRATCH=w_scratch,
                num_warps=4, num_stages=3,
            )

        ctx.save_for_backward(q, k, v, out_bshd, lse, rel_states, proj, sinks_3d, first_key, valid_t if has_valid else None, block_min_k)
        ctx.scaling = scaling
        ctx.sliding_window = sliding_window
        ctx.has_valid = has_valid
        ctx.sinks_shape = sinks.shape
        return out_bshd

    @staticmethod
    def backward(ctx, grad_out_bshd: torch.Tensor):
        q, k, v, out_bshd, lse, rel_states, proj, sinks_3d, first_key, valid_t, block_min_k = ctx.saved_tensors
        b, h, s, d = q.shape
        kv_h = k.shape[1]
        d_rel = rel_states.shape[-1]
        rel_extent = proj.shape[-1]
        gqa_group = h // kv_h
        has_valid = ctx.has_valid
        if valid_t is None:
            valid_t = first_key

        out_bhsd = out_bshd.transpose(1, 2)
        grad_out_bhsd = grad_out_bshd.transpose(1, 2)
        if grad_out_bhsd.stride(-1) != 1:
            grad_out_bhsd = grad_out_bhsd.contiguous()

        needs_q, needs_k, needs_v, needs_rel, _, needs_sinks = ctx.needs_input_grad[:6]

        delta = torch.empty_like(lse)
        dsinks = torch.empty((b, h, s), device=q.device, dtype=sinks_3d.dtype) if needs_sinks else delta

        block_m = 64
        block_n = 64
        w_scratch = 128
        num_m = triton.cdiv(s, block_m)
        num_n = triton.cdiv(s, block_n)

        _flash_rel_attn_bwd_prep[(num_m, b * h)](
            out_bhsd, grad_out_bhsd, lse, sinks_3d, delta, dsinks,
            *out_bhsd.stride(), *grad_out_bhsd.stride(), *lse.stride(), *sinks_3d.stride(), *dsinks.stride(),
            s, H=h, HEAD_DIM=d, BLOCK_M=block_m, COMPUTE_DSINKS=needs_sinks, num_warps=4,
        )

        cuda_ext = (
            get_flash_rel_cuda_ext(q.device)
            if (
                d == 128
                and d_rel == 16
                and q.dtype == torch.bfloat16
                and first_key.dtype == torch.int32
                and valid_t.dtype == torch.int32
            )
            else None
        )

        dq = None
        drel = None
        if needs_q or needs_rel:
            dq = torch.empty_like(q)
            drel = torch.empty_like(rel_states) if needs_rel else rel_states
            if cuda_ext is not None:
                cuda_ext.flash_rel_attn_bwd_dq_drel_cuda(
                    q, k, v, grad_out_bhsd, lse, delta, rel_states, proj, first_key, valid_t, block_min_k,
                    dq, drel, ctx.scaling, has_valid, needs_rel,
                )
            else:
                scratch_q = torch.empty((b * h * num_m, block_m, w_scratch), device=q.device, dtype=q.dtype)

                _flash_rel_attn_bwd_dq_drel[(num_m, b * h)](
                    q, k, v, grad_out_bhsd, lse, delta, rel_states, proj, first_key, valid_t, block_min_k, dq, drel, scratch_q,
                    *q.stride(), *k.stride(), *v.stride(), *grad_out_bhsd.stride(), *lse.stride(),
                    *rel_states.stride(), *proj.stride(), *first_key.stride(), *valid_t.stride(), *block_min_k.stride(),
                    *dq.stride(), *drel.stride(),
                    s, rel_extent, ctx.scaling,
                    H=h, GQA_GROUP=gqa_group, HEAD_DIM=d, D_REL=d_rel,
                    HAS_VALID=has_valid, NEEDS_DREL=needs_rel, BLOCK_M=block_m, BLOCK_N=block_n, W_SCRATCH=w_scratch,
                    num_warps=4, num_stages=2,
                )
            if not needs_q:
                dq = None
            if not needs_rel:
                drel = None

        dk = None
        dv = None
        if needs_k or needs_v:
            has_window = ctx.sliding_window is not None
            win = int(ctx.sliding_window) if has_window else 0
            if cuda_ext is not None:
                use_per_head = gqa_group > 1 and b * kv_h * num_n < 2048
                if use_per_head:
                    dk_h = torch.empty((b, h, s, d), device=k.device, dtype=k.dtype)
                    dv_h = torch.empty((b, h, s, d), device=v.device, dtype=v.dtype)
                    cuda_ext.flash_rel_attn_bwd_dkdv_cuda(
                        q, k, v, grad_out_bhsd, lse, delta, rel_states, proj, first_key, valid_t,
                        dk_h, dv_h, ctx.scaling, win, has_valid, True,
                    )
                    if needs_k and needs_v:
                        dk = torch.empty((b, kv_h, s, d), device=k.device, dtype=k.dtype)
                        dv = torch.empty((b, kv_h, s, d), device=v.device, dtype=v.dtype)
                        cuda_ext.gqa_reduce_dkdv_cuda(dk_h, dv_h, dk, dv, gqa_group)
                    else:
                        dk = dk_h.view(b, kv_h, gqa_group, s, d).sum(dim=2, dtype=torch.float32).to(k.dtype) if needs_k else None
                        dv = dv_h.view(b, kv_h, gqa_group, s, d).sum(dim=2, dtype=torch.float32).to(v.dtype) if needs_v else None
                else:
                    dk = torch.empty_like(k)
                    dv = torch.empty_like(v)
                    cuda_ext.flash_rel_attn_bwd_dkdv_cuda(
                        q, k, v, grad_out_bhsd, lse, delta, rel_states, proj, first_key, valid_t,
                        dk, dv, ctx.scaling, win, has_valid, False,
                    )
                    if not needs_k:
                        dk = None
                    if not needs_v:
                        dv = None
            elif gqa_group > 1 and b * kv_h * num_n < 384:
                dk_h = torch.empty((b, h, s, d), device=k.device, dtype=k.dtype)
                dv_h = torch.empty((b, h, s, d), device=v.device, dtype=v.dtype)
                scratch_k = torch.empty((b * h * num_n, block_m, w_scratch), device=q.device, dtype=q.dtype)
                _flash_rel_attn_bwd_dkdv_per_head[(num_n, b * h)](
                    q, k, v, grad_out_bhsd, lse, delta, rel_states, proj, first_key, valid_t, dk_h, dv_h, scratch_k,
                    *q.stride(), *k.stride(), *v.stride(), *grad_out_bhsd.stride(), *lse.stride(),
                    *rel_states.stride(), *proj.stride(), *first_key.stride(), *valid_t.stride(),
                    *dk_h.stride(), *dv_h.stride(),
                    s, rel_extent, win, ctx.scaling,
                    H=h, GQA_GROUP=gqa_group, HEAD_DIM=d, D_REL=d_rel,
                    HAS_VALID=has_valid, HAS_WINDOW=has_window,
                    BLOCK_M=block_m, BLOCK_N=block_n, W_SCRATCH=w_scratch,
                    num_warps=4, num_stages=2,
                )
                dk = dk_h.view(b, kv_h, gqa_group, s, d).sum(dim=2, dtype=torch.float32).to(k.dtype) if needs_k else None
                dv = dv_h.view(b, kv_h, gqa_group, s, d).sum(dim=2, dtype=torch.float32).to(v.dtype) if needs_v else None
            else:
                dk = torch.empty_like(k)
                dv = torch.empty_like(v)
                scratch_k = torch.empty((b * kv_h * num_n, block_m, w_scratch), device=q.device, dtype=q.dtype)

                _flash_rel_attn_bwd_dkdv[(num_n, b * kv_h)](
                    q, k, v, grad_out_bhsd, lse, delta, rel_states, proj, first_key, valid_t, dk, dv, scratch_k,
                    *q.stride(), *k.stride(), *v.stride(), *grad_out_bhsd.stride(), *lse.stride(),
                    *rel_states.stride(), *proj.stride(), *first_key.stride(), *valid_t.stride(),
                    *dk.stride(), *dv.stride(),
                    s, rel_extent, win, ctx.scaling,
                    KV_H=kv_h, GQA_GROUP=gqa_group, HEAD_DIM=d, D_REL=d_rel,
                    HAS_VALID=has_valid, HAS_WINDOW=has_window,
                    BLOCK_M=block_m, BLOCK_N=block_n, W_SCRATCH=w_scratch,
                    num_warps=4, num_stages=2,
                )
                if not needs_k:
                    dk = None
                if not needs_v:
                    dv = None

        if needs_sinks:
            dsinks_4d = dsinks.unsqueeze(-1)
            reduce_dims = [i for i, sz in enumerate(ctx.sinks_shape) if sz == 1 and dsinks_4d.shape[i] != 1]
            if reduce_dims:
                dsinks_out = dsinks_4d.sum(dim=reduce_dims, keepdim=True, dtype=torch.float32).to(sinks_3d.dtype)
            else:
                dsinks_out = dsinks_4d.view(ctx.sinks_shape)
        else:
            dsinks_out = None
        return dq, dk, dv, drel, None, dsinks_out, None, None, None, None


def flash_rel_attn_bshd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_states: torch.Tensor,
    proj: torch.Tensor,
    sinks: torch.Tensor,
    first_key: torch.Tensor,
    valid: torch.Tensor | None,
    scaling: float,
    sliding_window: int | None = None,
) -> torch.Tensor:
    """Returns attention output directly in contiguous ``[B, S, H, D]`` layout."""
    return _FlashRelAttnFn.apply(q, k, v, rel_states, proj, sinks, first_key, valid, scaling, sliding_window)


def warm_flash_rel_attn(
    device: torch.device,
    dtype: torch.dtype,
    heads: int,
    kv_heads: int,
    head_dim: int,
    d_rel: int,
    rel_extent: int,
    scaling: float,
    has_full: bool = True,
) -> None:
    """Pre-compile Triton forward and backward kernels for sliding and full attention."""
    seq = 128
    q = torch.zeros((1, heads, seq, head_dim), device=device, dtype=dtype, requires_grad=True)
    k = torch.zeros((1, kv_heads, seq, head_dim), device=device, dtype=dtype, requires_grad=True)
    v = torch.zeros((1, kv_heads, seq, head_dim), device=device, dtype=dtype, requires_grad=True)
    rel = torch.zeros((1, seq, heads, d_rel), device=device, dtype=dtype, requires_grad=True)
    proj = torch.zeros((d_rel, rel_extent), device=device, dtype=dtype)
    sinks = torch.zeros((1, heads, seq, 1), device=device, dtype=dtype)
    fk = torch.zeros((1, seq), device=device, dtype=torch.int32)
    valid_ones = torch.ones((1, seq), device=device, dtype=torch.int32)
    windows = (rel_extent, None) if has_full else (rel_extent,)
    for win in windows:
        for valid in (None, valid_ones):
            out = flash_rel_attn_bshd(q, k, v, rel, proj, sinks, fk, valid, scaling, sliding_window=win)
            out.sum().backward()
            q.grad = k.grad = v.grad = rel.grad = None
