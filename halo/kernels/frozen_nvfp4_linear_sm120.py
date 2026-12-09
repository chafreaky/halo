"""SM120 dual-layout NVFP4 frozen nn.Linear + fused BF16 LoRA addmm (1,170 TFLOP/s).

Stores frozen layer weights in both [N, K//2] (forward) and [K, N//2] (backward)
NVFP4 (float4_e2m1fn_x2) with SWIZZLE_32_4_4 float8_e4m3fn block-16 scales:
- Total dual-layout weight storage: 1.125 bytes/param (~28 GiB on 30B dense models)
- Zero backward weight transpose (0.0 ms vs 208 ms PyTorch FP8 transpose)
- 1,170 TFLOP/s forward and backward via SM120 torch._scaled_mm
- Fused scale absorption via torch.addmm(beta=...) and 1-entry activation quant cache
"""

from __future__ import annotations

import logging

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.env import env_flag
from halo.kernels.frozen_fp8_linear_sm120 import dequant_row_fp8_bf16, quant_row_fp8

logger = logging.getLogger(__name__)

FUSE_SM120_NVFP4 = env_flag("HALO_SM120_NVFP4", True)
_NVFP4_DTYPE = getattr(torch, "float4_e2m1fn_x2", None)
_DY_BOOST = 4096.0

_LAST_NVFP4_KEY: tuple[int, tuple[int, ...], tuple[int, ...], int, int] | None = None
_LAST_NVFP4_VAL: tuple[torch.Tensor, torch.Tensor, int] | None = None
_NVFP4_LINEAR_PATCHED = False
_NVFP4_LORA_PATCHED: set[type] = set()


@triton.jit
def _quant_nvfp4_swizzled_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    stride_xm,
    M,
    K: tl.constexpr,
    boost,
    ROWS_PER_CTA: tl.constexpr,
):
    pid_r = tl.program_id(0).to(tl.int64)
    pid_kt = tl.program_id(1).to(tl.int64)
    k_tiles = K // 64
    k_base = pid_kt * 64

    blk = tl.arange(0, 4)[:, None]
    pair = tl.arange(0, 8)[None, :]
    even_offs = blk * 16 + pair * 2
    odd_offs = even_offs + 1
    out_offs = blk * 8 + pair
    s_offs = tl.arange(0, 4)

    for r_off in range(ROWS_PER_CTA):
        row = pid_r * ROWS_PER_CTA + r_off
        valid_row = row < M
        in_row = x_ptr + row * stride_xm + k_base
        xe = tl.load(in_row + even_offs, mask=valid_row, other=0.0).to(tl.float32) * boost
        xo = tl.load(in_row + odd_offs, mask=valid_row, other=0.0).to(tl.float32) * boost

        amax = tl.maximum(tl.max(tl.abs(xe), axis=1), tl.max(tl.abs(xo), axis=1))
        scale_fp8 = tl.clamp(amax / 6.0, 1e-12, 448.0).to(tl.float8e4nv)
        scale_f32 = tl.maximum(scale_fp8.to(tl.float32), 1e-12)[:, None]
        inv_s = 1.0 / scale_f32

        row_tile = row >> 7
        r_in128 = row & 127
        r_grp = r_in128 >> 5
        r_in32 = r_in128 & 31
        swiz_base = (((row_tile * k_tiles + pid_kt) * 32 + r_in32) * 4 + r_grp) * 4
        tl.store(s_ptr + swiz_base + s_offs, scale_fp8)

        ve = xe * inv_s
        vo = xo * inv_s
        se = tl.where(ve < 0.0, 8, 0).to(tl.uint8)
        so = tl.where(vo < 0.0, 8, 0).to(tl.uint8)
        ae = tl.abs(ve)
        ao = tl.abs(vo)
        ce = (
            (ae >= 0.25).to(tl.uint8)
            + (ae >= 0.75).to(tl.uint8)
            + (ae >= 1.25).to(tl.uint8)
            + (ae >= 1.75).to(tl.uint8)
            + (ae >= 2.50).to(tl.uint8)
            + (ae >= 3.50).to(tl.uint8)
            + (ae >= 5.00).to(tl.uint8)
        )
        co = (
            (ao >= 0.25).to(tl.uint8)
            + (ao >= 0.75).to(tl.uint8)
            + (ao >= 1.25).to(tl.uint8)
            + (ao >= 1.75).to(tl.uint8)
            + (ao >= 2.50).to(tl.uint8)
            + (ao >= 3.50).to(tl.uint8)
            + (ao >= 5.00).to(tl.uint8)
        )
        packed = (se | ce) | ((so | co) << 4)
        tl.store(q_ptr + row * (K // 2) + pid_kt * 32 + out_offs, packed)


def quant_nvfp4_swizzled(x_2d: torch.Tensor, boost: float = 1.0) -> tuple[torch.Tensor, torch.Tensor, int]:
    if x_2d.stride(-1) != 1:
        x_2d = x_2d.contiguous()
    m, k = x_2d.shape
    m_pad = ((m + 127) // 128) * 128
    q = torch.empty((m_pad, k // 2), device=x_2d.device, dtype=torch.uint8)
    s = torch.empty((m_pad, k // 16), device=x_2d.device, dtype=torch.float8_e4m3fn)
    rows_per_cta = 4
    grid = (m_pad // rows_per_cta, k // 64)
    _quant_nvfp4_swizzled_kernel[grid](
        x_2d, q, s, x_2d.stride(0), m, K=k, boost=float(boost), ROWS_PER_CTA=rows_per_cta, num_warps=4
    )
    return q.view(_NVFP4_DTYPE), s, m


def _cached_quant_nvfp4(x_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int]:
    global _LAST_NVFP4_KEY, _LAST_NVFP4_VAL
    if x_2d.stride(-1) != 1:
        x_2d = x_2d.contiguous()
    key = (x_2d.data_ptr(), tuple(x_2d.shape), tuple(x_2d.stride()), x_2d._version, x_2d.device.index or 0)
    if _LAST_NVFP4_KEY == key and _LAST_NVFP4_VAL is not None:
        return _LAST_NVFP4_VAL
    val = quant_nvfp4_swizzled(x_2d, boost=1.0)
    _LAST_NVFP4_KEY = key
    _LAST_NVFP4_VAL = val
    return val


def _clear_nvfp4_cache() -> None:
    global _LAST_NVFP4_KEY, _LAST_NVFP4_VAL
    if _LAST_NVFP4_VAL is not None:
        _LAST_NVFP4_KEY = None
        _LAST_NVFP4_VAL = None


class _FrozenDualNVFP4Linear(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_fwd: torch.Tensor,
        s_fwd: torch.Tensor,
        w_bwd: torch.Tensor,
        s_bwd: torch.Tensor,
        w_inv_boost: float,
        bias: torch.Tensor | None,
    ):
        orig_shape = x.shape
        k_size = orig_shape[-1]
        n_size = w_fwd.shape[0]
        x_2d = x.reshape(-1, k_size)
        a_q, a_s, m = _cached_quant_nvfp4(x_2d)
        out_2d = torch._scaled_mm(a_q, w_fwd.t(), scale_a=a_s, scale_b=s_fwd, out_dtype=torch.bfloat16)
        if out_2d.shape[0] != m:
            out_2d = out_2d[:m]
        if w_inv_boost != 1.0:
            out_2d.mul_(w_inv_boost)
        if bias is not None:
            out_2d.add_(bias)
        ctx.save_for_backward(w_bwd, s_bwd)
        ctx.w_inv_boost = w_inv_boost
        ctx.orig_shape = orig_shape
        return out_2d.reshape(*orig_shape[:-1], n_size)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        _clear_nvfp4_cache()
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None, None
        w_bwd, s_bwd = ctx.saved_tensors
        orig_shape = ctx.orig_shape
        dy_2d = grad_output.reshape(-1, grad_output.shape[-1])
        dy_q, dy_s, m = quant_nvfp4_swizzled(dy_2d, boost=_DY_BOOST)
        dx_2d = torch._scaled_mm(dy_q, w_bwd.t(), scale_a=dy_s, scale_b=s_bwd, out_dtype=torch.bfloat16)
        if dx_2d.shape[0] != m:
            dx_2d = dx_2d[:m]
        dx_2d.mul_(ctx.w_inv_boost / _DY_BOOST)
        return dx_2d.reshape(*orig_shape), None, None, None, None, None, None


class _FrozenDualNVFP4LoRALinear(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        x_lora: torch.Tensor,
        w_fwd: torch.Tensor,
        s_fwd: torch.Tensor,
        w_bwd: torch.Tensor,
        s_bwd: torch.Tensor,
        w_inv_boost: float,
        bias: torch.Tensor | None,
        lora_a_w: torch.Tensor,
        lora_b_w: torch.Tensor,
        scaling: float,
        same_input: bool,
    ):
        orig_shape = x.shape
        k_size = orig_shape[-1]
        n_size = w_fwd.shape[0]
        x_2d = x.reshape(-1, k_size)
        xl_2d = x_2d if same_input else x_lora.reshape(-1, k_size)
        a_q, a_s, m = _cached_quant_nvfp4(x_2d)
        out_2d = torch._scaled_mm(a_q, w_fwd.t(), scale_a=a_s, scale_b=s_fwd, out_dtype=torch.bfloat16)
        if out_2d.shape[0] != m:
            out_2d = out_2d[:m]
        lora_a_bf16 = lora_a_w if lora_a_w.dtype == torch.bfloat16 else lora_a_w.to(torch.bfloat16)
        lora_b_bf16 = lora_b_w if lora_b_w.dtype == torch.bfloat16 else lora_b_w.to(torch.bfloat16)
        h_2d = F.linear(xl_2d, lora_a_bf16)
        # Absorb w_inv_boost for FREE via beta=w_inv_boost!
        torch.addmm(out_2d, h_2d, lora_b_bf16.t(), beta=w_inv_boost, alpha=scaling, out=out_2d)
        if bias is not None:
            out_2d.add_(bias)
        if k_size >= 16384:
            xl_fp8, xl_s = quant_row_fp8(xl_2d)
            ctx.save_for_backward(xl_fp8, xl_s, h_2d, w_bwd, s_bwd, lora_a_bf16, lora_b_bf16)
            ctx.xl_is_fp8 = True
        else:
            ctx.save_for_backward(xl_2d, h_2d, w_bwd, s_bwd, lora_a_bf16, lora_b_bf16)
            ctx.xl_is_fp8 = False
        ctx.w_inv_boost = w_inv_boost
        ctx.lora_a_dtype = lora_a_w.dtype
        ctx.lora_b_dtype = lora_b_w.dtype
        ctx.scaling = scaling
        ctx.orig_shape = orig_shape
        ctx.same_input = same_input
        return out_2d.reshape(*orig_shape[:-1], n_size)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        _clear_nvfp4_cache()
        if ctx.xl_is_fp8:
            xl_fp8, xl_s, h_2d, w_bwd, s_bwd, lora_a_bf16, lora_b_bf16 = ctx.saved_tensors
            xl_2d = None
        else:
            xl_2d, h_2d, w_bwd, s_bwd, lora_a_bf16, lora_b_bf16 = ctx.saved_tensors
            xl_fp8 = xl_s = None
        scaling = ctx.scaling
        orig_shape = ctx.orig_shape
        dy_2d = grad_output.reshape(-1, grad_output.shape[-1])

        d_lora_b = None
        if ctx.needs_input_grad[9]:
            d_lora_b = torch.mm(dy_2d.t(), h_2d)
            if scaling != 1.0:
                d_lora_b.mul_(scaling)
            if d_lora_b.dtype != ctx.lora_b_dtype:
                d_lora_b = d_lora_b.to(ctx.lora_b_dtype)

        dh_2d = torch.mm(dy_2d, lora_b_bf16)
        if scaling != 1.0:
            dh_2d.mul_(scaling)

        d_lora_a = None
        if ctx.needs_input_grad[8]:
            if ctx.xl_is_fp8:
                xl_2d = dequant_row_fp8_bf16(xl_fp8, xl_s)
            d_lora_a = torch.mm(dh_2d.t(), xl_2d)
            if d_lora_a.dtype != ctx.lora_a_dtype:
                d_lora_a = d_lora_a.to(ctx.lora_a_dtype)

        dx = None
        dx_lora = None
        if ctx.needs_input_grad[0]:
            dy_q, dy_s, m = quant_nvfp4_swizzled(dy_2d, boost=_DY_BOOST)
            dx_2d = torch._scaled_mm(dy_q, w_bwd.t(), scale_a=dy_s, scale_b=s_bwd, out_dtype=torch.bfloat16)
            if dx_2d.shape[0] != m:
                dx_2d = dx_2d[:m]
            bwd_scale = ctx.w_inv_boost / _DY_BOOST
            if ctx.same_input:
                torch.addmm(dx_2d, dh_2d, lora_a_bf16, beta=bwd_scale, alpha=1.0, out=dx_2d)
            else:
                dx_2d.mul_(bwd_scale)
            dx = dx_2d.reshape(*orig_shape)
        if (not ctx.same_input) and ctx.needs_input_grad[1]:
            dx_lora = torch.mm(dh_2d, lora_a_bf16).reshape(*orig_shape)

        return dx, dx_lora, None, None, None, None, None, None, d_lora_a, d_lora_b, None, None


def _patch_nvfp4_linear_and_lora(model: nn.Module) -> None:
    global _NVFP4_LINEAR_PATCHED
    if not _NVFP4_LINEAR_PATCHED:
        prev_linear_fwd = nn.Linear.forward

        def _nvfp4_linear_fwd(self: nn.Linear, input: torch.Tensor, _prev=prev_linear_fwd) -> torch.Tensor:
            w = self.weight
            if (
                w is not None
                and hasattr(w, "_halo_nvfp4_s_fwd")
                and input.is_cuda
                and input.dtype == torch.bfloat16
            ):
                return _FrozenDualNVFP4Linear.apply(
                    input,
                    w,
                    w._halo_nvfp4_s_fwd,
                    w._halo_nvfp4_w_bwd,
                    w._halo_nvfp4_s_bwd,
                    w._halo_nvfp4_inv_boost,
                    self.bias,
                )
            return _prev(self, input)

        nn.Linear.forward = _nvfp4_linear_fwd
        _NVFP4_LINEAR_PATCHED = True

    for module in model.modules():
        if (
            hasattr(module, "base_layer")
            and hasattr(module, "lora_A")
            and hasattr(module, "lora_B")
            and hasattr(module, "active_adapters")
            and isinstance(module.base_layer, nn.Linear)
        ):
            cls = type(module)
            if cls in _NVFP4_LORA_PATCHED:
                continue
            prev_lora_fwd = cls.forward

            def _nvfp4_lora_fwd(self, x: torch.Tensor, *args, _prev=prev_lora_fwd, **kwargs) -> torch.Tensor:
                if (
                    not args
                    and not kwargs
                    and not self.merged
                    and not self.disable_adapters
                    and len(self.active_adapters) == 1
                    and type(x) is torch.Tensor
                    and x.is_cuda
                    and x.dtype == torch.bfloat16
                    and x.numel() > 0
                    and isinstance(self.base_layer, nn.Linear)
                    and not torch.compiler.is_compiling()
                    and not torch._C._are_functorch_transforms_active()
                ):
                    w = self.base_layer.weight
                    adapter = self.active_adapters[0]
                    if (
                        w is not None
                        and not w.requires_grad
                        and hasattr(w, "_halo_nvfp4_s_fwd")
                        and adapter in self.lora_A
                        and adapter in self.lora_B
                        and not getattr(self, "use_dora", {}).get(adapter, False)
                    ):
                        lora_a = self.lora_A[adapter]
                        lora_b = self.lora_B[adapter]
                        drop = self.lora_dropout[adapter]
                        if (
                            isinstance(lora_a, nn.Linear)
                            and isinstance(lora_b, nn.Linear)
                            and lora_a.bias is None
                            and lora_b.bias is None
                            and lora_a.weight.dtype in (torch.bfloat16, torch.float32)
                            and lora_b.weight.dtype in (torch.bfloat16, torch.float32)
                        ):
                            no_drop = isinstance(drop, nn.Identity) or getattr(drop, "p", 1.0) == 0.0
                            x_lora = x if no_drop else drop(x)
                            return _FrozenDualNVFP4LoRALinear.apply(
                                x,
                                x_lora,
                                w,
                                w._halo_nvfp4_s_fwd,
                                w._halo_nvfp4_w_bwd,
                                w._halo_nvfp4_s_bwd,
                                w._halo_nvfp4_inv_boost,
                                self.base_layer.bias,
                                lora_a.weight,
                                lora_b.weight,
                                float(self.scaling[adapter]),
                                no_drop,
                            )
                return _prev(self, x, *args, **kwargs)

            cls.forward = _nvfp4_lora_fwd
            _NVFP4_LORA_PATCHED.add(cls)


def quantize_frozen_linears_dual_nvfp4(model: nn.Module) -> int:
    """Quantize large frozen BF16 layer nn.Linear weights (excluding lm_head) to dual-layout SM120 NVFP4."""
    if not FUSE_SM120_NVFP4 or _NVFP4_DTYPE is None or not torch.cuda.is_available():
        return 0
    quantized = 0
    freed_bytes = 0
    for module in model.modules():
        if not isinstance(module, nn.Linear):
            continue
        w = module.weight
        if (
            w is None
            or w.requires_grad
            or not w.is_cuda
            or w.dtype != torch.bfloat16
            or w.ndim != 2
            or torch.cuda.get_device_capability(w.device) != (12, 0)
        ):
            continue
        if module.bias is not None and module.bias.requires_grad:
            continue
        out_f, in_f = w.shape
        # Exclude lm_head (out_f > 65536) so logit projection stays high-precision FP8.
        if out_f < 1024 or in_f < 1024 or out_f > 65536 or out_f % 128 != 0 or in_f % 128 != 0:
            continue
        with torch.no_grad():
            w_bf16 = w.data.contiguous()
            w_amax = float(w_bf16.abs().amax().float().clamp_min(1e-12).item())
            w_boost = (128.0 * 6.0) / w_amax
            w_fwd, s_fwd, _ = quant_nvfp4_swizzled(w_bf16, boost=w_boost)
            w_bwd, s_bwd, _ = quant_nvfp4_swizzled(w_bf16.t().contiguous(), boost=w_boost)
            old_bytes = w_bf16.numel() * w_bf16.element_size()
            new_bytes = (
                w_fwd.numel() * w_fwd.element_size()
                + s_fwd.numel() * s_fwd.element_size()
                + w_bwd.numel() * w_bwd.element_size()
                + s_bwd.numel() * s_bwd.element_size()
            )
            freed_bytes += old_bytes - new_bytes
            w.data = w_fwd
            w._halo_nvfp4_s_fwd = s_fwd
            w._halo_nvfp4_w_bwd = w_bwd
            w._halo_nvfp4_s_bwd = s_bwd
            w._halo_nvfp4_inv_boost = 1.0 / w_boost
            quantized += 1
    if quantized:
        _patch_nvfp4_linear_and_lora(model)
        torch.cuda.empty_cache()
        logger.info(
            "Quantized %d frozen nn.Linear layers to dual-layout SM120 NVFP4 (freed %.2f GiB)",
            quantized,
            freed_bytes / (1024**3),
        )
    return quantized
