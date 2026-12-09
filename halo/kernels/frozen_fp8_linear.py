"""SM120 FP8 frozen nn.Linear using rowwise/colwise torch._scaled_mm (774 TFLOP/s).

Quantizes frozen BF16 nn.Linear weights (attention q/k/v/o base layers, message gate projections,
lm_head, etc.) once on SM120 into dual-layout FP8 (w_fp8 [N, K] for fwd + w_fp8_t [K, N] for bwd),
keeping total weight VRAM equal to BF16 while running both forward and input-grad backward on
Blackwell FP8 Tensor Cores with zero saved activations.
"""

from __future__ import annotations

import logging
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.env import env_flag
from halo.kernels.grouped_mm_fp8_sm120 import quant_row_fp8

logger = logging.getLogger(__name__)

FUSE_FP8_LINEARS = env_flag("HALO_INKLING_FP8_LINEARS", True)
_FP8_DTYPE = torch.float8_e4m3fn
_FP8_MAX = 448.0
# 1-entry cache so q_proj/k_proj/v_proj/output_gate_proj sharing the same x only quantize x once.
_LAST_QUANT_KEY: tuple[int, tuple[int, ...], tuple[int, ...], int, int] | None = None
_LAST_QUANT_VAL: tuple[torch.Tensor, torch.Tensor] | None = None


def _cached_quant_row_fp8(x_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    global _LAST_QUANT_KEY, _LAST_QUANT_VAL
    key = (
        x_2d.data_ptr(),
        tuple(x_2d.shape),
        tuple(x_2d.stride()),
        x_2d._version,
        torch.cuda.current_stream(x_2d.device).cuda_stream,
    )
    if _LAST_QUANT_KEY == key and _LAST_QUANT_VAL is not None:
        return _LAST_QUANT_VAL
    a_fp8, a_s = quant_row_fp8(x_2d)
    _LAST_QUANT_KEY = key
    _LAST_QUANT_VAL = (a_fp8, a_s)
    return a_fp8, a_s


class _FrozenFP8Linear(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_fp8: torch.Tensor,
        w_fp8_t: torch.Tensor,
        scale_out: torch.Tensor,
        scale_in: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        orig_shape = x.shape
        k_size = orig_shape[-1]
        n_size = w_fp8.shape[0]
        x_2d = x.reshape(-1, k_size)
        m_size = x_2d.shape[0]
        if m_size == 0:
            ctx.save_for_backward(w_fp8_t, scale_in)
            return torch.empty((*orig_shape[:-1], n_size), device=x.device, dtype=x.dtype)
        if m_size % 16 == 0 and x.dtype == torch.bfloat16:
            a_fp8, a_s = _cached_quant_row_fp8(x_2d)
            out_2d = torch._scaled_mm(
                a_fp8,
                w_fp8.t(),
                scale_a=a_s.unsqueeze(1),
                scale_b=scale_out,
                bias=bias,
                out_dtype=torch.bfloat16,
            )
            out = out_2d.reshape(*orig_shape[:-1], n_size)
        else:
            w_bf16 = (w_fp8.to(x.dtype) * scale_out.t().to(x.dtype))
            out = F.linear(x, w_bf16, bias)
        ctx.save_for_backward(w_fp8_t, scale_in)
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        global _LAST_QUANT_KEY, _LAST_QUANT_VAL
        if _LAST_QUANT_VAL is not None:
            _LAST_QUANT_KEY = None
            _LAST_QUANT_VAL = None
        w_fp8_t, scale_in = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None
        orig_shape = grad_output.shape
        n_size = orig_shape[-1]
        k_size = w_fp8_t.shape[0]
        dy_2d = grad_output.reshape(-1, n_size)
        m_size = dy_2d.shape[0]
        if m_size == 0:
            return torch.empty((*orig_shape[:-1], k_size), device=grad_output.device, dtype=grad_output.dtype), None, None, None, None, None
        if m_size % 16 == 0 and grad_output.dtype == torch.bfloat16:
            dy_fp8, dy_s = quant_row_fp8(dy_2d)
            dx_2d = torch._scaled_mm(
                dy_fp8,
                w_fp8_t.t(),
                scale_a=dy_s.unsqueeze(1),
                scale_b=scale_in,
                out_dtype=torch.bfloat16,
            )
            dx = dx_2d.reshape(*orig_shape[:-1], k_size)
        else:
            w_t_bf16 = w_fp8_t.to(grad_output.dtype) * scale_in.t().to(grad_output.dtype)
            dx = F.linear(grad_output, w_t_bf16)
        return dx, None, None, None, None, None


class _FrozenFP8LoRALinear(torch.autograd.Function):
    """Fused SM120 FP8 frozen base linear + LoRA using in-place cuBLAS addmm epilogue.

    Eliminates both forward (base + lora_out) and backward (dx_base + dx_lora) BF16 tensor
    additions and intermediate allocations with zero extra saved activation VRAM.
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_fp8: torch.Tensor,
        w_fp8_t: torch.Tensor,
        scale_out: torch.Tensor,
        scale_in: torch.Tensor,
        bias: torch.Tensor | None,
        lora_a_w: torch.Tensor,
        lora_b_w: torch.Tensor,
        scaling: float,
    ) -> torch.Tensor:
        orig_shape = x.shape
        k_size = orig_shape[-1]
        n_size = w_fp8.shape[0]
        x_2d = x.reshape(-1, k_size)
        a_fp8, a_s = _cached_quant_row_fp8(x_2d)
        out_2d = torch._scaled_mm(
            a_fp8,
            w_fp8.t(),
            scale_a=a_s.unsqueeze(1),
            scale_b=scale_out,
            bias=bias,
            out_dtype=torch.bfloat16,
        )
        lora_a_bf16 = lora_a_w if lora_a_w.dtype == torch.bfloat16 else lora_a_w.to(torch.bfloat16)
        lora_b_bf16 = lora_b_w if lora_b_w.dtype == torch.bfloat16 else lora_b_w.to(torch.bfloat16)
        h_2d = F.linear(x_2d, lora_a_bf16)
        torch.addmm(out_2d, h_2d, lora_b_bf16.t(), beta=1.0, alpha=scaling, out=out_2d)
        ctx.save_for_backward(x_2d, h_2d, w_fp8_t, scale_in, lora_a_bf16, lora_b_bf16)
        ctx.lora_a_dtype = lora_a_w.dtype
        ctx.lora_b_dtype = lora_b_w.dtype
        ctx.scaling = scaling
        ctx.orig_shape = orig_shape
        return out_2d.reshape(*orig_shape[:-1], n_size)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        global _LAST_QUANT_KEY, _LAST_QUANT_VAL
        if _LAST_QUANT_VAL is not None:
            _LAST_QUANT_KEY = None
            _LAST_QUANT_VAL = None
        x_2d, h_2d, w_fp8_t, scale_in, lora_a_bf16, lora_b_bf16 = ctx.saved_tensors
        scaling = ctx.scaling
        orig_shape = ctx.orig_shape
        n_size = grad_output.shape[-1]
        k_size = orig_shape[-1]
        dy_2d = grad_output.reshape(-1, n_size)

        d_lora_b = None
        if ctx.needs_input_grad[7]:
            d_lora_b = torch.mm(dy_2d.t(), h_2d)
            if scaling != 1.0:
                d_lora_b.mul_(scaling)
            if d_lora_b.dtype != ctx.lora_b_dtype:
                d_lora_b = d_lora_b.to(ctx.lora_b_dtype)

        dh_2d = torch.mm(dy_2d, lora_b_bf16)
        if scaling != 1.0:
            dh_2d.mul_(scaling)

        d_lora_a = None
        if ctx.needs_input_grad[6]:
            d_lora_a = torch.mm(dh_2d.t(), x_2d)
            if d_lora_a.dtype != ctx.lora_a_dtype:
                d_lora_a = d_lora_a.to(ctx.lora_a_dtype)

        dx = None
        if ctx.needs_input_grad[0]:
            dy_fp8, dy_s = quant_row_fp8(dy_2d)
            dx_2d = torch._scaled_mm(
                dy_fp8,
                w_fp8_t.t(),
                scale_a=dy_s.unsqueeze(1),
                scale_b=scale_in,
                out_dtype=torch.bfloat16,
            )
            torch.addmm(dx_2d, dh_2d, lora_a_bf16, beta=1.0, alpha=1.0, out=dx_2d)
            dx = dx_2d.reshape(*orig_shape[:-1], k_size)

        return dx, None, None, None, None, None, d_lora_a, d_lora_b, None


class _FrozenBF16LoRALinear(torch.autograd.Function):
    """Fused frozen BF16 base linear + BF16-cast LoRA (eliminates FP32 activation casts & adds)."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_bf16: torch.Tensor,
        bias: torch.Tensor | None,
        lora_a_w: torch.Tensor,
        lora_b_w: torch.Tensor,
        scaling: float,
    ) -> torch.Tensor:
        orig_shape = x.shape
        k_size = orig_shape[-1]
        n_size = w_bf16.shape[0]
        x_2d = x.reshape(-1, k_size)
        out_2d = F.linear(x_2d, w_bf16, bias)
        lora_a_bf16 = lora_a_w if lora_a_w.dtype == torch.bfloat16 else lora_a_w.to(torch.bfloat16)
        lora_b_bf16 = lora_b_w if lora_b_w.dtype == torch.bfloat16 else lora_b_w.to(torch.bfloat16)
        h_2d = F.linear(x_2d, lora_a_bf16)
        torch.addmm(out_2d, h_2d, lora_b_bf16.t(), beta=1.0, alpha=scaling, out=out_2d)
        ctx.save_for_backward(x_2d, h_2d, w_bf16, lora_a_bf16, lora_b_bf16)
        ctx.lora_a_dtype = lora_a_w.dtype
        ctx.lora_b_dtype = lora_b_w.dtype
        ctx.scaling = scaling
        ctx.orig_shape = orig_shape
        return out_2d.reshape(*orig_shape[:-1], n_size)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x_2d, h_2d, w_bf16, lora_a_bf16, lora_b_bf16 = ctx.saved_tensors
        scaling = ctx.scaling
        orig_shape = ctx.orig_shape
        n_size = grad_output.shape[-1]
        k_size = orig_shape[-1]
        dy_2d = grad_output.reshape(-1, n_size)

        d_lora_b = None
        if ctx.needs_input_grad[4]:
            d_lora_b = torch.mm(dy_2d.t(), h_2d)
            if scaling != 1.0:
                d_lora_b.mul_(scaling)
            if d_lora_b.dtype != ctx.lora_b_dtype:
                d_lora_b = d_lora_b.to(ctx.lora_b_dtype)

        dh_2d = torch.mm(dy_2d, lora_b_bf16)
        if scaling != 1.0:
            dh_2d.mul_(scaling)

        d_lora_a = None
        if ctx.needs_input_grad[3]:
            d_lora_a = torch.mm(dh_2d.t(), x_2d)
            if d_lora_a.dtype != ctx.lora_a_dtype:
                d_lora_a = d_lora_a.to(ctx.lora_a_dtype)

        dx = None
        if ctx.needs_input_grad[0]:
            dx_2d = torch.mm(dy_2d, w_bf16)
            torch.addmm(dx_2d, dh_2d, lora_a_bf16, beta=1.0, alpha=1.0, out=dx_2d)
            dx = dx_2d.reshape(*orig_shape[:-1], k_size)

        return dx, None, None, d_lora_a, d_lora_b, None


_ORIG_LINEAR_FORWARD = nn.Linear.forward
_LINEAR_PATCHED = False
_PEFT_LORA_PATCHED: set[type] = set()
# Map data_ptr -> (w_fp8_pad, w_fp8_t, scale_out, scale_in) so .detach() preserves FP8 metadata.
_FP8_WEIGHT_META: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def get_fp8_weight_meta(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    if w is None or w.dtype != _FP8_DTYPE:
        return None
    return _FP8_WEIGHT_META.get(w.data_ptr())


def _patched_linear_forward(self: nn.Linear, input: torch.Tensor) -> torch.Tensor:
    w = self.weight
    if w is not None and w.dtype == _FP8_DTYPE and hasattr(w, "_halo_fp8_w_t"):
        w_eff = getattr(w, "_halo_fp8_w_pad", w)
        out = _FrozenFP8Linear.apply(
            input,
            w_eff,
            w._halo_fp8_w_t,
            w._halo_fp8_scale_out,
            w._halo_fp8_scale_in,
            self.bias if w_eff is w else None,
        )
        if w_eff is not w:
            out = out[..., : w.shape[0]]
            if self.bias is not None:
                out = out + self.bias
        return out
    return _ORIG_LINEAR_FORWARD(self, input)


def quantize_frozen_weight_dual_fp8(
    w: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize a 2D [N, K] BF16 weight into (w_fp8 [N, K], w_fp8_t [K, N], scale_out [1, N], scale_in [1, K])."""
    w_f = w.float()
    scale_out = (w_f.abs().amax(dim=1) / _FP8_MAX).clamp_min(1e-12).contiguous()
    w_fp8 = (w_f / scale_out[:, None]).clamp(-_FP8_MAX, _FP8_MAX).to(_FP8_DTYPE).contiguous()
    scale_in = (w_f.abs().amax(dim=0) / _FP8_MAX).clamp_min(1e-12).contiguous()
    w_fp8_t = (w_f.t() / scale_in[:, None]).clamp(-_FP8_MAX, _FP8_MAX).to(_FP8_DTYPE).contiguous()
    return w_fp8, w_fp8_t, scale_out.view(1, -1), scale_in.view(1, -1)


def _patch_peft_lora_linear_class(cls: type) -> None:
    if cls in _PEFT_LORA_PATCHED:
        return
    orig_forward = cls.forward

    def _patched_lora_forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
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
                and not hasattr(w, "_halo_fp8_w_pad")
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
                    and (isinstance(drop, nn.Identity) or getattr(drop, "p", 1.0) == 0.0)
                ):
                    if (
                        w.dtype == _FP8_DTYPE
                        and hasattr(w, "_halo_fp8_w_t")
                        and (x.numel() // x.shape[-1]) % 16 == 0
                    ):
                        return _FrozenFP8LoRALinear.apply(
                            x,
                            w,
                            w._halo_fp8_w_t,
                            w._halo_fp8_scale_out,
                            w._halo_fp8_scale_in,
                            self.base_layer.bias,
                            lora_a.weight,
                            lora_b.weight,
                            float(self.scaling[adapter]),
                        )
                    if w.dtype == torch.bfloat16 and (self.base_layer.bias is None or not self.base_layer.bias.requires_grad):
                        return _FrozenBF16LoRALinear.apply(
                            x,
                            w,
                            self.base_layer.bias,
                            lora_a.weight,
                            lora_b.weight,
                            float(self.scaling[adapter]),
                        )
        return orig_forward(self, x, *args, **kwargs)

    cls.forward = _patched_lora_forward
    _PEFT_LORA_PATCHED.add(cls)


def quantize_frozen_inkling_linears_fp8(model: nn.Module) -> int:
    """Quantize large frozen BF16 nn.Linear layers (including lm_head) to dual-layout FP8 on SM120."""
    global _LINEAR_PATCHED
    if not FUSE_FP8_LINEARS or not torch.cuda.is_available():
        return 0
    quantized = 0
    for name, module in model.named_modules():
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
        if out_f < 1024 or in_f < 1024 or in_f % 16 != 0:
            continue
        if out_f % 16 != 0:
            if out_f < 16384:
                continue
            pad_n = (16 - (out_f % 16)) % 16
            with torch.no_grad():
                w_padded = F.pad(w.data, (0, 0, 0, pad_n))
                w_fp8_pad, w_fp8_t_pad, scale_out_pad, scale_in = quantize_frozen_weight_dual_fp8(w_padded)
                w.data = w_fp8_pad[:out_f]
                w._halo_fp8_w_pad = w_fp8_pad
                w._halo_fp8_w_t = w_fp8_t_pad
                w._halo_fp8_scale_out = scale_out_pad
                w._halo_fp8_scale_in = scale_in
                _FP8_WEIGHT_META[w.data_ptr()] = (w_fp8_pad, w_fp8_t_pad, scale_out_pad, scale_in)
                quantized += 1
            continue
        with torch.no_grad():
            w_fp8, w_fp8_t, scale_out, scale_in = quantize_frozen_weight_dual_fp8(w.data)
            w.data = w_fp8
            w._halo_fp8_w_t = w_fp8_t
            w._halo_fp8_scale_out = scale_out
            w._halo_fp8_scale_in = scale_in
            _FP8_WEIGHT_META[w.data_ptr()] = (w_fp8, w_fp8_t, scale_out, scale_in)
            quantized += 1
    if quantized:
        if not _LINEAR_PATCHED:
            nn.Linear.forward = _patched_linear_forward
            _LINEAR_PATCHED = True
        for module in model.modules():
            if (
                hasattr(module, "base_layer")
                and hasattr(module, "lora_A")
                and hasattr(module, "lora_B")
                and hasattr(module, "active_adapters")
                and isinstance(module.base_layer, nn.Linear)
            ):
                _patch_peft_lora_linear_class(type(module))
        torch.cuda.empty_cache()
        logger.info(f"Quantized {quantized} frozen nn.Linear layers to dual-layout FP8 on SM120")
    return quantized
