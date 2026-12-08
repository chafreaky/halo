"""Pack the two FP32 normalized gate inputs into the down projection's BF16 input in one pass."""

import torch
import triton
import triton.language as tl

from halo.env import env_flag

STAGE_GATE_PAIR = env_flag("HALO_INKLING_GATE_PAIR")


@triton.jit
def _pack_pair_kernel(Left, Right, Out, N, Width, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = i < N
    dst = i + (i // Width) * Width
    tl.store(Out + dst, tl.load(Left + i, mask, other=0.0), mask)
    tl.store(Out + dst + Width, tl.load(Right + i, mask, other=0.0), mask)


class _PackPair(torch.autograd.Function):
    @staticmethod
    def forward(ctx, left, right):
        ctx.width = left.shape[-1]
        out = left.new_empty((*left.shape[:-1], 2 * ctx.width), dtype=torch.bfloat16)
        with torch.cuda.device(left.device):
            _pack_pair_kernel[(triton.cdiv(left.numel(), 256),)](left, right, out, left.numel(), ctx.width, BLOCK=256)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        return grad_out.float().split(ctx.width, dim=-1)


def pack_gate_pair(left, right, dtype):
    if (
        not STAGE_GATE_PAIR
        or torch.compiler.is_compiling()
        or type(left) is not torch.Tensor
        or type(right) is not torch.Tensor
        or not left.is_cuda
        or left.device != right.device
        or left.dtype != torch.float32
        or right.dtype != torch.float32
        or dtype != torch.bfloat16
        or left.ndim != 3
        or not left.numel()
        or left.shape != right.shape
        or not left.is_contiguous()
        or not right.is_contiguous()
        or torch.is_inference_mode_enabled()
        or torch.jit.is_tracing()
        or torch._C._are_functorch_transforms_active()
        or torch.autograd.forward_ad._current_level >= 0
        or torch._C._len_torch_dispatch_stack()
        or torch._C._len_torch_function_stack()
    ):
        return torch.cat([left, right], dim=-1).to(dtype)
    return _PackPair.apply(left, right)
