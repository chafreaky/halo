"""Inkling 2's patched forwards, on its classes and on Inkling-2-Mini's copies of them: the router and Mini's message
gates at the run dtype, the compact relative logits ``inkling2_relative_flex`` reads, short convolutions whose taps
stop at the start of each packed document, and the block and message attention residuals as plain matmuls."""

from __future__ import annotations

import functools
import math
import weakref
from contextvars import ContextVar

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.env import env_flag
from halo.kernels.gated_residual import inkling2_message_gate_mix, warm_inkling2_message_gate_mix
from halo.kernels.grouped_mm_fp8_sm120 import quantize_frozen_inkling_experts_fp8
from halo.kernels.inkling2_block_residual import fused_block_attention_residual, fused_message_attention_residual
from halo.kernels.inkling2_flash_rel_attn import FUSE_FLASH_REL_ATTN, LowRankRelativeBias
from halo.kernels.inkling2_l2_clip import fused_l2_clip
from halo.kernels.inkling2_output_gate import (
    FUSE_OUTPUT_GATE,
    inkling2_loop_output_gate,
    warm_inkling2_loop_output_gate,
)
from halo.kernels.inkling_gate_pair import STAGE_GATE_PAIR, fused_norm_pack_pair, pack_gate_pair
from halo.kernels.softcapped_swiglu import SUPPORTED_DTYPES as SWIGLU_DTYPES
from halo.kernels.softcapped_swiglu import SoftcappedSwiGLU, warm_softcapped_swiglu
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.config_access import model_type_matches, text_config
from halo.models.introspection.param_roles import FP32_INTERLAYER_RESIDUAL_ATTR
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.segment_markers import positions_restart
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

_STAGE_GATE_LOGITS = env_flag("HALO_INKLING_GATE_LOGITS", True)

# ``Inkling2TopKRouter``'s renormalization floor.
_TOPK_WEIGHT_NORM_EPS = 1e-20
# Kept for the parity tests: this module is the only one that replaces them.
UPSTREAM_GET_RELATIVE_DISTANCE = inkling2_modeling.get_relative_distance
UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD = inkling2_modeling.Inkling2BlockAttentionResidual.forward
UPSTREAM_LOOP_GET_RELATIVE_DISTANCE = inkling2_loop_modeling.get_relative_distance
UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual.forward
UPSTREAM_LOOP_GATED_OUTPUT_FORWARD = inkling2_loop_modeling.Inkling2LoopGatedOutputProjection.forward
_OUTPUT_GATE_SIGMOID_LUT = "_halo_inkling2_loop_output_gate_sigmoid_lut"

_EXPERT_SOFTCAP_FORWARDS = {
    cls: cls.forward
    for cls in (inkling2_modeling.Inkling2Softcap, inkling2_loop_modeling.Inkling2LoopSoftcap)
    if not hasattr(cls.forward, "__wrapped__")
    and cls.forward.__module__ == cls.__module__
    and cls.forward.__qualname__ == f"{cls.__qualname__}.forward"
}


def _has_module_hooks(module):
    hooks = nn.modules.module
    return (
        module._forward_hooks
        or module._forward_pre_hooks
        or module._backward_hooks
        or module._backward_pre_hooks
        or hooks._global_forward_hooks
        or hooks._global_forward_pre_hooks
        or hooks._global_backward_hooks
        or hooks._global_backward_pre_hooks
    )


def _warm_loop_output_gate(model: nn.Module) -> None:
    projection = inkling2_loop_modeling.Inkling2LoopGatedOutputProjection
    by_device = {}
    for module in model.modules():
        if isinstance(module, projection):
            by_device.setdefault(module.gate_proj.weight.device, []).append(module)
    for device, modules in by_device.items():
        sigmoid_table = warm_inkling2_loop_output_gate(device)
        if sigmoid_table is None:
            continue
        for module in modules:
            if _OUTPUT_GATE_SIGMOID_LUT in module._buffers:
                setattr(module, _OUTPUT_GATE_SIGMOID_LUT, sigmoid_table)
            else:
                module.register_buffer(_OUTPUT_GATE_SIGMOID_LUT, sigmoid_table, persistent=False)


def _loop_gated_output_forward(self, attn_output, hidden_states):
    if (
        not FUSE_OUTPUT_GATE
        or type(self).forward is not _loop_gated_output_forward
        or self._compiled_call_impl is not None
        or _has_module_hooks(self)
    ):
        return UPSTREAM_LOOP_GATED_OUTPUT_FORWARD(self, attn_output, hidden_states)
    gate_logits = self.gate_proj(hidden_states)
    sigmoid_table = getattr(self, _OUTPUT_GATE_SIGMOID_LUT, None)
    return self.linear(inkling2_loop_output_gate(attn_output, gate_logits, sigmoid_table))


def _expert_caps(activation):
    for cap in (activation.gate_softcap, activation.up_softcap):
        original = _EXPERT_SOFTCAP_FORWARDS.get(type(cap))
        if (
            original is None
            or getattr(cap.forward, "__func__", None) is not original
            or cap._compiled_call_impl is not None
            or type(cap.softcap) not in (int, float)
            or cap.softcap == 0
            or _has_module_hooks(cap)
        ):
            return None
    return float(activation.gate_softcap.softcap), float(activation.up_softcap.softcap)


def _expert_activation_forward(upstream):
    @functools.wraps(upstream)
    def forward(self, gate, up):
        if (
            type(gate) is torch.Tensor
            and type(up) is torch.Tensor
            and gate.is_cuda
            and gate.dtype in SWIGLU_DTYPES
            and up.dtype == gate.dtype
            and up.device == gate.device
            and gate.ndim == 2
            and up.shape == gate.shape
            and gate.stride(-1) == up.stride(-1) == 1
            and not torch._C._are_functorch_transforms_active()
            and (caps := _expert_caps(self)) is not None
        ):
            return SoftcappedSwiGLU.apply(gate, up, caps)
        return upstream(self, gate, up)

    return forward


def _warm_expert_activation(model: nn.Module) -> None:
    """Compile on the local CUDA devices of Inkling models carrying a native softcapped expert activation."""
    if not torch.cuda.is_available() or not model_type_matches(getattr(model, "config", None), "inkling2"):
        return
    activation_classes = (
        inkling2_modeling.Inkling2SoftcappedSwiGLU,
        inkling2_loop_modeling.Inkling2LoopSoftcappedSwiGLU,
    )
    for module in model.modules():
        if type(module) in activation_classes and (caps := _expert_caps(module)) is not None:
            for device in {p.device for p in model.parameters() if p.is_cuda}:
                warm_softcapped_swiglu(device, caps)
            return


# Set on the forward's ``position_ids``: per kernel size, the convolution taps that cross a document start, and
# whether a row restarts.
_CROSSING_TAPS_ATTR = "_inkling2_crossing_taps"
_RESTARTS_ATTR = "_inkling2_restarts"
_message_normalizer = ContextVar("inkling2_message_normalizer", default=None)


def _unweighted_rms_norm_forward(upstream):
    @functools.wraps(upstream)
    def forward(self, hidden_states):
        if (
            type(hidden_states) is torch.Tensor
            and hidden_states.is_cuda
            and hidden_states.dtype in (torch.float32, torch.bfloat16, torch.float16)
            and hidden_states.dim() > 0
            and hidden_states.numel()
        ):
            return F.rms_norm(hidden_states, (hidden_states.shape[-1],), weight=None, eps=self.eps)
        return upstream(self, hidden_states)

    return forward


def _warm_unweighted_rms_norm(model: nn.Module) -> None:
    """Load torch's CUDA forward and backward on the devices, widths and dtypes used by the residuals and values."""
    layouts = set()
    norm_classes = (inkling2_modeling.Inkling2UnweightedRMSNorm, inkling2_loop_modeling.Inkling2LoopUnweightedRMSNorm)
    for parent in model.modules():
        norm = getattr(parent, "norm", None)
        if type(norm) not in norm_classes:
            continue
        parameter = next(parent.parameters(), None)
        if parameter is None or not parameter.is_cuda:
            continue
        if hasattr(parent, "head_dim"):
            width, dtype = parent.head_dim, parent.linear.weight.dtype
        else:
            width, dtype = text_config(model.config).hidden_size, torch.float32
        if dtype in (torch.float32, torch.bfloat16, torch.float16):
            layouts.add((parameter.device, dtype, width, norm.eps))
    for device, dtype, width, eps in layouts:
        x = torch.zeros(4, width, device=device, dtype=dtype, requires_grad=True)
        y = F.rms_norm(x, (width,), weight=None, eps=eps)
        torch.autograd.grad(y, x, grad_outputs=torch.ones_like(y))


def _warm_inkling2_message_gate(model: nn.Module) -> None:
    """Compile the fp32 message-gate mix before the measured forward/backward step."""
    if not torch.cuda.is_available() or not model_type_matches(getattr(model, "config", None), "inkling2"):
        return
    devices = {
        parameter.device
        for module in model.modules()
        if isinstance(module, inkling2_loop_modeling.Inkling2LoopMessageGate)
        for parameter in module.parameters()
        if parameter.is_cuda
    }
    for device in devices:
        if STAGE_GATE_PAIR:
            left = torch.zeros((1, 17, 2304), device=device)
            pack_gate_pair(left, left, torch.bfloat16)
        warm_inkling2_message_gate_mix(device)
        if _STAGE_GATE_LOGITS:
            warm_inkling2_message_gate_mix(device, projection_outputs=True)


class _FrozenBF16ToFP32RouterLinear(torch.autograd.Function):
    """Run frozen BF16 router linear on BF16 Tensor Cores (FP32 accum), avoiding FP32 activation copies & SIMT SGEMM."""

    @staticmethod
    def forward(ctx, x_2d: torch.Tensor, w_bf16: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(w_bf16)
        return F.linear(x_2d, w_bf16).float()

    @staticmethod
    def backward(ctx, grad_logits: torch.Tensor):
        (w_bf16,) = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None, None
        return torch.mm(grad_logits.to(w_bf16.dtype), w_bf16), None


def _router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The upstream router matmuls fp32 hidden states against a weight transformers pins to fp32; the toolkit trains
    that weight at the run dtype (FSDP2 takes one dtype per shard group), so it is upcast at use."""
    if (
        hidden_states.is_cuda
        and hidden_states.dtype == torch.bfloat16
        and self.weight.dtype == torch.bfloat16
        and not self.weight.requires_grad
    ):
        logits = _FrozenBF16ToFP32RouterLinear.apply(hidden_states.reshape(-1, self.hidden_dim), self.weight)
    else:
        flat = hidden_states.float().reshape(-1, self.hidden_dim)
        logits = F.linear(flat, self.weight.float())
    scores = self.score_fn(logits)
    indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)
    return logits, weights * self.routed_scaling_factor, indices


def _block_attention_residual_forward(self, block_states, partial_block_states):
    """Each position's queries attend over its block states, as two matmuls and a softmax over the blocks. Under SDPA the
    memory-efficient kernel's backward holds a gradient tile of a whole query block per position, three times this peak
    at Inkling-2-Small's width; upstream's attention interface runs the eager attention for this family, the same two
    matmuls."""
    if env_flag("HALO_INKLING2_BLOCK_RESIDUAL_TRITON", True):
        norm_classes = (
            inkling2_modeling.Inkling2UnweightedRMSNorm,
            inkling2_loop_modeling.Inkling2LoopUnweightedRMSNorm,
        )
        # The pinned loop RMSNorm stores this as ``eps``. Keep the alternate field
        # for the other supported Inkling implementation.
        eps = getattr(self.norm, "eps", None)
        if eps is None:
            eps = getattr(self.norm, "variance_epsilon", None)
        if (
            type(self.norm) in norm_classes
            and type(eps) in (float, int)
            and not _has_module_hooks(self)
            and not _has_module_hooks(self.norm)
        ):
            fused = fused_block_attention_residual(block_states, partial_block_states, self.query, eps)
            if fused is not None:
                return fused.unbind(-2)

    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)
    hidden_size = stacked_states.shape[-1]
    queries = self.query.float().view(-1, hidden_size)
    # [..., blocks, queries], normalized over the blocks
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return (weights.transpose(-1, -2) @ stacked_states).unbind(-2)


def _linear_in_dtype(linear: nn.Module) -> torch.dtype:
    dt = linear.weight.dtype
    return torch.bfloat16 if dt == torch.float8_e4m3fn else dt


def _gate_projection(linear: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    """``linear`` through its own call, which FSDP2's unshard hooks and a PEFT adapter wrap, on input at its weight's
    dtype: fp32 where the run keeps the pin (fp32 masters), the run dtype where it casts it, which upstream's fp32
    input would not meet."""
    return linear(inputs.to(_linear_in_dtype(linear))).float()


def _message_gate_forward(self, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    """Inkling-2-Mini's ``(1 - forget) * hidden + gain * message``. Upstream runs the two gate projections on fp32
    inputs against the weights it pins to fp32, which the run dtype casts."""
    if not (hidden_states.is_cuda and message.is_cuda and hidden_states.dtype == torch.bfloat16 and message.dtype == torch.bfloat16):
        hidden_states, message = hidden_states.float(), message.float()
    gate_input = None
    if STAGE_GATE_PAIR and not _has_module_hooks(self.norm):
        norm_eps = getattr(self.norm, "eps", None)
        if norm_eps is None:
            norm_eps = getattr(self.norm, "variance_epsilon", None)
        norm_weight = getattr(self.norm, "weight", None)
        if (
            type(norm_eps) in (float, int)
            and (norm_weight is None or (isinstance(norm_weight, torch.Tensor) and not norm_weight.requires_grad))
            and type(self.norm)
            in (
                inkling2_loop_modeling.Inkling2LoopUnweightedRMSNorm,
                inkling2_loop_modeling.Inkling2LoopRMSNorm,
            )
        ):
            gate_input = fused_norm_pack_pair(
                hidden_states, message, float(norm_eps), _linear_in_dtype(self.down_proj), weight=norm_weight
            )
    if gate_input is None:
        if STAGE_GATE_PAIR:
            gate_input = pack_gate_pair(
                self.norm(hidden_states), self.norm(message), _linear_in_dtype(self.down_proj)
            )
        else:
            gate_input = torch.cat([self.norm(hidden_states), self.norm(message)], dim=-1).to(
                _linear_in_dtype(self.down_proj)
            )
    gate_hidden_raw = self.down_proj(gate_input)
    if (
        _STAGE_GATE_LOGITS
        and type(gate_hidden_raw) is torch.Tensor
        and gate_hidden_raw.is_cuda
        and not torch.compiler.is_compiling()
        and not torch.is_inference_mode_enabled()
        and not torch._C._are_functorch_transforms_active()
        and not torch._C._len_torch_dispatch_stack()
        and not torch._C._len_torch_function_stack()
        and torch.autograd.forward_ad._current_level < 0
        and torch._C._autograd._top_saved_tensors_default_hooks(False) is None
        and all(
            type(proj) is nn.Linear
            and getattr(proj.forward, "__func__", None) is nn.Linear.forward
            and proj.weight.dtype in (torch.bfloat16, torch.float8_e4m3fn)
            and not _has_module_hooks(proj)
            for proj in (self.forget_gate_proj, self.message_gate_proj)
        )
    ):
        in_dt = _linear_in_dtype(self.forget_gate_proj)
        gate_in = gate_hidden_raw if gate_hidden_raw.dtype == in_dt else gate_hidden_raw.to(in_dt)
        forget_logits = self.forget_gate_proj(gate_in)
        gain_logits = self.message_gate_proj(gate_in)
        return inkling2_message_gate_mix(hidden_states, message, forget_logits, gain_logits, projection_outputs=True)
    gate_hidden_states = gate_hidden_raw.float()
    forget_logits = _gate_projection(self.forget_gate_proj, gate_hidden_states)
    gain_logits = _gate_projection(self.message_gate_proj, gate_hidden_states)
    return inkling2_message_gate_mix(hidden_states, message, forget_logits, gain_logits)


def _has_module_hooks(module: nn.Module) -> bool:
    hooks = nn.modules.module
    return (
        module._forward_hooks
        or module._forward_pre_hooks
        or module._backward_hooks
        or module._backward_pre_hooks
        or hooks._global_forward_hooks
        or hooks._global_forward_pre_hooks
        or hooks._global_backward_hooks
        or hooks._global_backward_pre_hooks
    )


def _normalized_message_states(norm, block_states, partial_block_states, _versions=None):
    out = norm(torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float())
    if block_states.is_cuda and block_states.dtype == torch.bfloat16:
        return out.to(torch.bfloat16)
    return out


def _loop_message_scope(upstream, norm_forward):
    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        if (
            torch.compiler.is_compiling()
            or not self.training
            or not torch.is_grad_enabled()
            or torch.is_inference_mode_enabled()
        ):
            return upstream(self, *args, **kwargs)
        # The previous pass supplies the same tensors to every loop layer. Keep only that pass's last stack.
        normalize = functools.lru_cache(maxsize=1)(_normalized_message_states)
        pending = [] if getattr(self, "gradient_checkpointing", False) else None
        token = _message_normalizer.set((self, norm_forward, normalize, pending))
        try:
            return upstream(self, *args, **kwargs)
        finally:
            if pending is not None:
                pending.clear()
            normalize.cache_clear()
            _message_normalizer.reset(token)

    return forward


def _message_attention_residual_forward(self, block_states, partial_block_states, loop_layer_idx):
    """Inkling-2-Mini's messages: a looped layer's four queries (query, key, value, MLP) attend over the previous
    pass's block states, as :func:`_block_attention_residual_forward`. Upstream hands them to the attention interface,
    which under ``inkling2_relative_flex`` would run the toolkit kernel on a call that has no heads."""
    norm = self.norm
    scope = None if torch.compiler.is_compiling() else _message_normalizer.get()
    owner, norm_forward, normalize, pending = scope or (None, None, None, None)
    if pending is not None:
        pending.clear()
    if (
        owner is not None
        and owner.message_input is self
        and self.training
        and type(norm) is inkling2_loop_modeling.Inkling2LoopUnweightedRMSNorm
        and getattr(norm.forward, "__func__", None) is norm_forward
        and norm._compiled_call_impl is None
        and type(norm.eps) in (float, int)
        and type(block_states) is type(partial_block_states) is torch.Tensor
        and torch.is_grad_enabled()
        and not torch.is_inference(block_states)
        and not torch.is_inference(partial_block_states)
        and not torch._C._are_functorch_transforms_active()
        and not _has_module_hooks(norm)
        and not _has_module_hooks(self)
    ):
        versions = (
            block_states._version,
            partial_block_states._version,
            block_states.requires_grad,
            partial_block_states.requires_grad,
            norm.eps,
        )
        stacked_states = normalize(norm, block_states, partial_block_states, versions)
    else:
        pending = None
        stacked_states = _normalized_message_states(norm, block_states, partial_block_states)
    hidden_size = stacked_states.shape[-1]
    raw_queries = self.query[loop_layer_idx]
    if env_flag("HALO_INKLING2_BLOCK_RESIDUAL_TRITON", True):
        fused = fused_message_attention_residual(stacked_states, raw_queries)
        if fused is not None:
            if (
                pending is not None
                and fused.device.type == "cuda"
                and not torch.is_autocast_enabled("cuda")
            ):
                layer = owner.layers[owner.config.loop_layer_index_start + loop_layer_idx]
                if (
                    getattr(layer, "gradient_checkpointing", False)
                    and getattr(getattr(layer, "_gradient_checkpointing_func", None), "_inkling_message_factors", False)
                    and not _has_module_hooks(layer)
                ):
                    pending[:] = (weakref.ref(fused), fused._version, raw_queries, stacked_states, True)
            return fused
    queries = raw_queries.float()
    # [..., blocks, 4], normalized over the blocks -> [..., 4, hidden]
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    weights = weights.transpose(-1, -2)
    messages = weights @ stacked_states
    if (
        pending is not None
        and messages.device.type in ("cpu", "cuda")
        and not torch.is_autocast_enabled(messages.device.type)
        and (not messages.is_cuda or torch.backends.cuda.matmul.fp32_precision == "ieee")
    ):
        # Only the immediate decoder checkpoint may substitute the factors for this exact, unmodified message.
        layer = owner.layers[owner.config.loop_layer_index_start + loop_layer_idx]
        if (
            getattr(layer, "gradient_checkpointing", False)
            and getattr(getattr(layer, "_gradient_checkpointing_func", None), "_inkling_message_factors", False)
            and not _has_module_hooks(layer)
        ):
            pending[:] = (weakref.ref(messages), messages._version, weights, stacked_states, False)
    return messages


def _checkpoint_message(checkpoint):
    @functools.wraps(checkpoint)
    def run(function, *args, **kwargs):
        scope = None if torch.compiler.is_compiling() else _message_normalizer.get()
        pending = scope[-1] if scope is not None else None
        if not pending:
            return checkpoint(function, *args, **kwargs)
        original, version, factor, states, is_fused_query = pending
        pending.clear()
        if (
            len(args) != 3
            or args[2] is not original()
            or args[2]._version != version
            or args[2]._backward_hooks
            or args[2].retains_grad
        ):
            return checkpoint(function, *args, **kwargs)

        def read_and_run(hidden, blocks, factor_arg, states_arg):
            # The first reentrant pass has the original tensor on the caller's stack. Backward keeps only its factors.
            message = None if torch.is_grad_enabled() else original()
            if message is None:
                message = (
                    fused_message_attention_residual(states_arg, factor_arg)
                    if is_fused_query
                    else factor_arg @ states_arg
                )
            return function(hidden, blocks, message)

        return checkpoint(read_and_run, args[0], args[1], factor, states, **kwargs)

    run._inkling_message_factors = True
    return run


def _enable_message_checkpoints(upstream):
    @functools.wraps(upstream)
    def enable(self, *args, **kwargs):
        result = upstream(self, *args, **kwargs)
        layer_types = (
            inkling2_loop_modeling.Inkling2LoopSlidingLoopDecoderLayer,
            inkling2_loop_modeling.Inkling2LoopFullLoopDecoderLayer,
        )
        for layer in self.modules():
            if type(layer) in layer_types and layer.gradient_checkpointing:
                checkpoint = layer._gradient_checkpointing_func
                if not getattr(checkpoint, "_inkling_message_factors", False):
                    layer._gradient_checkpointing_func = _checkpoint_message(checkpoint)
        return result

    return enable


def _relative_distance_forward(upstream):
    """Without a cache, every layer's distance is ``arange(q)[:, None] - arange(q)[None, :]``, which the model builds
    as two dense int64 ``[q_len, q_len]`` matrices held through the decoder loop (16 GiB at 32,768 tokens) while
    ``inkling2_relative_flex`` reads only their shape. Here it is a zero-stride view of that shape, and the eager bias
    rebuilds the values for its own layer."""

    @functools.wraps(upstream)
    def get_relative_distance(inputs_embeds, cache, is_sliding):
        if cache is not None:
            return upstream(inputs_embeds, cache, is_sliding)
        q_len = inputs_embeds.shape[1]
        return torch.zeros((), dtype=torch.long, device=inputs_embeds.device).expand(q_len, q_len)

    return get_relative_distance


def _relative_position_bias_forward(upstream):
    """Under ``inkling2_relative_flex``, the ``[batch, heads, q_len, rel_extent]`` logits in place of the dense
    ``[batch, heads, q_len, kv_len]`` bias the eager path adds."""

    def forward(self, hidden_states, relative_distance, position_ids):
        # A KV-cache decode step has fewer queries than keys and runs the eager attention.
        q_len, kv_len = relative_distance.shape[-2:]
        if not getattr(self, "emits_compact_logits", False) or q_len != kv_len:
            if relative_distance.stride() == (0, 0):  # get_relative_distance's stand-in for an uncached forward
                positions = torch.arange(q_len, device=relative_distance.device)
                relative_distance = positions[:, None] - positions[None, :]
            return upstream(self, hidden_states, relative_distance, position_ids)
        relative_states = self.linear(hidden_states).view(*hidden_states.shape[:-1], self.num_heads, -1)
        relative_states = self.norm(relative_states, position_ids)
        if (
            FUSE_FLASH_REL_ATTN
            and relative_states.is_cuda
            and relative_states.dtype in (torch.bfloat16, torch.float16)
            and self.proj.dtype == relative_states.dtype
            and not self.proj.requires_grad
            and relative_states.shape[-1] >= 16
            and (relative_states.shape[-1] & (relative_states.shape[-1] - 1)) == 0
            and not torch.compiler.is_compiling()
            and not torch._C._are_functorch_transforms_active()
        ):
            return LowRankRelativeBias(relative_states, self.proj)
        # relative_states: [batch, q_len, num_heads, d_rel] -> [batch, num_heads, q_len, rel_extent]
        return (relative_states @ self.proj).transpose(1, 2)

    return forward


def _decoder_layer_forward(upstream):
    """Sets what the layer's patched modules read for this call: whether the relative logits stay compact, and on each
    short convolution the ``position_ids`` of a full-sequence forward (None under a KV cache). Set per layer call, so
    a gradient-checkpoint recompute, which calls the layer again, sets it too, as does each pass of a looped layer."""

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        attention = self.self_attn
        attention.relative_position_bias.emits_compact_logits = (
            attention.config._attn_implementation == INKLING2_RELATIVE_FLEX
        )
        positions = kwargs.get("position_ids") if kwargs.get("cache") is None else None
        convolutions = (
            attention.k_proj.sconv,
            attention.v_proj.sconv,
            self.post_attention_convolution,
            self.post_mlp_convolution,
        )
        for convolution in convolutions:
            convolution.document_positions = positions
        try:
            return upstream(self, *args, **kwargs)
        finally:
            for convolution in convolutions:
                convolution.document_positions = None

    return forward


def crossing_taps(position_ids: torch.Tensor, kernel_size: int) -> tuple[tuple[int, torch.Tensor], ...]:
    """Per lag, the tokens of a one-row ``position_ids`` whose tap at that lag reaches into the previous document:
    ``position < lag <= token index``. Empty on a row holding one document."""
    cache = getattr(position_ids, _CROSSING_TAPS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _CROSSING_TAPS_ATTR, cache)
    if kernel_size not in cache:
        positions = position_ids[0]
        index = torch.arange(positions.shape[0], device=positions.device)
        taps = []
        for lag in range(1, kernel_size):
            tokens = torch.nonzero((positions < lag) & (index >= lag)).squeeze(-1)
            if tokens.numel():
                taps.append((lag, tokens))
        cache[kernel_size] = tuple(taps)
    return cache[kernel_size]


def _has_restart(position_ids: torch.Tensor) -> bool:
    restarts = getattr(position_ids, _RESTARTS_ATTR, None)
    if restarts is None:
        restarts = positions_restart(position_ids)
        setattr(position_ids, _RESTARTS_ATTR, restarts)
    return restarts


def _layer_crossing_taps(convolution, hidden_states: torch.Tensor) -> tuple[tuple[int, torch.Tensor], ...]:
    positions = getattr(convolution, "document_positions", None)
    if positions is None or positions.dim() != 2:
        return ()
    if positions.shape[0] != 1:
        if _has_restart(positions):
            raise ValueError(
                f"position_ids of shape {tuple(positions.shape)} restart inside a row: the short convolutions stop "
                "their taps at document starts on one [1, N] row only; packed documents run as one [1, N] row."
            )
        return ()
    taps = crossing_taps(positions, convolution.conv_kernel_size)
    if taps and hidden_states.shape[0] != 1:
        raise ValueError(
            f"A batch of {hidden_states.shape[0]} rows shares one position_ids row that restarts; packed documents "
            "run as one [1, N] row."
        )
    return taps


def _short_convolution_forward(upstream):
    """On a packed row, the upstream convolution less the taps that reach into the previous document; a row holding
    one document runs the upstream forward."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        from halo.kernels.inkling2_short_conv import FUSE_SHORT_CONV, fused_short_conv  # noqa: PLC0415

        positions = getattr(self, "document_positions", None) if cache is None else None
        if (
            FUSE_SHORT_CONV
            and cache is None
            and (conv_mask is None or (conv_mask.is_cuda and conv_mask.ndim == 2 and conv_mask.shape == hidden_states.shape[:2]))
            and hidden_states.is_cuda
            and hidden_states.ndim == 3
            and not self.conv1d.weight.requires_grad
            and (self.conv1d.bias is None or not self.conv1d.bias.requires_grad)
            and not torch._C._are_functorch_transforms_active()
        ):
            pos = (
                positions
                if (
                    positions is not None
                    and positions.is_cuda
                    and positions.ndim == 2
                    and positions.shape[:2] == hidden_states.shape[:2]
                )
                else None
            )
            return fused_short_conv(hidden_states, self.conv1d.weight.squeeze(1), self.conv1d.bias, pos, conv_mask)
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        input_dtype = hidden_states.dtype
        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        weight = self.conv1d.weight.squeeze(1)
        out = inkling2_modeling.causal_conv1d_fn(context, weight, self.conv1d.bias)
        # Output t sums weight[:, K - 1 - lag] * x[t - lag]; remove the terms whose source token is another document's.
        for lag, tokens in taps:
            leaked = weight[:, self.conv_kernel_size - 1 - lag, None] * context[0][:, tokens - lag]
            out = out.index_add(-1, tokens, -leaked.to(out.dtype).unsqueeze(0))
        out = (out.transpose(1, 2) + residual) / math.sqrt(self.conv_kernel_size + 1)
        return out.to(input_dtype)

    return forward


def _dynamic_short_convolution_forward(upstream):
    """On a packed row, the upstream convolution with each tap's weight zeroed where it reaches into the previous
    document; a row holding one document runs the upstream forward."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        from halo.kernels.inkling2_short_conv import FUSE_SHORT_CONV, fused_dynamic_short_conv  # noqa: PLC0415

        positions = getattr(self, "document_positions", None) if cache is None else None
        if (
            FUSE_SHORT_CONV
            and cache is None
            and (conv_mask is None or (conv_mask.is_cuda and conv_mask.ndim == 2 and conv_mask.shape == hidden_states.shape[:2]))
            and hidden_states.is_cuda
            and hidden_states.ndim == 3
            and not self.static_weight.requires_grad
            and not torch._C._are_functorch_transforms_active()
        ):
            pos = (
                positions
                if (
                    positions is not None
                    and positions.is_cuda
                    and positions.ndim == 2
                    and positions.shape[:2] == hidden_states.shape[:2]
                )
                else None
            )
            batch_size, seq_len, _ = hidden_states.shape
            dynamic_weights = self.weight_proj(dynamic_input).view(
                batch_size, seq_len, self.num_heads, self.conv_kernel_size
            )
            return fused_dynamic_short_conv(hidden_states, dynamic_weights, self.static_weight, pos, conv_mask)
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        kernel_size = self.conv_kernel_size
        input_dtype = hidden_states.dtype
        batch_size, seq_len, hidden_size = hidden_states.shape
        dynamic_weights = self.weight_proj(dynamic_input).float()
        dynamic_weights = dynamic_weights.view(batch_size, seq_len, self.num_heads, 1, kernel_size)
        weights = self.static_weight.float().T.view(self.num_heads, -1, kernel_size) + dynamic_weights
        # The tap at lag l reads the token l back, which is in this token's document only while l <= its position.
        positions = self.document_positions[0]
        reach = positions[:, None] >= torch.arange(kernel_size, device=positions.device)
        weights = weights * reach[None, :, None, None, :]

        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        context = F.pad(context, (kernel_size - 1, 0))
        windows = context.unfold(-1, kernel_size, 1).flip(-1).transpose(1, 2)
        windows = windows.reshape(batch_size, seq_len, self.num_heads, -1, kernel_size)
        out = (windows * weights).sum(-1).reshape(batch_size, seq_len, hidden_size)
        return ((out + residual) / math.sqrt(2 * kernel_size + 1)).to(input_dtype)

    return forward


_CONVOLUTION_PARAMETERS = ("self", "hidden_states", "dynamic_input", "cache", "conv_mask", "cache_offset", "kwargs")


def _clip_forward(owner, upstream, scaled: bool):
    @functools.wraps(upstream)
    def forward(self, hidden_states, *args, **kwargs):
        x = hidden_states
        scale = self.scale if scaled else None
        if (
            torch.compiler.is_compiling()
            or type(self) is not owner
            or type(x) is not torch.Tensor
            or not x.is_cuda
            or x.dtype != torch.bfloat16
            or x.ndim != 4
            or not x.is_contiguous()
            or x.numel() == 0
            or x.shape[-1] not in (16, 128)
            or type(self.threshold) not in (float, int)
            or torch._C._are_functorch_transforms_active()
            or torch.autograd.forward_ad._current_level >= 0
            or torch.jit.is_tracing()
            or _has_module_hooks(self)
            or (scaled and (len(args) > 1 or (args and kwargs) or set(kwargs) - {"position_ids"}))
            or (not scaled and (args or kwargs))
            or (
                scaled
                and (
                    type(scale) is not nn.Parameter
                    or scale.requires_grad
                    or scale.device != x.device
                    or scale.dtype not in (torch.bfloat16, torch.float32)
                    or scale.shape != x.shape[-2:]
                    or not scale.is_contiguous()
                )
            )
        ):
            return upstream(self, hidden_states, *args, **kwargs)
        return fused_l2_clip(x, scale, self.threshold)

    return forward


def _patch_module(modeling, prefix: str, decoder_layers: tuple[str, ...]) -> None:
    """One modeling module's copies of the Inkling 2 classes, ``prefix`` naming them (``Inkling2``, ``Inkling2Loop``)."""

    def cls(name: str):
        return getattr(modeling, f"{prefix}{name}")

    router = cls("TopKRouter")
    if router.forward is _router_forward:
        return
    upstream = {
        "relative_distance": modeling.get_relative_distance,
        "relative_position_bias": cls("RelativePositionBias").forward,
        "short_convolution": cls("ShortConvolution").forward,
        "dynamic_short_convolution": cls("DynamicShortConvolution").forward,
    }
    verify_upstream_parameters(router.forward, ("self", "hidden_states"), "_router_forward")
    verify_upstream_parameters(
        upstream["relative_distance"], ("inputs_embeds", "cache", "is_sliding"), "_relative_distance_forward"
    )
    verify_upstream_parameters(
        upstream["relative_position_bias"],
        ("self", "hidden_states", "relative_distance", "position_ids"),
        "_relative_position_bias_forward",
    )
    verify_upstream_parameters(upstream["short_convolution"], _CONVOLUTION_PARAMETERS, "_short_convolution_forward")
    verify_upstream_parameters(
        upstream["dynamic_short_convolution"], _CONVOLUTION_PARAMETERS, "_dynamic_short_convolution_forward"
    )
    verify_upstream_parameters(
        cls("BlockAttentionResidual").forward,
        ("self", "block_states", "partial_block_states"),
        "_block_attention_residual_forward",
    )
    activation = cls("SoftcappedSwiGLU")
    verify_upstream_parameters(activation.forward, ("self", "gate", "up"), "_expert_activation_forward")
    patch_layer_forward(activation, _expert_activation_forward(activation.forward))
    unweighted_norm = cls("UnweightedRMSNorm")
    verify_upstream_parameters(unweighted_norm.forward, ("self", "hidden_states"), "_unweighted_rms_norm_forward")
    patch_layer_forward(unweighted_norm, _unweighted_rms_norm_forward(unweighted_norm.forward))
    if prefix == "Inkling2Loop" and env_flag("HALO_INKLING_L2_CLIP", True):
        for name, scaled in (("L2Clip", False), ("ScaledL2Clip", True)):
            owner = cls(name)
            original = owner.forward
            if original.__module__ == owner.__module__ and original.__qualname__ == f"{owner.__qualname__}.forward":
                params = ("self", "hidden_states", "position_ids") if scaled else ("self", "hidden_states")
                verify_upstream_parameters(original, params, "_clip_forward")
                patch_layer_forward(owner, _clip_forward(owner, original, scaled))
    patch_layer_forward(router, _router_forward)
    modeling.get_relative_distance = _relative_distance_forward(upstream["relative_distance"])
    patch_layer_forward(cls("BlockAttentionResidual"), _block_attention_residual_forward)
    patch_layer_forward(
        cls("RelativePositionBias"), _relative_position_bias_forward(upstream["relative_position_bias"])
    )
    patch_layer_forward(cls("ShortConvolution"), _short_convolution_forward(upstream["short_convolution"]))
    patch_layer_forward(
        cls("DynamicShortConvolution"), _dynamic_short_convolution_forward(upstream["dynamic_short_convolution"])
    )
    for name in decoder_layers:
        layer = cls(name)
        patch_layer_forward(layer, _decoder_layer_forward(layer.forward))


def apply_inkling2_patches() -> None:
    """Inkling 2's and Inkling-2-Mini's modules, each patched once."""
    from halo.kernels.inkling2_flash_rel_attn_cuda import start_flash_rel_cuda_precompile  # noqa: PLC0415

    start_flash_rel_cuda_precompile()
    register_kernel_warmup(quantize_frozen_inkling_experts_fp8)
    register_kernel_warmup(_warm_expert_activation)
    register_kernel_warmup(_warm_unweighted_rms_norm)
    register_kernel_warmup(_warm_inkling2_message_gate)
    if FUSE_OUTPUT_GATE:
        register_kernel_warmup(_warm_loop_output_gate)
    output_projection = inkling2_loop_modeling.Inkling2LoopGatedOutputProjection
    if output_projection.forward is not _loop_gated_output_forward:
        verify_upstream_parameters(
            output_projection.forward,
            ("self", "attn_output", "hidden_states"),
            "_loop_gated_output_forward",
        )
        patch_layer_forward(output_projection, _loop_gated_output_forward)
    _patch_module(inkling2_modeling, "Inkling2", ("SlidingDecoderLayer", "FullDecoderLayer"))
    message_residual = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual
    message_gate = inkling2_loop_modeling.Inkling2LoopMessageGate
    if message_residual.forward is not _message_attention_residual_forward:
        verify_upstream_parameters(
            message_residual.forward,
            ("self", "block_states", "partial_block_states", "loop_layer_idx"),
            "_message_attention_residual_forward",
        )
        verify_upstream_parameters(message_gate.forward, ("self", "hidden_states", "message"), "_message_gate_forward")
    _patch_module(
        inkling2_loop_modeling,
        "Inkling2Loop",
        ("SlidingDecoderLayer", "FullDecoderLayer", "SlidingLoopDecoderLayer", "FullLoopDecoderLayer"),
    )
    if message_residual.forward is not _message_attention_residual_forward:
        patch_layer_forward(message_residual, _message_attention_residual_forward)
        patch_layer_forward(message_gate, _message_gate_forward)
        pretrained = inkling2_loop_modeling.Inkling2LoopPreTrainedModel
        pretrained._set_gradient_checkpointing = _enable_message_checkpoints(pretrained._set_gradient_checkpointing)
        text_model = inkling2_loop_modeling.Inkling2LoopTextModel
        patch_layer_forward(
            text_model,
            _loop_message_scope(text_model.forward, inkling2_loop_modeling.Inkling2LoopUnweightedRMSNorm.forward),
        )
    # A later pass hands each looped layer its messages as an fp32 positional input, which one process keeps fp32. The
    # FSDP2 wrap's forward-input cast would round them to the run dtype at every looped layer, so it is left off.
    for name in ("SlidingLoopDecoderLayer", "FullLoopDecoderLayer"):
        setattr(getattr(inkling2_loop_modeling, f"Inkling2Loop{name}"), FP32_INTERLAYER_RESIDUAL_ATTR, True)
