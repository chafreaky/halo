"""Budgeted, per-invocation retention inside Inkling's existing reentrant decoder checkpoints."""

from __future__ import annotations

import functools
import logging
import sys
import weakref

import torch
from peft.tuners.lora.layer import Linear as LoraLinear
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers import TrainerCallback
from transformers.models.inkling2_loop import modeling_inkling2_loop as inkling

from halo.distributed.expert_parallel.families.inkling2 import EPInkling2LoopMoELayer
from halo.models.gradient_checkpointing_plan import DENSE_BUDGET_FRACTION

logger = logging.getLogger(__name__)

_LAYER_TYPES = (
    inkling.Inkling2LoopFullDecoderLayer,
    inkling.Inkling2LoopSlidingDecoderLayer,
    inkling.Inkling2LoopFullLoopDecoderLayer,
    inkling.Inkling2LoopSlidingLoopDecoderLayer,
)
_SUPPORTED_MODULE_TYPES = frozenset(
    (
        nn.Linear,
        nn.Conv1d,
        nn.Identity,
        nn.Sigmoid,
        nn.Dropout,
        nn.ModuleDict,
        nn.ParameterDict,
        EPInkling2LoopMoELayer,
        LoraLinear,
    )
)
_TENSOR_TYPES = (torch.Tensor, nn.Parameter, nn.Buffer)
_HOOKS = ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks")


def _plain_checkpoint(function):
    while hasattr(function, "__wrapped__"):
        code = getattr(function, "__code__", None)
        if code is None or code.co_qualname not in (
            "scoped_checkpoint_func.<locals>.scoped",
            "_checkpoint_message.<locals>.run",
        ):
            return False
        function = function.__wrapped__
    return (
        isinstance(function, functools.partial)
        and function.func is checkpoint
        and not function.args
        and function.keywords == {"use_reentrant": True}
    )


def _observed():
    return (
        torch.compiler.is_compiling()
        or torch.is_inference_mode_enabled()
        or torch.is_anomaly_enabled()
        or torch.autograd._profiler_enabled()
        or torch._C._are_functorch_transforms_active()
        or torch._C._len_torch_dispatch_stack()
        or torch._C._len_torch_function_stack()
        or torch._C._autograd._top_saved_tensors_default_hooks(False) is not None
        or sys.gettrace() is not None
        or sys.getprofile() is not None
        or any(getattr(nn.modules.module, "_global" + hook) for hook in _HOOKS)
    )


def _layer_state(layer):
    """The mutable state that affects a supported decoder's differentiated forward, or None."""
    expert = layer.mlp
    if (
        not layer.training
        or "modules" in vars(layer)
        or type(layer).modules is not nn.Module.modules
        or type(expert) is not EPInkling2LoopMoELayer
        or expert.ep_size != 1
        or expert.expert_tp_size != 1
        or not expert._use_grouped_mm
        or not expert._expert_kernels_warmed
        or expert.has_frozen_banks
        or expert._expert_lora_attrs
        or expert._forced_topk_indices is not None
        or expert._capture_routing
        or expert._perf is not torch.profiler.record_function
        or getattr(expert, "balancing_biases", None) is not None
        or getattr(layer.self_attn.config, "output_router_logits", False)
        or layer.self_attn.config._attn_implementation != "inkling2_relative_flex"
        or torch.get_float32_matmul_precision() != "highest"
        or _observed()
    ):
        return None
    state = []
    seen = set()
    stack = [layer]
    while stack:
        m = stack.pop()
        if m is None or m in seen:
            continue
        seen.add(m)
        cls = type(m)
        if cls not in _SUPPORTED_MODULE_TYPES and getattr(inkling, cls.__name__, None) is not cls:
            return None
        if (
            "forward" in vars(m)
            or "named_modules" in vars(m)
            or cls.named_modules is not nn.Module.named_modules
            or m._compiled_call_impl is not None
            or m._forward_hooks
            or m._forward_pre_hooks
            or m._backward_hooks
            or m._backward_pre_hooks
        ):
            return None
        if (cls is nn.Dropout and m.p) or not m.training:
            return None
        if cls is LoraLinear:
            if m.merged or m.disable_adapters or m.lora_variant:
                return None
            state.append(tuple((name, m.scaling[name]) for name in m.active_adapters))
        if m._modules:
            stack.extend(reversed(m._modules.values()))
        state.append((id(m), cls.forward))
        if not m._parameters and not m._buffers:
            continue
        for t in (*m._parameters.values(), *m._buffers.values()):
            if t is None:
                continue
            if (
                type(t) not in _TENSOR_TYPES
                or not t.is_cuda
                or t._backward_hooks
                or getattr(t, "_post_accumulate_grad_hooks", None)
            ):
                return None
            state.append((id(t), t._version, t.requires_grad))
    return state


def _signature(layer, function, inputs):
    if not isinstance(function, functools.partial) or len(function.args) != 1 or function.args[0] is not layer:
        return None
    kwargs = function.keywords
    if (
        kwargs.get("cache") is not None
        or any(
            kwargs.get(key) is not None and kwargs[key] is not False
            for key in ("use_cache", "output_attentions", "output_hidden_states", "output_router_logits")
        )
        or kwargs.keys()
        - {
            "attention_mask",
            "relative_distance",
            "conv_mask",
            "cache",
            "cache_offset",
            "position_ids",
            "use_cache",
            "output_attentions",
            "output_hidden_states",
            "output_router_logits",
            "num_items_in_batch",
            "return_dict",
        }
    ):
        return None
    if len(inputs) not in (2, 3) or type(inputs[0]) is not torch.Tensor or inputs[0].dtype != torch.bfloat16:
        return None
    parts = []
    for t in (*inputs, *kwargs.values()):
        if t is None or type(t) in (int, bool):
            parts.append(t)
            continue
        if type(t) is not torch.Tensor or not t.is_cuda or t.layout != torch.strided or torch.is_inference(t):
            return None
        if t.device != inputs[0].device or t._backward_hooks or t.retains_grad:
            return None
        parts.append((t.shape, t.stride(), t.dtype, t.requires_grad))
    return id(layer), tuple(kwargs), tuple(parts), torch.is_autocast_enabled("cuda"), torch.get_autocast_dtype("cuda")


class _RetainedLayer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tape, *inputs):
        ctx.tape = tape
        ctx.save_for_backward(*inputs)
        return tape[0].detach()

    @staticmethod
    def backward(ctx, grad):
        # Fetching the saved inputs performs the ordinary autograd version checks.
        _ = ctx.saved_tensors
        output, leaves = ctx.tape
        torch.autograd.backward(output, grad)
        return (None, *(t.grad for t in leaves))


class _Frame:
    def __init__(self):
        self.tape = None
        self.sample = None
        self.state = None
        self.reused = False


def _measured_body(function, frame, state, observe, retain, release):
    calls = 0

    def run(*args):
        nonlocal calls
        calls += 1
        if calls == 1 and not torch.is_grad_enabled():
            current = state() if retain else None
            if current is not None:
                leaves = tuple(t.detach().requires_grad_(t.requires_grad) for t in args)
                try:
                    with torch.enable_grad():
                        output = function(*leaves)
                except torch.OutOfMemoryError:
                    release()
                else:
                    frame.tape = output, leaves
                    frame.state = current
                    return output.detach()
        if calls == 2 and torch.is_grad_enabled() and frame.tape is not None:
            tape, frame.tape = frame.tape, None
            if frame.state == state():
                frame.reused = True
                return _RetainedLayer.apply(tape, *args)
        return observe(function, calls, args)

    return run


class InklingRetainedLayersCallback(TrainerCallback):
    """One epoch's checkpoint measurement, verification and retention on a single GPU."""

    def __init__(self, *, reset_peaks=False):
        self.reset_peaks = reset_peaks
        self.wrapped = []
        self.frames = []
        self.model_layers = []
        self.active = False
        self.step_token = None
        self.phase = "measure"
        self.measured = []
        self.verified = set()
        self.baseline = None
        self.epoch_steps = 0
        self.last_count = None
        self.budget_cap = None
        self.release_cache = False

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        if (
            args.world_size != 1
            or not torch.cuda.is_available()
            or torch.cuda.get_device_capability() != (12, 0)
            or args.gradient_accumulation_steps != 1
            or args.auto_find_batch_size
            or args.torch_compile
            or args.gradient_checkpointing_kwargs != {"use_reentrant": True}
            or any(hasattr(m, "_hf_hook") for m in model.modules())
            or any(
                len(set(mapping.values())) != 1
                for m in model.modules()
                if (mapping := getattr(m, "hf_device_map", None))
            )
        ):
            return
        self.model_layers = [weakref.ref(m) for m in model.modules() if type(m) in _LAYER_TYPES]
        if self.model_layers:
            from halo.kernels.frozen_fp8_linear import quantize_frozen_inkling_linears_fp8  # noqa: PLC0415
            from halo.kernels.grouped_mm_fp8_sm120 import quantize_frozen_inkling_experts_fp8  # noqa: PLC0415

            quantize_frozen_inkling_experts_fp8(model)
            quantize_frozen_inkling_linears_fp8(model)
            logger.info("Inkling reentrant tape found %d decoder layers", len(self.model_layers))

    def on_epoch_begin(self, args, state, control, **kwargs):
        self.phase, self.baseline, self.epoch_steps = "measure", None, 0
        self.measured.clear()
        self.verified.clear()
        self.last_count = None
        self.budget_cap = None
        self.release_cache = False

    def on_step_begin(self, args, state, control, **kwargs):
        self.close()
        self.epoch_steps += 1
        # The first step allocates Adam's moments and warms lazy kernels.
        if not self.model_layers or self.epoch_steps == 1 or _observed():
            return
        self.calls, self.costs, self.results = [], {}, {}
        self.admitted = set()
        if self.release_cache or self.phase == "measure":
            # Release unused cached segments before measuring baseline or after a backoff.
            torch.cuda.empty_cache()
            self.release_cache = False
        free, total = torch.cuda.mem_get_info()
        self.limit = int(total * 0.945) - max(0, total - free - torch.cuda.memory_reserved())
        if self.baseline is not None:
            peak, reserved = self.baseline
            available = max(0, self.limit - peak)
            if self.budget_cap is not None:
                available = min(available, self.budget_cap)
            for index, (_, cost) in sorted(enumerate(self.measured), key=lambda item: item[1][1]):
                if cost <= 0 or cost > available or (self.phase == "retain" and index not in self.verified):
                    continue
                self.admitted.add(index)
                available -= cost
        self.active = True
        self.step_token = object()
        for ref in self.model_layers:
            layer = ref()
            checkpoint_fn = getattr(layer, "_gradient_checkpointing_func", None)
            if layer is None or not layer.gradient_checkpointing or not _plain_checkpoint(checkpoint_fn):
                logger.info("Inkling reentrant tape left an overridden or disabled checkpoint unchanged")
                self.close()
                return
            wrapped = self._wrap(ref, checkpoint_fn)
            self.wrapped.append((ref, checkpoint_fn, wrapped))
            layer._gradient_checkpointing_func = wrapped
        if self.reset_peaks:
            torch.cuda.reset_peak_memory_stats()

    def _wrap(self, ref, original):
        @functools.wraps(original)
        def checkpoint_fn(function, *inputs, **kwargs):
            layer = ref()
            if not self.active or kwargs or layer is None:
                return original(function, *inputs, **kwargs)
            if self.phase == "retain":
                index = len(self.calls)
                self.calls.append(None)
                if index in self.admitted:
                    return function(*inputs)
                return original(function, *inputs, **kwargs)
            signature = _signature(layer, function, inputs)
            index = len(self.calls)
            self.calls.append(signature)
            if signature is None:
                logger.info(
                    "Inkling reentrant tape skipped an unsupported %s call (tensor dtypes %s, kwargs %s)",
                    type(layer).__name__,
                    [getattr(t, "dtype", None) for t in inputs],
                    tuple(getattr(function, "keywords", {})),
                )
                self._invalidate()
                return original(function, *inputs, **kwargs)
            if self.phase != "measure" and (index >= len(self.measured) or signature != self.measured[index][0]):
                self._invalidate()
                return original(function, *inputs, **kwargs)
            if self.phase != "measure" and index not in self.admitted:
                return original(function, *inputs, **kwargs)
            if self.phase != "measure" and torch.cuda.memory_reserved() > self.limit:
                self._back_off()
                return original(function, *inputs, **kwargs)
            # Retained calls snapshot the layer immediately before recording the tape.
            if self.phase != "retain" and _layer_state(layer) is None:
                self.costs[index] = 0
                return original(function, *inputs, **kwargs)
            frame = _Frame()
            token = self.step_token
            self.frames.append(frame)

            def observe(fn, call, args):
                verifying = self.step_token is token and self.phase == "verify" and index in self.admitted
                before = (
                    torch.cuda.memory_allocated()
                    if self.step_token is token and self.phase == "measure" and call == 2
                    else None
                )
                out = fn(*args)
                if before is not None:
                    self.costs[index] = max(0, torch.cuda.memory_allocated() - before)
                if verifying:
                    if call == 1:
                        try:
                            frame.sample = out.detach().clone()
                        except torch.OutOfMemoryError:
                            self._back_off()
                    elif (
                        call == 2
                        and frame.sample is not None
                        and out.shape == frame.sample.shape
                        and out.dtype == frame.sample.dtype
                    ):
                        try:
                            self.results[index] = (
                                out.detach().contiguous().view(torch.uint8)
                                == frame.sample.contiguous().view(torch.uint8)
                            ).all()
                        except torch.OutOfMemoryError:
                            self._back_off()
                        frame.sample = None
                return out

            def layer_state():
                if self.step_token is not token or (snapshot := _layer_state(layer)) is None:
                    return None
                return snapshot, tuple(t._version for t in function.keywords.values() if isinstance(t, torch.Tensor))

            return original(
                _measured_body(function, frame, layer_state, observe, self.phase == "retain", self._back_off),
                *inputs,
            )

        return checkpoint_fn

    def _back_off(self):
        # All retained forwards still own their ordinary reentrant checkpoint. Dropping a tape
        # therefore returns that call to normal replay during this same backward pass.
        attempted = sum(self.measured[i][1] for i in self.admitted)
        self.budget_cap = attempted * 3 // 4
        self.release_cache = True
        self.close()
        logger.info("Inkling reentrant tape reduced its added activation budget to %.2f GiB", self.budget_cap / 2**30)

    def _invalidate(self):
        self.budget_cap = None
        self.close()
        self.phase, self.baseline = "measure", None
        self.measured.clear()
        self.verified.clear()

    def close(self):
        """Restore only callbacks this instance installed and release any retained tape."""
        self.active = False
        self.step_token = None
        for frame in self.frames:
            frame.sample = frame.tape = frame.state = None
        self.frames.clear()
        for ref, original, wrapped in self.wrapped:
            layer = ref()
            if layer is not None and layer._gradient_checkpointing_func is wrapped:
                layer._gradient_checkpointing_func = original
        self.wrapped.clear()

    def on_step_end(self, args, state, control, **kwargs):
        if not self.active:
            return
        try:
            if self.phase == "measure":
                if self.calls and len(self.calls) == len(self.costs):
                    self.measured = [(sig, self.costs[i]) for i, sig in enumerate(self.calls)]
                    self.baseline = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
                    self.phase = "verify"
                    logger.info(
                        "Inkling reentrant tape measured %d eligible calls of %d at %.2f GiB peak reserved",
                        sum(v > 0 for v in self.costs.values()),
                        len(self.calls),
                        self.baseline[1] / 2**30,
                    )
            elif len(self.calls) != len(self.measured):
                self._invalidate()
            elif self.admitted and torch.cuda.max_memory_allocated() > self.limit:
                self._back_off()
            elif self.phase == "verify" and self.results:
                keys = list(self.results)
                flags = torch.stack([self.results[k] for k in keys]).tolist()
                self.verified = {k for k, match in zip(keys, flags, strict=True) if match}
                self.phase = "retain"
                logger.info(
                    "Inkling reentrant tape verified %d of %d budgeted calls", len(self.verified), len(self.admitted)
                )
                if len(self.verified) == len(self.measured) and len(self.measured) > 0:
                    for ref in self.model_layers:
                        layer = ref()
                        if layer is not None:
                            layer.gradient_checkpointing = False
                    self.model_layers.clear()
                    logger.info(
                        "Inkling reentrant tape disabled gradient checkpointing directly (all %d calls fit)",
                        len(self.verified),
                    )
            elif self.phase == "retain":
                reused = len(self.admitted)
                if reused != self.last_count:
                    logger.info(
                        "Inkling reentrant tape reused %d of %d decoder invocations at step %d",
                        reused,
                        len(self.calls),
                        state.global_step,
                    )
                    self.last_count = reused
        finally:
            self.close()

    def on_train_end(self, args, state, control, **kwargs):
        self.close()
