"""Full-step forward+backward CUDA Graph runner for static-shape Inkling-2-Mini SFT steps.

Captures the entire uncheckpointed forward + chunked frozen-head CE + backward pass into a
single CUDA Graph once all 48 decoder invocations fit in VRAM, collapsing ~16,370 eager
Python kernel launches into one replay while preserving exact per-step inputs, dynamic
position_ids, dynamic num_items_in_batch, and exact LoRA gradients.
"""

from __future__ import annotations

import logging
from typing import Any

import torch

from halo.env import env_flag

logger = logging.getLogger(__name__)

FUSE_CUDAGRAPH = env_flag("HALO_INKLING_CUDAGRAPH", True)


def _tensor_signature(inputs: dict[str, Any]) -> tuple | None:
    sig = []
    for k in sorted(inputs.keys()):
        v = inputs[k]
        if torch.is_tensor(v):
            sig.append((k, tuple(v.shape), v.dtype, v.device))
        elif isinstance(v, (bool, int, float, str, type(None))):
            sig.append((k, v))
        else:
            return None
    return tuple(sig)


class InklingCUDAGraphRunner:
    """Manages one captured forward+backward CUDA Graph for a fixed micro-batch shape."""

    def __init__(self) -> None:
        self.disabled = not FUSE_CUDAGRAPH
        self.graph: torch.cuda.CUDAGraph | None = None
        self.signature: tuple | None = None
        self.static_inputs: dict[str, Any] = {}
        self.static_num_items: torch.Tensor | None = None
        self.static_loss: torch.Tensor | None = None
        self.static_outputs: Any = None
        self.trainable_params: list[torch.nn.Parameter] = []
        self.static_grads: list[torch.Tensor] = []
        self._ready_steps = 0

    def _can_capture(self, trainer, model, inputs: dict[str, Any]) -> bool:
        if self.disabled or not torch.cuda.is_available():
            return False
        if (
            trainer.args.world_size != 1
            or trainer.args.gradient_accumulation_steps != 1
            or trainer.parallelism_config.is_cp_mode
            or trainer._pp_runner is not None
            or not model.training
            or torch.cuda.get_device_capability() != (12, 0)
        ):
            return False
        # Only capture once all Inkling2Loop text decoder layers have disabled gradient checkpointing (48/48 fit).
        from transformers.models.inkling2_loop import modeling_inkling2_loop as inkling  # noqa: PLC0415

        layer_types = (
            inkling.Inkling2LoopFullDecoderLayer,
            inkling.Inkling2LoopSlidingDecoderLayer,
            inkling.Inkling2LoopFullLoopDecoderLayer,
            inkling.Inkling2LoopSlidingLoopDecoderLayer,
        )
        has_decoder = False
        for m in model.modules():
            if type(m) in layer_types:
                has_decoder = True
                if m.gradient_checkpointing:
                    return False
        return has_decoder

    def step(self, trainer, model, inputs: dict[str, Any], num_items_in_batch=None) -> torch.Tensor | None:
        """Run one captured forward+backward step, or return None to fall back to eager."""
        if not self._can_capture(trainer, model, inputs):
            return None

        sig = _tensor_signature(inputs)
        if sig is None:
            return None

        # Wait one uncheckpointed eager step after GC is disabled so all params/buffers are warmed.
        if self.graph is None and self._ready_steps < 1:
            self._ready_steps += 1
            return None

        if self.graph is not None and sig != self.signature:
            return None

        device = next(v.device for v in inputs.values() if torch.is_tensor(v))

        if self.graph is None:
            try:
                return self._capture_and_run(trainer, model, inputs, num_items_in_batch, sig, device)
            except Exception as exc:
                logger.warning("InklingCUDAGraph capture failed (%s); staying on eager path", exc, exc_info=True)
                self.disabled = True
                self.graph = None
                return None

        # Fast replay path: copy dynamic batch tensors into static GPU buffers and replay!
        for k, v in inputs.items():
            if torch.is_tensor(v):
                self.static_inputs[k].copy_(v, non_blocking=True)
        if self.static_num_items is not None and num_items_in_batch is not None:
            if torch.is_tensor(num_items_in_batch):
                self.static_num_items.copy_(num_items_in_batch.to(dtype=torch.float32), non_blocking=True)
            else:
                self.static_num_items.fill_(float(num_items_in_batch))

        for p, sg in zip(self.trainable_params, self.static_grads, strict=True):
            p.grad = sg

        self.graph.replay()
        return self.static_loss.detach()

    def _capture_and_run(self, trainer, model, inputs, num_items_in_batch, sig, device) -> torch.Tensor:
        model.train()
        trainable = [p for p in model.parameters() if p.requires_grad]
        if not trainable:
            self.disabled = True
            return None

        static_inputs: dict[str, Any] = {}
        for k, v in inputs.items():
            if torch.is_tensor(v):
                static_inputs[k] = v.detach().clone()
            else:
                static_inputs[k] = v

        static_num_items: torch.Tensor | None = None
        if num_items_in_batch is not None:
            if torch.is_tensor(num_items_in_batch):
                static_num_items = num_items_in_batch.detach().to(device=device, dtype=torch.float32).clone()
            else:
                static_num_items = torch.tensor(float(num_items_in_batch), device=device, dtype=torch.float32)

        def _clear_pos_caches():
            pos = static_inputs.get("position_ids")
            if pos is not None:
                for attr in ("_inkling2_relative_flex_block_masks", "_inkling2_crossing_taps", "_inkling2_restarts"):
                    if hasattr(pos, attr):
                        delattr(pos, attr)

        # Ensure static_grads exist and are detached leaf buffers.
        static_grads = [torch.zeros_like(p) for p in trainable]
        for p, sg in zip(trainable, static_grads, strict=True):
            p.grad = sg

        # Side-stream warmup (required by PyTorch CUDA Graph capture).
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            for _ in range(2):
                _clear_pos_caches()
                torch._foreach_zero_(static_grads)
                with trainer.compute_loss_context_manager():
                    w_loss = trainer.compute_loss(model, dict(static_inputs), num_items_in_batch=static_num_items)
                trainer.accelerator.backward(w_loss)
        torch.cuda.current_stream(device).wait_stream(stream)
        torch.cuda.synchronize(device)

        # Capture the exact forward + backward graph!
        graph = torch.cuda.CUDAGraph()
        _clear_pos_caches()
        with torch.cuda.graph(graph):
            torch._foreach_zero_(static_grads)
            with trainer.compute_loss_context_manager():
                static_loss = trainer.compute_loss(model, dict(static_inputs), num_items_in_batch=static_num_items)
            trainer.accelerator.backward(static_loss)

        self.graph = graph
        self.signature = sig
        self.static_inputs = static_inputs
        self.static_num_items = static_num_items
        self.static_loss = static_loss
        self.trainable_params = trainable
        self.static_grads = static_grads

        # Replay once for the current step's actual inputs (already copied into static_inputs).
        for p, sg in zip(trainable, static_grads, strict=True):
            p.grad = sg
        graph.replay()
        logger.info("Captured Inkling2 full-step CUDA Graph for shape %s", sig)
        return static_loss.detach()
