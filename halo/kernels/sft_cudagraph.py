"""Full-step forward+backward CUDA Graph runner for static-shape single-GPU SFT steps.

Captures the entire uncheckpointed forward + fused loss + backward pass into a single
CUDA Graph once all decoder layers have disabled gradient checkpointing, eliminating
Python/autograd launch overhead across SM90 (H100/H200), SM100 (B200/B300), and
SM120 (RTX PRO 6000).
"""

from __future__ import annotations

import logging
from typing import Any

import torch

from halo.env import env_flag
from halo.kernels.frozen_fp8_linear_sm120 import advance_dropout_seed, clear_quant_cache
from halo.models.introspection.unwrapping import base_transformers_model

logger = logging.getLogger(__name__)

FUSE_SFT_CUDAGRAPH = env_flag("HALO_SFT_CUDAGRAPH", True)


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


class SFTCUDAGraphRunner:
    """Manages one captured forward+backward CUDA Graph for a fixed micro-batch shape."""

    def __init__(self) -> None:
        self.disabled = not FUSE_SFT_CUDAGRAPH
        self.graph: torch.cuda.CUDAGraph | None = None
        self.signature: tuple | None = None
        self.static_inputs: dict[str, Any] = {}
        self.static_num_items: torch.Tensor | None = None
        self.static_loss: torch.Tensor | None = None
        self.trainable_params: list[torch.nn.Parameter] = []
        self.static_grads: list[torch.Tensor] = []
        self._ready_steps = 0

    def _can_capture(self, trainer, model) -> bool:
        if self.disabled or not torch.cuda.is_available():
            return False
        if (
            trainer.args.world_size != 1
            or trainer.args.gradient_accumulation_steps != 1
            or trainer.parallelism_config.is_cp_mode
            or trainer._pp_runner is not None
            or not model.training
            or torch.cuda.get_device_capability()[0] < 9
        ):
            return False
        base = base_transformers_model(model)
        if getattr(getattr(base, "config", None), "model_type", None) not in ("muse_glimmer", "qwen3"):
            return False
        layers = getattr(getattr(getattr(base, "model", None), "language_model", None), "layers", None)
        if layers is None:
            layers = getattr(getattr(base, "model", None), "layers", None)
        if layers is None or len(layers) == 0:
            return False
        for layer in layers:
            if getattr(layer, "gradient_checkpointing", False):
                return False
        return True

    def step(self, trainer, model, inputs: dict[str, Any], num_items_in_batch=None) -> torch.Tensor | None:
        """Run one captured forward+backward step, or return None to fall back to eager."""
        if not self._can_capture(trainer, model):
            return None

        # Packed SFT batches with all-1 attention_mask can drop attention_mask inside the graph
        # (avoids HuggingFace create_causal_mask's `.any()` host sync, which invalidates CUDA Graph capture).
        attn_mask = inputs.get("attention_mask")
        if attn_mask is not None:
            if not bool(attn_mask.all().item()):
                return None
            inputs = {k: v for k, v in inputs.items() if k != "attention_mask"}

        sig = _tensor_signature(inputs)
        if sig is None:
            return None

        # Wait 1 eager step so AdamW states, Triton kernels, and cuBLAS workspaces are warmed.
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
                logger.warning("SFTCUDAGraph capture failed (%s); staying on eager path", exc, exc_info=True)
                self.disabled = True
                self.graph = None
                torch.cuda.empty_cache()
                return None

        # Fast replay path: copy dynamic inputs into static GPU buffers and replay!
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

        advance_dropout_seed(device)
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
            static_inputs[k] = v.detach().clone() if torch.is_tensor(v) else v

        static_num_items: torch.Tensor | None = None
        if num_items_in_batch is not None:
            if torch.is_tensor(num_items_in_batch):
                static_num_items = num_items_in_batch.detach().to(device=device, dtype=torch.float32).clone()
            else:
                static_num_items = torch.tensor(float(num_items_in_batch), device=device, dtype=torch.float32)

        static_grads = [torch.zeros_like(p) for p in trainable]
        for p, sg in zip(trainable, static_grads, strict=True):
            p.grad = sg

        # Release any cached allocator blocks from eager warmup before side-stream warmup + capture.
        clear_quant_cache()
        torch.cuda.empty_cache()

        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            for _ in range(2):
                clear_quant_cache()
                torch._foreach_zero_(static_grads)
                advance_dropout_seed(device)
                with trainer.compute_loss_context_manager():
                    w_loss = trainer.compute_loss(model, dict(static_inputs), num_items_in_batch=static_num_items)
                trainer.accelerator.backward(w_loss)
        torch.cuda.current_stream(device).wait_stream(stream)
        torch.cuda.synchronize(device)
        clear_quant_cache()

        graph = torch.cuda.CUDAGraph()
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

        for p, sg in zip(trainable, static_grads, strict=True):
            p.grad = sg
        self._install_opt_cudagraph(trainer, device)
        advance_dropout_seed(device)
        graph.replay()
        logger.info("Captured SFT full-step CUDA Graph for shape %s", sig)
        return static_loss.detach()

    def _install_opt_cudagraph(self, trainer, device) -> None:
        """Capture fused AdamW optimizer.step() into a CUDA Graph once static_grads are bound."""
        opt = getattr(trainer, "optimizer", None)
        if opt is None:
            return
        inner = getattr(opt, "optimizer", opt)
        if (
            not isinstance(inner, torch.optim.AdamW)
            or getattr(inner, "_halo_opt_cg_installed", False)
            or not inner.param_groups
            or not all(bool(g.get("fused", False)) for g in inner.param_groups)
        ):
            return
        orig_step = inner.step
        state: dict[str, Any] = {"graph": None, "static_lrs": None, "disabled": False}

        def _cg_step(closure=None):
            if closure is not None or state["disabled"]:
                return orig_step(closure=closure)
            # Ensure every trainable param still points to its captured static grad buffer.
            for p, sg in zip(self.trainable_params, self.static_grads, strict=True):
                if p.grad is not sg:
                    return orig_step()
            if state["graph"] is None:
                try:
                    static_lrs = []
                    for g in inner.param_groups:
                        g["capturable"] = True
                        lr = g["lr"]
                        slr = lr if (torch.is_tensor(lr) and lr.is_cuda) else torch.tensor(float(lr), device=device, dtype=torch.float32)
                        g["lr"] = slr
                        static_lrs.append(slr)
                    torch.cuda.synchronize(device)
                    og = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(og):
                        orig_step()
                    state["graph"] = og
                    state["static_lrs"] = static_lrs
                    og.replay()
                    logger.info("Captured fused AdamW optimizer.step() CUDA Graph (%d param groups)", len(static_lrs))
                    return None
                except Exception as exc:
                    logger.warning("Optimizer CUDA Graph capture failed (%s); using eager AdamW", exc)
                    state["disabled"] = True
                    for g in inner.param_groups:
                        if torch.is_tensor(g["lr"]):
                            g["lr"] = float(g["lr"].item())
                    return orig_step()
            for g, slr in zip(inner.param_groups, state["static_lrs"], strict=True):
                lr = g["lr"]
                if lr is not slr:
                    slr.fill_(float(lr))
                    g["lr"] = slr
            state["graph"].replay()
            return None

        inner.step = _cg_step
        inner._halo_opt_cg_installed = True
