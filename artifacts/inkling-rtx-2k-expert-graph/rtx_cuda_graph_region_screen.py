"""Opt-in, one-MoE CUDA-graph screen inside the official Inkling batch-one SFT row.

Run inside the Halo Blackwell image from the repository root, using a resolved official
1024x1 config. This is a diagnostic, not a training optimization: it captures one EP1
grouped-expert forward and its autograd backward, verifies both against eager execution,
replays the same static-address graph on a second real microbatch, then stops training.
It edits no Halo source or reference-kit file.

Example (inside the container, with an already prepared official run config):
  python /mnt/work/rtx_cuda_graph_region_screen.py \
    --config /mnt/halo/runs/<run>/1024x1/config.yaml \
    --out /mnt/halo/runs/<run>/cuda-graph-screen.json

The caller must place this file at /mnt/work or adjust the path. No Modal/remote API is
used by this script. The normal trainer, optimizer, callbacks and recorder remain eager.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import runpy
import sys
import types
import time
import statistics
from pathlib import Path

import torch
from transformers import TrainerCallback


class _GroupedGraph:
    """Static input/output storage and separately captured forward/backward graphs."""

    def __init__(self, owner, eager, tokens, experts, weights, output_dtype, recv_counts):
        if recv_counts is not None or owner.ep_size != 1 or owner.expert_tp_size != 1:
            raise RuntimeError("screen requires EP1/ETP1, with no dispatched receive-count compaction")
        if getattr(owner, "_expert_lora_attrs", ()):
            raise RuntimeError("screen requires the official no-expert-LoRA path")
        if getattr(owner, "has_frozen_banks", False) or not owner._use_grouped_mm or not owner._expert_kernels_warmed:
            raise RuntimeError("screen requires warmed, ordinary grouped expert GEMM")
        trainable = [name for name, p in owner.expert_named_params() if p.requires_grad]
        if trainable:
            raise RuntimeError(f"expert weights are trainable in this row: {trainable[:4]}")

        self.owner = owner
        self.eager = eager
        self.output_dtype = output_dtype
        self.recv_counts = recv_counts
        self.shape_key = tuple((tuple(t.shape), tuple(t.stride()), t.dtype, t.device) for t in (tokens, experts, weights))
        self.parameter_versions = tuple(p._version for _, p in owner.expert_named_params())
        self.x = torch.empty_like(tokens, memory_format=torch.preserve_format).requires_grad_(tokens.requires_grad)
        self.route = torch.empty_like(experts, memory_format=torch.preserve_format)
        self.gate = torch.empty_like(weights, memory_format=torch.preserve_format).requires_grad_(weights.requires_grad)
        with torch.no_grad():
            self.x.copy_(tokens)
            self.route.copy_(experts)
            self.gate.copy_(weights)

        # Warm both autograd directions before capture; the Halo module has also warmed its kernels.
        warm = eager(self.x, self.route, self.gate, output_dtype, recv_counts=recv_counts)
        grad_inputs = tuple(t for t in (self.x, self.gate) if t.requires_grad)
        if not grad_inputs:
            raise RuntimeError("grouped expert invocation has no differentiable inputs")
        warm_grads = torch.autograd.grad(warm, grad_inputs, torch.ones_like(warm), retain_graph=False)
        del warm, warm_grads
        torch.cuda.synchronize(tokens.device)

        self.forward_graph = torch.cuda.CUDAGraph()
        self.backward_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.forward_graph):
            self.output = eager(self.x, self.route, self.gate, output_dtype, recv_counts=recv_counts)
        self.forward_graph.replay()
        self.grad_output = torch.empty_like(self.output)
        with torch.no_grad():
            self.grad_output.fill_(1)
        # Prime autograd once outside capture, then capture its CUDA work. The graph replays
        # kernels against these persistent tensors; routing values themselves are copied anew.
        torch.autograd.grad(self.output, grad_inputs, self.grad_output, retain_graph=True)
        with torch.cuda.graph(self.backward_graph):
            self.gradients = torch.autograd.grad(
                self.output, grad_inputs, self.grad_output, retain_graph=True
            )
        self.grad_x = self.gradients[0] if self.x.requires_grad else None
        self.grad_gate = self.gradients[-1] if self.gate.requires_grad else None
        self.in_flight = False
        self.replays = 0
        self.eager_output_checked = False
        self.eager_gradient_checked = False
        self.route_digests: list[str] = []
        self.input_digests: list[str] = []
        self.gate_digests: list[str] = []

    @staticmethod
    def _digest(tensor: torch.Tensor) -> str:
        raw = tensor.detach().contiguous().view(torch.uint8).to("cpu").numpy().tobytes()
        return hashlib.sha256(raw).hexdigest()[:16]

    def _guard(self, tokens, experts, weights):
        key = tuple((tuple(t.shape), tuple(t.stride()), t.dtype, t.device) for t in (tokens, experts, weights))
        if key != self.shape_key:
            raise RuntimeError(f"fixed-shape guard changed: {self.shape_key!r} -> {key!r}")
        if tuple(p._version for _, p in self.owner.expert_named_params()) != self.parameter_versions:
            raise RuntimeError("frozen expert parameter storage/version changed while graph was retained")
        if self.in_flight:
            raise RuntimeError("grouped graph reused before its prior backward completed")

    def forward(self, tokens, experts, weights):
        self._guard(tokens, experts, weights)
        with torch.no_grad():
            self.x.copy_(tokens)
            self.route.copy_(experts)
            self.gate.copy_(weights)
        self.forward_graph.replay()
        self.in_flight = True
        self.replays += 1
        self.route_digests.append(self._digest(experts))
        self.input_digests.append(self._digest(tokens))
        self.gate_digests.append(self._digest(weights))
        return self.output

    def benchmark(self, x, experts, gate, grad_output):
        def eager_pair():
            with torch.enable_grad():
                y = self.eager(x, experts, gate, self.output_dtype, recv_counts=self.recv_counts)
            torch.autograd.grad(y, (x, gate), grad_output)

        def graph_pair():
            self.x.copy_(x)
            self.route.copy_(experts)
            self.gate.copy_(gate)
            self.forward_graph.replay()
            self.output.detach().clone()
            self.grad_output.copy_(grad_output)
            self.backward_graph.replay()
            self.grad_x.clone()
            self.grad_gate.clone()

        pairs = {"eager": eager_pair, "graph": graph_pair}
        samples = {name: [] for name in pairs}
        for i in range(8):
            for name in (("eager", "graph") if i % 2 == 0 else ("graph", "eager")):
                torch.cuda.synchronize()
                start = time.perf_counter()
                for _ in range(4):
                    pairs[name]()
                torch.cuda.synchronize()
                if i >= 2:
                    samples[name].append((time.perf_counter() - start) * 250)
        return {k: {"median_ms": statistics.median(v), "samples_ms": v} for k,v in samples.items()}

    def backward(self, grad_output):
        if not self.in_flight:
            raise RuntimeError("grouped graph backward has no matching forward")
        with torch.no_grad():
            self.grad_output.copy_(grad_output)
        self.backward_graph.replay()
        self.in_flight = False
        return self.grad_x, self.grad_gate


class _Replay(torch.autograd.Function):
    @staticmethod
    def forward(ctx, state, tokens, experts, weights):
        ctx.state = state
        ctx.needs_tokens = ctx.needs_input_grad[1]
        ctx.needs_weights = ctx.needs_input_grad[3]
        ctx.reference = None
        output = state.forward(tokens, experts, weights)
        if state.replays <= 2:
            x = tokens.detach().requires_grad_(tokens.requires_grad)
            gate = weights.detach().requires_grad_(weights.requires_grad)
            with torch.enable_grad():
                reference = state.eager(x, experts.detach(), gate, state.output_dtype, recv_counts=state.recv_counts)
            torch.testing.assert_close(output, reference, rtol=0, atol=0)
            ctx.reference = (reference, x, gate, experts.detach())
            state.eager_output_checked = True
        return output.detach().clone()

    @staticmethod
    def backward(ctx, grad_output):
        state = ctx.state
        grad_x, grad_gate = state.backward(grad_output)
        if ctx.reference is not None:
            reference, x, gate, experts = ctx.reference
            inputs = tuple(t for t in (x, gate) if t.requires_grad)
            eager_grads = torch.autograd.grad(reference, inputs, grad_output, retain_graph=False)
            j = 0
            if x.requires_grad:
                torch.testing.assert_close(grad_x, eager_grads[j], rtol=0, atol=0)
                j += 1
            if gate.requires_grad:
                torch.testing.assert_close(grad_gate, eager_grads[j], rtol=0, atol=0)
            state.eager_gradient_checked = True
            if state.replays == 2:
                # Preserve both gradients for the actual optimizer step before the timing loop.
                grad_x = None if grad_x is None else grad_x.clone()
                grad_gate = None if grad_gate is None else grad_gate.clone()
                state.timing = state.benchmark(x, experts, gate, grad_output)
        return None, grad_x if ctx.needs_tokens else None, None, grad_gate if ctx.needs_weights else None


class _ScreenCallback(TrainerCallback):
    def __init__(self, out: Path):
        self.out = out
        self.owner = None
        self.original = None
        self.graph = None
        self.model = None
        self.lora_versions_before = {}
        self.lora_versions_after = {}

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        self.model = model
        self.lora_versions_before = {
            name: p._version for name, p in model.named_parameters()
            if p.requires_grad and ("lora_" in name.lower() or "adapter" in name.lower())
        }
        candidates = [
            module
            for module in model.modules()
            if type(module).__name__ == "EPInkling2LoopMoELayer"
            and getattr(module, "ep_size", None) == 1
            and getattr(module, "expert_tp_size", None) == 1
            and getattr(module, "_use_grouped_mm", False)
        ]
        if not candidates:
            raise RuntimeError("no official EP1 Inkling grouped expert module found")
        self.owner = candidates[0]
        self.original = self.owner._compute_experts_grouped
        owner = self.owner
        eager = self.original
        callback = self

        def screened(this, tokens, experts, weights, output_dtype, *, recv_counts):
            if not torch.is_grad_enabled() or not tokens.requires_grad:
                return eager(tokens, experts, weights, output_dtype, recv_counts=recv_counts)
            if callback.graph is None:
                callback.graph = _GroupedGraph(
                    owner, eager, tokens, experts, weights, output_dtype, recv_counts
                )
            return _Replay.apply(callback.graph, tokens, experts, weights)

        self.owner._compute_experts_grouped = types.MethodType(screened, self.owner)

    def on_step_end(self, args, state, control, **kwargs):
        # Two optimizer steps prove that current routing/activation values are copied into
        # the same captured addresses after the first parameter update.
        if state.global_step >= 2:
            self.lora_versions_after = {
                name: p._version for name, p in self.model.named_parameters()
                if p.requires_grad and ("lora_" in name.lower() or "adapter" in name.lower())
            }
            control.should_training_stop = True

    def on_train_end(self, args, state, control, **kwargs):
        if self.owner is not None and self.original is not None:
            self.owner._compute_experts_grouped = self.original
        if self.graph is None or self.graph.replays < 2:
            raise RuntimeError("screen did not replay the same grouped-expert graph on two real forwards")
        if not self.graph.eager_output_checked or not self.graph.eager_gradient_checked:
            raise RuntimeError("eager forward/backward parity was not checked")
        if self.graph.in_flight:
            raise RuntimeError("a graph-backed forward remained outstanding at train end")
        changed_lora = [
            name for name, version in self.lora_versions_before.items()
            if self.lora_versions_after.get(name, version) != version
        ]
        if self.graph.replays != 2 or len(set(self.graph.route_digests)) != 2 or len(set(self.graph.input_digests)) != 2:
            raise RuntimeError("Expected two separate microbatches with different routing and input values")
        result = {
            "forward_backward_timing": self.graph.timing,
            "mode": "single EP1 grouped expert CUDA graph; official training loop outside capture",
            "steps": state.global_step,
            "graph_replays": self.graph.replays,
            "fixed_shapes": [list(item[0]) for item in self.graph.shape_key],
            "route_digests": self.graph.route_digests,
            "input_digests": self.graph.input_digests,
            "gate_digests": self.graph.gate_digests,
            "lora_parameters_with_changed_versions": changed_lora,
            "eager_output_parity": self.graph.eager_output_checked,
            "eager_input_and_gate_gradient_parity": self.graph.eager_gradient_checked,
            "outstanding_forward_at_end": self.graph.in_flight,
            "expert_parameter_versions": list(self.graph.parameter_versions),
        }
        self.out.parent.mkdir(parents=True, exist_ok=True)
        self.out.write_text(json.dumps(result, indent=2) + "\n")
        print("CUDA_GRAPH_REGION_SCREEN " + json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path, help="resolved official 1024x1 training config")
    parser.add_argument("--out", required=True, type=Path, help="diagnostic JSON output path")
    parser.add_argument("--script", default="scripts/training/sft.py")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA_GRAPH_REGION_SCREEN requires a CUDA host; no CPU fallback is reported as a pass")

    import halo.entrypoints.script as script_runner

    original_build = script_runner.configure_balancing_and_build_callbacks
    callback = _ScreenCallback(args.out)

    def build(*a, **kw):
        return [*original_build(*a, **kw), callback]

    script_runner.configure_balancing_and_build_callbacks = build
    sys.argv = [args.script, str(args.config)]
    try:
        runpy.run_path(args.script, run_name="__main__")
    finally:
        script_runner.configure_balancing_and_build_callbacks = original_build


if __name__ == "__main__":
    main()
