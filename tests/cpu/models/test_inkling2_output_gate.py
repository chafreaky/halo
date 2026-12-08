from types import SimpleNamespace

import pytest
import torch
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopGatedOutputProjection

from halo.kernels import inkling2_output_gate
from halo.models.families import inkling2


def test_output_gate_patch_is_opt_in_and_preserves_projection_calls(monkeypatch):
    monkeypatch.setattr(inkling2, "FUSE_OUTPUT_GATE", False)
    monkeypatch.setattr(inkling2_output_gate, "FUSE_OUTPUT_GATE", False)
    original = inkling2.UPSTREAM_LOOP_GATED_OUTPUT_FORWARD
    monkeypatch.setattr(Inkling2LoopGatedOutputProjection, "forward", original)

    inkling2.apply_inkling2_patches()
    installed = Inkling2LoopGatedOutputProjection.forward
    assert installed is inkling2._loop_gated_output_forward
    inkling2.apply_inkling2_patches()
    assert Inkling2LoopGatedOutputProjection.forward is installed

    module = Inkling2LoopGatedOutputProjection(SimpleNamespace(hidden_size=8), num_heads=2, head_dim=4)
    attention = torch.randn(2, 3, 8, requires_grad=True)
    hidden = torch.randn_like(attention, requires_grad=True)
    expected = original(module, attention, hidden)
    actual = module(attention, hidden)
    assert torch.equal(actual, expected)
    actual.sum().backward()
    assert attention.grad is not None and hidden.grad is not None


def test_output_gate_module_hooks_take_the_upstream_path(monkeypatch):
    monkeypatch.setattr(inkling2, "FUSE_OUTPUT_GATE", True)
    monkeypatch.setattr(inkling2_output_gate, "FUSE_OUTPUT_GATE", True)
    monkeypatch.setattr(
        inkling2,
        "inkling2_loop_output_gate",
        lambda *_: pytest.fail("a module hook must keep the upstream gate path"),
    )
    original = inkling2.UPSTREAM_LOOP_GATED_OUTPUT_FORWARD
    monkeypatch.setattr(Inkling2LoopGatedOutputProjection, "forward", original)
    inkling2.apply_inkling2_patches()
    module = Inkling2LoopGatedOutputProjection(SimpleNamespace(hidden_size=8), num_heads=2, head_dim=4)
    seen = []
    module.register_forward_hook(lambda _module, _inputs, output: seen.append(output))
    attention = torch.randn(2, 3, 8)
    hidden = torch.randn_like(attention)
    expected = original(module, attention, hidden)
    actual = module(attention, hidden)
    assert torch.equal(actual, expected)
    assert len(seen) == 1 and torch.equal(seen[0], expected)


def test_enabled_path_keeps_both_projection_module_calls(monkeypatch):
    monkeypatch.setattr(inkling2, "FUSE_OUTPUT_GATE", True)
    monkeypatch.setattr(Inkling2LoopGatedOutputProjection, "forward", inkling2.UPSTREAM_LOOP_GATED_OUTPUT_FORWARD)
    calls = []

    def fused(attention, logits, sigmoid_table):
        calls.append((attention, logits))
        assert sigmoid_table is None
        return (attention.float() * torch.sigmoid(logits.float())).to(attention.dtype)

    monkeypatch.setattr(inkling2, "inkling2_loop_output_gate", fused)
    inkling2.apply_inkling2_patches()
    module = Inkling2LoopGatedOutputProjection(SimpleNamespace(hidden_size=8), num_heads=2, head_dim=4)
    projections = []
    module.gate_proj.register_forward_hook(lambda *_: projections.append("gate"))
    module.linear.register_forward_hook(lambda *_: projections.append("output"))
    attention = torch.randn(2, 3, 8)
    hidden = torch.randn_like(attention)
    expected = inkling2.UPSTREAM_LOOP_GATED_OUTPUT_FORWARD(module, attention, hidden)
    projections.clear()
    calls.clear()
    actual = module(attention, hidden)
    assert torch.equal(actual, expected)
    assert len(calls) == 1
    assert projections == ["gate", "output"]
