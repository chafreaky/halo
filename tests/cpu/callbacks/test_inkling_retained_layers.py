"""A retained layer's reentrant gradients and the lifetime and budget of its plan."""

import functools
import weakref
from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from halo.callbacks import inkling2_retained_layers as retained


def _run(mode):
    torch.manual_seed(42)
    param = torch.randn(16, 8, dtype=torch.bfloat16, requires_grad=True)
    x = torch.randn(5, 16, dtype=torch.bfloat16, requires_grad=True)
    calls = []

    def layer(a):
        calls.append(torch.is_grad_enabled())
        return (a @ param).sin()

    frame = retained._Frame()
    observed = [None]
    fn = retained._measured_body(layer, frame, lambda: observed[0], lambda f, n, args: f(*args), True, lambda: None)
    observed[0] = (1,)
    y = checkpoint(layer if mode == "ordinary" else fn, x, use_reentrant=True)
    if mode == "changed":
        observed[0] = (2,)
    y.sum().backward()
    return (y, x.grad, param.grad), calls


@pytest.mark.parametrize("mode,count", [("retained", 1), ("changed", 2)])
def test_retained_vjp_preserves_all_gradients(mode, count):
    gold, _ = _run("ordinary")
    new, calls = _run(mode)
    assert len(calls) == count
    assert all(torch.equal(a, b) for a, b in zip(gold, new, strict=True))


def test_unknown_checkpoint_and_observers():
    ordinary = functools.partial(checkpoint, use_reentrant=True)
    assert retained._plain_checkpoint(ordinary)
    assert not retained._plain_checkpoint(functools.partial(checkpoint, use_reentrant=False))
    assert not retained._plain_checkpoint(functools.wraps(ordinary)(lambda *a: ordinary(*a)))
    with torch.autograd.graph.saved_tensors_hooks(lambda x: x, lambda x: x):
        assert retained._observed()


def test_step_budget_verification_and_shape_invalidation(monkeypatch):
    class Layer(torch.nn.Module):
        gradient_checkpointing = True

        def __init__(self):
            super().__init__()
            self._gradient_checkpointing_func = functools.partial(checkpoint, use_reentrant=True)

    layer = Layer()
    original = layer._gradient_checkpointing_func
    cb = retained.InklingRetainedLayersCallback()
    cb.model_layers = [weakref.ref(layer)]
    monkeypatch.setattr(retained, "_observed", lambda: False)
    monkeypatch.setattr(retained, "_layer_state", lambda layer: (1,))
    monkeypatch.setattr(retained, "_signature", lambda layer, fn, inputs: tuple(inputs[0].shape))
    allocated = [300]
    peak, reserve = [500], [550]
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (1000 - reserve[0], 1000))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: allocated[0])
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: reserve[0])
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: peak[0])
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: reserve[0])
    state = SimpleNamespace(global_step=0)
    cb.on_epoch_begin(None, state, None)

    def step(width=8):
        torch.manual_seed(3)
        state.global_step += 1
        cb.on_step_begin(None, state, None)
        x = torch.randn(width, requires_grad=True)
        physical = []

        def body(layer, x):
            physical.append(torch.is_grad_enabled())
            allocated[0] += 100
            return x.sin()

        y = layer._gradient_checkpointing_func(functools.partial(body, layer), x)
        y.sum().backward()
        cb.on_step_end(None, state, None)
        assert layer._gradient_checkpointing_func is original
        return len(physical)

    assert [step() for _ in range(4)] == [2, 2, 2, 1]
    assert cb.verified == {0} and cb.last_count == 1
    assert step(width=9) == 2 and cb.phase == "measure"
    reserve[0] = 900
    assert [step(width=9) for _ in range(3)] == [2, 2, 2]
    cb.on_epoch_begin(None, state, None)
    assert cb.baseline is None and not cb.verified


def test_verification_rejects_grad_sensitive_forward(monkeypatch):
    frame = retained._Frame()
    before = []

    def grad_sensitive(x):
        return x.square() if torch.is_grad_enabled() else x.sin()

    def observe(fn, call, inputs):
        y = fn(*inputs)
        before.append(y.detach().clone())
        return y

    x = torch.randn(15, requires_grad=True)
    fn = retained._measured_body(grad_sensitive, frame, lambda: None, observe, False, lambda: None)
    checkpoint(fn, x, use_reentrant=True).sum().backward()
    assert len(before) == 2 and not torch.equal(*before)


def test_guard_traversal_keeps_order_aliases_and_descendant_hooks(monkeypatch):
    def empty_module(cls):
        module = cls.__new__(cls)
        torch.nn.Module.__init__(module)
        return module

    layer = empty_module(retained.inkling.Inkling2LoopSlidingDecoderLayer)
    layer.self_attn = empty_module(retained.inkling.Inkling2LoopSlidingAttention)
    layer.self_attn.config = SimpleNamespace(_attn_implementation="inkling2_relative_flex")
    expert = empty_module(retained.EPInkling2LoopMoELayer)
    expert.ep_size = expert.expert_tp_size = 1
    expert._use_grouped_mm = expert._expert_kernels_warmed = True
    expert._expert_lora_attrs = frozenset()
    expert._forced_topk_indices = None
    expert._capture_routing = False
    expert._perf = torch.profiler.record_function
    layer.mlp = expert
    shared = torch.nn.Identity()
    layer.self_attn.shared = shared
    expert.also_shared = shared
    expert.add_module("unused", None)
    monkeypatch.setattr(retained, "_observed", lambda: False)
    monkeypatch.setattr(torch, "get_float32_matmul_precision", lambda: "highest")
    assert retained._layer_state(layer) == [(id(m), type(m).forward) for m in layer.modules()]
    with shared.register_forward_pre_hook(lambda *args: None):
        assert retained._layer_state(layer) is None
    monkeypatch.setattr(shared, "named_modules", lambda *args: iter(()))
    assert retained._layer_state(layer) is None


def test_reservation_overshoot_keeps_calibration_and_retries_a_smaller_set(monkeypatch):
    layer = torch.nn.Identity()
    layer.gradient_checkpointing = True
    layer._gradient_checkpointing_func = functools.partial(checkpoint, use_reentrant=True)
    cb = retained.InklingRetainedLayersCallback()
    cb.model_layers = [weakref.ref(layer)]
    cb.phase, cb.active, cb.epoch_steps = "retain", True, 4
    cb.calls = [0, 1, 2]
    cb.measured = [(i, 100) for i in cb.calls]
    cb.verified, cb.admitted = {0, 1, 2}, {0, 1}
    cb.baseline, cb.limit = (500, 550), 850
    reserve = [900]
    monkeypatch.setattr(retained, "_observed", lambda: False)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: reserve[0])
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: reserve[0])
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: reserve.__setitem__(0, 550))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (1000 - reserve[0], 1000))
    cb.on_step_end(None, SimpleNamespace(global_step=4), None)
    assert cb.phase == "retain" and cb.verified == {0, 1, 2}
    assert cb.budget_cap == 150 and cb.baseline == (500, 550)
    cb.on_step_begin(None, None, None)
    assert reserve == [550] and cb.admitted == {0}
    cb.close()
