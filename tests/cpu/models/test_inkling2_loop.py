#!/usr/bin/env python
"""Inkling-2-Mini (``inkling2_loop``): Inkling 2's family with a span of layers looped. Its classes are transformers'
copies of Inkling 2's, so the family's patches are checked to reach them; a looped layer runs once per pass, so the
expert calls, the expert-load counts, the FLOPs and the attention layout are checked to count every pass; and the
axes Inkling 2 refuses are refused for it by name."""

from __future__ import annotations

import functools
import gc
import importlib.util
import re
import weakref
from types import SimpleNamespace

import pytest
import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling
from peft import LoraConfig, get_peft_model
from transformers.core_model_loading import Inkling2LoopMergeMessageQueries

from halo.callbacks.balancing import BalancingBiasCallback
from halo.callbacks.model_flops import _linear_flops_per_token, estimate_rank_flops
from halo.callbacks.moe_metrics import MoEMetricsCallback
from halo.distributed.context_parallel.config import CPConfigError
from halo.distributed.context_parallel.model_rules import reject_unsupported_ulysses_model
from halo.distributed.expert_parallel.families.inkling2 import EPInkling2LoopMoELayer
from halo.distributed.expert_parallel.families.roster import MOE_LAYER_MAP, frozen_bank_families
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.distributed.pipeline_parallel.model_rules import reject_unsupported_pp_structure
from halo.distributed.tensor_parallel.parallelize_attention import reject_unshardable_tp_model
from halo.model_loading.lazy_safetensors.conversion import MergeMessageQueries
from halo.models.attention.layout import attention_layout, attention_layout_from_config
from halo.models.families import inkling2
from halo.models.families.inkling2 import (
    UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD,
    UPSTREAM_LOOP_GET_RELATIVE_DISTANCE,
    UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD,
    _block_attention_residual_forward,
    _message_attention_residual_forward,
    _message_gate_forward,
    _router_forward,
    apply_inkling2_patches,
)
from halo.models.introspection.loops import layer_passes, parameter_calls
from halo.models.moe.family_specs import INKLING2, INKLING2_LOOP, find_moe_family_spec
from halo.models.mtp.spec import require_mtp_head_spec
from tests.common.ep_reference import ep_layers
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages
from tests.common.parallelism import make_parallelism_config, single_process_ep_config
from tests.common.tiny_models import TINY_MOE_FAMILIES, TINY_MOE_VLM_FAMILIES, tiny_family_model

START = TINY_INKLING2_LOOP_TEXT["loop_layer_index_start"]
END = TINY_INKLING2_LOOP_TEXT["loop_layer_index_end"]
PASSES = TINY_INKLING2_LOOP_TEXT["loop_num_passes"]
DEPTH = TINY_INKLING2_LOOP_TEXT["num_hidden_layers"]
TOP_K = TINY_INKLING2_LOOP_TEXT["num_experts_per_tok"]
EXPECTED_PASSES = tuple(PASSES if START <= index < END else 1 for index in range(DEPTH))
BATCH, SEQ = 1, 24


@pytest.fixture(autouse=True, scope="module")
def _patched():
    apply_inkling2_patches()


def _tiny(passes: int = PASSES, *, composite: bool = False):
    torch.manual_seed(0)
    family = TINY_MOE_VLM_FAMILIES["inkling2_loop"] if composite else TINY_MOE_FAMILIES["inkling2_loop_text"]
    model = tiny_family_model(family, overrides={"loop_num_passes": passes})
    excite_messages(model)
    return model.train()


def _input_ids() -> torch.Tensor:
    vocab = TINY_INKLING2_LOOP_TEXT["vocab_size"]
    return torch.randint(0, vocab, (BATCH, SEQ), generator=torch.Generator().manual_seed(1))


def test_the_family_claims_minis_spellings_and_block():
    assert find_moe_family_spec("inkling2_loop") is INKLING2_LOOP
    assert find_moe_family_spec("inkling2_loop_text") is INKLING2_LOOP
    assert MOE_LAYER_MAP["Inkling2LoopSparseMoeBlock"] is EPInkling2LoopMoELayer
    assert INKLING2_LOOP in frozen_bank_families()
    assert INKLING2_LOOP.frozen_expert_slots == INKLING2.frozen_expert_slots
    # No engine run serves Mini's adapters, and a replayed selection would need one per pass.
    assert INKLING2_LOOP.adapter_sync_backends == ()
    assert not INKLING2_LOOP.supports_routing_replay


def test_the_patches_reach_minis_copies():
    assert loop_modeling.Inkling2LoopTopKRouter.forward is _router_forward
    assert loop_modeling.Inkling2LoopBlockAttentionResidual.forward is _block_attention_residual_forward
    assert loop_modeling.Inkling2LoopMessageAttentionResidual.forward is _message_attention_residual_forward
    assert loop_modeling.get_relative_distance is not UPSTREAM_LOOP_GET_RELATIVE_DISTANCE


def test_block_residual_entrypoint_offers_q1_mixed_dtype_but_not_q3_to_fusion(monkeypatch):
    config = loop_modeling.Inkling2LoopTextConfig(**TINY_INKLING2_LOOP_TEXT)
    config._attn_implementation = "eager"
    hidden = config.hidden_size
    block_states = torch.randn(2, 5, 3, hidden, dtype=torch.bfloat16)
    partial = torch.randn(2, 5, hidden, dtype=torch.float32)
    calls = []

    def fused(blocks, residual, query, eps):
        calls.append((tuple(query.shape), blocks.dtype, residual.dtype, eps))
        if query.numel() != hidden:
            return None
        return torch.full((*residual.shape[:-1], 1, hidden), -17.0, dtype=torch.float32)

    monkeypatch.setattr(inkling2, "fused_block_attention_residual", fused)
    monkeypatch.setenv("HALO_INKLING2_BLOCK_RESIDUAL_TRITON", "1")
    q1 = loop_modeling.Inkling2LoopBlockAttentionResidual(config)
    q1.query.requires_grad_(False)
    q1_output = _block_attention_residual_forward(q1, block_states, partial)
    assert len(q1_output) == 1
    torch.testing.assert_close(q1_output[0], torch.full_like(partial, -17.0))

    q3 = loop_modeling.Inkling2LoopBlockAttentionResidual(config, num_queries=3)
    q3.query.requires_grad_(False)
    q3_output = _block_attention_residual_forward(q3, block_states, partial)
    q3_reference = UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD(q3, block_states, partial)
    assert len(q3_output) == 3
    for actual, expected in zip(q3_output, q3_reference, strict=True):
        torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-6)
    assert calls == [
        ((hidden,), torch.bfloat16, torch.float32, q1.norm.variance_epsilon),
        ((3, hidden), torch.bfloat16, torch.float32, q3.norm.variance_epsilon),
    ]


def test_the_message_residual_matches_upstreams_attention():
    """The matmul form against upstream's eager attention over the same block states, every looped layer's queries.
    Both run in fp32 whatever the input, so they agree to fp32 rounding."""
    config = loop_modeling.Inkling2LoopTextConfig(**TINY_INKLING2_LOOP_TEXT)
    config._attn_implementation = "eager"
    module = loop_modeling.Inkling2LoopMessageAttentionResidual(config).double()
    generator = torch.Generator().manual_seed(2)
    with torch.no_grad():
        module.query.copy_(torch.randn(module.query.shape, generator=generator, dtype=torch.float64))
    hidden = config.hidden_size
    block_states = torch.randn(2, 5, 3, hidden, generator=generator, dtype=torch.float64)
    partial = torch.randn(2, 5, hidden, generator=generator, dtype=torch.float64)
    for loop_layer in range(END - START):
        upstream = UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD(module, block_states, partial, loop_layer)
        patched = _message_attention_residual_forward(module, block_states, partial, loop_layer)
        assert patched.shape == (2, 5, 4, hidden)
        torch.testing.assert_close(patched, upstream, rtol=1e-6, atol=1e-6)


def test_message_gate_mix_preserves_module_hooks_and_projection_gradients():
    config = loop_modeling.Inkling2LoopTextConfig(**TINY_INKLING2_LOOP_TEXT)
    module = loop_modeling.Inkling2LoopMessageGate(config).train()
    assert loop_modeling.Inkling2LoopMessageGate.forward is _message_gate_forward
    calls = dict.fromkeys(("module", "norm", "down", "forget", "gain"), 0)
    for name, submodule in (
        ("module", module),
        ("norm", module.norm),
        ("down", module.down_proj),
        ("forget", module.forget_gate_proj),
        ("gain", module.message_gate_proj),
    ):
        submodule.register_forward_hook(lambda *_args, name=name: calls.__setitem__(name, calls[name] + 1))

    hidden = torch.randn(2, 7, config.hidden_size, requires_grad=True)
    message = torch.randn_like(hidden, requires_grad=True)
    output = module(hidden, message)
    assert calls == {"module": 1, "norm": 2, "down": 1, "forget": 1, "gain": 1}
    parameters = tuple(module.parameters())
    actual_grads = torch.autograd.grad(output.square().sum(), (hidden, message, *parameters))

    ref_hidden = hidden.detach().clone().requires_grad_()
    ref_message = message.detach().clone().requires_grad_()
    normed = torch.cat([module.norm(ref_hidden), module.norm(ref_message)], dim=-1)
    normed = module.down_proj(normed.to(module.down_proj.weight.dtype)).float()
    forget = torch.tanh(module.forget_gate_proj(normed))
    gain = torch.tanh(module.message_gate_proj(normed))
    expected = (1 - forget) * ref_hidden.float() + gain * ref_message.float()
    expected_grads = torch.autograd.grad(expected.square().sum(), (ref_hidden, ref_message, *parameters))
    torch.testing.assert_close(output, expected, rtol=0.0, atol=0.0)
    for actual, reference in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual, reference, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("reentrant", [True, False])
def test_checkpointed_loop_messages_share_one_normalization_per_pass(monkeypatch, reentrant):
    model = _tiny()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": reentrant})
    calls = []
    normalize = inkling2._normalized_message_states

    def count(*args):
        calls.append(1)
        return normalize(*args)

    monkeypatch.setattr(inkling2, "_normalized_message_states", count)
    ids = _input_ids()
    output = model(input_ids=ids, labels=ids)
    assert len(calls) == PASSES - 1
    output.loss.backward()
    grads = {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    calls.clear()
    observed = []
    with model.model.message_input.norm.register_forward_hook(lambda *_: observed.append(1)):
        reference = model(input_ids=ids, labels=ids)
        reference.loss.backward()
    assert len(observed) == len(calls) == (END - START) * (PASSES - 1)
    torch.testing.assert_close(output.logits, reference.logits, atol=0, rtol=0)
    for name, param in model.named_parameters():
        if name in grads:
            torch.testing.assert_close(grads[name], param.grad, atol=2e-6, rtol=1e-4, msg=name)


@pytest.mark.parametrize("reentrant", [True, False])
def test_loop_checkpoints_save_factors_and_rebuild_dense_messages(reentrant):
    model = _tiny()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": reentrant})
    ids = _input_ids()
    shape = (BATCH, SEQ, 4, model.config.hidden_size)

    def forward_backward():
        dense_inputs = set()

        def pack(tensor):
            if tensor.shape == shape:
                dense_inputs.add(tensor.untyped_storage().data_ptr())
            return tensor.detach()

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda value: value):
            result = model(input_ids=ids, labels=ids)
        result.loss.backward()
        gradients = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
        model.zero_grad(set_to_none=True)
        return len(dense_inputs), result.logits.detach(), gradients

    compact, logits, grads = forward_backward()
    for layer in model.model.layers[START:END]:
        layer._gradient_checkpointing_func = layer._gradient_checkpointing_func.__wrapped__
    dense, reference, expected = forward_backward()
    assert dense - compact == (END - START) * (PASSES - 1)
    torch.testing.assert_close(logits, reference, atol=0, rtol=0)
    assert grads.keys() == expected.keys()
    for name in grads:
        torch.testing.assert_close(grads[name], expected[name], rtol=1e-4, atol=2e-6, msg=name)


def test_reenabling_message_checkpoints_retains_no_model():
    model = _tiny()
    model.activation_checkpointing_enable()
    model.gradient_checkpointing_enable()
    check = model.model.layers[START]._gradient_checkpointing_func
    assert check._inkling_message_factors and not getattr(check.__wrapped__, "_inkling_message_factors", False)
    text_model = weakref.ref(model.model)
    decoder = weakref.ref(model.model.layers[START])
    del model
    gc.collect()
    assert text_model() is decoder() is None


def test_message_checkpoint_preserves_mutations_and_clears_failed_forward():
    model = _tiny().model
    model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": True})
    width = model.config.hidden_size
    blocks = torch.randn(1, SEQ, 1, width, requires_grad=True)
    partial = torch.randn(1, SEQ, width, requires_grad=True)
    pending = []

    def read(self):
        message = self.message_input(blocks, partial, 0)
        pending.append(inkling2._message_normalizer.get()[-1])
        assert pending[0][0]() is message
        with torch.no_grad():
            message.add_(1)
        run = self.layers[START]._gradient_checkpointing_func
        result = run(lambda _h, _b, msg: msg.sum(), partial, blocks, message)
        torch.testing.assert_close(result, message.sum(), rtol=0, atol=0)
        assert not pending[0]
        second = self.message_input(blocks, partial, 0)
        assert pending[0][0]() is second
        raise RuntimeError("test interrupted decoder")

    with pytest.raises(RuntimeError, match="interrupted decoder"):
        inkling2._loop_message_scope(read, type(model.message_input.norm).forward)(model)
    assert inkling2._message_normalizer.get() is None
    assert not pending[0]


def test_message_normalization_invalidates_on_mutation_and_ends_with_the_forward():
    model = _tiny().model
    message = model.message_input
    hidden = model.config.hidden_size
    prior = torch.randn(1, 3, 1, hidden)
    partial = torch.randn(1, 3, hidden)
    norm_forward = type(message.norm).forward

    def read_then_mutate(self):
        old = self.message_input(prior, partial, 0)
        partial.mul_(-1)
        new = self.message_input(prior, partial, 0)
        return old, new

    old, new = inkling2._loop_message_scope(read_then_mutate, norm_forward)(model)
    assert not torch.equal(old, new)
    torch.testing.assert_close(new, message(prior, partial, 0), atol=0, rtol=0)
    assert inkling2._message_normalizer.get() is None


def _count_block_calls(model) -> dict[int, int]:
    calls = dict.fromkeys(range(DEPTH), 0)
    for index, layer in enumerate(model.model.layers):
        layer.mlp.register_forward_hook(lambda *_, index=index: calls.__setitem__(index, calls[index] + 1))
    return calls


@pytest.mark.parametrize("passes", [PASSES, 1])
def test_a_forward_calls_each_looped_block_once_per_pass(passes):
    model = _tiny(passes)
    calls = _count_block_calls(model)
    with torch.no_grad():
        model(input_ids=_input_ids())
    assert tuple(calls.values()) == tuple(passes if START <= i < END else 1 for i in range(DEPTH))


@pytest.mark.parametrize("reentrant", [True, False])
def test_a_checkpointed_backward_recomputes_each_pass_once(reentrant):
    """Each call is its own checkpoint frame, so the backward replays the three calls of a looped layer, once each."""
    model = _tiny()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": reentrant})
    calls = _count_block_calls(model)
    model(input_ids=_input_ids(), labels=_input_ids()).loss.backward()
    assert tuple(calls.values()) == tuple(2 * count for count in EXPECTED_PASSES)
    gates = [
        param.grad for name, param in model.named_parameters() if "_message_gate." in name or "message_input." in name
    ]
    assert gates and all(grad is not None and grad.abs().sum() > 0 for grad in gates), "a later pass took no gradient"


def test_layer_passes_and_parameter_calls():
    model = _tiny(composite=True)
    assert layer_passes(model.config) == EXPECTED_PASSES
    calls = parameter_calls(model)
    named = {name: calls.get(id(param), 1) for name, param in model.named_parameters()}
    text = "model.language_model"
    assert named[f"{text}.layers.{START}.self_attn.q_proj.linear.weight"] == PASSES
    assert named[f"{text}.layers.{START}.mlp.experts.gate_up_proj"] == PASSES
    # The message gates and the message read run in the passes after the first.
    assert named[f"{text}.layers.{START}.q_message_gate.down_proj.weight"] == PASSES - 1
    assert named[f"{text}.message_input.query"] == PASSES - 1
    assert named[f"{text}.layers.0.self_attn.q_proj.linear.weight"] == 1
    assert all(count == 1 for name, count in named.items() if "vision_tower" in name)


def test_the_attention_layout_counts_every_pass():
    model = _tiny()
    looped = attention_layout(model)
    assert len(looped.layers) == sum(EXPECTED_PASSES)
    assert len(attention_layout_from_config(model.config).layers) == sum(EXPECTED_PASSES)
    once = attention_layout(_tiny(1))
    assert len(once.layers) == DEPTH
    assert looped.flops_per_token(SEQ) > once.flops_per_token(SEQ)


def _calls_by_name(name: str) -> int:
    """A parameter's calls per forward, read off its name and the tiny config alone: a looped layer's run once per
    pass, its message gates and the backbone's message read once per later pass."""
    if "message_input." in name:
        return PASSES - 1
    match = re.search(r"\.layers\.(\d+)\.", name)
    if match is None or not START <= int(match.group(1)) < END:
        return 1
    return PASSES - 1 if "_message_gate." in name else PASSES


# The attention projections everywhere and the message gates' projections in the looped layers.
_LORA_TARGETS = r".*(self_attn\.(q_proj|o_proj)\.linear|_message_gate\.(forget_gate_proj|message_gate_proj))"


def _is_expert_by_name(name: str) -> bool:
    """A routed expert's weight, read off its name alone: the sparsity factor scales these."""
    return ".mlp.experts." in name and "shared" not in name


@pytest.mark.parametrize("lora", [False, True], ids=["full", "lora"])
def test_the_flops_count_a_parameter_once_per_call(lora):
    """The 6N term over the trainable parameters and the 4N term over the frozen ones, each as many times as it runs:
    the looped layers' three times, their message gates twice, a looped adapter as often as its base."""
    model = _tiny()
    if lora:
        model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=_LORA_TARGETS))
    parallelism = make_parallelism_config(world_size=1, gpus_per_node=1)
    flops = estimate_rank_flops(model, seq_len=SEQ, parallelism_config=parallelism, full_model_params=None)
    named = dict(model.named_parameters())
    expected = sum(
        param.numel() * _calls_by_name(name) * (6.0 if param.requires_grad else 4.0) for name, param in named.items()
    )
    if lora:
        looped_adapters = [name for name in named if "lora_" in name and _calls_by_name(name) > 1]
        assert any("_message_gate." in name for name in looped_adapters), "premise: an adapter runs twice"
        assert any("self_attn." in name for name in looped_adapters), "premise: an adapter runs three times"
    assert flops.model_flops_per_token - flops.attention_flops_per_token == pytest.approx(expected, rel=1e-12)
    # The parameter counts stay counts: each parameter once.
    assert flops.local_params == sum(param.numel() for param in named.values())


def test_the_active_flops_thin_every_call_of_an_expert_weight():
    """Each call of a routed expert's weight runs only ``top_k`` of the experts, the looped layers' later passes as
    much as their first."""
    model = _tiny()
    parallelism = make_parallelism_config(world_size=1, gpus_per_node=1)
    flops = estimate_rank_flops(model, seq_len=SEQ, parallelism_config=parallelism, full_model_params=None)
    duty = TOP_K / TINY_INKLING2_LOOP_TEXT["n_routed_experts"]
    named = dict(model.named_parameters())
    assert any(_is_expert_by_name(name) and _calls_by_name(name) > 1 for name in named), "premise: a looped expert"
    expected = sum(
        6.0 * param.numel() * _calls_by_name(name) * (duty if _is_expert_by_name(name) else 1.0)
        for name, param in named.items()
    )
    assert flops.active_model_flops_per_token - flops.attention_flops_per_token == pytest.approx(expected, rel=1e-12)


# Stands in for the weights of one EP layer's frozen quantized banks (Mini at EP >= 2), which no parameter holds.
_BANK_WEIGHTS = 1_000_003


def test_a_frozen_bank_counts_once_per_call(monkeypatch):
    """A frozen bank's weights are buffers, so no parameter count carries their repeats: the 4N term takes each
    layer's bank once per call of that layer."""
    model = _tiny()
    apply_ep_layers(model, single_process_ep_config())
    monkeypatch.setattr(EPInkling2LoopMoELayer, "frozen_bank_weight_count", lambda self: _BANK_WEIGHTS)
    parallelism = make_parallelism_config(world_size=1, gpus_per_node=1)
    flops = estimate_rank_flops(model, seq_len=SEQ, parallelism_config=parallelism, full_model_params=None)
    layers = [name for name, module in model.named_modules() if isinstance(module, EPInkling2LoopMoELayer)]
    assert any(_calls_by_name(f"{name}.") > 1 for name in layers), "premise: a looped layer holds a bank"
    expected = sum(6.0 * param.numel() * _calls_by_name(name) for name, param in model.named_parameters())
    expected += sum(4.0 * _BANK_WEIGHTS * _calls_by_name(f"{name}.") for name in layers)
    assert flops.model_flops_per_token - flops.attention_flops_per_token == pytest.approx(expected, rel=1e-12)


def test_a_model_without_parameters_counts_each_call_of_a_layer():
    """The 12·d²·L stand-in a meta model takes counts L as the layer calls, a looped layer once per pass."""
    shell = torch.nn.Module()
    shell.config = _tiny().config
    hidden = TINY_INKLING2_LOOP_TEXT["hidden_size"]
    assert _linear_flops_per_token(shell, 0.0, 0.0) == 6.0 * 12 * hidden * hidden * sum(EXPECTED_PASSES)


def test_an_adapter_on_each_message_gate_projection_takes_a_gradient():
    """The message gate's three projections run through each module's own call, which a PEFT adapter wraps: an adapter
    on any of them trains, where a forward reading the projection's weight directly would skip it. A target list naming
    ``down_proj`` matches the gate's own ``down_proj`` too."""
    projections = {"down_proj", "forget_gate_proj", "message_gate_proj"}
    targets = rf".*_message_gate\.({'|'.join(sorted(projections))})"
    model = get_peft_model(_tiny(), LoraConfig(r=4, lora_alpha=8, target_modules=targets))
    model(input_ids=_input_ids(), labels=_input_ids()).loss.backward()
    adapters = {name: param.grad for name, param in model.named_parameters() if "lora_B" in name}
    adapted = {name.split("_message_gate.")[1].split(".")[0] for name in adapters}
    assert adapted == projections, f"premise: adapters on every gate projection, got {sorted(adapted)}"
    untrained = sorted(name for name, grad in adapters.items() if grad is None or not grad.abs().sum() > 0)
    assert not untrained, untrained


def test_the_balancer_records_each_layers_passes():
    """``BalancingBiasCallback`` reads the passes off the EP layers it balances, so its counts record names them as
    the metrics callback's does."""
    model = apply_ep_layers(_tiny(), single_process_ep_config())
    for layer in ep_layers(model):
        assert layer.enable_bias_balancing()
    callback = BalancingBiasCallback()
    callback.on_train_begin(args=None, state=None, control=None, model=model)
    assert callback._layer_passes == list(EXPECTED_PASSES)


@pytest.mark.parametrize("reentrant", [None, True])
def test_the_counts_record_names_each_layers_passes(reentrant):
    """A looped layer's row holds tokens x top_k x its passes, and the record says how many passes; a checkpoint
    recompute adds nothing."""
    model = _tiny()
    if reentrant is not None:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": reentrant})
    callback = MoEMetricsCallback(topk=TOP_K, enable_router_logits=True)
    callback.on_train_begin(args=None, state=None, control=None, model=model)
    model(input_ids=_input_ids()).logits.sum().backward()
    callback.on_step_end(args=None, state=SimpleNamespace(global_step=1), control=None)
    record = callback.run_counts_record(1, token_replicas=1)
    callback.on_train_end(args=None, state=None, control=None)
    assert record["passes_per_layer"] == list(EXPECTED_PASSES)
    assert [sum(layer) for layer in record["counts"]] == [BATCH * SEQ * TOP_K * count for count in EXPECTED_PASSES]


def test_a_model_that_loops_nothing_records_no_passes():
    model = _tiny(1)
    callback = MoEMetricsCallback(topk=TOP_K, enable_router_logits=True)
    callback.on_train_begin(args=None, state=None, control=None, model=model)
    model(input_ids=_input_ids()).logits.sum().backward()
    callback.on_step_end(args=None, state=SimpleNamespace(global_step=1), control=None)
    record = callback.run_counts_record(1, token_replicas=1)
    callback.on_train_end(args=None, state=None, control=None)
    assert "passes_per_layer" not in record


def test_pp_refuses_mini_by_name():
    with torch.device("meta"):
        model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    with pytest.raises(ValueError, match="Inkling2LoopTextModel is refused for pipeline parallelism"):
        reject_unsupported_pp_structure(model)


def test_cp_refuses_minis_convolutions_by_name():
    with torch.device("meta"):
        model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    with pytest.raises(CPConfigError, match="Inkling2Loop(Dynamic)?ShortConvolution"):
        reject_unsupported_ulysses_model(model, 2)


def test_tp_refuses_minis_attention():
    with torch.device("meta"):
        model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    with pytest.raises(ValueError, match="Inkling2Loop(Sliding|Full)Attention"):
        reject_unshardable_tp_model(model, 2)


@pytest.mark.parametrize("composite", [False, True])
def test_mtp_refuses_mini_by_name(composite):
    family = TINY_MOE_VLM_FAMILIES["inkling2_loop"] if composite else TINY_MOE_FAMILIES["inkling2_loop_text"]
    with torch.device("meta"):
        model = tiny_family_model(family)
    with pytest.raises(ValueError, match="mtp_loss_weight cannot train 'inkling2_loop.*three-layer draft head"):
        require_mtp_head_spec(model.config)


def test_the_message_query_fan_in_matches_transformers():
    generator = torch.Generator().manual_seed(3)
    loop_layers, hidden = END - START, TINY_INKLING2_LOOP_TEXT["hidden_size"]
    queries = torch.randn(2 * loop_layers, hidden, generator=generator)
    key_value = torch.randn(2 * loop_layers, hidden, generator=generator)
    sources = ["middle_cycle_cross_pass_queries", "middle_cycle_cross_pass_kv_queries"]
    expected = Inkling2LoopMergeMessageQueries().convert(
        {sources[0]: queries, sources[1]: key_value}, sources, ["message_input.query"]
    )["message_input.query"]
    merged = MergeMessageQueries(siblings=(sources[1],)).combine(queries, [key_value])
    assert merged.shape == (loop_layers, 4, hidden)
    assert torch.equal(merged, expected)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float32, torch.float64))
def test_expert_activation_fallback_preserves_softcap_hooks_and_gradients(dtype):
    module = loop_modeling.Inkling2LoopSoftcappedSwiGLU(SimpleNamespace(mlp_gate_softcap=2.5, mlp_up_softcap=7.0))
    paired = torch.linspace(-20, 20, 178, dtype=dtype).view(2, 89).T.requires_grad_()
    gate, up = paired.unbind(-1)
    with module.gate_softcap.register_forward_hook(lambda layer, args, out: out + 0.25):
        ref = type(module).forward.__wrapped__(module, gate, up)
        actual = module(gate, up)
    (expected_grad,) = torch.autograd.grad(ref.sum(), paired, retain_graph=True)
    (grad,) = torch.autograd.grad(actual.sum(), paired)
    torch.testing.assert_close(actual, ref, rtol=0, atol=0)
    torch.testing.assert_close(grad, expected_grad, rtol=0, atol=0)


def test_expert_caps_preserve_instrumentation_installed_before_import(monkeypatch):
    cap_cls = loop_modeling.Inkling2LoopSoftcap
    original = cap_cls.forward

    @functools.wraps(original)
    def plus_one(self, value):
        return original(self, value) + 1

    monkeypatch.setattr(cap_cls, "forward", plus_one)
    # Load a fresh copy while the HF wrapper is installed; leave the suite's previously imported module intact.
    spec = importlib.util.spec_from_file_location("isolated_inkling2", inkling2.__file__)
    fresh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fresh)
    activation = loop_modeling.Inkling2LoopSoftcappedSwiGLU(SimpleNamespace(mlp_gate_softcap=4, mlp_up_softcap=25))
    assert fresh._expert_caps(activation) is None
    zeros = torch.zeros(2, 5)
    torch.testing.assert_close(activation(zeros, zeros), torch.full_like(zeros, 0.5))


def test_expert_warmup_skips_replaced_and_trainable_caps(monkeypatch):
    config = SimpleNamespace(model_type="inkling2_loop", mlp_gate_softcap=2.5, mlp_up_softcap=7.0)
    replaced, trainable, hooked, compiled, stock = (
        loop_modeling.Inkling2LoopSoftcappedSwiGLU(config) for _ in range(5)
    )
    replaced.gate_softcap = torch.nn.Identity()
    trainable.up_softcap.softcap = torch.nn.Parameter(torch.ones(2))  # float() would raise
    hooked.gate_softcap.register_forward_hook(lambda module, args, value: value.square())
    compiled.up_softcap.compile(backend="eager")
    model = torch.nn.ModuleList([replaced, trainable, hooked, compiled])
    model.config = config
    device = torch.device("cuda:0")
    monkeypatch.setattr(model, "parameters", lambda: iter([SimpleNamespace(is_cuda=True, device=device)]))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    warmed = []
    monkeypatch.setattr(inkling2, "warm_softcapped_swiglu", lambda device, caps: warmed.append((device, caps)))
    inkling2._warm_expert_activation(model)
    assert not warmed
    model.append(stock)
    inkling2._warm_expert_activation(model)
    assert warmed == [(device, (2.5, 7.0))]
