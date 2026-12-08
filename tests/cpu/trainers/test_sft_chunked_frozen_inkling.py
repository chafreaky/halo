import inspect
import types
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from transformers.loss.loss_utils import ForCausalLMLoss

from halo.model_loading.liger.cross_entropy import build_lce_forward
from halo.models.head_transform import resolve_head_transform_spec
from halo.models.introspection.unwrapping import base_transformers_model
from halo.trainers.metrics.world_metrics import WorldMetrics
from halo.trainers.sft import DistributedSFTTrainer, _record_loss_metrics


class _CudaMarkedTensor(torch.Tensor):
    @staticmethod
    def __new__(cls):
        return torch.Tensor._make_subclass(cls, torch.empty((1, 4), dtype=torch.long), False)

    @property
    def device(self):
        return torch.device("cuda")


class _Backbone(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(17, 8, dtype=torch.bfloat16)
        self.lora_scale = torch.nn.Parameter(torch.ones((), dtype=torch.bfloat16))

    def forward(
        self, input_ids=None, attention_mask=None, position_ids=None, inputs_embeds=None, use_cache=None, cache=None
    ):
        hidden = (self.embed(input_ids) if inputs_embeds is None else inputs_embeds) * self.lora_scale
        return SimpleNamespace(
            last_hidden_state=hidden, cache=None, hidden_states=None, attentions=None, router_logits=None
        )


class Inkling2LoopForCausalLM(torch.nn.Module):
    def __init__(self, *, train_head=False):
        super().__init__()
        self.config = SimpleNamespace(
            model_type="inkling2_loop",
            final_logit_softcapping=30.0,
            unpadded_vocab_size=17,
            _halo_liger_applied_config={"cross_entropy": True, "fused_linear_cross_entropy": False},
        )
        self.model = _Backbone()
        self.lm_head = torch.nn.Linear(8, 17, bias=False, dtype=torch.bfloat16)
        self.lm_head.weight.requires_grad_(train_head)
        self.loss_function = ForCausalLMLoss
        self.forward = types.MethodType(build_lce_forward(), self)

    def get_output_embeddings(self):
        return self.lm_head


def _eligible_trainer():
    trainer = object.__new__(DistributedSFTTrainer)
    trainer.args = SimpleNamespace(use_liger_kernel=True, loss_type="nll", label_smoothing_factor=0.0)
    trainer.parallelism_config = SimpleNamespace(is_cp_mode=False)
    trainer._pp_runner = None
    trainer.aux_loss_enabled = False
    trainer.label_smoother = None
    trainer.compute_loss_func = None
    trainer.get_tp_size = lambda: 1
    return trainer


def test_training_forward_matches_native_loss_and_hidden_gradient_and_exposes_liger_metrics():
    torch.manual_seed(17)
    model = Inkling2LoopForCausalLM()
    input_ids = torch.randint(0, 17, (2, 6))
    labels = input_ids.clone()
    labels[0, 2] = -100
    inputs = {"input_ids": input_ids, "labels": labels, "skip_logits": True}
    chunked = model(
        **inputs,
        _halo_chunked_frozen_head_ce=True,
        num_items_in_batch=9,
        return_token_accuracy=True,
    )
    assert chunked.logits is None
    assert chunked.chunked_loss_buffer_entropy is not None
    metrics = WorldMetrics()
    _record_loss_metrics(
        metrics,
        chunked,
        {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)},
        labels,
        None,
        training=True,
    )
    assert {"entropy", "mean_token_accuracy"} <= set(metrics._records)

    hidden = model.model.embed(input_ids)
    logits = model.lm_head(hidden).float()
    logits = torch.tanh(logits / 30.0) * 30.0
    expected = (
        F.cross_entropy(
            logits[:, :-1].reshape(-1, 17),
            labels[:, 1:].reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
        / 9
    )
    torch.testing.assert_close(chunked.loss, expected, rtol=2e-5, atol=2e-5)
    chunked.loss.backward()
    grad = model.model.embed.weight.grad.clone()

    model.zero_grad(set_to_none=True)
    ref_hidden = model.model.embed(input_ids)
    ref_logits = model.lm_head(ref_hidden).float()
    ref_logits = torch.tanh(ref_logits / 30.0) * 30.0
    ref_loss = (
        F.cross_entropy(
            ref_logits[:, :-1].reshape(-1, 17),
            labels[:, 1:].reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
        / 9
    )
    ref_loss.backward()
    torch.testing.assert_close(grad, model.model.embed.weight.grad, rtol=4e-5, atol=4e-5)


def test_logits_fallback_preserves_native_inkling_projection_and_softcap():
    torch.manual_seed(3)
    model = Inkling2LoopForCausalLM()
    model.train()
    base = base_transformers_model(model)
    assert resolve_head_transform_spec(type(base)).transform(base.config).vocab_size == 17
    assert "_halo_chunked_frozen_head_ce" in inspect.signature(base.forward).parameters
    input_ids = torch.randint(0, 17, (1, 4))
    output = model(input_ids=input_ids, skip_logits=False)
    expected = model.lm_head(model.model.embed(input_ids)).float()
    expected = torch.tanh(expected / 30.0) * 30.0
    torch.testing.assert_close(output.logits, expected)


def test_execution_gate_requires_plain_frozen_head_and_loss_only_inputs():
    trainer = _eligible_trainer()
    model = Inkling2LoopForCausalLM()
    model.train()
    inputs = {
        "input_ids": _CudaMarkedTensor(),
        "labels": torch.ones(1, 4, dtype=torch.long),
        "skip_logits": True,
    }
    assert trainer._use_chunked_frozen_inkling_head(model, inputs, return_outputs=False)
    assert not trainer._use_chunked_frozen_inkling_head(model, inputs, return_outputs=True)
    assert not trainer._use_chunked_frozen_inkling_head(model, inputs | {"pixel_values": torch.zeros(1)}, False)
    assert not trainer._use_chunked_frozen_inkling_head(Inkling2LoopForCausalLM(train_head=True), inputs, False)


def test_instance_dispatch_preserves_ordinary_forward_and_is_idempotent():
    trainer = _eligible_trainer()
    model = Inkling2LoopForCausalLM()
    model.train()
    calls = []

    def original_forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        past_key_values=None,
        **kwargs,
    ):
        calls.append(kwargs.copy())
        calls.append(
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "position_ids": position_ids,
                "inputs_embeds": inputs_embeds,
                "labels": labels,
                "use_cache": use_cache,
                "past_key_values": past_key_values,
            }
        )
        return "original"

    model.forward = types.MethodType(original_forward, model)
    original_signature = inspect.signature(model.forward)
    inputs = {
        "input_ids": _CudaMarkedTensor(),
        "labels": torch.ones(1, 4, dtype=torch.long),
    }
    assert trainer._use_chunked_frozen_inkling_head(model, inputs, return_outputs=False)
    assert trainer._install_inkling_chunked_forward(model)
    assert trainer._install_inkling_chunked_forward(model)
    assert inspect.signature(model.forward) == original_signature
    ids = torch.ones(1, 2, dtype=torch.long)
    attention = torch.ones_like(ids)
    assert model.forward(
        input_ids=ids, attention_mask=attention, use_cache=True, past_key_values="cache", pixel_values="images"
    ) == "original"
    assert len(calls) == 2
    assert calls[0] == {"pixel_values": "images"}
    assert calls[1]["input_ids"] is ids
    assert calls[1]["attention_mask"] is attention
    assert calls[1]["use_cache"] is True
    assert calls[1]["past_key_values"] == "cache"

    explicitly_disabled = inputs | {"skip_logits": False}
    assert not trainer._use_chunked_frozen_inkling_head(model, explicitly_disabled, return_outputs=False)
    assert model.forward(skip_logits=False, pixel_values="images") == "original"
    assert calls[-2]["skip_logits"] is False


def test_unrelated_model_does_not_get_a_dispatcher():
    trainer = _eligible_trainer()
    model = torch.nn.Linear(4, 4)
    forward = model.forward
    inputs = {
        "input_ids": _CudaMarkedTensor(),
        "labels": torch.ones(1, 4, dtype=torch.long),
    }
    assert not trainer._use_chunked_frozen_inkling_head(model, inputs, return_outputs=False)
    assert model.forward == forward
    assert not hasattr(model, "_halo_chunked_forward_dispatch")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
