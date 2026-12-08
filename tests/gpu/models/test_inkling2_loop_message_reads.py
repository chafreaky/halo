#!/usr/bin/env python
"""Mini's loop layers read distinct queries from one normalized previous-pass stack."""

import functools
from types import SimpleNamespace

import torch
from torch.utils.checkpoint import checkpoint
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopMessageAttentionResidual

from halo.model_loading.dtype import configure_float32_matmul_precision
from halo.models.families import inkling2
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log


def check_loop_reads(device):
    inkling2.apply_inkling2_patches()
    config = SimpleNamespace(loop_layer_index_start=6, loop_layer_index_end=18, hidden_size=2304)
    message = Inkling2LoopMessageAttentionResidual(config).to(device)
    owner = SimpleNamespace(training=True, message_input=message)
    gen = torch.Generator(device=device).manual_seed(747)
    torch.nn.init.normal_(message.query, generator=gen)
    shape = (1, 256, config.hidden_size)
    blocks = torch.randn(*shape, device=device, dtype=torch.bfloat16, generator=gen).unsqueeze(-2).requires_grad_()
    partial = torch.randn(*shape, device=device, dtype=torch.bfloat16, generator=gen).requires_grad_()
    incoming = torch.randn(12, 1, 256, 4, config.hidden_size, device=device, generator=gen)

    def read(model):
        return tuple(model.message_input(blocks, partial, index) for index in range(message.query.size(0)))

    def measure(forward):
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated(device)
        outputs = forward(owner)
        retained = torch.cuda.memory_allocated(device) - before
        grads = torch.autograd.grad(outputs, (blocks, partial, message.query), incoming.unbind())
        return tuple(out.detach().cpu() for out in outputs), tuple(grad.cpu() for grad in grads), retained

    scoped = inkling2._loop_message_scope(read, type(message.norm).forward)
    for forward in (read, scoped):
        torch.autograd.grad(forward(owner), (blocks, partial, message.query), incoming.unbind())
    reference, expected, baseline_bytes = measure(read)
    actual, gradients, shared_bytes = measure(scoped)
    for a, b in zip(actual, reference, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    torch.testing.assert_close(gradients[2], expected[2], rtol=0, atol=0)
    for a, b in zip(gradients[:2], expected[:2], strict=True):
        # Sharing the fp32 graph casts the sum of the twelve contributions to bf16 once.
        rel_l2 = (a.float() - b.float()).norm() / b.float().norm()
        assert rel_l2 < 2 * torch.finfo(torch.bfloat16).eps, rel_l2
        log(f"Relative L2 input-gradient difference {rel_l2.item():.6f}")
    stack_bytes = blocks.shape[1] * 2 * config.hidden_size * 4
    assert baseline_bytes - shared_bytes >= (message.query.size(0) - 1) * stack_bytes
    log(f"12 message reads at 256 tokens retained {baseline_bytes:,} and {shared_bytes:,} CUDA bytes.")


def check_checkpointed_messages(device):
    previous = torch.get_float32_matmul_precision()
    previous_cudnn = torch.backends.cudnn.allow_tf32
    try:
        configure_float32_matmul_precision()
        log(
            f"Training matmul precision {torch.get_float32_matmul_precision()} (previously {previous}); "
            f"CUDA FP32 {torch.backends.cuda.matmul.fp32_precision}; autocast {torch.is_autocast_enabled('cuda')}."
        )
        _check_checkpointed_messages(device)
    finally:
        torch.set_float32_matmul_precision(previous)
        torch.backends.cudnn.allow_tf32 = previous_cudnn


def _check_checkpointed_messages(device):
    inkling2.apply_inkling2_patches()
    config = SimpleNamespace(loop_layer_index_start=0, loop_layer_index_end=12, hidden_size=2304)
    message = Inkling2LoopMessageAttentionResidual(config).to(device)
    layer = torch.nn.Identity()
    layer.gradient_checkpointing = True
    owner = SimpleNamespace(
        training=True,
        gradient_checkpointing=True,
        message_input=message,
        config=config,
        layers=[layer] * config.loop_layer_index_end,
    )
    gen = torch.Generator(device=device).manual_seed(91)
    torch.nn.init.normal_(message.query, generator=gen)
    shape = (1, 256, config.hidden_size)
    prior = torch.randn(*shape, device=device, dtype=torch.bfloat16, generator=gen).unsqueeze(-2).requires_grad_()
    partial = torch.randn(*shape, device=device, dtype=torch.bfloat16, generator=gen).requires_grad_()
    direction = torch.randn(*shape[:-1], 4, shape[-1], device=device, generator=gen)
    observed = []

    def ordinary(function, *inputs):
        observed.append(tuple(tuple(t.shape) for t in inputs))
        return checkpoint(function, *inputs, use_reentrant=True)

    compact = inkling2._checkpoint_message(ordinary)

    def measure(checkpoint_fn):
        observed.clear()
        layer._gradient_checkpointing_func = checkpoint_fn

        def consume(hidden, blocks, messages):
            return (messages * direction).sum()

        def read(model):
            return torch.stack(
                [
                    checkpoint_fn(consume, partial, prior, model.message_input(prior, partial, i))
                    for i in range(config.loop_layer_index_end)
                ]
            )

        before = torch.cuda.memory_allocated(device)
        values = inkling2._loop_message_scope(read, type(message.norm).forward)(owner)
        retained = torch.cuda.memory_allocated(device) - before
        values.sum().backward()
        grads = [t.grad.detach().cpu() for t in (prior, partial, message.query)]
        for t in (prior, partial, message.query):
            t.grad = None
        return values.detach().cpu(), grads, retained, list(observed)

    for path in (ordinary, compact):
        measure(path)
    expected, old_grads, old_bytes, ordinary_inputs = measure(ordinary)
    actual, new_grads, new_bytes, compact_inputs = measure(compact)
    message_bytes = direction.numel() * direction.element_size()
    log(
        f"The 12 decoder checkpoints retained {old_bytes:,} and {new_bytes:,} CUDA bytes; "
        f"one dense message occupies {message_bytes:,}. "
        f"Ordinary and candidate checkpoint input shapes: {set(ordinary_inputs)}, {set(compact_inputs)}."
    )
    prefix = (tuple(partial.shape), tuple(prior.shape))
    seq = shape[1]
    assert ordinary_inputs == [(*prefix, tuple(direction.shape))] * config.loop_layer_index_end
    assert compact_inputs == [(*prefix, (1, seq, 4, 2), (1, seq, 2, config.hidden_size))] * config.loop_layer_index_end
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for old, new in zip(old_grads, new_grads, strict=True):
        torch.testing.assert_close(new, old, rtol=0.01, atol=0.01)
    assert old_bytes - new_bytes >= (config.loop_layer_index_end - 1) * message_bytes


@gpu_test_main(exact_world_size=1, prefix="inkling2_loop_message_reads", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "recurrent_stack_memory_and_gradients", functools.partial(check_loop_reads, ctx.device))
    record_check(checks, "checkpointed_message_factors", functools.partial(check_checkpointed_messages, ctx.device))
    return {"checks": checks}


if __name__ == "__main__":
    run()
