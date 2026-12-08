"""Check gate staging against the previous Halo mix. Pass a combined-patched checkout and --cpu or --cuda."""

import argparse
import ast
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import torch
from torch import nn


def load(repo, file, names, namespace):
    p = repo / file
    tree = ast.parse(p.read_text())
    tree.body = [n for n in tree.body if getattr(n, "name", None) in names]
    exec(compile(tree, str(p), "exec"), namespace)


def exact(left, right):
    assert left.dtype == right.dtype
    bits = torch.int16 if left.dtype == torch.bfloat16 else torch.int32
    torch.testing.assert_close(
        left.contiguous().view(bits), right.contiguous().view(bits), rtol=0, atol=0
    )


def main(repo, device):
    ns = dict(torch=torch, nn=nn)
    if device == "cuda":
        import sys

        sys.path.insert(0, str(repo))
        from halo.kernels import gated_residual as mix
        from halo.kernels import inkling_gate_pair as pair

        ns["inkling2_message_gate_mix"] = mix.inkling2_message_gate_mix
        ns["pack_gate_pair"] = pair.pack_gate_pair
        pair.STAGE_GATE_PAIR = True
        assert torch.cuda.get_device_capability() == (12, 0)
    else:
        load(
            repo,
            "halo/kernels/gated_residual.py",
            {
                "_message_gate_layout",
                "inkling2_message_gate_mix",
                "_inkling2_message_gate_mix_eager",
            },
            ns,
        )
        load(
            repo,
            "halo/kernels/inkling_gate_pair.py",
            {"_PackPair", "pack_gate_pair"},
            ns,
        )

        def cpu_pack(ctx, l, r):
            ctx.width = l.shape[-1]
            return torch.cat((l, r), dim=-1).bfloat16()

        ns["_PackPair"].forward = staticmethod(cpu_pack)
    load(
        repo,
        "halo/models/families/inkling2.py",
        {"_gate_projection", "_message_gate_forward", "_has_module_hooks"},
        ns,
    )

    class Gate(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.norm = nn.RMSNorm(width, elementwise_affine=False)
            self.down_proj = nn.Linear(2 * width, 64, bias=False, dtype=torch.bfloat16)
            self.forget_gate_proj = nn.Linear(
                64, width, bias=False, dtype=torch.bfloat16
            )
            self.message_gate_proj = nn.Linear(
                64, width, bias=False, dtype=torch.bfloat16
            )

        def forward(self, h, m):
            return ns["_message_gate_forward"](self, h, m)

    ns["STAGE_GATE_PAIR"] = True
    torch.manual_seed(421)
    for shape in (
        (2, 7, 128),
        (1, 17, 2304),
        *(([(8, 1024, 2304)]) if device == "cuda" else []),
    ):
        b, s, w = shape
        g = Gate(w).to(device)
        h = torch.randn(b, s, 3, w, device=device).requires_grad_()
        m = torch.randn(b, s, 4, w, device=device).requires_grad_()
        grad = torch.randn(shape, device=device)
        full = lambda: (h, m, *g.parameters())

        def run(pair_enabled, logits_enabled, hook=False, mode="first"):
            ns.update(STAGE_GATE_PAIR=pair_enabled, _STAGE_GATE_LOGITS=logits_enabled)
            flags = {"packed": False, "projected": False}
            pack = ns["pack_gate_pair"]
            blend = ns["inkling2_message_gate_mix"]

            def record_pack(*args):
                r = pack(*args)
                flags["packed"] = (
                    r.grad_fn is not None and "PackPair" in type(r.grad_fn).__name__
                )
                return r

            def record_mix(*args, **kwargs):
                assert (
                    args[2].dtype
                    == args[3].dtype
                    == (
                        torch.bfloat16
                        if kwargs.get("projection_outputs")
                        else torch.float32
                    )
                )
                r = blend(*args, **kwargs)
                flags["projected"] = kwargs.get("projection_outputs", False)
                if device == "cuda":
                    assert "Inkling2MessageGateMix" in type(r.grad_fn).__name__
                return r

            with ExitStack() as stack:
                if device == "cpu":
                    # Real CPU arithmetic, while forcing only the outer guards to exercise dispatch.
                    stack.enter_context(
                        patch.object(torch.Tensor, "is_cuda", property(lambda _: True))
                    )
                if hook:
                    stack.enter_context(
                        g.forget_gate_proj.register_forward_hook(lambda *args: None)
                    )
                stack.enter_context(
                    patch.dict(
                        ns,
                        {
                            "inkling2_message_gate_mix": record_mix,
                            "pack_gate_pair": record_pack,
                        },
                    )
                )
                out = g(h.unbind(-2)[1], m.unbind(-2)[2])
                assert flags == dict(
                    packed=pair_enabled, projected=logits_enabled and not hook
                ), flags
                dy = (
                    grad
                    if mode != "expanded"
                    else torch.ones((), device=device).expand_as(grad)
                )
                grads = torch.autograd.grad(
                    out, full(), dy, create_graph=mode == "higher"
                )
                if mode == "higher":
                    second = torch.autograd.grad(
                        grads[0], full(), torch.ones_like(grads[0]), allow_unused=True
                    )
                    grads = (*grads, *(v for v in second if v is not None))
                return [t.detach() for t in (out, *grads)]

        for mode in ("first", "higher", "expanded") if s < 100 else ("first",):
            ref = run(False, False, mode=mode)
            for p, l, hook in (
                (False, True, False),
                (True, False, False),
                (True, True, False),
                (True, True, True),
            ):
                new = run(p, l, hook, mode)
                for x, y in zip(ref, new, strict=True):
                    exact(x, y)
        print(
            shape,
            "passed raw outputs, parameter/input gradients, flags and projection hooks",
            flush=True,
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", type=Path, required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--cpu", action="store_true")
    g.add_argument("--cuda", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(1)
    main(a.repo, "cuda" if a.cuda else "cpu")
