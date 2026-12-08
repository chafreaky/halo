"""Measure the gate-pair gradient and its two native RMSNorm consumers together."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
import triton
import triton.language as tl
from halo.kernels.inkling_gate_pair import _PackPair
from rtx_grouped_pipeline_screen import _time_interleaved


@triton.jit
def _unpack(G, L, R, N, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    source = i + (i // WIDTH) * WIDTH
    tl.store(L + i, tl.load(G + source, i<N, 0).to(tl.float32), i<N)
    tl.store(R + i, tl.load(G + source + WIDTH, i<N, 0).to(tl.float32), i<N)


def contiguous_halves(g):
    return tuple(x.to(torch.float32, memory_format=torch.contiguous_format) for x in g.chunk(2,dim=-1))


def fused_halves(g):
    if not g.is_contiguous() or torch.is_grad_enabled() and g.requires_grad:
        return contiguous_halves(g)
    width = g.shape[-1]//2
    l,r = (torch.empty((*g.shape[:-1],width),device=g.device,dtype=torch.float32) for _ in range(2))
    _unpack[(triton.cdiv(l.numel(),256),)](g,l,r,l.numel(),width,BLOCK=256)
    return l,r


def test(shape):
    width = shape[-1]
    device = torch.device("cuda")
    a,b = (torch.randn(shape,device=device,requires_grad=True) for _ in range(2))
    norms = [torch.nn.functional.rms_norm(x,(width,),eps=1e-6) for x in (a,b)]
    assert all("FusedRmsNormBackward" in t.grad_fn.name() for t in norms)
    ctx = SimpleNamespace(width=width)
    arms = {"baseline":lambda g:_PackPair.backward(ctx,g),"split_cast":contiguous_halves,"fused_split_cast":fused_halves}
    g = torch.randn((*shape[:-1],2*width),device=device,dtype=torch.bfloat16)
    g[...,0] = -0.
    for grad in (g,g.transpose(0,1).contiguous().transpose(0,1),g[0:1].expand_as(g)):
        dy = arms["baseline"](grad)
        dx = torch.autograd.grad(norms,(a,b),dy,retain_graph=True)
        for op in arms.values():
            got = op(grad)
            got_dx = torch.autograd.grad(norms,(a,b),got,retain_graph=True)
            assert all(torch.equal(x.contiguous().view(torch.int32),y.contiguous().view(torch.int32)) for x,y in zip((*dy,*dx),(*got,*got_dx)))
    def full(op):
        return torch.autograd.grad(norms,(a,b),op(g),retain_graph=True)
    return _time_interleaved(torch,{k:(lambda op=fn:full(op)) for k,fn in arms.items()})


if __name__=="__main__":
    assert torch.cuda.device_count()==1 and "RTX PRO 6000" in torch.cuda.get_device_name()
    torch.manual_seed(42)
    results = {str(s):test(s) for s in [(1,2048,2304),(5,2048,2304)]}
    Path(sys.argv[1]).write_text(json.dumps(results,indent=2)+"\n")
