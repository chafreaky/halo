"""Screen a CTA launch-order permutation while preserving each output tile and its reduction."""
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
import tempfile

import rtx_grouped_pipeline_screen as bench

GROUPS = (2, 4, 8)
ANCHOR = "    row_start = prev_end + local_tile * BM"
ORDER = """    num_rows = end // BM - prev_end // BM + 1
    local_flat = local_tile * col_tiles + col_tile
    group_first = (local_tile // {group}) * {group}
    group_size = tl.minimum(num_rows - group_first, {group})
    in_group = local_flat - group_first * col_tiles
    local_tile = group_first + in_group % group_size
    col_tile = in_group // group_size
"""


def verify_order():
    for group in GROUPS:
        for nr in range(1, 68):
            for nc in (1, 9, 18, 32):
                seen = set()
                for flat in range(nr * nc):
                    start = (flat // nc // group) * group
                    width = min(nr - start, group)
                    local = flat - start * nc
                    seen.add((start + local % width, local // width))
                assert seen == {(m,n) for m in range(nr) for n in range(nc)}


def make_variant(original, directory, group):
    text = Path(original.__file__).read_text()
    assert text.count(ANCHOR) == 1
    name = f"expert_order_{group}"
    path = directory / (name + ".py")
    path.write_text(text.replace(ANCHOR, ORDER.format(group=group) + ANCHOR))
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    verify_order()
    if len(sys.argv) == 1:
        return
    import torch
    from halo.kernels import grouped_mm_sm120 as original

    assert torch.cuda.device_count() == 1 and "RTX PRO 6000" in torch.cuda.get_device_name()
    bench.TOKENS = 2048 * 5
    counts = bench._counts(torch)
    offsets = torch.tensor(counts, device="cuda",dtype=torch.int32).cumsum(0,dtype=torch.int32)
    rows = sum(counts)
    assert rows == 81920
    results = {}
    with tempfile.TemporaryDirectory() as temporary:
        modules = {"baseline":original, **{str(g):make_variant(original,Path(temporary),g) for g in GROUPS}}
        for name, k in (("gate_up",2304),("down",1152)):
            generator = torch.Generator(device="cuda").manual_seed(1042+k)
            options = dict(device="cuda", dtype=torch.bfloat16,generator=generator)
            weight = torch.randn(128,k,2304,**options)
            for direction, rhs in (("forward",weight),("dx",weight.transpose(1,2))):
                lhs = torch.randn(rows,rhs.shape[1],**options)
                ops = {key:(lambda m=m: m._run_grouped_mm(lhs,rhs,offsets)) for key,m in modules.items()}
                expected = ops["baseline"]()
                for key in modules.keys() - {"baseline"}:
                    assert torch.equal(ops[key]().view(torch.int16),expected.view(torch.int16)), (name,direction,key)
                del expected
                results[f"{name}_{direction}"] = bench._time_interleaved(torch,ops)
    Path(sys.argv[1]).write_text(json.dumps({"rows":rows,"counts":counts,"raw_word_parity":True,"cases":results},indent=2)+"\n")


if __name__ == "__main__":
    main()
