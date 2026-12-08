"""Check the paired RTX diagnostic against all three stock recordings."""
import json
from pathlib import Path
import sys
import yaml

from scripts.benchmarks.reference.judging import (
    _digest_and_order_checks, check_finite_losses, check_loss_band, check_step1_loss,
)
from scripts.benchmarks.reference.rows import load_rows

run = Path(sys.argv[1])
config = yaml.safe_load((run / "bf16" / "config.yaml").read_text())
shape = f"{config['max_length']}x{config['per_device_train_batch_size']}"
references = run.parent / "rtx-stock-d1828363-01" / "official" / shape
stock = [json.loads((references / f"base-{i}" / "recording.json").read_text()) for i in (1, 2, 3)]
floor = load_rows()["inkling2-mini-sft-lora-1gpu"].get("loss_band_floor", {}).get(shape)
results = {}
for arm in ("bf16", "packed"):
    rec = json.loads((run / arm / "recording.json").read_text())
    checks = _digest_and_order_checks(stock, [rec])
    checks.update(
        finite_loss=check_finite_losses(stock, [rec]),
        step1_loss=check_step1_loss([ref["losses"][0] for ref in stock], [rec["losses"][0]]),
        loss_band=check_loss_band([ref["losses"] for ref in stock], rec["losses"], floor),
    )
    results[arm] = checks
print(json.dumps(results, indent=2))
