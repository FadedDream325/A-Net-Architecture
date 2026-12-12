from pathlib import Path
import json
import sys

root = Path(sys.argv[1])
heldout = json.loads((root / "stage3_plan.json").read_text())["heldout"]
data = Path("experiments/anet_v2/lang50m/data")
train = b"\n".join(p.read_bytes() for p in sorted(data.glob("*.py")) if p.name not in heldout)
files = {name: (data / name).read_bytes() for name in heldout}
MASK = (1 << 64) - 1
BASE = 257

def hashes(raw, width):
    value = 0
    for byte in raw[:width]:
        value = (value * BASE + byte) & MASK
    yield value
    power = pow(BASE, width - 1, 1 << 64)
    for index in range(width, len(raw)):
        value = ((value - raw[index - width] * power) * BASE + raw[index]) & MASK
        yield value

assert list(hashes(b"abcab", 2))[0] == list(hashes(b"abcab", 2))[-1]
result = {}
for width in (64, 128, 256):
    train_hashes = set(hashes(train, width))
    result[str(width)] = {}
    for name, raw in files.items():
        matches = sum(1 for i, h in enumerate(hashes(raw, width))
                      if h in train_hashes and raw[i:i + width] in train)
        result[str(width)][name] = {"overlapping_windows": matches, "total_windows": len(raw) - width + 1}
(root / "final_holdout_overlap.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
