from pathlib import Path
from statistics import mean, median
from collections import defaultdict
import hashlib
import json
import subprocess
import sys

if len(sys.argv) != 3:
    raise SystemExit("Usage: summarize_study.py RUN_DIRECTORY NEW_SUMMARY_JSON")
root = Path(sys.argv[1])
output = Path(sys.argv[2])
if output.exists():
    raise SystemExit(f"Output already exists: {output}")

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")

def get_rows(stage):
    groups = defaultdict(list)
    for f in sorted((root / stage).glob("*/raw_runs.jsonl")):
        command = read_json(f.with_name("command.json"))
        for line in f.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            label = command["name"]
            labels = [x for x in groups[label] if x["seed"] == row["seed"]]
            assert not labels, (stage, label, row["seed"])
            groups[label].append(row)
    return {name: sorted(rows, key=lambda row: row["seed"]) for name, rows in groups.items()}

def verify_runs(group, seeds, steps, files=None, checkpoints=None):
    assert sorted(r["seed"] for r in group) == seeds
    for r in group:
        assert r["steps"] == steps and r["batch"] == 16 and r["seq"] == 128 and r["lr"] == 0.0003
        assert r["train_batch_seed"] == r["seed"] and r["validation_batch_seed"] == 0
        assert abs(mean(r["bits_per_byte"].values()) - r["bits_per_byte_mean"]) < 1e-12
        assert r["bpc_curve"][-1]["bits_per_byte"] == r["bits_per_byte"]
        if checkpoints:
            assert [pt["step"] for pt in r["bpc_curve"]] == checkpoints
        if files:
            assert r["code_split"] == "named_files"
            assert set(r["heldout_code_bpc"]) == set(files)
            assert r["heldout_code_sha256"] == {name: sha(code[name]) for name in files}
            assert r["code_training_source_sha256"] == sha(b"\n".join(blob for name, blob in code.items() if name not in files))

def metrics(rows):
    return {
        "config": rows[0].get("shared_depth_config"),
        "mean_bpc": mean(r["bits_per_byte_mean"] for r in rows),
        "domain_bpc": {task: mean(r["bits_per_byte"][task] for r in rows) for task in ("text", "code", "math")},
        "file_bpc": {f: mean(r["heldout_code_bpc"][f] for r in rows) for f in rows[0].get("heldout_code_bpc", {})},
        "unique_params": rows[0]["params"]["unique_trainable"],
        "active_params": rows[0]["params"]["active_parameters_one_forward"],
        "median_train_seconds": median(r["train_seconds"] for r in rows),
        "median_train_tokens_per_second": median(r["steps"] * r["batch"] * r["seq"] / r["train_seconds"] for r in rows),
        "median_train_peak_gib": median(r["train_peak_allocated_bytes"] / 2**30 for r in rows),
        "max_train_peak_gib": max(r["train_peak_allocated_bytes"] / 2**30 for r in rows),
        "median_text_batch1_p50_ms": median(r["latency_batch1"]["p50_us"] / 1000 for r in rows),
        "median_text_batch16_p50_ms": median(r["latency_batch"]["p50_us"] / 1000 for r in rows),
        "macro_bpc_curve": {str(entry["step"]): mean(mean(r["bpc_curve"][i]["bits_per_byte"].values()) for r in rows)
                            for i, entry in enumerate(rows[0]["bpc_curve"])},
        "per_seed_bpc": {str(row["seed"]): row["bits_per_byte_mean"] for row in rows},
    }

def report_stats(groups):
    metrics_by_group = {name: metrics(group) for name, group in groups.items()}
    for vals in metrics_by_group.values():
        if vals["file_bpc"]:
            vals["file_macro_bpc"] = mean(vals["file_bpc"].values())
            vals["domain_macro_with_file_macro_code"] = mean(
                [vals["domain_bpc"]["text"], vals["file_macro_bpc"], vals["domain_bpc"]["math"]]
            )
    return metrics_by_group

plans = {n: read_json(root / f"{n}_plan.json") for n in ("stage2", "stage3")}
data = Path("experiments/anet_v2/lang50m/data")
code = {p.name: p.read_bytes() for p in sorted(data.glob("*.py"))}
assert not (set(plans["stage2"]["heldout"]) & set(plans["stage3"]["heldout"]))
s1, s2, s3 = (get_rows(s) for s in ("stage1", "stage2", "stage3"))
assert len(s1) == 8 and set(s2) == set(plans["stage2"]["configs"])
assert set(s3) == {x[0] for x in plans["stage3"]["finalists"]}
for group in s1.values():
    verify_runs(group, [2026], 144, checkpoints=[72,144])
for group in s2.values():
    verify_runs(group, [2026,2027], 192, plans["stage2"]["heldout"], [192])
for group in s3.values():
    verify_runs(group, [2031,2032,2033], 900, plans["stage3"]["heldout"], [192,384,768,900])
m1, m2, m3 = map(report_stats, (s1, s2, s3))
for label, vals in m3.items():
    vals["delta_vs_transformer_by_seed"] = {
        seed: score - m3["transformer12"]["per_seed_bpc"][seed] for seed, score in vals["per_seed_bpc"].items()
    }

summary = {
    "base_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    "protocol": {
        "gpu": "GeForce RTX 5060 Laptop GPU, 8 GB", "driver": "621.47",
        "torch": "2.14.1+cu130", "python": "3.14.6", "batch": 16, "seq": 128,
        "train_bytes_per_domain": 1350000, "validation_bytes_per_domain": 150000,
        "warmup_updates": 2, "validation_batch_seed": 0, "learning_rate": 0.0003,
        "bench": "CUDA-event P50, warmed full-sequence forward, text task only, 20 repetitions per batch",
    },
    "final_code_holdout_overlap": read_json(root / "final_holdout_overlap.json"),
    "source_sha256": {p.name: sha(p.read_bytes()) for p in sorted(data.iterdir()) if p.is_file()},
    "plans": plans,
    "stages": {"stage1": m1, "stage2": m2, "stage3": m3},
    "n_runs": {k: sum(map(len, group.values())) for k, group in zip(("stage1","stage2","stage3"), (s1,s2,s3))},
}
write(output, summary)
for stage, metrics_by_group in summary["stages"].items():
    if stage != "stage1":
        print(stage)
        for name, vals in metrics_by_group.items():
            print(name, json.dumps(vals))
