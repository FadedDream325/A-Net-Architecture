import argparse
from pathlib import Path
from statistics import mean
import json
import subprocess
import sys

STAGE2_FILES = ["json_encoder.py", "unittest_case.py"]
STAGE3_FILES = ["argparse.py", "dataclasses.py", "functools.py"]
MAP = {"text-math": (0, 1, 0), "text-code": (0, 0, 1), "code-math": (0, 1, 1), "separate": (0, 1, 2)}
REFERENCE = (8, False, MAP["text-math"])

def rows(directory):
    return [(p.parent.name, json.loads(line)) for p in sorted(directory.glob("*/raw_runs.jsonl"))
            for line in p.read_text(encoding="utf-8").splitlines() if line]

def knobs(record):
    c = record["shared_depth_config"]
    return c["shared_blocks"], c["task_embedding"], tuple(c["workflow_map"])

def run(name, arch, config, seeds, steps, eval_steps, files, out):
    if (out / "raw_runs.jsonl").exists():
        records = [json.loads(line) for line in (out / "raw_runs.jsonl").read_text().splitlines()]
        if sorted(r["seed"] for r in records) == sorted(seeds):
            print(f"Already complete: {name}", flush=True)
            return
        raise RuntimeError(f"Partial run in {out}; preserve it and choose a new output path.")
    out.mkdir(parents=True, exist_ok=True)
    argv = ["-m", "experiments.anet_v2.lang50m.run", "--archs", arch, "--steps", str(steps),
            "--eval-steps", *map(str, eval_steps), "--paired-batches", "--seeds", *map(str, seeds),
            "--batch", "16", "--seq", "128", "--lr", "0.0003", "--chars-per-task", "1500000",
            ]
    if files:
        argv += ["--heldout-code-files", *files]
    if config:
        shared, embedding, mapping = config
        argv += ["--shared-blocks", str(shared), "--workflow-map", *map(str, mapping)]
        if embedding:
            argv.append("--task-embedding")
    (out / "command.json").write_text(json.dumps({"name": name, "python_args": argv + ["--out-dir", "."]},
                                                indent=2) + "\n", encoding="utf-8")
    print(f"{name}: {config}, steps={steps}, seeds={seeds} heldout={files}", flush=True)
    subprocess.run([sys.executable, *argv, "--out-dir", str(out)], check=True)

def save(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

def stage1(root):
    for depth in (8, 4, 6, 10):
        for emb in (False, True):
            label = f"s{depth}-{'on' if emb else 'off'}"
            run(label, "anet_shared_depth", (depth, emb, MAP["text-math"]),
                [2026], 144, [72, 144], [], root / "stage1" / label)

def stage2(root):
    stage1 = rows(root / "stage1")
    assert len(stage1) == 8 and len({knobs(r) for _, r in stage1}) == 8
    assert all(r["steps"] == 144 and r["seed"] == 2026 for _, r in stage1)
    label, best = min(stage1, key=lambda item: item[1]["bits_per_byte_mean"])
    s, embedding, _ = knobs(best)
    configs = {route: (s, embedding, mapping) for route, mapping in MAP.items()}
    for name, config in {
        "screen-winner-embedding-toggle": (s, not embedding, MAP["text-math"]),
        "current-shared-depth": REFERENCE,
        "high-sharing-efficiency": (10, False, MAP["text-math"]),
    }.items():
        if config not in configs.values():
            configs[name] = config
    save(root / "stage2_plan.json", {
        "stage1_winner": label, "stage1_winner_bpc": best["bits_per_byte_mean"],
        "configs": configs, "heldout": STAGE2_FILES, "steps": 192, "seeds": [2026, 2027],
    })
    for name, config in configs.items():
        run(name, "anet_shared_depth", config, [2026, 2027], 192, [192], STAGE2_FILES, root / "stage2" / name)

def stage3(root):
    plan = json.loads((root / "stage2_plan.json").read_text())
    grouped = {label: [] for label in plan["configs"]}
    for label, r in rows(root / "stage2"):
        grouped[label].append(r)
    scores = {}
    for label, group in grouped.items():
        assert sorted(r["seed"] for r in group) == [2026, 2027]
        assert all(r["steps"] == 192 and sorted(r["heldout_code_bpc"]) == sorted(STAGE2_FILES) for r in group)
        config = knobs(group[0])
        assert all(knobs(r) == config for r in group)
        scores[label] = {
            "config": config,
            "bpc": mean(r["bits_per_byte_mean"] for r in group),
            "file_macro_bpc": mean(mean(r["heldout_code_bpc"].values()) for r in group),
            "unique": group[0]["params"]["unique_trainable"],
        }
    bpc_winner = min(scores, key=lambda label: scores[label]["bpc"])
    best = scores[bpc_winner]
    shortlist = [
        label for label, v in scores.items()
        if v["bpc"] <= best["bpc"] + 0.015 and v["file_macro_bpc"] <= best["file_macro_bpc"] + 0.030
    ]
    chosen = min(shortlist, key=lambda label: (scores[label]["unique"], scores[label]["bpc"]))
    finalists = [
        ("transformer12", "transformer37", None),
        ("current-shared-depth", "anet_shared_depth", REFERENCE),
    ]
    if scores[chosen]["config"] != REFERENCE:
        finalists.append(("selected-shared-depth", "anet_shared_depth", scores[chosen]["config"]))
    save(root / "stage3_plan.json", {
        "stage2_bpc_winner": bpc_winner, "stage2_scores": scores, "stage2_shortlist": shortlist,
        "chosen": chosen, "finalists": finalists, "heldout": STAGE3_FILES, "steps": 900, "seeds": [2031, 2032, 2033],
        "selection": "Within 0.015 macro BPC and 0.030 file-macro BPC of macro-BPC leader, then minimize unique parameters.",
    })
    print(f"Stage 2 selected {chosen}, shortlist {shortlist}", flush=True)
    for offset, seed in enumerate((2031, 2032, 2033)):
        for label, arch, config in finalists[offset % len(finalists):] + finalists[:offset % len(finalists)]:
            run(label, arch, config, [seed], 900, [192, 384, 768, 900], STAGE3_FILES,
                root / "stage3" / f"{label}-s{seed}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=["stage1", "stage2", "stage3"])
    a = p.parse_args()
    {"stage1": stage1, "stage2": stage2, "stage3": stage3}[a.stage](a.root)
