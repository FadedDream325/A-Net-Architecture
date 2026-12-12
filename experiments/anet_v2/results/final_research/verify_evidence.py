"""Read-only checks for the integrated A-Net v2 research evidence."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import mean
import json
import math

ROOT = Path(__file__).resolve().parents[4]
RESULTS = ROOT / "experiments/anet_v2/results"
FINAL = RESULTS / "final_research"
EXPECTED = {"bugfix_short_rerun": 6, "routing_depth_followup": 36,
            "routing_depth_extended": 24, "final_research": 31}

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def verify():
    listed = [line.split("  ", 1) for line in (FINAL / "SHA256SUMS.txt").read_text().splitlines()]
    evidence = {p.relative_to(ROOT).as_posix() for folder in EXPECTED
                for p in (RESULTS / folder).rglob("*")
                if p.is_file() and p != FINAL / "SHA256SUMS.txt"}
    assert {name for _, name in listed} == evidence and len(listed) == len(evidence)
    for expected, name in listed:
        assert digest(ROOT / name) == expected, name
    summary = read(FINAL / "summary.json")
    data = ROOT / "experiments/anet_v2/lang50m/data"
    for name, expected in summary["source_sha256"].items():
        assert digest(data / name) == expected, name

    counts = {}
    stage4_count = 0
    stage3 = {}
    for folder, count in EXPECTED.items():
        raw_files = sorted((RESULTS / folder).rglob("raw_runs.jsonl"))
        counts[folder] = sum(len(records(p)) for p in raw_files)
        assert counts[folder] == count, folder
        for path in raw_files:
            if path.with_name("config.json").exists():
                config = read(path.with_name("config.json"))["config"]
                rows = records(path)
                assert Counter((r["model"], r["seed"]) for r in rows) == Counter(
                    (model, seed) for model in config["models"] for seed in config["seeds"])
                for r in rows:
                    assert r["config"] == config and r["status"] == "ok"
                    assert r["train"]["steps"] == config["max_steps"]
                    assert len(r["test"]["per_task"]) == 3
                    assert math.isclose(r["test"]["mean"]["accuracy"],
                                        mean(r["test"]["per_task"][i]["accuracy"] for i in (0, 2)))
                stage4_count += len(rows)
            if folder == "final_research":
                args = read(path.with_name("command.json"))
                cli = args["python_args"]
                for r in records(path):
                    assert r["arch"] == cli[cli.index("--archs") + 1]
                    assert r["steps"] == int(cli[cli.index("--steps") + 1])
                    assert r["seed"] == r["train_batch_seed"] and r["validation_batch_seed"] == 0
                    if "heldout_code_sha256" in r:
                        assert r["heldout_code_sha256"] == {
                            name: digest(data / name) for name in r["heldout_code_bpc"]}
                        blobs = [p.read_bytes() for p in sorted(data.glob("*.py"))
                                 if p.name not in r["heldout_code_bpc"]]
                        assert sha256(b"\n".join(blobs)).hexdigest() == r["code_training_source_sha256"]
                    if r["steps"] == 900:
                        assert len(r["heldout_code_bpc"]) == 3
                        stage3.setdefault(args["name"], []).append(r)
    assert stage4_count == 46 and len(stage3) == 3
    for name, rows in stage3.items():
        assert {r["seed"] for r in rows} == {2031, 2032, 2033}
        result = summary["stages"]["stage3"][name]
        assert math.isclose(result["mean_bpc"], mean(r["bits_per_byte_mean"] for r in rows))
        assert math.isclose(result["file_macro_bpc"],
                            mean(mean(r["heldout_code_bpc"].values()) for r in rows))
    print(f"{sum(counts.values())} runs, {stage4_count} Stage 4 rows, {len(listed)} evidence checksums")

if __name__ == "__main__":
    verify()
