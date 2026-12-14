"""Recompute published R1-R4 headline results with the Python standard library."""

import argparse
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

PREDICTIONS_SHA256 = "6097909f8a11d359f91f9cf99977d1c779ac724791b49ac569bc958e0b78460a"


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def equal(calculated, archived, label):
    # JSON serializes tuples as arrays and numeric object keys as strings.
    require(json.loads(json.dumps(calculated, allow_nan=False)) == archived, f"{label} differs from the archive")


def close(left, right, label):
    require(math.isclose(left, right, rel_tol=1e-12, abs_tol=1e-12), f"{label} differs from the archive")


def manifest(path):
    data, sha = read(path)
    return {"data_manifest_sha256": sha, "data_files": data["files"]}


def paired_records(root, analyzer, provenance, new_pool=False):
    expected = {f"s{seed}_{variant}.json": (seed, variant)
                for seed in analyzer.SEEDS for variant in analyzer.VARIANTS}
    folder = root / "results" / "lm"
    require({path.name for path in folder.glob("*.json")} == expected.keys(), f"wrong record set in {folder}")
    records, hashes, seed_to_starts, starts_to_seed = {}, {}, {}, {}
    env = None
    for name, (seed, variant) in expected.items():
        path = folder / name
        raw = path.read_bytes()
        record = analyzer.r2.strict_json(raw) if new_pool else analyzer.strict_json(raw)
        row_env, starts = record["environment"], record["train_starts_sha256"]
        if env is None:
            env = row_env
        require(row_env == env, f"mixed environments at {path}")
        require(seed_to_starts.setdefault(seed, starts) == starts
                and starts_to_seed.setdefault(starts, seed) == seed, f"sampling mismatch at {path}")
        if new_pool:
            require(analyzer.r2.valid_digest(starts), f"invalid sampling hash at {path}")
            parameters = analyzer.expected_record(seed, variant, provenance, row_env, starts)
            analyzer.validate_evidence(root, record, parameters, None, portable=True)
        else:
            analyzer.validate_record(record, seed, variant, provenance)
        records[seed, variant] = record
        hashes[seed, variant] = hashlib.sha256(raw).hexdigest()
    return records, hashes, env


def verify(root):
    sys.path.insert(0, str(root))
    from experiments import evidence
    from round2 import analyze_lm as r2
    from round3 import analyze as r3
    from round4 import compare, effects

    r1 = evidence.analyze(read(root / "data/final_rows.json")[0])
    equal(r1, read(root / "results/evidence.json")[0], "R1 numerical evidence")
    printed = {name: round(group["metrics_mean"]["domain_macro"], 6) for name, group in r1["groups"].items()}
    print("R1 final domain-macro BPC:", printed)

    second = root / "round2"
    published, _ = read(second / "results/lm_analysis.json")
    r2_data = manifest(second / "data/manifest.json")
    source = {"source_commit": r2.SOURCE_COMMIT, "source_archive_sha256": r2.SOURCE_ARCHIVE_SHA,
              "model_sha256": r2.MODEL_SHA}
    r2_sha = r2.sha256(second / "train_pair.py")
    provenance = {**source, "trainer_sha256": r2_sha, **r2_data}
    equal(provenance, published["provenance"], "R2 provenance")
    records, hashes, env = paired_records(second, r2, provenance)
    pairs = [r2.paired_result(seed, records, hashes) for seed in r2.SEEDS]
    equal(pairs, published["pairs"], "R2 per-seed statistics")
    equal(r2.summarize_pairs(pairs), published["summary"], "R2 paired statistics")
    equal(env, published["environment"], "R2 environment")
    r2_macro = statistics.mean(point["difference_bpc"]["macro"] for point in pairs)
    print(f"R2 macro paired difference, 8+4 minus 10+2: {r2_macro:+.8f} BPC ({len(pairs)} seeds)")

    third = root / "round3"
    published, _ = read(third / "results/did.json")
    provenance = {**source, "trainer_sha256": r2.sha256(third / "train_eval.py"),
                  "r2_trainer_sha256": r2_sha, "data_old": manifest(third / "data/manifest.json"),
                  "data_new": r2_data}
    equal(provenance, published["provenance"], "R3 provenance")
    records, hashes, env = paired_records(third, r3, provenance, new_pool=True)
    pairs = [r3.build_pair(seed, records, hashes) for seed in r3.SEEDS]
    equal(pairs, published["pairs"], "R3 per-seed DID")
    equal(r3.summarize(pairs, r3.paired_windows(records)), published["summary"], "R3 DID statistics")
    equal(env, published["environment"], "R3 environment")
    print(f"R3 macro DID, new minus old: {statistics.mean(x['did']['macro'] for x in pairs):+.8f} BPC ({len(pairs)} seeds)")

    fourth = root / "round4"
    design, cells, records, provenance = compare.load_records(fourth)
    require(len(records) == 41 and sum(map(len, records.values())) == 123, "R4 trajectory count changed")
    comparison = compare.comparisons(design, cells, records)
    equal({**comparison, "provenance": provenance}, read(fourth / "results/comparison.json")[0],
          "R4 architecture comparisons")
    summary = effects.effects(comparison)
    published, _ = read(fourth / "results/effects.json")
    for key, value in summary.items():
        equal(value, published[key], f"R4 effects {key}")
    advantages = sum(row["delta_t_minus_a"]["mean"] > 0 for row in summary["comparisons"])
    print(f"R4 comparisons: {advantages}/{len(summary['comparisons'])} positive mean T-A differences, "
          f"{summary['candidate_count']} candidate advantages, {len(summary['local_repetitions'])} local repeats")

    frozen, frozen_sha = read(fourth / "results/predictions.json")
    evaluation, _ = read(fourth / "results/scaling_evaluation.json")
    require(frozen_sha == provenance["predictions_sha256"] == evaluation["predictions_sha256"]
            == PREDICTIONS_SHA256, "frozen prediction hash changed")
    holdout = {path: sha for path, sha in provenance["record_sha256"].items() if path.startswith("results/holdout/")}
    equal(holdout, evaluation["holdout_records_sha256"], "R4 holdout record fingerprints")
    checked = {(row["width"], row["windows_per_domain_train"], row["architecture"], row["step"]): row
               for row in evaluation["comparison"]}
    absolute = {}
    for point in frozen["holdout_predictions"]:
        identity = (point["width"], point["windows_per_domain_train"], point["architecture"], point["step"])
        observed = [record["checkpoints"][str(identity[-1])]["evaluation_mean_bpc"]["macro"]
                    for record in records[identity[:3]]]
        row = checked.pop(identity)
        equal(observed, row["actual_bpc"]["seed_values"], f"R4 observed BPC {identity}")
        for label, forecast in point["models"].items():
            derived = row["models"][label]
            equal(forecast, derived["prediction_bpc"], f"R4 frozen forecast {identity}/{label}")
            delta = [x - y for x, y in zip(observed, forecast["seed_values"], strict=True)]
            equal(delta, derived["paired_actual_minus_prediction_bpc"]["seed_values"], f"R4 paired errors {identity}/{label}")
            error = abs(statistics.fmean(delta))
            close(error, derived["absolute_error_bpc"], f"R4 absolute error {identity}/{label}")
            absolute.setdefault((identity[-1], label), []).append(error)
    require(not checked, "unexpected rows in R4 holdout evaluation")
    for (step, label), values in absolute.items():
        mae = statistics.fmean(values)
        close(mae, evaluation["mae_by_step"][str(step)][label]["mae_across_cell_means_bpc"],
              f"R4 MAE at step {step}/{label}")
        if step == frozen["acceptance"]["primary_step"]:
            require(evaluation["primary_900_step_verdict"][label + "_pass"]
                    == (mae <= frozen["acceptance"]["mae_limit_bpc"]), "R4 primary acceptance differs")
    print("R4 frozen predictions SHA-256:", frozen_sha)
    print("R4 900-step holdout MAE: " + ", ".join(f"{label}={statistics.fmean(absolute[900, label]):.6f} BPC"
                                               for label in ("A", "B")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1],
                        help="research directory containing round2, round3 and round4")
    args = parser.parse_args()
    try:
        verify(args.root.resolve())
    except (KeyError, OSError, ValueError) as error:
        parser.exit(1, f"Verification failed: {error}\n")


if __name__ == "__main__":
    main()
