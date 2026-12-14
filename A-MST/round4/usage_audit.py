"""Audit R3/R4 resources from the published model JSON files using only the standard library."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import tempfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R3, R4 = ROOT / "round3", ROOT / "round4"
RESULT = R4 / "results" / "usage_audit.json"
REPORT = R4 / "USAGE.md"
DOMAINS = ("text", "code", "math")
PHASE_COUNTS = {"fit": 105, "equal": 3, "holdout": 15}
STEPS = (225, 450, 900)
GIB = 1024**3
POSITIONS_PER_STEP = 16 * 128
HEX = re.compile("[0-9a-f]{64}")
TARGETS = (
    ("1B 唯一参数", 2296, 8969), ("1B 活动参数", 2656, 10375),
    ("2B 唯一参数", 3248, 12688), ("2B 活动参数", 3752, 14656),
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def is_hash(value):
    return isinstance(value, str) and HEX.fullmatch(value) is not None


def number(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def check_windows(windows):
    require(set(windows) == set(DOMAINS), "missing evaluation domains")
    for domain, values in windows.items():
        require(len(values) == 160 and all(map(number, values)), f"invalid {domain} evaluation windows")


def check_curve(curve, steps):
    require(len(curve) == len(steps), "incorrect loss curve length")
    for point, step in zip(curve, steps, strict=True):
        domain = DOMAINS[(step - 1) % 3] if step > 0 else "text"
        require(type(point["step"]) is int and point["step"] == step
                and point["domain"] == domain and number(point["loss"]),
                f"invalid loss at step {step}")


def check_state(round_dir, state, seed, architecture, weight, width=None, m=None, step=None):
    if state is None:
        return None
    name = f"s{seed}_d{architecture}_{weight}.pt" if round_dir == R3 else (
        f"s{seed}_d{width}_m{m}_{architecture}_t{step}_{weight}.pt"
    )
    require(is_hash(state["sha256"]) and state["path"] == f"checkpoints/{name}",
            "checkpoint path or SHA-256 does not match this state")
    return (round_dir / state["path"]).relative_to(ROOT).as_posix(), state["sha256"]


def read_model(path, round_number, identity):
    try:
        data = load(path)
        require(data["round"] == round_number and data["schema_version"] == 1,
                "wrong round or schema")
        cfg = data["config"]
        require([cfg[key] for key in ("batch", "seq", "steps", "warmup_updates",
                                      "windows_per_domain")] == [16, 128, 900, 2, 160],
                "invalid formal training configuration")
        check_curve(data["training_loss"], range(1, 901))
        check_curve(data["warmup_loss"], range(-1, 1))
        require(is_hash(data["train_starts_sha256"]), "invalid sample-plan SHA-256")
        require(data["environment"]["device"].startswith("cuda"), "CUDA record expected")
        timing = data["timing_seconds"]
        peaks = data["memory"]
        state_files = []
        if round_number == 3:
            seed, architecture = identity
            require(data["mode"] == "formal" and data["seed"] == seed
                    and data["shared_depth"] == architecture and data["private_depth"] == 12 - architecture,
                    "incorrect R3 model identity")
            require(data["eval_pool_order"] == ["old", "new"] and set(data["evaluation"]) == {"old", "new"},
                    "incorrect R3 evaluation pools")
            for pool in data["eval_pool_order"]:
                check_windows(data["evaluation"][pool])
            weight = data["weight_sha256"]
            require(set(weight) == {"initial", "before_eval", "after_old", "after_new"}
                    and all(map(is_hash, weight.values()))
                    and weight["before_eval"] == weight["after_old"] == weight["after_new"],
                    "R3 evaluation changed the final state")
            state = check_state(R3, data["checkpoint"], seed, architecture, weight["before_eval"])
            require((state is not None) == (seed == 2071), "incorrect R3 checkpoint coverage")
            if state is not None:
                state_files.append(state)
            require(data["training_positions"] == 900 * POSITIONS_PER_STEP, "incorrect R3 positions")
            training_labels = {"train"}
            eval_labels = {"eval_old", "eval_new"}
        else:
            seed, cell = identity
            require(data["seed"] == seed and all(data[key] == value for key, value in cell.items()),
                    "R4 model identity diverges from the design")
            require(cfg["checkpoints"] == list(STEPS) and set(data["checkpoints"]) == {str(s) for s in STEPS}
                    and is_hash(data["initial_weight_sha256"]), "incorrect R4 checkpoint schedule")
            require(data["warmup_seen_positions"] == 2 * POSITIONS_PER_STEP, "incorrect R4 warmup positions")
            for step in STEPS:
                point = data["checkpoints"][str(step)]
                check_windows(point["evaluation"])
                require(point["train_seen_positions"] == step * POSITIONS_PER_STEP
                        and is_hash(point["weight_sha256"])
                        and point["weight_sha256"] == point["weight_sha256_after_eval"],
                        f"invalid state fingerprint or positions at {step}")
                state = check_state(R4, point["state_dict"], seed, cell["architecture"],
                                    point["weight_sha256"], cell["width"], cell["windows_per_domain_train"], step)
                keep = seed == 2091 and cell["windows_per_domain_train"] == 3072 and (
                    cell["width"] == 512 or (cell["width"] == 768 and step == 900)
                )
                require((state is not None) == keep, f"incorrect R4 checkpoint coverage at {step}")
                if state is not None:
                    state_files.append(state)
            training_labels = {f"train_to_{step}" for step in STEPS}
            eval_labels = {f"eval_{step}" for step in STEPS}

        labels = training_labels | eval_labels | {"warmup", "initialize"}
        require(timing.keys() == peaks.keys() == labels, "incomplete or unexpected timing phases")
        require(all(number(value) and value > 0 for value in timing.values()), "invalid seconds")
        for peak in peaks.values():
            allocated, reserved = peak["peak_allocated_bytes"], peak["peak_reserved_bytes"]
            require(type(allocated) is int and type(reserved) is int
                    and data["params"]["storage_bytes_fp32"] <= allocated <= reserved
                    <= data["environment"]["gpu_total_memory_bytes"], "invalid memory byte counts")
        train_seconds = math.fsum(timing[label] for label in training_labels)
        if round_number == 4:
            require(math.isclose(train_seconds, data["train_seconds"], rel_tol=1e-12),
                    "R4 sum of training intervals disagrees with recorded total")
        require(math.isclose(data["train_positions_per_second"], 900 * POSITIONS_PER_STEP / train_seconds,
                             rel_tol=1e-12), "training throughput has incompatible units")
        return {
            "record": data, "state_files": state_files, "train_seconds": train_seconds,
            "initialize_seconds": timing["initialize"], "warmup_seconds": timing["warmup"],
            "eval_seconds": math.fsum(timing[label] for label in eval_labels),
            "train_peak_allocated_bytes": max(peaks[label]["peak_allocated_bytes"] for label in training_labels),
            "peak_allocated_bytes": max(peak["peak_allocated_bytes"] for peak in peaks.values()),
            "peak_reserved_bytes": max(peak["peak_reserved_bytes"] for peak in peaks.values()),
        }
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{path.relative_to(ROOT)}: {error}") from error


def expected_paths(design):
    require(design["seeds"] == [2091, 2092, 2093], "unexpected R4 seeds")
    expected = {R3 / "results" / "lm": {
        f"s{seed}_d{arch}.json": (3, (seed, arch))
        for seed in range(2071, 2081) for arch in (8, 10)
    }}
    for phase, count in PHASE_COUNTS.items():
        files = {}
        for cell in design["cells"]:
            if cell["phase"] != phase:
                continue
            for seed in design["seeds"]:
                name = (f"s{seed}_d{cell['width']}_m{cell['windows_per_domain_train']}_"
                        f"{cell['architecture']}.json")
                require(name not in files, f"duplicate design entry {name}")
                files[name] = (4, (seed, cell))
        require(len(files) == count, f"wrong number of {phase} design entries")
        expected[R4 / "results" / phase] = files
    return expected


def check_provenance(rows):
    references = {
        3: {"trainer_sha256": R3 / "train_eval.py", "r2_trainer_sha256": ROOT / "round2/train_pair.py"},
        4: {"trainer_sha256": R4 / "train_scaling.py", "r3_helper_sha256": R3 / "train_eval.py",
            "r2_trainer_sha256": ROOT / "round2/train_pair.py", "design_sha256": R4 / "design.json"},
    }
    manifests = {
        3: {"data_old": R3 / "data/manifest.json", "data_new": ROOT / "round2/data/manifest.json"},
        4: {"data_train": R4 / "data/manifest.json", "data_eval": ROOT / "round2/data/manifest.json"},
    }
    baseline = load(R4 / "design.json")["source"]
    samples, environments, keys = {}, {}, set()
    for row in rows:
        record = row["record"]
        round_number = record["round"]
        provenance = record["provenance"]
        require(all(provenance.get(key) == value for key, value in baseline.items()), "source fingerprint mismatch")
        expected_hashes = references[round_number].copy()
        if record.get("phase") == "holdout":
            expected_hashes["predictions_sha256"] = R4 / "results/predictions.json"
        for key, path in expected_hashes.items():
            pair = round_number, key, path
            if pair not in keys:
                values = {other["record"]["provenance"][key] for other in rows
                          if other["record"]["round"] == round_number and key in other["record"]["provenance"]}
                require(values == {digest(path)}, f"fingerprint mismatch for {path.name}")
                keys.add(pair)
        for key, path in manifests[round_number].items():
            pair = round_number, key, path
            actual = provenance[key]
            if pair not in keys:
                values = [other["record"]["provenance"][key] for other in rows
                          if other["record"]["round"] == round_number]
                require(all(value == actual for value in values), f"inconsistent {key} fingerprints")
                require(actual == {"data_manifest_sha256": digest(path), "data_files": load(path)["files"]},
                        f"fingerprint mismatch for {path.relative_to(ROOT)}")
                keys.add(pair)
        key = round_number, record["seed"], record.get("windows_per_domain_train")
        token = record["train_starts_sha256"]
        require(samples.setdefault(key, token) == token, f"paired sampling plans differ for {key}")
        require(environments.setdefault(round_number, record["environment"]) == record["environment"],
                f"mixed environments in R{round_number}")
    return {str(key): value for key, value in environments.items()}


def summarize(rows, weights):
    count = len(rows)
    files = {path for row in rows for path, _ in row["state_files"]}
    values = {
        "models": count,
        "formal_updates": count * 900,
        "formal_positions": count * 900 * POSITIONS_PER_STEP,
        "warmup_updates": count * 2,
        "warmup_positions": count * 2 * POSITIONS_PER_STEP,
        "weight_files": len(files),
        "weight_known_sizes": sum(weights[path]["bytes"] is not None for path in files),
        "weight_total_known_bytes": sum(weights[path]["bytes"] or 0 for path in files),
    }
    for field in ("train_seconds", "initialize_seconds", "warmup_seconds", "eval_seconds"):
        values[field] = math.fsum(row[field] for row in rows)
    for field in ("train_peak_allocated_bytes", "peak_allocated_bytes", "peak_reserved_bytes"):
        values[field] = max(row[field] for row in rows)
    values["positions_per_second"] = values["formal_positions"] / values["train_seconds"]
    return values


def estimate_sizes(reference):
    result = []
    for target, d, f in TARGETS:
        block = 4 * d**2 + 9 * d + 2 * d * f + f
        head = 256 * (d + 1)
        stem = 256 * d + 2 * d
        na, nu = stem + 12 * block + head, stem + 16 * block + 3 * head
        mac = 12 * (128 * (4 * d**2 + 2 * d * f) + 2 * 128**2 * d) + 128 * d * 256
        scaled = reference["positions_per_second"] * reference["dense_forward_mac_per_sequence"] / mac
        result.append({
            "target": target, "d": d, "ffn": f, "active_parameters": na, "unique_parameters": nu,
            "dense_forward_mac_per_sequence": mac,
            "gib_12nu_plus_4na": (12 * nu + 4 * na) / GIB,
            "gib_4nu_plus_4na": (4 * nu + 4 * na) / GIB,
            "gib_14nu_plus_2na": (14 * nu + 2 * na) / GIB,
            "conditional_positions_per_second": scaled,
            "conditional_train_hours_900_steps": 900 * POSITIONS_PER_STEP / scaled / 3600,
        })
    return result


def audit(prior=None):
    expected = expected_paths(load(R4 / "design.json"))
    for directory, names in expected.items():
        actual = {path.name for path in directory.glob("*.json")}
        missing, extra = set(names) - actual, actual - set(names)
        require(not missing and not extra,
                f"{directory.relative_to(ROOT)}: {len(missing)} missing and {len(extra)} unexpected records")
    models = []
    hashes = {}
    weights = {}
    r3_groups, r4_groups, width_groups = defaultdict(list), defaultdict(list), defaultdict(list)
    for directory, names in expected.items():
        for name, (round_number, identity) in sorted(names.items()):
            path = directory / name
            row = read_model(path, round_number, identity)
            hashes[path.relative_to(ROOT).as_posix()] = digest(path)
            models.append(row)
            for weight, sha in row["state_files"]:
                require(weight not in weights, f"duplicate weight path: {weight}")
                local = ROOT / weight
                historic = (prior or {}).get(weight)
                size = local.stat().st_size if local.is_file() else historic["bytes"] if historic else None
                require(size is None or type(size) is int and size > 0, f"invalid file size: {weight}")
                weights[weight] = {"sha256": sha, "bytes": size}
            record = row["record"]
            if round_number == 3:
                r3_groups[f"{record['shared_depth']}+{record['private_depth']}"].append(row)
            else:
                r4_groups[record["phase"]].append(row)
                width_groups[f"d{record['width']}_{record['architecture']}"].append(row)
    require(len(weights) == 22, "incomplete weight index")
    environments = check_provenance(models)
    reference = summarize(width_groups["d768_a8"], weights)
    reference["dense_forward_mac_per_sequence"] = width_groups["d768_a8"][0]["record"]["params"][
        "dense_forward_mac_per_sequence"]
    return {
        "schema_version": 1, "formal": summarize(models, weights), "environments": environments,
        "r3_total": summarize([r for group in r3_groups.values() for r in group], weights),
        "r3_by_organization": {key: summarize(group, weights) for key, group in r3_groups.items()},
        "r4_total": summarize([r for group in r4_groups.values() for r in group], weights),
        "r4_by_phase": {key: summarize(group, weights) for key, group in r4_groups.items()},
        "r4_by_width_and_architecture": {key: summarize(group, weights) for key, group in width_groups.items()},
        "short_runs": "隔离的 R3 2081 双架构短跑与 R4 2191 三配置合成短跑不计入正式资源合计。",
        "state_files": weights, "record_sha256": hashes,
        "scaling_reference_d768_a8": reference, "scaling_estimates": estimate_sizes(reference),
    }



def markdown(result):
    lines = [
        "# R3–R4 实测资源审计", "",
        "正式训练时间为各模型的 GPU 同步更新阶段耗时之和。"
        "吞吐按组内总正式预测位置除以组内训练总秒数计算。显存取组内模型峰值的最大值，"
        "以 GiB（2³⁰ 字节）报告。初始化、预热和评测单列。", "",
        "| 分组 | 模型 | 正式更新 | 正式位置 | 训练秒 | 位置/秒 | 初始化秒 | 预热秒 | 评测秒 |"
        " 训练峰值分配 GiB | 全程峰值分配 GiB | 全程峰值预留 GiB | 权重文件 | 已知字节 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    groups = {
        "正式合计": result["formal"], "R3 合计": result["r3_total"],
        **{f"R3 {key}": value for key, value in sorted(result["r3_by_organization"].items())},
        "R4 合计": result["r4_total"],
        **{f"R4 {key}": value for key, value in result["r4_by_phase"].items()},
        **{f"R4 {key}": value for key, value in sorted(result["r4_by_width_and_architecture"].items())},
    }
    for name, row in groups.items():
        counts = [f"{row[field]:,}" for field in ("models", "formal_updates", "formal_positions")]
        seconds = [f"{row[field]:,.2f}" for field in
                   ("train_seconds", "positions_per_second", "initialize_seconds", "warmup_seconds", "eval_seconds")]
        peaks = [f"{row[field] / GIB:.3f}" for field in
                 ("train_peak_allocated_bytes", "peak_allocated_bytes", "peak_reserved_bytes")]
        weights = [f"{row['weight_files']:,}", f"{row['weight_total_known_bytes']:,}"]
        if row["weight_known_sizes"] != row["weight_files"]:
            weights[-1] += f"（已知 {row['weight_known_sizes']} 份）"
        lines.append("| " + " | ".join([name, *counts, *seconds, *peaks, *weights]) + " |")
    formal = result["formal"]
    reference = result["scaling_reference_d768_a8"]
    lines.extend([
        "", f"正式模型另执行 {formal['warmup_updates']:,} 次预热更新，"
        f"共消费 {formal['warmup_positions']:,} 个位置。"
        "权重文件数量来自正式结果中的检查点索引。审计读取本地文件大小，或在归档复核中使用已登记大小。", "",
        f"{result['short_runs']}", "",
        "## A-Net 8+4 条件性扩展估算", "",
        f"R4 的 d768、8+4 基线有 {reference['models']} 条轨迹，"
        f"加权实测吞吐为 {reference['positions_per_second']:,.2f} 位置/秒，"
        f"每 128 位置前向密集 MAC 为 {reference['dense_forward_mac_per_sequence']:,}。"
        "假设吞吐与每序列前向 MAC 成反比，估算同样 900 步的训练耗时。"
        "三种内存式仅覆盖给定参数、优化器状态与梯度记账，不含激活、缓存、分配器预留及搬运开销。", "",
        "| 名义目标 | d | FFN | 活动参数 | 唯一参数 | MAC/128 | 12NU+4NA GiB | 4NU+4NA GiB |"
        " 14NU+2NA GiB | 条件位置/秒 | 条件 900 步小时 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in result["scaling_estimates"]:
        exact = [f"{row[field]:,}" for field in (
            "d", "ffn", "active_parameters", "unique_parameters", "dense_forward_mac_per_sequence")]
        estimates = [f"{row[field]:,.2f}" for field in (
            "gib_12nu_plus_4na", "gib_4nu_plus_4na", "gib_14nu_plus_2na",
            "conditional_positions_per_second", "conditional_train_hours_900_steps")]
        lines.append("| " + " | ".join([row["target"], *exact, *estimates]) + " |")
    return "\n".join(lines) + "\n"


def publish(path, raw):
    if path.exists():
        require(path.read_bytes() == raw, f"{path.relative_to(ROOT)} already exists with different content")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            temporary.unlink()
            raise
    try:
        try:
            os.link(temporary, path)
        except FileExistsError:
            require(path.read_bytes() == raw, f"{path.relative_to(ROOT)} was populated concurrently")
    finally:
        temporary.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="recompute and verify without writing files")
    args = parser.parse_args(argv)
    try:
        prior = load(RESULT)["state_files"] if RESULT.exists() else None
        audited = audit(prior)
        raw = (json.dumps(audited, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
        report = markdown(audited).encode()
        if args.verify:
            require(RESULT.read_bytes() == raw and REPORT.read_bytes() == report,
                    "resource audit outputs differ from recomputation")
        else:
            publish(RESULT, raw)
            publish(REPORT, report)
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Verified {audited['formal']['models']} formal model records")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

