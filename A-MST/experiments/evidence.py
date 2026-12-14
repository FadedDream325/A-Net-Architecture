"""从固定提交归档或精简实测数据重算最终阶段的配对结果。"""

import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from math import isclose
from pathlib import Path
from statistics import mean, median
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
COMMIT = "98433df7c86d8c70b2421fd9debefd87615ca590"
RESULTS = "experiments/anet_v2/results"
FINAL = f"{RESULTS}/final_research"
DATA = "experiments/anet_v2/lang50m/data"
RUN_COUNTS = {"bugfix_short_rerun": 6, "routing_depth_followup": 36, "routing_depth_extended": 24, "final_research": 31}
MODELS = {"8+4": "current-shared-depth", "10+2": "selected-shared-depth", "Transformer": "transformer12"}
SEEDS = (2031, 2032, 2033)
DOMAINS = ("text", "code", "math")
FILES = ("argparse.py", "dataclasses.py", "functools.py")
STEPS = (192, 384, 768, 900)
OVERLAP_WIDTHS = (64, 128, 256)
PEAKS = ("train_peak_allocated_bytes", "peak_allocated_bytes", "peak_reserved_bytes")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def run_path(model, seed):
    return f"{FINAL}/runs/stage3/{MODELS[model]}-s{seed}/raw_runs.jsonl"


def close(actual, expected, label):
    require(isclose(actual, expected, rel_tol=0, abs_tol=1e-12), f"数值不一致 {label}: {actual} / {expected}")


def window_overlap(training, heldout, width):
    total = max(0, len(heldout) - width + 1)
    remaining = Counter(heldout[i:i + width] for i in range(total))
    matched = sum(remaining.pop(training[i:i + width], 0) for i in range(len(training) - width + 1))
    return {"overlapping_windows": matched, "total_windows": total}


def overlap_audit(training, heldout, reference):
    raw = {str(width): {name: window_overlap(training, data, width) for name, data in heldout.items()} for width in OVERLAP_WIDTHS}
    require(raw == reference, "留出语料连续字节窗口与上游摘要不符")
    fields = ("overlapping_windows", "total_windows")
    by_width = {width: {field: sum(row[field] for row in group.values()) for field in fields} for width, group in raw.items()}
    return {
        "by_width_and_file": raw,
        "total_by_width": by_width,
        "total_across_widths": {field: sum(row[field] for row in by_width.values()) for field in fields},
    }


def read_archive(path):
    with ZipFile(path) as archive:
        require(archive.comment == COMMIT.encode(), "ZIP 注释与指定提交不符")
        prefix = f"A-Net-Architecture-{COMMIT}/"
        names = [info.filename.removeprefix(prefix) for info in archive.infolist() if not info.is_dir()]
        require(len(names) == len(set(names)), "ZIP 含重复文件成员")

        def read(name):
            return archive.read(prefix + name)

        def read_jsonl(name):
            return [json.loads(line) for line in read(name).splitlines() if line.strip()]

        manifest = f"{FINAL}/SHA256SUMS.txt"
        listed = [line.split("  ", 1) for line in read(manifest).decode().splitlines()]
        evidence = {name for name in names if name != manifest and any(name.startswith(f"{RESULTS}/{folder}/") for folder in RUN_COUNTS)}
        require(len(listed) == len(evidence) == 86 and {name for _, name in listed} == evidence, "证据清单范围或条数不符")
        for expected, name in listed:
            require(sha256(read(name)).hexdigest() == expected, f"证据 SHA-256 不符 {name}")
        summary_name = f"{FINAL}/summary.json"
        summary = json.loads(read(summary_name))
        corpus = summary["source_sha256"]
        require(len(corpus) == 12, "语料清单数量不符")
        corpus_bytes = {name: read(f"{DATA}/{name}") for name in corpus}
        for name, expected in corpus.items():
            require(sha256(corpus_bytes[name]).hexdigest() == expected, f"语料 SHA-256 不符 {name}")
        records = {name: read_jsonl(name) for name in sorted(evidence) if name.endswith("/raw_runs.jsonl")}
        counts = {
            folder: sum(len(rows) for name, rows in records.items() if name.startswith(f"{RESULTS}/{folder}/"))
            for folder in RUN_COUNTS
        }
        require(counts == RUN_COUNTS, f"训练记录数不符 {counts}")
        final_paths = {run_path(model, seed) for model, seed in product(MODELS, SEEDS)}
        require(final_paths == {name for name in records if name.startswith(f"{FINAL}/runs/stage3/")}, "最终阶段记录路径不符")
        training = b"\n".join(corpus_bytes[name] for name in sorted(corpus) if name.endswith(".py") and name not in FILES)
        digest = sha256(training).hexdigest()
        overlap = overlap_audit(training, {name: corpus_bytes[name] for name in FILES}, summary["final_code_holdout_overlap"])
        rows = []
        for model, seed in product(MODELS, SEEDS):
            source = run_path(model, seed)
            require(len(records[source]) == 1, f"最终记录数不符 {source}")
            raw = records[source][0]
            command = json.loads(read(source.removesuffix("raw_runs.jsonl") + "command.json"))
            cli = command["python_args"]
            require(command["name"] == MODELS[model] and cli[cli.index("--archs") + 1] == raw["arch"], f"命令模型不符 {source}")
            require(raw["steps"] == int(cli[cli.index("--steps") + 1]) == STEPS[-1], f"步骤不符 {source}")
            require(raw["seed"] == seed == raw["train_batch_seed"] and raw["validation_batch_seed"] == 0, f"种子不符 {source}")
            require(raw["code_split"] == "named_files" and raw["heldout_code_sha256"] == {name: corpus[name] for name in FILES}, f"留出语料不符 {source}")
            require(raw["code_training_source_sha256"] == digest, f"代码训练语料不符 {source}")
            require(raw["latency_batch1"]["batch"] == 1 and raw["latency_batch"]["batch"] == 16, f"P50 批大小不符 {source}")
            fields = ("arch", "seed", "params", "bits_per_byte", "bits_per_byte_mean", "heldout_code_bpc", "bpc_curve", "train_seconds", *PEAKS)
            rows.append({
                "model": model, "source": source, **{key: raw[key] for key in fields},
                "text_batch1_p50_us": raw["latency_batch1"]["p50_us"],
                "text_batch16_p50_us": raw["latency_batch"]["p50_us"],
            })

    verification = {
        "evidence_manifest": manifest,
        "evidence_files_verified": len(listed),
        "corpus_files_verified": len(corpus),
        "training_rows_by_directory": counts,
        "training_rows_total": sum(counts.values()),
        "final_rows": len(rows),
        "final_code_training_sha256": digest,
        "final_holdout_sha256": {name: corpus[name] for name in FILES},
        "final_code_holdout_overlap": overlap,
    }
    compact = {"commit": COMMIT, "summary_source": summary_name, "archive_verification": verification, "rows": rows}
    return compact, verification, summary["stages"]["stage3"]


def sign_flip(differences):
    """对独立配对且符号在零假设下可交换的敏感性检验。"""
    exact = tuple(Fraction(value) for value in differences)
    observed = abs(sum(exact))
    extreme = sum(abs(sum(sign * value for sign, value in zip(signs, exact))) >= observed
                  for signs in product((-1, 1), repeat=len(exact)))
    return extreme / 2**len(exact)


def row_metrics(row):
    require(set(row["bits_per_byte"]) == set(DOMAINS) and set(row["heldout_code_bpc"]) == set(FILES), "域或留出文件不符")
    require(tuple(point["step"] for point in row["bpc_curve"]) == STEPS, "检查点不一致")
    require(row["bpc_curve"][-1]["bits_per_byte"] == row["bits_per_byte"], "最后检查点与最终结果不一致")
    domains = row["bits_per_byte"]
    domain_macro = mean(domains.values())
    file_macro = mean(row["heldout_code_bpc"].values())
    close(domain_macro, row["bits_per_byte_mean"], row["source"])
    return {
        **domains,
        **row["heldout_code_bpc"],
        "domain_macro": domain_macro,
        "file_macro_code": file_macro,
        "domain_macro_with_file_macro_code": mean((domains["text"], file_macro, domains["math"])),
    }


def analyze(compact):
    require(compact["commit"] == COMMIT, "精简数据提交不符")
    rows = compact["rows"]
    keys = Counter((row["model"], row["seed"]) for row in rows)
    require(all(count == 1 for count in keys.values()), "配对记录重复")
    require(set(keys) == set(product(MODELS, SEEDS)), "配对缺失或出现额外模型、种子")
    for row in rows:
        require(row["source"] == run_path(row["model"], row["seed"]), "精简数据来源路径不符")
    indexed = {(row["model"], row["seed"]): row for row in rows}
    metrics = {key: row_metrics(row) for key, row in indexed.items()}
    grouped = {}
    for model in MODELS:
        group = [indexed[model, seed] for seed in SEEDS]
        require(all(row["params"] == group[0]["params"] for row in group), f"同组参数不同 {model}")
        grouped[model] = {
            "params": group[0]["params"],
            "metrics_mean": {name: mean(metrics[model, seed][name] for seed in SEEDS) for name in metrics[model, SEEDS[0]]},
            "timing": {
                "train_seconds_by_seed": {str(seed): row["train_seconds"] for seed, row in zip(SEEDS, group)},
                "median_train_seconds": median(row["train_seconds"] for row in group),
                "median_text_batch1_p50_ms": median(row["text_batch1_p50_us"] for row in group) / 1000,
                "median_text_batch16_p50_ms": median(row["text_batch16_p50_us"] for row in group) / 1000,
            },
            "peaks": {field: {
                "by_seed_bytes": {str(seed): row[field] for seed, row in zip(SEEDS, group)},
                "median_gib": median(row[field] for row in group) / 2**30,
                "max_gib": max(row[field] for row in group) / 2**30,
            } for field in PEAKS},
            "domain_macro_by_checkpoint": {str(step): {
                "by_seed": {str(seed): mean(row["bpc_curve"][i]["bits_per_byte"].values()) for seed, row in zip(SEEDS, group)},
                "mean": mean(mean(row["bpc_curve"][i]["bits_per_byte"].values()) for row in group),
            } for i, step in enumerate(STEPS)},
        }
    comparisons = {}
    for left, right in (("8+4", "Transformer"), ("10+2", "Transformer"), ("10+2", "8+4")):
        comparison = {}
        for name in metrics[left, SEEDS[0]]:
            differences = [metrics[left, seed][name] - metrics[right, seed][name] for seed in SEEDS]
            comparison[name] = {"by_seed": dict(zip(map(str, SEEDS), differences)), "mean": mean(differences), "two_sided_sign_flip_p": sign_flip(differences)}
        comparisons[f"{left} - {right}"] = comparison
    return {
        "commit": COMMIT,
        "difference_convention": "左组减右组；BPC 越低越好",
        "sign_flip_scope": "配对独立且零假设下符号可交换时的双侧敏感性分析",
        "groups": grouped,
        "paired_differences": comparisons,
        "archive_verification_source": "data/final_rows.json 中随精简数据保留的归档核验记录；ZIP 模式从归档重新核验后写入",
        "archive_verification": compact["archive_verification"],
    }


def compare_summary(result, summary):
    for model, upstream in MODELS.items():
        ours, theirs = result["groups"][model], summary[upstream]
        mappings = {"domain_macro": "mean_bpc", "file_macro_code": "file_macro_bpc", "domain_macro_with_file_macro_code": "domain_macro_with_file_macro_code"}
        for metric, field in mappings.items():
            close(ours["metrics_mean"][metric], theirs[field], f"{model}/{field}")
        for domain in DOMAINS:
            close(ours["metrics_mean"][domain], theirs["domain_bpc"][domain], f"{model}/{domain}")
        for name in FILES:
            close(ours["metrics_mean"][name], theirs["file_bpc"][name], f"{model}/{name}")
        require(ours["params"]["unique_trainable"] == theirs["unique_params"], f"唯一参数不符 {model}")
        require(ours["params"]["active_parameters_one_forward"] == theirs["active_params"], f"活动参数不符 {model}")
        for prefix in ("median", "max"):
            close(ours["peaks"]["train_peak_allocated_bytes"][f"{prefix}_gib"], theirs[f"{prefix}_train_peak_gib"], f"{model}/{prefix}峰值")
        for step, point in ours["domain_macro_by_checkpoint"].items():
            close(point["mean"], theirs["macro_bpc_curve"][step], f"{model}/检查点 {step}")
        for seed, macro in ours["domain_macro_by_checkpoint"][str(STEPS[-1])]["by_seed"].items():
            close(macro, theirs["per_seed_bpc"][seed], f"{model}/种子 {seed}")
        for field in ("median_train_seconds", "median_text_batch1_p50_ms", "median_text_batch16_p50_ms"):
            close(ours["timing"][field], theirs[field], f"{model}/{field}")


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="核验固定提交 ZIP 并更新精简数据")
    archive = parser.parse_args().archive
    data = ROOT / "data" / "final_rows.json"
    if archive is None:
        compact = json.loads(data.read_text(encoding="utf-8"))
        result = analyze(compact)
    else:
        compact, _, summary = read_archive(archive)
        result = analyze(compact)
        compare_summary(result, summary)
        write_json(data, compact)
    path = ROOT / "results" / "evidence.json"
    write_json(path, result)
    print(path)


if __name__ == "__main__":
    main()
