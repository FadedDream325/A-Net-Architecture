import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import statistics
import sys
import zipfile


ROUND2 = Path(__file__).resolve().parent
SEEDS = tuple(range(2041, 2051))
VARIANTS = {"d8": (8, 4), "d10": (10, 2)}
DOMAINS = ("text", "code", "math")
WINDOWS = 160
LIMIT = -0.010
T_CRITICAL = 1.8331
NUMERICAL_TOL = 1e-12


class InvalidRecord(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise InvalidRecord(message)


def unique_object(items):
    obj = {}
    for key, value in items:
        require(key not in obj, f"重复 JSON 字段 {key!r}")
        obj[key] = value
    return obj


def reject_constant(value):
    raise InvalidRecord(f"非法 JSON 数值 {value}")


def strict_json(raw):
    return json.loads(raw, object_pairs_hook=unique_object, parse_constant=reject_constant)


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def valid_digest(value):
    return isinstance(value, str) and re.fullmatch(r"[a-fA-F0-9]{64}", value) is not None


def number(value, field, minimum=0):
    require(type(value) in (int, float) and math.isfinite(value) and value >= minimum,
            f"{field} 必须为有限数且不少于 {minimum}")
    return value


def check_close(actual, expected, field):
    require(math.isclose(actual, expected, rel_tol=0, abs_tol=NUMERICAL_TOL),
            f"{field} 的记录值 {actual!r} 与重算值 {expected!r} 不符")


def expected_files():
    return {f"s{seed}_{variant}.json": (seed, variant) for seed in SEEDS for variant in VARIANTS}


def sign_flip_p(deltas):
    """对零差做双侧精确配对符号翻转，包含等极端的排列。"""
    observed = abs(math.fsum(deltas))
    extreme = sum(
        abs(math.fsum(sign * delta for sign, delta in zip(signs, deltas))) >= observed
        for signs in itertools.product((-1, 1), repeat=len(deltas))
    )
    return extreme / 2 ** len(deltas)


def describe(values):
    return {"mean": statistics.mean(values), "sample_sd": statistics.stdev(values)}


def summarize_pairs(pairs):
    require([pair["seed"] for pair in pairs] == list(SEEDS), "正式统计需要完整的十个固定种子配对")
    by_domain = {
        domain: describe([pair["difference_bpc"][domain] for pair in pairs])
        for domain in DOMAINS
    }
    deltas = [pair["difference_bpc"]["macro"] for pair in pairs]
    macro = describe(deltas)
    mean, sd = macro["mean"], macro["sample_sd"]
    margin = T_CRITICAL * sd / math.sqrt(len(SEEDS))
    lower, upper = mean - margin, mean + margin
    if lower > LIMIT:
        interval_verdict = "reject_threshold"
    elif upper <= LIMIT:
        interval_verdict = "support_threshold"
    else:
        interval_verdict = "inconclusive"
    return {
        "n_paired_seeds": len(pairs),
        "difference_direction": "8+4 minus 10+2",
        "threshold_bpc": LIMIT,
        "one_sided_confidence_level": 0.95,
        "t_critical": T_CRITICAL,
        "domain_difference_bpc": by_domain,
        "macro_difference_bpc": {
            **macro,
            "one_sided_lower_95": lower,
            "one_sided_upper_95": upper,
            "point_verdict": "pass" if mean <= LIMIT else "fail",
            "interval_verdict": interval_verdict,
            "two_sided_sign_flip_p_zero": sign_flip_p(deltas),
        },
    }


def render_markdown(report):
    summary = report["summary"]
    macro = summary["macro_difference_bpc"]
    point = {"pass": "通过", "fail": "未通过"}[macro["point_verdict"]]
    interval = {
        "reject_threshold": "拒绝总体均值达到阈值",
        "support_threshold": "支持总体均值达到阈值",
        "inconclusive": "统计证据未定",
    }[macro["interval_verdict"]]
    lines = [
        "# 900 步语言模型配对复验",
        "",
        "固定种子 2041–2050。主终点为三域 BPC 等权平均。配对差统一按 "
        "`8+4 − 10+2` 计算，负值代表 8+4 的 BPC 更低。",
        "",
        f"- 点判定**{point}**。观测宏差为 {macro['mean']:.8f} BPC，预设阈值为 −0.010 BPC。",
        f"- 区间判定**{interval}**。配对样本标准差为 {macro['sample_sd']:.8f} BPC，"
        f"单侧 95% 下界为 {macro['one_sided_lower_95']:.8f}，"
        f"单侧 95% 上界为 {macro['one_sided_upper_95']:.8f} BPC。",
        f"- 双侧精确配对符号翻转检验以零差为原假设，"
        f"`p = {macro['two_sided_sign_flip_p_zero']:.10g}`。",
        "",
        "t 界以种子间独立及配对差近似正态为条件。两种模型及十个种子共享同一份"
        "留出评价清单，统计推断以该评测集为条件。分域读数为描述性汇总。",
        "",
        "| 域 | 差值均值（BPC） | 样本标准差（BPC） |",
        "| --- | ---: | ---: |",
    ]
    for domain, row in summary["domain_difference_bpc"].items():
        lines.append(f"| {domain} | {row['mean']:.8f} | {row['sample_sd']:.8f} |")
    lines.extend([
        "",
        "| 种子 | text 差 | code 差 | math 差 | 宏差 | 8+4 宏 BPC | 10+2 宏 BPC |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for pair in report["pairs"]:
        delta = pair["difference_bpc"]
        lines.append(
            f"| {pair['seed']} | "
            + " | ".join(f"{delta[key]:.8f}" for key in (*DOMAINS, "macro"))
            + f" | {pair['models']['d8']['macro_bpc']:.8f} | {pair['models']['d10']['macro_bpc']:.8f} |"
        )
    lines.extend([
        "",
        "| 种子 | 8+4 训练秒 | 10+2 训练秒 | 8+4 峰值 MiB | 10+2 峰值 MiB |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ])
    for pair in report["pairs"]:
        a, b = (pair["models"][variant] for variant in VARIANTS)
        lines.append(
            f"| {pair['seed']} | {a['train_seconds']:.3f} | {b['train_seconds']:.3f} | "
            f"{a['peak_bytes'] / 2**20:.2f} | {b['peak_bytes'] / 2**20:.2f} |"
        )
    lines.extend([
        "",
        "[结构化结果与输入指纹](results/lm_analysis.json)",
        "",
    ])
    return "\n".join(lines)


def save_or_verify(path, contents, verify):
    data = contents.encode("utf-8")
    if verify:
        require(path.is_file(), f"缺少已有结论文件 {path}")
        require(path.read_bytes() == data, f"已有结论与独立重算不一致 {path}")
    else:
        path.write_bytes(data)


SOURCE_COMMIT = "98433df7c86d8c70b2421fd9debefd87615ca590"
SOURCE_ARCHIVE_SHA = "4699cdb7a2ef2612df0284fd16222f583949f65e11bbc003a215c83f061e146b"
DATA_MANIFEST_SHA = "5a8ff67923b2ce3df955b6edde336e738b948e417ead81448de506a672633191"
MODEL_SHA = "196c9957a9347e6d2f53e2f5ee9a2e29e036b2f699bad96699cb80a06bab4007"
DYNAMIC_FIELDS = {
    "train_seconds", "eval_seconds", "train_peak_allocated_bytes", "train_peak_reserved_bytes",
    "train_loss_curve", "bits_per_byte", "bits_per_byte_mean", "window_bpc",
}
ENV_FIELDS = {
    "device", "gpu", "gpu_compute_capability", "gpu_total_memory_bytes", "python", "os", "torch",
    "cuda", "cudnn", "cpu_threads", "float32_matmul_precision", "cuda_matmul_allow_tf32",
    "cudnn_allow_tf32",
}


def expected_config(variant):
    shared, private = VARIANTS[variant]
    return {
        "steps": 900, "warmup_updates": 2, "batch": 16, "seq": 128, "windows_per_domain": WINDOWS,
        "eval_batch": 8, "chars_per_task": 1_350_000, "vocab": 256, "d": 512, "heads": 8, "ffn": 2000,
        "shared_depth_config": {
            "shared_blocks": shared, "private_blocks": private, "workflows": 2,
            "workflow_map": [0, 1, 0], "task_embedding": False,
        },
        "optimizer": "AdamW", "lr": 3e-4, "weight_decay": 0.01, "gradient_clip": 1.0,
        "dtype": "float32", "amp": False, "train_task_order": list(DOMAINS), "warmup_domain": "text",
        "eval_domain_weights": dict.fromkeys(DOMAINS, 1 / 3),
    }


def expected_params(variant):
    unique = {"d8": 50_177_024, "d10": 43_970_656}[variant]
    shared = VARIANTS[variant][0] * 3_103_184
    return {
        "unique_trainable": unique,
        "reference_parameters": unique + shared,
        "active_parameters_one_forward": 37_501_632,
        "shared_parameter_elements": shared,
        "sharing_ratio": shared / unique,
        "storage_bytes_fp32": 4 * unique,
        "storage_mb_fp32": 4 * unique / 1e6,
    }


def validate_provenance(root):
    manifest_path = root / "data" / "manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest_digest = hashlib.sha256(manifest_bytes).hexdigest()
    require(manifest_digest == DATA_MANIFEST_SHA, "冻结数据清单 SHA-256 改变")
    manifest = strict_json(manifest_bytes)
    sizes = {
        f"{split}_{domain}.bin": size
        for split, size in (("train", 1_350_000), ("eval", WINDOWS * 129))
        for domain in DOMAINS
    }
    require(isinstance(manifest, dict) and isinstance(manifest.get("files"), dict)
            and manifest["files"].keys() == sizes.keys(), "冻结清单须恰好登记六个正式数据文件")
    data_files = manifest["files"]
    for name, size in sizes.items():
        file = root / "data" / name
        digest = data_files[name]
        require(isinstance(digest, str) and re.fullmatch("[0-9a-f]{64}", digest) is not None,
                f"{name} 的冻结 SHA-256 无效")
        require(file.stat().st_size == size and sha256(file) == digest, f"{name} 的大小或 SHA-256 改变")

    source = root.parent / ".audit" / "source.zip"
    source_digest = sha256(source)
    require(source_digest == SOURCE_ARCHIVE_SHA, "固定源码 ZIP 的 SHA-256 改变")
    member = f"A-Net-Architecture-{SOURCE_COMMIT}/experiments/anet_v2/lang50m/model.py"
    with zipfile.ZipFile(source) as archive:
        require(archive.comment == SOURCE_COMMIT.encode("ascii"), "固定源码 ZIP 的提交注释改变")
        require(archive.namelist().count(member) == 1, "源码 ZIP 的 model.py 缺失或重复")
        require(hashlib.sha256(archive.read(member)).hexdigest() == MODEL_SHA, "model.py SHA-256 改变")
    return {
        "source_commit": SOURCE_COMMIT, "source_archive_sha256": source_digest,
        "model_sha256": MODEL_SHA, "trainer_sha256": sha256(root / "train_pair.py"),
        "data_manifest_sha256": manifest_digest, "data_files": data_files,
    }


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False)


def validate_environment(environment):
    require(isinstance(environment, dict) and environment.keys() == ENV_FIELDS, "执行环境字段不齐")
    require(isinstance(environment["device"], str) and re.fullmatch(r"cuda:[0-9]+", environment["device"]),
            "正式运行的设备须为 CUDA")
    for key in ("gpu", "python", "os", "torch", "cuda"):
        require(isinstance(environment[key], str) and environment[key].strip(), f"环境字段 {key} 缺值")
    for key in ("cudnn", "gpu_total_memory_bytes", "cpu_threads"):
        require(type(environment[key]) is int and environment[key] > 0, f"环境字段 {key} 无效")
    capability = environment["gpu_compute_capability"]
    require(isinstance(capability, list) and len(capability) == 2
            and all(type(value) is int and value >= 0 for value in capability), "GPU 算力字段无效")
    require(environment["float32_matmul_precision"] == "high"
            and environment["cuda_matmul_allow_tf32"] is True
            and type(environment["cudnn_allow_tf32"]) is bool, "浮点环境与正式配置不符")


def validate_record(record, seed, variant, provenance):
    config = expected_config(variant)
    expected = {
        "schema_version": 1, "mode": "formal", "seed": seed, "config": config,
        "shared_depth_config": config["shared_depth_config"], "params": expected_params(variant),
        "provenance": provenance,
    }
    require(isinstance(record, dict)
            and record.keys() == expected.keys() | DYNAMIC_FIELDS | {"environment", "train_starts_sha256"},
            "运行结果字段不符")
    for key, value in expected.items():
        require(canonical(record[key]) == canonical(value), f"字段 {key} 与正式配对协议不符")
    require(valid_digest(record["train_starts_sha256"]), "训练起点 SHA-256 无效")
    validate_environment(record["environment"])
    for key in ("train_seconds", "eval_seconds"):
        require(number(record[key], key) > 0, f"{key} 必须为正")
    allocated, reserved = (record[f"train_peak_{kind}_bytes"] for kind in ("allocated", "reserved"))
    require(type(allocated) is int and type(reserved) is int
            and expected["params"]["storage_bytes_fp32"] <= allocated <= reserved
            <= record["environment"]["gpu_total_memory_bytes"], "训练峰值显存无效")
    checkpoints = (1, 2, 100, 300, 600, 900)
    curve = record["train_loss_curve"]
    require(isinstance(curve, list) and len(curve) == len(checkpoints), "训练检查点缺失")
    for item, step in zip(curve, checkpoints):
        require(isinstance(item, dict) and item.keys() == {"step", "domain", "loss"}
                and type(item["step"]) is int and item["step"] == step
                and item["domain"] == DOMAINS[(step - 1) % len(DOMAINS)], f"训练检查点 {step} 无效")
        number(item["loss"], f"loss@{step}")

    means, windows = record["bits_per_byte"], record["window_bpc"]
    require(all(isinstance(value, dict) and value.keys() == set(DOMAINS) for value in (means, windows)),
            "评价结果须恰好有 text、code、math 三域")
    for domain in DOMAINS:
        values = windows[domain]
        require(isinstance(values, list) and len(values) == WINDOWS, f"{domain} 评价窗口数须为 {WINDOWS}")
        average = statistics.mean(number(value, f"{domain} 窗口 BPC") for value in values)
        # CUDA float32 分别按 batch 和按窗口归约，结果允许舍入差。
        require(math.isclose(number(means[domain], f"{domain} 平均 BPC"), average, rel_tol=2e-6, abs_tol=1e-7),
                f"{domain} 的记录平均 BPC 与 160 个窗口的重算平均不符")
    check_close(number(record["bits_per_byte_mean"], "宏平均 BPC"),
                statistics.mean(means.values()), "宏平均 BPC")


def paired_result(seed, records, source_hashes):
    models = {}
    for variant in VARIANTS:
        row = records[seed, variant]
        models[variant] = {
            "bpc": {domain: row["bits_per_byte"][domain] for domain in DOMAINS},
            "macro_bpc": row["bits_per_byte_mean"],
            "train_seconds": row["train_seconds"],
            "peak_bytes": row["train_peak_allocated_bytes"],
            "peak_reserved_bytes": row["train_peak_reserved_bytes"],
            "record_sha256": source_hashes[seed, variant],
        }
    a, b = (models[variant] for variant in VARIANTS)
    return {
        "seed": seed,
        "train_starts_sha256": records[seed, "d8"]["train_starts_sha256"],
        "models": models,
        "difference_bpc": {
            **{domain: a["bpc"][domain] - b["bpc"][domain] for domain in DOMAINS},
            "macro": a["macro_bpc"] - b["macro_bpc"],
        },
    }


def collect(root):
    output = root / "results" / "lm"
    expected = expected_files()
    paths = {path.name: path for path in output.glob("*.json")}
    missing = sorted(expected.keys() - paths.keys())
    extra = sorted(paths.keys() - expected.keys())
    require(not extra, f"发现非预定或重复文件 {', '.join(extra)}")
    if not paths:
        return None, missing, 0

    provenance = validate_provenance(root)
    environment = None
    records, source_hashes = {}, {}
    starts_by_seed, seed_for_starts = {}, {}
    for name, path in sorted(paths.items()):
        seed, variant = expected[name]
        try:
            raw = path.read_bytes()
            record = strict_json(raw)
            validate_record(record, seed, variant, provenance)
            candidate_env = record["environment"]
            if environment is None:
                environment = candidate_env
            require(canonical(candidate_env) == canonical(environment), "两种模型或不同种子的执行环境不一致")
            starts = record["train_starts_sha256"].lower()
            require(starts_by_seed.setdefault(seed, starts) == starts, "同种子两模型的训练起点 SHA-256 不匹配")
            require(seed_for_starts.setdefault(starts, seed) == seed, "不同种子重复使用训练起点 SHA-256")
            records[seed, variant] = record
            source_hashes[seed, variant] = hashlib.sha256(raw).hexdigest()
        except (ValueError, OSError, OverflowError) as exc:
            raise InvalidRecord(f"{name}：{exc}") from exc

    n_pairs = sum(all((seed, variant) in records for variant in VARIANTS) for seed in SEEDS)
    if missing:
        return None, missing, n_pairs
    pairs = [paired_result(seed, records, source_hashes) for seed in SEEDS]
    return {
        "schema_version": 1,
        "provenance": provenance,
        "environment": environment,
        "pairs": pairs,
        "summary": summarize_pairs(pairs),
    }, [], n_pairs


def run(root, verify=False):
    try:
        report, missing, n_pairs = collect(root)
        if missing:
            print(f"复验未完成。已验收 {len(expected_files()) - len(missing)}/20 条记录，{n_pairs}/10 个配对。")
            print(f"缺失 {', '.join(missing)}")
            return 2
        save_or_verify(root / "results" / "lm_analysis.json",
                       json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", verify)
        save_or_verify(root / "LM_RESULTS.md", render_markdown(report), verify)
    except (ValueError, OSError, OverflowError, zipfile.BadZipFile) as exc:
        print(f"复验未完成。{exc}", file=sys.stderr)
        return 1
    print("十个配对全部通过验收，已有结论与重算一致。" if verify else "十个配对全部通过验收，已写入正式结论。")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="验收 900 步语言模型配对记录并计算主终点")
    parser.add_argument("--verify", action="store_true", help="只读核对已有结论文件")
    args = parser.parse_args(argv)
    return run(ROUND2, verify=args.verify)


if __name__ == "__main__":
    raise SystemExit(main())
