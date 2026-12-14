"""核验 R3 正式双池记录，复算配对差中差。"""

import argparse
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
from pickle import UnpicklingError
import statistics
import sys
import tempfile
from zipfile import BadZipFile


ROOT = Path(__file__).resolve().parent
if str(ROOT.parent) not in sys.path:
    sys.path.insert(0, str(ROOT.parent))
from round2 import analyze_lm as r2
from round3 import train_eval

SEEDS = tuple(range(2071, 2081))
VARIANTS = ("d8", "d10")
POOLS = ("old", "new")
DOMAINS = r2.DOMAINS
ENDPOINTS = (*DOMAINS, "macro")
WINDOWS = r2.WINDOWS
T_CRITICAL = 2.26215716285
LABELS = {"d8": "8+4", "d10": "10+2", "old": "旧验证池", "new": "新留出集"}


def mean(values):
    return statistics.fmean(values)


def describe(values):
    return {"mean_bpc": mean(values), "sample_sd_bpc": statistics.stdev(values)}


def paired_statistics(values):
    r2.require(len(values) == len(SEEDS), "配对推断须使用全部 10 个种子")
    estimates = describe(values)
    se = estimates["sample_sd_bpc"] / math.sqrt(len(values))
    center = estimates["mean_bpc"]
    return {
        **estimates,
        "seed_se_bpc": se,
        "seed_t_ci95_bpc": [center - T_CRITICAL * se, center + T_CRITICAL * se],
        "two_sided_sign_flip_p": r2.sign_flip_p(values),
        "negative": sum(value < 0 for value in values),
        "positive": sum(value > 0 for value in values),
        "tied": sum(value == 0 for value in values),
    }


def window_diagnostic(windows_by_pool):
    """先按池、域、窗口平均种子内架构差，再分层估计窗口均值方差。"""
    result = {}
    for pool, windows_by_domain in windows_by_pool.items():
        variances = {}
        for domain, observations in windows_by_domain.items():
            # 新代码域的清单按 inspect.py、pathlib.py、statistics.py 固定配额排列。
            strata = (observations[:54], observations[54:107], observations[107:]) if (
                pool == "new" and domain == "code"
            ) else (observations,)
            variances[domain] = math.fsum(
                (len(group) / WINDOWS) ** 2 * statistics.variance(group) / len(group)
                for group in strata
            )
        variances["macro"] = math.fsum(variances.values()) / len(DOMAINS) ** 2
        result[pool] = variances
    result["did"] = {
        endpoint: math.fsum(result[pool][endpoint] for pool in POOLS)
        for endpoint in ENDPOINTS
    }
    return {
        kind: {endpoint: math.sqrt(variance) for endpoint, variance in estimates.items()}
        for kind, estimates in result.items()
    }


def summarize(pairs, windows_by_pool):
    r2.require(tuple(pair["seed"] for pair in pairs) == SEEDS, "种子配对缺失或乱序")
    deltas = {
        key: {endpoint: paired_statistics([pair[key][endpoint] for pair in pairs]) for endpoint in ENDPOINTS}
        for key in (*POOLS, "did")
    }
    model_bpc = {
        pool: {
            variant: {
                endpoint: describe([pair["models"][variant][pool][endpoint] for pair in pairs])
                for endpoint in ENDPOINTS
            }
            for variant in VARIANTS
        }
        for pool in POOLS
    }
    leave_one_out = [
        {
            "omitted_seed": pair["seed"],
            "did_mean_bpc": {
                endpoint: mean(other["did"][endpoint] for other in pairs if other is not pair)
                for endpoint in ENDPOINTS
            },
        }
        for pair in pairs
    ]
    reversals = {
        endpoint: {
            "old_d8_new_d10": sum(pair["old"][endpoint] < 0 < pair["new"][endpoint] for pair in pairs),
            "old_d10_new_d8": sum(pair["new"][endpoint] < 0 < pair["old"][endpoint] for pair in pairs),
            "same_strict_direction": sum(
                pair["old"][endpoint] * pair["new"][endpoint] > 0 for pair in pairs
            ),
            "tie_in_at_least_one_pool": sum(
                pair["old"][endpoint] == 0 or pair["new"][endpoint] == 0 for pair in pairs
            ),
        }
        for endpoint in ENDPOINTS
    }
    return {
        "n_paired_seeds": len(pairs),
        "direction": "d_pool = 8+4 minus 10+2; DID = d_new minus d_old",
        "t_critical_df9": T_CRITICAL,
        "model_bpc": model_bpc,
        "paired_differences_bpc": deltas,
        "window_independence_diagnostic_se_bpc": window_diagnostic(windows_by_pool),
        "leave_one_pair_out": leave_one_out,
        "reversals": reversals,
        "train_seconds_total": math.fsum(
            pair["models"][variant]["train_seconds"] for pair in pairs for variant in VARIANTS
        ),
    }


def atomic_output(path, content, verify):
    raw = content.encode("utf-8")
    if verify:
        r2.require(path.read_bytes() == raw, f"已有结论与重算不符：{path}")
        return
    pending = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            pending = Path(handle.name)
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(pending, path)
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)


def render_markdown(report):
    summary = report["summary"]
    deltas = summary["paired_differences_bpc"]
    did = deltas["did"]["macro"]
    reversals = summary["reversals"]["macro"]
    lower, upper = did["seed_t_ci95_bpc"]
    old_mean, new_mean = [deltas[pool]["macro"]["mean_bpc"] for pool in POOLS]
    if lower > 0 or upper < 0:
        interaction = "固定评测池上的区间支持相对架构差异随评测池变化。"
    else:
        interaction = "固定评测池上的区间包含零，评测分布交互的方向仍未决。"
    ranking = "两池的宏差点估计方向相反。" if old_mean * new_mean < 0 else "宏差点估计未出现严格的两池排序反转。"
    leave_one = [row["did_mean_bpc"]["macro"] for row in summary["leave_one_pair_out"]]
    lines = [
        "# R3 同一训练权重双池差中差",
        "",
        "固定种子 2071–2080。两套评价均为每域 160 个 128 预测位置窗口。"
        "宏 BPC 为 Text、Code、Math 三域等权平均。池内配对差为 `8+4 − 10+2`，负值表示 8+4 的 BPC 较低。"
        "差中差为 `DID = d_new − d_old`。",
        "",
        f"- 旧池宏差 {old_mean:+.8f} BPC，新留出集宏差 {new_mean:+.8f} BPC。{ranking}",
        f"- DID 均值 {did['mean_bpc']:+.8f} BPC，配对种子标准差 {did['sample_sd_bpc']:.8f} BPC，"
        f"双侧 95% 配对 t 区间 [{lower:+.8f}, {upper:+.8f}] BPC，"
        f"双侧精确符号翻转 p = {did['two_sided_sign_flip_p']:.10g}。{interaction}",
        f"- 宏差方向相反的种子有 {reversals['old_d8_new_d10'] + reversals['old_d10_new_d8']}/10，"
        f"其中旧池 8+4 胜而新池 10+2 胜 {reversals['old_d8_new_d10']} 组，"
        f"反向 {reversals['old_d10_new_d8']} 组，同向 {reversals['same_strict_direction']} 组，"
        f"至少一池打平 {reversals['tie_in_at_least_one_pool']} 组。"
        f"删一后的 DID 宏均值范围为 [{min(leave_one):+.8f}, {max(leave_one):+.8f}] BPC。",
        "",
        "t 区间以固定评测窗口及种子级独立、配对差近似正态为条件。符号翻转比较 1,024 个整对翻转后的绝对均值，"
        "检验零差对称假设。逐域为未经多重校正的描述性结果。比较限于同一训练协议下的这两套评测，"
        "历史轮次反转的主因仍需更多语料或独立评测池复验。",
        "",
        "窗口抽样列先按池及域对同一窗口的两模型作差，再跨种子平均，最后按窗口估计均值标准误。"
        "新池代码域按三来源固定配额分层。宏差及 DID 的窗口标准误假定域和池间协方差为零，"
        "窗口间独立也属于计算假定。旧池存在重叠窗口时，这一读数仅用于诊断。"
        "其条件为现有窗口与语料及本次十个模型配对，未与种子标准误相加。",
        "",
        "| 评测池 | 域 | 8+4 BPC（均值 ± 样本 SD） | 10+2 BPC（均值 ± 样本 SD） |",
        "| --- | --- | ---: | ---: |",
    ]
    for pool, endpoint in itertools.product(POOLS, ENDPOINTS):
        cells = [
            f"{stats['mean_bpc']:.8f} ± {stats['sample_sd_bpc']:.8f}"
            for stats in (summary["model_bpc"][pool][variant][endpoint] for variant in VARIANTS)
        ]
        lines.append(f"| {LABELS[pool]} | {endpoint} | " + " | ".join(cells) + " |")
    lines.extend([
        "",
        "| 统计量 | 域 | 均值 | 配对 SD | 种子 95% t 区间 | 符号翻转 p | 窗口诊断 SE | 负 / 正 / 零 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for kind, endpoint in itertools.product((*POOLS, "did"), ENDPOINTS):
        row = deltas[kind][endpoint]
        low, high = row["seed_t_ci95_bpc"]
        window_se = summary["window_independence_diagnostic_se_bpc"][kind][endpoint]
        lines.append(
            f"| {LABELS.get(kind, 'DID')} | {endpoint} | {row['mean_bpc']:+.8f} | {row['sample_sd_bpc']:.8f} | "
            f"[{low:+.8f}, {high:+.8f}] | {row['two_sided_sign_flip_p']:.8g} | {window_se:.8f} | "
            f"{row['negative']} / {row['positive']} / {row['tied']} |"
        )
    lines.extend([
        "",
        "| 种子 | 旧池 Text / Code / Math / 宏差 | 新池 Text / Code / Math / 宏差 | "
        "DID Text / Code / Math / 宏差 | 删去本种子的 DID 宏均值 |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ])
    for pair, omitted in zip(report["pairs"], leave_one):
        cells = [" / ".join(f"{pair[kind][endpoint]:+.8f}" for endpoint in ENDPOINTS)
                 for kind in (*POOLS, "did")]
        lines.append(f"| {pair['seed']} | " + " | ".join(cells) + f" | {omitted:+.8f} |")
    lines.extend([
        "",
        f"20 次正式训练共计 {summary['train_seconds_total']:.3f} 秒。"
        "耗时与吞吐按正式 900 步计，预热与评价用时见 JSON。峰值为正式训练阶段的 PyTorch 分配显存。",
        "",
        "| 种子 | 8+4 训练秒 | 10+2 训练秒 | 8+4 峰值 MiB | 10+2 峰值 MiB | 8+4 位置/秒 | 10+2 位置/秒 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for pair in report["pairs"]:
        a, b = (pair["models"][variant] for variant in VARIANTS)
        lines.append(
            f"| {pair['seed']} | {a['train_seconds']:.3f} | {b['train_seconds']:.3f} | "
            f"{a['peak_bytes'] / 2**20:.2f} | {b['peak_bytes'] / 2**20:.2f} | "
            f"{a['positions_per_second']:.2f} | {b['positions_per_second']:.2f} |"
        )
    lines += ["", "[结构化结果与输入文件指纹](results/did.json)", ""]
    return "\n".join(lines)


def verify_provenance(root):
    r2_inputs = r2.validate_provenance(root.parent / "round2")
    from round3 import prepare_data

    prepare_data.publish(root / "data", prepare_data.generate(root.parent), verify=True)
    old_manifest = root / "data" / "manifest.json"
    raw = old_manifest.read_bytes()
    manifest = r2.strict_json(raw)
    return {
        "source_commit": r2_inputs["source_commit"],
        "source_archive_sha256": r2_inputs["source_archive_sha256"],
        "model_sha256": r2_inputs["model_sha256"],
        "r2_trainer_sha256": r2_inputs["trainer_sha256"],
        "trainer_sha256": r2.sha256(root / "train_eval.py"),
        "data_old": {
            "data_manifest_sha256": hashlib.sha256(raw).hexdigest(),
            "data_files": manifest["files"],
        },
        "data_new": {
            "data_manifest_sha256": r2_inputs["data_manifest_sha256"],
            "data_files": r2_inputs["data_files"],
        },
    }


def expected_record(seed, variant, provenance, environment, starts):
    config = r2.expected_config(variant)
    shared, private = r2.VARIANTS[variant]
    return {
        "round": 3, "schema_version": 1, "mode": "formal", "seed": seed,
        "config": config, "shared_depth_config": config["shared_depth_config"],
        "shared_depth": shared, "private_depth": private, "eval_pool_order": list(POOLS),
        "params": r2.expected_params(variant),
        "provenance": provenance, "environment": environment, "train_starts_sha256": starts,
    }


def validate_evidence(root, record, expected, torch, portable=False):
    train_eval.validate_record(record, expected)
    total_memory = expected["environment"]["gpu_total_memory_bytes"]
    for phase, peaks in record["memory"].items():
        r2.require(peaks["peak_reserved_bytes"] <= total_memory, f"{phase} 峰值显存超过设备总量")
    weight_hashes = record["weight_sha256"]
    r2.require(weight_hashes["initial"] != weight_hashes["before_eval"], "正式训练前后权重指纹相同")
    checkpoint = record["checkpoint"]
    if checkpoint is not None and not portable:
        path = root / checkpoint["path"]
        r2.require(r2.sha256(path) == checkpoint["sha256"], "检查点文件 SHA-256 不符")
        train_eval.verify_checkpoint(torch, path, weight_hashes["before_eval"])


def build_pair(seed, records, hashes):
    models = {}
    for variant in VARIANTS:
        record = records[seed, variant]
        pool_means = record["evaluation_mean_bpc"]
        tim = record["timing_seconds"]
        gpu = record["memory"]["train"]
        models[variant] = {
            **{pool: {**pool_means[pool]["domains"], "macro": pool_means[pool]["macro"]} for pool in POOLS},
            "train_seconds": tim["train"],
            "timing_seconds": tim,
            "peak_bytes": gpu["peak_allocated_bytes"],
            "peak_reserved_bytes": gpu["peak_reserved_bytes"],
            "positions_per_second": record["train_positions_per_second"],
            "training_positions": record["training_positions"],
            "record_sha256": hashes[seed, variant],
            "weight_sha256": record["weight_sha256"],
            "checkpoint": record["checkpoint"],
        }
    differences = {
        pool: {
            endpoint: models["d8"][pool][endpoint] - models["d10"][pool][endpoint]
            for endpoint in ENDPOINTS
        }
        for pool in POOLS
    }
    return {
        "seed": seed,
        "models": models,
        "train_starts_sha256": records[seed, "d8"]["train_starts_sha256"],
        **differences,
        "did": {endpoint: differences["new"][endpoint] - differences["old"][endpoint] for endpoint in ENDPOINTS},
    }


def paired_windows(records):
    return {
        pool: {
            domain: [
                mean(records[seed, "d8"]["evaluation"][pool][domain][i]
                     - records[seed, "d10"]["evaluation"][pool][domain][i] for seed in SEEDS)
                for i in range(WINDOWS)
            ]
            for domain in DOMAINS
        }
        for pool in POOLS
    }


def collect(root, portable=False):
    expected = {f"s{seed}_{variant}.json": (seed, variant) for seed, variant in itertools.product(SEEDS, VARIANTS)}
    paths = {path.name: path for path in (root / "results" / "lm").glob("*.json")}
    missing = sorted(expected.keys() - paths.keys())
    extra = sorted(paths.keys() - expected.keys())
    r2.require(not extra, f"发现计划以外的正式记录：{', '.join(extra)}")
    if not paths:
        return None, missing, 0

    import torch

    provenance = verify_provenance(root)
    from round2 import train_pair

    environment = None
    records, hashes, starts_by_seed = {}, {}, {}
    weight_digests = set()
    for name, path in sorted(paths.items()):
        seed, variant = expected[name]
        try:
            raw = path.read_bytes()
            record = r2.strict_json(raw)
            r2.require(isinstance(record, dict), "正式记录须为 JSON 对象")
            candidate = record.get("environment")
            r2.validate_environment(candidate)
            if environment is None:
                environment = candidate
            r2.require(r2.canonical(candidate) == r2.canonical(environment), "正式执行环境不一致")
            if seed not in starts_by_seed:
                _, starts = train_pair.batch_plan(torch, seed, r2.expected_config(variant))
                r2.require(starts not in starts_by_seed.values(), "不同种子的训练起点指纹相同")
                starts_by_seed[seed] = starts
            spec = expected_record(seed, variant, provenance, environment, starts_by_seed[seed])
            validate_evidence(root, record, spec, torch, portable=portable)
            digest = record["weight_sha256"]["before_eval"]
            r2.require(digest not in weight_digests, "不同正式任务的训练后权重指纹相同")
            weight_digests.add(digest)
            records[seed, variant] = record
            hashes[seed, variant] = hashlib.sha256(raw).hexdigest()
        except (ValueError, OSError, OverflowError, RuntimeError, UnpicklingError) as exc:
            raise r2.InvalidRecord(f"{name}：{exc}") from exc

    n_pairs = sum(all((seed, variant) in records for variant in VARIANTS) for seed in SEEDS)
    if missing:
        return None, missing, n_pairs
    pairs = [build_pair(seed, records, hashes) for seed in SEEDS]
    return {
        "schema_version": 1,
        "provenance": provenance,
        "analysis_sha256": r2.sha256(root / "analyze.py"),
        "r2_analysis_validation_sha256": r2.sha256(root.parent / "round2" / "analyze_lm.py"),
        "old_pool_reconstruction_sha256": r2.sha256(root / "prepare_data.py"),
        "environment": environment,
        "pairs": pairs,
        "summary": summarize(pairs, paired_windows(records)),
    }, [], n_pairs


def run(root, verify=False, portable=False):
    try:
        if portable:
            print("归档复算模式保留检查点登记和双池权重指纹检查，跳过本地权重文件校验。")
        report, missing, n_pairs = collect(root, portable=portable)
        if missing:
            print(f"R3 未完成。已验收 {len(SEEDS) * len(VARIANTS) - len(missing)}/20 条正式记录，{n_pairs}/10 个配对。")
            print(f"缺失 {', '.join(missing)}")
            return 2
        atomic_output(root / "results" / "did.json", json.dumps(
            report, ensure_ascii=False, indent=2, allow_nan=False,
        ) + "\n", verify)
        atomic_output(root / "DID_RESULTS.md", render_markdown(report), verify)
    except (ValueError, OSError, OverflowError, RuntimeError, ImportError, BadZipFile) as exc:
        print(f"R3 正式分析未通过：{exc}", file=sys.stderr)
        return 1
    print("十个种子配对完整，已有结论与重算一致。" if verify else "十个种子配对完整，已写入 R3 差中差结论。")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="只读核对已有结论与复算结果")
    parser.add_argument("--portable", action="store_true", help="归档复算，跳过本地检查点二进制验证")
    args = parser.parse_args(argv)
    return run(ROOT, verify=args.verify, portable=args.portable)


if __name__ == "__main__":
    raise SystemExit(main())
