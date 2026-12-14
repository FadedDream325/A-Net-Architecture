"""用已完成的 R4 记录比较等活动与近似等唯一存储的模型。"""

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
ARCHS = ("T", "a12", "a10", "a8", "a6")
STEPS = (225, 450, 900)
MATCH_STORAGE = ((592, 3072, "T"), (512, 3072, "a8"))
T95 = 4.30265273
GIB = 1024**3


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def require(condition, error):
    if not condition:
        raise ValueError(error)


def identity(cell):
    return cell["width"], cell["windows_per_domain_train"], cell["architecture"]


def finite(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def paired(t, a):
    require(len(t) == len(a) == 3, "比较需要三个完整训练配对")
    deltas = [left - right for left, right in zip(t, a, strict=True)]
    mean = statistics.mean(deltas)
    sd = statistics.stdev(deltas)
    half = T95 * sd / math.sqrt(3)
    return {"differences_t_minus_anet": deltas, "mean": mean, "sd": sd,
            "ci95_t": [mean - half, mean + half],
            "anet_wins": sum(delta > 0 for delta in deltas),
            "transformer_wins": sum(delta < 0 for delta in deltas),
            "ties": sum(delta == 0 for delta in deltas)}


def load_records(root):
    raw_design = (root / "design.json").read_bytes()
    design = json.loads(raw_design)
    design_sha = sha(raw_design)
    seeds, config = design["seeds"], design["config"]
    require(seeds == [2091, 2092, 2093] and tuple(config["checkpoints"]) == STEPS,
            "R4 种子或正式检查点与登记不符")
    prediction_path = root / "results/predictions.json"
    prediction_raw = prediction_path.read_bytes()
    prediction_sha = sha(prediction_raw)
    prediction = json.loads(prediction_raw)
    require((prediction_path.with_suffix(".sha256")).read_bytes() == f"{prediction_sha}\n".encode(),
            "独立预测登记的内容哈希不符")
    require(prediction["schema_version"] == 1 and prediction["design_sha256"] == design_sha
            and prediction["fit_script_sha256"] == sha((root / "fit_scaling.py").read_bytes()),
            "独立预测登记的设计或拟合源码不符")

    frozen_fits = prediction["fit_records_sha256"]
    keys, records, starts, hashes = {}, {}, {}, {}
    common_provenance = common_environment = None
    for cell in design["cells"]:
        key = identity(cell)
        width, windows, architecture = key
        phase = cell["phase"]
        require(key not in keys and architecture in ARCHS and phase in ("fit", "equal", "holdout"),
                f"设计格重复或无效：{key}")
        keys[key] = cell
        records[key] = []
        for seed in seeds:
            path = f"results/{phase}/s{seed}_d{width}_m{windows}_{architecture}.json"
            raw = (root / path).read_bytes()
            hashes[path] = sha(raw)
            require(phase != "fit" or frozen_fits[path] == hashes[path], f"拟合记录已更改：{path}")
            record = json.loads(raw)
            require(all(record[k] == v for k, v in cell.items()) and record["seed"] == seed
                    and record["round"] == 4 and record["schema_version"] == 1
                    and record["config"] == config, f"记录身份或参数与设计不匹配：{path}")
            provenance = dict(record["provenance"])
            gate = provenance.pop("predictions_sha256", None)
            require(gate == (prediction_sha if phase == "holdout" else None)
                    and provenance["design_sha256"] == design_sha,
                    f"预测门控或设计指纹不符：{path}")
            if common_provenance is None:
                common_provenance, common_environment = provenance, record["environment"]
            require(provenance == common_provenance and record["environment"] == common_environment,
                    f"正式记录的数据、运行环境或源码来源不一致：{path}")
            sample = record["train_starts_sha256"]
            require(isinstance(sample, str) and re.fullmatch(r"[0-9a-f]{64}", sample)
                    and starts.setdefault((seed, windows), sample) == sample,
                    f"同种子同样本规模的训练窗口抽样指纹不一致：{path}")
            require(set(record["checkpoints"]) == {str(step) for step in STEPS},
                    f"正式记录缺少检查点：{path}")
            records[key].append(record)
    require(set(frozen_fits) == {path for path in hashes if path.startswith("results/fit/")}
            and len(set(starts.values())) == len(starts), "拟合文件清单或训练样本独立性不符")
    required_points = {(*key, step) for key, cell in keys.items() if cell["phase"] == "holdout"
                       and key[2] != "T" for step in STEPS}
    predicted_points = [(*identity(point), point["step"]) for point in prediction["holdout_predictions"]]
    require(required_points and len(predicted_points) == len(required_points)
            and set(predicted_points) == required_points, "独立预测点未完整冻结")
    return design, keys, records, {"design_sha256": design_sha, "predictions_sha256": prediction_sha,
                                   "record_sha256": hashes}


def model_summary(records, step):
    stages = [f"train_to_{p}" for p in STEPS if p <= step]
    bpc, throughput, allocated, reserved, seconds = [], [], [], [], []
    for record in records:
        point = record["checkpoints"][str(step)]
        v = point["evaluation_mean_bpc"]["macro"]
        t = sum(record["timing_seconds"][stage] for stage in stages)
        pa = max(record["memory"][stage]["peak_allocated_bytes"] for stage in stages)
        pr = max(record["memory"][stage]["peak_reserved_bytes"] for stage in stages)
        positions = point["train_seen_positions"]
        config = record["config"]
        require(finite(v) and finite(t) and t > 0 and finite(pa) and finite(pr) and 0 < pa <= pr
                and positions == step * config["batch"] * config["seq"], "正式读数或预算不符")
        bpc.append(v)
        seconds.append(t)
        throughput.append(positions / t)
        allocated.append(pa)
        reserved.append(pr)
    params = records[0]["params"]
    return {"bpc_by_seed": bpc, "mean_bpc": statistics.mean(bpc),
            "mean_train_seconds": statistics.mean(seconds),
            "mean_positions_per_second": statistics.mean(throughput),
            "mean_peak_allocated_bytes": statistics.mean(allocated),
            "mean_peak_reserved_bytes": statistics.mean(reserved),
            "train_seen_positions": positions,
            "warmup_seen_positions": records[0]["warmup_seen_positions"],
            "params": params}


def comparisons(design, keys, records):
    groups = sorted({key[:2] for key, cell in keys.items() if cell["phase"] != "equal"})
    matched = []
    for width, m in groups:
        require(all((width, m, arch) in keys for arch in ARCHS),
                f"等活动比较缺少配置：{width}/{m}")
        rows, base = [], None
        for step in STEPS:
            models = {a: model_summary(records[width, m, a], step) for a in ARCHS}
            transformer = models["T"]
            results = {}
            for a in ARCHS[1:]:
                active_ratio = (models[a]["params"]["active_parameters_one_forward"]
                                / transformer["params"]["active_parameters_one_forward"])
                require(abs(active_ratio - 1) <= design["active_match_relative_tolerance"],
                        f"活动参数超过登记容差：{width}/{m}/{a}")
                results[a] = paired(transformer["bpc_by_seed"], models[a]["bpc_by_seed"])
                results[a]["active_a_over_t"] = active_ratio
            if base is None:
                base = {a: point["mean"] for a, point in results.items()}
            for a, point in results.items():
                point["change_from_225"] = point["mean"] - base[a]
            best = min(models[a]["mean_bpc"] for a in ARCHS[1:])
            rows.append({"step": step, "models": models, "t_minus_anet": results,
                         "best_shared_depth": [int(a[1:]) for a in ARCHS[1:] if models[a]["mean_bpc"] == best]})
        matched.append({"width": width, "windows_per_domain_train": m,
                        "D": keys[width, m, "T"]["bytes_per_domain_train"], "checkpoints": rows})
    t_key, a_key = MATCH_STORAGE
    equal = []
    for step in STEPS:
        t, a = [model_summary(records[key], step) for key in MATCH_STORAGE]
        ratios = {name: t["params"][name] / a["params"][name] - 1 for name in (
            "unique_trainable", "active_parameters_one_forward", "reference_parameters",
            "dense_forward_mac_per_sequence")}
        equal.append({"step": step, "models": {"T": t, "a8": a}, "relative_budget_t_minus_a8": ratios,
                      "t_minus_anet": paired(t["bpc_by_seed"], a["bpc_by_seed"])})
    return {"seeds": design["seeds"], "matched_activity": matched,
            "approx_equal_storage": {"t": t_key, "a8": a_key, "checkpoints": equal}}


def row_text(arch, model, comparison):
    p = model["params"]
    error = "—"
    if comparison is not None:
        lo, hi = comparison["ci95_t"]
        error = f"{comparison['mean']:+.5f} [{lo:+.5f}, {hi:+.5f}]"
    wins = "—" if comparison is None else f"{comparison['anet_wins']}/3"
    return (f"| {arch} | {model['mean_bpc']:.5f} | {error} | {wins} "
            f"| {model['mean_positions_per_second']:.0f} "
            f"| {model['mean_peak_allocated_bytes'] / GIB:.3f} / {model['mean_peak_reserved_bytes'] / GIB:.3f} "
            f"| {p['unique_trainable']:,} / {p['active_parameters_one_forward']:,} "
            f"| {p['reference_parameters']:,} | {p['dense_forward_mac_per_sequence']:,} |")


def markdown(result):
    lines = [
        "# R4 实测架构比较", "",
        "BPC 为固定 R2 新留出三域等权均值。差值为同种子 Transformer 减 A-Net，正值表示 A-Net "
        "的 BPC 较低。括号为三个配对差的双侧 95% t 区间，自由度为 2。区间只反映固定评测池下的"
        "训练种子变动。吞吐按截止相应检查点的正式训练位置和训练用时计算，显存是各次正式训练段峰值的种子均值。", "",
    ]
    head = ["", "| 模型 | BPC | T−A 配对差 [95%区间] | A 胜场 | 位置/秒 | 峰值分配/保留 GiB "
            "| 唯一/活动参数 | 参数引用 | 前向 MAC/序列 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for group in result["matched_activity"]:
        lines += [f"## 宽度 {group['width']}，每域 {group['D']:,} 字节", ""]
        for point in group["checkpoints"]:
            best = "、".join(f"{s}/12" for s in point["best_shared_depth"])
            lines += [f"### {point['step']} 步，共享深度比例点均值最优为 {best}", *head]
            lines += [row_text(a, point["models"][a], point["t_minus_anet"].get(a)) for a in ARCHS]
            if point["step"] != 225:
                changes = "、".join(f"{a} {p['change_from_225']:+.5f}"
                                   for a, p in point["t_minus_anet"].items())
                lines += ["", f"T−A 相对 225 步的变化（BPC）为 {changes}。"]
            lines.append("")
    lines += ["## 近似等唯一存储比较", "",
              "宽度 592 的 Transformer 与宽度 512 的 8+4 均使用每域 3,072 窗、相同种子及更新步数。"
              "两者的活动参数与前向 MAC 分别列于表中。", ""]
    for point in result["approx_equal_storage"]["checkpoints"]:
        lines += [f"### {point['step']} 步", *head]
        lines += [row_text("T", point["models"]["T"], None),
                  row_text("a8", point["models"]["a8"], point["t_minus_anet"]), ""]
    ratio = result["approx_equal_storage"]["checkpoints"][0]["relative_budget_t_minus_a8"]
    lines += [f"Transformer 相对 8+4 的唯一参数差为 {ratio['unique_trainable']:+.2%}，"
              f"活动参数差为 {ratio['active_parameters_one_forward']:+.2%}，"
              f"前向 MAC 差为 {ratio['dense_forward_mac_per_sequence']:+.2%}。", ""]
    return "\n".join(lines).encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--portable", action="store_true",
                        help="通过归档 JSON 和冻结源码复算，无需本地模型检查点")
    args = parser.parse_args()
    try:
        design, cells, records, provenance = load_records(ROOT)
        result = {**comparisons(design, cells, records), "provenance": provenance}
        payload = (json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
        outputs = {ROOT / "results/comparison.json": payload, ROOT / "COMPARISONS.md": markdown(result)}
        for path, content in outputs.items():
            if args.verify:
                require(path.read_bytes() == content, f"分析输出不可复算：{path}")
            else:
                with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as target:
                    target.write(content)
                os.replace(target.name, path)
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
