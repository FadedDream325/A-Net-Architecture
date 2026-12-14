"""从冻结的 R4 配对比较复算预注册的架构、数据和进度效应。"""

import argparse
import hashlib
import json
import math
import os
import statistics
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SEEDS = (2091, 2092, 2093)
WIDTHS = (256, 384, 512, 768)
STEPS = (225, 450, 900)
ARCHS = ("a12", "a10", "a8", "a6")
GROUPS = {(d, m) for d in WIDTHS[:3] for m in (1024, 3072)} | {(384, 2048), (768, 3072)}
T95 = 4.30265273


def require(condition, message):
    if not condition:
        raise ValueError(message)


def delta(left, right):
    return [a - b for a, b in zip(left, right, strict=True)]


def summary(values):
    mean, sd = statistics.mean(values), statistics.stdev(values)
    radius = T95 * sd / math.sqrt(3)
    return {"by_seed": values, "mean": mean, "sd": sd, "ci95_t": [mean - radius, mean + radius]}


def read_bpc(report):
    require(tuple(report["seeds"]) == SEEDS, "训练种子或种子顺序与登记不符")
    bpc = {}
    for group in report["matched_activity"]:
        d, m = group["width"], group["windows_per_domain_train"]
        require((d, m) in GROUPS and group["D"] == 129 * m, f"未登记的宽度或数据量：{d}/{m}")
        for point in group["checkpoints"]:
            t = point["step"]
            key = d, m, t
            require(t in STEPS and key not in bpc, f"未登记或重复的检查点：{key}")
            require(set(point["models"]) == {"T", *ARCHS}, f"配置缺失或重复：{key}")
            models = {arch: data["bpc_by_seed"] for arch, data in point["models"].items()}
            require(all(len(values) == 3 and all(type(v) in (int, float) and math.isfinite(v) and v >= 0
                                                   for v in values)
                        for values in models.values()), f"三种子 BPC 不完整或无效：{key}")
            bpc[key] = models
    require(bpc.keys() == {(d, m, t) for d, m in GROUPS for t in STEPS}, "比较记录未覆盖登记的全部设计格")
    return bpc


def effects(report):
    bpc = read_bpc(report)
    candidates, comparisons, best, data_effects = set(), [], {}, []
    for (d, m, t), models in sorted(bpc.items()):
        means = {arch: statistics.mean(models[arch]) for arch in ARCHS}
        best[d, m, t] = [arch for arch, mean in means.items() if mean == min(means.values())]
        for arch in ARCHS:
            paired = summary(delta(models["T"], models[arch]))
            candidate = all(value > 0 for value in paired["by_seed"]) and paired["ci95_t"][0] > 0
            if candidate:
                candidates.add((d, m, t, arch))
            comparisons.append({"width": d, "windows": m, "step": t, "architecture": arch,
                                "delta_t_minus_a": paired, "candidate_advantage": candidate})
    require(len(comparisons) == 96, "登记的比较数应为 96")
    local = [{"widths": [d1, d2], "windows": m, "step": t, "architecture": arch}
             for d1, d2 in zip(WIDTHS, WIDTHS[1:])
             for d, m, t, arch in sorted(candidates)
             if d == d1 and (d2, m, t, arch) in candidates]
    for d in WIDTHS[:3]:
        for t in STEPS:
            differences = {m: delta(bpc[d, m, t]["a8"], bpc[d, m, t]["a10"])
                           for width, m in sorted(GROUPS) if width == d}
            data_effects.append({
                "width": d, "step": t,
                "a8_minus_a10_by_windows": {m: summary(pair) for m, pair in differences.items()},
                "large_minus_small_difference_in_differences": summary(delta(differences[3072], differences[1024])),
            })
    return {
        "seeds": SEEDS,
        "comparisons": comparisons,
        "candidate_count": len(candidates),
        "local_repetitions": local,
        "best_a_by_progress": [
            {"width": d, "windows": m, "best": {t: best[d, m, t] for t in STEPS},
             "changed_225_to_900": best[d, m, 225] != best[d, m, 900]}
            for d, m in sorted(GROUPS)],
        "data_effects": data_effects,
    }


def fmt(result):
    lo, hi = result["ci95_t"]
    details = "、".join(f"{v:+.5f}" for v in result["by_seed"])
    return f"{result['mean']:+.5f} [{lo:+.5f}, {hi:+.5f}] ({details})"


def markdown(result):
    lines = [
        "# R4 数据与架构效应", "",
        "比较单位为 BPC，三对差按种子 2091、2092、2093 排列。区间为双侧 95% 配对 t 区间，"
        "自由度为 2。候选优势格须三对 T−A 均为正且区间下界为正。96 项比较未作多重校正，按探索性结果解读。", "",
        "## 各宽度、数据档与训练进度的最低 A-Net 均值组织", "",
        "| 宽度 | 每域窗数 | 225 步 | 450 步 | 900 步 | 225 至 900 步变化 |",
        "|---:|---:|---|---|---|---|",
    ]
    for row in result["best_a_by_progress"]:
        labels = " | ".join("、".join(row["best"][t]) for t in STEPS)
        change = "有" if row["changed_225_to_900"] else "无"
        lines.append(f"| {row['width']} | {row['windows']} | {labels} | {change} |")
    lines += ["", "## 等活动预算 T−A", "",
              f"共 {result['candidate_count']} 个候选优势格，形成 {len(result['local_repetitions'])} 组相邻宽度局部重复。",
              "宽度的相邻关系按 256、384、512、768 的全序列确定。同一数据档、步数和架构同时满足判据才计入。", "",
              "| 宽度 | 每域窗数 | 步数 | A-Net | 均差 [区间] (三对差) | 优势候选 |",
              "|---:|---:|---:|---|---|---|"]
    for row in result["comparisons"]:
        label = "是" if row["candidate_advantage"] else "—"
        lines.append(f"| {row['width']} | {row['windows']} | {row['step']} | {row['architecture']} "
                     f"| {fmt(row['delta_t_minus_a'])} | {label} |")
    lines += ["", "### 局部重复", ""]
    if result["local_repetitions"]:
        lines += ["| 相邻宽度 | 每域窗数 | 步数 | A-Net |", "|---|---:|---:|---|"]
        for row in result["local_repetitions"]:
            d1, d2 = row["widths"]
            lines.append(f"| {d1}–{d2} | {row['windows']} | {row['step']} | {row['architecture']} |")
    else:
        lines.append("没有格满足局部重复判据。")
    lines += ["", "## 数据档与组织差的交互", "",
              "差中差按种子计算大档 (a8−a10) 减小档 (a8−a10)，负值表示增大数据档后 a8 相对 a10 的 BPC 差缩小。", "",
              "| 宽度 | 步数 | 1024 窗 a8−a10 | 2048 窗 a8−a10 | 3072 窗 a8−a10 | 大减小差中差 |",
              "|---:|---:|---|---|---|---|"]
    for row in result["data_effects"]:
        same = row["a8_minus_a10_by_windows"]
        labels = " | ".join(fmt(same[m]) if m in same else "—" for m in (1024, 2048, 3072))
        lines.append(f"| {row['width']} | {row['step']} | {labels} "
                     f"| {fmt(row['large_minus_small_difference_in_differences'])} |")
    return ("\n".join(lines) + "\n").encode("utf-8")


def self_test():
    groups = []
    for d, m in sorted(GROUPS):
        points = []
        for t in STEPS:
            values = {arch: {"bpc_by_seed": [4, 4, 4]} for arch in ("T", *ARCHS)}
            if d in (256, 512, 768) and m == 3072:
                values["a8"] = {"bpc_by_seed": [3, 3, 3]}
            points.append({"step": t, "models": values})
        groups.append({"width": d, "windows_per_domain_train": m, "D": m * 129, "checkpoints": points})
    result = effects({"seeds": SEEDS, "matched_activity": groups})
    require(result["candidate_count"] == 9
            and [r["widths"] for r in result["local_repetitions"]] == [[512, 768]] * 3
            and result["data_effects"][0]["large_minus_small_difference_in_differences"]["by_seed"] == [-1] * 3
            and len(result["comparisons"]) == 96, "合成配对、差中差或相邻宽度自测失败")
    require(bool(markdown(result)), "合成 Markdown 渲染失败")


def publish(path, content, verify):
    if verify or path.exists():
        require(path.read_bytes() == content, f"已存文件与逐字节复算结果不符：{path}")
        return
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / path.name
        staged.write_bytes(content)
        os.link(staged, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="逐字节核验已保存结果")
    mode.add_argument("--self-test", action="store_true", help="只运行内置的合成用例")
    args = parser.parse_args()
    try:
        if args.self_test:
            self_test()
            print("合成用例通过")
            return
        source = (ROOT / "results/comparison.json").read_bytes()
        result = effects(json.loads(source))
        result["comparison_sha256"] = hashlib.sha256(source).hexdigest()
        payload = (json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
        publish(ROOT / "results/effects.json", payload, args.verify)
        publish(ROOT / "EFFECTS.md", markdown(result), args.verify)
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
