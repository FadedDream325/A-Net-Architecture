from pathlib import Path
import json
import math
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

source = Path(sys.argv[1])
s = json.loads(source.read_text(encoding="utf-8"))
font = FontProperties(fname="C:/Windows/Fonts/msyh.ttc")
matplotlib.rcParams["axes.unicode_minus"] = False
plt.style.use("seaborn-v0_8-whitegrid")
fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.5), layout="constrained")
colors = {"transformer12": "#55667d", "current-shared-depth": "#c77731", "selected-shared-depth": "#087e7e"}
label = {"transformer12": "Transformer-12L", "current-shared-depth": "Shared-Depth 8+4", "selected-shared-depth": "Shared-Depth 10+2"}
ax = axes[0]
for name, values in s["stages"]["stage1"].items():
    c = values["config"]
    on = c["task_embedding"]
    x, y = values["unique_params"] / 1e6, values["mean_bpc"]
    ax.scatter(x, y, marker="^" if on else "o", s=50, c="#ae6735" if on else "#087e7e", zorder=3)
    if not on:
        ax.annotate(f'{c["shared_blocks"]}+{c["private_blocks"]}', (x,y),
                    xytext=(-9, 8), textcoords="offset points", fontsize=9)
ax.scatter([], [], marker="o", color="#087e7e", label="任务向量关")
ax.scatter([], [], marker="^", color="#ae6735", label="任务向量开")
ax.set_title("共享深度筛选 · 单 seed", fontproperties=font, loc="left", fontsize=12, pad=10)
ax.set_xlabel("唯一参数量（百万）", fontproperties=font)
ax.set_ylabel("三域宏平均 BPC", fontproperties=font)
ax.set_ylim(3.206, 3.230)
ax.legend(prop=font, frameon=False, loc="upper right")
ax = axes[1]
for name in colors:
    if name not in s["stages"]["stage3"]:
        continue
    v = s["stages"]["stage3"][name]["macro_bpc_curve"]
    xs, ys = list(map(int,v)), list(v.values())
    ax.plot(xs, ys, linewidth=2, marker="o", markersize=4, color=colors[name], label=label[name])
ax.set_title("最终训练曲线 · 3 个 seed 的均值", fontproperties=font, loc="left", fontsize=12, pad=10)
ax.set_xlabel("训练步数", fontproperties=font)
ax.set_ylabel("三域宏平均 BPC", fontproperties=font)
ax.set_xticks([192,384,768,900])
ax.legend(frameon=False, loc="upper right", fontsize=8)
ax = axes[2]
titles = list(s["stages"]["stage3"]["transformer12"]["file_bpc"])
for i, name in enumerate(colors):
    if name not in s["stages"]["stage3"]:
        continue
    vals = s["stages"]["stage3"][name]["file_bpc"]
    ax.scatter([x+(i-1)*0.1 for x in range(len(titles))], [vals[t] for t in titles],
               c=colors[name], s=42, zorder=3)
ax.set_xticks(range(len(titles)), [t.removesuffix(".py") for t in titles], fontsize=8)
ax.set_title("整文件留出 · 900 步", fontproperties=font, loc="left", fontsize=12, pad=10)
ax.set_ylabel("逐文件 BPC（越低越好）", fontproperties=font)
for a in axes:
    a.spines["right"].set_visible(False)
    a.spines["top"].set_visible(False)
    a.set_axisbelow(True)
fig.savefig(source.with_name("research_results.png"), dpi=190, facecolor="white")
