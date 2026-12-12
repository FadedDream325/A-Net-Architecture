# 对照 C：共享深度 A-Net vs Transformer-12L

共享深度、任务表示、workflow 分配和最终整文件留出结果已整理到[三阶段研究报告](../FINAL_RESEARCH_REPORT.md)。本页保留原对照与中间复测。

> 历史指标说明：旧版 `run.py` 先重复原始语料再切分，默认预算下验证语料已出现在训练集中。本页第 1–7 节为历史结果。修复后的数据与新测量见下方复测，原 1,500 步对照仍待完成。

## 修复后复测：固定验证窗口的 BPC 曲线

本轮对比 12 层 Transformer-12L 与 8 层共享、4 层专属的 Shared-Depth。每域原始语料先切分再独立扩充，保持 1,350,000 训练字节和 150,000 验证字节。两者都用 batch=16、seq=128、AdamW、学习率 0.0003。每个 seed 的两种模型使用相同的训练批次，包括两次文本 warmup 更新。每个评测点使用相同的验证窗口，每域 20 个 batch、每 batch 8 条序列。

| 训练步数（不含 warmup） | 训练 token 数 | Transformer-12L 平均 BPC | Shared-Depth 平均 BPC | Shared-Depth − Transformer |
| ---: | ---: | ---: | ---: | ---: |
| 24 | 49,152 | 4.386 | 3.900 | −0.486 |
| 72 | 147,456 | 3.538 | 3.311 | −0.227 |
| 192 | 393,216 | 3.246 | 3.181 | −0.065 |

表中每格先对文本、代码和数学等权平均，再跨 seeds 2026、2027、2028 平均。192 步时三个 seed 的配对差分别为 −0.061、−0.059、−0.076 BPC。分域结果如下。

| 模型 | 文本 | 代码 | 数学 |
| --- | ---: | ---: | ---: |
| Transformer-12L | 3.559 | 3.355 | 2.825 |
| Shared-Depth A-Net | 3.499 | 3.297 | 2.747 |

两者有效深度均为 12，单次激活参数相差 1,536，唯一参数为 50.18M 对 37.50M（Shared-Depth 对 Transformer-12L）。在当前匹配口径下，Shared-Depth 的早期 BPC 更低，Transformer 从 24 到 192 步追近。192 步仍低于原 1,500 步预算，尚无法判断差距是否会稳定保留。验证集的原始字节位置与训练集分离。文件级或模板级去重仍需单独验证。

`run.py` 新增 `--eval-steps` 保存验证曲线，`--paired-batches` 用独立随机数生成器为两种模型配对训练批次。两项均可选。复测命令如下。

```bash
python -m experiments.anet_v2.lang50m.run \
  --archs transformer37 anet_shared_depth --steps 192 --eval-steps 24 72 192 \
  --paired-batches --seeds 2026 2027 2028 --lr 0.0003 --chars-per-task 1500000 \
  --batch 16 --seq 128 --out-dir runs/lang50m-followup
```

[逐 seed 曲线、模型参数与语料哈希](../results/routing_depth_followup/summary.json)

- 目的：修正之前“A-Net 只激活 2/3 workflow、有效深度 6 层”的结构混淆。
- 设计：每个任务路径固定 12 层：8 个共享 block + 4 个 workflow 专属 block。
- 对照：Transformer-12L，同样 12 层、同样激活参数/FLOPs。
- 数据、seeds、steps、batch、seq、优化器、精度与 50M pilot 完全一致。
- 原始数据：experiments/anet_v2/lang50m/results/run_50m_shared_depth/raw_runs.jsonl

## 延长到 768 步

延用上一节的模型配置、byte-level 切分、配对训练批次与固定验证窗口，重新从 seed 2026、2027、2028 初始化。192 步检查点的逐 seed、逐域 BPC 与上一轮完全一致。

| 训练步数（不含 warmup） | 训练 token 数 | Transformer-12L 平均 BPC | Shared-Depth 平均 BPC | Shared-Depth − Transformer |
| ---: | ---: | ---: | ---: | ---: |
| 192 | 393,216 | 3.246 | 3.181 | −0.065 |
| 384 | 786,432 | 3.137 | 3.060 | −0.077 |
| 576 | 1,179,648 | 2.895 | 2.762 | −0.133 |
| 768 | 1,572,864 | 2.667 | 2.549 | −0.118 |

到 768 步时，三个 seed 的配对差分别为 −0.157、−0.110、−0.089 BPC。文本、代码、数学三域的均值差分别为 −0.110、−0.105、−0.140 BPC。24 到 192 步的差距缩小趋势没有延续到 768 步。此时仍只覆盖约一半的原始 1,500 步预算。两种模型的有效深度和激活参数近似匹配，Shared-Depth 仍有更多唯一参数。

```bash
python -m experiments.anet_v2.lang50m.run \
  --archs transformer37 anet_shared_depth --steps 768 --eval-steps 192 384 576 768 \
  --paired-batches --seeds 2026 2027 2028 --lr 0.0003 --chars-per-task 1500000 \
  --batch 16 --seq 128 --out-dir runs/lang50m-followup-768
```

[延长训练的逐 seed 曲线](../results/routing_depth_extended/summary.json)

## 代码整文件留出复核

新增可选的 `--code-file-split`。它把代码语料的切点移到最接近 90% 的文件边界，再分别扩充两侧。此次训练用前 9 个文件，验证只用完整的 `unittest_case.py`。文本和数学仍采用原切分，各域字节预算和采样规则相同。

重新训练至 192 步后，代码域三 seed 平均 BPC 为 **3.282（Shared-Depth）对 3.321（Transformer-12L）**。配对差为 −0.049、−0.026、−0.041 BPC，均值为 −0.039。该结果覆盖一个完整留出文件和 192 步预算。跨文件的重复内容及不同文件的泛化表现仍需验证。

```bash
python -m experiments.anet_v2.lang50m.run \
  --archs transformer37 anet_shared_depth --steps 192 --eval-steps 192 \
  --code-file-split --paired-batches --seeds 2026 2027 2028 --lr 0.0003 \
  --chars-per-task 1500000 --batch 16 --seq 128 --out-dir runs/lang50m-code-file-192
```

[文件列表、语料哈希与逐 seed 指标](../results/routing_depth_extended/summary.json)

## 1. 参数与结构

| 项目 | A-Net Shared-Depth | Transformer-12L |
|---|---:|---:|
| 唯一参数 | 50,177,024 | 37,503,168 |
| 单次激活参数 | **37,501,632** | **37,503,168** |
| 激活参数差 | 1,536（0.0041%） | — |
| 顺序深度 | **12 层** | **12 层** |
| 共享 block | 8 个（49.5% unique） | 无 |
| 任务专属 block | 2 个 workflow × 4 个 | 无 |
| 参数引用总量 | 约 75.0M | 37.5M |
| FP32 唯一存储 | 200.7 MB | 150.0 MB |

A-Net 路径：

~~~text
embedding -> 8 shared blocks -> 4 task-workflow blocks -> task head
~~~

每个任务只走一条 12 层路径；共享块同时服务两个 workflow。  
与之前的 sparse A-Net 不同，这里**没有把有效深度砍成 6 层**。

## 2. 结果：bits-per-byte（越低越好）

3 seeds mean ± 95% CI：

| 模型 | text | code | math | 平均 |
|---|---:|---:|---:|---:|
| **A-Net Shared-Depth** | **2.537** | **1.736** | 1.527 | **1.933 ± 0.067** |
| Transformer-12L | 2.635 | 1.815 | **1.523** | **1.991 ± 0.033** |
| 差值（A-Net − 对照） | -0.098 | -0.079 | +0.004 | **-0.058** |

- A-Net 在 text 和 code 上更好；math 基本打平（+0.004，可忽略）。
- 平均低 **0.058 bpc**。
- Welch t ≈ -3.35，**p ≈ 0.046**（3 seeds，pilot 级）。
- 这次是**相同 12 层深度、相同激活参数、相同 FLOPs** 的比较；之前的深度混淆被消除了。

## 3. 工程性能

| 模型 | 训练/seed | batch1 P50 | batch16 P50 | 峰值显存 |
|---|---:|---:|---:|---:|
| A-Net Shared-Depth | 100.3 s | **3.00 ms** | **14.89 ms** | 1.59 GB |
| Transformer-12L | 101.7 s | 4.70 ms | 15.23 ms | 1.51 GB |

- A-Net batch1 延迟明显更低；batch16 略低。
- 峰值显存略高（唯一参数 50M vs 37.5M）。
- 这里也不是“A-Net 计算更少”：激活参数和深度都匹配，差异主要来自共享结构和实现路径。

## 4. 历史结果与待验证假设

1. **之前 A-Net 更差，很大程度上是因为 sparse A-Net 把有效深度从 12 层降到了 6 层。**
2. 把参数组织成“共享深度 trunk + 任务专属 tail”，在相同深度/激活参数下，A-Net 可以**不弱于甚至优于** Transformer-12L。
3. 参数共享不一定损害表达能力；关键是不能用“减少深度/激活路径”来换共享。
4. 这支持 A-Net 的共享机制，但仅限于这个 50M char-level pilot。

## 5. 与之前结果的关系

| 模型 | 激活参数 | 有效深度 | 平均 bpc |
|---|---:|---:|---:|
| A-Net Shared-Depth | 37.50M | 12 | **1.933** |
| Transformer-12L | 37.50M | 12 | 1.991 |
| Transformer-16L | 49.92M | 16 | 2.007 |
| Shared Backbone | 50.18M | 16 | 1.975 |
| Sparse A-Net | 37.50M | **6** | 2.141 |

- Sparse A-Net 的差，主要是浅路径/路由造成的；不是“共享”本身的判决。
- Shared-Depth A-Net 是三者中最好的，而且唯一参数 50M、激活参数 37.5M。

## 6. 局限

- 只有 3 seeds；p≈0.046 是 pilot 级，接近 0.05，不能当作最终显著性。
- 3M tokens、char-level 三域任务，模型远未收敛。
- 这里的 A-Net 是简化的“shared trunk + task tail”，不是原始多 workflow terminal 结构。
- 没有 SFT、没有 MMLU/GSM8K/HumanEval。
- 没有测试结果缓存；cache 收益仍未验证。
- 唯一参数 50M 中有一部分是另一个 workflow 的 tail，对当前 task 不激活；这是共享/专属折中，不是纯浪费。

## 7. 结论

对照 C 的架构实现对齐了有效深度与激活计算。Shared-Depth 是否具有独立验证集上的 BPC 优势，仍需用修正的数据切分复测。该 pilot 的适用范围包括以下限制：

- 不能外推到 1B/2B；
- 不能宣称 MMLU/GSM8K/HumanEval 能力；
- 不能把 0.058 bpc 的差异当作最终定论。

下一步应做：

1. 更多 seeds（5–10）；
2. 更长 token 预算；
3. dense/shared-depth 消融；
4. 在 1B 规模验证共享深度是否仍成立。
