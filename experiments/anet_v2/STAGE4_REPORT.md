# A-Net v2 阶段 4 综合实验报告

- 分支：experiment/anet-v2
- 代码提交：a0dc8bf（可变 workflow 数 / Stage 4 runner）
- 数据：experiments/anet_v2/results/stage4/
- 规模：540 个训练 run + 80 个缓存 stream + 160 个缓存对照 stream
- 失败：0
- 默认策略：gradient_isolation=detach_both；active_mode=pair；缓存键 identity

> 历史结果说明：旧版 `detach_both` 用任务编号识别主 workflow。3 个任务映射到 2 个 workflow 时，任务 2 的主 workflow 输出被错误地停止梯度。已修复为使用 `task_id % num_workflows`。本页第 1 节起的历史 2-workflow 结果仍需按原预算复测。

## 修复后复测：双 workflow 的训练预算与梯度隔离

本轮固定宽度 128、medium 相关性、pair 路由，每个任务用 1,024 / 256 / 256 个训练、验证和测试样本，batch=128。72 步和 192 步分别覆盖 3 和 8 个完整 epoch。表中的分类准确率是任务 0 和任务 2 的算术平均，回归任务单独报告 MSE。

| 隔离 | 步数 | seeds | 模型 | 分类平均准确率 | 任务 2 准确率 | 回归 MSE |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| `detach_both` | 18 | 2026 | Basic / Reuse | 54.69% | 25.78% | 0.47147 |
| `detach_both` | 18 | 2026 | Share / Full | 48.05% | 20.70% | 0.50377 |
| `detach_both` | 72 | 2026–2028 | Basic / Reuse | 70.51% | 52.99% | 0.17794 |
| `detach_both` | 72 | 2026–2028 | Share / Full | 72.01% | 55.34% | 0.19469 |
| `detach_both` | 192 | 2026–2028 | Basic / Reuse | 82.23% | 73.70% | 0.03781 |
| `detach_both` | 192 | 2026–2028 | Share / Full | 81.90% | 73.44% | 0.04624 |
| `detach_aux` | 192 | 2026–2028 | Basic | 84.24% | 76.95% | 0.02990 |
| `detach_aux` | 192 | 2026–2028 | Share | 84.31% | 76.69% | 0.03124 |

- runner 按任务顺序训练，每个任务每 epoch 有 8 步。18 步的历史短跑分给任务 0、1、2 的更新次数为 8、8、2。同一 seed 下，Share 相对 Basic 的分类差距从 −6.64 个百分点缩到 192 步的 −0.39 个百分点。任务 2 在 192 步组分别获得 64 次更新。
- 192 步的 `detach_both` 下，Share 的唯一参数为 26,446，Basic 为 34,702，约少 23.8%。三 seed 分类平均差距为 −0.33 个百分点，回归 MSE 为 0.04624 对 0.03781。72 步的分类差距随 seed 改变方向。
- 192 步改为 `detach_aux` 后，Basic 和 Share 的分类平均分别增加约 2.02 和 2.41 个百分点，回归 MSE 均下降。该设置让主路径的 cross block 可训练，辅助 workflow 仍隔离。因为 Basic 也受益，改善与 cross block 恢复学习相符，单靠这组结果无法归因于参数共享。
- 梯度与更新审计覆盖 3 个任务、4 种隔离及 Share/Full 两条前向。任务 2 的主 workflow 始终是 0。在 `detach_both` 和 `detach_aux` 下，辅助 workflow 1 的 own block 均未获得梯度或更新。共享块只在 `none` 与 `detach_aux` 获得梯度。24 项梯度与优化器检查全部通过。
- 30 个新训练 run 都完成。Basic/Reuse 和 Share/Full 在本轮使用相同隔离方式、步数和 seed 时，测试指标逐项一致。此处关闭了缓存延迟专项评估。[逐 seed 指标与梯度审计](results/routing_depth_followup/summary.json)

复现时在仓库根目录用 CUDA 运行。为每个实验使用新的输出目录。报告中列出的 18 步数据来自[上一轮短跑](results/bugfix_short_rerun/summary.json)。

```bash
for steps in 72 192; do
  python -m experiments.anet_v2.runners.run_stage4 \
    --widths 128 --workflows 2 --correlations medium --seeds 2026 2027 2028 \
    --epochs 8 --max-steps "$steps" --train-size 1024 --val-size 256 --test-size 256 \
    --batch-size 128 --bench-batches 1 --bench-repeats 8 --no-cache-eval \
    --gradient-isolation detach_both --out-dir "runs/stage4-both-$steps"
done

python -m experiments.anet_v2.runners.run_stage4 \
  --widths 128 --workflows 2 --models anet_basic anet_share --correlations medium \
  --seeds 2026 2027 2028 --epochs 8 --max-steps 192 --train-size 1024 \
  --val-size 256 --test-size 256 --batch-size 128 --bench-batches 1 --bench-repeats 8 \
  --no-cache-eval --gradient-isolation detach_aux --out-dir runs/stage4-aux-192
```

## 后续对照：两个与三个 workflow

延用上节的宽度 128、medium、pair、样本划分、batch=128、学习率 0.001 和 seeds 2026–2028。所有模型各训练 192 步，每个任务 64 次更新。两个 workflow 的数据来自上一轮，三个 workflow 按相同配置新跑 12 次。两组单次前向都激活两个 workflow。增加到三个 workflow 会改变总参数量及辅助路径的组合。

| 隔离 | Workflow 数 | 模型 | 唯一参数 | 分类平均准确率 | 任务 2 准确率 | 回归 MSE |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| `detach_both` | 2 | Basic | 34,702 | 82.23% | 73.70% | 0.03781 |
| `detach_both` | 3 | Basic | 51,217 | 83.98% | 75.26% | 0.03974 |
| `detach_both` | 2 | Share | 26,446 | 81.90% | 73.44% | 0.04624 |
| `detach_both` | 3 | Share | 34,705 | 82.75% | 73.05% | 0.03379 |
| `detach_aux` | 2 | Basic | 34,702 | 84.24% | 76.95% | 0.02990 |
| `detach_aux` | 3 | Basic | 51,217 | 85.42% | 77.47% | 0.03077 |
| `detach_aux` | 2 | Share | 26,446 | 84.31% | 76.69% | 0.03124 |
| `detach_aux` | 3 | Share | 34,705 | 85.22% | 77.73% | 0.04050 |

三个 workflow 在本组的分类平均准确率较高，任务 2 和回归指标的变化取决于模型和隔离方式。三 workflow Share 与双 workflow Basic 的唯一参数只差 3 个，任务 0 的估算 FLOPs 都是 68,096。Share 的单次激活参数更少（26,059 对 34,312），因为同一个共享块被调用两次。在 `detach_aux` 下，三 workflow Share 的分类平均高 0.98 个百分点、任务 2 高 0.78 个百分点，回归 MSE 也由 0.02990 升至 0.04050。这组对照同时改变了 workflow 数量和共享方式，需分别消融才能归因。

```bash
for mode in detach_both detach_aux; do
  python -m experiments.anet_v2.runners.run_stage4 \
    --widths 128 --workflows 3 --models anet_basic anet_share --correlations medium \
    --seeds 2026 2027 2028 --epochs 8 --max-steps 192 --train-size 1024 \
    --val-size 256 --test-size 256 --batch-size 128 --bench-batches 1 --bench-repeats 8 \
    --no-cache-eval --gradient-isolation "$mode" --out-dir "runs/stage4-w3-$mode"
done
```

[配置与逐 seed 结果](results/routing_depth_extended/summary.json)

## 1. 因子设计

2×2：

| 模型 | 参数共享 | 结果缓存 |
|---|---|---|
| Basic | 否 | 否 |
| Share | 是 | 否 |
| Reuse | 否 | 是 |
| Full | 是 | 是 |

其他因子：

- 宽度：128、512、2048
- 相关性：low、medium、high
- workflow 数：2、3、4
- seeds：2026–2030
- epochs：30
- 输入重复率：0/25/50/75%（缓存子集）
- 缓存子集：width=2048、W=3、medium，batch=1/256

## 2. 因子效应（medium，pair）

| width | W | Share Δacc | Reuse Δacc | 交互项 | Share 唯一参数比 | Full 唯一参数比 |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 2 | +0.31 | 0.00 | 0.00 | 0.76 | 0.76 |
| 128 | 3 | -0.16 | 0.00 | 0.00 | 0.68 | 0.68 |
| 128 | 4 | -0.02 | 0.00 | 0.00 | 0.63 | 0.63 |
| 512 | 2 | +1.12 | 0.00 | 0.00 | 0.75 | 0.75 |
| 512 | 3 | +0.01 | 0.00 | 0.00 | 0.67 | 0.67 |
| 512 | 4 | -0.09 | 0.00 | 0.00 | 0.63 | 0.63 |
| 2048 | 2 | +0.72 | 0.00 | 0.00 | 0.75 | 0.75 |
| 2048 | 3 | +0.15 | 0.00 | 0.00 | 0.67 | 0.67 |
| 2048 | 4 | -0.10 | 0.00 | 0.00 | 0.63 | 0.63 |

- **Reuse 的精度效应严格为 0**：训练每个 optimizer step 清空缓存，缓存只影响推理；on/off 输出一致性在阶段 3 已验证。
- **Share 在 W=3/4 精度效应接近 0**（-0.16 到 +0.15 pp）；在 W=2 为正（+0.31 到 +1.12），但 W=2 本身容量不足。
- **交互项为 0**：在本设计下，共享与复用没有额外的精度协同；共享减少存储，复用减少重复执行，二者作用在不同维度。
- 唯一参数比随 W 增加而下降：W=2 约 0.76，W=3 约 0.67，W=4 约 0.63。共享块被更多 workflow 分摊，存储收益更明显。

## 3. Workflow 数量

medium 相关性、各宽度的平均准确率：

| W | Basic | Share | Reuse | Full |
|---:|---:|---:|---:|---:|
| 2 | 83.92 | 84.60 | 83.92 | 84.60 |
| 3 | 95.77 | 95.80 | 95.77 | 95.80 |
| 4 | 95.87 | 95.83 | 95.87 | 95.83 |

- W=2 对 3 个任务明显容量不足（约 84%）；W=3/4 到约 95.8%。
- W=4 相对 W=3 没有稳定精度收益（+0.1 pp 左右），但唯一参数继续增加；增加 workflow 数本身不是免费的容量提升。
- W=2 时共享带来 +0.68 pp，说明在欠容量时共享块提供了一些额外容量；W=3/4 时共享精度基本中性。

## 4. 缓存：正确性与收益边界

缓存子集：width=2048、W=3、medium；重新训练同配置并做 cache on/off 对照。

| 模型 | batch | 重复率 | 命中率 | 执行比 | P50 比（on/off） |
|---|---:|---:|---:|---:|---:|
| Reuse | 1 | 0% | 0.00 | 1.00 | 1.85 |
| Reuse | 1 | 25% | 0.25 | 0.75 | 1.77 |
| Reuse | 1 | 50% | 0.50 | 0.50 | 1.67 |
| Reuse | 1 | 75% | 0.75 | 0.25 | 1.20 |
| Full | 1 | 0% | 0.20 | 0.80 | 1.63 |
| Full | 1 | 25% | 0.40 | 0.60 | 1.70 |
| Full | 1 | 50% | 0.60 | 0.40 | 1.51 |
| Full | 1 | 75% | 0.80 | 0.20 | 1.14 |
| Reuse | 256 | 0% | 0.00 | 1.00 | 1.27 |
| Reuse | 256 | 25% | 0.25 | 0.75 | 1.14 |
| Reuse | 256 | 50% | 0.50 | 0.50 | 1.07 |
| Reuse | 256 | 75% | 0.75 | 0.25 | **0.68** |
| Full | 256 | 0% | 0.20 | 0.80 | 1.11 |
| Full | 256 | 25% | 0.40 | 0.60 | 1.01 |
| Full | 256 | 50% | 0.60 | 0.40 | **0.98** |
| Full | 256 | 75% | 0.80 | 0.20 | **0.67** |

- batch=1：所有配置仍比关闭缓存慢（1.14–1.85×）。
- batch=256：只有高重复率出现净收益；75% 时 Reuse 0.68×、Full 0.67×，50% 时 Full 0.98×。
- Full 的 0% 重复率已有 20% 命中（pair 内共享块复用），但在 batch=1 仍被 key/lookup/store 开销抵消。
- 组合没有产生“1+1>2”的延迟：75% 时 Reuse 0.68、Full 0.67，几乎相同；Full 的优势是同时把唯一参数降到 0.67×，而不是更快。

## 5. 工程性能

- 所有训练/评估输入在 cuda:0；H2D=0；显存守卫开启。
- 训练 run 的峰值显存都远低于 8 GB；未触发共享显存回退。
- 训练 inference 的 batch=1 P50 在 W=3/4、2048 宽度约 0.5–0.7 ms；比 Independent 单任务高，符合 pair 两工作流 + 末端整合的开销。
- 缓存收益边界与阶段 3 一致：大宽度、大 batch、高重复率才有净收益；小 batch/低重复率应关闭缓存。

## 6. 综合结论

1. **基础工作流结构在 W=3/4 时成立**；W=2 对 3 任务容量不足，不能作为“工作流更少但性能保持”的证据。
2. **参数共享的存储收益随 W 增加而增强**：W=2/3/4 的唯一参数比约 0.76/0.67/0.63；精度在 W=3/4 基本中性。
3. **结果复用的训练精度效应为 0**；缓存只影响推理，且只在 batch=256、重复率≥50–75% 时转化为延迟收益。
4. **共享+复用没有精度协同，也没有显著超过单独复用的延迟收益**；它的价值是“更少唯一参数 + 高重复率时的执行减少”，两者分别成立。
5. **扩展性有限制**：W=4 相对 W=3 没有稳定精度提升；W=2 明显欠容量；缓存受 batch/重复率边界约束。
6. **默认关闭缓存仍然正确**；只有确认重复输入、batch 足够大、宽度足够大时才打开。

## 7. 局限

- 缓存精度效应为 0 是设计结果（每 step 清空），不是缓存对训练无影响的实验发现。
- 缓存对照只覆盖 width=2048、W=3、medium；其他 W/宽度的缓存收益需外推谨慎。
- 训练 inference 的 P50 受 GPU 负载影响，不能替代严格的 paired cache benchmark；缓存收益结论以 cache_control 为准。
- 只有合成任务；W=2 的容量不足是任务/宽度特定的，不应直接外推到真实任务。
- detach_both 冻结共享块；如果共享块需要可训练，需单独使用 detach_aux/梯度手术重跑。

## 8. 产物

- 训练汇总：results/stage4/summary.csv
- 因子效应：results/stage4/factorial.csv
- 缓存流：results/stage4/cache_summary.csv
- 缓存 on/off 对照：results/stage4/cache_control_summary.csv
- 原始记录：results/stage4/raw_runs.jsonl（540 条训练 + 80 个 stream）
- 缓存对照原始：results/stage4/cache_control.jsonl（160 个 stream）
- 图：results/stage4/figures/
