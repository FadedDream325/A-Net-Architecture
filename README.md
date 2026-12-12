# A-Net

A-Net 是一个多任务模型架构研究项目。它用共享基础层和任务 workflow 组织参数，探索三个问题：不同任务能共享多少参数，重复调用能否复用结果，以及独立 workflow 能否在固定单次计算预算下扩展总参数。仓库包含 2D 合成任务、字节级语言 pilot 和扩展可行性分析。主要实验在单张 RTX 5060 Laptop GPU（8 GB）上完成。

## 当前结果

| 实验 | 观察 |
| --- | --- |
| v2 参数共享 | 在 Stage 1 的 2D 合成任务中，Full 的唯一参数是 Independent 的 0.651×，平均准确率低 0.216 个百分点。batch=1 P50 延迟是 4.75×，大 batch 吞吐是 0.47×。[Stage 1 报告](experiments/anet_v2/STAGE1_REPORT.md) |
| v2 结果复用 | 缓存开关的最大输出差为 0，参数更新后的失效检查全部通过。宽度 2048、batch=256、75% 输入重复的缓存对照中，Reuse 和 Full 的 P50 分别为关闭缓存时的 0.68× 和 0.67×。同一对照的 batch=1 各组均变慢。[正确性测量](experiments/anet_v2/STAGE3_REPORT.md) · [缓存开关对照](experiments/anet_v2/STAGE4_REPORT.md#4-缓存正确性与收益边界) |
| Shared-Depth 语言 pilot | 在 12 层、约 37.50M 激活参数及相同 FLOPs 的设置下，平均 bits per byte 为 1.933，Transformer-12L 为 1.991。文本和代码有所改善，数学接近。每个 seed 约 3M tokens，只有 3 个 seeds，原报告的 Welch 检验 p≈0.046，仍属探索性结果。[匹配对照报告](experiments/anet_v2/lang50m/SHARED_DEPTH_REPORT.md) |
| Isolated 纯域评测 | 在匹配深度和 FLOPs 的 12M-token 纯域实验中，数学 Exact Match 为 0.500 对 0.517，代码语法 Pass@1 为 0.220 对 0.247（A-Net 对 Transformer-12L）。每域 3 个 seeds，区间较宽，当前数据不足以判断两者等效。[纯域隔离报告](experiments/anet_v2/lang50m/PHASE1_ISOLATED_REPORT.md) |

### Isolated 的资源开销

每个任务经过 2 层共享 L1 和自己的 10 层 workflow，直接接任务输出头。各任务的 workflow 彼此独立，单次前向只使用目标任务的路径。

| 指标 | Isolated A-Net | Transformer-12L |
| --- | ---: | ---: |
| 有效深度 | 12 | 12 |
| 唯一参数 | 99.83M | 37.50M |
| 单次激活参数 | 37.50M | 37.50M |
| 估算激活 FLOPs/token | 40.59M | 40.59M |
| Checkpoint | 399.5 MB | 150.1 MB |
| 训练峰值 allocated，逐 run 取峰后求均值 | 1.786 GiB | 1.508 GiB |
| 训练峰值 allocated，所有 run 的最大值 | 1.836 GiB | 1.606 GiB |

显存由两种模型各 6 次纯域训练的原始字节计数换算。该设置下 A-Net 的 checkpoint 约为基线的 2.66×，逐 run 训练峰值均值约高 18%。代码语法 Pass@1 使用 `ast.parse` 检查生成文本，并未评测运行结果。

## 架构与实验版本

- **早期 A-Net** 使用共享 L1、任务专家和固定 Task-ID Top-1 路由。历史报告中的 17% 激活参数比取决于特定宽度和分母，参见 [勘误](ERRATA.md)。
- **v2 合成任务模型** 由 `PreL1` 分配输入，workflow 按显式调用图执行。一个参数块只有一个 owner，可以授权其他 workflow 调用。缓存可按块、输入、配置及参数版本复用结果，`TerminalL1` 按配置整合 workflow 输出。
- **语言模型变体** 分别测试 Sparse、Shared-Depth、NoTerminal 和 Isolated。Sparse 的有效深度为 6 层，Shared-Depth 保留 12 层路径。NoTerminal 与 Isolated 都用任务专用输出头，Isolated 用 2+10 层恢复了与 Transformer-12L 匹配的路径深度。合成任务 Stage 2 的 `detach_both` 是梯度隔离，会冻结共享块。语言 pilot 的 Isolated 指 workflow 之间的结构隔离。

## 实验索引

### 早期模型与 2D 合成任务

| 实验 | 代码或协议 | 结果、报告 |
| --- | --- | --- |
| 早期 demo、复杂任务、延迟与设备检查 | [demo](multitask_anet_demo.py) · [复杂任务](complex_tasks_test.py) · [延迟](benchmark_latency.py) · [CUDA 检查](cuda_compat_test.py) | [历史 PDF](archive/A-Net_Experiment_Report_V3_historical.pdf) · [Stage 0 复核](audit/stage0/REPO_AUDIT.md) · [勘误](ERRATA.md) |
| Scaling、跨层调用消融及冷启动 | [协议](experiments/scaling/PROTOCOL.md) · [训练](experiments/scaling/run_scaling.py) · [冷启动](experiments/scaling/benchmark_cold_starts.py) · [汇总](experiments/scaling/analyze_results.py) | [报告](experiments/scaling/REPORT.md) · [Scaling 结果](experiments/scaling/results/scaling_v1/summary.md) · [跨层消融](experiments/scaling/results/scaling_cross_ablation/summary.md) · [历史 ZIP](A-Net-Architecture-scaling.zip) |
| v2 Stage 1 · 宽度、参数量与推理成本 | [入口](experiments/anet_v2/runners/run_stage1.py) | [报告](experiments/anet_v2/STAGE1_REPORT.md) · [结果](experiments/anet_v2/results/stage1/summary.md) |
| v2 Stage 2 · 共享、Adapter 与梯度隔离 | [入口](experiments/anet_v2/runners/run_stage2.py) | [耦合报告](experiments/anet_v2/STAGE2_REPORT.md) · [隔离报告](experiments/anet_v2/STAGE2_ISOLATED_REPORT.md) · [耦合结果](experiments/anet_v2/results/stage2/summary.md) · [隔离结果](experiments/anet_v2/results/stage2_isolated_both/summary.md) |
| v2 Stage 3 · 缓存正确性与延迟 | [入口](experiments/anet_v2/runners/run_stage3.py) | [报告](experiments/anet_v2/STAGE3_REPORT.md) · [结果](experiments/anet_v2/results/stage3/summary.md) |
| v2 Stage 4 · 共享 × 复用、workflow 数量 | [入口](experiments/anet_v2/runners/run_stage4.py) · [缓存复核](experiments/anet_v2/runners/rerun_stage4_cache_control.py) | [报告](experiments/anet_v2/STAGE4_REPORT.md) · [结果](experiments/anet_v2/results/stage4/summary.md) |
| v2 Router / Cache 重构 | [基准入口](experiments/anet_v2/runners/benchmark_router_cache.py) · [核心实现](experiments/anet_v2/core) | [重构报告](experiments/anet_v2/REFACTOR_REPORT.md) · [结果](experiments/anet_v2/results/refactor_benchmark/summary.csv) |

旧版 Scaling 在复杂合成任务中接近 Independent 的准确率，唯一参数约为其一半。跨层调用原型增加了激活计算，精度收益随规模和任务变化。v2 Stage 1 的比率来自另一套模型和任务矩阵。

v2 Stage 4 共运行 540 次训练（5 个 seeds）。在 medium 相关性、3 个 workflow 的设置中，Share 的唯一参数约为 Basic 的 0.67×，准确率变化为 −0.16 到 +0.15 个百分点。调试与小规模试跑记录可在 [v2 结果目录](experiments/anet_v2/results) 查阅。

### 字节级语言实验与规模分析

| 实验 | 代码 | 结果、报告 |
| --- | --- | --- |
| 50M 三架构 pilot、激活匹配与 Shared-Depth | [训练](experiments/anet_v2/lang50m/run.py) · [模型](experiments/anet_v2/lang50m/model.py) | [三架构](experiments/anet_v2/lang50m/REPORT.md) · [激活匹配](experiments/anet_v2/lang50m/ACTIVE_MATCH_REPORT.md) · [深度匹配](experiments/anet_v2/lang50m/SHARED_DEPTH_REPORT.md) |
| 语言 Phase 0 · 管线 smoke | [入口](experiments/anet_v2/lang50m/phase0.py) | [报告](experiments/anet_v2/lang50m/PHASE0_REPORT.md) · [结果](experiments/anet_v2/lang50m/results/phase0/phase0_results.json) |
| 语言 Phase 1 · 数据和领域比例 | [数据生成](experiments/anet_v2/lang50m/phase1_data.py) · [训练](experiments/anet_v2/lang50m/phase1_train.py) · [汇总](experiments/anet_v2/lang50m/phase1_analyze.py) | [数据报告](experiments/anet_v2/lang50m/PHASE1_DATA_REPORT.md) · [数据清单](experiments/anet_v2/lang50m/data60m/manifest.json) · [混合比例 pilot](experiments/anet_v2/lang50m/PHASE1_PILOT_REPORT.md) |
| 语言 Phase 1 · 纯域、NoTerminal 和 Isolated | [训练](experiments/anet_v2/lang50m/phase1_train.py) · [评测](experiments/anet_v2/lang50m/phase1_eval.py) | [6M 纯域](experiments/anet_v2/lang50m/PHASE1_PURE_REPORT.md) · [NoTerminal](experiments/anet_v2/lang50m/PHASE1_NO_TERMINAL_REPORT.md) · [Isolated](experiments/anet_v2/lang50m/PHASE1_ISOLATED_REPORT.md) · [配置与结果](experiments/anet_v2/lang50m/results) |
| 2B · 可行性检查 | [检查脚本](experiments/anet_v2/scale2b/feasibility.py) | [可行性报告](experiments/anet_v2/scale2b/FEASIBILITY.md) · [执行方案](experiments/anet_v2/scale2b/RECOMMENDATION.md) · [检查结果](experiments/anet_v2/scale2b/feasibility.json) |

## 复现

在仓库根目录运行。先准备与本机 GPU 和驱动兼容的 PyTorch。发布的 CUDA 性能数据来自 CUDA 环境，CPU smoke 用于检查代码入口。

```bash
python -m pip install -r requirements.txt
python -m experiments.scaling.run_scaling --device cpu --scales small --models anet --seeds 2026 --epochs 1 --max-steps 1 --no-benchmark --no-save-checkpoints --out-dir runs/scaling-smoke
python -m experiments.anet_v2.runners.run_stage1 --device cpu --widths 64 --models anet_basic --correlations low --seeds 2026 --epochs 1 --max-steps 1 --no-benchmark --out-dir runs/v2-stage1-smoke
python -m pytest -q
```

- **Scaling 与 v2** 使用各报告的复现命令及 `results/<实验>/config.json` 还原参数。全量运行指定新的 `--out-dir`，例如 `runs/...`，避免把新测量写入仓库的历史结果目录。[v2 入口说明](experiments/anet_v2/README.md)
- **语言 pilot** 使用 CUDA。运行 Shared-Depth 匹配对照可执行下列命令。期望预算为每架构每 seed 1500 步，batch=16、seq=128。
- **语言 Phase 1** 先把 [数据生成脚本](experiments/anet_v2/lang50m/phase1_data.py) 中的 Windows 绝对路径改为本机语料路径，再生成 `data60m` 的二进制数据池。官方记录中的代码语料来自本地 CPython/Anaconda，复现时以 [manifest](experiments/anet_v2/lang50m/data60m/manifest.json) 中的哈希比对数据。评测依赖以 `--save-checkpoints` 重新训练得到的 checkpoint，GitHub 已提供原始指标和配置。

```bash
python -m experiments.anet_v2.lang50m.run --archs transformer37 anet_shared_depth --steps 1500 --seeds 2026 2027 2028 --out-dir runs/lang50m-depth
python experiments/anet_v2/scale2b/feasibility.py
```

## 结果的适用范围

- 合成任务与小规模语言 pilot 衡量不同能力。对比时记录有效深度、每次激活参数、FLOPs、唯一参数和任务数据预算。训练峰值显存、推理延迟、吞吐与 checkpoint 大小分别报告。
- 现有语言实验采用 byte-level tokenizer、有限语料和少量 seeds。独立的推理峰值显存、1B/2B 语言能力与更大规模训练仍待验证。
- DDR5/NVMe 专家卸载、跨节点联合训练和 30B+ 扩展属于工程设想。2B 目录提供的是本机资源检查和方案。

[实验总结 PDF](A-Net_Experiment_Summary.pdf) · [Word](A-Net_Experiment_Summary.docx) · [许可证](LICENSE)
