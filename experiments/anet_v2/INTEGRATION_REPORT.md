# A-Net v2 研究成果整合报告

## 代码与文档

以 GitHub `main` 的 `75032df` 为基线，保留历史分支、实验目录和已有记录。整合 Shared-Depth 的可配共享深度、工作流映射、零初始化任务向量、固定采样配对、检查点 BPC 与完整文件留出。归档与本地最终版本的四份 Python 源码逐字节核对一致。复用已有的 PyTorch、NumPy、Matplotlib、pytest 依赖。

[仓库首页](../../README.md) · [完整架构](ARCHITECTURE.md) · [三阶段研究与局限](FINAL_RESEARCH_REPORT.md) · [复现指南](REPRODUCIBILITY.md) · [贡献与证据](RESEARCH_CONTRIBUTIONS.md)

## 原始记录索引

| 目录 | 内容 | 训练记录 |
| --- | --- | ---: |
| [bugfix_short_rerun](results/bugfix_short_rerun) | 修复后短跑的摘要、原始数据与可用环境 | 6 |
| [routing_depth_followup](results/routing_depth_followup) | 双 workflow 延长训练、隔离策略、192 步语言对照和 24 项梯度审计 | 36 |
| [routing_depth_extended](results/routing_depth_extended) | 三 workflow、768 步语言对照和单文件留出 | 24 |
| [final_research](results/final_research) | 三阶段原始、配置、计划与最终三文件验证 | 31 |

新整合目录含 97 条训练记录。重叠档案中的相同摘要只保留一份，保留每个不同预算、实现和留出方案。正式报告引用工作区的原始 Markdown，其档案版本仅做了链接适配。现有历史失败记录、勘误及表现不佳的配置均保留。三个输入 ZIP 的 SHA-256 和可用环境记录的出处见[来源清单](results/final_research/archive_sources.json)。包含本机绝对路径的字段做了路径归一化，该清单保留对应原件和入库 SHA-256。

研究证据文本统一为 LF，字节级语料按原实验保留 CRLF 工作区字节。Git 属性固定这两种约定，便于在不同平台复核哈希。来源清单记录文本归一化前后的校验值。

## 结论与尚存问题

在相同 900 步、三个 seed 的最终对照中，8+4、10+2 与 Transformer-12L 的平均 BPC 分别为 2.4193、2.4351、2.5245。三文件宏平均分别为 2.4894、2.5191、2.5998。10+2 相比 8+4 节省唯一参数和训练峰值显存，两个 Shared-Depth 的总参数及训练显存仍高于 Transformer。Stage 4 在延长训练后早期分类差距缩小，回归结果取决于 workflow 数与隔离模式。

三阶段语言实验未随档提供逐次环境快照和完整控制台日志。保留实际存在的 JSONL、可用环境快照、运行命令、报告所述环境和语料校验值。现有 900 步和整文件结果只覆盖小规模字节建模，外部代码仓库、完整训练预算与长上下文仍待研究。

只读校验通过 86 个证据文件 SHA-256、附带语料哈希及 97 条训练记录。最终汇总从原始记录逐字节重建一致，整合验收时检查了 140 个文档内部链接。整合工作区从根目录发现的测试为 105 项通过，含旧 CUDA 兼容脚本的 7 条测试返回值警告。[测试范围与版本](TEST_SCOPE.md)
