# A-MST-00　资料审计与证据边界

2026-12-14。研究依据按“实现与逐次记录、可检查的证明、报告叙述、待验证假设”区分。历史对话只用于定位材料。

## 1　资料来源和缺口

在初始为空的 A-MST 目录、同级研究资料、本地文档和附件中未定位《A-Net_全阶段架构与成果档案.docx》或《IMDT 项目总研究报告 V1.0》（2026-12-13）。Pages 定向检索也未返回对应条目。先查阅本地 `A-Net_Experiment_Summary.docx`，该文件记录的是 2026-10-30、`45ec348` 的历史状态，无法替代新档案。后用 GitHub 插件取得指定 README，并从 [GitHub 固定提交](https://github.com/FadedDream325/A-Net-Architecture/tree/98433df7c86d8c70b2421fd9debefd87615ca590) 下载原始 ZIP。压缩包中只有两份同名英文文件名的实验总结 DOCX。未发现所指定的中文档案。

- [固定提交快照](https://codeload.github.com/FadedDream325/A-Net-Architecture/zip/98433df7c86d8c70b2421fd9debefd87615ca590) 注释为 `98433df7c86d8c70b2421fd9debefd87615ca590`，本次下载 SHA-256 为 `4699cdb7a2ef2612df0284fd16222f583949f65e11bbc003a215c83f061e146b`。README 的 Git blob 为 `b52922648820e386a3cab41e0a73b47df556dd04`，与插件一致。410 个文件中，本地旧副本有 397 个字节一致、4 份 Markdown 不同、另缺 9 个文件。以新快照为准。
- `experiments/anet_v2/results/final_research/summary.json` 所记训练基础提交为 `75032dfc9f6dcfb2995b826fa3c144f4e6af2c8a`。归档提交与训练来源分开登记。归档内哈希一致可证明内部吻合，不能替代重训。
- IMDT 的三份旧 Word 报告抽查了模型、翻转定义与四类反例。独立证明和分支原文件见 [IMDT 审计](IMDT_AUDIT.md)。原报告描述的势垒约 0.1283、四类超额风险比 2.03 属上游结果，本轮未重新计算这两项。没有用概述补齐总报告。

## 2　固定提交的实现与实验

以下路径相对于固定提交。表内历史读数来自原报告，独立复算另列。

| 范围 | 证据位置 | 可保留结论与纠错 |
|---|---|---|
| 原型 A | `multitask_anet_demo.py`、`complex_tasks_test.py`、`ERRATA.md`、`audit/stage0/REPO_AUDIT.md` | 按任务编号仅选一个专家。历史 17% 用单任务对比三任务总和，同口径为 8,770 / 17,154 ≈ 51.1%。旧延迟逐种子波动大 |
| Scaling B | `experiments/scaling/models.py`、`run_scaling.py`、`REPORT.md` | 跨层块在专家内部直接调用，有保留存储但跳过计算的消融。额外参数与算量未带来一致精度收益，自动路由无实验证据 |
| Workflow | `experiments/anet_v2/core/` 下 `parameter_block.py`、`workflow.py`、`models.py`、`accounting.py`、`result_cache.py` | 参数由单一 owner 注册，授权可引用。共享权重与命中缓存是两种机制。末端只接收工作流输出；活动列表、版本、键与训练步影响真实执行 |
| 梯度与优化 | `core/gradient_audit.py`、`core/train.py`、`lang50m/run.py` | 共享块审计取一个重复的 cross ID，在同批最多 512 个输入上逐任务反传。缺梯度补零，范数乘积极小则余弦记零。冻结后的零值不支持“没有冲突”。语言模型按步轮转，合成任务按任务批次分组 |
| 合成 Stage 1 | `runners/run_stage1.py`、`STAGE1_REPORT.md` | Full 相对 Independent 唯一参数 0.651 倍，精度低 0.216 个百分点，batch 1 的 P50 达 4.75 倍。存储和延迟方向不同 |
| 合成 Stage 2 | `runners/run_stage2.py`、`STAGE2_REPORT.md`、`STAGE2_ISOLATED_REPORT.md` | 在耦合组共享块存在负余弦。`detach_both` 同时冻结 cross 路径和断开辅助输出，Basic 也能获益，不能单独归因于跨任务共享 |
| 合成 Stage 3 | `runners/run_stage3.py`、`STAGE3_REPORT.md` | 288 条缓存流，固定随机初始化，用于正确性与计时。输出一致不意味着成本更低 |
| 合成 Stage 4 | `runners/run_stage4.py`、`STAGE4_REPORT.md` | 修复主工作流为任务号模工作流数。双工作流旧结果受影响。修复后 192 步 detach_both 的 Share/Basic 分类为 81.90%/82.23%，MSE 为 0.04624/0.03781。宽 2048、batch 256、75% 重复时缓存才在该对照明显获益，batch 1 反而变慢 |
| 语言变体 | `lang50m/model.py`、`phase0.py`、`phase1_train.py`、`PHASE1_ISOLATED_REPORT.md` | Sparse 的串行深度 6，Shared-Depth 为 12。NoTerminal 的旁路相加不等于 Isolated 的 2+10。Isolated 的数学精确匹配 0.500 对 0.517，语法通过 0.220 对 0.247，均未建立优势或等效 |
| 最终语言研究 | `FINAL_RESEARCH_REPORT.md`、`REPRODUCIBILITY.md`、`results/final_research/` 的 `reproduce_stages.py`、`summarize_study.py`、`audit_holdout.py`、`verify_evidence.py` 和 `runs/` | 144 步 8 组筛选，192 步 7 组各两个种子，900 步 3 组各三个新种子，共 31 次。与合成 Stage 1–4 分开。两种 Shared-Depth 使用任务头、关闭任务向量，Transformer 使用共享头和任务向量，不能归因于深度一个因素 |

**本轮独立检查。** [参数推导及实际执行](A-MST-01_FORMALIZATION.md)定位了 v2 末端头重复计数、Sparse gate 漏计和 Transformer 任务行差异。上游 `phase0.py` 投影与注意力采用不同的乘加换算，40.59M/token 只保留为上游代理。九个语言配置经 meta 张量形状复核。CPU 小实验得到 v2 关闭和开启冷缓存时的分析成本差异，未测量 GPU 指令数。

## 3　最终阶段数据与统计

历史 pilot 先扩充再切分，旧 BPC 和旧显著性不纳入新比较。当前 `lang50m/run.py` 先分原始字节再各自扩充；最终代码域按文件先隔离训练数据。每域预算为训练 1,350,000、验证 150,000 字节，重复内容不增加原始独立样本数。训练使用 AdamW、学习率 0.0003、batch 16、长度 128、900 次正式更新加两次文本预热。正式处理 1,843,200 个字节位置，另有 4,096 个预热位置。验证种子 0。

[独立脚本](experiments/evidence.py)复核四组记录数量 6、36、24、31，共 97 条。核对 86 个证据文件、12 个语料文件的 SHA-256，重建最终代码训练来源哈希。重新枚举留出文件 `argparse.py`、`dataclasses.py`、`functools.py` 对训练源的精确窗口。64、128、256 字节分别命中 878/236,276、37/236,084、0/235,700。重叠窗口高度相关，不能视作独立伯努利试验。文件名不重合仍可共享局部片段。整文件指标另在各留出文件采样并等权，常规验证池受拼接截断影响。

| 模型 | 192 步 | 384 步 | 768 步 | 900 步 | 训练秒数中位 | 文本预热 P50 中位，batch 1 / 16，ms |
|---|---:|---:|---:|---:|---:|---:|
| 8+4 | 3.180642 | 3.033665 | 2.511904 | 2.419320 | 56.780 | 3.504 / 13.405 |
| 10+2 | 3.192509 | 3.062418 | 2.523472 | 2.435136 | 58.305 | 4.597 / 14.484 |
| Transformer | 3.233701 | 3.135629 | 2.641547 | 2.524543 | 58.928 | 3.718 / 14.463 |

每格 BPC 为逐种子三域等权后再平均。10+2 减 8+4 在文本、代码、数学分别为 +0.014952、+0.035053、−0.002558，三域合计均值差 +0.015816，整文件代码差 +0.029698。宏平均次序未被数学域单独复制。对独立且零假设下符号可交换的三对差枚举全部八种翻转，双侧统计用平均差的绝对值。原符号和整体反号至少同样极端，因此最小 p 为 2/8。该分析衡量样本分辨率，未做跨语料、跨任务族显著性论断。

## 4　外部工作与本轮采用范围

- [Standley 等，ICML 2020](https://proceedings.mlr.press/v119/standley20a.html)研究任务分组，[Tripuraneni 等，ICML 2021](https://proceedings.mlr.press/v139/tripuraneni21a.html)分析共享线性表示。两者为控制任务分组和表示维数提供参照，不能替代当前架构的效果测量。
- [Yu 等，NeurIPS 2020](https://proceedings.neurips.cc/paper/2020/hash/3fe78a8acf5fda99de95303940a2420c-Abstract.html)讨论梯度冲突。[Safran 与 Shamir](https://arxiv.org/abs/1908.00045)研究随机重排的 SGD。此处两步展开固定数据次序，不移用其随机优化速率。
- [Loshchilov 与 Hutter](https://arxiv.org/abs/1711.05101)区分解耦权重衰减和正则化。[Kayalar 与 Weinert](https://doi.org/10.1007/BF02551235)给出交替投影误差界，[Ahmadi 等](https://arxiv.org/abs/1111.3427)研究切换系统的联合谱半径与 Lyapunov 函数。本轮对特例直接证明。
- [Hoffmann 等](https://arxiv.org/abs/2203.15556)同时改变模型规模与训练量来研究计算分配。[Xu 与 Raginsky，NeurIPS 2017](https://proceedings.neurips.cc/paper_files/paper/2017/hash/ad71c82b22f4f65b9398f76d8be4c615-Abstract.html)考察信息论泛化界。两者均未提供本实验的参数效率换算值。文献检索针对具体问题，未完成原创性或优先权审查。
