# 实验复现指南

在仓库根目录安装与设备兼容的 PyTorch 和 [依赖](../../requirements.txt)。归档使用 Windows、Python 3.14.6、PyTorch 2.14.1+cu130 和 RTX 5060 Laptop GPU。请给复测指定空目录，训练入口会将原始记录追加到指定文件。

```bash
python -m pip install -r requirements.txt
python -m pytest -q tests
python experiments/anet_v2/results/final_research/verify_evidence.py
```

上述校验读取归档和语料，只需 CPU。以下命令实际启动 CUDA 训练，每个阶段使用前一阶段的结果选型。

```bash
python experiments/anet_v2/results/final_research/reproduce_stages.py runs/final-research stage1
python experiments/anet_v2/results/final_research/reproduce_stages.py runs/final-research stage2
python experiments/anet_v2/results/final_research/reproduce_stages.py runs/final-research stage3
```

单配置复现可从[对应目录](results/final_research/runs)读取 `command.json` 的 `python_args`，将最后的输出路径换成新的目录。校验器核对归档 SHA-256、语料、seed、步数、留出文件和报告表的核心数据。重聚合新运行时，先用 `audit_holdout.py RUN_DIRECTORY` 生成重叠审计，再调用 `summarize_study.py RUN_DIRECTORY NEW_SUMMARY_JSON`。归档的运行目录也可以直接作为聚合输入。

早期双 workflow 与语言对照的命令分别见 [Stage 4](STAGE4_REPORT.md) 和 [Shared-Depth 中间复测](lang50m/SHARED_DEPTH_REPORT.md)。归档索引与缺失项见[整合报告](INTEGRATION_REPORT.md)。
