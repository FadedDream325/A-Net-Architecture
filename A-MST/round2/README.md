# 第二轮复现

[研究报告](A-MST_R2_REPORT.md) · [语言逐对结果](LM_RESULTS.md) · [训练前协议与程序哈希](PROTOCOL.sha256)

从解压后的 **A-MST 根目录**运行。仅复核已保存的语言结果与留出数据时，使用 Python 3.12 标准库即可，无需显卡。

```powershell
python -B round2/prepare_data.py --verify
python -B round2/analyze_lm.py --verify
```

原始训练字节来自 `.audit/source.zip`。按[资产索引](../ARTIFACT_INDEX.md)恢复冻结语料和窗口。重新生成窗口所用的 Gutenberg 文本和 CPython 源文件见[数据协议](DATA_PROTOCOL.md)，许可见 [CPython 许可](sources/cpython312/LICENSE.txt)。`round2/data/manifest.json` 包含输入与窗口摘要。禁止将训练模型的输入与评价段拼接。归档解压后不要改换行符，否则会破坏哈希。

### 数学实验及测试

本轮 CPU 实验使用 Python 3.12.10、NumPy 2.2.6、PyTorch 2.9.1+cpu。以下脚本的单项运行会重新写入相应数学结果，建议使用解压副本。`adam_order.py` 依赖第一轮 `experiments/micro_sgd.py` 与原始归档。

```powershell
python -B -m unittest discover -s round2 -p "test_*.py" -v
python -B round2/adam_order.py
python -B round2/selection.py
```

### 可选的 GPU 重训

[训练器说明](TRAINER.md)和[登记](REGISTRATION.md)列出完整条件。正式训练使用独立环境中的 PyTorch 2.9.1+cu130，安装索引见 [PyTorch 历史版本](https://pytorch.org/get-started/previous-versions/)。在新副本中恢复 `round2/data` 的冻结文件及 `.audit/source.zip`，并保留训练源码，令 `round2/results/lm`、`lm_smoke` 从空目录开始，且不要预放 `LM_RESULTS.md` 和 `results/lm_analysis.json`。已有记录时训练器校验后跳过，避免覆盖。训练器默认空闲显存要求为 5 GiB，本轮以命令行配置 3.25 GiB 为启动下限，实际峰值见报告。

```powershell
python -B round2/train_pair.py --smoke --min-free-gib 3.25
python -B round2/train_pair.py --min-free-gib 3.25
python -B round2/analyze_lm.py
python -B round2/analyze_lm.py --verify
```

CPU 与 CUDA 版环境分别安装。GPU 计时、显存和浮点结果可能随驱动与硬件变化。哈希与单测用于验证记录、配对和计算实现，不能代替独立训练重复。
