# A-MST × IMDT 第一轮研究与复现

从[总报告](A-MST_MASTER_REPORT.md)进入。结果见 [实验登记](A-MST_EXPERIMENT_REGISTER.md)，数学结论的前提见 [证明登记](A-MST_PROOF_REGISTER.md)。本地代码运行于 Windows、Python 3.12.10。任何平台上的复跑都应从项目根目录执行。

## 快速检查

```powershell
python -B run.py --verify
```

标准库模式会在临时目录用精简数据重算五项基础实验并核对六个 JSON。此模式不复制 ZIP，25 项单测中跳过一项依赖 ZIP 的检查。若只运行 `python -B run.py`，会在当前目录生成结果。仅对已有数据运行单元测试可用 `python -B -m unittest discover -s tests -v`。

## 独立核对原始数据和模型

完整包内含 `.audit/source.zip`，对应[固定提交](https://github.com/FadedDream325/A-Net-Architecture/tree/98433df7c86d8c70b2421fd9debefd87615ca590)。解压交付包时保留该 ZIP 的原始字节，无需再次解压它。归档复核与基础实验只需标准库。

```powershell
python -B run.py --archive --verify
```

以下命令用于需要同时检查原版模型、梯度和张量形状的情形。Python 版本和平台差异可能影响浮点末位。`--verify` 对已保存的 JSON 值做严格比较，单项实验自己的容差见[协议](A-MST-04_EXPERIMENT_PROTOCOL.md)。

```powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install torch==2.9.1 numpy==2.2.6
& .\.venv\Scripts\python.exe -B run.py --archive --torch --verify
```

完整模式从原始 ZIP 在临时副本重建最终九行精简数据，并核对八个 JSON。已验证的 CPU 环境为 PyTorch 2.9.1+cpu、NumPy 2.2.6。实验不需要 GPU 或网络训练。`--verify` 不重写工作区的参考结果。

## 目录

- `experiments/` 和 `tests/` 存放七个实验脚本和标准库测试。`data/` 保存可移植的最终阶段精简数据，`results/` 保存复算结果。
- `A-MST-00` 至 `A-MST-04` 分别涵盖审计、参数模型、动力学、规模和实验。`A-MST_PROGRESS.md` 给出验收与后续依赖。
- 原始 IMDT 证明、报告和数据仍在原有目录。文内指向这些文件的本机绝对路径仅用于追溯，未将原始私人材料复制到压缩包。上游 GitHub 归档保留其许可文件。

## 第二轮

直接查看[第二轮研究报告](round2/A-MST_R2_REPORT.md)、[逐种子结果](round2/LM_RESULTS.md)和[验证命令](round2/README.md)。根目录 run.py 只负责第一轮。
