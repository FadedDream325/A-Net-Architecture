# R4 训练器

从 A-MST 根目录调用已配置 PyTorch 的 Python。默认统一入口只读验证，`--stage all` 显式启动两轮实验。统计阶段可通过 `--fit-python` 选择已安装 NumPy 和 SciPy 的解释器。

```powershell
python -B round4/run.py --fit-python path/to/statistics/python.exe
python -B round4/run.py --stage all --fit-python path/to/statistics/python.exe
python -B round4/run.py --stage verify --portable --fit-python path/to/statistics/python.exe
```

可单独执行 R4 训练，或同时给出 `--seed`、`--width`、`--windows`、`--architecture` 复跑设计内的一格。正式留出阶段核验预测文件本体、设计、拟合脚本和全部 105 个拟合阶段记录的 SHA-256，并检查四种 A-Net 架构的三个检查点预测是否齐全。

```powershell
python -B round4/train_scaling.py --write-design
python -B round4/train_scaling.py --smoke
python -B round4/train_scaling.py --phase fit
python -B round4/train_scaling.py --phase equal
python -B round4/train_scaling.py --phase holdout
python -B -m unittest round4.test_train_scaling -v
```

`design.json` 由固定源码的解析式与 PyTorch meta 实例同时核对，共登记 35 个拟合格、1 个等存储对照格及 5 个宽度留出格，每格有 3 条种子轨迹。等活动参数对照采用源码定义，Transformer 的活动记账含完整任务嵌入张量，同时单列逐任务实际访问的参数元素数。密集前向 MAC 包含 QKV、注意力 AV/QK、输出投影、FFN 两层和词表投影，统一按 128 个位置的稠密矩阵乘法计数，不计逐元素算子。

训练从每域的 `m` 个冻结窗口中有放回均匀抽取窗口 ID，配对架构共享同一采样序列。每个模型执行 2 次文本预热和 900 次正式更新。训练器为第 225、450、900 步在同一条训练轨迹上记录 R2 新池的每域 160 个窗口 BPC，并用模型状态指纹检查评价前后权重一致。正式训练吞吐采用排除预热和评测的同步计时。峰值显存按初始化、预热、训练分段及评测分段分别记录。`--smoke` 为 3 种正式尺寸模型独立生成合成训练与评价字节，每个模型完成 2 次预热和 2 次正式更新，结果存入 `results/smoke/`。

每次运行先校验已完成结果及其引用的权重，再从未完成的模型开始。结果与检查点都使用刷盘后硬链接发布，所在文件系统需支持硬链接。已有产物不被覆盖。失败记录追加到 `logs/failures.jsonl`。已保存正式结果时，使用相同训练器源码、数据、设计和 GPU 软件环境续跑。
