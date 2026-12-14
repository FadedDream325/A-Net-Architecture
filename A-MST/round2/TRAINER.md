# 第二轮语言实验训练器

在 A-MST 根目录使用已配置 CUDA 的 PyTorch 环境运行。固定源码来自 `.audit/source.zip`，训练器核验 ZIP 注释中的提交 `98433df7c86d8c70b2421fd9debefd87615ca590` 和原版 `model.py` 的 SHA-256 后加载模型。数据读取 `round2/data/manifest.json` 中冻结的六个文件哈希及固定字节长度。三个训练文件各 1,350,000 字节，三个评价文件各 20,640 字节。

```powershell
python -B round2/train_pair.py
python -B round2/train_pair.py --seed 2041 --shared 8
python -B round2/train_pair.py --smoke
python -B round2/train_pair.py --cpu-test
python -B -m unittest round2.test_train_pair -v
```

默认运行 20 个正式模型，按种子从 2041 到 2050。奇数种子先运行 8+4，偶数种子先运行 10+2。单模型入口必须同时提供 `--seed` 和 `--shared`。默认将 PyTorch CPU 线程设为 1，在每个未完成的 CUDA 模型启动前检查至少 5 GiB 空闲显存。可用 `--cpu-threads` 和 `--min-free-gib` 调整这两项。为延续同一批结果，请保持 PyTorch 与设备环境字段一致。

正式输出路径为 `round2/results/lm/s<seed>_d<shared>.json`。启动时检查此目录下的全部 JSON，包含未选中的正式模型。有效记录会跳过，字段、配置、执行环境、训练器、源码或数据指纹不一致会停止。每个模型结束后将已刷盘的临时文件原子发布到最终路径。发布需要结果目录所在文件系统支持硬链接。完成文件始终保留，执行中断后重跑同一命令即可从未完成的模型开始。

`--smoke` 使用正式的模型宽度、batch、序列长度和冻结评价窗口，运行种子 2061 的 8+4 模型，执行两次文本预热、两次计时更新及一次全量评价。结果发布到 `round2/results/lm_smoke/s2061_d8.json`。`--cpu-test` 使用合成字节与缩小的原版模型验证训练和评价路径，无需冻结数据，结果只打印到终端。

## 训练协议

每条前向路径包含 12 个块，模型维度 512、注意力头数 8、FFN 维度 2000，两个工作流按 `(0,1,0)` 映射到 text、code、math，禁用任务嵌入并保留三个任务头。每个模型先对 text 执行两次不裁剪的 AdamW 更新，随后对 text、code、math 每域各执行 300 次交替更新。批量为 16，序列长度为 128，学习率恒为 `3e-4`，权重衰减 `0.01`，正式阶段梯度裁剪阈值为 1。TF32 沿用上游设置，训练不使用 AMP。

每个模型用独立、同种子的 CPU `torch.Generator` 预先生成训练起点。上界沿用上游的 `len(data) - seq - 1`，上界本身不采样。`train_starts_sha256` 按实际消耗顺序拼接每个起点的无符号 64 位小端表示，覆盖两次预热与正式更新。每个种子的两个深度配置使用同一个起点摘要。

第 900 步结束后按域读取 160 个固定窗口，每个窗口 129 个连续字节，前 128 字节预测后 128 字节。每域以 batch 8 评价 20 次，将交叉熵的平均值除以 `ln(2)`。JSON 中 `bits_per_byte` 是域 BPC，`bits_per_byte_mean` 是三个域的等权平均。`window_bpc` 按域记录从文件起点起顺序排列的 160 个窗口 BPC。评价窗口与训练曲线均固定，正式训练仅在最终步评价。

`provenance` 记录固定提交、源码归档、模型成员、训练器文件、原始数据清单及六个数据文件的 SHA-256。`environment` 记录 Python、操作系统、PyTorch、CUDA、cuDNN、GPU、显存和 TF32 状态。`params` 沿用模型源码的参数记账。训练与评价计时均在 CUDA 同步后结束，训练时间和训练峰值显存的测量起点在预热之后。训练曲线记录自然对数单位下的交叉熵。
