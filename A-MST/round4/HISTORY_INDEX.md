# R3–R4 历史依赖索引

本交付从下列历史归档读取已冻结的源码、数据和校验逻辑。路径均相对于项目根目录。

| 历史归档 | SHA-256 |
|---|---|
| `A-MST_R1_20261214.zip` | `064aa5fefcf83e7cdd026da97c901106be9d13546d7d09151804f4b45c3cf003` |
| `A-MST_R2_20261214.zip` | `f6acd1b395e0b021b563c7e810398f3a73b429d5c38a1cce3e7687abddfa0133` |

以下依赖在历史 ZIP 内均有 `A-MST/` 前缀。合并目录时按下表的根相对路径放置。
固定源码从 R1 或 R2 归档取用，两份内嵌 ZIP 的 SHA-256 相同。其余依赖取自 R2。

| 解压后根相对路径 | SHA-256 |
|---|---|
| `.audit/source.zip` | `4699cdb7a2ef2612df0284fd16222f583949f65e11bbc003a215c83f061e146b` |
| `round2/analyze_lm.py` | `dc9de1f70f5f8348d5e1f3433e5c7f583b13eecec3b61567c073e88bdfb70907` |
| `round2/prepare_data.py` | `e5e1e0760034891c4d9c37c70f186b9845bf4f079276c7877cc6f571fc754f97` |
| `round2/train_pair.py` | `a6f826af3bd595008ecc185a6fb1ac243d90bfaae11f9ff8b88062a87c99a054` |
| `round2/data/manifest.json` | `5a8ff67923b2ce3df955b6edde336e738b948e417ead81448de506a672633191` |
| `round2/data/train_text.bin` | `3b58f112febfaf014c54223b09f9d8c89c428c51dc39af609df03a72f3d3ccd2` |
| `round2/data/train_code.bin` | `9893c6d57a4d0ec892f5ed8f38c63227ac1f720afbf070635290e03a9d82b552` |
| `round2/data/train_math.bin` | `c09e3d03bfae4f29d3aeeeb9a55cb56b24e9e858284035ef286efe8ff065d62b` |
| `round2/data/eval_text.bin` | `636edf42521c31f2facb0b08b6d13532bc8d5ed178979ba9a88cdf5b17bc4a33` |
| `round2/data/eval_code.bin` | `4c4b80b7b3ba9c1d2f74f40f2dc3ab21a3c035ef896400df6149c39f1c37e15e` |
| `round2/data/eval_math.bin` | `32ee679d4a7ef69690edc072a184d3d8d46de9ca51468a6a7e4c97f69cd0343a` |

## 复算

第一种 Python 环境需要 PyTorch 和 NumPy，用于数据字节重建、原始采样核对及 R3 复算。可用 CPU，历史 PyTorch 2.14.1+cpu 与正式 PyTorch 2.9.1+cu130 已通过 R3 窗口复核。
第二种 Python 环境需要 NumPy 和 SciPy，用于 R4 非线性拟合和统计。若同一个解释器具备全部依赖，可省略 `--fit-python`。

```powershell
python -B round4/run.py --stage verify --portable --fit-python "C:/path/to/statistics/python.exe"
python -B round4/archive.py --check-portable --fit-python "C:/path/to/statistics/python.exe"
```

便携核验从双池冻结窗口和逐次 JSON 记录复算统计，跳过本地模型权重二进制核验。在保留正式权重检查点的原工作区，可去掉统一入口的 `--portable` 参数进行完整核验。
归档检查先验证交付 ZIP 的独立 SHA-256、内部路径、CRC 和内容 SHA-256，然后在临时目录给分析工具提供上述历史依赖并运行便携核验。
