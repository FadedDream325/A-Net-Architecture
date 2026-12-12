# 测试范围与版本

| 记录 | 对应版本或改动 | 命令与范围 | 结果 |
| --- | --- | --- | --- |
| 三阶段研究验收 | 以 `75032df` 为基线的三阶段研究工作区，含后续收录进 `3c275f0` 的模型与测试 | `python -m pytest -q -p no:cacheprovider tests`，CPU，关闭 CUDA | 96 通过，2 项 CUDA 测试跳过 |
| 成果整合验收 | 整合提交 `3c275f0` 的工作区 | `python -m pytest -q -p no:cacheprovider`，从仓库根目录发现测试，CUDA 可用，含根目录兼容脚本 | 105 通过，7 条旧脚本返回值警告 |
| 发布门禁 | 发布准备分支及其后续变更 | Ubuntu、Python 3.12、CPU PyTorch，`python -m pytest -q tests`，另运行证据和链接校验 | 见 GitHub Actions |

首两行记录不同测试发现范围和设备。两项 CUDA 测试属于 `tests/`，根目录 CUDA 兼容脚本另有 7 项。短跑和研究训练次数由证据校验器另行核对。
