# A-Net v2 发布说明草稿

本次候选版本汇集显式 workflow、参数所有权、跨模块调用、梯度隔离和条件性结果复用。提供 Shared-Depth 的共享比例、任务映射和任务表示实验入口，以及 97 条修复后训练记录、可校验语料和复现命令。

最终 900 步对照的三域 BPC 为 2.4193（8+4）、2.4351（10+2）和 2.5245（Transformer-12L）。两种 Shared-Depth 的唯一参数和训练峰值显存均高于 Transformer，泛化结果来自同一 CPython 语料的整文件留出。[报告、原始数据与适用边界](FINAL_RESEARCH_REPORT.md)

人工验收时确认 CI 通过、引用署名及版本号，再确定发布 tag。[测试范围](TEST_SCOPE.md) · [英文首页](../../README_EN.md) · [引用元数据](../../CITATION.cff) · [历史材料](../../archive/README.md)
