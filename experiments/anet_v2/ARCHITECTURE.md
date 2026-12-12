# A-Net v2 架构说明

![A-Net v2 工作流架构](figures/workflow-architecture.svg)

## 合成任务实现

`PreL1` 接收输入，静态任务表确定激活 workflow。每个 workflow 拥有自己的参数块，也可按显式调用图访问其他块。`ParameterRegistry` 维护归属和访问关系，共享块为同一个参数对象。`TerminalL1` 按任务整合输出。任务编号按 `task_id % num_workflows` 映射主 workflow，缓存与非缓存前向使用相同规则。

| 机制 | 行为 |
| --- | --- |
| `sparse` / `pair` / `dense` | 激活主 workflow、主 workflow 加相邻 workflow，或所有 workflow |
| `none` / `detach_aux` / `detach_shared` / `detach_both` | 分别控制辅助输出与跨路径块的梯度流 |
| 结果缓存 | 使用块 ID、参数版本、输入标识与执行配置。参数更新后使旧结果失效 |
| 参数与计算记账 | 分别记录唯一参数、参数引用、活动参数与实际执行，避免混用存储和运算 |

[模型实现](core/models.py) · [调用图](core/workflow.py) · [参数注册](core/parameter_block.py) · [缓存](core/result_cache.py) · [记账](core/accounting.py)

## 语言变体

![Shared-Depth 8+4 和 10+2 结构对照](figures/shared-depth-comparison.svg)

Shared-Depth 使用 token embedding、可选的零初始化任务向量、共享 causal blocks、一个静态选中的专属尾部和任务输出头。本研究的每条路径固定 12 层，比较 4+8、6+6、8+4、10+2。默认 8+4，Text/Math 共用一个尾部，Code 使用另一个。任务向量、共享深度、任务映射均可通过实验入口选择。Isolated 和早期 Sparse 的代码与报告作为历史对照保留。

[语言模型](lang50m/model.py) · [实验入口](lang50m/run.py) · [结题报告与局限](FINAL_RESEARCH_REPORT.md) · [核心机制与贡献证据](RESEARCH_CONTRIBUTIONS.md)
