# A-MST-01 参数组织与计算记账

源码基准为 A-Net 的固定提交 `98433df7c86d8c70b2421fd9debefd87615ca590`。执行 `python -B experiments/accounting.py` 可生成 `results/accounting.json`，执行 `python -B -m unittest discover -s tests -p test_accounting.py` 可复核。以下数字是按源码张量形状和调用图计算的解析值。

## 1. 参数对象、路径与复用

设全部可训练的参数元素集合为 `U`，路径 `t` 的第 `j` 次参数调用或索引所用元素为 `S[t,j]`。复用同一权重按对象身份及元素坐标识别。相同形状、数值相同和使用相同输入都不构成同一参数。定义

$$
N_U=|U|,\quad N_A(t)=\left|\bigcup_j S_{t,j}\right|,\quad
N_R(t)=\sum_j |S_{t,j}|,\quad N_R^{\mathrm{tasks}}=\sum_t N_R(t).
$$

设 $U_{\rm reach}=\bigcup_{t,j} S_{t,j}$。同次调用的重复引用比例为 $1-N_A(t)/N_R(t)$；展开任务后，整体重复引用比例为 $1-|U_{\rm reach}|/N_R^{\rm tasks}$。从模型存储看，跨任务共享比例为 $N_{\ge2}/N_U$，其中 $N_{\ge2}$ 是至少被两个任务路径接触的元素数。上述三个比例分别衡量单次重复调用、展开任务后的复用、共享元素的存储占比。固定口径后，必有 $N_A(t)\le N_U$、$N_A(t)\le N_R(t)$、$|U_{\rm reach}|\le N_R^{\rm tasks}$。

正文的主要路径预算保留一整张词元 embedding 表，任务 embedding 和 gate 则按静态选择的行或槽位记数。若关注实际输入访问，序列中有 $m$ 个不同词元时，把 $Vd$ 替换为 $md$。同一参数行随序列重复读取、权重乘到多个样本或 token 上，会改变算量和访存流量，表中参数引用按调用点计一次。一次前向的工作流缓存命中会降低实际执行次数。共享计算结果的多路消费也可只执行一次，反向传播则汇总各消费路径的梯度。这里的活动口径按逻辑前向依赖统计，梯度隔离和数值零梯度需要另外记账。

## 2. 原型 A 与 Scaling B

设 $W$ 个任务、主干宽 $h$、专家宽 $e$。带偏置的线性层 $a\to b$ 有 $(a+1)b$ 个参数及 $ab$ 个前向密集 MAC。原型中，L1 为 $2\to h$，专家为 $h\to e\to2$。写 $P=3h$、$E=(h+3)e+2$，则 $N_U=P+WE$，$N_A=N_R=P+E$，$N_R^{\rm tasks}=W(P+E)$，每样本 MAC 为 $2h+he+2e$，最长路径三次线性变换。$W\ge2$ 时仅 $P$ 跨任务共享。默认 $h=64,e=32,W=3$ 得 $N_U=6630$、$N_A=2338$、$N_R^{\rm tasks}=7014$、MAC 为 2240。路由直接索引一个专家，无门控参数。源码 `multitask_anet_demo.py:35–43,168–215`。

Scaling 的 `anet` 直接复用原型实现；`cross` 在每个专家中插入同一个 $e\to e$ 模块，计算 $z+\mathrm{ReLU}(Bz+b)$ 后再送输出层。记 $Q=(e+1)e$，有 $N_U=P+WE+Q$，$N_A=N_R=P+E+Q$，跨任务共享 $P+Q$（$W\ge2$），MAC 增加 $e^2$，串行线性深度增至四。不同任务的 $z$ 随任务专家变化，因而模块共享本身不提供跨任务输出缓存的命中保证。`cross_off` 保留 $Q$ 的存储，活动和 MAC 恢复原型，展开任务时的可达存储为 $P+WE$。在官方 small 规模，`anet` 的唯一/活动为 100,230/33,922，`cross` 为 116,742/50,434；三档结果见 JSON。Scaling 的原 `active_parameters` 将共享主干基线的所有任务头都纳入活动，按单任务路径应只取一个头。源码 `experiments/scaling/models.py:44–104,107–125,135–188`、`experiments/scaling/scales.py:23–45`。

## 3. v2 Workflow 的注册和实际调用

模型有 $T$ 个任务、$W$ 个工作流。设输入维 $a$、pre-L1 宽 $h$、工作流宽 $e$、任务 $t$ 输出宽 $o_t$。令 $P=(a+1)h$、$B=(h+1)e$、$H_t=(e+1)o_t$。所有工作流各有一个 own 块。无共享时有 $W$ 个 cross 块，共享模式有一个由 `w0` 注册的 cross 块，其余工作流通过 grant 引用同一对象。adapter 模式另为每个工作流分配 $e\to r\to e$ 残差适配器，$r=\max(1,\min(r_0,e))$，适配器参数 $J=(2e+1)r+e$。其他模式设 $J=0$。终端参数总量 $L=\sum_t H_t+TW$。

单次活动列表有 $k$ 个不同的工作流。设 $c_U=W,c_A=k$ 表示无共享，$c_U=c_A=1$ 表示共享。终端在 $k=1$ 时直接使用唯一输出，不读 gates；$k>1$ 时只索引所选槽位，记 $g_k=k\mathbf{1}_{k>1}$。于是

$$
\begin{aligned}
N_U&=P+(W+c_U)B+WJ+L,\\
N_A(t)&=P+(k+c_A)B+kJ+H_t+g_k,\\
N_R(t)&=P+2kB+kJ+H_t+g_k.
\end{aligned}
$$

将各任务实际活动列表代入并累加得到 $N_R^{\rm tasks}$。每个块可按其出现的任务数直接计算 $N_{\ge2}$，包括无 cross 共享时多任务路由到同一个 own/cross 对的情况。若以完整 DAG 里的工作流为展开单位、终端整体计一次，则引用为 $P+2WB+WJ+L$。上游 `cost_summary` 的引用采用另一组边界，计当前路径的注册块调用再加完整终端存储。其活动口径将 $TW$ 全表叠加到选中任务头上，包括 $k=1$ 跳过 gates 的情况。动态路由默认 sparse 选主工作流，pair 选主和循环下一个，dense 选全体；手工 active IDs 去重并检查边界。适配器在 cross 结果之后，own 与 cross 都从同一 pre-L1 输出开始。静态 `_build_graph` 展示工作流依赖骨架，适配器和具体缓存执行以两条 forward 路径为准。源码 `experiments/anet_v2/core/models.py:165–304,328–474,521–548`、`experiments/anet_v2/core/workflow.py:125–161`、`experiments/anet_v2/core/parameter_block.py:121–177`。

无缓存前向逐工作流调用 cross，因此共享 cross 实际执行 $k$ 次，即使它们读取相同对象和同一张 $h_0$。若同次前向的缓存可用且保留条目，冷缓存共享 cross 执行一次，之后 $k-1$ 次命中。恒等键和内容键的命中条件由张量身份或指纹、块 ID、版本及配置共同决定。缓存开关、训练步生命周期、参数更新清理、训练/评估切换和上限都影响跨次命中。缓存降低执行成本，登记的逻辑调用、引用和唯一参数保留原值。混合 batch 实现先按任务排序，再分别调用，并恢复原序；每组路径仍按对应任务计算。源码 `experiments/anet_v2/core/models.py:306–355,367–519`、`experiments/anet_v2/core/result_cache.py:39–94,131–205`。

无缓存密集线性 MAC 为 $ah+2khe+k(2er)\mathbf{1}_{\rm adapter}+eo_t$，冷缓存共享命中 $k-1$ 次时减 $(k-1)he$。按乘加两次算术操作换算，忽略偏置、ReLU、支路相加、门控池化及缓存管理的开销。上游 `ParameterBlock.flops` 将整个 adapter 代理为 $2e^2$，实际两个线性投影贡献 $4er$。在 `cost_summary` 里终端头 MAC 换算值被重复加了一次，原因是 `ForwardAccounting.summary` 已计入 `extra_flops_per_sample`，外层加入同一项。源码 `experiments/anet_v2/core/parameter_block.py:54–64`、`experiments/anet_v2/core/accounting.py:63–77,92–106`、`experiments/anet_v2/core/models.py:358–365,532–548`。

复算上游测试配置 $a=6,h=16,e=8,T=W=3,(o_0,o_1,o_2)=(2,1,5)$，取任务 0、模式 block/pair。唯一参数 737，活动 540，单路径引用 676，其中共享 cross 的 136 元素在该次路径被引用两次。缓存关闭时注册块调用五次，冷缓存命中情形四次，分别为 624、496 线性 MAC。同一配置原 `cost_summary` 报活动 547、引用 737、理论/命中后 FLOPs 1280/1024。原测试验证计数关系和缓存命中，不逐项校验终端和 adapter 公式。源码 `tests/test_accounting.py:10–58`。

## 4. 语言版参数、混合路由与串行深度

CausalBlock 设宽度 $d$、FFN 中间宽 $f$、词表 $V$。Q/K/V 与输出投影共 $4d^2+4d$，两层 FFN 共 $2df+f+d$，两个 LayerNorm 共 $4d$。故每块参数 $p=4d^2+2df+9d+f$。词元 embedding 及最终 LayerNorm 合计 $C=Vd+2d$，每个输出头 $H=(d+1)V$。词元 embedding 与输出头分属不同对象。$d=512,f=2000,V=256$ 时，$p=3\,103\,184$、$C=132\,096$、$H=131\,328$。源码 `experiments/anet_v2/lang50m/model.py:17–55`。

- **Shared-Depth** 按任务静态选一个尾部，顺序为词元 embedding、可选任务向量、$S$ 个公共块、所选工作流的 $O$ 个尾部块、公共归一化和任务头。$N_U=C+(S+WO)p+TH+\varepsilon Td$，$N_A=N_R=C+(S+O)p+H+\varepsilon d$，深度 $S+O$。默认 $T=3,W=2$、映射 $(0,1,0)$，两个任务共用一个尾部，其 $Op$ 也属于跨任务共享。在上游参数报表，`shared_params` 只计 $Sp$，`reference_parameters` 为 $N_U+(W-1)Sp$，相当于按工作流复制公共深度、先合计其余存储一次。默认映射用取模；显式映射需覆盖每个工作流。源码 `experiments/anet_v2/lang50m/model.py:128–173,342–359`、`experiments/anet_v2/lang50m/run.py:159–169,221–231`。
- **Sparse** 即语言 `ANetLM`，有 2 个 pre 块、3 个各 4 块的工作流和一套 2 块的 shared 旁路。由 pre 输出形成 shared 结果一次；两个被选工作流各从 pre 输出串行运行 4 块，分别加入已计算的 shared 结果，然后用两个任务 gate 做 softmax 加权并接任务头。唯一块 16、单次执行 12、最长串行块深度 6。$N_U=C+16p+3H+9$，$N_A=N_R=C+12p+H+2$。三个任务循环选相邻工作流，每个工作流都会被两个任务选择。上游活动报表漏了被索引的 2 个 gate 元素；引用报表为 $N_U+2p$，按 shared 结果的第二个消费端再加一份参数。两个消费端均没有重复调用 shared 块。同名的 v2 `active_mode="sparse"` 只选一个运行流。源码 `experiments/anet_v2/lang50m/model.py:81–125,303–318`、`experiments/anet_v2/lang50m/phase0.py:180–185`。
- **NoTerminal** 沿用 2 个 pre、三个 4 块工作流、2 个 shared 旁路块，单次只选一个工作流，并把它的输出与 shared 旁路相加后送任务头。不存在 gates 张量。$N_U=C+16p+3H$，$N_A=N_R=C+8p+H$，执行 8 块，串行块深度仍为 6。默认每个尾部只服务一个任务。源码 `experiments/anet_v2/lang50m/model.py:176–219,334–341`。
- **Isolated** 公用词元 embedding、2 块 L1 及最终归一化。每个任务使用自己的 10 块尾部和头。$N_U=C+32p+3H$，$N_A=N_R=C+12p+H$，执行、串行深度均 12。上游报表 `shared_params=0` 仅反映其分类口径，L1 两块仍然共享。另有 **L1Workflow** 控制组，串行共享前缀为 2 块 L1 加 8 块公共深度，再接三个 2 块尾部之一。其唯一 16 块，活动和深度各 12；Shared-Depth 10+2 默认只有两个尾部。源码 `experiments/anet_v2/lang50m/model.py:222–300,319–333`、`experiments/anet_v2/lang50m/phase1_train.py:54–65`。
- **Transformer** 通过词元 embedding 与三行任务 embedding 构造输入，每个单任务 forward 只选一行，再依次运行所有块，经归一化接同一个头。$N_U=C+Lp+H+3d$，$N_A=N_R=C+Lp+H+d$。上游报表将三个任务的 embedding 行共算为活动。源码 `experiments/anet_v2/lang50m/model.py:35–55,303–307,351–359`。

| 语言配置 | 唯一参数 $N_U$ | 活动 $N_A$ | 上游活动 | 上游引用 | 执行块 / 深度 |
|---|---:|---:|---:|---:|---:|
| Shared-Depth 8+4 | 50,177,024 | 37,501,632 | 37,501,632 | 75,002,496 | 12 / 12 |
| Shared-Depth 10+2 | 43,970,656 | 37,501,632 | 37,501,632 | 75,002,496 | 12 / 12 |
| Shared-Depth 10+2，带任务向量 | 43,972,192 | 37,502,144 | 37,502,144 | 75,004,032 | 12 / 12 |
| Transformer-12L | 37,503,168 | 37,502,144 | 37,503,168 | 37,503,168 | 12 / 12 |
| Transformer-16L | 49,915,904 | 49,914,880 | 49,915,904 | 49,915,904 | 16 / 16 |
| Sparse | 50,177,033 | 37,501,634 | 37,501,632 | 56,383,401 | 12 / 6 |
| NoTerminal | 50,177,024 | 25,088,896 | 25,088,896 | 50,177,024 | 8 / 6 |
| L1Workflow 10+2 | 50,177,024 | 37,501,632 | 37,501,632 | 50,177,024 | 12 / 12 |
| Isolated 2+10 | 99,827,968 | 37,501,632 | 37,501,632 | 99,827,968 | 12 / 12 |

证据交叉核对见 `experiments/anet_v2/lang50m/results/run_50m_shared_depth/summary.csv:2`、`experiments/anet_v2/lang50m/results/run_50m_active37/summary.csv:2`、`experiments/anet_v2/lang50m/PHASE0_REPORT.md:25–36`、`experiments/anet_v2/lang50m/PHASE1_NO_TERMINAL_REPORT.md:25–29`、`experiments/anet_v2/lang50m/PHASE1_ISOLATED_REPORT.md:56–60`。10+2 两行依据实际入口可构造的模型配置复算。此表仅涉及参数及调用量，性能、运行时间和显存需分别测量。

## 5. 语言计算口径与等量控制

对长度 $n$ 的单条序列，一个执行块的投影及 FFN 密集 MAC 为 $n(4d^2+2df)$。按显式全矩阵计，两次注意力乘法合计 $2n^2d$；若内核只算下三角的有效位置，注意力 MAC 为 $n(n+1)d$。最终输出头额外 $ndV$。乘加换算为两次算术操作，张量索引、逐元素运算、归一化、softmax、mask、门控加权等另计。训练反向、激活保存和优化器的开销也需独立测量。

上游 `phase0.py:46–112` 使用代理公式 $4d^2+2df+4nd+4d$ 每块每 token，再加一个 $2dV$ 头；在乘加算两次的约定下，投影和 FFN 项应为 $8d^2+4df$，而其注意力项采用全矩阵 FLOPs。长度 128 时，上游代理将 12 块行均算为 40,591,360/token，NoTerminal 为 27,148,288/token。统一密集矩阵 MAC 口径，12 块行每序列为 4,974,444,544 MAC，NoTerminal 为 3,321,888,768 MAC。两种估算均未读 GPU kernel 的执行计数。Sparse 的支路合并与门控额外需要逐元素和归一化运算，且最长数据依赖只有 6 块。GPU 具体发射顺序也不必与数学 DAG 的最长路径相同。

在同一词表、宽度、序列长度、块定义及注意力口径下，Shared-Depth 8+4、10+2、Transformer-12L 和 Isolated 都运行 12 块，故矩阵算量及串行块深度相同。消除单任务 embedding 的口径差后，无任务向量的 Shared-Depth 仍少 $d=512$ 个活动元素；启用任务向量可对齐这部分参数，同时改变输入条件化。对于固定路径 $D=S+O$ 且尾部均可达的 Shared-Depth，唯一块数为 $D+(W-1)O$。每将一个公共块换成尾部块，活动和串行深度不变，唯一存储增加 $(W-1)p$，其净收益与泛化或风险的关系需由实验识别。

## 6. E1　可实现输出的上下界

对固定的有限探针集，每个任务 $i$ 取 $m_i\ge1$ 个输入或 token 位置，输出宽度 $o_i$。把所有预 softmax 输出拼成向量 $F(\theta)$。设任务头是独立、带偏置且可训练的仿射映射，令 $Z_i$ 为任务头输入特征矩阵，每行末尾补 1。对任何可微点，有

$$
\sum_i o_i\,\mathrm{rank}(Z_i)
\ \le\ \mathrm{rank}(DF)\ \le\
\min\left\{\sum_i m_i o_i,\ N_{\rm reach}\right\}.
$$

**证明。** 固定其余参数，只改变第 $i$ 个头的权重和偏置，输出增量恰为 $Z_i\Delta B_i$。每一输出列可独立遍历 $Z_i$ 的列空间，不同头作用于不相交的行组，维数可加。完整导数包含这些列，得下界。输出维数限制行秩，所有探针均不依赖的参数导数列为零，得上界。这里 $N_{\rm reach}$ 是所有探针可触及的唯一标量数。对固定特征，下界所列维数就是可实现输出集合的精确维数。证毕。

原型 A、Scaling B、v2 的选定终端头、Sparse、Shared-Depth、NoTerminal 和 Isolated 均满足独立头条件。每任务仅一个探针时，调头偏置就能实现任意指定的 logits，此时上下界相等。Transformer 共用输出头，需把所有任务的特征按行合并成 $Z$ 后取 $V\,\mathrm{rank}(Z)$ 作下界。若比较 softmax 概率，常量平移不影响概率，须在对数几率坐标中去掉一个类别。局部秩不度量新数据上的泛化，也不能排除层间重参数化。

**Shared-Depth 的函数类包含关系。** 对相同宽度、同映射、同任务向量开关及头、每个尾部块类型与主干块相同、无额外跨路径运算的确定性模型，任意 10+2 函数均可由 8+4 实现。复制前八块，把第九和第十块复制到每个尾部的前两块，再复制原有两块尾部及头。每个输入经过相同算子序列，输出逐点相等。该构造只证明包含，未证明严格包含，也不保证相同步数下优化可达。按活动预算比较，新增参数提供解除等式约束的自由度。按唯一参数比较则未保持预算。此构造不适用于把 Sparse 并联支路直接当作串行层的做法。

## 7. 执行核对

[CPU 与 meta 张量核对](results/check_upstream.json)在固定提交的原类上验证九个语言配置。v2 任务 0 的上述小例中，逐调用加一次头得到 1,248 / 992，`cost_summary` 为 1,280 / 1,024，均多出 $2\times8\times2=32$。四种隔离前向输出相同，但 `detach_aux` 切断辅助 own，`detach_shared` 切断 cross，组合时两者均切断。该检查不涉及改变上游源文件。
