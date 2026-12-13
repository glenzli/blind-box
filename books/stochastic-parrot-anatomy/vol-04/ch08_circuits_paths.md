# 第八章 Circuits、路径与 Attribution Graphs

要把候选注意力头接成回路，得知道谁写入人名、谁把它送到答案位置，以及主路径受阻时谁补上。回路研究用一个较小的计算子图说明这些配合，再检查它能否预测原模型在新输入和干预下的响应。

## 8.1 相对于任务定义 Circuit

令原计算图为 $G=(V,E)$，目标行为为 $(\mathcal D_{\mathrm{eval}},S)$。候选 circuit

$$
C=(V_C,E_C),\qquad C\subseteq G
$$

还必须附带补图如何处理的规则 $R$：置零、均值、resample、冻结或由 replacement model 近似。没有 $R$，仅给节点集合不能执行。

同一项研究可以给出不同尺寸的图。较小的图便于读懂，较大的图可能在主路径受扰时仍能复现备份路径。报告时给出保真度随图大小的变化，再说明图中的哪些边在换阈值或基线后仍会出现。

## 8.2 Keep 与 Remove 两种评估

设 $S_M,S_C,S_{base}$ 分别为原模型、只保留 circuit 和基线模型 score。可定义归一化 keep fidelity

$$
F_{keep}
=\frac{\mathbb E_{x\sim\mathcal D_{\mathrm{eval}}}
[S_C(x)-S_{base}(x)]}
{\mathbb E_{x\sim\mathcal D_{\mathrm{eval}}}
[S_M(x)-S_{base}(x)]},
$$

该比值只在分母远离零且 score 方向一致时有稳定含义，应同时报告原始差与逐样本分布。删除 circuit 的损伤为

$$
F_{remove}
=\mathbb E_{x\sim\mathcal D_{\mathrm{eval}}}
[S_M(x)-S_{M\setminus C}(x)].
$$

keep 比率接近一，且具体样本的输出误差也小，才支持 $C$ 在所用补图规则下足以复现目标。总体比率可因样本抵消而接近一，也可能因过度恢复而高于一。remove 大说明按指定方式删除 $C$ 会破坏目标。例如，若两条独立路径都能完成任务，只保留其中一条可维持得分，删去它时另一条也能补上。两次测试没有说明备份路径在何时参与。

在 GPT-2 Small 的 IOI 研究中，Wang 等人用另一项操作检查覆盖：取 $K\subseteq C$，比较从原模型与候选回路中删去同一组 $K$ 后的得分。这样能够发现被候选回路遗漏、却在原模型中接管的路径。即便某些抽样的 $K$ 没暴露误差，组合搜索仍找到了明显偏差。参见 [Wang 等（2023），第 4.1 节](https://arxiv.org/html/2211.00593#S4.SS1)。

## 8.3 QK/OV Composition

attention head 的 QK 决定选择，OV 决定读写。跨层 composition 可分为：

- Q-composition：前一组件写入后层 query 使用的方向；
- K-composition：写入后层 key 标记；
- V-composition：写入被后层 value 读取；
- residual/logit composition：多个模块沿共同输出方向相加或抵消。

矩阵乘积可识别潜在通路，activation 与 path intervention 才说明具体输入上启用。权重层的高 composition score 不应单独命名为行为 circuit。

## 8.4 Induction head 作为方法范例

在 `... A B ... A` 中，一类 induction 机制可分解为：

1. 上游组件把 previous-token 信息写到当前位置；
2. induction head 在当前 `A` 查询过去“前一个 token 是 A”的位置；
3. OV 路径复制过去配对中的 `B` 信息；
4. residual 写入提高 `B` 的 logit。

Olsson 等在两层纯注意力模型中分解了这条复写路径，并在所测小型纯注意力模型上用消融检验了相关头对上下文学习的作用。较大模型的证据更多来自训练过程中的共同变化和行为测量。把复制重复模式的结果推广到一般上下文学习时，应区分这两类证据。[Olsson 等（2022）](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html)

跨训练过程或规模找到相近的算法后，可以用功能来匹配注意力头，即使它们的编号变了。

## 8.5 Edge 与 path patching

检验回路中的一条边，先记下源部件写到了接收部件的哪一处输入。按照第七章的协议，分别做单边替换、联合替换与完整节点替换，比较三种效应。若单边都有作用，联合效应却偏小，可以查这两条路径是否向同一接收端写入了可互相替代的信息。报告时写清隔离边的办法、重算顺序和其余输入来自哪一次运行。[第七章的路径干预协议](ch07_interventions_patching.md#78-path-patching-与状态一致性)

## 8.6 Causal scrubbing 与高层假说

给定高层计算图 $H$ 以及模型节点到高层变量的映射，causal scrubbing 对 $H$ 认为无关的输入差异重采样。如果 scrub 后目标行为保持，说明模型对这些变化的不变性与 $H$ 相容。

例如，假说若只保留人名角色、忽略物品，就用角色相同而物品不同的输入取样。若行为改变，先检查变量是否对齐，以及混合后的激活是否常见于自然运行，再追查假说遗漏的因素。若行为保持，可用复杂度相近、角色指定有误的假说作对照，在未参与挑选映射的干预对上比较。

## 8.7 自动 Circuit Discovery

逐边替换可以直接测效应，但要跑许多次前向。AtP* 属于用梯度先缩小候选范围的办法。ACDC 则从完整图出发，按保留行为的程度逐步试删边。另一条路线是学习稀疏掩码，或先换成 SAE、transcoder 的表示再构图。梯度近似会受饱和影响，学习的掩码可能只适合搜索时用过的句子，逐边搜索也可能漏掉组合效应。挑阈值后，用独立样本和实际干预比较候选图。[AtP*](https://arxiv.org/abs/2403.00745) · [ACDC](https://arxiv.org/abs/2304.14997)

## 8.8 Faithfulness、Completeness 与 Minimality

用第零章的自然运行误差和干预误差评价同一候选回路。计算干预误差前，要先确认每个抽象操作在原图和候选图上如何对应。若候选图删去了操作对象，可把“无对应对象”列为覆盖缺口，另报此类干预所占比例。对双方都有定义的操作，除了平均误差，还应拆出联合删除、来源替换等干预组的误差。[第零章的两种保真度误差](ch00_what_interpretability_studies.md#04-解释作为部分模型)

minimality 可用删除每条边后的边际损失分布评估：

$$
m_e=L_{\mathrm{beh}}(C\setminus\{e\})-L_{\mathrm{beh}}(C).
$$

这个指标检查的是单边删除的局部结果。若候选图中有两条互为备份的路径，分别删除的影响都可能很小，同时删除却会破坏行为。轮流删边时还要在修改后的图上重新测量，并用组合干预检验遗漏的条件交互。

## 8.9 Replacement model 与误差节点

原 MLP 或 residual 可由稀疏替代模型近似。设原模块输出 $y$，替代输出

$$
\hat y=\sum_k f_kd_k,
\qquad
\varepsilon=y-\hat y.
$$

attribution graph 若忽略 $\varepsilon$，就把未解释计算静默删除。更诚实的图把 reconstruction error 作为显式节点，并测它对目标与干预的 effect。

替代模型质量至少包含：

- activation reconstruction；
- 原模型 loss 增量与 argmax agreement；
- 目标行为保留；
- 原/替代模型的 intervention response；
- error nodes 的正负贡献。

自然输出匹配不保证替代机制匹配。

## 8.10 Attribution graphs

对一次固定提示的前向计算，可以用输入特征、内部稀疏特征、注意力交互和 logits 作为节点。以局部归因连边，再按对目标的影响剪枝。图中留下的是这一次运行中值得检验的候选信息流。

读图先查哪些东西被固定。冻结注意力权重后，沿图改变一个特征，原模型可能随之改变路由，图却会沿用原有路径。还要查重构了哪些模块、是否只算一阶作用、何处保留误差，以及剪枝按哪种效应排序。对单个目标 token 画出的图，说明的是这个分数所在的一次运行。

2025 年公开的 Circuit Tracing 方法报告展示了如何在大型模型上构造局部归因图。随后的 QK 分析也以替代模型和局部图为对象。解释这些图时，还要计入替代模型的误差、随输入变化的注意力，以及图只描述局部运行的限制。[Circuit Tracing 方法报告（2025）](https://transformer-circuits.pub/2025/attribution-graphs/methods.html) · [注意力 QK 分析（2025）](https://transformer-circuits.pub/2025/attention-qk/index.html)

## 8.11 Local 到 Global

局部图固定大量非线性状态，较容易稀疏。全局 circuit 要解释 feature 何时触发、QK 路由怎样随输入变化以及备份路径何时接管。

合并局部图不能简单取并集。可定义 edge 的条件出现率

$$
p_e(c)=\Pr_{x\sim\mathcal D_{\mathrm{eval}}}
[e\in C(x)\mid c(x)=c]
$$

并估计效应分布，再据此提出一条规则，预测这条边在什么输入下会启用。若同一条边的效应随语境变号，应查清正负效应各在什么条件下出现，均值可能把这种差异抵消。

要把局部图推广到更多输入，就在新样本上检验这些条件规则，并记录预测失败的输入有哪些共同点。

## 8.12 阈值、搜索与不确定性

一个 circuit 应随稀疏阈值形成路径：

$$
(|E_C(\lambda)|,L_{beh}(C_\lambda),L_{int}(C_\lambda)).
$$

报告整条曲线可以显示结论是否依一个任意阈值。还应对数据 bootstrap、patch baseline、attribution method 和随机 seed 重复搜索。

边稳定性可定义为被选择频率，但高频不等于真实；它只说明在所采样分析扰动下可重复。选择频率低的边可能属于多组等价冗余路径。

## 8.13 回路非唯一与可识别性

不同节点基、补图规则和误差容忍可得到多个候选 circuit。即使 $C_1,C_2$ 在测试分布与干预族上满足

$$
L_{\mathrm{beh}}(C_1)\approx L_{\mathrm{beh}}(C_2),
\qquad
L_{\mathrm{int}}(C_1)\approx L_{\mathrm{int}}(C_2),
$$

仍须比较逐样本和逐干预预测。例如，两条图可分别在一半样本上出错，平均损失相同，错误集合却不相交。若各图给出不同预测，可设计新的反事实来检验。若在定义的观测和干预族上给出相同预测，它们才属于同一观测等价类。报告可保留以下内容。

- 各个候选图共有的稳定部件。
- 可以彼此替代的冗余部件。
- 由输入条件决定的分支。
- 仍由误差节点承担的未解释部分。

机制结论可以落在这组行为与干预预测相同的回路上。
