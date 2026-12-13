# 第九章 Superposition、SAE 与稀疏表示

两个稀疏字典可能把同一批激活重构得一样好。假设一个字典用同一个特征表示星期，另一个把工作日和周末拆开。要选用哪个字典，还得看特征能否对齐，以及改动它们会带来怎样的行为变化。

## 9.1 线性 toy model 的解释范围

设潜在 feature $f\in\mathbb R^m$ 稀疏，表示

$$
x=Wf,
\qquad x\in\mathbb R^d,
\quad m>d.
$$

稀疏性有时允许辨认比坐标数更多的候选特征。例如，在二维平面里取三条两两不共线的射线，规定每次至多有一条射线上的非负系数可以非零。只要输出不为零，射线和系数都可识别。允许多个系数同时非零后，位于两条射线之间的第三条射线还可能由两侧特征相加得到，输出便不足以判定用了哪些特征。

它不是关于真实 Transformer 的已证定理。真实 activation 可能没有固定线性生成字典，feature 可上下文依赖，attention 与 MLP 还构成动态非线性计算。toy model 的作用是生成可检验假说。

## 9.2 SAE 的基本参数化

对中心化 activation $x-b_{dec}$，ReLU SAE 可写为

$$
f=\operatorname{ReLU}
(W_{enc}(x-b_{dec})+b_{enc}),
$$

$$
\hat x=W_{dec}f+b_{dec}.
$$

典型目标为

$$
\mathcal L
=\mathbb E\|x-\hat x\|_2^2
+\lambda\mathbb E\|f\|_1.
$$

TopK SAE 按样本保留分数最高的一组坐标，在常见的非负实现中每个样本至多有 $k$ 个非零值。JumpReLU 为每个 latent 学习截断阈值，活跃数量可随输入变化。即使两者平均 $L_0$ 相同，逐样本活跃数量的分布也可能不同。比较时还应说明字典宽度、训练预算和评价数据。[Gao 等（2025）](https://proceedings.iclr.cc/paper_files/paper/2025/hash/42ef3308c230942d223c411adf182c88-Abstract-Conference.html) · [Rajamanoharan 等（2024）](https://arxiv.org/abs/2407.14435)

必须报告：hook site、activation 预处理、字典宽度 $m$、稀疏机制、decoder 约束、训练 token 分布、dead-feature 处理与重构 dtype。

## 9.3 尺度退化

对正齐次激活，若某 latent 与 decoder column 可独立重缩放，令

$$
f_i'=cf_i,\qquad d_i'=d_i/c,\qquad c>0.
$$

则

$$
f_i'd_i'=f_id_i,
$$

所以 reconstruction 不变，而

$$
\mathbb E|f_i'|=c\,\mathbb E|f_i|.
$$

若 decoder norm 无约束，取 $c\to0$ 可任意减小该坐标的惩罚，同时让 decoder 列幅度增长。目标函数仍有定义，但可沿这条缩放方向降低惩罚，因而失去预期的稀疏约束。常见修复是约束

$$
\|d_i\|_2=1
$$

或采用尺度不变惩罚。比较 latent activation 大小时必须先确认尺度规范一致。

## 9.4 最低限度的非唯一性

即便固定 decoder norm，SAE 仍至少有 permutation symmetry：对任意置换矩阵 $P$，

$$
f'=Pf,\qquad
W'_{dec}=W_{dec}P^\top
$$

给出相同重构。这个对称性可通过 feature matching 消除，不构成实质语义差异。

更严重的是：

- 相关 feature 可被不同方向组合；
- 一个宽 feature 可 split 为多个上下文子 feature；
- 罕见 feature 可被常见 feature absorption；
- 多个近重复 decoder columns 可共享样本；
- 重要信息可留在 dense reconstruction error。

稀疏字典学习只有在关于生成过程、稀疏度、字典 incoherence 与样本覆盖的附加条件下才可能可识别。真实 LLM activation 不自动满足这些条件。

## 9.5 Encoder、Decoder 与 Latent 不是同一对象

第 $i$ 个 latent 的编码器产生激活前的分数，门控再决定它是否写入。解码器的列向量 $d_i$ 则规定写入方向，两者在非正交字典中可以不同。找触发条件时，应检查实际被编码器选中的自然样本。研究输出功能时，比较解码方向、删除后的行为，以及相邻 latent 或重构误差是否补回了相关信号。

## 9.6 Reconstruction 与 sparsity 的基础指标

常用 activation fidelity 包括 explained variance

$$
\operatorname{EV}
=1-\frac{\mathbb E\|x-\hat x\|_2^2}
{\mathbb E\|x-\mathbb E x\|_2^2}
$$

和 cosine similarity。这里的 EV 以评价集均值预测作为零分基线，重构比它差时可以得到负值。EV 需要正的总体方差，余弦相似度需要双方非零。报告退化样本的比例和处理规则，并另外给出平均 $L_0$ 和 firing frequency 分布。

SAEBench 还评估特征是否容易解释、能否彼此分开，以及在具体应用中的表现。Chanin 分别做了三项对照。固定 SAE，只换评估随机种子。用已知结构的合成数据验证分数。用跨训练轨迹的比较，测量分数能否区分不同质量的字典。某些常用指标在这些检查中表现不佳。读低重构误差或较高的代理分数时，还应看目标任务上的干预结果。[SAEBench（ICML 2025）](https://proceedings.mlr.press/v267/karvonen25a.html) · [Chanin 的预印本（2026）](https://arxiv.org/abs/2605.18229)

## 9.7 Mechanism preservation

令外部输入 $a\sim\mathcal D_{\mathrm{eval}}$，被分析位置的原 activation 为 $x(a)$，SAE 重构为 $\hat x(a)$。在同一输入上把该内部 activation 替换为重构值，测

$$
\Delta L_{recon}
=\mathbb E_{a\sim\mathcal D_{\mathrm{eval}}}
\left[
L(M_{x(a)\leftarrow\hat x(a)};a)-L(M;a)
\right].
$$

还应报告 next-token KL、argmax agreement、目标任务保留率与特定干预响应。小均方误差不保证小行为误差：误差可能落在高 Jacobian 方向。

一阶可检查

$$
\Delta S_{\mathrm{err}}(a)
:=S(M;a)-S(M_{x(a)\leftarrow\hat x(a)};a)
\approx
\nabla_xS(M;a)^\top(x(a)-\hat x(a)),
$$

其中梯度在原 activation $x(a)$ 处计算。若取 $S=L$，则 $\Delta S_{\mathrm{err}}(a)$ 恰是对应逐样本 replacement-minus-original loss 增量的负值；对任意其他 score $S$，两者没有这种符号关系。若采用相反差值 convention，线性项也应反号。最终仍需真实重跑。若 error node 对目标贡献显著，任何只在 SAE latent 上构造的 circuit 都不完整。

## 9.8 Dead、Split、Absorbed 与 Composite Features

- **dead**：几乎不在训练/验证数据激活；
- **split**：一个粗模式分散到多个条件 feature；
- **absorbed**：某个宽泛属性通常由较通用的 latent 表示，在部分正例中该 latent 却不激活。同一属性的信号可能被更专门的 latent 一并承担；
- **duplicate**：多个 decoder direction 与 firing set 高度重合；
- **composite**：一个 latent 在不同上下文混合多个机制变量。

判断一个较宽字典增加的是新特征还是旧特征的细分，可以对齐两本字典在同一组输入上的激活，再看新的一组小特征合起来是否复现旧特征的效应。

## 9.9 Monosemanticity 与自动说明

沿用第六章的激活预测与反例检验。再查字典里相近的潜变量有没有分担同一模式，以及重构误差中是否还保留相关信号。比较两个字典时，匹配稀疏度、评估样本和解释预算，并用原模型的神经元、随机方向及监督学习得到的方向作对照。自然语言评分容易偏爱一眼就能命名的模式。说明得分很高，仍要核对解码器写入的作用，并重做对照干预。[第六章的自动解释验证](ch06_neurons_features_automated_explanations.md#66-自动解释的发现验证分离)

## 9.10 任务级因果评估

对已知因果变量 $Y$ 和任务行为 $S$，可检验 SAE features 是否：

1. 稀疏读出 $Y$；
2. 在 matched counterfactual 中改变 $Y$ 而少改其他属性；
3. 删除后降低相关行为；
4. 插入后产生方向一致的变化；
5. 比 neuron、PCA、probe direction 与 supervised dictionary 更有效；
6. 在 held-out templates 上保持。

[MIB（ICML 2025）](https://proceedings.mlr.press/v267/mueller25a.html)在其任务和模型上报告，受监督 DAS 在 causal-variable localization 中优于所测无监督 SAE，SAE features 未优于 neurons。这限制的是“SAE 已普遍胜出”的说法，不证明 SAE 在所有任务无用。

## 9.11 跨 Seed 的 Feature Matching

给两个使用非负 latent coefficient 的 SAE，其单位 decoder matrices 为 $D^{(1)},D^{(2)}$。feature 方向匹配应保留符号，例如使用

$$
C_{ij}=\langle d_i^{(1)},d_j^{(2)}\rangle
$$

做允许未匹配项的最大权重二分匹配，再在共同输入上比较 firing correlation 与干预 effect。强制全匹配会把无合适对应的特征也配在一起。对 ReLU/JumpReLU 编码，$d\mapsto-d$ 通常不能由 latent 符号翻转抵消，两列对应相反方向的干预。若研究对象是无向一维子空间，才用 $|\langle d_i,d_j\rangle|$ 比较。只按 decoder cosine 匹配仍可能把触发条件不同的方向视为同一 feature。

先报能一对一配上的比例，再对配上的特征比较自然触发和干预响应。没配上的部分还可比较它们是否落在共同的子空间，以免把拆分误记成消失。Nelson 等人给出了带条件的可识别性分析，并报告跨次训练稳定性的改善。[Nelson 等（ICML 2026）](https://proceedings.mlr.press/v306/nelson26a.html)

## 9.12 Transcoder 与 Cross-layer Transcoder

SAE 重构状态 $x$；transcoder 以模块输入 $x$ 预测模块输出 $y=F(x)$：

$$
f=\phi(W_{enc}x+b),
\qquad
\hat y=W_{dec}f+b_y.
$$

目标为输出重构与稀疏度，因此 latent 更接近输入条件下的模块贡献。cross-layer transcoder 允许早层 features 预测多个后续 MLP outputs，用于构造跨层稀疏 attribution graph。

代价是替代模型假设更强。它可能绕过原模型中的中间步骤；低 output error 不证明 latent 对应原网络天然节点。需要比较中间 intervention responses 与 error paths。

## 9.13 Steering 与控制用途

沿 decoder direction 干预

$$
x'=x+\alpha d_i
$$

或直接修改 latent $f_i$，可改变主题、拒答或风格。评估要包含剂量曲线、反方向、matched random/neuronal directions、语言质量与非目标行为。

feature label 与 steering utility 是不同指标。可命名 feature 不一定最好控制行为，强 steering direction 也可能通过异常大 norm 和广泛副作用起效。
