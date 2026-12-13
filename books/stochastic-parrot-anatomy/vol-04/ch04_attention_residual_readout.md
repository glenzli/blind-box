# 第四章 Attention、Residual 与 Logit Lens

一个注意力头给第一个词 80% 的权重。如果这个位置的 value 恰好为零，写回时带来的向量仍为零。权重只有 20% 的第二个词反而可以主导这次写入。读热图时，可以接着问各位置传来了什么，以及下游又读了什么。

## 4.1 三个不同研究问题

对目标位置 $p$ 的 head $h$，区分：

1. **routing**：哪些 source positions $j$ 获得权重；
2. **content**：这些位置的 value 携带什么；
3. **effect**：head result 怎样直接或间接改变目标 $S$。

在第一章的无偏置 value 投影约定下，head 写入为

$$
o_p^h=\sum_j c_{p\leftarrow j}^{h},
\qquad
c_{p\leftarrow j}^{h}
=A_{p,j}^{h}W_O^hW_V^h r_j.
$$

$A_{p,j}^h$ 只属于第一问，$c_{p\leftarrow j}^h$ 同时包含路由与线性 value 写入，完整 effect 还要经过后续非线性。

## 4.2 Attention pattern 的正确估计量

研究 pattern 时，常用：

- 对目标 source set $J$ 的 mass $\sum_{j\in J}A_{p,j}^h$；
- pattern entropy $-\sum_jA_{p,j}^h\log A_{p,j}^h$，其中 $0\log0:=0$；
- argmax source 的命中率；
- 相对位置或语法关系条件下的平均权重；
- paired input 前后的 pattern 差。

平均权重宜按有效序列长度和 mask 对齐。正确屏蔽的 padding 质量为零，把它计入平均仍可能稀释有效位置的权重。BOS 与分隔符可以合法获得高权重，应与实体位置分开汇总。跨样本报告分布可以保留平均热图掩盖的差异。

高权重 source 的 $W_Vr_j$ 可能很小，或经 $W_O$ 写入与目标无关方向。相反，小权重乘大 value 仍可重要。

## 4.3 QK 与 OV 分解

对允许参与 attention 的位置，若 query/key 投影后没有位置相关变换且忽略 bias，归一化前的 score 可写为

$$
s_{p,j}^h
=r_p^\top (W_Q^h)^\top W_K^h r_j/\sqrt{d_h}.
$$

采用 RoPE 时，若 $q_p=R_pW_Q^hr_p$、$k_j=R_jW_K^hr_j$，则应写成

$$
s_{p,j}^h
=r_p^\top(W_Q^h)^\top R_p^\top R_jW_K^hr_j/\sqrt{d_h}.
$$

其他相对位置机制还可能加入单独的 $b_{p,j}$ 或改变 kernel。因而固定矩阵 $(W_Q^h)^\top W_K^h$ 只在无位置变换的简化模型中定义完整 source-selection 双线性形式；$W_O^hW_V^h$ 则定义读取后写入 residual 的线性变换。这一 QK/OV 分解有助于提出问题：

- query 依赖哪个上游 feature；
- key 怎样标记候选位置；
- OV 是否复制 token、抑制候选或写入关系信息；
- 哪个下游组件读取该写入。

QK 和 OV 的权重矩阵及其奇异向量，可以提示某条读写路径能做什么。要看它是否在自然语料上实际启用，还要测具体输入下的激活。

## 4.4 Source contribution 与 norm 陷阱

可以计算 source contribution 的 norm

$$
\|c_{p\leftarrow j}^h\|_2
$$

或对目标 unembedding difference $u$ 的未归一化直接投影

$$
\widetilde d_{p\leftarrow j}^h
=u^\top c_{p\leftarrow j}^h.
$$

若最终读出含 $\operatorname{Norm}_f$，在当前最终 residual $x_{L,p}$ 处的一阶 DLA 应为

$$
d_{p\leftarrow j}^{h,(1)}
=u^\top J_{\operatorname{Norm}_f}(x_{L,p})
c_{p\leftarrow j}^h.
$$

省略归一化，或把冻结归一化的线性部分吸收到 $u$ 中时，可以用 $\widetilde d$ 表示直接 logit 归因。范数度量写入有多大，一阶归因估计的是写入沿直接读出方向对当前 logit 差的影响。大写入可能随后被抑制。直接投影很小的写入，也可能改动下游注意力，产生很大的间接效应。

LayerNorm 和 RMSNorm 会使残差各坐标相互影响。分别归一化每一笔写入，再将它们相加，所得 logit 通常不同于先相加再归一化。报告应写清采用冻结归一化、局部线性近似，还是实际重跑。

## 4.5 功能标签是一条分布主张

previous-token、induction、name-mover 或 delimiter head 是行为摘要，不是架构类型。验证标签至少需要：

- 在新模板、新实体和失败样本上测 pattern；
- 检查 value 写入与所称功能一致；
- 预测该 head 的输出或目标 logit effect；
- 用 matched heads、位置和权重熵作基线；
- 通过 ablation/patching 检查行为效应；
- 测试其他任务是否也使用该 head。

一个注意力头可以在不同输入下发挥不同作用。多个头也可能完成同一个功能，彼此接管。给头命名时应带上输入条件，例如“在 $\mathcal D_{\mathrm{eval}}$ 的答案位置复制人名”。

## 4.6 Attention rollout 与 flow

令 $A^\ell$ 为第 $\ell$ 层各头的平均注意力矩阵，按相同序列位置排列。rollout 可以用 $\alpha\in[0,1]$ 把它与恒等矩阵混合，例如

$$
\widetilde A^{\ell}=\alpha A^{\ell}+(1-\alpha)I,
\qquad
R^{L\leftarrow0}
=\widetilde A^{L-1}\cdots\widetilde A^0.
$$

rollout 沿层乘矩阵，累积简化图中的路径权重。Abnar 与 Zuidema 另提出 attention flow，将边权重用作容量，在指定高层位置与输入位置间计算最大流。两种方法都用给定输入的注意力权重建图，并省略以下计算。[Abnar、Zuidema（2020）](https://aclanthology.org/2020.acl-main.385/)

- value 与 output projections；
- head 间符号和方向差异；
- MLP 路径；
- normalization 与门控；
- 输入改变或施加干预后，注意力权重如何随之变化。

所以 rollout 是结构流近似。它可与删除或 gradient 指标相关，但这种相关不把它变成输出贡献守恒分解。

## 4.7 Residual decomposition

沿用无额外写回偏置的约定，最终 residual 可分解为

$$
x_L=x_0+
\sum_{\ell=0}^{L-1}
\sum_h o_{\ell}^{h}
+\sum_{\ell=0}^{L-1}m_{\ell}.
$$

若实现另有 attention output bias，分解时须把它计入相应层的写回。模块写入是否能直接相加，取决于实际 residual 更新方程。并行 pre-norm block 也可以有精确加法分解，post-norm 中的归一化则会作用在已经合并的向量上。

分解回答“最终向量由哪些加数构成”，不唯一回答“哪些组件应获得因果 credit”。若早期 head 只为后期 MLP 准备 feature，其 direct projection 可以接近零。

## 4.8 Logit lens

logit lens 把中间 residual state 直接经最终 norm 和 unembedding：

$$
z_{\ell}^{lens}=W_U\operatorname{Norm}_f(x_\ell)+b_U.
$$

把中间状态交给最终读出头，可以看到目标 token 的排名、分数差和候选分布随层数怎样变化。可分别画原模型成功和失败的例句。中间层即使已含有相关信息，坐标若未对齐最终层，最终头也未必能读出它。

## 4.9 Tuned lens 与读出器容量

经典 tuned lens 为每层学习仿射 translator $T_\ell(x)=A_\ell x+b_\ell$，随后应用模型原有的最终归一化与词表投影。部分变体还保留最后一个 Transformer block。参见 [Belrose 等](https://arxiv.org/abs/2303.08112)。

$$
z_\ell^{tuned}=W_U\operatorname{Norm}_f(T_\ell(x_\ell))+b_U.
$$

它可以更准确预测最终 distribution，却引入辅助模型。必须报告：

- $T_\ell$ 是 affine、低秩还是非线性；
- 训练语料、蒸馏目标与正则化。若用 KL，声明比较方向，例如以最终分布为参照的 $D_{\mathrm{KL}}(p_{\mathrm{final}}\Vert p_{\mathrm{tuned}})$；
- 相对 identity、均值和随机 translator 的增益；
- held-out domain 与 token positions；
- translator 是否只校正层间尺度/旋转，还是执行复杂计算。

读出器越强，结果越接近“信息可被外部模型提取”，越远离“原模型已显式形成该预测”。

## 4.10 Attention 的非唯一读出

对固定 values，可能存在多个 pattern $A'$ 使

$$
\sum_jA'_jv_j\approx\sum_jA_jv_j.
$$

若两个位置的 value 向量相同，在两者间转移部分权重，混合结果就保持不变。记录原模型的注意力权重仍有价值。想知道模型依赖哪条路由，则应说明要检验哪种替换，让两条候选路由产生可观察的差异。

若实验把 $A'$ 当作注意力分布，应满足非负、行和为一以及 mask 约束。直接替换分布是合法的内部干预。要进一步把它当作自然运行的候选，还需检查这种 pattern 能否由目标模型的 query/key 及合法输入产生。

## 4.11 从观察到因果验证

假设这个头负责把接收者的名字送到答案位置。换名后，路由应跟随新名字，写入也应偏向新候选。先在未参与发现的句子上核对这两项预测，再只替换该头向下游指定部件的贡献。把效应与同层匹配的头和位置对照比较，同时检查其他候选的分数。改输入和改内部 key 回答的是两种不同的问题。[节点与路径干预](ch07_interventions_patching.md)

## 4.12 多模态 readout 的边界

交叉注意力权重能显示文本位置与视觉词元之间的对齐。视觉词元可能对应一个图像分块、某个区域，或多个区域的压缩表示。插值到像素后，热图看起来更平滑，仍需另行检验像素级干预的效果。

若怀疑模型依据某个物体作答，可以改变相应区域，或替换与它有关的视觉特征，再测答案怎样变。仅观察注意力对齐，能先确定两者在哪些输入上一同出现。
