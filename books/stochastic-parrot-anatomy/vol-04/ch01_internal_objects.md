# 第一章 我们在模型内部看什么

说“把第六层的注意力置零”，究竟是把注意力头写回的向量置零，还是把加上该向量后的残差状态也置零？前一种操作保留进入这一层的状态，后一种连它也抹掉。本章先把模型内部可以读取或替换的量放回计算图。

## 1.1 前向计算图与索引约定

对 batch 中第 $b$ 个样本、位置 $p$、层 $\ell$，记 residual state 为

$$
x_{b,\ell,p}\in\mathbb R^{d_{\mathrm{model}}}.
$$

省略 batch 下标后，一个 pre-norm decoder block 写为

$$
r_{\ell,p}=\operatorname{Norm}^{A}_{\ell}(x_{\ell,p}),
$$

$$
x'_{\ell,p}=x_{\ell,p}+a_{\ell,p},
\qquad
a_{\ell,p}=\operatorname{Attn}_{\ell}(r_{\ell,\le p})_p,
$$

$$
s_{\ell,p}=\operatorname{Norm}^{M}_{\ell}(x'_{\ell,p}),
$$

$$
x_{\ell+1,p}=x'_{\ell,p}+m_{\ell,p},
\qquad
m_{\ell,p}=\operatorname{MLP}_{\ell}(s_{\ell,p}).
$$

同一层中，残差输入 $x_{\ell,p}$、归一化后的注意力输入 $r_{\ell,p}$、注意力写入 $a_{\ell,p}$ 和相加后的 $x'_{\ell,p}$ 各有自己的读写位置（hook site）。MLP 的输入和写入同样要分开记录。只写“替换第 $\ell$ 层激活”，读者无法判断你改了哪条计算路径。

## 1.2 Residual stream 是通信空间

residual stream 是各子层共同读写的 $d_{\mathrm{model}}$ 维通道。忽略 dropout，可展开为

$$
x_{L,p}=x_{0,p}+
\sum_{\ell=0}^{L-1}
\bigl(a_{\ell,p}+m_{\ell,p}\bigr).
$$

这个等式只把最终向量写成加数之和。早层写入 $c$ 可能几乎不直接改变最终读出，却通过改变后续的查询、门控或归一化影响其他加数。

一个方向可由多个模块写入，也可被多个下游模块读取。因而 residual 坐标不是彼此独立的语义寄存器；分析方向 $v$ 时要同时问：谁写入 $v$，谁对 $v$ 敏感，二者在什么输入上连接。

## 1.3 Attention head 的三类对象

先看无投影偏置、无额外位置变换的标准自注意力头。省略层标后，第 $h$ 个 head 的 query、key、value 为

$$
q_p^{h}=W_Q^h r_p,\qquad
k_j^{h}=W_K^h r_j,\qquad
v_j^{h}=W_V^h r_j.
$$

其 score、pattern 与写回结果为

$$
s_{p,j}^{h}
=\frac{(q_p^h)^\top k_j^h}{\sqrt{d_h}}+M_{p,j},
\qquad
A_{p,j}^{h}=\operatorname{softmax}_j(s_{p,j}^{h}),
$$

$$
o_p^h=W_O^h\sum_j A_{p,j}^h v_j^h.
$$

从 QK 分数可以看到这个头偏向哪些来源位置，从 value 及输出投影才知道各位置带来什么写入。对同一个头，路由、写入和目标 logit 的变化可以是三种不同的测量。

## 1.4 MLP neuron 与 gated feature

普通 MLP 可写为

$$
m=W_{out}\phi(W_{in}s+b_{in})+b_{out}.
$$

中间单元 $i$ 的 activation 和写入为

$$
u_i=\phi(w_{in,i}^{\top}s+b_i),
\qquad
c_i=u_iw_{out,i}.
$$

对 SwiGLU 等 gated MLP，单元贡献更接近

$$
u_i=\operatorname{SiLU}(w_{g,i}^{\top}s)
(w_{v,i}^{\top}s),
$$

若实现把两个分支融合进同一个算子，应先核对读写位置缓存的是一个分支、乘积 $u_i$ 还是输出投影后的贡献。

## 1.5 Feature、Direction 与 Subspace

论文中的 feature 可能是原始神经元、残差空间的方向、由探针或配对差得到的子空间，也可能是 SAE 或 transcoder 学到的坐标。若选的是一个方向 $v$，还要说明如何在一次前向中给它打分，例如

$$
f_v(x)=v^\top(x-\mu),
$$

是否中心化、$v$ 的尺度和 token 位置都会改变数值。对非正交字典，encoder score 与 decoder 方向的内积一般不同。

## 1.6 坐标对称性与对象可识别性

设残差坐标作可逆换基 $x'=Ax$，从残差读出的线性映射及向残差写入的线性映射相应变换：

$$
W'_{in}=W_{in}A^{-1},\qquad
W'_{out}=AW_{out}.
$$

要保持整个模型的输入输出函数，还须把其他作用在换基空间上的算子一并变换。normalization、逐元素非线性和 tied weights 会限制哪些变换能在原架构内实现。一个简单的精确对称是置换同一 MLP 的中间单元，并同步置换对应的输入权重行、偏置与输出权重列。此时中间单元的编号改变，模型函数完全相同。

因此应区分：

- **架构可定位**：这个 head/neuron 在实现中有固定索引；
- **功能可识别**：在允许的等价变换后仍能由行为或干预签名辨认；
- **语义可识别**：给定概念假说在 held-out 条件下优于替代说明。

跨 seed 比较 neuron 编号通常没有意义；要比较的是经明确对齐后的方向、子空间或功能签名。

## 1.7 Normalization 改变干预语义

RMSNorm 可写为

$$
\operatorname{RMSNorm}(x)
=g\odot
\frac{x}{\sqrt{d^{-1}\|x\|_2^2+\varepsilon}}.
$$

在 norm 前加方向 $\alpha v$ 通常会改变分母，进而影响未直接修改的坐标。即使某个扰动碰巧保持范数，这一操作也与在 norm 后加同一方向有不同的定义。LayerNorm 还减去均值，因此对给同一向量各坐标加同一常数不变。

记录替换的是整个向量还是某个投影，是否匹配原范数，以及归一化统计量是否重算。比较缓存值时，还要保留原始张量和写回张量的数值精度。

## 1.8 Logits、读出与 Direct Logit Attribution

最终 logits 为

$$
z=W_U\operatorname{Norm}_f(x_L)+b_U.
$$

把 $W_{U,a}$ 与 $W_{U,b}$ 记为输出矩阵第 $a,b$ 行的转置。对候选 $a,b$ 定义

$$
u_{a,b}=W_{U,a}-W_{U,b},
\qquad
S=z_a-z_b.
$$

若在当前最终 residual $x_L$ 处对 normalization 作一阶线性化，一个 residual contribution $c$ 的局部 direct logit attribution 为

$$
\operatorname{DLA}^{(1)}_{a,b}(c;x_L)
=u_{a,b}^{\top}J_{\operatorname{Norm}_f}(x_L)c
=\bigl(J_{\operatorname{Norm}_f}(x_L)^{\top}u_{a,b}\bigr)^{\top}c.
$$

若把 normalization 忽略为恒等映射，上式约化为 $u_{a,b}^{\top}c$。另一种常见做法是按一次前向中观测到的分母分解 logits。写 $\operatorname{Norm}_f(x)=g\odot Cx/\sigma(x)+b$，其中 LayerNorm 的 $C$ 是中心化算子，RMSNorm 的 $C=I$。若 $x_L=\sum_i c_i$，每个加数在该次前向上的归因可写为 $u_{a,b}^{\top}(g\odot Cc_i)/\sigma(x_L)$。各项加总，再加上归一化偏移和输出偏置产生的常数 $u_{a,b}^{\top}b+b_{U,a}-b_{U,b}$，即得到原 logit difference。若删去某个加数，分母和下游路径可能改变。这个精确的单次分解、一阶导数与重跑所得的删除效应各有不同定义。

## 1.9 Weight、Activation、Gradient 与 Jacobian

- weight $\theta$ 跨输入固定；
- activation $u(x)$ 属于一次具体前向；
- gradient $\nabla_u S$ 是当前点附近的局部敏感性；
- Jacobian $J_{v\leftarrow u}=\partial v/\partial u$ 描述小扰动怎样传播。

若上游扰动为 $\delta u$，一阶下游变化是

$$
\delta v\approx J_{v\leftarrow u}\delta u.
$$

权重、activation 和 gradient 各自度量不同对象。饱和可使局部梯度接近零，即使有限替换会产生明显效应。改变坐标单位也能改变梯度数值。报告重要性时须给出目标、坐标或干预尺度。

## 1.10 Token position 与生成时间

同层同通道在不同位置是不同计算节点。自回归生成还要区分 prefill 中的 prompt positions 与 decode step $t$ 新增的位置。KV cache 中保存的是历史 key/value；patch 某一步 cache 与重新运行完整前缀并不总是同一实验。

最小坐标应写成

$$
u=(\text{module},\ell,p,h,i,t,\text{hook convention}),
$$

其中不适用的索引可省略。报告“第 12 层 feature 42”而不含位置与序列条件，通常不足以复现。

## 1.11 Hook、缓存与数值一致性

在开展解释前先做三项校验：

1. **identity hook**：读出再原样写回，输出应在容差内不变；
2. **recompute check**：缓存的局部计算应能重建模块输出；
3. **batch invariance**：单样本与批处理结果应在数值容差内一致。

还要记录是否使用融合注意力、dropout、量化、张量并行和随机内核。挂钩若改变了执行路径，应先检查研究工具本身是否就能造成观察到的差异。

## 1.12 其他架构中的对象

视觉语言模型可能用到图像分块或视觉词元、视觉编码器、连接模块、交叉注意力与共享解码器。一个视觉词元可能混合了重采样后的多个区域。扩散模型有时间条件、潜在特征图、交叉注意力和每个去噪步的状态。混合专家模型（MoE）还要记录路由分数、选中的专家与合并权重。

迁移本卷的方法时，先为目标架构画出能施加干预的计算图，再定要检查的层、位置和部件。
