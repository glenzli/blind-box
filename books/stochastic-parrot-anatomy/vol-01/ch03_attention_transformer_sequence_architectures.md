# 第三章 注意力与 Transformer

翻译长句时，句首的主语和刚出现的地名都可能影响当前要译的词。注意力为各个可见位置打分，再按权重汇合读到的信息。Transformer 把许多位置的这类计算合成矩阵运算，可以并行处理已知序列。

## 3.1 记号与内容寻址

设 batch 大小为 $B$，序列长度为 $n$，模型宽度为 $d$。一批输入表示为

$$
X\in\mathbb R^{B\times n\times d}.
$$

不涉及 batch 交互时，下文省略第一维，把单条序列写成

$$
X=(x_1,\ldots,x_n)^\top\in\mathbb R^{n\times d}.
$$

每个位置先用 query 和各可见位置的 key 做匹配，再按匹配得分对 value 加权。匹配所用的向量来自学到的投影，同一个位置可以同时读取多个来源。

早期的 encoder-decoder 注意力可见于 Bahdanau 等人的机器翻译模型。解码器在每一步读取编码器的不同位置。self-attention 的 query、key 和 value 则来自同一序列。参见[原论文](SOURCE_NOTES.md#user-content-ref-bahdanau-2015)。

## 3.2 单头缩放点积注意力

取每头 query/key 维数 $d_h$，value 维数 $d_v$。由输入线性投影得到

$$
Q=XW_Q\in\mathbb R^{n\times d_h},\qquad
K=XW_K\in\mathbb R^{n\times d_h},\qquad
V=XW_V\in\mathbb R^{n\times d_v}.
$$

将 $Q,K,V$ 的相应行转成列向量，记为 $q_i,k_j,v_j$。第 $i$ 个 query 对第 $j$ 个 key 的分数、权重和输出分别为

$$
s_{ij}=\frac{q_i^\top k_j}{\sqrt{d_h}}+M_{ij},
\qquad
a_{ij}=\frac{e^{s_{ij}}}{\sum_{r=1}^{n}e^{s_{ir}}},
\qquad
z_i=\sum_{j=1}^{n}a_{ij}v_j.
$$

矩阵形式为

$$
\operatorname{Attn}(Q,K,V)
=
\operatorname{softmax}_{\mathrm{row}}
\left(\frac{QK^\top}{\sqrt{d_h}}+M\right)V.
$$

$QK^\top\in\mathbb R^{n\times n}$ 是位置关系矩阵，输出 $Z\in\mathbb R^{n\times d_v}$。若某一行至少有一个可见位置，且可见位置的分数有限，则 $a_{ij}\ge 0$ 且 $\sum_j a_{ij}=1$。在这一步的公式中，该行输出位于可见 value 行向量的凸包中。若实现还在权重上应用 dropout，或在加权后施加输出投影、残差相加，则需另行分析最终输出。

### 3.2.1 为什么除以 $\sqrt{d_h}$

作为尺度分析，假设每个 $q_{ir}$ 与对应的 $k_{jr}$ 独立、均值为 $0$、方差为 $1$，并假设不同坐标的乘积 $q_{ir}k_{jr}$ 两两不相关，则

$$
\operatorname{Var}(q_i^\top k_j)
=\sum_{r=1}^{d_h}\operatorname{Var}(q_{ir}k_{jr})
=d_h.
$$

在上述假设下，除以 $\sqrt{d_h}$ 使缩放后的点积分数方差等于 $1$，去除了头维数导致的这一项方差增长。实际的饱和程度还取决于同一行分数的相对差异。训练后的 query、key 分量可能有相关性，同一输入产生的 query 与 key 也未必独立。

### 3.2.2 数值稳定的 masked softmax

掩码可以用 $-\infty$、布尔张量或内核中的可见范围表示。下面假设第 $i$ 行的可见集合 $\mathcal V_i$ 非空，且其中的分数有限。先减去可见分数的最大值，可以避免指数上溢。

$$
m_i=\max_{j\in\mathcal V_i}s_{ij},
\qquad
a_{ij}=
\begin{cases}
\dfrac{e^{s_{ij}-m_i}}
{\sum_{r\in\mathcal V_i}e^{s_{ir}-m_i}},&j\in\mathcal V_i,\\[8pt]
0,&j\notin\mathcal V_i.
\end{cases}
$$

若一行完全不可见，例如因果注意力中的某些左填充 query，集合上没有最大值，对整行 $-\infty$ 做通常的 softmax 也可能产生 `NaN`。实现须跳过无效 query、明确为该行约定零输出，或保证所有需要输出的行至少有一个可见 key。填充、因果和局部窗口约束共同决定可见集合。先对整行归一化再把屏蔽位置清零，会把概率质量丢掉。

注意力权重只是当前前向计算中的混合系数。它可以帮助观察信息汇聚，却不自动等于语义重要性或因果解释；这一区分在卷四展开。

![注意力权重示例](chapter_03/images/attention_alignment_heatmap.png)

## 3.3 因果掩码与 padding 掩码

自回归语言模型在位置 $i$ 只允许读取 $j\le i$ 的位置：

$$
M^{\mathrm{causal}}_{ij}=
\begin{cases}
0,&j\le i,\\
-\infty,&j>i.
\end{cases}
$$

若第 $j$ 个位置是 padding，还需令所有有效 query 都不能读取它。常见组合是

$$
M=M^{\mathrm{causal}}+M^{\mathrm{pad}},
$$

其中任何一项禁止的位置最终都不可见。训练可以同时计算所有位置的损失，因为掩码在矩阵内部阻止未来信息泄漏；生成仍需等上一个 token 确定后再构造下一步输入。训练并行和生成串行并不矛盾。

![因果掩码如何阻止读取未来位置](chapter_03/images/causal_mask_demo.png)

BERT 一类双向编码器通常没有因果掩码，但仍需处理 padding；encoder-decoder 模型在 encoder 中双向读取，在 decoder 中使用因果 self-attention，并通过 cross-attention 读取 encoder 输出。

用两个词元可以核对一次整段注意力和缓存续算。取 $d_h=d_v=1$，把投影后的三列写成

$$
Q=\begin{pmatrix}0\\1\end{pmatrix},\qquad
K=\begin{pmatrix}0\\\log 3\end{pmatrix},\qquad
V=\begin{pmatrix}2\\6\end{pmatrix}.
$$

第一行只能读第一个值，权重为 $(1,0)$。第二行可读两项，分数为 $(0,\log 3)$，归一化得到 $(1/4,3/4)$。于是两行输出依次是 $2$ 和 $\tfrac14\cdot2+\tfrac34\cdot6=5$。若先处理第一个词元，缓存它的键和值，续算时只需为第二个词元得到新的查询、键和值。虽然这次的查询张量只有一行，它在原序列中仍是第二个位置，应读到两个键，输出仍为 $5$。如果把本次行号当成序列位置，就会错把第二个键屏蔽掉，得到 $2$。用整段前向复核缓存的条件见[卷二 2.9 节](../vol-02/ch02_prefill_forward_pass.md#29-前缀缓存复用)。

## 3.4 多头、Multi-Query 与 Grouped-Query Attention

设 query 头数为 $H_q$，KV 头数为 $H_{kv}$，通常令 $H_qd_h=d$，并假设 key 与 value 的每头维数都是 $d_h$。投影后 reshape 为

$$
Q\in\mathbb R^{B\times H_q\times n\times d_h},
\qquad
K,V\in\mathbb R^{B\times H_{kv}\times n\times d_h}.
$$

令映射 $g:\{1,\ldots,H_q\}\to\{1,\ldots,H_{kv}\}$ 指定每个 query 头使用哪一组 KV，则

$$
Z^{(r)}=
\operatorname{Attn}
\left(Q^{(r)},K^{(g(r))},V^{(g(r))}\right),
$$

$$
\operatorname{MHA}(X)
=\operatorname{Concat}
\left(Z^{(1)},\ldots,Z^{(H_q)}\right)W_O.
$$

在整除分组的 GQA 中，$H_{kv}$ 整除 $H_q$，每组有 $H_q/H_{kv}$ 个 query 头。以下三种结构都可用映射 $g$ 表示。

| 结构 | $H_{kv}$ | KV 共享方式 |
| --- | ---: | --- |
| Multi-Head Attention | $H_q$ | 每个 query 头有独立 KV 头 |
| Grouped-Query Attention | $1<H_{kv}<H_q$ | 一组 query 头共享一个 KV 头 |
| Multi-Query Attention | $1$ | 全部 query 头共享同一 KV 头 |

忽略 bias，注意力投影的参数量为

$$
P_{\mathrm{attn}}
=2dH_qd_h+2dH_{kv}d_h.
$$

当 $H_qd_h=d$ 时，它等于 $2d^2+2dH_{kv}d_h$；标准 MHA 再令 $H_{kv}=H_q$，得到 $4d^2$。减少 KV 头既减少 $K,V$ 投影参数，也按比例减少第六章所述的 KV cache；query 数和输出宽度并未因此缩小。

朴素实现会物化形状为 $B\times H_q\times n\times n$ 的分数或概率张量，注意力算术量为 $O(Bn^2d)$。FlashAttention 一类算法通过分块和在线 softmax 减少高带宽内存读写，计算同一个稠密 attention 函数，算术量仍随 $n$ 二次增长。有限精度下，归约顺序变化可以造成舍入差异。

以 $32$ 个 query 头共享 $8$ 个 KV 头为例，缓存只需保存原来四分之一组 key 和 value。计算仍要处理全部 $32$ 个 query 头各自的读取得分。

MQA、GQA 与 IO-aware 精确 attention 的来源分别见 [Shazeer, 2019](SOURCE_NOTES.md#user-content-ref-shazeer-mqa-2019)、[Ainslie et al., 2023](SOURCE_NOTES.md#user-content-ref-ainslie-gqa-2023) 和 [Dao et al., 2022](SOURCE_NOTES.md#user-content-ref-dao-flashattention-2022)。

## 3.5 MLP、残差流与归一化

注意力在位置之间混合信息，逐位置 MLP 在特征维度上变换。对 pre-norm decoder block，一种常见写法是

$$
U_\ell=X_\ell+
\operatorname{Attn}_\ell(\operatorname{Norm}_{\ell,1}(X_\ell)),
$$

$$
X_{\ell+1}=U_\ell+
\operatorname{MLP}_\ell(\operatorname{Norm}_{\ell,2}(U_\ell)).
$$

各子层依次从 $X_0,U_0,X_1,\ldots$ 读取表示并加回自己的输出，这条更新路径称为残差流（residual stream）。有些架构会再对加回的分量做 dropout、缩放或门控。

2017 年原始 Transformer 在每个子层与残差相加后做 LayerNorm，即 post-norm。这里的两式采用 pre-norm，并省略了 encoder-decoder 原架构中的 cross-attention 子层。比较论文或配置时，要先对上这两个区别。参见[原始架构](SOURCE_NOTES.md#user-content-ref-vaswani-2017)。

对单个 token 向量 $x\in\mathbb R^d$，令 $\mu(x)=d^{-1}\sum_{j=1}^d x_j$，并取 $\varepsilon>0$。LayerNorm 与 RMSNorm 可分别写为

$$
\operatorname{LN}(x)
=\gamma\odot
\frac{x-\mu(x)\mathbf 1}
{\sqrt{d^{-1}\sum_{j=1}^{d}(x_j-\mu(x))^2+\varepsilon}}
+\beta,
$$

$$
\operatorname{RMSNorm}(x)
=\gamma\odot
\frac{x}{\sqrt{d^{-1}\sum_{j=1}^{d}x_j^2+\varepsilon}}.
$$

LayerNorm 同时去中心与缩放；RMSNorm 只按均方根缩放。$\gamma,\beta$ 是否存在、$\varepsilon$ 的数值、归一化位于子层前还是子层后都会影响训练，不能把“使用 Transformer”当作完整架构描述。

现代 decoder 常使用 gated MLP。SwiGLU 的一个常见形式为

$$
\operatorname{SwiGLU}(x)
=\left(\operatorname{SiLU}(xW_g)\odot xW_u\right)W_d,
\qquad
\operatorname{SiLU}(z)=z\sigma(z),
$$

其中 $W_g,W_u\in\mathbb R^{d\times d_{ff}}$，$W_d\in\mathbb R^{d_{ff}\times d}$。忽略 bias，其参数量是 $3dd_{ff}$。标准两层 FFN 的参数量是 $2dd_{ff}$；若标准 FFN 取 $d_{ff}=4d$，则为保持近似相同参数预算，SwiGLU 常取 $d_{ff}$ 接近 $8d/3$，再按硬件粒度取整。这是预算换算，不是必须遵守的架构定律。

RMSNorm 与 gated FFN 的研究入口见 [Zhang & Sennrich, 2019](SOURCE_NOTES.md#user-content-ref-zhang-rmsnorm-2019) 和 [Shazeer, 2020](SOURCE_NOTES.md#user-content-ref-shazeer-glu-2020)。

## 3.6 位置信息与 RoPE 的相对位移性质

若没有位置编码、位置相关偏置或依赖位置的掩码，全可见的 self-attention 对位置置换等变。重排输入会把分数矩阵的行列同时重排，行 softmax 和加权求和也按同样的方式重排输出。固定因果掩码已通过可见范围引入顺序，通常不保有任意置换的等变性。绝对位置 embedding 则为内容增加了显式的位置向量。原始 Transformer 的正弦编码使用频率 $\theta_i=10000^{-2i/d}$。

$$
\operatorname{PE}(p,2i)=\sin(p\theta_i),
\qquad
\operatorname{PE}(p,2i+1)=\cos(p\theta_i).
$$

RoPE 不把位置向量加进 residual stream，而是在每个二维 query/key 子空间中旋转。以下假设被旋转的维数为偶数；若模型只旋转部分坐标，则同一推导只作用于该偶数维子空间。令

$$
R_i(p)=
\begin{bmatrix}
\cos(p\theta_i)&-\sin(p\theta_i)\\
\sin(p\theta_i)&\cos(p\theta_i)
\end{bmatrix},
$$

并把各 $R_i(p)$ 组成分块对角矩阵 $R(p)$。若

$$
q_p=R(p)\widetilde q_p,
\qquad
k_s=R(s)\widetilde k_s,
$$

则利用旋转矩阵的群性质得到

$$
q_p^\top k_s
=\widetilde q_p^\top R(p)^\top R(s)\widetilde k_s
=\widetilde q_p^\top R(s-p)\widetilde k_s.
$$

对固定的旋转前内容向量，位置旋转给点积引入的显式依赖只经过相对位移 $s-p$。更深层的内容向量仍会受前序层和掩码影响。相对位置 bias、ALiBi 等方法则直接在注意力分数中加入距离相关项。

位置插值或频率缩放可使位置编码适用于更长的输入。要检验这样的扩展是否保住了远处的信息，可以在输入中移动关键证据并重新测量回答。第十章会用这种评测方式讨论长上下文。

RoPE 的原始构造见 [Su et al., 2021](SOURCE_NOTES.md#user-content-ref-su-rope-2021)。

![位置编码随位置变化的示例](chapter_03/images/positional_encoding.png)

## 3.7 从 embedding 到 logits：完整形状账本

设词表大小为 $|V|$，token embedding 矩阵为 $E\in\mathbb R^{|V|\times d}$。decoder-only 模型可以概括为：

```text
token ids [B, n]
-> token/position representation [B, n, d]
-> [norm -> causal attention -> residual
    -> norm -> gated MLP -> residual] x L
-> final norm [B, n, d]
-> vocabulary projection [B, n, |V|]
-> logits
```

以 $B=2,n=3,d=8,H_q=H_{kv}=2,d_h=4$ 为例，单层主要张量如下。

| 张量 | 形状 |
| --- | --- |
| $X$ | $[2,3,8]$ |
| $Q,K,V$ reshape 后 | $[2,2,3,4]$ |
| 每头分数 $QK^\top$ | $[2,2,3,3]$ |
| 每头加权结果 | $[2,2,3,4]$ |
| concat 后 | $[2,3,8]$ |
| attention 输出投影后 | $[2,3,8]$ |
| logits | $[2,3,\lvert V\rvert]$ |

把最后隐藏状态 $h_i\in\mathbb R^d$ 视为列向量，unembedding 得到

$$
\ell_i=W_Uh_i+b,
\qquad
W_U\in\mathbb R^{|V|\times d}.
$$

若输入 embedding 表为 $E\in\mathbb R^{|V|\times d}$，采用 weight tying 时可令 $W_U=E$；否则输入 embedding 与输出投影独立。实现中的 batch 张量把 hidden state 放在最后一轴时，等价地右乘 $W_U^\top$。logit 仍不是概率；softmax、温度和采样由卷三系统解释，卷二则跟踪它们在一次生成中的实际调用。

## 3.8 Encoder、Decoder 与 Cross-Attention

三种主干对应不同信息流：

| 结构 | 可见上下文 | 典型目标 |
| --- | --- | --- |
| encoder-only | 输入内双向 | 掩码恢复、分类、表示学习 |
| decoder-only | 左侧或声明前缀 | 下一 token 预测、开放生成 |
| encoder-decoder | encoder 双向，decoder 因果 | 条件生成、翻译、摘要 |

在 cross-attention 中，query 来自 decoder 当前状态 $Y\in\mathbb R^{m\times d}$，key/value 来自 encoder 输出 $H\in\mathbb R^{n\times d}$：

$$
Q=YW_Q,
\qquad
K=HW_K,
\qquad
V=HW_V.
$$

于是分数矩阵形状为 $m\times n$。decoder 的因果约束由其 self-attention 负责；cross-attention 通常可读取全部有效源位置，只屏蔽源序列 padding。架构不等于用途：encoder 可用于检索，decoder 隐状态也可用于表示，具体能力还取决于数据和目标。

## 3.9 MoE 与条件计算

Mixture-of-Experts 通常把部分逐 token MLP 替换为 $E$ 个专家。对 token 表示 $x$，路由器计算门控系数 $p_e(x)$，并选出系数最高的 $k$ 个专家的索引 $S(x)$，其中 $1\le k\le E$。

$$
p_e(x)=\frac{\exp(w_e^\top x)}{\sum_{j=1}^{E}\exp(w_j^\top x)},
\qquad
S(x)=\operatorname{TopK}\{p_e(x)\}_{e=1}^{E}.
$$

一种做法是在选中集合内重新归一化。此时输出为

$$
y=\sum_{e\in S(x)}
\frac{p_e(x)}{\sum_{j\in S(x)}p_j(x)}E_e(x).
$$

这个公式在 $k=1$ 时会把选中专家的系数变成 $1$。Switch Transformer 的 top-1 路由保留选中专家在全体专家 softmax 中的原系数，因此在该公式中应使用 $y=p_e(x)E_e(x)$。这是两种不同的门控。

MoE 扩大总参数容量，每个 token 只选择 $k$ 个专家。实现还要处理三个问题。

1. 若实现给每个专家设置每批容量上限，路由超额时须丢弃、重路由或扩大缓冲。
2. Top-$k$ 选择会造成负载不均。以 top-1 路由为例，一类辅助项写成

   $$
   \mathcal L_{\mathrm{bal}}
   =E\sum_{e=1}^{E}f_e\bar p_e,
   $$

   在 Switch Transformer 的这项损失里，$f_e$ 是按最大门控系数选中专家 $e$ 的 token 比例，$\bar p_e$ 是 batch 内对专家 $e$ 的平均门控系数。仅统计经过容量截断后实际处理的 token 会改变该公式的含义。模型还可选用其他均衡策略。
3. 若路由把词元派给远端专家，设备之间就要分发表示并汇回结果，常见实现采用 all-to-all。激活 FLOPs 相近时，通信开销仍可能不同。

因此必须分开报告总参数、每 token 激活参数、路由负载和通信成本。

top-1 稀疏专家、容量和均衡项的代表性来源见 [Fedus, Zoph & Shazeer, 2021](SOURCE_NOTES.md#user-content-ref-switch-transformer-2021)。

## 3.10 注意力之外的状态空间序列模型

连续时间线性状态空间模型可写为

$$
\dot h(t)=Ah(t)+Bx(t),
\qquad
y(t)=Ch(t)+Dx(t).
$$

取 $\Delta>0$，令 $x_t$ 在第 $t$ 个长度为 $\Delta$ 的区间内保持常量，并在区间末读取状态。对该区间积分得到精确的零阶保持离散化。

$$
\bar A=e^{\Delta A},
\qquad
\bar B=\int_0^\Delta e^{\tau A}B\,d\tau,
$$

$$
h_t=\bar A h_{t-1}+\bar Bx_t,
\qquad
y_t=Ch_t+Dx_t.
$$

递推表面上是串行的，但仿射状态更新可组合：

$$
(A_2,b_2)\circ(A_1,b_1)
=(A_2A_1,A_2b_1+b_2).
$$

该运算满足结合律，因此训练时可用 parallel scan 计算整段状态。选择性状态空间模型进一步让步长、输入映射或读取映射依赖 $x_t$，使保留和遗忘受当前内容控制；推理时则递推更新有限维状态。

注意力显式保留可按内容读取的历史 KV，SSM 把历史压进状态。二者有不同的记忆、并行与硬件特征，混合架构也可在不同层使用两者。没有一种序列算子在全部长度、硬件和任务上占优。

选择性 SSM 与结构化状态空间对偶视角分别见 [Gu & Dao, 2023](SOURCE_NOTES.md#user-content-ref-gu-mamba-2023) 和 [Dao & Gu, 2024](SOURCE_NOTES.md#user-content-ref-dao-gu-mamba2-2024)。

![选择性状态空间模型的信息流](chapter_03/images/mamba_ssm_flow.svg)

逐元素推导见[Transformer 数学附录](../appendices/learning-notes/a.10_transformer_math.md)。第四章沿用这里的注意力与掩码，比较在不同数据上训练时各位置要预测什么。
