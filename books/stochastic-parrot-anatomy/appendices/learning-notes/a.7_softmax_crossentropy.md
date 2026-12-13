# 附录 A.7 Softmax、交叉熵与数值稳定性

两个相同的 logits 应给出各一半的概率。若它们都很大，先取指数可能上溢，先做一次加法再减回去也可能丢掉损失。下面从这个计算出发，推导交叉熵的梯度，再区分训练损失和 attention 的两种掩码。

## A.7.1 定义、平移不变性与 log-sum-exp

给定整数 $K\ge2$ 和 $K$ 类 logits $z\in\mathbb R^K$，定义

$$
\operatorname{LSE}(z)=\log\sum_{j=1}^Ke^{z_j},
$$

$$
p_i=\operatorname{softmax}(z)_i
=\exp(z_i-\operatorname{LSE}(z)).
\tag{A.7.1}
$$

于是 $p_i>0$ 且 $\sum_ip_i=1$。对任意常数 $c$，

$$
\operatorname{softmax}(z+c\mathbf 1)
=\operatorname{softmax}(z).
\tag{A.7.2}
$$

所以单个 logit 的绝对零点不可识别，只有差值决定概率比：

$$
\log\frac{p_i}{p_j}=z_i-z_j.
\tag{A.7.3}
$$

若目标 $y\in\mathbb R^K$ 满足 $y_i\ge0$、$\sum_i y_i=1$，交叉熵为

$$
\ell(z,y)=-\sum_i y_i\log p_i
=\operatorname{LSE}(z)-y^\mathsf Tz.
\tag{A.7.4}
$$

one-hot 目标类别为 $c$ 时，$\ell=\operatorname{LSE}(z)-z_c=-\log p_c$，即分类模型的负对数似然。软标签和 label smoothing 仍使用 (A.7.4)，但不能再简写为单个 $-\log p_c$。

## A.7.2 梯度、Jacobian 与 Hessian

由 (A.7.1)，

$$
\frac{\partial p_i}{\partial z_j}
=p_i(\mathbf 1\{i=j\}-p_j).
\tag{A.7.5}
$$

矩阵形式为

$$
J_{\mathrm{softmax}}(z)
=\operatorname{diag}(p)-pp^\mathsf T.
\tag{A.7.6}
$$

又因为 $\nabla_z\operatorname{LSE}(z)=p$，由 (A.7.4) 直接得到

$$
\boxed{\nabla_z\ell=p-y.}
\tag{A.7.7}
$$

不需要先形成 $\partial\ell/\partial p_i=-y_i/p_i$ 再与 Jacobian 相乘；融合公式更简洁，也避免对已经下溢为零的概率取对数。

Hessian 为

$$
\nabla_z^2\ell
=\operatorname{diag}(p)-pp^\mathsf T.
\tag{A.7.8}
$$

对任意 $v\in\mathbb R^K$，

$$
v^\mathsf T\nabla_z^2\ell\,v
=\sum_i p_iv_i^2-\left(\sum_i p_iv_i\right)^2
=\operatorname{Var}_{i\sim p}(v_i)\ge0.
$$

因此交叉熵对 logits 是凸的。由于 (A.7.2)，$\mathbf 1$ 是 Hessian 的零方向；当所有 $p_i>0$ 时，其零空间恰为 $\operatorname{span}\{\mathbf 1\}$。这不表示损失对产生 logits 的深层网络参数也是凸的。

## A.7.3 Batch、token mask 与归一化

语言模型通常有

$$
Z\in\mathbb R^{B\times T\times K},
\qquad
Y\in\mathbb R^{B\times T\times K},
$$

以及 loss mask $M\in\{0,1\}^{B\times T}$。记有效位置集为 $\mathcal I=\{(b,t):M_{bt}=1\}$，并设

$$
N_{\mathrm{eff}}=|\mathcal I|>0.
$$

在每个有效位置，$P_{bt,:}=\operatorname{softmax}(Z_{bt,:})$，$Y_{bt,:}$ 是类别上的概率向量。按有效 token 平均的损失是

$$
L=-\frac1{N_{\mathrm{eff}}}
\sum_{(b,t)\in\mathcal I}
\sum_{k=1}^KY_{btk}\log P_{btk}.
\tag{A.7.9}
$$

由 (A.7.7)，

$$
\frac{\partial L}{\partial Z_{btk}}
=\begin{cases}
(P_{btk}-Y_{btk})/N_{\mathrm{eff}},&(b,t)\in\mathcal I,\\
0,&(b,t)\notin\mathcal I.
\end{cases}
\tag{A.7.10}
$$

按有效 token 求平均会给有效 token 较多的序列更大权重。先对每条非空序列求平均，再在序列间等权平均，会改变相对权重。训练目标应明确 padding、prompt token 和答案 token 是否进入 $M$。被忽略的位置可在取对数和读取标签之前跳过。整个 batch 无有效 token 时，(A.7.9) 的平均值无定义，训练循环需要显式处理该情形。

## A.7.4 数值稳定实现

直接计算 $e^{z_i}$ 可能上溢。取

$$
c=\max_i z_i,
$$

则恒等式

$$
\operatorname{LSE}(z)
=c+\log\sum_i e^{z_i-c}
\tag{A.7.11}
$$

使最大的指数输入为 $0$，其余不大于 $0$。稳定的 one-hot 损失直接计算

$$
\ell(z,c_{\mathrm{target}})
=\log\sum_i e^{z_i-c}-(z_{c_{\mathrm{target}}}-c).
\tag{A.7.12}
$$

至少一个最大项贡献 $e^0=1$。直接在对数域保留目标的移位分数，可以避开目标概率下溢造成的无穷损失。减法也应留在移位坐标里。以两个相同的浮点 logits $10^{20}$ 为例，损失应为 $\log 2$。若先把 $\log 2$ 加到 $10^{20}$，浮点舍入可能抹掉它，最后减回 $10^{20}$ 便得到零。软标签同理，把 (A.7.12) 的末项换成对移位 logits 加权的 $-\sum_i y_i(z_i-c)$。低精度实现还需选择累加精度。

## A.7.5 Masked softmax 的定义域

训练损失掩码选取计入平均值的位置。对 attention 的一行有限分数 $s\in\mathbb R^n$，掩码在归一化前选出非空可见集合 $\mathcal V\subseteq\{1,\ldots,n\}$。令

$$
m=\max_{j\in\mathcal V}s_j,
$$

$$
a_j=
\begin{cases}
\dfrac{e^{s_j-m}}
{\sum_{r\in\mathcal V}e^{s_r-m}},&j\in\mathcal V,\\[8pt]
0,&j\notin\mathcal V.
\end{cases}
\tag{A.7.13}
$$

若 $\mathcal V=\varnothing$，最大值和归一化分母都无定义。把整行填成 $-\infty$ 后直接 softmax 常得到 `NaN`；实现必须保证每个有效 query 至少能看见一个 key，或为全遮蔽行定义额外语义。

在 softmax 后把某些概率乘零但不重新归一化，不等价于 (A.7.13)。使用有限大负数代替 $-\infty$ 也只在给定浮点格式下近似产生零概率；精确的可见性语义应由显式 mask 定义。

attention 的 masked softmax 反向公式见[附录 A.10](a.10_transformer_math.md)。

## A.7.6 来源

- Blanchard, Higham & Higham, [*Accurately Computing the Log-Sum-Exp and Softmax Functions*](https://doi.org/10.1093/imanum/draa038), 2021。
- Bridle, [*Probabilistic Interpretation of Feedforward Classification Network Outputs, with Relationships to Statistical Pattern Recognition*](https://doi.org/10.1007/978-3-642-76153-9_28), 1990。
