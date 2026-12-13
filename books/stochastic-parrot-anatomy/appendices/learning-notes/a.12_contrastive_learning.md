# 附录 A.12 对比学习、InfoNCE 与互信息边界

给图像配文字时，一批数据中可能有两条同样合适的描述，但训练往往只把原配文字标为正例。这个选择决定了模型学的是哪一种匹配。本附录从批内分类推导梯度，再说明负样本满足什么条件时，分类损失能给出互信息下界。

## A.12.1 配对 batch 与相似度

令 $(x_i,y_i)_{i=1}^B$ 为独立同分布的配对样本，$B\ge 2$。两个编码器输出同维的非零向量。归一化后记为

$$
u_i=\frac{f_\theta(x_i)}{\|f_\theta(x_i)\|},
\qquad
v_i=\frac{g_\phi(y_i)}{\|g_\phi(y_i)\|}.
\tag{A.12.1}
$$

取温度 $\tau>0$，定义

$$
s_{ij}=\frac{u_i^\mathsf Tv_j}{\tau}.
\tag{A.12.2}
$$

内积 $u_i^\mathsf Tv_j$ 是余弦相似度，范围为 $[-1,1]$。省略归一化后，向量范数和温度都会改变 logits 的尺度。

## A.12.2 单向与双向 InfoNCE

从 $x$ 检索 $y$ 的行 softmax 为

$$
p_{ij}^{x\to y}
=\frac{e^{s_{ij}}}{\sum_{k=1}^Be^{s_{ik}}}.
$$

单向损失是

$$
L_{x\to y}
=-\frac1B\sum_{i=1}^B
\log p_{ii}^{x\to y}.
\tag{A.12.3}
$$

反方向使用列 softmax：

$$
L_{y\to x}
=-\frac1B\sum_{j=1}^B
\log
\frac{e^{s_{jj}}}{\sum_{i=1}^Be^{s_{ij}}}.
\tag{A.12.4}
$$

CLIP 使用两者平均的一种对称形式：

$$
L_{\mathrm{sym}}
=\frac12(L_{x\to y}+L_{y\to x}).
\tag{A.12.5}
$$

计算负对数概率时，可用 log-sum-exp 直接得到对数分母。分布式训练若汇集多个设备的表示作候选，要核对实际分母中有哪些样本，以及梯度是否能传回产生这些候选的编码器。相同的损失数值可以来自不同的梯度实现。

## A.12.3 Logit 与表示梯度

对 (A.12.3) 的第 $i$ 行，正例分数提供 $-\mathbf 1\{i=j\}$，对数分母的导数提供 $p_{ij}^{x\to y}$。再计入对各行求平均的权重，有

$$
\boxed{
\frac{\partial L_{x\to y}}{\partial s_{ij}}
=\frac1B(p_{ij}^{x\to y}-\mathbf 1\{i=j\}).}
\tag{A.12.6}
$$

由 $s_{ij}=u_i^\mathsf Tv_j/\tau$，

$$
\boxed{
\nabla_{u_i}L_{x\to y}
=\frac1{B\tau}
\left(\sum_jp_{ij}^{x\to y}v_j-v_i\right).}
\tag{A.12.7}
$$

固定候选向量时，$u_i$ 的负梯度指向正配对向量与候选加权均值之差。分数更高的候选在均值里权重更大。候选侧的 $v_j$ 同时收到所有查询行的梯度，双向损失还会加入列方向的贡献。

若未归一化表示为 $h\ne0$、$u=h/\|h\|$，则

$$
\frac{\partial u}{\partial h}
=\frac1{\|h\|}(I-uu^\mathsf T),
\tag{A.12.8}
$$

所以回到 $h$ 的梯度位于球面的切空间，与 $u$ 正交。实现为避免零范数而加入 $\epsilon$ 时，精确 Jacobian 会随所用归一化公式变化。

减小 $\tau$ 会同时放大 logits 和公式前的 $1/\tau$，也会把更多权重集中到相似度高的候选，因而改变梯度的方向与大小。

## A.12.4 Negatives 的统计含义

固定一行的 $x_i$，其余配对中的 $y_j$ 来自边缘分布 $p_Y$，彼此独立，也独立于 $x_i$。按类别选相近候选、将同一原始样本的多个视图放进一批，或从另一分布的队列抽样时，这个采样条件就要重审。若队列还缓存旧编码器的输出，连候选表示的生成方式也变了。

独立抽到的 $y_j$ 也可能恰好适合 $x_i$。这是一条未标记的匹配，采样本身仍符合边缘分布假设。实际需要检索所有匹配时，应另外评估多条正确描述同时出现的情况。

## A.12.5 InfoNCE 互信息下界

**定理 A.12.1（InfoNCE 下界）** 设 $X,Y$ 取值于标准 Borel 空间，例如离散文本空间或欧氏向量空间，并且 $I(X;Y)<\infty$。取整数 $N\ge2$，令索引 $I$ 在 $\{1,\ldots,N\}$ 上均匀分布，与 $X\sim p_X$ 独立。条件于 $(X,I)$，令

$$
Y_I\sim p_{Y\mid X}(\cdot\mid X),
$$

其余 $Y_j$ 相互独立且独立于 $Y_I$，采自 $p_Y$。取任意有限、严格正且可测的评分函数 $f$，定义分类概率与总体期望损失

$$
q_f(i\mid x,y_{1:N})
=\frac{f(x,y_i)}{\sum_{j=1}^Nf(x,y_j)},
$$

$$
L_N(f)
=\mathbb E[-\log q_f(I\mid X,Y_{1:N})].
\tag{A.12.9}
$$

若 $L_N(f)<\infty$，则

$$
\boxed{
I(X;Y)\ge\log N-L_N(f).}
\tag{A.12.10}
$$

**证明** 记 $Z=(X,Y_{1:N})$，上述生成分布为 $P_{I,Z}$。令 $Q_{I,Z}$ 是如下完全独立的参照分布：$I$ 仍均匀，$X\sim p_X$，且所有 $Y_j$ 独立采自 $p_Y$，并与 $(I,X)$ 独立。固定 $I=i$ 时，$P_{Z\mid I=i}$ 与 $Q_Z$ 的唯一区别是 $(X,Y_i)$ 在前者服从联合分布而在后者服从边缘乘积，故

$$
D_{\mathrm{KL}}(P_{Z\mid I=i}\|Q_Z)=I(X;Y).
$$

$P_I=Q_I$，所以 KL 的条件分解给出

$$
D_{\mathrm{KL}}(P_{I,Z}\|Q_{I,Z})=I(X;Y).
\tag{A.12.11}
$$

另一方面，先对 $Z$ 分解同一个 KL。由于 $Q_{I\mid Z}=Q_I$ 是均匀分布，

$$
\begin{aligned}
D_{\mathrm{KL}}(P_{I,Z}\|Q_{I,Z})
&=D_{\mathrm{KL}}(P_Z\|Q_Z)
+\mathbb E_{P_Z}
D_{\mathrm{KL}}(P_{I\mid Z}\|Q_I)\\
&=D_{\mathrm{KL}}(P_Z\|Q_Z)+I_P(I;Z)\\
&\ge I_P(I;Z).
\end{aligned}
\tag{A.12.12}
$$

因此 $I_P(I;Z)\le I(X;Y)$。对索引分类问题，交叉熵还可分解为

$$
L_N(f)
=H_P(I\mid Z)
+\mathbb E_{P_Z}
D_{\mathrm{KL}}(P_{I\mid Z}\|q_f(\cdot\mid Z))
\ge H_P(I\mid Z).
\tag{A.12.13}
$$

由于 $I$ 均匀，$H(I)=\log N$，于是

$$
\log N-L_N(f)
\le\log N-H_P(I\mid Z)
=I_P(I;Z).
$$

这给出下界。把两个 KL 分解合并，还可以看出界为何偏松。

$$
I(X;Y)-(\log N-L_N(f))
=D_{\mathrm{KL}}(P_Z\Vert Q_Z)
+\mathbb E_{P_Z}D_{\mathrm{KL}}(P_{I\mid Z}\Vert q_f(\cdot\mid Z)).
$$

Bayes 公式给出的索引后验以密度比 $dP_{Y\mid X=x}/dP_Y(y_i)$ 为权重，再归一化。密度比为零的候选后验也为零。若要求评分严格为正，可以给每个密度比加同一个正数后再归一化，使索引预测趋于该后验。即便使用最优后验，上式仍可能留下第一项。$\square$

例如令 $X=Y$，取值 $0,1$ 的概率各半，只放一个独立负样本（$N=2$）。半数时候两个候选相同，最优分类器也只能各给一半概率。另一半时候可以准确辨别。用趋近 Bayes 后验的评分函数，期望损失趋近 $\tfrac12\log 2$，下界也趋近 $\tfrac12\log 2$，而真实互信息是 $\log 2$。

若改成 $P(X=1)=\tfrac14$，真实互信息是二元熵 $H(X)<\log 2$，但抽到两个不同候选时仍可把这一批的分类损失压到接近零。于是单批的 $\log 2-L$ 可以高于真实互信息。定理比较的是总体期望，固定 $N$ 时该下界至多为 $\log N$。

## A.12.6 来源

- van den Oord, Li & Vinyals, [*Representation Learning with Contrastive Predictive Coding*](https://arxiv.org/abs/1807.03748), 2018。
- Poole et al., [*On Variational Bounds of Mutual Information*](https://proceedings.mlr.press/v97/poole19a.html), 2019。
- Radford et al., [*Learning Transferable Visual Models From Natural Language Supervision*](https://proceedings.mlr.press/v139/radford21a.html), ICML 2021。
