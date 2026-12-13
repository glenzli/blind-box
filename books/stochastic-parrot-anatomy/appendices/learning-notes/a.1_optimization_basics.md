# 附录 A.1 优化基础：梯度下降与随机逼近

梯度给出局部方向。要知道走出有限一步是否下降，还需控制沿途的梯度变化。使用随机小批量后，收敛证明还要处理每步的抽样噪声。

## A.1.1 记号与基本定义

参数写作 $\theta\in\mathbb R^d$，目标函数为 $F:\mathbb R^d\to\mathbb R$。本附录使用欧氏内积 $\langle u,v\rangle=u^\mathsf Tv$ 与范数 $\|u\|=\sqrt{u^\mathsf Tu}$，标量函数对向量的梯度统一写成列向量。

若 $F$ 可微，则在方向 $v$ 上的方向导数为

$$
D_vF(\theta)
=\lim_{t\to0}\frac{F(\theta+tv)-F(\theta)}t
=\langle\nabla F(\theta),v\rangle.
$$

由 Cauchy--Schwarz 不等式，对所有 $\|v\|=1$，

$$
D_vF(\theta)\ge-\|\nabla F(\theta)\|,
$$

且梯度非零时等号在 $v=-\nabla F(\theta)/\|\nabla F(\theta)\|$ 取得。因此负梯度只是**欧氏几何下的一阶最陡下降方向**；改变范数、坐标或预条件器会改变“最陡”的含义。

后文使用两个标准条件。

**定义 A.1.1（光滑性）** 若存在 $L>0$ 使

$$
\|\nabla F(x)-\nabla F(y)\|\le L\|x-y\|,
$$

则称 $F$ 的梯度为 $L$-Lipschitz，或简称 $F$ 为 $L$-smooth。

**定义 A.1.2（强凸性）** 若存在 $\mu>0$，对所有 $x,y$ 都有

$$
F(y)\ge F(x)+\langle\nabla F(x),y-x\rangle
+\frac\mu2\|y-x\|^2,
$$

则称 $F$ 为 $\mu$-强凸。这里定义域是整个 $\mathbb R^d$。取 $x=0$，右侧的正二次项保证 $\|y\|\to\infty$ 时 $F(y)\to\infty$，因此连续函数 $F$ 取得全局最小值。强凸性给出唯一性。极小点 $\theta^*$ 满足 $\nabla F(\theta^*)=0$。

## A.1.2 下降引理与确定性梯度下降

**引理 A.1.3（下降引理）** 若 $F$ 为 $L$-smooth，则

$$
F(y)\le F(x)+\langle\nabla F(x),y-x\rangle
+\frac L2\|y-x\|^2.
\tag{A.1.1}
$$

**证明** 令 $u=y-x$，沿线段 $x+tu$ 使用微积分基本定理，

$$
F(y)-F(x)=\int_0^1\langle\nabla F(x+tu),u\rangle\,dt.
$$

减去 $\langle\nabla F(x),u\rangle$，再用 Cauchy--Schwarz 不等式与梯度的 Lipschitz 条件。

$$
\begin{aligned}
F(y)-F(x)-\langle\nabla F(x),u\rangle
&=\int_0^1
\langle\nabla F(x+tu)-\nabla F(x),u\rangle\,dt\\
&\le\int_0^1 Lt\|u\|^2\,dt
=\frac L2\|u\|^2.
\end{aligned}
$$

这就是 (A.1.1)。$\square$

取 $y=x-\eta\nabla F(x)$，得到

$$
F(x-\eta\nabla F(x))
\le F(x)-\eta\left(1-\frac{L\eta}{2}\right)
\|\nabla F(x)\|^2.
\tag{A.1.2}
$$

当 $0<\eta<2/L$ 且梯度非零时，这一步严格下降。取 $F(\theta)=L\theta^2/2$ 即可检验端点。若 $\eta=2/L$，更新把 $\theta$ 送到 $-\theta$，函数值保持不变。若 $\eta>2/L$ 且 $\theta\ne0$，函数值反而升高。

<img src="images/gradient_descent_1d.png" width="60%" />

## A.1.3 经验风险、SGD 与条件无偏性

对由 $N\ge1$ 个样本组成的有限训练集，经验风险常写成

$$
F(\theta)=\frac1N\sum_{i=1}^N\ell_i(\theta).
$$

完整批量梯度是 $\nabla F(\theta)$。若在给定当前参数时均匀抽取索引 $I_t$，则

$$
g_t=\nabla\ell_{I_t}(\theta_t),
\qquad
\mathbb E[g_t\mid\theta_t]=\nabla F(\theta_t).
$$

令滤过 $\mathcal F_t$ 表示第 $t$ 步采样前的历史，其中 $\theta_t$ 已知，抽样所得的 $g_t$ 在 $\mathcal F_{t+1}$ 中可知。下面定理使用条件于完整历史的无偏性。

$$
\theta_{t+1}=\theta_t-\eta_tg_t,
\qquad
\mathbb E[g_t\mid\mathcal F_t]=\nabla F(\theta_t).
\tag{A.1.3}
$$

无偏性不保证 $g_t$ 与 $\nabla F(\theta_t)$ 每次同向。非均匀采样、样本加权、截断、梯度裁剪和有状态数据管线也可能改变条件期望；此时必须把相应权重或偏差写进分析。

大小为 $B$ 的独立小批量用梯度均值更新。在同分布且条件独立时，其噪声协方差相对单样本按 $1/B$ 缩放；真实训练中的重复样本、序列 packing 与分布式相关性会破坏这一理想比例。

## A.1.4 一个条件明确的 SGD 收敛定理

**定理 A.1.4（强凸情形的几乎必然收敛）** 设：

1. $F$ 可微、$\mu$-强凸，并存在极小点 $\theta^*$；
2. $\theta_0$ 为平方可积的 $\mathcal F_0$-可测随机变量，$\theta_t$ 按 (A.1.3) 更新，且 $g_t$ 对 $\mathcal F_t$ 条件无偏；
3. 沿实际迭代存在常数 $G<\infty$，使 $\mathbb E[\|g_t\|^2\mid\mathcal F_t]\le G^2$；
4. $\eta_t$ 是确定性步长，$0<\eta_t\le1/(2\mu)$，并满足 Robbins--Monro 条件

   $$
   \sum_{t=0}^\infty\eta_t=\infty,
   \qquad
   \sum_{t=0}^\infty\eta_t^2<\infty.
   $$

则 $\theta_t\to\theta^*$ 几乎必然。

**证明** 令 $V_t=\|\theta_t-\theta^*\|^2$。条件于 $\mathcal F_t$ 展开：

$$
\begin{aligned}
\mathbb E[V_{t+1}\mid\mathcal F_t]
&=V_t-2\eta_t
\langle\nabla F(\theta_t),\theta_t-\theta^*\rangle
+\eta_t^2\mathbb E[\|g_t\|^2\mid\mathcal F_t].
\end{aligned}
$$

在强凸不等式中交换 $x,y$ 后相加，得到 $\langle\nabla F(x)-\nabla F(y),x-y\rangle\ge\mu\|x-y\|^2$。取 $x=\theta_t$、$y=\theta^*$ 并利用 $\nabla F(\theta^*)=0$，可得

$$
\langle\nabla F(\theta_t),\theta_t-\theta^*\rangle
\ge\mu V_t.
$$

故

$$
\mathbb E[V_{t+1}\mid\mathcal F_t]
\le V_t-2\mu\eta_tV_t+G^2\eta_t^2.
\tag{A.1.4}
$$

Robbins--Siegmund 超鞅收敛引理应用于 (A.1.4)，给出 $V_t$ 几乎必然收敛且
$\sum_t\eta_tV_t<\infty$。若其极限在某个正概率事件上为 $c>0$，则该事件上最终有 $V_t\ge c/2$，与 $\sum_t\eta_t=\infty$ 矛盾。因此 $V_t\to0$，即 $\theta_t\to\theta^*$。$\square$

二阶矩界只要求沿迭代成立。在 $d\ge1$ 时，上面的强单调性和 Cauchy--Schwarz 不等式给出 $\|\nabla F(\theta)\|\ge\mu\|\theta-\theta^*\|$，所以强凸函数在整个 $\mathbb R^d$ 上的梯度必无全局上界。要证明沿迭代成立的二阶矩界，须另找相应的稳定性依据。

满足全部步长条件的幂律例子是 $\eta_t=c(t+1)^{-\alpha}$，其中 $0<c\le1/(2\mu)$ 且 $1/2<\alpha\le1$。取 $\alpha=1/2$ 时平方和发散。

## A.1.5 结论边界与反例

**固定学习率不会自动收敛到单点。** 取一维目标 $F(\theta)=\theta^2/2$，随机梯度 $g_t=\theta_t+\xi_t$，其中 $\xi_t$ 独立同分布、均值为零、方差为 $\sigma^2>0$。对 $0<\eta<2$，

$$
\theta_{t+1}=(1-\eta)\theta_t-\eta\xi_t.
$$

若 $\theta_0$ 确定且 $\xi_t$ 独立于过去，则二阶矩满足

$$
\mathbb E[\theta_{t+1}^2]
=(1-\eta)^2\mathbb E[\theta_t^2]+\eta^2\sigma^2,
$$

因而

$$
\lim_{t\to\infty}\mathbb E[\theta_t^2]
=\frac{\eta\sigma^2}{2-\eta}>0.
$$

而且 $\operatorname{Var}(\xi_1)>0$ 意味着存在 $a>0$ 使 $p:=\Pr(|\xi_1|>a)>0$。由同分布性，$\sum_t\Pr(|\xi_t|>a)=\sum_t p=\infty$。再由独立性与第二 Borel--Cantelli 引理，$|\xi_t|>a$ 几乎必然发生无穷多次。若 $\theta_t\to0$，递推式又会推出 $\xi_t=((1-\eta)\theta_t-\theta_{t+1})/\eta\to0$，矛盾。因此在这个例子里，几乎必然无法收敛到最优点。同分布性在此提供了尾概率之和发散。更一般地，独立噪声在某个固定阈值上的尾概率只要总和发散，就能使用同一个论证。统一方差本身不足以保证这一点。

Adam、RMSProp 与 AdamW 的更新和边界见[附录 A.8](a.8_advanced_optimization.md)。

## A.1.6 来源

- Robbins & Monro, [*A Stochastic Approximation Method*](https://doi.org/10.1214/aoms/1177729586), 1951。
- Robbins & Siegmund, [*A Convergence Theorem for Non Negative Almost Supermartingales and Some Applications*](https://doi.org/10.1016/B978-0-12-604550-5.50015-8), 1971。
- Bottou, Curtis & Nocedal, [*Optimization Methods for Large-Scale Machine Learning*](https://doi.org/10.1137/16M1080173), 2018。
