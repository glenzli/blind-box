# 第三章 梯度与输入归因

把一个 token 的向量轻轻推开，目标候选的分数会往哪边变？如果把原词换掉，分数会变多少？前一个问题可看当前点的梯度，后一个需要指定一次有限改动。两者发生分歧时，首先看扰动的尺度与路径。

## 3.1 目标、坐标与解释单位

反向传播先要选一个标量 $S$。若关心两个候选的相对倾向，可用 $z_a-z_b$，避免把全词表归一化带进目标。如果关心整段续写，就声明对数似然按 token 求和还是平均。内部激活、任务损失或验证器分数也可作为目标，每种选择回答的问题不同。

输入“维度”也需定义：embedding coordinate、token、span、图像 patch 或内部 feature。先逐坐标归因再求和与先把一组坐标视为整体，不一定在非线性方法下相同。

## 3.2 Vanilla gradient：局部敏感性

对连续表示 $e\in\mathbb R^d$，

$$
g(e)=\nabla_e S(e).
$$

若 $S$ 在包含线段 $\{e+t\delta:0\le t\le1\}$ 的开集上二阶连续可微，则把该线段限制为一元函数后，存在 $t^*\in(0,1)$，令 $e^*=e+t^*\delta$，有 Taylor 展开

$$
S(e+\delta)-S(e)
=g(e)^\top\delta
+\frac12\delta^\top H(e^*)\delta.
$$

梯度只控制一阶项。梯度大表示附近沿某方向变化快；梯度为零可能来自饱和或局部极值；有限替换若曲率大，符号甚至可能与一阶预测相反。

坐标换为 $e'=Ae$ 后，梯度按 $g'=A^{-\top}g$ 变换。逐坐标 saliency 不是换基不变量；内积 $g^\top\delta$ 才对应具体扰动的一阶效应。

## 3.3 Gradient × Input

相对于零基线的一阶贡献常写为

$$
a_i=e_i\frac{\partial S}{\partial e_i}.
$$

对 token embedding 常求和 $A_{token}=e^\top\nabla_e S$。对很小的正 $\alpha$，从原得分减去缩小 embedding 后的得分，$S(e)-S((1-\alpha)e)\approx\alpha A_{token}$。一次把 embedding 置零跨过了有限距离，实际删除 token 还会改变位置和上下文。

零 embedding 仍占据一个序列位置。若直接缩放进入 LayerNorm 的整个向量，归一化可能近似抵消这次缩放；单改残差中的一个成分一般没有这种性质。可以用实际 token 替换、多个基线和范数匹配的扰动做对照。

## 3.4 Integrated Gradients 与路径完整性

给定基线 $e'$ 和绝对连续路径 $\gamma:[0,1]\to\mathbb R^d$，取 $\gamma(0)=e'$、$\gamma(1)=e$。当各坐标积分存在时，路径归因为

$$
\operatorname{PI}_i
=\int_0^1
\frac{\partial S(\gamma(\alpha))}{\partial e_i}
\frac{d\gamma_i(\alpha)}{d\alpha}
\,d\alpha.
$$

直线路径 $\gamma(\alpha)=e'+\alpha(e-e')$ 给出 Integrated Gradients：

$$
\operatorname{IG}_i(e;e')
=(e_i-e_i')
\int_0^1
\frac{\partial S(e'+\alpha(e-e'))}{\partial e_i}
\,d\alpha.
$$

若复合函数 $S\circ\gamma$ 绝对连续，且链式法则

$$
\frac{d}{d\alpha}S(\gamma(\alpha))
=\nabla S(\gamma(\alpha))^\top\gamma'(\alpha)
$$

几乎处处成立，则由绝对连续函数的微积分基本定理得到

$$
\sum_i\operatorname{PI}_i=S(e)-S(e').
$$

沿直线路径时，$\operatorname{PI}_i=\operatorname{IG}_i(e;e')$，所以 IG 也满足这个完整性（completeness）恒等式。它给出端点差在各坐标间的分配。改变基线或积分路径，各坐标所分得的量也可能变化。

在相同坐标、基线与路径上，若两个实现表示同一可微函数，它们给出相同的解析梯度。路径经过不可微点时，自动微分的取值约定与积分误差要另行检查。文本向量的线性插值通常也无法直接解码成自然 token 序列。

## 3.5 数值积分与不确定性

用 $m$ 个点近似 IG：

$$
\widehat{\operatorname{IG}}_i
=(e_i-e_i')\frac1m
\sum_{k=1}^{m}
\frac{\partial S(e'+k(e-e')/m)}{\partial e_i}.
$$

应报告 completeness residual

$$
r_{IG}=S(e)-S(e')-
\sum_i\widehat{\operatorname{IG}}_i,
$$

增加 $m$ 时，既核对总残差，也检查各坐标的估计能否稳定下来。取 $S(e_1,e_2)=e_1^2-e_2^2$，沿直线从 $(0,0)$ 到 $(1,1)$ 时，两个精确归因为 $(1,-1)$。只取右端点（$m=1$）却给出 $(2,-2)$，两个误差正好抵消，总残差仍是零。

有限个仿射层与 ReLU 复合后，沿线段的得分连续且分段线性，因而绝对连续。量化、离散 TopK 或硬条件路由却可能使 $f:=S\circ\gamma$ 发生跳跃。经典梯度在跳点处未定义，区间内梯度积分也不包含跳跃量，因此 completeness 可失败。

若 $f$ 是有界变差函数，其在开区间 $(0,1)$ 内的分布导数可分解为绝对连续、跳跃和奇异连续三部分。令 $J\subset(0,1)$ 为内部跳点集，$D^cf$ 为奇异连续部分，则

$$
f(1-)-f(0+)
=\int_0^1 f'(\alpha)\,d\alpha
+\sum_{\alpha\in J}\bigl(f(\alpha+)-f(\alpha-)\bigr)
+D^cf((0,1)).
$$

若硬门控在端点恰好切换，从单侧极限回到原端点差还要加上 $f(0+)-f(0)$ 和 $f(1)-f(1-)$。有限段绝对连续并带有限个分割点的路径上，奇异连续项为零。链式法则成立处，$f'(\alpha)=\nabla S(\gamma(\alpha))^\top\gamma'(\alpha)$。因此 $r_{IG}$ 可能同时反映数值积分误差、内部跳跃、端点差异和奇异连续变化。增加积分点只针对数值积分误差。

Erion 等人的 Expected Gradients 对基线分布 $e'\sim D_0$ 再平均，可降低单基线任意性。

$$
\operatorname{EG}_i(e)
=\mathbb E_{e'\sim D_0}
[\operatorname{IG}_i(e;e')].
$$

仍需说明 $D_0$ 代表什么参照总体。参见 [Erion 等（2021）](https://www.nature.com/articles/s42256-021-00343-w)。

## 3.6 SmoothGrad：邻域平均敏感性

SmoothGrad 计算

$$
\bar g(e)=\frac1M\sum_{m=1}^{M}
\nabla S(e+\epsilon_m),
\qquad
\epsilon_m\sim Q.
$$

随机扰动后取平均，可以让可视化结果更平滑。此时估计的是 $Q$ 所定义邻域内的平均梯度。协方差决定哪些方向受到平滑。在嵌入空间里加各向同性高斯噪声，形成的邻域未必包含语义相近的输入。

报告应给出 $Q$、噪声尺度和样本数，并检查换一个尺度时结果是否稳定，以及加噪后模型是否仍能完成原任务。

## 3.7 Occlusion 与有限替换

对删除或替换操作 $R_i$，定义

$$
\Delta_i^{R}=S(x)-S(R_i(x)).
$$

它是实际有限反事实，不是导数。删除 token 会移动位置并改变语法；mask token 可能在生成模型训练中罕见；用语言模型补全又引入新的随机模型。

更可靠的设计使用多种 $R_i$：删除、同类词替换、span 重采样与保持长度的 neutral token，并把不同操作的结论分别报告。不能把它们平均成一个无条件“重要性”。

## 3.8 交互与 Shapley 分配

两个因素的有限差分交互为

$$
I_{ij}=S(x)-S(x_{-i})-S(x_{-j})+S(x_{-\{i,j\}}).
$$

Shapley value 把 coalition value $v(A)$ 的增量对所有加入顺序平均：

$$
\phi_i
=\sum_{A\subseteq N\setminus\{i\}}
\frac{|A|!(|N|-|A|-1)!}{|N|!}
\bigl(v(A\cup\{i\})-v(A)\bigr).
$$

它给出满足一组分配公理的 credit，不发现唯一物理原因。文本中“缺少某 token”的条件分布和 feature 分组决定 $v(A)$；精确计算指数昂贵，采样误差也应报告。

## 3.9 内部 gradient attribution

对内部 activation $a$，常用

$$
A_i=a_i\frac{\partial S}{\partial a_i}
$$

或对从 corrupt 值 $a_r$ 到 clean 值 $a_c$ 的变化使用一阶近似

$$
\widehat\Delta S
=(a_c-a_r)^\top\nabla_aS(a_r).
$$

一阶近似可以先圈出值得替换的位置。若替换使状态偏离了原点附近，特别是改变了注意力路由或 LayerNorm 的尺度，近似误差可能增大。抽取部分位置执行实际替换，核对初筛得到的排序。

参数梯度 $\nabla_\theta S$ 则测当前模型的参数微扰。要从它推断删除一个训练样本会造成什么变化，还需要描述重训或优化路径，常见近似会对 Hessian 和训练解的稳定性作假设。

## 3.10 Sanity checks 与基线

若归因图几乎不随模型参数随机化而改变，先查图形是否主要由输入边缘、位置或向量范数决定。还可用随机化标签重新训练同类模型，比较原任务的图形是否消失。两种检验分别改动参数和训练数据。[Adebayo 等（2018）](https://proceedings.neurips.cc/paper/2018/hash/294a8ed24b1ad22ec2e7efea049b8737-Abstract.html)

要检验图能否帮助预测有限干预，从高归因、低归因与范数匹配的对照处分别取点，真正执行替换，并比较新样本上效应的大小和符号。绘图时保留正负归因，查看是否有抵消。若换基线或增添积分点会改变排序，就把这种依赖一起报告。

## 3.11 Faithfulness、Sensitivity 与 Completeness

设两条积分路径有同样的起点和终点，并且各自满足前述完整性条件。两套坐标归因的总和相等，沿途的梯度和分到各坐标的数值仍可以不同。要看归因能否预测模型受干预后的响应，还得在目标分布的样本上执行相应操作。[第七章的干预设计](ch07_interventions_patching.md)
