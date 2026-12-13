# 第一章 AI 范式、感知机与早期连接主义

识别手填邮编时，模型可以先从像素辨认数字，再由程序按位数筛掉不合格式的结果。感知机处理的是前一步。它看到一个分错或正好落在边界上的样本时，该怎样改动权重？

<a id="section-1-1"></a>

## 1.1 三种互补的建模方式

### 1.1.1 规则、搜索与符号结构

符号方法显式给出对象、关系和变换规则。若状态空间为 $S$，动作集合为 $A$，转移函数为

$$
T:S\times A\to S,
$$

那么规划问题是在约束下寻找动作序列 $(a_1,\ldots,a_k)$，使状态从初值进入目标集合。逻辑推理、定理证明、约束求解、图搜索和程序执行都属于这条广义路线。

规划结果可以逐步检查，每一步是否满足转移规则和约束。若观察本身有误，例如识别错了障碍物，规则里证明的可达性也就只对那个错误输入成立。

### 1.1.2 统计学习

统计学习先指定假设族 $\{f_\theta\}$，再用样本

$$
D=\{(x_i,y_i)\}_{i=1}^n,\qquad n\ge 1,
$$

选择参数。最常见的经验风险目标是

$$
\hat R(\theta)
=\frac1n\sum_{i=1}^n
\ell(f_\theta(x_i),y_i).
$$

训练误差只描述有限样本。真正关心的通常是未知数据分布上的风险

$$
R(\theta)=\mathbb E_{(X,Y)\sim P}[\ell(f_\theta(X),Y)].
$$

从 $\hat R$ 推到 $R$ 需要抽样假设、容量控制或稳定性论证，不能仅凭训练集拟合程度完成。第二章将系统讨论这个泛化问题。

### 1.1.3 连接主义与表示学习

连接主义把 $f_\theta$ 写成若干参数化变换的组合。在可微或选有反传规则的位置，可用损失给出的梯度更新这些参数。

当输入使用人工设计特征 $\phi(x)$ 时，学习器主要估计 $g(\phi(x))$；端到端表示学习则同时调整 $\phi_\theta$ 与任务头 $g_\psi$：

$$
f_{\theta,\psi}(x)=g_\psi(\phi_\theta(x)).
$$

这项变化把许多设计工作从人工特征转移到数据、架构、目标函数和优化过程，并没有消除人的建模选择。

### 1.1.4 学习信号的三种常见来源

- **监督学习**使用输入与目标对，最小化预测损失；
- **自监督学习**从数据本身构造目标，例如恢复遮挡片段或预测后续；
- **强化学习**根据状态、动作和回报优化策略，反馈可能延迟且依赖行动轨迹。

三者不是按模型名称划分。Transformer 可以接受监督微调、自监督预训练和强化学习后训练；同一个系统也可以把神经预测嵌入符号约束与搜索。

<a id="section-1-2"></a><a id="user-content-section-1-2"></a>

## 1.2 感知机：可学习的线性阈值

### 1.2.1 从阈值单元到分类边界

对输入 $x\in\mathbb R^d$，二分类感知机写为

$$
f_{w,b}(x)=
\begin{cases}
+1,&w^\top x+b\ge0,\\
-1,&w^\top x+b<0,
\end{cases}
$$

其中 $w\in\mathbb R^d$、$b\in\mathbb R$。若 $w\ne0$，集合

$$
\{x:w^\top x+b=0\}
$$

是决策超平面，$w$ 给出其法向。$w=0$ 时模型恒输出由 $b$ 决定的类别。

<img src="chapter_01/images/perceptron_geometry.png" width="70%" />

### 1.2.2 逐样本更新

令标签 $y_i\in\{-1,+1\}$。若

$$
y_i(w^\top x_i+b)\le 0,
$$

当前样本被误分或落在边界上，感知机执行

$$
w\leftarrow w+\eta y_i x_i,
\qquad
b\leftarrow b+\eta y_i,
$$

其中 $\eta>0$。它可视为损失

$$
\ell_i(w,b)=\max\{0,-y_i(w^\top x_i+b)\}
$$

上的逐样本次梯度更新。在边界上，次梯度也可取零，此处选择 $-y_i(x_i,1)$，因此即使分数为零时暂定的类别恰好正确，样本仍触发更新。这一步直接处理当前样本，全数据集的误分类数可能升也可能降。

取两个一维样本 $(x,y)=(-1,-1)$ 与 $(1,+1)$，学习率 $\eta=1$，从 $(w,b)=(0,0)$ 顺次读入。第一项的分数为零，更新后 $(w,b)=(1,-1)$。第二项的分数也为零，暂定类别已经是 $+1$，按触发条件仍要更新，得到 $(w,b)=(2,0)$。此时两个样本的带标签分数都为 $2$，再扫描一轮便不会更新。

### 1.2.3 收敛定理说明了什么

把偏置吸收到增广向量后，也用 $x_i$ 表示 $(x_i,1)$。在同一个增广欧氏空间中，假设所有输入满足 $\lVert x_i\rVert\le R$，并存在单位向量 $u$ 与间隔 $\gamma>0$，使

$$
y_i u^\top x_i\ge\gamma
\quad\text{对所有 }i.
$$

从零向量开始并采用任意固定学习率 $\eta>0$，触发更新的次数至多为

$$
\left(\frac R\gamma\right)^2.
$$

结论依赖线性可分与正间隔。数据不可分时，原始算法可能持续更新；定理也不声称找到最大间隔边界。完整证明见[感知机收敛讲义](../appendices/learning-notes/a.2_perceptron_convergence.md)。

### 1.2.4 XOR 暴露的是表示限制

XOR 在两个输入相同时输出 $0$，不同时输出 $1$。正类 $(0,1),(1,0)$ 的中点和负类 $(0,0),(1,1)$ 的中点都是 $(1/2,1/2)$。因为仿射函数在中点的值是两个端点的平均值，同一个中点不能同时满足正类的非负分数与负类的负分数，所以不存在这样的线性分类器。

<img src="chapter_01/images/xor_problem.png" width="85%" />

Minsky 与 Papert 在专著中研究了受限感知机的表示能力，包括奇偶性问题。这里的四点例子只涉及原输入上的单次仿射阈值。允许输入先做非线性映射，就改变了假设族。参见[原著的出版社入口](SOURCE_NOTES.md#user-content-ref-minsky-papert-1969)。

<a id="section-1-3"></a>

## 1.3 多层网络与非线性表示

### 1.3.1 隐藏层怎样改变空间

一层隐藏表示可以写成

$$
h=\sigma(W_1x+b_1),
\qquad
f(x)=W_2h+b_2.
$$

若 $\sigma$ 是恒等函数，则

$$
f(x)=W_2W_1x+(W_2b_1+b_2),
$$

仍是单个仿射变换。任何有限个仿射层的复合仍是仿射，过窄的隐藏层甚至会限制线性部分的秩。插入非线性后，才可能在原输入空间得到弯折的决策边界。

对 XOR，令 $s=x_1+x_2$，取两个隐藏单元 $h_1=\max(0,s)$ 与 $h_2=\max(0,s-1)$。在隐藏空间里，用直线 $h_1-2h_2=1/2$ 就能把两个类别分开。

| 原输入 | 隐藏表示 $(h_1,h_2)$ | 输出 $h_1-2h_2$ |
| :--- | :--- | :--- |
| $(0,0)$ | $(0,0)$ | $0$ |
| $(0,1)$ 或 $(1,0)$ | $(1,0)$ | $1$ |
| $(1,1)$ | $(2,1)$ | $0$ |

### 1.3.2 常见激活函数

常见逐坐标激活包括

$$
\begin{aligned}
\operatorname{sigmoid}(x)&=\frac1{1+e^{-x}},\\
\tanh(x)&=\frac{e^x-e^{-x}}{e^x+e^{-x}},\\
\operatorname{ReLU}(x)&=\max(0,x),\\
\operatorname{LeakyReLU}(x)&=\max(\alpha x,x),\\
\operatorname{GELU}(x)&=x\Phi(x),\\
\operatorname{Swish}_\beta(x)&=x\operatorname{sigmoid}(\beta x).
\end{aligned}
$$

sigmoid 和 $\tanh$ 在大幅值处导数趋近于零；ReLU 的正半轴导数恒为一，但负半轴输出为零；GELU 与 Swish 提供平滑门控。选择激活函数会改变梯度传播和优化几何，却不能脱离初始化、归一化与架构单独判断优劣。

这里 $\Phi$ 是标准正态分布的累积分布函数，Leaky ReLU 使用 $0<\alpha<1$，Swish 通常取 $\beta>0$。

<table>
<tr>
<td><img src="chapter_01/images/sigmoid.png" width="100%" /><br />sigmoid</td>
<td><img src="chapter_01/images/tanh.png" width="100%" /><br />tanh</td>
<td><img src="chapter_01/images/relu.png" width="100%" /><br />ReLU</td>
</tr>
<tr>
<td><img src="chapter_01/images/leaky_relu.png" width="100%" /><br />Leaky ReLU</td>
<td><img src="chapter_01/images/gelu.png" width="100%" /><br />GELU</td>
<td><img src="chapter_01/images/swish.png" width="100%" /><br />Swish</td>
</tr>
</table>

### 1.3.3 通用逼近定理的正确读法

设 $K\subset\mathbb R^d$ 为非空紧集，$\sigma:\mathbb R\to\mathbb R$ 连续且非多项式。形如

$$
g(x)=\sum_{j=1}^m a_j\sigma(w_j^\top x+b_j)
$$

的单隐藏层网络在 $C(K)$ 中一致稠密。具体说，对任意 $f\in C(K)$ 与 $\varepsilon>0$，存在有限 $m$ 及参数，使

$$
\sup_{x\in K}|f(x)-g(x)|<\varepsilon.
$$

这个结论只说给定目标和允许误差时，有一个足够宽的网络。对一维 ReLU，可以用插值节点直接确定网络的宽度和参数。通用定理与这一构造见[学习附录](../appendices/learning-notes/a.5_universal_approximation.md)。

下面三幅图分别表现阶梯基元、ReLU 分段线性组合和整体逼近；它们是构造直觉，不代替定理条件。

<img src="chapter_01/images/universal_approximation_step.png" width="85%" />

<img src="chapter_01/images/universal_approximation_relu.png" width="85%" />

<img src="chapter_01/images/universal_approximation.png" width="65%" />

### 1.3.4 输出层与任务目标

隐藏表示不直接规定任务。回归常用线性输出与平方损失；二分类可用一个 logit 与 logistic loss；$K$ 类分类常用 logits $z\in\mathbb R^K$、softmax

$$
p(y=k\mid x)=\frac{e^{z_k}}{\sum_{j=1}^K e^{z_j}}
$$

和交叉熵。softmax 输出是给定模型与输入下的归一化分数，不因归一化就自动获得现实世界校准。推导见 [Softmax 与交叉熵讲义](../appendices/learning-notes/a.7_softmax_crossentropy.md)，概率含义留到卷三。

语言生成也使用词表分类头，但整段输出不是一次多类分类。模型对每个前缀重复产生条件分布，序列概率由这些条件概率相乘。第四章讨论预训练目标，卷二跟随一次实际生成。

### 1.3.5 能表示的函数，样本能区分吗

若训练只见过 $(0,0)$ 和 $(1,1)$，恒输出 $0$ 与实现 XOR 都能答对全部训练样本。剩下两个输入附近怎样预测，取决于补充的数据和模型的归纳偏置。即使样本足以区分候选函数，优化器能否在给定预算下找到一个合适的参数，仍要单独判断。

<a id="section-1-4"></a>

## 1.4 其他常用的统计学习方法

### 1.4.1 SVM 怎样选择最大间隔

设训练数据包含两个类别，且可被严格线性分开。硬间隔 SVM 求解

$$
\min_{w,b}\ \frac12\lVert w\rVert^2
\quad\text{s.t.}\quad
y_i(w^\top x_i+b)\ge1.
$$

任一可行解可将 $w,b$ 同比例缩放，使最小函数间隔 $\min_i y_i(w^\top x_i+b)$ 恰为 $1$。此时最近样本到超平面的几何距离为 $1/\lVert w\rVert$，所以范数最小化即最大化该距离。软间隔版本用松弛变量或 hinge loss 允许部分违约。核方法可在核对应的特征空间里学习线性边界。

<img src="chapter_01/images/svm_vs_perceptron.png" width="85%" />

感知机在找到能分开训练点的边界后即可停下。SVM 再用间隔选出一个最优边界。

### 1.4.2 树、Bagging 与 Boosting

决策树递归划分特征空间。单棵深树方差可能很高；bagging 在重采样数据上训练多个学习器并聚合，随机森林进一步随机抽取候选特征以降低树之间相关性。boosting 则按阶段添加弱学习器，持续拟合当前损失的残差或负梯度。

树直接按坐标的阈值切分。在表格问题中，可用树集成作为基线，以同一测试集判断加入深层表示后是否改善预测。

## 1.5 从可学习边界到深层架构

两个 ReLU 单元已经能把 XOR 的正类和负类分开。换成一幅图或一段话，还要决定每层接触哪些输入、误差怎样传回这些位置。下一章用卷积和时间递推来说明这两种计算。
