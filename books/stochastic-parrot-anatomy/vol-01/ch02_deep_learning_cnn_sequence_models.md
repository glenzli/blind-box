# 第二章 深度学习基础：训练、CNN 与序列模型

预测一旦出错，较早的权重该往哪个方向改？反向传播用链式法则算出损失对各个参数的梯度。在 CNN 中，梯度沿卷积层回传。在 RNN 中，它还会沿时间传回较早的状态。

<a id="section-2-1"></a>

## 2.1 从经验风险到可训练深度网络

### 2.1.1 从训练误差到总体风险

设数据来自未知分布 $P(X,Y)$，模型为 $f_\theta$，损失为 $\ell$。总体风险与经验风险分别是

$$
R(\theta)=\mathbb E_{(X,Y)\sim P}
[\ell(f_\theta(X),Y)],
$$

$$
\hat R_D(\theta)=\frac1n\sum_{i=1}^n
\ell(f_\theta(x_i),y_i).
$$

训练直接优化后者，部署关心前者或某个更具体的目标分布。数据独立同分布只是常用近似；时间漂移、用户选择、标注政策和反馈循环都会让训练分布与部署分布不同。

训练集用于更新参数，验证集用于选择超参数和停止点，测试集用于完成选择后的评估。反复查看测试结果并据此改模型，会把测试集也纳入选择过程，此时它不再提供原先意义上的独立估计。

### 2.1.2 偏差、方差与不可约噪声

在平方损失下，若

$$
Y=f^*(X)+\varepsilon,
\qquad
\mathbb E[\varepsilon\mid X]=0,
$$

并设测试样本与训练数据 $D$ 独立，固定测试输入 $X=x$ 且相关二阶矩有限，则有

$$
\mathbb E_{D,Y\mid X=x}
[(Y-\hat f_D(x))^2]
=\sigma^2(x)
+\bigl(\mathbb E_D\hat f_D(x)-f^*(x)\bigr)^2
+\operatorname{Var}_D(\hat f_D(x)).
$$

记 $\sigma^2(x)=\operatorname{Var}(Y\mid X=x)$。三项依次是该输入处的标签噪声、预测的平方偏差与方差。平方展开时，测试噪声的条件均值为零，且它与训练结果独立，所以交叉项消失。这个等式可帮助诊断平方误差，其他评价指标需要各自分析。

<img src="chapter_02/images/bias_variance_tradeoff.png" width="75%" />

### 2.1.3 正则化与归纳偏置

显式正则化把参数偏好加入目标，例如

$$
\min_\theta
\hat R_D(\theta)+\lambda\lVert\theta\rVert_2^2.
$$

$L_2$ 惩罚倾向于限制权重尺度，$L_1$ 惩罚可诱导稀疏解。对无动量的普通 SGD，式中的 $\lambda\lVert\theta\rVert_2^2$ 增加梯度 $2\lambda\theta$，等价于给旧参数乘上 $1-2\eta\lambda$，其中 $\eta$ 是该步学习率。Adam 会让惩罚梯度进入逐坐标的矩估计。AdamW 将参数的比例衰减与这些估计分开。

<img src="chapter_02/images/regularization_geometry.png" width="80%" />

dropout 在训练时随机屏蔽中间单元。采用 inverted dropout 时，设给定当前激活 $h$ 后，保留掩码 $m_j\sim\operatorname{Bernoulli}(q)$，其中 $0<q\le1$，并计算

$$
\tilde h_j=\frac{m_j}{q}h_j,
$$

使 $\mathbb E[\tilde h_j\mid h]=h_j$，常规推理则关闭掩码。后面还有非线性时，匹配此处激活的均值并不保证整个网络的输出恰好等于随机子网输出的均值。

<img src="chapter_02/images/dropout_ensemble.png" width="75%" />

数据增强、早停、参数共享、卷积局部性和架构本身也会产生正则化或归纳偏置。完整推导见[统计学习讲义](../appendices/learning-notes/a.3_statistical_learning_theory.md)与[正则化讲义](../appendices/learning-notes/a.4_regularization.md)。

### 2.1.4 反向传播是链式法则的复用

对第 $l$ 层，写

$$
z^{(l)}=W^{(l)}h^{(l-1)}+b^{(l)},
\qquad
h^{(l)}=\sigma_l(z^{(l)}).
$$

若损失为 $L$，定义列向量误差

$$
\delta^{(l)}=\frac{\partial L}{\partial z^{(l)}}.
$$

若损失从链式末层 $l=L_{\mathrm{net}}$ 的输出开始回传，先令 $\delta^{(L_{\mathrm{net}})}=\nabla_{h^{(L_{\mathrm{net}})}}L\odot\sigma'_{L_{\mathrm{net}}}(z^{(L_{\mathrm{net}})})$。对较早的层，若处在激活可微的位置，链式法则给出

$$
\delta^{(l)}
=\left(W^{(l+1)}\right)^\top
\delta^{(l+1)}
\odot\sigma_l'(z^{(l)}),
$$

以及

$$
\frac{\partial L}{\partial W^{(l)}}
=\delta^{(l)}\left(h^{(l-1)}\right)^\top,
\qquad
\frac{\partial L}{\partial b^{(l)}}=\delta^{(l)}.
$$

反向传播按计算图复用局部导数，并读取前向保存或可重算的中间量。若某一层通过多条支路影响损失，来自各支路的梯度须相加。逐分量推导见[反向传播讲义](../appendices/learning-notes/a.6_backpropagation.md)。

### 2.1.5 从 SGD 到 Adam

对固定训练集的经验风险

$$
\widehat R_n(\theta)=\frac1n\sum_{i=1}^n\ell_i(\theta),
$$

令 $\mathcal F_{t-1}$ 包含第 $t$ 步抽样前的训练历史。若在这一步从固定训练集均匀抽取独立于历史的小批量，并以样本梯度的均值构造 $g_t$，则

$$
\mathbb E[g_t\mid\mathcal F_{t-1}]
=\nabla\widehat R_n(\theta_{t-1}).
$$

所以这一步估计的是**经验风险完整梯度**。在每轮打乱后不放回取样时，给定前几批的抽取结果，下一批通常只从尚未使用的数据中抽，不能沿用这条条件无偏公式。对总体风险的无偏估计可用与当前参数独立的新样本，并要求能够交换梯度与期望。SGD 更新为

$$
\theta_t=\theta_{t-1}-\eta_t g_t.
$$

动量可以对最近几步的梯度做加权平均。取 $0\le\beta<1$ 与初值 $v_0=0$，一种写法为

$$
v_t=\beta v_{t-1}+(1-\beta)g_t,
\qquad
\theta_t=\theta_{t-1}-\eta_t v_t.
$$

在训练轨迹来回横穿狭长谷底时，这个平均可以抵消一部分交替出现的横向分量。

<img src="chapter_02/images/sgd_vs_momentum.png" width="60%" />

RMSProp 按坐标累计平方梯度，用它的平方根缩放更新。Adam 同时累积梯度与平方梯度，并校正零初值造成的偏差。一个坐标若长期有较大的梯度，分母也会较大。完整更新见[进阶优化器讲义](../appendices/learning-notes/a.8_advanced_optimization.md)，而 AdamW 在[第四章](ch04_pretrained_language_models.md)的预训练例子中给出。

<img src="../appendices/learning-notes/images/rmsprop_vs_sgd.png" width="60%" />

<img src="chapter_02/images/optimizer_comparison_all.png" width="60%" />

SGD 的收敛条件见[优化基础](../appendices/learning-notes/a.1_optimization_basics.md)。

### 2.1.6 初始化与信号尺度

若交换两个隐藏单元时该网络的损失保持不变，且这两个单元的入边、偏置和出边都按此对称方式初始化，那么尊重该对称性的确定性更新会一直保持它们相同。只知道入边相同还不够，出边或随机掩码都可使梯度不同。随机初始化既可打破对称，还需控制前向激活和反向梯度的尺度。

对 fan-in 为 $n_{in}$ 的 ReLU 层，He 初始化常取

$$
\operatorname{Var}(W_{ij})\approx\frac{2}{n_{in}};
$$

对近线性或 $\tanh$ 网络，Xavier 初始化常按 fan-in 与 fan-out 平衡方差。这里的常数来自独立、零均值等近似，残差、归一化、门控与超深网络会改变合适尺度。

<img src="chapter_02/images/weight_initialization.png" width="90%" />

<a id="section-2-2"></a>

## 2.2 CNN：把局部和平移结构写进网络

### 2.2.1 多通道卷积的计算

深度学习库通常实现互相关而非翻转核的数学卷积。对输入 $X\in\mathbb R^{C_{in}\times H\times W}$ 与核

$$
K\in\mathbb R^{C_{out}\times C_{in}\times k_h\times k_w},
$$

采用各轴相同的正整数步幅 $s$、正整数膨胀率 $d$ 与非负整数填充 $p$，以零为索引起点时，一项输出为

$$
Y_{o,i,j}=b_o+
\sum_{c=0}^{C_{in}-1}
\sum_{u=0}^{k_h-1}
\sum_{v=0}^{k_w-1}
K_{o,c,u,v}
X_{c,is+du-p,js+dv-p},
$$

越界输入按所选填充规则处理。若填充后的高度和宽度分别至少为 $d(k_h-1)+1$ 与 $d(k_w-1)+1$，则输出高度为

$$
H_{out}
=\left\lfloor
\frac{H+2p-d(k_h-1)-1}{s}
\right\rfloor+1,
$$

宽度公式把 $H,k_h$ 换成 $W,k_w$。若采用与式中相同的逐输出通道偏置，参数量为 $C_{out}(C_{in}k_hk_w+1)$，与图像空间尺寸无关。

<img src="chapter_02/images/cnn_spatial.png" width="90%" />

### 2.2.2 等变性、池化与感受野

在无限网格上，步幅为一的这类卷积对整数平移等变，平移输入会同样平移特征图。对步幅为 $s$ 的卷积，忽略边界时仍可对 $s$ 的整数倍平移保持这个关系，其他平移会改变采样对齐。有限图像的填充与裁剪还会单独造成边界差异。分类头的平移不变性取决于特征等变性与聚合方式。

池化或带步幅卷积可降低空间分辨率。对其中一个空间轴，设第 $l$ 层核大小、步幅和膨胀率为 $k_l,s_l,d_l$，并取输入处 $j_0=r_0=1$。相邻特征对应的输入跳距 $j_l$ 与理论感受野跨度 $r_l$ 满足

$$
j_l=j_{l-1}s_l,
\qquad
r_l=r_{l-1}+d_l(k_l-1)j_{l-1}.
$$

跨度给出相连位置所占的范围。膨胀或下采样可能让跨度内出现无法到达的位置，图像边界还可能截掉部分真实输入。实际梯度与激活影响往往集中在较小区域，称为有效感受野。

### 2.2.3 特征层级与残差路径

多层卷积逐步组合局部模式：早层常响应边缘或纹理，后层可组合成部件和任务相关模式。这是经验性概括，不意味着每个通道都具有固定的人类语义。

<img src="chapter_02/images/cnn_feature_hierarchy.png" width="90%" />

残差块写成

$$
y=x+F(x;\theta).
$$

若两支路的维数相同，在可微位置有 $J_y(x)=I+J_F(x)$。反传时，来自 $I$ 的梯度可以直接到达输入，另一部分要经过 $F$。相加后的效果仍取决于 $J_F(x)$，比如当 $J_F(x)=-I$ 时两条路径正好抵消。

从 LeNet、AlexNet、VGG 到 ResNet，主要变化包括数据与硬件规模、激活与正则化、网络深度、残差结构和训练配方。depthwise convolution、group convolution 与通道注意力进一步改变计算量和通道交互。CNN 仍广泛存在于移动视觉、检测、图像生成组件和混合视觉骨干中，并未因 Vision Transformer 出现而失去独立价值。

卷积层反向传播的索引与矩阵展开见 [CNN 反向传播讲义](../appendices/learning-notes/a.9_cnn_backpropagation.md)。

<a id="section-2-3"></a>

## 2.3 RNN：用递推状态压缩历史

### 2.3.1 状态更新与参数共享

基本 RNN 对序列 $(x_1,\ldots,x_T)$ 递推计算

$$
h_t=\phi(W_{xh}x_t+W_{hh}h_{t-1}+b_h),
$$

$$
o_t=W_{ho}h_t+b_o.
$$

所有时间步共享参数。下一步只把 $h_t$ 和新输入带入递推，历史通过 $h_t$ 影响以后各步。序列长度可变，每一步仍需等前一步取得状态。

### 2.3.2 BPTT 与 Jacobian 连乘

将递推图沿时间展开后，仍可使用反向传播。定义

$$
J_j:=\frac{\partial h_j}{\partial h_{j-1}}.
$$

矩阵乘法不可交换，故较早状态对较晚状态的 Jacobian 按复合顺序明确写为

$$
\frac{\partial h_t}{\partial h_k}
=J_tJ_{t-1}\cdots J_{k+1}.
$$

在可微位置，每一项为激活导数的对角矩阵与 $W_{hh}$ 的乘积。若所有相关 $J_j$ 的算子范数都至多为同一个 $\rho<1$，乘积的范数至多为 $\rho^{t-k}$。单步最大奇异值超过 $1$ 只说明存在一个扩张方向。比如相邻两步若分别为对角阵 $\operatorname{diag}(2,1/4)$ 与 $\operatorname{diag}(1/4,2)$，它们的最大奇异值都为 $2$，乘积却是 $(1/2)I$。

<img src="chapter_02/images/activation_gradients.png" width="75%" />

梯度裁剪限制送入优化器的梯度范数。截断 BPTT 降低计算与存储成本，同时切断超过窗口的梯度路径。前向递推的状态仍可跨越这个窗口。

### 2.3.3 双向与深层 RNN

双向 RNN 同时计算正向状态 $\overrightarrow h_t$ 与反向状态 $\overleftarrow h_t$，再组合两者。它适合整段输入已知的编码任务，却不能直接作为严格因果的在线生成器，因为反向状态读取未来 token。

堆叠 RNN 增加表示深度，时间轴仍然串行。RNN 的这一限制促使研究者寻找更短的信息路径；早期 encoder-decoder attention 让解码器直接读取所有编码状态，随后 Transformer 进一步移除了主干递推。

<a id="section-2-4"></a>

## 2.4 LSTM、GRU 与门控状态

### 2.4.1 LSTM 的状态方程

LSTM 引入 cell state $c_t$ 与 hidden state $h_t$。一种常见参数化为

$$
\begin{aligned}
i_t&=\sigma(W_ix_t+U_ih_{t-1}+b_i),\\
f_t&=\sigma(W_fx_t+U_fh_{t-1}+b_f),\\
o_t&=\sigma(W_ox_t+U_oh_{t-1}+b_o),\\
g_t&=\tanh(W_gx_t+U_gh_{t-1}+b_g),\\
c_t&=f_t\odot c_{t-1}+i_t\odot g_t,\\
h_t&=o_t\odot\tanh(c_t).
\end{aligned}
$$

固定 $h_{t-1}$ 后，$c_t$ 对 $c_{t-1}$ 在这条直接路径上的 Jacobian 是 $\operatorname{diag}(f_t)$。沿多步直达路径，某一坐标缩放为相应遗忘门值的乘积。若每步都固定为 $0.99$，经过 $1000$ 步后也只剩约 $4.3\times10^{-5}$。完整递推还包括经过 $h_{t-1}$ 和各个门的梯度路径。

<img src="chapter_02/images/lstm_forget_gate_retention.svg" width="80%" />

### 2.4.2 GRU 的更紧凑门控

GRU 合并了部分状态与门。一种约定是

$$
\begin{aligned}
z_t&=\sigma(W_zx_t+U_zh_{t-1}),\\
r_t&=\sigma(W_rx_t+U_rh_{t-1}),\\
\tilde h_t&=\tanh(W_hx_t+U_h(r_t\odot h_{t-1})),\\
h_t&=(1-z_t)\odot h_{t-1}+z_t\odot\tilde h_t.
\end{aligned}
$$

有些实现把 $z_t$ 用于保留旧状态，也有实现把重置门乘法移到循环矩阵乘法之后。后一处顺序一般会改变函数，因为逐坐标缩放与一般矩阵乘法不能交换。按同一输入与隐藏宽度比较三组和四组门控变换，标准 GRU 的参数少于这里的 LSTM。实际效果仍取决于任务、规模与训练条件。

### 2.4.3 Seq2Seq 的瓶颈与注意力前奏

早期 sequence-to-sequence 模型把整个输入压成单个最终状态，再由解码器生成输出。长序列下，这个固定维瓶颈难以保存全部相关信息。attention 改为在每个解码步对编码状态 $(h_1,\ldots,h_T)$ 计算权重：

$$
\alpha_{t,s}
=\frac{\exp e(q_t,h_s)}
{\sum_{u=1}^{T}\exp e(q_t,h_u)},
\qquad
c_t=\sum_{s=1}^{T}\alpha_{t,s}h_s.
$$

## 2.5 本章边界

CNN 按固定邻域汇合信息，RNN 接续前一状态。第三章沿用翻译例子里的加权读取，把查询和可读取位置放在同一个序列里。经典研究见[卷内来源表](SOURCE_NOTES.md)。
