# 第八章 生成媒体：从自回归到 Diffusion 与 Flow

生成一张图时，可以直接在像素阵列上建模，也可以先在压缩表示里生成，再由解码器还原。选择哪种表示，训练和采样处理的对象就会随之改变。图像里有小字时，还要看选用的表示能不能把笔画留到最后。

## 8.1 生成模型在学习什么

记媒体为 $x$，生成条件为 $c$。条件生成试图用模型逼近数据分布 $p_{\mathrm{data}}(x\mid c)$。自回归模型可由逐位概率算出序列似然，VAE 用变分下界训练，GAN 则可以只定义怎样从噪声产生样本。比较似然之前，还要对齐数据表示。量化像素的概率质量与加噪后连续像素的密度取值没有共同单位。

## 8.2 自回归媒体模型

图像、音频或视频可以先离散化为 token 序列，再使用链式分解

$$
p_\theta(x_1,\ldots,x_T\mid c)
=
\prod_{t=1}^T
p_\theta(x_t\mid x_{<t},c).
$$

在 teacher forcing 下，负对数似然分解为各位置交叉熵之和。使用因果掩码的 Transformer 可以并行计算各位置的训练损失，逐位置生成时则须等待前缀。二维图像常先由向量量化器或其他 codec 变成离散索引，再按栅格、分块或多尺度顺序排列。序列化规定了每个位置可以读取的前缀。分层编码、并行预测或粗到细解码能改变生成的粒度和成本。

## 8.3 VAE 与潜空间

变分自编码器用近似后验 $q_\phi(z\mid x)$ 把数据映射到潜变量，用解码器 $p_\theta(x\mid z)$ 重建，并给定先验 $p(z)$。对 $0<p_\theta(x)<\infty$ 且下式各项有限的 $x$，把 Bayes 公式代入后验 KL 可得

$$
\log p_\theta(x)
=\mathcal L_{\mathrm{ELBO}}(x)
+D_{\mathrm{KL}}
\bigl(q_\phi(z\mid x)\,\|\,p_\theta(z\mid x)\bigr).
$$

由于 KL 散度非负，得到证据下界

$$
\mathcal L_{\mathrm{ELBO}}
=
\mathbb E_{q_\phi(z\mid x)}
[\log p_\theta(x\mid z)]
-D_{\mathrm{KL}}
\bigl(q_\phi(z\mid x)\,\|\,p(z)\bigr).
$$

第一项评价解码器在近似后验样本上的重建，第二项惩罚近似后验偏离先验。两种后验相等时，下界达到 $\log p_\theta(x)$。若近似后验在真实后验质量为零的集合上赋正质量，后验 KL 为 $+\infty$。用 $\log p_\theta(x)$ 减去这个 KL 定义的下界为 $-\infty$，此时要避免把拆开的两项按可能出现的无穷值相减。对高斯近似后验常用重参数化

$$
z=\mu_\phi(x)+\sigma_\phi(x)\odot\varepsilon,
\qquad \varepsilon\sim\mathcal N(0,I),
$$

把随机性移到与参数无关的 $\varepsilon$ 上，从而对 Monte Carlo 估计反向传播。

提高 KL 的权重，会提高用潜变量携带重建信息的代价。若解码器学会在基本不依赖 $z$ 的情况下重建，容易出现后验坍塌。降低该权重可能保留更多细节，也可能使近似后验与生成时使用的先验相差较远。第 8.6 节会用自动编码器把像素压缩到可迭代生成的潜空间。

## 8.4 GAN 的对抗训练

生成器 $G$ 把噪声映射为样本，判别器 $D$ 区分真实与生成数据。经典极小极大目标为

$$
\min_G\max_D\left[
\mathbb E_{x\sim p_{\mathrm{data}}}\log D(x)
+\mathbb E_{z\sim p(z)}\log(1-D(G(z)))
\right].
$$

若 $p_{\mathrm{data}}$ 与 $p_g$ 对同一测度有密度，固定 $G$ 后允许任意取值在 $[0,1]$ 的可测判别器，则在两者密度之和为正处，逐点最优判别器为

$$
D^*(x)=\frac{p_{\mathrm{data}}(x)}{p_{\mathrm{data}}(x)+p_g(x)}.
$$

两密度都为零的位置不影响目标。代回原目标得到

$$
-\log 4
+2D_{\mathrm{JS}}(p_{\mathrm{data}}\,\|\,p_g).
$$

若两个分布的支撑互不相交，最优判别器在真实样本上输出 $1$、在生成样本上输出 $0$，JS 散度达到 $\log 2$。只要支撑仍不相交，即使距离缩小，该理想目标值也不变。实际训练可用非饱和生成器损失或其他分布距离改善梯度。生成时，一次 $G$ 的前向就能得到一个样本。

## 8.5 Diffusion 的前向破坏与反向生成

去噪 diffusion 先定义一个固定前向 Markov 过程，把数据逐渐加噪。给定 $\beta_t\in(0,1)$，令 $\alpha_t=1-\beta_t$、$\bar\alpha_0=1$ 且 $\bar\alpha_t=\prod_{s=1}^t\alpha_s$，则

$$
q(x_t\mid x_{t-1})
=\mathcal N
\left(x_t;\sqrt{\alpha_t}x_{t-1},\beta_tI\right).
$$

高斯闭包给出从 $x_0$ 到任意时刻的边际分布：

$$
q(x_t\mid x_0)
=
\mathcal N
\left(
x_t;
\sqrt{\bar\alpha_t}x_0,
(1-\bar\alpha_t)I
\right).
$$

于是可以直接采样

$$
x_t=\sqrt{\bar\alpha_t}x_0
+\sqrt{1-\bar\alpha_t}\,\varepsilon,
\qquad \varepsilon\sim\mathcal N(0,I).
$$

在给定 $x_0$ 时，前向后验仍为高斯：

$$
q(x_{t-1}\mid x_t,x_0)
=\mathcal N(x_{t-1};\widetilde\mu_t,\widetilde\beta_tI),
$$

其中

$$
\widetilde\mu_t
=\frac{\sqrt{\bar\alpha_{t-1}}\beta_t}{1-\bar\alpha_t}x_0
+\frac{\sqrt{\alpha_t}(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}x_t,
\qquad
\widetilde\beta_t
=\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t.
$$

在上述噪声调度下，$t\ge2$ 时这是非退化高斯。$t=1$ 时 $\widetilde\beta_1=0$ 且 $\widetilde\mu_1=x_0$，对应位于 $x_0$ 的 Dirac 测度。

对 $t\ge2$，反向模型常用高斯核

$$
p_\theta(x_{t-1}\mid x_t,c)
=\mathcal N\bigl(x_{t-1};\mu_\theta(x_t,t,c),\Sigma_\theta(x_t,t,c)\bigr)
$$

近似只给定 $x_t,c$ 的反向条件分布。对上面的前向后验按 $q(x_0\mid x_t,c)$ 取平均，会得到一般的混合分布。最后一步还要回到数据的表示空间。原始 DDPM 对量化图像用高斯在各像素量化区间上的质量定义最终像素概率。用标准高斯初始化时，接近程度则取决于终点的剩余信号 $\sqrt{\bar\alpha_T}x_0$ 及噪声方差 $1-\bar\alpha_T$。常用的简化噪声预测目标为

$$
\mathbb E_{\substack{(x_0,c)\sim p_{\mathrm{data}},\,t\sim\rho\\
\varepsilon\sim\mathcal N(0,I)}}
\left[
\left\|
\varepsilon-\varepsilon_\theta(x_t,t,c)
\right\|_2^2
\right],
\qquad
x_t=\sqrt{\bar\alpha_t}x_0
+\sqrt{1-\bar\alpha_t}\,\varepsilon.
$$

这里 $\rho$ 是时间步的采样分布，常取离散均匀分布。简化 MSE 可以让训练更重视完整变分目标里权重较小的时刻。原始目标与最终像素的解码见 [DDPM 原论文](SOURCE_NOTES.md#user-content-ref-ho-ddpm-2020)。

### 8.5.1 噪声、干净样本、score 与 velocity

写 $a_t=\sqrt{\bar\alpha_t}$、$s_t=\sqrt{1-\bar\alpha_t}$，则 $x_t=a_tx_0+s_t\varepsilon$。同一个网络输出可以有多种参数化：

- $\varepsilon$-prediction 直接估计噪声；
- $x_0$-prediction 直接估计干净样本；
- score prediction 估计 $\nabla_{x_t}\log q_t(x_t\mid c)$；
- $v$-prediction 以 $v=a_t\varepsilon-s_tx_0$ 为目标。

在 $s_t>0$ 且可交换微分与积分时，对高斯混合密度 $q_t(\cdot\mid c)$ 求导，得到其 score 是 $-(x_t-a_tx_0)/s_t^2$ 在给定 $x_t,c$ 下的条件均值。代入 $x_t-a_tx_0=s_t\varepsilon$，再用条件均值最小化均方误差，可得

$$
\varepsilon^*(x_t,t,c)
=\mathbb E[\varepsilon\mid x_t,t,c]
=-s_t\nabla_{x_t}\log q_t(x_t\mid c).
$$

无条件模型可删去 $c$，得到相应的 $q_t(x_t)$ 版本；条件训练中不能把 $c$ 从条件期望或 score 密度中省略。

对 $v$ 参数化，由 $a_t^2+s_t^2=1$ 可反解

$$
x_0=a_tx_t-s_tv,
\qquad
\varepsilon=s_tx_t+a_tv.
$$

给定同一个 $x_t$，这些变换连接了不同预测目标，但有限网络在不同信噪比处承受的训练误差可以不同。$v$ 在这里由 $a_t,s_t$ 定义。若把它解释为某条连续插值路径对时间的导数，还需指定时间参数化。

## 8.6 Latent Diffusion

潜空间扩散先把媒体编码为较小的潜表示 $z_0=E(x_0)$，训练扩散模型在这片空间内去噪。生成时得到新的 $\widetilde z_0$，再由解码器还原为 $D(\widetilde z_0)$。若成品的小字模糊，可以先看原图经过 $D(E(x_0))$ 后是否仍然可读。重建也模糊时，自动编码器已经会丢掉这类细节；若重建清晰，还要检查去噪网络与采样过程。

## 8.7 条件与 Guidance

文本编码可经交叉注意力或联合 Transformer 进入去噪网络。训练时可随机省略条件，使同一个网络也能在无条件输入上给出预测。Classifier-free guidance 在生成时组合这两份预测。

$$
\widehat\varepsilon
=
\varepsilon_\theta(x_t,t,\varnothing)
+w\bigl(
\varepsilon_\theta(x_t,t,c)
-\varepsilon_\theta(x_t,t,\varnothing)
\bigr).
$$

若网络输出与 score 成线性对应，则相同组合可写成

$$
s_{\mathrm{guided}}(x_t,c)
=s_{\mathrm{uncond}}(x_t)
+w\bigl(s_{\mathrm{cond}}(x_t,c)-s_{\mathrm{uncond}}(x_t)\bigr).
$$

在 score 精确且密度为正的区域，差值由 Bayes 公式给出，即 $\nabla_{x_t}\log p_t(c\mid x_t)$。这个关系只约束固定噪声时刻的 score。逐时刻组合这些 score 后，反向采样的终点一般不服从按同一幂次重加权的干净数据分布。较大 $w$ 可能提高提示服从，也可能降低多样性或放大伪影。按本节约定 $w=1$ 恢复条件预测，比较其他实现的数值时须先核对公式。[Bradley 与 Nakkiran 对采样分布的分析](https://arxiv.org/abs/2408.09000)。

## 8.8 DiT 与 Flow Matching

去噪网络不必是 U-Net。Diffusion Transformer 把潜变量切成 patch token，并用 Transformer 处理时间与条件信息。这使生成媒体更容易共享大规模 Transformer 的训练和并行基础设施。

Flow matching 先选择从基分布 $p_0$ 到数据分布 $p_1$ 的概率路径 $p_t$，再训练网络估计路径速度。给定初始状态后，使用估计的速度场积分

$$
\frac{dx_t}{dt}=v_\theta(x_t,t,c),
$$

理想速度 $v_t$ 与选定路径的条件密度满足连续性方程

$$
\partial_t p_t(x\mid c)
+\nabla_x\!\cdot\!\bigl(p_t(x\mid c)v_t(x,c)\bigr)=0.
$$

以独立耦合的线性插值为例。从数据分布抽取 $(X,c)$，另外独立取 $Z\sim p_0$、$t\sim\operatorname{Uniform}[0,1]$。假设 $\mathbb E\|X\|_2^2+\mathbb E\|Z\|_2^2<\infty$，令 $X_t=(1-t)Z+tX$，则每条插值路径的速度为 $U=X-Z$。回归目标

$$
\mathcal L_{\mathrm{FM}}
=\mathbb E_{\substack{t\sim\operatorname{Uniform}[0,1],\,(X,c)\sim p_{\mathrm{data}}\\
Z\sim p_0,\,Z\perp(X,c)}}
\left[\left\|v_\theta(X_t,t,c)-U\right\|_2^2\right]
$$

的 $L^2$ 总体最优解是 $v^*(x,t,c)=\mathbb E[U\mid X_t=x,t,c]$，等式按联合分布几乎处处理解。对光滑紧支撑测试函数 $\varphi$，$\partial_t\mathbb E[\varphi(X_t)\mid c]=\mathbb E[\nabla\varphi(X_t)\cdot U\mid c]$。在右侧对 $X_t$ 再取一次条件期望，就得到使用 $v^*$ 的弱形式连续性方程。在动力学足够正则、初值问题具有唯一输运解时，从正确基分布积分该理想速度可得到所指定的概率路径。实际生成还受网络拟合误差和积分误差影响。

## 8.9 同一个网络怎样走出不同采样轨迹

给定同一个去噪网络，DDPM 和 DDIM 仍可使用不同的日程、随机项和步数。卷二给出了[两种更新及跳步算例](../vol-02/ch05_iterative_generation.md)。连续时间还提供另一组可比对象。若反向 SDE 和概率流 ODE 从同一正确终端分布出发，使用精确 score 并精确求解，两者在每个时刻的边际分布相同。前者的随机轨迹和后者的确定性流不同，有限步近似的误差也要分别估计。[Score SDE 原论文](SOURCE_NOTES.md#user-content-ref-song-score-sde-2021)。

## 8.10 视频要跨帧保留哪些信息

处理整段视频时，可以沿时间轴连接潜表示，让后面的画面读取前面的对象与动作。比如人物暂时走到门后，再出现时仍要延续此前的衣服、位置和运动。逐帧生成即使每张都清楚，只要后面的帧无法取得这些线索，就可能把同一个人画成不同的人。

## 8.11 离散状态也可以迭代去噪

扩散也可作用于离散状态。把 $K$ 个状态以 one-hot 列向量表示，令 $Q_t\in[0,1]^{K\times K}$ 为各行和为 1 的转移矩阵，则

$$
q(x_t\mid x_{t-1})
=\operatorname{Cat}\bigl(x_t;x_{t-1}^{\top}Q_t\bigr),
\qquad
q(x_t\mid x_0)
=\operatorname{Cat}\bigl(x_t;x_0^{\top}\overline Q_t\bigr),
$$

其中 $\overline Q_t=Q_1Q_2\cdots Q_t$，$\operatorname{Cat}$ 的第二个参数是类别概率向量。均匀替换、离散高斯邻域和吸收态 `[MASK]` 对应不同的 $Q_t$。反向模型学习 $p_\theta(x_{t-1}\mid x_t,c)$，或通过预测 $x_0$ 构造反向核。

D3PM 的一种参数化先预测干净状态的分布 $\widetilde p_\theta(\tilde x_0\mid x_t,c)$，用它给前向联合概率加权，再按 $x_{t-1}$ 归一化。

$$
p_\theta(x_{t-1}\mid x_t,c)
\propto
\sum_{\tilde x_0}
q(x_{t-1},x_t\mid\tilde x_0)\,
\widetilde p_\theta(\tilde x_0\mid x_t,c).
$$

若前向过程只允许词元保留原值或变成吸收态 `[MASK]`，与该前向过程相容的精确反向过程可以把 `[MASK]` 恢复为普通词元。一个位置若已经是普通词元，沿前向核反查，它只能来自同一个词元。重新遮蔽或改写已有词元需要额外的更新规则。逆模型可以读取同一份尚未完成的序列，同时预测多个位置的状态。[D3PM 原论文](SOURCE_NOTES.md#user-content-ref-austin-d3pm-2021)

## 8.12 生成质量怎样测量

没有单个指标同时测量逼真度、覆盖、条件服从与记忆。以图像为例，FID 把真实样本与生成样本映射到固定特征空间，拟合均值 $\mu_r,\mu_g$ 与协方差 $\Sigma_r,\Sigma_g$，再计算

$$
\operatorname{FID}
=\|\mu_r-\mu_g\|_2^2
+\operatorname{tr}\!\left(
\Sigma_r+\Sigma_g
-2(\Sigma_r^{1/2}\Sigma_g\Sigma_r^{1/2})^{1/2}
\right).
$$

FID 比较选定特征的前两阶矩，有限样本估计有偏。比较时应固定特征网络、预处理与样本数。KID 使用特征上的核 MMD 平方，可以用独立两样本构造无偏估计。有限样本估计偶尔为负，并不表示总体 MMD 平方为负。precision/recall 型指标可用于区分样本质量与模式覆盖，数值仍取决于特征空间和邻域定义。原始定义与有限样本讨论见 [FID](SOURCE_NOTES.md#user-content-ref-heusel-fid-2017) 和 [KID](SOURCE_NOTES.md#user-content-ref-binkowski-kid-2018)。

这些指标使用固定特征，所以还要另测指令是否兑现。例如生成视频时，单帧清晰不足以回答“先亮红灯，再亮绿灯”是否被遵守。若需要检查近似复现，可与已知训练图像或视频片段做匹配，接近的样本仍需核对实际来源。

## 8.13 训练数据与来源边界

同一张原图进入训练前，可能经过裁剪、重采样、自动加说明或去重。要查它是否用于某个模型版本，可以先找到该版本的训练快照，再沿处理记录核对原图与训练样本的对应关系。版本及发布记录见[第十二章](ch12_model_data_lifecycle.md)。

各路线的原始出处见[卷内来源表](SOURCE_NOTES.md)。下一章把预测接入行动，关心的是改变动作后环境会怎样响应。
