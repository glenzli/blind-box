# 附录 A.11 策略梯度、PPO 与 DPO

卷一第五章介绍了后训练流程。这里从一次生成得到的回报出发，推导各步动作概率怎样进入策略梯度。PPO 用已采样的轨迹构造更新目标，DPO 则从回答对的偏好观测构造似然。

## A.11.1 自回归生成作为有限时域决策过程

对于提示 $x$，令状态

$$
s_t=(x,y_{<t}),
$$

动作 $a_t=y_t$ 是下一个 token，策略为

$$
\pi_\theta(a_t\mid s_t).
$$

决策步编号从 $0$ 到 $T-1$。每选一个 token，状态就追加它，直到生成 EOS 或达到任务长度上限。提前终止的轨迹可用固定动作、零奖励的吸收状态补齐。以下先把回报视为与策略参数无关的轨迹函数。若直接微分包含当前策略的训练目标，还须核对回报本身的导数。

轨迹概率可分解为

$$
p_\theta(\tau)
=p(x)\prod_{t=0}^{T-1}
\pi_\theta(a_t\mid s_t)
p(s_{t+1}\mid s_t,a_t).
\tag{A.11.1}
$$

只有策略因子依赖 $\theta$。

## A.11.2 Likelihood-ratio 策略梯度

令总回报为 $R(\tau)$，目标

$$
J(\theta)=\mathbb E_{\tau\sim p_\theta}[R(\tau)].
$$

假定轨迹概率的支持在求导点附近固定，支持内的策略因子正且可微，并允许逐项微分。用 $\nabla_\theta p_\theta=p_\theta\nabla_\theta\log p_\theta$ 展开即得

$$
\begin{aligned}
\nabla_\theta J(\theta)
&=\mathbb E_{\tau\sim p_\theta}
[R(\tau)\nabla_\theta\log p_\theta(\tau)]\\
&=\mathbb E
\left[
R(\tau)\sum_t
\nabla_\theta\log\pi_\theta(a_t\mid s_t)
\right].
\end{aligned}
\tag{A.11.2}
$$

若逐步 reward 为 $r_t$、折扣因子为 $\gamma\in[0,1]$，并且

$$
R(\tau)=\sum_{k=0}^{T-1}\gamma^kr_k,
$$

定义从 $t$ 开始、重新以零次幂计数的 return

$$
G_t=\sum_{k=t}^{T-1}\gamma^{k-t}r_k.
$$

给定抽取 $a_t$ 之前的历史，以当前策略取期望时 $\nabla_\theta\log\pi_\theta(a_t\mid s_t)$ 的均值为零。因此已取得的奖励乘这个对数梯度后，在期望中消失。留下从第 $t$ 步开始的回报，而原目标中的折扣仍从第零步计数。

$$
\nabla_\theta J(\theta)
=\mathbb E\left[
\sum_{t=0}^{T-1}\gamma^tG_t
\nabla_\theta\log\pi_\theta(a_t\mid s_t)
\right].
$$

当 $\gamma=1$ 时，各步外面的因子都等于一。采用折扣占用分布时，时间权重已经进入状态的采样测度。若直接对时间步等权平均，应先核对实现所估计的目标。

对任意只依赖状态、在 actor 求导时视为 stop-gradient 的 baseline $b(s_t)$，

$$
\mathbb E_{a_t\sim\pi_\theta}
[b(s_t)\nabla_\theta\log\pi_\theta(a_t\mid s_t)]
=b(s_t)\nabla_\theta\sum_a\pi_\theta(a\mid s_t)=0.
$$

所以可以从 $G_t$ 中减去 $b(s_t)$，梯度估计量的期望保持不变。令 $Q^\pi(s_t,a_t)=\mathbb E[G_t\mid s_t,a_t]$，常用的状态基线和相应优势为

$$
V^\pi(s_t)=\mathbb E[G_t\mid s_t],
\qquad
A^\pi(s_t,a_t)=Q^\pi(s_t,a_t)-V^\pi(s_t).
$$

若只优化当前一项的条件方差，须按对数梯度的范数加权。设 $z_t=\nabla_\theta\log\pi_\theta(a_t\mid s_t)$，相应二阶矩有限，且 $\mathbb E[\|z_t\|^2\mid s_t]>0$。将 $\mathbb E[\|z_t\|^2(G_t-b)^2\mid s_t]$ 当作 $b$ 的二次式求最小值，可得

$$
b^*(s_t)
=\frac{\mathbb E[G_t\|z_t\|^2\mid s_t]}
{\mathbb E[\|z_t\|^2\mid s_t]}.
$$

若条件下 $z_t$ 几乎处处为零，该步贡献为零，任何基线都一样。上式只优化当前项的条件方差，整条轨迹的方差还受各步协方差影响。

## A.11.3 Value critic 与 GAE

令 critic 为 $V_\phi(s)$，TD residual 为

$$
\delta_t
=r_t+\gamma V_\phi(s_{t+1})-V_\phi(s_t),
\tag{A.11.3}
$$

若走到任务终点，终止状态和补齐用的吸收状态都令 $V_\phi=0$。若 $T$ 只是采样窗口的边界，且任务仍可继续，则保留 $V_\phi(s_T)$，用它估计未采样的后续回报。广义优势估计（GAE）的截断形式为

$$
\widehat A_t^{\mathrm{GAE}(\gamma,\lambda)}
=\sum_{l=0}^{T-t-1}(\gamma\lambda)^l\delta_{t+l},
\qquad \lambda\in[0,1].
\tag{A.11.4}
$$

$\lambda=0$ 只保留当步的 TD 残差。$\lambda=1$ 时，相邻状态的价值项相消，留下

$$
\widehat A_t^{\mathrm{GAE}(\gamma,1)}
=\sum_{k=t}^{T-1}\gamma^{k-t}r_k
+\gamma^{T-t}V_\phi(s_T)-V_\phi(s_t).
$$

走到真正终点时，右边是完整的样本回报减去基线。仅走到采样边界时，仍含窗口末端的价值估计。中间的 $\lambda$ 如何影响误差与方差，取决于价值估计的误差和采样轨迹。

取两步的采样窗口，奖励为 $(1,2)$，$\gamma=1/2$，critic 对 $s_0,s_1,s_2$ 的估值分别为 $(1/2,1,4)$。若任务过了窗口还能继续，则两个 TD 残差是 $1$ 和 $3$，$\lambda=0$ 时 $\widehat A_0=1$，$\lambda=1$ 时 $\widehat A_0=1+\tfrac12\cdot3=2.5$。若 $s_2$ 是真正终点，最后一步用 $V_\phi(s_2)=0$，第二个残差变成 $1$，$\lambda=1$ 的估计也变为 $1.5$。两次估计相差的一分正是窗口末端项 $\gamma^2\cdot4$。

## A.11.4 PPO clipped surrogate

用冻结的旧策略 $\pi_{\mathrm{old}}$ 采样轨迹，取 $0<\epsilon<1$，并在这些样本上定义

$$
\rho_t(\theta)
=\frac{\pi_\theta(a_t\mid s_t)}
{\pi_{\mathrm{old}}(a_t\mid s_t)}.
\tag{A.11.5}
$$

分母应取旧策略实际抽到该动作的概率。若生成时用了温度变换或截断，要说明旧策略所指的分布。该比率在已采到且分母为正的动作上有定义，旧策略支持外的动作仍无法用这批轨迹估计。PPO 的裁剪目标为

$$
L^{\mathrm{clip}}(\theta)
=\mathbb E_t\left[
\min\left(
\rho_t(\theta)\widehat A_t,
\operatorname{clip}(\rho_t(\theta),1-\epsilon,1+\epsilon)
\widehat A_t
\right)
\right].
\tag{A.11.6}
$$

取 $\epsilon=0.2$。当优势为 $2$ 时，把比率再往 $1.2$ 以上提高，单项仍为 $2.4$。当优势为 $-2$ 时，把比率再往 $0.8$ 以下降低，单项仍为 $-1.6$。裁剪只抹平各自方向的额外收益。期望用旧策略轨迹估计，优势在这次更新中固定。共享参数的改变可以使实际比率越过区间，KL 也须另外测量。

一种常见联合最大化目标为

$$
L^{\mathrm{clip}}
-c_v\mathbb E_t[(V_\phi(s_t)-\widehat V_t)^2]
+c_H\mathbb E_t[H(\pi_\theta(\cdot\mid s_t))],
\tag{A.11.7}
$$

其中 $\widehat V_t$ 是训练 critic 的回归目标，$c_v,c_H\ge0$ 为相应权重。真实改进还取决于采样、优化步和更新后策略的表现。

## A.11.5 参考策略与旧策略不是同一个对象

$\pi_{\mathrm{old}}$ 是产生当前 rollout 的行为策略，用在 (A.11.5) 的重要性比率中；每轮通常更新。

$\pi_{\mathrm{ref}}$ 是 RLHF 目标中的正则化锚点，常在一段训练中冻结。分布级目标写作

$$
J(\pi)
=\mathbb E_{x\sim\mathcal D}
\left[
\mathbb E_{y\sim\pi(\cdot\mid x)}r(x,y)
-\beta D_{\mathrm{KL}}
(\pi(\cdot\mid x)\|\pi_{\mathrm{ref}}(\cdot\mid x))
\right].
\tag{A.11.8}
$$

二者有时初始化为同一 checkpoint，但承担的数学角色不同。

## A.11.6 KL 正则化最优策略

固定 $x$，记 $q_y=\pi_{\mathrm{ref}}(y\mid x)$。设输出空间有限，奖励 $r_y=r(x,y)$ 有限。以下求和限制在 $q_y>0$ 的输出上，$\Delta$ 是其上的概率单纯形，$\pi_y=0$ 的项按连续极限取零。考虑

$$
\max_{\pi\in\Delta}
\sum_y\pi_yr_y
-\beta\sum_y\pi_y\log\frac{\pi_y}{q_y},
\qquad \beta>0.
\tag{A.11.9}
$$

对参考概率以 $e^{r_y/\beta}$ 重加权再归一化，得到候选解

$$
\boxed{
\pi^*(y\mid x)
=\frac{1}{Z(x)}
\pi_{\mathrm{ref}}(y\mid x)
\exp\left(\frac{r(x,y)}{\beta}\right)}
\tag{A.11.10}
$$

$$
Z(x)=\sum_y\pi_{\mathrm{ref}}(y\mid x)e^{r(x,y)/\beta}.
$$

把上式代回 KL 的定义，(A.11.9) 在任何 $\pi\in\Delta$ 处的目标值都是 $\beta\log Z(x)-\beta D_{\mathrm{KL}}(\pi\Vert\pi^*)$。因此 $\pi^*$ 是唯一最优解，证明也覆盖单纯形的边界。若参考策略对某输出的概率为零，给它正质量会使 $D_{\mathrm{KL}}(\pi\Vert\pi_{\mathrm{ref}})$ 为无穷大。

## A.11.7 从 Bradley--Terry 到 DPO

给定同一提示和两个待比较回答，设评审偏好的条件概率满足 Bradley--Terry 模型。令 $\sigma(z)=(1+e^{-z})^{-1}$，则

$$
P(y_1\succ y_2\mid x,y_1,y_2)
=\sigma(r(x,y_1)-r(x,y_2)).
\tag{A.11.11}
$$

由 (A.11.10) 反解

$$
r(x,y)
=\beta\log\frac{\pi^*(y\mid x)}
{\pi_{\mathrm{ref}}(y\mid x)}
+\beta\log Z(x).
$$

同一 $x$ 的 $\log Z(x)$ 在 reward 差中抵消。用待训练策略 $\pi_\theta$ 参数化 $\pi^*$，定义

$$
\Delta_\theta
=\beta\left[
\log\frac{\pi_\theta(y^+\mid x)}
{\pi_{\mathrm{ref}}(y^+\mid x)}
-
\log\frac{\pi_\theta(y^-\mid x)}
{\pi_{\mathrm{ref}}(y^-\mid x)}
\right].
\tag{A.11.12}
$$

将每个观测中获胜与落败的回答依次记为 $y^+$、$y^-$，并假定两种策略均给观测到的回答正概率。对偏好数据分布取期望，可得负对数似然

$$
\boxed{
L_{\mathrm{DPO}}(\theta)
=-\mathbb E_{(x,y^+,y^-)}
[\log\sigma(\Delta_\theta)].}
\tag{A.11.13}
$$

自回归序列概率必须包含全部被建模 token：

$$
\log\pi_\theta(y\mid x)
=\sum_{t=1}^{|y|}
\log\pi_\theta(y_t\mid x,y_{<t}).
\tag{A.11.14}
$$

若 $y$ 定义为以 EOS 终止的完整回答，计分须包括 EOS。若截断、屏蔽结束位置或改为 token 平均，代入的是不同的序列分数。偏好观测也有覆盖边界。假如四个回答只比较了第一与第二、第三与第四，观测只能约束两组各自的奖励差。给同一组的两个奖励同时加一个常数，观测概率不变，组与组之间的相对权重却可能改变。

## A.11.8 来源

- Williams, [*Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning*](https://doi.org/10.1007/BF00992696), 1992。
- Schulman et al., [*High-Dimensional Continuous Control Using Generalized Advantage Estimation*](https://arxiv.org/abs/1506.02438), 2016。
- Schulman et al., [*Proximal Policy Optimization Algorithms*](https://arxiv.org/abs/1707.06347), 2017。
- Ouyang et al., [*Training Language Models to Follow Instructions with Human Feedback*](https://arxiv.org/abs/2203.02155), 2022。
- Rafailov et al., [*Direct Preference Optimization: Your Language Model Is Secretly a Reward Model*](https://arxiv.org/abs/2305.18290), 2023。
