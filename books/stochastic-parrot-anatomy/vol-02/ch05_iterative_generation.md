# 第五章 自回归、扩散与 Flow 的可执行差异

同一个去噪网络可以从时刻 999 直接跳到 749，也可以沿相邻时刻逐步去噪。两条执行轨迹不同，重放时要知道选择了哪条日程，以及每步如何更新状态。训练方法见[卷一第八章](../vol-01/ch08_generative_media_diffusion_flow.md)。

## 5.1 共同执行接口

给定初始状态 $s_0$ 和条件 $c$，若一次更新只需一次网络评估，第 $k$ 步可写成

$$
u_k=f_\theta(s_k,k,c),
\qquad
s_{k+1}=F(s_k,u_k,k,\xi_k),
$$

其中 $s_k$ 是当前状态，$u_k$ 是网络输出，$F$ 是模型之外或与模型共同定义的更新规则，$\xi_k$ 是可选随机输入。多阶段求解器的同一次更新还可以在中间状态重新评估网络，见第 5.6 节。

完整轨迹还应记录采用的终止条件和最终解码工件。

## 5.2 左到右自回归

[第四章](ch04_decode_loop_streaming.md)的一次更新从 logits 选择 token，追加到既定前缀。只有选定 token，下一次模型调用的输入才确定。编码器—解码器模型也可以采用这条路径。编码器的输出是固定条件，解码器缓存随生成序列增长。若要计算一条以 EOS 结束的输出概率，还需计入实际解码策略下最后选中 EOS 的一步。

## 5.3 连续扩散的状态与更新

沿用[卷一的前向加噪日程](../vol-01/ch08_generative_media_diffusion_flow.md#85-diffusion-的前向破坏与反向生成)。对 $t=1,\ldots,T$，置 $\alpha_t=1-\beta_t$、$\bar\alpha_0=1$、$\bar\alpha_t=\prod_{r=1}^t\alpha_r$，其中 $0<\beta_t<1$。生成从先验 $x_T\sim\mathcal N(0,I)$ 开始。若网络输出噪声预测 $\epsilon_\theta(x_t,t,c)$，一种 DDPM 形式的逆更新是

$$
x_{t-1}=
\frac{1}{\sqrt{\alpha_t}}
\left(
x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}
\epsilon_\theta(x_t,t,c)
\right)
+\sigma_t\xi_t,
$$

其中 $\xi_t\sim\mathcal N(0,I)$，最后一步常令噪声项为零；$\sigma_t$ 由具体 sampler 决定。公式只在网络参数化、时间索引与方差约定一致时可用，不能从一种 scheduler 复制到另一种而不核对定义。

执行状态是整块张量：

```text
s_t = (x_t, timestep_index, scheduler_state, rng_state)
```

一次网络调用通常输出与 $x_t$ 同形的预测，一次更新作用于所有空间位置。中间状态可以整体预览，却不是不可变前缀。DDPM 与 DDIM 的原始来源见[资料源](SOURCES.md#连续扩散潜变量与引导)。

## 5.4 DDIM：同一网络，不同执行路径

先由噪声预测恢复干净样本估计：

$$
\widehat x_0=
\frac{x_t-\sqrt{1-\bar\alpha_t}\,\epsilon_\theta(x_t,t,c)}
{\sqrt{\bar\alpha_t}}.
$$

实际 sampler 可沿任意严格递减日程 $T=t_0>t_1>\cdots>t_N=0$ 跳步。若当前时刻为 $t$、日程中的下一时刻为 $s<t$，DDIM 类更新写为

$$
x_s=
\sqrt{\bar\alpha_s}\widehat x_0
+\sqrt{1-\bar\alpha_s-\sigma_{t\to s}^2}\,
\epsilon_\theta(x_t,t,c)
+\sigma_{t\to s}\xi_t,
\qquad
0\le \sigma_{t\to s}^2\le 1-\bar\alpha_s.
$$

约束保证第二个平方根有定义，$\xi_t\sim\mathcal N(0,I)$。若到达 $s=0$，由 $\bar\alpha_0=1$ 可知 $\sigma_{t\to0}=0$，更新直接返回 $\widehat x_0$。相邻 DDIM 对应 $s=t-1$。若从 $999$ 跳到 $749$，就使用 $\bar\alpha_{749}$。当所有 $\sigma_{t\to s}=0$ 时，固定初始噪声与数值实现便固定了更新路径，初态仍由随机源生成。

可用[第七章的二维算例](ch07_end_to_end_traces.md#78-轨迹二的二维数值内核)核对跳步更新与终点条件。

## 5.5 潜空间扩散与条件引导

文本先经编码形成条件，随机源初始化潜变量 $z_T$。每一步在 $t$ 预测，用 scheduler 更新到日程中的下一时刻 $s$。若使用[卷一的 classifier-free guidance 约定](../vol-01/ch08_generative_media_diffusion_flow.md#87-条件与-guidance)，可把条件和基线沿 batch 维拼接，一次调用得到两份预测。配置负面提示时，基线项改用该提示的条件。

终点潜变量按约定缩放后送入 VAE，再经过像素后处理及文件编码。可分别比较潜变量、像素和文件字节。两份条件的 batch 次序和逐步形状见[第七章的图像轨迹](ch07_end_to_end_traces.md#77-轨迹二条件去噪与像素)。

单步引导的公式给出了当前时刻的组合预测。要知道整条路径最后生成什么分布，还得沿实际日程求解。模型工程 Wiki 的高斯例可以比较两种运算顺序，并直接积分一次反向 ODE。[CFG 的逐时方差与采样终点](https://glenzli.com/books/ai-stuffs/generation-mechanisms/#diffusion-guidance)

## 5.6 Flow 与 ODE 积分

Flow 模型学习随时间变化的向量场：

$$
\frac{dx}{dt}=v_\theta(x,t,c).
$$

模型评估返回局部速度，数值求解器决定离散轨迹。显式 Euler 步为

$$
x_{k+1}=x_k+h_kv_\theta(x_k,t_k,c).
$$

Heun 步需要两次网络评估：

$$
k_1=v_\theta(x_k,t_k,c),
$$

$$
\widetilde x=x_k+h_kk_1,
\qquad
k_2=v_\theta(\widetilde x,t_k+h_k,c),
$$

$$
x_{k+1}=x_k+\frac{h_k}{2}(k_1+k_2).
$$

应分别记录求解器更新次数和 NFE（number of function evaluations）。这里的 NFE 指向量场评估次数，Euler 每步一次，上述 Heun 每步两次。采用 classifier-free guidance 的一次场评估可能包含两份条件预测，它们可合批。要比较运行成本，还应记录 batch 大小和实际网络调用次数。

一个可手算的求解器夹具是 $dx/dt=-x$、$x(0)=1$，用四个 $h=0.25$ 的 Euler 步得到

$$
x_4=(1-0.25)^4=0.31640625.
$$

精确解为 $e^{-1}\approx0.367879$。同样的步长下，Heun 每步将状态乘以 $1-h+h^2/2=0.78125$，四步后约为 $0.372529$。两者离散误差不同。Flow Matching 的执行背景见[资料源](SOURCES.md#flow-与数值积分接口)。

## 5.7 离散扩散的 Markov 接口

沿用[卷一的离散转移矩阵](../vol-01/ch08_generative_media_diffusion_flow.md#811-离散状态也可以迭代去噪)。前向过程可在给定上一状态后独立扰动各位置，逆模型仍可读取整个序列。一种实现直接预测上一步的类别。D3PM 的另一种参数化先预测 $x_0$ 的分布，再用该分布给前向联合概率加权，求和后归一化为反向转移概率。

执行状态通常是固定长度的离散张量：

```text
s_t = (token_grid_or_sequence, noise_level, reverse_schedule, rng_state)
```

一次更新可以同时处理多个位置。允许反复修订的采样器还可能改动已填入的 token。即使一个 token 的 ID 保持不变，双向读取的其他位置变动后，它的表示也可能跟着变化。若要避免每轮整段重算，就需要针对这些依赖设计增量算法。

D3PM 的结构化离散转移来源见[资料源](SOURCES.md#离散扩散与掩码修订)。

## 5.8 掩码式并行修订

掩码生成是离散迭代的一个可执行实例，但不应与所有 D3PM 混称。设输出长度 $n$ 已确定，初态全部为 `[MASK]`。第 $k$ 轮：

```text
logits = model(current_tokens, condition, round=k)
proposals = sample token for every masked position
confidence = score each proposal
commit_count = schedule(k, total_rounds, n)
commit highest-confidence positions with deterministic tie-break
optionally remask low-confidence previously filled positions
advance round
```

若只提交且不重掩码，mask 集合满足

$$
M_{k+1}\subseteq M_k.
$$

若允许修订，则须记录每轮哪些位置被重新遮蔽或改写。每轮提交数不能超过当前掩码数，最后交付完整样本时掩码集应为空。置信排序、并列规则、逐位置随机数和提交日程都会改变最终结果。

MaskGIT 是这种并行修订的代表性实例；语言上的掩码扩散仍是快速发展的研究方向，不能仅凭执行并行性断言它已全面替代自回归模型。相关一手来源见[资料源](SOURCES.md#离散扩散与掩码修订)。

## 5.9 四类算法的可计算对照

| 属性 | 自回归 | 连续扩散 | 离散扩散/掩码修订 | Flow/ODE |
|---|---|---|---|---|
| 状态 | 已定 token 前缀 + cache | 整体连续噪声张量 | 整段离散状态 + mask/noise level | 整体连续状态 |
| 一次网络输出 | 下一 token logits | 噪声/样本/score 预测 | 各位置类别预测或逆转移 | 向量场 |
| 更新单位 | 通常追加一个 token | 更新全部连续位置 | 更新/修订多个离散位置 | 数值积分一步 |
| 旧内容可改写 | 通常不可 | 可以 | 可以或逐轮锁定 | 可以 |
| 长度 | 常由 EOS 动态决定 | 张量形状预先确定 | 通常预定或另有长度机制 | 张量形状预先确定 |
| 主要串行轴 | 输出 token | 噪声 timestep | 修订 round | 积分 time |
| 自然 streaming | 强 | 通常是整体预览 | 不稳定草稿或最终结果 | 通常是整体预览 |
| 典型随机入口 | categorical selection | 初始噪声与可选逐步噪声 | 初态扰动与逐位置采样 | 初始基分布；ODE 步可确定 |
| 停止规则 | EOS/stop/长度 | scheduler 结束 | 轮数/无 mask/接受准则 | 积分终点/容差 |

“一步”只有结合该表中的状态与更新单位才有意义。语言输出中写出的 reasoning step 只是 token 内容，不是这里任何数值求解步的直接同义词。

## 5.10 统一伪代码与不变量

```text
state = initialize(condition, rng, algorithm_config)
record initial_state_metadata

while schedule.has_next() and not terminal(state):
    k = schedule.next()
    assert state is valid for k
    state, rng = advance(state, k, condition, evaluate_model, rng, sampler_config)
    record state shape, update metadata, rng counter

assert terminal(state)
output = decode_final_state(state, decoder_artifact)
```

每次推进先核对日程索引、状态形状与网络预测参数化，再记录更新及随机消费。`terminal` 成立后转入最终解码。日程耗尽但未满足终止条件时，应报告对应的执行失败。

## 5.11 可复现记录

**自回归。** 保存模板、分词器、输入 ID、模型快照、处理器顺序、逐步选出的词元、随机源、停止规则和缓存位置。

**连续扩散（含潜空间扩散）。** 保存文本编码器及其输入词元、初始噪声生成算法、潜变量的形状与数据类型、去噪网络与 VAE、预测参数化方式、完整去噪时刻列表、采样器公式与参数、引导配置，以及各步额外噪声所用的随机源。

**离散扩散。** 保存词表、初始扰动或掩码、转移矩阵与噪声日程、输出长度、每轮候选以及随后确认和重新遮蔽的位置、并列规则和逐位置随机源。

**Flow。** 保存从基分布抽出的样本、向量场模型检查点、积分方向、求解器、步长或容差、向量场评估次数（NFE），以及自适应步长下哪些尝试被接受、哪些被拒绝。

若目标是位级重放，还必须固定数值库和硬件路径；若目标是算法级重放，则应声明张量误差与最终输出的比较准则。

## 5.12 失败条件

| 失败 | 所在接口 | 结果 |
|---|---|---|
| 把 $v$-prediction 当作 noise prediction | model output/update | 每步公式系统性错误 |
| scheduler timesteps 顺序反转 | schedule | 逆更新公式及噪声层级错配 |
| CFG 两个 batch 条件顺序交换 | condition combination | 引导方向与基线错配 |
| VAE scaling factor 不匹配 | output decoder | 图像对比度/幅值异常 |
| 掩码日程耗尽时仍有未确认位置 | terminal/progress | 输出包含未解决的 mask |
| adaptive ODE 只记录“20 步” | solver trace | 无法恢复接受/拒绝路径 |
| 把中间扩散预览当稳定前缀 | transport semantics | 客户端错误累加而非替换画面 |
| 比较 steps 而忽略 NFE | cost accounting | 算力比较失真 |
