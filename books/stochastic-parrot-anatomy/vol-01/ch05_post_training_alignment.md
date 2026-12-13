# 第五章 后训练、对齐与模型适配

让模型写一封说明邮件时，可能有好几个答案都通顺。示范可以教会模型使用所需格式，偏好比较则能指出两个合格答案中哪一个更合适。后训练把这两种反馈，以及可由程序核验的结果，变成改变模型行为的目标。

![后训练方法的关系](chapter_05/images/post_training_taxonomy.svg)

![从数据到部署评测的后训练流程](chapter_05/images/post_training_pipeline.svg)

## 5.1 方法地图：数据从哪里来，梯度怎样产生

后训练方法可以按监督信号与采样方式区分：

| 方法 | 训练记录 | 直接优化的量 | 是否需要当前策略在线采样 |
| --- | --- | --- | --- |
| SFT | $(x,y^*)$ | 参考回答的 token likelihood | 否 |
| reward model | $(x,y^+,y^-)$ | 偏好比较 likelihood | 否 |
| PPO-RLHF | prompt、策略轨迹、reward | 由整形奖励估计优势的裁剪代理目标 | 是 |
| DPO | $(x,y^+,y^-)$ 与参考策略 | 由隐式奖励差给出的偏好负对数似然 | 否 |
| 可验证 RL / GRPO 类方法 | prompt、多条策略轨迹、验证 reward | 组内相对优势下的策略目标 | 通常是 |
| 蒸馏 | 教师分布、回答或轨迹 | 教师行为的拟合损失 | 视数据生成而定 |

“在线”是指训练过程中用正在更新或其近邻版本的策略生成新轨迹，不等于互联网在线服务。离线偏好优化可以更简单、可复现，却受固定候选分布限制；在线方法能探索新输出，也更容易进入 reward 或验证器未覆盖的区域。

## 5.2 Supervised Fine-Tuning

### 5.2.1 对话序列化与 loss mask

监督微调（SFT）用示范回答训练模型。先用对话模板（chat template）把一条多轮记录排成词元序列

$$
z=(z_1,\ldots,z_T),
$$

其中包括 system、user、assistant、工具结果、角色边界和停止 token。定义 $m_t=1$ 表示位置 $t$ 的目标 token 参与训练，并假设 $\sum_t m_t>0$，则

$$
\mathcal L_{\mathrm{SFT}}(z)
=-
\frac{1}{\sum_{t=1}^{T}m_t}
\sum_{t=1}^{T}m_t
\log p_\theta(z_t\mid z_{<t}).
$$

常见做法只令 assistant 回答区域的 $m_t=1$，但也可以训练工具调用、system 模板或用户 token。选择会改变模型学到的条件分布。attention mask 决定用于预测 $z_t$ 的状态可以读取哪些前缀。loss mask 决定该预测是否计入损失。

若 batch 内先对每条样本求平均再对样本平均，短回答与长回答权重相同；若先汇总全部有效 token 再归一化，每个 token 权重相同。两种目标都合理，但并不等价。数据配方必须声明归一化单位、样本权重和截断方式。

### 5.2.2 SFT 能教什么

SFT 同时教给模型任务内容、角色边界、格式、语气、停止方式和工具调用语法。高质量答案不只是“最终结论正确”：序列化中的隐藏模板、空白、结束标志和错误处理都会被拟合。

SFT 的支持集仍有限。训练集中从未出现的组合任务，不会因“指令微调”这个名称自动解决；同一答案被大量复制也会提高特定文风和模板的经验权重。

## 5.3 偏好数据与 Reward Model

### 5.3.1 谁在比较回答

对同一条件 $x$，偏好记录给出候选 $y^+$ 与 $y^-$，表示前者按声明的 rubric 更可取。偏好可来自人工比较、规则、模型裁判、可执行测试或它们的组合。

如果比较规则偏好语气坚定的答复，错误事实也可能获得较高分。训练记录应留得下候选从哪里来、按哪一版评分规则评审，以及评审者是否意见不一。

### 5.3.2 Bradley-Terry reward model

给定提示 $x$ 和两个候选 $y_1,y_2$，一种常见假设是用两个标量 reward 的差表示偏好概率：

$$
P_\phi(y_1\succ y_2\mid x,y_1,y_2)
=\sigma\left(r_\phi(x,y_1)-r_\phi(x,y_2)\right).
$$

对已观察胜负对的负对数似然为

$$
\mathcal L_{\mathrm{RM}}
=-\mathbb E_{(x,y^+,y^-)}
\log\sigma\left(r_\phi(x,y^+)-r_\phi(x,y^-)\right).
$$

因为损失只含差值，对同一 prompt 加任意常数 $c(x)$，即令

$$
r'_\phi(x,y)=r_\phi(x,y)+c(x),
$$

不会改变偏好概率。所以偏好对无法识别每个 prompt 的奖励零点。对同一 prompt，如果已比较的候选分成多个互不连通的组，且各候选的奖励能独立赋值，那么每组还可以单独加常数。这些组之间的相对排名要靠新增比较或共享模型的额外假设。

reward model 只在候选与标注分布附近经过验证。策略主动寻找高分输出时，可能进入模型外推区域并利用代理漏洞，这就是 reward hacking 的一个来源。

## 5.4 KL 正则化的 RLHF 目标

给定 prompt 分布 $x\sim\mathcal D$、参考策略 $\pi_{\mathrm{ref}}$ 和 reward $r(x,y)$，一种标准的分布级目标是

$$
J(\pi)
=\mathbb E_{x\sim\mathcal D}
\left[
\mathbb E_{y\sim\pi(\cdot\mid x)}r(x,y)
-\beta D_{\mathrm{KL}}
\left(\pi(\cdot\mid x)\|\pi_{\mathrm{ref}}(\cdot\mid x)\right)
\right].
$$

$\beta>0$ 控制偏离参考策略的代价。先固定 $x$，假定完整输出是一组有限候选，参考策略 $\pi_{\mathrm{ref}}(\cdot\mid x)$ 在其上归一化，且支持集内的奖励为有限实数。定义

$$
\pi^*(y\mid x)
=\frac{1}{Z(x)}
\pi_{\mathrm{ref}}(y\mid x)
\exp\left(\frac{r(x,y)}{\beta}\right),
$$

$$
Z(x)=\sum_y\pi_{\mathrm{ref}}(y\mid x)
\exp\left(\frac{r(x,y)}{\beta}\right).
$$

若 $\pi_{\mathrm{ref}}(y\mid x)=0$，给该 $y$ 正概率会使 KL 发散。对参考支持集内任一策略，令 $J_x(\pi)$ 为固定 $x$ 时的目标。代入 $\log \pi^*(y\mid x)=\log \pi_{\mathrm{ref}}(y\mid x)+r(x,y)/\beta-\log Z(x)$，得到

$$
J_x(\pi)=\beta\log Z(x)
-\beta D_{\mathrm{KL}}\bigl(\pi(\cdot\mid x)\|\pi^*(\cdot\mid x)\bigr).
$$

由 KL 的非负性及其等号条件，$\pi^*$ 是在该支持集上的唯一最优分布。可数无限候选的情形还要检查 $Z(x)$ 有限且有关期望存在。实际神经网络共用参数，也未必能对每个 $x$ 实现这个分布。

采样实现常把完整输出的整形 reward 写为

$$
\widetilde r(x,y)
=r(x,y)-\beta
\log\frac{\pi(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)},
$$

因为对 $y\sim\pi$ 取期望会恢复 KL 项。对自回归策略，序列 log-ratio 又等于各 token log-ratio 之和。参考策略 $\pi_{\mathrm{ref}}$ 是正则化锚点，不等于稍后用于重要性采样的旧策略 $\pi_{\mathrm{old}}$。

![奖励提升与参考策略约束之间的权衡](chapter_05/images/kl_anchor_tradeoff.png)

## 5.5 PPO 在语言模型后训练中的位置

把状态写成 $s_t=(x,y_{<t})$，动作写成下一个 token $a_t=y_t$。用旧策略 $\pi_{\mathrm{old}}$ 采样轨迹后，定义概率比

$$
\rho_t(\theta)
=\frac{\pi_\theta(a_t\mid s_t)}
{\pi_{\mathrm{old}}(a_t\mid s_t)}.
$$

PPO 的 clipped surrogate 最大化目标为

$$
J_{\mathrm{clip}}(\theta)
=\mathbb E_t\left[
\min\left(
\rho_t(\theta)\widehat A_t,
\operatorname{clip}(\rho_t(\theta),1-\epsilon,1+\epsilon)
\widehat A_t
\right)
\right].
$$

$\widehat A_t$ 由奖励与价值估计得到。优势为正时，把 $\rho_t$ 提高到 $1+\epsilon$ 以上，裁剪后的单项已经不再增长。优势为负时，把 $\rho_t$ 降到 $1-\epsilon$ 以下，也无法继续提高该项。这个操作作用在目标上，实际策略的概率比仍可越过两条界线。

在 RLHF 中，PPO 负责用已有的奖励和轨迹更新策略。逐步推导见[强化学习与 PPO 附录](../appendices/learning-notes/a.11_rl_and_ppo.md)。出处见 [PPO 论文](SOURCE_NOTES.md#user-content-ref-schulman-ppo-2017)与 [InstructGPT 论文](SOURCE_NOTES.md#user-content-ref-ouyang-2022)。

## 5.6 DPO：从正则化最优策略到分类损失

从第 5.4 节的闭式最优策略可以反解 reward：

$$
r(x,y)
=\beta\log\frac{\pi^*(y\mid x)}
{\pi_{\mathrm{ref}}(y\mid x)}
+\beta\log Z(x).
$$

在参考策略对两个候选都给出正概率时，把该式代入 Bradley-Terry 模型，同一 prompt 的 $\beta\log Z(x)$ 在胜负差中抵消。标准 DPO 用待训练的 $\pi_\theta$ 参数化相同的概率比，并要求比较对上的对数概率可定义。

$$
\Delta_\theta(x,y^+,y^-)
=\beta\left[
\log\frac{\pi_\theta(y^+\mid x)}
{\pi_{\mathrm{ref}}(y^+\mid x)}
-
\log\frac{\pi_\theta(y^-\mid x)}
{\pi_{\mathrm{ref}}(y^-\mid x)}
\right],
$$

$$
\mathcal L_{\mathrm{DPO}}
=-\mathbb E\log\sigma(\Delta_\theta).
$$

DPO 因而可以直接用偏好对训练策略，不必先拟合显式 reward model，也不需要在这一步在线 rollout 或训练 critic。这个推导依赖 KL 正则化最优策略与 Bradley-Terry 偏好假设；它不是“任意偏好数据上都等价于任意 RLHF 实现”的结论。

固定同一条提示，取 $\beta=1$。参考策略给 $(y^+,y^-)$ 的概率为 $(0.8,0.2)$，当前策略给 $(0.6,0.4)$。当前策略仍给胜方更高的生成概率，但它把胜负概率比从 $4$ 降到了 $1.5$。因此 $\Delta_\theta=\log(3/8)$，Bradley–Terry 偏好模型给这次观测赋予的概率为 $\sigma(\Delta_\theta)=3/11$，这一对的损失为 $\log(11/3)$。直接相除可核对评分使用的是两份策略的概率比。

序列 log probability 是 token log probability 之和：

$$
\log\pi_\theta(y\mid x)
=\sum_{t=1}^{|y|}\log\pi_\theta(y_t\mid x,y_{<t}).
$$

长度因此进入目标。把总和改成长度平均可以改变长度偏置，却也改变标准 DPO 所对应的隐式 reward。偏好候选的长度分布、截断与结束 token 必须共同检查。DPO 来源见 [Rafailov et al., 2023](SOURCE_NOTES.md#user-content-ref-rafailov-dpo-2023)。

一次更新可以提高胜方相对于败方的概率比，同时降低两条回答的绝对概率。例如，第三个候选涨分更多，就可能分走一部分概率。模型工程 Wiki 用两种参数化算出同一个偏好损失，比较更新后的概率各落到哪里。[DPO 的三候选算例](https://glenzli.com/books/ai-stuffs/posttraining-deep/#dpo-likelihood)

## 5.7 采样、筛选与在线数据闭环

### 5.7.1 Best-of-$N$ 与 rejection sampling

给定 prompt，独立抽取 $N\ge1$ 个候选并选择奖励最大的那个。遇到平分还需约定选择规则。

$$
i^*\in\arg\max_{1\le i\le N}r(x,y_i),
\qquad y^*=y_{i^*},
\qquad y_1,\ldots,y_N\overset{\mathrm{iid}}{\sim}\pi(\cdot\mid x).
$$

保留已有候选再多抽一个，观察到的最大分数只会持平或升高，所以在期望存在时，期望最大分数随 $N$ 不减。最终输出通常会偏向高分候选。生成的候选词元总数随抽样数增加，墙钟时间还取决于批处理和前缀复用。如果把获胜回答回灌 SFT，选择器的偏好也会进入训练数据。

Best-of-$N$ 固定候选数再排名。另一种筛选是逐个候选做接受判定。若从 $\pi(\cdot\mid x)$ 独立提出候选，并以 $a(x,y)$ 接受 $y$，那么在平均接受率为正时，第一个被接受的候选服从与 $\pi(y\mid x)a(x,y)$ 成比例的分布。要用拒绝采样恢复某个指定目标分布，必须按该目标分布与提议分布的比值选择接受率并满足包络条件。按分数筛选本身只定义了筛选后的分布。

### 5.7.2 在线与离线的分布差异

离线偏好集中的候选来自某个行为策略 $\mu$。训练后的 $\pi_\theta$ 若远离 $\mu$，数据不再覆盖它常生成的失败。在线循环可以用新策略补充候选，但 reward model、规则和人工审核也必须跟随扩展；仅“重新采样”不能自动修复监督信号的盲区。

## 5.8 可验证奖励、GRPO 与推理强化

数学、代码和形式任务可以用最终答案、单元测试或证明检查器提供反馈。以每个回答只有一个结果奖励的变体为例，对同一 prompt $x$ 从旧策略抽取 $G\ge2$ 个非空回答 $y_1,\ldots,y_G$，得到有限实数奖励 $r_i$。一种带分母稳定项的组内标准化优势写为

$$
\widehat A_i
=\frac{r_i-\bar r}
{\sqrt{G^{-1}\sum_{j=1}^{G}(r_j-\bar r)^2}+\varepsilon_{\mathrm{std}}},
\qquad
\bar r=\frac1G\sum_{j=1}^{G}r_j,
\qquad \varepsilon_{\mathrm{std}}>0.
$$

GRPO 类目标用组内相对优势替代单独训练的 value critic。一个代表性 clipped 形式是

$$
J_{\mathrm{GRPO}}(\theta)
=\frac1G\sum_{i=1}^{G}\frac1{|y_i|}
\sum_{t=1}^{|y_i|}
\min\left(
\rho_{i,t}\widehat A_i,
\operatorname{clip}(\rho_{i,t},1-\epsilon_{\mathrm{clip}},1+\epsilon_{\mathrm{clip}})
\widehat A_i
\right)
-\beta\mathcal K,
$$

其中 $\rho_{i,t}$ 是新旧策略对同一前缀与词元的概率比，$\epsilon_{\mathrm{clip}}>0$ 是裁剪宽度，$\mathcal K$ 表示对参考策略的 KL 估计。结果监督把同一 $\widehat A_i$ 用于回答内的各词元。DeepSeekMath 还给出了过程监督变体，其优势随回答中所处位置而变。应同时说明所用的标准差、KL 估计和词元归一化。

减去组均值严格消除奖励的加性平移。若 $\varepsilon_{\mathrm{std}}=0$ 且标准差非零，正比例缩放也不改变 $\widehat A_i$。存在稳定项时，缩放前后的标准差都远大于它才可近似忽略这一影响。一组奖励全同，例如某道题的候选全错，组内优势项为零。若目标还保留 KL 项，该组仍可能产生正则化梯度。

可验证 reward 通常只证明测试通过，不证明推理文本忠实反映内部因果过程。模型可能利用测试缺口、浮点容差、环境状态或答案泄漏。隐藏测试、沙箱、过程检查与对抗样本分别覆盖不同风险。来源见 [Shao et al., 2024](SOURCE_NOTES.md#user-content-ref-shao-deepseekmath-2024) 与 [DeepSeek-AI, 2025](SOURCE_NOTES.md#user-content-ref-deepseek-r1-2025)。

## 5.9 拒答与安全后训练

在评测里，可以成对使用含相同词汇但目的不同的请求。一个明确要求执行危险操作，另一个只询问防护办法。分别记录危险请求的拒绝率与可答请求的完成率，才能看出系统是否一概拒绝。工具调用还要核对运行时实际允许了哪些动作，见[第十一章](ch11_agents_tools_systems.md)。

## 5.10 后训练数据工程

继续预训练可以让模型多读某领域的材料。若希望它按固定接口输出该领域的结论，可以用保留角色和格式的问答案例做监督微调。两种数据可先后使用，也可在训练配方中混合。

合成答案应保留来自哪个教师、经哪种验证、是否有人工修订。若学生在某类问题上反复复用教师的错误，这些记录能帮助找出错误是从生成、筛选还是修订进入数据的。

## 5.11 蒸馏

设教师与学生在同一词元表、同一前缀 $c_t$ 上，以温度 $T>0$ 计算词元分布 $p_{\mathrm{teach},T}$ 与 $p_{\mathrm{stud},T}$。logit 蒸馏的一项常写为

$$
\mathcal L_{\mathrm{KD}}
=T^2\sum_t
D_{\mathrm{KL}}
\left(p_{\mathrm{teach},T}(\cdot\mid c_t)
\|p_{\mathrm{stud},T}(\cdot\mid c_t)\right).
$$

固定教师时，乘上 $T^2$ 的单位置损失对学生第 $j$ 个 logit 的导数是 $T(p_{\mathrm{stud},T}(j\mid c_t)-p_{\mathrm{teach},T}(j\mid c_t))$。固定两边的 logits 取高温时，括号内的概率差是 $O(T^{-1})$。这个系数补偿了高温下梯度额外缩小的量级，实际配方还可以加入真实标签上的交叉熵。若已知的教师输出只有文本，可以用教师样本或轨迹训练学生。教师与学生使用不同词元化时，直接逐词元算上述 KL 还需要定义共同的事件空间。参见 [Hinton et al., 2015](SOURCE_NOTES.md#user-content-ref-hinton-distillation-2015)。

学生获得的是蒸馏数据中可学习的教师行为，不是教师权重或完整内部机制。能力受学生架构、容量、tokenizer、采样分布和选择器限制。

## 5.12 LoRA、QLoRA 与参数高效适配

对冻结权重 $W_0\in\mathbb R^{d_{out}\times d_{in}}$，LoRA 把更新限制为

$$
W'=W_0+\Delta W,
\qquad
\Delta W=\frac{\alpha}{r}BA,
$$

其中

$$
A\in\mathbb R^{r\times d_{in}},
\qquad
B\in\mathbb R^{d_{out}\times r},
\qquad
r\ll\min(d_{in},d_{out}).
$$

该层训练参数量是

$$
r(d_{in}+d_{out}),
$$

而完整矩阵有 $d_{in}d_{out}$ 个参数。原始 LoRA 用随机矩阵初始化 $A$，把 $B$ 初始化为零，因此起步时 $\Delta W=0$，损失梯度仍能先更新 $B$。若将两个因子都置零，对这两个因子的初始损失梯度都会消失。$\alpha/r$ 控制更新尺度。目标矩阵选在哪里，也会决定这次适配能改变什么。

QLoRA 冻结以 4 位存储的底模权重，计算时按需反量化。梯度穿过冻结的底模运算传到 LoRA 模块，优化器只为可训练参数维护状态和执行更新。这节省训练显存。合并 adapter 后若要重新量化，仍需检验合并后的误差。

来源见 [Hu et al., 2021](SOURCE_NOTES.md#user-content-ref-hu-lora-2021) 与 [Dettmers et al., 2023](SOURCE_NOTES.md#user-content-ref-dettmers-qlora-2023)。

![LoRA 的低秩更新结构](chapter_05/images/lora_diagram.png)

![LoRA 秩与适配效果的示意关系](chapter_05/images/lora_rank_tradeoff.png)

## 5.13 模型合并

若多个微调模型来自同一底模，最简单的 task-vector 组合为

$$
W_{\mathrm{merge}}
=W_0+\sum_k\alpha_k(W_k-W_0).
$$

权重形状相同只是可执行条件，不是功能兼容保证。不同微调轨迹可能在同一参数方向上产生冲突；adapter 的秩、缩放和目标模块也可能不同。合并后必须重新评价，不能把各子模型分数直接相加。

![开放模型、适配器与派生工件的关系](chapter_05/images/open_model_ecosystem.svg)

## 5.14 后训练怎样评价

评测首先固定模型工件、chat template、system prompt、解码参数、工具版本和最大长度。否则比较的可能是两套服务配置，而非两种后训练方法。

让两个版本回答同一批问题，隐去模型名称，并随机交换回答在评审界面中的左右位置。若把每题的输、平、赢记为 $w_i\in\{0,\tfrac12,1\}$，则平局计半分的平均得分为

$$
\widehat s=\frac1n\sum_{i=1}^{n}w_i.
$$

这个得分需与只统计获胜的比例分开解释。一题有多位标注者时，先说明怎样汇总题内分数。若题目是独立采样的，可按题目重采样计算区间。评测时还可以针对已有任务查看回归，并用有客观答案的样本核对裁判是否只偏好更长的答复。

同一批题可以用来比较后训练怎样改变了回答。把模型接入服务后，还要看用户等多久才能看到第一个词元，以及已开始的回答能以什么速度继续送达。

主要来源包括 InstructGPT、PPO、DPO、DeepSeekMath、GRPO、Constitutional AI、蒸馏、LoRA 与 QLoRA，统一登记在[卷内来源表](SOURCE_NOTES.md)。
