# 第四章 预训练语言模型：ELMo、BERT、GPT 与 T5

“open a bank account” 和 “sit on the river bank” 里的 `bank` 拼写相同，意思却变了。若把 `bank` 作为一个词表项，静态词向量给它固定的坐标。上下文模型会根据周围词元计算它在当前位置的表示。

同一句话可以用来训练续写，也可以藏掉几个词，让模型从两侧把它们补回来。ELMo、BERT、GPT、T5 和 BART 的差异，可以先从每个预测位置能看到什么、需要恢复什么读起。

<a id="section-4-1"></a><a id="user-content-section-4-1"></a>

## 4.1 预训练问题的统一记号

设 tokenizer 为

$$
T_\tau:\mathcal S\to V^*,
$$

它把原始字符串映射为有限词表 $V$ 上的 token 序列。参数 $\tau$ 包含词表、规范化、预切分、特殊 token 和具体分词规则。神经网络实际接收的是 token ID，不直接接收字符或“词义”。更换 tokenizer 会同时改变序列长度、目标单位、训练成本和概率口径。

一条训练样本通常包含四类对象：

1. 输入 token $\widetilde x$，可能是原文、前缀或受损文本；
2. attention mask $A$，决定各位置可以读取什么；
3. 目标 token $y$；
4. loss mask $m_t\in\{0,1\}$ 或非负权重，决定哪些目标进入损失。

对自回归或 encoder-decoder 目标，假设至少有一个位置满足 $m_t>0$，一条样本的 token-normalized 负对数似然可写为

$$
\mathcal L(\theta)
=-
\frac{1}{\sum_{t=1}^{q}m_t}
\sum_{t=1}^{q}
m_t\log p_\theta(y_t\mid y_{<t},\widetilde x;A).
$$

encoder-only 的遮蔽恢复通过受损输入、可见性和 loss mask 定义监督位置。attention mask 决定前向可从哪些位置读取。loss mask 决定哪些预测计入目标，一个位置的直接损失即使被遮掉，它仍可能通过注意力影响其他位置的预测并收到梯度。

### 4.1.1 交叉熵、nats 与 perplexity

若使用自然对数，平均交叉熵单位为 nat/token，相应 perplexity 是

$$
\operatorname{PPL}=\exp(\mathcal L).
$$

普通二值 loss mask 下，这等于所有有效目标词元逆概率的几何平均。若评测整个语料，应先累加有效词元的负对数概率，再按总数归一化后取指数。需要同时固定预测任务、上下文切分和词元化约定。跨词元化器可在相同文本与边界约定下按字节或字符归一化。遮蔽恢复则预测另一种条件事件，即使取指数也无法与因果语言模型的 PPL 直接比较。

设一条训练序列有三个预测位置，损失掩码为 $(0,1,1)$。模型给第二个位置的正确目标概率 $1/2$，给第三个位置的正确目标概率 $1/4$，则平均损失为 $-\bigl(\log(1/2)+\log(1/4)\bigr)/2=\tfrac32\log 2$，perplexity 为 $2^{3/2}$。第一个位置的预测没有计分。若第二个位置可以读取第一个位置，第一个位置的表示仍能影响这项损失。

## 4.2 从文档集合到训练 batch

预训练目标只说明怎样给一个样本计分，训练分布还由数据管线定义。设有 $K$ 个来源分布 $\mathcal D_1,\ldots,\mathcal D_K$，混合权重为 $\alpha_k\ge0$ 且 $\sum_k\alpha_k=1$，则抽样分布是

$$
\mathcal D=\sum_{k=1}^{K}\alpha_k\mathcal D_k.
$$

$\alpha_k$ 表示训练时抽到各来源的概率。例如以等长数据块为单位，把代码的抽样比例从十分之一提高到五分之一，在总训练词元数固定时，就会压缩其他来源的份额。

如果同一新闻稿的转载分别进入训练集和验证集，验证损失可能偏低。只按文档 ID 划分无法解决这类重叠，可以先识别近重复文档，再把同组资料划在同一侧。正式评测还要核对题目或答案是否已出现在训练材料中。去重规则要连同抽样配方记录，因为代码样板等正当重复也可能被过严的规则删掉。来源快照与删除规则见[第十二章](ch12_model_data_lifecycle.md)。

子词切分与语料去重的研究入口分别见 [Kudo & Richardson, 2018](SOURCE_NOTES.md#user-content-ref-kudo-sentencepiece-2018) 和 [Lee et al., 2022](SOURCE_NOTES.md#user-content-ref-lee-dedup-2022)。

### 4.2.1 Packing 的边界

设两个文档 token 序列为 $a$ 与 $b$。为提高有效 token 比例，系统可把它们拼进同一个长度为 $n$ 的训练块。这里有两种不同语义：

- 在中间加入文档结束 token，并允许 $b$ 读取 $a$；模型把前一文档视为随机前缀。
- 使用 block-diagonal attention mask，使两个文档彼此不可见；位置 ID 是否重置还需单独声明。

两者都能产生形状相同的张量，却优化不同条件分布。padding token 通常既不能被有效位置读取，也不应进入 loss；但序列边界 token 往往是有效预测目标，不能简单按 padding 处理。

若要让拼接前后的训练目标等价，还要处理移位标签。设拼接顺序为 `A <eos> B`。即使靠注意力掩码隔开两个文档，若把 `B` 仍作为前一个 `<eos>` 位置的预测目标，就会留下跨文档监督。应屏蔽这个标签，或在第二段内显式加入段首词元，用该位置预测 `B`。文档结束词元本身仍可以是有效目标。

## 4.3 优化循环与数值实现

设初始参数为 $\theta_0$，且 $m_0=v_0=0$。对 $s=1,2,\ldots$，令第 $s$ 个 batch 的 token-normalized 损失为 $\mathcal L_s$，并在更新前参数处计算 $g_s=\nabla_\theta\mathcal L_s(\theta_{s-1})$。AdamW 的一种常见逐元素写法是

$$
m_s=\beta_1m_{s-1}+(1-\beta_1)g_s,
$$

$$
v_s=\beta_2v_{s-1}+(1-\beta_2)g_s^2,
$$

$$
\widehat m_s=\frac{m_s}{1-\beta_1^s},
\qquad
\widehat v_s=\frac{v_s}{1-\beta_2^s},
$$

$$
\theta_s
=(1-\eta_s\lambda)\theta_{s-1}
-\eta_s\frac{\widehat m_s}{\sqrt{\widehat v_s}+\varepsilon}.
$$

最后一式把 weight decay 与自适应梯度更新分开。实际配方常不衰减 bias 和 norm 参数；这属于参数分组定义，不能从“使用 AdamW”四个字推出。

梯度累积时，归一化的位置会改变训练目标。若两份小批只有 $1$ 和 $3$ 个有效词元，记它们各自的平均梯度为 $g_1,g_2$。要令四个词元权重相同，一次更新应使用 $(g_1+3g_2)/4$。直接平均 $(g_1+g_2)/2$ 会给第一批的唯一词元三倍于第二批每个词元的权重。

复现实验时，还要对齐学习率日程、精度与梯度裁剪等直接改变优化轨迹的设置。[激活重算](../appendices/learning-notes/a.6_backpropagation.md)则用重新计算换显存，重算须对应同一次前向。

解耦 weight decay 的来源见 [Loshchilov & Hutter, 2019](SOURCE_NOTES.md#user-content-ref-loshchilov-adamw-2019)。

## 4.4 ELMo：把双向语言模型当作特征源

### 4.4.1 从静态表示到上下文表示

Word2Vec、GloVe 等静态方法学习映射

$$
e:V\to\mathbb R^d,
$$

同一词表项 $v\in V$ 总得到同一个向量 $e(v)$。上下文表示则写为

$$
h_t=F(x_{1:n},t),
$$

同一个词元编号可以得到随前后文变化的 $h_t$。这一变化取决于实际输入和掩码确定的可见范围。

ELMo 同时最大化前向与后向语言模型的对数似然之和。原实现两条 LSTM 的参数分别独立，词元输入表示与 softmax 层的参数在两方向之间共享。

$$
p_{\rightarrow}(x_{1:n})
=\prod_{t=1}^{n}p(x_t\mid x_{<t}),
\qquad
p_{\leftarrow}(x_{1:n})
=\prod_{t=1}^{n}p(x_t\mid x_{>t}).
$$

两条 LSTM 在位置 $t$ 产生多层表示。下游任务学习各层的加权组合，例如

$$
\operatorname{ELMo}_t
=\gamma\sum_{l=0}^{L}s_lh_{t,l},
\qquad
s_l=\frac{e^{a_l}}{\sum_je^{a_j}}.
$$

$h_{t,0}$ 对应位置 $t$ 的词元输入表示，$h_{t,l}$ 在 $l\ge1$ 时拼接两方向第 $l$ 层的隐藏状态，$s_l$ 和 $\gamma$ 由下游任务学习。原始 ELMo 的典型用法是固定预训练网络，把求得的表示作为下游特征。参见 [Peters et al., 2018](SOURCE_NOTES.md#user-content-ref-peters-2018)。

<a id="section-4-2"></a>

## 4.5 BERT：双向编码器与遮蔽恢复

### 4.5.1 输入与可见性

BERT 使用 Transformer encoder。输入位置 $t$ 的初始表示由 token、segment 与 position embedding 相加：

$$
h_t^{(0)}
=e_{tok}(x_t)+e_{seg}(s_t)+e_{pos}(t).
$$

BERT 在同一个编码器里允许位置读取左右两侧。ELMo 则沿两个方向分别递推，再在下游组合它们的表示。

### 4.5.2 Masked Language Modeling

训练时从可选位置中抽取非空子集 $M$，构造受损输入 $\widetilde x$，只在这些位置计算恢复损失。

$$
\mathcal L_{\mathrm{MLM}}(\theta)
=-\frac{1}{|M|}\sum_{t\in M}
\log p_\theta(x_t\mid\widetilde x_{1:n}).
$$

原始 BERT 选择约 15% 的 token；被选位置中，80% 替换为 `[MASK]`，10% 替换为随机 token，10% 保持不变。后两项减轻预训练只见 `[MASK]`、下游从不见该标记的接口偏差，但没有完全消除训练与使用差异。

<img src="chapter_04/images/mlm_masking_strategy.png" width="75%" />

若一次遮住多个位置，常用损失把它们写成

$$
\prod_{t\in M}p_\theta(x_t\mid\widetilde x)
$$

的对数。给定同一受损输入时，各位置使用同一个编码器得到的各自表示来做条件分类。这个乘积对给定输入定义了一组因子化的恢复概率。要给整条未损坏序列赋联合概率，还需指定另一种分解。经典的逐位置伪似然会每次只遮一个目标，并以其余真实词元为条件，和这里的多位置随机损坏也有区别。

### 4.5.3 NSP 与消融边界

原始 BERT 还使用 Next Sentence Prediction。正样本取同一文档中紧接片段 A 的片段 B，负样本则用从语料抽取的随机片段。等比例混合的标签记录的是构造方式。RoBERTa 比较了带 NSP 与不带 NSP 的若干输入组织方式，并在更大的数据、批量和训练配方下给出整体结果。解读 NSP 的作用时，应分别核对目标的消融与整套配方的影响。

微调时，任务头与 encoder 参数通常共同更新。预训练降低了每个下游任务从零开始学习表示的成本，却没有保证语料事实正确、偏差消失或部署分布不变。来源见 [Devlin et al., 2018](SOURCE_NOTES.md#user-content-ref-devlin-2018) 与 [Liu et al., 2019](SOURCE_NOTES.md#user-content-ref-liu-roberta-2019)。

<a id="section-4-3"></a>

## 4.6 GPT：因果语言模型与序列生成

### 4.6.1 链式分解、移位标签与 teacher forcing

decoder-only Transformer 对序列使用概率链式法则

$$
p_\theta(x_{1:n})
=\prod_{t=1}^{n}p_\theta(x_t\mid x_{<t}),
$$

上式可理解为给定起始条件时产生前 $n$ 个词元的概率。若 $x_{1:n}$ 代表自然结束于某处的完整可变长序列，通常还要乘以此处生成结束词元的概率，或把结束词元计入序列。若服务以固定长度强制结束，则要说明用的停止规则。

相应负对数似然为

$$
\mathcal L_{\mathrm{AR}}(\theta)
=-\frac{1}{\sum_tm_t}
\sum_{t=1}^{n}m_t
\log p_\theta(x_t\mid x_{<t}).
$$

实现把同一序列错开一位。例如：

| 位置 | 0 | 1 | 2 |
| --- | --- | --- | --- |
| 模型输入 | `<bos>` | `A` | `B` |
| 训练标签 | `A` | `B` | `<eos>` |

位置 1 的 hidden state 只能读取 `<bos>, A`，却与标签 `B` 比较。训练时所有真实前缀都已给定，这称为 teacher forcing；推理时前缀包含模型自己生成的 token，错误可能改变后续条件分布。这种训练与生成前缀分布的差异不能靠因果 mask 本身消除。

沿用上表从 0 开始的编号。没有填充时，BERT 的每个位置都可读 $\{0,1,2\}$。因果 GPT 的三个位置依次只可读 $\{0\}$、$\{0,1\}$、$\{0,1,2\}$。可见范围约束输入表示，监督标签仍按上表移位。

### 4.6.2 从任务微调到上下文学习

GPT-1 展示生成式预训练后再进行任务微调；GPT-2 更系统地研究用任务描述和上下文诱导行为；GPT-3 在更大规模上展示 zero-shot、one-shot 与 few-shot 的 in-context learning。三者的连续性来自因果目标，变化则包括模型与数据规模、训练配方和任务接口。

上下文学习不等于在一次请求中永久更新参数。示例通过当前 token 序列改变条件计算，模型权重通常保持不变。模型可能从示例推断标签映射、格式或局部任务，也可能只复用表面模式；应通过反转标签、替换语义和改变示例顺序等对照实验区分。

GPT-1 至 GPT-3 的入口见 [Radford et al., 2018](SOURCE_NOTES.md#user-content-ref-radford-2018)、[Radford et al., 2019](SOURCE_NOTES.md#user-content-ref-radford-2019) 与 [Brown et al., 2020](SOURCE_NOTES.md#user-content-ref-brown-2020)。

### 4.6.3 缩放与固定计算预算

在固定模型家族、数据分布和训练范围内，验证损失常可用经验幂律近似：

$$
\mathcal L(N,D)
\approx\mathcal L_\infty+aN^{-\alpha}+bD^{-\beta},
$$

其中 $N$ 为非 embedding 参数量，$D$ 为训练 token 数；精确定义随研究而变。dense Transformer 的总训练计算可粗略写成

$$
C\approx\kappa ND,
$$

$\kappa$ 吸收前向、反向及具体算子的成本。在架构族、主要计算项与训练长度近似固定时，可把它视为常数。在这个预算模型里令 $D=C/(\kappa N)$，对 $N$ 求导，正的 $a,b,\alpha,\beta$ 会使内部最优点满足

$$
\alpha aN^{-\alpha}=\beta bD^{-\beta}.
$$

因此连续近似中 $N$ 与 $D$ 的最优预算指数分别为 $\beta/(\alpha+\beta)$ 和 $\alpha/(\alpha+\beta)$，还须受可选模型规格和数据约束。Kaplan 等与 Hoffmann 等的估计来自不同的实验范围和拟合方法。Hoffmann 等在其研究范围内发现模型规模和训练词元数大致随计算量等比例增长。模型结构、序列长度、数据质量和优化配方改变时，应重新估计经验关系。

<img src="chapter_04/images/scaling_law_plot.png" width="80%" />

平均 loss 的平滑变化也不保证每项行为指标平滑。提示格式、后训练、评测污染、工具使用和测试时计算都可能改变观察结果。来源见 [Kaplan et al., 2020](SOURCE_NOTES.md#user-content-ref-kaplan-2020) 与 [Hoffmann et al., 2022](SOURCE_NOTES.md#user-content-ref-hoffmann-2022)。

### 4.6.4 基座模型还不是助手

因果预训练教模型按前缀分配后续概率，不保证它把自然语言前缀解释为需要遵循的用户指令，也不保证拒绝危险请求、承认未知或稳定采用指定格式。示范微调、偏好优化和安全训练因此形成独立的后训练阶段，第五章将专门展开。

<a id="section-4-4"></a>

## 4.7 T5 与 BART：条件生成的 encoder-decoder 路线

### 4.7.1 条件序列模型

encoder-decoder Transformer 先编码输入 $x$ 为 $H=\operatorname{Enc}_\theta(x)$，再令 decoder 通过 cross-attention 读取 $H$，并分解

$$
p_\theta(y\mid x)
=\prod_{t=1}^{m}p_\theta(y_t\mid y_{<t},H).
$$

训练时 decoder 输入同样是右移后的真实目标；encoder 可双向读取完整输入，decoder self-attention 保持因果，cross-attention 可读取全部有效 encoder 位置。

### 4.7.2 T5 的 span corruption

设原序列中选出互不重叠的连续片段 $s_1,\ldots,s_k$。按 T5 原论文图 2 的目标构造，输入把每个片段替换为唯一的占位词元（sentinel）。

$$
\widetilde x
=\operatorname{replace}
(x,s_i\mapsto\langle z_i\rangle),
$$

目标则按原顺序连接

$$
y=\langle z_1\rangle s_1
\langle z_2\rangle s_2\cdots
\langle z_k\rangle s_k
\langle z_{k+1}\rangle.
$$

唯一的占位词元标明缺失片段的边界和对应位置。decoder 生成各段连续词元，encoder 可读到缺口两侧保留的文本。表中用 `<X>` 和 `<Y>` 对应两个片段，论文的目标序列另加末尾标记 `<Z>`。

| 数据 | 词元序列 |
| :--- | :--- |
| 原句 | `The cute dog runs in the park .` |
| 输入 | `The <X> runs in the <Y> .` |
| 目标 | `<X> cute dog <Y> park <Z>` |

复核这组数据时，按目标里的标记把 `cute dog` 和 `park` 分别填回输入的 `<X>` 和 `<Y>`，就能还原原句。`<Z>` 标记目标中最后一个缺失片段的结束。

T5 进一步把分类、翻译、摘要等任务统一为 text-to-text。统一接口减少任务特定输出头，却没有让不同任务共享相同数据分布、损失权重或评价标准。

### 4.7.3 BART 的去噪重建

BART 从噪声分布 $q(\widetilde x\mid x)$ 采样受损输入，再优化

$$
\mathbb E_{x\sim\mathcal D}
\mathbb E_{\widetilde x\sim q(\cdot\mid x)}
[-\log p_\theta(x\mid\widetilde x)].
$$

噪声可包括 token masking、删除、文本填充和句序打乱。噪声过程决定训练中哪些信息被保留，BART 的重建目标还包含了许多在输入中已经可见的位置。参见 [Raffel et al., 2020](SOURCE_NOTES.md#user-content-ref-raffel-2020) 与 [Lewis et al., 2019/2020](SOURCE_NOTES.md#user-content-ref-lewis-bart-2019)。

## 4.8 用信息流而不是品牌名比较模型

| 架构 | 训练时可见性 | 目标因子 | 原生接口 |
| --- | --- | --- | --- |
| 双向 RNN 特征模型 | 左右各自沿一个方向递推 | 两个方向的语言模型 | 上下文特征 |
| Transformer encoder | 输入内双向可见 | 被选位置的条件分类 | 整段编码、任务头 |
| Transformer decoder | 仅见当前前缀 | 完整序列的链式分解 | 开放式自回归生成 |
| Encoder-decoder | 输入双向，输出因果 | 给定输入的目标链式分解 | 输入到输出转换 |

一种配方可以组合多种目标或掩码。比较时，仍要看各位置能读什么、预测什么、怎样计入损失。有了续写能力，模型可以给同一个请求写出多种通顺的答复。怎样让其中更合适的答复更常出现，是后训练要处理的问题。

本章来源包括 ELMo、BERT、RoBERTa、GPT、T5、BART、AdamW、数据去重与计算最优训练研究，统一登记在[卷内来源表](SOURCE_NOTES.md)。
