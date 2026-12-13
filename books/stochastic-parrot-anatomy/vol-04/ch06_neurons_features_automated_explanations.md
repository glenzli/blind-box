# 第六章 神经元、Feature 与自动解释

一个单元对“2026-07-19”反应很强。把同一个字符串写成档案编号，它还会激活吗？再换成“七月十九日”呢？这两次对照能帮助判断所谓“日期单元”跟随的是日期含义、字符格式，还是二者共有的线索。

## 6.1 先定义单位与采样总体

给定单位 $u$、输入 $x$ 和位置 $p$，记录

$$
a_u(x,p).
$$

$u$ 可以是 MLP neuron、residual direction、head result projection 或 SAE latent。对每一种都要声明 normalization、符号、位置选择和是否聚合多个 token。

从明确的语料分布 $D_A$ 抽样。查看最大正值、最小值和接近零的例子，并记录分位数及触发频率。同一文档里的重复片段应分组；若要研究这些激活对任务的作用，还得保留模型成功与失败的样本。仅选激活最大的 $k$ 条，看到的是分布尾部。

## 6.2 Top examples 的选择偏差

假设单位同时响应常见模式 $A$ 与罕见但幅度更高的模式 $B$。top-$k$ 可能几乎全是 $B$，随机正 activation 样本却以 $A$ 为主。说明必须区分：

- **trigger coverage**：哪些输入条件能激活；
- **activation magnitude**：各条件下幅度；
- **population prevalence**：各条件在语料中占比；
- **behavioral effect**：激活后对目标有什么作用。

这四项不能由一张排序截图同时回答。

## 6.3 标签是可证伪预测

给 $u$ 起名叫“日期单元”时，先把这个名字写成对新样本的预测。它会不会响应没见过的日期格式？面对数字长度和出现位置相同的档案编号，它会不会仍保持较低响应？记下各组的预期排序和已知例外。若还主张这个单元会影响日期答案，也要预先写下插入或移除这项激活后，候选分数会朝哪个方向变。

## 6.4 Polysemanticity 与分布式表示

一个 neuron 可在多个难统一的模式上激活，原因可能是 superposition、上下文门控、样本簇遗漏或人类标签粒度不当。可以对高 activation 样本做聚类，但簇数与 embedding 模型会影响结果。

反过来，一个属性可能沿方向

$$
v=\sum_i\alpha_i e_i
$$

或子空间分布，任何单 neuron 都不选择性。单 neuron ablation 无效不证明信息不存在；单 neuron 可命名也不证明该坐标是最自然 feature 基。

## 6.5 Input-side 与 output-side 语义

对 MLP neuron $i$：

- input-side：何时 $u_i=\phi(w_{in,i}^\top h+b_i)$ 增大；
- output-side：$u_iw_{out,i}$ 向 residual 写入什么。

对同一 residual 空间内的方向 $q$，该写入的直接投影为

$$
e_i^{direct}=u_iq^\top w_{out,i}.
$$

一个单位可在 $A$ 出现时激活，并写入一个降低某类输出得分的方向。要判断实际抑制效果，还须沿下游重算或干预。对 SAE feature 同样要分别研究 encoder 的触发条件和 decoder 的写入。

## 6.6 自动解释的发现—验证分离

先给解释器一部分高、中、低激活样本，让它提出竞争说明。再用能让这些说明给出不同预测的例子找反例。说明可以在验证阶段修订，锁定后只在未见测试集上评估一次。若生成与评分共用模型和模板，还应比较另一种评分器或人工复核，防止同一个偏差同时抬高解释和分数。

## 6.7 自动说明的估计量

令说明 $E$ 对样本给预测 $\hat a_E(x,p)$。可报告：

- Spearman rank correlation；
- activation quantile 的 AUROC/AUPRC；
- calibration error；
- top-$k$ precision 与随机抽样 recall；
- 正反合成对的配对效应；
- 反例上的最坏组性能。

一个模拟得分会同时受激活阈值、类别比例和评分器误差影响。可以用只看词元、词频、位置、字符格式的规则，或用最近邻检索得到基线，再比较自动解释的成绩。

这一轮只核对说明能否预测激活。关于写入对模型行为的影响，应使用 6.10 节的独立检验。

## 6.8 反例搜索与竞争说明

一个单元最活跃的样本全是 Python 代码。可以比较无缩进的单行 Python 和带缩进的非 Python 代码，尽量让词元数与测量位置可比。“Python 单元”预言前一组更活跃，“缩进单元”预言后一组更活跃。再加入带缩进的 Python 和无缩进的非 Python，把两项线索搭配齐。若缩进只在其中一种语言里改变激活，就要考虑两项线索的交互。还可分别改变冒号、换行或文档风格，检查它们会不会带来同样现象。

为每对假说构造使其预测相反的样本。若 $X$ 来自事先定义的对照样本分布，且两种预测冲突方向都有正概率，可以测

$$
\Delta_{E_i,E_j}
=\mathbb E[a_u(X)\mid E_i\text{ predicts high},E_j\text{ predicts low}]
-\mathbb E[a_u(X)\mid E_i\text{ predicts low},E_j\text{ predicts high}].
$$

若两种预测冲突的样本无法匹配长度、位置等变量，差值可能混入这些因素。没有区分性样本只说明这次设计尚无法区分两个标签。若不同构造给出同样排序，可再到自然样本中检验。

## 6.9 Concept Activation Vectors

TCAV 类方法从人类定义的概念正例与对照样本训练方向 $v_C$，方向指向概念一侧。原方法在目标类别的输入上考察该类 logit 沿 $v_C$ 方向的导数，并统计导数为正的比例。用 $S$ 表示该 logit、$\mathcal D_{\mathrm{eval}}$ 表示目标类别分布，有

$$
\operatorname{TCAV}_{C}
=\Pr_{x\sim\mathcal D_{\mathrm{eval}}}
[\nabla_hS(x)^\top v_C>0].
$$

它把概念监督引入内部分析。必要控制包括多个随机对照集、概念数据独立性、层选择校正及相关概念的联合分析。

TCAV 测的是概念方向上的敏感性。几个方向在同一个样本上的导数都可能为正，因而各方向的样本比例不能当成互不重叠的贡献份额。要确定改动这些方向会怎样，还得做相应的干预。[Kim 等（2018）](https://proceedings.mlr.press/v80/kim18d.html)

## 6.10 从语义说明到功能验证

若要说 $u$ 参与行为 $B$，先看它在自然输入中的激活能否预测目标得分，再追查谁触发了它，谁读取了它的写入。实际删除或缩放时，拿其他匹配单元做对照，并记录语言质量及其他行为的变化。若只有施加很大的额外激活才见到效应，就如实报告这一剂量下的控制结果。若要进一步说明它在自然前向中的作用，仍要在新句式和相应模型版本上复验。

## 6.11 抑制、负值与无激活

研究常偏好高正 activation，但抑制同样重要。线性 direction 可有正负投影；ReLU/TopK SAE latent 虽非负，其 decoder vector 可降低目标 logit。

“未激活”也有多种含义：低于阈值、被 TopK 截断、preactivation 为负、或相对基线下降。报告 firing threshold 和 censoring 规则，避免把算法零值解释成概念绝对不存在。

## 6.12 覆盖率与规模化

报告自动解释的覆盖率，可以把这四项计数列在一起。

- 被分析单位总数；
- 有足够 firing samples 的单位数；
- 说明通过预测阈值的单位数；
- 进一步通过功能干预的单位数。

只展示最佳 feature 会高估进展。应发布完整分数分布、失败类型和资源成本。从 [Bills 等（2023）的 neuron 说明与模拟](https://openai.com/index/language-models-can-explain-neurons-in-language-models/)到 [Marin-Llobet 与 Ferrando（2026）的 Agent 化竞争假说搜索](https://arxiv.org/abs/2605.01555)，自动解释工作展示了可扩展发现与迭代反例搜索的可能，但尚未建立“大部分大型模型计算可被自然语言说明覆盖”的结论。
