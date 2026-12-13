# 第七章 Ablation、Patching 与因果追踪

同一个注意力头，可以把写入设成零，也可以把它换成另一句话中的写入。前者问少了这笔写入会怎样，后者问改传别的内容会怎样。两次实验产生不同结果很正常，因为改变的条件不同。

## 7.1 前向图作为确定性结构模型

在固定模型配置、给定输入并控制前向随机性的条件下，把内部节点按拓扑顺序写成

$$
U_k=f_k(\operatorname{pa}(U_k);\theta),
$$

最终目标为 $S=g(U_1,\ldots,U_K)$。对节点 $U_j$ 施加

$$
\operatorname{do}(U_j\leftarrow u)
$$

表示忽略其原结构方程，固定为 $u$，其余下游节点按原模型重算。

模型内部不存在传统观察研究中的未知边；但“把什么视为节点”和“赋什么值”仍由研究者决定。把 residual vector、单 head result、一个投影或 SAE latent 作为 $U_j$，得到的是不同干预。

## 7.2 单样本与分布效应

对输入 $x$，节点干预的个体效应为

$$
\Delta_I(x)=S(M_{I}(x))-S(M(x)).
$$

若干预还要从对照组重采样，该差值须先按声明的条件采样规则平均，或对输入与来源的联合分布取期望。对固定干预，分布平均效应为

$$
\tau_I(\mathcal D_{\mathrm{eval}})
=\mathbb E_{x\sim\mathcal D_{\mathrm{eval}}}[\Delta_I(x)].
$$

应报告均值、分位数、符号一致率和 cluster bootstrap 区间。平均接近零可能来自正负效应抵消；只展示最大恢复样本则会严重选择偏差。

即使模型每次给出确定的结果，$\mathcal D_{\mathrm{eval}}$ 上仍只测了有限样本。要把结果推广到其他样本，仍须估计抽样不确定性。

## 7.3 Ablation 及其基线语义

常见 ablation 为：

- zero：$u\leftarrow0$；
- mean：$u\leftarrow\mathbb E_{x\sim\mathcal D_{\mathrm{eval}}}[U(x)]$；
- resample：$u\leftarrow U(x')$，$x'$ 来自匹配对照；
- shuffle：在 batch 或 group 内重排；
- projection：删除子空间 $P_Vu$；
- edge ablation：只阻断 sender 到 receiver 的贡献。

在残差加法处置零，可以取消一个加数。换成均值则保留平均写入，即使这个均值从未在自然运行中出现。从另一条句子重采样能取得真实激活，也会带来那条句子的其他属性。选择哪一种，取决于要去掉的是整笔写入还是其中某种信息。

## 7.4 Clean/corrupt activation patching

构造 clean 输入 $x_c$ 与 corrupt 输入 $x_r$，目标 score 满足 $S_c>S_r$。缓存 site $u$ 的 clean 值 $u_c$，在 corrupt run 中替换：

$$
u_r\leftarrow u_c.
$$

原始恢复量为

$$
\Delta^{patch}_u
=S(M(x_r;\operatorname{do}(u\leftarrow u_c)))-S_r.
$$

常见归一化恢复率

$$
R_u=\frac{S_{patched}-S_r}{S_c-S_r}
$$

若两个配对的原始差分别是 $1$ 和 $0.01$，同样恢复 $0.02$，一个得到 $2\%$，另一个得到 $200\%$。同时报告原始分数、未归一化效应和分母的分布。若筛掉 $S_c\le S_r$ 的句子，要给出比例，并把结论限制到剩余样本。逐对归一化后再平均，与先取均值再相除，给各配对的权重也不同。

## 7.5 Corruption 是实验的一半

若对照句同时改了主体、长度和答案位置，就无法单凭恢复分数知道哪一项被修复。可以用原模型都能答对但正确答案不同的两个等长句子做正反向替换，再与只更改表面格式的对照比较。若改句后大量无关词的预测损失也变差，则优先检查这次对照是否过度破坏了输入。

## 7.6 Necessity 与 Sufficiency 的操作定义

对候选组件集 $C$，设 $M_{\setminus C}$ 为按规定删除 $C$ 的模型，$M_C$ 为按同一基线替换其余可干预组件后的模型，$M_{base}$ 为所有可干预组件都按该规则替换的参照。可定义

$$
N_C=\mathbb E_{x\sim\mathcal D_{\mathrm{eval}}}
[S(M(x))-S(M_{\setminus C}(x))],
$$

$$
Q_C=\mathbb E_{x\sim\mathcal D_{\mathrm{eval}}}
[S(M_C(x))-S(M_{base}(x))].
$$

$N_C$ 量化指定删除下的行为损失。$Q_C$ 量化从基线恢复了多少，若要称 $C$ 在此设定下足以复现行为，还需比较 $M_C$ 与完整模型的行为误差及分布尾部。神经网络可能有备份路径，删除单组件后任务仍可成功。加入一个方向得到控制效应，还须验证它在自然前向中是否实际参与。

必要与充分都不是组件的内在二元属性，而是 $(C,\mathcal D_{\mathrm{eval}},S,I)$ 的关系。

## 7.7 Total、Direct 与路径效应

普通节点 patch 允许替换值沿全部下游路径传播，测量 total intervention effect。若只允许 sender $A$ 的变化经 receiver $B$ 到达输出，则研究 path-specific effect。

对同一基准与赋值规则，联合干预可与两个单独干预比较。差值

$$
\Delta(A\cup B)-\Delta(A)-\Delta(B)
$$

若显著偏离零，说明在这个干预协议下存在非加性交互。LayerNorm、softmax 和门控都可能造成此类依赖。所谓 direct/indirect effect 必须由具体边阻断与缓存协议定义。

## 7.8 Path patching 与状态一致性

path patching 通常经历：

1. clean 与 corrupt run 缓存 sender；
2. 建立含 clean sender 的中间 run；
3. 只把该变化对指定 receiver 的输入传入最终 run；
4. 其他 sender-to-receiver edges 保持 corrupt；
5. 比较目标 score。

各实现固定的接收端输入不同，也可能选择重算注意力权重，或纳入残差的恒等路径。报告应以计算图或伪代码写清这些选择。

混合多个 run 的节点可能形成没有任何自然输入产生的状态。path-specific 结论因此是“该人工组合中的传递效应”，而非自动可识别的自然路径效应。

## 7.9 Causal tracing

因果追踪（causal tracing）会依次恢复各层各位置在干净输入下的激活，画出目标得分的恢复热图。若研究的是事实回忆或实体信息，可以从这些恢复站点开始找候选路径。

热图峰值支持：在给定 corruption 下恢复该 site 能有效恢复目标。它不证明：

- 事实永久或唯一存储在该层；
- 该层独立完成事实检索；
- 不同 prompt、关系和语言使用同一路径；
- 参数编辑该层不会有非局部副作用。

逐层逐位置扫描会反复比较许多候选点。热图上的峰值需另取一组独立配对复验。

## 7.10 Activation steering 与剂量反应

沿方向 $v$ 修改

$$
h'=h+\alpha v
$$

并估计剂量曲线

$$
g(\alpha)=\mathbb E_{x\sim\mathcal D_{\mathrm{eval}}}
[S(M_{\alpha v}(x))].
$$

同时画正负剂量。比较不同向量时，可用实际改动 $\|\alpha v\|$ 匹配同层同位置的随机对照。若还要相对于原状态报告尺度，原向量非零时可用 $\|\alpha v\|/\|h\|$。若得分在大剂量才上升，而语言质量或其他任务同时崩坏，应把这些结果一起报告。要追问这个方向在正常前向中的作用，可从自然激活与下游读出再回到删除实验。

## 7.11 Off-manifold 的定义与诊断

令 $X\sim\mathcal D_{\mathrm{eval}}$，把目标站点的自然 activation 分布的支持集记为

$$
\mathcal M_{\mathrm{eval}}
=\operatorname{supp}\bigl(\operatorname{Law}(u(X))\bigr).
$$

任意干预值 $u'$ 可能远离 $\mathcal M_{\mathrm{eval}}$。高维数据没有可靠统一距离，常用诊断包括：

- 与邻近自然 activation 的 Mahalanobis/knn 距离；
- norm、均值和协方差偏移；
- 下游 next-token loss 或 hidden-state density proxy；
- 非目标 logits 的广泛变化；
- 用不同分布内 resampling 得到的结果一致性。

SAE 重构或生成式 projection 也只是另一个模型定义的近似 manifold，不会自动解决问题。

只看该站点的边缘分布还不够。例如，自然样本上两个站点总是同时开启或关闭，分别取自自然运行的一开一关就可能从未共现。匹配来源样本、检查与未替换站点的联合状态、做小幅干预和复验多种替换规则，有助于说明结论对这种偏离有多敏感。

## 7.12 Causal abstraction 与 interchange intervention

设 $U(x)$ 是低层模型的候选站点，$Z_H(x_H)$ 是高层假说 $H$ 在输入 $x_H$ 上自然计算出的变量。用 $\alpha_X$ 对齐输入，用 $\alpha_O$ 把低层输出映射到高层输出空间。interchange intervention 在两边各自运行 source：低层得到 $U(x_s)$，高层得到 $Z_H(\alpha_X(x_s))$。再把这两个来源值分别换入各自的 base 运行。若另训练内部对齐读出器 $\alpha_U$，可独立检查 $\alpha_U(U(x_s))$ 是否匹配高层变量；未做这项检查时，让拟合的读出器定义高层的参考值会削弱检验。

给高层输出指定比较函数 $d_O$，并固定容差 $\epsilon\ge0$。单个 pair 的一致性判据为

$$
d_O\!\left(
\alpha_O\bigl(M_{U\leftarrow U(x_s)}(x_b)\bigr),
H_{Z\leftarrow Z_H(\alpha_X(x_s))}
\bigl(\alpha_X(x_b)\bigr)
\right)
\le \epsilon.
$$

再令 $(X_b,X_s)\sim\Pi_{\mathrm{pair}}$ 为预先声明的 base/source 配对分布，定义

$$
\operatorname{IIA}_\epsilon
=P_{(X_b,X_s)\sim\Pi_{\mathrm{pair}}}
\left[
d_O\!\left(
\alpha_O(M_{U\leftarrow U(X_s)}(X_b)),
H_{Z\leftarrow Z_H(\alpha_X(X_s))}(\alpha_X(X_b))
\right)\le\epsilon
\right].
$$

高 $\operatorname{IIA}_\epsilon$ 表明在这个配对分布、对齐方案和容差上，两模型的干预响应相合。应分别报告高层变量确实变化的配对、自然运行一致率，以及恒定输出和错误高层图的基线。离散输出可取 $d_O(a,b)=\mathbf 1\{a\ne b\}$、$\epsilon=0$。若调整了对齐方式，最终区间须在未用于选择映射的独立配对上估计。

## 7.13 干预下的可识别性

若两个机制假说对所有已测试干预给同样输出，它们仍不可识别。增加更多节点扫描未必解决问题；关键是设计使假说预测相反的干预。

常见不可识别情形：

- 冗余路径使单点 ablation 都无效；
- patch 同时携带多个属性；
- 只看最终 token，忽略中间响应差异；
- 对齐映射容量足以拟合所有 interchange pairs；
- 干预集合没有覆盖组合或反方向操作。

报告有效干预时，一并列出仍与数据相容的主要替代假说。
