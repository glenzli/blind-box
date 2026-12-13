# 符号与术语

本表供阅读卷四和查论文时使用。符号只在本卷声明的实验设定内解释。

## 通用符号

| 符号 | 含义 |
|---|---|
| $M_\theta$ | 权重冻结在 $\theta$ 的模型 |
| $\tau$ | 分词、序列化、对话模板与截断规则 |
| $\mathcal D_{\mathrm{eval}}$ | 可解释性主张针对的输入分布；不默认等于训练分布或部署流量 |
| $S$ | 标量行为或内部目标 |
| $\mathcal U$ | 可观察/干预的内部单位集合 |
| $\mathcal I$ | 允许的干预族 |
| $x_{\ell,p}$ | 第 $\ell$ 层在位置 $p$ 的残差状态 |
| $A_{p,j}^{h}$ | 注意力头 $h$ 在目标位置 $p$ 分配给来源 $j$ 的权重 |
| $u_{a,b}$ | 将残差投影到候选 $a,b$ 的两个词表读出向量之差 |
| $F_M,F_E$ | 原模型与解释/替代模型的目标输出 |
| $I$ | 一个明确规定了赋值规则的干预 |
| $\Delta_I$ | 指定干预造成的目标差 |

## 内部对象

| 术语 | 本卷含义与边界 |
|---|---|
| parameter / weight | 训练后保存、跨输入固定的模型参数 |
| activation（激活） | 某个输入在指定层、位置和前向时刻产生的张量值 |
| residual stream（残差流） | Transformer 子层共同读写的 $d_{\mathrm{model}}$ 维状态 |
| hook site（读写位置） | 在计算图中读取或修改张量的位置，须说明是在归一化、相加之前还是之后 |
| attention pattern（注意力权重） | 查询在各来源位置上的归一化权重 |
| head result（注意力头写入） | 值向量混合后经输出投影写入残差流的向量 |
| QK / OV | QK 计算查询与键的相关分数，OV 把读取的值写回残差流 |
| neuron | MLP 中间层的架构坐标；不天然对应单一概念 |
| direction | 表示空间中的一维向量及其投影约定 |
| subspace | 允许内部换基的一组方向张成空间 |
| feature | 由 neuron、direction、probe、SAE 或 transcoder 明确定义的分析单位 |
| latent（潜变量） | 分析方法学出的隐藏坐标，例如 SAE 的编码坐标 |
| read/write | 下游 weight 对方向敏感 / 上游模块向方向贡献 activation |
| Jacobian | 一个内部变量对另一变量的局部导数矩阵 |

## 行为与归因

| 术语 | 本卷含义与边界 |
|---|---|
| logit difference | 两候选 logits 之差，常用连续行为指标 |
| minimal pair | 尽可能只改变目标因素的一对输入；自然语言中仍需检查伴随变化 |
| behavioral signature | 机制假说预先推出的一组外部行为预测 |
| invariance / equivariance | 输入变换后输出不变 / 按指定表示同步变化 |
| saliency（显著性） | 用目标对输入或激活的局部敏感性衡量该位置的作用 |
| Gradient × Input | 相对零缩放方向的一阶局部贡献近似 |
| Integrated Gradients | 从基线到输入，沿直线积分得到的梯度归因 |
| attribution completeness | 各归因项之和等于端点分数差。路径梯度满足这项性质的条件见第 3.4 节 |
| occlusion | 删除、mask 或替换输入单位的有限反事实 |
| Shapley value | 对给定 coalition value function 的公理化效应分配；不是唯一物理原因 |
| direct logit attribution | 残差加数到目标 logit difference 的直接归因。一阶方法用 $u^\top J_{\operatorname{Norm}_f}(x_L)c$。按观测到的归一化分母做加法分解时，应把冻结后的线性作用计入读出方向 |

## 读出、几何与说明

| 术语 | 本卷含义与边界 |
|---|---|
| probe | 从冻结 activation 预测研究标签的辅助读出器 |
| decodability | 属性可由指定 probe 类在指定测试分布读出的性质 |
| control task | 按指定规则随机化标签的对照任务，可检测 probe 在给定数据切分中利用类型记忆的能力 |
| selectivity | 探针比较中指真实任务相对对照任务的读出分差。因果投影中指保留非目标属性的程度 |
| MDL probing | 以在线编码长度操作化读出样本复杂度 |
| CKA / CCA | 带不同不变性的表示相似性度量 |
| probe equivalence | 多个读出方向在观察数据上近似同预测，因而不可区分 |
| amnesic probing | 投影删除 probe 子空间后测行为与剩余可读性的 causal-probing 方法 |
| input-side semantics | 什么输入条件使单位激活 |
| output-side effect | 单位经 decoder/output weight 向下游写入什么 |
| auto-interpretation | 用另一模型生成并在独立样本上评分内部单位说明 |
| simulation score | 自然语言说明预测单位 activation 的性能；不含下游机制保证 |
| polysemantic | 一个分析单位对多个难由单一规则统一的模式起作用 |
| monosemanticity | 单位能否由相对统一、可预测规则描述的程度；不是天然二元标签 |

## 干预与回路

| 术语 | 本卷含义与边界 |
|---|---|
| ablation | 用零、均值、重采样值或投影等删除组件信息的指定干预 |
| activation patching | 把 source run 的内部状态替换进 base run |
| causal tracing | 给定扰动和恢复操作，扫描哪些站点可恢复目标行为的分数 |
| path patching | 只允许 sender effect 经指定 receiver/路径传播的多 run 干预 |
| steering | 沿内部方向或 feature decoder 修改 activation |
| off-manifold | 干预后状态偏离自然 activation 支持集；没有唯一通用距离 |
| necessity | 指定删除规则下，组件删除后目标行为受损的程度 |
| sufficiency | 用指定的补图规则只保留候选组件时，复现原模型目标行为的程度 |
| causal abstraction | 低层模型的 interchange interventions 与受限高层因果模型相容 |
| identifiability | 给定可观察量、假说类和干预族后，完全相同预测对应的机制是否唯一到约定的等价 |
| circuit | 相对于行为和补图处理规则定义的模型计算子图 |
| edge | 一个计算节点对下游节点输入的明确贡献路径 |
| causal scrubbing | 按高层假说对无关差异重采样并测试行为是否保持 |
| replacement model | 近似原 activation 或模块输出的辅助模型 |
| attribution graph | 对固定目标组织 feature、边、误差节点与 logit effect 的局部图 |
| behavioral faithfulness | 解释模型是否复现原模型自然运行输出 |
| intervention faithfulness | 解释与原模型是否对对应内部干预作同类响应 |
| circuit completeness | 候选 circuit 是否覆盖目标相关计算；须由 keep/remove/error 协议定义 |
| minimality | 删除候选 circuit 的元素会显著降低所声明保真度 |

## 稀疏表示与稳定性

| 术语 | 本卷含义与边界 |
|---|---|
| superposition | 多个稀疏 feature 以非正交方向共享有限表示维度的假说 |
| SAE | 以重构与稀疏目标学习 activation 字典的模型，常取过完备字典 |
| encoder direction | encoder 为某 latent 计算激活前分数的线性方向，最终触发还取决于偏置和门控 |
| decoder direction | 决定 latent 如何重构原空间的方向 |
| scale degeneracy | latent 与 decoder 反向缩放保持重构却改变稀疏惩罚的退化 |
| permutation symmetry | 重排 latent 并相应重排 decoder 不改变重构的等价性 |
| dead feature | 在目标数据上几乎从不越过 firing threshold 的 latent |
| feature splitting | 一个较宽模式被多个条件 latent 分担 |
| feature absorption | 一般性 latent 在部分正例中未触发，相关属性的信号由更专门的 latent 一并承担 |
| reconstruction error | 原 activation/模块输出与稀疏替代重构之差 |
| transcoder | 从模块输入以稀疏 latent 预测模块输出的替代模型 |
| cross-layer transcoder | 允许早层 features 直接预测多个后续模块输出的 transcoder |
| feature matching | 按 decoder、firing 与干预签名跨 run 对齐 features |
| functional role | 由行为签名、输入条件、输出方向和 intervention effect 定义的组件角色 |
| cross-seed stability | 同训练配方不同随机 seed 上功能或子空间的可重复程度 |
| cross-scale stability | 不同模型规模中经显式角色对齐后的机制可重复程度 |

## 推理过程与监测

| 术语 | 本卷含义与边界 |
|---|---|
| chain of thought (CoT) | 答案前生成并通常供后续计算使用的步骤化 token 序列。展示给读者的过程摘要可能是另一次生成 |
| trace intervention | 截断、替换或重排过程 token 后测答案变化 |
| CoT causal sensitivity | 最终答案对指定 trace 因素的反事实依赖 |
| factor disclosure | 真正影响行为的外部 cue 是否在 CoT 中被承认 |
| process completeness | 解决任务所需关键步骤是否可由 trace/monitor 恢复 |
| monitor | 从 CoT、动作、输出或 activation 预测行为属性的辅助系统 |
| monitorability | 特定 Agent、monitor、观察面、数据和目标共同决定的检测性能 |
| internal monitor | 从 activation 预测风险、状态或未来行为的 probe/classifier |
| obfuscation pressure | 促使模型隐藏、压缩或改写可监测过程的提示或训练压力 |
| lead time | monitor 发出可靠预警到目标行为发生之间的时间/步骤裕量 |

同一个英文词在不同文献中可能有不同定义。特别是 `completeness`、`faithfulness`、`feature` 和 `causal`，引用时应复述对应论文的操作定义，而不是依赖词面一致。
