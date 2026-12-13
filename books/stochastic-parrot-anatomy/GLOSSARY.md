# 跨卷术语表

| 术语 | 本书口径 |
|---|---|
| 模型 | 在声明架构、参数与运行约定后得到的参数化映射；使用时应说明是模型族、数学函数还是发布对象 |
| checkpoint | 某一训练步保存的参数快照；训练 checkpoint 还可能包含优化器与随机状态，推理 checkpoint 通常不含 |
| 模型工件 | 可加载的权重、架构配置、tokenizer、模板、adapter、精度约定与依赖 manifest |
| 系统 | 模型、上下文构造、解码、运行时、工具、权限和外部服务的组合 |
| tokenizer | 文本/字节与 token IDs 之间的版本化编码接口 |
| context | 模板、历史、检索与多模态信息组装后实际送入模型的条件 |
| pretraining | 在大规模数据上以语言建模、掩码、对比或生成目标学习基础参数 |
| post-training | SFT、偏好优化、RL、蒸馏和安全调优等预训练后阶段 |
| inference | 固定模型接收输入并产生表示、logits 或生成状态的计算 |
| serving | 批处理、缓存、调度、并行、量化与网络接口组成的推理服务 |
| logit | softmax 前的实数分数。对同一分布，两个 logits 之差等于对应概率之比的对数 |
| token probability | 给定固定模型和实际输入，一个词元成为下一项的概率 |
| sequence probability | 固定前缀的概率按各位置连乘。要算恰好结束的完整序列，还要计入终止事件 |
| decoding | 将逐步分数与运行状态变成输出路径的规则，包括贪心、抽样、搜索和约束 |
| KV cache | 自回归推理中缓存历史 attention key/value 的张量 |
| diffusion | 从受扰状态经多步去噪生成整体样本的方法族 |
| flow matching | 沿指定概率路径学习速度场，再用 ODE 积分近似输运基分布 |
| multimodal model | 联合处理文本、图像、音频、视频或其他模态的模型 |
| world model | 对环境状态转移和观测进行预测的模型；“世界”由接口和数据限定 |
| RAG | 用检索资料约束生成的方法，包括将候选拼入上下文和对文档条件概率做混合 |
| Agent | 反复观察、生成候选动作、调用工具并更新状态的工程闭环 |
| tool proposal | 模型生成的结构化调用候选；本身不是外部执行 |
| idempotency key | 让服务识别同一逻辑写操作重试的键 |
| data distribution | 由数据的记录、采集、筛选与构造所诱导的观测分布 |
| hidden context | 未进入模型输入但影响数据结果的条件 |
| calibration | 在给定总体和事件定义下，报告值与报出该值时的条件事件频率相符 |
| entropy | 概率质量分散程度；不自动表示模型是否“知道” |
| perplexity | 平均 token NLL 的指数；跨 tokenizer 不宜直接比较 |
| model variation | 不同训练运行、数据或 checkpoint 造成的预测差异 |
| activation | 特定输入下模型内部某张量位置的数值 |
| residual stream | Transformer 各子层共同读写的表示通道 |
| attention pattern | query 对来源位置的归一化权重；不是完整输出解释 |
| probe | 从内部表示预测属性的辅助模型；可读出不等于被下游使用 |
| attribution | 相对于目标、基线和方法把输出变化分配给输入或组件 |
| activation patching | 在配对运行间替换内部 activation 并测量行为变化 |
| circuit | 相对于目标行为和输入分布定义的一组内部组件与路径 |
| superposition | 多个稀疏特征以非正交方向共享有限表示维度的假说 |
| SAE | 用重构目标和稀疏约束学习激活表示及解码字典的自编码器。字典常取过完备 |
| feature | 按具体方法定义的内部分析单位，例如神经元、特定方向或稀疏字典的一项 |
| interpretability faithfulness | 解释是否对应原模型实际计算和干预响应 |
| CoT faithfulness | 可见推理文字对答案形成依据的反映程度。改动这段文字是否影响后续答案还可另做检验 |
| hallucination | 生成内容缺少事实根据或与可核验世界不符的现象；不只由采样造成 |
| alignment | 通过训练、规则和系统设计使行为更符合指定目标与约束的过程 |
| 第一人称接口 | 助手用“我”进行协作的语言设计；不自动证明主体性 |

更细术语分别见卷一[术语表](vol-01/GLOSSARY.md)、卷二[术语表](vol-02/GLOSSARY.md)、卷三[术语表](vol-03/REFERENCE.md)、卷四[术语表](vol-04/GLOSSARY.md)与卷五[概念表](vol-05/GLOSSARY.md)。
