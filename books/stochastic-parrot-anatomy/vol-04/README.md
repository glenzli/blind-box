# 卷四 模型可解释性的研究路线

模型是在按句法选出接收者，还是总避开最后出现的名字？两种规则可能给出同一个答案，直到换一组句子才分得出来。本卷从这样的对照出发，追问模型内部哪些计算产生了目标行为。

## 阅读前提与边界

本卷以已训练的语言模型为主。读者需要熟悉 Transformer 的前向计算、基本线性代数、微分与统计估计。遇到多模态模型、扩散过程和 Agent 时，还会说明分析对象应怎样随架构改变。所需基础见[卷一](../vol-01/README.md)和[卷三](../vol-03/README.md)。

## 怎样读一项实验

读一项实验时，先找模型版本、待解释的行为和测试输入，再看研究者改动了哪里、怎样比较结果。如果两种说法能预言不同的结果，就有了进一步检验的起点。[第零章的研究设定](ch00_what_interpretability_studies.md#01-研究设定而不是孤立图像)

想先算一遍，可以到[第十二章的人名题](ch12_evaluation_case_studies_open_problems.md#129-案例一ioi指代回路)。先用两组句子区分两种解释，再看哪一个内部节点改变了分差。

## 章节路线

- **从行为到机制**。先读第 0–2 章，把待解释行为变成可重复的观察。第 3–6 章用不同证据寻找候选位置，第 7–8 章用干预检验单个部件和组合回路。
- **从一个模型推广出去**。第 9 章把观察坐标从原始单元换成学习出的字典，因此需要评估替代误差。第 10 章再比较不同训练时点、随机种子与模型规模，检验哪些功能角色能复现。
- **从过程观察到系统评估**。第 11 章把对象换成推理文本、动作与监测信号。第 12 章可作为实验收尾手册，用案例核对证据、统计和剩余解释。

0. [可解释性究竟在研究什么](ch00_what_interpretability_studies.md)：研究对象、证据等级、可识别性与解释等价类。
1. [我们在模型内部看什么](ch01_internal_objects.md)：计算图中的张量、hook site、坐标依赖与读写路径。
2. [行为与反事实：先确认模型做了什么](ch02_behavior_counterfactuals.md)：目标指标、minimal pairs、对照分布与行为签名。
3. [梯度与输入归因](ch03_gradients_saliency.md)：局部敏感性、路径归因、遮挡、交互与 sanity checks。
4. [Attention、Residual 与 Logit Lens](ch04_attention_residual_readout.md)：路由、写入、直接读出与中间预测。
5. [Probes 与表示几何](ch05_probes_representation_geometry.md)：可解码性、control tasks、几何不变性与 causal probing。
6. [神经元、Feature 与自动解释](ch06_neurons_features_automated_explanations.md)：单位语义、反例搜索、自动说明与功能验证。
7. [Ablation、Patching 与因果追踪](ch07_interventions_patching.md)：节点干预、路径效应、off-manifold 与因果抽象。
8. [Circuits、路径与 Attribution Graphs](ch08_circuits_paths.md)：子图假说、faithfulness、completeness、替代模型与自动发现。
9. [Superposition、SAE 与稀疏表示](ch09_superposition_sparse_features.md)：字典学习、非唯一性、尺度退化、transcoder 与任务级评估。
10. [训练动力学与机制形成](ch10_training_dynamics.md)：checkpoint 对齐、机制出现、跨 seed 与跨规模稳定性。
11. [推理过程、Chain of Thought 与监测](ch11_reasoning_process_monitoring.md)：可见过程、因果忠实性、monitorability 与对抗适应。
12. [评估、案例与开放问题](ch12_evaluation_case_studies_open_problems.md)：统一评估协议、案例链、统计控制与研究边界。

辅助材料：[符号与术语](GLOSSARY.md) · [一手资料与证据状态](SOURCES.md)

观察到一段机制以后，还可以追问它能否支撑关于理解、行动或责任的判断。[卷五](../vol-05/README.md)
