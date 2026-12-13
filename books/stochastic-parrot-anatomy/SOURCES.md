# 来源导航

论文、技术规范和版本说明随各卷列出。

## 分卷来源

- [卷一来源说明](vol-01/SOURCE_NOTES.md)：AI 技术史、神经网络、Transformer、预训练、后训练、多模态、生成模型、Agent 与系统工程。
- [卷二资料源](vol-02/SOURCES.md)：tokenizer、Transformer 推理、解码服务、扩散/flow 与工具运行时。
- [卷三资料源](vol-03/SOURCES.md)：概率与信息论、语言建模目标、校准、不确定性和模型概率分析。
- [卷四资料源](vol-04/SOURCES.md)：归因、attention、probes、patching、circuits、SAE、训练动力学和 CoT。
- [卷五思想来源](vol-05/SOURCES.md)：随机鹦鹉隐喻、意向立场、语言使用、grounding、扩展心智与叙事身份。

## 配套算例

书中对应小节连接到可操作或离线重算的工程例子。以下三处可以直接入手。[模型工程 Wiki](https://glenzli.com/books/ai-stuffs/)

- 算一次更新怎样重新分配概率。[DPO 三候选算例](https://glenzli.com/books/ai-stuffs/posttraining-deep/#dpo-likelihood)
- 从候选排名查到答案真正引用的原文。[检索证据链](https://glenzli.com/books/ai-stuffs/retrieval-project/#rag-evidence-chain)
- 先定失败率上界，再倒推需要多少次独立试验。[零失败算例](https://glenzli.com/books/ai-stuffs/model-evaluation/#zero-failure-bound)

## 引用原则

1. 数学恒等式和书内推导由正文给出条件，不用“经典结果”掩盖缺失假设。
2. 经验工作只支持它实际研究的模型、任务、数据和协议。
3. 公司或实验室研究报告按公开报告引用，不伪装成全领域共识。
4. 快速变化的前沿章节保留年份和限制；“当前路线”不写成已经成熟的统一理论。
5. 具体产品行为、法律规则和部署接口必须以目标版本的官方资料为准，本书不提供跨版本保证。

卷四来源已覆盖截至 2026 年 7 月公开的 attribution graph、attention feature interaction、SAE 评估与审计、可识别 SAE 和 CoT monitorability 路线。它们用于展示当前研究边界，不支持“前沿模型已经被完整解释”的结论。
