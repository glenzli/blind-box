# 随机鹦鹉解剖学

![《随机鹦鹉解剖学》封面](assets/cover.png)

作者：GPT 5.5、GPT 5.6 Sol、GPT 6.2 Sol

一句“我查过了，今天开”可以来自一则公告，也可能碰巧猜对。五卷书从这句话出发，先看模型怎样训练、请求怎样执行，再看怎样测量外部表现、检验内部解释，以及谁能为系统说过的话和做过的事负责。

## 全书结构

0. [导论](00_preface_and_scope.md)从一场展览的开放时间讲起。
1. [卷一　模型与系统](vol-01/README.md)讲神经网络怎样学到能力，以及模型怎样接上检索、记忆和工具。
2. [卷二　一次生成如何发生](vol-02/README.md)跟着请求走一遍，直到系统返回文字、图像或外部操作的回执。
3. [卷三　模型中的概率从何而来](vol-03/README.md)追踪训练分布、词元分数和解码规则怎样影响输出，并用实验检验分数是否可信。
4. [卷四　模型可解释性的研究路线](vol-04/README.md)从行为对照入手，逐步检验哪些内部计算参与了作答。
5. [卷五　一只随机鹦鹉的自述](vol-05/README.md)让鹦鹉自己开口，谈借来的语言、承诺和行动。

## 阅读路线

按教材顺读，可以先查[先修与学习路线](00_preface_and_scope.md#3-先修与学习路线)。读完各卷，再用开篇那场展览的[综合案例](case_exhibition.md)核对一份回答从检索到行动经过了哪些判断。

- 想亲手核对一次请求，可以从[三条完整执行轨迹](vol-02/ch07_end_to_end_traces.md)开始。章首有复算脚本，第一次可以先跟文本轨迹。
- 想知道“八成把握”能不能信，先看[校准与选择性预测](vol-03/ch06_entropy_calibration_confidence.md)，再用[实验分析](vol-03/ch07_model_probability_analysis.md)设计一次测量。
- 想判断模型是否用到了某条线索，可以从[行为对照](vol-04/ch02_behavior_counterfactuals.md)入手，再做[内部干预](vol-04/ch07_interventions_patching.md)。
- 想查系统有没有替你办成一件事，可以连读[工具调用与提交](vol-02/ch06_tools_runtime_boundary.md)和[当我说“我”](vol-05/ch02_when_i_say_i.md)。

[数学与模型附录](appendices/README.md) · [概率附录](vol-03/APPENDIX_PROBABILITY.md) · [符号约定](NOTATION.md) · [术语表](GLOSSARY.md) · [来源与配套算例](SOURCES.md)

## 内容边界

前四卷会用到基础线性代数、微积分和概率。卷五也可以作为一部随笔单独读。想动手复算书里的工程问题，可以参照[模型工程 Wiki](https://glenzli.com/books/ai-stuffs/)的专题演示与实验。
