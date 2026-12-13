# 卷三 模型中的概率从何而来

卷二跟踪一次生成。本卷从模型见过的训练记录讲起，看它为什么给词元不同的分数，解码又怎样重新分配概率。到了实际服务，还要用重复试验来判断一个答案有多常出现、一个分数有多可信。

研究一个回答出现的概率，起点是[条件概率与链式分解](APPENDIX_PROBABILITY.md#a2-条件概率与链式分解)。看到多次运行的结果后，再用[样本均值与标准误差](APPENDIX_PROBABILITY.md#a7-monte-carlo标准误差与中心极限定理)判断估计有多精确。所需的概率工具都可在附录中随用随查。

学完本卷，可以拿一个明确的请求写出要估计的事件和条件。在有完整词元分数时，沿生成路径计算事件概率。在只能观察接口返回时，选择独立试验单位、说明分母，并报告频率及其区间。

## 章节

0. [为什么确定的机器仍使用概率语言](ch00_why_probability.md)：六层概率对象与四类变异。
1. [世界、数据与隐上下文](ch01_world_data_hidden_context.md)：选择过程、经验分布、隐变量混合与观测等价。
2. [学习条件分布](ch02_learning_distributions.md)：总体/经验风险、严格适当对数损失与 KL 投影。
3. [Logits、Token 概率与序列事件](ch03_logits_sequence_probability.md)：softmax 等价类、EOS、候选与语义推前分布。
4. [解码怎样诱导输出分布](ch04_decoding_transforms_distribution.md)：逐步随机核、截断、约束、搜索、过滤与扩散路径。
5. [训练随机性、参数变异与系统非确定性](ch05_training_randomness_model_variation.md)：训练运行分布、方差分解与复现层级。
6. [熵、Proper Score、校准与选择性预测](ch06_entropy_calibration_confidence.md)：校准层级、ECE 反例、semantic entropy 与 risk-coverage。
7. [模型概率的实验分析](ch07_model_probability_analysis.md)：estimand、Monte Carlo、相关样本、配对/层级 bootstrap 与漂移估计。
8. [概率分析的识别边界](ch08_limits_probability_language.md)：真值、语义、因果、分布外和反馈回路的边界。

辅助材料：[概率与估计的最小工具箱](APPENDIX_PROBABILITY.md) · [符号与术语](REFERENCE.md) · [资料源](SOURCES.md)

## 按问题找章节

- 想知道为什么调温度会换掉答案，读[分数与概率](ch03_logits_sequence_probability.md#31-softmax-只识别相对-logit)和[温度的作用](ch04_decoding_transforms_distribution.md#42-temperature-是指数族尺度变换)。
- 想比较两个训练配方，先读[学习目标](ch02_learning_distributions.md#21-自回归似然与加权经验风险)和[运行间变异](ch05_training_randomness_model_variation.md#51-训练结果是算法与环境的函数)，再做[多检查点实验](ch07_model_probability_analysis.md#711-多-checkpoint-与层级-bootstrap)。
- 想检验一个服务报出的“八成把握”，先读[校准](ch06_entropy_calibration_confidence.md#66-强校准类别校准与置信校准)，再查[开放问答试验](ch07_model_probability_analysis.md#718-做一次开放问答试验)和[迁移条件](ch08_limits_probability_language.md#85-输入变了分数却没有变)。
