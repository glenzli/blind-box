# 卷二 一次生成如何发生

从按下发送键到看见第一段文字，中间发生了什么？本卷沿一次请求查看实际输入、模型计算、选词元和流式返回。最后用三条合成轨迹核对文本生成、图像去噪和一次需要确认的日历写入。

跟读模型计算时会用到张量形状、注意力掩码和 softmax。需要补基础时，可以先看[卷一的注意力算例](../vol-01/ch03_attention_transformer_sequence_architectures.md)和[稳定 Softmax 的推导](../appendices/learning-notes/a.7_softmax_crossentropy.md)。

学完后，可以用[第七章的离线回放](ch07_end_to_end_traces.md)复查三件事。文本轨迹里，分别算出选中的词元、写入缓存的词元和实际发出的文本。图像轨迹里，按日程数出状态更新和模型评估次数。工具轨迹里，指出哪条外部回执才足以确认写入成功。

## 本卷边界

系统设计见[卷一](../vol-01/README.md)，概率与可解释性分别在[卷三](../vol-03/README.md)和[卷四](../vol-04/README.md)展开。

## 章节

### 从请求到流式文本

0. [从输入到输出：一张执行地图](ch00_from_input_to_output.md)
1. [文本、Token 与实际上下文](ch01_text_tokens_context.md)
2. [Prefill：整层状态演化与 KV 建立](ch02_prefill_forward_pass.md)
3. [从 Logits 到下一个 Token](ch03_logits_and_next_token.md)
4. [解码循环、Streaming 与终止状态机](ch04_decode_loop_streaming.md)

### 其他生成与外部提交

5. [自回归、扩散与 Flow 的可执行差异](ch05_iterative_generation.md)
6. [工具调用：Schema、权限与提交边界](ch06_tools_runtime_boundary.md)

### 逐步核对

7. [三条完整执行轨迹](ch07_end_to_end_traces.md)

跟读时可直接进入[文本轨迹](ch07_end_to_end_traces.md#72-轨迹一的固定工件)、[扩散轨迹](ch07_end_to_end_traces.md#76-轨迹二的固定工件)或[工具轨迹](ch07_end_to_end_traces.md#710-轨迹三的请求与-toolspec)。

辅助材料：[符号与术语](GLOSSARY.md) · [资料源](SOURCES.md)

## 统一步序

第 $t$ 次选择前，缓存含提示和前 $t-1$ 个输出。选出词元后，只有继续生成时，下一次前向才会写入它。首步分数由 prefill 提供，屏幕上的文字还要等反分词、停止匹配和传输。[步首状态与终止顺序](ch04_decode_loop_streaming.md#42-步首状态与-off-by-one-约定)
