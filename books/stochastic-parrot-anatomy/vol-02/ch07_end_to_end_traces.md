# 第七章 三条完整执行轨迹

下面跟踪三次请求。文字轨迹可以用预置分数逐步选出词元，图像轨迹给出每步张量形状和可手算的二维更新，日历轨迹则对照确认记录和模拟服务的回执。

把[离线复算脚本](examples/replay_traces.py)保存为 `replay_traces.py`，在文件所在目录运行 `python3 replay_traces.py`。脚本只用 Python 标准库，结果会以 JSON 打印在终端。

第一次可以先看 `text.cache_final_length`。[词元选择表](#74-轨迹一逐-token-decode)最后一行选中 EOS（编号 `18`），生成到此结束，缓存仍为 `16`。接下来可用 `diffusion.z1` 核对[二维去噪的中间向量](#78-轨迹二的二维数值内核)，再用 `calendar.timeout_reconciliation.if_commit_recovered` 核对[提交后响应丢失的结果](#715-轨迹三的失败注入)。

## 7.1 轨迹记录格式

三条轨迹使用同一事件外壳：

~~~json
{
  "trace_id": "trace-text-001",
  "event_id": "e05",
  "parent_event_id": "e04",
  "component": "decoder",
  "event_type": "token.selected",
  "logical_step": 1,
  "payload": {}
}
~~~

顺序编号表示每条合成轨迹的一种合法排列。要还原异步系统的时序，还需查组件内序号和跨组件依赖。张量事件要保存形状、数据类型和逻辑位置，可附摘要。工具事件还要保存提交状态。

## 7.2 轨迹一的固定工件

用户请求：

> 天空为什么是蓝色？

使用[第一章的合成模板与 tokenizer](ch01_text_tokens_context.md#16-一个可手算的输入夹具)。词表在原 14 项上增加：

| ID | token |
|---:|---|
| 14 | 空气分子 |
| 15 | 使蓝光 |
| 16 | 比红光更易散射 |
| 17 | 。 |
| 18 | EOS |
| 19 | reserved |

模型与解码配置固定为：

~~~text
model_id = toy-decoder-v1
B = 1, L = 2, d = 8
H_q = 2, H_kv = 1, d_h = 4
vocabulary_size = 20
dtype = float32
strategy = greedy
processor_order = [
    control_token_mask,
    minimum_length_eos_mask,
    grammar_mask,
    repetition_transforms,
    temperature_disabled,
    truncation_disabled
]
minimum_output_tokens = 1
max_output_tokens = 8
model_context_limit = 32
stop_sequences = []
~~~

本轨迹以预置 logits 作为模型前向的输出。首步取第 7.3 节表中的三项，各后续步取第 7.4 节表中所列的最高项，未列项一律设为 $-1$。未启用的 grammar、惩罚等处理器保持分数不变。这给出可直接重放的 greedy 输入，张量形状依合成模型配置核对。

## 7.3 轨迹一：请求到首 Token

### 阶段 A：确定输入

模板渲染为：

~~~text
<bos><system>简洁回答</system><user>天空为什么是蓝色？</user><assistant>
~~~

tokenizer 输出：

~~~text
input_ids      = [[1, 2, 7, 3, 4, 8, 9, 10, 11, 12, 5, 6]]
attention_mask = [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]
position_ids   = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]]
~~~

此时有效长度 $m=12$。输入事件是：

| 事件 | 组件 | 关键 payload |
|---|---|---|
| e00 request.accepted | gateway | request ID、模型不可变 ID |
| e01 context.rendered | application | template v1、rendered byte length |
| e02 input.tokenized | tokenizer | 上述三张量、tokenizer v1 |
| e03 prefill.started | scheduler | batch slot、logical length 12 |

### 阶段 B：Prefill 张量

embedding 输出形状是 [1,12,8]。每一层的形状账本为：

| 层内对象 | 第 0 层 | 第 1 层 |
|---|---|---|
| residual in | [1,12,8] | [1,12,8] |
| Q | [1,2,12,4] | [1,2,12,4] |
| K/V | 各 [1,1,12,4] | 各 [1,1,12,4] |
| score（逻辑形状） | [1,2,12,12] | [1,2,12,12] |
| residual out | [1,12,8] | [1,12,8] |

prefill 完成后的 cache 是：

~~~text
layer 0: K[1,1,12,4], V[1,1,12,4], positions 0..11
layer 1: K[1,1,12,4], V[1,1,12,4], positions 0..11
next_logits: [1,20]
~~~

首步原始 logits 的前三名为：

| token ID | token | raw logit |
|---:|---|---:|
| 14 | 空气分子 | 4.20 |
| 15 | 使蓝光 | 3.80 |
| 17 | 。 | 1.10 |

控制 mask 禁止 0、1、2、3、4、5、6、19；minimum-length mask 暂时禁止 EOS 18。其余处理器不改变前三名，greedy 选择 14。

| 事件 | 组件 | 关键 payload |
|---|---|---|
| e04 prefill.completed | model | cache length 12、raw logits [1,20] |
| e05 token.selected | decoder | step 1、ID 14、greedy argmax |
| e06 stream.delta | transport | seq 0、“空气分子”的 UTF-8 字节 |

e05 后、第一次 decode 前，已选输出数是 1，cache 仍长 12。见[第四章的步首约定](ch04_decode_loop_streaming.md#42-步首状态与-off-by-one-约定)。

## 7.4 轨迹一：逐 Token Decode

token 14 作为位置 12 的新输入进入两层模型。每层新 Q 为 [1,2,1,4]，新 K/V 各为 [1,1,1,4]；attention 读取旧 12 项与当前项，逻辑 score 为 [1,2,1,13]。完成后 cache 长 13，得到第二步 logits。

完整选择账本如下：

| 选择步 $t$ | 步首 cache 长度 | raw top-1 | logit | 选择 | 是否 decode | decode 后 cache |
|---:|---:|---:|---:|---|---|---:|
| 1 | 12 | 14 | 4.20 | 14 空气分子 | 是 | 13 |
| 2 | 13 | 15 | 5.00 | 15 使蓝光 | 是 | 14 |
| 3 | 14 | 16 | 4.70 | 16 比红光更易散射 | 是 | 15 |
| 4 | 15 | 17 | 5.30 | 17 。 | 是 | 16 |
| 5 | 16 | 18 | 6.00 | 18 EOS | 否 | 16 |

每次普通 token 都按以下事件对出现：

~~~text
token.selected(step=t)
stream.delta(sequence_no=t-1)
decode.started(consuming=y_t, position=cache_length)
decode.completed(new_cache_length=cache_length+1)
~~~

EOS 是例外：它被选择后直接终止，不显示，也不为再下一步建立 cache。最终返回：

> 空气分子使蓝光比红光更易散射。

终态事件为：

~~~text
e21 token.selected(step=5, id=18)
e22 generation.draining(finish_reason=eos)
e23 response.completed(sequence_no=4, output_tokens_selected=5,
                       output_tokens_returned=4)
e24 resources.released(cache_final_length=16)
~~~

## 7.5 轨迹一的复现断言

对照阶段 A 检查完整输入张量，对照选择账本检查原始分数、选中序列与各层缓存长度。输出流应有四个按序排列的文本 delta 和一个终态事件，资源只释放一次。最后一个选中 token 是 EOS，因此已选数是 $5$，返回数与写入缓存的输出数都为 $4$。

若输入 IDs 相同但 e04 logits 已不同，检查模型/数值路径；若 raw logits 相同而选择不同，检查处理器与 tie-break；若 token 相同而字节不同，检查 tokenizer decoder 与 transport。

## 7.6 轨迹二的固定工件

文本到图像请求：

> 雨夜车站，一把留在长椅上的红伞，纪实摄影。

固定配置：

~~~text
text_encoder_id = toy-text-encoder-v2
denoiser_id = toy-latent-denoiser-v3
vae_id = toy-vae-v1
prediction_type = epsilon
latent_shape = [1,4,64,64]
latent_dtype = float32
image_shape = [1,3,512,512]
schedule = [999,749,499,249,0]
sampler = ddim-v1
eta = 0
guidance_scale = 5.0
seed = 314159
prng = Philox4x32-10
normal_transform = box-muller-v1
negative_prompt = ""
~~~

这些教学标识用于核对接口和形状。轨迹从计数器 0 开始，示意由 Philox 与 Box–Muller 生成初始潜变量。位级重放还需给出整数到浮点样本的映射、生成次序和数值实现。第 7.8 节给出可直接重放的二维输入。

## 7.7 轨迹二：条件、去噪与像素

正提示和空的负提示分别套用同一模板，分词后填充到 12 个位置。空提示仍含模板中的控制 token。将负、正两行的 ID 和 attention mask 各拼成 [2,12]，mask 在实际 token 处为 1，在补齐位置为 0。编码器输出 [2,12,768]，按行拆出：

~~~text
conditional_embedding   c_pos: [1,12,768]
unconditional_embedding c_neg: [1,12,768]
~~~

初始状态为 $z_{999}$，形状 [1,4,64,64]。为一次 CFG 网络评估，运行时构造：

~~~text
latent_batch:    [2,4,64,64]  # same z_t duplicated
condition_batch: [2,12,768]   # c_neg followed by c_pos
timestep_batch:  [2]
epsilon_batch:   [2,4,64,64]
~~~

把输出拆为 $\epsilon_{neg},\epsilon_{pos}$，组合

$$
\widehat\epsilon
=\epsilon_{neg}+5.0(\epsilon_{pos}-\epsilon_{neg}),
$$

再由 DDIM scheduler 更新整个 [1,4,64,64] 潜变量。

| 事件 | 状态输入 | 网络输出 | scheduler 输出 |
|---|---|---|---|
| d00 condition.encoded | text IDs、attention mask，各 [2,12] | embeddings [2,12,768] | 不适用 |
| d01 latent.initialized | seed/counter | 不适用 | $z_{999}$ |
| d02 denoise.updated | $z_{999},999$ | $\epsilon$ [2,4,64,64] | $z_{749}$ |
| d03 denoise.updated | $z_{749},749$ | 同形 | $z_{499}$ |
| d04 denoise.updated | $z_{499},499$ | 同形 | $z_{249}$ |
| d05 denoise.updated | $z_{249},249$ | 同形 | $z_0$ |
| d06 vae.decoded | $z_0$ [1,4,64,64] | pixels [1,3,512,512] | 不适用 |
| d07 image.encoded | postprocessed pixels | PNG bytes | result object |
| d08 response.completed | image reference | 不适用 | FINISHED |

这里有四次合批去噪前向，每次给出两份分支预测。时间索引 0 的潜状态直接交给 VAE。每步都更新整个潜状态，d03 的预览会替换 d02 的画面。若提供预览，可用整帧替换事件或带 step ID 的对象。

## 7.8 轨迹二的二维数值内核

完整潜变量太大，不适合手算。另取二维 DDIM 子夹具检查 scheduler：

~~~text
alpha_bar[2] = 0.25
alpha_bar[1] = 0.64
alpha_bar[0] = 1.00
z_2 = (1.0, -1.0)
epsilon_2 = (0.2, -0.1)
epsilon_1 = (0.1, -0.2)
sigma = 0
~~~

第 2 步恢复

$$
\widehat z_0^{(2)}
=\frac{z_2-\sqrt{0.75}\,\epsilon_2}{0.5}
\approx(1.653590,-1.826795).
$$

确定性 DDIM 更新到时刻 1：

$$
z_1
=0.8\widehat z_0^{(2)}+0.6\epsilon_2
\approx(1.442872,-1.521436).
$$

再用 $\epsilon_1$：

$$
\widehat z_0^{(1)}
=\frac{z_1-0.6\epsilon_1}{0.8}
\approx(1.728590,-1.751795).
$$

因为 $\bar\alpha_0=1$，最终 $z_0=\widehat z_0^{(1)}$。实现可在声明容差内比较这三个向量。若结果不同，问题位于 scheduler 或参数化，无需先分析图像语义。

## 7.9 轨迹二的复现断言

图像轨迹应保持两份条件的 batch 顺序，在日程的前四个时刻评估网络，终点 $0$ 直接进入解码。$\eta=0$ 时，参考采样器只在初始化消费高斯噪声。二维夹具分别核对两个 $\widehat z_0$ 和中间的 $z_1$，借此定位误差进入 scheduler 的哪一步。

## 7.10 轨迹三的请求与 ToolSpec

固定运行时：

~~~text
clock = 2026-07-19T14:00:00+08:00
timezone = Asia/Shanghai
subject = user-42
tenant = workspace-42
capabilities = [calendar.read, calendar.write:cal_42_primary]
~~~

第一次和第二次模型调用还固定：

~~~text
model_id = toy-tool-decoder-v1
template_id = toy-tool-template-v1
tokenizer_id = toy-tool-tokenizer-v1
L = 2, d = 16
H_q = 4, H_kv = 2, d_h = 4
vocabulary_size = 256
dtype = float32
strategy = greedy_with_json_grammar
~~~

用户请求：

> 明天上午九点提醒我带护照，提交前让我确认。

运行时只向模型提供 calendar.create_event@v1：

~~~json
{
  "name": "calendar.create_event",
  "version": "v1",
  "side_effect_class": "write",
  "input_schema": {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "properties": {
      "calendar_id": {"type": "string", "enum": ["primary"]},
      "title": {"type": "string", "minLength": 1, "maxLength": 80},
      "local_date": {"type": "string", "format": "date"},
      "local_time": {
        "type": "string",
        "pattern": "^(?:[01][0-9]|2[0-3]):[0-5][0-9]$"
      },
      "duration_minutes": {"type": "integer", "minimum": 1, "maximum": 1440}
    },
    "required": [
      "calendar_id", "title", "local_date",
      "local_time", "duration_minutes"
    ],
    "additionalProperties": false
  }
}
~~~

## 7.11 轨迹三：第一次模型调用

模板序列化系统指令、ToolSpec、请求收到时的本地日期与时区，以及用户消息。运行时另外保留原始参考时钟，以核对“明天”对应的日期。

~~~text
model_call_id = mc_01
input_token_count = 86
input_ids_shape = [1,86]
residual_shape = [1,86,16]
per_layer_kv_shape = K/V [1,2,86,4]
raw_logits_shape = [1,256]
prefill_cache_length = 86
generated_proposal_tokens = 27
finish_reason = tool_proposal_complete
~~~

模型产生的原始 arguments bytes 解析为：

~~~json
{
  "calendar_id": "primary",
  "title": "带护照",
  "local_date": "2026-07-20",
  "local_time": "09:00",
  "duration_minutes": 10
}
~~~

到这里没有日历事件。状态仍是 PROPOSED。

| 事件 | 组件 | 状态/结果 |
|---|---|---|
| t00 model.started | model runtime | model call mc_01 |
| t01 proposal.generated | decoder | proposal p_01、27 tokens |
| t02 proposal.parsed | JSON parser | PARSED |
| t03 schema.validated | validator | Draft 2020-12、VALIDATED |

## 7.12 轨迹三：规范化、授权与确认

通过结构校验后，规范化器会检查日期是否实际存在，再用参考时钟和时区解析时间。它把 `primary` 解析为当前工作区中用户的主日历 `cal_42_primary`，得到 Invocation：

~~~json
{
  "invocation_id": "inv_01",
  "tool": "calendar.create_event@v1",
  "normalized_arguments": {
    "calendar_id": "cal_42_primary",
    "title": "带护照",
    "start": "2026-07-20T09:00:00+08:00",
    "duration_minutes": 10
  },
  "subject": "user-42",
  "required_capability": "calendar.write:cal_42_primary"
}
~~~

授权通过后进入 AUTHORIZED，等待用户确认。界面显示“在主日历创建‘带护照’，2026 年 7 月 20 日 09:00–09:10（Asia/Shanghai）。本次只创建事件，未设置或核验提醒。”确认通过才进入 PREPARED。

~~~text
confirmation_id = confirm_01
expires_at = 2026-07-19T14:05:00+08:00
invocation_digest = H(Encode(tenant, subject, tool, normalized_arguments, expires_at))
expected_invocation_digest = 97b96baccb335fb75de816d78b6f99ea00377acc0f0426e3e48e6fa2872363a5
decision = approve
~~~

本算例将字段依次装入 JSON 数组，对象内按键排序，省去多余空白，不加尾部换行。中文直接编码为 UTF-8，`H` 取 SHA-256。执行前按实际调用重新计算摘要，核对有效期和当前授权。用户若改时间，须用新参数重新确认。

| 事件 | 状态 | 关键 payload |
|---|---|---|
| t04 invocation.normalized | VALIDATED | reference clock、timezone、resolved calendar ID |
| t05 authorization.allowed | AUTHORIZED | subject、capability、scope |
| t06 confirmation.requested | AUTHORIZED | invocation digest、expires_at |
| t07 confirmation.approved | PREPARED | matching digest |

## 7.13 轨迹三：执行与提交

运行时生成幂等键：

~~~text
scope = workspace-42/user-42/cal_42_primary
tool_version = calendar.create_event@v1
idempotency_key = req-42:create-event:1
request_digest = H(Encode(tenant, tool_version, normalized_arguments))
~~~

这条成功轨迹只进行一次外部写入。外部服务返回：

~~~json
{
  "status": "ok",
  "event_id": "evt_6K2",
  "committed_at": "2026-07-19T14:00:04+08:00",
  "start": "2026-07-20T09:00:00+08:00"
}
~~~

本夹具的外部服务约定，以上结果明确确认事件已提交。提交时间是回执中的 `committed_at`，运行时读到回执后才得知这个事实。

| 事件 | 状态 | 是否已有副作用 |
|---|---|---|
| t08 invocation.started | EXECUTING | 尚未确认 |
| t09 external.commit_confirmed | COMMITTED | 是，evt_6K2 已存在 |
| t10 result.encoded | OBSERVED | 是，运行时已把回执编码为 tool message |

若运行时在 t09 获知提交后、第二次模型调用开始前处理取消，可以跳过总结，将请求标为 CANCELLED。t10 尚未发生时，工具停在 COMMITTED。t10 已发生时，工具处于 OBSERVED。两种情况下事件都已提交，恢复查询可用 `evt_6K2` 定位它。

## 7.14 轨迹三：第二次模型调用

运行时把原消息、模型 Proposal 和 tool result 重新渲染：

~~~text
model_call_id = mc_02
input_token_count = 132
input_ids_shape = [1,132]
residual_shape = [1,132,16]
per_layer_kv_shape = K/V [1,2,132,4]
raw_logits_shape = [1,256]
tool_call_id = p_01
tool_result_status = ok
tool_result_event_id = evt_6K2
~~~

引擎可复用重新渲染后完全匹配、且符合第 2.9 节条件的前缀 cache。新增的 assistant 调用与 tool message 仍须进入第二次模型调用。此工具只报告创建了日历事件，返回值没有提供提醒设置。

第二次调用返回：

> 已在主日历添加“带护照”，时间是 2026 年 7 月 20 日 09:00–09:10。这次只创建了事件，没有为它另设提醒。

| 事件 | 组件 | 结果 |
|---|---|---|
| t11 model.started | model runtime | mc_02、132 input tokens |
| t12 text.delta | transport | 有序自然语言片段 |
| t13 response.completed | runtime | finish reason EOS |
| t14 trace.closed | tracing | external commit = true |

总结来自 tool result，t09 记录了运行时获知外部日历已经提交的事实。

## 7.15 轨迹三的失败注入

同一个 fixture 应运行四个失败分支：

1. **额外字段。** 让夹具返回一个超出 schema 的字段。断言验证进入 VALIDATION_REJECTED，授权和执行均未发生。
2. **确认不匹配。** 让测试的确认摘要和待执行调用摘要不同。断言授权层拒绝使用原确认，后续执行需要重新确认。
3. **超时，后来确认未提交。** 本地先记 OUTCOME_UNKNOWN。取得可信的未提交结果后，本次尝试转为 FAILED_BEFORE_COMMIT。授权、确认和剩余预算都允许时，可按同一幂等键重试。
4. **提交后响应丢失。** 本地超时后先记 OUTCOME_UNKNOWN。以同一键查询并确认 `evt_6K2` 已提交，再转为 COMMITTED。查账单独计一次读取，原写入只执行一次。

## 7.16 三条轨迹的状态对照

| 问题 | 文本轨迹 | 扩散轨迹 | 工具轨迹 |
|---|---|---|---|
| 连续返回什么 | 按序追加的安全字节 | 可整体替换的画面预览 | 提交状态与随后生成的文本 |
| 如何独立核对 | 所选词元、缓存与事件序号 | 潜变量、像素与文件字节 | 调用摘要、外部回执与后续模型输入 |
| 何时到达终点 | EOS 后排空安全字节 | 日程结束并完成媒体编码 | 运行时确认工具状态，请求再单独终止 |

## 7.17 第一次分歧算法

对具有同一记录契约的轨迹 $A,B$，先按模型调用、逻辑步骤和事件类型对齐。再用一致的拓扑次序比较：

~~~text
for each aligned event key in stable topological order:
    assert event is present in both traces
    compare event type and parent relation after identity mapping
    compare immutable artifact IDs
    compare discrete state exactly
    compare tensors under declared tolerance
    compare RNG counter before random choice
    compare external commit status and business result
    stop at the first failed comparison
~~~

首个分歧为追查提供起点。若轨迹有并行分支，后续差异是否由此引起仍要看依赖边。独立环境的新外部资源可能具有不同的服务端 ID，此时按操作与结果对齐。跨范式比较以各自的状态、更新和终止契约为准。

文本算例把每一步的分数预先给定，只跟踪贪心选择得到的一条路径。如果改用抽样，要知道读者最终看到那句话的概率，还得考虑哪些路径与停止条件？[卷三导论](../vol-03/ch00_why_probability.md)从这里区分基础模型给出的概率、解码结果和系统交付。
