# 第四章 解码循环、Streaming 与终止状态机

一个 token 选出后，可能把字节交给界面，也可能让循环立刻结束。若客户端此时取消，设备还可能在计算下一步。下面分别跟踪模型计算、文字交付与请求终态。

## 4.1 请求生命周期

下图列出一次文本请求允许的状态转移。

```text
CREATED -> QUEUED -> PREFILLING -> DECODING -> DRAINING -> FINISHED
CREATED / QUEUED / PREFILLING / DECODING / DRAINING -> FAILED
CREATED / QUEUED / PREFILLING / DECODING / DRAINING
    -> CANCEL_REQUESTED -> CANCELLED
```

运行时可以先登记取消，设备则可能继续当前计算，直到可安全清理的位置。各状态的含义如下。

| 状态 | 已成立的事实 | 允许的下一动作 |
|---|---|---|
| `CREATED` | 请求对象已创建 | 验证、拒绝、入队 |
| `QUEUED` | 尚未占用模型执行槽 | 调度 prefill、取消、超时 |
| `PREFILLING` | 正计算提示 cache | 完成、失败、登记取消 |
| `DECODING` | 至少有下一步 logits 或在计算下一步 | 选择、decode、登记取消 |
| `DRAINING` | 不再选择 token，仍有安全字节或终态事件待处理 | 排入终态、连接失败、登记取消 |
| `CANCEL_REQUESTED` | 取消已被接受但资源可能仍在执行 | 到安全点清理 |
| `FINISHED` | 正常终止原因已固定 | 只允许读取结果 |
| `CANCELLED` | 取消终态已固定 | 只允许读取部分结果/元数据 |
| `FAILED` | 错误终态已固定 | 只允许读取错误/部分结果 |

`FINISHED`、`CANCELLED`、`FAILED` 互斥且不可逆。进入任一终态后，不得再发送普通文本增量。

## 4.2 步首状态与 off-by-one 约定

设提示为 $x_{1:m}$，已经选出的输出为 $y_{1:t-1}$。第 $t$ 次选择之前定义：

```text
StepState_t = {
    cache,                  # covers x[1:m] + y[1:t-1]
    raw_logits_t,           # next-token logits for the same prefix
    decoder_state_t,
    detokenizer_state_t,
    stop_buffer_t,
    stream_sequence_number,
    lifecycle = DECODING
}
```

把原始 logits 在完整词表上归一化，可得到基础模型的条件分布

$$
p_\theta(y_t\mid x_{1:m},y_{1:t-1}).
$$

实际选择规则还包括第三章的处理器和选择器。选择 $y_t$ 后有两条路径：

1. 若 EOS、停止串、长度、取消或错误使请求终止，不需要再计算 $z_{t+1}$；
2. 若继续，`decode_one` 把 $y_t$ 的 K/V 追加到逻辑槽 $m+t-1$，并返回 $z_{t+1}$。从零开始连续编号时，位置 ID 等于逻辑槽号。其他位置规则使用 cache 约定的下一位置描述。

“已选 token 数”可以比“cache 中输出 token 数”多 $1$。若当前 token 导致终止，这个差值会保留到计算结束。事件记录应区分 `token.selected(t)` 与 `decode.completed(t)`。

## 4.3 完整的单路径循环

下面的参考循环采用 EOS、字节停止串、语法、长度和运行时信号。输出计数包括已选控制 token，上下文上限约束提示长度与已选输出数之和。

```text
function generate(request):
    stream = init_ordered_stream()
    resources = new_resource_owner()
    try:
        normalized = normalize_request(request)
        transition(CREATED, QUEUED)
        inputs = assemble_input(normalized)
        check_cancel_or_deadline()
        transition(QUEUED, PREFILLING)
        logits, cache = prefill(inputs, resources)
        decoder = init_decoder_state(normalized.generation_config)
        text = init_incremental_detokenizer()
        stopper = init_stop_matcher(normalized.stop_sequences)
        transition(PREFILLING, DECODING)

        selected_count = 0
        if grammar_requires_termination(decoder.grammar_state):
            finish_reason = "grammar_complete"
        else:
            finish_reason = limit_reason(selected_count, inputs.valid_length, normalized)
        while finish_reason is none:
            check_cancel_or_deadline()
            token, decision_record = propose_selection(logits, decoder)
            register_selection_or_raise(token, decision_record)
            decoder.consume_selection(token, decision_record)
            selected_count += 1

            if token_is_eos(token):
                finish_reason = "eos"
                break

            safe_bytes, stop_hit = stopper.push(text.push(token))
            stream.enqueue_delta_if_active(safe_bytes)
            if stop_hit:
                finish_reason = "stop_sequence"
            elif grammar_requires_termination(decoder.grammar_state):
                finish_reason = "grammar_complete"
            else:
                finish_reason = limit_reason(
                    selected_count, inputs.valid_length + selected_count, normalized
                )
            if finish_reason is not none: break

            check_cancel_or_deadline()
            logits, cache = decode_one(token, cache, position=cache.next_position)
            record decode.completed(cache.logical_length)

        check_cancel_or_deadline()
        transition(DECODING, DRAINING)
        if finish_reason == "stop_sequence":
            text.discard_pending_after_stop()
            stopper.discard_from_first_match()
        else:
            safe_bytes, final_stop_hit = stopper.push(text.finish())
            stream.enqueue_delta_if_active(safe_bytes)
            if final_stop_hit:
                finish_reason = "stop_sequence"
                stopper.discard_from_first_match()
            else:
                stream.enqueue_delta_if_active(stopper.flush_unmatched_suffix())
        check_cancel_or_deadline()
        return stream.finish_once(FINISHED, finish_reason)
    catch CancelRequested:
        discard_pending_output()
        return stream.finish_once(CANCELLED, "cancelled")
    catch ExecutionError as error:
        discard_pending_output()
        return stream.finish_once(FAILED, error.reason)
    finally:
        resources.release_once_at_safe_point()
```

首次选择前先检查语法是否已经要求终止，例如协议要求一到接受状态就交付、而空串已合法。否则 `limit_reason` 先查输出预算，再查上下文上限。以第七章长度为 12 的有效提示为例，将输出预算设为 0 时，参考循环仍完成 prefill，缓存逻辑长度仍为 12，选中词元数和普通增量数都是 0。若语法没有要求立即结束，且运行没有遇到取消和超时，唯一的终态事件序号为 0，原因是 `max_output_tokens`。正常终止时，反分词器排出的尾部仍须经过停止匹配。若已命中停止串，则直接丢弃从匹配起点开始的内容，包括尚未完成的字符尾部。

取消、超时、选择登记、增量入队和终态入队由同一状态协调器裁决。`propose_selection` 只准备候选和本步对应的新随机状态，选中历史与随机游标在选择登记成功后才推进。若取消先被登记，`register_selection_or_raise` 抛出 `CancelRequested`。若先到截止时刻，则抛出带 `deadline_exceeded` 的 `ExecutionError`。两种情况都不会增加已选计数。已登记的取消也阻止新 delta 入队，之前入队的 delta 仍按序交付。入队函数跳过空字节片段。deadline 进入 `FAILED` 并保留 `deadline_exceeded`。出错时保留已入队的安全前缀，丢弃尚未提交的尾部。`finish_once` 在同一次裁决中检查已登记的取消和截止时刻，再固定终态并追加终态事件。已经固定的终态不会被迟来的取消改写。若连接已断，终态可只保留在服务端。设备计算到安全点后释放模型资源。启用 token ID 停止序列时，应在反分词前暂存仍可能构成停止序列的 token 后缀。

## 4.4 单 token decode 的模型转移

在第 $t$ 个 token 被选出且生成继续时，模型入口只有一个新位置：

```text
new_input_id : int[B_active, 1]
position     : int[B_active, 1]
old_cache    : per-sequence lengths m_b+t_b-1
```

这里只把本轮仍在生成的请求组成 active batch。第 $\ell$ 层为每个样本 $b$ 计算新位置的 query、key、value；query 读取该样本本层旧 K/V 与当前新 K/V，当前 key/value 写到逻辑位置 $m_b+t_b-1$。不同样本可有不同 cache 长度，分页表或 sequence ID 必须保持归属。所有层完成后，新隐藏状态投影为下一步 logits。

若层数为 $L$、KV 头数为 $H_{kv}$、头维度为 $d_h$，每选出并处理一个普通 token，逻辑 cache 增加

$$
2LH_{kv}d_h
$$

个标量。总缓存量随已处理上下文长度线性增长。物理分页、连续批处理和设备并行属于卷一的服务实现；本章只要求这些优化保持逻辑 token 顺序和 cache 不变量。系统背景见[资料源](SOURCES.md#cache-管理与连续批处理)。

## 4.5 增量反分词器

反分词器维护自己的字节状态：

```text
DetokenizerState = {
    token_history_suffix,
    undecoded_bytes,
    normalization_or_cleanup_state
}
```

例如 UTF-8 的“蓝”由 `E8 93 9D` 三个字节组成。若两个 token 依次产生 `E8 93` 和 `9D`，第一个还不能显示字符。某些 tokenizer 处理空格时也依赖相邻 token。在采用同一清理规则并正常结束时，所有增量与最后排出的尾部应与批量反分词相容。

$$
\operatorname{concat}(\text{all detokenized chunks},\text{flushed suffix})
=\operatorname{Decode}(y_{1:T})
$$

这里比较的是停止匹配和传输之前的反分词结果。比较时也须沿用相同的控制 token 过滤规则。

## 4.6 停止串必须跨 token 匹配

停止条件分为 token 级与字节/文本级：

- EOS、特殊结束 token：选择后立即终止，通常不显示；
- stop token sequence：在 token ID 流上匹配；
- stop byte/string sequence：在增量反分词后的字节流上匹配；
- grammar acceptance：由约束自动机决定；
- 长度、deadline、取消与错误：由运行时决定。

停止串必须是非空的合法 UTF-8 字符串。反分词器按字节顺序读取，每读完一个合法字符，就把该字符的编码交给停止匹配器。缓冲区保留仍可能延伸为停止串的最长后缀，之前的字节可以发送。读到非法编码，或正常排空时还有残缺字符，请求以 `text_decode_error` 结束。匹配成功后，余下字节不再处理。[UTF-8 编码规则](https://www.rfc-editor.org/rfc/rfc3629.html#section-3)

可手算夹具如下：

```text
token 101 -> bytes "AB"
token 102 -> bytes "CD"
stop sequence = "BCD"
```

选择 token 101 后，`A` 可以发送，`B` 必须留在 stop buffer；选择 token 102 后，缓冲成为 `BCD` 并完整命中，三个停止字节均不发送。最终返回 `A`。若服务在第一次选择后发送 `AB`，它就无法在不要求客户端回滚的情况下隐藏停止串。

多个停止串可能在同一批新增字节中匹配。参考规则按流中的位置逐字节考察，取最早结束的匹配，同一结束位置取最长，仍并列时按配置顺序。这样一次交付长字节块或分开交付多块，会选中同一个停止点。

## 4.7 有序流式协议

模型选择、服务发送和客户端绘制是三条不同时间线。一个最小协议可以发送：

```text
response.start(request_id, model_snapshot)
response.delta(sequence_no=0, bytes=...)
response.delta(sequence_no=1, bytes=...)
...
response.completed(sequence_no=N, finish_reason, usage)
```

不变量是：

1. `sequence_no` 严格递增且在请求内唯一；
2. delta 的拼接顺序由序号决定，不由网络到达时间猜测；
3. 终态事件最多一个，并位于所有普通 delta 之后；
4. 重连若允许重放，客户端按 `(request_id, sequence_no)` 去重；
5. 部分连接断开不应被记录成模型 EOS。

客户端绘制还可能按帧合并多个 delta，所以肉眼看到的停顿不能推出 token 选择的时间间隔。性能字段应分别记录 queue、prefill、decode、stop-buffer 与网络发送时间。

## 4.8 背压与缓冲上限

当客户端读取速度低于生成速度，服务有三种基本选择：

1. 暂停调度该请求的后续 decode；
2. 继续生成并在服务器缓冲；
3. 超过缓冲上限后取消或失败。

第一种降低资源利用率但限制内存；第二种维持模型吞吐，却需要有界缓冲；第三种必须给出独立于模型停止的 finish/error reason。实现不能无限增长网络缓冲，也不能在丢弃 delta 后仍声称返回了完整文本。

若请求被调度器暂挂或 KV 被换出，逻辑 `StepState` 不变。恢复后必须在同一 token、位置、解码状态和 RNG 游标继续。物理 preemption 不是一次新的生成。

## 4.9 取消的精确语义

取消至少有三个时刻：

1. **已请求**：客户端或系统控制器发出取消；
2. **已观察**：网关/调度器把请求标记为 `CANCEL_REQUESTED`；
3. **已生效**：不再安排模型步骤，终态成为 `CANCELLED`。仍在使用的设备资源等到安全点再释放。

GPU kernel 通常不能在任意指令处由业务请求单独回滚。取消发生在 prefill 或 decode 执行中时，本次 kernel 可能完成；其结果应被丢弃，不能在取消终态后继续发送。客户端断开连接也不必自动等价于取消：服务可能为了缓存、计费或后台任务继续执行，协议必须明确。

deadline 是时间策略触发的独立终止原因，不是用户取消。实现内部可以复用同一安全点与资源清理机制，但外部终态必须保留 `deadline_exceeded`，不能改写成 `cancelled`。纯文本取消只影响计算与返回字节。若此前已经触发外部工具，取消不能撤销工具副作用；这属于[第六章的提交边界](ch06_tools_runtime_boundary.md#67-只读写入与结果未知)。

## 4.10 终止原因与资源清理

建议把终止原因作为枚举而非自由文本：

```text
eos
stop_sequence
grammar_complete
max_output_tokens
context_limit
cancelled
deadline_exceeded
content_interrupted
model_error
text_decode_error
transport_error
```

`transport_error` 表示返回通道失败，不推出模型计算失败；`content_interrupted` 表示策略层中断，也不应伪装成 EOS。用量字段还要说明计数的是已选 token、已处理 token 还是已返回 token；停止串和 EOS 会使三者不同。

资源清理必须满足：cache、批处理 slot、RNG state、stream buffer 和追踪句柄各释放一次；清理失败可以记录后台错误，但不能再次打开已终止的输出流。

## 4.11 两个最小复现实验

**实验 A：跨 token 停止串。** 使用第 4.6 节的 token 101/102 和停止串 `BCD`。断言事件顺序为：

```text
selected(101) -> delta("A") -> decode(101)
-> selected(102) -> stop_hit("BCD") -> completed(stop_sequence)
```

按第 4.3 节的顺序，返回字节恰为 `A`，token 102 不写入 cache，也不会再选下一个 token。再用依次产生 `E8 93` 和 `9D` 的两个 token 匹配停止串“蓝”。两步都不发送 delta，第二步报 `stop_sequence`。单独把 `93 9D` 配成停止串，应在配置时拒绝。

**实验 B：decode 中取消。** 使用一个在 `decode.started(step=3)` 后、`decode.completed(step=3)` 前注入的取消信号。允许设备完成本步，但断言：

1. 不发生 `token.selected(step=4)`；
2. 最终状态是 `CANCELLED`；
3. 终态后没有 delta；
4. 缓存与批处理槽位最终各释放一次；
5. 已发送前缀保持不变，不发送伪造的回滚事件。

## 4.12 失败条件与可观测字段

| 失败 | 违反的不变量 | 可观察结果 |
|---|---|---|
| EOS 被送给普通 detokenizer 并显示 | 控制 token 终止顺序 | 界面出现控制文本 |
| stop matcher 只看单 token | 跨 token 匹配 | 停止串泄漏或漏停 |
| token 已选但 cache 被标成已写 | 条件前缀同步 | 下一步位置 off-by-one |
| 两个终态竞争写入 | 终态互斥 | 同时出现 completed 与 cancelled |
| 背压缓冲无上限 | 有界资源 | 慢客户端耗尽内存 |
| 断连被记为 EOS | 原因语义 | 把传输失败误作模型决定 |
| 重连不按序号去重 | 流有序性 | 客户端显示重复片段 |
