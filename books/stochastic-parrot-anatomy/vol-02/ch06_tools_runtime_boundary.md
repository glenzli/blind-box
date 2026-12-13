# 第六章 工具调用：Schema、权限与提交边界

假设模型提出在日历里添加一个事件。运行时会检查参数、核对账户和批准记录，随后才可能发出请求。服务已收到请求、事件已写入、模型已看到回执，是几个不同的状态。

## 6.1 四个不同对象

下面四种记录分别对应接口、候选、执行和结果。

```text
ToolSpec    # 当前运行时允许模型看到的版本化接口
Proposal    # 模型生成的名称与参数候选
Invocation  # 运行时规范化、授权后真正准备执行的调用
Result      # 执行器返回的结构化结果或错误
```

参考数据结构如下：

```text
ToolSpec = {
    name,
    version,
    input_schema,
    schema_dialect,
    side_effect_class,
    required_capabilities,
    timeout_policy,
    retry_policy
}

Proposal = {
    model_call_id,
    proposal_id,
    name,
    arguments_bytes
}

Invocation = {
    invocation_id,
    tool_name,
    tool_version,
    normalized_arguments,
    subject,
    granted_capabilities,
    idempotency_key?,
    deadline
}

Result = {
    invocation_id,
    status,
    value_or_error,
    commit_status,
    external_resource_id?,
    observed_at
}
```

模型只直接产生 Proposal。Invocation 中的主体、权限、deadline 和幂等键来自运行时，不能由模型通过在参数里自我声明而获得。

## 6.2 工具调用状态机

一次调用的允许状态可写成：

```text
PROPOSED
  -> PARSED
  -> VALIDATED
  -> AUTHORIZED
  -> PREPARED
  -> EXECUTING
  -> COMMITTED
  -> OBSERVED
```

调用还可能在外部执行前被拒绝，或进入执行后以其他状态结束：

```text
PARSE_REJECTED
VALIDATION_REJECTED
AUTHORIZATION_REJECTED
CANCELLED_BEFORE_COMMIT
FAILED_BEFORE_COMMIT
OUTCOME_UNKNOWN
FAILED_AFTER_COMMIT
```

PREPARED 指授权和必要确认已就绪。只读工具可以省去写入用的 COMMITTED 状态。OUTCOME_UNKNOWN 表示本次尝试结束时缺少结果证据，后来可通过对账确认已提交或未提交。核对的是同一逻辑操作。

**不变量 6.1**

1. 状态只能沿允许边转移，拒绝终态不能重新执行；
2. 实际工具名和版本必须存在于本请求的 ToolSpec 集合；
3. Invocation 参数来自 Proposal 的解析、验证和规范化，且绑定已记录的参考时钟、时区与外部解析结果；
4. 执行使用的权限不能超过当前主体被授予的 capability；
5. COMMITTED 之后，取消当前模型请求不能把调用改写为“未发生”。

## 6.3 从 token 到 Proposal

[第三章的 grammar 处理器](ch03_logits_and_next_token.md#34-硬约束与语法状态)约束可生成的前缀。模型结束后，运行时仍要把该段字节交给独立 parser 和 validator。若需定位分歧，应分别比较 Proposal 字节、解析值和规范化结果。

## 6.4 Schema 验证的精确边界

考虑一个只读天气工具：

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "type": "object",
  "properties": {
    "city": {"type": "string", "minLength": 1},
    "date": {"type": "string", "format": "date"}
  },
  "required": ["city", "date"],
  "additionalProperties": false
}
```

JSON Schema 2020-12 的默认方言把 `format` 用作注解。可以选用包含 Format-Assertion 的方言，也可以显式调用实现提供的日期校验。记录应说明实际采用的方言、验证器版本和检查方式。见[资料源](SOURCES.md#json-与-schema)。

验证分为三层：

1. **语法解析**。判断字节是否构成 JSON 值。JSON 数字语法禁止非有限数字。本卷的输入配置还拒绝同一对象内的重复键，以免不同解析器选中不同字段值。
2. **结构验证**：字段、类型、枚举、范围、额外属性是否满足 schema；
3. **语义规范化与前置条件**：城市别名、时区、相对日期、资源是否存在、版本号是否仍有效。

Schema 不能证明参数符合用户真实意图。例如合法日期可能是错误年份；合法路径也可能指向越权文件。语义检查与授权不可由结构验证替代。

## 6.5 规范化必须先于幂等比较

相对值应在运行时转成明确值。例如请求中的“明天”不能直接交给远程 API：

```text
normalize_date(
    expression = "tomorrow",
    reference_clock = "2026-07-19T14:00:00+08:00",
    user_timezone = "Asia/Shanghai"
) -> "2026-07-20"
```

规范化接口必须固定 locale、时区、参考时钟、舍入和默认字段。本地时间若发生跳过或重复，应明确拒绝或消歧的规则，并让确认界面显示实际采用的时间。写操作的幂等请求摘要应基于规范化后的语义参数，避免等价日期写法和字段顺序改变摘要。

一个参考规范请求摘要是

$$
d=H\bigl(\operatorname{Encode}(
\text{tenant},\text{tool name/version},\text{normalized arguments}
)\bigr).
$$

这里的 $\operatorname{Encode}$ 是有字段边界的确定性编码，避免直接拼接使不同字段组产生相同字节。时间和目标资源的含义由先前的规范化规则确定。可比较规范字节，也可在声明哈希算法的前提下比较摘要。

## 6.6 权限是运行时能力

自然语言工具说明可以帮助模型选择工具，却不是权限边界。授权函数读取：

$$
\operatorname{authorize}
(\text{subject},\text{capability},\text{resource},\text{context})
\longrightarrow
\{\text{allow},\text{deny},\text{confirm}\}.
$$

授权以规范化后的资源和操作为准，例如确认当前主体是否有权在指定日历创建事件。工具能力、委托与最小权限的设计见[卷一权限一节](../vol-01/ch11_agents_tools_systems.md#116-权限应绑定动作)。

用户确认应绑定操作主体、工具版本、目标资源和规范化参数，并有明确有效期。界面显示“在指定日历创建 9:00 事件”时，执行器应按同一摘要验证实际参数。参数变化后重新验证与确认。待确认期间权限也可能改变，执行前仍需核对当前授权。

## 6.7 只读、写入与结果未知

只读调用通常不改变业务状态，但仍可能计费、写访问日志或消费配额。写调用具有更严格的失败语义。一次网络超时可能对应：

1. 请求尚未到达外部服务；
2. 到达但在提交前失败；
3. 已提交，响应在返回途中丢失；
4. 只完成了非原子工作流的一部分；
5. 已提交，但后续读取受一致性延迟影响。

因此 timeout 不是“未执行”的证据。对无法确定提交结果的写调用，状态应是 `OUTCOME_UNKNOWN`，而不是自动回到 PREPARED。

**定义 6.2（提交边界）**　先声明要判定的目标副作用。提交边界是按外部协议该副作用首次成为已提交业务状态的时刻。提交事实和运行时获知提交的时刻可以分开记录。

入队属于受理。对于异步工具，服务可能已受理请求，但尚未完成目标操作。HTTP 202 就表示请求受理且处理尚未完成。只有在外部执行器确认取消早于提交时，才有依据报告该操作未提交。已提交操作的撤销依赖服务提供的逆操作或补偿机制。参见[资料源](SOURCES.md#幂等重试与提交语义)。

## 6.8 幂等键的正确契约

幂等键不是随便附加的 UUID。执行器应以至少三元组

$$
(\text{scope},\text{tool version},\text{idempotency key})
$$

查找记录，并保存规范请求摘要 $d$。收到重复键时：

1. 若摘要相同且已有成功结果，返回原结果，不重复副作用；
2. 若摘要相同且仍在执行，返回 in-progress 或等待同一执行；
3. 若摘要不同，拒绝 key reuse；
4. 若旧记录已过保留窗口，按照明确策略拒绝或视为新调用，而不能悄悄猜测。

若业务写入和幂等记录位于同一数据库，可以在一个事务中原子提交。远程写入可能已经提交，本地却只记下“准备执行”。要安全核对或重试，需依赖远程服务识别同一逻辑操作的幂等契约，或使用可查询的操作 ID 和对账机制。调用方传了键值只说明它尝试使用该协议，保证来自执行方的实现及保留窗口。

HTTP 对方法幂等性的标准定义只说明重复相同请求的预期效果；具体 POST 工具是否支持应用级幂等键，必须由该工具协议声明。标准来源见[资料源](SOURCES.md#幂等重试与提交语义)。

## 6.9 重试矩阵

重试决定应按失败类别和副作用语义制定：

| 结果 | 只读调用 | 带可靠幂等键的写调用 | 无幂等保证的写调用 |
|---|---|---|---|
| parse/schema 失败 | 不重试同一候选 | 不重试 | 不重试 |
| authorization deny | 不重试 | 不重试 | 不重试 |
| 明确未到执行器 | 可按预算重试 | 可按预算重试 | 可谨慎重试 |
| 429/临时 5xx | 退避并受 deadline 限制 | 在协议与保留窗口内同键退避 | 确认未提交后再考虑重试 |
| 响应超时、提交未知 | 按预算重试或重新读取 | 在协议与保留窗口内同键查询或重试 | 标为 OUTCOME_UNKNOWN，先核对状态 |
| 明确业务拒绝 | 先处理拒绝条件 | 先处理拒绝条件，变更写意图时用新键 | 先处理拒绝条件 |

同一 Invocation 的重试沿用逻辑调用 ID，每次外部尝试使用独立的 attempt ID。事件还应记录重试计数、退避、jitter 和总 deadline。模型若改变参数，应生成新 Proposal，重新进入验证与授权。

## 6.10 工具结果再次成为输入

执行结果通常被编码为 tool message，再触发一次模型调用：

```json
{
  "role": "tool",
  "tool_call_id": "call_17",
  "content": {
    "status": "ok",
    "city": "上海",
    "date": "2026-07-20",
    "rain_probability": 0.72
  }
}
```

模型接收的是编码后的结果。协议应说明：

- 大结果的截断、分页或摘要规则；
- 二进制结果如何引用，引用何时过期；
- 错误与成功是否使用可区分 schema；
- 外部文本被标记为不可信数据，而不是提升为 system 指令；
- tool call ID 是否与 Proposal/Invocation 一一对应；
- 结果中的秘密、个人数据和凭证在回填前如何过滤。

结果被截断时，应保留结构并标记 `truncated=true`。若工具支持分页或后续读取，可以一并交付受权限和预算约束的继续读取方式。

## 6.11 多轮工具循环

外层循环已为模型调用预留预算。收到工具候选后，运行时按以下顺序推进本轮。

```text
function handle_tool_turn(response, context, budget):
    proposal = parse_tool_proposal(response)
    invocation = validate_normalize_authorize(proposal)

    confirmation = none
    if invocation.requires_confirmation:
        confirmation = request_user_confirmation(invocation.digest, budget.deadline)
        if not confirmation.valid_for(invocation, clock.now()):
            return cancelled_before_commit

    if not budget.try_reserve_tool_call(invocation):
        return budget_exhausted

    result = execute_or_reconcile(invocation, confirmation, remaining_budget=budget)
    record_tool_outcome(invocation.logical_operation_id, result)
    exchange = encode_tool_exchange(response, result, budget.result_bytes_remaining)
    return context + exchange
```

`valid_for` 要求用户明确批准、确认摘要与这次实际调用一致，且确认尚未过期。工具额度的检查和预留是同一个原子操作，避免两个并发候选同时占到最后一份额度。执行器每次准备发出原写请求或重发时，都要再核对授权、所需确认的有效期、剩余时间与重试预算。查询结果时，按查询操作本身检查权限与预算。若写入结果未知，运行时保留原逻辑操作的标识和状态。同一步再次生成调用候选时，应先核对原操作，按服务契约继续，避免把待核对的写入再用新键发出。回填同时保留 assistant 调用和关联的 tool result，并计入结果字节预算。

## 6.12 写调用的具体状态轨迹

[第七章的日历轨迹](ch07_end_to_end_traces.md#710-轨迹三的请求与-toolspec)从候选参数一路跟到回执。回放时可在同一工具调用上分别核对确认绑定、提交后取消和响应丢失三个分支。

## 6.13 事件记录与跨服务关联

工具调用跨越模型服务、运行时和外部 API。服务之间若能传递同一个 trace ID，就可用它关联事件，工具候选（Proposal）、逻辑调用（Invocation）和每次外部执行仍各有自己的标识。W3C Trace Context 规定如何在 HTTP 服务之间传递 trace 与父 span 字段。业务事件之间的关系由运行时记录。[资料源](SOURCES.md#分布式事件关联)

重放时先把工具规格（ToolSpec）与候选对齐，再比较验证结果、调用摘要和确认记录。外部请求与回执按尝试 ID 对齐，最后检查回填的工具消息是否进入下一次模型输入。

## 6.14 失败条件

| 失败 | 最早边界 | 正确响应 |
|---|---|---|
| 模型调用不存在的工具版本 | Proposal/lookup | 拒绝，不做近似名称匹配 |
| JSON 可解析但多出字段 | schema | 按 `additionalProperties` 规则拒绝 |
| `format: date` 未启用 assertion | validator 配置 | 另做明确语义验证并记录 |
| 模型在 args 中自称管理员 | authorization | 忽略该声明，读取运行时主体 |
| 用户确认后参数被替换 | confirmation binding | digest 不同，重新确认 |
| 写超时被当作未执行 | execution | 标记 outcome unknown 并查询 |
| 同幂等键配不同参数 | idempotency store | 拒绝 key reuse |
| 工具网页内容被提升为指令 | result encoding | 保持不可信 tool-data 边界 |
| 取消后再次发送普通 delta | lifecycle | 终态后禁止输出 |
