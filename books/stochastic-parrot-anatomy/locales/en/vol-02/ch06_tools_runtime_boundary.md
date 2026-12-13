# Chapter 6: Tool Calls, Schemas, Authorization, and Commit Boundaries

Suppose a model proposes adding a calendar event. The runtime checks the arguments, account, and approval record before it can send the request. The service receiving the request, writing the event, and the model seeing the receipt are separate states.

## 6.1 Four Distinct Objects

Four kinds of records describe the interface, the proposal, the execution, and the result.

```text
ToolSpec    # 当前运行时允许模型看到的版本化接口
Proposal    # 模型生成的名称与参数候选
Invocation  # 运行时规范化、授权后真正准备执行的调用
Result      # 执行器返回的结构化结果或错误
```

The reference data structures are as follows.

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

The model directly produces only a Proposal. The runtime supplies the principal, permissions, deadline, and idempotency key in the Invocation. A model's claims in arguments do not grant authority.

## 6.2 The Tool-Call State Machine

A call can follow these states.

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

It can also be rejected before external execution or end in a different state after execution starts.

```text
PARSE_REJECTED
VALIDATION_REJECTED
AUTHORIZATION_REJECTED
CANCELLED_BEFORE_COMMIT
FAILED_BEFORE_COMMIT
OUTCOME_UNKNOWN
FAILED_AFTER_COMMIT
```

PREPARED means authorization and any required confirmation are in place. Read-only tools can omit the COMMITTED state used for writes. OUTCOME_UNKNOWN means the attempt ended without evidence of an outcome. Reconciliation can later establish whether the same logical operation committed.

**Invariants 6.1**

1. State transitions must follow allowed edges. A rejected terminal state cannot be executed again.
2. The actual tool name and version must exist in the request's ToolSpec set.
3. Invocation arguments come from parsing, validating, and normalizing the Proposal. They are bound to the recorded reference clock, time zone, and external resolution results.
4. Execution cannot exceed the capability granted to the current principal.
5. After COMMITTED, canceling the model request leaves that tool call recorded as having occurred.

## 6.3 From Tokens to a Proposal

[Chapter 3's grammar processor](ch03_logits_and_next_token.md#34-hard-constraints-and-grammar-state) constrains the prefixes the model can generate. Once the model finishes, the runtime still gives those bytes to an independent parser and validator. To locate a divergence, compare the Proposal bytes, parsed values, and normalized result separately.

## 6.4 The Limits of Schema Validation

Consider a read-only weather tool.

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

The default JSON Schema 2020-12 dialect treats `format` as an annotation. A system can choose a dialect with Format-Assertion or call the implementation's date validation explicitly. Record the actual dialect, validator version, and validation method. See [Sources](SOURCES.md#json-and-schemas).

Validation has three layers.

1. **Syntax parsing.** Do the bytes form a JSON value? JSON number syntax excludes nonfinite numbers. This volume's input configuration also rejects duplicate keys within an object so that parsers cannot select different values.
2. **Structural validation.** Do fields, types, enums, ranges, and additional properties satisfy the schema?
3. **Semantic normalization and preconditions.** Resolve city aliases, time zones, and relative dates, and check resource existence and version validity.

A valid date may name the wrong year, and a valid path can refer to a file outside the user's permissions. Structural validation therefore needs separate semantic and authorization checks.

## 6.5 Normalization Comes Before Idempotency Comparison

Resolve relative values in the runtime. For example, convert “tomorrow” to a specific date before passing it to a remote API.

```text
normalize_date(
    expression = "tomorrow",
    reference_clock = "2026-07-19T14:00:00+08:00",
    user_timezone = "Asia/Shanghai"
) -> "2026-07-20"
```

Normalization must fix the locale, time zone, reference clock, rounding, and defaults. State how to reject or disambiguate skipped or repeated local times, and display the chosen time at confirmation. A write's idempotency digest should use normalized semantic arguments so that equivalent date formats or field orders yield the same digest.

A reference canonical request digest is

$$
d=H\bigl(\operatorname{Encode}(
\text{tenant},\text{tool name/version},\text{normalized arguments}
)\bigr).
$$

Here $\operatorname{Encode}$ is deterministic and preserves field boundaries so different field combinations cannot collapse through simple concatenation. The normalization rules settle how to interpret time and the target resource. Either compare canonical bytes or compare digests under a declared hash algorithm.

## 6.6 Authority Comes From Runtime Capabilities

Natural-language descriptions can help a model choose a tool. The runtime authorization function enforces the permission boundary.

$$
\operatorname{authorize}
(\text{subject},\text{capability},\text{resource},\text{context})
\longrightarrow
\{\text{allow},\text{deny},\text{confirm}\}.
$$

Authorization is based on the normalized resource and action, such as whether the current principal can create an event in the specified calendar. See [the permissions section in Volume I](../vol-01/ch11_agents_tools_systems.md#116-bind-permissions-to-actions) for capabilities, delegation, and least privilege.

A confirmation binds the principal, tool version, target resource, and normalized arguments and has an explicit expiry. If the interface displays “create a 9:00 event on the specified calendar,” the executor verifies the actual arguments against the same digest. A change of arguments requires renewed validation and confirmation. Recheck current authorization before execution because permissions can change while approval is pending.

## 6.7 Reads, Writes, and Unknown Outcomes

A read-only call normally leaves business state unchanged, though it can incur charges, write access logs, or consume quota. Writes have stricter failure semantics. A network timeout can correspond to any of the following.

1. The request never reached the external service.
2. The request arrived and failed before commitment.
3. The write committed and the response was lost in transit.
4. Only part of a nonatomic workflow completed.
5. The write committed and a subsequent read is affected by a consistency delay.

A timeout leaves execution uncertain. Record a write as `OUTCOME_UNKNOWN` when its commit outcome cannot be determined and reconcile it before treating it as PREPARED again.

**Definition 6.2 (Commit boundary).** First specify the target side effect. The commit boundary is the first time the external protocol treats that effect as committed business state. The commit itself and the time the runtime learns about it can be recorded separately.

Queueing is acceptance. Asynchronous tools can accept a request before completing the target operation, as with HTTP 202. Reporting the operation as uncommitted after cancellation requires the external executor to establish that cancellation preceded commitment. Undoing an already-committed operation depends on a reverse or compensating action offered by the service. See [Sources](SOURCES.md#idempotency-retries-and-commit-semantics).

## 6.8 The Idempotency-Key Contract

An idempotency key looks up a record through at least the following triple.

$$
(\text{scope},\text{tool version},\text{idempotency key})
$$

Store the canonical request digest $d$ in the record. On a repeated key:

1. If the digest matches and there is a successful result, return it without repeating the side effect.
2. If the digest matches and execution is underway, return in-progress or wait for the same execution.
3. If the digest differs, reject key reuse.
4. If the previous record is outside the retention window, follow the declared policy by rejecting the call or treating it as new.

A business write and its idempotency record can commit atomically if they use the same database transaction. A remote write can commit while the local runtime has recorded only preparation. Safe reconciliation or retry then depends on the remote service recognizing the same logical operation under its idempotency contract, or on a queryable operation ID and reconciliation procedure. The guarantees depend on the executor's implementation and retention window.

HTTP method idempotence describes the intended effect of repeating the same request. The protocol of a particular POST tool must say whether it supports application-level idempotency keys. See [Sources](SOURCES.md#idempotency-retries-and-commit-semantics) for the standard.

## 6.9 Retry Matrix

Base the retry decision on the kind of failure and the side-effect contract.

| Outcome | Read-only call | Write with a reliable idempotency key | Write without an idempotency guarantee |
|---|---|---|---|
| Parse or schema failure | Do not retry the same proposal | Do not retry | Do not retry |
| Authorization denied | Do not retry | Do not retry | Do not retry |
| Known not to have reached the executor | Retry within budget | Retry within budget | Retry with caution |
| HTTP 429 or transient 5xx | Back off within the deadline | Back off with the same key within the protocol and retention window | Consider retry after establishing that the write did not commit |
| Response timeout, commit unknown | Retry or reread within budget | Query or retry with the same key within the protocol and retention window | Record OUTCOME_UNKNOWN and check status first |
| Explicit business rejection | Address the cause first | Address the cause first, and use a new key if the write intent changes | Address the cause first |

Retries of the same Invocation share the logical call ID. Each external attempt has a separate attempt ID. Record the retry count, backoff, jitter, and overall deadline. If the model changes the arguments, create a new Proposal and return to validation and authorization.

## 6.10 Tool Results Become Model Inputs

The execution result is usually encoded as a tool message before another model call.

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

The protocol for the encoded result should specify the following.

- How large results are truncated, paginated, or summarized.
- How to reference binary results and when those references expire.
- Whether success and error use distinguishable schemas.
- How external text is marked as untrusted data and kept out of system instructions.
- Whether tool call IDs correspond one-to-one with Proposals or Invocations.
- How secrets, personal data, and credentials are filtered before the result is added to context.

Preserve the structure of a truncated result and mark it `truncated=true`. If the tool supports pagination or follow-up reads, include a way to continue subject to permissions and budgets.

## 6.11 A Multi-Turn Tool Loop

The outer loop has already budgeted the model call. When a tool proposal arrives, the runtime handles the turn in the following order.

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

`valid_for` requires explicit approval from the user, a matching digest for the actual call, and a confirmation that has not expired. Check and reserve tool budget atomically so concurrent proposals cannot claim the same last slot. Before an initial write or resend, recheck authorization, any required confirmation's expiry, time remaining, and retry budget. A status query has its own authorization and budget checks. When a write outcome is unknown, retain the original operation's identity and state. If the model proposes another call at that step, reconcile the original operation and follow its service contract to avoid issuing the pending write under a fresh key. Keep the assistant's tool call and the associated tool result together when adding them to context, and charge them to the result byte budget.

## 6.12 The State Trace of a Write

[Chapter 7's calendar trace](ch07_end_to_end_traces.md#710-trace-three-the-request-and-toolspec) follows the proposal arguments through the external receipt. Replay the same call to examine confirmation binding, cancellation after commit, and a lost response.

## 6.13 Event Records and Cross-Service Correlation

A tool call spans the model service, runtime, and an external API. A shared trace ID can correlate events across services while each Proposal, Invocation, and external attempt retains its own ID. W3C Trace Context specifies how HTTP services pass the trace and parent span fields. The runtime records business event relationships. [Sources](SOURCES.md#distributed-event-correlation)

To replay, align the ToolSpec and Proposal, then compare validation results, invocation digests, and confirmation records. Align external requests and receipts by attempt ID, then verify that the tool message actually entered the next model input.

## 6.14 Failure Conditions

| Failure | Earliest boundary | Correct response |
|---|---|---|
| The model calls a nonexistent tool version | Proposal lookup | Reject, without matching an approximate name |
| Parseable JSON has an extra field | Schema | Reject under `additionalProperties` |
| `format: date` is not asserted | Validator configuration | Run and record separate semantic validation |
| The model claims administrator rights in its arguments | Authorization | Ignore the claim and read the runtime principal |
| Arguments change after approval | Confirmation binding | Require renewed approval on digest mismatch |
| A write timeout is treated as nonexecution | Execution | Record OUTCOME_UNKNOWN and query |
| The same idempotency key has different arguments | Idempotency store | Reject key reuse |
| External web content from a tool is promoted to instructions | Result encoding | Keep it within the untrusted tool-data boundary |
| Another ordinary delta is sent after cancellation | Lifecycle | Prohibit ordinary outputs after the terminal state |
