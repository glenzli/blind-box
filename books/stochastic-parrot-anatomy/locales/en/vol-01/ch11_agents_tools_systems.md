# Chapter 11: Agents, Tools, and Action Systems

A meeting time can be suggested in a text response. To create the meeting on the user's calendar, the system also needs to know which account the user authorized, what to write, and whether the service actually created the event. The agent runtime enforces those conditions on each call.

![The model, runtime, tools, and outside world in an agent system](../../../vol-01/chapter_06/images/agent_system_stack.svg)

## 11.1 A Minimal Agent Loop

The runtime keeps the task, context, and events so far. At each turn, the model proposes a response or action based on the information it has. An action awaiting approval remains pending. Once approval arrives, the executor still checks whether authorization remains valid and whether the target has changed.

```text
state = task, context, prior events
while task_is_active(state) and budget.reserve_model_call():
    proposal = model(observe(state), available_tools(state))
    decision = check_proposal(proposal, state)
    if decision awaits approval:
        decision = wait_and_revalidate(decision)
    result = apply_decision_with_budget(decision, state, budget)
    state = update_from_event(state, proposal, result)
```

`apply_decision_with_budget` can deliver final text, record a refusal, or invoke a tool. If several candidates run concurrently, the runtime must reserve part of the shared budget for each before sending requests. Task completion, cancellation, or budget exhaustion ends the loop. External actions still awaiting confirmation should remain in the task record.

![The agent loop of observation, proposal, execution, and state update](../../../vol-01/chapter_06/images/agent_control_loop.svg)

## 11.2 What Is a Tool Call?

The system gives the model tool names, purposes, and argument constraints. The model can propose looking up a meeting in an account. The runtime still has to identify the account and calendar scope and check whether the current principal has read access. A tool protocol can standardize this interface and allow structured results. The deployed system determines which accounts, purposes, and operations are authorized. See this volume's [notes on the MCP specification](SOURCE_NOTES.md#user-content-ref-mcp-2025-11-25) and [Volume II, Chapter 6](../vol-02/ch06_tools_runtime_boundary.md).

## 11.3 ReAct, Planning, and Reflection

ReAct interleaves written reasoning with tool actions so that returned information can inform the next step. If a route lookup returns several stations with the same name, the model can first suggest checking the city and then look up the timetable. When a task follows a fixed business process, software can restrict the available steps, for example by requiring research first, a draft second, and approval before publication. The model's policy can choose parameters and branches within those steps.

A plan records what was intended at the time. Before execution, check any permissions, file versions, or external conditions that may have changed. Asking the same model to review its draft can catch some omissions. To determine whether an action took effect, check the execution receipt. To verify content, use independent factual evidence or a check that can be rerun.

## 11.4 State, Memory, and Artifacts

When a paused task resumes, the runtime needs to recover confirmed parameters, the remaining budget, artifacts, and external operations with unresolved outcomes. Code diffs, test logs, tool receipts, and drafts should each be recoverable by reference. A conversation summary can explain the progress so far. Resuming the work still requires the artifacts and operation states themselves.

For example, when resuming a publication task, load the approved version and the record of external writes. If the record only shows that a request was submitted, first check whether that same operation took effect. The model's last sentence, “Done,” cannot distinguish these states.

## 11.5 Tool Results Are Untrusted Inputs

Webpages, emails, documents, and tool results may contain misleading text. The runtime should retain the source and treat the text as content to process. If the model uses it to propose another action, that action must pass an independent authorization check. Sending, editing, or making payments each requires its own authorization, even when a system can read a webpage. Approval for a high-impact action should bind the actual target and arguments.

![Boundaries between trusted instructions, untrusted data, and tool capabilities in an agent](../../../vol-01/chapter_06/images/agent_trust_boundaries.svg)

## 11.6 Bind Permissions to Actions

Granting an email tool also requires specifying the account, allowed recipients, attachments, and other constraints. If a task can be delegated to a child agent, the effective permissions $C_c$ of the child must be bounded by both the parent's permissions $C_p$ and the task's allowed set $C_{\mathrm{task}}$:

$$
C_c\subseteq C_p\cap C_{\mathrm{task}}.
$$

These sets should treat the operation and resource scope as a pair. An organization can give the main agent read access to two calendars and give the subtask that checks meeting details read access to just one. The runtime should check each call against the user's delegated purpose and record which principal exercised the permission.

## 11.7 Idempotency, Retries, and Unknown Commit Outcomes

When a write can be queried or retried depends on the service contract and confirmation state. See the [commit boundaries and retry matrix in Volume II](../vol-02/ch06_tools_runtime_boundary.md#67-reads-writes-and-unknown-outcomes).

A task spanning services also needs a way to deal with partial success. If a booking is confirmed and writing it to a calendar later fails, the system can keep the booking and retry the calendar step alone. It can also cancel the booking if the task's authorization and the booking terms allow it. In a saga, each committed step that may require compensation has a corresponding corrective action. A corrective action across systems can itself fail, so retain enough state for the next reconciliation. See [Garcia-Molina and Salem (1987)](https://doi.org/10.1145/38713.38742).

## 11.8 Code Execution and Sandboxes

Giving a coding agent a temporary directory only changes its starting working directory. Build scripts, plug-ins, and dependencies inherit the files, network access, and credentials visible to the process and its descendants. Isolation must cover those resources and constrain running time, memory, and output. Debugging records can include redacted arguments, toolchain versions, exit statuses, and the limits actually enforced.

Long-lived cloud credentials belong in the runtime. Short-lived tokens issued to the executing process should be scoped to the current resource and action, with expiry or revocation handled through the service's supported mechanisms.

## 11.9 Observability

A write log containing only “success” and a timestamp is hard to use to distinguish waiting for approval, service execution, and receipt latency. A trace should link the proposal, approval, request, and confirmed result. The event fields are shown in the [cross-service records in Volume II](../vol-02/ch06_tools_runtime_boundary.md#613-event-records-and-cross-service-correlation). Log access should be controlled separately. Traces can use identifiers and digests to correlate events while retaining appropriate access controls on the actual parameters and raw returns.

## 11.10 How to Evaluate an Agent

First define what completion means for the task. Then measure the time spent, the permissions used, and whether any operations remain unresolved. Scoring only the final answer can give the same credit to a system that created one event and a system that created two duplicate events before answering correctly.

One test uses a simulated service that can be reset. Have it complete a write and then lose the receipt. Check whether the system reconciles the original operation and treats its outcome as unknown before confirmation. Vary the available tools, input time, and data snapshot to test ordinary handling, refusals, and recovery. Sources on ReAct, training for tool use, and resettable web tasks are listed in the [Volume I sources](SOURCE_NOTES.md#user-content-ref-yao-react-2022).

You can replay the [calendar reconciliation in Volume II, Section 7.15](../vol-02/ch07_end_to_end_traces.md#715-trace-three-failure-injection). When checking the branch in which the receipt is lost after a commit, keep separate counts of reconciliation queries and actual writes.

Rerunning the same test later may give a different result depending on which model, tools, and data versions were in effect. Chapter 12 starts with how those versions are recorded.
