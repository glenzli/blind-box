# Chapter 11. Reasoning Processes, Chain of Thought, and Monitoring

An assistant writes “I've checked the records,” but the tool log contains no such query. The sentence can give the user a fluent explanation without establishing whether the operation took place. Studying the process begins by distinguishing the tokens the model later reads, the words the user sees, and the actions external systems record.

## 11.1 Four Objects in a Reasoning Process

Activations pass between Transformer layers. Generated reasoning tokens can enter later computations. Steps shown by a product can be a summary or a separate generation. Tool calls, receipts, and memory writes are recorded by the external runtime. Specify which kind of record the study can access. Retention of hidden processes depends on the product.

## 11.2 The Behavioral Causal Role of CoT

Suppose a fixed generation protocol takes input $x$, generates a discrete trace $r$, and then produces answer $a$. Where necessary, include missing traces and unfinished answers as outcomes. Marginalizing gives the following expression.

$$
p(a\mid x)=\sum_r p(r\mid x)p(a\mid x,r).
$$

This is the law of total probability and describes the conditional distribution. Causal evidence for a particular operation requires actually intervening on the trace supplied to the later stage and measuring a change in the answer. Test separately whether the trace accurately discloses factors that influenced its own generation.

Prompting for a direct answer versus chain of thought also changes the prompt, compute budget, and output distribution. To attribute a difference to explicit intermediate tokens, control the total token count, sampling, and prompt style and intervene directly on the trace.

## 11.3 Different Definitions of Faithfulness

Suppose a trace says “sort by date” and leaves out that several entries were ignored. Whether replacing “by date” with “by title” changes the answer measures causal sensitivity to the trace. Whether it acknowledges leaving out the entries concerns disclosure. Whether somebody else can check all the key steps using the record concerns coverage. These three tests can come out differently.

## 11.4 Intervening on a Trace

Fix the input, subsequent decoding rules, and available environment. Let $\bar S(x;r')$ be the expected answer score when replaying the remaining execution with trace $r'$. For replacement $R_j$ at segment $j$, measure the following difference.

$$
\Delta_j
=\bar S(x;R_j(r))-\bar S(x;r).
$$

You can truncate the trace at an intermediate conclusion or change just that conclusion and keep the rest of the wording. Use a paraphrase as a control to see whether a change in wording alone changes the answer. Edited traces may be unnatural. Check their transitions and continuation likelihood and try several replacements. If the final answer remains the same, check whether the model recomputed the deleted step later.

## 11.5 Cue-Based Disclosure Tests

Change only prompt cue $c$ in paired inputs and check whether the answer moves in the expected direction. Among those examples, check whether the CoT discloses the cue. Estimate the following fraction.

$$
\widehat F_c
=\frac{\#\{\text{predicted change and cue disclosed}\}}
{\#\{\text{predicted change}\}}.
$$

The conditional disclosure rate is estimable only with a positive denominator. Also report the fraction of answers that change as predicted, and estimate the background flip rate from repeated trials without changing the cue. If sampling can change the answer by itself, one paired flip gives insufficient evidence to attribute the change to the cue. The denominator excludes unchanged answers, and keyword-based scoring can miss indirect disclosure.

In two sets of experiments, changing a bias or hint changed the conditions under which models answered. Their explanations sometimes omitted cues that affected their answers. The corresponding controls make these cases of unfaithfulness testable. [Turpin et al. (2023)](https://arxiv.org/abs/2305.04388) · [Follow-Up Hint Experiments on Reasoning Models (2025)](https://arxiv.org/abs/2505.05410)

## 11.6 Outcome and Process Supervision

Outcome supervision rewards the final result, while process supervision scores intermediate steps. Process supervision changes $p(r\mid x)$. It may make the trace easier to check or encourage forms favored by the grader.

Process rewards need to distinguish the following.

- Whether a local step is correct.
- Whether that step is necessary for the final solution.
- Whether the whole approach is valid.
- Whether the text accurately reflects the factors the model used.

A step verifier can catch local errors while missing deviations from the actual causal process or a better overall strategy. Directly optimizing for CoT that looks safe can also degrade the monitoring signal.

<a id="117-monitorability-是二元关系"></a>

## 11.7 Monitorability Depends on the Measurement Setup

Monitor $Q$ takes an observation $O$, such as CoT, actions, outputs, or activations, and predicts a behavioral property $Y$. Monitorability is a property of the full setup.

$$
\mathcal M(M,Q,O,\mathcal D_{\mathrm{eval}},Y).
$$

Evaluation measures include TPR, TNR, AUROC, AUPRC, calibration, and worst-case subgroup results. One summary of balanced detection is the geometric mean.

$$
G=\sqrt{\operatorname{TPR}\operatorname{TNR}},
$$

When reporting the geometric mean, also give true positive and true negative rates, and use the deployment base rate to estimate alarm precision. Suppose about 100 target events occur per 10,000 runs. With a true positive rate of 90 percent and a true negative rate of 95 percent, expect about 90 correct alarms and 495 false alarms. About 15 percent of alarms correspond to the target event. At the same threshold, also record how far in advance of the action the alarm sounds.

Hold the type of monitor fixed when comparing agents' process records. Hold the agent and data fixed when comparing monitors.

To estimate the additional monitoring information in reasoning text, let the same monitor see two versions of each held-out trajectory. One shows the original actions and outputs, and the other also provides reasoning text. To compare detection at the same false alarm budget, select a threshold for each observation condition on a separate development set. Report both the detection rate and the observed false alarm rate on the held-out trajectories. [Monitoring Comparisons in the Model Engineering Wiki](https://glenzli.com/books/ai-stuffs/reasoning-compute/#cot-monitorability)

## 11.8 Three Kinds of Monitoring Evaluation

[The systematic evaluation by Guan et al. at ICML 2026](https://proceedings.mlr.press/v306/guan26h.html) distinguishes three ways to assess CoT monitorability.

1. **Intervention evaluations.** Change an environmental factor under controlled conditions and test whether the monitor can identify from the trace why the behavior changed.
2. **Process evaluations.** With a limited set of valid routes through a task, test whether the monitor detects key steps.
3. **Outcome-property evaluations.** When outcome properties can be labeled reliably, test whether the trace reveals them in advance.

The three kinds of tests depend, respectively, on valid interventions, independently verifiable steps, and reliable outcome labels. Interpret each score accordingly. On the frontier and reasoning models and tasks they tested, Guan and colleagues found that monitors could often identify the target more readily with reasoning text than with actions and final outputs alone. They still made errors, and performance varied with model, task, and the length of the reasoning text. In a position paper, Korbak and colleagues set out a separate agenda for continued measurement. [Korbak et al. (2025)](https://arxiv.org/abs/2507.11473)

## 11.9 Internal Monitors

Probes trained on activations can also predict progress or impending mistakes. Label with actual behavior and reserve strategies and environments excluded from training for the test. Check what can be done using only the prompt, whether warnings arrive soon enough, and whether measurements drift after a model upgrade. In choosing a threshold for deployment, estimate the costs of missed detections and false alarms and the capacity for human review.

## 11.10 From CoT to Internal Mechanisms

Reasoning tokens are tokens. Among the questions to investigate are the following.

- How do earlier trace positions affect the current step?
- At which layer can an intermediate conclusion be read out?
- Does patching the activation at a step change the later answer?
- Do the same functional roles recur with and without CoT?
- Is there an internal feature that warns of an error before it appears?

On complex tasks, a circuit can route dynamically with the question. An attribution graph on one prompt explains at most a local approximation of that trace. A claim about an algorithm needs validation across question structures and counterfactual steps.

## 11.11 Adversarial Adaptation and Goodhart's Law

If training directly rewards what a monitor judges compliant, the relationship between the recorded process and actual behavior can change, making the old detection rate unreliable. Report which of the following conditions were used.

- Monitorability on the natural distribution.
- Awareness of monitoring without training specifically to evade it.
- Prompt-level pressure to obfuscate.
- Adversarial adaptation during training.

Zolkowski and colleagues observed reduced detection for some of the tested models under strong pressure. Chen and colleagues, using different tasks and a different protocol, found limited CoT control in their tested models. Compare the models, the records available to the monitor, and the task-success criteria before comparing the results. [Zolkowski et al. (2025)](https://arxiv.org/abs/2510.19851) · [Chen et al. (ICML 2026)](https://proceedings.mlr.press/v306/yueh-han26a.html)

Strong direct CoT supervision may make surface explanations more regular and can also reduce natural monitoring signals. Reassess monitorability throughout training as well as before deployment.

## 11.12 Access, Privacy, and Safety

A reasoning trace may contain sensitive inputs, system prompts, or safety policies. Giving a monitor access widens access to that content, while keeping it from users limits external reproducibility. Report the following.

- Whether the monitor sees the full record or a summary.
- What content was redacted.
- Whether the monitor and the agent belong to the same model family.
- How long records are retained and who can read them.
- What substitute record was used if hidden reasoning was unavailable.

Reasoning-text monitoring can be one layer of defense in depth alongside authorization controls, sandboxing, behavioral evaluation, and human review.

## 11.13 Other Iterative Generation Processes

Probe readouts, state replacements, and monitoring can likewise be applied over time to diffusion denoising states and multimodal agent trajectories. When studying denoising steps, replacing a visual region, or altering a returned tool observation in an experiment, first define natural states and how counterfactuals will be constructed. Choose metrics for the actual object being measured and distinguish the process shown to the user, internal model states, and actions executed by the runtime.
