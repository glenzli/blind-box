# Chapter 5: Post-Training, Alignment, and Model Adaptation

A model can write several fluent versions of an explanatory email. Demonstrations can teach it the desired format. A preference comparison can show which of two acceptable replies is more appropriate. Post-training turns these kinds of feedback, along with outcomes that software can verify, into objectives for changing model behavior.

![Relationships among post-training methods](../../../vol-01/chapter_05/images/post_training_taxonomy.svg)

![Post-training from data preparation to deployment evaluation](../../../vol-01/chapter_05/images/post_training_pipeline.svg)

## 5.1 A Map of the Methods: Data Sources and Gradients

Post-training methods differ in their supervision signals and how they sample.

| Method | Training records | Direct optimization objective | Requires online sampling from the current policy? |
| --- | --- | --- | --- |
| SFT | $(x,y^*)$ | Token likelihood of the reference answer | No |
| Reward modeling | $(x,y^+,y^-)$ | Likelihood of the observed preference | No |
| PPO-based RLHF | Prompts, policy trajectories, rewards | A clipped surrogate objective with advantages estimated from shaped rewards | Yes |
| DPO | $(x,y^+,y^-)$ and a reference policy | Negative log-likelihood of preferences under an implicit reward difference | No |
| Verifiable RL / GRPO-style methods | Prompts, multiple policy trajectories, verification rewards | A policy objective using within-group relative advantages | Usually |
| Distillation | Teacher distributions, answers, or trajectories | Fit to the teacher's behavior | Depends on how the data are generated |

Here “online” means generating new trajectories during training from the policy being updated or a recent version. It concerns when the samples are generated. Offline preference optimization can be simpler and more reproducible, but it is bounded by the fixed candidate distribution. Online methods can explore new outputs and are also more likely to reach regions the reward or verifier does not cover.

## 5.2 Supervised Fine-Tuning

### 5.2.1 Serializing Conversations and Masking the Loss

Supervised fine-tuning (SFT) trains on demonstration answers. First, a chat template arranges a multiturn record into a token sequence

$$
z=(z_1,\ldots,z_T),
$$

that includes system, user, and assistant messages, tool results, role boundaries, and stop tokens. Define $m_t=1$ when the target token at position $t$ contributes to training. Assume $\sum_t m_t>0$. Then

$$
\mathcal L_{\mathrm{SFT}}(z)
=-
\frac{1}{\sum_{t=1}^{T}m_t}
\sum_{t=1}^{T}m_t
\log p_\theta(z_t\mid z_{<t}).
$$

A common choice sets $m_t=1$ only for assistant answers. One can also train on tool calls, system templates, or user tokens. The choice changes the conditional distribution that the model learns. The attention mask determines which prefix positions the state predicting $z_t$ can read. The loss mask determines whether that prediction contributes to the loss.

Averaging within each example and then across the batch gives short and long answers equal weight. Summing over all valid tokens before normalizing gives each token equal weight. Both are valid, distinct objectives. The data recipe needs to specify the unit of normalization, example weights, and truncation procedure.

### 5.2.2 What SFT Can Teach

SFT can teach task content, role boundaries, format, tone, stopping behavior, and tool-call syntax at the same time. A high-quality answer also has details beyond the correctness of its final conclusion. The model fits hidden templates, whitespace, end markers, and error handling as it sees them in the serialization.

SFT still has a limited support. A combination of tasks absent from the training set is not automatically solved by instruction fine-tuning. Many copies of the same answer also increase the empirical weight of a particular writing style or template.

## 5.3 Preference Data and Reward Models

### 5.3.1 Who Compares Answers?

For the same condition $x$, a preference record contains candidates $y^+$ and $y^-$ and says that the first is preferred under the specified rubric. Preferences can come from human comparisons, rules, model judges, executable tests, or a combination.

If a rubric favors a confident tone, incorrect factual statements may receive high scores. Training records should preserve where candidates came from, which rubric version was used, and whether evaluators disagreed.

### 5.3.2 The Bradley–Terry Reward Model

Given a prompt $x$ and two candidates $y_1,y_2$, a common assumption is that the difference between two scalar rewards determines the preference probability:

$$
P_\phi(y_1\succ y_2\mid x,y_1,y_2)
=\sigma\left(r_\phi(x,y_1)-r_\phi(x,y_2)\right).
$$

The negative log-likelihood of observed winner-loser pairs is

$$
\mathcal L_{\mathrm{RM}}
=-\mathbb E_{(x,y^+,y^-)}
\log\sigma\left(r_\phi(x,y^+)-r_\phi(x,y^-)\right).
$$

Only differences enter the loss. Adding an arbitrary constant $c(x)$ for a fixed prompt, as in

$$
r'_\phi(x,y)=r_\phi(x,y)+c(x),
$$

leaves the preference probability unchanged. Preference pairs therefore do not identify the reward's zero point for each prompt. If the candidates compared for one prompt form disconnected groups and each candidate can be assigned a reward independently, one can add a separate constant to each group. Relative rankings between these groups require new comparisons or additional assumptions supplied by the shared model.

A reward model is validated near the candidate and annotation distributions. When a policy actively looks for high-scoring outputs, it may enter an extrapolation regime and exploit holes in the proxy. That is one source of reward hacking.

## 5.4 The KL-Regularized RLHF Objective

Given a prompt distribution $x\sim\mathcal D$, reference policy $\pi_{\mathrm{ref}}$, and reward $r(x,y)$, one standard distribution-level objective is

$$
J(\pi)
=\mathbb E_{x\sim\mathcal D}
\left[
\mathbb E_{y\sim\pi(\cdot\mid x)}r(x,y)
-\beta D_{\mathrm{KL}}
\left(\pi(\cdot\mid x)\|\pi_{\mathrm{ref}}(\cdot\mid x)\right)
\right].
$$

Here $\beta>0$ controls the cost of departing from the reference. Fix $x$, assume a finite set of complete outputs, and take $\pi_{\mathrm{ref}}(\cdot\mid x)$ to be normalized on it with finite real rewards on its support. Define

$$
\pi^*(y\mid x)
=\frac{1}{Z(x)}
\pi_{\mathrm{ref}}(y\mid x)
\exp\left(\frac{r(x,y)}{\beta}\right),
$$

$$
Z(x)=\sum_y\pi_{\mathrm{ref}}(y\mid x)
\exp\left(\frac{r(x,y)}{\beta}\right).
$$

If $\pi_{\mathrm{ref}}(y\mid x)=0$, assigning positive probability to that $y$ makes the KL divergence infinite. For any policy supported by the reference, let $J_x(\pi)$ be the objective at fixed $x$. Substituting $\log \pi^*(y\mid x)=\log \pi_{\mathrm{ref}}(y\mid x)+r(x,y)/\beta-\log Z(x)$ gives

$$
J_x(\pi)=\beta\log Z(x)
-\beta D_{\mathrm{KL}}\bigl(\pi(\cdot\mid x)\|\pi^*(\cdot\mid x)\bigr).
$$

By nonnegativity of KL and its equality condition, $\pi^*$ is the unique optimal distribution on that support. With countably many candidates, check that $Z(x)$ is finite and the relevant expectations exist. A neural network also shares parameters across prompts, so it need not realize this distribution for every $x$.

Sampling implementations often write the shaped reward for a complete output as

$$
\widetilde r(x,y)
=r(x,y)-\beta
\log\frac{\pi(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)},
$$

because taking the expectation over $y\sim\pi$ recovers the KL term. In an autoregressive policy, the sequence log-ratio is the sum of the token log-ratios. The reference policy $\pi_{\mathrm{ref}}$ anchors regularization. The old policy $\pi_{\mathrm{old}}$ introduced below serves as the importance-sampling distribution.

![Trade-off between reward gain and a reference-policy constraint](../../../vol-01/chapter_05/images/kl_anchor_tradeoff.png)

## 5.5 PPO in Language Model Post-Training

Write the state as $s_t=(x,y_{<t})$ and the action as the next token $a_t=y_t$. After sampling trajectories under the old policy $\pi_{\mathrm{old}}$, define the probability ratio

$$
\rho_t(\theta)
=\frac{\pi_\theta(a_t\mid s_t)}
{\pi_{\mathrm{old}}(a_t\mid s_t)}.
$$

PPO maximizes the clipped surrogate objective

$$
J_{\mathrm{clip}}(\theta)
=\mathbb E_t\left[
\min\left(
\rho_t(\theta)\widehat A_t,
\operatorname{clip}(\rho_t(\theta),1-\epsilon,1+\epsilon)
\widehat A_t
\right)
\right].
$$

The estimate $\widehat A_t$ is computed from rewards and estimated values. For a positive advantage, raising $\rho_t$ above $1+\epsilon$ no longer increases that clipped term. For a negative advantage, lowering $\rho_t$ below $1-\epsilon$ can no longer improve it. Clipping operates inside the objective. The actual policy ratios can still cross either boundary.

Within RLHF, PPO uses existing rewards and trajectories to update the policy. The [appendix on reinforcement learning and PPO](../appendices/learning-notes/a.11_rl_and_ppo.md) gives a step-by-step derivation. See the [PPO paper](SOURCE_NOTES.md#user-content-ref-schulman-ppo-2017) and the [InstructGPT paper](SOURCE_NOTES.md#user-content-ref-ouyang-2022).

## 5.6 DPO: From a Regularized Optimal Policy to a Classification Loss

Solving for the reward from the closed-form optimal policy in Section 5.4 gives

$$
r(x,y)
=\beta\log\frac{\pi^*(y\mid x)}
{\pi_{\mathrm{ref}}(y\mid x)}
+\beta\log Z(x).
$$

If the reference policy gives both candidates positive probability, substituting this expression into the Bradley–Terry model cancels $\beta\log Z(x)$ in the reward difference for the same prompt. Standard DPO parameterizes the same probability ratios with the policy $\pi_\theta$ being trained and requires defined log-probabilities for the comparison pair.

$$
\Delta_\theta(x,y^+,y^-)
=\beta\left[
\log\frac{\pi_\theta(y^+\mid x)}
{\pi_{\mathrm{ref}}(y^+\mid x)}
-
\log\frac{\pi_\theta(y^-\mid x)}
{\pi_{\mathrm{ref}}(y^-\mid x)}
\right],
$$

$$
\mathcal L_{\mathrm{DPO}}
=-\mathbb E\log\sigma(\Delta_\theta).
$$

DPO can therefore train the policy directly from preference pairs, bypassing a separately fit reward model, online rollouts at this stage, and a critic. The derivation relies on a KL-regularized optimal policy and the Bradley–Terry preference assumption. Its equivalence claim is limited to those conditions.

For a fixed prompt, take $\beta=1$. Let the reference policy give $(y^+,y^-)$ probabilities $(0.8,0.2)$ and the current policy give $(0.6,0.4)$. The current policy still assigns the winner a higher generation probability, but it has lowered the winner-to-loser probability ratio from $4$ to $1.5$. Thus $\Delta_\theta=\log(3/8)$, the Bradley–Terry model assigns the observation probability $\sigma(\Delta_\theta)=3/11$, and the loss for the pair is $\log(11/3)$. Dividing the probabilities directly shows how the score depends on both policies.

A sequence log-probability is the sum of its token log-probabilities:

$$
\log\pi_\theta(y\mid x)
=\sum_{t=1}^{|y|}\log\pi_\theta(y_t\mid x,y_{<t}).
$$

Length thus enters the objective. Replacing the sum with a length-normalized average can alter length bias, and it also changes the implicit reward associated with standard DPO. Check the length distribution of preference candidates together with truncation and end tokens. See [Rafailov et al., 2023](SOURCE_NOTES.md#user-content-ref-rafailov-dpo-2023) for DPO.

An update can increase the winner-to-loser probability ratio while decreasing the absolute probabilities of both answers. A third candidate whose score rises more can take part of the probability mass. The model engineering wiki computes the same preference loss under two parameterizations and compares where the probabilities go. See the [three-candidate DPO example](https://glenzli.com/books/ai-stuffs/posttraining-deep/#dpo-likelihood).

## 5.7 Sampling, Filtering, and Online Data Loops

### 5.7.1 Best-of-$N$ and Rejection Sampling

For a prompt, draw $N\ge1$ independent candidates and choose the one with the highest reward. A tie-breaking rule is also needed.

$$
i^*\in\arg\max_{1\le i\le N}r(x,y_i),
\qquad y^*=y_{i^*},
\qquad y_1,\ldots,y_N\overset{\mathrm{iid}}{\sim}\pi(\cdot\mid x).
$$

Keep the existing candidates and draw one more. The observed maximum score stays the same or rises, so where the expectation exists, the expected maximum is nondecreasing in $N$. The final output typically favors high-scoring candidates. The total number of candidate tokens grows with the number sampled, and wall-clock time also depends on batching and prefix reuse. Feeding the winning responses back into SFT introduces the selector's preferences into the training data.

Best-of-$N$ fixes the number of candidates and ranks them. Another filter makes an acceptance decision for each candidate. If candidates are proposed independently from $\pi(\cdot\mid x)$ and $y$ is accepted with probability $a(x,y)$, then, with a positive average acceptance rate, the first accepted candidate has a distribution proportional to $\pi(y\mid x)a(x,y)$. Rejection sampling recovers a specified target distribution only when the acceptance rule uses the target-to-proposal ratio and satisfies the envelope condition. Filtering by score alone defines the distribution after filtering.

### 5.7.2 Distribution Differences Between Online and Offline Data

Candidates in an offline preference set come from some behavior policy $\mu$. If the trained $\pi_\theta$ strays far from $\mu$, the data may stop covering failures it commonly produces. An online loop can add candidates from the new policy. Reward models, rules, and human review also need to keep pace. Resampling alone leaves gaps in the supervision signal.

## 5.8 Verifiable Rewards, GRPO, and Strengthening Reasoning

Mathematics, programming, and formal tasks can take feedback from final answers, unit tests, or proof checkers. Consider the variant with one outcome reward per answer. Sample $G\ge2$ nonempty answers $y_1,\ldots,y_G$ for the same prompt $x$ from the old policy and obtain finite real rewards $r_i$. One group-normalized advantage with a stabilizing term in the denominator is

$$
\widehat A_i
=\frac{r_i-\bar r}
{\sqrt{G^{-1}\sum_{j=1}^{G}(r_j-\bar r)^2}+\varepsilon_{\mathrm{std}}},
\qquad
\bar r=\frac1G\sum_{j=1}^{G}r_j,
\qquad \varepsilon_{\mathrm{std}}>0.
$$

GRPO-style objectives use within-group relative advantages in place of a separately trained value critic. One representative clipped form is

$$
J_{\mathrm{GRPO}}(\theta)
=\frac1G\sum_{i=1}^{G}\frac1{|y_i|}
\sum_{t=1}^{|y_i|}
\min\left(
\rho_{i,t}\widehat A_i,
\operatorname{clip}(\rho_{i,t},1-\epsilon_{\mathrm{clip}},1+\epsilon_{\mathrm{clip}})
\widehat A_i
\right)
-\beta\mathcal K,
$$

Here $\rho_{i,t}$ is the ratio between new and old policies for the same prefix and token, $\epsilon_{\mathrm{clip}}>0$ is the clipping width, and $\mathcal K$ is an estimate of KL to the reference policy. Outcome supervision uses the same $\widehat A_i$ for every token in an answer. DeepSeekMath also gives a process-supervised variant with advantages that depend on the position within the answer. State the standard deviation, KL estimator, and token normalization.

Subtracting the group mean cancels any additive shift of the rewards exactly. With $\varepsilon_{\mathrm{std}}=0$ and a nonzero standard deviation, positive rescaling also leaves $\widehat A_i$ unchanged. With a stabilizing term, the scaling effect is negligible only when the standard deviations before and after scaling are both much larger than that term. If all rewards in a group match, for example if every candidate answer is wrong, the relative advantages are zero. A retained KL term can still give regularization gradients for the group.

A verifiable reward usually establishes that a test passed. The faithfulness of the reasoning text to the internal causal process requires separate evidence. A model can exploit gaps in tests, numerical tolerances, environment state, or leaked answers. Hidden tests, sandboxes, process checks, and adversarial examples address different risks. See [Shao et al., 2024](SOURCE_NOTES.md#user-content-ref-shao-deepseekmath-2024) and [DeepSeek-AI, 2025](SOURCE_NOTES.md#user-content-ref-deepseek-r1-2025).

## 5.9 Refusal and Safety Post-Training

An evaluation can pair requests that share vocabulary but differ in purpose. One explicitly asks to perform a dangerous action and the other asks only how to defend against it. Record refusals on dangerous requests and completions on answerable requests separately to detect blanket refusal. For tool use, also check which actions the runtime actually authorized. See [Chapter 11](ch11_agents_tools_systems.md).

## 5.10 Data Engineering for Post-Training

Continued pretraining exposes a model to more domain material. If it should deliver conclusions in a fixed domain interface, supervised fine-tuning can use question-and-answer examples that preserve the roles and format. The two data sources can be used in sequence or combined in the training recipe.

Record which teacher generated synthetic answers, what verification they passed, and whether humans revised them. If a student repeatedly makes the teacher's error on a class of questions, these records help trace whether the error entered in generation, selection, or revision.

## 5.11 Distillation

Suppose teacher and student use the same vocabulary and prefix $c_t$ and compute distributions $p_{\mathrm{teach},T}$ and $p_{\mathrm{stud},T}$ at temperature $T>0$. A common term for logit distillation is

$$
\mathcal L_{\mathrm{KD}}
=T^2\sum_t
D_{\mathrm{KL}}
\left(p_{\mathrm{teach},T}(\cdot\mid c_t)
\|p_{\mathrm{stud},T}(\cdot\mid c_t)\right).
$$

With the teacher fixed, the derivative of the single-position loss multiplied by $T^2$ with respect to student logit $j$ is $T(p_{\mathrm{stud},T}(j\mid c_t)-p_{\mathrm{teach},T}(j\mid c_t))$. With both sets of logits fixed and at high temperature, the probability difference in parentheses is $O(T^{-1})$. The factor compensates in scale for the additional shrinkage of gradients at high temperature. In practice, the recipe can also include cross-entropy on true labels. If the available teacher outputs are text only, use teacher samples or trajectories to train the student. If the tokenizers differ, computing this KL directly token by token requires defining a shared event space. See [Hinton et al., 2015](SOURCE_NOTES.md#user-content-ref-hinton-distillation-2015).

The student acquires those aspects of teacher behavior that it can learn from the distillation data. The teacher's weights and full internal mechanism are not transferred by this objective. Student architecture, capacity, tokenizer, sampling distribution, and selector constrain what it can learn.

## 5.12 LoRA, QLoRA, and Parameter-Efficient Adaptation

For frozen weights $W_0\in\mathbb R^{d_{out}\times d_{in}}$, LoRA restricts the update to

$$
W'=W_0+\Delta W,
\qquad
\Delta W=\frac{\alpha}{r}BA,
$$

where

$$
A\in\mathbb R^{r\times d_{in}},
\qquad
B\in\mathbb R^{d_{out}\times r},
\qquad
r\ll\min(d_{in},d_{out}).
$$

The layer has this many trainable parameters:

$$
r(d_{in}+d_{out}),
$$

The full matrix has $d_{in}d_{out}$ parameters. The original LoRA initializes $A$ randomly and $B$ at zero, so initially $\Delta W=0$ but the loss gradient can still update $B$ first. If both factors start at zero, their initial loss gradients both vanish. The factor $\alpha/r$ controls the size of the update. The choice of target matrices determines what the adaptation can change.

QLoRA freezes base weights stored in 4-bit form and dequantizes them as needed in the computation. Gradients pass through the frozen base model operations to the LoRA modules. The optimizer maintains state and applies updates only for trainable parameters. This saves training memory. If a merged adapter is to be quantized again, check the error after merging.

See [Hu et al., 2021](SOURCE_NOTES.md#user-content-ref-hu-lora-2021) and [Dettmers et al., 2023](SOURCE_NOTES.md#user-content-ref-dettmers-qlora-2023).

![The structure of a low-rank LoRA update](../../../vol-01/chapter_05/images/lora_diagram.png)

![Illustrative relationship between LoRA rank and adaptation performance](../../../vol-01/chapter_05/images/lora_rank_tradeoff.png)

## 5.13 Model Merging

If several fine-tuned models start from the same base, the simplest task-vector combination is

$$
W_{\mathrm{merge}}
=W_0+\sum_k\alpha_k(W_k-W_0).
$$

Matching weight shapes permits the operation. Functional compatibility requires evaluation. Fine-tuning trajectories can make conflicting changes along the same parameter directions, and adapters may have different ranks, scaling, and target modules. Evaluate the merged model again. The component models' scores cannot simply be added.

![Relationships among open models, adapters, and derived artifacts](../../../vol-01/chapter_05/images/open_model_ecosystem.svg)

## 5.14 Evaluating Post-Training

First fix the model artifacts, chat template, system prompt, decoding settings, tool versions, and maximum length. Otherwise a comparison may capture differences in serving configuration alongside differences in post-training.

Have both versions answer the same set of questions, hide the model names, and randomize which answer is shown on the left and right. If a loss, tie, and win on each question are scored as $w_i\in\{0,\tfrac12,1\}$, the average giving half credit to ties is

$$
\widehat s=\frac1n\sum_{i=1}^{n}w_i.
$$

Interpret this score separately from a win rate that counts only wins. If each question has multiple annotators, first state how their scores are aggregated. If questions are sampled independently, an interval can be computed by resampling at the question level. Evaluation can also check regressions on existing tasks and use questions with objective answers to test whether a judge simply prefers longer replies.

The same questions can show how post-training has changed answers. Once the model is served, also measure how long users wait for the first token and how quickly an answer continues to arrive after it has begun.

The [volume sources](SOURCE_NOTES.md) collect the cited work on InstructGPT, PPO, DPO, DeepSeekMath, GRPO, Constitutional AI, distillation, LoRA, and QLoRA.
