# Chapter 5: How Autoregression, Diffusion, and Flow Differ in Execution

The same denoiser can jump directly from time 999 to 749 or denoise through successive times. Replaying either execution requires knowing the schedule and how each step updates the state. See [Chapter 8 of Volume I](../vol-01/ch08_generative_media_diffusion_flow.md) for the training methods.

## 5.1 A Shared Execution Interface

Given an initial state $s_0$ and condition $c$, if one update takes one network evaluation, step $k$ can be written as

$$
u_k=f_\theta(s_k,k,c),
\qquad
s_{k+1}=F(s_k,u_k,k,\xi_k),
$$

Here $s_k$ is the current state, $u_k$ the network output, $F$ the update rule defined separately from or together with the model, and $\xi_k$ an optional random input. A multistage solver can evaluate the network again at an intermediate state within the same update, as in Section 5.6.

A complete trace also records the termination condition and the artifact used for final decoding.

## 5.2 Left-to-Right Autoregression

A single update in [Chapter 4](ch04_decode_loop_streaming.md) selects a token from the logits and appends it to the established prefix. That choice fixes the input to the next model call. Encoder–decoder models can use the same procedure. The encoder output is a fixed condition while the decoder cache grows with the generated sequence. To calculate the probability of an EOS-terminated output, include the final EOS selection under the actual decoding policy.

## 5.3 State and Updates in Continuous Diffusion

Use [Volume I's forward noise schedule](../vol-01/ch08_generative_media_diffusion_flow.md#85-diffusion-forward-corruption-and-reverse-generation). For $t=1,\ldots,T$, set $\alpha_t=1-\beta_t$, $\bar\alpha_0=1$, and $\bar\alpha_t=\prod_{r=1}^t\alpha_r$, with $0<\beta_t<1$. Generation starts from the prior $x_T\sim\mathcal N(0,I)$. If the network predicts noise $\epsilon_\theta(x_t,t,c)$, one DDPM-style reverse update is

$$
x_{t-1}=
\frac{1}{\sqrt{\alpha_t}}
\left(
x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}
\epsilon_\theta(x_t,t,c)
\right)
+\sigma_t\xi_t,
$$

Here $\xi_t\sim\mathcal N(0,I)$, and the noise term is often zero on the final step. The sampler determines $\sigma_t$. The formula applies when the network parameterization, time indices, and variance conventions agree. Check these definitions before porting the update to another scheduler.

The execution state is a whole tensor.

```text
s_t = (x_t, timestep_index, scheduler_state, rng_state)
```

A network call usually produces a prediction of the same shape as $x_t$, and one update affects every spatial position. An intermediate state can be previewed as a whole and may change at later steps. See [Sources](SOURCES.md#continuous-diffusion-latents-and-guidance) for the original DDPM and DDIM papers.

## 5.4 DDIM: One Network, Different Execution Paths

First recover an estimate of the clean sample from the predicted noise.

$$
\widehat x_0=
\frac{x_t-\sqrt{1-\bar\alpha_t}\,\epsilon_\theta(x_t,t,c)}
{\sqrt{\bar\alpha_t}}.
$$

A sampler can skip steps along any strictly decreasing schedule $T=t_0>t_1>\cdots>t_N=0$. At a current time $t$ with next scheduled time $s<t$, a DDIM-style update is

$$
x_s=
\sqrt{\bar\alpha_s}\widehat x_0
+\sqrt{1-\bar\alpha_s-\sigma_{t\to s}^2}\,
\epsilon_\theta(x_t,t,c)
+\sigma_{t\to s}\xi_t,
\qquad
0\le \sigma_{t\to s}^2\le 1-\bar\alpha_s.
$$

The constraint keeps the second square root defined, and $\xi_t\sim\mathcal N(0,I)$. At $s=0$, $\bar\alpha_0=1$ implies $\sigma_{t\to0}=0$, so the update returns $\widehat x_0$ directly. A step to the adjacent time uses $s=t-1$. A jump from $999$ to $749$ uses $\bar\alpha_{749}$. If $\sigma_{t\to s}=0$ on every step, fixing the initial noise and numerical implementation fixes the update path. The random source still determines the initial state.

[The two-dimensional example in Chapter 7](ch07_end_to_end_traces.md#78-trace-two-a-two-dimensional-numerical-kernel) checks skipped updates and the endpoint convention.

## 5.5 Latent Diffusion and Conditional Guidance

Encode the text to obtain the condition and use a random source to initialize the latent $z_T$. Each step predicts at $t$, then the scheduler updates the latent to the next scheduled time $s$. With [the classifier-free guidance convention in Volume I](../vol-01/ch08_generative_media_diffusion_flow.md#87-conditioning-and-guidance), concatenate the condition and baseline along the batch dimension to obtain two predictions in one call. When a negative prompt is configured, use its condition for the baseline.

Scale the terminal latent as specified, decode it with the VAE, postprocess the pixels, and encode the file. The latent, pixels, and file bytes can be compared separately. [The image trace in Chapter 7](ch07_end_to_end_traces.md#77-trace-two-conditioning-denoising-and-pixels) gives the batch order for the two conditions and the per-step shapes.

The one-step guidance formula combines predictions at the current time. The final generated distribution depends on solving along the actual schedule. The Model Engineering Wiki uses a Gaussian example to compare two orders of operations and integrate a reverse ODE directly. [CFG variance at each time and at the sampling endpoint](https://glenzli.com/books/ai-stuffs/generation-mechanisms/#diffusion-guidance)

## 5.6 Flow and ODE Integration

A flow model learns a time-dependent vector field.

$$
\frac{dx}{dt}=v_\theta(x,t,c).
$$

Evaluating the model returns a local velocity. The numerical solver determines the discrete trajectory. An explicit Euler step is

$$
x_{k+1}=x_k+h_kv_\theta(x_k,t_k,c).
$$

Heun's method uses two network evaluations per step.

$$
k_1=v_\theta(x_k,t_k,c),
$$

$$
\widetilde x=x_k+h_kk_1,
\qquad
k_2=v_\theta(\widetilde x,t_k+h_k,c),
$$

$$
x_{k+1}=x_k+\frac{h_k}{2}(k_1+k_2).
$$

Record solver updates and NFE (number of function evaluations) separately. Here NFE counts evaluations of the vector field: one per Euler step and two per Heun step above. With classifier-free guidance, one field evaluation can use two condition-dependent predictions batched into one call. To compare computational cost, also record batch sizes and actual network calls.

A solver fixture you can compute by hand is $dx/dt=-x$ with $x(0)=1$. Four Euler steps of size $h=0.25$ give

$$
x_4=(1-0.25)^4=0.31640625.
$$

The exact value is $e^{-1}\approx0.367879$. At the same step size, Heun multiplies the state by $1-h+h^2/2=0.78125$ at each step and reaches about $0.372529$ after four steps. The discretization errors differ. See [Sources](SOURCES.md#flow-and-numerical-integration) for the execution context of Flow Matching.

## 5.7 The Markov Interface of Discrete Diffusion

Use [the discrete transition matrix in Volume I](../vol-01/ch08_generative_media_diffusion_flow.md#811-iterative-denoising-in-discrete-state-spaces). The forward process can perturb positions independently conditional on the preceding state. The reverse model can still read the full sequence. One implementation predicts the class at the preceding step directly. Another D3PM parameterization first predicts a distribution over $x_0$, uses it to weight the forward joint probabilities, then sums and normalizes to obtain the reverse transition probabilities.

The execution state is usually a fixed-length discrete tensor.

```text
s_t = (token_grid_or_sequence, noise_level, reverse_schedule, rng_state)
```

One update can process several positions at once. A sampler that revises repeatedly can also change filled tokens. Even if a token ID stays the same, a change at another bidirectionally attended position can change its representation. An incremental algorithm that avoids recomputing the whole sequence each round must account for those dependencies.

See [Sources](SOURCES.md#discrete-diffusion-and-masked-revision) for the structured discrete transitions used by D3PM.

## 5.8 Parallel Revision by Masking

Masked generation is a concrete way to implement discrete iteration. D3PM describes a broader range of discrete denoising constructions. Fix output length $n$ and initialize every position to `[MASK]`. At round $k$:

```text
logits = model(current_tokens, condition, round=k)
proposals = sample token for every masked position
confidence = score each proposal
commit_count = schedule(k, total_rounds, n)
commit highest-confidence positions with deterministic tie-break
optionally remask low-confidence previously filled positions
advance round
```

If positions are committed without remasking, the mask sets satisfy

$$
M_{k+1}\subseteq M_k.
$$

If revision is allowed, record which positions are remasked or rewritten at each round. The number of commitments in a round cannot exceed the number of masked positions. A complete sample is delivered with an empty mask set. Confidence ranking, tie-breaking, per-position random draws, and the commitment schedule can all change the result.

MaskGIT is a representative example of parallel revision. Masked diffusion for language is an active research area, and the parallelism of one execution method does not establish that it has replaced autoregressive models. See [Sources](SOURCES.md#discrete-diffusion-and-masked-revision) for primary references.

## 5.9 Comparing Four Algorithm Families

| Property | Autoregression | Continuous diffusion | Discrete diffusion or masked revision | Flow or ODE |
|---|---|---|---|---|
| State | Fixed token prefix and cache | Whole continuous noise tensor | Whole discrete state and mask or noise level | Whole continuous state |
| One network output | Next-token logits | Predicted noise, sample, or score | Per-position class predictions or reverse transitions | Vector field |
| Unit of update | Usually appends one token | Updates all continuous positions | Updates or revises several discrete positions | One numerical integration step |
| Revision of earlier content | Usually unavailable | Possible | Possible, or positions lock across rounds | Possible |
| Length | Often determined dynamically by EOS | Tensor shape set in advance | Usually predefined or decided by a separate mechanism | Tensor shape set in advance |
| Main sequential axis | Output tokens | Noise timesteps | Revision rounds | Integration time |
| Natural streaming | Well suited | Usually whole-state previews | Revisable draft or final result | Usually whole-state previews |
| Typical source of randomness | Categorical selection | Initial noise and optional stepwise noise | Initial perturbation and per-position sampling | Initial draw from the base distribution. ODE steps can be deterministic |
| Stop rules | EOS, stop match, or length limit | End of the schedule | Round limit, no masks, or acceptance rule | Integration endpoint or tolerance |

A “step” has meaning once its state and update unit are specified. A reasoning step written in a language output is token content, with no direct correspondence to a numerical solver step.

## 5.10 Shared Pseudocode and Invariants

```text
state = initialize(condition, rng, algorithm_config)
record initial_state_metadata

while schedule.has_next() and not terminal(state):
    k = schedule.next()
    assert state is valid for k
    state, rng = advance(state, k, condition, evaluate_model, rng, sampler_config)
    record state shape, update metadata, rng counter

assert terminal(state)
output = decode_final_state(state, decoder_artifact)
```

Before advancing, check the schedule index, state shape, and prediction parameterization. Record the update and random draws. Once `terminal` holds, proceed to final decoding. If the schedule runs out before the termination condition is met, report the corresponding execution failure.

## 5.11 Reproduction Records

**Autoregression.** Save the template, tokenizer, input IDs, model snapshot, processor order, token selected at each step, random source, stop rules, and cache positions.

**Continuous diffusion, including latent diffusion.** Save the text encoder and input tokens, initial noise algorithm, latent shape and data type, denoiser and VAE, prediction parameterization, full timestep list, sampler formula and parameters, guidance configuration, and random source for extra noise at each step.

**Discrete diffusion.** Save the vocabulary, initial perturbation or mask, transition matrix and noise schedule, output length, candidates at each round, positions committed or remasked, tie-breaking rule, and per-position random source.

**Flow.** Save the sample from the base distribution, vector-field model checkpoint, integration direction, solver, step size or tolerance, NFE, and which adaptive step attempts were accepted or rejected.

Bit-for-bit replay also requires fixing the numerical libraries and hardware path. Algorithm-level replay needs a declared criterion for tensor errors and final outputs.

## 5.12 Failure Conditions

| Failure | Interface | Result |
|---|---|---|
| Treating $v$-prediction as noise prediction | Model output or update | Systematic error in every step |
| Reversing scheduler timesteps | Schedule | Reverse update and noise level mismatch |
| Swapping the two CFG batch conditions | Condition combination | Guidance direction and baseline are mismatched |
| Incorrect VAE scaling factor | Output decoder | Abnormal contrast or amplitude |
| Uncommitted positions when the mask schedule runs out | Termination or progress | Unresolved masks in the output |
| Recording only “20 steps” for an adaptive ODE solver | Solver trace | Cannot reconstruct accepted and rejected steps |
| Treating an intermediate diffusion preview as a stable prefix | Transport semantics | The client appends previews that should replace one another |
| Comparing steps without accounting for NFE | Cost accounting | Misleading compute comparison |
