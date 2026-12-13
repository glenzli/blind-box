# Chapter 3: From Logits to the Next Token

A grammar constraint can exclude even the token with the highest raw score. Before sampling, the runtime can adjust scores, remove candidates, and renormalize. When an interface reports a log probability, first identify the distribution it comes from.

## 3.1 Four Distinct Objects

Let the vocabulary size be $|V|$ and the last hidden state $h\in\mathbb R^d$. The vocabulary projection gives

$$
z^{\mathrm{raw}}=W_Uh+b_U\in\mathbb R^{|V|},
\qquad W_U\in\mathbb R^{|V|\times d}.
$$

At least four objects matter during execution.

1. **Raw logits** $z^{\mathrm{raw}}$: the direct output of the model's forward pass.
2. **Processed logits** $z^{\mathrm{proc}}$: scores after penalties, masks, and temperature are applied in the declared order.
3. **Candidate set** $C\subseteq V$: the tokens retained by constraints and truncation methods such as grammar masking, top-k, and top-p.
4. **Actual selection distribution** $p^{\mathrm{sel}}$: categorical sampling uses the final candidates' normalized probabilities. With greedy decoding, the selection distribution puts all mass on the one winning token.

A token can rank differently at these stages or become ineligible. An API must identify which stage its `logprob` refers to.

## 3.2 Decoding State

Repetition penalties, grammar constraints, and stop matching depend on history as well as scores. Before selection at step $t$, write the decoding state as follows.

```text
DecoderState_t = {
    prompt_token_ids,
    selected_token_ids: y[1:t-1],
    token_counts,
    sequence_constraint_state,
    grammar_state,
    stop_matcher_state,
    rng_algorithm,
    rng_state_or_counter,
    step_index: t,
    finish_status: RUNNING
}
```

The numerical contents of the Transformer's KV cache belong to model state. At the start of step $t$, both the cache and the raw logits use the same conditioning prefix, `prompt + y[1:t-1]`.

**Invariant 3.1.** Each processor may read only its declared state and return new logits, a candidate mask, or updated processor state. The selected token history is immutable.

## 3.3 Processor Order Is Part of the Configuration

Inference libraries can use different orders. The traces in this book use the following reference pipeline.

```text
raw logits
1. model/control-token mask
2. minimum-length EOS mask
3. grammar allowed-token mask
4. banned-sequence and no-repeat masks
5. repetition/presence/frequency transforms
6. temperature scaling
7. top-k support mask
8. stable softmax on the remaining support
9. top-p support mask and final renormalization
10. greedy or categorical selection
```

When replaying a service that uses another order, record the order, version, and parameters of each processor. Temperature, truncation, and nonlinear penalties generally do not commute.

$$
P_i(P_j(z))\neq P_j(P_i(z)).
$$

A hard mask usually represents an ineligible token by $-\infty$. Before softmax, check for at least one finite candidate and for NaN or positive infinity among unmasked scores. An empty candidate set is a constraint failure. Invalid numerical values are numerical errors.

## 3.4 Hard Constraints and Grammar State

Let $V_{\mathrm{text}}$ be the set of ordinary text tokens. Given the current detokenizer state, candidate $i$ corresponds to the bytes $\operatorname{bytes}_t(i)$ to be consumed. The set allowed by grammar state $q_t$ is

$$
A_t=\{i\in V_{\mathrm{text}}:\delta(q_t,\operatorname{bytes}_t(i))
\text{ 可到达接受状态}\}.
$$

The processor sets

$$
z_i'=
\begin{cases}
z_i,&i\in A_t,\\
-\infty,&i\in V_{\mathrm{text}}\setminus A_t.
\end{cases}
$$

A token can carry part of an escape sequence or UTF-8 character. Grammar state should track the vocabulary's output bytes and intermediate decoding state. A display string obtained by decoding each ID separately can omit these fragments. After selecting $y_t$, update

$$
q_{t+1}=\delta(q_t,\operatorname{bytes}_t(y_t)).
$$

Handle control tokens such as EOS separately. A protocol that requires complete JSON should allow EOS only once the grammar has reached an accepting state and the stop rules permit it. Token-level constraints can keep a prefix valid even when a length limit or cancellation leaves the JSON value incomplete. Tool calls require independent parsing, structural validation, and semantic checks. See [Chapter 6](ch06_tools_runtime_boundary.md).

## 3.5 History-Dependent Penalties

Let $c_i$ count occurrences of token $i$ in the specified history. A common presence and frequency transform is

$$
z_i'=z_i-\lambda_{\mathrm{presence}}\mathbf 1[c_i>0]
-\lambda_{\mathrm{frequency}}c_i.
$$

Another family of sign-aware repetition penalties uses $r\geq1$.

$$
z_i'=\begin{cases}
z_i/r,&c_i>0\text{ 且 }z_i>0,\\
r z_i,&c_i>0\text{ 且 }z_i\leq0,\\
z_i,&c_i=0.
\end{cases}
$$

Give the two algorithms distinct settings rather than overloading the label `repetition_penalty`. The execution configuration must also specify whether the prompt contributes to counts, whether it counts token IDs or text spans, and whether it excludes special tokens.

No-repeat n-gram and banned-sequence constraints use state automata. They block only the next token that would complete a specified suffix. Permanently masking every token in the sequence would constrain the output too much.

## 3.6 Temperature and Stable Softmax

The reference pipeline applies temperature $T>0$ to the finite logits after penalties.

$$
\widetilde z_i=z_i'/T.
$$

For the current candidate set $C$, stable softmax is

$$
p_i=
\begin{cases}
\dfrac{\exp(\widetilde z_i-m)}
{\sum_{j\in C}\exp(\widetilde z_j-m)},&i\in C,\\
0,&i\notin C,
\end{cases}
$$

Here $m=\max_{j\in C}\widetilde z_j$. With $T<1$, finite logit differences grow. With $T>1$, they shrink. Rescaling the logits adds no information about whether the sentence is factually correct.

An implementation can first take $m_0=\max_{j\in C}z'_j$ and use $(z'_i-m_0)/T$ as the exponent input. Because $T>0$, this expression equals $\widetilde z_i-m$ and avoids dividing a large common offset by a very small temperature.

APIs often treat `temperature = 0` as a special case for greedy selection. The formula above requires positive temperature. A precise interface exposes `strategy = greedy` directly or documents what the zero-temperature branch does.

## 3.7 Precise Definitions of Top-k and Top-p

When top-k is enabled, choose a positive integer $k$. With $m$ finite candidates, retain the $\min(k,m)$ highest-scoring entries. Use a stable rule at the boundary, such as breaking ties by ascending token ID.

Top-p sorts the positive-probability candidates in descending order, $i_1,\ldots,i_m$, breaking ties by the same stable rule. Find the first prefix satisfying

$$
\sum_{r=1}^{K}p_{i_r}\geq p_0
$$

with the smallest $K\geq1$, retain $i_1,\ldots,i_K$, and renormalize. With $p_0=1$, keep all positive-probability candidates directly. This avoids failing to find a prefix when floating-point accumulation falls just below $1$. The reference pipeline applies top-k first, so top-p reads the normalized post-top-k probabilities. Reversing the order can change which candidates survive.

The boundary conditions should be explicit.

- Whether $k\leq0$ disables top-k or is invalid.
- How to handle $p_0\notin(0,1]$.
- Whether NaN, positive infinity, and a vector of all negative infinities cause an immediate failure.
- The minimum number of tokens to retain.
- Floating-point precision and comparison rules near the cumulative threshold.

See [Sources](SOURCES.md#decoding-constraints-and-random-numbers) for the original work on nucleus sampling.

## 3.8 Selection and Random-Number Consumption

Greedy decoding selects

$$
y_t=\arg\max_{i\in C}z_i^{\mathrm{proc}},
$$

using the declared tie-break rule. If the API also reports normalized candidate scores, it should label them as a reference distribution. Categorical sampling draws from the final $p^{\mathrm{sel}}$. The reference implementation orders validated positive-probability candidates by ascending token ID, generates $u\in[0,1)$, and selects the first token whose cumulative probability exceeds $u$.

```text
function categorical(candidate_ids, probabilities, rng):
    order candidates by token_id
    u = rng.next_uniform_01()
    cumulative = 0
    for id, p in candidates:
        cumulative += p
        if u < cumulative:
            return id, rng.updated_state
    return last_candidate, rng.updated_state  # rounding guard
```

Replaying selection from a seed also requires fixing the pseudorandom algorithm, initial stream and subsequence, number of draws per step, candidate order, and floating-point accumulation. When dynamic batching shares a global random source, other requests can change which random numbers this request receives. An independent counter-based stream per request avoids this interference.

## 3.9 A Complete Selection by Hand

Suppose the grammar and control masks leave only `A`, `B`, and `C`. Their raw logits are

$$
(2.0,1.5,0.5).
$$

With history counts $c_A=2,c_B=1,c_C=0$ and presence penalty $0.1$ and frequency penalty $0.2$, the processed scores are

$$
(1.5,1.2,0.5).
$$

With $T=0.8$, the scaled logits are

$$
(1.875,1.5,0.625).
$$

Stable softmax gives approximately

$$
(0.507,0.348,0.145).
$$

Taking top-p with $p_0=0.8$, the minimal prefix is `A`, `B`. Renormalizing gives approximately

$$
p^{\mathrm{sel}}=(0.593,0.407,0).
$$

With cumulative intervals in order `A`, `B`, the reference PRNG draw $u=0.63$ selects `B`. The raw softmax probability of `B`, its post-penalty softmax probability, and its actual selection probability differ. Specify which one you mean when reporting “the probability of `B`.”

Change the threshold to $0.87$ to see why order matters. Normalizing the three raw scores gives A and B a combined probability of about $0.878$, so applying top-p first removes C. With penalties and temperature applied first, A and B sum to about $0.855$, so C survives.

## 3.10 State Transitions After Selection

Once $y_t$ is selected, the decoder updates its state in a fixed order.

```text
selected_token_ids.append(y_t)
token_counts[y_t] += 1
if is_text_token(y_t):
    sequence_constraint_state.consume(y_t)
    grammar_state.consume(bytes_for_grammar(y_t))
rng_state = rng_state_after_selection
step_index += 1
```

After incremental detokenization, the byte-level stop matcher receives the bytes intended for display. EOS follows the declared control path. The model can stop computing when the output limit is reached, the grammar requires termination, or the stop matcher finds a match. The output stream may still be DRAINING, as defined in Chapter 4. If generation continues, `decode_one` writes the current token's KV data and produces fresh raw logits.

Acceptance and termination are separate decisions. A closed JSON value may put the grammar in an accepting state while the protocol still permits trailing whitespace. The runtime must say whether to stop immediately, allow only whitespace or EOS, or continue generating freely.

## 3.11 Multi-Candidate Decoding Maintains a Set of States

Beam search maintains at most $B_w$ hypotheses.

$$
\mathcal H_t
=\{(y_{1:t}^{(b)},\ell_t^{(b)},K_t^{(b)},d_t^{(b)})\}_{b=1}^{B_w}.
$$

Here $\ell_t^{(b)}$ is the cumulative score, $K_t^{(b)}$ the logical KV branch, and $d_t^{(b)}$ the constraint, stop, and processor state. Expansion is followed by retaining the highest-scoring branches globally. Length penalties, EOS completion rules, and tie-breaking are part of the algorithm. Width one generally resembles greedy decoding and need not reproduce random sampling.

The streaming example follows a single path with greedy or categorical selection. Multiple paths still obey the same state ownership and stopping conventions.

## 3.12 Failure Conditions and Diagnostics

| Failure | First anomaly | Handling |
|---|---|---|
| No finite token after processing | Empty candidate support | Return a constraint error before calling the sampler |
| Processor order is unversioned | Identical logits give different candidates | Record ordered processors and versions |
| Grammar uses characters and tokenizer uses bytes | False acceptance or rejection at a token boundary | Use the same token bytes |
| Same seed with a shared RNG stream | Different tokens when concurrency changes | Use per-request RNG state or counters |
| Minimum-length mask blocks a stop token | Conflicting configuration | Reject at validation or specify precedence |
| Raw log probability labeled as sampled | Incorrect interpretation of the observation | Name the stage and normalization set |
| Floating-point NaN enters sorting | Unstable ordering | Detect and fail explicitly |

To find the first selection difference, compare raw scores, processor order, the final candidates, and random draws. The differing token must pass through [stop matching and streaming](ch04_decode_loop_streaming.md) before it can affect the interface.
