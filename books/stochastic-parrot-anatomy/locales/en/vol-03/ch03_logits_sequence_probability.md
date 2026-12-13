# Chapter 3: Logits, Token Probabilities, and Sequence Events

How do position-by-position token scores give the probability of writing a full sentence and stopping at its end? Start with logits at one position, then account for every position, the stop event, and alternative forms of the answer.

## 3.1 Softmax Identifies Relative Logits

For vocabulary $V$, the output projection maps the last hidden state $h$ to

$$
z=W_Uh+b,
\qquad W_U\in\mathbb R^{|V|\times d},
\qquad z\in\mathbb R^{|V|}.
$$

At temperature 1,

$$
q_i=\frac{e^{z_i}}{\sum_je^{z_j}}.
$$

The probability ratio for two tokens satisfies

$$
\frac{q_i}{q_j}=e^{z_i-z_j},
\qquad
\log\frac{q_i}{q_j}=z_i-z_j.
$$

Logit differences therefore determine odds. An absolute logit value has no independent probabilistic meaning.

**Proposition 3.1 (Softmax equivalence classes).** For finite vectors $z,z'$,

$$
\operatorname{softmax}(z)
=\operatorname{softmax}(z')
$$

holds exactly when there is a constant $c$ such that $z'=z+c\mathbf 1$.

**Proof.** Under $z'=z+c\mathbf 1$, multiplying the numerator and denominator by $e^c$ leaves the distribution unchanged. Conversely, if the two softmax distributions agree, then for all $i,j$,

$$
e^{z_i-z_j}=\frac{q_i}{q_j}=e^{z'_i-z'_j},
$$

Hence $z'_i-z_i=z'_j-z_j$. The difference is independent of the coordinate. Call it $c$.

Model probabilities identify logits up to a common shift. To compare raw logits across implementations, subtract a common reference coordinate or use logit differences.

## 3.2 Log-Sum-Exp and Numerical Stability

Define

$$
\operatorname{LSE}(z)=\log\sum_je^{z_j}.
$$

Then

$$
\log q_i=z_i-\operatorname{LSE}(z).
$$

To prevent exponential overflow, take $m=\max_jz_j$ and compute

$$
\operatorname{LSE}(z)
=m+\log\sum_je^{z_j-m},
$$

To obtain log probabilities, subtract directly in the maximum-shifted coordinates.

$$
\log q_i=(z_i-m)-\log\sum_je^{z_j-m}.
$$

This bounds the exponent inputs and avoids adding a large offset back only to subtract another large number. Exponentiate the result if you need probabilities. Rounding can still reorder near ties, especially at the top-k boundary. [Numerical details of softmax and cross-entropy](../appendices/learning-notes/a.7_softmax_crossentropy.md)

## 3.3 The Condition Includes the Full Prefix Visible to the Model

Write the step-$t$ distribution as

$$
q_\theta(x_t\mid x_{<t},c),
$$

Here $c$ includes system and user messages, tool results, image encodings, retrieved passages, chat-template control tokens, and the input actually left after truncation. Identical-looking questions can give different conditions after different templates serialize them.

Probabilities under different prompts correspond to different conditions. To study prompt sensitivity, treat the prompt transformation as the explanatory variable and check whether it changes meaning, formatting, and candidate position together.

With a finite context window, the condition is the retained token window. Text removed from the submitted input is outside that condition.

## 3.4 Chain Probabilities for Fixed-Length Sequences

For a fixed token sequence $y_{1:m}$,

$$
q_\theta(y_{1:m}\mid c)
=\prod_{t=1}^{m}
q_\theta(y_t\mid c,y_{<t}),
$$

$$
\log q_\theta(y_{1:m}\mid c)
=\sum_{t=1}^{m}
\log q_\theta(y_t\mid c,y_{<t}).
$$

Each term uses that candidate's own prefix. If both condition and candidate fit in the scoring window, one causal Transformer pass with a causal mask can obtain the conditional probabilities in parallel. The first-step distribution applies only to the first position.

In stepwise generation, the product is the probability of the cylinder event that the first $m$ tokens equal $y_{1:m}$. Under stopping at EOS, this interpretation requires no EOS before position $m$. An EOS earlier in the specified sequence means the actual process cannot reach its end, so the event has probability zero. The model can still score the fixed sequence as input. The next section gives the probability that the complete answer is exactly $y_{1:m}$.

## 3.5 Variable-Length Answers Include a Termination Event

Let EOS be the only termination token, with $m\ge 0$ and no EOS in $y_{1:m}$. The mass of the full finite answer is

$$
q_\theta^{\mathrm{fin}}(y_{1:m}\mid c)
=\left[
\prod_{t=1}^{m}
q_\theta(y_t\mid c,y_{<t})
\right]
q_\theta(\mathrm{EOS}\mid c,y_{1:m}).
$$

The masses of finite answers sum to 1 exactly when the process eventually stops with probability 1. A positive probability of never generating EOS leaves the finite answers with total mass below 1. A service can end the run earlier at a length limit or timeout. Its event space must include those outcomes.

Comparing exact answers of different lengths requires the probability of stopping at the specified point. The system's events also account for stop strings, output token caps, and client-side truncation.

## 3.6 Length and Three Kinds of Scores

The total log probability is

$$
\ell_{\mathrm{sum}}(y)=\sum_{t=1}^m\log q_t
$$

Extending a fixed prefix adds a nonpositive term, so its total score cannot increase. Comparing two different paths can still give the longer path a higher score. For $m>0$, the mean token log probability is

$$
\ell_{\mathrm{avg}}(y)=\frac1m\sum_{t=1}^m\log q_t
$$

The total log probability expresses the mass of the path. The mean score expresses its average per-position prediction score. A length-penalized score defines how a search algorithm favors different lengths. When comparing candidates by the latter two, specify the ordering rule.

## 3.7 When Perplexity Can Be Compared

Over $N$ target tokens, the mean NLL is

$$
L=-\frac1N\sum_{i=1}^N
\log q_\theta(x_i\mid x_{<i}),
$$

Perplexity is defined as

$$
\operatorname{PPL}=e^L.
$$

With base-2 logarithms, it is $2^{L_2}$. PPL is a monotone transform of mean token log loss.

Direct PPL comparisons across tokenizers are generally invalid because the prediction unit and $N$ change. For evaluations on the same byte string, report bits per byte.

$$
\operatorname{BPB}
=-\frac{1}{B\log 2}
\sum_i\log q_\theta(x_i\mid x_{<i}),
$$

Here $B$ is the byte count of the consistently normalized text. Also align document boundaries, context windows, and whether special tokens contribute to the score.

## 3.8 From Token Sequences to Displayed Strings

Let the combined detokenization and display normalization map be

$$
d:\mathcal Y\to\mathcal S,
$$

Here $\mathcal Y$ contains all terminated finite token sequences with the final EOS omitted, and $\mathcal S$ is the set of display strings. The mass that the model induces for seeing string $s$ is

$$
q_d(s\mid c)
=\sum_{y:d(y)=s}q^{\mathrm{fin}}_\theta(y\mid c).
$$

The same string can come from one token `ab` or the two tokens `a` and `b`. If the masses of those terminated paths are 0.12 and 0.08 and no other path decodes to `ab`, that string's mass is 0.20. Even if the encoder always chooses one segmentation for `ab`, generation can follow other paths that must be counted. Whitespace removal, truncation markers, and Unicode normalization can also change $d$. The fixed-encoding BPB in Section 3.7 uses the loss along that encoding path.

To calculate the probability of a displayed string from token sequences, specify the display map. Grouping by meaning requires the additional mapping in the next section.

## 3.9 Semantic Events Add a Modeling Layer

Let $g:\mathcal S\to\mathcal C$ map displayed text to categories such as “answers Paris,” “answers another city,” “refuses,” and “ambiguous.” The model and map induce

$$
Q_g(C=k\mid c)
=\sum_{s:g(s)=k}q_d(s\mid c).
$$

If you count only naturally terminated strings, total event mass may be below 1. For a complete output law, add failure and nontermination as outcomes as needed. State how $g$ treats text that expresses several propositions or has unclear references. Chapter 7 estimates the uncertainty introduced by the judging rule.

## 3.10 Forced Scoring and Candidate Conditioning

Teacher forcing can compute the complete sequence log-likelihood of a candidate $a_k$ even if the model never generated it freely. For mutually exclusive candidate events, the open-space mass of each is $q(a_k\mid c)$.

A common approach renormalizes within the candidate set $A=\{a_1,\ldots,a_K\}$.

$$
\widetilde q(a_k\mid c,A)
=\frac{q(a_k\mid c)}{\sum_{j=1}^Kq(a_j\mid c)}.
$$

This is the model distribution conditional on the output exactly matching one of the listed representations, provided the events are mutually exclusive and the denominator is positive. The conditioning excludes the probability mass outside the set.

A candidate experiment should control at least the following.

- Tokenization of the labels or answers.
- Wording, order, length, and EOS.
- Whether scoring uses the label token or the whole answer.
- Whether candidates cover all valid semantic categories.
- Leading spaces, case, and punctuation.

First fix the prompt IDs actually received by the model, then score candidate continuations after those IDs. With the vocabulary from Section 3.8, if the prompt was encoded as `a`, the path to score appends `b` and terminates according to the protocol. Encoding the concatenated text `ab` as one token would replace the original conditioning prefix. Candidate probabilities apply to the specified candidate task. Open-ended answering also has outputs outside the list.

## 3.11 Base-Model Distributions and Service Log Probabilities

The service can apply transformations such as

$$
z
\xrightarrow{\text{penalty}}z'
\xrightarrow{\text{mask}}z''
\xrightarrow{\text{temperature}}q'
\xrightarrow{\text{truncate}}\widetilde q.
$$

An API log probability can refer to the raw softmax, the post-temperature distribution, or the truncated distribution. It may also report only some candidates with incomplete normalization information. Check the documented semantics before interpreting the result.

The completed text can still be filtered, rewritten, processed through tools, or cleaned up by the client. The user observes the corresponding pushforward of the full system distribution.

## 3.12 A Checkable Example

Suppose one step has three logits

$$
z=(2,1,0).
$$

The unnormalized weights are $(e^2,e,1)$. The first-to-second odds are $e:1$, and the first-to-third odds are $e^2:1$. Adding 100 to every logit leaves all probabilities unchanged.

At $T=2$, the logits become $(1,1/2,0)$, and the respective odds become $e^{1/2}:1$ and $e:1$. If only the first two candidates are retained, the third receives zero probability and the first two are renormalized at their existing relative odds.

Temperature changes only the relative scale of the given logits. Truncation gives the third candidate zero probability, while its base-model probability is positive. This calculation covers one step. If the same transformations are applied at each step, each selected token changes the next condition. Calculate the probability of the full answer under [the actual decoding rules](ch04_decoding_transforms_distribution.md#41-the-decoder-is-a-conditional-stochastic-kernel).
