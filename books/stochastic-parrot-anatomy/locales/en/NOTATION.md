# Cross-Volume Notation

Local variables are defined where they occur. These conventions apply to symbols that recur across volumes. They keep the model, training distribution, distribution after decoding, and outside world distinct.

## Models and Sequences

| Symbol | Meaning |
|---|---|
| $V$ | The finite token vocabulary of a fixed tokenizer |
| $x_{1:n}$ | Token sequence, with $x_{<t}=x_{1:t-1}$ |
| $c$ | Conditions other than the current generation prefix, such as system messages, user input, or multimodal encodings |
| $\theta$ | The parameters of a fixed model checkpoint |
| $p_\theta(\cdot\mid c)$ | The conditional distribution of the fixed-parameter model. Volume III uses $q_\theta$ when contrasting it with the data distribution |
| $K_{\theta,\delta}(\cdot\mid c)$ | The distribution of decoded results induced by the stated decoding protocol $\delta$ applied to the fixed base model. Specify separately whether routing, filtering, or tool execution is included |
| $P_{\mathrm{sys}}(\cdot\mid r)$ | The distribution of observable system outcomes on a versioned request $r$, including routing, filtering, tools, and failure handling |
| $Y$ | The random output of one run. Specify whether its range is tokens, text, media, call proposals, or external outcomes |
| $z\in\mathbb R^{\lvert V\rvert}$ | Logits over the vocabulary |
| $T>0$ | Softmax temperature. Greedy selection is defined separately. Softmax is undefined at $T=0$ |
| $h_{\ell,p}$ or $x_{\ell,p}$ | The hidden or residual state at layer $\ell$, position $p$ |
| $W_U\in\mathbb R^{\lvert V\rvert\times d}$ | The unembedding matrix under the column-vector convention, so $z=W_Uh+b_U$. A batched implementation with the hidden state on the last axis right-multiplies by $W_U^\top$ |

The symbols $p_\theta$ and $q_\theta$ can both denote a generative model. The first is the usual choice in Volumes I and II. Volume III uses $q_\theta$ to distinguish the model approximation from $P_D$ and $P_{\mathrm{train}}$ on the data side. Chapters using domain conventions such as those for VAEs redefine $p_\theta$ and $q_\phi$ locally.

## Data, Training, and Probability

| Symbol | Meaning |
|---|---|
| $P_\star$ | A target or world-side distribution used only where explicitly modeled. Direct observation is a separate assumption |
| $P_D$ | The data distribution induced by collection and processing |
| $P_{\mathrm{train}}$ | The training distribution defined by the source mixture and sampling weights |
| $\widehat P_n$ | The empirical distribution of $n$ observations |
| $\Omega$ | Conditions fixed or randomized across training runs, such as data order, initialization, and the numerical environment |
| $\Theta=A(D,\Omega)$ | The random parameter output of algorithm $A$ under data artifact $D$ and run conditions $\Omega$ |
| $H(p)$ | Discrete Shannon entropy, with natural logarithms by default |
| $H(p,q)$ | Cross-entropy $-\sum p\log q$ |
| $D_{\mathrm{KL}}(p\Vert q)$ | KL divergence, an asymmetric quantity |
| $\mathbb E[X]$ and $\operatorname{Var}(X)$ | Expectation and variance |
| $\mathbf 1\{A\}$ | Indicator of event $A$ |
| $g:Y\to\mathcal E$ | A versioned coding rule that maps raw outputs to events or semantic categories for analysis |
| $\operatorname{do}(X=x)$ | An intervention in a causal model, distinct from conditioning on an observation $X=x$ |

To speak of the probability of a class of answers, specify the event set or coding rule $g$. Semantic equivalence in free text requires additional structure on token sequences. Changing the rubric, parser, or evaluator changes which event is estimated.

## Execution and Systems

| Symbol or term | Meaning |
|---|---|
| Prefill | A parallel forward pass over the complete input that builds the KV cache |
| Decode step | A step that uses the current cache to compute and select the next token |
| $\delta$ | The stated decoding protocol, including temperature, truncation, constraints, and stopping rules |
| $s_t$ | Versioned state at execution boundary $t$. Volume II specifies the fields |
| $R$ | An execution record or trace structure. Specify its meaning locally |
| Trace | A chronological record of model computations, runtime processing, and external events |
| Commit boundary | The point after which canceling the current request will no longer undo an external side effect automatically |

## Interpretability

| Symbol or term | Meaning |
|---|---|
| $S(x)$ | The scalar target under explanation, such as a logit difference |
| $\mathcal D_{\mathrm{eval}}$ | The input distribution to which an explanation or intervention result applies |
| $a_u(x,p)$ | Activation of unit $u$ on input $x$ at position $p$ |
| $\nabla_xS$ | Local gradient of the target with respect to the input |
| $I$ | An explicitly specified internal or input intervention operator |
| $v$ | A probe, steering, or feature direction whose construction is specified separately |
| $f$, $\hat x$ | Sparse feature activations and the reconstructed activation |
| $C$ | A circuit defined relative to a behavior and input distribution |

## Equality and Comparison

- `$=$` denotes equality in the declared type. Textual identity, semantic equivalence, and task success distinguish different relations.
- `≈` requires a locally defined metric and tolerance.
- A single output, a conditional distribution, and frequencies over repeated trials denote different objects.
- To the right of a conditioning bar, list the actual model inputs or the conditions specified for the statistical analysis. Unobserved conditions on the world side have to be modeled explicitly before including them in $c$.
- Identify which random variable is averaged in an empirical mean, model expectation, or expectation over training randomness.
- Chapters can reuse letters after redefining them at first use.
