# Chapter 4: How Decoding Induces an Output Distribution

The same logits can yield different outputs. One decoder picks the highest score. Another removes the tail of the candidate set and then samples. The first selected token changes the condition for the second step, and later stopping or filtering affects what the reader actually sees.

## 4.1 The Decoder Is a Conditional Stochastic Kernel

Write the current prefix as $h_t=(c,y_{<t})$ and the base-model distribution as $q_t(\cdot\mid h_t)$. If score processing depends only on the prefix and the decoding configuration $\delta$, it can be written as a distributional transformation.

$$
D_{\delta,t}:q_t\longmapsto
\widetilde q_{\delta,t}(\cdot\mid h_t).
$$

Maximum length, stop strings, grammar acceptance, and context limits can all end a run. Some checks precede token selection and others follow it. Let $S_t\in\mathcal S_\delta$ record the prefix, processor state, stop matcher, length counter, and everything needed to reconstruct the returned result. Use a measurable set $\mathcal S_{\mathrm{end}}\subseteq\mathcal S_\delta$ of terminal states. Each preserves the finish reason and the relevant records of the final selection and stays fixed once reached. For example, an output budget of one can yield different terminal states after selecting A or B even though the finish reason is the same.

The initialization kernel $\nu_\delta(ds_0\mid c)$ specifies the initial processor state and random source. Deterministic initialization is the special case that concentrates all mass at $\delta_{s_0(c)}$. The base model and decoding protocol together define the transition kernel

$$
T_{\theta,\delta}(ds'\mid s,c).
$$

A single transition can select a token and advance the state, or enter a terminal state. Given a measurable state space, an initial distribution, and measurable stepwise transition kernels, the Ionescu–Tulcea theorem determines a unique probability measure $P_{\theta,\delta}(\cdot\mid c)$ on path space. Define

$$
\tau=\inf\{t\ge 0:S_t\in\mathcal S_{\mathrm{end}}\}
$$

as the stopping time, with $\tau=+\infty$ if no terminal state is reached, and write $\Omega_{\mathrm{fin}}=\{\omega:\tau(\omega)<\infty\}$ for the finite stopping paths. Let $\mathcal Y_\delta$ be the protocol's return space, which can include text, token sequences, or failure states. The measurable return map $R_\delta:\Omega_{\mathrm{fin}}\to\mathcal Y_\delta$ recovers the result from the stopping path. A text interface can remove control tokens such as EOS, detokenize, and cut the text at the start of the first matched stop string. For a measurable set $B$ in the return space, the fixed protocol induces

$$
K_{\theta,\delta}(B\mid c)
=P_{\theta,\delta}
\bigl(\{\omega\in\Omega_{\mathrm{fin}}:
R_\delta(\omega)\in B\}\mid c\bigr).
$$

If $P(\tau<\infty\mid c)=1$, this is a probability distribution on finite outputs. When nonterminating paths have positive mass, $K$ is a subprobability measure on finite outputs. Add a nontermination outcome to account for the remainder if needed. A service timeout is instead a protocol-defined finite stop and can be recorded separately.

If EOS is the only stop rule and the returned sequence omits the final EOS, use the chain rule for any $y_{1:m}$ that contains no EOS. Let $\kappa_t(i\mid c,y_{<t})$ be the actual probability of choosing $i$ given that the running process has reached the specified token prefix. If there is hidden run state, average it using the state distribution **conditional on the selected prefix**. When the processing rules are determined by the prefix and configuration and the selector samples from the processed distribution, take $\kappa_t=\widetilde q_{\delta,t}$. If the relevant prefixes have positive probability,

$$
K_{\theta,\delta}(y_{1:m}\mid c)
=\left[
\prod_{t=1}^{m}
\kappa_t(y_t\mid c,y_{<t})
\right]
\kappa_{m+1}(\mathrm{EOS}\mid c,y_{1:m}).
$$

If an intermediate prefix has zero probability, the complete path has zero probability. A selected prefix updates what we know about hidden state. Suppose two routes are initially equally likely. On the first route, each of two independent steps picks A with probability $0.9$. On the second, each does so with probability $0.1$. Both routes then force EOS. The first A has probability $0.5$. Observing it raises the conditional probability of the first route to $0.5\times0.9/0.5=0.9$. The second conditional A probability is thus $0.9\times0.9+0.1\times0.1=0.82$, so AA has probability $0.5\times0.82=0.41$. Each step's marginal probability of A is one half. Multiplying those marginals would give $0.25$.

If the output passes through a display map $d$, a filter $F$, and a tool environment $E$, propagate its law through those deterministic or random transformations too. Base-model probabilities, decoded probabilities, and user-visible frequencies describe different stages.

## 4.2 Temperature Rescales an Exponential Family

For fixed logits $z$ and $T>0$,

$$
q_T(i)
=\frac{e^{z_i/T}}{\sum_je^{z_j/T}}
=\frac{q_1(i)^{1/T}}
{\sum_jq_1(j)^{1/T}}.
$$

The odds satisfy

$$
\log\frac{q_T(i)}{q_T(j)}
=\frac{z_i-z_j}{T}.
$$

With $T<1$, log-odds differences increase. With $T>1$, they decrease. As $T\to0^+$, mass concentrates on the maximum-logit tokens. If several tokens tie at the maximum, the limiting distribution is uniform over them, while greedy selects one according to its tie-break rule. As $T\to\infty$, the distribution tends to uniform over the unmasked finite vocabulary.

For fixed $z$, entropy is nondecreasing in $T$. Set $\beta=1/T$ and $Z(\beta)=\sum_ie^{\beta z_i}$. Then

$$
H(q_T)=\log Z(\beta)-\beta\mathbb E_{q_T}[z],
$$

Since

$$
\frac{d}{d\beta}\log Z(\beta)=\mathbb E_{q_T}[z],
\qquad
\frac{d}{d\beta}\mathbb E_{q_T}[z]
=\operatorname{Var}_{q_T}(z),
$$

we obtain $dH/d\beta=-\beta\operatorname{Var}_{q_T}(z)$. Combining it with
$d\beta/dT=-1/T^2$ gives

$$
\frac{dH(q_T)}{dT}
=\frac{\operatorname{Var}_{q_T}(z)}{T^3}\ge0.
$$

This result concerns a single step with fixed logits. Changing the generation path can alter factual accuracy, semantic diversity, or task utility in either direction as temperature increases.

<a id="43-top-k-删除固定数量的支持点"></a>

## 4.3 Top-k Retains at Most k Support Points

Let $k$ be a positive integer and suppose the current distribution has $m\ge1$ positive-probability candidates. Let $K_t$ contain the $\min(k,m)$ most probable tokens among them. The top-k distribution is

$$
q^{(k)}_t(i)
=\frac{q_t(i)\mathbf 1\{i\in K_t\}}
{\sum_{j\in K_t}q_t(j)}.
$$

With $k=1$, sampling from the single surviving point is equivalent to greedy selection with the same tie-break rule. With $k\ge m$, the distribution is unchanged. After a grammar or control constraint, top-k considers only the remaining positive-probability candidates. Ties at the boundary make $K_t$ depend on the declared tie-break rule, such as token ID order.

A removed token can have positive mass under the base model and zero mass under decoding. All later sequences branching from that token at this prefix also lose their mass.

## 4.4 Top-p Removes a Variable-Sized Tail

Sort tokens by decreasing probability and let $N_{p_0}$ be the shortest initial segment with cumulative mass at least $p_0\in(0,1]$.

$$
q^{(p)}_t(i)
=\frac{q_t(i)\mathbf 1\{i\in N_{p_0}\}}
{\sum_{j\in N_{p_0}}q_t(j)}.
$$

A peaked distribution needs a smaller set and a flat distribution a larger one. The protocol specifies ties at the boundary, the minimum number of retained tokens, and the order of floating-point accumulation.

Applying temperature first can change which candidates are needed to reach the top-p threshold. If truncation comes first, temperature acts only on the remaining candidates. Temperature and top-p generally do not commute. For replay, record $T,p_0$ and the processor order.

## 4.5 Stepwise Truncation Acts on the Prefix Tree

Top-k and top-p are recomputed at each sampled prefix. The induced distribution is

$$
\widetilde q(y_{1:m}\mid c)
=\prod_t\widetilde q_t(y_t\mid c,y_{<t}),
$$

A global top-k or top-p operation over all complete responses, using their $q_\theta(y\mid c)$, would be a different calculation.

Once an early token is removed, all its continuations have probability zero. The same token can survive along another path. Stepwise decoding changes the conditional kernels along the prefix tree.

This is why complete sequence scores from the base model alone cannot recover actual sampling frequencies. The calculation requires the processed distribution at every visited prefix.

## 4.6 History-Dependent Penalties and Processor Order

Frequency, presence, and repetition penalties adjust logits using the generated prefix. One example is

$$
z'_{t,i}=z_{t,i}-\lambda n_i(y_{<t}),
$$

where $n_i$ is the count for token $i$. The policy depends on the run history and the implementation's counting rules.

These operations generally do not commute. Subtracting a penalty before dividing by temperature gives

$$
\frac{z_i-\lambda n_i}{T},
$$

Dividing by temperature first and then subtracting the same numerical penalty gives

$$
\frac{z_i}{T}-\lambda n_i.
$$

Applying the penalty before temperature gives it effective coefficient $\lambda/T$ in the final logits. When token counts differ, changing the coefficient generally changes relative probabilities. Token-count penalties can overlook synonymous rephrasings and suppress necessary terminology or punctuation.

## 4.7 Grammar Constraints Give Local Conditioning

If the automaton allows only the token set $A_t(h_t)$ and that set has positive mass under $q$, the runtime can define

$$
q_A(i\mid h_t)
=\frac{q(i\mid h_t)\mathbf 1\{i\in A_t(h_t)\}}
{\sum_{j\in A_t(h_t)}q(j\mid h_t)}.
$$

Correct state transitions and a correct token interface keep prefixes admissible. To deliver parseable, complete JSON, count a result as successful only in an accepting state and represent exhausted length, timeouts, and empty candidate sets as separate outcomes. Field truth and business constraints still need their own checks.

Stepwise masking and global conditioning on “the final string is valid” generally give different distributions. Global conditioning weighs each first-step prefix by its probability of a valid completion. Local masking normalizes over the moves available now.

For instance, suppose first-step A and B each have base probability $1/2$. The chance of a valid completion is $0.1$ after A and 1 after B. Conditional on eventual validity, B has first-step mass $1/(1+0.1)$. Local masking gives A and B $1/2$ each if both are currently legal. By Bayes' rule, exact conditioning reweights each choice by its conditional probability of eventual valid completion. When every allowed token has the same completion probability, local normalization gives that same next-step distribution.

You can enumerate all two-step outputs and compare their mass under the base law, stepwise masking, and conditioning on completion. [The Model Engineering Wiki's grammar constraint example](https://glenzli.com/books/ai-stuffs/decoding-algorithms/#grammar-conditioning)

## 4.8 Greedy and Beam Search Are Decision Rules

Greedy decoding selects the most probable token locally at each step.

$$
y_t=\arg\max_iq_t(i\mid y_{<t},c).
$$

The locally best prefix can have only low-probability continuations, so greedy can miss the highest-probability complete sequence. Beam search keeps a limited number of high-scoring prefixes to approximate that search. Beam width, length penalties, and stopping rules affect the result.

These searches select outputs by a decision rule. Repeatedly seeing the same beam-search result gives no sample-based estimate of $q_\theta$. A wider beam can also leave task quality unchanged or lower it, because sequence likelihood and external utility are different objectives.

Deterministic decoding still requires a tie-break rule and a specified execution environment, since argmax can tie or change with numerical implementation.

## 4.9 Best-of-N and Reranking Induce a New Distribution

Fix input $x$, draw $N\ge 1$ independent candidates from proposal distribution $g(\cdot\mid x)$, and score them by $s(x,y)$. With $I^*$ denoting the selected candidate index,

$$
I^*\in\arg\max_{1\le i\le N}s(x,Y_i),
\qquad \widehat Y=Y_{I^*}.
$$

For fixed $x$, let the right and left cumulative probabilities of the score be

$$
F_s(a)=P_{Y\sim g}(s(x,Y)\le a),
\qquad
F_s(a^-)=P_{Y\sim g}(s(x,Y)<a),
$$

and set $m_s(a)=F_s(a)-F_s(a^-)$. If tied maxima are resolved by choosing uniformly among the tied candidate indices, then for any measurable candidate set $B$,

$$
P(\widehat Y\in B)
=\int_B w_N(s(x,y))g(dy\mid x),
$$

where

$$
w_N(a)=
\begin{cases}
\displaystyle
\frac{F_s(a)^N-F_s(a^-)^N}{m_s(a)},
&m_s(a)>0,\\[8pt]
N F_s(a)^{N-1},&m_s(a)=0.
\end{cases}
$$

The first case counts how many of the other $N-1$ candidates tie this score and divides the winning probability among the ties. In the second case, conditional on this candidate's score, the others tie it with probability zero. It wins if the other $N-1$ scores are all at most its score. At $N=1$, $w_1(a)=1$. For any threshold $a$, the probability that the selected score exceeds it is $1-F_s(a)^N$, which is nondecreasing in $N$.

If a candidate has a one-in-ten chance of a high score, taking the best of three independent draws gives a high-scoring result with probability $1-0.9^3=0.271$. Whether this improves factual quality depends on the reliability of the scorer. If candidates are dependent, sampling stops early, or ties are resolved by content, calculate with the actual protocol.

## 4.10 Rejection, Filtering, and Limited Retries

When independently sampling from $q$ until event $A$ occurs, with unlimited retries and $q(A)>0$, the accepted sample has law

$$
q(y\mid A)
=\frac{q(y)\mathbf 1\{y\in A\}}{q(A)}.
$$

Suppose a request allows at most $M\ge1$ attempts in total, including the initial attempt. An initial attempt plus up to two retries gives $M=3$. If each attempt draws independently from the same $q$, the probability the request succeeds is

$$
1-(1-q(A))^M,
$$

The remaining mass belongs to failure, a default answer, or escalation to a person. If the filter itself makes random errors, condition on its acceptance decision. This can produce a different event from the true property $A$.

With a fixed acceptance event, $q(A)>0$, and independent draws, a successful request still returns a draw from $q(\cdot\mid A)$. Suppose the filter accepts only answers a and b, with one-draw probabilities $0.2$ and $0.3$. Three rejected draws return a separate failure status. The success probability within three attempts is $1-0.5^3=0.875$. Among successful requests, a accounts for $0.2/0.5=0.4$. Among all requests, a accounts for $0.875\times0.4=0.35$. The last denominator includes failures.

Observing just the accepted results cannot recover the distribution of rejected content. Even an overall rejection rate identifies only the rejected mass.

## 4.11 Stopping Rules and Return Maps

EOS, length limits, stop strings, timeouts, and tool termination together define the output space. A stop string can cross token boundaries. A service can generate the stop content and then remove it from the returned text. Distinguish the following.

1. The token path actually generated.
2. The stopping event recognized by the service.
3. The string returned by the API.
4. What the client finally displays.

Suppose only EOS and a limit $L$ on selected tokens can stop the run, and EOS is checked first. For $y_{1:L}$ containing no EOS, the chance of returning that token prefix due to the limit equals its cylinder probability. With no length limit, the probability of stopping naturally just after those $L$ ordinary tokens also includes the conditional probability of selecting EOS next. For a string response, sum over the paths that map to it.

## 4.12 A Seed Fixes Only Part of the Random State

A seed usually initializes a pseudorandom number generator. If two execution paths draw different numbers of values before reaching a step, they may see different draws at that step. Different seeds can also yield the same token by chance. To localize a divergence, record the sampling distribution, draw order, and environment. [Locating the first divergence in Chapter 7](ch07_model_probability_analysis.md#716-locating-the-first-divergence-between-systems)

## 4.13 Probability Paths in Autoregression and Diffusion

Chapter 3 multiplied conditional probabilities of output tokens. A diffusion product describes the whole denoising path, typically from initial noise $X_T$. If the initial noise and random reverse transitions have densities, the expression below gives their joint density. In the discrete case, it gives joint probability mass.

$$
q_\theta(x_{0:T}\mid c)
=q(x_T)
\prod_{t=1}^{T}q_\theta(x_{t-1}\mid x_t,c).
$$

Obtain the output marginal $q_\theta(x_0\mid c)$ by integrating or summing over intermediate paths. Randomness can come from the initial noise and stochastic updates. A deterministic solver can fix the whole path given the initial state, putting all conditional mass at one successor at every step. The initial state can still make the final output random.

Changing the number of sampling steps, the solver, or guidance can change the marginal. Different paths can also preserve it. Record both the noise schedule and the update rule when comparing generated results. [Iterative generation in Volume II](../vol-02/ch05_iterative_generation.md)
