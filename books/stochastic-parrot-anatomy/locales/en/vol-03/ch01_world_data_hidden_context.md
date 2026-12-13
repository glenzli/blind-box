# Chapter 1: The World, Data, and Hidden Context

A museum might leave behind many articles about its opening and only one notice about a temporary closure. The model encounters two selectively recorded kinds of evidence. To explain why it often says “It's open today,” start by asking what was recorded, what was retained, and how training sampled from it.

## 1.1 From World Events to Training Records

An event reaches training through recording and publication, collection and filtering, tokenization and segmentation. Let $P_W$ be the world or task population of interest, $P_R$ the distribution of published records, and $P_D$ the distribution after filtering and constructing examples. $P_{\mathrm{train}}$ also accounts for training sampling and loss weights. Each step can change the unit and the relative frequencies.

Consider one selection step. Use the same variables $(X,Y)$ for units before and after selection, and let $S=1$ denote retention. Suppose $(X,Y)$ has pre-selection distribution $P_W$, with mass function or density $p_W$. If $P(S=1)>0$, the retained examples have mass function or density

$$
p_{X,Y\mid S=1}(x,y)
=\frac{P(S=1\mid x,y)p_W(x,y)}{P(S=1)}.
$$

If retention depends on record content, selection changes its frequencies. If records are then split into different numbers of windows, specify how those windows are sampled. At that point, the share of documents containing a statement and its share of training positions can be very different.

## 1.2 Visible and Hidden Conditions

Let $X$ be the input the model sees, $H$ the variables that affect the outcome without appearing in the input, and $Y$ the target. The conditional distribution the model can fit directly from data is the marginal mixture

$$
P_D(Y\in A\mid X=x)
=\int P_D(Y\in A\mid X=x,H=h)\,dP_D(h\mid x).
$$

$H$ can include the author's identity, date, location, unwritten prior context, actual intent, editorial rules, sensory state, or external tool results. Two apparently identical prompts can correspond to different $H$ and admit different reasonable answers.

Longer context, retrieval, and multimodal inputs can expose previously hidden information. For finite-valued $Y$, the distribution conditional on $X$ is a mixture over $H$. Concavity of entropy gives the average conditional bound $H(Y\mid X,H)\le H(Y\mid X)$. A particular newly revealed context can still be harder to predict. Suppose nine cases out of ten come from a context that always gives 0, and one comes from a context in which 0 and 1 are equally likely. Guessing 0 beforehand is correct 95% of the time. Learning that this case belongs to the latter context increases uncertainty about its outcome. An actual model also has to use the new information correctly for predictive performance to improve.

## 1.3 A Marginal Distribution Can Hide Different Mechanisms

**Proposition 1.1 (Nonunique latent decomposition).** Given a finite distribution $p$ with positive mass on at least two outcomes, one can construct two mechanisms under which $Y$ and the latent variable $H$ each have marginal distribution $p$, with different conditional distributions $P(Y\mid H)$.

**Proof.** In the first mechanism, draw $H,Y$ independently from $p$, so $P(Y=y\mid H=h)=p(y)$. In the second, draw $H\sim p$ and set $Y=H$. The second mechanism satisfies

$$
P(Y=y)=\sum_h\mathbf 1\{y=h\}P(H=h)=p(y).
$$

Both mechanisms assign the same probability to all events in $Y$. Given $H=h$, the second puts all mass on $h$, while the first has distribution $p$. This proves the claim.

Observing only $Y$ leaves it unclear whether randomness remains after conditioning on $H$. Distinguishing the mechanisms requires observing $H$ or using assumptions or experiments that constrain the generation process.

## 1.4 The Data Constrain Conditional Distributions on Their Support

A conditional distribution $P_D(Y\mid X=x)$ is generally unique only $P_D^X$-almost everywhere. In a continuous setting, an individual point can have zero mass even inside the support. Choosing a version of the conditional probability at that point from the joint law requires extra structure such as continuity.

In the discrete setting, if $P_D(X=x^*)=0$, every joint mass $P_D(X=x^*,Y=y)$ is zero and the probability ratio cannot define $P_D(Y\mid X=x^*)$. The model can still return $q_\theta(\cdot\mid x^*)$, extrapolating through its architecture, parameter sharing, and training process.

Even if $x$ belongs to the support, an exact long prefix often occurs only once. A language model uses shared parameters to relate contexts instead of building an independent frequency table for every complete string. Its notion of similar contexts is part of its inductive bias.

## 1.5 A Language Task Can Admit Several Answers

Open-ended language typically allows factually equivalent phrasings, different amounts of detail, different levels of politeness, and different reasoning paths. If $A(x)$ is the set of accepted outputs, a training corpus often provides just one realization $y\in A(x)$.

This yields two distinct objects.

$$
P_D(Y=y\mid X=x)
\quad\text{与}\quad
P_D(Y\in A(x)\mid X=x).
$$

The first is the mass of a string or token sequence. The second is the probability of an event aggregated by an external task rule. A claim about the probability of a correct answer therefore requires a fully defined $A(x)$.

A single reference answer can mistake diversity of phrasing for error. Overly loose equivalence rules can also group partial, ambiguous, or contradictory answers together. Semantic events require an auditable mapping from the text.

## 1.6 Duplicates, Conflicts, and Source Weights

If record type $i$ has $m_i$ copies and training samples records uniformly, that type is drawn with probability $m_i/\sum_j m_j$. Deduplication changes this probability and thus the mix of examples seen by the optimizer.

Conflicting texts both supply training signal. To learn which source is more credible, the model needs a reliability cue in context, data weights, or the objective. A frequent error can receive high likelihood while an uncommon true statement remains in the tail.

Source labels introduce their own assumptions. If a heuristic classifier defines what counts as reliable, its errors enter the training weights. Check that assumption independently.

## 1.7 Time Is a Relevant Condition

The answer to a question such as “Is the exhibition open?” depends on the date $T$. Conditional on the question alone, the data distribution can mix several dates.

$$
P_D(Y\mid X=x)
=\sum_tP_D(Y\mid x,T=t)P_D(T=t\mid x).
$$

If older material dominates the data, the mixture can favor an outdated answer. Temperature redistributes probability among candidates. Supplying the relevant date or information identifying the session can distinguish situations that were previously mixed.

Time also creates deployment shift. Calibration at one evaluation date can fail once $P(Y\mid X)$ changes.

## 1.8 Annotators, Protocols, and Aggregation

Supervised fine-tuning and preference training use task instructions. Let $A$ denote an annotator or group and $G$ the instruction protocol. The observed labels come from

$$
P_D(Y\mid X,A,G).
$$

Mixing different $A,G$ without recording them can make disagreement about the instructions appear as label noise. Majority voting measures the majority choice under a particular group and aggregation rule. It does not settle the objective truth of a value judgment.

Record at least the following.

- Whether the protocol allows multiple selections, partial credit, or abstention.
- Whether annotators answer independently or can see other judgments.
- How aggregation handles minority opinions and ties.
- Which examples are filtered for disagreement or low quality.
- The weight given to each label or preference pair during training.

Agreement measures consistency across annotators. Annotators can consistently follow a faulty specification or disagree because the task genuinely has several valid answers.

## 1.9 Empirical and Reweighted Empirical Distributions

Given records $(x_i,y_i)_{i=1}^n$, the unweighted empirical distribution is

$$
\widehat P_n
=\frac1n\sum_{i=1}^n\delta_{(x_i,y_i)},
$$

where $\delta_{(x_i,y_i)}$ is a point mass at that example. For any event $B$,

$$
\widehat P_n(B)
=\frac1n\sum_{i=1}^n\mathbf 1\{(x_i,y_i)\in B\}.
$$

Training often uses nonnegative weights $w_i$ with $\sum_iw_i>0$.

$$
\widehat P_w
=\frac{1}{\sum_iw_i}\sum_iw_i\delta_{(x_i,y_i)}.
$$

$w_i$ can encode source mixtures, quality scores, duplicate counts, length rules, and a curriculum. Time-dependent weights give a sequence of training distributions in place of a single fixed $P_{\mathrm{train}}$.

If training first picks source $s$ and then draws from that source's distribution $P_s$, the idealized training distribution is

$$
P_{\mathrm{train}}=\sum_s\lambda_sP_s,
\qquad \lambda_s\ge0,
\quad \sum_s\lambda_s=1.
$$

Shares measured in stored bytes, documents, sequences, and tokens typically differ. Specify the unit when reporting dataset size.

## 1.10 Dependent Examples Share Evidence

The empirical distribution can always be computed as above, but its statistical precision depends on the sampling structure. A thousand adjacent windows from one book share a source. A batch of answers from a single template can also share upstream random variables.

Window frequencies can still describe the observed data. Positive within-source correlations can make intervals too narrow if the windows are treated as independent. Retain cluster identifiers such as document, site, or session so you can resample at the actual sampling unit.

Deduplication removes some detectable copies. Any independence assumption for the remaining records needs separate justification.

## 1.11 Tokenization and Packing Change Training Weights

Language models usually score the loss by token. The same meaning can take different numbers of tokens across languages or tokenizers. Longer documents also tend to supply more prediction positions. For example $i$ with $m_i$ target tokens, write the total loss as

$$
\ell_i(\theta)
=-\sum_{t=1}^{m_i}a_{it}
\log q_\theta(y_{it}\mid x_i,y_{i,<t}),
$$

Here $a_{it}$ is the position weight. Omit any term whose weight is zero. Averaging over valid tokens gives greater weight to records with more valid prediction positions. Averaging within examples first makes example weights determine their relative influence. If several short documents are packed into a batch, check whether attention and targets can cross document boundaries. These choices determine which predictions enter the empirical loss and how much each contributes.
