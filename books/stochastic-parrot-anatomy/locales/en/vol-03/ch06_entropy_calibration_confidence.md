# Chapter 6: Entropy, Proper Scoring Rules, Calibration, and Selective Prediction

The model says it is 80% confident on two questions. On the first, it has two equivalent phrasings. On the second, it wavers between opposite conclusions. Interpreting the scores calls for separate measurements of the token distribution, answer meaning, and actual correctness.

## 6.1 Specify the Object of Uncertainty

The token distribution measures how dispersed the next prediction is. For a complete answer, define the full output or semantic event of interest. Testing an “80% confident” claim also requires an external standard for correctness. To measure score variation across training runs, compare several independently trained checkpoints.

## 6.2 Next-Token Entropy

For a finite vocabulary distribution $q$, Shannon entropy is

$$
H(q)=-\sum_{i\in V}q_i\log q_i.
$$

If $q$ puts all mass on one token, the entropy is zero. If it is uniform on $K$ tokens, the entropy is $\log K$. Entropy measures dispersion in the distribution without using true labels.

A tokenizer determines the vocabulary and sequence units, so per-token entropies are generally incomparable across tokenizers. Language, position, context length, and the stage of decoding can also cause systematic differences.

High entropy can reflect multiple valid answers, an ambiguous prompt, or limited model capability. Low entropy can reflect strong knowledge or a confident mistake learned from consistently wrong data.

## 6.3 The Chain Rule for Sequence Entropy

For a fixed-length random sequence, conditional entropy satisfies

$$
H(Y_{1:T}\mid C)
=\sum_{t=1}^{T}
H(Y_t\mid Y_{<t},C).
$$

When $C=c$ is fixed, term $t$ is

$$
\mathbb E_{Y_{<t}\mid C=c}
\left[
H(q_t(\cdot\mid Y_{<t},c))
\right].
$$

Both $q_t$ and the prefixes must come from the generation process under study. The first formula also averages over $C$. Adding entropies along one greedy path takes a single prefix at each step.

For variable-length answers, the random object must also account for EOS or stopping time. In practice, Monte Carlo estimates of sequence entropy depend on length caps, truncation, the sampling distribution, and tail treatment.

## 6.4 Defining a Proper Scoring Rule

Let $p$ be the true categorical distribution, $q$ the reported distribution, and $Y$ the outcome. Under the convention that smaller losses are better, a scoring rule $S(q,Y)$ is proper if

$$
\mathbb E_{Y\sim p}S(p,Y)
\le
\mathbb E_{Y\sim p}S(q,Y)
$$

for all $p,q$. It is strictly proper if equality requires $q=p$.

Propriety is a property of the expected score across repeated outcomes. In finite samples a truthful report can lose. Interpreting the reported $q$ as the probability of a real-world event still depends on how the event and population were defined.

## 6.5 Log Score and Brier Score

Classification commonly uses the negative log score

$$
S_{\mathrm{log}}(q,Y)=-\log q_Y
$$

and the Brier score

$$
S_B(q,Y)=\sum_{k=1}^K
(q_k-\mathbf 1\{Y=k\})^2.
$$

The difference in expected log scores is KL divergence.

$$
\mathbb E_pS_{\mathrm{log}}(q,Y)
-\mathbb E_pS_{\mathrm{log}}(p,Y)
=D_{\mathrm{KL}}(p\Vert q)\ge0.
$$

The Brier score also has a direct decomposition.

$$
\mathbb E_pS_B(q,Y)
=\lVert q-p\rVert_2^2
+1-\lVert p\rVert_2^2.
$$

The second term is independent of $q$, so $q=p$ uniquely minimizes the Brier score. Both rules are strictly proper and have different sensitivities. Log loss can become arbitrarily large as the probability of the true class approaches zero. The multiclass Brier score is bounded in $[0,2]$.

Accuracy depends on the argmax. Since many different probability vectors share an argmax, accuracy cannot uniquely reward a truthful probability vector. Two models with equal accuracy can assign very different probabilities to their mistakes and have different risks in downstream decisions.

## 6.6 Distribution, Classwise, and Confidence Calibration

Let a probabilistic classifier report a random vector

$$
Q=Q(X)\in\Delta^{K-1}.
$$

**Distribution calibration** requires that for every class $k$,

$$
\mathbb E[\mathbf 1\{Y=k\}\mid Q]=Q_k
\quad\text{几乎处处成立。}
$$

**Classwise calibration** requires the random-variable identity

$$
\mathbb E[\mathbf 1\{Y=k\}\mid Q_k]=Q_k
\quad\text{a.s.}
$$

For **top-confidence calibration**, define

$$
\widehat Y\in\arg\max_kQ_k,
\qquad S=\max_kQ_k,
$$

with a fixed tie-break rule, and require

$$
\mathbb E[\mathbf 1\{Y=\widehat Y\}\mid S]=S
\quad\text{a.s.}
$$

If $Q_k$ or $S$ is continuous, the events $Q_k=s$ and $S=s$ usually have probability zero. A statement at an exact value then depends on the version of the regular conditional distribution and applies almost everywhere under the corresponding law. The conditional expectation identities above avoid imposing extra requirements at zero-probability points.

Full-vector calibration implies both other forms. For classwise calibration, take the conditional expectation of the class-$k$ correctness indicator again, given $Q_k$. For top-confidence calibration, given $Q$ the chosen class is correct with probability equal to its component $S$. Then condition on $S$. In multiclass problems, either weaker calibration test alone can leave the full vector miscalibrated. The other class probabilities can still matter to decisions when different mistakes have different costs.

Calibration is always relative to an evaluation distribution over $(X,Y)$ and a labeling protocol. A model can be calibrated overall and miscalibrated within groups defined by language, time, or difficulty.

## 6.7 A Calibrated Predictor Can Carry Little Information

Suppose the positive rate in a binary population is $\pi$. The constant forecast

$$
Q(X)=(1-\pi,\pi)
$$

is fully calibrated in that population since among forecasts of $\pi$, the positive frequency is exactly $\pi$. It never uses $X$ and cannot distinguish individual examples.

Evaluate calibration alongside sharpness, resolution, or discrimination. We want calibrated probabilities that also vary with inputs and distinguish their risks. Ranking metrics such as AUROC can measure discrimination while leaving probability calibration unresolved.

Conversely, perfect classification can coexist with miscalibration. If each argmax is correct, accuracy is one. If every correct class is assigned only 0.6, the predictions fail top-confidence calibration because accuracy among the 0.6 forecasts is 100%.

## 6.8 Reliability Diagrams and ECE

Given binary correctness $Z_i=\mathbf 1\{Y_i=\widehat Y_i\}$ and top confidence $S_i$, partition the scores into bins $B_m$ and compute the following only for nonempty bins.

$$
\operatorname{conf}(B_m)
=\frac1{|B_m|}\sum_{i\in B_m}S_i,
$$

$$
\operatorname{acc}(B_m)
=\frac1{|B_m|}\sum_{i\in B_m}Z_i.
$$

A common version of expected calibration error, ECE, is

$$
\widehat{\operatorname{ECE}}
=\sum_m\frac{|B_m|}{n}
\left|
\operatorname{acc}(B_m)
-\operatorname{conf}(B_m)
\right|.
$$

The binning scheme changes the result, and sparsely populated bins have greater sampling error. Repeatedly seeking a binning or calibrator with the smallest ECE and reporting that value on the same data can be optimistic. Calculations based on top confidence leave the other class probabilities to be checked separately.

Suppose one bin contains equally many examples with confidence 0.7 and accuracy 0.9, and with confidence 0.9 and accuracy 0.7. The pooled confidence and accuracy are both 0.8, so the bin contributes zero to ECE while both score levels are miscalibrated.

Report reliability plots, counts and intervals by bin, and proper scores such as NLL and Brier. Inspect individual classes and important subgroups.

Binned ECE complements strictly proper scoring rules. A forecast of the true conditional probability and a constant forecast of the base rate can both have zero population calibration error, while the latter discards the information in the input. In finite samples, bin choices also affect the incentives to pool forecasts.

## 6.9 The Limits of Temperature Scaling

Choose a scalar $T>0$ on an independent calibration set and let

$$
Q_T(X)=\operatorname{softmax}(z(X)/T),
$$

Typically, minimize calibration-set NLL. Positive $T$ preserves class order and the argmax within each example, so adjusting the global logit scale leaves classification accuracy unchanged. With several classes, the order of top confidence across examples can change. For logits $(0,-2,-2)$ and $(0,-1,-10)$, top confidences are approximately 0.787 and 0.731 at $T=1$, and 0.576 and 0.620 at $T=2$. Thus the acceptance order can change when filtering by top confidence.

A single temperature cannot tune each input type or class separately. The following issues require their own estimates or corrections.

- Incorrect candidate order.
- A misspecified candidate set.
- A faulty mapping from open-ended responses to correctness events.
- A change in conditional relationships under distribution shift.

Fit calibrator parameters on data independent of the final test set. If test ECE guides the choice of $T$, the test set has entered model selection.

## 6.10 From Token Probability to Answer Confidence

A multiple-choice task can use probabilities conditional on its candidate set. Other answers still carry mass. For open-ended QA, one can group repeated generations by meaning or train a separate correctness predictor. A model's self-reported confidence can also be tested. These methods produce different scores. To read one as the probability of a correct answer, validate it on independent examples with a prespecified correctness standard. Average token probability can reward a fluent, common claim even when the answer is wrong.

## 6.11 Semantic Events and Semantic Entropy

Suppose the evaluated output $Y$ follows a distribution $q$ of total mass 1. Include outcomes such as failure or abstention if needed. A semantic map $g$ assigns each output to $k\in\mathcal K$, where $\mathcal K$ is finite or countable. The corresponding cluster is $C_k=\{y:g(y)=k\}$ and has probability

$$
Q(C_k)=\sum_{y\in C_k}q(y),
$$

Semantic entropy is defined as

$$
H_g(Y)=-\sum_{k\in\mathcal K}Q(C_k)\log Q(C_k),
$$

It may be $+\infty$. Changing how a cluster divides its probability among synonymous phrasings leaves the entropy unchanged when its total mass stays fixed. When estimating the entropy, verify the actual sampling distribution and check whether the judge incorrectly merges or splits answers.

With a fixed semantic map and $n$ independent draws from the distribution of interest, substituting cluster counts $n_k$ into the entropy formula yields

$$
\widehat H_g
=-\sum_{k:n_k>0}\frac{n_k}{n}
\log\frac{n_k}{n}.
$$

Entropy is concave, so the expected plug-in estimate is at most the true cluster entropy. Rare clusters that never appear in the sample make this effect easy to see. The bias result assumes a fixed map and need not apply when the current batch and an approximate judge define its own clusters. Report the sample size, decoding protocol, clustering rules, and how judging errors were checked.

## 6.12 Ensemble Disagreement and Mutual Information

For models $q_\Theta$ sampled under the training-run distribution, fix input $x$ and assume a finite event space. Define

$$
\bar q=\mathbb E_\Theta q_\Theta.
$$

The exact decomposition is

$$
H(\bar q)
=\mathbb E_\Theta H(q_\Theta)
+I(Y;\Theta\mid x),
$$

where

$$
I(Y;\Theta\mid x)
=\mathbb E_\Theta
D_{\mathrm{KL}}(q_\Theta\Vert\bar q)\ge0.
$$

The first term is average within-model entropy. The second measures how much learning the model's identity reduces predictive entropy, and therefore reflects disagreement across the ensemble. Calling that term epistemic uncertainty requires that the ensemble represent the model population being claimed.

A handpicked set of models, a set of products with different architectures, and samples from an approximate posterior correspond to different distributions of $\Theta$. Compare the values with those constructions in view.

## 6.13 Selective Prediction and Abstention

Let $s(X)$ be the confidence score and define the selector as

$$
a_\tau(X)=\mathbf 1\{s(X)\ge\tau\}.
$$

Define coverage and selective risk by

$$
C(\tau)=P(a_\tau(X)=1),
$$

$$
R(\tau)
=\mathbb E[\ell(\widehat Y,Y)
\mid a_\tau(X)=1],
$$

provided $C(\tau)>0$. A risk–coverage curve shows the trade-off of abstaining more fully than one threshold does.

If $\mathbb E[\ell(\widehat Y,Y)\mid s(X)]$ is nonincreasing with confidence, raising the threshold removes score groups with at least as much average loss as the retained groups. Selective risk then cannot increase. Actual confidence scores may fail this condition. Choose the threshold on validation or calibration data, then evaluate it independently on test data and deployment subgroups.

Suppose the model and threshold were fixed before testing, the test examples are iid, and the loss lies in $[0,1]$. Conditional on the set of accepted indices, their losses are independent and have the same distribution conditional on acceptance. Index sets of equal size give the same joint loss distribution, so this also holds conditional only on the acceptance count $m>0$. Hoeffding's inequality gives

$$
R(\tau)
\le
\widehat R(\tau)
+\sqrt{\frac{\log(1/\delta)}{2m}}
$$

conditional on $m>0$, with probability at least $1-\delta$. Searching many thresholds on the same test set, dependent requests, or deployment drift can invalidate this simple guarantee.

Conformal and risk-control methods provide more specific finite-sample guarantees under stated assumptions such as exchangeability. Arbitrary drift can invalidate conditional accuracy guarantees.

## 6.14 From Probabilities to Actions

If action $a$ has loss $L(a,y)$, use prediction $q$ to select an action minimizing expected loss.

$$
a^*(x)
\in\arg\min_a
\sum_yq(y\mid x)L(a,y).
$$

This assumes the minimum is attained. If $q$ is the true conditional distribution, the expression yields a Bayes decision. Automatic payment and saving a reversible draft can have the same failure rate and very different costs. Include escalation to a person and delay in the loss as well.

After choosing an action using the estimate $q$, ask how much higher the deployment error rate would have to be before the decision changes. To see whether deployment is close to that threshold, start by [estimating the actual error rate and its interval](ch07_model_probability_analysis.md#76-estimating-behavior-probabilities-by-monte-carlo).
