# Chapter 7: Experiments with Model Probabilities

Ask each of one hundred questions ten times and you get a thousand answers. If you care about the next user's new question, ask how many independent inputs those answers represent and how much variation comes from repeated generation on the same question.

## 7.1 Start With the Estimand

The estimand is the population quantity the experiment aims to estimate. If a trial first draws a question and then generates an output from the decoder, an event probability is

$$
\mu_A
=P_{X\sim P_X,\,Y\sim K_{\theta,\delta}(\cdot\mid X)}
\{g(X,Y)=1\},
$$

This is the probability that the output meets the event criterion under input population $P_X$, model $\theta$, decoding protocol $\delta$, and event rule $g$.

Here $Y$ is the decoded output. To evaluate a product, use its full service distribution $P_{\mathrm{sys}}(\cdot\mid r)$ and specify the service version and protocol in request $r$. Fix the input population, randomization, and event rule $g$ in advance. For example, to compare average negative log probability assigned to the correct option by two models, use the same questions and template and construct a paired interval at the question level.

## 7.2 Access Determines What Is Identifiable

Three levels of access support different questions.

### White-Box or Logit Access

Reading raw logits, full-vocabulary probabilities, and intermediate processor outputs supports analysis of odds, excluded candidate mass, and decoding transformations.

### Limited Log-Probability API

An API may return only the selected token or the top-$k$ candidates. If it gives exact log probabilities for distinct tokens under the same fully normalized distribution, $1-\sum_i\exp(\log p_i)$ gives the total omitted mass. Its allocation across omitted tokens remains unknown. If the API renormalizes over the returned list, even the total mass of the original tail is unavailable by subtraction. Check where the log probabilities sit relative to temperature and truncation.

### Black-Box Text Access

Repeated sampling estimates event probabilities for system outputs. Even unlimited samples identify only the full system distribution unless additional interventions can separate the base logits, filter, and tool state.

Missing observations limit what any statistical method can identify. Report conclusions at the level supported by the available observations.

## 7.3 Experimental Units and Sampling Units

Ten responses to the same question share an input, and calls to the same checkpoint share the trained artifact. If the questions come from ten independently sampled documents, treating a thousand answers as independent counts repeated evidence from one source as new. To generalize to a document population, resample whole documents with all their questions and answers.

The resampling unit and the aggregation weights are separate choices. Suppose one document has one question and the answer is correct. A second document has three questions and all three answers are wrong. For a uniformly drawn document followed by a uniformly drawn question within it, average the document accuracies to get $(1+0)/2=0.5$. A uniform draw from the four questions gives $1/4=0.25$ instead. When documents are the independently drawn units, retain the document level in interval construction for either weighting target. Recompute each replicate with the original aggregation rule.

## 7.4 Paired Analysis of Logits

For fixed candidates $a,b$ under the same prefix, use

$$
\Delta_{a,b}(x)=z_a(x)-z_b(x)
=\log\frac{q(a\mid x)}{q(b\mid x)}.
$$

The shared vocabulary normalizer and any common logit offset cancel. For a multi-token candidate, compare full sequence log-likelihoods to account for later tokens.

To study an input transformation $v$, construct paired inputs $x_i^{(0)},x_i^{(1)}$ from the same content and compute

$$
d_i
=\Delta(x_i^{(1)})-\Delta(x_i^{(0)}).
$$

Pairing removes some variation in input difficulty. The causal interpretation concerns the transformation actually applied. If the change simultaneously affects meaning, length, and format, $d_i$ cannot separate their effects.

Along with the mean, examine the distribution of $d_i$, the fraction of positive or negative differences, and extremes. A few large logit differences can dominate the average.

## 7.5 Experiments With a Fixed Candidate Set

For a fixed-choice experiment, record the following.

- Whether each label is exactly one token.
- Whether option order and label assignments are randomized.
- Leading spaces, case, punctuation, and EOS.
- Whether you compare labels or the complete answer text.
- What happens to probability mass outside the candidates.
- Whether multi-token candidates use total log probability or a preregistered length score.

For mutually exclusive candidate events with positive total mass, renormalization within the candidates

$$
\widetilde q(a_k)
=\frac{q(a_k)}{\sum_jq(a_j)}
$$

gives the distribution conditional on the candidate set. Also report the denominator

$$
m_A=\sum_jq(a_j),
$$

because when $m_A$ is small, candidate-conditional probabilities can look extreme while most of the model's mass belongs to other text.

Analyze randomized option orders within each input. Treating every permutation as an independent question inflates the apparent amount of independent evidence.

## 7.6 Estimating Behavior Probabilities by Monte Carlo

Fix the model, decoding protocol, and input $x$. With an output space covering all possible outcomes, including failure or nontermination as needed, draw $Y_1,\ldots,Y_n$ independently from $K_{\theta,\delta}(\cdot\mid x)$, which has total mass 1. For event $A$,

$$
\widehat p
=\frac1n\sum_{r=1}^n
\mathbf 1\{Y_r\in A\}
$$

is an unbiased estimate of $p=P(Y\in A\mid x)$ and has variance

$$
\operatorname{Var}(\widehat p)
=\frac{p(1-p)}{n}.
$$

The standard error shrinks at rate $n^{-1/2}$. Halving it usually takes about four times as many independent runs.

With small samples or $\widehat p$ near 0 or 1, use an interval that handles extreme proportions. See [Appendix A.8](APPENDIX_PROBABILITY.md) for Wilson intervals. If $n$ runs show zero failures, an exact one-sided confidence upper bound at level $1-\alpha$ is

$$
1-\alpha^{1/n},
$$

which is approximately $3/n$ when $\alpha=0.05$ and $n$ is large.

Work backward when designing an experiment. Specify a failure rate you want to rule out, then calculate how many independent trials are needed to reach the desired upper bound if zero fail. [The Model Engineering Wiki's sample-size example](https://glenzli.com/books/ai-stuffs/model-evaluation/#zero-failure-bound)

To evaluate a complete black-box service, fix the versioned request $r_0$ and sample its responses from $P_{\mathrm{sys}}(\cdot\mid r_0)$. Runs from the same distribution can still be dependent through shared random state, session memory, or external tools. If they are, use the covariance accounting in Section 7.8.

## 7.7 Means and Intervals for General Scores

For a bounded or finite-variance score $S_r=s(Y_r)$, the target and its estimate are

$$
\mu=\mathbb E[S],
\qquad
\widehat\mu=\frac1n\sum_rS_r.
$$

Under iid sampling, the estimated standard error is

$$
\widehat{SE}(\widehat\mu)
=\frac{\widehat\sigma}{\sqrt n}.
$$

A large-sample normal interval relies on a central limit approximation. With heavy tails, strong discreteness, or few observations, consider a design-appropriate bootstrap, a suitable exact method, or a robust method that still targets the population mean under its assumptions. If you report a median or trimmed population mean, state the new estimand. Coverage still depends on the sampling assumptions and method.

The mean alone can hide the difference between a highly variable system and a stable one. The standard deviation describes individual outcomes. The standard error of the mean describes precision in estimating the mean.

## 7.8 How Dependence Changes the Standard Error

If $S_1,\ldots,S_n$ are dependent,

$$
\operatorname{Var}(\widehat\mu)
=\frac1{n^2}
\sum_{r=1}^n\sum_{s=1}^n
\operatorname{Cov}(S_r,S_s).
$$

With the same individual variances as in independent sampling, a positive sum of off-diagonal covariances makes the sample mean more variable. If the sequence is second-order stationary with variance $\sigma^2>0$ and autocorrelation $\rho_k$ at lag $k$, then

$$
\operatorname{Var}(\widehat\mu)
=\frac{\sigma^2}{n}
\left[
1+2\sum_{k=1}^{n-1}
\left(1-\frac{k}{n}\right)\rho_k
\right].
$$

If $\sum_{k\ge1}|\rho_k|<\infty$, define the large-sample quantity
$\tau_{\mathrm{int}}=1+2\sum_{k\ge1}\rho_k$. When $\tau_{\mathrm{int}}>0$, the asymptotic effective sample size is

$$
n_{\mathrm{eff}}
=\frac{n}{\tau_{\mathrm{int}}}.
$$

This formula requires a defensible stationary dependence structure. Session memory, shared retrieval, rolling updates, and a common upstream generation can produce nonstationarity or clustered dependence in API requests.

In practice, retain cluster identifiers and use a cluster bootstrap by session, document, or user. For temporal dependence, use block resampling or an explicit time model.

## 7.9 Pairing in Comparisons Between Systems

For the same input $i$ evaluated by systems A and B, define

$$
D_i=S_{i,A}-S_{i,B},
\qquad
\widehat\delta=\frac1n\sum_iD_i.
$$

The paired difference has variance

$$
\operatorname{Var}(D_i)
=\operatorname{Var}(S_{i,A})
+\operatorname{Var}(S_{i,B})
-2\operatorname{Cov}(S_{i,A},S_{i,B}).
$$

Relative to zero covariance, positive correlation between the two systems' scores lowers the variance of the paired difference, and negative correlation raises it. Analyzing the actual pairs preserves that covariance information.

The paired bootstrap proceeds as follows.

1. Draw input indices $i_1^*,\ldots,i_n^*$ with replacement.
2. Take both A and B results for each sampled index.
3. Compute the bootstrap difference $\widehat\delta^*$.
4. Repeat and construct an interval by the prespecified method.

With repeated generations at each input, you can first summarize paired differences within each input by the chosen rule and then resample whole input units. Resampling the two systems' inputs separately breaks the pairing. To estimate generation variation at a fixed input as well, use independent or paired runs within that input.

## 7.10 When Common Random Numbers Reduce Variance

In simulation, A and B sometimes use the same stream of random numbers. If this couples the results positively, the variance of the paired difference can fall.

If two autoregressive systems select different tokens at one step, both their later conditional distributions and the order of random draws may differ. Even a common seed cannot guarantee a meaningful stepwise correspondence. Dynamic batching can also change draw order.

Report **input pairing** and **random-stream pairing** separately. Inputs usually have a well-defined correspondence. Interpreting the latter coupling requires recording the sampling implementation and coupling rule.

## 7.11 Multiple Checkpoints and Hierarchical Bootstrap

To generalize to a training algorithm, record checkpoint $j$, input $i$, and decoding run $r$ separately. If every checkpoint uses the same evaluation inputs, checkpoints and inputs are crossed sampling factors. Preserve the design when resampling.

1. Resample independent training runs within each recipe. If recipes share pretrained artifacts, preserve pairs across recipes.
2. Resample inputs or higher-level documents, taking the same resampled inputs for every selected run on that replicate.
3. Retrieve the results at the selected run–input combinations and recompute the metric.

This resamples two crossed factors. Assess intervals in light of the actual design and statistic. If each run uses a separate set of independently sampled inputs, resample within runs for the nested design. To estimate the separate contribution from decoding, use repetitions within the same run and question. Avoid adding it twice if it is already represented in the total variation. With a single observation at a factor, resampling cannot recover variation at that factor. [Bootstrap for crossed data](https://doi.org/10.1214/07-AOAS122)

With very few models, intervals can be sensitive to the chosen method. Show the results for each checkpoint and treat any conclusions as exploratory or case-specific.

## 7.12 Measurement Error in Semantic Events

Let $A\in\{0,1\}$ denote the true semantic event and $G\in\{0,1\}$ the automatic judge's output. Define sensitivity

$$
a=P(G=1\mid A=1)
$$

and the false-positive rate

$$
b=P(G=1\mid A=0).
$$

In a common population where both true classes have positive probability, the law of total probability gives the observed positive rate

$$
p_G=P(G=1)=ap+b(1-p)=b+(a-b)p,
$$

where $p=P(A=1)$. If $a\ne b$,

$$
p=\frac{p_G-b}{a-b}.
$$

Suppose the automatic judge marks $68\%$ of answers positive, and human review estimates $a=0.8,b=0.2$. If these conditional rates apply to the target population, the corrected true positive fraction is $(0.68-0.2)/(0.8-0.2)=0.8$. More automatic labels improve precision for $p_G$ alone. When $a$ is close to $b$, the denominator amplifies errors in all three estimates, and the adjusted value can even leave $[0,1]$. If $a=b$, the observed positive rate is independent of $p$.

When estimating $a,b$ from human review of a subset or older records, justify their application to the target population. Changes in models, language, or answer difficulty can shift these rates as the population mix changes.

Human review can be stratified by system, language, or confidence range. If a category is deliberately oversampled, weight results according to the sampling design or estimate within each stratum and combine at the actual population shares. Even when judges agree, use samples to check for a class of answers they jointly missed.

## 7.13 Data Splits for Calibration Experiments

One auditable procedure is:

1. Define the event, labels, and confidence scores in advance.
2. Fit the generator or predictor on the training data.
3. Use an independent calibration set to fit a temperature, isotonic map, or threshold.
4. Report NLL, Brier score, reliability, and ECE on a test set kept out of model selection.
5. Report results and intervals by key class, time, and subgroup.
6. Reevaluate after the deployment distribution changes.

The calibration set can be used to choose among calibrators. Final performance still requires an independent test set. If the test set guides binning, thresholds, or which subgroups to display, it has become an exploratory set. Use new confirmation data.

For open-ended answers, map outputs to finitely many events or define a separate correctness score. Calibration of a self-reported probability characterizes its frequency behavior under the stated prompt protocol and population. Raw softmax calibration remains a separate question.

## 7.14 Target Risk Under Distribution Shift

Let $P$ be the source distribution and $Q$ the target deployment distribution. The desired estimand is

$$
\mu_Q=\mathbb E_Q[h(X,Y)].
$$

Suppose $h$ is integrable under $Q$ and $Q$ is absolutely continuous with respect to $P$. Write the density ratio as

$$
w(x,y)=\frac{dQ}{dP}(x,y)
$$

Then

$$
\mu_Q=\mathbb E_P[w(X,Y)h(X,Y)].
$$

Absolute continuity requires every event with zero probability under $P$ to have zero probability under $Q$. In continuous spaces, matching support alone is insufficient. For example, the source input may be uniform on $[0,1]$ while the target always takes value $1/2$. Two loss functions that differ only at $1/2$ are almost surely indistinguishable in source samples and have different target expectations.

If the same labeling mechanism applies to target inputs and $Q_X$ is absolutely continuous with respect to $P_X$, the weight reduces to $w(X)=dQ_X/dP_X$. Recheck the conditional distribution if the label mechanism changes. Even an estimable density ratio leaves variance dependent on the second moment of $wh$. Clipping large weights can reduce the influence of a few examples, but changes the estimator and can introduce bias. Report the weights and their effects.

## 7.15 Experiments on Training Factors

With one checkpoint per recipe you can compare those particular artifacts. Estimating a mean recipe effect takes independent repeats of training. [The hierarchical model in Chapter 5](ch05_training_randomness_model_variation.md#510-a-hierarchical-model-of-behavior) shows how the two effects can be confounded. If deployment chooses the best checkpoint on validation data, reproduce that selection rule in the training comparison.

## 7.16 Locating the First Divergence Between Systems

To compare two autoregressive traces, pad each sequence from its end with an end marker outside the vocabulary. Define the first differing position

$$
\tau=\min\{t:Y_t^{(A)}\ne Y_t^{(B)}\}.
$$

If there is no divergence, set $\tau=+\infty$. Compare the following in order.

1. Actual input token IDs.
2. Raw logits or key logit differences.
3. Logits after penalties, masks, and temperature.
4. Support and probabilities after top-k and top-p.
5. PRNG state and uniform draws.
6. Post-filtering and display maps.

If raw logits already differ, trace back through inputs, weights, and numerical computation. If the first difference is in processed logits, check processor state and order. If the whole token path matches and displayed text differs, check stopping, filtering, detokenization, and the client. This locates the first observable boundary where the difference appears.

## 7.17 Multiple Comparisons, Selection Bias, and Confirmation

Scanning many prompts, tokens, layers, subgroups, and metrics increases the chance of seeing an extreme by accident. Exploration can search widely. In confirmatory work:

- Preregister the main estimands or use an independent confirmation set.
- Report the number of tests and the selection process.
- As appropriate, control the family-wise error rate or false discovery rate.
- Replicate on new data, models, or training runs.
- Retain negative results and unstable results.

Showing only the highest logit peak, the best prompt, or the strongest layer correlation conceals the selection process. Intervals that ignore this step can have incorrect coverage.

Report practical importance alongside statistical significance. Give the effect size, interval, failure types, and differences in actual losses.

## 7.18 An Open-Ended Question Answering Experiment

Decide whether to estimate the probability of receiving a correct answer per request or the accuracy among requests the system answers. Sample questions with traceable sources and document IDs, and run each several times. Record refusals, timeouts, and retries as well as answers, and save model and service versions, actual inputs, and decoding conditions.

Define correct, incorrect, refusal, and insufficient evidence in advance, then sample each group for human review. For per-request accuracy, include refusals and timeouts in the denominator and count automatic retries as part of the original request. To bound the impact of insufficient evidence, calculate results with all such cases marked incorrect and with all marked correct. If reporting accuracy among answered requests, also give answer coverage.

Base intervals on the independently sampled questions or documents. To compare systems, pair them using the same questions and judging rules. If the input mix changes after launch, determine whether reweighting is justified or new samples are needed. The result describes a specific observable behavior of the specified service.
