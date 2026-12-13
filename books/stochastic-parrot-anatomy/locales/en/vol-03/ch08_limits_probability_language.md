# Chapter 8: Identification Limits in Probability Analysis

An assistant can report exactly the same scores before and after deployment while its accuracy changes. Can the scores alone reveal that change?

## 8.1 Text Probabilities, Task Events, and Facts About the World

One answer $y$ involves three objects. The model and tokenization rules determine the mass $q_\theta(y\mid x)$ of its token sequence. The frequency with which the system answers correctly also depends on the full output process, input population, and correctness rule. Establishing whether a claim in that answer is true requires relevant records, measurements, or proof.

Self-reported confidence and [semantic-event probabilities](ch06_entropy_calibration_confidence.md#611-semantic-events-and-semantic-entropy) can also be evaluated. For self-report, use external correctness labels to check how many answers rated 90% are actually correct. For semantic events, inspect how different phrasings are grouped and how ambiguity, partial credit, and refusals are counted. An established calibration result still describes an average event frequency at a given score in the measured population. Fact-checking a particular answer requires evidence about its claim.

## 8.2 What the Observed Distribution Can Identify

Suppose mechanism $m$ generates the observed law $P_m^{\mathrm{obs}}$ and the target is $\psi(m)$. If within the stated class of mechanisms,

$$
P_{m_1}^{\mathrm{obs}}=P_{m_2}^{\mathrm{obs}}
\quad\Longrightarrow\quad
\psi(m_1)=\psi(m_2),
$$

then $\psi$ is identifiable from the observed law. Two observationally equivalent mechanisms with different target values establish that more observations of the same kind cannot identify the target.

From a service's published text, you can estimate which strings are returned. To distinguish a base model that rarely generates other strings from a filter that often removes them, use pre-filter records or an experiment that varies the filter independently. Likewise, estimating the average performance of a training recipe requires independent training runs. Repeated generation from one checkpoint measures within-checkpoint variation.

## 8.3 Inference Outside the Support

Suppose input is discrete, training inputs lie in support $S$, and deployment can encounter $x^*\notin S$ with positive probability. Let $Y\in\{0,1\}$. Choose two deployment mechanisms with the same input marginal and the same conditional labels on $S$ such that

$$
Q_0(Y=1\mid x^*)=0,
\qquad
Q_1(Y=1\mid x^*)=1.
$$

An algorithm that sees data only within $S$ receives the same information under both mechanisms. Its prediction cannot match both target label probabilities. Extrapolation guarantees require extra structure, such as data covering the new conditions or domain knowledge relating observed and new conditions.

## 8.4 What Can Be Reweighted Under Distribution Shift

Let $P$ be the test or calibration law and $Q$ the deployment law.

- **Covariate shift.** $P_X\ne Q_X$ while $P(Y\mid X)=Q(Y\mid X)$. If $Q_X$ is absolutely continuous with respect to $P_X$, use the input density ratio as in [Chapter 7](ch07_model_probability_analysis.md#714-target-risk-under-distribution-shift).
- **Label shift.** $P_Y\ne Q_Y$ while $P(X\mid Y)=Q(X\mid Y)$. For finite labels, if the support of $Q_Y$ lies within that of $P_Y$, the joint-distribution weight is $Q_Y(y)/P_Y(y)$. The ratio still needs estimation, and the method assumes the class-conditional distributions really are unchanged. [Lipton, Wang, and Smola](https://proceedings.mlr.press/v80/lipton18a.html)
- **Concept shift.** The conditional label mechanism changes, as when an identically worded question asks about a fact that changes over time. Estimating the new risk usually requires new labels or a model of the change.

In practice, both kinds of conditional relationships can change. Check which observations are available before deciding which assumption is defensible.

## 8.5 Inputs Can Change While Scores Stay the Same

Binary calibration on the test distribution means $\mathbb E_P[Y\mid S]=S$, where $S$ is the model score. Even pure covariate shift can break calibration by changing the mix of inputs with the same score.

Suppose positive rates for input types A and B stay at 0.2 and 0.8 respectively. The predictor always reports 0.5. In a test set with an equal mixture, the positive rate is 0.5. If deployment consists of 90% A and 10% B, the rate at the same score becomes $0.9\times0.2+0.1\times0.8=0.26$. The confidence histogram cannot reveal this change. Use new labels, or combine new input proportions with verified stable risks within the groups, to assess the scores.

One sufficient condition for transfer is $S(X)=P(Y=1\mid X)=Q(Y=1\mid X)$. The tower property of conditional expectation gives $\mathbb E_Q[Y\mid S]=S$. This condition is stronger than overall calibration on the test distribution.

## 8.6 Which Causal Question Can a Prompt Change Test?

Observing $X=x$ gives distribution $P(Y\mid X=x)$. In a specified causal model, actively setting $X=x$ gives $P(Y\mid\operatorname{do}(X=x))$. Common causes, selection bias, and reverse causation can make the two distributions differ.

Changing one prompt field while controlling the rest of execution can test the effect of that input change on the computational system. The consequence of a corresponding action in the world requires an experiment or defensible identification assumptions about that process. Replacing a model activation at one layer with a specified baseline is also an intervention. Interpret its effect relative to that model, replacement, and task. [The introduction to Volume IV](../vol-04/ch00_what_interpretability_studies.md) compares the evidence from observation, readout, and internal intervention.

## 8.7 Deployment Changes the Next Round of Data

Recommendations affect later clicks. Refusals lead some users to rewrite their requests. Model scores affect which examples are reviewed by people. Later observations can therefore depend on earlier policies, and fixed-population iid intervals for long-term risk require extra justification. Save the policy version, what users actually saw, and the audit sampling rule to connect data across rounds.

Groupwise risk can also reveal what changed. Let $G$ be a prespecified grouping, with $R_g$ the conditional risk in positive-mass group $g$. Then $R=\sum_gP(G=g)R_g$, summing only over positive-probability groups. Check first whether the risk for the same kind of input changed, then whether the input mix did. To decide whether to delegate a task to a system, also consider how often failures occur and whether they can be recovered from.
