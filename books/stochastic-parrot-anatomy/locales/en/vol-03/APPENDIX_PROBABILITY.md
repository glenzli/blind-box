# Appendix: A Compact Toolkit for Probability and Estimation

This appendix covers the discrete probability and finite-sample tools used in Volume III. For measure-theoretic conditional expectation, stochastic processes, asymptotic statistics, Bayesian inference, or causal identification, consult a specialized text.

## A.1 Sample Spaces, Events, and Distributions

Let $\Omega$ be a finite or countable sample space. A probability mass function $p$ satisfies

$$
p(\omega)\ge0,
\qquad
\sum_{\omega\in\Omega}p(\omega)=1.
$$

The probability of event $A\subseteq\Omega$ is

$$
P(A)=\sum_{\omega\in A}p(\omega).
$$

Hence $P(\varnothing)=0$ and $P(A^c)=1-P(A)$. If $(A_j)$ are pairwise disjoint,

$$
P\!\left(\bigcup_jA_j\right)=\sum_jP(A_j).
$$

A language model's next token usually takes values in a finite vocabulary $V$. Finite completed token strings form a countable set. If every finite stop returns such a string, their total mass equals the probability of stopping in finitely many steps. If nontermination has positive probability, add it as an outcome to complete the sample space.

A probability model specifies the sample space, events, and distribution together. A probability statement needs an event as well as a number.

## A.2 Conditional Probability and the Chain Rule

If $P(B)>0$, define

$$
P(A\mid B)=\frac{P(A\cap B)}{P(B)}.
$$

Therefore

$$
P(A\cap B)=P(A\mid B)P(B).
$$

For random variables $X_1,\ldots,X_n$, when each conditioning event has positive probability, repeated use of the product rule gives

$$
P(x_{1:n})
=P(x_1)\prod_{t=2}^nP(x_t\mid x_{<t}).
$$

This is the basis of autoregressive sequence probabilities. The rule factors discrete joint distributions. If a prefix probability reaches zero, every extension also has probability zero and calculation can stop there.

Keep the conditioning consistent. Replacing the chain factors by marginals such as $P(X_1=x_1)$ and $P(X_2=x_2)$ requires the corresponding independence.

## A.3 Total Probability, Bayes' Rule, and Hidden Conditions

Let $(B_j)_j$ be a finite or countable partition. The total-probability formula needs only the terms for which $P(B_j)>0$.

$$
P(A)=\sum_{j:\,P(B_j)>0}P(A\mid B_j)P(B_j).
$$

This explains hidden-context mixtures. If discrete $H$ is unobserved and $P(X=x)>0$, then

$$
P(Y=y\mid X=x)
=\sum_{h:\,P(H=h\mid X=x)>0}
P(Y=y\mid X=x,H=h)P(H=h\mid X=x).
$$

If $P(A)>0$, Bayes' rule gives the following for terms with $P(B_j)>0$.

$$
P(B_j\mid A)
=\frac{P(A\mid B_j)P(B_j)}
{\sum_{k:\,P(B_k)>0}P(A\mid B_k)P(B_k)}.
$$

Softmax also exponentiates and normalizes. A Bayesian posterior over unknown parameters requires a prior, a likelihood, and a model for the data being conditioned on.

## A.4 Independence, Conditional Independence, and Exchangeability

Events $A,B$ are independent if

$$
P(A\cap B)=P(A)P(B).
$$

Conditional independence given $C$ requires that

$$
P(A\cap B\mid C)
=P(A\mid C)P(B\mid C)
$$

hold wherever the conditions are defined. Either the unconditional or the conditional property can hold without the other for arbitrary $C$.

Random variables $X_1,\ldots,X_n$ are independent and identically distributed, or iid, if their joint law factors and their marginals agree. Exchangeability requires only invariance under finite permutations and is generally weaker.

To estimate the output probability of a fixed API version through repeated requests, fix the model and decoding protocol, prepare state the same way each time, and draw randomness independently. Shared sessions, documents, or coupled draws can induce dependence. Rolling deployments can also change marginal distributions. Matching marginal laws alone still calls for a check of independence.

## A.5 Random Variables, Expectation, Variance, and Covariance

The expectation of $X:\Omega\to\mathbb R$, when $\sum_\omega|X(\omega)|p(\omega)<\infty$, is

$$
\mathbb E[X]=\sum_\omega X(\omega)p(\omega),
$$

If the second moment is finite, the variance is

$$
\operatorname{Var}(X)
=\mathbb E[(X-\mathbb E[X])^2]
=\mathbb E[X^2]-(\mathbb E[X])^2.
$$

If $X,Y$ both have finite second moments, their covariance is

$$
\operatorname{Cov}(X,Y)
=\mathbb E[(X-\mathbb E[X])(Y-\mathbb E[Y])].
$$

Expectation is linear.

$$
\mathbb E[aX+bY]
=a\mathbb E[X]+b\mathbb E[Y],
$$

This holds without independence. Variance satisfies

$$
\operatorname{Var}(X+Y)
=\operatorname{Var}(X)+\operatorname{Var}(Y)
+2\operatorname{Cov}(X,Y).
$$

Independence with finite second moments implies zero covariance. Uncorrelated variables can still be dependent.

## A.6 Total Expectation and Total Variance

For a conditioning variable $Z$ and integrable $X$,

$$
\mathbb E[X]
=\mathbb E_Z[\mathbb E[X\mid Z]].
$$

When $X$ is square-integrable, the law of total variance gives

$$
\operatorname{Var}(X)
=\mathbb E_Z[\operatorname{Var}(X\mid Z)]
+\operatorname{Var}_Z(\mathbb E[X\mid Z]).
$$

The first term is average within-group variation. The second is variation in means across groups. Volume III uses this to distinguish sampling variation within a fixed checkpoint from training variation across checkpoints.

The identity alone gives no epistemic interpretation. The experiment must specify the model population that $Z$ represents.

## A.7 Monte Carlo, Standard Error, and the Central Limit Theorem

If $X_1,\ldots,X_n$ are iid with mean $\mu$ and variance $0<\sigma^2<\infty$, the sample mean

$$
\overline X_n=\frac1n\sum_iX_i
$$

satisfies

$$
\mathbb E[\overline X_n]=\mu,
\qquad
\operatorname{Var}(\overline X_n)=\frac{\sigma^2}{n}.
$$

Thus the standard error shrinks as $1/\sqrt n$. The weak law of large numbers says $\overline X_n$ converges to $\mu$ in probability. The central limit theorem under these conditions gives

$$
\sqrt n\frac{\overline X_n-\mu}{\sigma}
\xrightarrow{d}\mathcal N(0,1).
$$

If $\sigma^2=0$, then $X_i=\mu$ almost surely and the sample mean has no sampling variation. For $n\ge2$, use the sample variance $s^2$ and estimated standard error

$$
s^2=\frac{1}{n-1}\sum_{i=1}^{n}(X_i-\overline X_n)^2,
\qquad
\widehat{SE}(\overline X_n)=\frac{s}{\sqrt n}.
$$

Large-sample normal intervals depend on the quality of the approximation. Heavy tails, small samples, strong skew, and dependence can undermine it.

Chebyshev's inequality requires only finite variance.

$$
P(|\overline X_n-\mu|\ge\varepsilon)
\le\frac{\sigma^2}{n\varepsilon^2}.
$$

The resulting bound is often loose and shows the $n^{-1}$ decay explicitly.

## A.8 Bernoulli Proportions and the Wilson Interval

For event indicator $X_i=\mathbf 1\{Y_i\in A\}$, if $X_i\overset{\mathrm{iid}}{\sim}\operatorname{Bernoulli}(p)$, then

$$
\widehat p=\frac1n\sum_iX_i,
\qquad
\operatorname{Var}(\widehat p)=\frac{p(1-p)}{n}.
$$

For nominal two-sided coverage $1-\alpha$, let $z=z_{1-\alpha/2}$ be the standard normal quantile. The Wald interval $\widehat p\pm z\sqrt{\widehat p(1-\widehat p)/n}$ performs poorly with small samples or extreme proportions. The Wilson score interval has center

$$
c=
\frac{\widehat p+z^2/(2n)}{1+z^2/n},
$$

and half-width

$$
h=
\frac{z}{1+z^2/n}
\sqrt{
\frac{\widehat p(1-\widehat p)}{n}
+\frac{z^2}{4n^2}
}.
$$

The interval is $[c-h,c+h]$. Exact binomial intervals are also possible. Exactness refers to coverage control and does not guarantee the shortest interval.

If $n$ trials have zero failures, then $P(0\text{ failures}\mid p)=(1-p)^n$. Setting this equal to $\alpha$ gives the one-sided $1-\alpha$ upper confidence bound on the failure rate.

$$
p_U=1-\alpha^{1/n}.
$$

For example, suppose 20 independent runs yield zero failures. With $z\approx1.96$, the two-sided 95% Wilson interval has upper endpoint $z^2/(20+z^2)\approx0.161$ and lower endpoint zero. If the prespecified method is a one-sided exact 95% bound, the upper limit is $1-0.05^{1/20}\approx0.139$. The two numbers come from different procedures. Zero observations of an event still permit positive rates below the bound.

## A.9 The Frequentist Meaning of Confidence Intervals

A confidence procedure at level $1-\alpha$ typically covers a fixed parameter in at least or approximately a fraction $1-\alpha$ of repetitions, under its assumptions and sampling design.

A posterior probability of $1-\alpha$ for the parameter lying in an already calculated interval requires a Bayesian model.

Coverage also depends on the following.

- Whether the data actually follow the declared sampling design.
- The interval method's finite-sample or asymptotic conditions.
- Whether the estimand or method was selected after seeing the data.
- Whether there were multiple comparisons.
- The handling of clusters and temporal dependence.

A narrow interval indicates small sampling error under the assumptions. Label errors, distribution misspecification, and unidentified biases need separate treatment.

## A.10 Dependent Averages and Effective Sample Size

For possibly dependent $X_1,\ldots,X_n$,

$$
\operatorname{Var}(\overline X_n)
=\frac1{n^2}\sum_{i,j}
\operatorname{Cov}(X_i,X_j).
$$

If the sequence is second-order stationary with $\operatorname{Var}(X_t)=\sigma^2>0$, let $\rho_k$ be autocorrelation at lag $k$. The finite-sample identity is

$$
\operatorname{Var}(\overline X_n)
=\frac{\sigma^2}{n}
\left[
1+2\sum_{k=1}^{n-1}
\left(1-\frac{k}{n}\right)\rho_k
\right].
$$

If also $\sum_{k\ge1}|\rho_k|<\infty$, the bracket term converges to the integrated autocorrelation time.

$$
\tau_{\mathrm{int}}=1+2\sum_{k\ge1}\rho_k.
$$

When $\tau_{\mathrm{int}}>0$, the corresponding asymptotic effective sample size is

$$
n_{\mathrm{eff}}
=\frac{n}{\tau_{\mathrm{int}}}.
$$

Negative correlation can give $n_{\mathrm{eff}}>n$. This is a variance-equivalent number, distinct from the number of actual independent observations. The expression requires defensible stationarity, autocorrelation summability, and estimation of the truncated sum. For hierarchical data, resampling the actual clusters is usually more appropriate than assigning a generic $n_{\mathrm{eff}}$.

## A.11 Paired Differences and the Bootstrap

Observe $X_i,Y_i$ on the same experimental unit. The target difference is

$$
\delta=\mathbb E[X-Y].
$$

The paired estimator

$$
\widehat\delta
=\frac1n\sum_i(X_i-Y_i)
$$

uses the covariance because

$$
\operatorname{Var}(X-Y)
=\operatorname{Var}(X)+\operatorname{Var}(Y)
-2\operatorname{Cov}(X,Y).
$$

A nonparametric paired bootstrap resamples whole units $i$ with replacement, retaining $(X_i,Y_i)$ together. If documents, checkpoints, or runs add further levels, the resampling design needs to preserve them.

The bootstrap approximates the sampling distribution using the empirical distribution. Consistency and interval coverage depend on the statistic and the assumptions governing sampling. Nonsmooth extreme statistics, rare events, few clusters, or strong dependence require particular care. One checkpoint cannot reveal training-run variance, and resampling cannot make an unrepresentative sample represent the target population.

## A.12 Entropy, Cross-Entropy, and KL

For finite distributions $p,q$, define

$$
H(p)=-\sum_xp(x)\log p(x),
$$

$$
H(p,q)=-\sum_xp(x)\log q(x),
$$

$$
D_{\mathrm{KL}}(p\Vert q)
=\sum_xp(x)\log\frac{p(x)}{q(x)}.
$$

In all three formulas, a term with $p(x)=0$ is zero. If $p(x)>0$ and $q(x)=0$ for some outcome, cross-entropy and KL are $+\infty$. Expanding the definitions gives

$$
H(p,q)=H(p)+D_{\mathrm{KL}}(p\Vert q).
$$

If $q(x)=0$ for some $p(x)>0$, nonnegativity follows immediately from $D_{\mathrm{KL}}(p\Vert q)=+\infty$. Otherwise, define $S_p=\{x:p(x)>0\}$ and apply $\log u\le u-1$ on $S_p$.

$$
-D_{\mathrm{KL}}(p\Vert q)
=\sum_{x\in S_p}p(x)\log\frac{q(x)}{p(x)}
\le\sum_{x\in S_p}\bigl(q(x)-p(x)\bigr)
=q(S_p)-1\le0.
$$

Thus $D_{\mathrm{KL}}(p\Vert q)\ge0$. Equality requires both inequalities to be equalities: $q(x)=p(x)$ holds for all $x\in S_p$ and $q(S_p)=1$, so $p=q$. Conversely, if $p=q$, every term with $p(x)>0$ is $p(x)\log 1=0$ and terms with $p(x)=0$ are zero by convention, so $D_{\mathrm{KL}}(p\Vert q)=0$. The lack of symmetry means KL is no metric. In general,

$$
D_{\mathrm{KL}}(p\Vert q)
\ne D_{\mathrm{KL}}(q\Vert p).
$$

## A.13 Pushforward Distributions and Semantic Events

Suppose $Y$ takes values in a countable set $\mathcal Y$ and let $g:\mathcal Y\to\mathcal C$ be a map. The pushforward distribution of $C=g(Y)$ is

$$
P_g(C=c)
=P(g(Y)=c)
=\sum_{y:g(y)=c}P(Y=y).
$$

This is how multiple token sequences are grouped into a displayed string or semantic category. The original probability and the map jointly determine the new law. Changing $g$ changes the event probabilities.

If an imperfect classifier approximates $g$, the observed frequency estimates the classifier's output event. The true semantic event is a separate target. More samples reduce sampling error while systematic measurement errors can persist.

## A.14 Importance weighting

Let $P$ be the source distribution and $Q$ the target, with $Q$ absolutely continuous with respect to $P$. Define the density ratio

$$
w=\frac{dQ}{dP}
$$

For $h$ integrable under $Q$, the ratio gives

$$
\mathbb E_Q[h]
=\mathbb E_P[wh].
$$

In a discrete space, use $w(x)=Q(x)/P(x)$ at points where $P(x)>0$. A source-zero event with positive target mass makes some of the target expectation inaccessible by reweighting source observations.

If $X_1,\ldots,X_n$ are iid from $P$ and $w$ is known, the estimator

$$
\widehat\mu_Q
=\frac1n\sum_iw(X_i)h(X_i)
$$

is unbiased for $\mu_Q$. Its variance is $\operatorname{Var}_P(w(X)h(X))/n$ provided $wh$ is square-integrable. Extreme weights can make the variance large or the second moment infinite. Clipping, self-normalization, and estimating the weights from data change finite-sample properties.

## A.15 Association, Prediction, and Causation

The conditional law $P(Y\mid X)$ is observational. An intervention $P(Y\mid do(X=x))$ needs a causal model, a randomized experiment, or defensible identification assumptions. A joint law alone generally permits several causal directions.

To test sensitivity to a prompt, hold the execution conditions fixed, deliberately change the prompt, and compare outputs or their distribution. Specify an internal variable and a replacement value to test an intervention in the same computation graph. Inferring the effects of actions in the world requires experiments or identification assumptions about the real-world process.

## A.16 Scope

This appendix supports the conditional distributions, sequence probabilities, empirical frequencies, variance decompositions, Monte Carlo intervals, paired comparisons, entropy, KL, pushforwards, and importance weighting used in Volume III.

For high-dimensional continuous conditional laws, regular conditional probabilities, martingales and adaptive experiments, Bayesian posteriors, semiparametric efficiency, or causal identification, consult specialized texts and state any assumptions beyond those of this volume.
