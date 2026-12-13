# Appendix A.3 Statistical Learning: Bias, Capacity, and Uniform Convergence

The same regression algorithm can produce different predictions at a fixed input when trained on different datasets. Squared loss lets us separate this variation from test noise. Binary classification raises another issue. The learner chooses its rule after seeing the sample, so we need to control the gap between training error and population risk across a class of rules.

## A.3.1 The Bias–Variance Decomposition for Squared Loss

Fix a test input $x$. Suppose its test label is

$$
Y^*=f(x)+\varepsilon^*,
\qquad
\mathbb E[\varepsilon^*\mid x]=0,
\quad
\operatorname{Var}(\varepsilon^*\mid x)=\sigma^2(x).
$$

The training set $\mathcal D$ is independent of the test noise, and the learning algorithm produces the prediction $\widehat f_{\mathcal D}(x)$. If the algorithm is randomized, include the independent training randomness in the random object denoted by the subscript $\mathcal D$. Write

$$
\overline f(x)=\mathbb E_{\mathcal D}[\widehat f_{\mathcal D}(x)].
$$

**Proposition A.3.1.** If the indicated second moments are finite, then

$$
\begin{aligned}
\mathbb E_{\mathcal D,\varepsilon^*}
[(Y^*-\widehat f_{\mathcal D}(x))^2]
={}&(f(x)-\overline f(x))^2\\
&+\mathbb E_{\mathcal D}
[(\widehat f_{\mathcal D}(x)-\overline f(x))^2]
+\sigma^2(x).
\end{aligned}
\tag{A.3.1}
$$

**Proof.** Write the difference as

$$
Y^*-\widehat f_{\mathcal D}
=(f-\overline f)
+(\overline f-\widehat f_{\mathcal D})
+\varepsilon^*.
$$

After squaring, the cross term involving $\mathbb E_{\mathcal D}[\overline f-\widehat f_{\mathcal D}]=0$ vanishes. The other two cross terms have expectation zero because the test noise is independent of the training set and has conditional mean zero. The three squared terms give (A.3.1). $\square$

The first term is pointwise squared bias. The second is pointwise variance from randomness in the training set. The third is test noise at this input. To integrate over $X$, specify the test input distribution. The identity allows variance to rise or fall with model size, and phenomena such as double descent are consistent with it.

<img src="../../../../vol-01/chapter_02/images/bias_variance_tradeoff.png" width="80%" />

## A.3.2 From Fixed Hypotheses to Data-Dependent Selection

For $N\ge1$, let $Z_1,\ldots,Z_N$ be independent and identically distributed. With binary classification loss $\ell_h(Z)\in\{0,1\}$, define

$$
R(h)=\mathbb E[\ell_h(Z)],
\qquad
\widehat R_N(h)=\frac1N\sum_{i=1}^N\ell_h(Z_i).
$$

For an $h$ fixed before training, Hoeffding’s inequality gives

$$
\Pr\bigl(|R(h)-\widehat R_N(h)|>\epsilon\bigr)
\le2e^{-2N\epsilon^2}.
\tag{A.3.2}
$$

A rule $\widehat h(Z_{1:N})$ selected from the data depends on the training sample. Suppose the input distribution is atomless and labels are independent of inputs and uniform on $\pm1$. A rule can memorize the label of every training point and predict $-1$ elsewhere. The training points are almost surely distinct, so it gets zero training error. On an independent test point the error probability is still $1/2$. Controlling data-dependent selection requires conditions such as a uniform bound over the hypothesis class or stability of the algorithm.

## A.3.3 Growth Functions and VC Dimension

Let $\mathcal H\subseteq\{-1,+1\}^{\mathcal X}$ be nonempty. For a finite set $S=\{x_1,\ldots,x_n\}$, define the restriction

$$
\mathcal H|_S
=\{(h(x_1),\ldots,h(x_n)):h\in\mathcal H\},
$$

and the growth function

$$
m_{\mathcal H}(N)
=\max_{S\subseteq\mathcal X,\ |S|\le N}\lvert\mathcal H|_S\rvert.
$$

Taking at most $N$ points also covers finite input spaces and samples with repeats. When $\lvert\mathcal H|_S\rvert=2^{|S|}$, we say that $\mathcal H$ shatters $S$. Define the VC dimension by

$$
\operatorname{VCdim}(\mathcal H)
=\sup\{|S|:S\text{ is shattered by }\mathcal H\},
$$

and allow the value $\infty$.

### VC Dimension of Affine Halfspaces

Let $\mathcal H_d$ be the class of affine halfspace classifiers on $\mathbb R^d$, with label $+1$ when the score is nonnegative.

**Proposition A.3.2.** $\operatorname{VCdim}(\mathcal H_d)=d+1$.

**Proof of the lower bound.** Take $d+1$ affinely independent points $x_i$. Their augmented vectors $\widetilde x_i=(x_i,1)$ form a basis of $\mathbb R^{d+1}$. For any labels $y_i\in\{-1,+1\}$, the linear equations

$$
w^\mathsf Tx_i+b=y_i,
\qquad i=1,\ldots,d+1,
$$

have a unique solution. Thus the points are shattered.

**Proof of the upper bound.** Take any $d+2$ points. The augmented vectors are linearly dependent, so there are coefficients $\lambda_i$, not all zero, such that

$$
\sum_i\lambda_ix_i=0,
\qquad
\sum_i\lambda_i=0.
$$

Let $I=\{i:\lambda_i>0\}$ and $J=\{i:\lambda_i<0\}$. Normalizing the two groups by the sums of their coefficients yields a point $z$ in both convex hulls. Label $I$ by $+1$ and $J$ by $-1$, with arbitrary labels on points with $\lambda_i=0$. If an affine classifier realized these labels, the convex combination over $I$ would give $w^\mathsf Tz+b\ge0$, while the combination over $J$ would give $w^\mathsf Tz+b<0$. This is a contradiction, so no set of $d+2$ points is shattered. $\square$

The Radon partition argument covers any $d+2$ distinct points, including configurations with interior points or collinear points. An upper bound must exhibit an unrealizable labeling for every such set.

<img src="../../../../appendices/learning-notes/images/vc_dimension.png" width="90%" />

## A.3.4 The Sauer–Shelah Lemma

**Lemma A.3.3.** If $d=\operatorname{VCdim}(\mathcal H)<\infty$, then

$$
m_{\mathcal H}(N)
\le\sum_{j=0}^{\min(d,N)}\binom Nj.
\tag{A.3.3}
$$

In particular, if $N\ge d\ge1$,

$$
m_{\mathcal H}(N)\le\left(\frac{eN}{d}\right)^d.
\tag{A.3.4}
$$

**Proof.** Induct on $N$. Fix $N$ points and remove the last coordinate from the label vectors. Let $A$ be the set of prefixes that occur with at least one last label, and $B$ the set that occur with both last labels. Each prefix contributes one labeling, and one more if it belongs to $B$, so

$$
\lvert\mathcal H|_S\rvert=|A|+|B|.
$$

The VC dimension of $A$ is at most $d$. If $B$ shattered $d$ prefix points, those points together with the last point would be shattered, for a total of $d+1$. Thus $B$ has VC dimension at most $d-1$. The induction hypothesis and Pascal’s identity give

$$
|A|+|B|
\le\sum_{j=0}^d\binom{N-1}{j}
+\sum_{j=0}^{d-1}\binom{N-1}{j}
=\sum_{j=0}^d\binom Nj.
$$

For $N=0$ or $d=0$, the restriction has at most one labeling. Apply the same inductive bound at the actual size of any set smaller than $N$, then use monotonicity in $N$ of the sum of binomial coefficients to obtain (A.3.3). To prove (A.3.4), take $t=d/N\in(0,1]$. Since $t^d\le t^j$ for $0\le j\le d$,

$$
t^d\sum_{j=0}^{d}\binom Nj
\le (1+t)^N\le e^{Nt}=e^d.
$$

Cancel $t^d$ to get the desired estimate. $\square$

## A.3.5 A Uniform Convergence Bound and an ERM Consequence

Let $\mathcal G=\{(x,y)\mapsto\mathbf 1\{h(x)\ne y\}:h\in\mathcal H\}$. Assume it is pointwise measurable, in the sense that there is a countable subclass $\mathcal G_0$ such that every $g\in\mathcal G$ is the pointwise limit of a sequence from $\mathcal G_0$. This reduces the suprema to a countable class. Finite and countable hypothesis classes are immediate cases. Without such a measurability assumption, a version of the theorem in terms of outer probability is needed.

**Theorem A.3.4 (A conservative VC bound).** For every $\epsilon>0$,

$$
\Pr\left(
\sup_{h\in\mathcal H}|R(h)-\widehat R_N(h)|>\epsilon
\right)
\le
4m_{\mathcal H}(2N)
\exp\left(-\frac{N\epsilon^2}{8}\right).
\tag{A.3.5}
$$

**Proof.** Draw an independent, identically distributed ghost sample $Z'_1,\ldots,Z'_N$ and call its empirical risk $\widehat R'_N$. If $N\epsilon^2<2$, the right-hand side of (A.3.5) exceeds $1$ and the bound is immediate. Henceforth take $N\epsilon^2\ge2$.

By pointwise measurability and bounded loss, both the risk and empirical risk can be approximated by the same countable subclass $\mathcal G_0$. The supremum event can therefore be written as a countable union. Fix an enumeration $\mathcal G_0=(g_j)_{j\ge1}$. On the event that the supremum strictly exceeds $\epsilon$, take $j^*$ to be the first index whose deviation strictly exceeds $\epsilon$. The witness is a measurable function of the original sample. This construction makes no assumption that the supremum is attained. Conditional on that sample, the variance of $\widehat R'_N(g_{j^*})$ is at most $1/(4N)$. Chebyshev’s inequality gives

$$
\Pr\left(
|\widehat R'_N(g_{j^*})-R(g_{j^*})|\le\epsilon/2
\mid Z_{1:N}
\right)\ge\frac12.
$$

The standard symmetrization step thus yields

$$
\Pr\left(\sup_h|R(h)-\widehat R_N(h)|>\epsilon\right)
\le2\Pr\left(
\sup_h|\widehat R_N(h)-\widehat R'_N(h)|>\epsilon/2
\right).
\tag{A.3.5a}
$$

Each pair $(Z_i,Z'_i)$ can be swapped independently with probability one half without changing the joint distribution. Fix the $2N$ observations before swapping and let $\xi_i$ be the corresponding independent Rademacher signs. For fixed $h$, the difference in empirical risks after swapping is distributed as

$$
\frac1N\sum_{i=1}^N
\xi_i\bigl(\ell_h(Z_i)-\ell_h(Z'_i)\bigr)
$$

Each bracket lies in $\{-1,0,1\}$, so Hoeffding’s inequality gives

$$
\Pr_\xi\left(
\left|\frac1N\sum_i\xi_i
(\ell_h(Z_i)-\ell_h(Z'_i))\right|>\epsilon/2
\right)
\le2e^{-N\epsilon^2/8}.
$$

On these $2N$ labeled observations, $\mathcal G$ yields at most $m_{\mathcal H}(2N)$ distinct loss vectors. Apply a conditional union bound over those vectors, then take the expectation over the observations. The joint distribution is the same before and after swapping, so substitute this bound into (A.3.5a) to get (A.3.5). $\square$

If $d=\operatorname{VCdim}(\mathcal H)$ and $N\ge d\ge1$, then for every $\delta\in(0,1)$, with probability at least $1-\delta$,

$$
\sup_{h\in\mathcal H}|R(h)-\widehat R_N(h)|
\le
\min\left\{1,
\sqrt{\frac{8}{N}
\left(d\log\frac{2eN}{d}+\log\frac4\delta\right)}
\right\}.
\tag{A.3.6}
$$

Call the right-hand side $\varepsilon_N$. Suppose the algorithm returns $\widehat h\in\mathcal H$ with empirical risk at most $\delta_{\mathrm{opt}}\ge0$ above the empirical minimum. Exact ERM has $\delta_{\mathrm{opt}}=0$. For every $h\in\mathcal H$, on the same event,

$$
R(\widehat h)
\le\widehat R_N(\widehat h)+\varepsilon_N
\le\widehat R_N(h)+\delta_{\mathrm{opt}}+\varepsilon_N
\le R(h)+\delta_{\mathrm{opt}}+2\varepsilon_N.
\tag{A.3.7}
$$

Taking the infimum on the right compares the risk with the best in the class, whether or not an $h$ attains that risk. The term $\delta_{\mathrm{opt}}$ accounts for optimization and $2\varepsilon_N$ for sampling. Approximation error from the choice of class is separate.

## A.3.6 Sources

- Hoeffding, [*Probability Inequalities for Sums of Bounded Random Variables*](https://doi.org/10.1080/01621459.1963.10500830), 1963.
- Vapnik & Chervonenkis, [*On the Uniform Convergence of Relative Frequencies of Events to Their Probabilities*](https://doi.org/10.1137/1116025), 1971.
- Sauer, [*On the Density of Families of Sets*](https://doi.org/10.1016/0097-3165(72)90019-2), 1972.
