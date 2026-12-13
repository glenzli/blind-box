# Appendix A.1 Optimization Basics: Gradient Descent and Stochastic Approximation

The gradient identifies a local direction. To tell whether a finite step lowers the objective, we also need to control how the gradient changes along the way. With random minibatches, a convergence proof must account for sampling noise at each step.

## A.1.1 Notation and Basic Definitions

Write the parameter as $\theta\in\mathbb R^d$ and the objective as $F:\mathbb R^d\to\mathbb R$. We use the Euclidean inner product $\langle u,v\rangle=u^\mathsf Tv$ and norm $\|u\|=\sqrt{u^\mathsf Tu}$. Gradients of scalar functions with respect to vectors are column vectors.

If $F$ is differentiable, its directional derivative along $v$ is

$$
D_vF(\theta)
=\lim_{t\to0}\frac{F(\theta+tv)-F(\theta)}t
=\langle\nabla F(\theta),v\rangle.
$$

By the Cauchy–Schwarz inequality, for every $\|v\|=1$,

$$
D_vF(\theta)\ge-\|\nabla F(\theta)\|,
$$

When the gradient is nonzero, equality is attained at $v=-\nabla F(\theta)/\|\nabla F(\theta)\|$. The negative gradient is the **first-order direction of steepest descent in Euclidean geometry**. A different norm, coordinate system, or preconditioner can change which direction counts as steepest.

The following two conditions will be used below.

**Definition A.1.1 (Smoothness).** Suppose there exists $L>0$ such that

$$
\|\nabla F(x)-\nabla F(y)\|\le L\|x-y\|,
$$

Then the gradient of $F$ is $L$-Lipschitz, and we call $F$ $L$-smooth.

**Definition A.1.2 (Strong convexity).** Suppose there exists $\mu>0$ such that for every $x,y$,

$$
F(y)\ge F(x)+\langle\nabla F(x),y-x\rangle
+\frac\mu2\|y-x\|^2,
$$

Then $F$ is $\mu$-strongly convex. Its domain here is all of $\mathbb R^d$. With $x=0$, the positive quadratic term on the right forces $F(y)\to\infty$ as $\|y\|\to\infty$. The continuous function $F$ therefore attains a global minimum, which strong convexity makes unique. The minimizer $\theta^*$ satisfies $\nabla F(\theta^*)=0$.

## A.1.2 The Descent Lemma and Deterministic Gradient Descent

**Lemma A.1.3 (Descent lemma).** If $F$ is $L$-smooth, then

$$
F(y)\le F(x)+\langle\nabla F(x),y-x\rangle
+\frac L2\|y-x\|^2.
\tag{A.1.1}
$$

**Proof.** Set $u=y-x$ and apply the fundamental theorem of calculus along the segment $x+tu$ to obtain

$$
F(y)-F(x)=\int_0^1\langle\nabla F(x+tu),u\rangle\,dt.
$$

Subtract $\langle\nabla F(x),u\rangle$ and use Cauchy–Schwarz and the Lipschitz condition on the gradient.

$$
\begin{aligned}
F(y)-F(x)-\langle\nabla F(x),u\rangle
&=\int_0^1
\langle\nabla F(x+tu)-\nabla F(x),u\rangle\,dt\\
&\le\int_0^1 Lt\|u\|^2\,dt
=\frac L2\|u\|^2.
\end{aligned}
$$

This is (A.1.1). $\square$

Setting $y=x-\eta\nabla F(x)$ gives

$$
F(x-\eta\nabla F(x))
\le F(x)-\eta\left(1-\frac{L\eta}{2}\right)
\|\nabla F(x)\|^2.
\tag{A.1.2}
$$

When $0<\eta<2/L$ and the gradient is nonzero, the step strictly decreases the objective. Use $F(\theta)=L\theta^2/2$ to check the endpoint. With $\eta=2/L$, the update sends $\theta$ to $-\theta$ and the objective is unchanged. With $\eta>2/L$ and $\theta\ne0$, the objective increases.

<img src="../../../../appendices/learning-notes/images/gradient_descent_1d.png" width="60%" />

## A.1.3 Empirical Risk, SGD, and Conditional Unbiasedness

For a finite training set of $N\ge1$ examples, the empirical risk is often written as

$$
F(\theta)=\frac1N\sum_{i=1}^N\ell_i(\theta).
$$

The full-batch gradient is $\nabla F(\theta)$. If the index $I_t$ is sampled uniformly given the current parameter, then

$$
g_t=\nabla\ell_{I_t}(\theta_t),
\qquad
\mathbb E[g_t\mid\theta_t]=\nabla F(\theta_t).
$$

Let the filtration $\mathcal F_t$ represent the history before sampling at step $t$. The parameter $\theta_t$ is known at that point, and the sampled gradient $g_t$ is known under $\mathcal F_{t+1}$. The theorem below assumes unbiasedness conditional on the full history.

$$
\theta_{t+1}=\theta_t-\eta_tg_t,
\qquad
\mathbb E[g_t\mid\mathcal F_t]=\nabla F(\theta_t).
\tag{A.1.3}
$$

An unbiased estimator $g_t$ can still point in a different direction from $\nabla F(\theta_t)$ on a particular draw. Nonuniform sampling, example weighting, truncation, gradient clipping, and stateful data pipelines can change the conditional expectation. The relevant weights or bias then have to appear in the analysis.

With independent samples, a minibatch of size $B$ makes an update using the mean of its gradients. When the gradients are identically distributed and conditionally independent, the noise covariance scales by $1/B$ relative to a single example. Repeated examples, sequence packing, and dependence between workers can change this scaling in actual training.

## A.1.4 An SGD Convergence Theorem with Explicit Assumptions

**Theorem A.1.4 (Almost-sure convergence under strong convexity).** Assume all of the following.

1. $F$ is differentiable and $\mu$-strongly convex, with minimizer $\theta^*$.
2. $\theta_0$ is a square-integrable $\mathcal F_0$-measurable random variable. The iterates $\theta_t$ follow (A.1.3), and $g_t$ is conditionally unbiased given $\mathcal F_t$.
3. A constant $G<\infty$ satisfies $\mathbb E[\|g_t\|^2\mid\mathcal F_t]\le G^2$ along the iterates.
4. The deterministic step sizes $\eta_t$ satisfy $0<\eta_t\le1/(2\mu)$ and the Robbins–Monro conditions

   $$
   \sum_{t=0}^\infty\eta_t=\infty,
   \qquad
   \sum_{t=0}^\infty\eta_t^2<\infty.
   $$

Then $\theta_t\to\theta^*$ almost surely.

**Proof.** Set $V_t=\|\theta_t-\theta^*\|^2$. Expand conditional on $\mathcal F_t$ to obtain

$$
\begin{aligned}
\mathbb E[V_{t+1}\mid\mathcal F_t]
&=V_t-2\eta_t
\langle\nabla F(\theta_t),\theta_t-\theta^*\rangle
+\eta_t^2\mathbb E[\|g_t\|^2\mid\mathcal F_t].
\end{aligned}
$$

Adding the strong-convexity inequality in both orders of $x,y$ gives $\langle\nabla F(x)-\nabla F(y),x-y\rangle\ge\mu\|x-y\|^2$. Take $x=\theta_t$ and $y=\theta^*$ and use $\nabla F(\theta^*)=0$ to get

$$
\langle\nabla F(\theta_t),\theta_t-\theta^*\rangle
\ge\mu V_t.
$$

Hence

$$
\mathbb E[V_{t+1}\mid\mathcal F_t]
\le V_t-2\mu\eta_tV_t+G^2\eta_t^2.
\tag{A.1.4}
$$

Apply the Robbins–Siegmund supermartingale convergence lemma to (A.1.4). Then $V_t$ converges almost surely and $\sum_t\eta_tV_t<\infty$. If the limit on an event of positive probability were $c>0$, then eventually $V_t\ge c/2$ there, contradicting $\sum_t\eta_t=\infty$. Therefore $V_t\to0$, or equivalently, $\theta_t\to\theta^*$. $\square$

The second-moment bound is required along the iterates. For $d\ge1$, the strong monotonicity above and Cauchy–Schwarz give $\|\nabla F(\theta)\|\ge\mu\|\theta-\theta^*\|$. Thus a strongly convex function on all of $\mathbb R^d$ has no global gradient bound. A second-moment bound along the iterates needs its own stability argument.

A power-law example satisfying the step-size assumptions is $\eta_t=c(t+1)^{-\alpha}$ with $0<c\le1/(2\mu)$ and $1/2<\alpha\le1$. At $\alpha=1/2$, the sum of squares diverges.

## A.1.5 Scope and Counterexamples

**A fixed learning rate can prevent convergence to a point.** Take the one-dimensional objective $F(\theta)=\theta^2/2$ and the stochastic gradient $g_t=\theta_t+\xi_t$, where $\xi_t$ are independent and identically distributed with mean zero and variance $\sigma^2>0$. For $0<\eta<2$,

$$
\theta_{t+1}=(1-\eta)\theta_t-\eta\xi_t.
$$

If $\theta_0$ is deterministic and $\xi_t$ is independent of the past, the second moments satisfy

$$
\mathbb E[\theta_{t+1}^2]
=(1-\eta)^2\mathbb E[\theta_t^2]+\eta^2\sigma^2,
$$

Hence

$$
\lim_{t\to\infty}\mathbb E[\theta_t^2]
=\frac{\eta\sigma^2}{2-\eta}>0.
$$

Moreover, $\operatorname{Var}(\xi_1)>0$ implies that some $a>0$ satisfies $p:=\Pr(|\xi_1|>a)>0$. By identical distribution, $\sum_t\Pr(|\xi_t|>a)=\sum_t p=\infty$. Independence and the second Borel–Cantelli lemma then imply that $|\xi_t|>a$ occurs infinitely often almost surely. If $\theta_t\to0$, the recurrence would give $\xi_t=((1-\eta)\theta_t-\theta_{t+1})/\eta\to0$, a contradiction. Almost-sure convergence to the optimum therefore fails in this example. Identical distribution supplies divergence of the sum of tail probabilities. More generally, for independent noise the same argument applies if its tail probabilities at some fixed threshold have a divergent sum. A common variance alone does not imply this.

For the updates and limitations of Adam, RMSProp, and AdamW, see [Appendix A.8](a.8_advanced_optimization.md).

## A.1.6 Sources

- Robbins & Monro, [*A Stochastic Approximation Method*](https://doi.org/10.1214/aoms/1177729586), 1951.
- Robbins & Siegmund, [*A Convergence Theorem for Non Negative Almost Supermartingales and Some Applications*](https://doi.org/10.1016/B978-0-12-604550-5.50015-8), 1971.
- Bottou, Curtis & Nocedal, [*Optimization Methods for Large-Scale Machine Learning*](https://doi.org/10.1137/16M1080173), 2018.
