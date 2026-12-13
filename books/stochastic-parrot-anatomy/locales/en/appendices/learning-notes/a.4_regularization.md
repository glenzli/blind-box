# Appendix A.4 Regularization, MAP, and the Limits of Dropout

To limit parameter sizes during training, we can impose a norm bound or add the norm to the objective. Optimality conditions tell us when the two approaches have a solution in common. Another common technique drops activations at random during training. Its effect can be calculated from the distribution of the mask.

## A.4.1 Constrained and Penalized Problems

Take two real-valued functions $F,\Omega$ on a nonempty parameter set. Consider

$$
\min_\theta F(\theta)
\quad\text{s.t.}\quad
\Omega(\theta)\le C
\tag{A.4.1}
$$

and

$$
\min_\theta F(\theta)+\lambda\Omega(\theta),
\qquad \lambda\ge0.
\tag{A.4.2}
$$

A correspondence between solutions depends on the choices of $C,\lambda$.

**Proposition A.4.1 (A penalized solution yields a constrained solution).** Suppose $\lambda>0$ and $\theta_\lambda$ is a global minimizer of (A.4.2). Then it is also a global minimizer of (A.4.1) at $C=\Omega(\theta_\lambda)$.

**Proof.** For any $\theta$ satisfying $\Omega(\theta)\le C$,

$$
F(\theta_\lambda)+\lambda C
\le F(\theta)+\lambda\Omega(\theta)
\le F(\theta)+\lambda C.
$$

Canceling $\lambda C$ gives $F(\theta_\lambda)\le F(\theta)$. $\square$

The converse requires additional conditions. Suppose, for example, that $\theta\in\mathbb R^d$, both $F,\Omega$ are convex and finite everywhere, and there is a strictly feasible point $\bar\theta$ with $\Omega(\bar\theta)<C$ (Slater’s condition). Each constrained optimizer $\theta^*$ then has a multiplier $\lambda^*\ge0$. Strong duality and the sum rule for convex subdifferentials give

$$
0\in\partial F(\theta^*)+\lambda^*\partial\Omega(\theta^*),
\qquad
\lambda^*(\Omega(\theta^*)-C)=0.
$$

In this case $\theta^*$ also solves the corresponding penalized problem. The correspondence can still be nonunique. For a strictly inactive constraint, complementary slackness requires $\lambda^*=0$. When the objective restricts the effective domain through extended values, the domain boundary must also be taken into account in the optimality conditions.

The converse can fail on a discrete parameter set. Suppose three candidates have $(\Omega,F)$ equal to $(0,3),(1,2),(2,0)$. For $C=1$, the middle candidate is best. Its penalized objective is $2+\lambda$. To be at most both $3$ and $2\lambda$, it would require $\lambda\le1$ and $\lambda\ge2$. No $\lambda$ attains this constrained solution.

## A.4.2 MAP and Norm Penalties

Let the data be $\mathcal D$, with a prior density $p(\theta)$ relative to a fixed reference measure and likelihood $p(\mathcal D\mid\theta)$. If the product has a positive, finite integral, then

$$
p(\theta\mid\mathcal D)
\propto p(\mathcal D\mid\theta)p(\theta).
$$

If the posterior density attains a maximum, a MAP point estimate satisfies

$$
\theta_{\mathrm{MAP}}
\in\arg\min_\theta
\left[-\log p(\mathcal D\mid\theta)-\log p(\theta)\right].
\tag{A.4.3}
$$

Interpreting the penalty as a negative log prior requires the training loss to be the corresponding negative log likelihood, the coefficients to have matching scales, and the parameterization to be fixed.

### Gaussian and Laplace Examples

If $\theta\sim\mathcal N(0,\tau^2I)$, then

$$
-\log p(\theta)
=\frac1{2\tau^2}\|\theta\|_2^2+\text{constant}.
$$

If the coordinates are independent and $\theta_j\sim\operatorname{Laplace}(0,b)$, then

$$
-\log p(\theta)
=\frac1b\|\theta\|_1+\text{constant}.
$$

The coefficient depends on whether the loss is a sum or a mean. With $-\log p(\mathcal D\mid\theta)=\sum_{i=1}^N\ell_i(\theta)$, the Gaussian prior gives the coefficient $1/(2\tau^2)$. If optimization uses the mean loss $N^{-1}\sum_i\ell_i$, the L2 coefficient for the same MAP problem becomes $1/(2N\tau^2)$. Identifying an L2 penalty with a standard Gaussian prior therefore leaves the weight decay value in the training code to be specified.

### From a Posterior Mode to a Predictive Distribution

Fix a predictive input $x$. If the new label is independent of the training data given $x,\theta$, we can average over the posterior for the parameters. We treat $x$ as fixed by design and use the posterior updated from $\mathcal D$.

$$
p(y\mid x,\mathcal D)
=\int p(y\mid x,\theta)p(\theta\mid\mathcal D)\,d\theta,
$$

A MAP estimate retains a single posterior mode. To represent posterior uncertainty, use the distribution itself. The mode of a continuous density is also affected by the Jacobian of a nonlinear reparameterization, so MAP is generally parameterization-dependent. An ordinary L2-trained checkpoint alone does not furnish a Bayesian neural network.

Exact zeros can arise under L1-MAP because of the nonsmooth optimality condition for $\|\theta\|_1$ at zero. With smooth loss $F$, a proximal-gradient step is

$$
u_t=\theta_t-\eta\nabla F(\theta_t),
$$

$$
\theta_{t+1,j}
=\operatorname{sign}(u_{t,j})
\max(|u_{t,j}|-\eta\lambda,0).
\tag{A.4.4}
$$

An ordinary subgradient update lacks the explicit thresholding of (A.4.4). A coordinate can reach zero and later move away.

## A.4.3 L2 Penalties, Weight Decay, and AdamW

For plain SGD, if the objective is

$$
J(\theta)=F(\theta)+\frac\lambda2\|\theta\|^2,
$$

then

$$
\theta_{t+1}
=(1-\eta_t\lambda)\theta_t
-\eta_t\nabla F(\theta_t).
\tag{A.4.5}
$$

Under this update convention, the L2 penalty is algebraically equivalent to multiplicative decay within the same step. For Adam, adding $\lambda\theta_t$ to the gradient puts it in the first- and second-moment estimates and subjects it to coordinatewise preconditioning. The result differs from (A.4.5). AdamW decouples parameter decay from the moments of the loss gradient. This defines an optimization algorithm. A MAP interpretation under a fixed prior would require a separate argument.

## A.4.4 Dropout in the Forward and Backward Passes

Let $p\in[0,1)$ be the drop rate and $q=1-p$ the retention rate. Use independent mask coordinates satisfying

$$
r_j\sim\operatorname{Bernoulli}(q).
$$

Modern implementations commonly use inverted dropout.

$$
\widetilde h=\frac rq\odot h
\quad\text{ (training)},
\qquad
\widetilde h=h
\quad\text{ (evaluation)}.
\tag{A.4.6}
$$

Given $h$ and an independent mask,

$$
\mathbb E_r[\widetilde h\mid h]=h,
\qquad
\operatorname{Var}_r(\widetilde h_j\mid h_j)
=\frac pqh_j^2.
\tag{A.4.7}
$$

With the upstream gradient $g=\nabla_{\widetilde h}L$, the mask used in the forward pass gives

$$
\nabla_hL=\frac rq\odot g.
\tag{A.4.8}
$$

A zero mask cuts this one activation path for this example and position. Shared parameters can still get gradients along other paths in the batch.

### Matching the Mean and Averaging Nonlinear Predictions

Equation (A.4.7) matches the first conditional moment of the dropout output. After a nonlinear function $\phi$, it is possible that

$$
\mathbb E_r[\phi(\widetilde h)]
\ne\phi(\mathbb E_r[\widetilde h])
$$

For example, take $q=1/2$, a nonzero scalar $h\ne0$, and $\phi(z)=z^2$. Then $\widetilde h$ takes the values $0$ and $2h$ with the same probability, so

$$
\mathbb E[\widetilde h^2]=2h^2
\ne h^2=(\mathbb E[\widetilde h])^2.
$$

Turning off dropout at evaluation gives a cheap, widely used deterministic approximation to averaging the outputs of random subnetworks. Whether dropout improves generalization depends on the data, architecture, and training recipe.

## A.4.5 Sources

- Boyd & Vandenberghe, [*Convex Optimization*](https://web.stanford.edu/~boyd/cvxbook/), 2004. Constraints, duality, and the KKT conditions.
- Parikh & Boyd, [*Proximal Algorithms*](https://doi.org/10.1561/2400000003), 2014. Soft thresholding and proximal gradients.
- Srivastava et al., [*Dropout: A Simple Way to Prevent Neural Networks from Overfitting*](https://jmlr.org/papers/v15/srivastava14a.html), 2014.
- Loshchilov & Hutter, [*Decoupled Weight Decay Regularization*](https://arxiv.org/abs/1711.05101), 2019.
