# Appendix A.8 Adaptive Optimizers and AdamW

Two implementations both called momentum can follow different trajectories at the same learning rate. First work out the conversion between momentum conventions, then track what AdaGrad, RMSProp, Adam, and AdamW accumulate at each step.

Multiplication, division, squares, and square roots below act coordinatewise. Let $\theta_0\in\mathbb R^d$. For step $t\ge1$, use a differentiable sample loss $F_t:\mathbb R^d\to\mathbb R$ to calculate the stochastic gradient $g_t=\nabla F_t(\theta_{t-1})$, with learning rate $\eta_t\ge0$. Unless stated otherwise, initialize first- and second-order accumulators to zero, use $\epsilon>0$, and hold momentum coefficients fixed across training.

## A.8.1 Two Scaling Conventions for Momentum

The exponential moving average (EMA) form of momentum is

$$
m_t=\beta m_{t-1}+(1-\beta)g_t,
$$

$$
\theta_t=\theta_{t-1}-\eta_tm_t,
\qquad 0\le\beta<1.
\tag{A.8.1}
$$

Another common implementation omits $(1-\beta)$.

$$
v_t=\beta v_{t-1}+g_t,
\qquad
\theta_t=\theta_{t-1}-\widetilde\eta_tv_t.
\tag{A.8.2}
$$

Use the same initial parameters and sequence of sample losses. If $m_0=v_0=0$ and $\beta$ is fixed, set $\widetilde\eta_t=(1-\beta)\eta_t$. The recurrences then give $m_t=(1-\beta)v_t$ at every step and identical parameter updates. The conversion allows the learning rate to vary with $t$.

Expand (A.8.1) to obtain

$$
m_t=(1-\beta)\sum_{j=1}^t\beta^{t-j}g_j
\quad(m_0=0).
\tag{A.8.3}
$$

The weights sum to $1-\beta^t$. For $0<\beta<1$, the weight of an old gradient falls by a factor $e^{-1}$ over the continuous time scale of $-1/\log\beta$ steps. When $\beta$ is near $1$, this scale is about $1/(1-\beta)$. With $\beta=0$, only the current gradient is used. Momentum can smooth some high-frequency variation. Escaping saddles and achieving a faster convergence rate depend on the objective and update conditions.

## A.8.2 AdaGrad and RMSProp

A diagonal version of AdaGrad is

$$
v_t=v_{t-1}+g_t^2,
$$

$$
\theta_t
=\theta_{t-1}
-\eta_t\frac{g_t}{\sqrt{v_t}+\epsilon}.
\tag{A.8.4}
$$

The accumulator $v_t$ is nondecreasing. If the sum of squared gradients diverges in a coordinate, its preconditioning coefficient goes to zero. The conclusion need not hold if the sum converges. Sparse coordinates often accumulate more slowly. Whether a rare feature is informative requires separate evidence.

RMSProp replaces cumulative sums with an exponential moving average, using $0\le\rho<1$.

$$
v_t=\rho v_{t-1}+(1-\rho)g_t^2,
$$

$$
\theta_t
=\theta_{t-1}
-\eta_t\frac{g_t}{\sqrt{v_t}+\epsilon}.
\tag{A.8.5}
$$

Some implementations use $\sqrt{v_t+\epsilon}$, or add first-order momentum. The formulas can differ at finite precision, especially for small $v_t$. The accumulator $v_t$ measures the recent scale of squared gradients. It mixes signal and noise and is not a Hessian estimate.

## A.8.3 Adam and Bias Correction

Adam keeps EMAs of the first and second raw moments, with $0\le\beta_1,\beta_2<1$.

$$
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,
$$

$$
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2,
\tag{A.8.6}
$$

$$
\widehat m_t=\frac{m_t}{1-\beta_1^t},
\qquad
\widehat v_t=\frac{v_t}{1-\beta_2^t},
\tag{A.8.7}
$$

$$
\theta_t
=\theta_{t-1}
-\eta_t\frac{\widehat m_t}{\sqrt{\widehat v_t}+\epsilon}.
\tag{A.8.8}
$$

If $m_0=0$, then

$$
m_t=(1-\beta_1)
\sum_{j=1}^t\beta_1^{t-j}g_j,
$$

The coefficients sum to $1-\beta_1^t$, so (A.8.7) normalizes them to sum to $1$. If the steps have the same $\mathbb E[g_j]$, the expectation of $\widehat m_t$ equals that common mean. If $\mathbb E[g_j^2]$ is constant, $\widehat v_t$ similarly estimates the common second raw moment. In ordinary training the parameters and gradient distribution change. The corrected moments still represent weighted histories. The update ratio formed from the two corrected moments has no automatic unbiasedness guarantee.

### A Convergence Counterexample

The original Adam formula alone gives no unconditional convergence guarantee. Reddi, Kale, and Kumar construct a sequence of one-dimensional convex online losses for which Adam’s effective step sizes produce nonvanishing regret. Thus convexity of every individual loss does not justify convergence on the basis of (A.8.6)–(A.8.8).

One modification in AMSGrad maintains a coordinatewise maximum.

$$
\overline v_t=\max(\overline v_{t-1},v_t)
$$

The denominator uses $\sqrt{\overline v_t}$ or a variant with a positive stabilizing term, so its second-moment scale is nondecreasing by coordinate. If a coordinate has never had a nonzero gradient, the implementation needs a convention for a zero denominator. The online convex regret bound also depends on assumptions about the domain, gradients, step sizes, and momentum schedules. See the sources below.

## A.8.4 AdamW and L2 Penalties

Suppose the L2 penalty gradient is first added to the Adam gradient.

$$
g_t=\nabla F_t(\theta_{t-1})+\lambda\theta_{t-1},
\tag{A.8.9}
$$

Then $\lambda\theta_{t-1}$ enters both $m_t$ and $v_t$ and is subject to history-dependent coordinatewise preconditioning. The algorithm still takes a stochastic gradient of the penalized objective. The effect differs from plain SGD with fixed proportional weight decay.

AdamW estimates the moments using the original loss gradient alone. Take $\lambda\ge0$ and $g_t=\nabla F_t(\theta_{t-1})$, then update as follows.

$$
\boxed{
\theta_t
=(1-\eta_t\lambda)\theta_{t-1}
-\eta_t
\frac{\widehat m_t}{\sqrt{\widehat v_t}+\epsilon}.}
\tag{A.8.10}
$$

The decay stays out of the moment state and is not coordinatewise rescaled by $1/\sqrt{\widehat v_t}$. The first term is a contraction without sign changes when $0\le\eta_t\lambda\le1$. When the learning rate is scheduled, the contraction factor at each step in (A.8.10) varies with $\eta_t$. Some APIs use a different operation order or an independent decay schedule. Check the update rule of the implementation in use.

Whether to exclude biases, LayerNorm or RMSNorm scales, embeddings, or other parameters from decay is a parameter-grouping decision. A Bayesian interpretation likewise requires a separate argument. See [Appendix A.4](a.4_regularization.md) for the scope of the MAP connection.

## A.8.5 What to Report When Using These Formulas

Report at least the following details together.

- Exact optimizer variant and library version.
- The $\eta_t$ schedule, warmup, and total number of updates.
- The values of $\beta_1,\beta_2,\epsilon$, and where $\epsilon$ is added.
- Gradient clipping, loss scaling, and gradient accumulation.
- Weight decay, whether it is multiplied by the learning rate, and parameter groups.
- How the batch or token loss is normalized.

## A.8.6 Sources

- Duchi, Hazan & Singer, [*Adaptive Subgradient Methods for Online Learning and Stochastic Optimization*](https://jmlr.org/papers/v12/duchi11a.html), 2011.
- Hinton, Srivastava & Swersky, [*Neural Networks for Machine Learning, Lecture 6a*](https://www.cs.toronto.edu/~tijmen/csc321/slides/lecture_slides_lec6.pdf), 2012. The course notes for RMSProp.
- Kingma & Ba, [*Adam: A Method for Stochastic Optimization*](https://arxiv.org/abs/1412.6980), 2015.
- Reddi, Kale & Kumar, [*On the Convergence of Adam and Beyond*](https://openreview.net/forum?id=ryQu7f-RZ), 2018.
- Loshchilov & Hutter, [*Decoupled Weight Decay Regularization*](https://arxiv.org/abs/1711.05101), 2019.
