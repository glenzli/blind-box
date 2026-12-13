# Appendix A.11 Policy Gradients, PPO, and DPO

Chapter 5 in Volume I introduces post-training. Here we start from the return of one generation and derive how each action probability enters the policy gradient. PPO constructs an objective from sampled trajectories. DPO constructs a likelihood from preferences over pairs of answers.

## A.11.1 Autoregressive Generation as a Finite-Horizon Decision Process

For a prompt $x$, let the state be

$$
s_t=(x,y_{<t}),
$$

The action $a_t=y_t$ is the next token, with policy

$$
\pi_\theta(a_t\mid s_t).
$$

Index decisions from $0$ to $T-1$. Each selected token is appended to the state until the model emits EOS or reaches the task’s length limit. An early termination can be padded with an absorbing state, a fixed action, and zero rewards. First treat the return as a trajectory function independent of the policy parameters. A training objective that depends directly on the current policy can also have a derivative through the return itself.

The trajectory probability factors as

$$
p_\theta(\tau)
=p(x)\prod_{t=0}^{T-1}
\pi_\theta(a_t\mid s_t)
p(s_{t+1}\mid s_t,a_t).
\tag{A.11.1}
$$

Only the policy factors depend on $\theta$.

## A.11.2 The Likelihood-Ratio Policy Gradient

Write the total return as $R(\tau)$ and the objective as

$$
J(\theta)=\mathbb E_{\tau\sim p_\theta}[R(\tau)].
$$

Assume the trajectory support is fixed in a neighborhood of the differentiation point, the supported policy factors are positive and differentiable, and termwise differentiation is valid. Expanding with $\nabla_\theta p_\theta=p_\theta\nabla_\theta\log p_\theta$ gives

$$
\begin{aligned}
\nabla_\theta J(\theta)
&=\mathbb E_{\tau\sim p_\theta}
[R(\tau)\nabla_\theta\log p_\theta(\tau)]\\
&=\mathbb E
\left[
R(\tau)\sum_t
\nabla_\theta\log\pi_\theta(a_t\mid s_t)
\right].
\end{aligned}
\tag{A.11.2}
$$

Let $r_t$ be the per-step reward and $\gamma\in[0,1]$ the discount factor, with

$$
R(\tau)=\sum_{k=0}^{T-1}\gamma^kr_k,
$$

Define the return starting at step $t$, counting powers from zero again.

$$
G_t=\sum_{k=t}^{T-1}\gamma^{k-t}r_k.
$$

Conditional on the history before sampling $a_t$, the average of $\nabla_\theta\log\pi_\theta(a_t\mid s_t)$ under the current policy is zero. Therefore the terms from rewards already obtained vanish in expectation when multiplied by this log gradient. The return starts at step $t$, while the discount in the original objective is still counted from step zero.

$$
\nabla_\theta J(\theta)
=\mathbb E\left[
\sum_{t=0}^{T-1}\gamma^tG_t
\nabla_\theta\log\pi_\theta(a_t\mid s_t)
\right].
$$

For $\gamma=1$, the outer factor is one at every step. A discounted occupancy distribution already incorporates the time weights in the state sampling measure. If an implementation simply averages equally over time, check which objective it estimates.

For any baseline $b(s_t)$ that depends only on the state and is treated as a stop-gradient by the actor,

$$
\mathbb E_{a_t\sim\pi_\theta}
[b(s_t)\nabla_\theta\log\pi_\theta(a_t\mid s_t)]
=b(s_t)\nabla_\theta\sum_a\pi_\theta(a\mid s_t)=0.
$$

Subtracting $b(s_t)$ from $G_t$ leaves the expected gradient estimator unchanged. Let $Q^\pi(s_t,a_t)=\mathbb E[G_t\mid s_t,a_t]$. A commonly used state baseline and the associated advantage are

$$
V^\pi(s_t)=\mathbb E[G_t\mid s_t],
\qquad
A^\pi(s_t,a_t)=Q^\pi(s_t,a_t)-V^\pi(s_t).
$$

Minimizing the conditional variance of just the current term calls for weighting by the norm of the log gradient. Set $z_t=\nabla_\theta\log\pi_\theta(a_t\mid s_t)$, assume the relevant second moments are finite, and suppose $\mathbb E[\|z_t\|^2\mid s_t]>0$. Minimize $\mathbb E[\|z_t\|^2(G_t-b)^2\mid s_t]$ as a quadratic in $b$ to get

$$
b^*(s_t)
=\frac{\mathbb E[G_t\|z_t\|^2\mid s_t]}
{\mathbb E[\|z_t\|^2\mid s_t]}.
$$

If $z_t$ is conditionally zero almost surely, this step contributes zero and any baseline gives the same result. The formula minimizes the conditional variance of this one term. Covariances between steps also affect the variance along the whole trajectory.

## A.11.3 The Value Critic and GAE

Let $V_\phi(s)$ be the critic and define the TD residual by

$$
\delta_t
=r_t+\gamma V_\phi(s_{t+1})-V_\phi(s_t),
\tag{A.11.3}
$$

At a true task termination, set $V_\phi=0$ for the terminal and padding states. If $T$ is only the end of the sampling window and the task can continue, keep $V_\phi(s_T)$ to estimate the unobserved return. Truncated generalized advantage estimation (GAE) gives

$$
\widehat A_t^{\mathrm{GAE}(\gamma,\lambda)}
=\sum_{l=0}^{T-t-1}(\gamma\lambda)^l\delta_{t+l},
\qquad \lambda\in[0,1].
\tag{A.11.4}
$$

When $\lambda=0$, only the current TD residual is kept. When $\lambda=1$, terms at adjacent states cancel, giving

$$
\widehat A_t^{\mathrm{GAE}(\gamma,1)}
=\sum_{k=t}^{T-1}\gamma^{k-t}r_k
+\gamma^{T-t}V_\phi(s_T)-V_\phi(s_t).
$$

At a true terminal state, the right-hand side is the full sampled return minus the baseline. At a sampling cutoff, it also contains the value estimate at the end of the window. The error and variance for intermediate $\lambda$ depend on the error of the value estimates and the sampled trajectories.

Take a two-step sampling window, rewards $(1,2)$, $\gamma=1/2$, and critic values $(1/2,1,4)$ for $s_0,s_1,s_2$. If the task can continue past the window, the two TD residuals are $1$ and $3$. For $\lambda=0$, $\widehat A_0=1$. For $\lambda=1$, $\widehat A_0=1+\tfrac12\cdot3=2.5$. If $s_2$ is a true terminal state, use $V_\phi(s_2)=0$ in the last step. The second residual is now $1$ and the estimate with $\lambda=1$ becomes $1.5$. Their difference of one is exactly the boundary term $\gamma^2\cdot4$.

## A.11.4 The PPO Clipped Surrogate

Sample trajectories using the frozen old policy $\pi_{\mathrm{old}}$, choose $0<\epsilon<1$, and define on these samples

$$
\rho_t(\theta)
=\frac{\pi_\theta(a_t\mid s_t)}
{\pi_{\mathrm{old}}(a_t\mid s_t)}.
\tag{A.11.5}
$$

The denominator is the probability with which the old policy actually sampled the action. If generation used temperature or truncation, specify the resulting distribution denoted by the old policy. The ratio is defined for sampled actions with positive denominators. Actions outside the support of the old policy cannot be estimated from this batch of trajectories. PPO’s clipped objective is

$$
L^{\mathrm{clip}}(\theta)
=\mathbb E_t\left[
\min\left(
\rho_t(\theta)\widehat A_t,
\operatorname{clip}(\rho_t(\theta),1-\epsilon,1+\epsilon)
\widehat A_t
\right)
\right].
\tag{A.11.6}
$$

Take $\epsilon=0.2$. For advantage $2$, increasing the ratio beyond $1.2$ leaves the term at $2.4$. For advantage $-2$, decreasing the ratio below $0.8$ leaves the term at $-1.6$. Clipping removes the additional gain in each of those directions. Estimate the expectation on old-policy trajectories and hold the advantages fixed during the update. A change to shared parameters can still move the actual ratios outside the interval, and KL must be measured separately.

One common joint maximization objective is

$$
L^{\mathrm{clip}}
-c_v\mathbb E_t[(V_\phi(s_t)-\widehat V_t)^2]
+c_H\mathbb E_t[H(\pi_\theta(\cdot\mid s_t))],
\tag{A.11.7}
$$

where $\widehat V_t$ is the regression target for the critic and $c_v,c_H\ge0$ are the corresponding weights. Actual improvement also depends on sampling, optimization steps, and how the updated policy performs.

## A.11.5 The Reference Policy and the Old Policy

The behavior policy $\pi_{\mathrm{old}}$ produces the current rollout and enters the importance ratio in (A.11.5). It is usually updated each round.

The reference policy $\pi_{\mathrm{ref}}$ anchors the regularizer in the RLHF objective and is often held fixed during a portion of training. The distribution-level objective is

$$
J(\pi)
=\mathbb E_{x\sim\mathcal D}
\left[
\mathbb E_{y\sim\pi(\cdot\mid x)}r(x,y)
-\beta D_{\mathrm{KL}}
(\pi(\cdot\mid x)\|\pi_{\mathrm{ref}}(\cdot\mid x))
\right].
\tag{A.11.8}
$$

Both policies can start from the same checkpoint and still have distinct mathematical roles.

## A.11.6 The KL-Regularized Optimal Policy

Fix $x$ and write $q_y=\pi_{\mathrm{ref}}(y\mid x)$. Assume a finite output space and finite rewards $r_y=r(x,y)$. Restrict the sums to outputs with $q_y>0$, let $\Delta$ be the simplex on this support, and extend terms with $\pi_y=0$ to zero by continuity. Consider

$$
\max_{\pi\in\Delta}
\sum_y\pi_yr_y
-\beta\sum_y\pi_y\log\frac{\pi_y}{q_y},
\qquad \beta>0.
\tag{A.11.9}
$$

Reweight the reference probabilities by $e^{r_y/\beta}$ and normalize to get the candidate solution

$$
\boxed{
\pi^*(y\mid x)
=\frac{1}{Z(x)}
\pi_{\mathrm{ref}}(y\mid x)
\exp\left(\frac{r(x,y)}{\beta}\right)}
\tag{A.11.10}
$$

$$
Z(x)=\sum_y\pi_{\mathrm{ref}}(y\mid x)e^{r(x,y)/\beta}.
$$

Substitute into the definition of KL. For every $\pi\in\Delta$, the value in (A.11.9) is $\beta\log Z(x)-\beta D_{\mathrm{KL}}(\pi\Vert\pi^*)$. Thus $\pi^*$ is the unique optimizer, including at the boundary of the simplex. If the reference policy assigns zero probability to an output, placing positive mass there makes $D_{\mathrm{KL}}(\pi\Vert\pi_{\mathrm{ref}})$ infinite.

## A.11.7 From Bradley–Terry to DPO

Given a prompt and two answers, suppose the reviewer’s conditional preference probability follows the Bradley–Terry model. Let $\sigma(z)=(1+e^{-z})^{-1}$. Then

$$
P(y_1\succ y_2\mid x,y_1,y_2)
=\sigma(r(x,y_1)-r(x,y_2)).
\tag{A.11.11}
$$

Rearrange (A.11.10) to get

$$
r(x,y)
=\beta\log\frac{\pi^*(y\mid x)}
{\pi_{\mathrm{ref}}(y\mid x)}
+\beta\log Z(x).
$$

The $\log Z(x)$ for the same $x$ cancels in the reward difference. Parameterize $\pi^*$ with the trainable policy $\pi_\theta$ and define

$$
\Delta_\theta
=\beta\left[
\log\frac{\pi_\theta(y^+\mid x)}
{\pi_{\mathrm{ref}}(y^+\mid x)}
-
\log\frac{\pi_\theta(y^-\mid x)}
{\pi_{\mathrm{ref}}(y^-\mid x)}
\right].
\tag{A.11.12}
$$

Denote the preferred and rejected answers in each observation by $y^+$ and $y^-$, respectively, and assume both policies assign the observed answers positive probability. Take the expectation over preference data to obtain the negative log likelihood.

$$
\boxed{
L_{\mathrm{DPO}}(\theta)
=-\mathbb E_{(x,y^+,y^-)}
[\log\sigma(\Delta_\theta)].}
\tag{A.11.13}
$$

The autoregressive sequence probability includes all modeled tokens.

$$
\log\pi_\theta(y\mid x)
=\sum_{t=1}^{|y|}
\log\pi_\theta(y_t\mid x,y_{<t}).
\tag{A.11.14}
$$

If $y$ is a complete answer ending in EOS, include EOS in the score. Truncating, masking the final position, or averaging across tokens substitutes a different sequence score. Preference observations also have coverage limits. Suppose there are four answers and only the first is compared with the second and the third with the fourth. Those observations constrain the reward difference within each pair. Adding the same constant to both rewards in one pair preserves the observation probabilities while potentially changing the relative weights of the two pairs.

## A.11.8 Sources

- Williams, [*Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning*](https://doi.org/10.1007/BF00992696), 1992.
- Schulman et al., [*High-Dimensional Continuous Control Using Generalized Advantage Estimation*](https://arxiv.org/abs/1506.02438), 2016.
- Schulman et al., [*Proximal Policy Optimization Algorithms*](https://arxiv.org/abs/1707.06347), 2017.
- Ouyang et al., [*Training Language Models to Follow Instructions with Human Feedback*](https://arxiv.org/abs/2203.02155), 2022.
- Rafailov et al., [*Direct Preference Optimization: Your Language Model Is Secretly a Reward Model*](https://arxiv.org/abs/2305.18290), 2023.
