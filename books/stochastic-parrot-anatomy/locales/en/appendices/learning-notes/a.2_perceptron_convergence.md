# Appendix A.2 The Perceptron Convergence Theorem

In [Volume I, Section 1.2](../../vol-01/ch01_early_ai_perceptron_connectionism.md#user-content-section-1-2), each update moves the weights a little in the direction of a successful separator. With a uniform positive lower bound on this progress and an upper bound on the growth of the weight norm, we can bound the total number of updates.

## A.2.1 Setup and Update Convention

Let the training set be

$$
D=\{(x_i,y_i)\}_{i=1}^N,\qquad N\ge1,
\qquad x_i\in\mathbb R^d,
\quad y_i\in\{-1,+1\}.
$$

If the model has a bias $b$, use augmented vectors

$$
\widetilde x_i=(x_i,1),
\qquad
\widetilde w=(w,b).
$$

Below we still write the augmented vectors as $x_i,w$. Compute $R$ and $\gamma$ in the same augmented Euclidean space.

The perceptron starts at $w_0=0$. Whenever an example $(x_i,y_i)$ is presented and

$$
y_iw_t^\mathsf Tx_i\le0,
\tag{A.2.1}
$$

apply the update

$$
w_{t+1}=w_t+\eta y_ix_i,
\qquad \eta>0.
\tag{A.2.2}
$$

Condition (A.2.1) triggers an update on a point on the decision boundary, even if the tie-breaking class already agrees with the label. Below, $k$ counts updates.

## A.2.2 Novikoff’s Mistake Bound

**Theorem A.2.1 (Perceptron mistake bound).** Suppose a unit vector $u$ and constants $\gamma>0$ and $R<\infty$ satisfy the following for all training examples.

$$
y_i u^\mathsf Tx_i\ge\gamma,
\qquad
\|x_i\|\le R.
\tag{A.2.3}
$$

Then, in any presentation order, the total number $k$ of updates under (A.2.1)–(A.2.2) satisfies

$$
k\le\left(\frac R\gamma\right)^2.
\tag{A.2.4}
$$

In particular, if the algorithm repeatedly scans the full finite training set and stops when a pass makes no updates, it will find parameters that classify all training examples correctly after finitely many updates.

**Proof.** Denote the example that triggers update $r$ by $(x^{(r)},y^{(r)})$ and the parameter after the update by $w_r$. By (A.2.3),

$$
\begin{aligned}
u^\mathsf Tw_r
&=u^\mathsf Tw_{r-1}+\eta y^{(r)}u^\mathsf Tx^{(r)}\\
&\ge u^\mathsf Tw_{r-1}+\eta\gamma.
\end{aligned}
$$

Induction from $w_0=0$ gives

$$
u^\mathsf Tw_k\ge k\eta\gamma.
\tag{A.2.5}
$$

The trigger condition for an update implies $y^{(r)}w_{r-1}^\mathsf Tx^{(r)}\le0$, so

$$
\begin{aligned}
\|w_r\|^2
&=\|w_{r-1}+\eta y^{(r)}x^{(r)}\|^2\\
&=\|w_{r-1}\|^2
+2\eta y^{(r)}w_{r-1}^\mathsf Tx^{(r)}
+\eta^2\|x^{(r)}\|^2\\
&\le\|w_{r-1}\|^2+\eta^2R^2.
\end{aligned}
$$

Therefore

$$
\|w_k\|^2\le k\eta^2R^2.
\tag{A.2.6}
$$

By Cauchy–Schwarz, $\|u\|=1$, and (A.2.5)–(A.2.6), when $k>0$,

$$
k^2\eta^2\gamma^2
\le(u^\mathsf Tw_k)^2
\le\|w_k\|^2
\le k\eta^2R^2.
$$

Canceling $k\eta^2$ gives (A.2.4). The bound also holds for $k=0$. If every full pass made at least one update, infinitely many passes would produce infinitely many updates, contradicting the bound. Thus a full pass eventually makes no updates, at which point all examples have strictly correct signs. $\square$

<img src="../../../../appendices/learning-notes/images/margin_gamma_comparison.png" width="100%" />

## A.2.3 What the Bound Says

1. **It is a worst-case bound independent of the order.** The order can affect the actual update count and the final separating hyperplane. Bound (A.2.4) holds for all orders.
2. **The relative margin governs the bound.** Scaling all $x_i$ by a common positive factor in the space the algorithm uses scales $R$ and $\gamma$ together. Scaling the original features with the last augmented coordinate held at $1$ is nonuniform scaling and can change the ratio.
3. **The bound counts updates.** The sample count $N$ does not appear explicitly, although adding examples can shrink the achievable margin.
4. **The theorem guarantees a separator of the training set.** Selecting a maximum-margin solution is the objective of a different optimization problem, the SVM.

<img src="../../../../appendices/learning-notes/images/convergence_speed_gamma.png" width="100%" />

## A.2.4 A Counterexample Without the Assumptions

Take the following two one-dimensional examples.

$$
(x_1,y_1)=(1,+1),
\qquad
(x_2,y_2)=(1,-1).
$$

The same input has opposite labels, so a positive margin is impossible. Set $\eta=1$ and present the examples repeatedly in order. Starting from $w=0$, the first example changes $w$ to $1$ and the second takes it back to $0$. The cycle repeats.

For a finite, strictly linearly separable dataset, normalize a separating vector. The minimum of the finitely many positive values $y_i u^\mathsf Tx_i$ supplies $\gamma>0$. For an infinite data stream, pointwise positivity need not supply a uniform positive margin.

## A.2.5 Sources

- Novikoff, [*On Convergence Proofs for Perceptrons*](https://cs.uwaterloo.ca/~y328yu/classics/novikoff.pdf), 1962.
- Rosenblatt, [*The Perceptron: A Probabilistic Model for Information Storage and Organization in the Brain*](https://doi.org/10.1037/h0042519), 1958.
