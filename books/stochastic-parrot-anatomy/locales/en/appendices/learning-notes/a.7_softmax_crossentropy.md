# Appendix A.7 Softmax, Cross-Entropy, and Numerical Stability

Two equal logits should give probabilities of one half each. When both are large, exponentiating first can overflow, and adding a small correction only to subtract the large term again can lose the whole loss to rounding. This example motivates the stable calculation. We then derive the cross-entropy gradient and distinguish the masks used for training loss and for attention.

## A.7.1 Definitions, Shift Invariance, and Log-Sum-Exp

For an integer $K\ge2$ and $K$ class logits $z\in\mathbb R^K$, define

$$
\operatorname{LSE}(z)=\log\sum_{j=1}^Ke^{z_j},
$$

$$
p_i=\operatorname{softmax}(z)_i
=\exp(z_i-\operatorname{LSE}(z)).
\tag{A.7.1}
$$

Then $p_i>0$ and $\sum_ip_i=1$. For any constant $c$,

$$
\operatorname{softmax}(z+c\mathbf 1)
=\operatorname{softmax}(z).
\tag{A.7.2}
$$

A logit’s absolute origin is thus unidentifiable. Differences determine the probability ratios.

$$
\log\frac{p_i}{p_j}=z_i-z_j.
\tag{A.7.3}
$$

For a target $y\in\mathbb R^K$ satisfying $y_i\ge0$ and $\sum_i y_i=1$, the cross-entropy is

$$
\ell(z,y)=-\sum_i y_i\log p_i
=\operatorname{LSE}(z)-y^\mathsf Tz.
\tag{A.7.4}
$$

For a one-hot target of class $c$, $\ell=\operatorname{LSE}(z)-z_c=-\log p_c$, the negative log likelihood of the classification model. Soft labels and label smoothing still use (A.7.4). Their loss uses the whole target vector and need not equal a single $-\log p_c$.

## A.7.2 Gradient, Jacobian, and Hessian

By (A.7.1),

$$
\frac{\partial p_i}{\partial z_j}
=p_i(\mathbf 1\{i=j\}-p_j).
\tag{A.7.5}
$$

In matrix form,

$$
J_{\mathrm{softmax}}(z)
=\operatorname{diag}(p)-pp^\mathsf T.
\tag{A.7.6}
$$

Since $\nabla_z\operatorname{LSE}(z)=p$, equation (A.7.4) directly yields

$$
\boxed{\nabla_z\ell=p-y.}
\tag{A.7.7}
$$

This fused expression bypasses computing $\partial\ell/\partial p_i=-y_i/p_i$ and multiplying it by the Jacobian. It also avoids taking logarithms of probabilities that have underflowed to zero.

The Hessian is

$$
\nabla_z^2\ell
=\operatorname{diag}(p)-pp^\mathsf T.
\tag{A.7.8}
$$

For any $v\in\mathbb R^K$,

$$
v^\mathsf T\nabla_z^2\ell\,v
=\sum_i p_iv_i^2-\left(\sum_i p_iv_i\right)^2
=\operatorname{Var}_{i\sim p}(v_i)\ge0.
$$

Cross-entropy is therefore convex in the logits. By (A.7.2), $\mathbf 1$ is a null direction of the Hessian. When all $p_i>0$, its nullspace is exactly $\operatorname{span}\{\mathbf 1\}$. Convexity in the parameters of a deep network that produces the logits is a separate question.

## A.7.3 Batches, Token Masks, and Normalization

A language model typically has

$$
Z\in\mathbb R^{B\times T\times K},
\qquad
Y\in\mathbb R^{B\times T\times K},
$$

and a loss mask $M\in\{0,1\}^{B\times T}$. Let the set of valid positions be $\mathcal I=\{(b,t):M_{bt}=1\}$, and suppose

$$
N_{\mathrm{eff}}=|\mathcal I|>0.
$$

At each valid position, $P_{bt,:}=\operatorname{softmax}(Z_{bt,:})$, and $Y_{bt,:}$ is a probability vector over the classes. The loss averaged over valid tokens is

$$
L=-\frac1{N_{\mathrm{eff}}}
\sum_{(b,t)\in\mathcal I}
\sum_{k=1}^KY_{btk}\log P_{btk}.
\tag{A.7.9}
$$

By (A.7.7),

$$
\frac{\partial L}{\partial Z_{btk}}
=\begin{cases}
(P_{btk}-Y_{btk})/N_{\mathrm{eff}},&(b,t)\in\mathcal I,\\
0,&(b,t)\notin\mathcal I.
\end{cases}
\tag{A.7.10}
$$

Averaging across valid tokens gives more weight to sequences with more valid tokens. Averaging first within each nonempty sequence and then equally across sequences changes those relative weights. State whether padding, prompt tokens, and answer tokens enter $M$. You can skip ignored positions before taking logs or reading their labels. If a batch has no valid tokens, the mean in (A.7.9) is undefined and the training loop must handle that case explicitly.

## A.7.4 A Numerically Stable Implementation

Computing $e^{z_i}$ directly can overflow. Take

$$
c=\max_i z_i,
$$

The identity

$$
\operatorname{LSE}(z)
=c+\log\sum_i e^{z_i-c}
\tag{A.7.11}
$$

makes the largest argument to the exponential $0$, and every other argument at most $0$. A stable one-hot loss evaluates

$$
\ell(z,c_{\mathrm{target}})
=\log\sum_i e^{z_i-c}-(z_{c_{\mathrm{target}}}-c).
\tag{A.7.12}
$$

At least one maximum contributes $e^0=1$. Keeping the shifted target score in the log domain avoids an infinite loss when the target probability underflows. Keep the subtraction in the shifted coordinates, too. For two equal floating-point logits of $10^{20}$, the loss should be $\log 2$. If you first add $\log 2$ to $10^{20}$, rounding can erase the small term, and subtracting $10^{20}$ at the end gives zero. For soft labels, replace the last term in (A.7.12) with the weighted shifted logits $-\sum_i y_i(z_i-c)$. Low-precision implementations also need to choose an accumulation precision.

## A.7.5 The Domain of Masked Softmax

A training loss mask selects positions for averaging. In attention, a mask applied to one row of finite scores $s\in\mathbb R^n$ selects a nonempty visible set $\mathcal V\subseteq\{1,\ldots,n\}$ before normalization. Set

$$
m=\max_{j\in\mathcal V}s_j,
$$

$$
a_j=
\begin{cases}
\dfrac{e^{s_j-m}}
{\sum_{r\in\mathcal V}e^{s_r-m}},&j\in\mathcal V,\\[8pt]
0,&j\notin\mathcal V.
\end{cases}
\tag{A.7.13}
$$

When $\mathcal V=\varnothing$, neither the maximum nor the normalization denominator is defined. Feeding a row of $-\infty$ directly to softmax often produces `NaN`. The implementation must let every valid query see at least one key or specify separate semantics for a fully masked row.

Zeroing some probabilities after softmax without renormalization differs from (A.7.13). A large finite negative number in place of $-\infty$ can only approximate zero probability in a given floating-point format. Use an explicit mask for exact visibility semantics.

See [Appendix A.10](a.10_transformer_math.md) for backpropagation through masked softmax in attention.

## A.7.6 Sources

- Blanchard, Higham & Higham, [*Accurately Computing the Log-Sum-Exp and Softmax Functions*](https://doi.org/10.1093/imanum/draa038), 2021.
- Bridle, [*Probabilistic Interpretation of Feedforward Classification Network Outputs, with Relationships to Statistical Pattern Recognition*](https://doi.org/10.1007/978-3-642-76153-9_28), 1990.
