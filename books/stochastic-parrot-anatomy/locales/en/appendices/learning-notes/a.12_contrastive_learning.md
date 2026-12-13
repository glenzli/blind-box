# Appendix A.12 Contrastive Learning, InfoNCE, and Mutual Information

Two captions in the same batch may describe an image equally well, while training often labels only the original caption as a positive. That choice defines which kind of match the model learns. This appendix derives the in-batch classification gradients and identifies the conditions on negative sampling that allow the loss to bound mutual information from below.

## A.12.1 Paired Batches and Similarity

Let $(x_i,y_i)_{i=1}^B$ be independent, identically distributed pairs, with $B\ge 2$. The two encoders output nonzero vectors of the same dimension. Write the normalized vectors as

$$
u_i=\frac{f_\theta(x_i)}{\|f_\theta(x_i)\|},
\qquad
v_i=\frac{g_\phi(y_i)}{\|g_\phi(y_i)\|}.
\tag{A.12.1}
$$

Choose a temperature $\tau>0$ and define

$$
s_{ij}=\frac{u_i^\mathsf Tv_j}{\tau}.
\tag{A.12.2}
$$

The dot product $u_i^\mathsf Tv_j$ is cosine similarity and lies in $[-1,1]$. Without normalization, both the vector norms and the temperature affect the scale of the logits.

## A.12.2 One-Way and Bidirectional InfoNCE

To retrieve $y$ from $x$, use a row softmax.

$$
p_{ij}^{x\to y}
=\frac{e^{s_{ij}}}{\sum_{k=1}^Be^{s_{ik}}}.
$$

The one-way loss is

$$
L_{x\to y}
=-\frac1B\sum_{i=1}^B
\log p_{ii}^{x\to y}.
\tag{A.12.3}
$$

The reverse direction uses the column softmax.

$$
L_{y\to x}
=-\frac1B\sum_{j=1}^B
\log
\frac{e^{s_{jj}}}{\sum_{i=1}^Be^{s_{ij}}}.
\tag{A.12.4}
$$

CLIP uses a symmetric form that averages the two.

$$
L_{\mathrm{sym}}
=\frac12(L_{x\to y}+L_{y\to x}).
\tag{A.12.5}
$$

When computing negative log probabilities, log-sum-exp gives the log denominator directly. If distributed training gathers representations from multiple devices as candidates, check which examples actually enter the denominator and whether gradients reach the encoders that produced them. Two implementations can report the same loss with different gradient paths.

## A.12.3 Gradients of Logits and Representations

In row $i$ of (A.12.3), the positive score contributes $-\mathbf 1\{i=j\}$, and the derivative of the log denominator contributes $p_{ij}^{x\to y}$. The average across rows then gives

$$
\boxed{
\frac{\partial L_{x\to y}}{\partial s_{ij}}
=\frac1B(p_{ij}^{x\to y}-\mathbf 1\{i=j\}).}
\tag{A.12.6}
$$

Since $s_{ij}=u_i^\mathsf Tv_j/\tau$,

$$
\boxed{
\nabla_{u_i}L_{x\to y}
=\frac1{B\tau}
\left(\sum_jp_{ij}^{x\to y}v_j-v_i\right).}
\tag{A.12.7}
$$

With candidate vectors held fixed, the negative gradient for $u_i$ points toward the positive vector minus the weighted mean of the candidates. Higher-scoring candidates have greater weight. The candidate $v_j$ receives gradients from all query rows. A bidirectional loss adds the contributions from the column direction as well.

For an unnormalized representation $h\ne0$ and $u=h/\|h\|$,

$$
\frac{\partial u}{\partial h}
=\frac1{\|h\|}(I-uu^\mathsf T),
\tag{A.12.8}
$$

The gradient back to $h$ is therefore in the tangent space of the sphere and is orthogonal to $u$. If the implementation adds $\epsilon$ to avoid a zero norm, derive the exact Jacobian from the actual normalization formula.

Decreasing $\tau$ magnifies both the logits and the leading factor $1/\tau$. It also concentrates more weight on high-similarity candidates, which can change both gradient direction and magnitude.

## A.12.4 The Statistical Meaning of Negatives

Fix $x_i$ in one row. The other paired values $y_j$ have marginal distribution $p_Y$ and are mutually independent and independent of $x_i$. Revisit those sampling conditions if candidates are selected by category, if multiple views of one original example appear in a batch, or if examples are drawn from a queue with a different distribution. If the queue caches the outputs of an earlier encoder, the candidate representations also come from a different computation.

An independently drawn $y_j$ can happen to match $x_i$. This is an unlabeled match, and its sampling still satisfies the marginal assumption. A system that needs all matches should be evaluated separately on cases with several correct captions.

## A.12.5 The InfoNCE Lower Bound on Mutual Information

**Theorem A.12.1 (InfoNCE bound).** Let $X,Y$ take values in standard Borel spaces, such as discrete text spaces or Euclidean vector spaces, and assume $I(X;Y)<\infty$. Choose an integer $N\ge2$. Let $I$ be uniform on $\{1,\ldots,N\}$ and independent of $X\sim p_X$. Conditional on $(X,I)$, let

$$
Y_I\sim p_{Y\mid X}(\cdot\mid X),
$$

Draw the remaining $Y_j$ from $p_Y$, mutually independently and independently of $Y_I$. For any finite, strictly positive measurable score function $f$, define the classification probabilities and population expected loss by

$$
q_f(i\mid x,y_{1:N})
=\frac{f(x,y_i)}{\sum_{j=1}^Nf(x,y_j)},
$$

$$
L_N(f)
=\mathbb E[-\log q_f(I\mid X,Y_{1:N})].
\tag{A.12.9}
$$

If $L_N(f)<\infty$, then

$$
\boxed{
I(X;Y)\ge\log N-L_N(f).}
\tag{A.12.10}
$$

**Proof.** Write $Z=(X,Y_{1:N})$ and denote the distribution just constructed by $P_{I,Z}$. Take a fully independent reference distribution $Q_{I,Z}$ under which $I$ is still uniform, $X\sim p_X$, and all $Y_j$ are drawn independently from $p_Y$ and independently of $(I,X)$. At fixed $I=i$, the only difference between $P_{Z\mid I=i}$ and $Q_Z$ is that $(X,Y_i)$ has the joint distribution under the former and the product of the marginals under the latter. Hence

$$
D_{\mathrm{KL}}(P_{Z\mid I=i}\|Q_Z)=I(X;Y).
$$

Since $P_I=Q_I$, the conditional KL decomposition gives

$$
D_{\mathrm{KL}}(P_{I,Z}\|Q_{I,Z})=I(X;Y).
\tag{A.12.11}
$$

Now decompose the same KL by conditioning on $Z$ first. Under the reference, $Q_{I\mid Z}=Q_I$ remains uniform, so

$$
\begin{aligned}
D_{\mathrm{KL}}(P_{I,Z}\|Q_{I,Z})
&=D_{\mathrm{KL}}(P_Z\|Q_Z)
+\mathbb E_{P_Z}
D_{\mathrm{KL}}(P_{I\mid Z}\|Q_I)\\
&=D_{\mathrm{KL}}(P_Z\|Q_Z)+I_P(I;Z)\\
&\ge I_P(I;Z).
\end{aligned}
\tag{A.12.12}
$$

It follows that $I_P(I;Z)\le I(X;Y)$. In index classification the cross-entropy decomposes as

$$
L_N(f)
=H_P(I\mid Z)
+\mathbb E_{P_Z}
D_{\mathrm{KL}}(P_{I\mid Z}\|q_f(\cdot\mid Z))
\ge H_P(I\mid Z).
\tag{A.12.13}
$$

Since $I$ is uniform, $H(I)=\log N$, and therefore

$$
\log N-L_N(f)
\le\log N-H_P(I\mid Z)
=I_P(I;Z).
$$

This gives the lower bound. Combining the two KL decompositions also shows where the bound can lose information.

$$
I(X;Y)-(\log N-L_N(f))
=D_{\mathrm{KL}}(P_Z\Vert Q_Z)
+\mathbb E_{P_Z}D_{\mathrm{KL}}(P_{I\mid Z}\Vert q_f(\cdot\mid Z)).
$$

Bayes’ rule gives the index posterior by normalizing density ratio weights $dP_{Y\mid X=x}/dP_Y(y_i)$. A candidate with density ratio zero has posterior probability zero. If scores must be strictly positive, add the same positive number to each density ratio and then normalize, letting that number tend to zero. Even using the optimal posterior can leave the first term above. $\square$

For example, let $X=Y$ take the values $0,1$ with equal probability, and use one independent negative ($N=2$). Half the time both candidates are identical and the best classifier assigns probability one half to each. In the other half it can identify the positive with certainty. As the scores approach the Bayes posterior, the expected loss approaches $\tfrac12\log 2$ and the lower bound also approaches $\tfrac12\log 2$. The actual mutual information is $\log 2$.

If instead $P(X=1)=\tfrac14$, the true mutual information is the binary entropy $H(X)<\log 2$. On a batch with two different candidates the classification loss can still be made close to zero. A single-batch estimate $\log 2-L$ can therefore exceed the true mutual information. The theorem compares population expectations, and at fixed $N$ the lower bound is at most $\log N$.

## A.12.6 Sources

- van den Oord, Li & Vinyals, [*Representation Learning with Contrastive Predictive Coding*](https://arxiv.org/abs/1807.03748), 2018.
- Poole et al., [*On Variational Bounds of Mutual Information*](https://proceedings.mlr.press/v97/poole19a.html), 2019.
- Radford et al., [*Learning Transferable Visual Models From Natural Language Supervision*](https://proceedings.mlr.press/v139/radford21a.html), ICML 2021.
