# Appendix A.6 Backpropagation: Differentials, Shapes, and Batch Formulas

An affine layer for a single example can be written as a matrix times a column vector. To handle a batch, we can put the examples in the rows of a matrix. Backpropagation has to follow the same shape convention as the forward pass. See [A.9](a.9_cnn_backpropagation.md) and [A.10](a.10_transformer_math.md) for backpropagation through convolution and attention, respectively.

## A.6.1 Derivative Conventions and Reverse Mode

Write $L$ for a scalar loss. For a vector $x\in\mathbb R^n$, the gradient $\nabla_xL\in\mathbb R^n$ is a column vector satisfying

$$
dL=(\nabla_xL)^\mathsf Tdx.
\tag{A.6.1}
$$

If $z=f(x)$, use the Jacobian convention

$$
J_f(x)=\frac{\partial z}{\partial x}
\in\mathbb R^{\dim z\times\dim x},
$$

If the loss depends on $x$ only through $z$ and the functions are differentiable at the relevant points, the chain rule gives

$$
\nabla_xL=J_f(x)^\mathsf T\nabla_zL.
\tag{A.6.2}
$$

An implementation can compute the action of the transposed Jacobian on the upstream gradient directly. When a node feeds several successors, add the contributions of the branches to the loss differential. For example, the local gradients of $z=uv$ with respect to its two inputs are $v,u$. If a single parameter $w$ feeds both edges, so $u=v=w$, the gradient back to $w$ is $w+w=2w$. Shared weights used at multiple positions follow the same rule.

<img src="../../../../appendices/learning-notes/images/backprop_node.png" width="60%" />

## A.6.2 A Single-Example Affine Layer

Take

$$
x\in\mathbb R^{d_{\mathrm{in}}},
\quad
W\in\mathbb R^{d_{\mathrm{out}}\times d_{\mathrm{in}}},
\quad
b,z\in\mathbb R^{d_{\mathrm{out}}},
$$

and set

$$
z=Wx+b.
$$

Let the upstream gradient be $\delta=\nabla_zL\in\mathbb R^{d_{\mathrm{out}}}$. The differential is

$$
dz=(dW)x+W(dx)+db.
$$

Substituting into $dL=\delta^\mathsf Tdz$ gives

$$
dL
=\delta^\mathsf T(dW)x
+\delta^\mathsf TW(dx)
+\delta^\mathsf Tdb.
$$

Use the trace identity $\delta^\mathsf T(dW)x=\operatorname{tr}((\delta x^\mathsf T)^\mathsf TdW)$ and read the three gradients off term by term.

$$
\boxed{
\nabla_WL=\delta x^\mathsf T,
\qquad
\nabla_bL=\delta,
\qquad
\nabla_xL=W^\mathsf T\delta.}
\tag{A.6.3}
$$

Their shapes are $d_{\mathrm{out}}\times d_{\mathrm{in}}$, $d_{\mathrm{out}}$, and $d_{\mathrm{in}}$, respectively. If $W$ is square, omitting the transpose can pass a shape check. For example, take

$$
W=\begin{pmatrix}1&2\\0&1\end{pmatrix},
\qquad \delta=\begin{pmatrix}1\\0\end{pmatrix}.
$$

The loss depends only on the first entry of $z$. The input gradient should be the first row written as the column $(1,2)^\mathsf T$. Computing $W\delta$ gives $(1,0)^\mathsf T$.

## A.6.3 Batch Formulas with Examples in Rows

As in the Transformer chapter in Volume I, place batch or token positions on the row axis. Let

$$
X\in\mathbb R^{B\times d_{\mathrm{in}}},
\qquad
Z=XW^\mathsf T+\mathbf 1_Bb^\mathsf T
\in\mathbb R^{B\times d_{\mathrm{out}}}.
\tag{A.6.4}
$$

Let $G_Z=\partial L/\partial Z$ have the shape of $Z$. Under the Frobenius inner product $\langle A,B\rangle_F=\operatorname{tr}(A^\mathsf TB)$, we have

$$
dL=\langle G_Z,dZ\rangle_F.
$$

Expanding $dZ=(dX)W^\mathsf T+X(dW)^\mathsf T+\mathbf 1_B(db)^\mathsf T$ gives

$$
\boxed{
G_X=G_ZW,
\qquad
G_W=G_Z^\mathsf TX,
\qquad
G_b=G_Z^\mathsf T\mathbf 1_B.}
\tag{A.6.5}
$$

The shapes are as follows.

| Quantity | Shape |
| --- | --- |
| $X,G_X$ | $B\times d_{\mathrm{in}}$ |
| $Z,G_Z$ | $B\times d_{\mathrm{out}}$ |
| $W,G_W$ | $d_{\mathrm{out}}\times d_{\mathrm{in}}$ |
| $b,G_b$ | $d_{\mathrm{out}}$ |

The gradient $G_b$ sums over the batch rows because they share the same bias. When $L$ is the batch **mean**, $G_Z$ already contains the factor $1/B$. An additional division by $B$ would apply the averaging twice.

## A.6.4 Elementwise Activations and Layer Recurrences

Suppose

$$
A^{(0)}=X,
$$

$$
Z^{(\ell)}
=A^{(\ell-1)}(W^{(\ell)})^\mathsf T
+\mathbf 1_B(b^{(\ell)})^\mathsf T,
\qquad
A^{(\ell)}=\sigma_\ell(Z^{(\ell)}),
\tag{A.6.6}
$$

where the activation acts elementwise. Given $G_{A^{(\ell)}}$, the backward pass through the activation is

$$
G_{Z^{(\ell)}}
=G_{A^{(\ell)}}\odot
\sigma_\ell'(Z^{(\ell)}).
\tag{A.6.7}
$$

Then (A.6.5) gives

$$
G_{W^{(\ell)}}
=(G_{Z^{(\ell)}})^\mathsf TA^{(\ell-1)},
$$

$$
G_{b^{(\ell)}}
=(G_{Z^{(\ell)}})^\mathsf T\mathbf 1_B,
$$

$$
G_{A^{(\ell-1)}}
=G_{Z^{(\ell)}}W^{(\ell)}.
\tag{A.6.8}
$$

If layer $\ell-1$ also affects later nodes directly through a residual branch, (A.6.8) gives one path’s contribution. Add the gradient from the residual branch.

For ReLU, $\sigma'(z)=1$ at $z>0$ and $0$ at $z<0$. The function is nondifferentiable at $z=0$, where the convex subdifferential is the interval $[0,1]$. Software must choose a backward-pass convention there, commonly $0$. Any choice in the interval is a subgradient at the kink.

<img src="../../../../appendices/learning-notes/images/backprop_gates.png" width="100%" alt="Local backward-pass formulas for scalar addition, multiplication, and ReLU nodes" />

The scalar nodes in the figure express local vector–Jacobian products. Add the contributions when one variable affects the loss along several branches.

## A.6.5 Saving, Recomputing, and Stopping Gradients

The backward formulas depend on forward values such as $X,Z$ or $A$. The training system can save them or recompute them during the backward pass through gradient checkpointing, provided the required forward state is reproduced. For example, if a segment uses dropout, recomputation needs the same mask. Otherwise the gradients for this loss would come from a different random computation path.

The computational graph and implementation also need conventions for the following.

- The forward value of `detach` or stop-gradient is unchanged. Its custom automatic differentiation rule sets the gradient through that edge to zero.
- In-place updates can overwrite a forward value needed in the backward pass.
- Mixed precision, quantization, and nondeterministic kernels can cause numerical gradients to differ from exact real-valued results.
- In the backward pass, sum gradients for a broadcast parameter along the axes over which it was broadcast.

The finite difference

$$
\frac{L(\theta+he_j)-L(\theta-he_j)}{2h}
$$

can check gradients in a small model. Large $h$ incurs truncation error, while very small steps can suffer floating-point cancellation. Near a ReLU kink, an ordinary centered difference need not stably match the subgradient convention of the software.

## A.6.6 Sources

- Linnainmaa, [*The Representation of the Cumulative Rounding Error of an Algorithm as a Taylor Expansion of the Local Rounding Errors*](https://doi.org/10.1093/comjnl/19.2.171), 1976. An early systematic formulation of reverse-mode automatic differentiation.
- Rumelhart, Hinton & Williams, [*Learning Representations by Back-Propagating Errors*](https://doi.org/10.1038/323533a0), 1986.
