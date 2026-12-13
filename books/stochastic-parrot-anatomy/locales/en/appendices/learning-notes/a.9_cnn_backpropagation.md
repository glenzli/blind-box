# Appendix A.9 CNNs: Cross-Correlation and Its Backward Pass

A kernel parameter acts at many input positions. Its gradient adds the contributions from every position that uses it. Here we use the usual Conv2D cross-correlation convention, in which the forward pass keeps the kernel in its original order.

## A.9.1 Forward Operator and Output Shape

Start with `groups=1`. Let

$$
X\in\mathbb R^{B\times C_{\mathrm{in}}\times H\times W},
$$

$$
K\in\mathbb R^{C_{\mathrm{out}}\times C_{\mathrm{in}}\times K_h\times K_w},
\qquad
b\in\mathbb R^{C_{\mathrm{out}}}.
$$

The stride, padding, and dilation are $(s_h,s_w)$, $(p_h,p_w)$, and $(d_h,d_w)$, respectively. Stride and dilation are positive integers, padding is nonnegative, and we assume the output dimensions below are positive. Out-of-bounds input values are zero. The forward cross-correlation is

$$
Y_{n,o,i,j}
=b_o+
\sum_{c=0}^{C_{\mathrm{in}}-1}
\sum_{u=0}^{K_h-1}
\sum_{v=0}^{K_w-1}
K_{o,c,u,v}
X_{n,c,\,is_h-p_h+ud_h,\,js_w-p_w+vd_w}.
\tag{A.9.1}
$$

The spatial output dimensions are

$$
H_{\mathrm{out}}
=\left\lfloor
\frac{H+2p_h-d_h(K_h-1)-1}{s_h}
\right\rfloor+1,
$$

$$
W_{\mathrm{out}}
=\left\lfloor
\frac{W+2p_w-d_w(K_w-1)-1}{s_w}
\right\rfloor+1.
\tag{A.9.2}
$$

For asymmetric padding, replace $2p_h,2p_w$ in the output dimensions by the sums of the top and bottom padding and the left and right padding, respectively. In the forward indexing, $p_h,p_w$ are the top and left padding. Use that same position convention in the backward indexing below.

## A.9.2 Three Gradients

Let the scalar loss $L$ be differentiable at the current output $Y$. The upstream gradient

$$
\Delta_{n,o,i,j}
=\frac{\partial L}{\partial Y_{n,o,i,j}}
$$

has the shape of $Y$. If an elementwise activation $A=\phi(Y)$ follows the convolution, obtain $\Delta$ here from $\Delta_Y=\Delta_A\odot\phi'(Y)$ first.

### Bias Gradient

The bias $b_o$ is shared by every example and spatial position, so

$$
\boxed{
\frac{\partial L}{\partial b_o}
=\sum_{n=0}^{B-1}
\sum_{i=0}^{H_{\mathrm{out}}-1}
\sum_{j=0}^{W_{\mathrm{out}}-1}
\Delta_{n,o,i,j}.}
\tag{A.9.3}
$$

### Kernel Gradient

By (A.9.1),

$$
\frac{\partial Y_{n,o,i,j}}
{\partial K_{o,c,u,v}}
=X_{n,c,\,is_h-p_h+ud_h,\,js_w-p_w+vd_w}.
$$

Sum over every position using the same kernel parameter.

$$
\boxed{
\frac{\partial L}{\partial K_{o,c,u,v}}
=\sum_{n,i,j}
\Delta_{n,o,i,j}
X_{n,c,\,is_h-p_h+ud_h,\,js_w-p_w+vd_w}.}
\tag{A.9.4}
$$

The kernel gradient is a sum of correlations between input patches and output errors. Whether the batch contributes a sum or a mean depends on the normalization already present in $\Delta$.

### Input Gradient

Fix the input position $(n,c,r,s)$. It affects only output entries satisfying

$$
r=is_h-p_h+ud_h,
\qquad
s=js_w-p_w+vd_w
$$

Therefore

$$
\boxed{
\frac{\partial L}{\partial X_{n,c,r,s}}
=\sum_{o,i,j,u,v}
\Delta_{n,o,i,j}K_{o,c,u,v}
\mathbf 1\!\left[
\begin{array}{l}
r=is_h-p_h+ud_h,\\
s=js_w-p_w+vd_w
\end{array}
\right].}
\tag{A.9.5}
$$

Equation (A.9.5) handles stride, dilation, and padding. Its index conditions tell you exactly what to keep at the boundaries.

## A.9.3 Flipping the Kernel at Unit Stride

To unpack the common `rot180` expression, take one example, one input and one output channel, and $s_h=s_w=d_h=d_w=1$. Represent the kernel by finite offsets from a reference origin, and set $\Delta$ to zero outside the output region.

$$
Y_{i,j}=\sum_{u,v}X_{i+u,j+v}K_{u,v}.
$$

By (A.9.5),

$$
\frac{\partial L}{\partial X_{a,b}}
=\sum_{u,v}\Delta_{a-u,b-v}K_{u,v}.
\tag{A.9.6}
$$

If mathematical convolution is defined by

$$
(A*B)_{a,b}=\sum_{u,v}A_{a-u,b-v}B_{u,v},
$$

then (A.9.6) is

$$
\nabla_XL=\Delta*K.
$$

If we still write the result using the forward cross-correlation operator $\star$, it is

$$
\nabla_XL
=\Delta\star\operatorname{rot180}(K),
\tag{A.9.7}
$$

and the forward padding determines which part of the full result corresponds to the original input. In array indices, $\operatorname{rot180}(K)_{u,v}=K_{K_h-1-u,K_w-1-v}$. Fix the boundary and offset conventions before using (A.9.7) to avoid a one-position shift.

## A.9.4 Transposed Convolution as the Adjoint

With the kernel fixed, equation (A.9.1) is a linear map $\mathcal C_K:X\mapsto Y-b$ in $X$. Under the Frobenius inner product, the input gradient satisfies

$$
\langle\Delta,\mathcal C_K(X)\rangle_F
=\langle\mathcal C_K^*(\Delta),X\rangle_F,
$$

Hence

$$
\nabla_XL=\mathcal C_K^*(\Delta).
\tag{A.9.8}
$$

To implement transposed convolution, place errors back on grid points at the stride intervals. Then handle the boundaries using the dilation, padding, and original input region. The original input length determines the output shape of the adjoint. On a single spatial axis, if the forward input length is $H$, the remainder in (A.9.2) is

$$
r=H+2p_h-d_h(K_h-1)-1-s_h(H_{\mathrm{out}}-1),\qquad 0\le r<s_h.
$$

Use $r$ as `output_padding` in the corresponding position to restore the transposed result’s length to $H$. For example, take a kernel of length $2$, stride $2$, dilation $1$, and zero padding. Input lengths $4$ and $5$ both give output length $2$, with remainders $0$ and $1$. For original length $5$, the fifth input never contributed to the forward pass. The adjoint gives zero gradient there. The shape can be recovered, but the two outputs do not determine the unused input value.

One single-channel, one-dimensional calculation checks all three gradients. Take $X=(1,2,3)$, $K=(2,-1)$, stride and dilation both $1$, no padding, and bias $b=0$. The forward output is $Y=(0,1)$. With linear loss $L=3Y_0+4Y_1$, we have $\Delta=(3,4)$. Both output positions contribute to the same bias and kernel, so

$$
\nabla_bL=3+4=7,\qquad
\nabla_KL=(3\cdot1+4\cdot2,\ 3\cdot2+4\cdot3)=(11,18).
$$

The middle input affects both outputs. The input gradient is $(6,-3+8,-4)=(6,5,-4)$. Substituting into the adjoint identity gives $\Delta^\mathsf TY=4$ on the left and $(6,5,-4)^\mathsf TX=6+10-12=4$ on the right.

## A.9.5 Multiple Channels, Groups, and Depthwise Convolution

Equations (A.9.3)–(A.9.5) already cover ordinary convolution with multiple input and output channels. With `groups=G`, require $G$ to divide both $C_{\mathrm{in}}$ and $C_{\mathrm{out}}$. Each output channel connects only to the $C_{\mathrm{in}}/G$ input channels in its group. Restrict the sums over $c$ or $o$ to those connections. The kernel shape becomes

$$
C_{\mathrm{out}}\times(C_{\mathrm{in}}/G)\times K_h\times K_w.
$$

Depthwise convolution takes $G=C_{\mathrm{in}}$ and $C_{\mathrm{out}}=m C_{\mathrm{in}}$, with positive integer depth multiplier $m$. Each output channel connects to a single input channel, and each input channel has $m$ output channels in its group.

## A.9.6 Sources

- LeCun et al., [*Gradient-Based Learning Applied to Document Recognition*](https://doi.org/10.1109/5.726791), 1998.
- Dumoulin & Visin, [*A Guide to Convolution Arithmetic for Deep Learning*](https://arxiv.org/abs/1603.07285), 2016.
