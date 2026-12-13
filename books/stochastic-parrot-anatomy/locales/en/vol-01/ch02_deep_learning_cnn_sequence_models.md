# Chapter 2: Deep Learning Foundations: Training, CNNs, and Sequence Models

When a prediction goes wrong, in which direction should the earlier weights move? Backpropagation applies the chain rule to compute the gradient of the loss with respect to each parameter. In a CNN, gradients pass back through convolutional layers. In an RNN, they also pass back through time to earlier states.

<a id="section-2-1"></a>

## 2.1 From Empirical Risk to Trainable Deep Networks

### 2.1.1 From Training Error to Population Risk

Suppose data come from an unknown distribution $P(X,Y)$, the model is $f_\theta$, and the loss is $\ell$. The population and empirical risks are, respectively,

$$
R(\theta)=\mathbb E_{(X,Y)\sim P}
[\ell(f_\theta(X),Y)],
$$

$$
\hat R_D(\theta)=\frac1n\sum_{i=1}^n
\ell(f_\theta(x_i),y_i).
$$

Training directly optimizes empirical risk. Deployment is concerned with population risk or risk under a more specific target distribution. Independent, identically distributed data are a common approximation. Temporal drift, user selection, labeling policies, and feedback loops can all make the training and deployment distributions differ.

The training set updates parameters, the validation set selects hyperparameters and stopping points, and the test set evaluates the result after those choices have been made. Repeatedly consulting test results and changing the model accordingly makes the test set part of selection. Its estimate is then no longer independent in the original sense.

### 2.1.2 Bias, Variance, and Irreducible Noise

Under squared loss, suppose

$$
Y=f^*(X)+\varepsilon,
\qquad
\mathbb E[\varepsilon\mid X]=0,
$$

The test example is independent of the training data $D$. Fix the test input $X=x$ and assume the relevant second moments are finite. Then

$$
\mathbb E_{D,Y\mid X=x}
[(Y-\hat f_D(x))^2]
=\sigma^2(x)
+\bigl(\mathbb E_D\hat f_D(x)-f^*(x)\bigr)^2
+\operatorname{Var}_D(\hat f_D(x)).
$$

Write $\sigma^2(x)=\operatorname{Var}(Y\mid X=x)$. The three terms are label noise at this input, squared bias of the prediction, and prediction variance. When expanding the square, the test noise has conditional mean zero and is independent of the training result, so the cross terms vanish. This identity helps diagnose squared error. Other metrics require their own analysis.

<img src="../../../vol-01/chapter_02/images/bias_variance_tradeoff.png" width="75%" />

### 2.1.3 Regularization and Inductive Bias

Explicit regularization incorporates a preference over parameters into the objective, for example

$$
\min_\theta
\hat R_D(\theta)+\lambda\lVert\theta\rVert_2^2.
$$

An $L_2$ penalty tends to limit weight magnitude, and an $L_1$ penalty can promote sparsity. For plain SGD without momentum, the term $\lambda\lVert\theta\rVert_2^2$ contributes $2\lambda\theta$ to the gradient. Equivalently, it multiplies the old parameters by $1-2\eta\lambda$, where $\eta$ is the step's learning rate. In Adam, the penalty gradient enters the coordinate-wise moment estimates. AdamW separates proportional parameter decay from those estimates.

<img src="../../../vol-01/chapter_02/images/regularization_geometry.png" width="80%" />

Dropout randomly masks intermediate units during training. With inverted dropout, conditional on the current activation $h$, sample a keep mask $m_j\sim\operatorname{Bernoulli}(q)$ with $0<q\le1$ and compute

$$
\tilde h_j=\frac{m_j}{q}h_j,
$$

so that $\mathbb E[\tilde h_j\mid h]=h_j$. Standard inference turns off the mask. If nonlinearities follow, matching the mean activation at this point does not ensure that the full network's output equals the average output of the random subnetworks.

<img src="../../../vol-01/chapter_02/images/dropout_ensemble.png" width="75%" />

Data augmentation, early stopping, parameter sharing, convolutional locality, and architecture itself can also introduce regularization or inductive biases. See the [statistical learning notes](../appendices/learning-notes/a.3_statistical_learning_theory.md) and [regularization notes](../appendices/learning-notes/a.4_regularization.md) for the full derivations.

### 2.1.4 Backpropagation Reuses the Chain Rule

For layer $l$, write

$$
z^{(l)}=W^{(l)}h^{(l-1)}+b^{(l)},
\qquad
h^{(l)}=\sigma_l(z^{(l)}).
$$

For loss $L$, define the column vector of errors by

$$
\delta^{(l)}=\frac{\partial L}{\partial z^{(l)}}.
$$

If backpropagation starts at the output of the final layer $l=L_{\mathrm{net}}$, initialize $\delta^{(L_{\mathrm{net}})}=\nabla_{h^{(L_{\mathrm{net}})}}L\odot\sigma'_{L_{\mathrm{net}}}(z^{(L_{\mathrm{net}})})$. At earlier layers, wherever the activation is differentiable, the chain rule gives

$$
\delta^{(l)}
=\left(W^{(l+1)}\right)^\top
\delta^{(l+1)}
\odot\sigma_l'(z^{(l)}),
$$

and

$$
\frac{\partial L}{\partial W^{(l)}}
=\delta^{(l)}\left(h^{(l-1)}\right)^\top,
\qquad
\frac{\partial L}{\partial b^{(l)}}=\delta^{(l)}.
$$

Backpropagation reuses local derivatives along the computation graph and reads intermediate values saved during the forward pass or recomputed when needed. If a layer influences the loss along several paths, their gradient contributions must be added. The [backpropagation notes](../appendices/learning-notes/a.6_backpropagation.md) give the component-wise derivation.

### 2.1.5 From SGD to Adam

For the empirical risk of a fixed training set,

$$
\widehat R_n(\theta)=\frac1n\sum_{i=1}^n\ell_i(\theta),
$$

let $\mathcal F_{t-1}$ contain the training history before sampling at step $t$. If that step draws a uniform minibatch from the fixed training set independently of the history and forms $g_t$ by averaging the example gradients, then

$$
\mathbb E[g_t\mid\mathcal F_{t-1}]
=\nabla\widehat R_n(\theta_{t-1}).
$$

The step thus estimates the **full gradient of the empirical risk**. In an epoch that shuffles and samples without replacement, the next batch conditional on the earlier draws usually comes only from examples still unused. The same conditional unbiasedness formula does not apply. An unbiased estimate of the population risk gradient can use fresh examples independent of the current parameters, provided taking a gradient commutes with taking the expectation. The SGD update is

$$
\theta_t=\theta_{t-1}-\eta_t g_t.
$$

Momentum averages recent gradients with weights. For $0\le\beta<1$ and initial value $v_0=0$, one form is

$$
v_t=\beta v_{t-1}+(1-\beta)g_t,
\qquad
\theta_t=\theta_{t-1}-\eta_t v_t.
$$

If the optimization trajectory zigzags across a narrow valley, this average can cancel some of the alternating cross-valley components.

<img src="../../../vol-01/chapter_02/images/sgd_vs_momentum.png" width="60%" />

RMSProp accumulates squared gradients coordinate by coordinate and divides updates by their square root. Adam accumulates both gradients and squared gradients, correcting the bias introduced by starting the accumulators at zero. A coordinate with persistently large gradients also has a larger denominator. See the [notes on advanced optimizers](../appendices/learning-notes/a.8_advanced_optimization.md) for the complete updates and [Chapter 4](ch04_pretrained_language_models.md) for an example of AdamW in pretraining.

<img src="../../../appendices/learning-notes/images/rmsprop_vs_sgd.png" width="60%" />

<img src="../../../vol-01/chapter_02/images/optimizer_comparison_all.png" width="60%" />

Conditions for SGD convergence are given in [Optimization Basics](../appendices/learning-notes/a.1_optimization_basics.md).

### 2.1.6 Initialization and Signal Scale

Suppose swapping two hidden units leaves a network's loss unchanged, and their incoming weights, biases, and outgoing weights are initialized with that symmetry. Any deterministic update that respects the symmetry will keep the two units identical. Matching incoming weights alone is insufficient. Outgoing weights or random masks can make their gradients differ. Random initialization can break the symmetry, and it also needs to control the scale of forward activations and backward gradients.

For a ReLU layer with fan-in $n_{in}$, He initialization commonly uses

$$
\operatorname{Var}(W_{ij})\approx\frac{2}{n_{in}};
$$

For nearly linear or $\tanh$ networks, Xavier initialization usually balances the variance using fan-in and fan-out. The constants come from approximations such as independence and zero means. Residual paths, normalization, gating, and very deep networks can change the appropriate scale.

<img src="../../../vol-01/chapter_02/images/weight_initialization.png" width="90%" />

<a id="section-2-2"></a>

## 2.2 CNNs: Building Locality and Translation Structure into a Network

### 2.2.1 Computing a Multichannel Convolution

Deep learning libraries typically implement cross-correlation. In mathematical convolution the kernel is reversed. Given input $X\in\mathbb R^{C_{in}\times H\times W}$ and kernel

$$
K\in\mathbb R^{C_{out}\times C_{in}\times k_h\times k_w},
$$

take the same positive integer stride $s$, positive integer dilation $d$, and nonnegative integer padding $p$ along both axes. With zero-based indexing, one output is

$$
Y_{o,i,j}=b_o+
\sum_{c=0}^{C_{in}-1}
\sum_{u=0}^{k_h-1}
\sum_{v=0}^{k_w-1}
K_{o,c,u,v}
X_{c,is+du-p,js+dv-p},
$$

Out-of-bounds inputs follow the chosen padding rule. If the padded height and width are at least $d(k_h-1)+1$ and $d(k_w-1)+1$, respectively, the output height is

$$
H_{out}
=\left\lfloor
\frac{H+2p-d(k_h-1)-1}{s}
\right\rfloor+1,
$$

For the width, replace $H,k_h$ by $W,k_w$. With one bias per output channel as in the formula, there are $C_{out}(C_{in}k_hk_w+1)$ parameters regardless of the spatial dimensions of the image.

<img src="../../../vol-01/chapter_02/images/cnn_spatial.png" width="90%" />

### 2.2.2 Equivariance, Pooling, and Receptive Fields

On an infinite grid, this convolution with unit stride is equivariant to integer translations. Shifting the input shifts the feature map by the same amount. Away from boundaries, a convolution of stride $s$ still has this property for translations by multiples of $s$, with the corresponding shifts on the output grid. Other shifts change the sampling alignment. Padding and cropping finite images introduce additional boundary differences. Translation invariance at the classification head depends on both feature equivariance and the aggregation rule.

Pooling or a strided convolution can lower spatial resolution. Along one spatial axis, let the kernel size, stride, and dilation at layer $l$ be $k_l,s_l,d_l$, and start with $j_0=r_0=1$ at the input. The spacing $j_l$ in input coordinates between adjacent features and the theoretical receptive-field span $r_l$ satisfy

$$
j_l=j_{l-1}s_l,
\qquad
r_l=r_{l-1}+d_l(k_l-1)j_{l-1}.
$$

The span is the range covered by the connected positions. Dilation or downsampling can leave unreachable locations within it, and the image boundary can cut off some of the real input. In practice, gradients and effects on activation often concentrate in a smaller region, called the effective receptive field.

### 2.2.3 Feature Hierarchies and Residual Paths

Successive convolutional layers compose local patterns. Earlier layers often respond to edges or textures, and later ones can combine them into parts and task-relevant patterns. This is an empirical generalization. Individual channels need not correspond to fixed human concepts.

<img src="../../../vol-01/chapter_02/images/cnn_feature_hierarchy.png" width="90%" />

Write a residual block as

$$
y=x+F(x;\theta).
$$

If both branches have the same dimensions, at a differentiable point $J_y(x)=I+J_F(x)$. In backpropagation, the gradient from $I$ can reach the input directly, and the other contribution passes through $F$. What happens after they are added still depends on $J_F(x)$. For instance, if $J_F(x)=-I$, the two paths cancel exactly.

From LeNet through AlexNet and VGG to ResNet, the main changes included the scale of data and hardware, activation and regularization, network depth, residual structures, and the training recipe. Depthwise convolution, grouped convolution, and channel attention further change computation and interactions across channels. CNNs remain useful in their own right and are widely used in mobile vision, detection, components for image generation, and hybrid vision backbones even after Vision Transformers appeared.

The [notes on CNN backpropagation](../appendices/learning-notes/a.9_cnn_backpropagation.md) give the indices and matrix expansions for gradients through convolutional layers.

<a id="section-2-3"></a>

## 2.3 RNNs: Summarizing History in a Recurrent State

### 2.3.1 State Updates and Parameter Sharing

A basic RNN processes the sequence $(x_1,\ldots,x_T)$ by the recurrence

$$
h_t=\phi(W_{xh}x_t+W_{hh}h_{t-1}+b_h),
$$

$$
o_t=W_{ho}h_t+b_o.
$$

The same parameters are used at every time step. Only $h_t$ and the new input go into the next update. The past influences later steps through $h_t$. Sequence lengths can vary, but each update still waits for the preceding state.

### 2.3.2 BPTT and Products of Jacobians

After unrolling the recurrent graph in time, one can apply backpropagation as usual. Define

$$
J_j:=\frac{\partial h_j}{\partial h_{j-1}}.
$$

Since matrix multiplication is noncommutative, write the Jacobian of a later state with respect to an earlier one in the order of composition:

$$
\frac{\partial h_t}{\partial h_k}
=J_tJ_{t-1}\cdots J_{k+1}.
$$

At differentiable points, each factor is a diagonal matrix of activation derivatives multiplied by $W_{hh}$. If every relevant $J_j$ has operator norm at most the same $\rho<1$, the product's norm is at most $\rho^{t-k}$. A maximum singular value above $1$ at one step only establishes an expanding direction for that step. For example, the diagonal matrices $\operatorname{diag}(2,1/4)$ and $\operatorname{diag}(1/4,2)$ each have largest singular value $2$, yet their product is $(1/2)I$.

<img src="../../../vol-01/chapter_02/images/activation_gradients.png" width="75%" />

Gradient clipping bounds the norm of the gradient sent to the optimizer. Truncated BPTT reduces computational and storage costs and cuts gradient paths beyond the window. Forward recurrent states can still cross the window boundary.

### 2.3.3 Bidirectional and Deep RNNs

A bidirectional RNN computes both the forward state $\overrightarrow h_t$ and the backward state $\overleftarrow h_t$, then combines them. This is useful in encoding tasks where the whole input is known. A strictly causal online generator cannot use that backward state directly because it reads future tokens.

Stacking RNNs increases representational depth. The time axis is still sequential. This limitation motivated shorter paths for information. Early encoder-decoder attention let the decoder read all the encoder states directly. The Transformer then removed recurrence from the backbone.

<a id="section-2-4"></a>

## 2.4 LSTMs, GRUs, and Gated State

### 2.4.1 The LSTM State Equations

An LSTM introduces a cell state $c_t$ and hidden state $h_t$. One common parameterization is

$$
\begin{aligned}
i_t&=\sigma(W_ix_t+U_ih_{t-1}+b_i),\\
f_t&=\sigma(W_fx_t+U_fh_{t-1}+b_f),\\
o_t&=\sigma(W_ox_t+U_oh_{t-1}+b_o),\\
g_t&=\tanh(W_gx_t+U_gh_{t-1}+b_g),\\
c_t&=f_t\odot c_{t-1}+i_t\odot g_t,\\
h_t&=o_t\odot\tanh(c_t).
\end{aligned}
$$

With $h_{t-1}$ fixed, the Jacobian of $c_t$ with respect to $c_{t-1}$ along the direct path is $\operatorname{diag}(f_t)$. Over several steps along that path, a coordinate is scaled by the product of its forget gate values. If the value is fixed at $0.99$ each step, only about $4.3\times10^{-5}$ remains after $1000$ steps. The full recurrence also has gradient paths through $h_{t-1}$ and the gates.

<img src="../../../vol-01/chapter_02/images/lstm_forget_gate_retention.svg" width="80%" />

### 2.4.2 The GRU's More Compact Gating

A GRU combines some states and gates. One convention is

$$
\begin{aligned}
z_t&=\sigma(W_zx_t+U_zh_{t-1}),\\
r_t&=\sigma(W_rx_t+U_rh_{t-1}),\\
\tilde h_t&=\tanh(W_hx_t+U_h(r_t\odot h_{t-1})),\\
h_t&=(1-z_t)\odot h_{t-1}+z_t\odot\tilde h_t.
\end{aligned}
$$

Some implementations use $z_t$ to retain the old state. Others place multiplication by the reset gate after the recurrent matrix multiplication. The latter change generally changes the function because coordinate-wise scaling and a general matrix multiplication do not commute. With the same input and hidden widths, the three sets of gated transformations in a standard GRU use fewer parameters than the four in the LSTM above. Actual performance depends on the task, scale, and training conditions.

### 2.4.3 The Seq2Seq Bottleneck and the Move to Attention

Early sequence-to-sequence models compressed the entire input into one final state and then decoded the output from it. This fixed-dimensional bottleneck can be too small to retain all relevant information in a long sequence. Attention instead computes weights over the encoder states $(h_1,\ldots,h_T)$ at each decoding step:

$$
\alpha_{t,s}
=\frac{\exp e(q_t,h_s)}
{\sum_{u=1}^{T}\exp e(q_t,h_u)},
\qquad
c_t=\sum_{s=1}^{T}\alpha_{t,s}h_s.
$$

## 2.5 From Local and Recurrent Computation to Attention

A CNN combines information over fixed neighborhoods. An RNN carries forward the preceding state. Chapter 3 takes the weighted reading operation from the translation example and places the queries and the positions they can read in the same sequence. See the [volume sources](SOURCE_NOTES.md) for classic studies.
