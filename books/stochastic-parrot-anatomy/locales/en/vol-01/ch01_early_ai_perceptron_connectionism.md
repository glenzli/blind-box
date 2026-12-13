# Chapter 1: AI Paradigms, Perceptrons, and Early Connectionism

To recognize a handwritten postal code, a model can first identify digits from the pixels, and a program can use the length requirement to discard invalid results. The perceptron addresses the first step. How should it adjust its weights when it sees a misclassified example or one that lies exactly on the decision boundary?

<a id="section-1-1"></a>

## 1.1 Three Complementary Ways to Model a Problem

### 1.1.1 Rules, Search, and Symbolic Structure

Symbolic methods specify objects, relations, and transformation rules explicitly. Let the state space be $S$, the action set be $A$, and the transition function be

$$
T:S\times A\to S,
$$

Planning then consists of finding an action sequence $(a_1,\ldots,a_k)$ that takes the initial state into the goal set while satisfying the constraints. Logical reasoning, theorem proving, constraint solving, graph search, and program execution are all part of this broad approach.

A plan can be checked one step at a time against the transition rules and constraints. If an observation is incorrect, for example if a system misidentifies an obstacle, the proof of reachability applies only to the mistaken input.

### 1.1.2 Statistical Learning

Statistical learning starts with a hypothesis class $\{f_\theta\}$ and uses examples

$$
D=\{(x_i,y_i)\}_{i=1}^n,\qquad n\ge 1,
$$

to choose parameters. The usual empirical risk objective is

$$
\hat R(\theta)
=\frac1n\sum_{i=1}^n
\ell(f_\theta(x_i),y_i).
$$

Training error describes a finite sample. What we usually care about is the risk under the unknown data distribution

$$
R(\theta)=\mathbb E_{(X,Y)\sim P}[\ell(f_\theta(X),Y)].
$$

Going from $\hat R$ to $R$ requires sampling assumptions, capacity control, or a stability argument. A good fit to the training set alone does not suffice. Chapter 2 develops this generalization question.

### 1.1.3 Connectionism and Representation Learning

Connectionism writes $f_\theta$ as a composition of parameterized transformations. Where the transformations are differentiable or a backpropagation rule has been chosen, gradients from the loss can update their parameters.

With hand-designed features $\phi(x)$, the learner primarily estimates $g(\phi(x))$. End-to-end representation learning adjusts both $\phi_\theta$ and the task head $g_\psi$:

$$
f_{\theta,\psi}(x)=g_\psi(\phi_\theta(x)).
$$

This shifts much of the design work from hand-crafted features to data, architecture, objectives, and optimization. Those still involve human modeling choices.

### 1.1.4 Three Common Sources of Learning Signals

- **Supervised learning** minimizes prediction loss on input-target pairs.
- **Self-supervised learning** constructs targets from the data itself, for example by recovering a masked passage or predicting what follows.
- **Reinforcement learning** optimizes a policy using states, actions, and rewards. Feedback can be delayed and depend on the whole action trajectory.

The same architecture can use several of these signals. A Transformer can undergo supervised fine-tuning, self-supervised pretraining, and reinforcement learning during post-training. A system can also embed neural predictions in symbolic constraints and search.

<a id="section-1-2"></a><a id="user-content-section-1-2"></a>

## 1.2 The Perceptron: A Learnable Linear Threshold

### 1.2.1 From a Threshold Unit to a Decision Boundary

For an input $x\in\mathbb R^d$, the binary perceptron is

$$
f_{w,b}(x)=
\begin{cases}
+1,&w^\top x+b\ge0,\\
-1,&w^\top x+b<0,
\end{cases}
$$

where $w\in\mathbb R^d$ and $b\in\mathbb R$. If $w\ne0$, the set

$$
\{x:w^\top x+b=0\}
$$

is the decision hyperplane, with normal $w$. When $w=0$, the model always predicts the class determined by $b$.

<img src="../../../vol-01/chapter_01/images/perceptron_geometry.png" width="70%" />

### 1.2.2 The Update for One Example

Let the label be $y_i\in\{-1,+1\}$. If

$$
y_i(w^\top x_i+b)\le 0,
$$

the example has been misclassified or falls on the boundary, and the perceptron updates

$$
w\leftarrow w+\eta y_i x_i,
\qquad
b\leftarrow b+\eta y_i,
$$

where $\eta>0$. This is a per-example subgradient update on the loss

$$
\ell_i(w,b)=\max\{0,-y_i(w^\top x_i+b)\}
$$

At the boundary, zero is also a valid subgradient. Here we choose $-y_i(x_i,1)$, so an example still triggers an update when its score is zero and the tie-breaking class happens to be correct. This step addresses the current example. The number of errors on the whole dataset can go up or down.

Take the two one-dimensional examples $(x,y)=(-1,-1)$ and $(1,+1)$, use a learning rate $\eta=1$, and read them in that order starting at $(w,b)=(0,0)$. The first score is zero, and the update gives $(w,b)=(1,-1)$. The second score is also zero. The tie-breaking class is already $+1$, but the update condition still holds, giving $(w,b)=(2,0)$. Both label-signed scores are now $2$, so another pass through the examples makes no updates.

### 1.2.3 What the Convergence Theorem Says

After absorbing the bias into an augmented vector, also write $x_i$ for $(x_i,1)$. Suppose that, in this same augmented Euclidean space, all inputs satisfy $\lVert x_i\rVert\le R$, and that there is a unit vector $u$ and a margin $\gamma>0$ such that

$$
y_i u^\top x_i\ge\gamma
\quad\text{for all }i.
$$

Starting at zero and using any fixed learning rate $\eta>0$, the number of updates is at most

$$
\left(\frac R\gamma\right)^2.
$$

The result requires linear separability with a positive margin. On nonseparable data, the original algorithm may keep updating. Finding a maximum-margin boundary is a separate objective. See the [perceptron convergence notes](../appendices/learning-notes/a.2_perceptron_convergence.md) for a complete proof.

### 1.2.4 XOR Exposes a Representational Limit

XOR is $0$ when its two inputs agree and $1$ when they differ. The midpoint of the positive examples $(0,1),(1,0)$ is $(1/2,1/2)$, which is also the midpoint of the negative examples $(0,0),(1,1)$. An affine function at a midpoint equals the average of its values at the endpoints. The same midpoint would therefore have to receive both a nonnegative score from the positive examples and a negative score from the negative examples. No such linear classifier exists.

<img src="../../../vol-01/chapter_01/images/xor_problem.png" width="85%" />

Minsky and Papert studied what restricted perceptrons can represent, including parity. This four-point example concerns one affine threshold on the original inputs. Applying a nonlinear map to the inputs first changes the hypothesis class. See the [publisher's page for the original book](SOURCE_NOTES.md#user-content-ref-minsky-papert-1969).

<a id="section-1-3"></a>

## 1.3 Multilayer Networks and Nonlinear Representations

### 1.3.1 How a Hidden Layer Changes the Space

A one-layer hidden representation can be written as

$$
h=\sigma(W_1x+b_1),
\qquad
f(x)=W_2h+b_2.
$$

If $\sigma$ is the identity, the result

$$
f(x)=W_2W_1x+(W_2b_1+b_2),
$$

is still a single affine transformation. A finite composition of affine layers remains affine, and a narrow hidden layer can further limit the rank of the linear part. Nonlinearities make it possible for the decision boundary to bend in the original input space.

For XOR, put $s=x_1+x_2$ and use the two hidden units $h_1=\max(0,s)$ and $h_2=\max(0,s-1)$. The line $h_1-2h_2=1/2$ separates the two classes in hidden space.

| Original input | Hidden representation $(h_1,h_2)$ | Output $h_1-2h_2$ |
| :--- | :--- | :--- |
| $(0,0)$ | $(0,0)$ | $0$ |
| $(0,1)$ or $(1,0)$ | $(1,0)$ | $1$ |
| $(1,1)$ | $(2,1)$ | $0$ |

### 1.3.2 Common Activation Functions

Common coordinate-wise activations include

$$
\begin{aligned}
\operatorname{sigmoid}(x)&=\frac1{1+e^{-x}},\\
\tanh(x)&=\frac{e^x-e^{-x}}{e^x+e^{-x}},\\
\operatorname{ReLU}(x)&=\max(0,x),\\
\operatorname{LeakyReLU}(x)&=\max(\alpha x,x),\\
\operatorname{GELU}(x)&=x\Phi(x),\\
\operatorname{Swish}_\beta(x)&=x\operatorname{sigmoid}(\beta x).
\end{aligned}
$$

The derivatives of sigmoid and $\tanh$ tend to zero at large input magnitudes. ReLU has derivative one on the positive half-axis and zero output on the negative half-axis. GELU and Swish provide smooth gating. The activation affects gradient propagation and the geometry of optimization. Which activation works best also depends on initialization, normalization, and architecture.

Here $\Phi$ is the standard normal cumulative distribution function, Leaky ReLU uses $0<\alpha<1$, and Swish commonly takes $\beta>0$.

<table>
<tr>
<td><img src="../../../vol-01/chapter_01/images/sigmoid.png" width="100%" /><br />sigmoid</td>
<td><img src="../../../vol-01/chapter_01/images/tanh.png" width="100%" /><br />tanh</td>
<td><img src="../../../vol-01/chapter_01/images/relu.png" width="100%" /><br />ReLU</td>
</tr>
<tr>
<td><img src="../../../vol-01/chapter_01/images/leaky_relu.png" width="100%" /><br />Leaky ReLU</td>
<td><img src="../../../vol-01/chapter_01/images/gelu.png" width="100%" /><br />GELU</td>
<td><img src="../../../vol-01/chapter_01/images/swish.png" width="100%" /><br />Swish</td>
</tr>
</table>

### 1.3.3 Reading the Universal Approximation Theorem

Let $K\subset\mathbb R^d$ be a nonempty compact set and let $\sigma:\mathbb R\to\mathbb R$ be continuous and nonpolynomial. Single-hidden-layer networks of the form

$$
g(x)=\sum_{j=1}^m a_j\sigma(w_j^\top x+b_j)
$$

are uniformly dense in $C(K)$. In particular, for every $f\in C(K)$ and $\varepsilon>0$, there is a finite $m$ and a choice of parameters such that

$$
\sup_{x\in K}|f(x)-g(x)|<\varepsilon.
$$

The result gives existence of a sufficiently wide network for a specified target and error tolerance. In one dimension, interpolation nodes can determine the width and parameters of a ReLU network directly. See the [learning appendix](../appendices/learning-notes/a.5_universal_approximation.md) for the general theorem and the explicit construction.

The three figures show step-function building blocks, piecewise-linear ReLU combinations, and the overall approximation. They illustrate the construction. The theorem's conditions still govern the result.

<img src="../../../vol-01/chapter_01/images/universal_approximation_step.png" width="85%" />

<img src="../../../vol-01/chapter_01/images/universal_approximation_relu.png" width="85%" />

<img src="../../../vol-01/chapter_01/images/universal_approximation.png" width="65%" />

### 1.3.4 Output Layers and Task Objectives

The output layer and loss specify the task for a hidden representation. Regression often uses a linear output and squared loss. Binary classification can use one logit and logistic loss. For $K$-class classification, a common choice is logits $z\in\mathbb R^K$, softmax

$$
p(y=k\mid x)=\frac{e^{z_k}}{\sum_{j=1}^K e^{z_j}}
$$

and cross-entropy. Softmax produces normalized scores for a specified model and input. Calibration in the real world requires further evidence. See the [softmax and cross-entropy notes](../appendices/learning-notes/a.7_softmax_crossentropy.md) for the derivation and Volume III for the probabilistic interpretation.

Language generation also uses a vocabulary classification head. The model produces a conditional distribution at each prefix, and the sequence probability is the product of those conditional probabilities. Chapter 4 explains the pretraining objective, and Volume II follows one generation in detail.

### 1.3.5 Can the Examples Distinguish Functions the Model Can Represent?

If training has seen only $(0,0)$ and $(1,1)$, the constant $0$ function and an implementation of XOR both classify every training example correctly. Predictions near the two remaining inputs depend on additional data and the model's inductive bias. Even when the examples distinguish candidate functions, whether the optimizer can find suitable parameters within the available budget is a separate question.

<a id="section-1-4"></a>

## 1.4 Other Common Statistical Learning Methods

### 1.4.1 How an SVM Maximizes the Margin

Assume training data from two classes can be strictly separated by a hyperplane. A hard-margin SVM solves

$$
\min_{w,b}\ \frac12\lVert w\rVert^2
\quad\text{s.t.}\quad
y_i(w^\top x_i+b)\ge1.
$$

Any feasible solution can be rescaled by multiplying $w,b$ by the same factor until the smallest functional margin $\min_i y_i(w^\top x_i+b)$ is exactly $1$. The geometric distance from the nearest example to the hyperplane is then $1/\lVert w\rVert$, so minimizing the norm maximizes that distance. The soft-margin version permits violations using slack variables or hinge loss. Kernel methods can learn a linear boundary in the feature space associated with a kernel.

<img src="../../../vol-01/chapter_01/images/svm_vs_perceptron.png" width="85%" />

The perceptron can stop once it finds a boundary that separates the training points. An SVM uses the margin to choose an optimal boundary.

### 1.4.2 Trees, Bagging, and Boosting

A decision tree recursively partitions feature space. A single deep tree can have high variance. Bagging trains several learners on resampled data and aggregates them. A random forest also randomly selects candidate features to reduce correlation between trees. Boosting adds weak learners in stages and fits residuals or negative gradients of the current loss.

Trees split on coordinate thresholds. On a tabular task, a tree ensemble provides a baseline for measuring whether learned deep representations improve predictions on the same test set.

## 1.5 From Learnable Boundaries to Deep Architectures

Two ReLU units already separate the positive and negative examples of XOR. For an image or a passage of text, we also need to decide which inputs each layer can access and how errors propagate back to those positions. The next chapter examines those computations in convolutional and recurrent networks.
