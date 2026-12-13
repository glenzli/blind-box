# Notes on the Mathematics of Learning and Models

These notes support the formulas used in Volume I. Each note states its assumptions, derives the result, and specifies its scope. The main text develops the technical narrative. The conventions are natural logarithms and Euclidean inner products. Gradients of scalar losses with respect to vectors are column vectors. In matrix formulas, batches and tokens usually occupy rows.

## Topics and Prerequisites

| Topic | Minimum prerequisites | Use it to check | Beyond its scope |
| --- | --- | --- | --- |
| [A.1 Optimization basics](a.1_optimization_basics.md) | Multivariable calculus and expectation | The descent lemma, unbiased SGD, and conditions for strongly convex convergence | Global convergence of nonconvex deep networks |
| [A.2 Perceptron convergence](a.2_perceptron_convergence.md) | Inner products and Cauchy–Schwarz | Novikoff’s mistake bound | Nonseparable data and maximum-margin learning |
| [A.3 Statistical learning](a.3_statistical_learning_theory.md) | Introductory probability and counting | Bias–variance, VC dimension, Sauer’s lemma, and ERM bounds | Generalization theory for arbitrary generative tasks |
| [A.4 Regularization and MAP](a.4_regularization.md) | A.1 and Bayes’ rule | Constraints and penalties, MAP and Bayesian prediction, L2 and weight decay, and dropout | Treating a single checkpoint as a posterior distribution |
| [A.5 Universal approximation](a.5_universal_approximation.md) | Continuous functions and compactness. The general proof uses functional analysis | The Cybenko and Leshno assumptions and a one-dimensional ReLU construction | Guarantees about optimization, width, sample size, and generalization |
| [A.6 Backpropagation](a.6_backpropagation.md) | Matrix multiplication and the chain rule | Affine-gradient shapes for one example and a batch | Indexing for convolution and attention |
| [A.7 Softmax and cross-entropy](a.7_softmax_crossentropy.md) | Differentiation and the probability simplex | Gradients, the Hessian, token masks, and log-sum-exp | Calibration and uncertainty about the world |
| [A.8 AdamW](a.8_advanced_optimization.md) | A.1 and A.4 | The update rules for momentum, AdaGrad, RMSProp, Adam, and AdamW | Inferring convergence or superiority from the optimizer name |
| [A.9 CNN backpropagation](a.9_cnn_backpropagation.md) | A.6 and discrete indexing | Gradients for the bias, kernel, and input, and transposed convolution | Treating the adjoint as a convolution inverse |
| [A.10 Attention backpropagation](a.10_transformer_math.md) | A.6 and A.7 | Q/K/V gradients in masked attention and sharing across heads | A full Transformer layer or RoPE |
| [A.11 PPO and DPO](a.11_rl_and_ppo.md) | Conditional expectation, KL divergence, and A.7 | Policy gradients, GAE, PPO clipping, and the DPO derivation | Unconditional equivalence of arbitrary preference models |
| [A.12 InfoNCE](a.12_contrastive_learning.md) | A.7, KL divergence, and mutual information | Bidirectional losses, representation gradients, and sampling conditions for the MI bound | Interpreting a similarity score as the probability of a fact |

## Reading Conventions

- The assumptions in definitions, propositions, and theorems are part of the results. Abbreviated statements in the main text rely on the scope given here.
- An algorithmic expression specifies a discrete update. Where a convergence guarantee is available, the note states its assumptions. Counterexamples mark some of the boundaries.
- A loss mask selects the positions that enter the objective. An attention mask determines which positions are visible on the forward pass.
- The parameter prior in A.4, the reference policy $\pi_{\mathrm{ref}}$ in A.11, and PPO’s old policy $\pi_{\mathrm{old}}$ are defined separately. Refer to the relevant note.
- For the main probability notation, see the [probability toolkit](../../vol-03/APPENDIX_PROBABILITY.md). The principal treatments of calibration, model uncertainty, and interpretability are in Volumes III and IV.

These notes let readers return from Volume I to formulas, proofs, and sources they can check without interrupting the technical narrative.
