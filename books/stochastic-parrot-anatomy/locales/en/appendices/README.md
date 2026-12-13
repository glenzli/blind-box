# Mathematical and Model Derivations

These appendices collect definitions and derivations that would interrupt the main argument of Volume I if given in full there. Graduate readers should be able to check them. Execution traces, model probability, and interpretability are covered in Volumes II, III, and IV, respectively.

[Notes on the Mathematics of Learning and Models](learning-notes/README.md)

## How to Use These Appendices

Follow a link from the main text when you need a derivation. The routes below collect notes on related questions.

| Route | Suggested order | Questions from the main text |
| --- | --- | --- |
| Learning and generalization | A.1 → A.3 → A.4 → A.8 | When gradient updates are justified, what capacity bounds say, and where regularization and AdamW have limits |
| Early neural networks | A.2 → A.5 → A.7 | Why the perceptron converges, what multilayer networks can represent, and how to train classification outputs |
| Backpropagation and operators | A.6 → A.9, or A.6 + A.7 → A.10 | How to check batch shapes, the convolution adjoint, and attention gradients |
| Post-training | A.7 → A.11 | How token log probabilities, policy gradients, PPO, and DPO fit together |
| Multimodal representations | A.7 → A.12 | When contrastive losses, representation gradients, and mutual-information bounds apply |

## Prerequisites

The core derivations assume linear algebra, multivariable calculus, and introductory probability. A.3, A.11, and A.12 also use conditional expectation, KL divergence, and independent sampling. Review [the probability toolkit](../vol-03/APPENDIX_PROBABILITY.md) in Volume III as needed. The general universal approximation proof in A.5 uses the Hahn–Banach and Riesz–Markov theorems. Readers without functional analysis can take the cited lemmas as given and follow the complete one-dimensional ReLU construction.

## Numbering and Scope

`A.1`–`A.12` are local to these notes. The Volume III probability toolkit also has sections numbered `A.1` and so on. Cite the file or topic alongside the number to identify the intended result.

Each appendix ends with the primary sources it relies on. For historical details, model families, and rapidly changing engineering facts, consult the source notes for the relevant volume. The appendix sources specifically support the mathematical results and algorithm definitions stated there.
