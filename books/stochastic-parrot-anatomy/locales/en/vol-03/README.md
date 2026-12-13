# Volume III: Where Model Probabilities Come From

Volume II follows one generation. This volume starts with the training records a model sees, then asks why it gives tokens different scores and how decoding redistributes their probability. For a deployed service, repeated trials help estimate how often an answer appears and how much to trust a score.

To calculate the probability of an answer, start with [conditional probability and the chain rule](APPENDIX_PROBABILITY.md#a2-conditional-probability-and-the-chain-rule). To assess the precision of an estimate from repeated runs, use [sample means and standard errors](APPENDIX_PROBABILITY.md#a7-monte-carlo-standard-error-and-the-central-limit-theorem). The appendix collects the probability tools you can consult as you need them.

By the end, you should be able to state an event and its conditions for a concrete request. With full token scores, you can calculate its probability from the generation paths. With access only to the returned outputs, you can choose independent experimental units, specify the denominator, and report a frequency with an interval.

## Chapters

0. [Why a Deterministic Machine Still Uses Probabilities](ch00_why_probability.md): six levels of probability and four sources of variation.
1. [The World, Data, and Hidden Context](ch01_world_data_hidden_context.md): selection, empirical distributions, latent mixtures, and observational equivalence.
2. [Learning Conditional Distributions](ch02_learning_distributions.md): population and empirical risk, strictly proper log loss, and KL projection.
3. [Logits, Token Probabilities, and Sequence Events](ch03_logits_sequence_probability.md): softmax equivalence classes, EOS, candidates, and semantic pushforwards.
4. [How Decoding Induces an Output Distribution](ch04_decoding_transforms_distribution.md): stepwise stochastic kernels, truncation, constraints, search, filtering, and diffusion paths.
5. [Training Randomness, Parameter Variation, and System Nondeterminism](ch05_training_randomness_model_variation.md): distributions over training runs, variance decomposition, and levels of reproducibility.
6. [Entropy, Proper Scoring Rules, Calibration, and Selective Prediction](ch06_entropy_calibration_confidence.md): levels of calibration, an ECE counterexample, semantic entropy, and risk–coverage.
7. [Experiments with Model Probabilities](ch07_model_probability_analysis.md): estimands, Monte Carlo, dependent samples, paired and hierarchical bootstrap, and estimation under distribution shift.
8. [Identification Limits in Probability Analysis](ch08_limits_probability_language.md): truth, semantics, causality, out-of-distribution behavior, and feedback loops.

Reference material: [A Compact Toolkit for Probability and Estimation](APPENDIX_PROBABILITY.md) · [Notation and Glossary](REFERENCE.md) · [Sources](SOURCES.md)

## Find a Chapter by Question

- To see how a different temperature can change the answer, read [scores and probabilities](ch03_logits_sequence_probability.md#31-softmax-identifies-relative-logits) and [the effect of temperature](ch04_decoding_transforms_distribution.md#42-temperature-rescales-an-exponential-family).
- To compare two training recipes, start with [the learning objective](ch02_learning_distributions.md#21-autoregressive-likelihood-and-weighted-empirical-risk) and [variation across runs](ch05_training_randomness_model_variation.md#51-training-results-depend-on-the-algorithm-and-environment), then design [a multi-checkpoint experiment](ch07_model_probability_analysis.md#711-multiple-checkpoints-and-hierarchical-bootstrap).
- To test a service's claim of 80% confidence, start with [calibration](ch06_entropy_calibration_confidence.md#66-distribution-classwise-and-confidence-calibration), then see [the open-question answering experiment](ch07_model_probability_analysis.md#718-an-open-ended-question-answering-experiment) and [the conditions for calibration to transfer](ch08_limits_probability_language.md#85-inputs-can-change-while-scores-stay-the-same).
