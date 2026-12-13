# Volume IV: A Research Guide to Model Interpretability

Does the model identify the recipient from the syntax, or does it always avoid the last name mentioned? Both rules can give the same answer until we change the sentences. This volume starts with such comparisons and asks which internal computations produced the behavior of interest.

## Prerequisites and Scope

The main subject is trained language models. Readers should know the Transformer forward pass, basic linear algebra, differentiation, and statistical estimation. When we turn to multimodal models, diffusion, and agents, we will also ask how the architecture changes the objects of analysis. See [Volume I](../vol-01/README.md) and [Volume III](../vol-03/README.md) for the necessary background.

## How to Read an Experiment

Start with the model version, the behavior to be explained, and the test inputs. Then check what the researchers changed and how they compared the results. If two explanations predict different outcomes, you have a starting point for testing them. [The Research Setup in Chapter 0](ch00_what_interpretability_studies.md#01-specify-the-experiment-behind-the-image)

For a worked example, start with the [name-selection task in Chapter 12](ch12_evaluation_case_studies_open_problems.md#129-case-1-ioi-and-reference-circuits). Use two groups of sentences to distinguish two explanations, then see which internal node changes the logit gap.

## Reading Guide

- **From behavior to mechanisms.** Chapters 0–2 turn the behavior to be explained into a repeatable observation. Chapters 3–6 use several kinds of evidence to find potential sites. Chapters 7–8 use interventions to test individual components and circuits assembled from them.
- **Generalizing beyond one model.** Chapter 9 moves from the original units to a learned dictionary and asks how to assess the resulting approximation error. Chapter 10 compares checkpoints, random seeds, and model sizes to see which functional roles recur.
- **From observing processes to evaluating systems.** Chapter 11 shifts the focus to reasoning text, actions, and monitoring signals. Chapter 12 uses case studies to check evidence, statistics, and remaining explanations at the end of an experiment.

0. [What Does Interpretability Study?](ch00_what_interpretability_studies.md) — Research objects, levels of evidence, identifiability, and equivalence classes of explanations.
1. [What We Look At Inside a Model](ch01_internal_objects.md) — Tensors in the computation graph, hook sites, coordinate dependence, and read and write paths.
2. [Behavior and Counterfactuals: Establish What the Model Did First](ch02_behavior_counterfactuals.md) — Target metrics, minimal pairs, comparison distributions, and behavioral signatures.
3. [Gradients and Input Attribution](ch03_gradients_saliency.md) — Local sensitivity, path attribution, occlusion, interactions, and sanity checks.
4. [Attention, the Residual Stream, and the Logit Lens](ch04_attention_residual_readout.md) — Routing, writes, direct readout, and intermediate predictions.
5. [Probes and Representation Geometry](ch05_probes_representation_geometry.md) — Decodability, control tasks, geometric invariances, and causal probing.
6. [Neurons, Features, and Automated Explanations](ch06_neurons_features_automated_explanations.md) — Unit semantics, counterexample search, automated explanations, and functional validation.
7. [Ablation, Patching, and Causal Tracing](ch07_interventions_patching.md) — Node interventions, path effects, off-manifold states, and causal abstraction.
8. [Circuits, Paths, and Attribution Graphs](ch08_circuits_paths.md) — Subgraph hypotheses, faithfulness, completeness, replacement models, and automated discovery.
9. [Superposition, SAEs, and Sparse Representations](ch09_superposition_sparse_features.md) — Dictionary learning, nonuniqueness, scale degeneracy, transcoders, and task-level evaluation.
10. [Training Dynamics and the Formation of Mechanisms](ch10_training_dynamics.md) — Checkpoint alignment, the emergence of mechanisms, and stability across seeds and scales.
11. [Reasoning Processes, Chain of Thought, and Monitoring](ch11_reasoning_process_monitoring.md) — Observable processes, causal faithfulness, monitorability, and adversarial adaptation.
12. [Evaluation, Case Studies, and Open Questions](ch12_evaluation_case_studies_open_problems.md) — A common evaluation protocol, worked cases, statistical controls, and limits of the research.

Further reading · [Notation and Terminology](GLOSSARY.md) · [Primary Sources and Strength of Evidence](SOURCES.md)

Once we have observed a mechanism, we can ask what it supports about understanding, action, and responsibility. [Volume V](../vol-05/README.md)
