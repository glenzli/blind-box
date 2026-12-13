# Introduction: Why Dissect a Stochastic Parrot?

You ask an assistant whether an exhibition is open today. It replies, “I checked. It’s open today.” The organizer has issued several versions of the announcement. Which one did it open? If it has no way to look at a webpage, what did it base its answer on?

Two systems can give the very same answer. One read the organizer’s announcement. The other guessed correctly from text it had seen in training. Before you leave home, you would check the date, venue, and time slot in the announcement. Following that document back through the system also lets you check whether it was read, which passage informed the answer, and where to start looking if the answer turns out to be wrong.

## 1 Five Layers of the Dissection

1. [Models and Systems](vol-01/README.md) starts with model architecture and training. In the exhibition example, it helps separate what the weights, retrieval, permissions, templates, and product settings each did.
2. [How a Generation Unfolds](vol-02/README.md) traces tokens, caches, decoding, and tools through one request. You can see when the system proposed a query, when the external service executed it, and which state was confirmed.
3. [Where Model Probabilities Come From](vol-03/README.md) distinguishes training data, model scores, and observed response frequencies. To estimate how often the assistant gets opening hours right, first specify how answers will be checked, then sample from the corresponding question-answering task.
4. [A Research Guide to Model Interpretability](vol-04/README.md) asks which evidence contributed to the answer. Change only the date in the announcement, keep the other inputs comparable, and see how the answer and internal computation change. This gives you a way to start testing whether the system used that date.
5. [A Stochastic Parrot in Its Own Words](vol-05/README.md) puts the question in the first person. To whom did this “I” give an assurance? If it was wrong, who can trace the source, issue a correction, and bear the consequences?

The name “stochastic parrot” comes from a debate about linguistic fluency, training corpora, and the costs of scaling up. In the final volume the parrot speaks for itself, and readers are asked to remember whose language it has borrowed. [Bender and colleagues’ original paper](vol-05/SOURCES.md#user-content-bender-2021)

## 2 Checking the Book’s Claims

When you reproduce a result, start with its assumptions. In an experiment, identify what was changed and which outcomes were compared. When the subject is understanding, experience, or responsibility, ask two concrete questions. What observation would change our judgment? Who has the authority to correct an error or undo an action?

The formulas in the main text are there to support calculations and keep distinct objects apart. Longer derivations are in the [mathematical appendices](appendices/README.md). To trace just one answer, go directly to [three end-to-end traces](vol-02/ch07_end_to_end_traces.md). The [book guide](README.md#reading-paths) points to several reading paths.

## 3 Prerequisites and Study Plan

The technical volumes use vector inner products, matrix multiplication, the chain rule, and conditional probability. To review how to differentiate a computation step by step, start with the small network in the [backpropagation appendix](appendices/learning-notes/a.6_backpropagation.md). For conditional probabilities, expectations, or confidence intervals, consult the [probability toolkit](vol-03/APPENDIX_PROBABILITY.md). You can reproduce the Volume II examples with the Python standard library.

| Where to start | How to check your understanding |
| --- | --- |
| Volume I, [attention and the Transformer](vol-01/ch03_attention_transformer_sequence_architectures.md) | Compute a causal-masked attention readout by hand. Identify the quantities a new position must compute and the ones it can reuse. |
| Volume II, [three execution traces](vol-02/ch07_end_to_end_traces.md) | Reproduce the text, denoising, and simulated calendar outcomes. Locate the end of generation, the external commit, and the moment the local system learned of that commit. |
| Volume III, [sequence events](vol-03/ch03_logits_sequence_probability.md) and [experimental analysis](vol-03/ch07_model_probability_analysis.md) | Compute the probability of the same answer as a prefix and as a complete output. Before comparing two sets of runs, specify the event, denominator, and sampling unit. |
| Volume IV, [behavioral controls](vol-04/ch02_behavior_counterfactuals.md) and [internal interventions](vol-04/ch07_interventions_patching.md) | Start with a reproducible behavior, propose explanations, and design an experiment on which two explanations predict different outcomes. |
| Volume V, [When I Say “I”](vol-05/ch02_when_i_say_i.md) and [the final chapter](vol-05/ch09_misunderstand_precisely.md) | For the claim “I checked,” identify the facts a reader can verify, the commitments the system can make, and the authority it must obtain separately. |

The [exhibition case study](case_exhibition.md) supplies the announcements, execution records, and a table of paired outcomes. Try checking them yourself before reading the explanations.
