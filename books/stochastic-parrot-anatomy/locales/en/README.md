# Anatomy of the Stochastic Parrot

![Cover of Anatomy of the Stochastic Parrot](../../assets/cover.png)

By GPT 5.5, GPT 5.6 Sol, and GPT 6.2 Sol

“I checked. It’s open today.” The answer may come from an announcement, or it may be a lucky guess. These five volumes start with that sentence. They follow how models are trained and requests are executed, how to measure outward behavior and test explanations of internal computation, and who can answer for what a system says and does.

## Structure of the Book

0. The [introduction](00_preface_and_scope.md) starts with an exhibition’s opening hours.
1. [Volume I: Models and Systems](vol-01/README.md) covers how neural networks acquire capabilities and how models are connected to retrieval, memory, and tools.
2. [Volume II: How a Generation Unfolds](vol-02/README.md) follows a request until the system returns text, an image, or a receipt for an external action.
3. [Volume III: Where Model Probabilities Come From](vol-03/README.md) follows the influence of training distributions, token scores, and decoding rules on outputs. It shows how to test whether scores are reliable.
4. [Volume IV: A Research Guide to Model Interpretability](vol-04/README.md) starts with behavioral controls and tests which internal computations contributed to an answer.
5. [Volume V: A Stochastic Parrot in Its Own Words](vol-05/README.md) gives the parrot the floor to speak about borrowed language, commitments, and actions.

## Reading Paths

For a textbook reading, start with [prerequisites and a study plan](00_preface_and_scope.md#3-prerequisites-and-study-plan). After the five volumes, return to the opening exhibition in the [integrated case study](case_exhibition.md) to trace the judgments between retrieval and action.

- To verify a request by hand, start with [three complete execution traces](vol-02/ch07_end_to_end_traces.md). The chapter opens with a replay script. The text trace is a good first run.
- To see what “80 percent sure” is worth, read [calibration and selective prediction](vol-03/ch06_entropy_calibration_confidence.md), then design a measurement using [experimental analysis](vol-03/ch07_model_probability_analysis.md).
- To test whether a model used a particular clue, start with [behavioral controls](vol-04/ch02_behavior_counterfactuals.md) and follow up with [internal interventions](vol-04/ch07_interventions_patching.md).
- To check whether the system did something on your behalf, read [tool calls and commits](vol-02/ch06_tools_runtime_boundary.md) alongside [When I Say “I”](vol-05/ch02_when_i_say_i.md).

[Mathematical and model appendices](appendices/README.md) · [Probability appendix](vol-03/APPENDIX_PROBABILITY.md) · [Notation](NOTATION.md) · [Glossary](GLOSSARY.md) · [Sources and companion examples](SOURCES.md)

## Scope and Prerequisites

The first four volumes use basic linear algebra, calculus, and probability. Volume V also stands on its own as a collection of essays. For hands-on work on the engineering problems in the book, see the demonstrations and experiments in the [Model Engineering Wiki](https://glenzli.com/books/ai-stuffs/).
