# Source Guide

Papers, technical specifications, and version notes are listed with the volumes that use them.

## Sources by Volume

- [Volume I source notes](vol-01/SOURCE_NOTES.md) cover AI history, neural networks, Transformers, pretraining, post-training, multimodality, generative models, agents, and systems engineering.
- [Volume II sources](vol-02/SOURCES.md) cover tokenizers, Transformer inference, decoding services, diffusion and flow, and tool runtimes.
- [Volume III sources](vol-03/SOURCES.md) cover probability and information theory, language modeling objectives, calibration, uncertainty, and model probability analysis.
- [Volume IV sources](vol-04/SOURCES.md) cover attribution, attention, probes, patching, circuits, SAEs, training dynamics, and chain of thought.
- [Volume V sources](vol-05/SOURCES.md) cover the stochastic parrot metaphor, the intentional stance, language use, grounding, the extended mind, and narrative identity.

## Companion Examples

The relevant sections link to engineering examples you can run or reproduce offline. These three are ready to try. [Model Engineering Wiki](https://glenzli.com/books/ai-stuffs/)

- Work out how one update redistributes probability. [Three-candidate DPO example](https://glenzli.com/books/ai-stuffs/posttraining-deep/#dpo-likelihood)
- Follow a candidate ranking through to the source passages the answer actually cites. [Retrieval evidence chain](https://glenzli.com/books/ai-stuffs/retrieval-project/#rag-evidence-chain)
- Specify a failure-rate bound, then calculate how many independent trials it takes. [Zero-failure example](https://glenzli.com/books/ai-stuffs/model-evaluation/#zero-failure-bound)

## Citation Principles

1. The book states the conditions for mathematical identities and derivations in the text.
2. Empirical work supports claims about the models, tasks, data, and protocols it actually studied.
3. Reports from companies and laboratories are cited as public reports.
4. Sections on fast-moving work retain dates and limitations. Approaches under development are presented in that context.
5. Consult official documentation for the target version when checking a product behavior, legal rule, or deployment interface. Specifications and behavior can change across versions.

The Volume IV sources cover attribution graphs, attention feature interaction, SAE evaluation and audits, identifiable SAEs, and chain-of-thought monitorability, as publicly documented through July 2026. These lines of work indicate the boundaries of what has been studied so far.
