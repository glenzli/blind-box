# Sources

The sources below are the algorithm papers and protocol specifications used in this volume. Reproducing a particular system also requires its version-specific templates, scheduling, and tool interfaces.

<a id="source-input"></a>

## Inputs, Unicode, and Tokenization

- Unicode Consortium, [*Unicode Standard Annex #15: Unicode Normalization Forms*](https://www.unicode.org/reports/tr15/). Standard definitions of NFC, NFD, NFKC, NFKD, and normalization conformance.
- F. Yergeau, [*RFC 3629: UTF-8, a transformation format of ISO 10646*](https://www.rfc-editor.org/rfc/rfc3629), 2003. Encoding boundaries for UTF-8 bytes and Unicode scalar values.
- Rico Sennrich, Barry Haddow, and Alexandra Birch, [*Neural Machine Translation of Rare Words with Subword Units*](https://aclanthology.org/P16-1162/), ACL 2016. The original neural machine translation work on BPE subword modeling.
- Taku Kudo and John Richardson, [*SentencePiece: A simple and language independent subword tokenizer and detokenizer for Neural Text Processing*](https://aclanthology.org/D18-2012/), EMNLP 2018. Training from raw sentences and the tokenization and detokenization interfaces.

Chat templates are implementation-specific. Check an input record against the template and special-token table actually loaded.

<a id="source-transformer"></a>

## The Transformer Forward Pass and KV Data

- Ashish Vaswani et al., [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762), 2017. Scaled dot-product attention, multi-head attention, residual connections, and position-wise feed-forward layers.
- Joshua Ainslie et al., [*GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*](https://arxiv.org/abs/2305.13245), 2023. Grouped-query attention with fewer KV heads than query heads.
- Tri Dao et al., [*FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*](https://arxiv.org/abs/2205.14135), NeurIPS 2022. An exact attention implementation that avoids materializing the full attention matrix.

<a id="source-decoding"></a>

## Decoding, Constraints, and Random Numbers

- Ari Holtzman et al., [*The Curious Case of Neural Text Degeneration*](https://arxiv.org/abs/1904.09751), ICLR 2020. The introduction of nucleus or top-p sampling in open-ended text decoding.
- Brandon T. Willard and Rémi Louf, [*Efficient Guided Generation for Large Language Models*](https://arxiv.org/abs/2307.09702), 2023. Vocabulary-indexed regular constraints and their extension to context-free grammars using pushdown automata.
- John K. Salmon et al., [*Parallel Random Numbers: As Easy as 1, 2, 3*](https://dl.acm.org/doi/10.1145/2063384.2063405), SC 2011. The original source for Philox and other counter-based PRNGs. Chapter 7 names Philox to fix its teaching fixture.

Section 3.3 specifies the order used in this volume's examples. For an actual service, record the processors in their loaded order.

<a id="source-serving"></a>

## Cache Management and Continuous Batching

- Woosuk Kwon et al., [*Efficient Memory Management for Large Language Model Serving with PagedAttention*](https://arxiv.org/abs/2309.06180), SOSP 2023. Paged KV caching, dynamically growing requests, and continuous batching.

Volume II assumes that optimizations preserve logical token and cache semantics. See [Chapter 6 of Volume I](../vol-01/ch06_inference_efficiency_serving.md) for throughput, quantization, and parallelization strategies.

<a id="source-diffusion"></a>

## Continuous Diffusion, Latents, and Guidance

- Jonathan Ho, Ajay Jain, and Pieter Abbeel, [*Denoising Diffusion Probabilistic Models*](https://arxiv.org/abs/2006.11239), NeurIPS 2020. Gaussian forward perturbation and a learned reverse process.
- Jiaming Song, Chenlin Meng, and Stefano Ermon, [*Denoising Diffusion Implicit Models*](https://arxiv.org/abs/2010.02502), ICLR 2021. The DDIM update and deterministic sampling paths.
- Robin Rombach et al., [*High-Resolution Image Synthesis with Latent Diffusion Models*](https://arxiv.org/abs/2112.10752), CVPR 2022. Latent-space denoising, the VAE, and cross-attention conditioning.
- Jonathan Ho and Tim Salimans, [*Classifier-Free Diffusion Guidance*](https://arxiv.org/abs/2207.12598), 2022. Linear combinations of conditional and unconditional predictions.

<a id="source-flow"></a>

## Flow and Numerical Integration

- Yaron Lipman et al., [*Flow Matching for Generative Modeling*](https://arxiv.org/abs/2210.02747), ICLR 2023. Conditional probability paths, vector-field learning, and ODE sampling.

Euler and Heun are standard numerical methods. Their role here is to show that the solver, step count, and network evaluation count are part of the generation configuration.

<a id="source-discrete-diffusion"></a>

## Discrete Diffusion and Masked Revision

- Jacob Austin et al., [*Structured Denoising Diffusion Models in Discrete State-Spaces*](https://arxiv.org/abs/2107.03006), NeurIPS 2021. D3PM transition matrices and discrete reverse processes.
- Huiwen Chang et al., [*MaskGIT: Masked Generative Image Transformer*](https://arxiv.org/abs/2202.04200), CVPR 2022. Parallel proposals, confidence-based commitment, and multiple rounds of masked revision.
- Shen Nie et al., [*Large Language Diffusion Models*](https://arxiv.org/abs/2502.09992), 2025. A concrete example of masked diffusion for language. Its inclusion illustrates the method without drawing a conclusion about adoption across language models.

<a id="source-schema"></a>

## JSON and Schemas

- Tim Bray, [*RFC 8259: The JavaScript Object Notation (JSON) Data Interchange Format*](https://www.rfc-editor.org/rfc/rfc8259), 2017. Standard grammar for JSON text, objects, arrays, numbers, and strings.
- JSON Schema project, [*JSON Schema Core, Draft 2020-12*](https://json-schema.org/draft/2020-12/json-schema-core) and [*Validation Vocabulary*](https://json-schema.org/draft/2020-12/json-schema-validation), 2022. Dialects, vocabularies, structural assertions, and `format` behavior.

<a id="source-transactions"></a>

## Idempotency, Retries, and Commit Semantics

- R. Fielding, M. Nottingham, and J. Reschke, [*RFC 9110: HTTP Semantics*](https://www.rfc-editor.org/rfc/rfc9110), 2022. Section 9.2.2 defines the idempotence of HTTP methods. Section 15.3.3 explains that status 202 confirms acceptance only.

Exactly-once guarantees for writes require an application protocol beyond RFC 9110. The application implements and records the idempotency keys, canonical request digests, unknown outcomes, and commit boundaries described in the chapter.

<a id="source-tracing"></a>

## Distributed Event Correlation

- W3C, [*Trace Context*](https://www.w3.org/TR/trace-context/), W3C Recommendation, 2021. The standard format for propagating trace IDs, parent IDs, and vendor state across HTTP services.

Trace Context supports cross-service correlation through trace and parent span identifiers. Model inputs, Invocation arguments, and evidence of external commitment belong in separate business event records.

## Sources by Chapter

| Chapter | Main source groups |
|---|---|
| Chapter 1 | [Inputs, Unicode, and tokenization](#inputs-unicode-and-tokenization) |
| Chapter 2 | [The Transformer forward pass and KV data](#the-transformer-forward-pass-and-kv-data), [cache management](#cache-management-and-continuous-batching) |
| Chapters 3 and 4 | [Decoding, constraints, and random numbers](#decoding-constraints-and-random-numbers), [cache management](#cache-management-and-continuous-batching) |
| Chapter 5 | [Continuous diffusion](#continuous-diffusion-latents-and-guidance), [flow](#flow-and-numerical-integration), [discrete diffusion](#discrete-diffusion-and-masked-revision) |
| Chapter 6 | [JSON and schemas](#json-and-schemas), [idempotency and commits](#idempotency-retries-and-commit-semantics), [distributed events](#distributed-event-correlation) |
| Chapter 7 | All the source groups above. Numerical values and IDs are synthetic fixtures |
