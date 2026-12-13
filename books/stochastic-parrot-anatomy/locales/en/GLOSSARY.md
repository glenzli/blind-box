# Cross-Volume Glossary

| Term | Meaning in this book |
|---|---|
| Model | A parameterized mapping with a declared architecture, parameters, and runtime conventions. Specify whether you mean the family, the mathematical function, or the released artifact. |
| Checkpoint | A snapshot at a particular training step. A training checkpoint may also carry optimizer and random state, which an inference checkpoint usually omits. |
| Model artifact | Loadable weights, architecture configuration, tokenizer, template, adapter, numerical precision conventions, and dependency manifest. |
| System | The combination of a model, context construction, decoding, runtime, tools, permissions, and external services. |
| Tokenizer | A versioned interface between text or bytes and token IDs. |
| Context | The conditions actually passed to the model after templates, history, retrieved material, and multimodal information are assembled. |
| Pretraining | Learning base parameters on large datasets with language modeling, masking, contrastive, or generative objectives. |
| Post-training | Work done after pretraining, including SFT, preference optimization, RL, distillation, and safety tuning. |
| Inference | Computation by a fixed model that takes an input and produces representations, logits, or a state for generation. |
| Serving | The infrastructure that supplies inference, including batching, caching, scheduling, parallelism, quantization, and network interfaces. |
| Logit | A real-valued score before softmax. Within a distribution, the difference between two logits is the logarithm of their probability ratio. |
| Token probability | The probability that a token is next, conditional on the fixed model and actual input. |
| Sequence probability | The probability of a fixed prefix is a product over positions. The probability of an exact completed sequence also includes its termination event. |
| Decoding | Rules that turn scores and runtime state into an output path, including greedy selection, sampling, search, and constraints. |
| KV cache | A tensor cache of past attention keys and values in autoregressive inference. |
| Diffusion | A family of methods that produce a full sample through successive denoising from a corrupted state. |
| Flow matching | Learn a velocity field along a specified probability path, then integrate an ODE to approximate transport from a base distribution. |
| Multimodal model | A model that jointly handles text, images, audio, video, or other modalities. |
| World model | A model that predicts environmental state transitions and observations. Its “world” is bounded by the interface and data. |
| RAG | Methods that condition generation on retrieved material, including inserting candidates into the context and mixing document-conditional probabilities. |
| Agent | An engineered loop that observes, proposes actions, calls tools, and updates state. |
| Tool proposal | A structured call proposed by the model. External execution is a separate event. |
| Idempotency key | A key that lets a service recognize retries of the same logical write operation. |
| Data distribution | The distribution of observations induced by recording, collection, filtering, and construction. |
| Hidden context | Conditions that affect a data outcome but are absent from the model input. |
| Calibration | Given a population and event definition, a reported value agrees with the conditional event frequency among cases assigned that value. |
| Entropy | How dispersed probability mass is. A model’s knowledge requires separate evidence. |
| Perplexity | The exponential of mean token NLL. Cross-tokenizer comparisons require a common unit. |
| Model variation | Differences in predictions across training runs, datasets, or checkpoints. |
| Activation | A value at an internal tensor position when the model processes a particular input. |
| Residual stream | The shared representation channel that Transformer sublayers read and write. |
| Attention pattern | Normalized weights from a query to source positions. Explaining the full output requires additional information. |
| Probe | An auxiliary model that predicts a property from internal representations. Downstream use is a separate question. |
| Attribution | An allocation of output variation to inputs or components, relative to a target, baseline, and method. |
| Activation patching | Replacing internal activations across paired runs and measuring the change in behavior. |
| Circuit | A set of internal components and paths defined relative to a target behavior and input distribution. |
| Superposition | The hypothesis that multiple sparse features share limited representational dimensions along nonorthogonal directions. |
| SAE | An autoencoder that learns activation representations and a decoder dictionary with reconstruction and sparsity objectives. The dictionary is often overcomplete. |
| Feature | The unit of internal analysis defined by a method, such as a neuron, a particular direction, or an entry in a sparse dictionary. |
| Interpretability faithfulness | How closely an explanation tracks the model’s actual computation and responses to interventions. |
| CoT faithfulness | How much visible reasoning reflects the basis for an answer. The effect of editing the displayed reasoning on a later answer can be tested separately. |
| Hallucination | Generated content that lacks factual grounding or conflicts with verifiable facts. Sampling is one possible cause. |
| Alignment | The process of bringing behavior closer to specified goals and constraints through training, rules, and system design. |
| First-person interface | The design choice to have an assistant say “I” during collaboration. Claims about subjectivity require separate evidence. |

For more specific terms, see the glossaries for [Volume I](vol-01/GLOSSARY.md), [Volume II](vol-02/GLOSSARY.md), [Volume III](vol-03/REFERENCE.md), and [Volume IV](vol-04/GLOSSARY.md), and the [concepts in Volume V](vol-05/GLOSSARY.md).
