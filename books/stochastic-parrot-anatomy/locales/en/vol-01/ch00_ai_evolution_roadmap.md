# Chapter 0: A Roadmap of AI

One problem for early systems was writing enough rules to handle unfamiliar situations. The perceptron made some decisions depend on examples, and deep networks went on to learn representations of their inputs. Even with a model that can continue a passage of text, the runtime still needs explicit rules about what information the system may read and when it may act.

The timeline below is one way into the history. If you are working through the mathematics for the first time, start with the dot products in a [perceptron update](ch01_early_ai_perceptron_connectionism.md#user-content-section-1-2). When you reach backpropagation, use the [single-example gradient in Appendix A.6](../appendices/learning-notes/a.6_backpropagation.md#a62-a-single-example-affine-layer) to check the shapes of the matrices in each multiplication. For language models, read [what attention can see](ch03_attention_transformer_sequence_architectures.md#33-causal-masks-and-padding-masks) beside [which positions pretraining scores](ch04_pretrained_language_models.md#user-content-section-4-1). One describes the forward pass, the other the training objective.

```mermaid
flowchart LR
    A["1940s-1950s<br/>Logic, computation, and threshold units"] --> B["1950s-1990s<br/>Perceptrons, expert systems, and statistical learning"]
    B --> C["1980s-2010s<br/>Backpropagation, CNNs, and RNNs"]
    C --> D["2017 onward<br/>Transformers and large-scale pretraining"]
    D --> E["2020s<br/>Generation, multimodality, and post-training"]
    E --> F["2020s<br/>Retrieval, agents, world models, and action systems"]
```

## 0.1 From Computable Rules to Learnable Parameters

In 1943, McCulloch and Pitts described simplified neurons as threshold logic units. In 1950, Turing reframed the question of whether machines could think as an imitation game. The 1955 Dartmouth proposal used the term “artificial intelligence,” and the summer research project it proposed took place the following year. See [Turing's paper](SOURCE_NOTES.md#user-content-ref-turing-1950) and the [Dartmouth proposal](SOURCE_NOTES.md#user-content-ref-dartmouth-1955).

Early work developed around two centers. Symbolic methods explicitly represent objects, relations, and rules, then use logic or search to solve problems. Connectionism combines many simple units through weights and uses data to adjust those weights. The approaches have long interacted. Modern systems still combine neural perception, program execution, search, and constraint solving.

Rosenblatt published his perceptron paper in 1958. The linear threshold version is now a common way to introduce updates driven by misclassified examples. A single linear threshold on the original binary inputs cannot represent XOR. Minsky and Papert studied the representational limits of perceptrons, including the difficulty of computing parity under connectivity constraints. Results about one model class explain only part of the subsequent research choices. See the [perceptron paper](SOURCE_NOTES.md#user-content-ref-rosenblatt-1958) and [Minsky and Papert's monograph](SOURCE_NOTES.md#user-content-ref-minsky-papert-1969).

[Chapter 1](ch01_early_ai_perceptron_connectionism.md) covers symbolic structures, perceptrons, multilayer nonlinear representations, SVMs, and tree ensembles.

## 0.2 Statistical Learning and Multilayer Networks Reconnect

In the late twentieth century, statistical learning developed approaches such as linear models, kernel methods, graphical models, decision trees, bagging, and boosting. These made it possible to analyze generalization, capacity, regularization, and probability estimation. They continue to find uses on structured data and tasks with limited samples.

Training multilayer networks efficiently was an obstacle alongside representation. Backpropagation uses the chain rule to send error signals through the computation graph. Stochastic gradient methods, initialization, regularization, and later normalization techniques made increasingly deep networks practical. The resurgence of backpropagation in the 1980s and the development of CNNs and LSTMs in the 1990s supplied architectures and algorithms for later training at scale.

[Chapter 2](ch02_deep_learning_cnn_sequence_models.md) shows how backpropagation calculates gradients and how initialization affects their ability to reach early layers.

## 0.3 After 2012: Data, Hardware, and Architectures Scale Together

AlexNet's result in the 2012 ImageNet competition is often treated as a turning point for deep learning. The convolutional inductive bias, ReLU, dropout, larger datasets, and GPU computation formed a combination that could scale. VGG then demonstrated regular stacks of deep layers, and ResNet used identity residual paths to mitigate degradation with depth. Vision models moved from hand-engineered feature pipelines toward end-to-end representation learning.

Many sequence systems used RNNs, LSTMs, or GRUs and could combine them into encoder-decoder models. Recurrent states accommodate inputs of different lengths, but the states still have to be updated in temporal order. Early fixed-vector translation models compressed the whole source sentence into one vector. Bahdanau and colleagues alleviated that bottleneck by letting the decoder assign a separate weight to each source position's encoded state at each output step. See the [original paper](SOURCE_NOTES.md#user-content-ref-bahdanau-2015).

## 0.4 Transformer Architecture and Pretraining Interfaces

The 2017 Transformer used attention and position-wise MLPs in place of recurrence in its backbone. During training, positions can be computed in parallel, and any pair allowed by the visibility rules can exchange information directly. Dense attention processes a number of position pairs quadratic in sequence length. A naive implementation also stores a score matrix of that size. Tiled algorithms can avoid materializing the whole matrix. The original Transformer added positional encodings to the inputs. See the [original paper](SOURCE_NOTES.md#user-content-ref-vaswani-2017) and [Chapter 3](ch03_attention_transformer_sequence_architectures.md).

The same attention components can serve different objectives. BERT uses information from both sides to fill in missing text. GPT learns to continue a prefix. [Chapter 4](ch04_pretrained_language_models.md) compares those objectives with ELMo, T5, and BART by asking what each model can read and what it must predict.

## 0.5 How Scaling Changed Training

With a fixed training compute budget, one can train a larger model on less data or let a smaller model see more. Scaling studies first measure loss across a range of model and dataset sizes, then estimate how to allocate the budget. The estimate depends on the models, data, and training recipe. To see whether the gains carry over to a particular task, measure the task itself. See [Compute-Optimal Training](SOURCE_NOTES.md#user-content-ref-hoffmann-2022).

## 0.6 From Foundation Models to Assistants and Reasoning Models

Causal language model pretraining learns continuation from a corpus. Instruction fine-tuning uses demonstrations to teach the model how to answer users. Reinforcement learning from human feedback can fit a reward model to human comparisons and then optimize a policy. DPO constructs an objective directly from preference pairs. [Chapter 5](ch05_post_training_alignment.md) explains how these signals enter the loss.

Test-time computation offers another way to improve results. A model can generate a longer intermediate process, sample several candidates, or call an executor or search procedure, then use a verification signal to choose among results. Mathematics, code, and other verifiable tasks are particularly well suited to this combination. Gains come from additional conditional computation. Whether the natural-language reasoning faithfully describes the internal mechanism is a separate question.

[Chapter 5](ch05_post_training_alignment.md) examines how training shapes model behavior. [Chapter 6](ch06_inference_efficiency_serving.md) covers the KV cache, quantization, speculative decoding, batching, and online serving. The distinction follows the objectives: one changes how the model behaves, and the other addresses its running costs.

## 0.7 Generative Media and Multimodal Models

When an image is the input, the model needs a representation it can use for prediction. ViT, for example, splits images into patches, and CLIP learns to match images with text. When an image is the output, the model has to generate the pixels or a complete latent representation. Adversarial training and iterative denoising are two ways to do so. See the chapters on [multimodal models](ch07_multimodal_models.md) and [generative media](ch08_generative_media_diffusion_flow.md).

## 0.8 World Models, Retrieval, and Agents Bring Models into Systems

Transient information has three common places to go. The current request can carry more tokens, retrieval can fetch evidence from an external corpus, and application memory can store conversation or task state. To trace why information appeared in an answer, first find how it entered, when it was updated, or where it was lost. See [Chapter 10](ch10_context_retrieval_memory.md).

World models learn environmental state and how it changes under actions. A video generator may predict visual outcomes. A model used for control must also support choosing actions, and an embodied system needs connections to sensors, an action space, feedback, and safety constraints. [Chapter 9](ch09_world_models_embodied_ai.md) discusses predictive representations, latent dynamics, and VLA models.

An agent is an action system built from a model, runtime, tools, memory, and an environment. The model proposes a tool call, the runtime parses and validates the arguments, and the permission layer decides whether to allow execution. The tool can change external state, and its result feeds the next round of context. Attributing all of this to the model hides which components handle state, permissions, and side effects. [Chapter 11](ch11_agents_tools_systems.md) examines that engineering.

Historical papers, time-sensitive technical reports, and protocol versions are listed in the [volume sources](SOURCE_NOTES.md).
