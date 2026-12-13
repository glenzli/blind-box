# Chapter 4: Pretrained Language Models: ELMo, BERT, GPT, and T5

In “open a bank account” and “sit on the river bank,” `bank` is spelled the same way but means something different. If `bank` is a single vocabulary entry, a static embedding assigns it fixed coordinates. A contextual model computes the representation at that position using the surrounding tokens.

The same sentence can train a model to continue text or train it to recover hidden words from the text on both sides of a gap. One way to understand the differences among ELMo, BERT, GPT, T5, and BART is to ask what each prediction position can see and what it has to recover.

<a id="section-4-1"></a><a id="user-content-section-4-1"></a>

## 4.1 A Common Notation for Pretraining

Let the tokenizer be

$$
T_\tau:\mathcal S\to V^*,
$$

It maps a raw string to a sequence of tokens from the finite vocabulary $V$. The parameters $\tau$ cover the vocabulary, normalization, pretokenization, special tokens, and tokenization rules. The neural network receives token IDs directly. Characters and meanings are mediated by those IDs. Changing the tokenizer changes sequence length, the unit being predicted, training cost, and how probabilities are stated.

A training example usually contains four kinds of objects.

1. Input tokens $\widetilde x$, which may come from the original text, a prefix, or corrupted text.
2. An attention mask $A$, which determines what each position can read.
3. Target tokens $y$.
4. A loss mask $m_t\in\{0,1\}$, or nonnegative weights, which determines which targets contribute to the loss.

For an autoregressive or encoder-decoder objective, assume there is at least one position with $m_t>0$. The token-normalized negative log-likelihood for one example is

$$
\mathcal L(\theta)
=-
\frac{1}{\sum_{t=1}^{q}m_t}
\sum_{t=1}^{q}
m_t\log p_\theta(y_t\mid y_{<t},\widetilde x;A).
$$

For encoder-only masked recovery, the corrupted input, visibility, and loss mask define the supervised positions. The attention mask determines which positions can be read in the forward pass. The loss mask determines which predictions enter the objective. Even if a position's direct loss is masked out, that position can still influence other predictions through attention and receive gradient contributions.

### 4.1.1 Cross-Entropy, Nats, and Perplexity

Using natural logarithms, average cross-entropy is measured in nats per token, and the corresponding perplexity is

$$
\operatorname{PPL}=\exp(\mathcal L).
$$

With an ordinary binary loss mask, this is the geometric mean of the inverse probabilities of the valid target tokens. For a corpus, add the negative log-probabilities of valid tokens, divide by their total count, then exponentiate. Hold the prediction task, context segmentation, and tokenization conventions fixed. Across tokenizers, one can normalize by byte or character on the same text with the same boundary conventions. Masked recovery predicts different conditional events, so exponentiation does not make its score directly comparable to a causal language model's PPL.

Suppose a training sequence has three prediction positions and a loss mask $(0,1,1)$. The model gives the correct target probabilities $1/2$ at the second position and $1/4$ at the third. The average loss is $-\bigl(\log(1/2)+\log(1/4)\bigr)/2=\tfrac32\log 2$, so perplexity is $2^{3/2}$. The first prediction is not scored. If the second position can read the first, the first position's representation can still affect this loss.

## 4.2 From a Document Collection to Training Batches

The pretraining objective specifies how to score an example. The data pipeline determines the training distribution. Take $K$ source distributions $\mathcal D_1,\ldots,\mathcal D_K$, with mixture weights $\alpha_k\ge0$ and $\sum_k\alpha_k=1$. The sampling distribution is

$$
\mathcal D=\sum_{k=1}^{K}\alpha_k\mathcal D_k.
$$

The weight $\alpha_k$ gives the probability of sampling each source during training. For example, if samples are equal-length blocks, increasing the code sampling fraction from one tenth to one fifth reduces the shares of other sources when the training token budget is fixed.

If copies of a press release fall into both training and validation, the validation loss may be artificially low. Splitting by document ID alone cannot prevent this overlap. One can find near-duplicates first and put each group on the same side. A formal evaluation should also check whether tasks or their answers appear in training material. Record the deduplication rules alongside the sampling recipe, since overly strict rules can also remove legitimate repetitions such as code boilerplate. See [Chapter 12](ch12_model_data_lifecycle.md) for source snapshots and deletion rules.

For studies of subword tokenization and corpus deduplication, see [Kudo and Richardson, 2018](SOURCE_NOTES.md#user-content-ref-kudo-sentencepiece-2018) and [Lee et al., 2022](SOURCE_NOTES.md#user-content-ref-lee-dedup-2022), respectively.

### 4.2.1 Packing and Document Boundaries

Let $a$ and $b$ be the token sequences of two documents. To increase the proportion of valid tokens, a system can pack both documents into a training block of length $n$. There are two different interpretations.

- Insert an end-of-document token between them and allow $b$ to read $a$. The model treats the preceding document as a random prefix.
- Apply a block-diagonal attention mask so the documents cannot see each other. Specify separately whether position IDs reset.

The two arrangements can yield identically shaped tensors while optimizing different conditional distributions. Padding tokens are normally hidden from valid positions and excluded from the loss. Sequence-boundary tokens, by contrast, are often valid prediction targets and need distinct treatment.

Equivalent training objectives before and after packing also require correct label shifting. Suppose the packed sequence is `A <eos> B`. Even if an attention mask separates the documents, using `B` as the target at the preceding `<eos>` position leaves cross-document supervision. Mask that label or insert an explicit start token in the second segment and use its position to predict `B`. The end-of-document token itself can still be a valid target.

## 4.3 The Optimization Loop and Numerical Implementation

Let the initial parameters be $\theta_0$, with $m_0=v_0=0$. For $s=1,2,\ldots$, let the token-normalized loss on batch $s$ be $\mathcal L_s$ and compute $g_s=\nabla_\theta\mathcal L_s(\theta_{s-1})$ at the parameters before the update. One common element-wise form of AdamW is

$$
m_s=\beta_1m_{s-1}+(1-\beta_1)g_s,
$$

$$
v_s=\beta_2v_{s-1}+(1-\beta_2)g_s^2,
$$

$$
\widehat m_s=\frac{m_s}{1-\beta_1^s},
\qquad
\widehat v_s=\frac{v_s}{1-\beta_2^s},
$$

$$
\theta_s
=(1-\eta_s\lambda)\theta_{s-1}
-\eta_s\frac{\widehat m_s}{\sqrt{\widehat v_s}+\varepsilon}.
$$

The last expression separates weight decay from the adaptive gradient update. Training recipes often omit decay for biases and normalization parameters. This is a parameter-group choice that the name AdamW leaves open.

When accumulating gradients, where normalization occurs changes the objective. Suppose two minibatches contain $1$ and $3$ valid tokens, with respective average gradients $g_1,g_2$. Giving all four tokens equal weight requires one update based on $(g_1+3g_2)/4$. Averaging directly as $(g_1+g_2)/2$ gives the only token in the first minibatch three times the weight of each token in the second.

To reproduce an experiment, also align the learning-rate schedule, precision, and gradient clipping, which directly affect the optimization path. [Activation recomputation](../appendices/learning-notes/a.6_backpropagation.md) trades computation for memory. The recomputed values must correspond to the same forward pass.

For decoupled weight decay, see [Loshchilov and Hutter, 2019](SOURCE_NOTES.md#user-content-ref-loshchilov-adamw-2019).

## 4.4 ELMo: Bidirectional Language Models as Feature Sources

### 4.4.1 From Static to Contextual Representations

Static methods such as Word2Vec and GloVe learn a mapping

$$
e:V\to\mathbb R^d,
$$

The same vocabulary entry $v\in V$ always receives the same vector $e(v)$. A contextual representation instead has the form

$$
h_t=F(x_{1:n},t),
$$

The same token ID can give different $h_t$ depending on context. This variation depends on the actual input and the visibility enforced by the mask.

ELMo maximizes the sum of the forward and backward language-model log-likelihoods. In the original implementation the two LSTMs have separate parameters, while token input representations and softmax parameters are shared between directions.

$$
p_{\rightarrow}(x_{1:n})
=\prod_{t=1}^{n}p(x_t\mid x_{<t}),
\qquad
p_{\leftarrow}(x_{1:n})
=\prod_{t=1}^{n}p(x_t\mid x_{>t}).
$$

The two LSTMs produce representations from several layers at position $t$. A downstream task learns a weighted combination of those layers, for example

$$
\operatorname{ELMo}_t
=\gamma\sum_{l=0}^{L}s_lh_{t,l},
\qquad
s_l=\frac{e^{a_l}}{\sum_je^{a_j}}.
$$

Here $h_{t,0}$ is the token input representation at position $t$, and for $l\ge1$, $h_{t,l}$ concatenates the layer-$l$ hidden states from both directions. The downstream task learns $s_l$ and $\gamma$. A typical use of the original ELMo freezes the pretrained network and uses its representations as downstream features. See [Peters et al., 2018](SOURCE_NOTES.md#user-content-ref-peters-2018).

<a id="section-4-2"></a>

## 4.5 BERT: Bidirectional Encoders and Masked Recovery

### 4.5.1 Inputs and Visibility

BERT uses a Transformer encoder. Its initial representation at input position $t$ adds the token, segment, and position embeddings:

$$
h_t^{(0)}
=e_{tok}(x_t)+e_{seg}(s_t)+e_{pos}(t).
$$

BERT lets a position read to both sides within the same encoder. ELMo runs separate recurrences in the two directions and combines their representations downstream.

### 4.5.2 Masked Language Modeling

Training takes a nonempty subset $M$ of eligible positions and constructs a corrupted input $\widetilde x$. The recovery loss is calculated only at the selected positions.

$$
\mathcal L_{\mathrm{MLM}}(\theta)
=-\frac{1}{|M|}\sum_{t\in M}
\log p_\theta(x_t\mid\widetilde x_{1:n}).
$$

The original BERT selects about 15% of tokens. Of the selected positions, it replaces 80% with `[MASK]`, replaces 10% with random tokens, and leaves 10% unchanged. The latter two choices reduce the mismatch that would result from always using `[MASK]` at selected positions during pretraining when the marker is absent downstream. Some difference between pretraining and use remains.

<img src="../../../vol-01/chapter_04/images/mlm_masking_strategy.png" width="75%" />

When several positions are masked at once, the usual loss uses the logarithm of

$$
\prod_{t\in M}p_\theta(x_t\mid\widetilde x)
$$

Conditioned on the same corrupted input, each position uses its own representation from the shared encoder for conditional classification. The product defines factorized recovery probabilities for that input. Assigning a joint probability to the full uncorrupted sequence requires a separate factorization. Classical position-wise pseudo-likelihood masks just one target at a time and conditions on every other true token. The objective here uses random corruption at several positions.

### 4.5.3 NSP and What an Ablation Can Show

The original BERT also uses Next Sentence Prediction. To create a positive example, take segment B immediately after segment A in the same document. To create a negative example, draw a random segment from the corpus. The balanced labels record how the examples were constructed. RoBERTa compared several ways of organizing input with and without NSP, and also reported overall results under a larger data, batch, and training recipe. To interpret the effect of NSP, check the ablation of the objective and the effect of the full recipe separately.

Fine-tuning typically updates the task head and encoder parameters together. Pretraining reduces the cost of learning representations from scratch for each downstream task. Factual accuracy in the corpus, reduced bias, and a stable deployment distribution require separate evidence. See [Devlin et al., 2018](SOURCE_NOTES.md#user-content-ref-devlin-2018) and [Liu et al., 2019](SOURCE_NOTES.md#user-content-ref-liu-roberta-2019).

<a id="section-4-3"></a>

## 4.6 GPT: Causal Language Models and Sequence Generation

### 4.6.1 The Chain Rule, Shifted Labels, and Teacher Forcing

A decoder-only Transformer applies the probability chain rule to a sequence:

$$
p_\theta(x_{1:n})
=\prod_{t=1}^{n}p_\theta(x_t\mid x_{<t}),
$$

This is the probability of producing the first $n$ tokens given a starting condition. If $x_{1:n}$ is a complete variable-length sequence that ends at that point on its own, one usually multiplies by the probability of the end token there or includes it in the sequence. If the service forces a fixed-length stop, state the stopping rule.

The corresponding negative log-likelihood is

$$
\mathcal L_{\mathrm{AR}}(\theta)
=-\frac{1}{\sum_tm_t}
\sum_{t=1}^{n}m_t
\log p_\theta(x_t\mid x_{<t}).
$$

An implementation shifts the same sequence by one position, as in this example.

| Position | 0 | 1 | 2 |
| --- | --- | --- | --- |
| Model input | `<bos>` | `A` | `B` |
| Training label | `A` | `B` | `<eos>` |

The hidden state at position 1 can read only `<bos>, A` and is compared with label `B`. All true prefixes are already given during training, a practice called teacher forcing. During inference, the prefix includes tokens generated by the model, so a mistake can change later conditional distributions. A causal mask by itself cannot eliminate this difference between the training and generation prefix distributions.

Keep the zero-based positions from the table. With no padding, every BERT position can read $\{0,1,2\}$. The three positions in causal GPT can read $\{0\}$, $\{0,1\}$, and $\{0,1,2\}$, respectively. Visibility constrains the input representations. The supervised labels still follow the shift shown in the table.

### 4.6.2 From Task Fine-Tuning to In-Context Learning

GPT-1 demonstrated generative pretraining followed by task-specific fine-tuning. GPT-2 studied how task descriptions and context could elicit behavior more systematically. GPT-3 demonstrated zero-shot, one-shot, and few-shot in-context learning at larger scale. The causal objective connects all three. Model and data scale, training recipes, and task interfaces changed.

In-context learning uses examples in the current token sequence to alter the conditional computation, typically leaving model weights unchanged during the request. A model may infer a label mapping, a format, or a local task from demonstrations, or it may reuse superficial patterns. Label reversals, semantic substitutions, and reordered examples can help distinguish these possibilities.

For GPT-1 through GPT-3, see [Radford et al., 2018](SOURCE_NOTES.md#user-content-ref-radford-2018), [Radford et al., 2019](SOURCE_NOTES.md#user-content-ref-radford-2019), and [Brown et al., 2020](SOURCE_NOTES.md#user-content-ref-brown-2020).

### 4.6.3 Scaling with a Fixed Compute Budget

Within a fixed model family, data distribution, and training regime, validation loss can often be approximated by an empirical power law:

$$
\mathcal L(N,D)
\approx\mathcal L_\infty+aN^{-\alpha}+bD^{-\beta},
$$

Here $N$ is the non-embedding parameter count and $D$ is the number of training tokens. Exact definitions vary by study. The total training compute for a dense Transformer can be approximated by

$$
C\approx\kappa ND,
$$

The factor $\kappa$ incorporates the costs of forward passes, backward passes, and specific operations. It can be treated as approximately constant when the architecture family, major operations, and training lengths are fixed enough. In this compute model, substitute $D=C/(\kappa N)$ and differentiate with respect to $N$. With positive $a,b,\alpha,\beta$, an interior optimum satisfies

$$
\alpha aN^{-\alpha}=\beta bD^{-\beta}.
$$

In the continuous approximation, the optimal compute exponents for $N$ and $D$ are therefore $\beta/(\alpha+\beta)$ and $\alpha/(\alpha+\beta)$, respectively. Available model sizes and data bring additional constraints. Kaplan and colleagues and Hoffmann and colleagues used different experimental ranges and fits. Within their chosen range, Hoffmann and colleagues found that optimal model size and the number of training tokens grow at roughly the same rate as compute increases. If architecture, sequence length, data quality, or optimization recipe change, re-estimate the empirical relationship.

<img src="../../../vol-01/chapter_04/images/scaling_law_plot.png" width="80%" />

Smooth change in average loss does not ensure smooth change in each behavior metric. Prompt formatting, post-training, evaluation contamination, tool use, and test-time computation can all affect the observations. See [Kaplan et al., 2020](SOURCE_NOTES.md#user-content-ref-kaplan-2020) and [Hoffmann et al., 2022](SOURCE_NOTES.md#user-content-ref-hoffmann-2022).

### 4.6.4 Turning a Foundation Model into an Assistant

Causal pretraining teaches a model to assign probabilities to continuations of a prefix. Interpreting a natural-language prefix as an instruction to follow, refusing unsafe requests, acknowledging uncertainty, and reliably using a required format are additional capabilities. Demonstration fine-tuning, preference optimization, and safety training therefore form a separate post-training stage, the subject of Chapter 5.

<a id="section-4-4"></a>

## 4.7 T5 and BART: The Encoder-Decoder Approach to Conditional Generation

### 4.7.1 Conditional Sequence Models

An encoder-decoder Transformer first encodes input $x$ as $H=\operatorname{Enc}_\theta(x)$. The decoder reads $H$ through cross-attention and factorizes the output as

$$
p_\theta(y\mid x)
=\prod_{t=1}^{m}p_\theta(y_t\mid y_{<t},H).
$$

As before, the decoder is trained with right-shifted true targets as input. The encoder can read the full input in both directions, decoder self-attention remains causal, and cross-attention can read every valid encoder position.

### 4.7.2 Span Corruption in T5

Choose nonoverlapping contiguous spans $s_1,\ldots,s_k$ from the original sequence. In the objective illustrated in Figure 2 of the original T5 paper, the input replaces each span with a unique sentinel token.

$$
\widetilde x
=\operatorname{replace}
(x,s_i\mapsto\langle z_i\rangle),
$$

The target concatenates the original spans in their original order as

$$
y=\langle z_1\rangle s_1
\langle z_2\rangle s_2\cdots
\langle z_k\rangle s_k
\langle z_{k+1}\rangle.
$$

The unique sentinels identify the missing span boundaries and their positions. The decoder generates the consecutive tokens in each span. The encoder can read the retained text on both sides of the gap. The table uses `<X>` and `<Y>` for the two spans. The paper's target sequence has an additional final sentinel `<Z>`.

| Data | Token sequence |
| :--- | :--- |
| Original sentence | `The cute dog runs in the park .` |
| Input | `The <X> runs in the <Y> .` |
| Target | `<X> cute dog <Y> park <Z>` |

To check the example, match the markers in the target and fill `cute dog` and `park` back into `<X>` and `<Y>` in the input, respectively. This restores the original sentence. The sentinel `<Z>` ends the last missing span in the target.

T5 further unifies classification, translation, summarization, and other tasks under a text-to-text interface. A shared interface reduces the need for task-specific output heads. Data distributions, loss weights, and evaluation standards can still vary across tasks.

### 4.7.3 Denoising Reconstruction in BART

BART samples a corrupted input from a noise distribution $q(\widetilde x\mid x)$, then optimizes

$$
\mathbb E_{x\sim\mathcal D}
\mathbb E_{\widetilde x\sim q(\cdot\mid x)}
[-\log p_\theta(x\mid\widetilde x)].
$$

Noise can include token masking, deletion, text infilling, and sentence permutation. The noise process determines how much information remains visible during training. BART's reconstruction target also includes many positions already visible in the input. See [Raffel et al., 2020](SOURCE_NOTES.md#user-content-ref-raffel-2020) and [Lewis et al., 2019/2020](SOURCE_NOTES.md#user-content-ref-lewis-bart-2019).

## 4.8 Comparing Models by Information Flow

| Architecture | Visibility during training | Objective factors | Native interface |
| --- | --- | --- | --- |
| Bidirectional RNN feature model | Separate recurrences in the two directions | A language model in each direction | Contextual features |
| Transformer encoder | Bidirectional within the input | Conditional classification at selected positions | Full-sequence encoding and task heads |
| Transformer decoder | Current prefix only | Chain factorization of the full sequence | Open-ended autoregressive generation |
| Encoder-decoder | Bidirectional input, causal output | Chain factorization of targets given the input | Input-to-output transformation |

One training recipe can combine several objectives or masks. To make comparisons, ask what each position can read, what it predicts, and how its prediction enters the loss. Once a model can continue text, it can write several fluent replies to the same request. Making the better-suited answers more common is a job for post-training.

The [volume sources](SOURCE_NOTES.md) collect the work on ELMo, BERT, RoBERTa, GPT, T5, BART, AdamW, data deduplication, and compute-optimal training cited here.
