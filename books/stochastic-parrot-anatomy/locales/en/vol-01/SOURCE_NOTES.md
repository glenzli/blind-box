# References and Bibliography

This bibliography gathers the classic papers, foundational books, technical reports, and protocol specifications cited in the book by topic. Entries after 2024 on models, products, and protocols that may still change were checked through **July 12, 2026**. Verification dates for changing documentation indicate what this book checked, and may differ from paper publication dates.

## 1. Foundations

<a id="ref-mcculloch-pitts-1943"></a>
*   **[McCulloch & Pitts, 1943]** *A Logical Calculus of the Ideas Immanent in Nervous Activity*. (Introduction of the McCulloch–Pitts neuron model)
<a id="ref-turing-1950"></a><a id="user-content-ref-turing-1950"></a>
*   **[Turing, 1950]** [*Computing Machinery and Intelligence*](https://doi.org/10.1093/mind/LIX.236.433). (Recasts the question of whether machines can think as the imitation game)
<a id="ref-dartmouth-1955"></a><a id="user-content-ref-dartmouth-1955"></a>
*   **[McCarthy et al., 1955]** [*A Proposal for the Dartmouth Summer Research Project on Artificial Intelligence*](http://www-formal.stanford.edu/jmc/history/dartmouth/dartmouth.html). (Proposal for the summer research project on artificial intelligence)
<a id="ref-rosenblatt-1958"></a><a id="user-content-ref-rosenblatt-1958"></a>
*   **[Rosenblatt, 1958]** [*The Perceptron: A Probabilistic Model for Information Storage and Organization in the Brain*](https://doi.org/10.1037/h0042519). (The historical perceptron model)
<a id="ref-novikoff-1962"></a>
*   **[Novikoff, 1962]** [*On Convergence Proofs for Perceptrons*](https://cs.uwaterloo.ca/~y328yu/classics/novikoff.pdf). (The classic proof of the perceptron mistake bound)
<a id="ref-minsky-papert-1969"></a><a id="user-content-ref-minsky-papert-1969"></a>
*   **[Minsky & Papert, 1969]** [*Perceptrons*](https://mitpress.mit.edu/9780262534772/perceptrons/). (The representational limits of perceptrons. The link is to the publisher's page for the expanded edition)
<a id="ref-rumelhart-1986"></a>
*   **[Rumelhart, Hinton & Williams, 1986]** *Learning representations by back-propagating errors*. (A classic application of backpropagation)
<a id="ref-cybenko-1989"></a>
*   **[Cybenko, 1989]** [*Approximation by Superpositions of a Sigmoidal Function*](https://doi.org/10.1007/BF02551274). (A uniform approximation theorem for continuous sigmoidal, discriminatory activations)
<a id="ref-hornik-1991"></a>
*   **[Hornik, 1991]** [*Approximation Capabilities of Multilayer Feedforward Networks*](https://doi.org/10.1016/0893-6080(91)90009-T). (An extension of the approximation results for feed-forward networks)
<a id="ref-leshno-1993"></a>
*   **[Leshno et al., 1993]** [*Multilayer Feedforward Networks with a Nonpolynomial Activation Function Can Approximate Any Function*](https://doi.org/10.1016/S0893-6080(05)80131-5). (Characterizes the condition on nonpolynomial activations)
<a id="ref-cortes-vapnik-1995"></a>
*   **[Cortes & Vapnik, 1995]** [*Support-Vector Networks*](https://doi.org/10.1007/BF00994018). (Soft-margin support vector machines)
<a id="ref-breiman-2001"></a>
*   **[Breiman, 2001]** [*Random Forests*](https://doi.org/10.1023/A:1010933404324). (Random forests)
<a id="ref-friedman-2001"></a>
*   **[Friedman, 2001]** [*Greedy Function Approximation: A Gradient Boosting Machine*](https://doi.org/10.1214/aos/1013203451). (Gradient boosting)

### 1.1 Statistical Learning and Stochastic Approximation

<a id="ref-robbins-monro-1951"></a>
*   **[Robbins & Monro, 1951]** [*A Stochastic Approximation Method*](https://doi.org/10.1214/aoms/1177729586). (The framework of stochastic approximation with decaying step sizes)
<a id="ref-hoeffding-1963"></a>
*   **[Hoeffding, 1963]** [*Probability Inequalities for Sums of Bounded Random Variables*](https://doi.org/10.1080/01621459.1963.10500830). (Concentration inequalities for bounded independent random variables)
<a id="ref-vapnik-chervonenkis-1971"></a>
*   **[Vapnik & Chervonenkis, 1971]** [*On the Uniform Convergence of Relative Frequencies of Events to Their Probabilities*](https://doi.org/10.1137/1116025). (VC dimension and uniform convergence)
<a id="ref-sauer-1972"></a>
*   **[Sauer, 1972]** [*On the Density of Families of Sets*](https://doi.org/10.1016/0097-3165(72)90019-2). (A combinatorial upper bound on the growth function)

### 1.2 Optimization, Initialization, and Regularization

<a id="ref-glorot-bengio-2010"></a>
*   **[Glorot & Bengio, 2010]** [*Understanding the difficulty of training deep feedforward neural networks*](https://proceedings.mlr.press/v9/glorot10a.html). (Xavier initialization and signal scale)
<a id="ref-he-initialization-2015"></a>
*   **[He et al., 2015]** [*Delving Deep into Rectifiers*](https://arxiv.org/abs/1502.01852). (Initialization adapted to rectifiers)
<a id="ref-dropout-2014"></a>
*   **[Srivastava et al., 2014]** [*Dropout: A Simple Way to Prevent Neural Networks from Overfitting*](https://jmlr.org/papers/v15/srivastava14a.html). (dropout)
<a id="ref-adam-2014"></a>
*   **[Kingma & Ba, 2014]** [*Adam: A Method for Stochastic Optimization*](https://arxiv.org/abs/1412.6980). (Adam)
<a id="ref-adamw-2019"></a>
*   **[Loshchilov & Hutter, 2019]** [*Decoupled Weight Decay Regularization*](https://arxiv.org/abs/1711.05101). (AdamW and decoupled weight decay)

## 2. Convolutional Neural Networks (CNNs)

<a id="ref-lecun-1998"></a>
*   **[LeCun et al., 1998]** *Gradient-based learning applied to document recognition*. (LeNet-5)
<a id="ref-krizhevsky-2012"></a>
*   **[Krizhevsky et al., 2012]** *ImageNet Classification with Deep Convolutional Neural Networks*. (AlexNet)
*   **[Simonyan & Zisserman, 2014]** *Very Deep Convolutional Networks for Large-Scale Image Recognition*. (VGGNet)
<a id="ref-he-resnet-2016"></a>
*   **[He et al., 2016]** *Deep Residual Learning for Image Recognition*. (ResNet and residual connections)

## 3. Sequence Models and RNNs

<a id="ref-lstm-1997"></a>
*   **[Hochreiter & Schmidhuber, 1997]** *Long Short-Term Memory*. (Introduction of LSTM)
<a id="ref-cho-gru-2014"></a>
*   **[Cho et al., 2014]** *Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation*. (GRU and sequence-to-sequence learning)
<a id="ref-bahdanau-2015"></a><a id="user-content-ref-bahdanau-2015"></a>
*   **[Bahdanau, Cho & Bengio, 2015]** [*Neural Machine Translation by Jointly Learning to Align and Translate*](https://arxiv.org/abs/1409.0473). (2014 preprint, ICLR 2015. Additive attention and soft alignment in §3.1)
*   **[Luong, Pham & Manning, 2015]** [*Effective Approaches to Attention-based Neural Machine Translation*](https://arxiv.org/abs/1508.04025). (Multiplicative attention)
<a id="ref-peters-2018"></a><a id="user-content-ref-peters-2018"></a>
*   **[Peters et al., 2018]** [*Deep Contextualized Word Representations*](https://aclanthology.org/N18-1202/). (ELMo. Bidirectional training, parameter sharing, and downstream layer combinations in `3.1–3.2)

## 4. Transformers and Pretrained Language Models

<a id="ref-vaswani-2017"></a><a id="user-content-ref-vaswani-2017"></a>
*   **[Vaswani et al., 2017]** [*Attention Is All You Need*](https://papers.neurips.cc/paper/7181-attention-is-all-you-need). (The Transformer architecture, post-norm in §3.1, and sinusoidal position encodings in §3.5)
*   **[Ba, Kiros & Hinton, 2016]** [*Layer Normalization*](https://arxiv.org/abs/1607.06450). (LayerNorm)
<a id="ref-zhang-rmsnorm-2019"></a><a id="user-content-ref-zhang-rmsnorm-2019"></a>
*   **[Zhang & Sennrich, 2019]** [*Root Mean Square Layer Normalization*](https://arxiv.org/abs/1910.07467). (RMSNorm)
<a id="ref-shazeer-glu-2020"></a><a id="user-content-ref-shazeer-glu-2020"></a>
*   **[Shazeer, 2020]** [*GLU Variants Improve Transformer*](https://arxiv.org/abs/2002.05202). (GLU, GEGLU, and SwiGLU variants)
<a id="ref-shazeer-mqa-2019"></a><a id="user-content-ref-shazeer-mqa-2019"></a>
*   **[Shazeer, 2019]** [*Fast Transformer Decoding: One Write-Head is All You Need*](https://arxiv.org/abs/1911.02150). (Multi-Query Attention)
<a id="ref-ainslie-gqa-2023"></a><a id="user-content-ref-ainslie-gqa-2023"></a>
*   **[Ainslie et al., 2023]** [*GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*](https://arxiv.org/abs/2305.13245). (Grouped-Query Attention)
<a id="ref-su-rope-2021"></a><a id="user-content-ref-su-rope-2021"></a>
*   **[Su et al., 2021]** [*RoFormer: Enhanced Transformer with Rotary Position Embedding*](https://arxiv.org/abs/2104.09864). (RoPE)
*   **[Chen et al., 2023]** [*Extending Context Window of Large Language Models via Positional Interpolation*](https://arxiv.org/abs/2306.15595). (Position interpolation and context extension)
*   **[Liu et al., 2023]** [*Ring Attention with Blockwise Transformers for Near-Infinite Context*](https://arxiv.org/abs/2310.01889). (Distributed attention for long contexts)
*   **[Child et al., 2019]** [*Generating Long Sequences with Sparse Transformers*](https://arxiv.org/abs/1904.10509). (Sparse attention and long-sequence generation)
<a id="ref-dao-flashattention-2022"></a><a id="user-content-ref-dao-flashattention-2022"></a>
*   **[Dao et al., 2022]** [*FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*](https://arxiv.org/abs/2205.14135). (I/O-aware exact attention)
*   **[Dao, 2023]** [*FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*](https://arxiv.org/abs/2307.08691). (Attention kernels with increased parallelism)
<a id="ref-switch-transformer-2021"></a><a id="user-content-ref-switch-transformer-2021"></a>
*   **[Fedus, Zoph & Shazeer, 2021/2022]** [*Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity*](https://jmlr.org/papers/v23/21-0998.html). (2021 preprint and 2022 journal version. Top-1 gating, capacity, and load-balancing loss in §2)
<a id="ref-gu-mamba-2023"></a><a id="user-content-ref-gu-mamba-2023"></a>
*   **[Gu & Dao, 2023]** [*Mamba: Linear-Time Sequence Modeling with Selective State Spaces*](https://arxiv.org/abs/2312.00752). (Selective state space models)
<a id="ref-dao-gu-mamba2-2024"></a><a id="user-content-ref-dao-gu-mamba2-2024"></a>
*   **[Dao & Gu, 2024]** [*Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality*](https://arxiv.org/abs/2405.21060). (Mamba-2 and a unified perspective on SSMs and attention)
<a id="ref-devlin-2018"></a><a id="user-content-ref-devlin-2018"></a>
*   **[Devlin et al., 2018/2019]** [*BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*](https://aclanthology.org/N19-1423/). (2018 preprint, NAACL 2019. MLM and NSP in §3.1)
<a id="ref-liu-roberta-2019"></a><a id="user-content-ref-liu-roberta-2019"></a>
*   **[Liu et al., 2019]** [*RoBERTa: A Robustly Optimized BERT Pretraining Approach*](https://arxiv.org/abs/1907.11692). (Removing NSP and changing the data and training recipe together)
<a id="ref-radford-2018"></a><a id="user-content-ref-radford-2018"></a>
*   **[Radford et al., 2018]** [*Improving Language Understanding by Generative Pre-Training*](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf). (GPT-1)
<a id="ref-radford-2019"></a><a id="user-content-ref-radford-2019"></a>
*   **[Radford et al., 2019]** [*Language Models are Unsupervised Multitask Learners*](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf). (GPT-2)
<a id="ref-brown-2020"></a><a id="user-content-ref-brown-2020"></a>
*   **[Brown et al., 2020]** [*Language Models are Few-Shot Learners*](https://arxiv.org/abs/2005.14165). (GPT-3)
<a id="ref-raffel-2020"></a><a id="user-content-ref-raffel-2020"></a>
*   **[Raffel et al., 2020]** [*Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer*](https://www.jmlr.org/papers/v21/20-074.html). (T5. The sentinel-token objective in §3.1.4 and Figure 2)
<a id="ref-lewis-bart-2019"></a><a id="user-content-ref-lewis-bart-2019"></a>
*   **[Lewis et al., 2019/2020]** [*BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation, Translation, and Comprehension*](https://aclanthology.org/2020.acl-main.703/). (2019 preprint, ACL 2020. Corruption processes and the reconstruction objective in §2)
<a id="ref-kudo-sentencepiece-2018"></a><a id="user-content-ref-kudo-sentencepiece-2018"></a>
*   **[Kudo & Richardson, 2018]** [*SentencePiece: A simple and language independent subword tokenizer and detokenizer for Neural Text Processing*](https://aclanthology.org/D18-2012/). (A subword tokenizer trained from raw sentences)
<a id="ref-loshchilov-adamw-2019"></a><a id="user-content-ref-loshchilov-adamw-2019"></a>
*   **[Loshchilov & Hutter, 2019]** [*Decoupled Weight Decay Regularization*](https://arxiv.org/abs/1711.05101). (AdamW and decoupled weight decay)
<a id="ref-lee-dedup-2022"></a><a id="user-content-ref-lee-dedup-2022"></a>
*   **[Lee et al., 2022]** [*Deduplicating Training Data Makes Language Models Better*](https://aclanthology.org/2022.acl-long.577/). (Training corpora and train-test duplication)

## 5. Large Model Alignment and Optimization

*   **[Wei et al., 2021]** *Finetuned Language Models Are Zero-Shot Learners*. (FLAN and instruction fine-tuning)
<a id="ref-ouyang-2022"></a><a id="user-content-ref-ouyang-2022"></a>
*   **[Ouyang et al., 2022]** [*Training language models to follow instructions with human feedback*](https://arxiv.org/abs/2203.02155). (InstructGPT as an application of RLHF)
<a id="ref-schulman-ppo-2017"></a><a id="user-content-ref-schulman-ppo-2017"></a>
*   **[Schulman et al., 2017]** [*Proximal Policy Optimization Algorithms*](https://arxiv.org/abs/1707.06347). (The PPO algorithm)
*   **[Amodei et al., 2016]** [*Concrete Problems in AI Safety*](https://arxiv.org/abs/1606.06565). (Reward hacking, negative side effects, and safety problems)
<a id="ref-rafailov-dpo-2023"></a><a id="user-content-ref-rafailov-dpo-2023"></a>
*   **[Rafailov et al., 2023]** [*Direct Preference Optimization: Your Language Model is Secretly a Reward Model*](https://arxiv.org/abs/2305.18290). (DPO)
*   **[Li & Liang, 2021]** [*Prefix-Tuning: Optimizing Continuous Prompts for Generation*](https://arxiv.org/abs/2101.00190). (Per-layer prefix parameters)
*   **[Lester, Al-Rfou & Constant, 2021]** [*The Power of Scale for Parameter-Efficient Prompt Tuning*](https://arxiv.org/abs/2104.08691). (Soft prompts at the input layer)
<a id="ref-hu-lora-2021"></a><a id="user-content-ref-hu-lora-2021"></a>
*   **[Hu et al., 2021]** [*LoRA: Low-Rank Adaptation of Large Language Models*](https://arxiv.org/abs/2106.09685). (LoRA)
<a id="ref-dettmers-qlora-2023"></a><a id="user-content-ref-dettmers-qlora-2023"></a>
*   **[Dettmers et al., 2023]** [*QLoRA: Efficient Finetuning of Quantized LLMs*](https://arxiv.org/abs/2305.14314). (QLoRA)
*   **[Frantar et al., 2022]** [*GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*](https://arxiv.org/abs/2210.17323). (GPTQ weight quantization)
*   **[Xiao et al., 2022]** [*SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models*](https://arxiv.org/abs/2211.10438). (Smoothing for activation and weight quantization)
*   **[Lin et al., 2023]** [*AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration*](https://arxiv.org/abs/2306.00978). (AWQ hybrid and protective quantization)
<a id="ref-kaplan-2020"></a><a id="user-content-ref-kaplan-2020"></a>
*   **[Kaplan et al., 2020]** [*Scaling Laws for Neural Language Models*](https://arxiv.org/abs/2001.08361). (Scaling laws)
<a id="ref-hoffmann-2022"></a><a id="user-content-ref-hoffmann-2022"></a>
*   **[Hoffmann et al., 2022]** [*Training Compute-Optimal Large Language Models*](https://arxiv.org/abs/2203.15556). (Model size and training-token allocation under a fixed compute budget)
<a id="ref-kwon-pagedattention-2023"></a><a id="user-content-ref-kwon-pagedattention-2023"></a>
*   **[Kwon et al., 2023]** [*Efficient Memory Management for Large Language Model Serving with PagedAttention*](https://arxiv.org/abs/2309.06180). (PagedAttention and vLLM)
*   **[DeepSeek-AI, 2024]** [*DeepSeek-V3 Technical Report*](https://arxiv.org/abs/2412.19437). (MLA, MoE, and efficient training)
*   **[DeepSeek-AI, 2025]** [*Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention*](https://arxiv.org/abs/2502.11089). (NSA, hardware-aligned trainable sparse attention)
*   **[DeepSeek-AI, 2025]** [*DeepSeek-V3.2-Exp: Boosting Long-Context Efficiency with DeepSeek Sparse Attention*](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp). (An experimental model for long-context efficiency with DSA)
*   **[Zhou et al., 2026]** [*MISA: Mixture of Indexer Sparse Attention for Long-Context LLM Inference*](https://arxiv.org/abs/2605.07363). (Independent follow-up research on speeding up routing along the attention-head axis in a DSA indexer. The paper is by a team outside DeepSeek)
<a id="ref-shao-deepseekmath-2024"></a><a id="user-content-ref-shao-deepseekmath-2024"></a>
*   **[Shao et al., 2024]** [*DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*](https://arxiv.org/abs/2402.03300). (Introduction of GRPO)
<a id="ref-deepseek-r1-2025"></a><a id="user-content-ref-deepseek-r1-2025"></a>
*   **[DeepSeek-AI, 2025]** [*DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*](https://arxiv.org/abs/2501.12948). (Reasoning models, GRPO, and RL post-training)
*   **[DeepSeek-AI, 2025]** [*DeepSeek-OCR: Contexts Optical Compression*](https://arxiv.org/abs/2510.18234). (An “initial investigation,” in the authors' terms, into visual token compression and OCR reconstruction. The findings are specific to this setting)
*   **[Cheng et al., 2026]** [*Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models*](https://arxiv.org/abs/2601.07372). (Engram, hash-addressed n-gram embeddings and conditional memory within a layer)
<a id="ref-openai-o1-2024"></a>
*   **[OpenAI, 2024]** [*Learning to Reason with LLMs*](https://openai.com/index/learning-to-reason-with-llms/). (A public account of o1, reinforcement learning, and test-time computation)
*   **[Dubey et al., 2024]** [*The Llama 3 Herd of Models*](https://arxiv.org/abs/2407.21783). (Technical report on open-weight models, pretraining, and post-training)
*   **[OpenAI, 2026-07-09]** [*Introducing GPT-5.6*](https://openai.com/index/gpt-5-6/). (GPT-5.6 Sol, Terra, and Luna had reached general availability. See the release page for capabilities such as image input. Verified on 2026-07-12)
*   **[DeepSeek, 2026]** [*DeepSeek API Change Log*](https://api-docs.deepseek.com/updates) and [*Models and Pricing*](https://api-docs.deepseek.com/quick_start/pricing). (Official API identifiers `deepseek-v4-pro` and `deepseek-v4-flash`. Verified on 2026-07-12)
<a id="ref-hinton-distillation-2015"></a><a id="user-content-ref-hinton-distillation-2015"></a>
*   **[Hinton et al., 2015]** [*Distilling the Knowledge in a Neural Network*](https://arxiv.org/abs/1503.02531). (Knowledge distillation, temperature, and gradient scaling in §2)
*   **[Wang et al., 2022]** [*Self-Instruct: Aligning Language Models with Self-Generated Instructions*](https://arxiv.org/abs/2212.10560). (Synthetic instruction data)
<a id="ref-tofu-unlearning-2024"></a><a id="user-content-ref-tofu-unlearning-2024"></a>
*   **[Maini et al., 2024]** [*TOFU: A Task of Fictitious Unlearning for LLMs*](https://openreview.net/forum?id=q0eyIBnE2t). (Forget and retain sets for fictitious personal information, evaluation on multiple metrics, and a retraining reference. Exact unlearning under arbitrary observations would require a separate guarantee)
<a id="ref-guo-certified-removal-2020"></a><a id="user-content-ref-guo-certified-removal-2020"></a>
*   **[Guo et al., 2020]** [*Certified Data Removal from Machine Learning Models*](https://proceedings.mlr.press/v119/guo20c.html). (A definition of certified removal relative to the retraining output distribution and a mechanism for linear classifiers)
<a id="ref-mitchell-model-cards-2019"></a><a id="user-content-ref-mitchell-model-cards-2019"></a>
*   **[Mitchell et al., 2019]** [*Model Cards for Model Reporting*](https://arxiv.org/abs/1810.03993). (Structured release documentation for model use, evaluation conditions, differences across groups, and limitations)
<a id="ref-gebru-datasheets-2021"></a><a id="user-content-ref-gebru-datasheets-2021"></a>
*   **[Gebru et al., 2021]** [*Datasheets for Datasets*](https://arxiv.org/abs/1803.09010). (A structured framework for documenting dataset motivation, composition, collection, processing, uses, and maintenance)
*   **[Bai et al., 2022]** [*Constitutional AI: Harmlessness from AI Feedback*](https://arxiv.org/abs/2212.08073). (AI feedback and safety post-training)
*   **[Korbak et al., 2025]** [*Chain of Thought Monitorability: A New and Fragile Opportunity for AI Safety*](https://arxiv.org/abs/2507.11473). (Chain-of-thought monitoring and risks of safety training)
*   **[Wortsman et al., 2022]** [*Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time*](https://arxiv.org/abs/2203.05482). (Weight averaging and model merging)
*   **[Ilharco et al., 2022]** [*Editing Models with Task Arithmetic*](https://arxiv.org/abs/2212.04089). (Task vectors and model editing)
*   **[Yadav et al., 2023]** [*TIES-Merging: Resolving Interference When Merging Models*](https://arxiv.org/abs/2306.01708). (Handling interference in model merging)
*   **[Yu et al., 2023]** [*Language Models are Super Mario: Absorbing Abilities from Homologous Models as a Free Lunch*](https://arxiv.org/abs/2311.03099). (DARE and model merging)
<a id="ref-leviathan-speculative-2023"></a><a id="user-content-ref-leviathan-speculative-2023"></a>
*   **[Leviathan et al., 2023]** [*Fast Inference from Transformers via Speculative Decoding*](https://proceedings.mlr.press/v202/leviathan23a.html). (ICML 2023. Rejection correction and distribution preservation in §2.3, Algorithm 1, and Appendix A)
*   **[Cai et al., 2024]** [*Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads*](https://arxiv.org/abs/2401.10774). (Multiple decoding heads for faster inference)
*   **[Li et al., 2024]** [*EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty*](https://arxiv.org/abs/2401.15077). (Feature-level speculative decoding)

## 6. Multimodal Models and Agents

<a id="ref-dosovitskiy-2020"></a><a id="user-content-ref-dosovitskiy-2020"></a>
*   **[Dosovitskiy et al., 2020]** [*An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*](https://arxiv.org/abs/2010.11929). (ViT)
<a id="ref-radford-clip-2021"></a><a id="user-content-ref-radford-clip-2021"></a>
*   **[Radford et al., 2021]** [*Learning Transferable Visual Models From Natural Language Supervision*](https://arxiv.org/abs/2103.00020). (CLIP)
<a id="ref-van-den-oord-2018"></a>
*   **[van den Oord, Li & Vinyals, 2018]** [*Representation Learning with Contrastive Predictive Coding*](https://arxiv.org/abs/1807.03748). (InfoNCE and contrastive predictive coding)
<a id="ref-liu-llava-2023"></a><a id="user-content-ref-liu-llava-2023"></a>
*   **[Liu et al., 2023]** [*Visual Instruction Tuning*](https://arxiv.org/abs/2304.08485). (LLaVA)
<a id="ref-alayrac-flamingo-2022"></a><a id="user-content-ref-alayrac-flamingo-2022"></a>
*   **[Alayrac et al., 2022]** [*Flamingo: a Visual Language Model for Few-Shot Learning*](https://arxiv.org/abs/2204.14198). (A Perceiver Resampler and gated cross-attention between frozen visual and language components, with training on interleaved images and text)
<a id="ref-li-blip2-2023"></a><a id="user-content-ref-li-blip2-2023"></a>
*   **[Li et al., 2023]** [*BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models*](https://proceedings.mlr.press/v202/li23q.html). (ICML 2023. The query transformer and two-stage training in `3.1–3.3)
<a id="ref-radford-whisper-2022"></a><a id="user-content-ref-radford-whisper-2022"></a>
*   **[Radford et al., 2022/2023]** [*Robust Speech Recognition via Large-Scale Weak Supervision*](https://proceedings.mlr.press/v202/radford23a.html). (2022 preprint, ICML 2023. Log-Mel features and the encoder-decoder architecture in §2.2)
<a id="ref-kingma-vae-2013"></a>
*   **[Kingma & Welling, 2013]** [*Auto-Encoding Variational Bayes*](https://arxiv.org/abs/1312.6114). (The evidence lower bound, reparameterized estimation, and the variational autoencoder)
<a id="ref-goodfellow-gan-2014"></a>
*   **[Goodfellow et al., 2014]** [*Generative Adversarial Nets*](https://arxiv.org/abs/1406.2661). (The original GAN minimax objective, optimal discriminator, and Jensen–Shannon divergence analysis)
<a id="ref-ho-ddpm-2020"></a><a id="user-content-ref-ho-ddpm-2020"></a>
*   **[Ho, Jain & Abbeel, 2020]** [*Denoising Diffusion Probabilistic Models*](https://proceedings.neurips.cc/paper_files/paper/2020/hash/4c5bcfec8584af0d967f1ab10179ca4b-Abstract.html). (The discrete-time Gaussian forward process, final decoding of quantized pixels, and simplified noise-prediction objective in §3)
<a id="ref-song-ddim-2020"></a>
*   **[Song, Meng & Ermon, 2020]** [*Denoising Diffusion Implicit Models*](https://arxiv.org/abs/2010.02502). (A non-Markov sampling process that shares DDPM's training objective, and its deterministic limit)
<a id="ref-song-score-sde-2021"></a><a id="user-content-ref-song-score-sde-2021"></a>
*   **[Song et al., 2021]** [*Score-Based Generative Modeling through Stochastic Differential Equations*](https://arxiv.org/abs/2011.13456). (Reverse-time SDEs, probability flow ODEs, and continuous-time score models)
<a id="ref-austin-d3pm-2021"></a><a id="user-content-ref-austin-d3pm-2021"></a>
*   **[Austin et al., 2021]** [*Structured Denoising Diffusion Models in Discrete State-Spaces*](https://proceedings.neurips.cc/paper_files/paper/2021/hash/958c530554f78bcd8e97125b70e6973d-Abstract.html). (Discrete transition matrices and absorbing states in D3PM)
<a id="ref-rombach-2022"></a>
*   **[Rombach et al., 2022]** [*High-Resolution Image Synthesis with Latent Diffusion Models*](https://arxiv.org/abs/2112.10752). (Foundations of latent diffusion and Stable Diffusion)
<a id="ref-peebles-xie-2023"></a>
*   **[Peebles & Xie, 2023]** [*Scalable Diffusion Models with Transformers*](https://arxiv.org/abs/2212.09748). (DiT)
<a id="ref-lipman-2022"></a>
*   **[Lipman et al., 2022]** [*Flow Matching for Generative Modeling*](https://arxiv.org/abs/2210.02747). (Flow Matching and continuous generation paths)
<a id="ref-heusel-fid-2017"></a><a id="user-content-ref-heusel-fid-2017"></a>
*   **[Heusel et al., 2017]** [*GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium*](https://arxiv.org/abs/1706.08500). (Introduction of Fréchet Inception Distance and its definition in terms of Gaussian feature moments)
<a id="ref-binkowski-kid-2018"></a><a id="user-content-ref-binkowski-kid-2018"></a>
*   **[Bińkowski et al., 2018]** [*Demystifying MMD GANs*](https://arxiv.org/abs/1801.01401). (Kernel Inception Distance, unbiased MMD estimation, and finite-sample comparison)
*   **[Betker et al., 2023]** [*Improving Image Generation with Better Captions*](https://cdn.openai.com/papers/dall-e-3.pdf). (DALL-E 3 and high-quality captions)
<a id="ref-openai-gpt4o-2024"></a>
*   **[OpenAI, 2024]** [*GPT-4o System Card*](https://cdn.openai.com/gpt-4o-system-card.pdf). (End-to-end multimodal evaluation and safety analysis for text, vision, and audio)
<a id="ref-openai-sora-2024"></a>
*   **[OpenAI, 2024]** [*Video Generation Models as World Simulators*](https://openai.com/index/video-generation-models-as-world-simulators/). (Sora, a diffusion Transformer over spatiotemporal patches. The report discloses limited technical details)
*   **[Google DeepMind, verified on 2026-07-12]** [*Veo*](https://deepmind.google/models/veo/). (Official material on capabilities of the video generation model family. Architecture details require separate public evidence)
<a id="ref-kondratyuk-2023"></a>
*   **[Kondratyuk et al., 2023]** [*VideoPoet: A Large Language Model for Zero-Shot Video Generation*](https://arxiv.org/abs/2312.14125). (A language model approach to video generation)
<a id="ref-reid-2024"></a>
*   **[Reid et al., 2024]** [*Gemini 1.5: Unlocking Multimodal Understanding Across Millions of Tokens of Context*](https://arxiv.org/abs/2403.05530). (Long-context multimodal understanding)
<a id="ref-google-gemini-35-flash-2026"></a>
*   **[Google, verified on 2026-07-12]** [*Gemini 3.5 Flash Model Documentation*](https://ai.google.dev/gemini-api/docs/models/gemini-3.5-flash). (Stable and generally available. Text, image, video, audio, and PDF inputs with text output. The Live API is unsupported)
<a id="ref-ha-schmidhuber-2018"></a>
*   **[Ha & Schmidhuber, 2018]** [*World Models*](https://arxiv.org/abs/1803.10122). (Classic work on world models)
<a id="ref-hafner-2019"></a><a id="user-content-ref-hafner-2019"></a>
*   **[Hafner et al., 2019]** [*Dream to Control: Learning Behaviors by Latent Imagination*](https://arxiv.org/abs/1912.01603). (Dreamer and latent imagination)
<a id="ref-hafner-dreamerv3-2023"></a>
*   **[Hafner et al., 2023]** [*Mastering Diverse Domains through World Models*](https://arxiv.org/abs/2301.04104). (DreamerV3's RSSM, actor-critic learning in imagination, and cross-domain training recipe)
<a id="ref-hansen-tdmpc2-2024"></a>
*   **[Hansen et al., 2024]** [*TD-MPC2: Scalable, Robust World Models for Continuous Control*](https://arxiv.org/abs/2310.16828). (Local latent-space models, value learning, and CEM-based model predictive control)
<a id="ref-assran-ijepa-2023"></a><a id="user-content-ref-assran-ijepa-2023"></a>
*   **[Assran et al., 2023]** [*Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture*](https://openaccess.thecvf.com/content/CVPR2023/papers/Assran_Self-Supervised_Learning_From_Images_With_a_Joint-Embedding_Predictive_Architecture_CVPR_2023_paper.pdf). (CVPR 2023. I-JEPA predicts the representation of a target region from image context)
<a id="ref-bruce-genie-2024"></a>
*   **[Bruce et al., 2024]** [*Genie: Generative Interactive Environments*](https://arxiv.org/abs/2402.15391). (Learning interactive environments from videos)
<a id="ref-rt2-2023"></a>
*   **[Zitkovich et al., 2023]** [*RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control*](https://proceedings.mlr.press/v229/zitkovich23a.html). (A common VLA interface for vision, language, and robot actions. The experiments apply to their tested settings and do not establish open-environment safety)
<a id="ref-kim-openvla-2024"></a>
*   **[Kim et al., 2024]** [*OpenVLA: An Open-Source Vision-Language-Action Model*](https://arxiv.org/abs/2406.09246). (An open VLA model, action tokenization, and training on data from several robots)
<a id="ref-chi-diffusion-policy-2023"></a>
*   **[Chi et al., 2023]** [*Diffusion Policy: Visuomotor Policy Learning via Action Diffusion*](https://arxiv.org/abs/2303.04137). (Conditional diffusion for continuous action sequences with receding-horizon execution)
<a id="ref-gemini-robotics-2025"></a>
*   **[Google DeepMind et al., 2025]** [*Gemini Robotics: Bringing AI into the Physical World*](https://arxiv.org/abs/2503.20020). (A generalist VLA model, adaptation to robot embodiment, and work on physical action)
<a id="ref-wei-cot-2022"></a>
*   **[Wei et al., 2022]** [*Chain-of-Thought Prompting Elicits Reasoning in Large Language Models*](https://arxiv.org/abs/2201.11903). (CoT)
<a id="ref-kojima-2022"></a>
*   **[Kojima et al., 2022]** [*Large Language Models are Zero-Shot Reasoners*](https://arxiv.org/abs/2205.11916). (Zero-shot CoT)
<a id="ref-yao-react-2022"></a><a id="user-content-ref-yao-react-2022"></a>
*   **[Yao et al., 2022]** [*ReAct: Synergizing Reasoning and Acting in Language Models*](https://arxiv.org/abs/2210.03629). (The ReAct framework)
<a id="ref-schick-toolformer-2023"></a>
*   **[Schick et al., 2023]** [*Toolformer: Language Models Can Teach Themselves to Use Tools*](https://arxiv.org/abs/2302.04761). (Learning where to call APIs and which tools and arguments to use during language modeling)
<a id="ref-zhou-webarena-2024"></a>
*   **[Zhou et al., 2024]** [*WebArena: A Realistic Web Environment for Building Autonomous Agents*](https://arxiv.org/abs/2307.13854). (Resettable websites, long-horizon tasks, and functional correctness evaluation. Results depend on the website and task snapshots used)
<a id="ref-greshake-indirect-injection-2023"></a>
*   **[Greshake et al., 2023]** [*Not What You've Signed Up For: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection*](https://arxiv.org/abs/2302.12173). (Indirect prompt injection through adversary-controlled external data reaching an application with permissions)
<a id="ref-lewis-rag-2020"></a><a id="user-content-ref-lewis-rag-2020"></a>
*   **[Lewis et al., 2020]** [*Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*](https://papers.neurips.cc/paper/2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html). (NeurIPS 2020. RAG-Sequence and RAG-Token in §2)
<a id="ref-robertson-bm25-2009"></a>
*   **[Robertson & Zaragoza, 2009]** [*The Probabilistic Relevance Framework: BM25 and Beyond*](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf). (The probabilistic relevance framework of BM25, term-frequency saturation, and document-length normalization)
<a id="ref-karpukhin-dpr-2020"></a>
*   **[Karpukhin et al., 2020]** [*Dense Passage Retrieval for Open-Domain Question Answering*](https://arxiv.org/abs/2004.04906). (DPR dual encoders, hard negatives, and maximum inner product retrieval)
<a id="ref-khattab-colbert-2020"></a>
*   **[Khattab & Zaharia, 2020]** [*ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT*](https://arxiv.org/abs/2004.12832). (Token-level MaxSim late interaction and precomputable document representations)
<a id="ref-malkov-hnsw-2018"></a>
*   **[Malkov & Yashunin, 2018]** [*Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs*](https://arxiv.org/abs/1603.09320). (HNSW graph indexes and the latency-recall trade-off of approximate nearest neighbor search)
<a id="ref-liu-lost-middle-2023"></a><a id="user-content-ref-liu-lost-middle-2023"></a>
*   **[Liu et al., 2023/2024]** [*Lost in the Middle: How Language Models Use Long Contexts*](https://aclanthology.org/2024.tacl-1.9/). ([2023 preprint](https://arxiv.org/abs/2307.03172), TACL 2024. Studies the effect of evidence position in multidocument question answering and key-value retrieval. Conclusions depend on the models and task protocols)
<a id="ref-mcp-2025-11-25"></a><a id="user-content-ref-mcp-2025-11-25"></a>
*   **[Model Context Protocol, 2025-11-25]** [*Specification*](https://modelcontextprotocol.io/specification/2025-11-25). (Integrating model applications with tools, resources, prompt templates, and other context. The `latest` version was checked on 2026-07-12)
<a id="ref-a2a-2026"></a>
*   **[A2A Project, 2026]** [*A2A Protocol Specification v1.0.0*](https://a2a-protocol.org/latest/specification/). (The first stable specification in 2026, covering coordination of messages, tasks, and artifacts between agents. Started by Google and now a Linux Foundation project. Verified on 2026-07-12)
*   **[OpenAI, verified on 2026-07-12]** [*OpenAI Agents SDK Documentation*](https://openai.github.io/openai-agents-python/). (Implementation documentation for agent runtimes, tools, handoffs, guardrails, and tracing)
*   **[LangChain, verified on 2026-07-12]** [*LangGraph Overview*](https://docs.langchain.com/oss/python/langgraph/overview). (Implementation documentation for durable execution, state graphs, and multi-agent orchestration)
*   **[Google, verified on 2026-07-12]** [*Agent Development Kit Documentation*](https://google.github.io/adk-docs/). (Implementation documentation for agent development, sessions, memory, tools, and context management)

## 7. Recommended Books

*   **Ian Goodfellow, Yoshua Bengio, Aaron Courville**. *Deep Learning*. MIT Press, 2016. (A textbook on deep learning)
*   **Sutton & Barto**. *Reinforcement Learning: An Introduction*. MIT Press, 2018. (An introduction to reinforcement learning)
*   **Daniel Kahneman**. *Thinking, Fast and Slow*. (Popularized the language of System 1 and System 2. Dual-process theories come from a broader research tradition)
