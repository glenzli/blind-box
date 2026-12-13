# Primary Sources and Strength of Evidence

These are the original methods, experimental reports, and benchmarks used in Volume IV, mainly from on or before **2026-07-19**. Links favor the published version when available. Each entry identifies the version or kind of report and the method or result it documents.

## Research Methods, Behavior, and Counterfactuals

- Finale Doshi-Velez and Been Kim, [*Towards A Rigorous Science of Interpretable Machine Learning*](https://arxiv.org/abs/1702.08608), 2017, **[Preprint]**. Argues for operational definitions of what gets explained and how it is evaluated. This volume leaves room for more than one definition.
- Marco Tulio Ribeiro et al., [*Beyond Accuracy: Behavioral Testing of NLP Models with CheckList*](https://aclanthology.org/2020.acl-main.442/), ACL 2020, **[Peer-reviewed]**. Capability, invariance, and directional expectation tests.
- Matt Gardner et al., [*Evaluating Models' Local Decision Boundaries via Contrast Sets*](https://aclanthology.org/2020.findings-emnlp.117/), Findings of EMNLP 2020, **[Peer-reviewed]**. Local counterfactuals and contrast sets for behavioral evaluation. Internal mechanisms require additional identification.
- Atticus Geiger et al., [*Causal Abstractions of Neural Networks*](https://proceedings.neurips.cc/paper/2021/hash/4f5c422f4d49a5a807eda27434231040-Abstract.html), NeurIPS 2021, **[Peer-reviewed]**. Atticus Geiger et al., [*Inducing Causal Structure for Interpretable Neural Networks*](https://proceedings.mlr.press/v162/geiger22a.html), ICML 2022, **[Peer-reviewed]**. Interchange interventions and causal abstraction under a constrained high-level model.
- Denis Sutter et al., [*The Non-Linear Representation Dilemma: Is Causal Abstraction Enough for Mechanistic Interpretability?*](https://papers.nips.cc/paper_files/paper/2025/hash/dbb98528c9870377f3f0d133aae6050b-Abstract-Conference.html), NeurIPS 2025, **[Peer-reviewed]**. Shows how unconstrained high-capacity alignments can make causal abstraction uninformative. The volume draws on the methodological warning.

## Gradients, Occlusion, and Attribution

- Karen Simonyan, Andrea Vedaldi, and Andrew Zisserman, [*Deep Inside Convolutional Networks: Visualising Image Classification Models and Saliency Maps*](https://arxiv.org/abs/1312.6034), 2013, **[Preprint / early methods paper]**. Saliency from input gradients.
- Mukund Sundararajan, Ankur Taly, and Qiqi Yan, [*Axiomatic Attribution for Deep Networks*](https://proceedings.mlr.press/v70/sundararajan17a.html), ICML 2017, **[Peer-reviewed]**. Integrated Gradients, implementation invariance, and completeness relative to endpoints.
- Gabriel Erion et al., [*Improving Performance of Deep Learning Models with Axiomatic Attribution Priors and Expected Gradients*](https://www.nature.com/articles/s42256-021-00343-w), *Nature Machine Intelligence*, 2021, **[Peer-reviewed]**. Averages Integrated Gradients over a baseline distribution, with a joint sampling approximation.
- Daniel Smilkov et al., [*SmoothGrad: Removing Noise by Adding Noise*](https://arxiv.org/abs/1706.03825), 2017, **[Preprint]**. Saliency averaged over random perturbations in a neighborhood.
- Scott Lundberg and Su-In Lee, [*A Unified Approach to Interpreting Model Predictions*](https://arxiv.org/abs/1705.07874), NeurIPS 2017, **[Peer-reviewed]**. The SHAP framework. For text, specify the distribution for missing input features separately.
- Pieter-Jan Kindermans et al., [*The (Un)reliability of Saliency Methods*](https://arxiv.org/abs/1711.00867), 2017, **[Preprint]**. Counterexamples concerning input transformations and attribution invariance.
- Julius Adebayo et al., [*Sanity Checks for Saliency Maps*](https://proceedings.neurips.cc/paper/2018/hash/294a8ed24b1ad22ec2e7efea049b8737-Abstract.html), NeurIPS 2018, **[Peer-reviewed]**. Parameter and label randomization checks.

## Attention, the Residual Stream, and Intermediate Readouts

- Sarthak Jain and Byron C. Wallace, [*Attention is not Explanation*](https://aclanthology.org/N19-1357/), NAACL 2019, **[Peer-reviewed]**. Sarah Wiegreffe and Yuval Pinter, [*Attention is not not Explanation*](https://aclanthology.org/D19-1002/), EMNLP 2019, **[Peer-reviewed]**. Read together to establish what attention weights can support under different conditions.
- Samira Abnar and Willem Zuidema, [*Quantifying Attention Flow in Transformers*](https://aclanthology.org/2020.acl-main.385/), ACL 2020, **[Peer-reviewed]**. Distinguishes attention rollout by matrix multiplication and attention flow as maximum flow in a capacity graph.
- Nelson Elhage et al., [*A Mathematical Framework for Transformer Circuits*](https://transformer-circuits.pub/2021/framework/index.html), 2021, **[Authors' research report]**. QK/OV, the residual stream, and the composition framework.
- Nora Belrose et al., [*Eliciting Latent Predictions from Transformers with the Tuned Lens*](https://arxiv.org/abs/2303.08112), 2023, **[Preprint]**. Learns layerwise affine translators and uses a frozen final readout to predict the final vocabulary distribution.

## Probes, Representation Geometry, and Concept Directions

- John Hewitt and Percy Liang, [*Designing and Interpreting Probes with Control Tasks*](https://aclanthology.org/D19-1275/), EMNLP 2019, **[Peer-reviewed]**. Control tasks and selectivity.
- Tiago Pimentel et al., [*Information-Theoretic Probing for Linguistic Structure*](https://aclanthology.org/2020.acl-main.420/), ACL 2020, **[Peer-reviewed]**. Uses information estimation to analyze probe capacity.
- Elena Voita and Ivan Titov, [*Information-Theoretic Probing with Minimum Description Length*](https://aclanthology.org/2020.emnlp-main.14/), EMNLP 2020, **[Peer-reviewed]**. Online coding and MDL probing.
- Shauli Ravfogel et al., [*Null It Out: Guarding Protected Attributes by Iterative Nullspace Projection*](https://aclanthology.org/2020.acl-main.647/), ACL 2020, **[Peer-reviewed]**. Removes information by iterative linear projection. Nonlinear decodability may remain.
- Yanai Elazar et al., [*Amnesic Probing: Behavioral Explanation with Amnesic Counterfactuals*](https://aclanthology.org/2021.tacl-1.10/), TACL 2021, **[Peer-reviewed]**. Projection-based removal and behavioral tests.
- Simon Kornblith et al., [*Similarity of Neural Network Representations Revisited*](https://proceedings.mlr.press/v97/kornblith19a.html), ICML 2019, **[Peer-reviewed]**. Linear CKA and invariances of representational similarity.
- Been Kim et al., [*Interpretability Beyond Feature Attribution: Quantitative Testing with Concept Activation Vectors*](https://proceedings.mlr.press/v80/kim18d.html), ICML 2018, **[Peer-reviewed]**. TCAV and random concept controls.
- Marc E. Canby et al., [*How Reliable are Causal Probing Interventions?*](https://aclanthology.org/2025.ijcnlp-long.47/), IJCNLP-AACL 2025, **[Peer-reviewed]**. Quantifies the completeness–selectivity trade-off for the causal probing methods and models tested.
- Laure Ciernik et al., [*Objective Drives the Consistency of Representational Similarity across Datasets*](https://proceedings.mlr.press/v267/ciernik25a.html), ICML 2025, **[Peer-reviewed]**. Dependence of representational similarity on stimulus datasets and training objectives.

## Neurons and Automated Explanations

- David Bau et al., [*Network Dissection: Quantifying Interpretability of Deep Visual Representations*](https://openaccess.thecvf.com/content_cvpr_2017/html/Bau_Network_Dissection_Quantifying_CVPR_2017_paper.html), CVPR 2017, **[Peer-reviewed]**. Measures unit selectivity with concept-labeled data, mainly in vision networks.
- Steven Bills et al., [*Language Models Can Explain Neurons in Language Models*](https://openai.com/index/language-models-can-explain-neurons-in-language-models/), 2023, **[Institutional research report]**. Automatically generates and simulates descriptions of neurons. Many explanations received modest scores in the report.
- Arnau Marin-Llobet and Javier Ferrando, [*Automated Interpretability and Feature Discovery in Language Models with Agents*](https://arxiv.org/abs/2605.01555), 2026, **[Preprint]**. Automates iterative comparison of hypotheses and search for counterexamples. The study supplies one set of results toward validating automated explanation.

## Internal Interventions and Model Editing

- Kevin Meng et al., [*Locating and Editing Factual Associations in GPT*](https://arxiv.org/abs/2202.05262), NeurIPS 2022, **[Peer-reviewed]**. Causal tracing for factual recall and ROME editing. A claim of a unique storage layer would require further evidence.
- Fred Zhang and Neel Nanda, [*Towards Best Practices of Activation Patching in Language Models*](https://arxiv.org/abs/2309.16042), ICLR 2024, **[Peer-reviewed]**. Sensitivity to corruption, metric choice, and activation patching design.
- The 2025 causal probing paper by Canby et al. also informs Chapter 7's discussion of completeness and selectivity in projection interventions.
- The 2021 and 2022 causal abstraction papers by Atticus Geiger et al. inform the presentation of interchange interventions, with explicit capacity limits on the alignment map.

## Circuits, Paths, and Automated Discovery

- Catherine Olsson et al., [*In-context Learning and Induction Heads*](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html), 2022, **[Authors' research report]**. Induction head behavior, composition, and phase changes during training, considered here for the small Transformers tested.
- Kevin Wang et al., [*Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 Small*](https://arxiv.org/abs/2211.00593), ICLR 2023, **[Peer-reviewed]**. An IOI circuit case study with tests of faithfulness, completeness, and minimality.
- Lawrence Chan et al., [*Causal Scrubbing: a Method for Rigorously Testing Interpretability Hypotheses*](https://www.alignmentforum.org/posts/JvZhhzycHu2Yd57RN/causal-scrubbing-a-method-for-rigorously-testing), 2022, **[Authors' research report]**. High-level hypotheses, conditional resampling, and stringent tests for counterexamples.
- Arthur Conmy et al., [*Towards Automated Circuit Discovery for Mechanistic Interpretability*](https://arxiv.org/abs/2304.14997), NeurIPS 2023, **[Peer-reviewed]**. Automated edge search with ACDC and task-level evaluation.
- János Kramár et al., [*AtP\*: An Efficient and Scalable Method for Localizing LLM Behaviour to Components*](https://arxiv.org/abs/2403.00745), 2024, **[Preprint]**. Efficient approximation to attribution patching with corrections for saturation.
- Emmanuel Ameisen et al., [*Circuit Tracing: Revealing Computational Graphs in Language Models*](https://transformer-circuits.pub/2025/attribution-graphs/methods.html), 2025, **[Institutional / authors' research report]**. Cross-layer transcoders, local replacement models, error nodes, and attribution graphs.
- Harish Kamath et al., [*Tracing Attention Computation Through Feature Interactions*](https://transformer-circuits.pub/2025/attention-qk/index.html), 2025, **[Institutional / authors' research report]**. Extends feature interaction analysis to attention QK within local replacement graphs.

## Superposition, SAEs, and Transcoders

- Nelson Elhage et al., [*Toy Models of Superposition*](https://transformer-circuits.pub/2022/toy_model/index.html), 2022, **[Authors' research report]**. Linear toy models of sparse features. Establishing superposition in real LLMs requires separate evidence.
- Trenton Bricken et al., [*Towards Monosemanticity*](https://transformer-circuits.pub/2023/monosemantic-features/index.html), 2023, **[Institutional research report]**. Adly Templeton et al., [*Scaling Monosemanticity*](https://transformer-circuits.pub/2024/scaling-monosemanticity/), 2024, **[Institutional research report]**. Examples of SAE feature discovery and scaling.
- Robert Huben et al., [*Sparse Autoencoders Find Highly Interpretable Features in Language Models*](https://proceedings.iclr.cc/paper_files/paper/2024/hash/1fa1ab11f4bd5f94b2ec20e794dbfa3b-Abstract-Conference.html), ICLR 2024, **[Peer-reviewed]**. Sparse dictionaries and feature evaluation in small language models.
- Leo Gao et al., [*Scaling and Evaluating Sparse Autoencoders*](https://proceedings.iclr.cc/paper_files/paper/2025/hash/42ef3308c230942d223c411adf182c88-Abstract-Conference.html), ICLR 2025, **[Peer-reviewed]**. TopK encoding, dictionary size, and reconstruction and sparsity metrics.
- Senthooran Rajamanoharan et al., [*Jumping Ahead: Improving Reconstruction Fidelity with JumpReLU Sparse Autoencoders*](https://arxiv.org/abs/2407.14435), 2024, **[Preprint]**. Uses learnable per-latent thresholds to change activation sparsity.
- Joshua Engels et al., [*Not All Language Model Features Are One-Dimensionally Linear*](https://proceedings.iclr.cc/paper_files/paper/2025/hash/d3221cdb27e49d9c1cd35ad254feccfe-Abstract-Conference.html), ICLR 2025, **[Peer-reviewed]**. Identifies circular structures for days of the week and months in the models studied and tests their role in several modular arithmetic tasks.
- Samuel Marks et al., [*Sparse Feature Circuits: Discovering and Editing Interpretable Causal Graphs in Language Models*](https://proceedings.iclr.cc/paper_files/paper/2025/hash/3ba4d47a83e498c2b1a0868cba20f6de-Abstract-Conference.html), ICLR 2025, **[Peer-reviewed]**. SAE feature circuits, explicit error terms, and editing on the tasks tested.
- Jacob Dunefsky, Philippe Chlenski, and Neel Nanda, [*Transcoders Find Interpretable LLM Feature Circuits*](https://proceedings.neurips.cc/paper_files/paper/2024/hash/2b8f4db0464cc5b6e9d5e6bea4b9f308-Abstract-Conference.html), NeurIPS 2024, **[Peer-reviewed]**. Approximates the input-output relation of an MLP with a sparse transcoder.
- David Chanin et al., [*A is for Absorption: Studying Feature Splitting and Absorption in Sparse Autoencoders*](https://proceedings.neurips.cc/paper_files/paper/2025/hash/764ff7477b8e24dbe01531f6791e8bdf-Abstract-Conference.html), NeurIPS 2025, **[Peer-reviewed]**. Distinguishes splitting and absorption on tasks about a word's first letter.
- Aleksandar Makelov, Georg Lange, and Neel Nanda, [*Towards Principled Evaluations of Sparse Autoencoders for Interpretability and Control*](https://openreview.net/forum?id=1Njl73JKjB), ICLR 2025, **[Peer-reviewed]**. Compares SAE disentanglement and control with a supervised task dictionary.
- Adam Karvonen et al., [*SAEBench: A Comprehensive Benchmark for Sparse Autoencoders in Language Model Interpretability*](https://proceedings.mlr.press/v267/karvonen25a.html), ICML 2025, **[Peer-reviewed]**. Eight ways to evaluate SAEs and compare across architectures. The metrics themselves also require validation.
- Aaron Mueller et al., [*MIB: A Mechanistic Interpretability Benchmark*](https://proceedings.mlr.press/v267/mueller25a.html), ICML 2025, **[Peer-reviewed]**. Circuit and causal-variable localization. The volume uses the comparisons from the models and tasks tested.
- Walter Nelson, Theofanis Karaletsos, and Francesco Locatello, [*Toward Identifiable Sparse Autoencoders*](https://proceedings.mlr.press/v306/nelson26a.html), ICML 2026, **[Peer-reviewed]**. Analyzes instability across runs of standard SAEs and proposes iSAE. The identification guarantees specify data and model conditions.
- David Chanin, [*Are Sparse Autoencoder Benchmarks Reliable?*](https://arxiv.org/abs/2605.18229), 2026, **[Preprint]**. Audits SAEBench metrics by reseeding, using synthetic ground truth, and checking discriminability. Provides recent negative evidence on the tested metrics.

## Training Dynamics and Mechanism Stability

- Neel Nanda et al., [*Progress Measures for Grokking via Mechanistic Interpretability*](https://arxiv.org/abs/2301.05217), ICLR 2023, **[Peer-reviewed]**. Algorithmic circuit formation and progress measures on modular arithmetic.
- Olsson et al.'s 2022 induction-head report also supplies an example of a phase change during training. The discussion is limited to the tested models.
- Curt Tigges et al., [*LLM Circuit Analyses Are Consistent Across Training and Scale*](https://proceedings.neurips.cc/paper_files/paper/2024/hash/47c7edadfee365b394b2a3bd416048da-Abstract-Conference.html), NeurIPS 2024, **[Peer-reviewed]**. Compares functional circuits at specified Pythia sizes and on selected tasks, providing evidence of transfer within that scope.
- Xu Wang et al., [*Towards Understanding Fine-Tuning Mechanisms of LLMs via Circuit Analysis*](https://openreview.net/forum?id=45EIiFd6Oa), ICML 2025, **[Peer-reviewed]**. Circuit changes during fine-tuning on controlled mathematical tasks.
- Jason Gross et al., [*Compact Proofs of Model Performance via Mechanistic Interpretability*](https://openreview.net/forum?id=2zWbzx50mH), NeurIPS 2024, **[Peer-reviewed]**. Constructs computer-assisted performance proofs for small, controlled Transformers across 151 seeds. General-purpose LLMs lie outside that scope.

## Chain of Thought, Reasoning, and Monitorability

- Miles Turpin et al., [*Language Models Don't Always Say What They Think*](https://arxiv.org/abs/2305.04388), NeurIPS 2023, **[Peer-reviewed]**. Counterfactual experiments on biasing cues and their disclosure in CoT.
- Tamera Lanham et al., [*Measuring Faithfulness in Chain-of-Thought Reasoning*](https://arxiv.org/abs/2307.13702), 2023, **[Preprint]**. Several probes of faithfulness, including truncating traces and introducing errors.
- Yanda Chen et al., [*Reasoning Models Don't Always Say What They Think*](https://arxiv.org/abs/2505.05410), 2025, **[Preprint / institutional research]**. Disclosure experiments on reasoning models under specified hint conditions. Those conditions limit what the results say about CoT more broadly.
- Tomek Korbak et al., [*Chain of Thought Monitorability: A New and Fragile Opportunity for AI Safety*](https://arxiv.org/abs/2507.11473), 2025, **[Preprint / multi-institution position paper and review]**. Sets out opportunities and limits of monitorability. Establishing safety would require further evidence.
- Artur Zolkowski et al., [*Can Reasoning Models Obfuscate Reasoning? Stress-Testing Chain-of-Thought Monitorability*](https://arxiv.org/abs/2510.19851), 2025, **[Preprint]**. Stress tests for prompt-level pressure to obfuscate. Results depend on the models and stress conditions.
- Melody Y. Guan et al., [*Monitoring Monitorability*](https://proceedings.mlr.press/v306/guan26h.html), ICML 2026, **[Peer-reviewed]**. Intervention, process, and outcome-property evaluations and scaling of agents and monitors.
- Yueh-Han Chen et al., [*Reasoning Models Struggle to Control Their Chains of Thought*](https://proceedings.mlr.press/v306/yueh-han26a.html), ICML 2026, **[Peer-reviewed]**. Measures CoT controllability on specified tasks and models. Interpret results in light of their own stress conditions when comparing with other studies.
- Austin Meek et al., [*Measuring Chain-of-Thought Monitorability Through Faithfulness and Verbosity*](https://arxiv.org/abs/2510.27378), 2025, **[Preprint]**. Distinguishes faithfulness to cues from coverage of important factors. Full ground truth about the internal process remains outside the study.

## Evaluation Benchmarks

- Rohan Gupta et al., [*InterpBench: Semi-Synthetic Transformers for Evaluating Mechanistic Interpretability Techniques*](https://proceedings.neurips.cc/paper_files/paper/2024/hash/a8f7d43ae092d9a5295775eb17f3f4f7-Abstract-Datasets_and_Benchmarks_Track.html), NeurIPS 2024 Datasets and Benchmarks, **[Peer-reviewed]**. Uses SIIT to construct semi-synthetic models with known circuits.
- For comparisons of circuits and causal variables, see MIB above. For sparse dictionaries, SAEBench provides metrics and Chanin's audit tests their ability to tell dictionaries apart. Gross and colleagues' controlled models illustrate how circuit analysis can give performance bounds.
