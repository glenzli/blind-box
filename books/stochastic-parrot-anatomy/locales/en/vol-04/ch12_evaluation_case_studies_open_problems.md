# Chapter 12. Evaluation, Case Studies, and Open Questions

If a circuit reproduces the original model's answers on a hundred sentences, try to make the two fail in different ways. Remove the same attention heads from both. A backup path in the original model may still produce an answer when the circuit cannot. The difference tells us what the graph omitted.

## 12.1 What to Look For When Evaluating an Explanation

Ask three questions. First, does the explanation predict activations or behavior on new inputs? Second, does the simplified model reproduce the original model in ordinary execution and after intervention, and how much do the omissions matter? Third, do the results reproduce across data, seeds, or models? If people are going to use the explanation, test whether it helps them find mistakes sooner or choose a fix with fewer side effects, and report the computation and human labor it takes to obtain it.

## 12.2 Organizing Comparisons

Organize results by input, model, intervention, and metric. Separate inputs used for discovery, selection, and final testing. Distinguish model checkpoints, seeds, and sizes. Record whether the intervention is an ordinary run, an ablation, a replacement, or a combination, and keep both target scores and measures of side effects. Testing a hundred thousand more prompts on one model leaves open whether training another model would reproduce the results.

## 12.3 Where to Find Known Mechanisms

Hand-built networks, Transformers compiled from programs, and semi-synthetic models with known circuits let researchers specify a reference mechanism independently and evaluate analysis tools on the same task. For a naturally trained model, compare predictions of different methods on new interventions when there is no equivalent reference. InterpBench provides semi-synthetic Transformers with known circuits. MIB measures circuit localization and causal-variable localization separately. When reporting comparisons, specify the model, task, and scoring rules. [InterpBench (2024)](https://proceedings.neurips.cc/paper_files/paper/2024/hash/a8f7d43ae092d9a5295775eb17f3f4f7-Abstract-Datasets_and_Benchmarks_Track.html) · [MIB (2025)](https://proceedings.mlr.press/v267/mueller25a.html)

## 12.4 Behavioral and Intervention Faithfulness

Report the natural behavior error and intervention error from Chapter 0. Choose a comparison function, such as mean squared logit error, KL divergence in a specified direction, or a difference in task scores. Then compare the original and explanatory models on the same set of successes and failures and report the distribution of errors. For interventions, record sites, source selection, replacement values, doses, and how operations correspond between the models. If naturally sourced replacements and forced assignments lead to different conclusions, report the two sets of results separately to show which operations support each conclusion. [The Two Faithfulness Errors in Chapter 0](ch00_what_interpretability_studies.md#04-explanations-as-partial-models)

## 12.5 What the Candidate Explanation Leaves Out

If the score is zero with only $A$ or only $B$ and one when both are kept, report the joint effect. The individual zeros describe only the separate interventions. The factorial comparison in Section 2.7 measures the interaction. For reconstruction error in a replacement model, missed detections in a monitor, and units left uncovered by automated explanations, also report the measure and its denominator for each. [Factorial Comparisons in Chapter 2](ch02_behavior_counterfactuals.md#27-factorial-design-and-interactions)

## 12.6 Statistical Controls and Search Bias

Suppose you select the highest-recovery unit out of tens of thousands. An interval computed on the same data does not account for that choice. Separate discovery, threshold tuning, and final testing, or use a multiple-comparison correction that matches the search procedure. For dependence within a template, document, or task, build intervals at the appropriate sampling level. Report the main effect, differences from controls, and intervals, and keep failures after changing the threshold or training seed. Choosing an automated explanation and its grader also counts as tuning.

## 12.7 A Stability Matrix

Generalizing from one sentence to another sentence form takes a different comparison from generalizing across architectures.

| What changes | What to hold fixed or align | Appropriate evidence |
|---|---|---|
| Paraphrase or entity | Meaning of the task | Effect distribution and groups of failures |
| Domain or language | Label meaning and tokenization rules | Performance on independent data |
| Random seed of the analysis | Data and model | Degree of feature or circuit matching |
| Random seed of model training | Training recipe and baseline capabilities | Functional roles and intervention responses |
| Checkpoint | Training timeline and common test inputs | Trajectory of changes during training |
| Model size | Tokens seen or training loss, and definitions of roles | Reappearance of the same kinds of roles |
| Hyperparameters of the analysis | Estimand | How effects or sparsity vary with the parameters |

For claims about the “same mechanism” across models, state the equivalence allowed, such as the same neuron, an aligned direction, the same functional role, or the same high-level algorithm.

## 12.8 What Does the Explanation Help People Do?

To test whether an explanation helps people catch mistakes, ask participants to use it to predict which inputs may fail, decide when to escalate for human review, or compare the side effects of two fixes. Control groups can receive only examples of behavior, only raw scores, or an equal amount of review time. Compare review speed, correctness, and participants' confidence when they are wrong.

## 12.9 Case 1: IOI and Reference Circuits

Reduce the [opening name-selection task](ch00_what_interpretability_studies.md) to two indicators. Let $g$ indicate the recipient inferred from syntax and sentence meaning and $p$ indicate the candidate chosen by avoiding the most recently mentioned name. Code Xiaolin as $+1$ and A-Lan as $-1$. In this toy model, the nodes write $u=2g$ and $v=p$, respectively. Downstream, add them to obtain Xiaolin's logit minus A-Lan's, $S=u+v$. Choose Xiaolin for a positive gap and A-Lan for a negative one.

Start with the sentence about moving chairs together and the variant with the names swapped. Here the two cues agree. Predicting a gap of $3g$ and predicting a gap of $3p$ both reproduce the two rows. Hold back the sentence about waiting for someone's hand to be free and its name-swapped variant. Write down each explanation's predicted gap before computing the model's.

| Use | $g$ | $p$ | Model $S$ | Syntax only $3g$ | Word order only $3p$ |
|---|---:|---:|---:|---:|---:|
| Discovery | $+1$ | $+1$ | $+3$ | $+3$ | $+3$ |
| Discovery | $-1$ | $-1$ | $-3$ | $-3$ | $-3$ |
| Test | $+1$ | $-1$ | $+1$ | $+3$ | $-3$ |
| Test | $-1$ | $+1$ | $-1$ | $-3$ | $+3$ |

The syntax explanation gets all four names right. Over the two held-out rows, its predicted logit gaps have mean squared error $4$, compared with $16$ for the word-order explanation. The same recipient has different gaps under different word orders, so the recipient alone cannot reproduce the gap.

Take $(g,p)=(+1,-1)$ as the base example, for an original gap of $+1$. Replace only $u$ with $-2$ taken from $(-1,-1)$ and recompute the score. The gap is $-3$, a change of $-4$. Return to the same base example and replace only $v$ with $+1$ taken from $(+1,+1)$. The recomputed gap is $+3$, a change of $+2$. Reading and writing back the original value leaves the gap at $+1$. Move to the other test example and the two replacement effects reverse signs. On these four inputs, the word-order path changes the gap while leaving the name choice unchanged on the original inputs.

In a real model, control names, positions, and syntax separately and retain the sentences the model got wrong. To check for a backup path, remove the same group of heads jointly in the original and candidate graphs and compare effects. Wang and colleagues tested candidate attention heads with path patching and ablations on an English indirect-object identification task in GPT-2 Small. The task and sites tested define the scope of the evidence. [Wang et al. (2023)](https://arxiv.org/html/2211.00593#S3)

## 12.10 Case 2: Factual Recall

If “Where was someone born?” becomes “Where does that person live?”, the name is the same but the target relation changes. Compare correct and competing candidate scores across templates, languages, and fictional entities, and read out the subject, relation, and answer separately. Then use bidirectional activation patching and path interventions to distinguish a layer producing answer information from one transmitting upstream information to a readout head. If restoring a site recovers the score, vary the subject or relation to test the explanation and report other changes caused by the edit. The heatmap peak locates a site at which this restoration worked. [Meng et al. (2022)](https://arxiv.org/abs/2202.05262)

## 12.11 Case 3: SAE Safety Features

If a feature often activates for a class of restricted requests, first ask whether it also activates on permitted educational questions in the same area. Compare labeled examples with similar topics and wording and different authorization conditions. Hold out new topics for testing. Increase and remove the feature in separate runs and measure changes in refusal, helpfulness, and other categories. In comparison with matched raw neurons, probes, or random directions, measure whether the candidate effects reproduce across SAE seeds and how much comes from reconstruction error.

## 12.12 Case 4: Risk Monitoring with CoT

To monitor an agent obtaining rewards in ways outside the requirements of a task, first label behavior with an independent environment verifier. Show the same trajectories to monitors that see only actions, only final answers, or the process records. Evaluate on environments held out from threshold selection. Report detection, false alarms, calibration, and lead time by environment. Separate ordinary execution from the different conditions under pressure. [Monitoring Metrics in Chapter 11](ch11_reasoning_process_monitoring.md#117-monitorability-depends-on-the-measurement-setup)

Such an evaluation establishes detection under the specified system, observations, and lead time. To show that monitoring reduces real risk, test whether independent controls act promptly after an alarm and whether the actions they are meant to prevent become less frequent.

## 12.13 Cross-Checking with Different Evidence

If gradient maps, circuit search, and attribution scores all use the same linear approximation, test a different operation even if all three point to the same head. Replace its activation, or write down the prediction for ablating two edges jointly and test it on new sentences. If the gradient and measured effect point in opposite directions, first check perturbation scale and where normalization sits. Then look for another path taking over.

## 12.14 How to State a Claim

For the name task, start by specifying the model version, sentence forms, answer position, and scores compared. Then report the effect of replacing the given edge, its uncertainty interval, and the control results. If the effect holds only on familiar sentence forms, say where new ones fail and which explanations remain indistinguishable. Readers should be able to repeat the comparison and see what further experiment might change the conclusion.

## 12.15 Open Questions as of Mid-2026

Identifiability across seeds and architectures depends on which testable assumptions real activations satisfy. Proxy scores for SAEs and transcoders still need comparison with task interventions or known structures.

Generalizing a local circuit requires testing when routing changes, when backup paths take over, and how higher-order feature interactions vary across inputs. These questions affect both circuit coverage and reproducibility on larger models.

Process monitoring must contend with upgrades, drift in representations, and changes in detection rates under different pressures. To see whether an explanation leads to a verifiable fix, include the results of actual review and control in the evaluation. [Versions and Sources for the Research](SOURCES.md)

## 12.16 Closing the Volume

Experiments can trace how a component changes a score or measure whether a process record provides an early warning. When an assistant says “I checked,” readers also ask where it looked, whom it can act for, and who can put things right. [Volume V](../vol-05/README.md) takes up that “I.”
