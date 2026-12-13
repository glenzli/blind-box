# Chapter 10. Training Dynamics and the Formation of Mechanisms

An attention head contains name information early in training, yet removing it leaves answer scores unchanged. After more training, removing the same head suddenly affects the answer. To tell whether downstream components began reading the information or the information changed its form, repeat readouts and interventions across several checkpoints.

## 10.1 Units of Longitudinal Study

Let training run $r$ have parameters $\theta_{r,t}$ at step $t$. On a fixed evaluation distribution $\mathcal D_{\mathrm{eval}}$, record the following.

$$
B_{r,t}=\mathbb E_{x\sim\mathcal D_{\mathrm{eval}}}
[S(M_{\theta_{r,t}}(x))],
$$

$$
P_{r,t}=\text{probe/readout metric},
\qquad
I_{r,t}=\text{intervention effect},
$$

$$
C_{r,t}=\text{circuit fidelity or structure}.
$$

Behavior, decodability, and causal effects can emerge at different times. Measuring only probe accuracy risks mistaking the first appearance of readable information for the first use of a mechanism.

Steps, tokens seen, optimizer updates, and effective compute can define different clocks. Across model sizes, compare performance at equal token counts and compare mechanisms at equal loss. The alignments answer different questions, so report the batch size, data order, and loss used.

## 10.2 Checkpoint Density and Change Points

Smooth change can look abrupt between widely spaced checkpoints. For a candidate change point $t^*$, take denser checkpoints near it and inspect continuous measures of loss, margin, activation selectivity, ablation effect, and circuit fidelity.

If the actual save times are $t_0<t_1<\dots<t_K$, describe changes with differences between adjacent checkpoints.

$$
\Delta_kX=X(t_{k+1})-X(t_k).
$$

When gaps vary, divide by $t_{k+1}-t_k$ to compare rates. Sparse checkpoints only locate change somewhere in an interval. Choosing the steepest segment after examining the whole curve overestimates how sudden the change was. Retest the interval in an independent training run.

## 10.3 Aligning Coordinates

Within a continuous training run, you can track neuron 42 by its original index even if its function changes. Two independently trained models can also perform the same computation in different coordinates or along different backup paths. To compare directions, align subspaces with a method such as Procrustes, then test responses on common inputs. To compare attention heads, look at positions selected, content written, and effects of ablation. Keep the inputs used for matching separate from the inputs used for testing.

## 10.4 Feature Trajectories

Given feature set $F_t$ at checkpoint $t$, first verify that decoder vectors are comparable in a common space. Then measure activations on common inputs and responses to corresponding interventions. Define a similarity for adjacent times as follows.

$$
K_{ij}^{t,t+1}
=w_d\cos(d_i^t,d_j^{t+1})
+w_a\operatorname{corr}(a_i^t,a_j^{t+1})
+w_I\operatorname{sim}(I_i^t,I_j^{t+1}).
$$

Compute a correlation only if both activation vectors have positive empirical variance. For features that never activate or remain constant on the evaluation sample, mark them unmatched or specify a separate matching rule in advance. Put the three terms on comparable scales before combining them. Change weights $w$ and thresholds to check which apparent feature births, disappearances, splits, or mergers depend on those choices.

To decide whether a feature is the same over time, consider its decoder direction, natural activations, and intervention responses together. A feature can split into several descendants that preserve its prior function only as a group. Allow one-to-many matches in this case.

## 10.5 Grokking and Controlled Algorithmic Tasks

In grokking, the model first fits the training set, then improves substantially on validation much later. Mechanistic analysis can trace how a circuit implementing a more general algorithm replaces or overtakes representations that support memorization.

To detect grokking, examine both training and validation curves, report when it occurs at different seeds and how often it fails to occur, and specify data sizes and regularization. To investigate the cause, compare the timing of changes in continuous score gaps and circuit effects. Modular arithmetic makes the computation possible to trace in a demonstration of the method. Generalizing to other tasks requires their own controls. [Nanda et al. (2023)](https://arxiv.org/abs/2301.05217)

## 10.6 “Emergence” and Measurement Scale

A discrete metric can turn smoothly improving logits into a jump at a threshold. For example, when exactly one answer is correct and the highest logit among fixed candidates is selected, an answer margin crossing zero changes the result from wrong to right. Examine the following quantity

$$
m_t=z_{correct,t}-\max_{j\ne correct}z_{j,t}
$$

alongside accuracy.

Genuine mechanistic reorganization can show up as declining fidelity of an old circuit, rising fidelity of a new one, and changes in interactions under joint interventions. A single performance curve cannot separate continuous strengthening in the same coordinates from a switch to another algorithm.

## 10.7 Circuit Formation and Functional-Role Stability

For circuit roles $R_1,\ldots,R_k$, record the conditions under which each participates, the direction of its writes, the behavior it predicts, and the expected response to intervention. Across checkpoints or seeds, identify components meeting the criteria independently in each model before comparing their connections.

After aligning roles, define an edge-set Jaccard score.

$$
J(C_1,C_2)
=\frac{|E_1\cap E_2|}{|E_1\cup E_2|},
$$

The expression is defined only if $E_1\cup E_2\ne\varnothing$. If both candidate circuits have no edges, report them as degenerate empty graphs. Jaccard scores capture edge overlap. Edge weights and substitutable paths require separate checks. Applying the same interventions to the two circuits gives response vectors for comparison.

$$
\rho_I(C_1,C_2)
=\operatorname{corr}
(\Delta S_{C_1}^{1:m},\Delta S_{C_2}^{1:m}).
$$

If either response vector has zero empirical variance, $\rho_I$ is undefined. Even a correlation of one can occur when one set of effects is ten times the other. Report the original responses to show magnitudes and near-zero effects. Percentages or standardized similarities can supplement them.

## 10.8 Stability Across Seeds, Training Stages, and Scale

Distinguish at least four levels of stability.

1. **Within checkpoint.** Across inputs on the same model.
2. **Across time.** Across checkpoints in one run.
3. **Across seeds.** Across independent runs under the same training recipe.
4. **Across scales or architectures.** Across widths, depths, or architectures.

Each level needs its own alignment assumptions. On their tasks, Tigges and colleagues followed decoder-only models from 70 million to 2.8 billion parameters. Some functional components appeared at similar training token counts, while the heads implementing them could change over training. The results support functional-role comparisons on the specified tasks and model family. See [Tigges et al. (NeurIPS 2024)](https://proceedings.neurips.cc/paper_files/paper/2024/hash/47c7edadfee365b394b2a3bd416048da-Abstract-Conference.html).

For each comparison, report the number of independent runs, the ones that failed to reproduce the finding, how runs were aligned, and how stability varied across them. An experiment at one random seed supports a conclusion about that training run.

## 10.9 Mechanistic Differences After SFT and Preference Training

Different answers before and after post-training can reflect a change in how existing information is read or in which positions activate a feature. Use the same inputs to compare feature decodability, downstream write targets, and the size of ablation effects. If a format change also changes results, start by aligning the inputs.

To compare deployed performance, use each model's intended template. To isolate the effect of a weight update, compare the same text and serialization under controlled conditions or cross-test templates in settings both models can process reasonably. If the input protocols cannot be aligned, attribute the observed differences to the overall deployments.

With continued fine-tuning from a common initialization, you can study $\Delta\theta$ directly. Parameters of independently trained base models generally lack a natural coordinate alignment.

## 10.10 Comparing Models by Their Differences

For two models $A,B$ along one training trajectory, compare the following levels.

1. Parameters. $\Delta\theta=\theta_B-\theta_A$.
2. Activations. $\Delta h(x)=h_B(x)-h_A(x)$.
3. Causal responses. Patch states from $B$ into $A$ and in the reverse direction.

Bidirectional patching requires alignment. If activation scales or coordinate systems change, a direct replacement can create a state that the target model seldom encounters naturally. Align with a restricted linear map, then validate both reconstruction and intervention responses on held-out inputs. An overly flexible map can match representations that served different functions.

## 10.11 Levels of Training Data Attribution

Showing that a training example caused feature $u$ is a stronger claim than showing it resembles $u$. Relevant methods span the following levels.

- Retrieval similarity, finding close matches by surface form or embedding.
- Gradient similarity, aligning the training-example gradient with the target gradient.
- Influence approximation, estimating the effect of removing an example on parameters or a target.
- Data ablation or reweighting, changing the training set and retraining.
- Exact replay, tracing updates in a small controlled model.

The first two methods give correlational clues. Nonconvex optimization, optimizer state, sample order, and interactions among examples weaken the assumptions behind classic influence approximations in large-model training. To attribute a change to a set of training data, add or remove it under controlled conditions and repeat training.

## 10.12 Causal Claims About Development

A later-emerging feature cannot explain behavior already present earlier. The time at which a feature is first read out depends on the probe and checkpoint spacing. Being able to read it early may still reflect a byproduct of training. An ablation that has an increasingly strong effect on the behavior provides further intervention evidence for the mechanistic hypothesis.

A longitudinal mechanistic hypothesis should predict the following together.

- When feature selectivity appears.
- When the downstream readout forms.
- How the intervention effect changes with dose.
- How the behavioral margin changes.
- The direction in which intervening on data or regularization shifts the training timeline.

The last test uses an intervention in training to go beyond temporal correlation and gather evidence about the learning mechanism.
