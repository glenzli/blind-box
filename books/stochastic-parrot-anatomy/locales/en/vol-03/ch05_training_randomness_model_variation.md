# Chapter 5: Training Randomness, Parameter Variation, and System Nondeterminism

Run the same training recipe twice to obtain two checkpoints. Now call each checkpoint ten times. How much of the variation in these twenty outputs comes from training, and how much from sampling or service state during a call? The answer depends on which level the experiment repeats.

## 5.1 Training Results Depend on the Algorithm and Environment

Let $D$ denote the training dataset artifact, $A$ the recipe, $R_{alg}$ the explicit randomness state, $R_{num}$ the numerical execution state, and $E$ the software and hardware environment. Write the final parameters as

$$
\Theta=A(D,R_{alg},R_{num},E).
$$

If some of these quantities vary across training runs, $\Theta$ is a random variable under that experimental design. The design determines how seeds are drawn and which random sources, devices, and data orders may vary.

Also distinguish fixing the dataset from drawing it again.

- With $D$ fixed and the training randomness varied, estimate algorithm variation conditional on those data.
- Drawing $D$ again from the target data population also introduces finite-dataset sampling variation.
- Changing the data pipeline or recipe compares different training procedures.

To interpret variance across checkpoints, report which factors were randomized across repeated runs.

## 5.2 When Mini-Batch Gradients Are Unbiased

Given a fixed empirical loss

$$
L(\theta)=\frac1N\sum_{i=1}^N\ell_i(\theta),
$$

and conditional on the current $\theta_t$, suppose $B_t$ consists of $b\ge 1$ indices drawn uniformly with replacement from $\{1,\ldots,N\}$, or a uniformly drawn subset of the same size, with $b\le N$.

$$
g_t=\frac1b\sum_{i\in B_t}\nabla\ell_i(\theta_t)
$$

Conditional on $\theta_t$, it satisfies

$$
\mathbb E[g_t\mid\theta_t]=\nabla L(\theta_t),
$$

Under either scheme, the conditional expected multiplicity of index $i$ in a batch is $b/N$. Write the batch sum as each index's gradient times its multiplicity and take the conditional expectation. With replacement, $b/N$ is the expected multiplicity, while the probability of at least one appearance is $1-(1-1/N)^b$.

The conclusion can change in the following situations.

- Examples have unequal sampling probabilities and receive no compensating weights.
- One shuffle per epoch is followed by successive batches from the remaining indices. Later batches depend on examples already used, so their distribution given the current parameters may differ from a uniform draw from the full dataset.
- Dynamic packing changes contributions with sequence length.
- Source quotas, curricula, or hard-example mining change the target distribution.
- Dropped, replayed, or filtered data depend on current model state.
- Gradient clipping and adaptive optimizers can convert an unbiased gradient into a biased parameter update.

A stochastic gradient estimates a specified objective under a specified sampler. Both are needed to judge bias.

## 5.3 Sources of Explicit Algorithmic Randomness

Initialization, shuffling, data augmentation, and dropout can each use a separate pseudorandom stream. Distributed training also specifies how each device derives its state from the top-level seed. If an added logging sampler shares a generator with dropout, logging can change later masks. When comparing runs, save which streams were used and how their states advanced.

## 5.4 Numerical Nondeterminism and Sampling Variation

Real addition is associative, while floating-point results can change with summation order.

$$
\operatorname{fl}(\operatorname{fl}(a+b)+c)
\ne
\operatorname{fl}(a+\operatorname{fl}(b+c)).
$$

Gradient reduction trees, the order of atomic operations, automatic kernel selection, and low-precision rounding can change low-order bits. Different scheduling can cause different updates even with identical explicit RNG state.

The accumulation of small differences depends on training stage, learning rate, and the metric. To isolate numerical execution from data sampling, fix the data and random streams and then compare numerical implementations.

## 5.5 Different Parameters Can Represent the Same Function

Neural network parameters are often nonidentifiable. Consistently permuting hidden units and undoing the permutation in adjacent weights can preserve the function. Some positive rescalings can likewise be absorbed by the next layer.

So Euclidean parameter distance

$$
\lVert\theta_1-\theta_2\rVert_2
$$

can be large due to symmetries while predictions remain nearly identical. A small change in a sensitive direction can alter behavior near a decision boundary. Parameter hashes establish bitwise identity of artifacts. Functional differences require behavioral measurements.

Compare behaviors using quantities defined for a chosen input population, such as

$$
\mathbb E_{X\sim P_X}
D_{\mathrm{KL}}(q_{\theta_1}(\cdot\mid X)
\Vert q_{\theta_2}(\cdot\mid X)),
$$

or an external task score. Even an average over a specified population may hide differences in rare regions.

## 5.6 When an Ensemble Represents a Bayesian Posterior

Repeating training induces an experimental distribution

$$
P_A(\Theta\mid D),
$$

The subscript $A$ indicates that the training algorithm, hyperparameters, seed distribution, and environment define it together. The model-averaged prediction for input $x$ is

$$
\bar q(y\mid x)
=\mathbb E_{\Theta\sim P_A}
[q_\Theta(y\mid x)].
$$

A finite ensemble approximates the expectation by a sample mean. Interpreting $P_A(\Theta\mid D)$ as a parameter posterior requires showing that the algorithm samples from a specified Bayesian posterior or approximation. Initialization range, early stopping, and checkpoint selection can all change the distribution.

Sampling at different temperatures from one checkpoint produces output samples from that checkpoint. Estimating uncertainty across models requires variation at the model level.

## 5.7 Decomposing Variance Within and Across Runs

Natural-language outputs do not themselves live in a Euclidean space. First define a measurable, square-integrable score $S=s(Y)$, such as a correctness indicator, length, or cost. Fix input $x$. The law of total variance gives

$$
\operatorname{Var}(S\mid x)
=\mathbb E_\Theta[
\operatorname{Var}(S\mid x,\Theta)]
+\operatorname{Var}_\Theta(
\mathbb E[S\mid x,\Theta]).
$$

The first term is average within-checkpoint variation arising from decoding and environment. The second is the variation in mean behavior across training outcomes.

The identity separates two sources of variation under the specified experiment. Interpreting them as aleatoric and epistemic uncertainty requires a suitable ensemble and a stable within-run protocol. Handpicking a few checkpoints or allowing a service version to change within runs can undermine those interpretations.

## 5.8 What Predictive Entropy Measures

A single model's next-token entropy

$$
H(q_\theta(\cdot\mid x))
$$

describes dispersion in its conditional distribution. High entropy can reflect several valid continuations, an ambiguous prompt, or limited capability. Low entropy can reflect either mastery or a confident error.

Let one model put all mass on A and another put all mass on B. Each has zero entropy, while their equally weighted mixture has entropy $\log 2$. Chapter 6 explains the difference using average within-model entropy and between-model disagreement.

## 5.9 Crossed and Nested Designs for Training Factors

Let $u$ be the pretraining seed, $v$ the post-training seed, $r$ the decoding seed, and $i$ the evaluation input. Write the score as

$$
Y_{i,u,v,r}.
$$

Different questions need repetition at different levels.

- To study pretraining variation, use multiple $u$ values.
- To study post-training recipes, cover multiple comparable choices of $u,v$ for each recipe.
- To study sampling variation, fix a checkpoint and vary $r$.
- To study the input population, draw multiple $i$ at the actual sampling unit.

With one checkpoint per recipe, the recipe effect and that checkpoint's seed effect are fully confounded. A thousand more decodes of the checkpoint add no independent training runs.

A full crossed design can be too costly. A nested or unbalanced design can work if variance is estimated at the actual levels and factors that cannot be separated are reported as limits of the case study.

## 5.10 A Hierarchical Model of Behavior

For numerical scores, the following model organizes sources of variation.

$$
Y_{rij}
=\mu+\alpha_r+b_{rj}+u_i+\varepsilon_{rij},
$$

Here $r$ indexes the recipe, $j$ the training run within it, $i$ the input, $\alpha_r$ the mean recipe effect, $b_{rj}$ the run deviation, and $u_i$ the input difficulty.

The decomposition needs identification constraints. For fixed effects, choose reference constraint $\alpha_1=0$ or fix weights $w_r>0$ with $\sum_r w_r=1$ in advance and impose $\sum_r w_r\alpha_r=0$. A random-intercept version also declares

$$
b_{rj}\overset{\mathrm{iid}}\sim G_b,\quad
\mathbb E_{G_b}B=0,\quad
\operatorname{Var}_{G_b}(B)=\sigma_b^2,
$$

$$
u_i\overset{\mathrm{iid}}\sim G_u,\quad
\mathbb E_{G_u}U=0,\quad
\operatorname{Var}_{G_u}(U)=\sigma_u^2,
$$

$$
\varepsilon_{rij}\overset{\mathrm{iid}}\sim G_\varepsilon,\quad
\mathbb E_{G_\varepsilon}E=0,\quad
\operatorname{Var}_{G_\varepsilon}(E)=\sigma^2,
$$

and typically assumes the three families of random variables are mutually independent. A Gaussian likelihood specifies normal distributions for $G_b,G_u,G_\varepsilon$. For fixed $b_{rj}$, one can instead impose $\sum_j b_{rj}=0$ within each recipe, with multiple runs. Without a constraint, arbitrary $c_r$ and the replacements $\alpha'_r=\alpha_r+c_r$ and $b'_{rj}=b_{rj}-c_r$ leave the observation model unchanged, so the parameters are unidentified.

The model illustrates what a design can identify. If a recipe $r$ has only one run $j$, its data cannot separate the recipe mean from that run's deviation. Integrating out $b_{rj}$ gives partial pooling under the zero-mean distributional assumption and adds no training replicates. Comparing models on different inputs also loses the variance reduction that pairing can provide.

For binary or count outcomes, use an appropriate link function or a hierarchical bootstrap suited to the design.

## 5.11 Checkpoint State Determines the Resumed Training Path

A checkpoint that resumes stepwise training generally needs the following.

- Model weights and the optimizer's first and second moments.
- Optimization step count and learning-rate schedule state.
- RNG state for each device and parallel rank.
- Data cursor, shards, sampler, and packing state.
- Loss scaling and mixed-precision state.
- Parallelism topology, kernels, and versioned configuration.

Restoring only weights can initialize a new run. For resumption, compare the sample order, optimizer state, and update step on both sides of the interruption. If a checkpoint can be written during gradient accumulation, also save accumulated gradients and the current microbatch position. A seamless loss curve still needs these state checks to establish that training resumed at the intended step.

For statistical reproduction, record which runs were selected and by which rule. Publishing only the best run on validation data amounts to a hyperparameter search over seeds. Account for that selection in statistical analysis.

## 5.12 Inference Can Vary With a Fixed Checkpoint

Even with service temperature set to zero, outputs can change for the following reasons.

- Nondeterministic ordering of parallel reductions or atomic operations.
- Dynamic batching changes the kernel or tensor layout.
- Different quantization scales, device generations, or compiler paths.
- MoE capacity interacts with concurrent requests.
- Rolling updates of the service model, template, or processors.
- Changes in retrieval, tools, or network state.
- Rounding swaps candidates very near the argmax.

To assess determinism, say whether the comparison covers only the model forward pass, the runtime with decoding, or the full product with tools and postprocessing.

## 5.13 Three Reproduction Targets

1. **Step-by-step reproduction.** Parameters, state, and intermediate tensors match within specified tolerances. This supports debugging and numerical checks.
2. **Output reproduction.** A given input produces the same tokens or system result. This supports regression testing.
3. **Statistical reproduction.** Repeated runs agree on a prespecified metric distribution or effect interval. This supports studies of randomized training and decoding.

If intermediate states and the output map match bit for bit, deterministic downstream computation reproduces the output. Numerical tolerances alone allow near-tied candidates to swap. Conversely, bitwise-different implementations can produce identical outputs or similar metric distributions. State the target level and tolerance first.

To generalize a comparison of two artifacts to their training recipes, report the number of independent training runs, how checkpoints were selected, and any failed runs. See [the multi-checkpoint experiment](ch07_model_probability_analysis.md#711-multiple-checkpoints-and-hierarchical-bootstrap) for intervals that reflect those levels.
