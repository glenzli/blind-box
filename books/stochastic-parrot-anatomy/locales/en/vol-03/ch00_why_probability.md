# Chapter 0: Why a Deterministic Machine Still Uses Probabilities

In [the text example from Volume II](../vol-02/ch07_end_to_end_traces.md#72-trace-one-fixed-artifacts), the first selection is the highest-scoring token, “air molecules” (空气分子). Sampling could pick a different token from the same scores. Even if the same answer appears repeatedly, its correctness still needs to be checked. These questions concern the probabilities the model computes, the choices the decoder makes, and the evidence used to judge the answer.

## 0.1 A Probability Can Be Computed Before a Sample Is Drawn

Let $\theta$ be the model parameters, $x$ the context the model actually sees, and $V$ a nonempty finite vocabulary. The model computes logits $z=f_\theta(x)\in\mathbb R^{|V|}$ and applies softmax.

$$
q_\theta(v\mid x)=\frac{e^{z_v}}{\sum_{u\in V}e^{z_u}}.
$$

With deterministic operators and numerical settings, fixing $\theta,x$ fixes the probability vector. The decoder can sample from that distribution or select the highest-scoring token. Reproducing the sentence also requires knowing which decision rule was used.

## 0.2 Which Probability Do You Mean?

In the table, $X$ is the input used and $H$ denotes relevant conditions absent from the input. $Y$ represents a different outcome in each row, such as a world event, a response in a training record, or a generated token.

| Level | Typical object | Conditions to state |
|---|---|---|
| World and task | $P_W(Y\mid X,H)$ | The target population, the situation, and the event |
| Observations and training data | $P_D(X,Y)$, $P_{\mathrm{train}}$ | Which records are retained and how training samples and weights them |
| Learned model | $q_\theta(Y\mid X)$ | The fixed model artifact, vocabulary, and input actually received |
| Training run | $\Theta=A(D,\Omega)$ | The dataset artifact $D$ and which run conditions $\Omega$ vary |
| Decoded output | $Y_{\mathrm{dec}}\sim K_{\theta,\delta}(\cdot\mid X)$ | Temperature, truncation, constraints, and stopping rules $\delta$ |
| Complete system | $Y_{\mathrm{sys}}\sim P_{\mathrm{sys}}(\cdot\mid r)$ | Versioned request $r$, routing, tools, filtering, and failure handling |

“Answer A has probability 0.7” might refer to a candidate score or to how often A actually appears across runs. A reproducible claim specifies the input, population, probability level, and rule for counting an output as A.

## 0.3 Four Sources of Variation

**Uncertainty within the observed conditions.** The text “After the meeting, he” leaves the person, meeting outcome, and purpose of the writing unknown. A continuation might be determined once those details are supplied. With only the visible text, several continuations remain in the mixture.

**Variation across models.** Training on the same data can yield different parameters and predictions. Two parameter sets can also differ only by a relabeling of hidden units and make identical predictions. To compare variation across models, fix the evaluation inputs and decoding rules and swap in independently trained checkpoints.

**Randomized algorithms.** Initialization, shuffling, and generation sampling can read pseudorandom state. With the checkpoint fixed, two draws from the same distribution can yield different sentences simply by following different sampled paths.

**Variation in the execution environment.** Even with a fixed seed, scheduling, numerical computation, changes of version, and tool state can affect visible results. Check which conditions were actually fixed before trying to repeat an experiment.

These distinctions change the experimental design. To measure variation across training runs, repeat the training. To measure how often a product errs, define the error event and record the versions and execution protocol that produced the answers. See [the Volume III appendix](APPENDIX_PROBABILITY.md) for the probability tools.
