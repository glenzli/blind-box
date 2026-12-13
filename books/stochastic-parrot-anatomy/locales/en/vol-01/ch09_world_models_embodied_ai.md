# Chapter 9: World Models, Embodied AI, and VLA

Predicting the next frame of a stationary cup and choosing a grasp that will keep it from slipping require different information. Prediction can start from the actions already in a recording. Planning also calls for comparing actions that have yet to be taken and their possible consequences.

![Interfaces for generative media, world models, and action systems](../../../vol-01/chapter_06/images/world_model_media_stack.svg)

## 9.1 A Minimal World Model Interface

Let the hidden state of the environment be $s_t\in\mathcal S$. After receiving observation $o_t\in\mathcal O$, the agent takes action $a_t\in\mathcal A$ and receives reward $r_t$ and the next observation $o_{t+1}$. In this partially observable Markov model, one step is generated as

$$
s_{t+1}\sim P(\cdot\mid s_t,a_t),
\qquad
o_{t+1}\sim O(\cdot\mid s_{t+1}),
\qquad
r_t\sim R(\cdot\mid s_t,a_t).
$$

Given $(s_t,a_t)$, reward and transition are conditionally independent in this example. The new observation depends only on the successor state. The history the agent can use is

$$
h_t=(o_0,a_0,r_0,\ldots,a_{t-1},r_{t-1},o_t).
$$

If the environmental model is known, the belief $b_t(s)=\Pr(s_t=s\mid h_t)$ over discrete states can be used to predict the future. If actions are selected using only the visible history, the new reward $r_t$ and observation $o_{t+1}$ give the Bayesian update

$$
b_{t+1}(s')\propto
O(o_{t+1}\mid s')\sum_s
P(s'\mid s,a_t)R(r_t\mid s,a_t)b_t(s),
$$

Normalize when the right-hand side has positive total mass. Here the formula is written for discrete observations and rewards. When the reward carries information about the state, both the reward and the new observation contribute to the update. If the environmental model is unknown or its state space is too large, the system often learns an approximate latent state $z_t=f_\phi(h_t)$ from the history. In the ideal case of sufficiency for control, the distribution of future observations and rewards for any given action sequence depends on the history only through $z_t$. Training objectives usually test only part of that condition. See the [POMDP survey by Kaelbling, Littman, and Cassandra](https://doi.org/10.1016/S0004-3702(98)00023-X).

A common kind of learned model approximates transitions in latent space and predicts observations or rewards from the latent state.

$$
z_{t+1}\sim p_\theta(\cdot\mid z_t,a_t),
\qquad
\widehat o_t\sim p_\theta(\cdot\mid z_t),
\qquad
\widehat r_t\sim p_\theta(\cdot\mid z_t,a_t).
$$

For planning, the state must also preserve information needed to compare actions. If contact with the object changes when a gripper should stop, a model that ignores contact can still reconstruct the scene while losing information needed for control.

## 9.2 Learning Latent States

Many models maintain both a deterministic recurrent state $h_t^{\mathrm{det}}$ and a stochastic latent variable $z_t$. One general training interface has

$$
\begin{aligned}
h_t^{\mathrm{det}}&=f_\theta(h_{t-1}^{\mathrm{det}},z_{t-1},a_{t-1}),\\
p_\theta(z_t\mid h_t^{\mathrm{det}})&\quad\text{(dynamics prior)},\\
q_\phi(z_t\mid h_t^{\mathrm{det}},o_t)&\quad\text{(observation posterior)}.
\end{aligned}
$$

Fix the initial recurrent state and latent variable, and treat the action sequence as an input to the generative model. Given the current recurrent state, the approximate posterior below also reads $o_t$. If an observed reward supplies information about the state, the model at time $t$ can also read $r_{t-1}$. Take $\beta\ge0$ and assume the terms below are finite. The training loss is

$$
\mathcal L_{\mathrm{WM}}
=\sum_t\mathbb E_{q_\phi}
\left[
-\log p_\theta(o_t\mid h_t^{\mathrm{det}},z_t)
-\log p_\theta(r_t\mid h_t^{\mathrm{det}},z_t,a_t)
+\beta D_{\mathrm{KL}}\!\left(
q_\phi(z_t\mid h_t^{\mathrm{det}},o_t)
\,\|\,
p_\theta(z_t\mid h_t^{\mathrm{det}})
\right)
\right].
$$

Write the observations, rewards, actions, and latent variables of a trajectory as $o,r,a,z$. The joint density $p_\theta(o,r,z\mid a)$ factorizes step by step into the dynamics prior and the two likelihood terms above. Applying the [latent variable decomposition from Chapter 8](ch08_generative_media_diffusion_flow.md#83-vaes-and-latent-space) with $\beta=1$ gives

$$
\log p_\theta(o,r\mid a)
\ge
\mathbb E_{q_\phi(z\mid o,a)}
\left[\log p_\theta(o,r,z\mid a)-\log q_\phi(z\mid o,a)\right]
= -\mathcal L_{\mathrm{WM}}.
$$

Split the middle log-ratio across time steps. Conditional on the preceding latent states, the log prior minus the log approximate posterior has conditional expectation equal to negative KL. Its sign is reversed in the loss. For $\beta>1$, the additional nonnegative penalty keeps $-\mathcal L_{\mathrm{WM}}$ a lower bound. The bound can fail for $0\le\beta<1$. Take a one-step model whose approximate posterior equals the true posterior, and suppose that posterior differs from the prior. The standard bound already equals the log-likelihood. Reducing the weight of the positive KL term raises the maximization objective above the log-likelihood. See [Dreamer's reconstruction objective](SOURCE_NOTES.md#user-content-ref-hafner-2019).

The objective can also include continuation probabilities, termination, constraints, or representation prediction. During training, the approximate posterior can use the real observation $o_t$ to correct the latent state. In a trajectory imagined by the model, there are no further real observations. The dynamics prior advances the latent state, and early errors can propagate through later predictions.

## 9.3 From Pixel Prediction to Task State

Pixel reconstruction rewards visual detail, while reward prediction focuses on feedback relevant to the task. To test whether a latent state preserves control information such as velocity or contact, add or remove the relevant signal from the same kind of representation. Hold the downstream policy and its training conditions fixed and compare execution outcomes.

## 9.4 Planning in Imagined Trajectories

Given a candidate action sequence $a_{t:t+H-1}$, the model can predict forward in latent space and estimate the sequence's accumulated objective:

$$
J(a_{t:t+H-1})
=
\mathbb E_\theta
\left[
\sum_{k=0}^{H-1}\gamma^k r_{t+k}
+\gamma^H V(z_{t+H})
\right].
$$

Model predictive control often compares several action sequences per planning cycle, executes the first few steps of the best-scoring sequence, and then replans after a new observation. Random search can draw candidates directly from a proposal distribution and rank them by $J$. The cross-entropy method fits the next sampling distribution to high-scoring candidates, for example by using their means and coordinate-wise variances to update a diagonal Gaussian proposal.

Dreamer instead uses trajectories generated by the model to train a latent-space policy and value function. The trained policy can produce actions directly. To separate the contributions of the model and planner, hold the planner and compute budget fixed and replace only the model that predicts the future.

## 9.5 Why Model Error Grows with the Horizon

A finite-horizon bound shows how errors accumulate. Compare the true and learned models on the same state and action spaces under a fixed Markov policy $\pi(a\mid s)$. Let $r(s,a)$ and $\widehat r(s,a)$ be the two models' expected one-step rewards. First assume that for all $(s,a)\in\mathcal S\times\mathcal A$,

$$
|r(s,a)-\widehat r(s,a)|\le\varepsilon_r,
\qquad
|r(s,a)|\vee|\widehat r(s,a)|\le R_{\max}.
$$

The error conditions can also be checked on a common set of states closed under both dynamics. It must cover the reachable states of both models from the same initial distribution under the same policy. The learned model may reach a state the true model never visits. Define the dual norm of the difference of the transition kernels as

$$
\|P(\cdot\mid s,a)-\widehat P(\cdot\mid s,a)\|_*
=\sup_{\|f\|_\infty\le1}
\left|
\mathbb E_{P(\cdot\mid s,a)}f
-\mathbb E_{\widehat P(\cdot\mid s,a)}f
\right|
\le\varepsilon_p,
$$

Take $0\le\gamma\le1$, and define the $h$-step value here to be the **discounted return with no terminal value**:

$$
V_0^P=V_0^{\widehat P}=0,
$$

$$
V_h^P(s)
=\mathbb E_{a\sim\pi(\cdot\mid s)}
\left[r(s,a)+\gamma
\mathbb E_{s'\sim P(\cdot\mid s,a)}V_{h-1}^P(s')\right],
$$

Define $V_h^{\widehat P}$ analogously using $\widehat r,\widehat P$. Let

$$
\Delta_h=\sup_s|V_h^P(s)-V_h^{\widehat P}(s)|.
$$

The reward bound gives $\|V_{h-1}^P\|_\infty\le R_{\max}\sum_{j=0}^{h-2}\gamma^j$. Add and subtract $\mathbb E_{\widehat P}V_{h-1}^P$ in the Bellman recursion. Bounding the two terms by the kernel error and by $\Delta_{h-1}$, respectively, gives

$$
\Delta_H
\le \varepsilon_r+\gamma\Delta_{H-1}
+\gamma R_{\max}\varepsilon_p
\sum_{j=0}^{H-2}\gamma^j,
$$

and hence

$$
\Delta_H
\le \varepsilon_r\sum_{j=0}^{H-1}\gamma^j
+R_{\max}\varepsilon_p
\sum_{j=1}^{H-1}j\gamma^j.
$$

When $\gamma=1$, this becomes

$$
\Delta_H
\le H\varepsilon_r
+\frac{H(H-1)}2R_{\max}\varepsilon_p.
$$

If the true model and learned model use terminal values $V$ and $\widehat V$, respectively, let $\|V\|_\infty\le V_{\max}$ and $\|V-\widehat V\|_\infty\le\varepsilon_V$. The bound picks up an additional $\gamma^H(\varepsilon_V+H\varepsilon_pV_{\max})$. The term $\varepsilon_V$ comes from using different value functions at the same terminal state. The term $H\varepsilon_pV_{\max}$ comes from the different terminal-state distributions. To bound it, replace each of the $H$ transition steps by the other model's kernel one at a time. Each replacement changes the value by at most $\varepsilon_pV_{\max}$.

Without discounting, the accumulated transition-error term in this bound can grow quadratically with the horizon even when the one-step error is uniformly controlled. If the data cover only states commonly visited by a behavior policy while the planner compares rarely attempted actions, the global error assumption has not been established. Using a shorter prediction horizon and replanning after new observations reduces reliance on long predictions that have not been checked.

To connect individual value estimates to the action chosen, use a common error bound across the candidate set. Take a nonempty finite set of candidates and fix the initial state, prediction horizon, discount, and terminal scoring convention. Suppose the true score $J_P(c)$ and model score $J_{\widehat P}(c)$ of every candidate $c$ satisfy $|J_P(c)-J_{\widehat P}(c)|\le\Delta$. Let $c^*$ be a highest-scoring candidate under the true model and $\widehat c$ a highest-scoring one under the learned model. Then

$$
J_P(c^*)\le J_{\widehat P}(c^*)+\Delta
\le J_{\widehat P}(\widehat c)+\Delta
\le J_P(\widehat c)+2\Delta.
$$

The two estimation errors can point in opposite directions. Consider two one-step candidates, no immediate reward, and $\gamma=1$. Give success terminal value $1$ and failure value $0$. The true success probabilities are $(0.52,0.49)$ and the model estimates are $(0.50,0.51)$. Each estimate is off by only $0.02$, yet the planner selects the second candidate, losing $0.03$ in true value. That loss falls within $2\Delta=0.04$.

If repeated training produces models that disagree about the outcome of an action, the disagreement can be a clue to model uncertainty. Even when the models agree, the same environment can produce more than one outcome under the same action.

## 9.6 Can Recordings Predict the Effects of Untried Actions?

Imagine two identical-looking toys that differ only in one right-hand button. Pressing it lights a red lamp in one toy and a green lamp in the other. If the training videos contain only presses of the left-hand button, all videos may look identical across the two toys. A realistic video predictor still has not determined what happens when the right-hand button is pressed. Distinguishing the two sets of dynamics requires observations covering that action or additional structural assumptions that distinguish the responses.

## 9.7 Representation Prediction and JEPA

A Joint Embedding Predictive Architecture (JEPA) can predict a representation of a target region. In I-JEPA training, the model uses visible regions of an image to predict the encoder representation of a masked region, learning an image representation. To use such a representation to compare actions, add appropriate training objectives and evaluations. See the [original I-JEPA paper](SOURCE_NOTES.md#user-content-ref-assran-ijepa-2023).

## 9.8 From Language Conditions to Robot Actions

A vision-language-action model takes visual observations and language goals as input and emits discrete action tokens, end-effector increments, or continuous control representations. A high-level policy can be written as

$$
a_t\sim\pi_\theta(\cdot\mid o_{\le t},g,e),
$$

where $g$ is the language goal and $e$ describes the robot embodiment, available tools, and environmental context. The same language command can pose different control problems for different arms, camera calibrations, and action vocabularies.

If the training data consist of trajectories $\tau=(e,g,o_0,a_0,\ldots)$ labeled by robot and environment $e$, the simplest behavior-cloning objective is

$$
\mathcal L_{\mathrm{BC}}
=-\mathbb E_{\tau}\sum_t\log\pi_\theta(a_t\mid o_{\le t},g,e).
$$

Continuous actions can be represented by Gaussian or mixture density models, or discretized into tokens coordinate by coordinate. Discretization lets a system reuse language model cross-entropy and introduces quantization error and an imposed ordering of dimensions. Action chunking predicts $K$ control steps at once, reducing the frequency of model calls and improving short-term coherence. Longer open-loop execution slows responses to new observations. Methods such as Diffusion Policy model a continuous action segment by conditional denoising, allowing multimodal action distributions. They still need to decide how many steps to execute and when to replan.

Behavior cloning trains on the state distribution in the demonstrations. If a robot knocks a cup aside on its first attempt to grasp it, the next camera image may already lie outside the situations common in the demonstrations and make the next action more error-prone. Adding demonstrations of recovery after such a disturbance is one way to improve coverage. Actual recovery requires a closed-loop test.

## 9.9 Hierarchical Control

The task layer can decompose “put the cup on the tray” into grasping, moving, and placing. Trajectory planning supplies joint or end-effector paths. A controller issues velocity, position, or torque commands at its own frequency. A request to “go slower” must be converted at the execution layer into a checkable speed limit. Motion planning, collision checking, and emergency stops each have their own inputs and timing constraints.

## 9.10 Where the Data Come From

Data for embodied models can come from teleoperation, autonomous robot collection, simulation, video, human annotation, or synthetic trajectories. Different robots have different joints, cameras, and action spaces. Mixing their data requires adaptation to the robot embodiment or a shared abstract action space.

Internet videos offer broad visual semantics but usually lack precise actions, camera calibration, and force feedback. Robot trajectories include actions, but they are smaller in scale and cover limited environments. Much of VLA training design is about connecting these data sources. Unifying action spaces through text labels alone can hide differences in embodiment. Shared end-effector poses still depend on coordinate systems, control frequencies, and reachable-region conventions.

## 9.11 Sim-to-Real Transfer and Events Outside the Model

Simulation can produce collisions, recovery situations, and rare scenarios inexpensively. Real friction, materials, sensor noise, and human behavior are hard to model fully. Domain randomization, system identification, and real-world fine-tuning can narrow the gap. Tests on the actual hardware are still needed to see what differences remain.

For real deployment, report near misses, human takeovers, stopping distances, maximum contact force, and stable states after failure. Average task success alone leaves physical risks unmeasured. Record the simulation randomization distribution as well. Performance within its support leaves robustness to events beyond it untested.

## 9.12 How to Test Whether a Model Learned World Structure

An offline evaluation can give the model identical initial observations and recorded actions and check how open-loop prediction changes with horizon. A closed-loop evaluation lets the model participate in selecting actions, which then take the environment to different states. Record task return and whether the system recovers after layout changes or disturbances. These evaluations answer separate questions about prediction and control.

For related experiments, see the [volume sources](SOURCE_NOTES.md). The next chapter returns to digital systems and examines how they retrieve and retain information outside a limited context window.
