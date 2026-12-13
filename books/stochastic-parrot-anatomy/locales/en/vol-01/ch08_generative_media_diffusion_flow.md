# Chapter 8: Generative Media: From Autoregression to Diffusion and Flow

To generate an image, one can model the pixel array directly or generate a compressed representation and use a decoder to reconstruct it. The choice of representation changes what training and sampling operate on. With small text in an image, the representation also has to preserve the strokes through to the result.

## 8.1 What a Generative Model Learns

Write the media as $x$ and the generation condition as $c$. Conditional generation seeks to approximate the data distribution $p_{\mathrm{data}}(x\mid c)$. An autoregressive model can compute sequence likelihood from the individual positions, a VAE trains using a variational bound, and a GAN can specify only how to generate samples from noise. Comparing likelihoods first requires aligned data representations. The probability mass of quantized pixels and the value of a density on continuous noisy pixels are in different units.

## 8.2 Autoregressive Media Models

Images, audio, or video can first be discretized into token sequences and then factorized using the chain rule:

$$
p_\theta(x_1,\ldots,x_T\mid c)
=
\prod_{t=1}^T
p_\theta(x_t\mid x_{<t},c).
$$

With teacher forcing, the negative log-likelihood decomposes into a sum of cross-entropies over positions. A causally masked Transformer can compute those training losses in parallel. Generating one position at a time still requires waiting for the prefix. Two-dimensional images are often converted to discrete indices by a vector quantizer or other codec, then arranged in raster, tiled, or multiscale order. The serialization determines the prefix each position can read. Hierarchical encoding, parallel prediction, and coarse-to-fine decoding change the granularity and cost of generation.

## 8.3 VAEs and Latent Space

A variational autoencoder maps data to latent variables using an approximate posterior $q_\phi(z\mid x)$, reconstructs the data with decoder $p_\theta(x\mid z)$, and specifies a prior $p(z)$. For $x$ such that $0<p_\theta(x)<\infty$ and the terms below are finite, substituting Bayes' rule into the posterior KL gives

$$
\log p_\theta(x)
=\mathcal L_{\mathrm{ELBO}}(x)
+D_{\mathrm{KL}}
\bigl(q_\phi(z\mid x)\,\|\,p_\theta(z\mid x)\bigr).
$$

Since KL divergence is nonnegative, we obtain the evidence lower bound

$$
\mathcal L_{\mathrm{ELBO}}
=
\mathbb E_{q_\phi(z\mid x)}
[\log p_\theta(x\mid z)]
-D_{\mathrm{KL}}
\bigl(q_\phi(z\mid x)\,\|\,p(z)\bigr).
$$

The first term evaluates the decoder's reconstruction on samples from the approximate posterior. The second penalizes departure of the approximate posterior from the prior. When the approximate and true posteriors agree, the bound reaches $\log p_\theta(x)$. If the approximate posterior puts positive mass on a set with zero true posterior mass, the posterior KL is $+\infty$. Defining the bound as $\log p_\theta(x)$ minus this KL gives $-\infty$. Taking a difference between the separately expanded terms can then involve undefined arithmetic on infinities. For a Gaussian approximate posterior, a common reparameterization is

$$
z=\mu_\phi(x)+\sigma_\phi(x)\odot\varepsilon,
\qquad \varepsilon\sim\mathcal N(0,I),
$$

This moves randomness to a parameter-independent $\varepsilon$, allowing backpropagation through a Monte Carlo estimate.

Increasing the KL weight makes it more costly to carry reconstruction information in the latent variable. If the decoder learns to reconstruct with little dependence on $z$, posterior collapse can occur. Lowering the weight may preserve more detail and may also leave the approximate posterior farther from the prior used for generation. Section 8.6 uses an autoencoder to compress pixels into a latent space suitable for iterative generation.

## 8.4 Adversarial Training in GANs

The generator $G$ maps noise to samples. The discriminator $D$ distinguishes real from generated data. The classical minimax objective is

$$
\min_G\max_D\left[
\mathbb E_{x\sim p_{\mathrm{data}}}\log D(x)
+\mathbb E_{z\sim p(z)}\log(1-D(G(z)))
\right].
$$

Suppose $p_{\mathrm{data}}$ and $p_g$ are densities with respect to the same measure. Holding $G$ fixed and allowing any measurable discriminator with values in $[0,1]$, the pointwise optimum where the sum of the densities is positive is

$$
D^*(x)=\frac{p_{\mathrm{data}}(x)}{p_{\mathrm{data}}(x)+p_g(x)}.
$$

Locations where both densities vanish do not affect the objective. Substituting back gives

$$
-\log 4
+2D_{\mathrm{JS}}(p_{\mathrm{data}}\,\|\,p_g).
$$

For disjoint supports, the optimal discriminator outputs $1$ on real samples and $0$ on generated samples, and the Jensen–Shannon divergence reaches $\log 2$. The ideal objective value stays constant as the supports approach each other as long as they remain disjoint. A nonsaturating generator loss or another distribution distance can improve the gradients in practice. During generation, one forward pass of $G$ produces one sample.

## 8.5 Diffusion: Forward Corruption and Reverse Generation

Denoising diffusion first defines a fixed forward Markov process that gradually adds noise to the data. Given $\beta_t\in(0,1)$, set $\alpha_t=1-\beta_t$, $\bar\alpha_0=1$, and $\bar\alpha_t=\prod_{s=1}^t\alpha_s$. Then

$$
q(x_t\mid x_{t-1})
=\mathcal N
\left(x_t;\sqrt{\alpha_t}x_{t-1},\beta_tI\right).
$$

Closure of Gaussians gives the marginal from $x_0$ to any time:

$$
q(x_t\mid x_0)
=
\mathcal N
\left(
x_t;
\sqrt{\bar\alpha_t}x_0,
(1-\bar\alpha_t)I
\right).
$$

This allows direct sampling as

$$
x_t=\sqrt{\bar\alpha_t}x_0
+\sqrt{1-\bar\alpha_t}\,\varepsilon,
\qquad \varepsilon\sim\mathcal N(0,I).
$$

Given $x_0$, the forward posterior is still Gaussian:

$$
q(x_{t-1}\mid x_t,x_0)
=\mathcal N(x_{t-1};\widetilde\mu_t,\widetilde\beta_tI),
$$

where

$$
\widetilde\mu_t
=\frac{\sqrt{\bar\alpha_{t-1}}\beta_t}{1-\bar\alpha_t}x_0
+\frac{\sqrt{\alpha_t}(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}x_t,
\qquad
\widetilde\beta_t
=\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t.
$$

Under the stated noise schedule, this is a nondegenerate Gaussian for $t\ge2$. At $t=1$, $\widetilde\beta_1=0$ and $\widetilde\mu_1=x_0$, giving a Dirac measure at $x_0$.

For $t\ge2$, the reverse model often uses a Gaussian kernel

$$
p_\theta(x_{t-1}\mid x_t,c)
=\mathcal N\bigl(x_{t-1};\mu_\theta(x_t,t,c),\Sigma_\theta(x_t,t,c)\bigr)
$$

to approximate the reverse conditional distribution given only $x_t,c$. Averaging the forward posterior above over $q(x_0\mid x_t,c)$ gives a mixture in general. The last step returns to the data representation. For quantized images, the original DDPM uses Gaussian mass in each pixel's quantization interval to define its final probability. The quality of a standard Gaussian as initialization depends on the residual signal $\sqrt{\bar\alpha_T}x_0$ and noise variance $1-\bar\alpha_T$ at the endpoint. A common simplified noise-prediction objective is

$$
\mathbb E_{\substack{(x_0,c)\sim p_{\mathrm{data}},\,t\sim\rho\\
\varepsilon\sim\mathcal N(0,I)}}
\left[
\left\|
\varepsilon-\varepsilon_\theta(x_t,t,c)
\right\|_2^2
\right],
\qquad
x_t=\sqrt{\bar\alpha_t}x_0
+\sqrt{1-\bar\alpha_t}\,\varepsilon.
$$

Here $\rho$ is the distribution for sampling time steps, often discrete uniform. The simplified MSE can place more training emphasis on times given less weight in the full variational objective. See the [original DDPM paper](SOURCE_NOTES.md#user-content-ref-ho-ddpm-2020) for the original objective and pixel decoding at the final step.

### 8.5.1 Noise, Clean Samples, Scores, and Velocity

Write $a_t=\sqrt{\bar\alpha_t}$ and $s_t=\sqrt{1-\bar\alpha_t}$, so $x_t=a_tx_0+s_t\varepsilon$. There are several ways to parameterize the output of the network.

- $\varepsilon$-prediction estimates the noise directly.
- $x_0$-prediction estimates the clean sample directly.
- Score prediction estimates $\nabla_{x_t}\log q_t(x_t\mid c)$.
- $v$-prediction uses $v=a_t\varepsilon-s_tx_0$ as the target.

For $s_t>0$ and when differentiation can be interchanged with integration, differentiating the Gaussian mixture density $q_t(\cdot\mid c)$ gives a score equal to the conditional mean of $-(x_t-a_tx_0)/s_t^2$ given $x_t,c$. Substitute $x_t-a_tx_0=s_t\varepsilon$ and use that the conditional mean minimizes squared error to obtain

$$
\varepsilon^*(x_t,t,c)
=\mathbb E[\varepsilon\mid x_t,t,c]
=-s_t\nabla_{x_t}\log q_t(x_t\mid c).
$$

For an unconditional model, drop $c$ to get the corresponding form for $q_t(x_t)$. Conditional training retains $c$ in the conditional expectation and the density used for the score.

For the $v$ parameterization, using $a_t^2+s_t^2=1$ gives the inverse transformation

$$
x_0=a_tx_t-s_tv,
\qquad
\varepsilon=s_tx_t+a_tv.
$$

At fixed $x_t$, these transformations connect different prediction targets. A finite network can still have different training errors across signal-to-noise ratios. The definition of $v$ here uses $a_t,s_t$. Interpreting it as the time derivative of a continuous interpolation requires specifying the time parameterization.

## 8.6 Latent Diffusion

Latent diffusion first encodes the media as a smaller latent representation $z_0=E(x_0)$ and trains a diffusion model to denoise in that space. Generation obtains a new $\widetilde z_0$, then reconstructs it through $D(\widetilde z_0)$. If small text is blurry in the result, first check whether the text in the original image is still legible after $D(E(x_0))$. A blurry reconstruction shows that the autoencoder already loses that detail. With a clear reconstruction, also examine the denoiser and sampling process.

## 8.7 Conditioning and Guidance

A text encoding can enter the denoiser through cross-attention or a joint Transformer. During training, conditioning can be dropped at random so the same network also predicts on unconditional inputs. Classifier-free guidance combines the two predictions during generation.

$$
\widehat\varepsilon
=
\varepsilon_\theta(x_t,t,\varnothing)
+w\bigl(
\varepsilon_\theta(x_t,t,c)
-\varepsilon_\theta(x_t,t,\varnothing)
\bigr).
$$

If the network output and score are linearly related, the same combination is

$$
s_{\mathrm{guided}}(x_t,c)
=s_{\mathrm{uncond}}(x_t)
+w\bigl(s_{\mathrm{cond}}(x_t,c)-s_{\mathrm{uncond}}(x_t)\bigr).
$$

Where the scores are exact and the density positive, Bayes' rule gives their difference as $\nabla_{x_t}\log p_t(c\mid x_t)$. This relation concerns scores at a fixed noise level. Combining the scores at each time generally produces a reverse-sampling endpoint that differs from the clean-data distribution reweighted by the same power. A higher $w$ can improve adherence to the prompt, reduce diversity, or amplify artifacts. Under the convention here, $w=1$ recovers the conditional prediction. Check the formula before comparing this setting with values reported by other implementations. See [Bradley and Nakkiran's analysis of the sampling distribution](https://arxiv.org/abs/2408.09000).

## 8.8 DiT and Flow Matching

A Diffusion Transformer is an alternative to a U-Net denoiser. It splits the latent variables into patch tokens and uses a Transformer to handle time and conditioning. This makes it easier for media generation to share large-scale Transformer training and parallelization infrastructure.

Flow matching first chooses a probability path $p_t$ from base distribution $p_0$ to data distribution $p_1$. It then trains a network to estimate velocities along that path. Given an initial state, integrate the estimated velocity field:

$$
\frac{dx_t}{dt}=v_\theta(x_t,t,c),
$$

The ideal velocity $v_t$ and the conditional density along the chosen path satisfy the continuity equation

$$
\partial_t p_t(x\mid c)
+\nabla_x\!\cdot\!\bigl(p_t(x\mid c)v_t(x,c)\bigr)=0.
$$

For an example, linearly interpolate an independent coupling. Sample $(X,c)$ from the data distribution and independently draw $Z\sim p_0$ and $t\sim\operatorname{Uniform}[0,1]$. Assume $\mathbb E\|X\|_2^2+\mathbb E\|Z\|_2^2<\infty$, and set $X_t=(1-t)Z+tX$. Each interpolation path has velocity $U=X-Z$. The regression objective

$$
\mathcal L_{\mathrm{FM}}
=\mathbb E_{\substack{t\sim\operatorname{Uniform}[0,1],\,(X,c)\sim p_{\mathrm{data}}\\
Z\sim p_0,\,Z\perp(X,c)}}
\left[\left\|v_\theta(X_t,t,c)-U\right\|_2^2\right]
$$

has population $L^2$ optimum $v^*(x,t,c)=\mathbb E[U\mid X_t=x,t,c]$, with equality almost everywhere under the joint distribution. For any smooth compactly supported test function $\varphi$, we have $\partial_t\mathbb E[\varphi(X_t)\mid c]=\mathbb E[\nabla\varphi(X_t)\cdot U\mid c]$. Conditioning the right-hand side again on $X_t$ gives the weak form of the continuity equation with $v^*$. If the dynamics are sufficiently regular and the initial-value problem has a unique transport solution, integrating this ideal velocity from the correct base distribution gives the specified probability path. Actual generation also involves fitting and integration errors.

## 8.9 How One Network Can Produce Different Sampling Trajectories

Even with the same denoiser, DDPM and DDIM can use different schedules, stochastic terms, and numbers of steps. Volume II gives [both updates and a worked example with skipped steps](../vol-02/ch05_iterative_generation.md). Continuous time offers another pair of processes to compare. If the reverse SDE and probability flow ODE start from the same correct terminal distribution, use the exact score, and are solved exactly, their time marginals agree. The reverse SDE has stochastic paths and the ODE a deterministic flow. Estimate their finite-step errors separately. See the [original Score SDE paper](SOURCE_NOTES.md#user-content-ref-song-score-sde-2021).

## 8.10 What Video Must Preserve Across Frames

To process a whole video, connect latent representations along the time axis so that later frames can read earlier objects and actions. For instance, if someone briefly walks behind a door, the frames after they reappear should preserve their clothes, location, and motion. Even individually sharp frames can depict the same person as different people if the later frames cannot access those cues.

## 8.11 Iterative Denoising in Discrete State Spaces

Diffusion can also operate on discrete states. Represent $K$ states as one-hot column vectors and let $Q_t\in[0,1]^{K\times K}$ be a transition matrix with rows summing to 1. Then

$$
q(x_t\mid x_{t-1})
=\operatorname{Cat}\bigl(x_t;x_{t-1}^{\top}Q_t\bigr),
\qquad
q(x_t\mid x_0)
=\operatorname{Cat}\bigl(x_t;x_0^{\top}\overline Q_t\bigr),
$$

Here $\overline Q_t=Q_1Q_2\cdots Q_t$, and the second argument of $\operatorname{Cat}$ is the vector of category probabilities. Uniform replacement, a discrete Gaussian neighborhood, and an absorbing `[MASK]` state give different $Q_t$. The reverse model learns $p_\theta(x_{t-1}\mid x_t,c)$ directly or constructs its reverse kernel by predicting $x_0$.

One parameterization of D3PM predicts a clean-state distribution $\widetilde p_\theta(\tilde x_0\mid x_t,c)$, uses it to weight forward joint probabilities, and normalizes over $x_{t-1}$.

$$
p_\theta(x_{t-1}\mid x_t,c)
\propto
\sum_{\tilde x_0}
q(x_{t-1},x_t\mid\tilde x_0)\,
\widetilde p_\theta(\tilde x_0\mid x_t,c).
$$

If the forward process only lets tokens retain their values or become the absorbing state `[MASK]`, an exact reverse process consistent with it can restore ordinary tokens from `[MASK]`. If a position already contains an ordinary token, the forward kernel shows it can only have come from that same token. Remasking or rewriting ordinary tokens requires an additional update rule. The reverse model can read the same incomplete sequence while predicting states at several positions. See the [original D3PM paper](SOURCE_NOTES.md#user-content-ref-austin-d3pm-2021).

## 8.12 Measuring Generative Quality

Realism, coverage, adherence to conditions, and memorization need different measurements. For images, FID maps real and generated samples into a fixed feature space and fits means $\mu_r,\mu_g$ and covariances $\Sigma_r,\Sigma_g$ before computing

$$
\operatorname{FID}
=\|\mu_r-\mu_g\|_2^2
+\operatorname{tr}\!\left(
\Sigma_r+\Sigma_g
-2(\Sigma_r^{1/2}\Sigma_g\Sigma_r^{1/2})^{1/2}
\right).
$$

FID compares the first two moments of the chosen features, and finite-sample estimates are biased. Fix the feature network, preprocessing, and sample count for comparisons. KID uses squared kernel MMD on the features and can be estimated without bias from two independent samples. A finite-sample estimate can be negative, even though population squared MMD is nonnegative. Precision- and recall-style metrics can help separate sample quality from mode coverage. Their values still depend on the feature space and neighborhood definition. See [FID](SOURCE_NOTES.md#user-content-ref-heusel-fid-2017) and [KID](SOURCE_NOTES.md#user-content-ref-binkowski-kid-2018) for their definitions and discussion of finite samples.

Since these metrics use fixed features, test instruction following separately. For instance, sharp video frames alone do not establish whether the instruction “show the red light, then the green light” was followed. To investigate near reproductions, match outputs against known training images or clips and verify the provenance of any close matches.

## 8.13 Training Data and Provenance

Before training, the same source image may be cropped, resampled, captioned automatically, or deduplicated. To check whether a model version used it, locate that version's training snapshot and follow the processing records to verify the correspondence between the original image and the training example. See [Chapter 12](ch12_model_data_lifecycle.md) for versioning and release records.

The [volume sources](SOURCE_NOTES.md) list the original work behind each approach. The next chapter connects prediction to action and asks how the environment responds when the action changes.
