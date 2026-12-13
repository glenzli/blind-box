# Chapter 7: Multimodal Models

To find a photo in an album with a sentence, it is enough to score how well pictures match the text. To answer what temperature an instrument in the photo displays, a language model needs visual features fine enough to read it. The tasks can share an image encoder while requiring different output interfaces.

## 7.1 Three Basic Architectures

**Dual encoder.** Images and text are encoded into separate vectors and compared for similarity. CLIP can rank a group of images against a text query or compare one image with several class names. Both tasks use the same matching score.

**Encoder, connector, and language model.** A visual or audio encoder first extracts features. These reach the language model through projection, compression, or cross-attention. LLaVA, Flamingo, and BLIP-2 illustrate lightweight projection, gated cross-attention, and a query transformer, respectively. The detail preserved at this interface determines what the language model can see.

**Unified sequence model.** Each modality is converted into a sequence readable by a shared backbone. Text tokens and image codes, for instance, can enter the same Transformer. The model may still use specialized encoders for its inputs and choose modality-specific decoders for its outputs.

## 7.2 Turning Images into Sequences

Let the batched image tensor be $X\in\mathbb R^{B\times H\times W\times C}$. A Vision Transformer divides each image into $P_h\times P_w$ patches. If the side lengths are divisible, then

$$
N_h=\frac{H}{P_h},\qquad
N_w=\frac{W}{P_w},\qquad
N=N_hN_w.
$$

Patch $i$ is flattened into a row vector $u_i\in\mathbb R^{P_hP_wC}$ and passed through the shared projection

$$
z_i=u_iE+b+p_i,
\qquad
E\in\mathbb R^{P_hP_wC\times d}
$$

to give the visual token $z_i$. The terms $b,p_i$ are row vectors of width $d$, and $p_i$ encodes spatial position. Some encoders also add a classification token. With the patch size, model width, and head count fixed, doubling both image dimensions quadruples the number of spatial tokens and increases dense attention's scoring and weighted combination cost by about sixteen times. The layer also includes projections whose cost grows linearly with the number of tokens.

Shrinking the entire image reduces the token count and can erase small print. Keeping the original resolution within tiles preserves more local detail, and the model also needs the position of each tile in the original image. Reading an entire line typically requires connecting character strokes that landed in adjacent tiles.

![A Vision Transformer splits an image into patch tokens](../../../vol-01/chapter_06/images/vit_patchify_demo.png)

## 7.3 Contrastive Learning and Shared Representations

Given a batch of paired images and text, the dual encoder produces unit vectors $v_i,t_i\in\mathbb R^d$. Define the logit

$$
s_{ij}=\frac{v_i^\top t_j}{\tau},
\qquad \tau>0.
$$

A common contrastive objective raises the similarity of matching pairs and treats the other pairings in the batch as negatives. In the image-to-text direction,

$$
\mathcal L_{I\to T}
=
-\frac1B\sum_{i=1}^B
\log
\frac{\exp(s_{ii})}
{\sum_{j=1}^B\exp(s_{ij})}.
$$

$\tau$ controls the sharpness of the softmax. The text-to-image direction normalizes each column. The CLIP-style symmetric objective is

$$
\mathcal L_{\mathrm{sym}}
=\frac12(\mathcal L_{I\to T}+\mathcal L_{T\to I}).
$$

Other pairings in the batch may also be valid answers. Suppose two identical captions are assigned to two different images. A deterministic encoder gives the captions the same vector. For either image, the probability of its designated caption in the row softmax is at most $1/2$, and the example loss is at least $\log 2$. That part of the loss comes from the pairing rule. The [appendix on contrastive learning](../appendices/learning-notes/a.12_contrastive_learning.md) derives the effects of in-batch negatives, temperature, and gradients.

## 7.4 Connecting Visual Features to a Language Model

Suppose the visual encoder outputs $V\in\mathbb R^{N\times d_v}$ and the language model has hidden width $d$. The connector can expose at least three distinct interfaces.

**Per-token projection.** The simplest connector computes

$$
Z=VW+b,
\qquad W\in\mathbb R^{d_v\times d},
$$

and inserts $Z$ into the language context as visual tokens. It keeps the token count $N$ and applies the same affine transformation at each position. The projection itself performs no aggregation across patches.

**Query-based compression.** Write the $M$ learned queries as $Q\in\mathbb R^{M\times d}$, typically with $M\ll N$. One cross-attention step is

$$
R
=\operatorname{softmax}
\left(\frac{(QW_Q)(VW_K)^\top}{\sqrt{d_h}}\right)
(VW_V),
\qquad R\in\mathbb R^{M\times d_h}.
$$

This is the single-head form. Here $W_Q$ projects width $d$ to $d_h$, and $W_K,W_V$ project width $d_v$ to $d_h$. The softmax normalizes the $N$ keys for each query. Fixing $M$ controls the number of tokens reaching the language model, though the connector still reads the visual features. Each task should test which information survives compression.

**Reading at selected layers.** Cross-attention can be inserted into several language model layers, using text hidden states as queries and visual features as keys and values. That lets the model read visual tokens without incorporating all of them into its autoregressive prefix. Each insertion adds read costs and changes the computation of the frozen language model.

If the original image contains a line of small print, first check whether it is still legible in the resized patches. Changing the connector can test whether compression discarded relevant features. Providing a transcription of the same line can then test whether the language component understands it.

## 7.5 How BLIP-2 Trains the Connector

BLIP-2 freezes the visual encoder in both stages. In the first stage, the query transformer uses image features for image-text contrastive learning, matching, and image-conditioned text generation. In the second stage, a linear projection connects the query outputs to a frozen language model, and training continues on the vision-to-language generation interface. The example shows where learning occurs and how the interface can be adapted while preserving both pretrained models. See the [original BLIP-2 paper](SOURCE_NOTES.md#user-content-ref-li-blip2-2023).

## 7.6 Audio and Speech

Let the discrete waveform be $x[n]$. The short-time Fourier transform breaks it up into windowed segments. The coefficient at frequency bin $k$ in frame $m$ is

$$
X(m,k)=\sum_n x[n]w[n-mR]e^{-2\pi i kn/N_f},
$$

where $w$ is a finite-length window function, $R$ is the interval in samples between adjacent frames, $N_f$ is the transform length, and $k=0,\ldots,N_f-1$. Whisper takes log-Mel spectral features as input and emits text tokens from its decoder. Another approach uses a neural audio encoder to quantize the waveform into discrete indices that a generative model can predict.

For a waveform sampled at rate $f_s$, the frame rate is $f_s/R$ and the frequency-bin spacing is $f_s/N_f$. Increasing $N_f$ with zero padding produces more closely spaced bins. The ability to separate nearby frequencies still depends on the length and shape of the window. Low-pass filtering before downsampling reduces aliasing from components above the new Nyquist frequency.

When speech is transcribed before question answering, one can check separately whether transcription got the words wrong and whether the language model misunderstood the sentence. A transcript containing only the words leaves the later model unable to check pitch and intonation, the speaker, or background sounds directly. A model that receives speech directly can preserve such cues. Their usefulness still depends on the encoding and training.

## 7.7 Video Adds a Time Axis

Let the video tensor be $X\in\mathbb R^{T\times H\times W\times C}$. With nonoverlapping tubelets of size $P_t\times P_h\times P_w$ and all dimensions divisible, the number of tokens is

$$
N
=\frac{T}{P_t}\frac{H}{P_h}\frac{W}{P_w}.
$$

Full spatiotemporal attention still has a leading term of $O(N^2d)$. Factorized attention first applies spatial attention at each time and then applies temporal attention at each fixed spatial position, giving an approximate score-computation cost of

$$
O\!\left(T_sN_s^2d+N_sT_s^2d\right),
$$

where $T_s=T/P_t$ and $N_s=HW/(P_hP_w)$. Attention reads along the separate axes. Motion across positions requires several rounds of mixing to represent. Sampling also affects what is visible. If a light turns on and off between adjacent sampled frames, both frames may show it dark.

Play a short clip of two lights turning on in sequence both forwards and backwards to get two clips with the same frames. The correct answer to “Did a red light appear?” stays the same. The answer to “Which light came on first?” should reverse with the order of the frames. The second question tests the model's response to a change in temporal order.

## 7.8 Where Multimodal Hallucinations Come From

If a model gets the color of a cup wrong, compression may have erased the signal, the model may have associated the question with another cup, or the answer may reflect a common phrase in its language data. If the question leaves the cup unspecified, check the reference answer too. Overall accuracy makes these sources of error hard to distinguish.

Use two natural images that differ only in the target cup's color, with the same question and other content. Correctly changing the answer with the target color provides evidence that the model relies on that visual information. Occluded images and text-only inputs offer other controls, though occlusion itself changes the input. If the cup was unclear in the original image, evaluate the model's ability to recognize insufficient evidence separately.

## 7.9 Model Artifacts and System Boundaries

The system may call OCR or an object detector and pass the external result to the language model. When comparing two image-and-text systems on reading accuracy, record the actual image resolution used and whether external OCR was enabled.

Architecture sources include [ViT](SOURCE_NOTES.md#user-content-ref-dosovitskiy-2020), [CLIP](SOURCE_NOTES.md#user-content-ref-radford-clip-2021), [LLaVA](SOURCE_NOTES.md#user-content-ref-liu-llava-2023), [Flamingo](SOURCE_NOTES.md#user-content-ref-alayrac-flamingo-2022), and [Whisper](SOURCE_NOTES.md#user-content-ref-radford-whisper-2022). Giving a model text and asking it to produce a photo requires it to generate the image representation itself. Chapter 8 starts with pixels and discrete image codes.
