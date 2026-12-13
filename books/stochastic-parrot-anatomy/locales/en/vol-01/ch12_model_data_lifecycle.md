# Chapter 12: The Model, Data, and Deployment Lifecycle

A service log records only “latest,” and days later an incorrect response can no longer be replayed. The alias may now resolve to different weights, and the service may also have changed its tokenizer, prompt template, or retrieval index. To trace the difference, first identify the model release package, the training sources, and the configuration that was live.

## 12.1 What Goes into a Model Artifact?

A loadable release package should identify the architecture, weights, vocabulary and tokenizer, numerical format, quantization parameters, and required runtime environment. Compatibility can also depend on special tokens, adapters and their order of application, shard layout, and custom loading code.

A manifest can record the canonical path $p_i$ and digest $h_i=H(\operatorname{bytes}_i)$ of each file, then compute a root digest over the manifest and file digests sorted by path.

$$
h_M=H\!\left(\operatorname{Encode}
\bigl(\text{manifest},(p_1,h_1),\ldots,(p_n,h_n)\bigr)\right).
$$

$\operatorname{Encode}$ should fix the path representation, field boundaries, and encoding. Comparing a digest recomputed from the downloaded file against a trusted reference can verify byte equality under the relevant hash assumptions. A signature and a trusted association between key and publisher help verify identity. Training provenance and model behavior still require their own records or experiments.

## 12.2 The Training Recipe and the Final Weights

The same weight structure can arise from different data snapshots and optimization paths. Rerunning training requires the code, data order, loss, optimizer, hyperparameters, random state, and the state needed to resume from a checkpoint. Bit-for-bit reproduction also requires fixing the devices and numerical operations. Even with the same initialization, changing the order of a parallel reduction can change the subsequent optimization path.

Different research questions need different checks. Verifying a derivative can begin with a numerical tolerance on a particular tensor. Verifying a performance result also calls for an evaluation protocol, a number of seeds, and the variability of the metric. Replaying a request given fixed weights and serving configuration is a separate task covered in [Volume II](../vol-02/README.md).

## 12.3 The Data Pipeline

Training data pass through parsing, cleaning, deduplication, labeling, filtering, mixing, splitting, and freezing. Retaining the inputs, outputs, and processing rules for each step makes it possible to trace how a source object became a training record. A deduplication cluster can combine several sources. Stable IDs and source references help check that relationship and locate near-duplicates in an evaluation set.

Content digests are useful for checking exact byte equality. To check near-duplicates, specify the features, thresholds, and sampling method used in the inspection. Training and evaluation directories may be stored separately while still sharing sources, near-duplicates, or examples later used to tune the system.

## 12.4 Derivative Models Form a Graph

A single base model can yield a domain-tuned version and adapters for several tasks. A quantized version depends on the checkpoint selected for it. A distilled model is also linked to its teachers and the data used. Release records should state the parent versions, transformations, and artifacts produced. To trace an old defect, follow the derivation graph to see which descendants are still live, available for rollback, or already distributed offline.

## 12.5 Feedback from Synthetic Data

Alongside the generator version, record the prompts and decoding settings, who or what screened the outputs, and how the accepted results entered the mix. Otherwise it can be hard to tell whether a rare phrasing came from the original material or was amplified over successive rounds of generation and filtering.

Suppose the next training distribution mixes the real-data distribution $P_{\mathrm{real}}$ with the synthetic distribution $Q_t$ after the current round of filtering, and that $\lambda_t\in[0,1]$ is the actual sampling weight of the synthetic data.

$$
P_{t+1}=(1-\lambda_t)P_{\mathrm{real}}+\lambda_t Q_t.
$$

For any statistic $f$ integrable under both distributions, linearity of expectation gives

$$
\mathbb E_{P_{t+1}}f-\mathbb E_{P_{\mathrm{real}}}f
=\lambda_t\left(\mathbb E_{Q_t}f-\mathbb E_{P_{\mathrm{real}}}f\right).
$$

For example, suppose a rare wording has weight $1\%$ in the real corpus and is absent from the synthetic samples in this round. If synthetic data make up $60\%$ of the mix, the wording's weight drops to $0.4\%$. This calculation describes the current round. The next $Q_t$ depends on the new model, prompts, and filter. Controlled training runs can help distinguish loss of coverage during generation from loss during filtering.

## 12.6 Data Deletion, Model Updates, and Machine Unlearning

| Where the change occurs | What can be checked |
| --- | --- |
| Original storage | Whether the specified object can still be read, and how backups and derived objects are handled |
| Training snapshot | Whether the new manifest excludes the specified records |
| Retrieval and memory | Whether the updated index can still return the record |
| Deployment routing | Which requests switched to which model, and whether the old version can still be selected |
| Behavior tests | Whether disclosure was observed under the stated query conditions |

Removing a record from a future training snapshot leaves the weights already loaded into a model unchanged. For an unlearning guarantee about the model itself, the reference is a model trained directly on the data after deletion.

Fix a training snapshot $D$ and a set of records to remove, $F$. Use record identities in the snapshot to determine $D\setminus F$. Let $\mathcal A$ be the randomized training procedure and $\mathcal U$ the update algorithm. At the level of model artifacts, exact unlearning requires

$$
\mathcal U(\mathcal A(D),F)\overset d=\mathcal A(D\setminus F).
$$

Let $P,Q$ be the distributions of the two random artifacts. One approximate definition uses direct retraining as the reference and requires the following for every measurable event $E$, with given $\varepsilon\ge0$ and $0\le\delta<1$:

$$
P(E)\le e^\varepsilon Q(E)+\delta,\qquad
Q(E)\le e^\varepsilon P(E)+\delta.
$$

If training state or derived models are released, the proof should say whether they are covered. Sekhari and colleagues allow the unlearning algorithm to access training statistics and apply it to an empty request after retraining. TOFU provides empirical data about forgetting and retention on fixed tasks. See [Sekhari et al. (2021), Definition 2](https://arxiv.org/html/2103.03279) and the [TOFU entry in the volume sources](SOURCE_NOTES.md#user-content-ref-tofu-unlearning-2024).

Even after the new version passes the target tests, check offline copies of the old weights, staged rollout routing, and rollback packages. If a service rolls back to the original snapshot, the old data may still affect later responses.

## 12.7 Deployment Versions

A live version includes the release package actually loaded, conversation template, routing, retrieval version, tool permissions, decoding configuration, and output rules. A verifiable deployment manifest also records which features were enabled in each region, which version an alias actually resolved to, and when those settings took effect. To review a request, use the artifacts and configuration it resolved to at the time.

## 12.8 The Model Supply Chain

Third-party release packages may include custom loaders, plug-ins, or runtime dependencies. Before deployment, verify the origin, dependency versions, license, digests, and signatures in an isolated environment, then load only approved data formats. Safe tensor formats can reduce the risk of executing arbitrary code while deserializing a tensor. Custom loading and pre- and postprocessing still need their own checks. Record provenance and verification material for derived artifacts as well. See the [Safetensors format documentation](https://github.com/safetensors/safetensors).

## 12.9 Staged Rollout, Rollback, and Compatibility

Shadow testing sends a copy of traffic to the new version while users still receive responses from the old one. If the shadow version has tools, run it with an isolated read-only or simulated executor so that responses users never see do not create external writes. A canary sends a small share of real requests to the new version, principally to observe how it works in the actual integration. A randomized A/B test estimates version differences under a stated assignment and analysis protocol.

For a metric where larger is better, let $d=m_{\mathrm{new}}-m_{\mathrm{old}}$ and specify the acceptable degradation $\Delta>0$ in advance. One noninferiority criterion is that the lower confidence bound for $d$ under the chosen analysis exceeds $-\Delta$. Also examine serious failures and tail latency separately. If traffic is assigned by user, account for correlation among repeated requests from the same person. Looking repeatedly at a fixed-sample test threshold and stopping whenever it is crossed changes the error rate. Specify the randomization unit, analysis window, and stopping rule in the experimental plan.

For example, allow accuracy to fall by at most $1$ percentage point. Suppose the estimated difference between new and old versions is $0.2$ percentage points, and the agreed method gives the interval $[-0.7,1.1]$ percentage points. This passes the noninferiority criterion. The interval includes zero, so the data are compatible with a small decline or increase. If another evaluation gives a wider interval $[-1.3,1.7]$ percentage points, it fails the same criterion even with the same point estimate.

Before rolling back, check that the old release package and configuration can be reloaded and that its interface can still handle current traffic. Records written in a new format and messages already sent by the new version remain in place. A rollback drill should check data migration, backward-compatible reads, or compensating steps as appropriate.

## 12.10 Retirement

After taking a model out of routing, check regional copies, rollback and disaster recovery, derived artifacts, evaluation services, caches, and offline releases. Notify callers still using the old interface, freeze the release manifest, and disable old aliases, automatic fallbacks, and dedicated access credentials. For copies retained to investigate incidents, record their purpose, access conditions, and destruction plans. Copies already delivered offline can be registered separately. Manage the public material needed to verify historical signatures as part of the signing key's lifecycle.

Think back to the log that said only `latest`. Finding the model, conversation template, retrieval version, and decoding settings in effect for a request gives us a starting point for checking it step by step. Volume II follows one generation from exactly that kind of request.

For data and model documentation, see [Model Cards](SOURCE_NOTES.md#user-content-ref-mitchell-model-cards-2019) and [Datasheets for Datasets](SOURCE_NOTES.md#user-content-ref-gebru-datasheets-2021). For provable removal conditions, see the [Certified Data Removal entry in the volume sources](SOURCE_NOTES.md#user-content-ref-guo-certified-removal-2020).
