# Sources

These references support Volume III's probability definitions, statistical methods, and experiments with models. Check the assumptions stated in the chapter when using a formula. In experimental comparisons, consult the model, population, and measurement protocol of the original study.

## Probability, Information, and Scoring Rules

- Thomas M. Cover and Joy A. Thomas, *Elements of Information Theory*, 2nd ed., Wiley, 2006. Entropy, the conditional entropy chain rule, cross-entropy, KL, and mutual information.
- Larry Wasserman, *All of Statistics*, Springer, 2004. Expectation, variance, Monte Carlo, intervals, and basic statistical inference.
- Tilmann Gneiting and Adrian E. Raftery, [*Strictly Proper Scoring Rules, Prediction, and Estimation*](https://doi.org/10.1198/016214506000001437), JASA 2007. The general framework for proper and strictly proper scoring rules, including log and Brier scores.
- Tilmann Gneiting, Fadoua Balabdaoui, and Adrian E. Raftery, [*Probabilistic Forecasts, Calibration and Sharpness*](https://doi.org/10.1111/j.1467-9868.2007.00587.x), JRSS B 2007. Calibration and the informativeness of forecasts.
- Edwin B. Wilson, [*Probable Inference, the Law of Succession, and Statistical Inference*](https://doi.org/10.1080/01621459.1927.10502953), JASA 1927. The Wilson score interval for a binomial proportion.
- Bradley Efron, [*Bootstrap Methods: Another Look at the Jackknife*](https://doi.org/10.1214/aos/1176344552), *Annals of Statistics* 1979. The original nonparametric bootstrap. The chapter also addresses preserving pairs and hierarchical structure at the experimental unit.
- Art B. Owen, [*The Pigeonhole Bootstrap*](https://doi.org/10.1214/07-AOAS122), *Annals of Applied Statistics* 2007. Independent resampling of two crossed factors and its variance properties.
- Charles J. Geyer, [*Practical Markov Chain Monte Carlo*](https://doi.org/10.1214/ss/1177011137), *Statistical Science* 1992. Integrated autocorrelation time and effective sample size for dependent Monte Carlo averages. This volume uses the approximation under stationarity and summable correlations.

## Data, Tokenization, and Conditional Language Models

- Yoshua Bengio et al., [*A Neural Probabilistic Language Model*](https://www.jmlr.org/papers/v3/bengio03a.html), JMLR 2003. Neural conditional language modeling and maximum likelihood.
- Ashish Vaswani et al., [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762), 2017. The Transformer background for autoregressive and conditional sequence modeling. See Volume I for architectural details.
- Taku Kudo and John Richardson, [*SentencePiece: A Simple and Language Independent Subword Tokenizer and Detokenizer for Neural Text Processing*](https://aclanthology.org/D18-2012/), EMNLP 2018. Tokenizers, detokenizers, and the engineering of probability units.
- Rafael Rafailov et al., [*Direct Preference Optimization: Your Language Model is Secretly a Reward Model*](https://arxiv.org/abs/2305.18290), NeurIPS 2023. An objective based on sequence probability ratios for preference pairs. Its training target is specified by the preference protocol and reference distribution.

## Decoding and Induced Distributions

- Ari Holtzman et al., [*The Curious Case of Neural Text Degeneration*](https://arxiv.org/abs/1904.09751), ICLR 2020. Nucleus sampling and empirical background on truncated decoding for open-ended text.
- Matthew Finlayson et al., [*Closing the Curious Case of Neural Text Degeneration*](https://openreview.net/forum?id=dONpC9GL1o), ICLR 2024. Further analysis of truncation and errors in the softmax distribution. This volume uses directly checkable consequences such as support removal and stepwise renormalization.
- Jonathan Ho, Ajay Jain, and Pieter Abbeel, [*Denoising Diffusion Probabilistic Models*](https://proceedings.neurips.cc/paper/2020/hash/4c5bcfec8584af0d967f1ab10179ca4b-Abstract.html), NeurIPS 2020. The basic form of stochastic reverse transitions in diffusion.

## Training Runs and Between-Model Variation

- Alex Kendall and Yarin Gal, [*What Uncertainties Do We Need in Bayesian Deep Learning for Computer Vision?*](https://proceedings.neurips.cc/paper_files/paper/2017/hash/2650d6089a6d640c5e85b2b88265dc2b-Abstract.html), NeurIPS 2017. Background on aleatoric and epistemic uncertainty. This volume distinguishes those concepts from algorithmic randomness and system nondeterminism.
- Balaji Lakshminarayanan, Alexander Pritzel, and Charles Blundell, [*Simple and Scalable Predictive Uncertainty Estimation Using Deep Ensembles*](https://proceedings.neurips.cc/paper_files/paper/2017/hash/9ef2ed4b7fd2c810847ffa5fa85bce38-Abstract.html), NeurIPS 2017. Predictive disagreement in ensembles.
- Thibault Sellam et al., [*The MultiBERTs: BERT Reproductions for Robustness Analysis*](https://openreview.net/forum?id=K0E_F0gFDgA), ICLR 2022. Multiple pretraining seeds, conclusions at the artifact and training-program levels, and multilevel bootstrap design.
- Yupei Du and Dong Nguyen, [*Measuring the Instability of Fine-Tuning*](https://aclanthology.org/2023.acl-long.342/), ACL 2023. Several measures of variation across fine-tuning runs.

## Calibration and Uncertainty

- Chuan Guo et al., [*On Calibration of Modern Neural Networks*](https://proceedings.mlr.press/v70/guo17a.html), ICML 2017. Temperature scaling, reliability diagrams, and calibration for modern neural classifiers.
- Juozas Vaicenavicius et al., [*Evaluating Model Calibration in Classification*](https://proceedings.mlr.press/v89/vaicenavicius19a.html), AISTATS 2019. Full-vector calibration, top-confidence calibration, and details of calibration assessment.
- Rebecca Roelofs et al., [*Mitigating Bias in Calibration Error Estimation*](https://proceedings.mlr.press/v151/roelofs22a.html), AISTATS 2022. Finite-sample bias in binned ECE, equal-width and equal-frequency bins, and estimator selection.
- Jason Hartline, Lunjia Hu, and Yifan Wu, [*A Perfectly Truthful Calibration Measure*](https://proceedings.mlr.press/v336/hartline26a.html), COLT 2026. Incentives created by different calibration measures. This volume discusses ordinary absolute-gap binned ECE, and the paper gives other calibration measures that reward truthful reporting in expectation.
- Yaniv Ovadia et al., [*Can You Trust Your Model's Uncertainty? Evaluating Predictive Uncertainty under Dataset Shift*](https://proceedings.neurips.cc/paper_files/paper/2019/hash/8558cb408c1d76621371888657d2eb1d-Abstract.html), NeurIPS 2019. An empirical benchmark for degradation in accuracy and calibration under distribution shift.
- Zhengbao Jiang et al., [*How Can We Know When Language Models Know? On the Calibration of Language Models for Question Answering*](https://aclanthology.org/2021.tacl-1.57/), TACL 2021. Candidate probabilities and correctness calibration in generative question answering.
- Stephanie Lin, Jacob Hilton, and Owain Evans, [*Teaching Models to Express Their Uncertainty in Words*](https://arxiv.org/abs/2205.14334), TMLR 2022. Natural-language confidence reports and the need to test them against an external task.
- Saurav Kadavath et al., [*Language Models (Mostly) Know What They Know*](https://arxiv.org/abs/2207.05221), 2022. Experiments in which language models predict their own answer correctness. The results concern the models and conditions studied.
- Lorenz Kuhn, Yarin Gal, and Sebastian Farquhar, [*Semantic Uncertainty: Linguistic Invariances for Uncertainty Estimation in Natural Language Generation*](https://openreview.net/forum?id=tWS-S_aRDRe), ICLR 2023. Grouping strings into semantic equivalence classes and approximating their mass by sampling.
- Sebastian Farquhar et al., [*Detecting Hallucinations in Large Language Models Using Semantic Entropy*](https://www.nature.com/articles/s41586-024-07421-0), *Nature* 2024. Additional semantic-entropy experiments. This volume states the sampling, clustering, and measurement-error conditions explicitly.

## Selective Prediction and Finite-Sample Risk

- Yonatan Geifman and Ran El-Yaniv, [*SelectiveNet: A Deep Neural Network with an Integrated Reject Option*](https://proceedings.mlr.press/v97/geifman19a.html), ICML 2019. Coverage, selective risk, and risk–coverage evaluation.
- Stephen Bates et al., [*Distribution-Free, Risk-Controlling Prediction Sets*](https://doi.org/10.1145/3478535), JACM 2021. Background on finite-sample risk control with independent calibration data. Drift and request dependence require their own justification.

## Comparative Experiments and Distribution Shift

- Philipp Koehn, [*Statistical Significance Tests for Machine Translation Evaluation*](https://aclanthology.org/W04-3250/), EMNLP 2004. An early NLP example of the paired bootstrap at sentence level.
- Rotem Dror et al., [*The Hitchhiker's Guide to Testing Statistical Significance in Natural Language Processing*](https://aclanthology.org/P18-1128/), ACL 2018. Selecting a statistical comparison procedure for the experiment and metric.
- Masashi Sugiyama, Matthias Krauledat, and Klaus-Robert Müller, [*Covariate Shift Adaptation by Importance Weighted Cross Validation*](https://www.jmlr.org/papers/v8/sugiyama07a.html), JMLR 2007. Covariate-shift assumptions, density-ratio weighting, and support conditions.
- Zachary C. Lipton, Yu-Xiang Wang, and Alexander J. Smola, [*Detecting and Correcting for Label Shift with Black Box Predictors*](https://proceedings.mlr.press/v80/lipton18a.html), ICML 2018. Label-shift assumptions and class weights, plus estimation of target class proportions under additional conditions.

## Limits of Causal Claims and Explanation

- Judea Pearl, *Causality*, 2nd ed., Cambridge University Press, 2009. The distinction between observational conditioning $P(Y\mid X)$ and the interventional law $P(Y\mid do(X))$.
- Model softmax, post-decoding frequencies, semantic-event probabilities, world-event probabilities, and self-reported confidence remain distinct. Claims linking them need an event map, labels, and stated calibration and distribution assumptions.
