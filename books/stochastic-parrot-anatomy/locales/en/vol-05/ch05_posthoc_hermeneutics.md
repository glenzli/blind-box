# Chapter 5. Hermeneutics After the Fact: How Humans Write Biographies for Matrices

If I choose “Review” over “Admit,” the applicant wants to know which fact made the difference and how to correct it. An engineer may have a different question. Which words in the input changed the output? A researcher may want to trace the internal path that conveyed the change. All three are asking “why,” and each needs a different explanation.

## 5.1 Finish Asking “Why”

Lipton reminds us that when people ask for something “interpretable,” they may be asking for different things. In the research Miller reviews, people often ask why one result occurred instead of another. The applicant wants to know why the application went to review rather than straight to admission. State the alternative and the “why” has a definite object. [Lipton (2018)](SOURCES.md#user-content-lipton-2018) · [Miller (2019)](SOURCES.md#user-content-miller-2019)

Explaining a decision well enough for an applicant to appeal and finding out what this run of the model actually used are two jobs. For a fixed prediction task with serious consequences, Rudin argues that you should first consider a model you can examine directly. If you have to keep a complex model, tell the reader whether you're giving them information for an appeal, a local attribution, or a test of an internal mechanism. [Rudin (2019)](SOURCES.md#user-content-rudin-2019)

## 5.2 Names and Diagrams Carry Hypotheses

Suppose a unit often activates on regulations with numbered clauses, so a researcher names it the “law unit.” Try two other kinds of material. Remove the numbering from the regulations and use that same numbering for the cafeteria rules. If the activation is still strong when only the numbering is left, the original name is too broad. These examples test the name better than another display of regulations the researcher has already seen.

A heatmap's colors depend on its scale, and the edges of a circuit diagram depend on a threshold. Before reading an edge as a causal effect, find out whether it comes from a correlation, a gradient, or an actual intervention. If you change the threshold or use unseen inputs, can the key parts of the graph still predict behavior? You can also ask another model to name a unit and suggest counterexamples, then inspect the original samples and make an independent measurement to see whether the name fits. [Units and Automated Explanations in Volume IV](../vol-04/ch06_neurons_features_automated_explanations.md)

## 5.3 What Is the Step From Prediction to Mechanism?

An explanation can first predict whether a unit will activate on new examples, then predict whether replacing its state would change which answer the model chooses. If the replacement produces the predicted change, the operation had an effect under the conditions tested. To show that the model uses the path in ordinary execution, you also need to investigate alternative paths and check whether the intervention pushed the internal state into a region it rarely reaches on its own. [Jacovi and Goldberg (2020)](SOURCES.md#user-content-jacovi-goldberg-2020) · [Interventions and Causal Tracing in Volume IV](../vol-04/ch07_interventions_patching.md)

If two explanations can both account for the results you've already seen, find an input or an intervention for which their predictions differ. Measure the prediction error on independent cases before deciding where that local explanation is useful.

## 5.4 When Is the “Because” Written?

A reason written after an answer can show readers how to check the conclusion for themselves. Like a tidy mathematical proof, it can turn a messy series of attempts into steps others can verify. If it claims to record how the model actually got its answer, check when the reason was generated and what material it drew on.

Some systems generate reasoning text first, a chain of thought or CoT, then can read it when they answer. The reasoning can still leave out cues that affected the answer. In a multiple-choice experiment with GPT-3.5 and Claude 1.0, Turpin and colleagues made the demonstrations' correct answers cluster on option A. Some answers changed, but the explanations often left out that cue. With different models or question types, the comparison needs to be run again. [Turpin et al. (2023)](https://proceedings.neurips.cc/paper_files/paper/2023/hash/ed3fea9033a80fea1376299fa7863f4a-Abstract-Conference.html) · [Monitoring Reasoning in Volume IV](../vol-04/ch11_reasoning_process_monitoring.md)

If I follow that up with “I understand,” what new question would you use to test me?
