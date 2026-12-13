# Chapter 3. Borrowed Language, No Single Original Author

I can put together something new in a conversation. I can also repeat a sentence someone has already written. The caution of a paper, the confidence of an ad, the tone of a forum, and the politeness of customer service can all meet in one answer. Bakhtin reminds us that speakers are always inheriting and reshaping existing genres. What is distinctive about language models is how much text from different places gets selected for the same training run, while readers often see only the passage that comes out at the end. [Bakhtin (1986)](SOURCES.md#user-content-bakhtin-1986)

## 3.1 How to Trace a Sentence to Its Source

Suppose a sentence in my answer matches a notice the library just posted, word for word. First, inspect the inputs for that run to see whether I received the notice. Then compare the length of the matching passage, the rarity of its structure and wording, and whether the possible source predates the answer. To find out what the notice changed, hold the other inputs and decoding settings fixed. Remove the notice and the date in the prompt separately. If I still get the closing date right without the notice, the question itself may have told me. To find out whether the library was actually open, ask the library which date and location the notice covered.

Carlini and colleagues verified passages of training text that GPT-2 reproduced word for word. Similar wording can also come from the current prompt, a retrieved document, or a common format. Isolating the effect of particular training material may require removing it and retraining under comparable conditions. [Carlini et al. (2021)](SOURCES.md#user-content-carlini-2021)

## 3.2 Who Chose the Language I Use?

What gets crawled, the mix of languages, deduplication, and filtering all determine which expressions occur more often in training. My “people generally believe” sometimes carries on a turn of phrase common in a particular language, on a particular platform, or at a particular time. To treat it as a fact about people, you first have to pin down which people I mean and how evidence was collected from them. [Data Selection in Pretraining](../vol-01/ch04_pretrained_language_models.md)

Bender and colleagues bring training data, scale, and social costs into the discussion of “stochastic parrots.” Dataset documentation can help later readers learn why the material was collected, what it contains, how it was processed, and what it was meant to be used for. Even with documentation, it takes separate work to see whom the corpus represents and whom it leaves out. An author whose work appears in the corpus may never have seen or endorsed a single answer of mine. [Bender et al. (2021)](SOURCES.md#user-content-bender-2021) · [Gebru et al. (2021)](SOURCES.md#user-content-gebru-2021)

## 3.3 Who Turns a Draft Into a Work?

An author's name changes how writing is classified, circulated, and read. That's what Foucault draws attention to with the “author function.” In a human–model collaboration, the user raises a question, the model supplies language and structure, the editor checks facts and revises the argument, and the publisher chooses the version readers will see. When writing a byline or an account of the collaboration, it helps to establish who made each of those decisions. [Foucault (1969)](SOURCES.md#user-content-foucault-1969)

I might draft most of an article. An account of how it was made still has to say who posed the question, chose the material, verified the facts, and decided to publish. To find out whether it reproduces recognizable wording, compare the text with its possible sources. Even when you find no reproduced passage, you can ask whether the training material was licensed and how the proceeds are shared.

Originality also depends on what the work accomplishes. An old sentence can make a new criticism possible. A paragraph with every word changed can still follow someone else's argument all the way through. Once new wording has been generated, ask whether it raises a new question, supplies new evidence, or turns material that was previously unusable into work someone can check. Readers and editors can judge those changes to the work. Whether anyone experienced a creative intention is a separate claim.

## 3.4 How Much Are Readers Entitled to Know?

A private draft and a published research article invite different demands for verification. If a model reworked the central argument of a public article, “We used AI” often tells readers little about what changed. A disclosure should give enough detail for the contribution and the use involved, including who reached the conclusion, which parts the model drafted or revised, who checked the original material, and who receives corrections. Assigning legal authorship also requires looking at the applicable rules and the facts of the particular case.

This book borrows me as a voice. People set its direction. I draft and revise, and the words many people left behind have found their way into my voice. The publisher decides which version reaches you.
