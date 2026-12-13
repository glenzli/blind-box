# Chapter 10: Context, Retrieval, and Memory

A reimbursement question may require something that happened last year, the rule in force today, or an amount the user supplied in the previous turn. Retrieval brings back external information. Conversation state holds information already obtained during the interaction. The model reads the context that the runtime assembles for the current call.

## 10.1 What Is a Context Window?

For a decoder-only model, context consists of the token sequence fed into this forward pass together with positional, masking, and modality information. The length of the window can be limited by the model's training range, position representations, attention implementation, KV cache, and serving policy.

How much material fits in the window and which part the model actually uses can be measured separately. In multidocument question answering, keep the material fixed and move the correct passage from the start to the middle or end. [Lost in the Middle](SOURCE_NOTES.md#user-content-ref-liu-lost-middle-2023) used position controls in multidocument question answering and key-value retrieval, finding that performance varied with the location of the evidence in the models tested. The same method can be used to retest other models, context lengths, and tasks.

## 10.2 What Goes into the Current Request?

A context can contain the user's question, tool descriptions, retrieved passages, and messages from earlier turns. To check why an answer used a particular rule, first see which passages it actually received, where they came from, and which tools were available for the request. See [Volume II](../vol-02/ch01_text_tokens_context.md) for how inputs are assembled by role, template, and budget.

## 10.3 The Full RAG Pipeline

Retrieval-augmented generation first parses and indexes documents in chunks. When a question arrives, the system retrieves candidates from material the requester may use, ranks them, and assembles the selected chunks into the generator's context.

The [original RAG paper](SOURCE_NOTES.md#user-content-ref-lewis-rag-2020) gives two ways to mix documents. RAG-Sequence shares one latent document across the whole sequence and marginalizes over the document:

$$
p(y\mid x)
=\sum_{d\in\mathcal D}
p_\eta(d\mid x)p_\theta(y\mid x,d),
$$

Here $p_\eta$ is the retrieval distribution and $p_\theta$ is the sequence distribution given a document. If only the candidate set $K(x)$ is retained and its original total retrieval probability is positive, the distribution can be truncated and renormalized.

$$
\widetilde p_\eta(d\mid x)
=\frac{p_\eta(d\mid x)\mathbf 1\{d\in K(x)\}}
{\sum_{d'\in K(x)}p_\eta(d'\mid x)}.
$$

For the same candidate set, RAG-Token moves the sum over documents inside the product over tokens.

$$
p_{\mathrm{token}}(y\mid x)=
\prod_{t=1}^{|y|}
\sum_{d\in K(x)}
\widetilde p_\eta(d\mid x)\,
p_\theta(y_t\mid y_{<t},x,d).
$$

Different output positions can therefore be explained by different documents, while the retrieval candidates still depend on the same $x$. For example, suppose two documents have equal weight and the generator produces only $A$ with the first document at every position and only $B$ with the second. For a fixed two-token output, RAG-Sequence gives $AB$ probability $0$. RAG-Token gives it $1/4$.

If no candidates qualify, the truncated distribution cannot be normalized, and the system needs a way to handle the missing evidence. Some systems simply concatenate chosen chunks into one prompt and let a single generator read it.

## 10.4 Sparse, Dense, and Late-Interaction Retrieval

**Sparse lexical retrieval.** When looking up an error code, exact characters matter. BM25-style scoring combines term frequency, inverse document frequency, and document length. One formulation is

$$
\operatorname{BM25}(q,d)
=\sum_{\substack{t\in q\\ f(t,d)>0}}\operatorname{IDF}(t)
\frac{f(t,d)(k_1+1)}
{f(t,d)+k_1\left(1-b+b|d|/\operatorname{avgdl}\right)}.
$$

where $f(t,d)$ is term frequency, $|d|$ is document length, $\operatorname{avgdl}>0$ is mean document length in the corpus, $k_1>0$, and $b\in[0,1]$. Only terms that occur are summed, and an empty document scores zero. Paraphrases with no words in common need query expansion or another retrieval signal.

**Dense dual encoders.** The encoders map query $q$ and passage $d$ to vectors separately. When both are nonzero, their cosine similarity is

$$
s(q,d)=
\frac{e(q)^\top e(d)}
{\|e(q)\|_2\,\|e(d)\|_2}.
$$

The original DPR computes dot products and trains dual encoders on positives and hard negatives that look relevant. Whether a highly ranked document can answer the question depends on its contents.

**Late interaction.** ColBERT-style models retain query token vectors $q_i$ and document token vectors $d_j$ and aggregate local matches as

$$
S(q,d)=\sum_i\max_j q_i^\top d_j
$$

For each query token, find the best-matching document token and sum the resulting maxima. Document vectors can still be computed ahead of time. This takes more storage than one vector per document. If a document has no valid tokens, the maximum is undefined, so exclude it before scoring.

After retrieval, a cross-encoder or language model can score the question and each candidate together. Reranking changes only the order of the candidates already found.

![Illustrative comparison of keyword and vector retrieval results](../../../vol-01/chapter_06/images/vector_search_plot.png)

## 10.5 Approximate Indexes and Hybrid Ranking

For a large corpus, an index such as HNSW can perform approximate search. To distinguish misses due to the index from problems with the vector representation, hold the vectors, similarity function, and corpus snapshot fixed and compare approximate results with the exact neighbors from exhaustive search. If exhaustive search also misses relevant documents, examine the encoder and similarity function separately.

Sparse and dense scores are usually on different numerical scales. In addition to a learned fusion method, reciprocal rank fusion can combine several rankings by position:

$$
\operatorname{RRF}(d)
=\sum_{r\in\mathcal R:\,d\in r}
\frac{1}{k_0+\operatorname{rank}_r(d)}.
$$

Ranks start at 1. The parameter $k_0\ge 0$ controls the influence of differences near the top, and a document missing from a list receives zero contribution from that list. RRF can directly fuse lists on different score scales and discards the spacing between their original scores. Send only candidates the requester can access into fusion and reranking. See the [original paper by Cormack, Clarke, and Büttcher](https://doi.org/10.1145/1571941.1572114).

## 10.6 Chunking Defines What Can Be Retrieved

A row separated from its table header can leave the model unable to tell even the unit of a number. Chunking along document structure can keep headers or definitions nearby. Overlap between neighbors can recover whole sentences split by a boundary. Watch for near-duplicate chunks crowding out other results in the top $k$.

A citation needs to point to the document version stored in the index. If the retriever returns an old chunk but the citation opens the new file, the reader sees material the model did not read. When updating the index, update citation targets and account for deleted passages at the same time.

## 10.7 Long Context and RAG

When there is little material and it is all accessible, putting whole documents in the window avoids chunking and retrieval. With more material, first choose candidates, then put the selected sections in full into a longer window. To compare approaches, give them access to the same authorized material and report input length, latency, and missed evidence. If the goal is comparison at equal budget, set that budget as an experimental condition.

![Cost and recall trade-offs between RAG and long context](../../../vol-01/chapter_06/images/rag_long_context_tradeoff.svg)

## 10.8 Parameters, Context, State, and Memory

“The model remembers” can refer to several distinct things.

| Object | Where it is stored | How it changes |
| --- | --- | --- |
| Parametric knowledge | Model weights | Through training, fine-tuning, editing, or merging |
| Current context | The current token or multimodal sequence | Assembled for each call |
| KV cache | Intermediate tensors | Grows with the current sequence and is reclaimed |
| Conversation state | Application database | Read and written by the runtime |
| Retrieval memory | Documents or vector index | Updated by the indexing pipeline |
| User preferences | Structured records | Maintained under product rules and authorization |

These objects have different lifecycles and deletion semantics. Clearing the chat UI does not guarantee deletion of server-side state. Deleting a retrieval document leaves already trained weights unchanged.

## 10.9 Using a Memory After a Correction

Suppose the user confirms that “the old reimbursement cap was 500, and the new cap is 800 starting in July.” Store who confirmed it, when each number takes effect, and the scope of the rule. Overwriting the old amount makes it impossible to answer a question about June from the record. If two records conflict, retain their sources and mark the dispute. Resolve competing claims into one fact only when the confirmation conditions are met. Later conversations still need to decide which records are readable for the stated purpose and permissions.

## 10.10 The Evidence Was Retrieved. Did the Answer Use It?

Logs can establish whether a policy passage was present in the actual prompt. Next check whether the citation supports the specific amount in the answer, or replace the policy with one that changes only the amount and see whether the answer follows. These checks help distinguish retrieval errors from generation errors.

A relevant document can appear in the candidate list and still have its passage cut to fit the length budget. The model engineering wiki preserves a set of real retrieval results, allowing the assembled context to be reconstructed and every answer citation to be checked. See [From Candidate Rankings to Answer Citations](https://glenzli.com/books/ai-stuffs/retrieval-project/#rag-evidence-chain).

For $n$ queries each with at least one labeled relevant document, let $R_i$ be the relevant document set for query $i$ and $K_i^{(k)}$ the top $k$ results. Macro-averaged recall is

$$
\operatorname{Recall@}k
=\frac1n\sum_{i=1}^n
\frac{|R_i\cap K_i^{(k)}|}{|R_i|}.
$$

To measure whether the system found any relevant material, use $\operatorname{Hit@}k$, the fraction of queries with at least one relevant result in the top $k$. To measure how early the first hit occurs, MRR averages the reciprocal ranks of the first relevant result $r_i$ in the evaluated list, with a zero contribution when there is no hit.

For example, suppose one query has two labeled relevant documents $A,B$. With two results $[A,C]$, $\operatorname{Recall@}2=1/2$ and $\operatorname{Hit@}2=1$, and MRR on that two-result list is $1$. Change the order to $[C,A]$ and the first two metrics stay the same while MRR drops to $1/2$. If $A$ supplies the reimbursement amount and only $B$ says when it applies, a hit on $A$ still gives incomplete evidence.

With graded relevance, nDCG converts relevance grades into gains, discounts later results, and normalizes by the ideal ranking's total discounted gain. Queries labeled with no relevant documents can be used separately to evaluate behavior with insufficient evidence. State how a zero relevant-document count is handled in recall and how zero ideal gain is handled in nDCG. If labels miss alternative supporting evidence, retrieval scores may also be too low.

It is also useful to record whether the model withholds judgment when evidence is insufficient and report this together with answer accuracy when evidence is present.

## 10.11 Retrieved Content Is Untrusted Data

When the index returns a passage, the system should retain its source. Following the source back to the document and checking the version and recorded digest can reveal some document changes. Assessing the claims in the material requires checking where it came from and what claims the original text actually supports.

Apply access control before candidate generation where possible. If retrieval searches the entire collection and filters only at the application layer, logs, caches, rerankers, and error messages may still encounter unauthorized passages. A query can itself contain sensitive information, so embedding services, retrieval logs, and caches each have their own data-governance boundaries.

See the [volume sources](SOURCE_NOTES.md) for original work on retrieval. If a reimbursement assistant reads the rule and also needs to submit the request on the user's behalf, the runtime must check the permission for that operation separately. Chapter 11 explains how models propose such tool calls and how systems handle them.
