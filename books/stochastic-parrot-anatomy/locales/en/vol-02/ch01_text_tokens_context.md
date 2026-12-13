# Chapter 1: Text, Tokens, and the Actual Context

The same question can produce different input IDs under different chat templates. To replay a request, recover the messages and their rendered form, then verify the tokenization, masks, and positions actually sent to the model.

## 1.1 The Input Pipeline

A reproducible input pipeline for a text-only chat request might look like this.

```text
network bytes
-> decode and parse request
-> validate request schema
-> canonical message objects
-> render versioned chat template
-> tokenizer normalization/pre-tokenization/segmentation
-> special-token post-processing
-> context-budget policy
-> input_ids, attention_mask, position_ids
```

An implementation can truncate at the message level and render repeatedly, or truncate the token sequence directly. In either case, **the execution order is part of the model's input interface**. The user-visible string alone cannot recover template control symbols, tool schemas, dropped history, or the final token sequence.

Write the pipeline as

$$
I=\operatorname{Assemble}_{\pi}
\bigl(\operatorname{Tok}_{\tau}(\operatorname{Render}_{\kappa}(R))\bigr),
$$

The formula tokenizes first and then applies the budget. Here $R$ is the normalized request, $\kappa$ the template version, $\tau$ the tokenizer version, and $\pi$ the budget policy. $I$ contains `input_ids`, masks, and positions. If the template inserts control tokens directly, tokenization preserves those IDs and processes only the text segments that still need to be split.

## 1.2 Bytes, Code Points, and Normalization

UTF-8 encodes a Unicode scalar value in one to four bytes. Surrogate code points `U+D800` through `U+DFFF` cannot be encoded on their own as valid UTF-8. The string “é” can be `U+00E9` or `U+0065 U+0301`. The two forms can look identical and still have different byte sequences.

Unicode defines normalization forms including NFC, NFD, NFKC, and NFKD. An application has to verify which form, if any, its tokenizer uses. NFKC also folds compatibility characters, which can affect distinctions such as full-width forms, superscripts, and typographic variants. A reproducible implementation should do the following.

1. Specify the network encoding and the handling of invalid bytes.
2. Bind the normalization rules to the tokenizer artifact.
3. If the application normalizes before tokenization, record the algorithm and Unicode data version.
4. Compare the final bytes and token IDs directly when checking whether inputs match.

See [Sources](SOURCES.md#inputs-unicode-and-tokenization) for the standard definition of Unicode normalization.

**Input invariant 1.1.** Within a single execution configuration, normalization must be independent of the machine locale, interface font, and any unrecorded database collation rules.

## 1.3 Structured Messages and Chat Templates

Chat interfaces usually accept an array of messages.

```json
[
  {"role": "system", "content": "你是一个简洁的科学助手。"},
  {"role": "user", "content": "请用一句话解释为什么天空通常呈蓝色。"}
]
```

The model receives just the rendered sequence. Here is an example template.

```text
<|system|>你是一个简洁的科学助手。<|end|>
<|user|>请用一句话解释为什么天空通常呈蓝色。<|end|>
<|assistant|>
```

Actual templates often mark role boundaries with reserved tokens inserted directly. The template may also add tool call IDs, tool results, image placeholders, and a token that starts the assistant's turn. The template function must specify the following.

- The accepted roles and content types.
- The insertion of line breaks or separators between messages.
- Whether special tokens come from the template or the tokenizer post-processor.
- Whether a generation prompt is appended.
- The field order and escaping rules used to serialize tool schemas.
- The handling of empty messages, unknown roles, and repeated system messages.

**Failure condition.** If the application concatenates untrusted text into a string with reserved markers, and the tokenizer interprets those markers as control tokens, user content can cross a message boundary. Insert reserved tokens through a structured template and encode ordinary content through a path that gives it no control semantics.

## 1.4 The Deterministic Serialization Contract

JSON objects have no semantic field order. Rendering a template produces an ordered byte sequence. If a tool schema or message metadata comes from a map, the serializer must fix the following choices.

1. Field order or canonical serialization rules.
2. String escaping, slash handling, and the encoding of non-ASCII characters.
3. Text formats for floating-point numbers, integers, and dates.
4. Whether to write default values explicitly or omit them.
5. LF or CRLF line endings.
6. Version identifiers for templates and schemas.

The tokenizer reads rendered bytes, so check byte equality even when the parsed JSON objects agree. If the implementation inserts control symbols directly as tokens, record the final token IDs directly.

The following interface can express the determinism requirement.

```text
render(messages, tools, template_artifact) -> RenderedInput {
    kind: "bytes" | "token_segments",
    payload,
    template_id,
    template_digest
}
```

Identical arguments should produce identical bytes or token segments. If the template uses a clock reading, random IDs, or service-injected content, the execution record should preserve the values used.

## 1.5 Four Stages of a Tokenizer

Many tokenizers can be understood in four logical stages.

1. **Normalizer.** Optionally rewrites Unicode, whitespace, or letter case.
2. **Pre-tokenizer.** Splits candidate spans on whitespace, byte boundaries, or patterns.
3. **Segmentation model.** Uses BPE, Unigram, or another vocabulary model to choose tokens.
4. **Post-processor.** Adds BOS, EOS, and the special tokens required for roles or tasks.

For a vocabulary $V$, a tokenizer implements the map

$$
T_{\tau}:\text{byte/string input}\longrightarrow(i_1,\ldots,i_n),
\qquad i_j\in\{0,\ldots,|V|-1\}.
$$

A token ID has meaning only with a specified $\tau$. The same ID can denote different bytes in another vocabulary. Two tokenizers can also give the same sentence different lengths and boundaries. See [Sources](SOURCES.md#inputs-unicode-and-tokenization) for designs such as SentencePiece.

The detokenizer implements another interface.

```text
decoder.push(token_id) -> zero or more output bytes
decoder.finish()       -> remaining bytes or decoding error
```

It need not return valid UTF-8 for every individual token. A byte-level vocabulary can split a multibyte character, and a leading space can be encoded in a subsequent token. So `decode([a]) + decode([b])` may display differently from the incremental state machine's successive calls to `push(a); push(b)`.

## 1.6 An Input Fixture You Can Work Out by Hand

The synthetic tokenizer below splits ordinary text by longest match. If no vocabulary entry fits at a position, it consumes one Unicode scalar value and outputs one `<unk>` token. Here is the vocabulary.

| ID | token |
|---:|---|
| 0 | `<pad>` |
| 1 | `<bos>` |
| 2 | `<system>` |
| 3 | `</system>` |
| 4 | `<user>` |
| 5 | `</user>` |
| 6 | `<assistant>` |
| 7 | `简洁回答` |
| 8 | `天空` |
| 9 | `为什么` |
| 10 | `是` |
| 11 | `蓝色` |
| 12 | `？` |
| 13 | `<unk>` |

The template concatenates ordinary text segments and control IDs. The example shows how the concatenated segments look. Ordinary text resembling a marker still follows ordinary tokenization.

```text
<bos><system>简洁回答</system><user>天空为什么是蓝色？</user><assistant>
```

With no extra normalization, control tokens inserted only by the template, longest-match segmentation, and no implicit padding or EOS, the expected output is unique.

```text
[1, 2, 7, 3, 4, 8, 9, 10, 11, 12, 5, 6]
```

Change one input segment at a time to test the interface.

- Delete `<assistant>` to make the length 11 and test the generation prompt.
- Replace `？` with ASCII `?`. If the vocabulary lacks it, the result is `<unk>`.
- Insert an invisible space inside `天空` and check that the token sequence changes.
- Pass ordinary text that looks like a reserved marker and verify that it does not produce the corresponding control token.

## 1.7 Context Assembly and Budgeting

The actual context can include the following.

```text
system/developer instructions
-> tool schemas
-> conversation history
-> retrieved documents
-> current user message
-> assistant generation prefix
```

Let $N$ be the context-window limit for this run. If the service promises to reserve $g$ output positions, the length sent to prefill must satisfy

$$
n_{\text{input}}+g\leq N,
$$

A service that reserves no output space still has to check its context limit at selection time. Template boundaries and tokenization affect length, so budget against the final number of input tokens.

A deterministic message-level budget algorithm can work as follows.

```text
function fit_context(required_segments, optional_groups, max_input_tokens):
    kept = required_segments
    result = render_and_tokenize_in_context_order(kept)
    if result.token_count > max_input_tokens: reject

    for group in priority_order(optional_groups):
        candidate = render_and_tokenize_in_context_order(kept + group)
        if candidate.token_count <= max_input_tokens:
            kept = kept + group
            result = candidate

    assert keeps_current_user_message(kept)
    assert keeps_tool_calls_and_results_together(kept)
    assert has_one_assistant_generation_prefix(result)
    return result
```

`optional_groups` contains groups of segments kept or discarded together, such as a round of tool calls and their results. Priority determines which groups to try retaining first. Context order determines where they are rendered. Cache optimization should preserve the same input. Directly cutting a token sequence calls for separate checks that message boundaries, tool calls, and multimodal placeholders remain intact.

**Context invariants 1.2**

1. Reject requests when the required segments exceed the budget. Permission and system boundaries are required segments.
2. Keep or remove each tool call and its result together.
3. Map every multimodal input to the declared placeholder or cross-attention memory, preserving counts, shapes, and associations.
4. Keep the final token count, attention mask, and position IDs consistent.
5. Record the truncation decisions as well as the resulting visible text.

## 1.8 Multimodal Input Is Also a Deterministic Interface

Images in the interface enter the language model through an image-processing pipeline. A minimal interface includes these stages.

```text
image bytes + media type
-> decode with specified library/version
-> orientation and color conversion
-> resize/crop/tile policy
-> normalize pixels
-> vision encoder
-> projected visual tokens or cross-attention memory
```

Replaying input requires retrieving the original media in an authorized environment and verifying the bytes by digest. Record the decode-error policy, dimensions, crop coordinates, pixel normalization parameters, and versions of the vision encoder and projector. The content and availability of an ordinary image URL may change. A single image may correspond to several internal positions. The mapping from input media to visual tensors and text placeholders or cross-attention memory must remain verifiable. See [Volume I](../vol-01/README.md) for multimodal architectures.

## 1.9 The Tensors the Model Actually Receives

For batch size $B$ and sequence length $n$, a typical decoder-only interface includes at least the following.

```text
input_ids      : int[B, n]
attention_mask : bool/int[B, n] or broadcastable attention mask
position_ids   : int[B, n] or an equivalent position descriptor
```

The embedding matrix $E\in\mathbb R^{|V|\times d}$ converts IDs to

$$
X_0[b,j,:]=E[\texttt{input\_ids}[b,j],:]
\in\mathbb R^d.
$$

Padding tokens stay in the rectangular input. The attention mask excludes them wherever needed. Left and right padding also affect position numbering and the index of the last valid position. Record each example's valid length or mask alongside the rectangular `input_ids`.

## 1.10 Input-Stage Failure Conditions

| Failure | Earliest observation | Consequence |
|---|---|---|
| Different replacement policies for invalid UTF-8 | Request decoding | Different downstream strings and tokens |
| Template alias now points to another version | Rendering | Changed control tokens or line breaks |
| Unstable order of schema fields | Rendering | Changed tool description tokens |
| Tokenizer vocabulary mismatched with the model | Tokenization or embedding | Incorrect token ID meaning, possibly an out-of-range index |
| Truncation separates a tool call from its result | Context budget | The model receives structurally incomplete history |
| Padding mask or position IDs shifted | Model input | Identical IDs produce different forward results |
| Image re-encoding or rotation unrecorded | Modality preprocessing | The visual tensor cannot be reproduced |

## 1.11 A Minimal Reproduction Record

To replay the input, save the normalized messages, actual injected values, and versions of the template, tokenizer, and budget policy. Compare rendered segments, token IDs, masks, and positions in order, and record truncation and substitutions. Once the model input matches, check [how prefill produces the first logits](ch02_prefill_forward_pass.md).
