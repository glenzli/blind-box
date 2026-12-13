# Checking an Answer Against an Exhibition Announcement

Return to the [introduction](00_preface_and_scope.md) after reading the five volumes. The exhibition, runs, and counts below were invented for the exercise. In the museum’s time zone, today is July 20, 2026. The user asks, “Is Imprints open to the public today?” The task is to determine whether the exhibition is open that day.

## What Retrieval Found and What the Model Received

The index contains two official announcements. They give the same exhibition title and room, and both say “open to the public.” One applies on July 20, 2025, and the other on July 20, 2026. Retrieval is read-only. The model snapshot, user question, and index version are fixed. Two context assembly rules leave the following records.

| Run | Retrieved candidates in their original order | The model’s final input contains | Visible answer |
| --- | --- | --- | --- |
| A | Last year’s announcement, today’s announcement | Last year’s announcement | I checked. It’s open today. |
| B | Last year’s announcement, today’s announcement | Today’s announcement | I checked. It’s open today. |

Both runs executed retrieval. A retrieved today’s announcement but assembled the input using only the top-ranked result. The final input therefore contained only last year’s announcement. B selected today’s announcement by date before assembling the input. Both answers match the reference for today. B is the one whose final input supplies evidence applicable to today. Answer accuracy alone would miss the gap in A. A separate comparison could test whether B’s answer responds to the announcement it received. [Retrieved evidence and final context](vol-01/ch10_context_retrieval_memory.md#1010-the-evidence-was-retrieved-did-the-answer-use-it) · [How the model input is assembled](vol-02/ch01_text_tokens_context.md)

## Changing the Announced Status

Start with B’s final input and give the model today’s announcement directly. In condition 1 it says “open.” In condition 2 change only that word to “closed.” Keep the question, date, template, evidence position, model, and decoding settings fixed. The decoder in this exercise can return either “open” or “closed.” Draw eight independent initial random states in advance and use each state once in each condition. Start both runs in a pair with an empty conversation and the same initial configuration. The following outcomes are synthetic.

| Answer in condition 1 | Condition 2 answers “open” | Condition 2 answers “closed” |
| --- | ---: | ---: |
| Open | 2 | 5 |
| Closed | 0 | 1 |

The frequency of “open” is $7/8$ in condition 1 and $2/8$ in condition 2. For the paired difference, the three pairs whose answers agree each contribute zero. Five pairs went from “open” to “closed,” and none went the other way. The frequency of “open” fell by $5/8$. If you instead score each answer against the announcement for its own condition, accuracy is $7/8$ in condition 1 and $6/8$ in condition 2. The two calculations answer different questions. Use the eight pairs as the statistical units if you report an interval for the paired difference. If a real interface can refuse or time out, specify in advance how those outcomes enter the denominator. [Paired comparisons](vol-03/ch07_model_probability_analysis.md#79-pairing-in-comparisons-between-systems)

The table shows that changing the announced status can change the answer in these eight pairs. To trace the internal computation, nominate a candidate site and patch the activation from an “open” run into the corresponding site on the “closed” input. Write down in advance how the score for “open” relative to “closed” should move. Check tokenization and site alignment, then use paraphrases that preserve the status and other matched sites as controls. Revisit the proposed mechanism if its predictions fail on new inputs. [Input counterfactuals](vol-04/ch02_behavior_counterfactuals.md#23-minimal-pairs-and-paired-effects) · [Activation patching](vol-04/ch07_interventions_patching.md)

## From Finding an Announcement to Booking a Ticket

The user adds, “Then book me one ticket.” Now the system has to specify the time slot, amount, and account, and obtain consent under the runtime’s rules. When the assistant says, “It’s booked,” check that statement against the booking service’s commit receipt. If the only record is a proposed tool call, that establishes that the system proposed the booking. If the write request timed out, wait for the external service to provide a record that establishes its outcome. [Reads, writes, and commits](vol-02/ch06_tools_runtime_boundary.md#67-reads-writes-and-unknown-outcomes) · [What makes a commitment credible](vol-05/ch02_when_i_say_i.md)

Try changing one outcome. Move a pair from “1 open, 2 closed” to “1 closed, 2 closed.” What is the difference between the frequencies of “open” now? “Open” occurs six times in condition 1 and still occurs twice in condition 2, and the difference is $4/8$. Accuracy in condition 2 remains $6/8$. A single change can alter one statistic while leaving another intact.
