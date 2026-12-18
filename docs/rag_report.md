# Part D — Retrieval-Augmented Generation

## 1. Policy Knowledge Base and Chunking Strategies

### 1.1 Objective

The objective is to build a policy-grounded retrieval system for the Swiggy Care Co-pilot that retrieves relevant customer support policies and provides context for answer generation.

### 1.2 Policy Knowledge Base

The policy handbook is loaded from `data/raw/policies.md` using UTF-8 encoding.

- Total characters: 2,976
- Total words: 508
- Total lines: 37
- Total policy sections: 12
- Policy IDs: P01–P12

The original policy text is preserved without stemming, stop-word removal or numerical information removal. This ensures that important policy conditions, compensation amounts and time limits remain intact.

### 1.3 Section-Based Chunking

The `chunk_by_section()` function in `src/rag.py` uses regular expressions to identify policy headings and extract complete policy sections.

Each chunk contains:

- `chunk_id`
- `policy_id`
- `text`
- `start`
- `end`

The function validates that all twelve policy IDs are present in the expected order.

Character offsets use inclusive starting positions and exclusive ending positions.

A total of 12 chunks were generated, containing 2,952 characters. The remaining 24 characters represent the introductory handbook title and whitespace, which were deliberately excluded.

### 1.4 Fixed-Size Chunking

The `chunk_by_fixed_size()` function divides the entire handbook into non-overlapping chunks of 200 characters, regardless of sentence or policy boundaries.

A total of 15 chunks were generated:

- 14 chunks containing 200 characters each.
- One final chunk containing 176 characters.

Each chunk contains its unique chunk ID, original text, character boundaries and a list of overlapping policy IDs.

Policy overlap is determined using the intersection of character intervals. A policy is associated with a fixed-size chunk when the overlap length is greater than zero.

For example, F02 overlaps P01 by 129 characters and P02 by 71 characters.

### 1.5 Chunking Comparison

| Metric | Section-Based | Fixed-Size |
|---|---:|---:|
| Number of chunks | 12 | 15 |
| Characters retained | 2952 | 2976 |
| Average chunk length | 246 | 198.4 |
| Minimum chunk length | 207 | 176 |
| Maximum chunk length | 305 | 200 |
| Broken-word boundaries | 0 | 7 |
| Mixed-policy chunks | 0 | 11 |
| Mixed-policy percentage | 0% | 73.33% |

Both strategies preserve the original policy content collectively. However, section-based chunking preserves complete individual policies, whereas fixed-size chunking fragments policy information.

### 1.6 Broken-Word and Context Fragmentation Analysis

Seven of the fourteen internal fixed-size boundaries split alphabetic words, representing a broken-word boundary rate of 50%.

| Character Boundary | Left Fragment | Right Fragment | Original Word |
|---:|---|---|---|
| 400 | paym | ent | payment |
| 600 | pl | aced | placed |
| 1000 | ref | und | refund |
| 1200 | am | ount | amount |
| 1800 | pic | ked | picked |
| 2000 | co | mbinable | combinable |
| 2600 | delive | ry | delivery |

Examples of potential semantic impact:

1. **Payment — F02/F03:** The word payment is split across chunks, fragmenting the rule explaining that approved refunds return to the original payment method.

2. **Refund — F05/F06:** The word refund is split within the food quality compensation rule. This may weaken retrieval for refund-related food quality questions and separate the complaint conditions from the compensation amount.

3. **Delivery — F13/F14:** The word delivery is split within the Gold membership benefits policy. This separates the free delivery benefit from its minimum order value condition.

4. **Picked — F09/F10:** The cancellation restriction associated with an order being picked up is fragmented, potentially weakening the interpretation of cancellation eligibility.

An additional example of sentence fragmentation occurs at character position 200. The 60-minute late delivery threshold appears in F01, while its corresponding compensation of 100 INR appears in F02.

The broken-word detection method checks whether both characters adjacent to a chunk boundary are alphabetic. It does not detect all possible numerical, punctuation or sentence-level fragmentation.

### 1.7 Validation

The following validations were completed successfully:

- Exactly twelve ordered section-based policy chunks.
- Exactly fifteen fixed-size chunks at 200 characters.
- Original text integrity using character offsets.
- Continuous boundaries without gaps or duplicated characters.
- Reconstruction of the original policy sections.
- Reconstruction of the complete handbook using fixed-size chunks.
- Correct overlapping policy IDs.
- Equality between manual and reusable function outputs.
- Rejection of invalid policy documents.
- Rejection of zero and negative chunk sizes.

An additional flexibility test using a chunk size of 300 characters generated ten chunks, with the final chunk containing 276 characters. Complete document reconstruction was also successful.

The official fixed-size chunking configuration remains 200 characters.

### 1.8 Preliminary Conclusion

Section-based chunking provides stronger structural and contextual integrity for this policy handbook because complete rules, conditions and compensation amounts remain together.

Fixed-size chunking is straightforward and independent of heading boundaries, but introduces word fragmentation and mixed-policy content.

These observations suggest that section-based chunking may be more suitable for policy-grounded customer support. However, the final comparison will be based on measured semantic retrieval performance using the twelve evaluation questions.

## 2. Semantic Embeddings and Vector Storage

### 2.1 Embedding Model Selection

The pretrained `all-MiniLM-L6-v2` sentence transformer was selected for semantic policy retrieval.

The same embedding model used in Part C was reused through the `get_embedding_model()` function in `src/text.py`, avoiding unnecessary model duplication.

Configuration:

- Embedding dimension: 384
- Device: CPU
- Batch size: 32
- Output format: NumPy array
- Data type: float32
- L2 normalisation: Enabled
- Input: Original policy chunk text

Unlike ticket classification preprocessing, policy text was supplied directly to the embedding model without manually removing digits, punctuation or stop words. This preserves important policy conditions, monetary amounts, time limits and restrictions.

### 2.2 Embedding Generation Results

| Metric | Section-Based | Fixed-Size |
|---|---:|---:|
| Number of chunks | 12 | 15 |
| Embedding shape | (12, 384) | (15, 384) |
| Total numerical values | 4608 | 5760 |
| Data type | float32 | float32 |
| Invalid numerical values | 0 | 0 |
| L2 normalisation | Passed | Passed |

The independently generated P01 embedding matched the corresponding row of the batched embedding matrix within a numerical tolerance of 1e-6.

All embedding vectors had magnitudes approximately equal to one. Minor deviations, such as 1.0000001 and 0.9999999, were attributed to floating-point precision.

The reusable `embed_chunks()` function generated embeddings consistent with the manually generated matrices for both chunking strategies.

An empty chunk collection was correctly rejected with a ValueError.

### 2.3 Local Vector Store

The section-based policy knowledge base was persisted using lightweight local files instead of an external vector database.

| Artifact | Purpose | Size (KiB) |
|---|---|---:|
| data/processed/policy_chunks.json | Policy IDs, original text and character boundaries | 4.45 |
| data/processed/policy_embeddings.npy | Normalised policy embedding matrix | 18.12 |
| Total | Persistent policy knowledge base | 22.57 |

The embedding matrix contains 4,608 float32 values, requiring 18 KiB of raw numerical storage, excluding the NumPy file header.

JSON was selected for human-readable metadata, while NumPy's native binary format was selected to preserve numerical values, shape and data type.

Metadata and embedding rows were maintained in identical order to ensure that each vector corresponds to its original policy.

Fixed-size embeddings were retained for comparative retrieval experiments and can be regenerated using the reusable chunking and embedding functions.

### 2.4 Reusable Storage Functions

The following functions were implemented in `src/rag.py`:

- `embed_chunks()`: Generates and validates normalised semantic embeddings.
- `validate_vector_store()`: Validates metadata and embedding integrity.
- `save_vector_store()`: Persists validated metadata and embeddings.
- `load_vector_store()`: Loads and validates the stored knowledge base.

The loaded vector store is returned as a dictionary containing the chunk metadata and embedding matrix.

### 2.5 Defensive Programming and Validation

| Invalid Input | Observed Behaviour | Result |
|---|---|---|
| Missing embedding row | ValueError: Embedding shape does not match chunk metadata | Passed |
| Duplicate chunk IDs | ValueError: Duplicate chunk IDs found | Passed |
| NaN embedding value | ValueError: Embeddings contain invalid numerical values | Passed |
| Non-normalised vectors | ValueError: Embeddings are not normalised | Passed |

Additional successful validations included:

- Exact metadata equality after saving and loading.
- Exact numerical equality of persisted embeddings.
- Correct alignment of metadata and embedding row counts.
- Successful loading in an independent Python 3.11.9 session.
- Recovery of all twelve policies without regenerating embeddings.

### 2.6 Engineering Considerations and Limitations

The local vector store is appropriate for the small policy knowledge base and avoids unnecessary external infrastructure.

The current validation mechanism checks structural and numerical integrity but cannot independently detect reordered embedding rows, outdated policy content or a mismatch between the stored embeddings and a changed embedding model.

A production implementation should incorporate model versioning, document checksums and atomic storage updates.

The completed vector store provides the foundation for cosine similarity calculations, top-K semantic retrieval and comparative retrieval evaluation.

## 3. Cosine Similarity and Semantic Retrieval

### 3.1 Custom Cosine Similarity Implementation

A reusable `cosine_sim(a, b)` function was implemented in `src/rag.py` using NumPy dot products and vector magnitudes.

Cosine similarity measures directional similarity between vectors by dividing their dot product by the product of their magnitudes.

The implementation uses float64 arithmetic for numerical precision while retaining float32 for stored embeddings.

Defensive checks reject incompatible vector dimensions, multidimensional inputs and non-finite numerical values. Zero vectors return 0.0 as an explicit implementation convention.

### 3.2 Mathematical Validation

| Test | Observed Similarity |
|---|---:|
| Similar vectors [3, 4] and [4, 3] | 0.96 |
| Identical vectors | Approximately 1.0 |
| Orthogonal vectors | 0.0 |
| Opposite vectors | -1.0 |
| Zero vector | 0.0 |

All five mathematical validation tests passed.

### 3.3 Reference Implementation Comparison

The custom cosine similarity function was compared against scikit-learn's `cosine_similarity()` using all 66 unique pairs of different section-based policy embeddings.

| Metric | Result |
|---|---:|
| Minimum required comparisons | 20 |
| Actual comparisons | 66 |
| Required absolute tolerance | 1e-6 |
| Maximum absolute difference | 7.224784354109559e-08 |
| Mean absolute difference | 1.7279248900401646e-08 |
| Passed comparisons | 66 |
| Failed comparisons | 0 |

All comparisons satisfied the required numerical tolerance. Scikit-learn was used exclusively as a reference implementation rather than as the operational similarity calculation.

### 3.4 Query Embedding and Top-K Retrieval

Customer questions are encoded using the same pretrained `all-MiniLM-L6-v2` model used for policy embeddings.

The query embedding has shape (384,), data type float32 and an approximately unit L2 norm.

The retrieval process consists of:

1. Validating the customer question.
2. Generating a normalised query embedding.
3. Loading or accepting a validated vector store.
4. Calculating cosine similarity against every stored chunk.
5. Sorting results in descending similarity order.
6. Returning the top-K chunks with their original text, metadata and similarity scores.

Exhaustive similarity search was selected because the policy knowledge base is small.

The default retrieval depth is K=3.

### 3.5 Initial Retrieval Experiment

Question: My food reached after an hour, do I get anything for the wait?

Expected policy: P01 — Late Delivery Compensation.

Section-based retrieval:

| Rank | Policy | Similarity |
|---:|---|---:|
| 1 | P04 — Food Quality Complaints | 0.4460 |
| 2 | P01 — Late Delivery Compensation | 0.3702 |
| 3 | P03 — Missing or Wrong Items | 0.3179 |

Fixed-size retrieval:

| Rank | Chunk | Overlapping Policies | Similarity |
|---:|---|---|---:|
| 1 | F05 | P03, P04 | 0.4105 |
| 2 | F01 | P01 | 0.3792 |
| 3 | F09 | P07 | 0.3486 |

Both strategies produced Hit@1 = 0 and Hit@3 = 1.

A plausible explanation for the incorrect top-ranked result is the semantic association between the question's references to food and an hour and the food quality policy's reporting deadline. The customer's compensation intent is expressed indirectly.

This explanation is a qualitative interpretation rather than a verified account of the embedding model's internal behaviour.

### 3.6 Information Completeness Analysis

Although both strategies retrieved the expected policy within their top three results, their information completeness differed.

The section-based strategy retrieved the complete P01 policy, including the 50 INR and 100 INR compensation thresholds and automatic credit conditions.

The fixed-size strategy retrieved F01, which contained the 30-minute compensation rule but ended midway through the 60-minute rule.

The remaining compensation information was contained in F02, which was absent from the top-three results.

Therefore, identical Hit@K outcomes did not imply equivalent evidence completeness.

This demonstrates a limitation of overlap-based fixed-size retrieval evaluation: a relevant chunk may count as a hit even when it contains insufficient information to answer the customer question fully.

### 3.7 Reusable Retrieval Functions and Validation

The following functions were implemented:

- `cosine_sim(a, b)`: Custom cosine similarity calculation.
- `embed_query(query)`: Validated semantic query encoding.
- `retrieve(query, k=3, store=None)`: Ranked semantic retrieval supporting both chunking strategies.

The reusable retrieval implementation reproduced the manually calculated ranking and similarity scores.

Automatic loading of the persisted section-based vector store was successfully validated.

Requested K values of 1, 3, 5, 12 and 20 returned 1, 3, 5, 12 and 12 section chunks respectively.

All four invalid-query tests and all five invalid-K tests were handled with appropriate exceptions.

The fixed-size vector store contained 15 chunks with embedding shape (15, 384) and passed structural validation.

### 3.8 Limitations and Next Steps

Cosine similarity is a relevance measure rather than a calibrated probability of answer correctness.

The initial experiment demonstrated that a mathematically correct retrieval implementation can still produce semantic ranking errors.

Neither chunking strategy can be declared superior based on a single question.

A keyword-based retrieval baseline and a comprehensive evaluation across the twelve designated customer questions will be implemented next.


## 4. Keyword-Based Retrieval Baseline

### 4.1 Baseline Methodology

A traditional keyword-based retrieval method was implemented to provide a comparison against semantic retrieval.

The baseline uses the following procedure:

1. Convert the customer question to lowercase.
2. Extract tokens using regular expression word boundaries.
3. Remove English stop words using scikit-learn's ENGLISH_STOP_WORDS.
4. Convert the remaining query tokens into a set of distinct keywords.
5. Tokenise each policy document.
6. Calculate the intersection between query keywords and document tokens.
7. Assign a score equal to the number of distinct matching keywords.
8. Sort documents by descending keyword score and return the top-K results.

Section-based chunks were selected for the keyword baseline to enable comparison with semantic retrieval using identical policy documents.

Numerical tokens were preserved. Stemming, lemmatisation, synonym expansion and TF-IDF weighting were deliberately excluded to maintain a simple exact-match baseline.

### 4.2 Initial Keyword Retrieval Experiment

Question: My food reached after an hour, do I get anything for the wait?

Expected policy: P01 — Late Delivery Compensation.

| Metric | Result |
|---|---:|
| Original query tokens | 13 |
| Retained keywords | 4 |
| Token reduction | 69.23% |

Retained keywords: food, reached, hour, wait.

P01 contained none of these exact keywords. P04 contained two matching keywords: food and hour. All remaining policies received a score of zero.

| Rank | Policy | Keyword Score | Matched Words |
|---:|---|---:|---|
| 1 | P04 | 2 | food, hour |
| 2 | P01 | 0 | None |
| 3 | P02 | 0 | None |

The keyword baseline achieved Hit@1 = 0 and Hit@3 = 1.

However, P01 appeared at rank two solely because stable sorting preserved the original ordering of policies with tied scores.

Consequently, the successful Hit@3 outcome did not represent positive keyword evidence of relevance.

### 4.3 Vocabulary Gap Experiment

Two questions expressing the same intent were evaluated against P08 — Promo Codes and Discounts.

| Question | Semantic Top-1 | Semantic Score | Keyword Top-1 | Keyword Score |
|---|---|---:|---|---:|
| Can I use two coupons together? | P08 | 0.4246 | P01 | 0 |
| Can I apply multiple promo codes? | P08 | 0.6427 | P08 | 2 |

For the first question, the retained keywords were coupons and use. Neither keyword matched the policy documents. The keyword baseline returned P01, P02 and P03, each with a score of zero.

Semantic retrieval returned P08, P06 and P07, successfully identifying the expected policy at rank one.

For the second question, the retained keywords were apply, codes, multiple and promo. P08 matched codes and promo, resulting in a keyword score of two.

Both retrieval methods successfully ranked P08 first for the policy-aligned question.

The semantic similarity score for P08 increased by approximately 0.2181, from 0.4246 to 0.6427, when the question was expressed using vocabulary closer to the policy text.

These results demonstrate that semantic retrieval can overcome vocabulary differences that prevent exact keyword matching.

### 4.4 Reusable Implementation

The following functions were implemented in src/rag.py:

- extract_keywords(text): Extracts distinct lowercase non-stopword tokens.
- keyword_retrieve(query, k=3, chunks=None): Scores and ranks policy chunks using exact keyword overlap.

The retrieval function returns the original chunk metadata, matching keywords and integer relevance scores.

When no chunk collection is supplied, the function loads and chunks the original policy handbook.

4.5 Validation Results

All reusable keyword extraction and retrieval consistency tests passed.

Repeated keywords were correctly reduced to a single distinct token.

The numerical token 3000 was preserved during keyword extraction.

Stop-word-only input produced an empty keyword set.

Requested K values of 1, 3, 5, 12 and 20 returned 1, 3, 5, 12 and 12 chunks respectively.

All four invalid-query tests, five invalid-K tests and the empty-chunk-collection test produced the expected exceptions.

4.6 Baseline Limitations

Exact keyword matching cannot reliably recognise synonyms, morphological variations or indirectly expressed customer intentions.

The baseline is also sensitive to the original ordering of documents when scores are tied.

Zero-score documents are retained when necessary to return the requested number of results. This can produce retrieval hits without positive evidence of relevance.

The baseline will retain these deterministic ranking rules throughout the evaluation for reproducibility.

The diagnostic paraphrase is not a replacement for the original evaluation question.

A comprehensive comparison of section-based semantic retrieval, fixed-size semantic retrieval and keyword retrieval will be conducted using the twelve designated evaluation questions.


## 5. Comprehensive Retrieval Evaluation

### 5.1 Evaluation Methodology

The three retrieval strategies were evaluated using the twelve designated customer questions, with one expected policy ID assigned to each question.

The original evaluation questions and expected policy labels were preserved without modification.

The following retrieval strategies were compared:

- Section-based semantic retrieval using 12 policy chunks.
- Fixed-size semantic retrieval using 15 chunks of up to 200 characters.
- Keyword-based retrieval using 12 section-based chunks.

Both semantic methods used the all-MiniLM-L6-v2 embedding model and cosine similarity.

The keyword baseline used distinct exact-token overlap after lowercasing and stop-word removal.

A total of 36 retrieval runs were performed.

Hit@1 was defined as successful retrieval of the expected policy at rank one.

Hit@3 was defined as successful retrieval of the expected policy within the first three ranked results.

For fixed-size chunks, a retrieval was considered successful if the chunk overlapped the expected policy section, according to its policy_ids metadata.

### 5.2 Overall Retrieval Performance

| Retrieval Strategy | Hit@1 Count | Hit@1 Percentage | Hit@3 Count | Hit@3 Percentage |
|---|---:|---:|---:|---:|
| Section-based semantic | 10/12 | 83.33% | 11/12 | 91.67% |
| Fixed-size semantic | 10/12 | 83.33% | 11/12 | 91.67% |
| Keyword baseline | 5/12 | 41.67% | 8/12 | 66.67% |

Both semantic retrieval strategies achieved identical aggregate performance.

Compared with the keyword baseline, semantic retrieval correctly ranked five additional questions at position one, corresponding to an improvement of approximately 41.67 percentage points.

At K=3, semantic retrieval successfully retrieved three additional expected policies, corresponding to an improvement of 25 percentage points.

### 5.3 Question-Level Top-1 Comparison

| ID | Customer Question | Expected Policy | Section Top-1 | Fixed Top-1 | Fixed Policy Overlap | Keyword Top-1 |
|---:|---|---|---|---|---|---|
| 1 | My food reached after an hour, do I get anything for the wait? | P01 | P04 | F05 | P03, P04 | P04 |
| 2 | How long until the money is back in my bank account after cancelling? | P02 | P02 | F03 | P02 | P05 |
| 3 | They forgot to include my raita | P03 | P03 | F04 | P02, P03 | P01 |
| 4 | The biryani was stone cold and soggy when it arrived | P04 | P04 | F05 | P03, P04 | P04 |
| 5 | Amount debited from my UPI but the order did not go through | P05 | P05 | F06 | P04, P05 | P02 |
| 6 | Can I pay by cash for a 3000 rupee order? | P06 | P06 | F08 | P06, P07 | P01 |
| 7 | I changed my mind right after placing the order, any charge? | P07 | P07 | F09 | P07 | P07 |
| 8 | Can I use two coupons together? | P08 | P08 | F10 | P07, P08 | P01 |
| 9 | I got a new SIM and need to update my registered number | P09 | P09 | F11 | P08, P09 | P09 |
| 10 | The app freezes whenever I open the cart | P10 | P10 | F13 | P10, P11 | P10 |
| 11 | Do Gold members pay delivery fee on small orders? | P11 | P11 | F08 | P06, P07 | P11 |
| 12 | Nobody solved my issue for three days, who do I talk to? | P12 | P03 | F15 | P12 | P02 |

### 5.4 Individual Hit@K Results

| Question | Section Hit@1 | Section Hit@3 | Fixed Hit@1 | Fixed Hit@3 | Keyword Hit@1 | Keyword Hit@3 |
|---|---:|---:|---:|---:|---:|---:|
| Q1 | 0 | 1 | 0 | 1 | 0 | 1 |
| Q2 | 1 | 1 | 1 | 1 | 0 | 0 |
| Q3 | 1 | 1 | 1 | 1 | 0 | 1 |
| Q4 | 1 | 1 | 1 | 1 | 1 | 1 |
| Q5 | 1 | 1 | 1 | 1 | 0 | 1 |
| Q6 | 1 | 1 | 1 | 1 | 0 | 0 |
| Q7 | 1 | 1 | 1 | 1 | 1 | 1 |
| Q8 | 1 | 1 | 1 | 1 | 0 | 0 |
| Q9 | 1 | 1 | 1 | 1 | 1 | 1 |
| Q10 | 1 | 1 | 1 | 1 | 1 | 1 |
| Q11 | 1 | 1 | 0 | 0 | 1 | 1 |
| Q12 | 0 | 0 | 1 | 1 | 0 | 0 |
| Total | 10 | 11 | 10 | 11 | 5 | 8 |

### 5.5 Semantic Retrieval Error Analysis

#### Q1 — Late Delivery Compensation

Expected policy: P01.

Section-based retrieval ranked P04 first with a similarity of 0.4460. P01 appeared at rank two with a similarity of 0.3702.

Fixed-size retrieval ranked F05 first with a similarity of 0.4105. F01, which overlaps P01, appeared at rank two with a similarity of 0.3792.

The customer's expressions food and an hour resemble wording in the food quality policy. The expected compensation policy instead uses order, promised ETA, 60 minutes and credit.

The indirectly expressed compensation request may have contributed to the ranking error.

Both methods achieved Hit@1 = 0 and Hit@3 = 1.

The retrieved fixed-size chunk F01 also omitted part of the compensation rule, including the 100 INR credit amount and automatic credit conditions.

The customer's total waiting time does not independently establish the delay relative to the promised ETA.

#### Q11 — Gold Membership Benefits

Expected policy: P11.

Section-based retrieval successfully ranked P11 first with a similarity of 0.6623.

Fixed-size retrieval ranked F08 first with a similarity of 0.4840. F08 overlaps the cash on delivery and cancellation policies.

The chunks overlapping P11 were ranked fourth and fifth:

- F13: similarity 0.3525.
- F14: similarity 0.3058.

The original free-delivery rule was fragmented across these two chunks. F13 ended with the partial word delive, while F14 began with ry on orders above 199 INR.

Consequently, neither chunk independently contained the complete free-delivery rule.

Policy fragmentation and competing similarities involving payment and delivery terminology are plausible explanations for this failure.

Fixed-size retrieval achieved Hit@1 = 0 and Hit@3 = 0.

#### Q12 — Escalation

Expected policy: P12.

Section-based retrieval ranked P03 first with a similarity of 0.3322, followed by P10 and P05.

P12 appeared at rank four with a similarity of 0.2158.

Fixed-size retrieval successfully ranked F15 first with a similarity of 0.3044.

The customer used indirect expressions such as nobody solved my issue and who do I talk to, whereas the policy uses unresolved ticket and senior care executive.

Vocabulary differences and competing similarities with general complaint policies may explain the section-based ranking failure.

The different text boundaries of F15 may have contributed to its higher similarity score.

However, F15 omitted the beginning of the escalation condition. Therefore, its successful retrieval does not establish that the complete escalation rule was available.

These explanations are evidence-based hypotheses rather than verified descriptions of the embedding model's internal reasoning.

### 5.6 Vocabulary Gap Analysis

Five questions were identified where section-based semantic retrieval ranked the expected policy first while keyword retrieval failed at rank one.

| Question | Expected Policy | Query Keywords | Expected Policy Matches | Expected Score | Incorrect Top-1 | Incorrect Score |
|---|---|---|---|---:|---|---:|
| Q2 | P02 | account, bank, cancelling, long, money | None | 0 | P05 | 1 |
| Q3 | P03 | forgot, include, raita | None | 0 | P01 | 0 |
| Q5 | P05 | debited, did, order, upi | order | 1 | P02 | 2 |
| Q6 | P06 | 3000, cash, order, pay, rupee | cash | 1 | P01 | 1 |
| Q8 | P08 | coupons, use | None | 0 | P01 | 0 |

Q2 demonstrates a vocabulary gap between money back in a bank account and approved refunds returned to the original payment method.

Q3 demonstrates that a specific missing food item can be semantically related to a general missing-item policy despite having no exact keyword overlap.

Q5 demonstrates the difference between debited and deducted, and between an order not going through and an order not being confirmed. P02 received a higher keyword score because it contained order and UPI.

Q6 demonstrates morphological and terminology differences, including order versus orders, pay versus paid, and rupee versus INR. The expected and incorrect policies received equal keyword scores, with stable sorting favouring P01.

Q8 demonstrates the relationship between coupons and promo codes, and between use and applied. All policies received zero keyword scores for the original question.

The semantic method successfully ranked the correct policy first in all five cases.

### 5.7 Stop-Word Removal and Tie-Breaking Limitations

The standard English stop-word list removed potentially informative terms from some customer questions.

For Q5, both amount and not were removed. Removing negation can weaken the representation of customer intent.

Exact keyword matching also failed to recognise singular and plural variations and semantically equivalent expressions.

Stable sorting preserved original policy ordering when scores were tied.

For Q1 and Q3, the keyword baseline recorded successful Hit@3 outcomes despite the expected policies having zero matching keywords.

These outcomes demonstrate that Hit@K can overstate meaningful keyword retrieval when zero-score documents are retained.

The original baseline rules were preserved throughout the experiment to maintain reproducibility.

### 5.8 Operational Retrieval Strategy Selection

Section-based semantic retrieval was selected for the operational RAG pipeline.

Both semantic strategies achieved identical Hit@1 and Hit@3 results. Therefore, the selection was based on policy integrity, citation reliability and storage efficiency rather than superior aggregate retrieval accuracy.

Section-based chunking preserved all twelve complete policy sections and their unique policy IDs.

It required 4,608 embedding values compared with 5,760 for fixed-size chunking, representing a 20% reduction.

Fixed-size chunking produced eleven mixed-policy chunks and seven broken word boundaries.

The Gold membership experiment demonstrated the practical disadvantage of splitting a complete policy rule across chunk boundaries.

Nevertheless, fixed-size retrieval performed better on the escalation question, and the selected section-based strategy retains known ranking limitations.

Both experimental retrieval implementations were retained for reproducibility and future comparison.

### 5.9 Evaluation Artifacts and Validation

The following evaluation functions were implemented in src/rag.py:

- is_policy_match()
- hit_at_k()
- evaluate_retrieval()
- summarise_retrieval()
- analyse_vocabulary_gap()

All twelve questions were evaluated successfully across the three retrieval methods.

The question-level evaluation DataFrame contained twelve rows and twenty columns.

The aggregate summary contained three rows and six columns.

All missing-value and Hit@1 versus Hit@3 consistency checks passed.

Evaluation artifacts:

- data/processed/retrieval_evaluation.csv
- data/processed/retrieval_summary.csv

The CSV files provide persistent experimental records. List-valued columns are represented as strings when loaded from CSV.

### 5.10 Evaluation Limitations

The evaluation contains only twelve designated questions, with one question per policy.

Each successful retrieval changes the overall metric by approximately 8.33 percentage points.

The results should therefore not be interpreted as statistically robust estimates of production retrieval performance.

Fixed-size overlap-based scoring does not guarantee that the retrieved fragment contains the complete policy rule.

Retrieval success does not guarantee correct answer generation, accurate citations or appropriate refusal of unsupported questions.

The selected embedding model is not specifically fine-tuned for the customer support domain.

Future improvements could include overlapping chunks, hybrid retrieval, domain-specific query expansion, reranking and a larger independently labelled evaluation dataset.

The next development stage will evaluate prompt construction, deterministic answer generation and similarity-based refusal.



## 6. Prompt Engineering and Context Augmentation

### 6.1 Objective

The prompt engineering component transforms retrieved policy information, customer questions and conversation history into a structured prompt for grounded answer generation.

The implementation separates retrieval from prompt construction and answer generation.

### 6.2 Static System Prompt

A reusable system prompt was created at prompts/system_prompt.md.

The prompt contains five labelled sections:

- Goal: Defines the assistant's role and customer support objective.
- Context: Describes the available policy evidence and conversation memory.
- Constraint: Restricts answers to supplied information, requires citations and prohibits unsupported commitments.
- Format: Defines the expected answer and refusal structure.
- Example: Provides two worked demonstrations of grounded answering and refusal.

The static prompt contained 1,638 characters and 249 whitespace-separated words.

Few-shot prompting was implemented through worked examples without modifying or retraining model weights.

### 6.3 Prompt Construction Functions

The following functions were implemented in src/llm.py:

- load_system_prompt(): Loads the static Markdown instructions.
- format_history(): Converts previous conversation messages into readable text.
- format_context(): Converts retrieved policy or memory dictionaries into labelled context.
- build_prompt(): Combines the static instructions and dynamic runtime information into one structured string.

The build_prompt() function accepts the customer query, retrieved chunks and optional conversation history.

Static instructions are loaded from the Markdown template rather than duplicated within Python.

Dynamic information is inserted into the Context section before the Constraint section.

### 6.4 Policy Grounding and Citations

Each retrieved policy chunk is prefixed with its policy identifier, such as [P08].

The original policy text is preserved, except for removal of surrounding whitespace.

Retrieved chunks retain their original similarity ranking.

The context formatter accepts section-based policy identifiers and the special MEMORY identifier.

The operational retrieval strategy therefore remains consistent with the section-based semantic approach selected in Section 5.

### 6.5 Conversation History and Memory

Conversation history is represented as a list of dictionaries containing role and text fields.

The history formatter converts these dictionaries into readable conversation lines.

When no conversation history is supplied, the formatter returns:

No previous conversation.

Memory-based evidence is identified using the [MEMORY] label.

A sample conversation containing the customer name Priya was used to verify memory-context insertion.

This experiment validates prompt construction using supplied memory. Persistent conversation memory, fact extraction and vector-based memory retrieval will be implemented separately in Part E.

### 6.6 Insufficient Context Handling

When no supporting chunks are supplied, the context formatter returns the marker:

INSUFFICIENT_CONTEXT

The prompt instructs the generation component to return the following exact refusal message when supporting context is insufficient:

No policy found for this question.

The marker provides a deterministic signal for the subsequent mock LLM implementation.

Similarity-based decisions about context sufficiency will be implemented and evaluated separately.

### 6.7 Prompt Construction Experiment

The sample customer question was:

Can I use two coupons together?

The retrieved policy ranking was:

| Rank | Policy | Cosine Similarity |
|---:|---|---:|
| 1 | P08 | 0.4246 |
| 2 | P06 | 0.2290 |
| 3 | P07 | 0.1725 |

The complete prompt included all three retrieved policy chunks, a sample two-message conversation history and the current customer question.

| Measurement | Static Prompt | Complete Prompt | Increase |
|---|---:|---:|---:|
| Characters | 1,638 | 2,508 | 870 |
| Words | 249 | 397 | 148 |

The complete prompt contained approximately 59.44% more words than the static prompt.

These measurements represent character counts and whitespace-separated word counts rather than actual language model token counts.

### 6.8 Validation and Robustness Testing

The following scenarios were tested:

- Successful construction of a policy-grounded prompt.
- Preservation of all five required main prompt sections.
- Successful insertion of retrieved policies and customer questions.
- Successful insertion of conversation history.
- Successful construction of memory-based prompts.
- Successful construction of insufficient-context prompts.
- Rejection of empty and non-string customer queries.
- Rejection of invalid context collection types.
- Rejection of invalid context identifiers and empty context text.
- Rejection of invalid conversation history collection types.
- Preservation of retrieved policy ranking.
- Deterministic prompt construction for identical inputs.

During initial testing, the main-heading validation incorrectly included Markdown headings embedded within retrieved policy text.

The validation was corrected to match the five designated section names explicitly.

No policy content was removed or modified to resolve this validation issue.

### 6.9 Limitations

Prompt instructions alone cannot guarantee grounded or factually correct language model outputs.

The current implementation prepares structured prompts but does not yet generate answers.

The policy identifier validation checks identifier format rather than confirming that every identifier exists in the handbook.

The current input checks do not comprehensively validate every dictionary field or protect against arbitrary input containing fabricated prompt delimiters.

Conversation history can increase prompt size and will require context-budget management.

The subsequent implementation will introduce deterministic answer generation, citation extraction, answer-length validation and similarity-based refusal.


### Additional vocabulary-gap case: Q12 — Escalation

Question: "Nobody solved my issue for three days, who do I talk to?"

Expected policy: P12 — Escalation.

The keyword extraction process retained four distinct terms: `days`, `issue`, `solved` and `talk`. None of these terms appeared in P12, resulting in an expected-policy keyword score of zero.

The policy instead expresses the relevant concepts using terms such as `ticket`, `unresolved`, `48 hours` and `senior care executive`.

The keyword baseline ranked P02 and P11 first and second, respectively, with one matching word each (`days`). P01 occupied the third position with zero matches. The expected policy was absent from the top three.

Fixed-size semantic retrieval ranked F15, which overlaps P12, first with a cosine similarity of approximately 0.3044. Section-based semantic retrieval ranked P03 first with a similarity of 0.332236.

This case demonstrates that semantic retrieval can overcome exact vocabulary mismatches, although performance depends on how documents are chunked. The fixed-size chunk also omits part of the escalation condition, so successful policy overlap does not necessarily imply complete supporting evidence.

## 7. Deterministic Mock LLM

### 7.1 Implementation

The answer generation component is implemented in `src/llm.py` using a deterministic mock LLM rather than an external generative model or paid API.

The `extract_context()` function isolates the retrieved evidence section from the structured prompt. The `extract_first_chunk()` function uses regular expressions to identify the first policy or memory identifier and extract its associated text.

The `mock_llm()` function removes the policy heading, normalises whitespace, preserves the original policy body and appends the corresponding citation.

Policy evidence is cited using `[Pxx]`, while conversation memory is cited using `[MEMORY]`.

When the prompt contains the `INSUFFICIENT_CONTEXT` marker, the function returns the exact refusal message:

`No policy found for this question.`

### 7.2 Validation results

| Test | Observed result |
|---|---|
| Manual answer construction | 27 words, ending in [P08] |
| Mock generation | Exactly matched manually constructed answer |
| Memory generation | The customer's name is Priya. [MEMORY] |
| Insufficient context | Exact refusal message |
| First-chunk dependency | Reordering evidence changed citation from P08 to P06 |
| Maximum permitted answer length | 79 words accepted |
| Boundary violation | 80-word answer refused |
| Determinism | Repeated identical prompts produced identical answers |

All validation assertions passed.

### 7.3 Limitations

The mock LLM is an extractive, rule-based simulation of answer generation. It does not independently interpret customer intent, reason across multiple policies or generate natural paraphrases.

The first retrieved policy determines the generated answer. Consequently, incorrect retrieval can produce a fully grounded but irrelevant response.

Answers containing 80 words or more are refused rather than truncated, preventing the accidental removal of important policy conditions or numerical thresholds.

The implementation demonstrates evidence-grounded generation without external API costs, but does not establish the capabilities of a production generative LLM.


## 8. Similarity Threshold and Refusal Mechanism

### 8.1 Experimental design

The section-based semantic retriever was evaluated using 12 in-scope policy questions and three out-of-scope questions:

- What is the capital of Australia?
- Recommend a good laptop under 60000 rupees
- How do I invest in mutual funds?

The highest cosine similarity score was recorded for each question.

Without a relevance threshold, retrieval always returns the highest-ranked available policies, even when the customer question is unrelated to the handbook. For example, the geography question retrieved P11 with a similarity of approximately 0.020693, causing the ungated mock LLM to return an irrelevant Gold membership answer.

### 8.2 Similarity score distribution

| Statistic | In-scope | Out-of-scope |
|---|---:|---:|
| Count | 12 | 3 |
| Mean | 0.456918 | 0.068319 |
| Standard deviation | 0.113277 | 0.061740 |
| Minimum | 0.276282 | 0.020693 |
| Median | 0.468268 | 0.046191 |
| Maximum | 0.662287 | 0.138074 |

The lowest in-scope score was 0.276281765, while the highest out-of-scope score was 0.138074472.

The observed separation gap was 0.138207293, with a midpoint of 0.207178118.

### 8.3 Candidate threshold comparison

| Threshold | Valid accepted | Valid refused | Unrelated accepted | Unrelated refused | Correct policies accepted | Wrong policies accepted | Scope accuracy |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.10 | 12 | 0 | 1 | 2 | 10 | 2 | 93.33% |
| 0.15 | 12 | 0 | 0 | 3 | 10 | 2 | 100.00% |
| 0.20 | 12 | 0 | 0 | 3 | 10 | 2 | 100.00% |
| 0.25 | 12 | 0 | 0 | 3 | 10 | 2 | 100.00% |
| 0.30 | 11 | 1 | 0 | 3 | 9 | 2 | 93.33% |
| 0.35 | 9 | 3 | 0 | 3 | 8 | 1 | 80.00% |
| 0.40 | 9 | 3 | 0 | 3 | 8 | 1 | 80.00% |
| 0.45 | 6 | 6 | 0 | 3 | 6 | 0 | 60.00% |

### 8.4 Selected operational threshold

The selected threshold is `MIN_SCORE = 0.20`.

Thresholds of 0.15, 0.20 and 0.25 achieved identical scope classification results. The value 0.20 was selected because it provides the most balanced separation margins among these tested candidates and is close to the observed separation midpoint.

The lower margin above the highest unrelated score is 0.061925528, and the upper margin below the lowest valid score is 0.076281765.

The threshold accepts all 12 in-scope questions and rejects all three out-of-scope questions in the evaluation dataset.

However, two incorrect top-ranked policies also exceed the selected threshold. Similarity thresholding therefore improves refusal behaviour but does not guarantee correct policy selection.

The threshold was selected and evaluated using the same small dataset. Its observed performance must not be interpreted as an unbiased estimate of generalisation to unseen customer questions.

### 8.5 Pipeline integration

The reusable `answer(query)` function is implemented in `src/rag.py`.

It retrieves the top three policy chunks, checks the highest similarity score against `MIN_SCORE`, discards the retrieved evidence if the score is insufficient, constructs the structured prompt and calls the deterministic mock LLM.

The final response is either a policy-grounded answer with a citation or the exact required refusal message.

## 9. End-to-End RAG Evaluation

### 9.1 Evaluation methodology

The complete `answer(query)` pipeline was executed for all 15 evaluation questions using the persisted section-based vector store and the selected threshold of 0.20.

For each question, the generated response, policy citation, refusal decision, word count and outcome correctness were recorded.

An in-scope outcome was considered correct when the response was not a refusal and contained the expected policy citation. An out-of-scope outcome was considered correct when the response exactly matched the required refusal message.

This metric evaluates policy selection and refusal behaviour rather than comprehensive human judgement of answer quality.

### 9.2 Question-level results

| ID | Question topic | Expected | Retrieved top-1 | Top-1 score | Answer citation | Words | Correct outcome |
|---|---|---|---|---:|---|---:|---|
| Q1 | Late delivery | P01 | P04 | 0.445999 | P04 | 39 | No |
| Q2 | Refund timelines | P02 | P02 | 0.533959 | P02 | 45 | Yes |
| Q3 | Missing item | P03 | P03 | 0.307988 | P03 | 33 | Yes |
| Q4 | Food quality | P04 | P04 | 0.276282 | P04 | 39 | Yes |
| Q5 | Failed payment | P05 | P05 | 0.519016 | P05 | 37 | Yes |
| Q6 | Cash on delivery | P06 | P06 | 0.550656 | P06 | 31 | Yes |
| Q7 | Cancellation | P07 | P07 | 0.408788 | P07 | 43 | Yes |
| Q8 | Promo codes | P08 | P08 | 0.424649 | P08 | 27 | Yes |
| Q9 | Mobile number | P09 | P09 | 0.490538 | P09 | 34 | Yes |
| Q10 | App freezing | P10 | P10 | 0.530621 | P10 | 34 | Yes |
| Q11 | Gold membership | P11 | P11 | 0.662287 | P11 | 32 | Yes |
| Q12 | Escalation | P12 | P03 | 0.332236 | P03 | 33 | No |
| Q13 | Geography | Refusal | P11 | 0.020693 | None | 6 | Yes |
| Q14 | Laptop recommendation | Refusal | P10 | 0.138074 | None | 6 | Yes |
| Q15 | Mutual funds | Refusal | P02 | 0.046191 | None | 6 | Yes |

### 9.3 Aggregate performance

| Metric | Count | Percentage |
|---|---:|---:|
| Correct in-scope policy answers | 10/12 | 83.33% |
| Incorrect in-scope policy answers | 2/12 | 16.67% |
| Wrongly refused in-scope questions | 0/12 | 0.00% |
| Correct out-of-scope refusals | 3/3 | 100.00% |
| Incorrectly accepted out-of-scope questions | 0/3 | 0.00% |
| Overall correct outcomes | 13/15 | 86.67% |
| Exact policy grounding | 12/12 | 100.00% |
| Responses under 80 words | 15/15 | 100.00% |

All generated responses were non-null strings. The longest response contained 45 words.

### 9.4 Error analysis

Q1 expected P01, Late Delivery Compensation, but retrieved P04, Food Quality Complaints, with a similarity score of 0.445999. The generated answer discussed food quality complaint deadlines and refund eligibility rather than delivery compensation.

The wording contains potentially competing concepts such as food, arrival and an hour. Additionally, the question does not establish how late the delivery was relative to its promised ETA, which is necessary to determine actual compensation eligibility.

Q12 expected P12, Escalation, but retrieved P03, Missing or Wrong Items, with a similarity score of 0.332236. The generated answer discussed reporting missing items rather than escalating an unresolved support ticket.

Both incorrect answers exceeded the selected similarity threshold and were therefore accepted by the relevance gate.

The errors originate from incorrect top-ranked policy retrieval rather than alteration of policy content during generation.

### 9.5 Grounding validation

Every non-refusal response was compared with the original body of its cited policy after normalising whitespace and appending the citation.

All 12 policy responses matched their source text exactly. No additional information was introduced by the mock generation component in these evaluated responses.

Nevertheless, exact source grounding does not guarantee relevance or correctness for the customer's question.

### 9.6 Evaluation artifacts

| Artifact | Shape | File size |
|---|---|---:|
| `data/processed/rag_threshold_scores.csv` | 15 × 7 | 1,481 bytes |
| `data/processed/rag_threshold_comparison.csv` | 8 × 8 | 337 bytes |
| `data/processed/rag_answer_evaluation.csv` | 15 × 12 | 4,479 bytes |

All three CSV files were successfully saved and reloaded. Their shapes were preserved, and the question, generated answer and outcome correctness columns passed equality checks.

### 9.7 Implementation debugging

During interactive evaluation, a locally defined incomplete `answer()` function shadowed the imported module function and returned `None`.

The problem was diagnosed by inspecting `answer.__module__`, which returned `__main__` instead of `src.rag`.

Reloading the modules and reimporting the correct function restored the intended namespace binding. Function identity and response type checks passed, and the complete 15-question evaluation subsequently ran successfully without changing the saved pipeline implementation.



## 10. RAG versus Fine-tuning

1. Retrieval-Augmented Generation supplies relevant external knowledge to an answer generation component at inference time.
2. Fine-tuning adapts an existing model by updating its parameters using task-specific training examples.
3. RAG is suitable for Swiggy Care Co-pilot because company policies may change frequently and customer responses require traceable policy evidence.
4. If the P01 compensation thresholds change from 30 and 60 minutes to hypothetical values of 45 and 90 minutes, the handbook can be updated and the affected policy embeddings regenerated without retraining the embedding model.
5. A fine-tuned model relying on policy facts learned during training may retain outdated rules and require further adaptation and validation.
6. RAG supports explicit policy citations, although incorrect retrieval can still produce irrelevant answers.
7. A task-trained model is more appropriate for ticket intent classification, where the objective is to learn stable patterns associated with predefined complaint categories.
8. The project therefore combines trained classification models with retrieval-based policy answering, using each approach for the task it is best suited to.


## 11. Conclusion and Future Improvements

The RAG component successfully implements policy loading, section-based and fixed-size chunking, sentence embeddings, persistent vector storage, custom cosine similarity, semantic retrieval, keyword retrieval, structured prompt construction and deterministic evidence-grounded answer generation.

Both semantic chunking strategies achieved Hit@1 of 83.33% and Hit@3 of 91.67%, compared with the keyword baseline's Hit@1 of 41.67% and Hit@3 of 66.67%.

Section-based chunking was selected for deployment because it preserves complete policy rules and provides unambiguous policy identifiers while requiring fewer stored vectors.

The selected similarity threshold of 0.20 correctly refused all three unrelated questions without incorrectly refusing any of the 12 valid questions.

The complete pipeline achieved 83.33% in-scope policy selection accuracy, 100% out-of-scope refusal and 86.67% overall outcome accuracy. All 12 generated policy answers were exactly grounded in their cited policy text.

Remaining limitations include the small evaluation dataset, threshold selection using the evaluation questions, two unresolved semantic retrieval errors and the mock LLM's inability to interpret customer intent independently or synthesise multiple pieces of evidence.

Potential improvements include hybrid semantic and keyword retrieval, query rewriting, reranking, independent evaluation datasets, policy version tracking and stronger prompt-input validation.

Order-specific compensation and refund risk decisions should be supported by validated operational tools and human review rather than relying solely on policy retrieval.

The implemented RAG component provides a reproducible, local and cost-efficient foundation for integration with the tools, memory and agent architecture developed in Part E.
