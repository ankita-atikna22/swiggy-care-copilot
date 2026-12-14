# Part C — Ticket Text Classification

**Project:** Swiggy Care Co-pilot  
**Date:** 14 December 2026  
**Selected classifier:** MiniLM + PyTorch MLP v1  
**Random state:** 42

## 1. Objective

The objective of Part C is to develop a natural language processing pipeline that automatically classifies customer support complaints into six categories.

Two approaches are implemented and compared:

- TF-IDF with Logistic Regression.
- Sentence embeddings with a PyTorch multilayer perceptron (MLP).

The selected classifier will be used by the AI agent in Part E and the `/triage` API endpoint in Part F.

## 2. Dataset Overview

The dataset is loaded from `data/raw/tickets.csv`.

| Property | Value |
|---|---:|
| Total tickets | 900 |
| Columns | 4 |
| Missing values | 0 |
| Duplicate complete rows | 0 |
| Unique original complaint texts | 673 |
| Unique cleaned complaint texts | 485 |
| Unique preprocessed complaint texts | 485 |

The dataset contains four columns: `ticket_id`, `order_id`, `ticket_text` and `category`.

### 2.1 Class Balance

| Category | Total | Training | Testing |
|---|---:|---:|---:|
| app_or_account | 150 | 120 | 30 |
| food_quality | 150 | 120 | 30 |
| late_delivery | 150 | 120 | 30 |
| payment_failure | 150 | 120 | 30 |
| refund_status | 150 | 120 | 30 |
| wrong_or_missing_item | 150 | 120 | 30 |
| **Total** | **900** | **720** | **180** |

The dataset is perfectly balanced across all six categories. Both classifiers use the same stratified 80/20 split with `random_state=42`.

## 3. Text Cleaning and Preprocessing

The `clean_text()` function performs the following operations in order:

1. Converts text to lowercase.
2. Removes web addresses.
3. Removes user mentions.
4. Removes order references and hashtags.
5. Removes punctuation and digits.
6. Tokenises the remaining text into words.

The `preprocess()` function additionally removes English stop words and applies Porter stemming.

Important negation words such as `not`, `no`, `never`, `nothing`, `cannot` and `without` are retained because they can change the meaning of a customer complaint.

### 3.1 Original and Cleaned Ticket Examples

| Ticket ID | Original text | Cleaned text |
|---|---|---|
| T0545 | I was promised a refund but nothing has come back to my account, very disappointed!!! | i was promised a refund but nothing has come back to my account very disappointed |
| T0161 | GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT | got paneer instead of chicken wrong item delivered this is urgent |
| T0439 | CARD WAS CHARGED AND THE APP SAYS PAYMENT PENDING, THIS IS URGENT | card was charged and the app says payment pending this is urgent |
| T0261 | incomplete order delivered, the raita is absent https://help.example.com/t/6474 | incomplete order delivered the raita is absent |
| T0033 | order delayed by almost an hour, nobody is updating me, thanks | order delayed by almost an hour nobody is updating me thanks |

### 3.2 Stemming versus Lemmatisation

| Original word | Porter stemming | Lemmatisation with appropriate POS |
|---|---|---|
| delivered | deliv | deliver |
| promised | promis | promise |
| charged | charg | charge |

Porter stemming was selected for the traditional machine learning pipeline because it is computationally inexpensive and groups related word forms into common features. Grammatically complete words are not essential for a TF-IDF-based routing classifier.

Sentence embeddings use lightly cleaned text without stop-word removal or stemming to preserve natural language context.

### 3.3 Preprocessing Statistics

| Metric | Value |
|---|---:|
| Original token count | 12,138 |
| Cleaned token count | 11,721 |
| Preprocessed token count | 6,370 |
| Overall token reduction | 47.52% |
| Cleaned vocabulary size | 247 |
| Preprocessed vocabulary size | 176 |
| Vocabulary reduction | 28.74% |

### 3.4 Validation

All 900 tickets were checked after cleaning.

- Invalid cleaned tokens: 0.
- Empty cleaned tickets: 0.
- Empty preprocessed tickets: 0.

The cleaning function successfully produced tokens containing only lowercase English letters across the complete dataset.

## 4. Bag of Words and TF-IDF

Bag of Words represents documents using token occurrence counts. TF-IDF assigns greater importance to terms that occur frequently in a particular document but less frequently across the corpus.

Both exploratory matrices were constructed using all 900 preprocessed tickets.

| Property | Bag of Words | TF-IDF |
|---|---:|---:|
| Vocabulary size | 176 | 176 |
| Matrix shape | (900, 176) | (900, 176) |
| Total cells | 158,400 | 158,400 |
| Non-zero cells | 6,329 | 6,329 |
| Zero cells | 152,071 | 152,071 |
| Sparsity | 96.00% | 96.00% |
| Representation | CSR sparse matrix | CSR sparse matrix |

The Bag-of-Words dense representation required approximately 1,237.50 KiB, whereas the sparse representation required 77.69 KiB, resulting in approximately 93.72% memory savings.

The full-corpus matrices are used for exploratory analysis only. The Logistic Regression classifier uses a separate TF-IDF vectoriser fitted exclusively on the training tickets.

## 5. Manual TF-IDF Calculation

The function `tfidf_manual(corpus, doc_index, term)` implements the following formulas:

```text
TF = Count of term in document / Total terms in document

IDF = ln(Total documents / Documents containing term)

TF-IDF = TF × IDF
```

### 5.1 Worked Example

Ticket ID: T0545

Original complaint:

"I was promised a refund but nothing has come back to my account, very disappointed!!!"

Preprocessed complaint:

```text
promis refund noth come account disappoint
```

Selected term: `refund`

| Quantity | Value |
|---|---:|
| Term occurrences | 1 |
| Total document terms | 6 |
| Total corpus documents | 900 |
| Documents containing refund | 129 |

Calculation:

```text
TF = 1 / 6
   = 0.166667

IDF = ln(900 / 129)
    = 1.942582

TF-IDF = 0.166667 × 1.942582
       = 0.323764
       = 0.3238 (four decimal places)
```

### 5.2 Five Highest-Scoring Terms

| Rank | Term | Manual TF-IDF |
|---:|---|---:|
| 1 | come | 0.597253 |
| 2 | noth | 0.597253 |
| 3 | promis | 0.468902 |
| 4 | account | 0.435457 |
| 5 | disappoint | 0.423286 |

The term `refund` receives a lower score because it appears in more documents across the corpus.

The manual implementation differs from scikit-learn's default TF-IDF implementation, which uses smoothed IDF and L2 normalisation. Therefore, their numerical values are not expected to be identical.

## 6. Classifier 1 — TF-IDF and Logistic Regression

### 6.1 Training Configuration

| Parameter | Value |
|---|---|
| Training tickets | 720 |
| Testing tickets | 180 |
| Random state | 42 |
| Stratification | Category |
| Feature extraction | TF-IDF |
| Training vocabulary size | 176 |
| Classifier | Logistic Regression |
| Maximum iterations | 1000 |
| Output classes | 6 |

A scikit-learn Pipeline combines preprocessing, TF-IDF vectorisation and Logistic Regression. The vectoriser is fitted only on the training data to prevent test vocabulary leakage.

### 6.2 Classification Report

| Category | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| app_or_account | 0.9062 | 0.9667 | 0.9355 | 30 |
| food_quality | 1.0000 | 0.9000 | 0.9474 | 30 |
| late_delivery | 0.9667 | 0.9667 | 0.9667 | 30 |
| payment_failure | 0.9375 | 1.0000 | 0.9677 | 30 |
| refund_status | 0.9310 | 0.9000 | 0.9153 | 30 |
| wrong_or_missing_item | 0.9333 | 0.9333 | 0.9333 | 30 |
| **Macro average** | **0.9458** | **0.9444** | **0.9443** | **180** |

| Overall metric | Value |
|---|---:|
| Training macro-F1 | 0.9764 |
| Testing macro-F1 | 0.9443 |
| Testing accuracy | 94.44% |
| Correct predictions | 170 |
| Incorrect predictions | 10 |

The required minimum test macro-F1 of 0.85 was exceeded.

### 6.3 Confusion Matrix

Rows represent actual categories and columns represent predicted categories.

Abbreviations:

- AA: app_or_account
- FQ: food_quality
- LD: late_delivery
- PF: payment_failure
- RS: refund_status
- WM: wrong_or_missing_item

| Actual / Predicted | AA | FQ | LD | PF | RS | WM |
|---|---:|---:|---:|---:|---:|---:|
| AA | 29 | 0 | 0 | 1 | 0 | 0 |
| FQ | 1 | 27 | 0 | 0 | 1 | 1 |
| LD | 1 | 0 | 29 | 0 | 0 | 0 |
| PF | 0 | 0 | 0 | 30 | 0 | 0 |
| RS | 1 | 0 | 0 | 1 | 27 | 1 |
| WM | 0 | 0 | 1 | 0 | 1 | 28 |

Every row sums to 30, matching the true test class counts.

### 6.4 Model Serialisation

The fitted pipeline was saved to:

`models/ticket_tfidf_v1.pkl`

File size: 13.21 KiB.

Reloaded predictions matched the original predictions, and the maximum probability difference was 0.0.

## 7. Sentence Embeddings

The pretrained `all-MiniLM-L6-v2` sentence transformer converts lightly cleaned complaints into dense numerical vectors.

The encoder is used as a frozen feature extractor and is not fine-tuned.

| Property | Value |
|---|---|
| Embedding model | all-MiniLM-L6-v2 |
| Device | CPU |
| Embedding dimensions | 384 |
| Complete embedding matrix | (900, 384) |
| Training matrix | (720, 384) |
| Testing matrix | (180, 384) |
| Data type | float32 |
| Normalisation | L2 |
| Encoding batch size | 32 |
| Zero cells | 0 |
| Sparsity | 0% |

The embeddings were saved to:

`data/processed/ticket_embeddings.npy`

The saved file was validated for shape, data type, finite values, unit-length normalisation and numerical consistency.

## 8. Classifier 2 — PyTorch MLP

### 8.1 Network Architecture

```text
384-dimensional sentence embedding
                ↓
Linear(384, 128)
                ↓
ReLU
                ↓
Dropout(p=0.2)
                ↓
Linear(128, 6)
                ↓
Six output logits
```

### 8.2 Trainable Parameters

| Parameter | Shape | Count |
|---|---|---:|
| First layer weights | (128, 384) | 49,152 |
| First layer bias | (128,) | 128 |
| Output layer weights | (6, 128) | 768 |
| Output layer bias | (6,) | 6 |
| **Total** | | **50,054** |

### 8.3 Training Configuration

| Parameter | Value |
|---|---|
| Framework | PyTorch |
| Loss function | CrossEntropyLoss |
| Optimiser | Adam |
| Learning rate | 0.001 |
| Epochs | 100 |
| Batch size | 720 (full batch) |
| Hidden neurons | 128 |
| Activation | ReLU |
| Regularisation | Dropout |
| Dropout probability | 0.2 |
| Random seed | 42 |

CrossEntropyLoss receives raw logits and integer class indices. Softmax is not applied before calculating training loss.

Dropout randomly disables 20% of hidden activations during training to reduce dependence on individual neurons and improve generalisation.

### 8.4 Training Loop

Each epoch follows the required five-step sequence:

```python
optimizer.zero_grad()
logits = model(X_tensor)
loss = criterion(logits, y_tensor)
loss.backward()
optimizer.step()
```

### 8.5 Training Loss

| Epoch | Loss |
|---:|---:|
| 10 | 1.690537 |
| 20 | 1.521089 |
| 30 | 1.297937 |
| 40 | 1.037738 |
| 50 | 0.780129 |
| 60 | 0.569939 |
| 70 | 0.417452 |
| 80 | 0.323775 |
| 90 | 0.258820 |
| 100 | 0.204957 |

The complete 100-epoch history is saved to:

`data/processed/ticket_mlp_training_history.csv`

### 8.6 Final Evaluation Loss

| Metric | Value |
|---|---:|
| Initial evaluation-mode training loss | 1.792639 |
| First-epoch training loss | 1.792561 |
| Last-epoch training loss | 0.204957 |
| Final evaluation-mode training loss | 0.196879 |
| Final testing loss | 0.191627 |

The substantial reduction in loss indicates that the network successfully learned patterns from the training embeddings. Similar final training and testing losses and macro-F1 scores suggest no obvious conventional overfitting gap, although repeated synthetic complaint templates limit the strength of this conclusion.

The final evaluation was performed using `model.eval()` and `torch.no_grad()`, with no gradient updates.

## 9. MLP Evaluation

### 9.1 Classification Report

| Category | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| app_or_account | 0.9091 | 1.0000 | 0.9524 | 30 |
| food_quality | 1.0000 | 0.9333 | 0.9655 | 30 |
| late_delivery | 0.9655 | 0.9333 | 0.9492 | 30 |
| payment_failure | 1.0000 | 1.0000 | 1.0000 | 30 |
| refund_status | 0.9333 | 0.9333 | 0.9333 | 30 |
| wrong_or_missing_item | 0.9667 | 0.9667 | 0.9667 | 30 |
| **Macro average** | **0.9624** | **0.9611** | **0.9612** | **180** |

| Overall metric | Value |
|---|---:|
| Training accuracy | 96.11% |
| Testing accuracy | 96.11% |
| Training macro-F1 | 0.9612 |
| Testing macro-F1 | 0.9612 |
| Correct test predictions | 173 |
| Incorrect test predictions | 7 |

### 9.2 Confusion Matrix

Rows represent actual categories and columns represent predicted categories.

| Actual / Predicted | AA | FQ | LD | PF | RS | WM |
|---|---:|---:|---:|---:|---:|---:|
| AA | 30 | 0 | 0 | 0 | 0 | 0 |
| FQ | 1 | 28 | 0 | 0 | 1 | 0 |
| LD | 1 | 0 | 28 | 0 | 1 | 0 |
| PF | 0 | 0 | 0 | 30 | 0 | 0 |
| RS | 1 | 0 | 0 | 0 | 28 | 1 |
| WM | 0 | 0 | 1 | 0 | 0 | 29 |

All six rows sum to 30.

### 9.3 Model Serialisation

The trained weights and configuration were saved to:

- `models/ticket_mlp_v1.pt`
- `models/ticket_mlp_v1_config.json`

The weights file occupies 197.96 KiB.

The reloaded model produced identical test predictions and a maximum logit difference of 0.0.

## 10. Classifier Comparison

| Category | TF-IDF + LR F1 | MiniLM + MLP F1 | MLP improvement |
|---|---:|---:|---:|
| app_or_account | 0.9355 | 0.9524 | +0.0169 |
| food_quality | 0.9474 | 0.9655 | +0.0181 |
| late_delivery | 0.9667 | 0.9492 | -0.0175 |
| payment_failure | 0.9677 | 1.0000 | +0.0323 |
| refund_status | 0.9153 | 0.9333 | +0.0181 |
| wrong_or_missing_item | 0.9333 | 0.9667 | +0.0333 |
| **Macro-F1** | **0.9443** | **0.9612** | **+0.0169** |

Differences are calculated from unrounded scores.

The MLP outperformed Logistic Regression in five of the six categories and improved overall macro-F1 by approximately 1.69 percentage points.

The number of incorrect predictions decreased from 10 to 7, representing a 30% reduction in errors.

### 10.1 Prediction Overlap

| Prediction outcome | Tickets |
|---|---:|
| Both classifiers correct | 168 |
| Only Logistic Regression correct | 2 |
| Only MLP correct | 5 |
| Both classifiers incorrect | 5 |
| Total | 180 |

## 11. Unseen-Template Evaluation

An additional diagnostic was performed to investigate repeated complaint templates.

A test ticket was classified as previously seen when its preprocessed text exactly matched a preprocessed training ticket.

| Test subset | Count | Percentage |
|---|---:|---:|
| Previously seen | 105 | 58.33% |
| Unseen | 75 | 41.67% |

### 11.1 Subset Performance

| Metric | TF-IDF + LR | MiniLM + MLP |
|---|---:|---:|
| Seen accuracy | 100.00% | 100.00% |
| Seen macro-F1 | 1.0000 | 1.0000 |
| Unseen accuracy | 86.67% | 90.67% |
| Unseen macro-F1 | 0.8628 | 0.9030 |
| Seen-unseen macro-F1 gap | 13.72 pp | 9.70 pp |

The MLP improved unseen-template macro-F1 by 4.02 percentage points and demonstrated a smaller performance gap.

However, unseen preprocessed texts may still contain variations of familiar synthetic templates. This diagnostic is not equivalent to an independent real-world evaluation.

## 12. Detailed Error Analysis

All seven MLP errors occurred on unseen preprocessed templates. Each complaint contains competing customer intentions.

### Error 1 — T0661

**Ticket text:** food quality was terrible, soggy and undercooked, also unable to update my delivery address in the application, kindly resolve

- Actual: food_quality
- MLP prediction: app_or_account
- Logistic Regression prediction: food_quality
- MLP confidence: 0.3253
- Incorrect classifier: MLP

**Likely cause:** The secondary complaint about updating the delivery address may have distracted the model from the food quality complaint.

### Error 2 — T0010

**Ticket text:** My order is very late, it was supposed to arrive 54 minutes ago, also where is my refund!!! https://help.example.com/t/4665

- Actual: late_delivery
- MLP prediction: refund_status
- Logistic Regression prediction: late_delivery
- MLP confidence: 0.5644
- Incorrect classifier: MLP

**Likely cause:** The explicit refund question may have outweighed the delivery-delay intent. Removal of numerical information during cleaning may also have reduced the specificity of the delay complaint.

### Error 3 — T0596

**Ticket text:** Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!!

- Actual: refund_status
- MLP prediction: wrong_or_missing_item
- Logistic Regression prediction: wrong_or_missing_item
- MLP confidence: 0.6232
- Incorrect classifiers: Both

**Likely cause:** The explicit phrases "wrong item" and "forgot the extra side" may have provided stronger category signals than the indirect description of an outstanding refund.

### Error 4 — T0514

**Ticket text:** cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice

- Actual: refund_status
- MLP prediction: app_or_account
- Logistic Regression prediction: app_or_account
- MLP confidence: 0.4448
- Incorrect classifiers: Both

**Likely cause:** The application crash and cart-related vocabulary may have dominated the indirect refund complaint.

### Error 5 — T0177

**Ticket text:** MY COLD COFFEE WAS NOT IN THE PACKAGE AT ALL, ALSO THE DELIVERY PARTNER IS TAKING FOREVER AND THE TRACKER IS STUCK order #ORD000288 @support #worstservice

- Actual: wrong_or_missing_item
- MLP prediction: late_delivery
- Logistic Regression prediction: late_delivery
- MLP confidence: 0.4947
- Incorrect classifiers: Both

**Likely cause:** The delivery partner and tracking complaint introduces a competing delivery-delay intent.

### Error 6 — T0646

**Ticket text:** The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!!

- Actual: food_quality
- MLP prediction: refund_status
- Logistic Regression prediction: refund_status
- MLP confidence: 0.4418
- Incorrect classifiers: Both

**Likely cause:** The detailed refund-related complaint may have outweighed the initial food quality issue.

### Error 7 — T0091

**Ticket text:** the delivery partner is taking forever and the tracker is stuck, also the promo code field does not load and the screen goes blank

- Actual: late_delivery
- MLP prediction: app_or_account
- Logistic Regression prediction: app_or_account
- MLP confidence: 0.5091
- Incorrect classifiers: Both

**Likely cause:** The promo code, loading failure and blank screen introduce a strong competing application-related intent.

### 12.1 Error Analysis Findings

The recurring error pattern is intent ambiguity. Both classifiers sometimes identify a valid secondary complaint instead of the dataset's labelled primary complaint.

The current architecture is single-label classification and cannot return multiple independent complaint categories.

The explanations above are hypotheses based on the complaint content, not experimentally established explanations of internal model behaviour.

Future improvements could include multi-label classification, intent segmentation and clarification questions.

## 13. Inference Latency

Warm inference latency was measured using the same 100 test complaints, processed individually on the development machine.

Both classifiers were loaded and warmed up before timing. Python's `time.perf_counter()` was used inside a benchmarking function to avoid manual terminal-entry delays.

| Classifier | Average latency per ticket |
|---|---:|
| TF-IDF + Logistic Regression | 0.5463 ms |
| MiniLM + MLP | 6.0077 ms |
| Latency ratio | 11.00x |

The MLP requires approximately 5.46 additional milliseconds per complaint.

The benchmark includes preprocessing, feature extraction, classification and confidence calculation. Initial model loading, network requests and HTTP overhead are excluded.

These are local warm-inference measurements, not production throughput or API latency guarantees.

## 14. Final Routing Model Selection

The MiniLM + PyTorch MLP classifier was selected for Parts E and F.

The decision is based on:

- Higher overall test macro-F1 of 0.9612.
- Higher unseen-template macro-F1 of 0.9030.
- Fewer incorrect predictions.
- Acceptable local warm inference latency of approximately 6 ms.
- Potential reuse of the pretrained embedding model in the RAG system.

The TF-IDF classifier is retained as a baseline and potential lightweight alternative.

Model selection used the held-out test results for comparison. Consequently, these results should not be treated as an independent post-selection performance estimate.

### 14.1 Public Classification Interface

The selected classifier is exposed through:

```python
def classify_ticket(text: str) -> tuple[str, float]:
    return predict_ticket_mlp(text)
```

The function returns the predicted category and its softmax confidence.

### 14.2 Required Acceptance Example

```python
classify_ticket("my order has not arrived and it is late")
```

Actual output:

```text
('late_delivery', 0.8583999276161194)
```

The required late_delivery classification was successfully achieved.

### 14.3 Functional Tests

| Complaint | Predicted category | Confidence |
|---|---|---:|
| My food arrived cold and tasted awful | food_quality | 0.8867 |
| I paid through UPI but my order was not confirmed | payment_failure | 0.6546 |
| The restaurant forgot to send my raita | wrong_or_missing_item | 0.5786 |
| My refund has still not reached my bank account | refund_status | 0.9453 |
| The app keeps crashing whenever I open it | app_or_account | 0.9522 |
| I have been waiting for my food for an hour | late_delivery | 0.9298 |

All six functional examples were classified correctly.

Empty strings, whitespace-only strings and punctuation-only strings were rejected with ValueError. Non-string inputs were rejected with TypeError.

### 14.4 Software Engineering Improvements

Reusable functions were implemented in `src/text.py` for preprocessing, training, evaluation, embedding generation, model loading and prediction.

Lazy loading and caching allow the embedding model and trained MLP to be reused within a Python process.

A one-epoch training smoke test reproduced the original first-epoch loss of 1.7925606966018677.

The reusable model loader reproduced the original test logits exactly.

## 15. Limitations and Responsible AI

The following limitations should be considered before real-world deployment:

- The dataset is synthetic and contains repeated complaint templates.
- Balanced training classes may not reflect real customer complaint distributions.
- The single-label architecture cannot fully represent multi-intent complaints.
- English-only cleaning removes non-English characters, digits and potentially useful contextual information.
- Softmax confidence is not a calibrated guarantee of prediction correctness.
- Model selection used test results rather than an independent validation set.
- Local inference latency does not represent complete production API performance.

Ticket classification should be treated as a routing recommendation rather than an unquestionable decision.

The classifier does not determine refund eligibility, establish fraudulent behaviour or authorise financial transactions.

Ambiguous complaints and consequential decisions should be handled through clarification, policy-based reasoning or human escalation.

## 16. Implementation Artifacts

| File | Purpose | Size |
|---|---|---:|
| src/text.py | Reusable NLP functions | 8.85 KiB |
| models/ticket_tfidf_v1.pkl | Logistic Regression pipeline | 13.21 KiB |
| models/ticket_mlp_v1.pt | Trained MLP weights | 197.96 KiB |
| models/ticket_mlp_v1_config.json | Model configuration | 0.54 KiB |
| data/processed/ticket_embeddings.npy | Saved sentence embeddings | 1350.12 KiB |
| data/processed/ticket_mlp_training_history.csv | Training history | 2.15 KiB |

All six implementation artifacts were verified to exist and contain data.

## 17. Conclusion

Part C successfully implemented two ticket classification approaches using traditional machine learning and deep learning.

The Logistic Regression baseline exceeded the required macro-F1 threshold, achieving 0.9443. The MiniLM + MLP classifier achieved a higher macro-F1 of 0.9612 and stronger unseen-template performance.

The selected MLP classifier provides a reusable ticket-routing interface for subsequent integration with policy retrieval, agent tools, conversation memory and the FastAPI application.
