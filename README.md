# Swiggy Care Co-pilot

## Overview

An intelligent AI-powered customer support system for a food delivery platform.

## Project Objectives

- Data preparation and feature engineering
- Customer segmentation
- Refund-risk prediction
- NLP-based support ticket classification
- Retrieval-Augmented Generation (RAG)
- Tool-using AI agent with conversational memory
- FastAPI-based model serving

## Versions used

The project was developed and tested on macOS using Apple Silicon (arm64), Visual Studio Code and a dedicated Python virtual environment.

| Software or library | Version |
|---|---|
| Python | 3.11.9 |
| Git | 2.54.0 |
| NumPy | 2.4.6 |
| Pandas | 3.1.2 |
| SciPy | 1.17.1 |
| Scikit-learn | 1.9.1 |
| XGBoost | 3.2.0 |
| PyTorch | 2.15.0 |
| Seaborn | 0.13.2 |
| Sentence Transformers | 6.3.0 |
| Transformers | 5.27.1 |
| FastAPI | 0.168.3 |
| Pydantic | 2.14.4 |
| Uvicorn | 0.58.0 |
| HTTPX | 0.29.0 |

The pretrained sentence embedding model is `all-MiniLM-L6-v2`, producing 384-dimensional embeddings.

The complete list of pinned Python dependencies is provided in `requirements.txt`.

Git and GitHub are used for source code version control, documentation and artifact management.

## Project Status

Implementation of Parts A–F is complete, including data analysis, feature engineering, machine learning, NLP classification, retrieval-augmented generation, customer support agent development, FastAPI integration and Responsible AI documentation.

The project has undergone component-level evaluation, integrated agent testing, API validation and separate virtual environment inference verification.

This project is an educational prototype developed using synthetic data and is not intended for production deployment.

## Disclaimer

This is an educational capstone project using synthetic data. It is not affiliated with Swiggy and does not represent its actual customer data or operational policies.

## Runtime Configuration

On Apple Silicon macOS, combined XGBoost and PyTorch execution may encounter native runtime compatibility issues.

Before starting Python or the API server, activate the virtual environment and configure the following environment variables:

```bash
source .venv/bin/activate

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
```

These settings must be applied before importing the computational libraries.

This configuration was validated through independent inference, combined execution, reversed import order and repeated stability testing.

See `docs/agent_report.md` for diagnostic findings and evaluation results.

## Setup

### Prerequisites

- Git
- Python 3.11 (developed and tested using Python 3.11.9)
- pip
- Internet access for initial dependency installation and embedding model download

The project was developed and tested on macOS with Apple Silicon (arm64). Compatibility with other operating systems and architectures has not been independently verified.

On macOS, XGBoost may require the OpenMP runtime. If necessary, install it using Homebrew:

```bash
brew install libomp
```

### 1. Clone the repository

```bash
git clone https://github.com/ankita-atikna22/swiggy-care-copilot.git
cd swiggy-care-copilot
```

### 2. Create and activate a virtual environment

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

Confirm the Python version:

```bash
python --version
```

### 3. Install project dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

The requirements file contains pinned third-party package versions to support reproducibility.

### 4. Configure the runtime

Before starting Python or the API server, configure the native library thread limits:

```bash
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
```

These settings were used to address native runtime stability issues observed when combining XGBoost and PyTorch during development.

Apply these settings in each new terminal session used to execute the project.

### 5. Start the FastAPI server

Run the following command from the repository root:

```bash
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

The API is available locally at:

- Base URL: http://127.0.0.1:8000
- Swagger documentation: http://127.0.0.1:8000/docs
- Health endpoint: http://127.0.0.1:8000/health

### 6. Verify API availability

Open a separate terminal and run:

```bash
curl http://127.0.0.1:8000/health
```

Expected response:

```json
{
  "status": "ok",
  "model_version": "v2"
}
```

The health endpoint is a basic liveness check and does not independently verify the readiness of every model.

### 7. Test the API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Check API availability and risk model version |
| POST | `/predict-risk` | Predict refund request probability |
| POST | `/triage` | Classify customer support tickets |
| POST | `/ask` | Generate policy-grounded customer support responses with session memory |

Example ticket classification request:

```bash
curl -X POST http://127.0.0.1:8000/triage \
  -H "Content-Type: application/json" \
  -d '{"text":"My order arrived very late."}'
```

Example customer support request:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"message":"What is the refund timeline for UPI?","session_id":"demo-session-001"}'
```

Complete request and response examples, including refund risk prediction payloads, invalid input cases and measured response times, are available in `docs/api_log.md`.

### Runtime notes

- Execute project commands from the repository root.
- Saved model artifacts and processed datasets support inference without retraining.
- The sentence-transformers model `all-MiniLM-L6-v2` may require an internet connection during its initial download.
- The customer support agent uses a deterministic mock LLM. No paid LLM API or API key is required.
- Conversation memory is maintained in the running API process and is not persisted after a server restart.
- The API is intended for local educational demonstration, not public production deployment.

### Stop the API server
Press `Ctrl+C` in the terminal running Uvicorn.

## How to reproduce

The project supports two reproduction workflows:

1. Inference using the committed datasets, trained models and policy embeddings, as described in the Setup section.
2. Regeneration of datasets, engineered features, trained models and evaluation evidence using the following ordered workflow.

Run all commands from the repository root with the Python 3.11 virtual environment activated and the pinned dependencies installed.

Full regeneration should preferably be performed in a separate repository clone because training and evaluation commands may overwrite existing artifacts and reports.

### Runtime configuration

```bash
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
```

These environment variables must be configured before importing computational libraries.

### Part A — Generate synthetic datasets

```bash
python src/generate_data.py
```

The supplied generator uses the fixed random seed 2604 and creates:

- `data/raw/orders.csv`
- `data/raw/tickets.csv`
- `data/raw/policies.md`

Expected dataset sizes:

- Orders: 4,080 rows, including 80 exact duplicate rows.
- Tickets: 900 rows across six categories.
- Policy handbook: 12 policy sections.

The raw datasets must not be edited manually.

### Part A — Data audit, cleaning and feature engineering

Start Python:

```bash
python
```

Import the required functions:

```python
from src.data import (
    read_orders,
    audit_orders,
    save_audit_report,
    save_eda_report,
    clean_orders,
    save_cleaning_report
)

from src.features import (
    build_features,
    save_feature_report
)
```

Load the raw orders and generate the initial reports:

```python
orders = read_orders("data/raw/orders.csv")

audit = audit_orders(orders)

save_audit_report(
    audit,
    "docs/data_audit.md"
)

save_eda_report(
    orders,
    "docs/eda_findings.md"
)
```

Clean and validate the orders:

```python
clean_df = clean_orders(orders)

assert len(clean_df) == 4000
assert clean_df.isna().sum().sum() == 0
assert clean_df["order_id"].is_unique

clean_df.to_csv(
    "data/processed/orders_clean.csv",
    index=False
)

save_cleaning_report(
    orders,
    clean_df,
    "docs/data_audit.md"
)
```

Generate and validate the engineered features:

```python
features_df = build_features(clean_df)

assert features_df.shape == (4000, 44)
assert features_df.isna().sum().sum() == 0
assert features_df.columns.is_unique

features_df.to_csv(
    "data/processed/orders_features.csv",
    index=False
)

save_feature_report(
    features_df,
    "docs/data_audit.md"
)
```

Exit Python:

```python
exit()
```

Expected outputs:

| Artifact | Expected result |
|---|---|
| orders_clean.csv | 4,000 rows and 22 columns |
| orders_features.csv | 4,000 rows and 44 columns |
| data_audit.md | Audit, cleaning and feature engineering results |
| eda_findings.md | Exploratory data analysis results |

The initial audit report must be generated before the cleaning and feature reports because the latter append their results to the existing audit report.

### Part B — Customer segmentation

```bash
python -m src.segments
```

Expected outputs:

- `data/processed/customer_segments.csv`
- `data/processed/orders_model.csv`
- `models/segmenter.pkl`
- Customer segmentation results in `docs/modelling_report.md`

The selected K-Means configuration uses three customer segments:

- New & Occasional
- Loyal Regulars
- Premium Spenders

### Part B — Refund risk model training

```bash
python -m src.train
```

This workflow performs train-test splitting, baseline model comparison, cross-validation, hyperparameter tuning, regularisation experiments, threshold optimisation, feature importance analysis and fairness evaluation.

The selected champion is the tuned XGBoost v2 model with a refund risk threshold of 0.20.

The workflow saves trained model artifacts and classification evaluation results.

Customer segmentation must be executed before refund risk training because the training dataset includes the customer segment feature.

Regenerating models under different software versions or hardware configurations may produce numerical differences. The committed artifacts are the reference models used for the reported evaluation results.

### Part B — Batch and real-time inference

Start Python:

```bash
python
```

Generate refund risk predictions for the complete cleaned dataset:

```python
import pandas as pd
import numpy as np

from src.predict import predict_one, predict_batch

predictions = predict_batch(
    "data/processed/orders_clean.csv",
    "data/processed/refund_risk_predictions.csv"
)

assert predictions.shape == (4000, 3)

print(predictions.head())
```

Verify consistency between batch and real-time inference using 20 orders:

```python
orders = pd.read_csv(
    "data/processed/orders_clean.csv"
)

sample = orders.head(20).copy()

sample.to_csv(
    "data/processed/batch_sample.csv",
    index=False
)

batch_results = predict_batch(
    "data/processed/batch_sample.csv",
    "data/processed/batch_sample_predictions.csv"
)

single_probabilities = [
    predict_one(
        row.drop("refund_requested").to_dict()
    )
    for _, row in sample.iterrows()
]

assert np.allclose(
    single_probabilities,
    batch_results["risk_probability"].to_numpy(),
    atol=1e-9,
    rtol=0
)
```

Verify consistency after saving and reloading the CSV:

```python
saved_predictions = pd.read_csv(
    "data/processed/batch_sample_predictions.csv"
)

assert np.allclose(
    single_probabilities,
    saved_predictions["risk_probability"].to_numpy(),
    atol=1e-6,
    rtol=0
)
```

Exit Python:

```python
exit()
```

Generated artifacts:

- `data/processed/refund_risk_predictions.csv`
- `data/processed/batch_sample.csv`
- `data/processed/batch_sample_predictions.csv`

The original batch and real-time inference benchmark results are preserved in `data/processed/inference_timing.csv` and `docs/api_log.md`.

Execution times depend on hardware, system load, model loading and runtime configuration.

### Part C — Ticket text classification

Start Python:

```bash
python
```

Import the required libraries and functions:

```python
import json
import numpy as np
import pandas as pd
import torch

from src.text import (
    split_tickets,
    train_tfidf_classifier,
    save_tfidf_classifier,
    evaluate_ticket_predictions,
    encode_tickets,
    train_ticket_mlp,
    MLP_MODEL_PATH,
    MLP_CONFIG_PATH
)
```

Load the synthetic support tickets and create the stratified train-test split:

```python
tickets = pd.read_csv(
    "data/raw/tickets.csv"
)

X_train, X_test, y_train, y_test = split_tickets(
    tickets
)

assert len(X_train) == 720
assert len(X_test) == 180

labels = sorted(tickets["category"].unique())
```

#### Train and evaluate the TF-IDF classifier

```python
tfidf_model = train_tfidf_classifier(
    X_train,
    y_train
)

tfidf_predictions = tfidf_model.predict(X_test)

tfidf_results = evaluate_ticket_predictions(
    y_test,
    tfidf_predictions,
    labels
)

print(tfidf_results["macro_f1"])
print(tfidf_results["classification_report"])
print(tfidf_results["confusion_matrix"])

save_tfidf_classifier(tfidf_model)
```

#### Generate sentence embeddings

```python
ticket_embeddings = encode_tickets(
    tickets["ticket_text"],
    show_progress=True
)

assert ticket_embeddings.shape == (900, 384)

np.save(
    "data/processed/ticket_embeddings.npy",
    ticket_embeddings,
    allow_pickle=False
)
```

Select the embeddings corresponding to the original stratified split:

```python
X_train_embeddings = ticket_embeddings[
    X_train.index.to_numpy()
]

X_test_embeddings = ticket_embeddings[
    X_test.index.to_numpy()
]

assert X_train_embeddings.shape == (720, 384)
assert X_test_embeddings.shape == (180, 384)
```

#### Train the PyTorch MLP classifier

```python
mlp_model, label_encoder, history = train_ticket_mlp(
    X_train_embeddings,
    y_train
)
```

Evaluate the trained MLP:

```python
with torch.no_grad():
    logits = mlp_model(
        torch.tensor(
            X_test_embeddings,
            dtype=torch.float32
        )
    )

    predicted_indices = logits.argmax(
        dim=1
    ).cpu().numpy()

mlp_predictions = label_encoder.inverse_transform(
    predicted_indices
)

mlp_results = evaluate_ticket_predictions(
    y_test,
    mlp_predictions,
    labels
)

print(mlp_results["macro_f1"])
print(mlp_results["classification_report"])
print(mlp_results["confusion_matrix"])
```

#### Save the trained model and configuration

```python
torch.save(
    mlp_model.state_dict(),
    MLP_MODEL_PATH
)

config = {
    "model_version": "v1",
    "embedding_model": "all-MiniLM-L6-v2",
    "input_dim": 384,
    "hidden_dim": 128,
    "output_dim": 6,
    "activation": "relu",
    "dropout": 0.2,
    "normalize_embeddings": True,
    "preprocessing": "clean_text",
    "classes": label_encoder.classes_.tolist(),
    "optimizer": "Adam",
    "learning_rate": 0.001,
    "epochs": 100,
    "batch_size": len(X_train),
    "random_state": 42
}

MLP_CONFIG_PATH.write_text(
    json.dumps(config, indent=4),
    encoding="utf-8"
)

history.to_csv(
    "data/processed/ticket_mlp_training_history.csv",
    index=False
)
```

Exit Python:

```python
exit()
```

Generated artifacts:

- `models/ticket_tfidf_v1.pkl`
- `models/ticket_mlp_v1.pt`
- `models/ticket_mlp_v1_config.json`
- `data/processed/ticket_embeddings.npy`
- `data/processed/ticket_mlp_training_history.csv`

The original reference evaluation results are:

| Classifier | Test macro-F1 |
|---|---:|
| TF-IDF Logistic Regression | 0.9443 |
| Sentence embeddings + PyTorch MLP | 0.9612 |

The MLP is the selected classifier used by the ticket triage endpoint.

Detailed preprocessing experiments, classification reports, confusion matrices, error analysis, template-overlap analysis and inference latency comparisons are preserved in `docs/text_report.md`.

Numerical differences may occur when regenerating embeddings or retraining models under different hardware or software configurations.

### Part D — Policy vector store generation

Start Python from the repository root:

```bash
python
```

Generate the policy chunks and semantic embeddings:

```python
from src.rag import (
    load_policies,
    chunk_by_section,
    embed_chunks,
    save_vector_store,
    load_vector_store,
    retrieve
)

policy_text = load_policies()

chunks = chunk_by_section(policy_text)

embeddings = embed_chunks(chunks)

assert len(chunks) == 12
assert embeddings.shape == (12, 384)

save_vector_store(chunks, embeddings)

store = load_vector_store()
```

Verify semantic retrieval:

```python
results = retrieve(
    "What is the refund timeline for UPI?",
    k=3,
    store=store
)

print(results)
```

The expected highest-ranked policy is P02 — Refund Timelines.

Exit Python:

```python
exit()
```

Generated artifacts:

- `data/processed/policy_chunks.json`
- `data/processed/policy_embeddings.npy`

The selected vector store uses section-based chunking and normalised 384-dimensional embeddings from `all-MiniLM-L6-v2`.

The retrieval threshold is 0.20 and the default retrieval count is three chunks.

The retrieval experiments, fixed-size chunking comparison, keyword baseline, threshold selection and end-to-end answer evaluation are documented in `docs/rag_report.md`, with supporting evaluation tables under `data/processed/`.

### Part E — Customer support agent evaluation

After generating the trained refund risk models, ticket classification model and policy vector store, execute:

```bash
python -m src.agent_evaluation
```

This runs the selected agent evaluation scenarios and updates the generated evaluation evidence in `docs/agent_report.md`.

Generated artifacts:

- `data/processed/agent_single_evaluation.csv`
- `data/processed/agent_single_transcript.json`
- `data/processed/agent_conversation_evaluation.csv`
- `data/processed/agent_conversation_transcript.json`
- `data/processed/agent_citation_evaluation.csv`

The evaluation covers policy-grounded responses, order lookup, compensation calculation, tool execution traces, conversation memory, citation accuracy and context-window management.

The agent uses the deterministic mock LLM and does not require an external language model API.

### Part F — API execution and evaluation

Start the API server:

```bash
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

In a separate terminal, verify the API health:

```bash
curl http://127.0.0.1:8000/health
```

Expected response:

```json
{
    "status": "ok",
    "model_version": "v2"
}
```

The API exposes four endpoints:

| Method | Endpoint | Purpose |
|---|---|---|
| GET | /health | Service status and model version |
| POST | /predict-risk | Refund request risk prediction |
| POST | /triage | Support ticket classification |
| POST | /ask | Customer support agent with session memory |

The documented HTTP requests in `docs/api_log.md` can be replayed against the running local API to verify functional behaviour and invalid-input handling.

To regenerate the API report from the committed evaluation evidence, run:

```bash
python -m src.api_evaluation
```

This command reconstructs the generated report sections using the saved CSV and JSON evaluation artifacts. It does not independently execute new HTTP requests or measure new response times.

The original HTTP evaluations were performed interactively using HTTPX, and the actual responses and measured latencies are preserved in the committed evaluation evidence.

### Reproduction scope and limitations

The repository includes the original generated datasets, trained model artifacts, policy embeddings, evaluation evidence and Markdown reports.

Core data preparation, model training, vector store generation and agent evaluation can be reproduced through the documented functions and module entry points.

Some detailed NLP, retrieval, inference benchmarking and API experiments were conducted interactively. Their original results are preserved in the corresponding reports and evaluation files, but a single automated command that regenerates every experimental artifact has not been implemented.

The complete inference application has been successfully verified in a separate Python virtual environment. Full training and experimental regeneration from an empty repository has not been independently tested.

## Clean-environment reproducibility verification

On 19 December 2026, the project was independently tested in a separate Python virtual environment (`.venv-verify`) on the same macOS Apple Silicon development machine.

### Verification configuration

- Python version: 3.11.9
- Architecture: arm64
- Dependencies: pinned versions from `requirements.txt`
- Dependency consistency: no broken requirements found
- Runtime thread limits: `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`
- Original API port: 8000
- Independent verification API port: 8001

The existing working environment was preserved. Saved model artifacts, processed datasets and policy embeddings were reused without retraining.

### Inference reproducibility results

| Verification item | Original result | Fresh environment result | Status |
|---|---|---|---|
| Refund risk probability for ORD001627 | 0.23236770927906036 | 0.23236770927906036 | Passed |
| Refund risk threshold | 0.20 | 0.20 | Passed |
| Refund risk flag | True | True | Passed |
| Ticket classification | late_delivery | late_delivery | Passed |
| Classification confidence | 0.873685896396637 | 0.873685896396637 | Passed |
| UPI refund policy retrieval | P02 | P02 | Passed |
| Delay for ORD000266 | 104 minutes | 104 minutes | Passed |
| Policy-based compensation | INR 100 | INR 100 | Passed |
| Refund risk for ORD000266 | 0.7403106689453125 | 0.7403106689453125 | Passed |
| Conversation memory | Previous order recalled | Previous order recalled | Passed |

The observed absolute differences in the selected refund risk probability and classification confidence were both zero.

### Semantic retrieval verification

For the question "What is the refund timeline for UPI?", the fresh environment returned:

| Rank | Policy | Cosine similarity |
|---|---|---:|
| 1 | P02 — Refund Timelines | 0.594174 |
| 2 | P12 — Escalation | 0.393661 |
| 3 | P05 — Failed Payments | 0.355541 |

The correct policy was ranked first and exceeded the configured retrieval threshold of 0.20.

### Independent API verification

| Test | Expected HTTP status | Observed HTTP status | Result |
|---|---:|---:|---|
| GET /health | 200 | 200 | Passed |
| POST /predict-risk | 200 | 200 | Passed |
| POST /triage | 200 | 200 | Passed |
| POST /ask — policy question | 200 | 200 | Passed |
| POST /ask — order-specific question | 200 | 200 | Passed |
| POST /ask — session memory | 200 | 200 | Passed |
| POST /triage — empty text | 422 | 422 | Passed |
| GET /health — recovery after invalid input | 200 | 200 | Passed |

All eight selected HTTP checks passed. The independent API reproduced the selected model predictions, policy-grounded responses and conversation memory behaviour.

The agent also preserved policy-based compensation eligibility for a high-refund-risk order, demonstrating that the risk flag did not override the applicable compensation policy.

### Reproducibility limitations

- Verification was performed on the same physical computer using a separate Python environment.
- Existing saved datasets, model artifacts and policy embeddings were reused.
- The pretrained sentence embedding model may have been loaded from the existing Hugging Face cache.
- A completely fresh embedding model download was not independently verified.
- Full model training reproducibility and cross-platform compatibility were not tested.
- The selected functional checks do not establish production reliability, scalability or generalisation to real customer data.

The verification supports local inference and API reproducibility under the documented development configuration.

## Repository layout

```text
swiggy-care-copilot/
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── raw/
│   │   ├── orders.csv
│   │   ├── tickets.csv
│   │   └── policies.md
│   └── processed/
├── src/
│   ├── generate_data.py
│   ├── data.py
│   ├── features.py
│   ├── segments.py
│   ├── train.py
│   ├── predict.py
│   ├── text.py
│   ├── rag.py
│   ├── llm.py
│   ├── tools.py
│   ├── memory.py
│   ├── agent.py
│   ├── schemas.py
│   ├── agent_evaluation.py
│   └── api_evaluation.py
├── models/
│   ├── model_registry.md
│   ├── model_v1.pkl
│   ├── model_v2.pkl
│   ├── segmenter.pkl
│   ├── ticket_tfidf_v1.pkl
│   ├── ticket_mlp_v1.pt
│   └── ticket_mlp_v1_config.json
├── prompts/
│   └── system_prompt.md
├── notebooks/
│   └── .gitkeep
└── docs/
    ├── data_audit.md
    ├── eda_findings.md
    ├── modelling_report.md
    ├── text_report.md
    ├── rag_report.md
    ├── agent_report.md
    └── api_log.md
```

The processed data directory contains cleaned datasets, engineered features, customer segments, saved embeddings, predictions, evaluation results, conversation transcripts and API testing evidence.

### Implementation and documentation guide

| Part | Component | Primary documentation |
|---|---|---|
| A | Data audit, cleaning, EDA and feature engineering | `docs/data_audit.md`, `docs/eda_findings.md` |
| B | Customer segmentation, refund risk prediction and inference | `docs/modelling_report.md`, `models/model_registry.md` |
| C | NLP and customer support ticket classification | `docs/text_report.md` |
| D | Policy retrieval and retrieval-augmented generation | `docs/rag_report.md` |
| E | Customer support agent, tools and conversation memory | `docs/agent_report.md` |
| F | FastAPI, inference benchmarking and Responsible AI | `docs/api_log.md`, `README.md` |

The implementation is organised into reusable Python modules. The notebooks directory is reserved for optional exploratory work and is not required for API execution.

Saved evaluation evidence is included to support inspection of the reported results without requiring the evaluator to retrain models or regenerate datasets.


## Part E — Customer Support Agent

The customer support agent combines deterministic routing, four business tools, neural ticket classification, policy retrieval and three-layer conversation memory.

### Capabilities

- Order lookup and policy-based delay compensation
- Refund request risk prediction for internal review
- Policy-grounded customer support responses
- Conversation buffer, key-value memory and semantic vector recall
- Approximate 150-token conversation history management
- Structured execution traces and invalid-input handling

### Evaluation Results

| Metric | Result |
|---|---:|
| Routing tests | 15/15 |
| Mandatory single-message tests | 8/8 |
| Mandatory conversation citations | 11/11 |
| Maximum observed post-turn history tokens | 149/150 |
| Mandatory conversation turns | 12 |
| Longest evaluated response | 45 words |

These results apply to the selected synthetic evaluation scenarios.

### Reproduce Agent Evaluation

From the project root, with the Python 3.11 virtual environment activated:

```bash
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

python -m src.agent_evaluation
```

The evaluation generates CSV summaries and JSON transcripts under `data/processed/` and updates the generated evidence section of `docs/agent_report.md`.

The agent uses a deterministic mock LLM and does not require a paid language model API. Refund risk predictions do not establish fraud and must not override policy-based customer entitlements.

## Results summary

All results below were obtained using synthetic datasets and controlled local evaluation scenarios.

### Part B — Refund request risk prediction

| Metric | Champion XGBoost v2 |
|---|---:|
| Mean five-fold CV ROC-AUC | 0.7733 |
| CV standard deviation | 0.0325 |
| Test ROC-AUC | 0.7934 |
| Selected decision threshold | 0.20 |
| Test accuracy | 0.8675 |
| Test precision | 0.3895 |
| Test recall | 0.4353 |
| Test F1 | 0.4111 |
| Estimated cost at default threshold (INR) | 8,055 |
| Estimated cost at selected threshold (INR) | 6,630 |
| Estimated cost reduction | 17.69% |

Source: `docs/modelling_report.md`, Sections 4–6.

### Part C — Ticket text classification

| Classifier | Test macro-F1 |
|---|---:|
| TF-IDF + Logistic Regression | 0.9443 |
| MiniLM + PyTorch MLP | 0.9612 |

The MLP was selected as the operational ticket routing model. It improved macro-F1 by approximately 1.69 percentage points and reduced classification errors from 10 to 7.

Repeated synthetic ticket templates limit the generalisability of the measured performance.

Source: `docs/text_report.md`, Sections 10 and 14.

### Part D — Policy retrieval

| Retrieval strategy | Hit@1 | Hit@3 |
|---|---:|---:|
| Section-based semantic | 83.33% (10/12) | 91.67% (11/12) |
| Fixed-size semantic | 83.33% (10/12) | 91.67% (11/12) |
| Keyword baseline | 41.67% (5/12) | 66.67% (8/12) |

Section-based semantic retrieval was selected because it preserves complete policy sections and unique policy IDs while requiring 20% fewer embedding values than fixed-size chunking.

### End-to-end RAG evaluation

| Metric | Result |
|---|---:|
| Correct in-scope policy answers | 10/12 (83.33%) |
| Correct out-of-scope refusals | 3/3 (100%) |
| Overall correct outcomes | 13/15 (86.67%) |
| Exact policy grounding | 12/12 (100%) |
| Responses under 80 words | 15/15 (100%) |

Exact grounding measures faithfulness to the retrieved policy, not whether the correct policy was selected.

Source: `docs/rag_report.md`, Sections 5.2, 5.8 and 9.3.

### Part E — Customer support agent

| Metric | Result |
|---|---:|
| Mandatory single-message scenarios | 8/8 |
| Mandatory conversation turns | 12 |
| Correct conversation citations | 11/11 |
| Maximum observed post-turn history tokens | 149/150 |
| Longest evaluated response | 45 words |

Source: `docs/agent_report.md`.

### Part F — API serving and evaluation

| Endpoint | Evaluation | Result |
|---|---|---:|
| GET /health | Repeated health requests | 10/10 |
| POST /predict-risk | Functional tests | 8/8 |
| POST /triage | Functional tests | 13/13 |
| POST /triage | Input boundary tests | 5/5 |
| POST /ask | Conversation HTTP success | 12/12 |
| POST /ask | Validation and safety tests | 14/14 |
| Total | Selected evaluation checks | 62/62 |

All selected API evaluation checks passed. These results demonstrate local functional behaviour and input validation, not production reliability, security or scalability.

Source: `docs/api_log.md`.

The project is an educational demonstration. The reported performance and estimated business savings must not be interpreted as independently validated real-world results.
## Model card

### Model identity

- Model name: Refund Request Risk Prediction
- Champion version: v2
- Algorithm: Tuned XGBoost
- Model artifact: `models/model_v2.pkl`
- Training date: 2026-12-12
- Target variable: `refund_requested`
- Decision threshold: 0.20

The champion was selected using mean five-fold stratified cross-validation ROC-AUC rather than test-set performance.

### Intended use

The model predicts the likelihood that a customer will request a refund following an order. Its intended use is to support proactive customer assistance, prioritise appropriate internal review and help customer support teams allocate resources.

The model does not detect fraud, determine customer honesty or establish refund eligibility. It must not be used to automatically reject refunds, deny compensation or impose penalties on customers.

### Training and evaluation data

The model was developed using synthetic food delivery data generated for this educational capstone. The data does not represent actual Swiggy customers, transactions or operational behaviour.

- Raw order records: 4,080
- Cleaned unique orders: 4,000
- Training samples: 3,200
- Test samples: 800
- Model features: 36
- Training dataset: `data/processed/orders_model.csv`

The features describe order characteristics, delivery performance, customer history, membership and customer segments.

Actual delivery duration is required for prediction, so the current model is intended for post-delivery assessment rather than pre-delivery risk prediction.

### Model configuration

| Hyperparameter | Value |
|---|---:|
| n_estimators | 50 |
| max_depth | 2 |
| learning_rate | 0.05 |
| subsample | 0.7 |
| colsample_bytree | 0.7 |
| reg_lambda | 1 |

### Evaluation metrics

| Metric | Result |
|---|---:|
| Mean cross-validation ROC-AUC | 0.7733 |
| Cross-validation standard deviation | 0.0325 |
| Test ROC-AUC | 0.7934 |
| Selected decision threshold | 0.20 |
| Test accuracy | 0.8675 |
| Test precision | 0.3895 |
| Test recall | 0.4353 |
| Test F1 | 0.4111 |
| True negatives | 657 |
| False positives | 58 |
| False negatives | 48 |
| True positives | 37 |

The model provides useful ranking performance on the synthetic test dataset, but its precision and recall demonstrate substantial classification errors. Its probability estimates should not be interpreted as independently validated or calibrated real-world probabilities.

### Business cost evaluation

The simulated business cost assumes INR 15 per false positive and INR 120 per false negative.

| Decision strategy | Estimated cost (INR) |
|---|---:|
| No-model baseline | 10,200 |
| Default threshold of 0.50 | 8,055 |
| Selected threshold of 0.20 | 6,630 |

The selected threshold reduces the estimated cost by INR 1,425 (17.69%) compared with the default threshold and by 35% compared with the no-model baseline.

These are simulated costs based on synthetic data and assumed misclassification costs, not realised financial savings.

### Fairness evaluation

Fairness was evaluated across Metro and Tier-2 city groups using the champion model at threshold 0.20.

| Metric | Metro | Tier-2 |
|---|---:|---:|
| Test samples | 634 | 166 |
| Actual positive cases | 67 | 18 |
| Actual refund rate | 10.57% | 10.84% |
| Positive prediction rate | 10.57% | 16.87% |
| Recall | 43.28% | 44.44% |
| Precision | 43.28% | 28.57% |
| False positive rate | 6.70% | 13.51% |

| Fairness metric | Absolute gap (percentage points) | Assessment |
|---|---:|---|
| Positive prediction rate | 6.2996 | Monitor |
| Recall | 1.1609 | Small gap |
| Precision | 14.7122 | Investigate |
| False positive rate | 6.8116 | Monitor |

Recall is similar across city tiers, but Tier-2 customers experience lower precision and a higher false positive rate.

The precision gap requires investigation. A proposed mitigation is to reweight training observations by city tier and refund outcome, followed by independent performance and fairness validation.

These findings are indicative because the dataset is synthetic and the Tier-2 test group contains only 18 actual positive cases. Fairness across other demographic and customer groups has not been comprehensively established.

### Explainability

The project evaluates feature importance using impurity-based and permutation-based methods. These methods support global interpretation of model behaviour but do not establish causal relationships or provide a complete explanation for every individual prediction.

### Known limitations

Synthetic training data may not represent real customer behaviour.

Cleaning and segmentation use the full dataset before splitting, which may introduce information leakage.

Customers may appear in both training and testing datasets.

The decision threshold was selected on the test set according to the assignment workflow, limiting independent evaluation.

Actual delivery duration is only available after delivery.

Precision and recall indicate substantial false positive and false negative errors.

Predicted probabilities have not been independently calibrated.

Fairness evaluation is limited to city tiers and small positive sample sizes.

Unknown customer IDs are not supported by the existing customer segment mapping.

Local sequential API testing does not establish production reliability or concurrent scalability.

Production authentication, privacy controls and continuous monitoring have not been implemented.

### Human oversight

Refund risk predictions must be treated as advisory signals rather than final decisions.

High-risk cases requiring adverse customer decisions must be reviewed by an authorised human support representative using the relevant policy, order details and available evidence.

A high predicted refund request probability must never override legitimate policy-based compensation or refund eligibility.

The support agent does not automatically approve or reject refunds. It provides policy-grounded information and compensation eligibility guidance.

Independent validation on representative real-world data, privacy safeguards and ongoing fairness monitoring are required before production deployment.

### Supporting documentation

docs/modelling_report.md

models/model_registry.md

docs/data_audit.md

docs/agent_report.md

docs/api_log.md

## Monitoring and retraining

### Monitoring objective

The deployed system should be monitored for changes in input data, refund request behaviour, ticket distributions, predictive performance, fairness and service reliability.

The following monitoring strategy is proposed for future production deployment. Continuous production monitoring has not been implemented in this educational capstone.

### Historical monitoring baseline

The reference statistics were calculated from `data/processed/orders_clean.csv` and `data/raw/tickets.csv`.

| Metric | Historical baseline |
|---|---:|
| Cleaned order count | 4,000 |
| Refund request rate (%) | 10.675 |
| Mean delivery delay (minutes) | 14.412 |
| Median delivery delay (minutes) | 12 |
| Delivery delay standard deviation (minutes) | 15.7849 |
| Orders delayed by at least 30 minutes (%) | 8.625 |
| Support ticket count | 900 |

### Ticket category reference distribution

| Category | Ticket count | Percentage |
|---|---:|---:|
| app_or_account | 150 | 16.67% |
| food_quality | 150 | 16.67% |
| late_delivery | 150 | 16.67% |
| payment_failure | 150 | 16.67% |
| refund_status | 150 | 16.67% |
| wrong_or_missing_item | 150 | 16.67% |
| Total | 900 | 100% |

The synthetic ticket dataset is perfectly balanced by construction. Real-world complaint distributions may differ substantially, so these reference values must be reassessed using representative production data.

### Monitoring signals and retraining triggers

| Monitoring signal | Reference value | Proposed trigger | Action |
|---|---|---|---|
| Refund request rate | 10.675% | Absolute change greater than 5 percentage points | Investigate target drift and initiate refund model retraining workflow |
| Mean delivery delay | 14.412 minutes | Relative change greater than 25% | Investigate feature drift and initiate refund model retraining workflow |
| Median delivery delay | 12 minutes | Relative change greater than 25% | Investigate delivery distribution changes and initiate refund model retraining workflow |
| Orders delayed by at least 30 minutes | 8.625% | Absolute change greater than 5 percentage points | Investigate severe delivery delays and initiate refund model retraining workflow |
| Ticket category distribution | 16.67% per category | Any category changes by more than 10 percentage points | Investigate complaint distribution drift and initiate ticket classifier retraining workflow |
| Refund model ROC-AUC | 0.7934 | Falls below 0.74 on newly labelled data | Investigate performance degradation and retrain candidate model |
| Refund model recall | 0.4353 | Falls below 0.35 at the operational threshold | Investigate missed refund requests and retrain or recalibrate candidate model |
| City-tier precision gap | 14.7122 percentage points | Gap exceeds 10 percentage points | Investigate group-level errors and evaluate fairness-aware retraining |

Distribution-based triggers should persist for two consecutive weekly monitoring periods before initiating the retraining workflow.

As an initial proposed sampling rule, each weekly monitoring window should contain at least 500 completed orders or 100 labelled tickets, as applicable. Performance and fairness assessments should use mature outcome labels and sufficiently large positive and negative group samples. Insufficient samples should be accumulated over longer monitoring windows rather than treated as reliable evidence of drift.

The existing city-tier precision gap already exceeds the proposed investigation threshold and requires investigation before production deployment.

These numerical thresholds are initial engineering proposals, not empirically validated production limits.

### Additional system monitoring

The following signals should also be monitored:

- API latency and unexpected server error rates.
- Invalid request rates and unknown customer IDs.
- Ticket classification macro-F1 on newly labelled tickets.
- Policy retrieval Hit@1 and Hit@3 on updated evaluation questions.
- Incorrect policy citations, inappropriate refusals and unsafe agent responses.
- Conversation memory isolation and potential privacy incidents.

API failures should trigger engineering investigation rather than automatic model retraining. Policy changes should trigger knowledge-base updates, embedding regeneration and RAG regression testing.

### Retraining workflow

1. Detect sustained drift, performance degradation or unacceptable fairness differences.
2. Investigate data quality, operational changes, policy changes and potential label errors.
3. Collect representative new observations with verified outcome labels.
4. Create versioned training, validation and independent test datasets.
5. Fit preprocessing and segmentation using training data only to reduce information leakage.
6. Train a candidate model and compare it with the existing champion.
7. Select the operating threshold using validation data rather than the final test set.
8. Evaluate predictive performance, calibration, estimated business cost, fairness and operational compatibility.
9. Run API, agent and regression tests.
10. Obtain human approval before registering and deploying the new champion.
11. Retain the previous approved model and its dependencies for rollback.
12. Continue monitoring after deployment.

The current champion is XGBoost v2. A future retrained candidate may be registered as v3, but it must not automatically replace v2.

Promotion should require acceptable independent evaluation results, no unacceptable fairness regression, successful functional tests and explicit human approval.

Retraining should not be used as a substitute for correcting operational problems such as excessive delivery delays or inaccurate policies.

## Versioning

### Git-based version control

Git is used to track source code, configuration, documentation and project development history.

The following artifacts belong under Git:

- Python source modules under `src/`.
- FastAPI application and request schemas.
- `README.md`, `requirements.txt` and `.gitignore`.
- System prompts and small policy documents.
- Evaluation reports and small evaluation summaries.
- Model registry and model configuration files.
- Data generation and preprocessing code.

Descriptive commits record the implementation milestones for Parts A to F.

### Data and model version control

In a larger production machine learning project, a data-and-model version control system such as DVC should manage:

- Versioned raw training datasets.
- Cleaned and feature-engineered datasets.
- Customer segmentation artifacts.
- Trained classification models.
- Neural network weights.
- Embedding matrices and vector stores.
- Large evaluation artifacts.

DVC can store large artifacts separately while Git tracks their version metadata, allowing specific code versions to be associated with specific data and model versions.

### Reproducibility

A model trained on one dataset version cannot be reproduced from source code alone because its learned parameters depend on the exact training observations, preprocessing operations, feature definitions, data splits, hyperparameters, random seeds and computational environment.

A reproducible training run should record:

- Git commit identifier.
- Training dataset version or checksum.
- Preprocessing and feature configuration.
- Training, validation and test split definitions.
- Model hyperparameters and random seeds.
- Python and dependency versions.
- Embedding model version where applicable.
- Trained artifact version and evaluation results.

The existing model registry records the Logistic Regression v1 and tuned XGBoost v2 artifacts, their training dataset, hyperparameters, evaluation metrics and selection rationale.

### Current capstone implementation

This educational repository retains its small synthetic datasets, trained models and evaluation artifacts directly under Git so that all required submission evidence is available within the repository.

DVC is a proposed production-scale improvement and has not been installed or configured for this project.

Future model versions should preserve the associated data, preprocessing configuration and evaluation evidence to support reproducibility, auditing and rollback.


## Responsible AI checklist

| Requirement | Status | Evidence or reason |
|---|---|---|
| Data representativeness | not met | The order and ticket datasets are synthetic. Real-world representativeness has not been established. See the Model card and `docs/data_audit.md`. |
| Missing data and outliers handled | met | Duplicate records were removed, missing numerical values were imputed, and order-value outliers were identified and flagged. See `src/data.py`, `docs/data_audit.md` and `docs/eda_findings.md`. |
| Bias evaluated on all groups | not met | Fairness was evaluated across Metro and Tier-2 city groups, but comprehensive evaluation across other demographic, customer and intersectional groups has not been performed. See Section 9 of `docs/modelling_report.md`. |
| Stability under cross-validation | met | Five-fold stratified cross-validation was performed. The champion achieved mean ROC-AUC of 0.7733 with a standard deviation of 0.0325. See Sections 3 and 4 of `docs/modelling_report.md`. |
| Explainability | met | Impurity-based and permutation-based feature importance were evaluated for global model interpretation. Individual prediction explanations and causal validation remain future improvements. See Section 8 of `docs/modelling_report.md`. |
| Privacy | not met | The capstone uses synthetic data, but production authentication, access control, retention policies and protection of customer information in API traces and session memory have not been implemented. See the Model card and `docs/api_log.md`. |
| Human oversight for high-risk decisions | met | The documented decision rule requires human review of adverse customer decisions and prohibits automatic refund rejection based on risk predictions. Agent evaluation demonstrates that high risk does not override policy-based compensation. See the Model card and `docs/agent_report.md`. This is a design-level safeguard, not an implemented human-review service. |
| Continuous monitoring | not met | Historical reference statistics, monitoring signals and retraining triggers have been documented, but continuous production monitoring infrastructure is not implemented. See Monitoring and retraining. |

### Responsible deployment conclusion

The project demonstrates responsible AI principles through documented limitations, model evaluation, fairness analysis, policy-grounded responses and human-oversight rules.

However, the system is an educational prototype rather than a production-ready customer support platform.

Representative real-world validation, broader fairness evaluation, privacy and security safeguards, operational human review and continuous monitoring are required before deployment involving actual customers.

Refund request predictions must never be interpreted as proof of fraud or used as the sole basis for adverse customer decisions.