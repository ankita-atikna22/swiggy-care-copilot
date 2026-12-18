# Swiggy Care Co-pilot

## Project Overview

An intelligent AI-powered customer support system for a food delivery platform.

## Project Objectives

- Data preparation and feature engineering
- Customer segmentation
- Refund-risk prediction
- NLP-based support ticket classification
- Retrieval-Augmented Generation (RAG)
- Tool-using AI agent with conversational memory
- FastAPI-based model serving

## Development Environment

- Python 3.11
- Visual Studio Code
- Git and GitHub

## Project Status

Under development.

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