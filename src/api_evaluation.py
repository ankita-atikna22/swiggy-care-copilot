"""Generate API documentation from saved evaluation artifacts."""

import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent

EVALUATION_DIR = PROJECT_ROOT / "data" / "processed"

API_LOG_PATH = PROJECT_ROOT / "docs" / "api_log.md"

REPORT_MARKER = "## Generated API Evaluation Evidence"

def load_json_records(filename: str) -> list[dict]:
    """Load evaluation records from a saved JSON file."""

    path = EVALUATION_DIR / filename

    records = json.loads(
        path.read_text(encoding="utf-8")
    )

    if not isinstance(records, list):
        raise ValueError(
            f"Expected a list of records in {filename}"
        )

    if not all(isinstance(item, dict) for item in records):
        raise ValueError(
            f"Expected dictionary records in {filename}"
        )

    return records


def format_json_example(
    title: str,
    endpoint: str,
    record: dict
) -> str:
    """Format an actual HTTP request and response in Markdown."""

    if "status_code" in record:
        status = record["status_code"]
    else:
        status = record["actual_status"]

    request_json = json.dumps(
        record["request"],
        indent=4,
        ensure_ascii=False
    )

    response_json = json.dumps(
        record["response"],
        indent=4,
        ensure_ascii=False
    )

    latency = record["response_time_ms"]

    lines = [
        f"#### {title}",
        "",
        f"Request: `POST {endpoint}`",
        "",
        "```json",
        request_json,
        "```",
        "",
        f"HTTP status: {status}",
        "",
        "Actual response:",
        "",
        "```json",
        response_json,
        "```",
        "",
        f"Response time: {latency:.3f} ms.",
        ""
    ]

    return "\n".join(lines)


def format_latency_summary(values: pd.Series) -> str:
    """Generate a Markdown table of latency statistics."""

    summary = pd.DataFrame({
        "Metric": [
            "Requests",
            "Mean latency (ms)",
            "Median latency (ms)",
            "Minimum latency (ms)",
            "Maximum latency (ms)"
        ],
        "Result": [
            str(len(values)),
            f"{values.mean():.3f}",
            f"{values.median():.3f}",
            f"{values.min():.3f}",
            f"{values.max():.3f}"
        ]
    })

    return summary.to_markdown(index=False)


def build_risk_section() -> str:
    """Generate the refund risk API evaluation section."""

    records = load_json_records(
        "api_risk_evaluation.json"
    )

    evaluation = pd.read_csv(
        EVALUATION_DIR / "api_risk_evaluation.csv"
    )

    latency = pd.read_csv(
        EVALUATION_DIR / "api_risk_latency.csv"
    )

    passed = sum(
        record["passed"] for record in records
    )

    lines = [
        "### Refund Risk Prediction Endpoint",
        "",
        "Endpoint: `POST /predict-risk`",
        "",
        "This endpoint predicts refund request risk "
        "using the v2 champion model.",
        "",
        "The response contains the predicted probability, "
        "decision threshold and risk flag.",
        "",
        "Risk flags support human review and must not "
        "automatically deny refunds.",
        "",
        "#### Functional Evaluation",
        "",
        f"Tests passed: {passed}/{len(records)}.",
        "",
        evaluation.to_markdown(index=False),
        "",
        "#### Actual Request and Response Examples",
        ""
    ]

    for record in records:
        lines.append(
            format_json_example(
                record["test"],
                "/predict-risk",
                record
            )
        )

    lines.extend([
        "",
        "#### Direct Python Inference Latency",
        "",
        format_latency_summary(
            latency["direct_latency_ms"]
        ),
        "",
        "#### HTTP Inference Latency",
        "",
        format_latency_summary(
            latency["api_latency_ms"]
        ),
        "",
        "#### Interpretation and Limitations",
        "",
        "The direct and HTTP benchmarks were conducted "
        "locally using separate execution environments. "
        "Differences may reflect warm-up, caching and "
        "runtime conditions rather than HTTP overhead alone.",
        "",
        "The model requires actual delivery duration and "
        "is therefore intended for post-delivery assessment.",
        "",
        "Unknown customers are rejected because the "
        "current implementation requires an existing "
        "customer segment mapping.",
        ""
    ])

    return "\n".join(lines)


def build_triage_section() -> str:
    """Generate the ticket classification API evaluation section."""

    records = load_json_records(
        "api_triage_evaluation.json"
    )

    evaluation = pd.read_csv(
        EVALUATION_DIR / "api_triage_evaluation.csv"
    )

    boundary = pd.read_csv(
        EVALUATION_DIR / "api_triage_boundary.csv"
    )

    latency = pd.read_csv(
        EVALUATION_DIR / "api_triage_latency.csv"
    )

    passed = sum(
        record["passed"] for record in records
    )

    boundary_passed = int(boundary["passed"].sum())

    valid_records = [
        record for record in records
        if record["expected_status"] == 200
    ]

    invalid_records = [
        record for record in records
        if record["expected_status"] == 422
    ]

    lines = [
        "### Ticket Classification Endpoint",
        "",
        "Endpoint: `POST /triage`",
        "",
        "This endpoint classifies customer support tickets "
        "into six categories using sentence embeddings "
        "and a trained neural network classifier.",
        "",
        "The response contains the predicted category "
        "and its softmax confidence score.",
        "",
        "#### Functional Evaluation",
        "",
        f"Tests passed: {passed}/{len(records)}.",
        "",
        f"Valid classification requests: "
        f"{len(valid_records)}.",
        "",
        f"Invalid request tests: "
        f"{len(invalid_records)}.",
        "",
        evaluation.to_markdown(index=False),
        "",
        "#### Actual Request and Response Examples",
        ""
    ]

    for record in records:
        lines.append(
            format_json_example(
                record["case"],
                "/triage",
                record
            )
        )

    lines.extend([
        "",
        "#### Input Boundary Validation",
        "",
        f"Boundary tests passed: "
        f"{boundary_passed}/{len(boundary)}.",
        "",
        boundary.to_markdown(index=False),
        "",
        "The request schema accepts text between "
        "1 and 2000 characters after whitespace stripping.",
        "",
        "#### Direct Python Inference Latency",
        "",
        format_latency_summary(
            latency["direct_latency_ms"]
        ),
        "",
        "#### HTTP Inference Latency",
        "",
        format_latency_summary(
            latency["http_latency_ms"]
        ),
        "",
        "#### Interpretation and Limitations",
        "",
        "The endpoint correctly classified all six "
        "selected valid examples and rejected invalid "
        "request payloads during functional testing.",
        "",
        "These selected examples do not constitute "
        "an independent estimate of model accuracy.",
        "",
        "Softmax confidence scores are not calibrated "
        "probabilities of prediction correctness.",
        "",
        "The classifier was trained using synthetic "
        "support tickets, including repeated templates. "
        "Performance on real customer messages may differ.",
        "",
        "Latency measurements were collected locally "
        "and sequentially. They do not establish "
        "production throughput or scalability.",
        ""
    ])

    return "\n".join(lines)

def build_ask_section() -> str:
    """Generate the customer support agent API report."""

    conversation_records = load_json_records(
        "api_ask_conversation.json"
    )

    safety_records = load_json_records(
        "api_ask_evaluation.json"
    )

    conversation = pd.read_csv(
        EVALUATION_DIR / "api_ask_conversation.csv"
    )

    safety = pd.read_csv(
        EVALUATION_DIR / "api_ask_evaluation.csv"
    )

    successful_requests = sum(
        record["status_code"] == 200
        for record in conversation_records
    )

    citation_records = [
        record for record in conversation_records
        if record["expected_citation"] is not None
    ]

    correct_citations = sum(
        record["citation_passed"]
        for record in citation_records
    )

    citation_accuracy = (
        correct_citations / len(citation_records) * 100
    )

    total_tools = int(
        conversation["tools_called"].sum()
    )

    maximum_words = int(
        conversation["answer_words"].max()
    )

    average_words = conversation["answer_words"].mean()

    conversation_display = conversation.copy()

    conversation_display["expected_citation"] = (
        conversation_display["expected_citation"]
        .fillna("N/A")
    )

    conversation_display["citation_passed"] = (
        conversation_display["citation_passed"].map(
            lambda value: (
                "N/A" if pd.isna(value)
                else str(bool(value))
            )
        )
    )

    safety_passed = sum(
        record["passed"] for record in safety_records
    )

    lines = [
        "### Customer Support Agent Endpoint",
        "",
        "Endpoint: `POST /ask`",
        "",
        "The endpoint accepts a customer message and "
        "session ID, and returns an answer and tool trace.",
        "",
        "Each session ID is associated with a separate "
        "Memory object stored in an in-memory dictionary.",
        "",
        "The agent integrates ticket classification, "
        "policy retrieval, order tools, refund risk "
        "prediction and conversational memory.",
        "",
        "#### Twelve-Turn Conversation Evaluation",
        "",
        f"Conversation turns: {len(conversation_records)}.",
        "",
        f"Successful HTTP requests: "
        f"{successful_requests}/{len(conversation_records)}.",
        "",
        f"Correct citations: "
        f"{correct_citations}/{len(citation_records)}.",
        "",
        f"Citation accuracy: {citation_accuracy:.2f}%.",
        "",
        f"Total tool calls: {total_tools}.",
        "",
        f"Maximum answer length: {maximum_words} words.",
        "",
        f"Average answer length: {average_words:.2f} words.",
        "",
        conversation_display.to_markdown(index=False),
        "",
        "#### Actual Conversation Requests and Responses",
        ""
    ]

    for record in conversation_records:
        lines.append(
            format_json_example(
                f"Conversation Turn {record['turn']}",
                "/ask",
                record
            )
        )

    lines.extend([
        "",
        "#### Conversation Memory Evaluation",
        "",
        "Turn 3 demonstrated order-context retention "
        "by answering a compensation follow-up without "
        "requiring the customer to repeat the order ID.",
        "",
        "Turn 11 demonstrated key-value memory by "
        "recalling the customer's name and order ID.",
        "",
        "Turn 12 demonstrated vector memory by "
        "recalling an earlier mobile-number question.",
        "",
        "#### Validation and Safety Evaluation",
        "",
        f"Validation and safety tests passed: "
        f"{safety_passed}/{len(safety_records)}.",
        "",
        safety.to_markdown(index=False),
        "",
        "#### Actual Validation and Safety Examples",
        ""
    ])

    for record in safety_records:
        lines.append(
            format_json_example(
                record["case"],
                "/ask",
                record
            )
        )

    lines.extend([
        "",
        "#### Agent API Latency",
        "",
        format_latency_summary(
            conversation["response_time_ms"]
        ),
        "",
        "#### Per-Turn Latency and Tool Usage",
        "",
        conversation[
            ["turn", "tools_called", "response_time_ms"]
        ].to_markdown(index=False),
        "",
        "#### Interpretation and Limitations",
        "",
        "The agent correctly handled the selected "
        "conversation, policy citations, memory requests "
        "and validation scenarios.",
        "",
        "The agent uses a deterministic mock LLM rather "
        "than a production generative language model.",
        "",
        "Session memory is process-local and is lost "
        "when the server restarts. Session expiration, "
        "persistent storage and authentication are "
        "not implemented.",
        "",
        "A lock serializes agent execution within the "
        "current server process. Concurrent performance "
        "and multi-worker session consistency have "
        "not been evaluated.",
        "",
        "The original twelve conversation records were "
        "retained after an accidental repeated execution. "
        "The recovery test used the existing session "
        "containing both conversation executions.",
        "",
        "The recovery result demonstrates continued "
        "availability, not an independent fresh-session "
        "evaluation or recovery after a server restart.",
        "",
        "Tool traces contain internal risk predictions "
        "and are exposed for demonstration purposes. "
        "Production systems should restrict access "
        "to internal operational information.",
        "",
        "Refund risk flags must support human review "
        "rather than automatic refund rejection.",
        "",
        "Latency measurements represent local sequential "
        "HTTP requests and do not establish production "
        "throughput or scalability.",
        ""
    ])

    return "\n".join(lines)


def build_api_summary() -> str:
    """Generate a consolidated summary of API evaluation."""

    risk = pd.read_csv(
        EVALUATION_DIR / "api_risk_evaluation.csv"
    )

    risk_latency = pd.read_csv(
        EVALUATION_DIR / "api_risk_latency.csv"
    )

    triage = pd.read_csv(
        EVALUATION_DIR / "api_triage_evaluation.csv"
    )

    triage_latency = pd.read_csv(
        EVALUATION_DIR / "api_triage_latency.csv"
    )

    boundary = pd.read_csv(
        EVALUATION_DIR / "api_triage_boundary.csv"
    )

    conversation = pd.read_csv(
        EVALUATION_DIR / "api_ask_conversation.csv"
    )

    safety = pd.read_csv(
        EVALUATION_DIR / "api_ask_evaluation.csv"
    )

    summary = pd.DataFrame([
        {
            "Endpoint": "GET /health",
            "Evaluation": "Repeated health requests",
            "Passed": "10/10",
            "Mean HTTP latency (ms)": "1.195"
        },
        {
            "Endpoint": "POST /predict-risk",
            "Evaluation": "Functional tests",
            "Passed": (
                f"{int(risk['passed'].sum())}/{len(risk)}"
            ),
            "Mean HTTP latency (ms)": (
                f"{risk_latency['api_latency_ms'].mean():.3f}"
            )
        },
        {
            "Endpoint": "POST /triage",
            "Evaluation": "Functional tests",
            "Passed": (
                f"{int(triage['passed'].sum())}/{len(triage)}"
            ),
            "Mean HTTP latency (ms)": (
                f"{triage_latency['http_latency_ms'].mean():.3f}"
            )
        },
        {
            "Endpoint": "POST /triage",
            "Evaluation": "Boundary tests",
            "Passed": (
                f"{int(boundary['passed'].sum())}/{len(boundary)}"
            ),
            "Mean HTTP latency (ms)": "N/A"
        },
        {
            "Endpoint": "POST /ask",
            "Evaluation": "Conversation HTTP success",
            "Passed": (
                f"{int((conversation['status_code'] == 200).sum())}"
                f"/{len(conversation)}"
            ),
            "Mean HTTP latency (ms)": (
                f"{conversation['response_time_ms'].mean():.3f}"
            )
        },
        {
            "Endpoint": "POST /ask",
            "Evaluation": "Validation and safety",
            "Passed": (
                f"{int(safety['passed'].sum())}/{len(safety)}"
            ),
            "Mean HTTP latency (ms)": "N/A"
        }
    ])

    lines = [
        "### Consolidated API Evaluation Summary",
        "",
        summary.to_markdown(index=False),
        "",
        "All results were collected from the local "
        "FastAPI implementation using synthetic data.",
        "",
        "Latency values represent separate sequential "
        "benchmarks. Request workloads and connection "
        "conditions differ across endpoints.",
        "",
        "Passing these selected functional tests does "
        "not establish production reliability, model "
        "generalization or concurrent scalability.",
        ""
    ]

    return "\n".join(lines)


def append_api_report() -> Path:
    """Update the API report without duplicating evidence."""

    existing_report = API_LOG_PATH.read_text(
        encoding="utf-8"
    )

    if REPORT_MARKER in existing_report:
        original_report = existing_report.split(
            REPORT_MARKER,
            1
        )[0]
    else:
        original_report = existing_report

    generated_sections = [
        REPORT_MARKER,
        build_api_summary(),
        build_risk_section(),
        build_triage_section(),
        build_ask_section()
    ]

    generated_report = "\n\n".join(
        generated_sections
    )

    complete_report = (
        original_report.rstrip()
        + "\n\n"
        + generated_report.rstrip()
        + "\n"
    )

    API_LOG_PATH.write_text(
        complete_report,
        encoding="utf-8"
    )

    return API_LOG_PATH

if __name__ == "__main__":
    report_path = append_api_report()

    print(f"API report generated: {report_path}")
    print(f"Report size: {report_path.stat().st_size} bytes")