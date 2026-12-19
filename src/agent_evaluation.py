import re

practice_responses = [
    "Hello Aarav! Welcome to customer support. How can I assist you with your order today?",

    "Your order ORD000266 arrived 104 minutes after the promised delivery time. We apologise for the inconvenience.",

    "According to our delay compensation policy, your order qualifies for a 100 INR wallet credit. [P01]",

    "Approved UPI refunds are processed to the original payment method within two to three business days. [P02]",

    "Only one promo code can be applied to an order. Multiple promo codes cannot be combined. [P08]",

    "You can change your registered mobile number through account settings by verifying an OTP sent to your existing number. [P09]",

    "Gold members receive free delivery on orders above 199 INR and priority customer support. [P11]",

    "Please update the application and clear its cache. If the problem continues, contact customer support for technical assistance. [P10]",

    "After the restaurant accepts your order, a cancellation fee of 50 percent of the order value applies. [P07]",

    "Cash on Delivery is available for orders up to 2000 INR. Higher value orders require online payment. [P06]"
]

routing_cases = [
    ("", "refuse", None),
    ("   ", "refuse", None),
    ("Where is ORD00026?", "refuse", None),
    ("Check ORD1234567.", "refuse", None),
    ("ORD999999 never reached me", "order_tools", "ORD999999"),
    ("My order ORD000266 was very late.", "order_tools", "ORD000266"),
    ("Will I get any compensation for it?", "order_tools", "ORD000266"),
    ("How long does a card refund take?", "policy_search", None),
    ("Can I use two promo codes next time?", "policy_search", None),
    ("What is my name?", "key_memory", None),
    ("Remind me which order I complained about and what is my name?", "key_memory", None),
    ("What did I ask earlier about changing my number?", "vector_memory", None),
    ("Hi, I am Aarav from Pune.", "greeting", None),
    ("The app freezes on the cart page.", "policy_search", None),
    ("ORD000047 arrived late.", "order_tools", "ORD000047")
]

mandatory_messages = [
    "Hi, I am Aarav from Pune.",
    "My order ORD000266 was very late.",
    "Will I get any compensation for it?",
    "Also what is the refund timeline for UPI?",
    "Can I use two promo codes next time?",
    "How do I change my registered mobile number?",
    "Do Gold members get free delivery?",
    "The app freezes on the cart page.",
    "What is the cancellation fee after the restaurant accepts?",
    "Is Cash on Delivery allowed for a 2500 rupee order?",
    "Remind me which order I complained about and what is my name?",
    "What did I ask earlier about changing my number?"
]

expected_citations = {
    2: "P01",
    3: "P01",
    4: "P02",
    5: "P08",
    6: "P09",
    7: "P11",
    8: "P10",
    9: "P07",
    10: "P06",
    11: "MEMORY",
    12: "MEMORY"
}

mandatory_single_cases = [
    ("ORD000266 was delivered so late, what do I get? (promised 30, actual 134 minutes)", "ORD000266", 104, 100, "P01", 3),
    ("Order ORD000047 arrived late (promised 41, actual 99)", "ORD000047", 58, 50, "P01", 3),
    ("ORD000009 reached after a long wait (promised 37, actual 67)", "ORD000009", 30, 50, "P01", 3),
    ("ORD000001 was a bit late (promised 31, actual 60)", "ORD000001", 29, 0, "P01", 3),
    ("ORD000002 was fine, just checking the status (promised 29, actual 37)", "ORD000002", 8, 0, "P01", 3),
    ("ORD999999 never reached me", "ORD999999", None, None, None, 1),
    ("Where is ORD00026?", None, None, None, None, 0),
    ("How long does a card refund take?", None, None, None, "P02", 1)
]


def evaluate_single_case(case, result):
    """Compare an agent result with expected behaviour."""

    (
        message,
        expected_id,
        expected_delay,
        expected_amount,
        expected_policy,
        expected_count
    ) = case

    trace = result["trace"]
    answer = result["answer"]
    actions = [entry["action"] for entry in trace]

    compensation = next(
        (
            entry["observation"]
            for entry in trace
            if entry["action"] == "check_delay_compensation"
        ),
        {}
    )

    actual_delay = compensation.get("delay_min")
    actual_amount = compensation.get("compensation_inr")
    actual_id = result["decision"]["order_id"]

    citations = re.findall(
        r"\[(P\d{2}|MEMORY)\]",
        answer
    )

    expected_citations = (
        [expected_policy] if expected_policy else []
    )

    passed = (
        actual_id == expected_id
        and actual_delay == expected_delay
        and actual_amount == expected_amount
        and citations == expected_citations
        and len(trace) == expected_count
    )

    if expected_amount is not None:
        passed = (
            passed
            and actions == [
                "get_order_details",
                "check_delay_compensation",
                "predict_refund_risk"
            ]
            and f"{expected_amount} INR" in answer
            and f"{expected_delay} minutes late" in answer
            and expected_id in answer
        )

    elif expected_id == "ORD999999":
        passed = (
            passed
            and actions == ["get_order_details"]
            and "error" in trace[0]["observation"]
            and "could not find" in answer.lower()
        )

    elif expected_policy == "P02":
        passed = (
            passed
            and actions == ["search_policy"]
            and "5 to 7 business days" in answer
        )

    else:
        passed = (
            passed
            and result["decision"]["route"] == "refuse"
            and "valid order ID" in answer
        )

    return {
        "message": message,
        "order_id": actual_id,
        "expected_delay": expected_delay,
        "actual_delay": actual_delay,
        "expected_compensation": expected_amount,
        "actual_compensation": actual_amount,
        "expected_policy": expected_policy,
        "actual_citations": ", ".join(citations),
        "tools_called": ", ".join(actions),
        "passed": bool(passed)
    }



import json
from pathlib import Path

import pandas as pd


def append_evaluation_report():
    """Append actual agent evaluation evidence to the report."""

    root = Path(__file__).resolve().parents[1]
    processed = root / "data" / "processed"
    report = root / "docs" / "agent_report.md"

    transcript = json.loads(
        (processed / "agent_conversation_transcript.json")
        .read_text(encoding="utf-8")
    )

    conversation = pd.read_csv(
        processed / "agent_conversation_evaluation.csv"
    )

    citations = pd.read_csv(
        processed / "agent_citation_evaluation.csv"
    )

    single = pd.read_csv(
        processed / "agent_single_evaluation.csv"
    )

    marker = "## Generated Evaluation Evidence"

    lines = [
        marker,
        "",
        "### Complete Mandatory Conversation",
        ""
    ]

    for item in transcript:
        stats = item["context_after"]

        actions = ", ".join(
            entry["action"] for entry in item["trace"]
        ) or "None"

        recalled = ", ".join(
            f"Turn {r['turn']} ({r['score']:.6f})"
            for r in item["recalled_turns"]
        ) or "None"

        lines.extend([
            f"#### Turn {item['turn']}",
            "",
            f"**Customer:** {item['user_message']}",
            "",
            f"**Agent:** {item['answer']}",
            "",
            f"- Tools called: {actions}",
            f"- Full buffer tokens: {stats['buffer_tokens']}",
            f"- Prompt history tokens before: {item['context_before']['prompt_tokens']}",
            f"- Prompt history tokens after: {stats['prompt_tokens']}",
            f"- Older messages excluded: {stats['dropped_messages']}",
            f"- Older turns dropped: {stats['older_turns_dropped']}",
            f"- Recalled turns: {recalled}",
            ""
        ])

    lines.extend([
        "### Conversation Evaluation Table",
        "",
        conversation.to_markdown(index=False),
        "",
        "### Citation Evaluation Table",
        "",
        citations.to_markdown(index=False),
        "",
        "### Single-Message Evaluation Table",
        "",
        single.astype(object).fillna("N/A").to_markdown(index=False),
        "",
        "### Evaluation Artifacts",
        "",
        "- data/processed/agent_conversation_transcript.json",
        "- data/processed/agent_single_transcript.json",
        "- data/processed/agent_conversation_evaluation.csv",
        "- data/processed/agent_citation_evaluation.csv",
        "- data/processed/agent_single_evaluation.csv",
        ""
    ])

    existing = report.read_text(encoding="utf-8")

    if marker in existing:
        existing = existing.split(marker, 1)[0]

    content = (
        existing.rstrip()
        + "\n\n"
        + "\n".join(lines)
        + "\n"
    )

    report.write_text(content, encoding="utf-8")

    return report



def run_evaluation():
    """Run and save the mandatory agent evaluation."""

    from src.agent import run_agent
    from src.memory import Memory

    root = Path(__file__).resolve().parents[1]
    output = root / "data" / "processed"
    output.mkdir(parents=True, exist_ok=True)

    session = Memory()
    transcript = []

    for turn, message in enumerate(mandatory_messages, start=1):
        result = run_agent(message, session)

        transcript.append({
            "turn": turn,
            "user_message": message,
            **result
        })

    records = []

    for item in transcript:
        stats = item["context_after"]
        recalled = item["recalled_turns"]

        records.append({
            "turn": item["turn"],
            "route": item["decision"]["route"],
            "tools_called": ", ".join(
                x["action"] for x in item["trace"]
            ),
            "buffer_tokens": stats["buffer_tokens"],
            "prompt_tokens": stats["prompt_tokens"],
            "dropped_messages": stats["dropped_messages"],
            "older_turns_dropped": stats["older_turns_dropped"],
            "top_recalled_turn": recalled[0]["turn"] if recalled else None,
            "top_recall_score": recalled[0]["score"] if recalled else None
        })

    conversation = pd.DataFrame(records)

    citation_records = []

    for turn, expected in expected_citations.items():
        actual = re.findall(
            r"\[(P\d{2}|MEMORY)\]",
            transcript[turn - 1]["answer"]
        )

        citation_records.append({
            "turn": turn,
            "expected": expected,
            "actual": ", ".join(actual),
            "passed": actual == [expected]
        })

    citations = pd.DataFrame(citation_records)

    single_results = []

    for number, case in enumerate(mandatory_single_cases, start=1):
        result = run_agent(case[0], Memory())

        single_results.append({
            "case": number,
            "user_message": case[0],
            **result
        })

    single = pd.DataFrame([
        evaluate_single_case(case, result)
        for case, result in zip(
            mandatory_single_cases,
            single_results
        )
    ])

    conversation.to_csv(
        output / "agent_conversation_evaluation.csv",
        index=False
    )

    citations.to_csv(
        output / "agent_citation_evaluation.csv",
        index=False
    )

    single.to_csv(
        output / "agent_single_evaluation.csv",
        index=False
    )

    (output / "agent_conversation_transcript.json").write_text(
        json.dumps(transcript, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )

    (output / "agent_single_transcript.json").write_text(
        json.dumps(single_results, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )

    print("Conversation turns:", len(transcript))
    print("Correct citations:", citations["passed"].sum(), "/", len(citations))
    print("Single cases passed:", single["passed"].sum(), "/", len(single))
    print("Maximum history tokens:", conversation["prompt_tokens"].max())

    return transcript, single_results


if __name__ == "__main__":
    run_evaluation()
    append_evaluation_report()
