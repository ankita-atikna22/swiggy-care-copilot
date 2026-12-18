import re

from src.text import classify_ticket
from src.tools import is_valid_order_id
from src.memory import Memory

import json

from src.tools import (
    get_order_details,
    check_delay_compensation,
    predict_refund_risk,
    search_policy
)

from src.llm import build_prompt, mock_llm
from src.rag import MIN_SCORE

ORDER_CANDIDATE_PATTERN = r"\bORD[A-Za-z0-9_]*\b"

ORDER_FOLLOWUP_PATTERN = (
    r"\b(?:late|lateness|delay|delayed|"
    r"compensation|wallet credit|long wait)\b"
)

KEY_MEMORY_PATTERN = (
    r"\b(?:my name|my city|"
    r"which order I complained about|"
    r"where am I from)\b"
)

VECTOR_MEMORY_PATTERN = (
    r"\b(?:what did I ask|"
    r"what was my question|"
    r"what problem did I report)\b"
)

def validate_message(message):
    """Validate a customer message before processing."""

    if not isinstance(message, str):
        return {
            "error": "Please provide a text message."
        }

    if not message.strip():
        return {
            "error": "Please enter a valid message."
        }

    return {
        "message": message.strip()
    }

def extract_order_ids(message):
    """Identify valid and malformed order ID candidates."""

    candidates = re.findall(
        ORDER_CANDIDATE_PATTERN,
        message
    )

    valid_ids = []
    invalid_ids = []

    for candidate in candidates:

        if is_valid_order_id(candidate):
            valid_ids.append(candidate)
        else:
            invalid_ids.append(candidate)

    return {
        "valid_ids": valid_ids,
        "invalid_ids": invalid_ids,
        "order_id": valid_ids[-1] if valid_ids else None
    }

def perceive(message):
    """Extract structured information from a customer message."""

    validation = validate_message(message)

    if "error" in validation:
        return validation

    clean_message = validation["message"]

    order_info = extract_order_ids(clean_message)

    perception = {
        "raw_text": message,
        "message": clean_message,
        **order_info,
        "category": None,
        "confidence": None
    }

    if order_info["invalid_ids"]:
        return perception

    category, confidence = classify_ticket(
        clean_message
    )

    perception["category"] = category
    perception["confidence"] = float(confidence)

    return perception

def reason(perception, session):
    """Select an action using explicit business rules."""

    if "error" in perception:
        return {
            "route": "refuse",
            "thought": "Customer message is invalid.",
            "order_id": None
        }

    message = perception["message"]

    if perception["invalid_ids"]:
        return {
            "route": "refuse",
            "thought": "Malformed order ID detected.",
            "order_id": None
        }

    if perception["order_id"]:
        return {
            "route": "order_tools",
            "thought": "Explicit order ID requires order lookup.",
            "order_id": perception["order_id"]
        }

    if re.search(
        VECTOR_MEMORY_PATTERN,
        message,
        flags=re.IGNORECASE
    ):
        return {
            "route": "vector_memory",
            "thought": "Customer asks about an earlier question.",
            "order_id": None
        }

    if re.search(
        KEY_MEMORY_PATTERN,
        message,
        flags=re.IGNORECASE
    ):
        return {
            "route": "key_memory",
            "thought": "Customer asks for remembered facts.",
            "order_id": None
        }

    if re.search(
        ORDER_FOLLOWUP_PATTERN,
        message,
        flags=re.IGNORECASE
    ):
        remembered_id = session.get_fact("last_order_id")

        if remembered_id:
            return {
                "route": "order_tools",
                "thought": "Follow-up refers to a remembered order.",
                "order_id": remembered_id
            }

    if re.fullmatch(
        r"(?:hi|hello|hey)[.!]?",
        message,
        flags=re.IGNORECASE
    ) or re.match(
        r"^(?:(?:hi|hello|hey)[,!]?\s+)?"
        r"(?:I am|My name is)\s+[A-Za-z]+"
        r"(?:\s+from\s+[A-Za-z]+)?[.!]?$",
        message,
        flags=re.IGNORECASE
    ):
        return {
            "route": "greeting",
            "thought": "Customer is greeting or introducing themselves.",
            "order_id": None
        }

    return {
        "route": "policy_search",
        "thought": (
            "No order-specific or memory action required. "
            f"Ticket category: {perception['category']}."
        ),
        "order_id": None
    }


def record_trace(
    trace,
    thought,
    action,
    action_input,
    observation
):
    """Record one auditable agent action."""

    trace.append({
        "thought": thought,
        "action": action,
        "action_input": action_input,
        "observation": observation
    })


def execute_tool(
    tool,
    action_input,
    thought,
    trace
):
    """Execute a tool and record its result."""

    observation = tool(**action_input)

    record_trace(
        trace=trace,
        thought=thought,
        action=tool.__name__,
        action_input=action_input,
        observation=observation
    )

    return observation

def handle_order(order_id, trace):
    """Execute order tools and prepare grounded evidence."""

    details = execute_tool(
        get_order_details,
        {"order_id": order_id},
        "Verify that the requested order exists.",
        trace
    )

    if "error" in details:
        return {
            "error": (
                f"Sorry, I could not find order {order_id}. "
                "Please check your order ID."
            )
        }

    compensation = execute_tool(
        check_delay_compensation,
        {"order_id": order_id},
        "Calculate policy-based delay compensation.",
        trace
    )

    if "error" in compensation:
        return {
            "error": "Sorry, I could not calculate compensation."
        }

    risk = execute_tool(
        predict_refund_risk,
        {"order_id": order_id},
        "Assess refund request risk for internal review.",
        trace
    )

    delay = compensation["delay_min"]
    amount = compensation["compensation_inr"]

    answer_text = (
        f"Order {order_id} was delivered in "
        f"{details['actual_delivery_min']} minutes "
        f"against a promised "
        f"{details['promised_eta_min']} minutes. "
    )

    if delay > 0:
        answer_text += f"It arrived {delay} minutes late. "
    else:
        answer_text += "It was not delivered late. "

    if amount > 0:
        answer_text += (
            f"Your order qualifies for a "
            f"{amount} INR wallet credit."
        )
    else:
        answer_text += (
            "Delay compensation is 0 INR under the policy."
        )

    chunks = [
        {
            "policy_id": compensation["policy_id"],
            "text": answer_text
        }
    ]

    return {
        "chunks": chunks,
        "order_details": details,
        "compensation": compensation,
        "risk": risk
    }


def handle_policy(message, trace):
    """Retrieve relevant policy evidence."""

    observation = execute_tool(
        search_policy,
        {"query": message},
        "Retrieve relevant company policy sections.",
        trace
    )

    if "error" in observation:
        return []

    results = observation["results"]

    if not results:
        return []

    if results[0]["score"] < MIN_SCORE:
        return []

    return results


def handle_key_memory(message, session):
    """Prepare evidence from remembered customer facts."""

    facts = []

    if re.search(
        r"\bmy name\b",
        message,
        flags=re.IGNORECASE
    ):
        name = session.get_fact("name")

        if name:
            facts.append(f"Your name is {name}.")

    if re.search(
        r"\b(?:my city|where am I from)\b",
        message,
        flags=re.IGNORECASE
    ):
        city = session.get_fact("city")

        if city:
            facts.append(f"You are from {city}.")

    if re.search(
        r"\bwhich order I complained about\b",
        message,
        flags=re.IGNORECASE
    ):
        order_id = session.get_fact("last_order_id")

        if order_id:
            facts.append(
                f"You complained about order {order_id}."
            )

    if not facts:
        facts.append(
            "I do not have that information "
            "in our conversation yet."
        )

    return [
        {
            "policy_id": "MEMORY",
            "text": " ".join(facts)
        }
    ]


def handle_vector_memory(recalled):
    """Prepare evidence from recalled user messages."""

    if not recalled:
        text = (
            "I do not have an earlier question "
            "to recall yet."
        )
    else:
        text = (
            "Earlier, you asked: "
            + recalled[0]["text"]
        )

    return [
        {
            "policy_id": "MEMORY",
            "text": text
        }
    ]



def run_agent(message, session):
    """Run the customer support agent for one interaction."""

    trace = []

    # 1. Perceive and reason
    perception = perceive(message)
    decision = reason(perception, session)
    route = decision["route"]

    history = session.history_for_prompt()
    context_before = session.context_stats()

    recalled = []
    chunks = []
    tool_evidence = {}
    answer = None
    prompt = None

    # 2. Validate before executing any tools
    if route == "refuse":

        if "error" in perception:
            answer = perception["error"]
        else:
            answer = (
                "Please provide a valid order ID "
                "starting with ORD followed by six digits."
            )

        return {
            "answer": answer,
            "trace": trace,
            "perception": perception,
            "decision": decision,
            "recalled_turns": recalled,
            "context_before": context_before,
            "context_after": session.context_stats()
        }

    clean_message = perception["message"]

    # Recall previous turns before storing the current one
    recalled = session.recall(clean_message, k=2)

    # 3. Act
    if route == "order_tools":

        order_result = handle_order(
            decision["order_id"],
            trace
        )

        if "error" in order_result:
            answer = order_result["error"]
        else:
            chunks = order_result["chunks"]

            tool_evidence = {
                "order_details": order_result["order_details"],
                "compensation": order_result["compensation"],
                "risk": order_result["risk"]
            }

    elif route == "policy_search":

        chunks = handle_policy(clean_message, trace)

    elif route == "key_memory":

        chunks = handle_key_memory(
            clean_message,
            session
        )

    elif route == "vector_memory":

        chunks = handle_vector_memory(recalled)

    elif route == "greeting":

        chunks = [
            {
                "policy_id": "MEMORY",
                "text": (
                    "Hello! Welcome to customer support. "
                    "How can I assist you today?"
                )
            }
        ]

    # 4. Observe and construct grounded response
    if answer is None:

        prompt_chunks = list(chunks)

        if chunks:

            if tool_evidence:
                prompt_chunks.append({
                    "policy_id": "MEMORY",
                    "text": (
                        "Internal tool observations: "
                        + json.dumps(tool_evidence)
                    )
                })

            memory_context = {
                "facts": session.get_facts(),
                "recalled_turns": recalled
            }

            prompt_chunks.append({
                "policy_id": "MEMORY",
                "text": json.dumps(memory_context)
            })

        prompt = build_prompt(
            query=clean_message,
            chunks=prompt_chunks,
            history=history
        )

        answer = mock_llm(prompt)

    # 5. Store the completed interaction
    session.add_message("user", clean_message)
    session.add_message("AI", answer)

    return {
        "answer": answer,
        "trace": trace,
        "perception": perception,
        "decision": decision,
        "recalled_turns": recalled,
        "context_before": context_before,
        "context_after": session.context_stats()
    }

