from pathlib import Path
import re

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SYSTEM_PROMPT_PATH = (
    PROJECT_ROOT / "prompts/system_prompt.md"
)

MAX_ANSWER_WORDS = 80

REFUSAL_MESSAGE = "No policy found for this question."

def load_system_prompt(path=SYSTEM_PROMPT_PATH):
    """Load the static system prompt."""

    path = Path(path)

    prompt = path.read_text(encoding="utf-8")

    if not prompt.strip():
        raise ValueError("System prompt is empty")

    return prompt



def format_history(history=None):
    """Convert conversation history into readable text."""

    if history is None or history == []:
        return "No previous conversation."

    if not isinstance(history, list):
        raise TypeError("History must be a list")

    history_parts = []

    for message in history:
        role = message["role"]
        text = message["text"]

        history_parts.append(f"{role}: {text}")

    return "\n".join(history_parts)


def format_context(chunks):
    """Convert policy or memory chunks into labelled text."""

    if not isinstance(chunks, list):
        raise TypeError("Chunks must be a list")

    if not chunks:
        return "INSUFFICIENT_CONTEXT"

    context_parts = []

    for chunk in chunks:

        policy_id = chunk["policy_id"]

        text = chunk["text"].strip()

        if not re.fullmatch(r"P\d{2}|MEMORY", policy_id):
            raise ValueError("Invalid context identifier")

        if not text:
            raise ValueError("Context text cannot be empty")

        labelled_text = f"[{policy_id}]\n{text}"

        context_parts.append(labelled_text)

    return "\n\n".join(context_parts)



def build_prompt(query, chunks, history=None):
    """Build a complete structured prompt for answer generation."""

    if not isinstance(query, str):
        raise TypeError("Query must be a string")

    if not query.strip():
        raise ValueError("Query cannot be empty")

    system_prompt = load_system_prompt()

    context_text = format_context(chunks)

    history_text = format_history(history)

    runtime_context = (
        "### Retrieved Evidence\n\n"
        f"{context_text}\n\n"
        "### Conversation History\n\n"
        f"{history_text}\n\n"
        "### Customer Question\n\n"
        f"{query.strip()}\n\n"
    )

    marker = "\n## Constraint\n"

    if system_prompt.count(marker) != 1:
        raise ValueError("Invalid system prompt structure")

    prompt = system_prompt.replace(
        marker,
        "\n" + runtime_context + marker,
        1
    )

    return prompt


def extract_context(prompt):
    """Extract retrieved evidence from a structured prompt."""

    if not isinstance(prompt, str):
        raise TypeError("Prompt must be a string")

    start_marker = "### Retrieved Evidence\n\n"

    end_marker = "\n\n### Conversation History\n\n"

    if prompt.count(start_marker) != 1:
        raise ValueError("Invalid retrieved evidence section")

    if prompt.count(end_marker) != 1:
        raise ValueError("Invalid conversation history section")

    start = prompt.index(start_marker) + len(start_marker)

    end = prompt.index(end_marker, start)

    context = prompt[start:end].strip()

    if not context:
        raise ValueError("Retrieved evidence cannot be empty")

    return context


def extract_first_chunk(context):
    """Extract the identifier and text of the first context chunk."""

    if not isinstance(context, str):
        raise TypeError("Context must be a string")

    pattern = r"^\[(P\d{2}|MEMORY)\]$"

    matches = list(
        re.finditer(
            pattern,
            context,
            flags=re.MULTILINE
        )
    )

    if not matches:
        raise ValueError("No valid context identifier found")

    first_match = matches[0]

    policy_id = first_match.group(1)

    start = first_match.end()

    if len(matches) > 1:
        end = matches[1].start()
    else:
        end = len(context)

    text = context[start:end].strip()

    if not text:
        raise ValueError("First context chunk is empty")

    return {
        "policy_id": policy_id,
        "text": text
    }


def mock_llm(prompt):
    """Generate a deterministic answer from the first context chunk."""

    context = extract_context(prompt)

    if context == "INSUFFICIENT_CONTEXT":
        return REFUSAL_MESSAGE

    first_chunk = extract_first_chunk(context)

    policy_id = first_chunk["policy_id"]

    text = first_chunk["text"]

    lines = text.splitlines()

    if policy_id != "MEMORY":
        if lines[0].startswith("## "):
            lines = lines[1:]

    answer_body = " ".join(lines)

    answer_body = " ".join(answer_body.split())

    if not answer_body:
        return REFUSAL_MESSAGE

    citation = f"[{policy_id}]"

    answer = f"{answer_body} {citation}"

    if len(answer.split()) >= MAX_ANSWER_WORDS:
        return REFUSAL_MESSAGE

    return answer
