import re
from src.rag import embed_query, cosine_sim

NAME_PATTERN = (
    r"\b(?:I am|My name is)\s+"
    r"(?!from\b)([A-Za-z]+)\b"
)

CITY_PATTERN = r"\bfrom\s+([A-Za-z]+)\b"

ORDER_PATTERN = r"\bORD[0-9]{6}\b"

MAX_CONTEXT_TOKENS = 150

def count_tokens(text):
    """Approximate token count using whitespace-separated words."""

    if not isinstance(text, str):
        raise TypeError("Text must be a string.")

    return len(text.split())

class Memory:
    """Store and manage an individual customer session."""

    def __init__(self):
        """Initialise an empty conversation buffer."""

        self.buffer = []
        self.facts = {}
        self.vector_store = []
        self.turn_count = 0

    def add_message(self, role, text):
        """Add a validated message to memory."""

        if role not in ("user", "AI"):
            raise ValueError("Role must be user or AI.")

        if not isinstance(text, str):
            raise TypeError("Message text must be a string.")

        if not text.strip():
            raise ValueError("Message text cannot be empty.")

        if role == "user":
            self.turn_count += 1

            try:
                self.store_embedding(text)
            except Exception:
                self.turn_count -= 1
                raise

            self.update_facts(text)

        message = {
            "role": role,
            "text": text
        }

        self.buffer.append(message)

    def get_history(self):
        """Return a copy of the conversation history."""

        return [
            message.copy()
            for message in self.buffer
        ]

    def update_facts(self, text):
        """Extract and update important customer facts."""

        name_match = re.search(
            NAME_PATTERN,
            text,
            flags=re.IGNORECASE
        )

        if name_match:
            self.facts["name"] = name_match.group(1)

        city_match = re.search(
            CITY_PATTERN,
            text,
            flags=re.IGNORECASE
        )

        if city_match:
            self.facts["city"] = city_match.group(1)

        order_matches = re.findall(
            ORDER_PATTERN,
            text
        )

        if order_matches:
            self.facts["last_order_id"] = order_matches[-1]


    def get_fact(self, key, default=None):
        """Retrieve a remembered fact safely."""

        return self.facts.get(key, default)

    def get_facts(self):
        """Return a copy of all remembered facts."""

        return self.facts.copy()  

         
    def store_embedding(self, text):
        """Store a user message and its embedding."""

        embedding = embed_query(text)

        record = {
            "turn": self.turn_count,
            "text": text,
            "embedding": embedding
        }

        self.vector_store.append(record)    


    def recall(self, query, k=2):
        """Recall the most similar previous user turns."""

        if not isinstance(query, str):
            raise TypeError("Query must be a string.")

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if (
            isinstance(k, bool)
            or not isinstance(k, int)
            or k <= 0
        ):
            raise ValueError("k must be a positive integer.")

        if not self.vector_store:
            return []

        query_embedding = embed_query(query)

        results = []

        for record in self.vector_store:

            score = cosine_sim(
                query_embedding,
                record["embedding"]
            )

            results.append({
                "turn": record["turn"],
                "text": record["text"],
                "score": float(score)
            })

        results.sort(
            key=lambda item: item["score"],
            reverse=True
        )

        return results[:k]


    def history_token_count(self, history=None):
        """Count approximate tokens in conversation history."""

        if history is None:
            history = self.buffer

        return sum(
            count_tokens(message["text"])
            for message in history
        )


    def history_for_prompt(self):
        """Return recent history within the context budget."""

        selected_messages = []
        total_tokens = 0

        for message in reversed(self.buffer):

            message_tokens = count_tokens(
                message["text"]
            )

            if (
                total_tokens + message_tokens
                > MAX_CONTEXT_TOKENS
            ):
                break

            selected_messages.append(
                message.copy()
            )

            total_tokens += message_tokens

        selected_messages.reverse()

        return selected_messages


    def context_stats(self):
        """Report full history and prompt history statistics."""

        prompt_history = self.history_for_prompt()

        return {
            "buffer_messages": len(self.buffer),
            "buffer_tokens": self.history_token_count(),
            "prompt_messages": len(prompt_history),
            "prompt_tokens": self.history_token_count(
                prompt_history
            ),
            "max_context_tokens": MAX_CONTEXT_TOKENS,
            "dropped_messages": (
                len(self.buffer) - len(prompt_history)
            ),
            "older_turns_dropped": (
                len(prompt_history) < len(self.buffer)
            )
        }
    