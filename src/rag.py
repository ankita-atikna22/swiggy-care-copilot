from pathlib import Path
import re
import numpy as np
import json
import pandas as pd

from src.text import (
    get_embedding_model,
    EMBEDDING_DIM
)

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from src.llm import build_prompt, mock_llm



PROJECT_ROOT = Path(__file__).resolve().parents[1]

POLICIES_PATH = PROJECT_ROOT / "data/raw/policies.md"

PROCESSED_DIR = PROJECT_ROOT / "data/processed"

RAG_REPORT_PATH = PROJECT_ROOT / "docs/rag_report.md"

FIXED_CHUNK_SIZE = 200

TOP_K = 3

MIN_SCORE = 0.20

POLICY_CHUNKS_PATH = PROCESSED_DIR / "policy_chunks.json"

POLICY_EMBEDDINGS_PATH = PROCESSED_DIR / "policy_embeddings.npy"


def load_policies(path=POLICIES_PATH):
    """
    Load the original policy handbook as text.
    """
    path = Path(path)

    policy_text = path.read_text(
        encoding="utf-8"
    )

    if not policy_text.strip():
        raise ValueError("Policy handbook is empty")

    return policy_text

def chunk_by_section(policy_text):
    """
    Split the policy handbook into complete policy sections.

    Each chunk preserves its policy ID, original text
    and character boundaries.
    """
    heading_pattern = r"^## (P\d{2}) - .+$"

    matches = list(
        re.finditer(
            heading_pattern,
            policy_text,
            re.MULTILINE
        )
    )

    expected_ids = [
        f"P{i:02d}"
        for i in range(1, 13)
    ]

    actual_ids = [
        match.group(1)
        for match in matches
    ]

    if actual_ids != expected_ids:
        raise ValueError(
            "Expected exactly 12 ordered policies: P01 to P12"
        )

    chunks = []

    for i, match in enumerate(matches):
        start = match.start()

        if i + 1 < len(matches):
            end = matches[i + 1].start()
        else:
            end = len(policy_text)

        policy_id = match.group(1)

        chunk = {
            "chunk_id": policy_id,
            "policy_id": policy_id,
            "text": policy_text[start:end],
            "start": start,
            "end": end
        }

        chunks.append(chunk)

    return chunks


def chunk_by_fixed_size(
    policy_text,
    chunk_size=FIXED_CHUNK_SIZE
):
    """
    Split the handbook into fixed-size character chunks.

    Preserve original text, character boundaries
    and overlapping policy IDs.
    """
    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive")

    sections = chunk_by_section(policy_text)

    chunks = []

    for i, start in enumerate(
        range(0, len(policy_text), chunk_size)
    ):
        end = min(
            start + chunk_size,
            len(policy_text)
        )

        overlapping_ids = []

        for section in sections:
            overlap_start = max(
                start,
                section["start"]
            )

            overlap_end = min(
                end,
                section["end"]
            )

            overlap_length = max(
                0,
                overlap_end - overlap_start
            )

            if overlap_length > 0:
                overlapping_ids.append(
                    section["policy_id"]
                )

        chunk = {
            "chunk_id": f"F{i + 1:02d}",
            "text": policy_text[start:end],
            "start": start,
            "end": end,
            "policy_ids": overlapping_ids
        }

        chunks.append(chunk)

    return chunks


def embed_chunks(chunks, show_progress=False):
    """
    Convert policy chunks into normalised
    semantic embeddings.
    """
    if not chunks:
        raise ValueError("Chunk collection is empty")

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    model = get_embedding_model()

    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=show_progress,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    assert embeddings.shape == (
        len(chunks),
        EMBEDDING_DIM
    )

    assert np.isfinite(embeddings).all()

    assert np.allclose(
        np.linalg.norm(embeddings, axis=1),
        1.0
    )

    return embeddings


def validate_vector_store(chunks, embeddings):
    """Validate policy metadata and embedding integrity."""

    if not chunks:
        raise ValueError("Vector store is empty")

    expected_shape = (
        len(chunks),
        EMBEDDING_DIM
    )

    if embeddings.shape != expected_shape:
        raise ValueError(
            "Embedding shape does not match chunk metadata"
        )

    if not np.isfinite(embeddings).all():
        raise ValueError(
            "Embeddings contain invalid numerical values"
        )

    chunk_ids = [
        chunk["chunk_id"]
        for chunk in chunks
    ]

    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError("Duplicate chunk IDs found")

    norms = np.linalg.norm(embeddings, axis=1)

    if not np.allclose(norms, 1.0):
        raise ValueError("Embeddings are not normalised")

def save_vector_store(chunks, embeddings):
    """Persist policy metadata and embeddings."""

    validate_vector_store(chunks, embeddings)

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with POLICY_CHUNKS_PATH.open(
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            chunks,
            file,
            indent=4,
            ensure_ascii=False
        )

    np.save(
        POLICY_EMBEDDINGS_PATH,
        embeddings,
        allow_pickle=False
    )


def load_vector_store():
    """Load and validate the persisted policy store."""

    with POLICY_CHUNKS_PATH.open(
        "r",
        encoding="utf-8"
    ) as file:
        chunks = json.load(file)

    embeddings = np.load(
        POLICY_EMBEDDINGS_PATH,
        allow_pickle=False
    )

    validate_vector_store(chunks, embeddings)

    return {
        "chunks": chunks,
        "embeddings": embeddings
    }

def cosine_sim(a, b):
    """Calculate cosine similarity between two vectors."""

    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)

    if a.ndim != 1 or b.ndim != 1:
        raise ValueError("Expected one-dimensional vectors")

    if a.shape != b.shape:
        raise ValueError("Vector dimensions must match")

    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Vectors contain invalid values")

    magnitude_a = np.linalg.norm(a)
    magnitude_b = np.linalg.norm(b)

    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0

    dot_product = np.dot(a, b)

    similarity = dot_product / (
        magnitude_a * magnitude_b
    )

    return float(similarity)


def embed_query(query):
    """Convert a customer question into a semantic vector."""

    if not isinstance(query, str):
        raise TypeError("Query must be a string")

    if not query.strip():
        raise ValueError("Query cannot be empty")

    model = get_embedding_model()

    embedding = model.encode(
        query,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    assert embedding.shape == (EMBEDDING_DIM,)

    assert np.isfinite(embedding).all()

    assert np.isclose(
        np.linalg.norm(embedding),
        1.0
    )

    return embedding


def retrieve(query, k=TOP_K, store=None):
    """
    Retrieve the top-K most semantically relevant
    policy chunks for a customer question.
    """

    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError("k must be an integer")

    if k <= 0:
        raise ValueError("k must be positive")

    query_embedding = embed_query(query)

    if store is None:
        store = load_vector_store()

    chunks = store["chunks"]
    embeddings = store["embeddings"]

    validate_vector_store(chunks, embeddings)

    results = []

    for i, chunk in enumerate(chunks):

        score = cosine_sim(
            query_embedding,
            embeddings[i]
        )

        result = {
            **chunk,
            "score": score
        }

        results.append(result)

    ranked_results = sorted(
        results,
        key=lambda item: item["score"],
        reverse=True
    )

    return ranked_results[:k]


def extract_keywords(text):
    """Extract distinct non-stopword tokens."""

    if not isinstance(text, str):
        raise TypeError("Text must be a string")

    tokens = re.findall(
        r"\b\w+\b",
        text.lower()
    )

    keywords = {
        word
        for word in tokens
        if word not in ENGLISH_STOP_WORDS
    }

    return keywords


def keyword_retrieve(query, k=TOP_K, chunks=None):
    """Retrieve chunks using exact keyword overlap."""

    if not isinstance(query, str):
        raise TypeError("Query must be a string")

    if not query.strip():
        raise ValueError("Query cannot be empty")

    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError("k must be an integer")

    if k <= 0:
        raise ValueError("k must be positive")

    if chunks is None:
        chunks = chunk_by_section(load_policies())

    if not chunks:
        raise ValueError("Chunk collection is empty")

    query_keywords = extract_keywords(query)

    results = []

    for chunk in chunks:

        document_words = set(
            re.findall(
                r"\b\w+\b",
                chunk["text"].lower()
            )
        )

        matching_words = query_keywords & document_words

        result = {
            **chunk,
            "matched_words": sorted(matching_words),
            "score": len(matching_words)
        }

        results.append(result)

    ranked_results = sorted(
        results,
        key=lambda item: item["score"],
        reverse=True
    )

    return ranked_results[:k]


def is_policy_match(result, expected_policy):
    """Check whether a retrieved chunk matches a policy."""

    if "policy_ids" in result:
        return expected_policy in result["policy_ids"]

    return result["policy_id"] == expected_policy


def hit_at_k(results, expected_policy, k):
    """Return 1 if the expected policy occurs in the top K."""

    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError("k must be an integer")

    if k <= 0:
        raise ValueError("k must be positive")

    hit = any(
        is_policy_match(result, expected_policy)
        for result in results[:k]
    )

    return int(hit)


def evaluate_retrieval(evaluation_questions, store, fixed_store):
    """Evaluate semantic and keyword retrieval methods."""

    evaluation_records = []

    for question_id, (question, expected) in enumerate(
        evaluation_questions, start=1
    ):
        section_results = retrieve(question, k=3, store=store)

        fixed_results = retrieve(question, k=3, store=fixed_store)

        keyword_results = keyword_retrieve(
            question, k=3, chunks=store["chunks"]
        )

        record = {
            "question_id": question_id,
            "question": question,
            "expected_policy": expected,

            "section_top1": section_results[0]["chunk_id"],
            "section_top1_score": section_results[0]["score"],
            "section_top3": [r["chunk_id"] for r in section_results],
            "section_hit1": hit_at_k(section_results, expected, 1),
            "section_hit3": hit_at_k(section_results, expected, 3),

            "fixed_top1": fixed_results[0]["chunk_id"],
            "fixed_top1_policies": fixed_results[0]["policy_ids"],
            "fixed_top1_score": fixed_results[0]["score"],
            "fixed_top3": [r["chunk_id"] for r in fixed_results],
            "fixed_hit1": hit_at_k(fixed_results, expected, 1),
            "fixed_hit3": hit_at_k(fixed_results, expected, 3),

            "keyword_top1": keyword_results[0]["chunk_id"],
            "keyword_top1_score": keyword_results[0]["score"],
            "keyword_top1_matches": keyword_results[0]["matched_words"],
            "keyword_top3": [r["chunk_id"] for r in keyword_results],
            "keyword_hit1": hit_at_k(keyword_results, expected, 1),
            "keyword_hit3": hit_at_k(keyword_results, expected, 3)
        }

        evaluation_records.append(record)

        print("Evaluated question", question_id, "-", expected)

    return evaluation_records

def summarise_retrieval(results_df):
    """Calculate overall Hit@1 and Hit@3 performance."""

    summary_records = []

    total = len(results_df)

    if total == 0:
        raise ValueError("Evaluation results are empty")

    for method in ["section", "fixed", "keyword"]:

        hit1_count = int(
            results_df[f"{method}_hit1"].sum()
        )

        hit3_count = int(
            results_df[f"{method}_hit3"].sum()
        )

        summary_records.append({
            "method": method,
            "hit1_count": hit1_count,
            "hit1_percent": round(hit1_count / total * 100, 2),
            "hit3_count": hit3_count,
            "hit3_percent": round(hit3_count / total * 100, 2),
            "total_questions": total
        })

    return pd.DataFrame(summary_records)


def analyse_vocabulary_gap(question, expected_policy, chunks):
    """Inspect keyword evidence for an expected policy."""

    query_keywords = extract_keywords(question)

    expected_chunk = next(
        chunk
        for chunk in chunks
        if chunk["policy_id"] == expected_policy
    )

    policy_words = set(
        re.findall(
            r"\b\w+\b",
            expected_chunk["text"].lower()
        )
    )

    matched_words = query_keywords & policy_words

    unmatched_words = query_keywords - policy_words

    return {
        "question": question,
        "expected_policy": expected_policy,
        "query_keywords": sorted(query_keywords),
        "matched_words": sorted(matched_words),
        "unmatched_words": sorted(unmatched_words),
        "expected_keyword_score": len(matched_words),
        "policy_text": expected_chunk["text"]
    }



def answer(query):
    """Return a policy-grounded answer or an exact refusal."""

    chunks = retrieve(query, k=TOP_K)

    if not chunks or chunks[0]["score"] < MIN_SCORE:
        chunks = []

    prompt = build_prompt(query, chunks)

    response = mock_llm(prompt)

    return response
