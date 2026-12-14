import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from nltk.stem import PorterStemmer
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import json
import torch

from functools import lru_cache
from torch import nn
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import LabelEncoder

from sklearn.feature_extraction.text import (
    CountVectorizer,
    TfidfVectorizer
)
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TICKETS_PATH = PROJECT_ROOT / "data/raw/tickets.csv"

MODELS_DIR = PROJECT_ROOT / "models"

TEXT_REPORT_PATH = PROJECT_ROOT / "docs/text_report.md"

RANDOM_STATE = 42

TEST_SIZE = 0.2

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384
HIDDEN_DIM = 128
NUM_CLASSES = 6
DROPOUT_RATE = 0.2
MLP_LEARNING_RATE = 0.001
MLP_EPOCHS = 100

MLP_MODEL_PATH = MODELS_DIR / "ticket_mlp_v1.pt"
MLP_CONFIG_PATH = MODELS_DIR / "ticket_mlp_v1_config.json"

NEGATION_WORDS = {
    "not",
    "no",
    "never",
    "nor",
    "nothing",
    "nobody",
    "none",
    "neither",
    "nowhere",
    "cannot",
    "without"
}
STOP_WORDS = set(ENGLISH_STOP_WORDS) - NEGATION_WORDS

STEMMER = PorterStemmer()


def clean_text(s):
    """Clean a customer message and return word tokens."""

    # 1. Convert to lowercase
    s = s.lower()

    # 2. Remove web addresses
    s = re.sub(r"https?://\S+|www\.\S+", " ", s)

    # 3. Remove user mentions
    s = re.sub(r"@\w+", " ", s)

    # 4. Remove order references
    s = re.sub(r"\b(?:order\s+)?#?ord\d{6}\b", " ", s)

    # 5. Remove hashtags
    s = re.sub(r"#\w+", " ", s)

    # 6. Remove punctuation and digits
    s = re.sub(r"[^a-z\s]", " ", s)

    # 7. Tokenise into words
    tokens = s.split()

    return tokens

def preprocess(s):
    """Clean text, remove stop words and apply stemming."""

    tokens = clean_text(s)

    filtered_tokens = [
        word for word in tokens
        if word not in STOP_WORDS
    ]

    stemmed_tokens = [
        STEMMER.stem(word)
        for word in filtered_tokens
    ]

    return stemmed_tokens

def tfidf_manual(corpus, doc_index, term):
    """Calculate TF-IDF using unsmoothed TF and IDF."""

    document_tokens = corpus[doc_index].split()

    if not document_tokens:
        return 0.0

    term_count = document_tokens.count(term)

    tf = term_count / len(document_tokens)

    N = len(corpus)

    df = sum(
        1 for doc in corpus
        if term in doc.split()
    )

    if df == 0:
        return 0.0

    idf = math.log(N / df)

    return tf * idf

def preprocess_to_string(text):
    """Preprocess a customer message into a token string."""
    return " ".join(preprocess(text))

def split_tickets(tickets):
    """Create a reproducible stratified ticket split."""

    X = tickets["ticket_text"]
    y = tickets["category"]

    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )
def build_tfidf_pipeline():
    """Build a text classification pipeline."""

    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                preprocessor=preprocess_to_string,
                tokenizer=str.split,
                token_pattern=None,
                lowercase=False
            )
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                random_state=RANDOM_STATE
            )
        )
    ])

def train_tfidf_classifier(X_train, y_train):
    """Train the TF-IDF Logistic Regression classifier."""

    pipeline = build_tfidf_pipeline()

    pipeline.fit(X_train, y_train)

    return pipeline

def evaluate_ticket_predictions(
    y_true, y_pred, labels
):
    """Calculate multiclass classification metrics."""

    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).T

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=labels
    )

    cm_df = pd.DataFrame(
        cm,
        index=labels,
        columns=labels
    )

    macro_f1 = f1_score(
        y_true,
        y_pred,
        labels=labels,
        average="macro",
        zero_division=0
    )

    return {
        "classification_report": report_df,
        "confusion_matrix": cm_df,
        "macro_f1": macro_f1
    }

def save_tfidf_classifier(pipeline):
    """Save the fitted ticket classification pipeline."""

    MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    path = MODELS_DIR / "ticket_tfidf_v1.pkl"

    joblib.dump(pipeline, path)

    return path

@lru_cache(maxsize=1)
def get_embedding_model():
    return SentenceTransformer(
        EMBEDDING_MODEL_NAME,
        device="cpu"
    )

def lightly_clean_text(text):
    return " ".join(clean_text(text))

def encode_tickets(texts, show_progress=False):
    cleaned_texts = [
        lightly_clean_text(text)
        for text in texts
    ]

    model = get_embedding_model()

    embeddings = model.encode(
        cleaned_texts,
        batch_size=32,
        show_progress_bar=show_progress,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    assert embeddings.shape == (
        len(cleaned_texts),
        EMBEDDING_DIM
    )

    assert np.isfinite(embeddings).all()

    return embeddings

def build_ticket_mlp():
    return nn.Sequential(
        nn.Linear(EMBEDDING_DIM, HIDDEN_DIM),
        nn.ReLU(),
        nn.Dropout(p=DROPOUT_RATE),
        nn.Linear(HIDDEN_DIM, NUM_CLASSES)
    )

def train_ticket_mlp(
    X_train_embeddings,
    y_train,
    epochs=MLP_EPOCHS,
    learning_rate=MLP_LEARNING_RATE
):
    torch.manual_seed(RANDOM_STATE)

    X_tensor = torch.tensor(
        X_train_embeddings,
        dtype=torch.float32
    )

    label_encoder = LabelEncoder()

    y_encoded = label_encoder.fit_transform(
        y_train
    )

    y_tensor = torch.tensor(
        y_encoded,
        dtype=torch.long
    )

    assert X_tensor.ndim == 2
    assert X_tensor.shape[1] == EMBEDDING_DIM
    assert len(X_tensor) == len(y_tensor)
    assert len(label_encoder.classes_) == NUM_CLASSES

    model = build_ticket_mlp()

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    history = []

    model.train()

    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        logits = model(X_tensor)
        loss = criterion(logits, y_tensor)
        loss.backward()
        optimizer.step()

        history.append({
            "epoch": epoch,
            "loss": loss.item()
        })

        if epoch % 10 == 0:
            print(
                f"Epoch {epoch}/{epochs} "
                f"| Loss: {loss.item():.6f}"
            )

    model.eval()

    return (
        model,
        label_encoder,
        pd.DataFrame(history)
    )

@lru_cache(maxsize=1)
def load_ticket_mlp():
    with MLP_CONFIG_PATH.open(
        "r",
        encoding="utf-8"
    ) as f:
        config = json.load(f)

    assert config["input_dim"] == EMBEDDING_DIM
    assert config["hidden_dim"] == HIDDEN_DIM
    assert config["output_dim"] == NUM_CLASSES
    assert config["dropout"] == DROPOUT_RATE
    assert config["embedding_model"] == EMBEDDING_MODEL_NAME
    assert config["normalize_embeddings"] is True
    assert config["preprocessing"] == "clean_text"
    assert len(config["classes"]) == NUM_CLASSES

    model = build_ticket_mlp()

    state_dict = torch.load(
        MLP_MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state_dict)

    model.eval()

    return model, config

def predict_ticket_mlp(text):
    if not isinstance(text, str):
        raise TypeError("Ticket text must be a string")

    if not lightly_clean_text(text):
        raise ValueError("Ticket text cannot be empty")

    model, config = load_ticket_mlp()

    embeddings = encode_tickets([text])

    input_tensor = torch.tensor(
        embeddings,
        dtype=torch.float32
    )

    with torch.no_grad():
        logits = model(input_tensor)

        probabilities = torch.softmax(
            logits,
            dim=1
        )

    predicted_index = probabilities.argmax(
        dim=1
    ).item()

    category = config["classes"][predicted_index]

    confidence = probabilities[
        0, predicted_index
    ].item()

    return category, confidence

def classify_ticket(text: str) -> tuple[str, float]:
    """
    Classify a customer support ticket using the
    selected MiniLM + MLP classifier.

    Returns:
        tuple: Predicted category and confidence.
    """
    return predict_ticket_mlp(text)

