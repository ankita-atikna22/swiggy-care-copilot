import pandas as pd
import joblib
from pathlib import Path

from src.features import build_features
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODELS_DIR = PROJECT_ROOT / "models"

SEGMENTS_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "customer_segments.csv"
)

RISK_THRESHOLD = 0.2
def load_model(version="v2"):
    if version not in ["v1", "v2"]:
        raise ValueError("Model version must be v1 or v2")

    model_path = MODELS_DIR / f"model_{version}.pkl"

    model = joblib.load(model_path)

    return model
def predict_one(order_dict):
    order_df = pd.DataFrame([order_dict])

    if "refund_requested" in order_df.columns:
        raise ValueError("Inference input must not contain the target")

    if order_df["items_count"].iloc[0] <= 0:
        raise ValueError("Items count must be positive")

    if order_df["promised_eta_min"].iloc[0] <= 0:
        raise ValueError("Promised ETA must be positive")

    features_df = build_features(order_df)

    segment_mapping = pd.read_csv(SEGMENTS_PATH)

    customer_id = order_dict["customer_id"]

    customer_segment = segment_mapping.loc[
        segment_mapping["customer_id"] == customer_id,
        "segment"
    ]

    if customer_segment.empty:
        raise ValueError(f"Unknown customer ID: {customer_id}")

    features_df["segment"] = int(customer_segment.iloc[0])

    features_df["segment"] = pd.Categorical(
        features_df["segment"],
        categories=[0, 1, 2]
    )

    features_df = pd.get_dummies(
        features_df,
        columns=["segment"],
        dtype=int
    )

    model = load_model("v2")

    expected_features = list(model.feature_names_in_)

    missing_features = [
        col for col in expected_features
        if col not in features_df.columns
    ]

    if missing_features:
        raise ValueError(f"Missing features: {missing_features}")

    X = features_df[expected_features]

    if X.isnull().any().any():
        raise ValueError("Missing values in model features")

    risk_probability = float(model.predict_proba(X)[0, 1])

    return risk_probability

def predict_batch(input_csv, output_csv):
    """Predict refund risk for a CSV file of cleaned orders."""

    orders = pd.read_csv(input_csv)

    if orders.empty:
        raise ValueError("Input CSV contains no orders")

    order_df = orders.drop(
        columns=["refund_requested"],
        errors="ignore"
    )

    if (order_df["items_count"] <= 0).any():
        raise ValueError("Items count must be positive")

    if (order_df["promised_eta_min"] <= 0).any():
        raise ValueError("Promised ETA must be positive")

    features_df = build_features(order_df)

    segment_mapping = pd.read_csv(SEGMENTS_PATH)

    features_df = features_df.merge(
        segment_mapping,
        on="customer_id",
        how="left",
        validate="many_to_one"
    )

    if features_df["segment"].isnull().any():
        raise ValueError("Unknown customer ID in batch")

    features_df["segment"] = pd.Categorical(
        features_df["segment"],
        categories=[0, 1, 2]
    )

    features_df = pd.get_dummies(
        features_df,
        columns=["segment"],
        dtype=int
    )

    model = load_model("v2")

    expected_features = list(model.feature_names_in_)

    missing_features = [
        col for col in expected_features
        if col not in features_df.columns
    ]

    if missing_features:
        raise ValueError(f"Missing features: {missing_features}")

    X = features_df[expected_features]

    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Invalid values in model features")

    probabilities = model.predict_proba(X)[:, 1].astype(float)

    results = pd.DataFrame({
        "order_id": order_df["order_id"].to_numpy(),
        "risk_probability": probabilities,
        "is_risky": probabilities >= RISK_THRESHOLD
    })

    results.to_csv(output_csv, index=False)

    return results