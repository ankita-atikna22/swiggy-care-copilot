from pathlib import Path
import re

import pandas as pd

from src.predict import predict_one, RISK_THRESHOLD
from src.rag import retrieve

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ORDERS_PATH = (
    PROJECT_ROOT / "data/processed/orders_clean.csv"
)

ORDER_ID_PATTERN = r"ORD[0-9]{6}"

DELAY_POLICY_ID = "P01"

DELAY_THRESHOLD_LOW = 30
DELAY_THRESHOLD_HIGH = 60

COMPENSATION_LOW_INR = 50
COMPENSATION_HIGH_INR = 100

def is_valid_order_id(order_id):
    """Check whether an order ID has the required format."""

    if not isinstance(order_id, str):
        return False

    return bool(
        re.fullmatch(ORDER_ID_PATTERN, order_id)
    )


def get_order_details(order_id):
    """Retrieve order details and calculate delivery delay."""

    if not is_valid_order_id(order_id):
        return {"error": "Invalid order ID format."}

    orders = pd.read_csv(ORDERS_PATH)

    matching_order = orders.loc[
        orders["order_id"] == order_id
    ]

    if matching_order.empty:
        return {"error": f"Order {order_id} not found."}

    row = matching_order.iloc[0]

    promised = int(row["promised_eta_min"])
    actual = int(row["actual_delivery_min"])

    delay = actual - promised

    return {
        "order_id": str(row["order_id"]),
        "city": str(row["city"]),
        "payment_mode": str(row["payment_mode"]),
        "promised_eta_min": promised,
        "actual_delivery_min": actual,
        "delay_min": delay,
        "order_value_inr": int(row["order_value_inr"]),
        "membership_level": str(row["membership_level"])
    }


def calculate_delay_compensation(delay_min):
    """Calculate wallet compensation using policy P01."""

    if delay_min >= DELAY_THRESHOLD_HIGH:
        return COMPENSATION_HIGH_INR

    elif delay_min >= DELAY_THRESHOLD_LOW:
        return COMPENSATION_LOW_INR

    else:
        return 0


def check_delay_compensation(order_id):
    """Determine an order's wallet compensation under P01."""

    details = get_order_details(order_id)

    if "error" in details:
        return details

    delay_min = details["delay_min"]

    compensation = calculate_delay_compensation(delay_min)

    return {
        "order_id": details["order_id"],
        "delay_min": delay_min,
        "compensation_inr": compensation,
        "policy_id": DELAY_POLICY_ID
    }


def predict_refund_risk(order_id):
    """Predict refund request risk for an existing order."""

    if not is_valid_order_id(order_id):
        return {"error": "Invalid order ID format."}

    orders = pd.read_csv(ORDERS_PATH)

    matching_order = orders.loc[
        orders["order_id"] == order_id
    ]

    if matching_order.empty:
        return {"error": f"Order {order_id} not found."}

    order_record = matching_order.iloc[0].to_dict()

    order_record.pop("refund_requested", None)

    probability = float(predict_one(order_record))

    is_risky = probability >= RISK_THRESHOLD

    return {
        "order_id": order_id,
        "risk_probability": probability,
        "risk_threshold": float(RISK_THRESHOLD),
        "is_risky": bool(is_risky)
    }

def search_policy(query):
    """Retrieve the three most relevant policy chunks."""

    if not isinstance(query, str):
        return {"error": "Query must be a string."}

    if not query.strip():
        return {"error": "Query cannot be empty."}

    results = retrieve(query, k=3)

    return {
        "query": query,
        "results": results
    }
