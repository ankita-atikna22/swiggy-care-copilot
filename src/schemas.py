
"""Request and response schemas for the customer support API."""

from typing import Literal, Any

from pydantic import BaseModel, Field, ConfigDict

from datetime import datetime
from pydantic import field_validator

class HealthResponse(BaseModel):
    """Response returned by the health endpoint."""

    status: Literal["ok"]
    model_version: str


class TriageRequest(BaseModel):
    """Customer ticket submitted for classification."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True
    )

    text: str = Field(min_length=1, max_length=2000)


class TriageResponse(BaseModel):
    """Predicted ticket category and confidence."""

    category: Literal[
        "app_or_account",
        "food_quality",
        "late_delivery",
        "payment_failure",
        "refund_status",
        "wrong_or_missing_item"
    ]

    confidence: float = Field(ge=0, le=1)


class AskRequest(BaseModel):
    """Customer message and conversation identifier."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True
    )

    message: str = Field(min_length=1, max_length=2000)
    session_id: str = Field(min_length=1, max_length=100)


class AskResponse(BaseModel):
    """Customer support answer and agent execution trace."""

    answer: str
    trace: list[dict[str, Any]]



class RiskRequest(BaseModel):
    """Cleaned order information required for risk prediction."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
        str_strip_whitespace=True
    )

    order_id: str = Field(pattern=r"^ORD[0-9]{6}$")
    customer_id: str = Field(pattern=r"^C[0-9]{4}$")
    order_date: str = Field(pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")
    order_hour: int = Field(ge=0, le=23)

    city: Literal[
        "Bengaluru",
        "Chennai",
        "Coimbatore",
        "Delhi",
        "Hyderabad",
        "Indore",
        "Jaipur",
        "Lucknow",
        "Mumbai",
        "Pune"
    ]

    city_tier: Literal["Metro", "Tier-2"]

    cuisine_category: Literal[
        "Biryani",
        "Chinese",
        "Desserts",
        "Fast Food",
        "North Indian",
        "South Indian"
    ]

    membership_level: Literal["Basic", "Silver", "Gold"]

    payment_mode: Literal[
        "Card",
        "Cash on Delivery",
        "UPI",
        "Wallet"
    ]

    weather: Literal["Clear", "Rain"]

    items_count: int = Field(gt=0)
    order_value_inr: float = Field(gt=0)
    delivery_distance_km: float = Field(gt=0)
    promised_eta_min: int = Field(gt=0)
    actual_delivery_min: int = Field(gt=0)
    restaurant_rating: float = Field(ge=0, le=5)
    customer_age: float = Field(ge=18, le=120)
    customer_tenure_days: int = Field(ge=0)
    orders_last_90d: int = Field(ge=0)
    avg_order_value_inr: float = Field(gt=0)
    is_high_value_order: bool

    @field_validator("order_date")
    @classmethod
    def validate_order_date(cls, value):
        """Reject impossible calendar dates."""

        try:
            datetime.strptime(value, "%Y-%m-%d")
        except ValueError:
            raise ValueError("Invalid calendar date")

        return value


class RiskResponse(BaseModel):
    """Refund risk prediction returned to the client."""

    risk_probability: float = Field(ge=0, le=1)
    risk_threshold: float = Field(ge=0, le=1)
    is_risky: bool
