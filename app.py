
import logging

from fastapi import FastAPI, HTTPException

from src.text import classify_ticket
from src.schemas import TriageRequest, TriageResponse
from threading import Lock

from src.memory import Memory
from src.agent import run_agent
from src.schemas import AskRequest, AskResponse

from src.schemas import (
    HealthResponse,
    RiskRequest,
    RiskResponse
)

from src.predict import predict_one, RISK_THRESHOLD


logger = logging.getLogger(__name__)


app = FastAPI(
    title="Swiggy Care Co-pilot",
    description="AI-powered customer support API",
    version="1.0.0"
)

MODEL_VERSION = "v2"
sessions: dict[str, Memory] = {}

agent_lock = Lock()


@app.get("/health", response_model=HealthResponse)
def health():
    """Return API health status and model version."""

    return {
        "status": "ok",
        "model_version": MODEL_VERSION
    }


@app.post("/predict-risk", response_model=RiskResponse)
def predict_risk(request: RiskRequest):
    """Predict the probability of a refund request."""

    try:
        order_dict = request.model_dump()

        probability = predict_one(order_dict)

        return RiskResponse(
            risk_probability=probability,
            risk_threshold=RISK_THRESHOLD,
            is_risky=probability >= RISK_THRESHOLD
        )

    except ValueError as error:
        if str(error).startswith("Unknown customer ID:"):
            raise HTTPException(
                status_code=404,
                detail=str(error)
            ) from error

        logger.exception("Risk prediction failed")

        raise HTTPException(
            status_code=500,
            detail="Risk prediction failed"
        ) from error

    except Exception as error:
        logger.exception("Unexpected prediction error")

        raise HTTPException(
            status_code=500,
            detail="Internal prediction error"
        ) from error


@app.post("/triage", response_model=TriageResponse)
def triage(request: TriageRequest):
    """Classify a customer support ticket."""

    try:
        category, confidence = classify_ticket(
            request.text
        )

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        ) from error

    return TriageResponse(
        category=category,
        confidence=confidence
    )


def get_session(session_id: str) -> Memory:
    """Retrieve an existing session or create a new one."""

    if session_id not in sessions:
        sessions[session_id] = Memory()

    return sessions[session_id]


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    """Answer a customer query using session-based memory."""

    try:
        with agent_lock:
            session = get_session(request.session_id)

            result = run_agent(
                request.message,
                session
            )

            return AskResponse(
                answer=result["answer"],
                trace=result["trace"]
            )

    except Exception as error:
        logger.exception("Agent execution failed")

        raise HTTPException(
            status_code=500,
            detail="Customer support agent failed"
        ) from error
