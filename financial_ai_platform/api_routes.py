"""
API Service Layer - REST API for the Financial AI Platform.
Exposes audit, fraud, anomalies, risk scores, and natural language query endpoints.
"""
import logging
from datetime import datetime, timedelta
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, Header, Request
from fastapi.responses import JSONResponse
from jose import JWTError, jwt
from passlib.context import CryptContext
from pydantic import BaseModel

from audit_engine import get_audit_engine
from config import get_settings
from data_profiler import get_data_profiler
from fraud_graph_engine import get_fraud_graph_engine
from fraud_ml_engine import get_fraud_ml_engine
from learning_engine import get_learning_engine
from llm_financial_agent import get_llm_financial_agent
from risk_scoring_engine import get_risk_scoring_engine
from schema_intelligence import get_schema_intelligence

logger = logging.getLogger(__name__)

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

router = APIRouter(prefix="/ai", tags=["Financial AI"])


# --- Security ---
def create_access_token(subject: str) -> str:
    settings = get_settings()
    expire = datetime.utcnow() + timedelta(minutes=settings.api_token_expire_minutes)
    to_encode = {"sub": subject, "exp": expire}
    return jwt.encode(to_encode, settings.api_secret_key, algorithm="HS256")


def verify_token(authorization: Optional[str] = Header(None)) -> str:
    if not authorization:
        raise HTTPException(status_code=401, detail="Missing Authorization header")
    try:
        scheme, token = authorization.split()
        if scheme.lower() != "bearer":
            raise HTTPException(status_code=401, detail="Invalid authorization scheme")
        settings = get_settings()
        payload = jwt.decode(token, settings.api_secret_key, algorithms=["HS256"])
        return payload.get("sub", "")
    except JWTError:
        raise HTTPException(status_code=401, detail="Invalid or expired token")


# Optional: use dependency for protected routes
async def get_current_user(authorization: Optional[str] = Header(None)) -> str:
    return verify_token(authorization)


# --- Request/Response Models ---
class QueryRequest(BaseModel):
    query: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


# --- Logging middleware logic ---
def log_analysis_activity(endpoint: str, user: str, result: Any) -> None:
    logger.info(
        "AI_ACTIVITY: endpoint=%s user=%s timestamp=%s",
        endpoint,
        user or "anonymous",
        datetime.utcnow().isoformat(),
    )


# --- Routes ---
@router.get("/audit-report", response_class=JSONResponse)
async def get_audit_report(authorization: Optional[str] = Header(None)):
    """
    Get autonomous accounting audit report.
    Includes debit/credit imbalances, duplicates, negative balances, and recommendations.
    """
    try:
        verify_token(authorization)
    except HTTPException:
        pass  # Allow unauthenticated for demo; in production, remove this try/except
    engine = get_audit_engine()
    report = engine.run_full_audit()
    log_analysis_activity("/ai/audit-report", None, report)
    return JSONResponse(content=report)


@router.get("/fraud-detection", response_class=JSONResponse)
async def get_fraud_detection(authorization: Optional[str] = Header(None)):
    """
    Get graph-based fraud detection results.
    Includes circular flows, fraud rings, coordinated withdrawals, risk scores.
    """
    try:
        verify_token(authorization)
    except HTTPException:
        pass
    engine = get_fraud_graph_engine()
    result = engine.run_full_analysis()
    log_analysis_activity("/ai/fraud-detection", None, result)
    return JSONResponse(content=result)


@router.get("/anomalies", response_class=JSONResponse)
async def get_anomalies(authorization: Optional[str] = Header(None)):
    """
    Get ML-detected anomalies and high-risk transactions.
    Uses Isolation Forest and DBSCAN.
    """
    try:
        verify_token(authorization)
    except HTTPException:
        pass
    engine = get_fraud_ml_engine()
    result = engine.run_full_analysis()
    log_analysis_activity("/ai/anomalies", None, result)
    return JSONResponse(content=result)


@router.get("/risk-scores", response_class=JSONResponse)
async def get_risk_scores(authorization: Optional[str] = Header(None)):
    """
    Get financial risk scores for transactions, members, accounts.
    Includes SACCO stability score.
    """
    try:
        verify_token(authorization)
    except HTTPException:
        pass
    engine = get_risk_scoring_engine()
    result = engine.get_all_risk_scores()
    log_analysis_activity("/ai/risk-scores", None, result)
    return JSONResponse(content=result)


@router.get("/financial-health", response_class=JSONResponse)
async def get_financial_health(authorization: Optional[str] = Header(None)):
    """
    Get overall SACCO financial health/stability score (0-100).
    """
    try:
        verify_token(authorization)
    except HTTPException:
        pass
    engine = get_risk_scoring_engine()
    score = engine.compute_sacco_stability_score()
    result = {"sacco_stability_score": score, "timestamp": datetime.utcnow().isoformat()}
    log_analysis_activity("/ai/financial-health", None, result)
    return JSONResponse(content=result)


@router.post("/query", response_class=JSONResponse)
async def natural_language_query(
    request: QueryRequest,
    authorization: Optional[str] = Header(None),
):
    """
    Natural language financial query.
    Examples: "Show suspicious transactions", "Which members have high fraud risk?",
    "Are there accounting inconsistencies?"
    """
    try:
        verify_token(authorization)
    except HTTPException:
        pass
    agent = get_llm_financial_agent()
    result = agent.query(request.query)
    log_analysis_activity("/ai/query", None, result)
    return JSONResponse(content=result)


@router.get("/schema", response_class=JSONResponse)
async def get_schema(authorization: Optional[str] = Header(None)):
    """Get discovered database schema and financial entity mappings."""
    try:
        verify_token(authorization)
    except HTTPException:
        pass
    schema = get_schema_intelligence()
    result = schema.discover_schema()
    return JSONResponse(content=result)


@router.get("/profiles", response_class=JSONResponse)
async def get_profiles(authorization: Optional[str] = Header(None)):
    """Get data profiling results (amount distributions, patterns)."""
    try:
        verify_token(authorization)
    except HTTPException:
        pass
    profiler = get_data_profiler()
    profiler.run_full_profiling()
    return JSONResponse(content=profiler.get_profiles())


@router.post("/token", response_model=TokenResponse)
async def create_token(subject: str = "api_user"):
    """Create API token for authentication. In production, validate credentials first."""
    token = create_access_token(subject)
    return TokenResponse(access_token=token)
