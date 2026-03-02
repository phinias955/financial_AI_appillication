"""
Financial AI Platform - Main Entry Point
Bank-Grade Financial Intelligence and Fraud Detection for SACCO platforms.
"""
import logging
import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api_routes import router
from config import get_settings
from database_engine import get_db_engine
from learning_engine import get_learning_engine

# Configure logging
logging.basicConfig(
    level=getattr(logging, get_settings().log_level.upper(), logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown logic."""
    # Startup
    logger.info("Financial AI Platform starting...")
    
    # Test database connection
    if get_db_engine().test_connection():
        logger.info("Database connection verified (read-only)")
    else:
        logger.warning("Database connection failed - some features may be unavailable")
    
    # Start learning engine scheduler (optional - can be disabled for lighter deployments)
    try:
        get_learning_engine().start_scheduler()
    except Exception as e:
        logger.warning("Learning engine scheduler not started: %s", e)
    
    yield
    
    # Shutdown
    logger.info("Financial AI Platform shutting down...")
    try:
        get_learning_engine().stop_scheduler()
    except Exception:
        pass


app = FastAPI(
    title="Financial AI Platform",
    description="Bank-Grade Financial Intelligence and Fraud Detection for SACCO",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS
settings = get_settings()
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins.split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)


@app.get("/")
async def root():
    """Health check and platform info."""
    return {
        "name": "Financial AI Platform",
        "version": "1.0.0",
        "status": "operational",
        "description": "Bank-Grade Financial Intelligence and Fraud Detection",
        "endpoints": {
            "/ai/audit-report": "Autonomous accounting audit",
            "/ai/fraud-detection": "Graph-based fraud detection",
            "/ai/anomalies": "ML anomaly detection",
            "/ai/risk-scores": "Financial risk scores",
            "/ai/financial-health": "SACCO stability score",
            "/ai/query": "Natural language financial queries (POST)",
            "/docs": "API documentation",
        },
    }


@app.get("/health")
async def health():
    """Health check for load balancers."""
    db_ok = get_db_engine().test_connection()
    return {"status": "healthy" if db_ok else "degraded", "database": "ok" if db_ok else "error"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
