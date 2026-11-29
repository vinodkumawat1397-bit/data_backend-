"""FastAPI application entrypoint for Intelligent Data Science & EDA Platform."""

import time
from collections import defaultdict
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api import (
    ai,
    cleaning,
    dataset,
    eda,
    hypotheses,
    hypothesis_testing,
    machine_learning,
    model_evaluation,
    reports,
    statistics,
    upload,
)
from app.config import get_settings
from app.database import init_db

settings = get_settings()

# Simple in-memory sliding-window rate limiter for expensive AI/ML endpoints
_rate_buckets: dict[str, list[float]] = defaultdict(list)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings.ensure_storage_dirs()
    init_db()
    yield


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=(
        "Interactive Exploratory Data Analysis, Data Cleaning, Statistical Hypothesis Testing, "
        "Machine Learning, and Gemini AI Interpretation Platform."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def security_and_rate_limit_middleware(request: Request, call_next):
    path = request.url.path
    # Rate limit expensive AI & ML endpoints (60 req/min per IP)
    if path.startswith("/api/ai/") or path.startswith("/api/ml/train") or path.startswith("/api/ml/tune"):
        client_ip = request.client.host if request.client else "unknown"
        now = time.time()
        bucket = [t for t in _rate_buckets[client_ip] if now - t < 60.0]
        if len(bucket) >= 60:
            return JSONResponse(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                content={"detail": "Rate limit exceeded for AI/ML operations. Please wait a moment."},
            )
        bucket.append(now)
        _rate_buckets[client_ip] = bucket

    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    return response


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    if settings.DEBUG:
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": f"Internal server error: {type(exc).__name__}: {str(exc)[:300]}"},
        )
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "An unexpected internal error occurred. Please try again."},
    )


@app.get("/api/health", tags=["System"])
def health_check():
    """Return service health and non-sensitive configuration status."""
    return {
        "status": "healthy",
        "app_name": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "gemini_configured": settings.gemini_configured,
        "gemini_model": settings.GEMINI_MODEL,
        "max_upload_size_mb": settings.MAX_UPLOAD_SIZE_MB,
    }


app.include_router(upload.router)
app.include_router(dataset.router)
app.include_router(cleaning.router)
app.include_router(eda.router)
app.include_router(statistics.router)
app.include_router(hypotheses.router)
app.include_router(hypothesis_testing.router)
app.include_router(machine_learning.router)
app.include_router(model_evaluation.router)
app.include_router(ai.router)
app.include_router(reports.router)
