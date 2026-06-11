"""
FinSight RAG — FastAPI Main Application
Rate limiting, CORS, input sanitization, request timing, and startup.
"""
import os
import re
import time
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from loguru import logger
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

load_dotenv()

# Rate limiter: 60 req/min per IP
limiter = Limiter(key_func=get_remote_address)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup/shutdown events."""
    logger.info("🚀 FinSight RAG starting up...")
    
    # Initialize database tables
    try:
        from db.connection import create_tables
        await create_tables()
        logger.success("✓ Database tables ready")
    except Exception as e:
        logger.error(f"DB initialization failed: {e}")

    yield
    logger.info("FinSight RAG shutting down...")


# Create FastAPI app
app = FastAPI(
    title="FinSight RAG API",
    description="Financial Document Intelligence Engine — RAG over SEC EDGAR Filings",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# ============================================================
# Middleware
# ============================================================

# Rate limiting
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# CORS
ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "http://localhost:8501,http://localhost:3000").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)


@app.middleware("http")
async def timing_middleware(request: Request, call_next):
    """Add X-Process-Time header to all responses."""
    start = time.monotonic()
    response = await call_next(request)
    elapsed_ms = int((time.monotonic() - start) * 1000)
    response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
    return response


@app.middleware("http")
async def sanitize_middleware(request: Request, call_next):
    """Input sanitization: strip potential injection patterns."""
    # Only sanitize POST bodies (query endpoints)
    if request.method == "POST":
        try:
            body = await request.body()
            body_str = body.decode("utf-8", errors="replace")
            
            # Detect obvious injection attempts
            injection_patterns = [
                r"<script[^>]*>",
                r"javascript:",
                r";\s*DROP\s+TABLE",
                r"UNION\s+SELECT",
            ]
            for pattern in injection_patterns:
                if re.search(pattern, body_str, re.IGNORECASE):
                    return JSONResponse(
                        status_code=400,
                        content={"detail": "Invalid input detected"},
                    )
        except Exception:
            pass  # Don't block on sanitization errors
    return await call_next(request)


# ============================================================
# Routers
# ============================================================
from .routers.query import router as query_router
from .routers.compare import compare_router
from .routers.ingest import router as ingest_router
from .routers.filings_health import filings_router, health_router
from .routers.upload import router as upload_router

API_PREFIX = "/api/v1"
app.include_router(query_router, prefix=API_PREFIX)
app.include_router(compare_router, prefix=API_PREFIX)
app.include_router(ingest_router, prefix=API_PREFIX)
app.include_router(filings_router, prefix=API_PREFIX)
app.include_router(health_router, prefix=API_PREFIX)
app.include_router(upload_router, prefix=API_PREFIX)


@app.get("/", include_in_schema=False)
async def root():
    return {
        "name": "FinSight RAG",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/api/v1/health",
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api.main:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8000")),
        reload=os.getenv("ENVIRONMENT", "development") == "development",
        log_level=os.getenv("LOG_LEVEL", "info").lower(),
    )
