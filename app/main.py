"""Main FastAPI application"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
import time
import logging

from sqlalchemy import text
from app.core.config import settings
from app.api import ingest, extract, ask, audit, webhook, admin, compare
from app.core.database import engine, Base
from app.core.logging_config import setup_logging

# Setup logging with PII redaction
setup_logging(settings.LOG_LEVEL if hasattr(settings, 'LOG_LEVEL') else "INFO")
logger = logging.getLogger(__name__)


# Startup time for metrics
startup_time = time.time()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan events"""
    # Startup
    logger.info(f"Starting {settings.APP_NAME} v{settings.APP_VERSION}")
    logger.info(f"Environment: {settings.ENVIRONMENT}")

    # Create database tables and ensure classification columns exist
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        try:
            await conn.execute(text("ALTER TABLE documents ADD COLUMN IF NOT EXISTS contract_type VARCHAR"))
            await conn.execute(text("ALTER TABLE documents ADD COLUMN IF NOT EXISTS classification JSONB"))
        except Exception as e:
            logger.debug(f"Column check or SQLite fallback: {e}")

    logger.info("Application startup complete")
    yield

    # Shutdown
    logger.info("Shutting down application...")
    await engine.dispose()
    logger.info("Application shutdown complete")


# Create FastAPI app
app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="AI-powered contract intelligence system with PDF processing, extraction, RAG, and risk auditing",
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Exception handlers
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler"""
    logger.exception("Unhandled internal exception: %s", str(exc))
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "detail": "An unexpected internal server error occurred.",
        },
    )


# Include routers
app.include_router(ingest.router, prefix="/api/v1", tags=["Ingest"])
app.include_router(extract.router, prefix="/api/v1", tags=["Extract"])
app.include_router(ask.router, prefix="/api/v1", tags=["Ask (RAG)"])
app.include_router(audit.router, prefix="/api/v1", tags=["Audit"])
app.include_router(compare.router, prefix="/api/v1", tags=["Version Comparison"])
app.include_router(webhook.router, prefix="/api/v1", tags=["Webhook"])
app.include_router(admin.router, tags=["Admin"])


from fastapi import Request
from fastapi.responses import RedirectResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pathlib import Path

frontend_dir = Path(__file__).resolve().parent.parent / "frontend"

if frontend_dir.exists():
    @app.get("/ui")
    @app.get("/ui/")
    async def serve_ui():
        """Serve frontend index.html"""
        return FileResponse(frontend_dir / "index.html")

    app.mount("/ui", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")


@app.get("/")
async def root(request: Request):
    """Root endpoint - redirects browser visits to /ui/"""
    accept = request.headers.get("accept", "")
    if "text/html" in accept and frontend_dir.exists():
        return RedirectResponse(url="/ui/")
    return {
        "message": f"Welcome to {settings.APP_NAME}",
        "version": settings.APP_VERSION,
        "ui": "/ui/" if frontend_dir.exists() else None,
        "docs": "/docs",
        "health": "/healthz",
    }


# Store startup time in app state
app.state.startup_time = startup_time
