"""
FarmerCopilot API – application entry point.

Starts the FastAPI server with:
  - Lifespan-managed database init / shutdown
  - CORS middleware (permissive for development)
  - Health-check and welcome endpoints
  - Channel routers (WhatsApp, IVR, Chat) – imported when available
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from config.settings import settings
from db.database import close_db, init_db

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configure root logger
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=getattr(logging, settings.log_level, logging.INFO),
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan: initialise resources on startup, clean up on shutdown."""
    logger.info("Starting FarmerCopilot API (env=%s) …", settings.app_env)
    await init_db()
    yield
    await close_db()
    logger.info("FarmerCopilot API shut down.")


# ---------------------------------------------------------------------------
# App instance
# ---------------------------------------------------------------------------

app = FastAPI(
    title="FarmerCopilot API",
    description="Multi-agent AI system for Indian farmer advisory",
    version="1.0.0",
    lifespan=lifespan,
)

# ---------------------------------------------------------------------------
# Middleware
# ---------------------------------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Channel routers (graceful import – modules may not exist yet)
# ---------------------------------------------------------------------------

_ROUTERS: list[tuple[str, str]] = [
    ("api.whatsapp", "router"),
    ("api.ivr", "router"),
    ("api.chat", "router"),
]

for _module_path, _router_attr in _ROUTERS:
    try:
        import importlib

        _mod = importlib.import_module(_module_path)
        _router = getattr(_mod, _router_attr)
        app.include_router(_router)
        logger.info("Registered router from %s", _module_path)
    except (ModuleNotFoundError, AttributeError) as exc:
        logger.debug(
            "Router %s not available yet – skipping (%s)", _module_path, exc
        )


# ---------------------------------------------------------------------------
# Core endpoints
# ---------------------------------------------------------------------------


@app.get("/", tags=["meta"])
async def root() -> dict[str, str]:
    """Welcome endpoint with a link to the interactive API docs."""
    return {
        "message": "Welcome to FarmerCopilot API 🌾",
        "docs": "/docs",
        "redoc": "/redoc",
    }


@app.get("/health", tags=["meta"])
async def health_check() -> dict[str, str]:
    """Lightweight health probe for load-balancers and monitoring."""
    return {
        "status": "healthy",
        "version": "1.0.0",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
