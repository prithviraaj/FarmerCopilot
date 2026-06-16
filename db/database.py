"""
Async database engine, session factory, and lifecycle helpers.

Provides:
  - ``get_db()``   – FastAPI dependency yielding an ``AsyncSession``
  - ``init_db()``  – Creates all tables (for dev / first-run)
  - ``close_db()`` – Disposes the engine connection pool
"""

from __future__ import annotations

import logging
from collections.abc import AsyncGenerator

from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from config.settings import settings
from db.models import Base

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Engine & session factory
# ---------------------------------------------------------------------------

engine = create_async_engine(
    settings.database_url,
    echo=settings.is_development,
    future=True,
)

AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


# ---------------------------------------------------------------------------
# FastAPI dependency
# ---------------------------------------------------------------------------


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """Yield an async database session, rolling back on error."""
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


# ---------------------------------------------------------------------------
# Lifecycle helpers
# ---------------------------------------------------------------------------


async def init_db() -> None:
    """Create all tables defined in the ORM metadata.

    Safe to call multiple times – existing tables are left untouched.
    """
    logger.info("Initialising database tables …")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    logger.info("Database tables ready.")


async def close_db() -> None:
    """Dispose the async engine and release connection pool resources."""
    logger.info("Closing database engine …")
    await engine.dispose()
    logger.info("Database engine closed.")
