"""
Session store backed by Redis (production) or an in-memory dict (dev).

Manages per-session conversation history for the LLM context window.
Each session is identified by a ``session_id`` (typically derived from the
farmer's phone number or a conversation UUID).
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any

from config.settings import settings

logger = logging.getLogger(__name__)

_SESSION_TTL_SECONDS: int = 24 * 60 * 60  # 24 hours


class SessionStore:
    """Conversation-history store with Redis or in-memory fallback."""

    def __init__(
        self,
        redis_url: str = settings.redis_url,
        max_turns: int = 20,
    ) -> None:
        self._redis_url = redis_url
        self._max_turns = max_turns
        self._redis: Any | None = None
        self._memory: dict[str, list[dict[str, str]]] = {}
        self._use_mock = settings.use_mock_redis

        if self._use_mock:
            logger.info("SessionStore using in-memory fallback (mock Redis)")
        else:
            logger.info("SessionStore will connect to Redis at %s", redis_url)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _get_redis(self) -> Any:
        """Lazily initialise and return the async Redis client."""
        if self._redis is None:
            import redis.asyncio as aioredis

            self._redis = aioredis.from_url(
                self._redis_url,
                decode_responses=True,
            )
        return self._redis

    def _key(self, session_id: str) -> str:
        """Return the Redis key for a given session."""
        return f"session:{session_id}:history"

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def get_history(self, session_id: str) -> list[dict[str, str]]:
        """Return the full conversation history for *session_id*."""
        if self._use_mock:
            return list(self._memory.get(session_id, []))

        redis = await self._get_redis()
        raw = await redis.get(self._key(session_id))
        if raw is None:
            return []
        try:
            return json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            logger.warning("Corrupt session data for %s – resetting", session_id)
            await self.clear_session(session_id)
            return []

    async def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
    ) -> None:
        """Append a message and trim history to ``max_turns``."""
        message: dict[str, str] = {
            "role": role,
            "content": content,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        if self._use_mock:
            history = self._memory.setdefault(session_id, [])
            history.append(message)
            # Trim oldest messages to stay within max_turns
            if len(history) > self._max_turns:
                self._memory[session_id] = history[-self._max_turns :]
            return

        redis = await self._get_redis()
        history = await self.get_history(session_id)
        history.append(message)
        if len(history) > self._max_turns:
            history = history[-self._max_turns :]
        await redis.set(
            self._key(session_id),
            json.dumps(history),
            ex=_SESSION_TTL_SECONDS,
        )

    async def clear_session(self, session_id: str) -> None:
        """Delete all history for *session_id*."""
        if self._use_mock:
            self._memory.pop(session_id, None)
            return

        redis = await self._get_redis()
        await redis.delete(self._key(session_id))
        logger.info("Session %s cleared", session_id)

    async def get_context(self, session_id: str) -> str:
        """Return conversation history formatted as an LLM prompt string.

        Example output::

            user: What crops should I plant?
            assistant: Based on your soil …
        """
        history = await self.get_history(session_id)
        if not history:
            return ""
        lines = [f"{msg['role']}: {msg['content']}" for msg in history]
        return "\n".join(lines)
