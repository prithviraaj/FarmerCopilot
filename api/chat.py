"""
FarmerCopilot — Channel-Agnostic Chat API Routes.

Provides a clean JSON-based chat interface that any frontend (mobile app,
web dashboard, third-party integration) can consume. All endpoints live
under the ``/chat`` prefix.

Dependencies
------------
* ``agents.orchestrator.OrchestratorAgent``
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from agents.orchestrator import OrchestratorAgent
from tools.transcription import transcribe_audio

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/chat", tags=["Chat"])

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

_orchestrator = OrchestratorAgent()


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------


class ChatRequest(BaseModel):
    """Inbound chat-message schema.

    Attributes
    ----------
    session_id : str
        Unique identifier for the conversation session (e.g. farmer phone
        number, device ID, or a UUID).
    message : str
        The farmer's message text.
    language : str
        ISO 639-1 language code. Defaults to Hindi (``hi``).
    location : dict, optional
        GPS coordinates as ``{"lat": float, "lon": float}``. Used for
        location-aware advice (weather, mandi prices, etc.).
    message_type : str
        Type of message — ``text``, ``image``, ``audio``. Defaults to ``text``.
    media_url : str, optional
        Public URL for image or audio content. When omitted for media messages,
        ``message`` is treated as the media URL.
    """

    session_id: str = Field(..., min_length=1, description="Conversation session identifier")
    message: str = Field(..., min_length=1, description="Farmer's message text")
    language: str = Field(default="hi", description="ISO 639-1 language code")
    location: Optional[dict] = Field(
        default=None,
        description="GPS coordinates as {'lat': float, 'lon': float}",
    )
    message_type: str = Field(default="text", description="Message type: text | image | audio")
    media_url: Optional[str] = Field(default=None, description="Public image or audio URL")


class ChatResponse(BaseModel):
    """Outbound chat-response schema.

    Attributes
    ----------
    reply : str
        The agent's reply text (in the farmer's language).
    intent : str
        Detected intent of the farmer's query.
    agent : str
        Name of the sub-agent that handled the request.
    metadata : dict
        Structured metadata returned by the selected agent.
    language : str
        Language of the reply.
    session_id : str
        Echo of the session identifier for correlation.
    timestamp : str
        ISO-8601 timestamp of the response.
    """

    reply: str
    intent: str
    agent: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    language: str
    session_id: str
    timestamp: str


class SessionClearedResponse(BaseModel):
    """Response returned when a session is successfully cleared."""

    status: str = "cleared"
    session_id: str


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


async def _normalise_chat_message(payload: ChatRequest) -> str:
    """Return the message text that should be sent to the orchestrator."""
    message_type = payload.message_type.lower().strip()
    message = payload.message.strip()
    media_url = (payload.media_url or "").strip()

    if message_type == "text":
        return message

    if message_type == "image":
        image_url = media_url or message
        if not image_url:
            raise HTTPException(status_code=400, detail="image messages require media_url")
        return f"[IMAGE] {image_url}"

    if message_type == "audio":
        audio_url = media_url or message
        if not audio_url:
            raise HTTPException(status_code=400, detail="audio messages require media_url")
        return await transcribe_audio(media_url=audio_url, lang=payload.language)

    raise HTTPException(
        status_code=400,
        detail="message_type must be one of: text, image, audio",
    )


@router.post("", response_model=ChatResponse)
async def chat(payload: ChatRequest):
    """Channel-agnostic chat endpoint.

    Accepts a JSON ``ChatRequest``, routes it through the orchestrator, and
    returns a structured ``ChatResponse``.

    Parameters
    ----------
    payload : ChatRequest
        Validated inbound chat message.

    Returns
    -------
    ChatResponse
        The agent's reply along with metadata.
    """
    logger.info(
        "Chat request — session=%s, lang=%s, type=%s, msg=%s",
        payload.session_id,
        payload.language,
        payload.message_type,
        payload.message[:120],
    )

    try:
        message = await _normalise_chat_message(payload)
        result = await _orchestrator.handle(
            session_id=payload.session_id,
            message=message,
            language=payload.language,
            location=payload.location,
        )
    except HTTPException:
        raise
    except Exception:
        logger.exception(
            "Orchestrator error for session=%s", payload.session_id
        )
        raise HTTPException(
            status_code=500,
            detail="An internal error occurred while processing your request.",
        )

    return ChatResponse(
        reply=result.get("reply", ""),
        intent=result.get("intent", "unknown"),
        agent=result.get("sub_agent", "unknown"),
        metadata=result.get("metadata", {}),
        language=result.get("language", payload.language),
        session_id=payload.session_id,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


@router.delete("/{session_id}", response_model=SessionClearedResponse)
async def clear_session(session_id: str):
    """Clear a conversation session's history.

    This can be used to reset the context for a given farmer so the next
    message starts a fresh conversation.

    Parameters
    ----------
    session_id : str
        The session identifier to clear.

    Returns
    -------
    SessionClearedResponse
        Confirmation that the session was cleared.
    """
    if not session_id:
        raise HTTPException(status_code=400, detail="session_id must not be empty.")

    try:
        await _orchestrator.session_store.clear_session(session_id)
    except Exception:
        logger.exception("Failed to clear session %s", session_id)

    logger.info("Session cleared — session_id=%s", session_id)

    return SessionClearedResponse(status="cleared", session_id=session_id)
