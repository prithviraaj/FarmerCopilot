"""
FarmerCopilot — WhatsApp Channel API Routes.

Handles incoming Twilio WhatsApp webhook events, proactive message sending,
and delivery-status callbacks. All endpoints live under the ``/whatsapp`` prefix.

Dependencies
------------
* ``agents.orchestrator.OrchestratorAgent`` — multi-agent orchestrator
* ``tools.transcription.transcribe_audio`` — speech-to-text for voice notes
* ``config.settings.settings`` — project-wide configuration
* ``twilio`` SDK — TwiML generation & REST client
"""

from __future__ import annotations

import logging
import textwrap
from typing import Optional

from fastapi import APIRouter, Form, HTTPException, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

from twilio.twiml.messaging_response import MessagingResponse

from agents.orchestrator import OrchestratorAgent
from tools.transcription import transcribe_audio
from config.settings import settings

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/whatsapp", tags=["WhatsApp"])

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

_orchestrator = OrchestratorAgent()

# Maximum length for a single WhatsApp message segment (Twilio limit)
_MAX_SEGMENT_LEN = 1600


def _get_twilio_client():
    """Return a Twilio REST client, or *None* if credentials are missing."""
    if not settings.twilio_account_sid or not settings.twilio_auth_token:
        logger.warning(
            "Twilio credentials are not configured — outbound messaging is disabled."
        )
        return None
    try:
        from twilio.rest import Client  # deferred import to avoid import-time crash

        return Client(settings.twilio_account_sid, settings.twilio_auth_token)
    except Exception:
        logger.exception("Failed to initialise Twilio client")
        return None


def _chunk_message(text: str, max_len: int = _MAX_SEGMENT_LEN) -> list[str]:
    """Split *text* into segments of at most *max_len* characters.

    The function tries to break on newlines and word boundaries so that
    messages remain readable.
    """
    if len(text) <= max_len:
        return [text]

    chunks: list[str] = []
    for paragraph in text.split("\n\n"):
        wrapped = textwrap.fill(paragraph, width=max_len)
        for line in wrapped.split("\n"):
            if chunks and len(chunks[-1]) + len(line) + 1 <= max_len:
                chunks[-1] += "\n" + line
            else:
                # Further split if a single line still exceeds the limit
                while len(line) > max_len:
                    chunks.append(line[:max_len])
                    line = line[max_len:]
                chunks.append(line)
    return chunks


# ---------------------------------------------------------------------------
# Pydantic models for internal endpoints
# ---------------------------------------------------------------------------


class SendMessageRequest(BaseModel):
    """Body schema for the ``POST /whatsapp/send`` endpoint."""

    to: str
    message: str


class SendMessageResponse(BaseModel):
    """Response schema for a successfully queued outbound message."""

    status: str = "sent"
    to: str


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@router.post("/webhook", response_class=PlainTextResponse)
async def whatsapp_webhook(
    request: Request,
    From: str = Form(""),
    Body: str = Form(""),
    MediaContentType0: Optional[str] = Form(None),
    MediaUrl0: Optional[str] = Form(None),
):
    """Twilio incoming-message webhook for WhatsApp.

    Parses the inbound message (text, audio, or image), routes it through the
    orchestrator, and returns a TwiML ``MessagingResponse``.

    Parameters
    ----------
    From : str
        Farmer's WhatsApp number (e.g. ``whatsapp:+919876543210``).
    Body : str
        Text body of the message (may be empty for media-only messages).
    MediaContentType0 : str, optional
        MIME type of the first media attachment.
    MediaUrl0 : str, optional
        URL of the first media attachment.
    """
    # Strip the 'whatsapp:' prefix to derive a stable session ID.
    farmer_number = From.replace("whatsapp:", "").strip()
    if not farmer_number:
        logger.warning("Received webhook with empty 'From' field — ignoring.")
        resp = MessagingResponse()
        resp.message("Unable to identify sender.")
        return PlainTextResponse(str(resp), media_type="application/xml")

    body = Body.strip()

    try:
        # Handle audio messages (voice notes)
        if MediaContentType0 and MediaContentType0.startswith("audio/") and MediaUrl0:
            logger.info(
                "Audio message received from %s — transcribing…", farmer_number
            )
            body = await transcribe_audio(media_url=MediaUrl0, lang="hi")
            logger.info("Transcription result for %s: %s", farmer_number, body[:120])

        # Handle image messages
        elif MediaContentType0 and MediaContentType0.startswith("image/") and MediaUrl0:
            logger.info("Image message received from %s", farmer_number)
            body = f"[IMAGE] {MediaUrl0}"

        if not body:
            body = "[EMPTY_MESSAGE]"

        # Route through the orchestrator
        result = await _orchestrator.handle(
            session_id=farmer_number,
            message=body,
            language="hi",
        )

        reply_text: str = result.get("reply", "Kshama karein, koi samasya aayi hai.")

    except Exception:
        logger.exception("Error processing WhatsApp message from %s", farmer_number)
        reply_text = (
            "Maaf kijiye, abhi hamari seva mein kuchh dikkat aa rahi hai. "
            "Kripya thodi der baad dobara prayaas karein."
        )

    # Build TwiML response, chunking long replies.
    twiml = MessagingResponse()
    for chunk in _chunk_message(reply_text):
        twiml.message(chunk)

    return PlainTextResponse(str(twiml), media_type="application/xml")


@router.post("/send", response_model=SendMessageResponse)
async def send_whatsapp_message(payload: SendMessageRequest):
    """Internal endpoint to proactively push a WhatsApp message.

    Used by background tasks (e.g. weather alerts, price alerts) to reach
    farmers outside of a conversation flow.

    Parameters
    ----------
    payload : SendMessageRequest
        JSON body with ``to`` (phone number) and ``message`` (text).
    """
    client = _get_twilio_client()
    if client is None:
        raise HTTPException(
            status_code=503,
            detail="Twilio client is not configured — cannot send outbound messages.",
        )

    to_number = payload.to if payload.to.startswith("whatsapp:") else f"whatsapp:{payload.to}"
    from_number = settings.twilio_whatsapp_number

    try:
        msg = client.messages.create(
            body=payload.message,
            from_=from_number,
            to=to_number,
        )
        logger.info("WhatsApp message queued: SID=%s, to=%s", msg.sid, to_number)
    except Exception:
        logger.exception("Failed to send WhatsApp message to %s", to_number)
        raise HTTPException(status_code=502, detail="Failed to send message via Twilio.")

    return SendMessageResponse(status="sent", to=payload.to)


@router.post("/status", response_class=PlainTextResponse)
async def whatsapp_status_callback(request: Request):
    """Twilio delivery-status callback for WhatsApp messages.

    Logs the delivery status (``sent``, ``delivered``, ``read``, ``failed``,
    etc.) for observability and debugging.
    """
    form = await request.form()
    message_sid = form.get("MessageSid", "unknown")
    message_status = form.get("MessageStatus", "unknown")
    to = form.get("To", "unknown")
    error_code = form.get("ErrorCode")

    if message_status == "failed":
        logger.error(
            "WhatsApp message FAILED — SID=%s, to=%s, error_code=%s",
            message_sid,
            to,
            error_code,
        )
    else:
        logger.info(
            "WhatsApp status update — SID=%s, status=%s, to=%s",
            message_sid,
            message_status,
            to,
        )

    return PlainTextResponse("OK", status_code=200)
