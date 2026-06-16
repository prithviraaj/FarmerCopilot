"""
FarmerCopilot — IVR (Interactive Voice Response) API Routes.

Handles Twilio Programmable Voice webhooks for the voice-call channel.
All endpoints live under the ``/ivr`` prefix.

Flow
----
1. ``POST /ivr/start``   — Twilio hits this when a call arrives. Returns a
   ``<Gather>`` TwiML that greets the farmer and listens for speech.
2. ``POST /ivr/gather``  — Receives the speech transcript, routes it through
   the orchestrator, converts the reply to speech via Bhashini TTS, and
   returns TwiML that plays the audio and gathers more input.
3. ``POST /ivr/respond`` — Lightweight endpoint to play a pre-generated audio
   URL and re-gather.
4. ``POST /ivr/status``  — Call-completed status callback for logging and
   optional post-call processing.

Dependencies
------------
* ``agents.orchestrator.OrchestratorAgent``
* ``tools.bhashini.bhashini_tts``
* ``config.settings.settings``
* ``twilio`` SDK — TwiML generation
"""

from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, Form, Request
from fastapi.responses import PlainTextResponse

from twilio.twiml.voice_response import VoiceResponse, Gather

from agents.orchestrator import OrchestratorAgent
from tools.bhashini import bhashini_tts
from config.settings import settings

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/ivr", tags=["IVR"])

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

_orchestrator = OrchestratorAgent()

_GREETING = (
    "Namaste! FarmerCopilot mein aapka swagat hai. "
    "Apni fasal ya kheti se judi koi bhi samasya batayein."
)

_FOLLOW_UP = "Koi aur sawaal?"

_VOICE = "Polly.Aditi"
_LANGUAGE = "hi-IN"


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@router.post("/start", response_class=PlainTextResponse)
async def ivr_start(request: Request):
    """Call-start handler — greets the farmer and gathers speech input.

    Twilio invokes this URL when a new inbound call is connected. The
    response contains a ``<Gather>`` element configured for Hindi speech
    recognition with automatic speech timeout.

    Returns
    -------
    PlainTextResponse
        TwiML XML instructing Twilio to gather speech.
    """
    logger.info("New IVR call received")

    response = VoiceResponse()
    gather = Gather(
        input="speech",
        language=_LANGUAGE,
        action="/ivr/gather",
        speech_timeout="auto",
        timeout=5,
    )
    gather.say(_GREETING, voice=_VOICE, language=_LANGUAGE)
    response.append(gather)

    # Fallback if the caller doesn't say anything
    response.say(
        "Aapki awaaz nahi sun paayi. Kripya dobara call karein.",
        voice=_VOICE,
        language=_LANGUAGE,
    )

    return PlainTextResponse(str(response), media_type="application/xml")


@router.post("/gather", response_class=PlainTextResponse)
async def ivr_gather(
    request: Request,
    SpeechResult: Optional[str] = Form(None),
    From: str = Form(""),
):
    """Receives the speech transcript, routes through the orchestrator,
    converts the reply to audio via Bhashini TTS, and returns TwiML.

    Parameters
    ----------
    SpeechResult : str, optional
        The text transcript Twilio recognised from the caller's speech.
    From : str
        Caller's phone number.
    """
    caller = From.strip()
    transcript = (SpeechResult or "").strip()

    logger.info("IVR gather — caller=%s, transcript=%s", caller, transcript[:120])

    response = VoiceResponse()

    if not transcript:
        # No speech detected — ask the farmer to try again.
        gather = Gather(
            input="speech",
            language=_LANGUAGE,
            action="/ivr/gather",
            speech_timeout="auto",
            timeout=5,
        )
        gather.say(
            "Maaf kijiye, aapki awaaz nahi sun paayi. Kripya dobara bolein.",
            voice=_VOICE,
            language=_LANGUAGE,
        )
        response.append(gather)
        return PlainTextResponse(str(response), media_type="application/xml")

    try:
        # Route through the orchestrator
        result = await _orchestrator.handle(
            session_id=caller or "ivr_anonymous",
            message=transcript,
            language="hi",
        )
        reply_text: str = result.get("reply", "Kshama karein, koi samasya aayi hai.")

        # Convert the reply to speech via Bhashini TTS
        audio_url = await bhashini_tts(text=reply_text, lang="hi", gender="female")

        if audio_url:
            response.play(audio_url)
        else:
            # Fallback to Twilio's built-in TTS if Bhashini fails
            logger.warning("Bhashini TTS returned no audio — falling back to Polly TTS.")
            response.say(reply_text, voice=_VOICE, language=_LANGUAGE)

    except Exception:
        logger.exception("Error processing IVR gather for caller=%s", caller)
        response.say(
            "Maaf kijiye, abhi hamari seva mein kuchh dikkat aa rahi hai. "
            "Kripya thodi der baad dobara call karein.",
            voice=_VOICE,
            language=_LANGUAGE,
        )

    # Re-gather for the next question
    gather = Gather(
        input="speech",
        language=_LANGUAGE,
        action="/ivr/gather",
        speech_timeout="auto",
        timeout=5,
    )
    gather.say(_FOLLOW_UP, voice=_VOICE, language=_LANGUAGE)
    response.append(gather)

    # Goodbye if caller remains silent
    response.say(
        "Dhanyavaad! FarmerCopilot ko use karne ke liye shukriya.",
        voice=_VOICE,
        language=_LANGUAGE,
    )

    return PlainTextResponse(str(response), media_type="application/xml")


@router.post("/respond", response_class=PlainTextResponse)
async def ivr_respond(
    request: Request,
    audio_url: Optional[str] = Form(None),
):
    """Alternative response endpoint that plays a pre-generated audio URL.

    Useful when the audio has been generated asynchronously (e.g. via a
    background task) and we simply need to stream it to the caller.

    Parameters
    ----------
    audio_url : str, optional
        Publicly-accessible URL of the audio file to play.
    """
    response = VoiceResponse()

    if audio_url:
        response.play(audio_url)
    else:
        response.say(
            "Koi jawaab uplabdh nahi hai. Kripya dobara prayaas karein.",
            voice=_VOICE,
            language=_LANGUAGE,
        )

    # Re-gather after playing the response
    gather = Gather(
        input="speech",
        language=_LANGUAGE,
        action="/ivr/gather",
        speech_timeout="auto",
        timeout=5,
    )
    gather.say(_FOLLOW_UP, voice=_VOICE, language=_LANGUAGE)
    response.append(gather)

    return PlainTextResponse(str(response), media_type="application/xml")


@router.post("/status", response_class=PlainTextResponse)
async def ivr_status_callback(request: Request):
    """Call-completed status callback.

    Logs call metadata (duration, status, etc.) and optionally triggers
    a post-call processing Celery task.
    """
    form = await request.form()
    call_sid = form.get("CallSid", "unknown")
    call_status = form.get("CallStatus", "unknown")
    call_duration = form.get("CallDuration", "0")
    caller = form.get("From", "unknown")

    logger.info(
        "IVR call status — SID=%s, status=%s, duration=%ss, caller=%s",
        call_sid,
        call_status,
        call_duration,
        caller,
    )

    # Optionally trigger post-call processing
    if call_status == "completed":
        try:
            from tasks.post_call import process_call_summary

            process_call_summary.delay(
                call_sid=call_sid,
                caller=caller,
                transcript="",  # Transcript aggregation is a future enhancement
                agent_response="",
            )
            logger.info("Post-call processing task queued for SID=%s", call_sid)
        except Exception:
            logger.warning(
                "Could not queue post-call task for SID=%s — Celery may not be running.",
                call_sid,
            )

    return PlainTextResponse("OK", status_code=200)
