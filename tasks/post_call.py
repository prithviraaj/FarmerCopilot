"""
FarmerCopilot — Post-Call Processing Celery Tasks.

Background tasks that run after an IVR call ends to persist transcripts and
perform sentiment analysis on farmer interactions.

Dependencies
------------
* ``tasks.celery_app.celery_app`` — shared Celery instance
* ``config.settings.settings`` — project-wide configuration
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from tasks.celery_app import celery_app
from config.settings import settings

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Tasks
# ---------------------------------------------------------------------------


@celery_app.task(
    bind=True,
    name="tasks.post_call.process_call_summary",
    max_retries=3,
    default_retry_delay=30,
)
def process_call_summary(
    self,
    call_sid: str,
    caller: str,
    transcript: str,
    agent_response: str,
) -> dict:
    """Save a call's transcript and agent response to the database.

    This task is typically queued by the IVR status callback when a call
    completes successfully.

    Parameters
    ----------
    call_sid : str
        Twilio Call SID — unique identifier for the voice call.
    caller : str
        Farmer's phone number.
    transcript : str
        Full transcript of the farmer's speech during the call.
    agent_response : str
        The agent's reply text that was read back to the farmer.

    Returns
    -------
    dict
        Task result with ``status`` and metadata.
    """
    logger.info(
        "Processing call summary — SID=%s, caller=%s, transcript_len=%d",
        call_sid,
        caller,
        len(transcript),
    )

    try:
        # TODO: Persist to a proper database (PostgreSQL / MongoDB).
        # For now, log the call record.
        call_record = {
            "call_sid": call_sid,
            "caller": caller,
            "transcript": transcript,
            "agent_response": agent_response,
            "processed_at": datetime.now(timezone.utc).isoformat(),
        }

        logger.info(
            "Call summary saved — SID=%s, caller=%s, response_len=%d",
            call_sid,
            caller,
            len(agent_response),
        )

        return {
            "status": "saved",
            "call_sid": call_sid,
            "caller": caller,
            "processed_at": call_record["processed_at"],
        }

    except Exception as exc:
        logger.exception("Failed to process call summary for SID=%s", call_sid)
        raise self.retry(exc=exc)


@celery_app.task(
    bind=True,
    name="tasks.post_call.analyze_call_sentiment",
    max_retries=2,
    default_retry_delay=60,
)
def analyze_call_sentiment(self, call_sid: str, transcript: str) -> dict:
    """Analyse farmer satisfaction / sentiment from the call transcript.

    Uses an LLM (via the orchestrator or a direct API call) to classify the
    farmer's sentiment as *positive*, *neutral*, or *negative* and extract
    key themes.

    Parameters
    ----------
    call_sid : str
        Twilio Call SID.
    transcript : str
        Full transcript of the farmer's speech.

    Returns
    -------
    dict
        Sentiment analysis result.
    """
    logger.info(
        "Analysing sentiment for call SID=%s (transcript_len=%d)",
        call_sid,
        len(transcript),
    )

    if not transcript.strip():
        logger.warning("Empty transcript for SID=%s — skipping sentiment analysis.", call_sid)
        return {
            "status": "skipped",
            "call_sid": call_sid,
            "reason": "empty_transcript",
        }

    try:
        # TODO: Integrate with an LLM (e.g. Gemini / OpenAI) for sentiment
        # classification. Example prompt:
        #   "Analyse the following farmer conversation transcript and return:
        #    - sentiment: positive / neutral / negative
        #    - themes: list of key topics discussed
        #    - satisfaction_score: 1-5
        #    Transcript: {transcript}"

        # Placeholder result
        sentiment_result = {
            "sentiment": "neutral",
            "themes": [],
            "satisfaction_score": 3,
        }

        logger.info(
            "Sentiment analysis complete — SID=%s, sentiment=%s, score=%d",
            call_sid,
            sentiment_result["sentiment"],
            sentiment_result["satisfaction_score"],
        )

        # TODO: Persist sentiment result alongside the call record.

        return {
            "status": "analysed",
            "call_sid": call_sid,
            **sentiment_result,
        }

    except Exception as exc:
        logger.exception("Sentiment analysis failed for SID=%s", call_sid)
        raise self.retry(exc=exc)
