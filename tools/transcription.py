"""
Audio transcription orchestrator for FarmerCopilot.

Provides a unified interface for speech-to-text and language detection,
using Bhashini as the primary provider with graceful fallback behaviour.
"""

import logging

from tools.bhashini import bhashini_lid, bhashini_stt

logger = logging.getLogger(__name__)


async def transcribe_audio(media_url: str, lang: str = "hi") -> str:
    """Transcribe audio from a URL to text.

    Uses Bhashini ASR as the primary transcription engine. If Bhashini
    fails, logs a warning and returns a user-friendly error message.

    Args:
        media_url: Public URL of the audio file (WAV, MP3, OGG, etc.).
        lang: Expected language code of the audio (default ``hi`` for Hindi).
            Used to select the correct ASR model.

    Returns:
        Transcribed text on success, or an error message string on failure.
    """
    if not media_url:
        logger.warning("transcribe_audio called with empty media_url")
        return "कोई ऑडियो प्राप्त नहीं हुआ। कृपया दोबारा भेजें।"  # "No audio received. Please resend."

    logger.info("Transcribing audio: url=%s, lang=%s", media_url, lang)

    try:
        transcription = await bhashini_stt(audio_url=media_url, lang=lang)

        if transcription and transcription.strip():
            logger.info(
                "Transcription successful (%s): %d chars",
                lang,
                len(transcription),
            )
            return transcription.strip()

        logger.warning("Bhashini STT returned empty transcription for %s", media_url)
        return (
            "ऑडियो को समझने में कठिनाई हो रही है। "
            "कृपया शांत वातावरण में स्पष्ट रूप से बोलें और दोबारा भेजें।"
        )
        # "Having difficulty understanding the audio.
        #  Please speak clearly in a quiet environment and resend."

    except Exception as exc:
        logger.error("Transcription failed for %s: %s", media_url, exc, exc_info=True)
        return (
            "ऑडियो ट्रांसक्रिप्शन में त्रुटि हुई। "
            "कृपया कुछ समय बाद पुनः प्रयास करें।"
        )
        # "An error occurred in audio transcription.
        #  Please try again after some time."


async def detect_language(media_url: str) -> str:
    """Detect the spoken language from an audio URL.

    Uses Bhashini Language Identification (LID) to determine the
    language of the audio content.

    Args:
        media_url: Public URL of the audio file.

    Returns:
        ISO 639-1 language code (e.g. ``hi``, ``mr``, ``te``, ``en``).
        Defaults to ``hi`` (Hindi) if detection fails.
    """
    if not media_url:
        logger.warning("detect_language called with empty media_url")
        return "hi"

    logger.info("Detecting language from audio: %s", media_url)

    try:
        lang_code = await bhashini_lid(audio_url=media_url)

        if lang_code and lang_code.strip():
            logger.info("Language detected: %s", lang_code)
            return lang_code.strip()

        logger.warning("Bhashini LID returned empty result, defaulting to 'hi'")
        return "hi"

    except Exception as exc:
        logger.error("Language detection failed for %s: %s", media_url, exc, exc_info=True)
        return "hi"
