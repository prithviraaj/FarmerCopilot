"""
Bhashini API integration for FarmerCopilot.

Bhashini is India's government AI language platform providing:
- ASR (Automatic Speech Recognition / Speech-to-Text)
- TTS (Text-to-Speech)
- NMT (Neural Machine Translation)
- LID (Language Identification)

Supports 22 scheduled Indian languages.
Docs: https://bhashini.gov.in/ulca
"""

import base64
import logging
from typing import Any

import httpx

from config.settings import settings

logger = logging.getLogger(__name__)

# Bhashini language code mapping (ISO 639-1 / Bhashini codes)
SUPPORTED_LANGUAGES: dict[str, str] = {
    "hi": "Hindi",
    "en": "English",
    "mr": "Marathi",
    "te": "Telugu",
    "ta": "Tamil",
    "kn": "Kannada",
    "bn": "Bengali",
    "gu": "Gujarati",
    "ml": "Malayalam",
    "pa": "Punjabi",
    "or": "Odia",
    "as": "Assamese",
    "ur": "Urdu",
    "sa": "Sanskrit",
    "ne": "Nepali",
    "sd": "Sindhi",
    "ks": "Kashmiri",
    "doi": "Dogri",
    "kok": "Konkani",
    "mai": "Maithili",
    "mni": "Manipuri",
    "brx": "Bodo",
    "sat": "Santali",
}

# Default timeout for Bhashini HTTP calls (seconds)
_TIMEOUT = 30.0


def _is_mock_mode() -> bool:
    """Return True if Bhashini API credentials are not configured."""
    return not settings.bhashini_api_key or not settings.bhashini_user_id


def _headers() -> dict[str, str]:
    """Build standard Bhashini request headers."""
    return {
        "Content-Type": "application/json",
        "Authorization": settings.bhashini_api_key,
        "ulcaApiKey": settings.bhashini_api_key,
        "userID": settings.bhashini_user_id,
    }


# ------------------------------------------------------------------
# Speech-to-Text (ASR)
# ------------------------------------------------------------------

async def bhashini_stt(audio_url: str, lang: str = "hi") -> str:
    """Transcribe speech from an audio URL using Bhashini ASR.

    Args:
        audio_url: Public URL of the audio file (WAV, MP3, OGG supported).
        lang: Source language code (default ``hi`` for Hindi).

    Returns:
        Transcribed text string.
    """
    if _is_mock_mode():
        return _mock_stt(lang)

    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
            # Step 1: Download the audio
            audio_resp = await client.get(audio_url)
            audio_resp.raise_for_status()
            audio_b64 = base64.b64encode(audio_resp.content).decode("utf-8")

            # Step 2: Call Bhashini ASR pipeline
            payload: dict[str, Any] = {
                "pipelineTasks": [
                    {
                        "taskType": "asr",
                        "config": {
                            "language": {"sourceLanguage": lang},
                            "serviceId": "",
                            "audioFormat": "wav",
                            "samplingRate": 16000,
                        },
                    }
                ],
                "inputData": {
                    "audio": [{"audioContent": audio_b64}],
                },
            }

            resp = await client.post(
                f"{settings.bhashini_base_url}/services/inference/pipeline",
                headers=_headers(),
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()

            # Extract transcription from response
            transcription = (
                data.get("pipelineResponse", [{}])[0]
                .get("output", [{}])[0]
                .get("source", "")
            )
            logger.info("Bhashini STT (%s): transcribed %d chars", lang, len(transcription))
            return transcription

    except httpx.HTTPStatusError as exc:
        logger.error("Bhashini STT HTTP error %s: %s", exc.response.status_code, exc.response.text)
        return ""
    except Exception as exc:
        logger.error("Bhashini STT failed: %s", exc)
        return ""


# ------------------------------------------------------------------
# Text-to-Speech (TTS)
# ------------------------------------------------------------------

async def bhashini_tts(text: str, lang: str = "hi", gender: str = "female") -> str:
    """Convert text to speech using Bhashini TTS.

    Args:
        text: Text to synthesise.
        lang: Language code (default ``hi``).
        gender: Speaker gender — ``female`` or ``male``.

    Returns:
        Base64-encoded audio string or a URL to the generated audio.
        Returns empty string on failure.
    """
    if _is_mock_mode():
        return _mock_tts(text, lang, gender)

    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
            payload: dict[str, Any] = {
                "pipelineTasks": [
                    {
                        "taskType": "tts",
                        "config": {
                            "language": {"sourceLanguage": lang},
                            "serviceId": "",
                            "gender": gender,
                            "samplingRate": 16000,
                        },
                    }
                ],
                "inputData": {
                    "input": [{"source": text}],
                },
            }

            resp = await client.post(
                f"{settings.bhashini_base_url}/services/inference/pipeline",
                headers=_headers(),
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()

            audio_content = (
                data.get("pipelineResponse", [{}])[0]
                .get("audio", [{}])[0]
                .get("audioContent", "")
            )
            logger.info("Bhashini TTS (%s, %s): generated audio for %d chars", lang, gender, len(text))
            return audio_content

    except httpx.HTTPStatusError as exc:
        logger.error("Bhashini TTS HTTP error %s: %s", exc.response.status_code, exc.response.text)
        return ""
    except Exception as exc:
        logger.error("Bhashini TTS failed: %s", exc)
        return ""


# ------------------------------------------------------------------
# Translation (NMT)
# ------------------------------------------------------------------

async def bhashini_translate(text: str, src_lang: str, tgt_lang: str) -> str:
    """Translate text between Indian languages using Bhashini NMT.

    Args:
        text: Source text to translate.
        src_lang: Source language code (e.g. ``hi``, ``en``, ``mr``).
        tgt_lang: Target language code.

    Returns:
        Translated text string. Returns original text on failure.
    """
    if src_lang == tgt_lang:
        return text

    if _is_mock_mode():
        return _mock_translate(text, src_lang, tgt_lang)

    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
            payload: dict[str, Any] = {
                "pipelineTasks": [
                    {
                        "taskType": "translation",
                        "config": {
                            "language": {
                                "sourceLanguage": src_lang,
                                "targetLanguage": tgt_lang,
                            },
                            "serviceId": "",
                        },
                    }
                ],
                "inputData": {
                    "input": [{"source": text}],
                },
            }

            resp = await client.post(
                f"{settings.bhashini_base_url}/services/inference/pipeline",
                headers=_headers(),
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()

            translated = (
                data.get("pipelineResponse", [{}])[0]
                .get("output", [{}])[0]
                .get("target", "")
            )
            logger.info(
                "Bhashini translate (%s→%s): %d chars → %d chars",
                src_lang, tgt_lang, len(text), len(translated),
            )
            return translated or text

    except httpx.HTTPStatusError as exc:
        logger.error("Bhashini translate HTTP error %s: %s", exc.response.status_code, exc.response.text)
        return text
    except Exception as exc:
        logger.error("Bhashini translate failed: %s", exc)
        return text


# ------------------------------------------------------------------
# Language Identification (LID)
# ------------------------------------------------------------------

async def bhashini_lid(audio_url: str) -> str:
    """Detect the spoken language from an audio URL using Bhashini LID.

    Args:
        audio_url: Public URL of the audio file.

    Returns:
        Detected language code (e.g. ``hi``, ``mr``, ``te``).
        Defaults to ``hi`` on failure.
    """
    if _is_mock_mode():
        return _mock_lid()

    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
            # Download audio
            audio_resp = await client.get(audio_url)
            audio_resp.raise_for_status()
            audio_b64 = base64.b64encode(audio_resp.content).decode("utf-8")

            payload: dict[str, Any] = {
                "pipelineTasks": [
                    {
                        "taskType": "asr",
                        "config": {
                            "language": {"sourceLanguage": ""},
                            "serviceId": "",
                            "preProcessors": ["lid"],
                        },
                    }
                ],
                "inputData": {
                    "audio": [{"audioContent": audio_b64}],
                },
            }

            resp = await client.post(
                f"{settings.bhashini_base_url}/services/inference/pipeline",
                headers=_headers(),
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()

            detected_lang = (
                data.get("pipelineResponse", [{}])[0]
                .get("output", [{}])[0]
                .get("langPrediction", [{}])[0]
                .get("langCode", "hi")
            )
            logger.info("Bhashini LID: detected language = %s", detected_lang)
            return detected_lang

    except httpx.HTTPStatusError as exc:
        logger.error("Bhashini LID HTTP error %s: %s", exc.response.status_code, exc.response.text)
        return "hi"
    except Exception as exc:
        logger.error("Bhashini LID failed: %s", exc)
        return "hi"


# ------------------------------------------------------------------
# Mock implementations
# ------------------------------------------------------------------

def _mock_stt(lang: str) -> str:
    """Return realistic mock transcription based on language."""
    mock_transcriptions: dict[str, str] = {
        "hi": "मेरे खेत में गेहूं की फसल में कीड़े लग रहे हैं, क्या करूं?",
        "mr": "माझ्या शेतात गव्हाच्या पिकावर किडे लागले आहेत, काय करू?",
        "te": "నా పొలంలో గోధుమ పంటకు పురుగులు ఆశిస్తున్నాయి, ఏం చేయాలి?",
        "ta": "என் வயலில் கோதுமை பயிரில் பூச்சிகள் தாக்குகின்றன, என்ன செய்ய?",
        "kn": "ನನ್ನ ಹೊಲದಲ್ಲಿ ಗೋಧಿ ಬೆಳೆಗೆ ಕೀಟಗಳು ಬಂದಿವೆ, ಏನು ಮಾಡಲಿ?",
        "en": "There are pests attacking the wheat crop in my field, what should I do?",
        "bn": "আমার ক্ষেতে গমের ফসলে পোকা লেগেছে, কী করব?",
        "gu": "મારા ખેતરમાં ઘઉંના પાકમાં જીવાત લાગી છે, શું કરું?",
        "pa": "ਮੇਰੇ ਖੇਤ ਵਿੱਚ ਕਣਕ ਦੀ ਫ਼ਸਲ ਨੂੰ ਕੀੜੇ ਲੱਗ ਰਹੇ ਹਨ, ਕੀ ਕਰਾਂ?",
    }
    return mock_transcriptions.get(lang, mock_transcriptions["hi"])


def _mock_tts(text: str, lang: str, gender: str) -> str:
    """Return a mock base64 audio placeholder."""
    logger.info("Mock TTS (%s, %s): would synthesise %d chars", lang, gender, len(text))
    # Return a tiny valid WAV header as base64 for mock purposes
    return "UklGRiQAAABXQVZFZm10IBAAAAABAAEARKwAAIhYAQACABAAZGF0YQAAAAA="


def _mock_translate(text: str, src_lang: str, tgt_lang: str) -> str:
    """Return a mock translation."""
    mock_translations: dict[tuple[str, str], dict[str, str]] = {
        ("hi", "en"): {
            "नमस्ते": "Hello",
            "मेरे खेत में गेहूं की फसल में कीड़े लग रहे हैं": "Pests are attacking the wheat crop in my field",
            "आज मौसम कैसा है": "How is the weather today",
            "मंडी में भाव क्या है": "What is the market price",
        },
        ("en", "hi"): {
            "Hello": "नमस्ते",
            "weather": "मौसम",
            "market price": "मंडी भाव",
            "pest control": "कीट नियंत्रण",
        },
    }

    pair = (src_lang, tgt_lang)
    if pair in mock_translations:
        for src, tgt in mock_translations[pair].items():
            if src.lower() in text.lower():
                return tgt

    # Generic mock: prefix with target language label
    tgt_name = SUPPORTED_LANGUAGES.get(tgt_lang, tgt_lang)
    return f"[{tgt_name} translation] {text}"


def _mock_lid() -> str:
    """Return a default mock language detection result."""
    return "hi"
