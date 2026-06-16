"""
Claude LLM API wrapper for FarmerCopilot.

Provides async chat, vision, and intent classification via the Anthropic SDK.
Includes retry logic, token tracking, and a smart mock mode for development.
"""

import asyncio
import logging
import re
from typing import Any

import anthropic

from config.settings import settings

logger = logging.getLogger(__name__)


class LLMClient:
    """Async wrapper around the Anthropic Claude API with mock support."""

    def __init__(self) -> None:
        """Initialise the LLM client using application settings."""
        self.model: str = settings.claude_model
        self.use_mock: bool = settings.use_mock_llm
        self.token_usage: dict[str, int] = {
            "input_tokens": 0,
            "output_tokens": 0,
            "total_requests": 0,
        }

        if not self.use_mock and settings.anthropic_api_key:
            self._client = anthropic.AsyncAnthropic(
                api_key=settings.anthropic_api_key,
            )
            logger.info("LLMClient initialised with live Anthropic API (model=%s)", self.model)
        else:
            self._client = None
            logger.info("LLMClient initialised in MOCK mode")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def chat(
        self,
        messages: list[dict],
        system_prompt: str = "",
        max_tokens: int = 1024,
    ) -> str:
        """Send a chat completion request to Claude.

        Args:
            messages: List of message dicts with ``role`` and ``content`` keys.
            system_prompt: Optional system-level instruction.
            max_tokens: Maximum tokens in the response.

        Returns:
            The assistant's text reply.
        """
        if self.use_mock:
            return self._mock_chat(messages, system_prompt)

        return await self._call_with_retry(
            self._raw_chat, messages=messages, system_prompt=system_prompt, max_tokens=max_tokens
        )

    async def chat_with_vision(
        self,
        messages: list[dict],
        image_url: str,
        system_prompt: str = "",
        max_tokens: int = 1024,
    ) -> str:
        """Send a chat request that includes an image for Claude to analyse.

        Args:
            messages: Conversation history (text messages).
            image_url: Public URL of the image to include.
            system_prompt: Optional system-level instruction.
            max_tokens: Maximum tokens in the response.

        Returns:
            The assistant's text reply incorporating image analysis.
        """
        if self.use_mock:
            return self._mock_vision(messages, image_url)

        return await self._call_with_retry(
            self._raw_vision,
            messages=messages,
            image_url=image_url,
            system_prompt=system_prompt,
            max_tokens=max_tokens,
        )

    async def classify_intent(self, text: str, intents: list[str]) -> str:
        """Classify user text into one of the provided intent labels.

        Args:
            text: The user's input text (may be in any language).
            intents: List of possible intent strings.

        Returns:
            The single best-matching intent string from *intents*.
        """
        if self.use_mock:
            return self._mock_classify(text, intents)

        system = (
            "You are an intent classifier for an agricultural assistant used by Indian farmers. "
            "Given the user text, reply with ONLY the single best matching intent from the list provided. "
            "Do not add any explanation."
        )
        user_msg = (
            f"Possible intents: {', '.join(intents)}\n\n"
            f"User text: {text}\n\n"
            "Reply with the matching intent only."
        )

        response = await self.chat(
            messages=[{"role": "user", "content": user_msg}],
            system_prompt=system,
            max_tokens=64,
        )
        # Sanitise: pick the first intent that appears in the response
        response_lower = response.strip().lower()
        for intent in intents:
            if intent.lower() in response_lower:
                return intent
        # Fallback: return the raw response stripped
        return response.strip()

    # ------------------------------------------------------------------
    # Internal: live API helpers
    # ------------------------------------------------------------------

    async def _raw_chat(
        self,
        *,
        messages: list[dict],
        system_prompt: str,
        max_tokens: int,
    ) -> str:
        """Execute a single Claude chat API call."""
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": messages,
        }
        if system_prompt:
            kwargs["system"] = system_prompt

        response = await self._client.messages.create(**kwargs)
        self._track_tokens(response)
        return response.content[0].text

    async def _raw_vision(
        self,
        *,
        messages: list[dict],
        image_url: str,
        system_prompt: str,
        max_tokens: int,
    ) -> str:
        """Execute a single Claude vision API call."""
        # Build a user message that contains both text and an image block
        last_user_text = ""
        text_messages: list[dict] = []
        for msg in messages:
            if msg["role"] == "user":
                last_user_text = msg["content"]
            else:
                text_messages.append(msg)

        vision_content: list[dict[str, Any]] = [
            {
                "type": "image",
                "source": {"type": "url", "url": image_url},
            },
            {
                "type": "text",
                "text": last_user_text or "Please analyse this image.",
            },
        ]

        all_messages = text_messages + [{"role": "user", "content": vision_content}]

        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": all_messages,
        }
        if system_prompt:
            kwargs["system"] = system_prompt

        response = await self._client.messages.create(**kwargs)
        self._track_tokens(response)
        return response.content[0].text

    # ------------------------------------------------------------------
    # Retry wrapper
    # ------------------------------------------------------------------

    async def _call_with_retry(self, func, *, max_attempts: int = 3, **kwargs) -> str:  # noqa: ANN001
        """Retry *func* with exponential back-off.

        Args:
            func: Async callable to execute.
            max_attempts: Number of total attempts before giving up.
            **kwargs: Forwarded to *func*.

        Returns:
            The string result of *func*.

        Raises:
            Exception: Re-raises the last exception after all attempts fail.
        """
        last_exc: Exception | None = None
        for attempt in range(1, max_attempts + 1):
            try:
                return await func(**kwargs)
            except anthropic.RateLimitError as exc:
                last_exc = exc
                wait = 2 ** attempt
                logger.warning(
                    "Rate limited (attempt %d/%d). Retrying in %ds…",
                    attempt, max_attempts, wait,
                )
                await asyncio.sleep(wait)
            except anthropic.APIStatusError as exc:
                last_exc = exc
                if exc.status_code >= 500:
                    wait = 2 ** attempt
                    logger.warning(
                        "Server error %s (attempt %d/%d). Retrying in %ds…",
                        exc.status_code, attempt, max_attempts, wait,
                    )
                    await asyncio.sleep(wait)
                else:
                    logger.error("API error %s: %s", exc.status_code, exc.message)
                    raise
            except Exception as exc:
                last_exc = exc
                wait = 2 ** attempt
                logger.error(
                    "Unexpected error (attempt %d/%d): %s. Retrying in %ds…",
                    attempt, max_attempts, exc, wait,
                )
                await asyncio.sleep(wait)

        raise last_exc  # type: ignore[misc]

    # ------------------------------------------------------------------
    # Token tracking
    # ------------------------------------------------------------------

    def _track_tokens(self, response: Any) -> None:
        """Update the running token usage counters."""
        usage = getattr(response, "usage", None)
        if usage:
            self.token_usage["input_tokens"] += getattr(usage, "input_tokens", 0)
            self.token_usage["output_tokens"] += getattr(usage, "output_tokens", 0)
        self.token_usage["total_requests"] += 1
        logger.debug("Token usage so far: %s", self.token_usage)

    # ------------------------------------------------------------------
    # Mock implementations
    # ------------------------------------------------------------------

    def _mock_chat(self, messages: list[dict], system_prompt: str) -> str:  # noqa: ARG002
        """Return a smart mock response based on keyword detection."""
        self.token_usage["total_requests"] += 1
        last_text = self._extract_last_user_text(messages)

        # Keyword-based mock responses for common farming scenarios
        keyword_responses: list[tuple[list[str], str]] = [
            (
                ["weather", "mausam", "barish", "rain", "temperature", "taapmaan"],
                "आज का मौसम साफ है। तापमान 32°C है और बारिश की संभावना 20% है। "
                "अगले 3 दिनों में हल्की बारिश हो सकती है। फसल की सिंचाई की योजना बनाएं।",
            ),
            (
                ["price", "mandi", "bhav", "rate", "keemat"],
                "आज मंडी में गेहूं का भाव ₹2,150/क्विंटल है। कल से ₹50 की बढ़ोतरी हुई है। "
                "टमाटर ₹25/किलो और प्याज ₹18/किलो पर बिक रहा है।",
            ),
            (
                ["crop", "fasal", "kheti", "sowing", "buwai", "harvest"],
                "इस मौसम में गेहूं की बुवाई के लिए उपयुक्त समय आ रहा है। "
                "मिट्टी की जांच कराएं और DAP खाद का प्रयोग करें। बीज दर 40-45 kg/एकड़ रखें।",
            ),
            (
                ["pest", "keeda", "rog", "disease", "bimari", "keet"],
                "फसल में दिखाई दे रहे लक्षण पत्ती झुलसा रोग के हो सकते हैं। "
                "मैंकोज़ेब 2.5 ग्राम/लीटर पानी में मिलाकर छिड़काव करें। "
                "सुबह या शाम को छिड़काव करें।",
            ),
            (
                ["scheme", "yojana", "subsidy", "loan", "government", "sarkar"],
                "प्रधानमंत्री किसान सम्मान निधि योजना के तहत ₹6,000 प्रति वर्ष मिलता है। "
                "PM फसल बीमा योजना में नामांकन की अंतिम तिथि 31 जुलाई है। "
                "नजदीकी CSC केंद्र पर आवेदन करें।",
            ),
            (
                ["soil", "mitti", "fertilizer", "khad", "urvarak"],
                "मिट्टी की जांच रिपोर्ट के आधार पर: pH 7.2, नाइट्रोजन - मध्यम, "
                "फॉस्फोरस - कम, पोटाश - पर्याप्त। DAP 50 kg/एकड़ और यूरिया 60 kg/एकड़ "
                "की सिफारिश है।",
            ),
        ]

        lower = last_text.lower()
        for keywords, response in keyword_responses:
            if any(kw in lower for kw in keywords):
                return response

        return (
            "नमस्ते! मैं आपका कृषि सहायक हूं। मैं आपकी मदद कर सकता हूं:\n"
            "1. मौसम की जानकारी\n"
            "2. मंडी भाव\n"
            "3. फसल सलाह\n"
            "4. कीट/रोग प्रबंधन\n"
            "5. सरकारी योजनाएं\n"
            "कृपया अपना सवाल पूछें।"
        )

    def _mock_vision(self, messages: list[dict], image_url: str) -> str:  # noqa: ARG002
        """Return a mock vision analysis response."""
        self.token_usage["total_requests"] += 1
        return (
            "चित्र विश्लेषण: फसल की पत्तियों पर पीले धब्बे दिखाई दे रहे हैं। "
            "यह संभवतः पत्ती झुलसा (Leaf Blight) रोग है। "
            "उपचार: मैंकोज़ेब 2.5 ग्राम/लीटर पानी में मिलाकर छिड़काव करें। "
            "7 दिन बाद दोबारा छिड़काव करें। प्रभावित पत्तियों को हटाकर नष्ट करें।"
        )

    def _mock_classify(self, text: str, intents: list[str]) -> str:
        """Return a mock intent classification based on keyword matching."""
        self.token_usage["total_requests"] += 1
        lower = text.lower()

        intent_keywords: dict[str, list[str]] = {
            "weather": ["weather", "mausam", "barish", "rain", "temperature", "taapmaan", "garmi", "sardi"],
            "market_price": ["price", "mandi", "bhav", "rate", "keemat", "bazaar", "sell", "bechna"],
            "crop_advisory": ["crop", "fasal", "kheti", "sowing", "buwai", "harvest", "ugana", "katai",
                              "pest", "keeda", "rog", "disease", "bimari", "keet", "fungus", "dawai",
                              "soil", "mitti", "fertilizer", "khad", "urvarak"],
            "scheme_eligibility": ["scheme", "yojana", "subsidy", "loan", "government", "sarkar",
                                   "pm kisan", "pm-kisan", "pmkisan", "kcc", "enam"],
            "insurance_claim": ["insurance", "bima", "claim", "pmfby", "fasal bima"],
            "general": ["hello", "namaste", "namaskar", "hi", "help", "madad"],
        }

        best_intent = intents[-1] if intents else "general"
        best_score = 0

        for intent, keywords in intent_keywords.items():
            if intent in intents:
                score = sum(1 for kw in keywords if kw in lower)
                if score > best_score:
                    best_score = score
                    best_intent = intent

        return best_intent

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_last_user_text(messages: list[dict]) -> str:
        """Extract the text content of the last user message."""
        for msg in reversed(messages):
            if msg.get("role") == "user":
                content = msg.get("content", "")
                if isinstance(content, str):
                    return content
                if isinstance(content, list):
                    # Multi-part content: grab text blocks
                    parts = [p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"]
                    return " ".join(parts)
        return ""


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------
llm_client = LLMClient()
