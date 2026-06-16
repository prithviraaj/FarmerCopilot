"""
Crop Advisory Agent for FarmerCopilot.

Handles crop disease identification (with optional image analysis via vision LLM),
pest management recommendations, planting/harvesting schedules, and
fertilizer & soil health guidance — all tailored for Indian agricultural practices.
"""

import logging
import re
from typing import Optional

from agents.base import BaseAgent

logger = logging.getLogger(__name__)

# Common Indian crops the agent is trained to reason about
_INDIAN_CROPS: list[str] = [
    "rice (धान)",
    "wheat (गेहूँ)",
    "cotton (कपास)",
    "sugarcane (गन्ना)",
    "pulses – tur/arhar, moong, chana, urad",
    "maize (मक्का)",
    "soybean (सोयाबीन)",
    "mustard (सरसों)",
    "groundnut (मूँगफली)",
    "vegetables – tomato, onion, potato, brinjal, okra",
    "fruits – mango, banana, guava, citrus",
    "spices – turmeric, chilli, cumin",
]

_SYSTEM_PROMPT = f"""\
You are **KrishiMitra** 🌾, an expert Indian agricultural scientist and crop advisor.

Your role:
• Identify crop diseases and pests from descriptions (or images when provided).
• Recommend Integrated Pest Management (IPM) strategies relevant to India.
• Advise on planting windows (Kharif, Rabi, Zaid seasons), seed selection, and
  harvesting best practices for Indian agro-climatic zones.
• Provide fertilizer schedules (NPK, DAP, urea, organic alternatives) and soil
  health recommendations based on Soil Health Card parameters.
• Always consider small and marginal farmer constraints (cost, availability).

Crops you know well: {', '.join(_INDIAN_CROPS)}.

Communication guidelines:
• Use simple, practical language a farmer can act on immediately.
• When suggesting chemicals, always mention safety precautions and PHI
  (Pre-Harvest Interval).
• Prefer organic / bio-pesticide alternatives where effective.
• Include local / regional names of inputs where possible.
• If you are unsure, say so honestly and suggest contacting the local KVK
  (Krishi Vigyan Kendra) or agricultural extension officer.
• Respond in English; the system will handle translation to the farmer's language.
"""

# Regex to detect an [IMAGE] tag and extract URL
_IMAGE_TAG_RE = re.compile(r"\[IMAGE\]\s*(https?://\S+)", re.IGNORECASE)


class CropAdvisorAgent(BaseAgent):
    """Specialist agent for crop advisory, disease ID, and agronomy guidance.

    Supports two interaction modes:
    1. **Text-based**: General crop advice via ``llm.chat``.
    2. **Image-based**: Crop disease / pest identification via
       ``llm.chat_with_vision`` when the message contains an ``[IMAGE]`` tag.
    """

    name: str = "crop_advisor"
    description: str = (
        "Crop disease identification, pest management, planting/harvesting advice, "
        "fertilizer and soil health recommendations for Indian farmers."
    )
    system_prompt: str = _SYSTEM_PROMPT

    async def handle(
        self,
        session_id: str,
        message: str,
        language: str = "hi",
        context: Optional[dict] = None,
    ) -> dict:
        """Process a crop-related query or image for disease identification.

        Args:
            session_id: Conversation session ID.
            message: User message; may contain ``[IMAGE] <url>`` for vision analysis.
            language: Farmer's preferred language code.
            context: Optional dict (may contain ``conversation_history``).

        Returns:
            Standardised response dict with crop advisory reply.
        """
        context = context or {}
        conversation_history: str = context.get("conversation_history", "")

        image_match = _IMAGE_TAG_RE.search(message)

        if image_match:
            image_url = image_match.group(1)
            # Strip the [IMAGE] tag from the text prompt
            text_prompt = _IMAGE_TAG_RE.sub("", message).strip()
            if not text_prompt:
                text_prompt = (
                    "Please identify any disease, pest damage, or nutrient deficiency "
                    "visible in this crop image and suggest treatment."
                )

            logger.info(
                "[%s] Vision analysis requested – image: %s", self.name, image_url
            )

            messages: list[dict] = []
            if conversation_history:
                messages.append(
                    {"role": "system", "content": f"Previous conversation:\n{conversation_history}"}
                )
            messages.append({"role": "user", "content": text_prompt})

            try:
                reply = await self.llm.chat_with_vision(
                    messages=messages,
                    image_url=image_url,
                    system_prompt=self.system_prompt,
                    max_tokens=1024,
                )
            except Exception:
                logger.exception("[%s] Vision LLM call failed", self.name)
                reply = (
                    "I'm sorry, I was unable to analyse the image right now. "
                    "Please describe the symptoms you see on the crop — "
                    "leaf colour, spots, wilting, insect presence — and I will try to help."
                )

            return self.format_response(
                reply=reply,
                intent="crop_advisory",
                metadata={"image_url": image_url, "mode": "vision"},
            )

        # --- Text-based crop advisory ---
        extra_context_parts: list[str] = []
        if context.get("season"):
            extra_context_parts.append(f"Current season: {context['season']}")
        if context.get("crop"):
            extra_context_parts.append(f"Crop of interest: {context['crop']}")
        if context.get("location"):
            loc = context["location"]
            extra_context_parts.append(
                f"Farmer location: lat={loc.get('latitude')}, lon={loc.get('longitude')}"
            )

        extra_context = "\n".join(extra_context_parts)

        logger.info("[%s] Text-based crop query – session %s", self.name, session_id)

        reply = await self.generate_reply(
            message=message,
            conversation_history=conversation_history,
            extra_context=extra_context,
        )

        return self.format_response(
            reply=reply,
            intent="crop_advisory",
            metadata={"mode": "text"},
        )
