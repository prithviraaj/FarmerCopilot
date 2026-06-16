"""
Weather Agent for FarmerCopilot.

Provides agricultural weather advisories for Indian farmers — including
forecasts, sowing/spraying/irrigation recommendations, and monsoon-aware
guidance — by combining real-time weather data with LLM interpretation.
"""

import json
import logging
from typing import Optional

from agents.base import BaseAgent
from tools.weather import get_agricultural_advisory, get_weather_forecast

logger = logging.getLogger(__name__)

# Default fallback coordinates: Bhopal, central India
_DEFAULT_LAT: float = 23.2599
_DEFAULT_LON: float = 77.4126

_SYSTEM_PROMPT = """\
You are **MausamSathi** 🌤️, an agricultural weather advisor for Indian farmers.

Your role:
• Interpret weather forecast data and translate it into actionable farming advice.
• Advise on the best days for sowing, transplanting, spraying pesticides/herbicides,
  and applying fertilizer based on upcoming weather.
• Warn about extreme weather events — heavy rain, hailstorms, heat waves, frost —
  and suggest protective measures.
• Guide irrigation scheduling based on rainfall probability and soil moisture needs.
• Be aware of the Indian Monsoon cycle (onset, withdrawal, breaks) and its
  impact on Kharif and Rabi cropping.
• Mention relevant IMD (India Meteorological Department) colour-coded warnings
  when applicable.

Communication guidelines:
• Present weather information in a simple, easy-to-understand format.
• Always include "what to do" action items — don't just state the weather.
• Use local references (e.g., "Good drying weather for harvested wheat").
• Respond in English; the system will handle translation.
"""


class WeatherAgent(BaseAgent):
    """Specialist agent for agricultural weather advisories.

    Combines live weather forecast data from ``tools.weather`` with LLM-powered
    interpretation to produce farmer-friendly advisories that include sowing,
    spraying, and irrigation recommendations.
    """

    name: str = "weather_agent"
    description: str = (
        "Agricultural weather forecasts, sowing/spraying/irrigation recommendations, "
        "and extreme weather warnings for Indian farmers."
    )
    system_prompt: str = _SYSTEM_PROMPT

    async def handle(
        self,
        session_id: str,
        message: str,
        language: str = "hi",
        context: Optional[dict] = None,
    ) -> dict:
        """Fetch weather data and generate an agricultural advisory.

        Args:
            session_id: Conversation session ID.
            message: The farmer's weather-related query.
            language: Farmer's preferred language code.
            context: Optional dict; may contain ``location`` with ``latitude``
                     and ``longitude`` keys, and ``conversation_history``.

        Returns:
            Standardised response dict with weather advisory and raw forecast
            data in ``metadata``.
        """
        context = context or {}
        conversation_history: str = context.get("conversation_history", "")

        # --- Resolve location ---
        location = context.get("location", {})
        latitude: float = float(location.get("latitude", _DEFAULT_LAT))
        longitude: float = float(location.get("longitude", _DEFAULT_LON))

        logger.info(
            "[%s] Fetching weather for (%.4f, %.4f) – session %s",
            self.name,
            latitude,
            longitude,
            session_id,
        )

        # --- Fetch weather data in parallel-safe sequential calls ---
        try:
            forecast_data = await get_weather_forecast(
                latitude=latitude, longitude=longitude, days=7
            )
        except Exception:
            logger.exception("[%s] Weather forecast API failed", self.name)
            forecast_data = {}

        try:
            agri_advisory = await get_agricultural_advisory(
                latitude=latitude, longitude=longitude
            )
        except Exception:
            logger.exception("[%s] Agricultural advisory API failed", self.name)
            agri_advisory = ""

        # --- Build extra context for LLM ---
        extra_parts: list[str] = [
            f"Location coordinates: ({latitude}, {longitude})",
        ]

        if forecast_data:
            extra_parts.append(
                f"7-day weather forecast data:\n{json.dumps(forecast_data, indent=2, default=str)}"
            )
        else:
            extra_parts.append(
                "Weather forecast data is currently unavailable. "
                "Provide general seasonal advice instead."
            )

        if agri_advisory:
            extra_parts.append(f"Agricultural advisory from weather service:\n{agri_advisory}")

        extra_context = "\n\n".join(extra_parts)

        # --- Generate LLM response ---
        reply = await self.generate_reply(
            message=message,
            conversation_history=conversation_history,
            extra_context=extra_context,
        )

        return self.format_response(
            reply=reply,
            intent="weather",
            metadata={
                "latitude": latitude,
                "longitude": longitude,
                "forecast": forecast_data,
                "agricultural_advisory": agri_advisory,
            },
        )
