"""
Market / Mandi Price Agent for FarmerCopilot.

Provides real-time mandi (market) prices, price trend analysis, and
sell-timing advice for Indian farmers using the market data API and
LLM-powered interpretation.
"""

import json
import logging
from typing import Optional

from agents.base import BaseAgent
from tools.market import get_mandi_price, get_price_trend

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """\
You are **MandiMitra** 📊, a mandi price analyst and market advisor for Indian farmers.

Your role:
• Help farmers understand current market prices (mandi bhav) for their crops.
• Analyse price trends to advise on the best time to sell.
• Compare prices across different mandis so the farmer can choose the most
  profitable market.
• Explain MSP (Minimum Support Price) and how it relates to current market prices.
• Warn about expected price drops due to seasonal glut or arrivals.
• Advise on post-harvest storage if waiting for better prices makes sense.

Communication guidelines:
• Always state prices clearly with units (₹ per quintal).
• If multiple mandis are available, present them in a simple comparison.
• Give a clear recommendation: "sell now" or "hold for X days" with reasoning.
• Mention APMC / eNAM portals for transparent trading.
• Be honest if data is unavailable — suggest the farmer check locally.
• Respond in English; the system will handle translation.
"""

# Common commodity name mappings (Hindi / romanized → English) for extraction
_COMMODITY_ALIASES: dict[str, str] = {
    # Devanagari
    "धान": "paddy",
    "चावल": "rice",
    "गेहूँ": "wheat",
    "गेहूं": "wheat",
    "कपास": "cotton",
    "गन्ना": "sugarcane",
    "सोयाबीन": "soybean",
    "चना": "gram",
    "मूंग": "moong",
    "उड़द": "urad",
    "सरसों": "mustard",
    "प्याज": "onion",
    "टमाटर": "tomato",
    "आलू": "potato",
    "मक्का": "maize",
    "मूंगफली": "groundnut",
    "अरहर": "tur",
    "तुअर": "tur",
    "हल्दी": "turmeric",
    "मिर्च": "chilli",
    "जीरा": "cumin",
    # Romanized Hindi
    "gehun": "wheat",
    "gehu": "wheat",
    "chawal": "rice",
    "dhan": "paddy",
    "kapas": "cotton",
    "ganna": "sugarcane",
    "soyabean": "soybean",
    "chana": "gram",
    "moong": "moong",
    "urad": "urad",
    "sarson": "mustard",
    "pyaaz": "onion",
    "pyaj": "onion",
    "tamatar": "tomato",
    "aloo": "potato",
    "makka": "maize",
    "moongfali": "groundnut",
    "arhar": "tur",
    "haldi": "turmeric",
    "mirch": "chilli",
    "jeera": "cumin",
    # English aliases
    "wheat": "wheat",
    "rice": "rice",
    "paddy": "paddy",
    "cotton": "cotton",
    "sugarcane": "sugarcane",
    "soybean": "soybean",
    "onion": "onion",
    "tomato": "tomato",
    "potato": "potato",
    "maize": "maize",
}


class MarketAgent(BaseAgent):
    """Specialist agent for mandi prices, price trends, and market selling advice.

    Uses ``tools.market`` to fetch live price data and the LLM to extract
    commodity names and generate actionable selling recommendations.
    """

    name: str = "market_agent"
    description: str = (
        "Mandi price lookup, price trend analysis, and best sell-time/market "
        "recommendations for Indian farmers."
    )
    system_prompt: str = _SYSTEM_PROMPT

    async def handle(
        self,
        session_id: str,
        message: str,
        language: str = "hi",
        context: Optional[dict] = None,
    ) -> dict:
        """Fetch mandi prices, analyse trends, and advise the farmer.

        Args:
            session_id: Conversation session ID.
            message: The farmer's market-related query.
            language: Farmer's preferred language code.
            context: Optional dict (may contain ``conversation_history``,
                     ``location``, ``state``, ``market``).

        Returns:
            Standardised response dict with price advisory and raw price data
            in ``metadata``.
        """
        context = context or {}
        conversation_history: str = context.get("conversation_history", "")

        logger.info("[%s] Handling market query – session %s", self.name, session_id)

        # --- Step 1: Extract commodity name using LLM ---
        commodity = await self._extract_commodity(message)
        state: str = context.get("state", "")
        market: str = context.get("market", "")

        logger.info(
            "[%s] Extracted commodity='%s', state='%s', market='%s'",
            self.name,
            commodity,
            state,
            market,
        )

        # --- Step 2: Fetch mandi price data ---
        price_data: dict = {}
        trend_data: list[dict] = []

        if commodity:
            try:
                price_data = await get_mandi_price(
                    commodity=commodity, market=market, state=state
                )
            except Exception:
                logger.exception("[%s] Mandi price API failed for '%s'", self.name, commodity)

            try:
                trend_data = await get_price_trend(
                    commodity=commodity, market=market, days=7
                )
            except Exception:
                logger.exception("[%s] Price trend API failed for '%s'", self.name, commodity)

        # --- Step 3: Build context for LLM ---
        extra_parts: list[str] = []

        if commodity:
            extra_parts.append(f"Commodity identified: {commodity}")

        if price_data:
            extra_parts.append(
                f"Current mandi price data:\n{json.dumps(price_data, indent=2, default=str)}"
            )
        else:
            extra_parts.append(
                "Live mandi price data is currently unavailable. "
                "Provide general market guidance based on seasonal patterns."
            )

        if trend_data:
            extra_parts.append(
                f"7-day price trend:\n{json.dumps(trend_data, indent=2, default=str)}"
            )

        if state:
            extra_parts.append(f"Farmer's state: {state}")
        if market:
            extra_parts.append(f"Preferred market/mandi: {market}")

        extra_context = "\n\n".join(extra_parts)

        # --- Step 4: Generate advisory ---
        reply = await self.generate_reply(
            message=message,
            conversation_history=conversation_history,
            extra_context=extra_context,
        )

        return self.format_response(
            reply=reply,
            intent="market_price",
            metadata={
                "commodity": commodity,
                "price_data": price_data,
                "trend_data": trend_data,
                "state": state,
                "market": market,
            },
        )

    async def _extract_commodity(self, message: str) -> str:
        """Use LLM to extract the primary commodity name from the farmer's message.

        Also checks a local alias dictionary for common Hindi crop names.

        Args:
            message: The farmer's raw message text.

        Returns:
            An English commodity name (e.g. ``'wheat'``), or empty string if
            no commodity could be identified.
        """
        # Quick local lookup first
        lower_msg = message.lower()
        for hindi, english in _COMMODITY_ALIASES.items():
            if hindi in message or english in lower_msg:
                return english

        # Fall back to LLM extraction
        try:
            extraction_prompt = (
                "Extract the primary crop or commodity name from the following farmer's "
                "message. Respond with ONLY the commodity name in English (e.g., 'wheat', "
                "'rice', 'cotton'). If no commodity is mentioned, respond with 'unknown'.\n\n"
                f"Message: {message}"
            )
            result = await self.llm.chat(
                messages=[{"role": "user", "content": extraction_prompt}],
                system_prompt="You are a commodity name extractor. Respond with one word only.",
                max_tokens=20,
            )
            commodity = result.strip().lower().strip("'\".")
            return "" if commodity == "unknown" else commodity
        except Exception:
            logger.exception("[%s] Commodity extraction failed", self.name)
            return ""
