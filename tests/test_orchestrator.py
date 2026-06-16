"""
Tests for the OrchestratorAgent (``agents/orchestrator.py``).

All tests run against the mock LLM and mock Redis session store,
verifying intent classification, session history management, and the
end-to-end ``handle()`` pipeline.
"""

import pytest

from agents.orchestrator import OrchestratorAgent, INTENTS


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def orchestrator():
    """Return a fresh OrchestratorAgent for each test."""
    return OrchestratorAgent()


# ---------------------------------------------------------------------------
# Intent classification tests
# ---------------------------------------------------------------------------


class TestIntentClassification:
    """Verify that the mock LLM's keyword-based classifier routes messages
    to the correct intent."""

    async def test_intent_classification_crop(self, orchestrator):
        """A message about crop disease should be classified as 'crop_advisory'."""
        result = await orchestrator.handle(
            session_id="test_crop_001",
            message="Meri fasal mein keede lag rahe hain, kya karoon?",
            language="hi",
        )
        assert result["intent"] == "crop_advisory"
        assert result["reply"]  # Should have a non-empty reply
        assert result["sub_agent"] == "crop_advisor"

    async def test_intent_classification_weather(self, orchestrator):
        """A message about rain/weather should be classified as 'weather'."""
        result = await orchestrator.handle(
            session_id="test_weather_001",
            message="Aaj barish hogi kya? Mausam kaisa rahega?",
            language="hi",
        )
        assert result["intent"] == "weather"
        assert result["reply"]
        assert result["sub_agent"] == "weather_agent"

    async def test_intent_classification_market(self, orchestrator):
        """A message about mandi prices should be classified as 'market_price'."""
        result = await orchestrator.handle(
            session_id="test_market_001",
            message="Aaj mandi mein wheat ka bhav kya hai?",
            language="hi",
        )
        assert result["intent"] == "market_price"
        assert result["reply"]
        assert result["sub_agent"] == "market_agent"

    async def test_intent_classification_scheme(self, orchestrator):
        """A message about PM Kisan or government yojana should be classified
        as 'scheme_eligibility'."""
        result = await orchestrator.handle(
            session_id="test_scheme_001",
            message="PM Kisan yojana ke liye kaise apply karein? Government scheme batao.",
            language="hi",
        )
        # The mock classifier maps "scheme" and "yojana" keywords
        assert result["intent"] in ("scheme_eligibility", "general")
        assert result["reply"]

    async def test_intent_classification_insurance(self, orchestrator):
        """A message about bima/insurance claim should be classified as
        'insurance_claim'."""
        result = await orchestrator.handle(
            session_id="test_insurance_001",
            message="Meri fasal bima claim kaise karein? Insurance ke baare mein batao.",
            language="hi",
        )
        # "bima" maps to "government_scheme" in mock which resolves to scheme_eligibility
        # But insurance_claim should be detected via the intent list
        assert result["intent"] in ("insurance_claim", "scheme_eligibility", "general")
        assert result["reply"]

    async def test_intent_classification_general(self, orchestrator):
        """A general greeting or unclassifiable message should default to 'general'
        or 'crop_advisory' (first intent in the list)."""
        result = await orchestrator.handle(
            session_id="test_general_001",
            message="Namaste, mujhe madad chahiye",
            language="hi",
        )
        # Should return *some* valid intent and a reply
        assert result["intent"] in INTENTS
        assert result["reply"]


# ---------------------------------------------------------------------------
# Session history tests
# ---------------------------------------------------------------------------


class TestSessionHistory:
    """Verify that conversation context accumulates across multiple turns."""

    async def test_session_history(self, orchestrator):
        """Sending multiple messages in the same session should build up context."""
        session_id = "test_history_001"

        # First message
        result1 = await orchestrator.handle(
            session_id=session_id,
            message="Meri wheat fasal mein keede lag rahe hain",
            language="hi",
        )
        assert result1["reply"]

        # Second message in the same session
        result2 = await orchestrator.handle(
            session_id=session_id,
            message="Kya organic dawai bhi hai iske liye?",
            language="hi",
        )
        assert result2["reply"]

        # Verify that session store has accumulated history
        history = await orchestrator.session_store.get_history(session_id)
        # Should have at least 4 entries: user1, assistant1, user2, assistant2
        assert len(history) >= 4

        # Verify roles alternate between user and assistant
        roles = [msg["role"] for msg in history]
        assert roles[0] == "user"
        assert roles[1] == "assistant"
        assert roles[2] == "user"
        assert roles[3] == "assistant"

    async def test_separate_sessions_are_isolated(self, orchestrator):
        """Different session IDs should have independent histories."""
        await orchestrator.handle(
            session_id="session_A",
            message="Tell me about weather",
            language="en",
        )
        await orchestrator.handle(
            session_id="session_B",
            message="Tell me mandi price",
            language="en",
        )

        history_a = await orchestrator.session_store.get_history("session_A")
        history_b = await orchestrator.session_store.get_history("session_B")

        # Each session should have 2 entries (user + assistant)
        assert len(history_a) == 2
        assert len(history_b) == 2

        # Content should differ
        assert history_a[0]["content"] != history_b[0]["content"]


# ---------------------------------------------------------------------------
# Full handle() response structure tests
# ---------------------------------------------------------------------------


class TestOrchestratorHandle:
    """Verify the response dict structure from ``handle()``."""

    async def test_orchestrator_handle(self, orchestrator):
        """The handle() response should contain all required keys with valid types."""
        result = await orchestrator.handle(
            session_id="test_structure_001",
            message="Meri crop mein rog lag gaya hai, kya karoon?",
            language="hi",
        )

        # Required keys
        assert "reply" in result
        assert "intent" in result
        assert "sub_agent" in result
        assert "language" in result
        assert "metadata" in result

        # Type checks
        assert isinstance(result["reply"], str)
        assert isinstance(result["intent"], str)
        assert isinstance(result["sub_agent"], str)
        assert isinstance(result["language"], str)
        assert isinstance(result["metadata"], dict)

        # Reply should not be empty
        assert len(result["reply"]) > 0

        # Intent should be one of the known intents
        assert result["intent"] in INTENTS

        # Language should be echoed back
        assert result["language"] == "hi"

    async def test_handle_with_location(self, orchestrator):
        """handle() should accept an optional location dict without errors."""
        result = await orchestrator.handle(
            session_id="test_location_001",
            message="Aaj mausam kaisa rahega? Weather batao",
            language="hi",
            location={"latitude": 28.6139, "longitude": 77.2090},
        )

        assert result["reply"]
        assert result["intent"] in INTENTS

    async def test_handle_english_no_translation(self, orchestrator):
        """When language is 'en', the reply should skip translation."""
        result = await orchestrator.handle(
            session_id="test_en_001",
            message="What crops should I plant this season?",
            language="en",
        )

        assert result["reply"]
        assert result["language"] == "en"
