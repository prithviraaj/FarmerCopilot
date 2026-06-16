"""
Tests for individual specialist sub-agents.

Each agent is instantiated directly and its ``handle()`` method is called
with representative queries. All tests verify the response dict structure
(``reply``, ``intent``, ``agent``, ``language``) and content relevance.

Mock mode is enabled by default — no real API keys are needed.
"""

import pytest

from agents.crop_advisor import CropAdvisorAgent
from agents.weather_agent import WeatherAgent
from agents.scheme_advisor import SchemeAdvisorAgent
from agents.market_agent import MarketAgent
from agents.insurance_agent import InsuranceAgent


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def crop_advisor():
    """Return a fresh CropAdvisorAgent instance."""
    return CropAdvisorAgent()


@pytest.fixture
def weather_agent():
    """Return a fresh WeatherAgent instance."""
    return WeatherAgent()


@pytest.fixture
def scheme_advisor():
    """Return a fresh SchemeAdvisorAgent instance."""
    return SchemeAdvisorAgent()


@pytest.fixture
def market_agent():
    """Return a fresh MarketAgent instance."""
    return MarketAgent()


@pytest.fixture
def insurance_agent():
    """Return a fresh InsuranceAgent instance."""
    return InsuranceAgent()


# ---------------------------------------------------------------------------
# Helper to validate response dict
# ---------------------------------------------------------------------------


def _assert_valid_response(result: dict, expected_agent: str, expected_intent: str):
    """Assert the response dict has the required structure and values."""
    assert isinstance(result, dict), "Response should be a dict"

    # Required keys
    assert "reply" in result, "Response must contain 'reply'"
    assert "intent" in result, "Response must contain 'intent'"
    assert "agent" in result, "Response must contain 'agent'"
    assert "language" in result, "Response must contain 'language'"

    # Type checks
    assert isinstance(result["reply"], str), "'reply' must be a string"
    assert isinstance(result["intent"], str), "'intent' must be a string"
    assert isinstance(result["agent"], str), "'agent' must be a string"
    assert isinstance(result["language"], str), "'language' must be a string"

    # Value checks
    assert len(result["reply"]) > 0, "'reply' must not be empty"
    assert result["agent"] == expected_agent, f"Expected agent '{expected_agent}', got '{result['agent']}'"
    assert result["intent"] == expected_intent, f"Expected intent '{expected_intent}', got '{result['intent']}'"


# ---------------------------------------------------------------------------
# CropAdvisorAgent tests
# ---------------------------------------------------------------------------


class TestCropAdvisorAgent:
    """Tests for the CropAdvisorAgent."""

    async def test_crop_advisor_text(self, crop_advisor):
        """A text query about crops should return a crop advisory response."""
        result = await crop_advisor.handle(
            session_id="test_crop_text_001",
            message="Mere gehun ki fasal mein peelay patte aa rahe hain, kya karoon?",
            language="hi",
            context={"conversation_history": ""},
        )

        _assert_valid_response(result, "crop_advisor", "crop_advisory")
        assert "metadata" in result
        assert result["metadata"].get("mode") == "text"

    async def test_crop_advisor_image(self, crop_advisor):
        """A message with [IMAGE] prefix should trigger vision analysis and
        return a crop disease identification response."""
        result = await crop_advisor.handle(
            session_id="test_crop_image_001",
            message="[IMAGE] https://example.com/diseased_crop.jpg",
            language="hi",
            context={"conversation_history": ""},
        )

        _assert_valid_response(result, "crop_advisor", "crop_advisory")
        assert "metadata" in result
        assert result["metadata"].get("mode") == "vision"
        assert result["metadata"].get("image_url") == "https://example.com/diseased_crop.jpg"

    async def test_crop_advisor_image_with_text(self, crop_advisor):
        """An [IMAGE] message with additional text should use that text as the
        analysis prompt."""
        result = await crop_advisor.handle(
            session_id="test_crop_image_text_001",
            message="[IMAGE] https://example.com/leaf.jpg Ye konsa rog hai?",
            language="hi",
            context={"conversation_history": ""},
        )

        _assert_valid_response(result, "crop_advisor", "crop_advisory")
        assert result["metadata"].get("mode") == "vision"

    async def test_crop_advisor_with_context(self, crop_advisor):
        """The agent should accept conversation history context without errors."""
        result = await crop_advisor.handle(
            session_id="test_crop_context_001",
            message="Iske liye organic dawai batao",
            language="hi",
            context={
                "conversation_history": "user: Meri fasal mein rog lag gaya\nassistant: Yeh leaf blight ho sakta hai.",
                "location": {"latitude": 28.6, "longitude": 77.2},
            },
        )

        _assert_valid_response(result, "crop_advisor", "crop_advisory")


# ---------------------------------------------------------------------------
# WeatherAgent tests
# ---------------------------------------------------------------------------


class TestWeatherAgent:
    """Tests for the WeatherAgent."""

    async def test_weather_agent(self, weather_agent):
        """A weather query should return a response with weather data in metadata."""
        result = await weather_agent.handle(
            session_id="test_weather_001",
            message="Aaj mausam kaisa hai? Kya barish hogi?",
            language="hi",
            context={"conversation_history": ""},
        )

        _assert_valid_response(result, "weather_agent", "weather")
        assert "metadata" in result

        metadata = result["metadata"]
        # Should contain location coordinates
        assert "latitude" in metadata
        assert "longitude" in metadata
        # Should contain forecast data (mock or real)
        assert "forecast" in metadata

    async def test_weather_agent_with_location(self, weather_agent):
        """When location is provided, the agent should use those coordinates."""
        result = await weather_agent.handle(
            session_id="test_weather_loc_001",
            message="Weather forecast for my area",
            language="en",
            context={
                "conversation_history": "",
                "location": {"latitude": 28.6139, "longitude": 77.2090},
            },
        )

        _assert_valid_response(result, "weather_agent", "weather")
        assert result["metadata"]["latitude"] == 28.6139
        assert result["metadata"]["longitude"] == 77.2090

    async def test_weather_agent_default_location(self, weather_agent):
        """Without location context, the agent should use default coordinates (Bhopal)."""
        result = await weather_agent.handle(
            session_id="test_weather_default_001",
            message="Kya mausam theek hai spraying ke liye?",
            language="hi",
        )

        _assert_valid_response(result, "weather_agent", "weather")
        # Default is Bhopal: 23.2599, 77.4126
        assert result["metadata"]["latitude"] == pytest.approx(23.2599, abs=0.01)
        assert result["metadata"]["longitude"] == pytest.approx(77.4126, abs=0.01)


# ---------------------------------------------------------------------------
# SchemeAdvisorAgent tests
# ---------------------------------------------------------------------------


class TestSchemeAdvisorAgent:
    """Tests for the SchemeAdvisorAgent."""

    async def test_scheme_advisor(self, scheme_advisor):
        """A query about government schemes should mention relevant schemes."""
        result = await scheme_advisor.handle(
            session_id="test_scheme_001",
            message="PM Kisan yojana ke baare mein batao. Kya eligibility hai?",
            language="hi",
            context={"conversation_history": ""},
        )

        _assert_valid_response(result, "scheme_advisor", "scheme_eligibility")
        assert "metadata" in result
        # The metadata should track which schemes were discussed
        assert "schemes_discussed" in result["metadata"]

    async def test_scheme_advisor_knowledge_base(self, scheme_advisor):
        """The agent should have a populated knowledge base of schemes."""
        assert len(scheme_advisor.schemes) > 0
        assert "PM-KISAN" in scheme_advisor.schemes
        assert "PMFBY" in scheme_advisor.schemes
        assert "KCC" in scheme_advisor.schemes

    async def test_scheme_advisor_insurance_query(self, scheme_advisor):
        """A query about PMFBY should be handled and mention the scheme."""
        result = await scheme_advisor.handle(
            session_id="test_scheme_pmfby_001",
            message="PMFBY fasal bima ke liye kaise apply karein?",
            language="hi",
            context={"conversation_history": ""},
        )

        _assert_valid_response(result, "scheme_advisor", "scheme_eligibility")


# ---------------------------------------------------------------------------
# MarketAgent tests
# ---------------------------------------------------------------------------


class TestMarketAgent:
    """Tests for the MarketAgent."""

    async def test_market_agent(self, market_agent):
        """A mandi price query should return price data in the response."""
        result = await market_agent.handle(
            session_id="test_market_001",
            message="Aaj wheat ka mandi bhav kya hai?",
            language="hi",
            context={"conversation_history": ""},
        )

        _assert_valid_response(result, "market_agent", "market_price")
        assert "metadata" in result

        metadata = result["metadata"]
        # Should contain commodity info
        assert "commodity" in metadata
        # Should contain price data (mock or real)
        assert "price_data" in metadata

    async def test_market_agent_hindi_commodity(self, market_agent):
        """The agent should recognise Hindi crop names via the alias dictionary."""
        result = await market_agent.handle(
            session_id="test_market_hindi_001",
            message="प्याज का भाव क्या है आज मंडी में?",
            language="hi",
            context={"conversation_history": ""},
        )

        _assert_valid_response(result, "market_agent", "market_price")
        # प्याज should be mapped to "onion"
        assert result["metadata"].get("commodity") == "onion"

    async def test_market_agent_with_state(self, market_agent):
        """The agent should accept state context for market filtering."""
        result = await market_agent.handle(
            session_id="test_market_state_001",
            message="Tomato price in Nashik mandi",
            language="en",
            context={
                "conversation_history": "",
                "state": "Maharashtra",
                "market": "Nashik",
            },
        )

        _assert_valid_response(result, "market_agent", "market_price")


# ---------------------------------------------------------------------------
# InsuranceAgent tests
# ---------------------------------------------------------------------------


class TestInsuranceAgent:
    """Tests for the InsuranceAgent."""

    async def test_insurance_agent(self, insurance_agent):
        """An insurance claim query should return guidance with helpline info."""
        result = await insurance_agent.handle(
            session_id="test_insurance_001",
            message="Meri fasal barbaad ho gayi baarish se. Insurance claim kaise karein?",
            language="hi",
            context={"conversation_history": ""},
        )

        _assert_valid_response(result, "insurance_agent", "insurance_claim")
        assert "metadata" in result

        metadata = result["metadata"]
        # Should contain helpline and portal info
        assert "helpline" in metadata
        assert "portal" in metadata
        assert "claim_intimation_window" in metadata

        # Verify the metadata values
        assert "14447" in metadata["helpline"]
        assert "pmfby.gov.in" in metadata["portal"]
        assert "72 hours" in metadata["claim_intimation_window"]

    async def test_insurance_agent_knowledge(self, insurance_agent):
        """The agent should have a populated insurance knowledge base."""
        assert insurance_agent.knowledge is not None
        assert "claim_process_steps" in insurance_agent.knowledge
        assert len(insurance_agent.knowledge["claim_process_steps"]) == 6
        assert "required_documents" in insurance_agent.knowledge
        assert "covered_risks" in insurance_agent.knowledge
        assert "premium_rates" in insurance_agent.knowledge

    async def test_insurance_agent_document_query(self, insurance_agent):
        """A query about documents should return a valid response."""
        result = await insurance_agent.handle(
            session_id="test_insurance_docs_001",
            message="Insurance claim ke liye konse documents chahiye?",
            language="hi",
            context={"conversation_history": ""},
        )

        _assert_valid_response(result, "insurance_agent", "insurance_claim")
        assert len(result["reply"]) > 0
