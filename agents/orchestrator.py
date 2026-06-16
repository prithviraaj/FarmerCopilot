"""
Orchestrator Agent for FarmerCopilot.

The central router that receives every incoming farmer message, classifies
intent, routes to the appropriate specialist sub-agent, handles session
history, and performs language translation for the final response.
"""

import logging
from typing import Optional

from tools.llm import llm_client
from tools.bhashini import bhashini_translate
from db.session_store import SessionStore

from agents.crop_advisor import CropAdvisorAgent
from agents.weather_agent import WeatherAgent
from agents.scheme_advisor import SchemeAdvisorAgent
from agents.market_agent import MarketAgent
from agents.insurance_agent import InsuranceAgent

logger = logging.getLogger(__name__)

# Intent labels used by the classifier
INTENTS: list[str] = [
    "crop_advisory",
    "weather",
    "scheme_eligibility",
    "market_price",
    "insurance_claim",
    "general",
]


class OrchestratorAgent:
    """Central routing agent for the FarmerCopilot multi-agent system.

    The orchestrator is **not** a sub-class of :class:`BaseAgent` — it acts as
    the entry-point router that:

    1. Persists the user message in session history.
    2. Retrieves conversation context from :class:`SessionStore`.
    3. Classifies intent using the LLM.
    4. Dispatches to the matching specialist sub-agent.
    5. Persists the agent reply in session history.
    6. Translates the reply to the farmer's language via Bhashini (if not English).
    7. Returns a unified response dict.

    Attributes:
        session_store: Manages per-session conversation history.
        agents: Registry mapping intent labels to agent instances.
        llm: Shared LLM client used for intent classification.
    """

    def __init__(self) -> None:
        """Initialise the orchestrator, session store, and all sub-agents."""
        self.session_store = SessionStore()
        self.llm = llm_client

        # --- Sub-agent registry ---
        self._crop_advisor = CropAdvisorAgent()
        self._weather_agent = WeatherAgent()
        self._scheme_advisor = SchemeAdvisorAgent()
        self._market_agent = MarketAgent()
        self._insurance_agent = InsuranceAgent()

        self.agents: dict[str, object] = {
            "crop_advisory": self._crop_advisor,
            "weather": self._weather_agent,
            "scheme_eligibility": self._scheme_advisor,
            "market_price": self._market_agent,
            "insurance_claim": self._insurance_agent,
        }

        logger.info(
            "OrchestratorAgent initialised with %d specialist agents: %s",
            len(self.agents),
            ", ".join(self.agents.keys()),
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def handle(
        self,
        session_id: str,
        message: str,
        language: str = "hi",
        location: Optional[dict] = None,
    ) -> dict:
        """Process an incoming farmer message end-to-end.

        Args:
            session_id: Unique session / conversation identifier.
            message: The farmer's message (may be in any supported language).
            language: ISO-639-1 language code of the farmer's preferred language
                      (default ``'hi'`` for Hindi).
            location: Optional dict with ``latitude`` and ``longitude`` keys.

        Returns:
            A dict with keys:
                - ``reply`` (str): Final response in the farmer's language.
                - ``intent`` (str): Classified intent label.
                - ``sub_agent`` (str): Name of the sub-agent that handled the query.
                - ``language`` (str): Language of the reply.
                - ``metadata`` (dict): Additional structured data from the sub-agent.
        """
        logger.info(
            "[orchestrator] New message – session=%s, lang=%s, msg='%s'",
            session_id,
            language,
            message[:80],
        )

        # 1. Persist the user message
        await self.session_store.add_message(session_id, role="user", content=message)

        # 2. Get conversation context
        conversation_context = await self.session_store.get_context(session_id)

        # 3. Classify intent
        intent = await self._classify_intent(message, conversation_context)
        logger.info("[orchestrator] Classified intent: %s", intent)

        # 4. Build context dict for the sub-agent
        agent_context: dict = {
            "conversation_history": conversation_context,
            "location": location or {},
            "language": language,
        }

        # 5. Route to appropriate sub-agent (or handle general queries locally)
        if intent in self.agents:
            agent = self.agents[intent]
            logger.info("[orchestrator] Routing to sub-agent: %s", agent.name)
            result = await agent.handle(
                session_id=session_id,
                message=message,
                language=language,
                context=agent_context,
            )
        else:
            # "general" intent — answer directly with a generic helpful response
            logger.info("[orchestrator] Handling 'general' intent locally")
            result = await self._handle_general(message, conversation_context)

        reply_text: str = result.get("reply", "")
        sub_agent_name: str = result.get("agent", "orchestrator")

        # 6. Persist the agent reply
        await self.session_store.add_message(
            session_id, role="assistant", content=reply_text
        )

        # 7. Translate if the farmer's language is not English
        if language != "en" and reply_text:
            try:
                translated_reply = await bhashini_translate(
                    text=reply_text,
                    src_lang="en",
                    tgt_lang=language,
                )
                reply_text = translated_reply
                logger.info(
                    "[orchestrator] Translated reply to '%s' (%d chars)",
                    language,
                    len(reply_text),
                )
            except Exception:
                logger.exception(
                    "[orchestrator] Translation failed (en → %s); returning English reply",
                    language,
                )

        # 8. Build final response
        return {
            "reply": reply_text,
            "intent": intent,
            "sub_agent": sub_agent_name,
            "language": language,
            "metadata": result.get("metadata", {}),
        }

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    async def _classify_intent(self, message: str, context: str) -> str:
        """Classify the farmer's message into one of the known intents.

        Uses :meth:`LLMClient.classify_intent` with conversation context
        prepended to the message for better accuracy.

        Args:
            message: The farmer's raw message.
            context: Serialised conversation history / context summary.

        Returns:
            One of the intent labels from :data:`INTENTS`.
        """
        # Provide context-enriched text for better classification
        enriched_text = message
        if context:
            enriched_text = (
                f"[Conversation context: {context[-500:]}]\n\n"
                f"Current message: {message}"
            )

        try:
            intent = await self.llm.classify_intent(
                text=enriched_text,
                intents=INTENTS,
            )
            # Validate the returned intent
            if intent not in INTENTS:
                logger.warning(
                    "[orchestrator] LLM returned unknown intent '%s'; defaulting to 'general'",
                    intent,
                )
                return "general"
            return intent
        except Exception:
            logger.exception("[orchestrator] Intent classification failed; defaulting to 'general'")
            return "general"

    async def _handle_general(self, message: str, context: str) -> dict:
        """Handle general / unclassified queries with a helpful response.

        Args:
            message: The farmer's message.
            context: Conversation history context.

        Returns:
            A response dict in the standard agent format.
        """
        system_prompt = (
            "You are FarmerCopilot (किसान सहायक), a friendly and knowledgeable "
            "assistant for Indian farmers. You help with general agricultural "
            "questions. If the question is about a specific topic (weather, "
            "schemes, market prices, insurance, crop advice), let the farmer "
            "know you can help with that too — just ask them to be specific.\n\n"
            "Be warm, helpful, and practical. Respond in English; the system "
            "will translate to the farmer's language."
        )

        messages: list[dict] = []
        if context:
            messages.append(
                {"role": "system", "content": f"Previous conversation:\n{context}"}
            )
        messages.append({"role": "user", "content": message})

        try:
            reply = await self.llm.chat(
                messages=messages,
                system_prompt=system_prompt,
                max_tokens=1024,
            )
        except Exception:
            logger.exception("[orchestrator] General query LLM call failed")
            reply = (
                "Namaste! I'm FarmerCopilot, your farming assistant. "
                "I can help you with crop advice, weather forecasts, government "
                "schemes, market prices, and insurance claims. "
                "Please tell me what you need help with!"
            )

        return {
            "reply": reply,
            "intent": "general",
            "agent": "orchestrator",
            "language": "en",
            "metadata": {},
        }
