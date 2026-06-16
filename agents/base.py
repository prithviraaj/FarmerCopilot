"""
Base agent module for the FarmerCopilot multi-agent system.

Provides the abstract BaseAgent class that all specialist sub-agents inherit from.
Each sub-agent must implement the `handle` method to process user messages
and return structured response dicts.
"""

import logging
from abc import ABC, abstractmethod
from typing import Optional

from tools.llm import LLMClient, llm_client

logger = logging.getLogger(__name__)


class BaseAgent(ABC):
    """Abstract base class for all FarmerCopilot specialist agents.

    Every sub-agent (CropAdvisor, Weather, Scheme, Market, Insurance)
    extends this class and implements the ``handle`` method.

    Attributes:
        name: Human-readable agent name used in response metadata.
        description: Short description of the agent's capabilities.
        system_prompt: The LLM system prompt that configures this agent's persona.
        llm: Reference to the shared :class:`LLMClient` singleton.
    """

    name: str = "base_agent"
    description: str = "Base agent"
    system_prompt: str = ""

    def __init__(self) -> None:
        self.llm: LLMClient = llm_client
        logger.info("Initialized agent: %s", self.name)

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abstractmethod
    async def handle(
        self,
        session_id: str,
        message: str,
        language: str = "hi",
        context: Optional[dict] = None,
    ) -> dict:
        """Process an incoming user message and return a structured response.

        Args:
            session_id: Unique conversation/session identifier.
            message: The user's message text (may already be translated to English).
            language: ISO-639-1 language code preferred by the farmer (default ``'hi'``).
            context: Optional dict with extra contextual info such as location,
                     crop season, or prior conversation summary.

        Returns:
            A dict with keys:
                - ``reply`` (str): The agent's textual response.
                - ``intent`` (str): Classified intent label.
                - ``agent`` (str): Name of this agent.
                - ``language`` (str): Language code of the reply.
                - ``metadata`` (dict): Any additional structured data
                  (e.g. weather forecast, mandi prices).
        """
        ...

    # ------------------------------------------------------------------
    # Helper utilities
    # ------------------------------------------------------------------

    async def generate_reply(
        self,
        message: str,
        conversation_history: str = "",
        extra_context: str = "",
    ) -> str:
        """Build an LLM prompt from the message, history, and context, then call the model.

        Args:
            message: The current user message.
            conversation_history: Serialised prior conversation turns.
            extra_context: Additional contextual information to inject (e.g.
                           weather data, scheme details).

        Returns:
            The raw text reply from the LLM.
        """
        messages: list[dict] = []

        if conversation_history:
            messages.append(
                {
                    "role": "system",
                    "content": f"Previous conversation:\n{conversation_history}",
                }
            )

        if extra_context:
            messages.append(
                {
                    "role": "system",
                    "content": f"Additional context:\n{extra_context}",
                }
            )

        messages.append({"role": "user", "content": message})

        logger.debug(
            "[%s] Generating reply – %d message(s) in prompt", self.name, len(messages)
        )

        try:
            reply = await self.llm.chat(
                messages=messages,
                system_prompt=self.system_prompt,
                max_tokens=1024,
            )
            return reply
        except Exception:
            logger.exception("[%s] LLM call failed", self.name)
            raise

    def format_response(
        self,
        reply: str,
        intent: str,
        metadata: Optional[dict] = None,
    ) -> dict:
        """Create the standardised response dict returned by every agent.

        Args:
            reply: The textual response to send to the farmer.
            intent: The classified intent label (e.g. ``'crop_advisory'``).
            metadata: Optional supplementary structured data.

        Returns:
            The canonical response dict consumed by the orchestrator.
        """
        return {
            "reply": reply,
            "intent": intent,
            "agent": self.name,
            "language": "en",  # orchestrator will translate if needed
            "metadata": metadata or {},
        }
