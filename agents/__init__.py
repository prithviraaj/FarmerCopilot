"""
FarmerCopilot Agents Package.

Exports the orchestrator, base agent, and all five specialist sub-agents
for the multi-agent Indian farmer advisory system.
"""

from agents.base import BaseAgent
from agents.orchestrator import OrchestratorAgent
from agents.crop_advisor import CropAdvisorAgent
from agents.weather_agent import WeatherAgent
from agents.scheme_advisor import SchemeAdvisorAgent
from agents.market_agent import MarketAgent
from agents.insurance_agent import InsuranceAgent

__all__ = [
    "BaseAgent",
    "OrchestratorAgent",
    "CropAdvisorAgent",
    "WeatherAgent",
    "SchemeAdvisorAgent",
    "MarketAgent",
    "InsuranceAgent",
]
