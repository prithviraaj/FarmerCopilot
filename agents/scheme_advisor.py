"""
Government Scheme Advisor Agent for FarmerCopilot.

Guides Indian farmers on eligibility, application processes, deadlines, and
benefits of major central and state government agricultural schemes using a
built-in knowledge base augmented by LLM reasoning.
"""

import logging
from typing import Optional

from agents.base import BaseAgent

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Built-in knowledge base of major Indian agricultural schemes
# ---------------------------------------------------------------------------
SCHEME_KNOWLEDGE_BASE: dict[str, dict] = {
    "PM-KISAN": {
        "full_name": "Pradhan Mantri Kisan Samman Nidhi",
        "benefit": "₹6,000 per year in 3 equal instalments of ₹2,000 directly to bank account.",
        "eligibility": (
            "All land-holding farmer families (subject to exclusion criteria). "
            "Farmer must have cultivable land in their name. Institutional land holders, "
            "income-tax payers, and government employees are excluded."
        ),
        "how_to_apply": (
            "1. Visit https://pmkisan.gov.in or your nearest CSC (Common Service Centre).\n"
            "2. Provide Aadhaar number, bank account details, and land ownership records.\n"
            "3. Application is verified by state/district authorities.\n"
            "4. Track status on the PM-KISAN portal using Aadhaar or phone number."
        ),
        "documents_required": [
            "Aadhaar card",
            "Bank account passbook (Aadhaar-linked)",
            "Land ownership documents (khatauni / patta)",
            "Mobile number",
        ],
        "helpline": "155261 or 011-24300606",
        "portal": "https://pmkisan.gov.in",
    },
    "PMFBY": {
        "full_name": "Pradhan Mantri Fasal Bima Yojana",
        "benefit": (
            "Crop insurance cover against natural calamities, pests, and diseases. "
            "Premium: Kharif 2%, Rabi 1.5%, commercial/horticultural 5% of sum insured. "
            "Remaining premium paid by Govt."
        ),
        "eligibility": (
            "All farmers (including sharecroppers and tenant farmers) growing notified "
            "crops in notified areas. Mandatory for loanee farmers, voluntary for others."
        ),
        "how_to_apply": (
            "1. Apply through your bank (if loanee) or at CSC / insurance company branch.\n"
            "2. Online: visit https://pmfby.gov.in and apply with crop & land details.\n"
            "3. Enrolment window: within 2 weeks of sowing for non-loanee farmers.\n"
            "4. Ensure your bank account is linked with Aadhaar."
        ),
        "claim_process": (
            "1. Intimate crop loss within 72 hours to insurance company / bank / "
            "toll-free number 14447.\n"
            "2. Field inspection (Crop Cutting Experiments) by insurance company.\n"
            "3. Claim settled within 2 months of harvest."
        ),
        "documents_required": [
            "Aadhaar card",
            "Land records / tenancy agreement",
            "Bank account details",
            "Sowing certificate from Patwari / agriculture officer",
        ],
        "helpline": "14447",
        "portal": "https://pmfby.gov.in",
    },
    "PM-KMY": {
        "full_name": "Pradhan Mantri Kisan Maandhan Yojana",
        "benefit": (
            "Monthly pension of ₹3,000 after age 60. Voluntary contribution of "
            "₹55-₹200 per month (based on entry age 18-40 years), matched by government."
        ),
        "eligibility": (
            "Small and marginal farmers (landholding up to 2 hectares) aged 18-40 years. "
            "Should not be covered under NPS, ESIC, or EPFO."
        ),
        "how_to_apply": (
            "1. Visit nearest CSC with Aadhaar and bank details.\n"
            "2. Self-registration at https://maandhan.in using Aadhaar.\n"
            "3. Monthly contribution auto-debited from bank account."
        ),
        "documents_required": [
            "Aadhaar card",
            "Savings bank account / Jan Dhan account passbook",
            "Land ownership documents",
            "Mobile number",
        ],
        "helpline": "1800-267-6888 (toll-free)",
        "portal": "https://maandhan.in",
    },
    "Soil Health Card": {
        "full_name": "Soil Health Card Scheme",
        "benefit": (
            "Free soil testing and a Soil Health Card with crop-wise fertilizer "
            "recommendations. Helps optimise fertilizer use, reduce cost, and "
            "improve soil fertility."
        ),
        "eligibility": "All farmers can avail this scheme. No specific restrictions.",
        "how_to_apply": (
            "1. Contact your nearest agricultural department office or KVK.\n"
            "2. Soil samples are collected by trained personnel.\n"
            "3. Testing done at government laboratories.\n"
            "4. Soil Health Card delivered to farmer within 3-4 weeks.\n"
            "5. Online: check https://soilhealth.dac.gov.in for your card."
        ),
        "documents_required": [
            "Aadhaar card (optional, for tracking)",
            "Land survey number or khasra details",
        ],
        "helpline": "Contact local KVK or agriculture department",
        "portal": "https://soilhealth.dac.gov.in",
    },
    "KCC": {
        "full_name": "Kisan Credit Card",
        "benefit": (
            "Short-term credit for crop production at subsidised interest rate "
            "(currently 4% per annum with prompt repayment). Credit limit based on "
            "operational land holding, cropping pattern, and scale of finance."
        ),
        "eligibility": (
            "Owner cultivators, tenant farmers, sharecroppers, SHG groups, and "
            "joint liability groups of farmers. Also available for animal husbandry "
            "and fisheries."
        ),
        "how_to_apply": (
            "1. Apply at your nearest bank branch (any scheduled commercial bank, "
            "cooperative bank, or Regional Rural Bank).\n"
            "2. Fill KCC application form with land and crop details.\n"
            "3. Bank processes and sanctions credit limit.\n"
            "4. Card issued within 14 working days."
        ),
        "documents_required": [
            "Aadhaar card",
            "PAN card (for limits above ₹1.6 lakh)",
            "Land ownership / tenancy documents",
            "Passport-size photographs",
            "Bank account details",
        ],
        "helpline": "Contact your bank branch",
        "portal": "Apply through your bank; PM-KISAN beneficiaries can apply via https://pmkisan.gov.in",
    },
    "eNAM": {
        "full_name": "National Agriculture Market (eNAM)",
        "benefit": (
            "Online trading platform for agricultural commodities. Provides "
            "transparent price discovery, better prices for farmers, and access "
            "to multiple markets across India without physical presence."
        ),
        "eligibility": (
            "Any farmer can register. Mandi must be integrated with eNAM. "
            "Currently 1,000+ mandis across 18+ states and 3 UTs."
        ),
        "how_to_apply": (
            "1. Register at your local APMC mandi or online at https://enam.gov.in.\n"
            "2. Provide Aadhaar, bank details, and mobile number.\n"
            "3. Get a unique farmer ID and start trading online.\n"
            "4. Use the eNAM mobile app for real-time prices and trading."
        ),
        "documents_required": [
            "Aadhaar card",
            "Bank account details",
            "Mobile number",
            "Mandi licence (for traders)",
        ],
        "helpline": "1800-270-0224 (toll-free)",
        "portal": "https://enam.gov.in",
    },
}

_SYSTEM_PROMPT = f"""\
You are **YojanaMitra** 📋, an expert advisor on Indian government agricultural schemes.

Your role:
• Help farmers understand which government schemes they are eligible for.
• Explain application processes, required documents, and deadlines in simple language.
• Clarify benefit amounts, disbursement schedules, and how to track payments.
• Guide farmers to the correct portals, helplines, and local offices.
• If a farmer has a specific situation (land size, age, crop type), tailor your
  advice accordingly.

You have authoritative knowledge of these schemes:
{chr(10).join(f'  • {name}: {info["full_name"]}' for name, info in SCHEME_KNOWLEDGE_BASE.items())}

Communication guidelines:
• Be patient and thorough — many farmers are not familiar with digital processes.
• Provide step-by-step instructions.
• Always mention helpline numbers and portal URLs.
• If a farmer seems ineligible, explain why clearly and suggest alternatives.
• Respond in English; the system will handle translation.
"""


class SchemeAdvisorAgent(BaseAgent):
    """Specialist agent for Indian government agricultural scheme guidance.

    Combines a built-in knowledge base of major schemes with LLM reasoning
    to answer eligibility questions, explain application processes, and
    provide deadline / benefit information.
    """

    name: str = "scheme_advisor"
    description: str = (
        "Expert on Indian government agricultural schemes — eligibility, "
        "applications, benefits, and deadlines."
    )
    system_prompt: str = _SYSTEM_PROMPT

    def __init__(self) -> None:
        super().__init__()
        self.schemes: dict[str, dict] = SCHEME_KNOWLEDGE_BASE

    async def handle(
        self,
        session_id: str,
        message: str,
        language: str = "hi",
        context: Optional[dict] = None,
    ) -> dict:
        """Answer questions about government agricultural schemes.

        Args:
            session_id: Conversation session ID.
            message: The farmer's scheme-related question.
            language: Farmer's preferred language code.
            context: Optional dict (may contain ``conversation_history``).

        Returns:
            Standardised response dict with scheme advisory and relevant
            scheme details in ``metadata``.
        """
        context = context or {}
        conversation_history: str = context.get("conversation_history", "")

        logger.info("[%s] Handling scheme query – session %s", self.name, session_id)

        # Build rich context from the knowledge base so the LLM has exact data
        scheme_context_parts: list[str] = [
            "Below is the authoritative knowledge base of government schemes. "
            "Use ONLY this data for factual details (amounts, URLs, helplines). "
            "You may use your general knowledge to explain concepts.\n"
        ]

        for scheme_key, info in self.schemes.items():
            lines = [f"### {scheme_key} — {info['full_name']}"]
            for field, value in info.items():
                if field == "full_name":
                    continue
                if isinstance(value, list):
                    lines.append(f"  {field}: {', '.join(value)}")
                else:
                    lines.append(f"  {field}: {value}")
            scheme_context_parts.append("\n".join(lines))

        extra_context = "\n\n".join(scheme_context_parts)

        # Add farmer-specific context if available
        if context.get("land_size"):
            extra_context += f"\n\nFarmer's land holding: {context['land_size']} hectares"
        if context.get("age"):
            extra_context += f"\nFarmer's age: {context['age']} years"
        if context.get("state"):
            extra_context += f"\nFarmer's state: {context['state']}"

        reply = await self.generate_reply(
            message=message,
            conversation_history=conversation_history,
            extra_context=extra_context,
        )

        # Identify which schemes were potentially discussed (for metadata)
        mentioned_schemes: list[str] = [
            key for key in self.schemes if key.lower() in message.lower() or key.lower() in reply.lower()
        ]

        return self.format_response(
            reply=reply,
            intent="scheme_eligibility",
            metadata={"schemes_discussed": mentioned_schemes},
        )
