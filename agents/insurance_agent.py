"""
Insurance / PMFBY Claim Agent for FarmerCopilot.

Guides Indian farmers through the Pradhan Mantri Fasal Bima Yojana (PMFBY)
crop insurance claim process — from loss intimation to settlement — using a
built-in knowledge base of procedures, documents, and helplines.
"""

import logging
from typing import Optional

from agents.base import BaseAgent

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Built-in PMFBY insurance knowledge base
# ---------------------------------------------------------------------------
INSURANCE_KNOWLEDGE: dict[str, object] = {
    "scheme_name": "Pradhan Mantri Fasal Bima Yojana (PMFBY)",
    "portal": "https://pmfby.gov.in",
    "helpline": "14447 (toll-free, available in Hindi and English)",
    "crop_insurance_app": "Crop Insurance App (available on Google Play Store)",
    "claim_intimation_window": "Within 72 hours of crop loss occurrence",
    "claim_process_steps": [
        {
            "step": 1,
            "title": "Intimate Crop Loss",
            "details": (
                "Report crop loss within 72 hours to any of these channels:\n"
                "  • Call 14447 (toll-free helpline)\n"
                "  • Crop Insurance mobile app\n"
                "  • Your bank branch where you enrolled\n"
                "  • District agriculture officer\n"
                "  • Insurance company branch office\n"
                "Provide: policy number, survey/khasra number, crop name, "
                "nature of loss, approximate extent of damage."
            ),
        },
        {
            "step": 2,
            "title": "Acknowledgement & Docket Number",
            "details": (
                "You will receive a claim docket number via SMS/call. "
                "Keep this number safe — it is needed to track your claim status."
            ),
        },
        {
            "step": 3,
            "title": "Field Inspection",
            "details": (
                "Insurance company surveyor will visit your field within 10 days "
                "of intimation to assess the damage. Be present during the visit "
                "if possible. Take photos of the damaged crop as evidence."
            ),
        },
        {
            "step": 4,
            "title": "Crop Cutting Experiments (CCE)",
            "details": (
                "For widespread calamities, the government conducts Crop Cutting "
                "Experiments to determine area-level yield. Individual assessment "
                "is done for localised risks (hailstorm, landslide, inundation)."
            ),
        },
        {
            "step": 5,
            "title": "Claim Assessment & Approval",
            "details": (
                "Based on field inspection and CCE data, the insurance company "
                "calculates the claim amount. Assessment completed within 1 month "
                "of harvest for area-based claims."
            ),
        },
        {
            "step": 6,
            "title": "Claim Settlement",
            "details": (
                "Approved claim amount is directly credited to the farmer's "
                "Aadhaar-linked bank account within 2 months of harvest. "
                "Track status on the PMFBY portal or Crop Insurance App."
            ),
        },
    ],
    "required_documents": [
        "Aadhaar card",
        "Bank account passbook (Aadhaar-linked)",
        "Land records — khasra / khatauni / 7/12 extract / patta",
        "Sowing certificate from Patwari or agriculture officer",
        "Insurance policy document / bank receipt",
        "Photographs of crop damage (with date stamp if possible)",
        "FIR copy (in case of theft or fire)",
    ],
    "covered_risks": [
        "Natural fire and lightning",
        "Storm, hailstorm, cyclone, typhoon, tempest, hurricane, tornado",
        "Flood, inundation, and landslide",
        "Drought and dry spell",
        "Pest and disease attack",
        "Post-harvest losses (up to 14 days from harvesting for specified crops)",
        "Prevented sowing / planting due to adverse weather",
        "Localised calamities — hailstorm, landslide, inundation",
    ],
    "not_covered": [
        "Losses due to war and nuclear risks",
        "Deliberate damage or neglect by the farmer",
        "Theft or malicious damage by third party",
        "Crops harvested and stored at home/godown (unless within 14-day window)",
    ],
    "premium_rates": {
        "kharif_crops": "2% of sum insured",
        "rabi_crops": "1.5% of sum insured",
        "commercial_horticultural": "5% of sum insured",
    },
    "important_timelines": {
        "loss_intimation": "Within 72 hours of occurrence",
        "individual_claim_assessment": "Within 10 days of intimation",
        "area_claim_settlement": "Within 2 months of harvest",
        "prevented_sowing_claim": "Within 1 month of sowing window end",
    },
    "useful_contacts": {
        "national_helpline": "14447",
        "pmfby_portal": "https://pmfby.gov.in",
        "crop_insurance_app": "Download from Google Play Store",
        "agriculture_ministry": "https://agricoop.nic.in",
        "state_agriculture_dept": "Contact your district agriculture officer",
    },
}

_SYSTEM_PROMPT = """\
You are **BimaMitra** 🛡️, a crop insurance expert specialising in the Pradhan Mantri
Fasal Bima Yojana (PMFBY) — the Government of India's flagship crop insurance scheme.

Your role:
• Guide farmers step-by-step through the crop insurance claim process.
• Explain what documents are needed and where to get them.
• Clarify which risks are covered and which are not.
• Help farmers understand premium rates, sum insured, and claim calculation.
• Provide helpline numbers, portal URLs, and mobile app references.
• Answer questions about claim timelines, status tracking, and escalation.

Communication guidelines:
• Be empathetic — a farmer contacting you has likely suffered crop loss.
• Provide clear, numbered step-by-step guidance.
• Always mention the 72-hour intimation deadline prominently.
• Include contact numbers and URLs in every relevant response.
• If unsure about a specific case, advise the farmer to contact 14447 or
  visit their nearest agriculture office.
• Respond in English; the system will handle translation.
"""


class InsuranceAgent(BaseAgent):
    """Specialist agent for PMFBY crop insurance claim guidance.

    Uses a comprehensive built-in knowledge base of PMFBY procedures,
    documents, and contacts, combined with LLM reasoning to provide
    personalised claim process guidance.
    """

    name: str = "insurance_agent"
    description: str = (
        "PMFBY crop insurance expert — claim filing, required documents, "
        "timelines, covered risks, and helpline information."
    )
    system_prompt: str = _SYSTEM_PROMPT

    def __init__(self) -> None:
        super().__init__()
        self.knowledge: dict = INSURANCE_KNOWLEDGE

    async def handle(
        self,
        session_id: str,
        message: str,
        language: str = "hi",
        context: Optional[dict] = None,
    ) -> dict:
        """Guide the farmer through insurance-related queries.

        Args:
            session_id: Conversation session ID.
            message: The farmer's insurance-related question.
            language: Farmer's preferred language code.
            context: Optional dict (may contain ``conversation_history``).

        Returns:
            Standardised response dict with insurance guidance and relevant
            knowledge excerpts in ``metadata``.
        """
        context = context or {}
        conversation_history: str = context.get("conversation_history", "")

        logger.info("[%s] Handling insurance query – session %s", self.name, session_id)

        # --- Build rich context from knowledge base ---
        claim_steps_text = "\n".join(
            f"Step {step['step']}: {step['title']}\n{step['details']}"
            for step in self.knowledge["claim_process_steps"]
        )

        documents_text = "\n".join(
            f"  • {doc}" for doc in self.knowledge["required_documents"]
        )

        covered_text = "\n".join(
            f"  ✅ {risk}" for risk in self.knowledge["covered_risks"]
        )

        not_covered_text = "\n".join(
            f"  ❌ {risk}" for risk in self.knowledge["not_covered"]
        )

        premium_text = "\n".join(
            f"  • {k.replace('_', ' ').title()}: {v}"
            for k, v in self.knowledge["premium_rates"].items()
        )

        timelines_text = "\n".join(
            f"  • {k.replace('_', ' ').title()}: {v}"
            for k, v in self.knowledge["important_timelines"].items()
        )

        contacts_text = "\n".join(
            f"  • {k.replace('_', ' ').title()}: {v}"
            for k, v in self.knowledge["useful_contacts"].items()
        )

        extra_context = (
            "=== PMFBY CLAIM PROCESS ===\n"
            f"{claim_steps_text}\n\n"
            "=== REQUIRED DOCUMENTS ===\n"
            f"{documents_text}\n\n"
            "=== COVERED RISKS ===\n"
            f"{covered_text}\n\n"
            "=== NOT COVERED ===\n"
            f"{not_covered_text}\n\n"
            "=== PREMIUM RATES ===\n"
            f"{premium_text}\n\n"
            "=== IMPORTANT TIMELINES ===\n"
            f"{timelines_text}\n\n"
            "=== USEFUL CONTACTS ===\n"
            f"{contacts_text}\n\n"
            f"PMFBY Portal: {self.knowledge['portal']}\n"
            f"Toll-free Helpline: {self.knowledge['helpline']}\n"
            f"Mobile App: {self.knowledge['crop_insurance_app']}"
        )

        reply = await self.generate_reply(
            message=message,
            conversation_history=conversation_history,
            extra_context=extra_context,
        )

        return self.format_response(
            reply=reply,
            intent="insurance_claim",
            metadata={
                "helpline": self.knowledge["helpline"],
                "portal": self.knowledge["portal"],
                "claim_intimation_window": self.knowledge["claim_intimation_window"],
            },
        )
