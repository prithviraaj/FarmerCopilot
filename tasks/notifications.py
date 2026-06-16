"""
FarmerCopilot — Notification Celery Tasks.

Provides background tasks for proactive farmer outreach:

* **Weather alerts** — checks weather conditions and warns farmers of severe
  events (hailstorm, heavy rain, frost, etc.).
* **Price alerts** — monitors mandi commodity prices and alerts farmers when a
  price crosses a configured threshold.
* **Scheme reminders** — sends deadline reminders for government schemes.
* **Broadcast alerts** — sends a single message to many farmers at once.

All tasks gracefully degrade when Twilio credentials are not configured —
they log what they *would* do without actually sending messages.

Dependencies
------------
* ``tasks.celery_app.celery_app`` — shared Celery instance
* ``config.settings.settings`` — project-wide configuration
"""

from __future__ import annotations

import logging
from typing import Optional

from tasks.celery_app import celery_app
from config.settings import settings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _twilio_configured() -> bool:
    """Return ``True`` if Twilio credentials are present and non-empty."""
    return bool(settings.twilio_account_sid and settings.twilio_auth_token)


def _send_whatsapp(to: str, body: str) -> Optional[str]:
    """Send a WhatsApp message via Twilio and return the message SID.

    Returns ``None`` if credentials are missing or sending fails.
    """
    if not _twilio_configured():
        logger.warning(
            "Twilio not configured — skipping WhatsApp send to %s: %s",
            to,
            body[:100],
        )
        return None

    try:
        from twilio.rest import Client

        client = Client(settings.twilio_account_sid, settings.twilio_auth_token)
        to_number = to if to.startswith("whatsapp:") else f"whatsapp:{to}"
        msg = client.messages.create(
            body=body,
            from_=settings.twilio_whatsapp_number,
            to=to_number,
        )
        logger.info("WhatsApp message sent — SID=%s, to=%s", msg.sid, to_number)
        return msg.sid
    except Exception:
        logger.exception("Failed to send WhatsApp message to %s", to)
        return None


# ---------------------------------------------------------------------------
# Tasks
# ---------------------------------------------------------------------------


@celery_app.task(bind=True, name="tasks.notifications.send_weather_alert", max_retries=3)
def send_weather_alert(self, farmer_phone: str, location: dict) -> dict:
    """Check weather conditions and send a WhatsApp alert if severe weather
    is detected for the farmer's location.

    Parameters
    ----------
    farmer_phone : str
        Farmer's phone number (with or without ``whatsapp:`` prefix).
    location : dict
        GPS coordinates as ``{"lat": float, "lon": float}``.

    Returns
    -------
    dict
        Task result with ``status`` and details.
    """
    lat = location.get("lat")
    lon = location.get("lon")
    logger.info(
        "Checking weather for farmer=%s at lat=%s, lon=%s",
        farmer_phone,
        lat,
        lon,
    )

    # TODO: Integrate with IMD / OpenWeatherMap API
    # For now, simulate the check.
    severe_weather_detected = False
    weather_summary = "Normal weather conditions expected."

    if severe_weather_detected:
        message = (
            f"🚨 Mausam Chetavani: {weather_summary}\n"
            f"Kripya apni fasal ki suraksha ke upay karein."
        )
        sid = _send_whatsapp(farmer_phone, message)
        return {"status": "alert_sent", "sid": sid, "weather": weather_summary}

    logger.info("No severe weather for farmer=%s — no alert sent.", farmer_phone)
    return {"status": "no_alert", "weather": weather_summary}


@celery_app.task(bind=True, name="tasks.notifications.send_price_alert", max_retries=3)
def send_price_alert(self, farmer_phone: str, commodity: str, threshold: float) -> dict:
    """Check mandi prices for a commodity and alert the farmer if the price
    crosses the given threshold.

    Parameters
    ----------
    farmer_phone : str
        Farmer's phone number.
    commodity : str
        Commodity name (e.g. ``wheat``, ``rice``, ``cotton``).
    threshold : float
        Price threshold (INR per quintal). Alert is sent if the current
        price exceeds this value.

    Returns
    -------
    dict
        Task result with ``status`` and price details.
    """
    logger.info(
        "Checking mandi price for commodity=%s, threshold=%.2f, farmer=%s",
        commodity,
        threshold,
        farmer_phone,
    )

    # TODO: Integrate with Agmarknet / eNAM API
    current_price = 0.0  # Placeholder

    if current_price >= threshold:
        message = (
            f"📈 Mandi Bhav Update: {commodity.title()} ka bhav ₹{current_price:.0f}/quintal "
            f"ho gaya hai (aapka target: ₹{threshold:.0f}).\n"
            f"Bechne ka acha samay ho sakta hai!"
        )
        sid = _send_whatsapp(farmer_phone, message)
        return {
            "status": "alert_sent",
            "sid": sid,
            "commodity": commodity,
            "current_price": current_price,
            "threshold": threshold,
        }

    logger.info(
        "Price for %s (₹%.0f) below threshold (₹%.0f) — no alert.",
        commodity,
        current_price,
        threshold,
    )
    return {
        "status": "no_alert",
        "commodity": commodity,
        "current_price": current_price,
        "threshold": threshold,
    }


@celery_app.task(bind=True, name="tasks.notifications.send_scheme_reminder", max_retries=3)
def send_scheme_reminder(self, farmer_phone: str, scheme: str) -> dict:
    """Send a WhatsApp reminder about an upcoming government scheme deadline.

    Parameters
    ----------
    farmer_phone : str
        Farmer's phone number.
    scheme : str
        Name or identifier of the government scheme (e.g. ``PM-KISAN``,
        ``Fasal Bima Yojana``).

    Returns
    -------
    dict
        Task result with ``status``.
    """
    logger.info(
        "Sending scheme reminder — farmer=%s, scheme=%s", farmer_phone, scheme
    )

    message = (
        f"📋 Yojana Yaad-Dihani: '{scheme}' ki last date nazdeek aa rahi hai.\n"
        f"Jaldi se aavedan karein taaki aapko labh mil sake.\n"
        f"Zyada jaankari ke liye hamse poochhein!"
    )
    sid = _send_whatsapp(farmer_phone, message)
    return {"status": "reminder_sent" if sid else "reminder_logged", "scheme": scheme}


@celery_app.task(bind=True, name="tasks.notifications.broadcast_alert", max_retries=2)
def broadcast_alert(self, message: str, farmer_phones: list[str]) -> dict:
    """Broadcast a message to multiple farmers via WhatsApp.

    Parameters
    ----------
    message : str
        The alert text to broadcast.
    farmer_phones : list[str]
        List of farmer phone numbers.

    Returns
    -------
    dict
        Summary with counts of successful sends and failures.
    """
    total = len(farmer_phones)
    logger.info("Broadcasting alert to %d farmers: %s", total, message[:100])

    sent = 0
    failed = 0

    for phone in farmer_phones:
        try:
            sid = _send_whatsapp(phone, message)
            if sid:
                sent += 1
            else:
                # _send_whatsapp returns None when Twilio is unconfigured
                failed += 1
        except Exception:
            logger.exception("Broadcast send failed for %s", phone)
            failed += 1

    logger.info("Broadcast complete — sent=%d, failed=%d, total=%d", sent, failed, total)
    return {"status": "broadcast_complete", "sent": sent, "failed": failed, "total": total}


# ---------------------------------------------------------------------------
# Periodic task stubs (referenced by celery beat schedule)
# ---------------------------------------------------------------------------


@celery_app.task(name="tasks.notifications.check_weather_periodic")
def check_weather_periodic() -> dict:
    """Periodic task triggered by Celery Beat every 6 hours.

    Iterates over registered farmers and queues individual
    ``send_weather_alert`` tasks for those with location data.

    Returns
    -------
    dict
        Summary of how many checks were queued.
    """
    logger.info("Periodic weather check triggered")

    # TODO: Fetch registered farmers and their locations from the database.
    # For each farmer with a saved location, queue:
    #   send_weather_alert.delay(farmer_phone, location)
    farmers_checked = 0

    logger.info("Weather check complete — %d farmers queued.", farmers_checked)
    return {"status": "complete", "farmers_queued": farmers_checked}


@celery_app.task(name="tasks.notifications.check_prices_periodic")
def check_prices_periodic() -> dict:
    """Periodic task triggered by Celery Beat every 12 hours.

    Iterates over farmers who have configured commodity watch-lists and
    queues individual ``send_price_alert`` tasks.

    Returns
    -------
    dict
        Summary of how many checks were queued.
    """
    logger.info("Periodic price check triggered")

    # TODO: Fetch farmers with active commodity watchlists from the database.
    # For each, queue:
    #   send_price_alert.delay(farmer_phone, commodity, threshold)
    alerts_queued = 0

    logger.info("Price check complete — %d alerts queued.", alerts_queued)
    return {"status": "complete", "alerts_queued": alerts_queued}
