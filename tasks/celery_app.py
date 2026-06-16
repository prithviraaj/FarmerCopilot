"""
FarmerCopilot — Celery Application Configuration.

Creates and configures the shared Celery application instance used by all
async task modules. The broker and result backend URLs are sourced from
``config.settings``.

Usage
-----
Start the worker::

    celery -A tasks.celery_app worker --loglevel=info

Start the beat scheduler::

    celery -A tasks.celery_app beat --loglevel=info
"""

from __future__ import annotations

import logging

from celery import Celery
from celery.schedules import crontab

from config.settings import settings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Celery app instance
# ---------------------------------------------------------------------------

celery_app = Celery("farmercopilot")

celery_app.conf.update(
    # Broker & backend
    broker_url=settings.celery_broker_url,
    result_backend=settings.redis_url,
    # Serialisation
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    # Timezone (IST for Indian farmers)
    timezone="Asia/Kolkata",
    enable_utc=True,
    # Reliability
    task_acks_late=True,
    worker_prefetch_multiplier=1,
    task_reject_on_worker_lost=True,
)

# ---------------------------------------------------------------------------
# Auto-discover tasks in the 'tasks' package
# ---------------------------------------------------------------------------

celery_app.autodiscover_tasks(["tasks"])

# ---------------------------------------------------------------------------
# Beat schedule — periodic / cron tasks
# ---------------------------------------------------------------------------

celery_app.conf.beat_schedule = {
    # Weather check every 6 hours
    "weather-check-every-6h": {
        "task": "tasks.notifications.check_weather_periodic",
        "schedule": crontab(minute=0, hour="*/6"),
        "args": (),
        "options": {"queue": "periodic"},
    },
    # Mandi price check every 12 hours
    "price-check-every-12h": {
        "task": "tasks.notifications.check_prices_periodic",
        "schedule": crontab(minute=0, hour="*/12"),
        "args": (),
        "options": {"queue": "periodic"},
    },
}

logger.info("Celery app 'farmercopilot' configured — broker=%s", settings.celery_broker_url)
