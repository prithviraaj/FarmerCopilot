"""
Tests for the WhatsApp channel API (``api/whatsapp.py``).

All tests use the FastAPI TestClient and mock mode — no real Twilio or LLM
API keys are required.
"""

import pytest
from fastapi.testclient import TestClient

from main import app

client = TestClient(app)

# Import _chunk_message helper directly for unit-testing
from api.whatsapp import _chunk_message


# ---------------------------------------------------------------------------
# Webhook tests
# ---------------------------------------------------------------------------


class TestWhatsAppWebhook:
    """Tests for ``POST /whatsapp/webhook``."""

    def test_webhook_text_message(self):
        """A standard text message should be routed through the orchestrator and
        return a TwiML MessagingResponse containing a reply."""
        response = client.post(
            "/whatsapp/webhook",
            data={
                "From": "whatsapp:+919876543210",
                "Body": "Meri fasal mein keede lag rahe hain",
            },
        )
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("application/xml") or \
               response.headers["content-type"].startswith("text/plain")

        body = response.text
        # TwiML response must contain a <Message> element with content
        assert "<Message>" in body or "<Message " in body
        # Should contain *some* reply text (not empty)
        assert len(body) > 100

    def test_webhook_audio_message(self):
        """An audio message (voice note) should trigger transcription and return
        a TwiML reply based on the transcribed text."""
        response = client.post(
            "/whatsapp/webhook",
            data={
                "From": "whatsapp:+919876543210",
                "Body": "",
                "MediaContentType0": "audio/ogg",
                "MediaUrl0": "https://example.com/voice_note.ogg",
            },
        )
        assert response.status_code == 200

        body = response.text
        # Should still produce a valid TwiML response
        assert "<Message>" in body or "<Message " in body
        # Reply should have meaningful content from the mock transcription
        assert len(body) > 50

    def test_webhook_image_message(self):
        """An image message should be prefixed with [IMAGE] and routed to the
        crop advisor's vision path."""
        response = client.post(
            "/whatsapp/webhook",
            data={
                "From": "whatsapp:+919876543210",
                "Body": "",
                "MediaContentType0": "image/jpeg",
                "MediaUrl0": "https://example.com/crop_photo.jpg",
            },
        )
        assert response.status_code == 200

        body = response.text
        assert "<Message>" in body or "<Message " in body
        # The reply should contain content (vision analysis or crop advisory)
        assert len(body) > 50

    def test_webhook_empty_from(self):
        """A webhook call with an empty ``From`` field should return an error
        message in TwiML rather than crashing."""
        response = client.post(
            "/whatsapp/webhook",
            data={
                "From": "",
                "Body": "Hello",
            },
        )
        assert response.status_code == 200

        body = response.text
        # Should contain an error message about inability to identify sender
        assert "Unable to identify sender" in body or "<Message>" in body

    def test_status_callback(self):
        """The delivery-status callback endpoint should always return 200 OK."""
        response = client.post(
            "/whatsapp/status",
            data={
                "MessageSid": "SM1234567890abcdef",
                "MessageStatus": "delivered",
                "To": "whatsapp:+919876543210",
            },
        )
        assert response.status_code == 200
        assert response.text == "OK"

    def test_status_callback_failed(self):
        """A failed delivery status should still return 200 OK (just logs the error)."""
        response = client.post(
            "/whatsapp/status",
            data={
                "MessageSid": "SM_failed_001",
                "MessageStatus": "failed",
                "To": "whatsapp:+919876543210",
                "ErrorCode": "30007",
            },
        )
        assert response.status_code == 200
        assert response.text == "OK"


# ---------------------------------------------------------------------------
# Message chunking tests
# ---------------------------------------------------------------------------


class TestMessageChunking:
    """Tests for the ``_chunk_message`` helper function."""

    def test_short_message_not_chunked(self):
        """A message shorter than the limit should return a single chunk."""
        text = "Hello, farmer! How can I help?"
        chunks = _chunk_message(text)
        assert len(chunks) == 1
        assert chunks[0] == text

    def test_long_message_chunked(self):
        """A message exceeding the limit should be split into multiple chunks,
        each within the maximum segment length."""
        # Create a message longer than the default 1600-char limit
        long_text = "This is a test sentence for chunking. " * 100
        chunks = _chunk_message(long_text)

        assert len(chunks) > 1
        for chunk in chunks:
            assert len(chunk) <= 1600

        # All content should be preserved (roughly)
        combined = "".join(chunks)
        assert len(combined) > 0

    def test_custom_max_length(self):
        """Chunking with a custom max_len should respect that limit."""
        text = "Word " * 50  # 250 chars
        chunks = _chunk_message(text, max_len=100)
        assert len(chunks) > 1
        for chunk in chunks:
            assert len(chunk) <= 100

    def test_empty_message(self):
        """An empty message should return a single empty-string chunk."""
        chunks = _chunk_message("")
        assert len(chunks) == 1
        assert chunks[0] == ""

    def test_exact_limit_message(self):
        """A message exactly at the limit should not be split."""
        text = "A" * 1600
        chunks = _chunk_message(text)
        assert len(chunks) == 1
        assert chunks[0] == text
