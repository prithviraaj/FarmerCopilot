"""
Tests for the IVR (Interactive Voice Response) API (``api/ivr.py``).

All tests use the FastAPI TestClient in mock mode. IVR endpoints return
TwiML (XML) which is validated by checking for key XML elements.
"""

import pytest
from fastapi.testclient import TestClient

from main import app

client = TestClient(app)


# ---------------------------------------------------------------------------
# IVR endpoint tests
# ---------------------------------------------------------------------------


class TestIVRStart:
    """Tests for ``POST /ivr/start``."""

    def test_ivr_start(self):
        """The start endpoint should return TwiML with a <Gather> element and
        a greeting message."""
        response = client.post("/ivr/start")
        assert response.status_code == 200

        body = response.text
        # Must be valid TwiML XML
        assert "<?xml" in body or "<Response>" in body
        # Must contain a Gather element for speech input
        assert "<Gather" in body
        # Must configure speech input
        assert 'input="speech"' in body
        # Must contain the greeting text
        assert "FarmerCopilot" in body or "swagat" in body
        # Gather should point to /ivr/gather as the action URL
        assert "/ivr/gather" in body

    def test_ivr_start_fallback(self):
        """If the caller doesn't speak, a fallback <Say> should be present after
        the <Gather>."""
        response = client.post("/ivr/start")
        body = response.text
        # Should have a fallback Say element outside the Gather
        assert "<Say" in body
        # The fallback message is in Hindi about not hearing the caller
        assert "dobara" in body or "awaaz" in body


class TestIVRGather:
    """Tests for ``POST /ivr/gather``."""

    def test_ivr_gather_with_speech(self):
        """When SpeechResult is provided, the response should contain either a
        <Play> (from Bhashini TTS) or <Say> element with the agent's reply,
        followed by another <Gather> for the next question."""
        response = client.post(
            "/ivr/gather",
            data={
                "SpeechResult": "Meri fasal mein keede lag rahe hain",
                "From": "+919876543210",
            },
        )
        assert response.status_code == 200

        body = response.text
        assert "<Response>" in body
        # Should have either Play (TTS audio) or Say (text-to-speech fallback)
        assert "<Play>" in body or "<Play " in body or "<Say" in body
        # Must re-gather for the next question
        assert "<Gather" in body
        assert "/ivr/gather" in body

    def test_ivr_gather_empty_speech(self):
        """When no SpeechResult is provided, the response should contain a
        retry prompt asking the farmer to speak again."""
        response = client.post(
            "/ivr/gather",
            data={
                "From": "+919876543210",
            },
        )
        assert response.status_code == 200

        body = response.text
        assert "<Response>" in body
        assert "<Gather" in body
        # Should contain a retry/error message about not hearing
        assert "awaaz" in body or "sun" in body or "dobara" in body

    def test_ivr_gather_no_from(self):
        """Gather should still work even if From is empty (using anonymous session)."""
        response = client.post(
            "/ivr/gather",
            data={
                "SpeechResult": "weather kya hai aaj",
                "From": "",
            },
        )
        assert response.status_code == 200
        body = response.text
        assert "<Response>" in body


class TestIVRRespond:
    """Tests for ``POST /ivr/respond``."""

    def test_ivr_respond_with_audio(self):
        """When an audio_url is provided, the response should contain a <Play>
        element with that URL."""
        audio_url = "https://example.com/response_audio.mp3"
        response = client.post(
            "/ivr/respond",
            data={"audio_url": audio_url},
        )
        assert response.status_code == 200

        body = response.text
        assert "<Response>" in body
        assert "<Play>" in body or "<Play " in body
        assert audio_url in body
        # Should still have a follow-up Gather
        assert "<Gather" in body

    def test_ivr_respond_without_audio(self):
        """When no audio_url is provided, a fallback <Say> message should be
        returned instead of <Play>."""
        response = client.post(
            "/ivr/respond",
            data={},
        )
        assert response.status_code == 200

        body = response.text
        assert "<Response>" in body
        assert "<Say" in body
        # Should mention that no response is available
        assert "uplabdh" in body or "nahi" in body or "jawaab" in body


class TestIVRStatus:
    """Tests for ``POST /ivr/status``."""

    def test_ivr_status_callback(self):
        """The status callback should accept call metadata and return 200 OK."""
        response = client.post(
            "/ivr/status",
            data={
                "CallSid": "CA1234567890abcdef",
                "CallStatus": "completed",
                "CallDuration": "120",
                "From": "+919876543210",
            },
        )
        assert response.status_code == 200
        assert response.text == "OK"

    def test_ivr_status_in_progress(self):
        """A non-completed status should also return 200 OK."""
        response = client.post(
            "/ivr/status",
            data={
                "CallSid": "CA_ringing_001",
                "CallStatus": "ringing",
                "CallDuration": "0",
                "From": "+919876543210",
            },
        )
        assert response.status_code == 200
        assert response.text == "OK"
