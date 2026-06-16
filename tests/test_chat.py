"""
Tests for the channel-agnostic chat API (``api/chat.py``).
"""

from fastapi.testclient import TestClient

from main import app
import api.chat as chat_api


client = TestClient(app)


class FakeOrchestrator:
    """Small test double that records the latest orchestrator call."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def handle(self, **kwargs):
        self.calls.append(kwargs)
        return {
            "reply": "Use Mancozeb spray in the evening.",
            "intent": "crop_advisory",
            "sub_agent": "crop_advisor",
            "language": kwargs["language"],
            "metadata": {
                "mode": "vision" if kwargs["message"].startswith("[IMAGE]") else "text",
                "source": "test",
            },
        }


def test_chat_returns_agent_metadata(monkeypatch):
    """A text chat response should include agent metadata for frontends."""
    fake_orchestrator = FakeOrchestrator()
    monkeypatch.setattr(chat_api, "_orchestrator", fake_orchestrator)

    response = client.post(
        "/chat",
        json={
            "session_id": "chat_text_001",
            "message": "My crop has leaf spots",
            "language": "en",
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["reply"]
    assert body["agent"] == "crop_advisor"
    assert body["metadata"] == {"mode": "text", "source": "test"}
    assert fake_orchestrator.calls[0]["message"] == "My crop has leaf spots"


def test_chat_image_message_is_routed_to_vision_path(monkeypatch):
    """Image chats should be converted to the orchestrator's [IMAGE] format."""
    fake_orchestrator = FakeOrchestrator()
    monkeypatch.setattr(chat_api, "_orchestrator", fake_orchestrator)

    response = client.post(
        "/chat",
        json={
            "session_id": "chat_image_001",
            "message": "Please check this crop",
            "message_type": "image",
            "media_url": "https://example.com/crop.jpg",
            "language": "en",
        },
    )

    assert response.status_code == 200
    assert response.json()["metadata"]["mode"] == "vision"
    assert fake_orchestrator.calls[0]["message"] == "[IMAGE] https://example.com/crop.jpg"


def test_chat_audio_message_is_transcribed_before_routing(monkeypatch):
    """Audio chats should use transcription before orchestration."""
    fake_orchestrator = FakeOrchestrator()
    monkeypatch.setattr(chat_api, "_orchestrator", fake_orchestrator)

    async def fake_transcribe_audio(media_url: str, lang: str = "hi") -> str:
        assert media_url == "https://example.com/voice.ogg"
        assert lang == "hi"
        return "Meri fasal mein keede lag rahe hain"

    monkeypatch.setattr(chat_api, "transcribe_audio", fake_transcribe_audio)

    response = client.post(
        "/chat",
        json={
            "session_id": "chat_audio_001",
            "message": "https://example.com/voice.ogg",
            "message_type": "audio",
            "language": "hi",
        },
    )

    assert response.status_code == 200
    assert fake_orchestrator.calls[0]["message"] == "Meri fasal mein keede lag rahe hain"


def test_chat_rejects_unknown_message_type():
    """Unsupported message types should fail validation at the API boundary."""
    response = client.post(
        "/chat",
        json={
            "session_id": "chat_bad_type_001",
            "message": "hello",
            "message_type": "video",
            "language": "en",
        },
    )

    assert response.status_code == 400
    assert "message_type" in response.json()["detail"]
