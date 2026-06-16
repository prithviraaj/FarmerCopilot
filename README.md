# FarmerCopilot

FarmerCopilot is a FastAPI-based multi-agent assistant for Indian farmers. It supports chat, WhatsApp, and IVR channels, and routes farmer questions to specialist agents for crop advice, weather, mandi prices, government schemes, and insurance claims.

## Features

- Channel-agnostic JSON chat API
- Twilio WhatsApp webhook and outbound messaging endpoint
- Twilio IVR speech workflow
- Multi-agent orchestration with mock LLM mode for local development
- Optional Bhashini integration for translation, speech-to-text, and text-to-speech
- Async SQLAlchemy database models and session store
- Pytest coverage for agents, orchestrator, WhatsApp, IVR, and chat

## Local Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
python3 -m pytest
```

## Run The API

```bash
uvicorn main:app --reload
```

The API will expose docs at `http://127.0.0.1:8000/docs`.

## Notes

- `.env` is ignored and should not be committed.
- Local SQLite database files are ignored.
- Mock LLM and mock Redis are enabled by default for development.
