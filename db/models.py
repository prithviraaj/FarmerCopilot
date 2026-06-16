"""
SQLAlchemy ORM models for the FarmerCopilot database.

Tables:
  - farmers        Registered farmer profiles
  - conversations  Multi-turn conversation records
  - call_logs      IVR call metadata and transcripts
"""

from __future__ import annotations

import enum
import uuid
from datetime import datetime, timezone
from typing import Any, List, Optional

from sqlalchemy import (
    DateTime,
    Enum,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    Uuid,
)
from sqlalchemy.dialects.sqlite import JSON
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    mapped_column,
    relationship,
)


def _utcnow() -> datetime:
    """Return timezone-aware UTC now."""
    return datetime.now(timezone.utc)


def _new_uuid() -> uuid.UUID:
    """Generate a new v4 UUID."""
    return uuid.uuid4()


# ---------------------------------------------------------------------------
# Base
# ---------------------------------------------------------------------------


class Base(DeclarativeBase):
    """Declarative base for all FarmerCopilot ORM models."""

    pass


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class ChannelEnum(str, enum.Enum):
    """Communication channel types."""

    whatsapp = "whatsapp"
    ivr = "ivr"
    chat = "chat"


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


class Farmer(Base):
    """A registered farmer profile."""

    __tablename__ = "farmers"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid, primary_key=True, default=_new_uuid
    )
    phone: Mapped[str] = mapped_column(
        String(20), unique=True, nullable=False, index=True
    )
    name: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    location: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    language: Mapped[str] = mapped_column(String(10), default="hi", nullable=False)
    crops: Mapped[List[Any]] = mapped_column(JSON, default=list, nullable=False)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )

    # Relationships
    conversations: Mapped[List["Conversation"]] = relationship(
        back_populates="farmer", cascade="all, delete-orphan", lazy="selectin"
    )
    call_logs: Mapped[List["CallLog"]] = relationship(
        back_populates="farmer", cascade="all, delete-orphan", lazy="selectin"
    )

    def __repr__(self) -> str:
        return f"<Farmer {self.phone} lang={self.language}>"


class Conversation(Base):
    """A multi-turn conversation with a farmer."""

    __tablename__ = "conversations"
    __table_args__ = (
        Index("ix_conversations_farmer_id", "farmer_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid, primary_key=True, default=_new_uuid
    )
    farmer_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("farmers.id", ondelete="CASCADE"), nullable=False
    )
    channel: Mapped[ChannelEnum] = mapped_column(
        Enum(ChannelEnum), nullable=False
    )
    messages: Mapped[List[Any]] = mapped_column(
        JSON, default=list, nullable=False
    )
    intent: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )

    # Relationships
    farmer: Mapped["Farmer"] = relationship(back_populates="conversations")

    def __repr__(self) -> str:
        return f"<Conversation {self.id!s:.8} channel={self.channel.value}>"


class CallLog(Base):
    """An IVR call log entry."""

    __tablename__ = "call_logs"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid, primary_key=True, default=_new_uuid
    )
    farmer_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("farmers.id", ondelete="CASCADE"), nullable=False
    )
    call_sid: Mapped[str] = mapped_column(
        String(64), unique=True, nullable=False
    )
    duration_seconds: Mapped[int] = mapped_column(
        Integer, default=0, nullable=False
    )
    transcript: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    agent_responses: Mapped[List[Any]] = mapped_column(
        JSON, default=list, nullable=False
    )
    language: Mapped[str] = mapped_column(
        String(10), default="hi", nullable=False
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )

    # Relationships
    farmer: Mapped["Farmer"] = relationship(back_populates="call_logs")

    def __repr__(self) -> str:
        return f"<CallLog {self.call_sid} duration={self.duration_seconds}s>"
