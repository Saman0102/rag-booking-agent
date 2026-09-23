"""Pydantic models for LLM-driven interview booking slot-filling."""

from __future__ import annotations

from datetime import date, time
from uuid import UUID

from pydantic import BaseModel, EmailStr


class BookingSlots(BaseModel):
    """Partial or complete set of slots extracted from conversation so far."""

    name: str | None = None
    email: EmailStr | None = None
    interview_date: date | None = None
    interview_time: time | None = None

    def is_complete(self) -> bool:
        return all((self.name, self.email, self.interview_date, self.interview_time))


class BookingCreate(BaseModel):
    session_id: str
    name: str
    email: EmailStr
    interview_date: date
    interview_time: time


class BookingResponse(BaseModel):
    id: UUID
    session_id: str
    name: str
    email: EmailStr
    interview_date: date
    interview_time: time
