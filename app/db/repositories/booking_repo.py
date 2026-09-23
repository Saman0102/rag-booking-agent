"""Data-access layer for Booking."""

from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncSession

from app.models.booking import Booking
from app.schemas.booking import BookingCreate


async def create_booking(session: AsyncSession, data: BookingCreate) -> Booking:
    booking = Booking(
        session_id=data.session_id,
        name=data.name,
        email=data.email,
        interview_date=data.interview_date,
        interview_time=data.interview_time,
    )
    session.add(booking)
    await session.flush()
    return booking
