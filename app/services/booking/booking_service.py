"""Validates complete booking slots and persists the booking."""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import ValidationError
from app.db.repositories import booking_repo
from app.schemas.booking import BookingCreate, BookingResponse, BookingSlots


async def finalize_booking(
    session: AsyncSession, *, session_id: str, slots: BookingSlots
) -> BookingResponse:
    if not slots.is_complete():
        raise ValidationError("Booking slots are incomplete.")
    if (
        slots.name is None
        or slots.email is None
        or slots.interview_date is None
        or slots.interview_time is None
    ):
        raise ValidationError("Booking slots are incomplete.")
    if slots.interview_date < datetime.now(UTC).date():
        raise ValidationError("Interview date cannot be in the past.")

    booking_data = BookingCreate(
        session_id=session_id,
        name=slots.name,
        email=slots.email,
        interview_date=slots.interview_date,
        interview_time=slots.interview_time,
    )
    booking = await booking_repo.create_booking(session, booking_data)
    return BookingResponse(
        id=booking.id,
        session_id=booking.session_id,
        name=booking.name,
        email=booking.email,
        interview_date=booking.interview_date,
        interview_time=booking.interview_time,
    )
