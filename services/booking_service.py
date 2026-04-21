"""
services/booking_service.py — Booking Business Logic
======================================================
1. Validates schema
2. Handles generating deterministic DB IDs
3. Saves to a lightweight JSON database for rapid testing.
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime
from pathlib import Path
from pydantic import ValidationError

from schemas.booking_schema import BookingInput, BookingOutput

logger = logging.getLogger(__name__)

# Lightweight DB location
DB_FILE = Path(__file__).resolve().parent.parent / "data" / "bookings.json"


class BookingService:
    """Core Business Logic for table reservations."""
    
    @staticmethod
    def _read_db() -> list[dict]:
        """Reads local JSON database."""
        if not DB_FILE.exists():
            return []
        try:
            with open(DB_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Lỗi đọc DB: {e}")
            return []
            
    @staticmethod
    def _write_db(data: list[dict]) -> None:
        """Writes to local JSON database."""
        DB_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(DB_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4, ensure_ascii=False)

    @staticmethod
    def create_booking(name: str, phone: str, time: str, people: int) -> BookingOutput:
        """
        Creates a booking gracefully, translating raw inputs to structured persistent responses.
        Raises ValueError if explicit business rules fail.
        """
        try:
            # 1. Validate data via Schema (Raises ValidationError if invalid)
            booking_req = BookingInput(name=name, phone=phone, time=time, people=people)
        except ValidationError as ve:
            # Extract first clear human-readable error from Pydantic
            error_msg = ve.errors()[0]['msg']
            logger.warning(f"Booking Validation Failed: {error_msg}")
            raise ValueError(error_msg)

        # 2. Logic: Database persistence & conflict check
        db = BookingService._read_db()
        
        # Optionally, detect spam/duplicates
        for record in db:
            if record["phone"] == booking_req.phone and record["time"] == booking_req.time:
                raise ValueError("Quý khách đã có một lịch đặt bài trùng lặp vào giờ này.")
                
        # Generate Booking ID
        booking_id = f"BK-{uuid.uuid4().hex[:5].upper()}"
        
        new_booking = {
            "booking_id": booking_id,
            "status": "confirmed",
            "name": booking_req.name,
            "phone": booking_req.phone,
            "time": booking_req.time,
            "people": booking_req.people,
            "created_at": str(datetime.now())
        }
        
        # 3. Save to DB
        db.append(new_booking)
        BookingService._write_db(db)
        
        logger.info(f"✅ Đặt bàn thành công cho {name}. ID: {booking_id}")
        
        # 4. Return formatted schema output
        return BookingOutput(
            booking_id=booking_id,
            status="confirmed",
            time=booking_req.time,
            people=booking_req.people,
            name=booking_req.name,
            phone=booking_req.phone
        )
