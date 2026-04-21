"""
schemas/booking_schema.py — Booking Validations
================================================

Defines the API contract specifically for the Reservation system.
Ensures the LLM's raw string generation maps to valid database structures.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field, field_validator


class BookingInput(BaseModel):
    """
    Schema required by the Booking Service to create a reservation.
    """
    name: str = Field(..., description="Tên khách hàng", min_length=2)
    phone: str = Field(..., description="Số điện thoại")
    time: str = Field(..., description="Thời gian đặt (ISO 8601 format: YYYY-MM-DDTHH:MM)")
    people: int = Field(..., description="Số lượng khách", ge=1, le=20)
    
    @field_validator("phone")
    @classmethod
    def validate_phone(cls, v: str) -> str:
        """Kiểm tra số điện thoại cơ bản."""
        cleaned = re.sub(r"\D", "", v)
        if len(cleaned) < 9 or len(cleaned) > 15:
            raise ValueError(f"Số điện thoại '{v}' không hợp lệ (cần 9-15 chữ số).")
        return cleaned
        
    @field_validator("time")
    @classmethod
    def validate_time(cls, v: str) -> str:
        """Kiểm tra định dạng ISO và thời gian phải ở tương lai."""
        try:
            # Parse ISO string like '2026-04-01T19:00'
            booking_dt = datetime.fromisoformat(v.replace('Z', ''))
        except ValueError:
            raise ValueError(f"Thời gian '{v}' sai format. Vui lòng dùng YYYY-MM-DDTHH:MM (ví dụ: 2026-04-01T19:00)")
            
        if booking_dt < datetime.now():
            raise ValueError(f"Thời gian đặt bàn '{v}' đã qua. Vui lòng chọn giờ trong tương lai.")
            
        # Optional: Check business hours (10:00 to 22:00)
        hour = booking_dt.hour
        if hour < 10 or hour > 22:
            raise ValueError("Nhà hàng chỉ mở cửa từ 10:00 sáng đến 22:00 tối.")
            
        return v

class BookingOutput(BaseModel):
    """
    Response schema returning booking confirmation details to the Agent.
    """
    booking_id: str
    status: str
    time: str
    people: int
    name: str
    phone: str
