"""
tools/booking_tool.py — Table Booking Tool
============================================

LangChain tool for restaurant table reservations.
Used by the F&B agent to create bookings.
Now interfaces with Real Services.
"""

from __future__ import annotations

import logging
from typing import Optional

from langchain_core.tools import tool
from services.booking_service import BookingService

logger = logging.getLogger(__name__)

# ══════════════════════════════════════════════════════════
# Booking Tool (Real Endpoint)
# ══════════════════════════════════════════════════════════

@tool
def booking_tool(
    name: str,
    phone: str,
    time: str,
    people: int,
) -> str:
    """
    Đặt bàn nhà hàng thật. Ghi nhận thông tin giữ chỗ và cấp mã đặt bàn.

    Sử dụng tool này DUY NHẤT khi khách muốn:
    - Đặt bàn mới, đặt chỗ cho nhóm vào ngày giờ cụ thể.

    Args:
        name: Tên khách hàng đặt bàn.
        phone: Số điện thoại liên hệ (RẤT QUAN TRỌNG - bắt buộc hỏi nếu thiếu).
        time: Giờ kết hợp ngày hẹn theo đinh dạng ISO (VD: "2026-04-01T19:00" = 7h tối ngày 1/4/2026).
        people: Số lượng người.

    Returns:
        JSON string chứa kết quả hoặc lỗi chi tiết. Agent dựa vào đây để báo trả khách.
    """
    logger.info(
        f"[Tool] booking_tool (v2) — Name: {name}, "
        f"Time: {time}, People: {people}, Phone: {phone}"
    )

    try:
        # Use underlying Service (and Pydantic Schema implicitly)
        output = BookingService.create_booking(
            name=name, 
            phone=phone, 
            time=time, 
            people=people
        )
        # Return success payload back to Agent natively
        return output.model_dump_json()

    except ValueError as e:
        # These are structured business rule errors thrown explicitly by our Service or Schema validation
        return f'{{"status": "failed", "error": "{str(e)}", "suggestion": "Hỏi lại khách thông tin hợp lệ."}}'
    except Exception as general_error:
        logger.error(f"Lỗi hệ thống khi booking: {general_error}")
        return '{"status": "error", "error": "Hệ thống booking gặp sự cố. Báo khách thử lại sau."}'


# ══════════════════════════════════════════════════════════
# Check Availability Tool (Kept for compatibility)
# ══════════════════════════════════════════════════════════

@tool
def check_availability_tool(date: str, people: int) -> str:
    """
    Kiểm tra bàn trống.
    (Hệ thống đang bảo trì phần check tự động, trả rule có sẵn)
    """
    return (
        f"📅 Ngày {date} (cho {people} khách):\n"
        f"🟢 11:00 - Còn bàn\n🟢 12:00 - Còn bàn\n"
        f"🔴 18:00 - Hết bàn\n🟢 19:00 - Còn bàn\n🟢 20:00 - Còn bàn\n"
    )
