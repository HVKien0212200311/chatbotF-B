# Báo Cáo Audit Hệ Thống Đặt Bàn (Booking System)

## 1. Vị Trí Code Liên Quan Booking
- **Tools**: `tools/booking_tool.py` chứa 2 function là `booking_tool` và `check_availability_tool`.
- **Agent**: `agents/fnb_agent.py` và `tools/registry.py` xử lý map và tiêm (inject) `booking_tool` vào hệ sinh thái của LLM.
- **Schemas**: `app/schemas.py` chứa class `BookingRequest` và `BookingResponse` (tuy nhiên 2 schema này hiện đang bị comment out hoặc không được import vào `booking_tool.py` một cách chính thức).

## 2. Flow Hoạt Động Hiện Tại
1. User gửi yêu cầu đặt bàn qua chat do hệ thống FastAPI tiếp nhận.
2. LangGraph truyền state cho FnBAgent (`_llm_invoke`).
3. LLM phân tích câu hỏi, nhận diện Intent là Booking và xuất ra JSON Tool Call có chứa params: `customer_name`, `phone`, `date`, `time`, `guest_count`, `special_requests`.
4. `tool_executor` chạy function `booking_tool` trong `booking_tool.py`.
5. Tool tiến hành `_validate_booking` cơ bản (kiểm tra date phải lứn hơn giờ hiện tại, giờ từ 10:00-22:00, khách từ 1-20).
6. **MOCK RESPONSE**: Hàm sinh ngẫu nhiên một mã UUID (`uuid.uuid4()`) và trực tiếp trả về một đoạn text Markdown thông báo thành công cùng với cảnh báo `[SKELETON] Đây là mock booking - chưa lưu vào hệ thống`.

## 3. Đặc Trưng và Bản Chất (Có phải Mock không?)
- **100% là Mock Response.** Hệ thống hoàn toàn không gọi qua Database, không check conflict giờ thật, và không có Booking Service thực tế xử lý nghiệp vụ.

## 4. Hạn Chế Của Implementation Hiện Tại
- **Data Persistence (Thiếu DB):** Không có nơi nào lưu lại thông tin phòng trường hợp khách hỏi lại (Ví dụ: "Tôi muốn hủy bàn lúc nãy" -> Agent mù tịt vì bàn chưa được lưu).
- **Schema Cồng Kềnh:** Việc tách `date` (YYYY-MM-DD) và `time` (HH:MM) làm LLM đôi lúc gặp khó khăn khi xử lý timezone và ngày tương đối ("chiều mai 5h"). Việc gộp lại thành ISO timestamp là tối ưu hơn.
- **Không có Service Layer:** Logic validate và "đặt bàn" đang trộn chung vào file Tool. Theo thiết kế chuẩn, Tool chỉ có nhiệm vụ Adapter (dịch từ LLM sang code), còn logic nghiệp vụ phải nằm ở Service Layer (`services/booking_service.py`).
- **Lỗi Thiếu Xử Lý Biên (Edge Cases):** Chưa cover các lỗi như thiếu số điện thoại, format số điện thoại sai, và xử lý trùng lặp.
