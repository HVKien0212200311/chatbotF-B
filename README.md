# 🍜 Chatbot F&B — Enterprise Agentic RAG System

Hệ thống Chatbot F&B Production-ready sử dụng kiến trúc **Agentic RAG** cực kỳ mạnh mẽ kết hợp LangChain, LangGraph, LLM Agents và hệ thống bộ nhớ phân tầng xuất sắc.

## 🏗️ Kiến Trúc Hệ Thống (Architecture)

```text
User → FastAPI → Input Guard → LangGraph Workflow ──┐
                                                    │
     ┌──────────────────────────────────────────────┘
     ↓
[Load User Memory] → [Check Semantic Cache] ──(Hit)──> [Save Memory] → Response
     ↓ (Miss)
[Semantic Router] ──(Out of scope)──> [Polite Refusal]
     ↓ (Menu/Booking/General)
[Core Agent (ReAct)] ──> [Tool Executor]
     ↓ (Synthesize)
[Generate Response] ──> [Output Guard] ──> [Save Memory] → Response
```

## 🧠 Hệ Thống Bộ Nhớ Đa Tầng (Multi-Tier Memory)

Dự án sở hữu kiến trúc bộ nhớ phân tầng tiên tiến nhất hiện nay, đây là điểm nhấn lõi của nền tảng:

1. **Lịch sử Hội thoại (Short-term / Conversational):**
   - Sử dụng **LangGraph Checkpointer** để cấu trúc "ảnh chụp" lưu trạng thái (Snapshot) cho hệ thống sau mỗi bước chạy.
   - Quản lý theo `session_id` (`thread_id`), đảm bảo Agent luôn nhớ chính xác ngữ cảnh trước đó một cách mượt mà.
   - Hỗ trợ `MemorySaver` (Dev Mode) và `PostgresSaver` (Production Mode).

2. **Semantic Cache (Bộ đệm Ngữ nghĩa):**
   - Đánh giá câu hỏi mới so với các câu hỏi cũ (Cosine Similarity > 92%).
   - Tăng tốc thời gian phản hồi (chỉ ~50ms) và tối ưu chi phí (0 token LLM) cho các câu hỏi trùng lặp hoặc tương đương về ý nghĩa.
   - Hỗ trợ 2 backend: **In-Memory** (nhanh, dễ test) và **Redis** (Persistent, Distributed cho Production cache nhiều worker).

3. **User Memory (Bộ nhớ người dùng dài hạn lâu bền):**
   - Lưu trữ thông qua Database chuyên dụng PostgreSQL (JSONB) hoặc fallback sang Dictionary/JSON local.
   - **Tính năng tự học (Auto-learning / LLM Extraction):** Chủ động trích xuất thông tin khách hàng từ hội thoại thông thường (ví dụ: Dị ứng, Món yêu thích, Chế độ ăn kiêng...) thông qua prompt LLM định kỳ.
   - Load (nạp) thông tin thẳng vào System Prompt ở giai đoạn đầu của workflow phiên chat mới để cá nhân hóa việc tư vấn (chủ động đề xuất hoặc cảnh báo món ăn bị dị ứng, vv).

## 📁 Cấu Trúc Dự Án (Project Structure)

```text
chatbotF&B/
├── app/               # FastAPI application layer
├── workflows/         # LangGraph state machine & nodes (Core Logic)
├── agents/            # ReAct F&B agent & Các System Prompts tập trung
├── tools/             # Tools/Plugins gọi API hoặc RAG tool nội bộ (Menu/Booking)
├── rag/               # Retrieval pipeline (VectorDB, Regex, Mở rộng câu hỏi)
├── memory/            # Checkpointer & LLM-Powered User Memory Store logic
├── guardrails/        # Input & Output Safety Guard (Tiêm nhiễm lệnh/Kiểm duyệt ảo giác)
├── observability/     # LangSmith tracing (Gắn cho mọi metrics)
└── data/              # Các database tĩnh, user_profiles, vector database Qdrant.
```

## 🚀 Tính Năng & Bugfix Nổi Bật Hiện Tại

*   **Đồng Bộ Protocol Chuẩn Mực OpenAI:** Đã xử lý triệt để hoàn toàn lỗi mismatch `tool_call_id` khi thực thi Tools và trả kết quả ngược lại. Khớp ID từng AIMessage và ToolMessage.
*   **Model Embedding Chuẩn:** Chuyển đổi thành công sang `text-embedding-3-small` tại cấu hình (Tránh lỗi 403 api error).
*   **Quản Lý Trạng Thái Workflow (State Reducers):** Sử dụng các `Reducer` tại state definition nghiêm ngặt trong LangGraph, hệ thống không làm biến mutate trên biến `messages` gốc mà return dictionary list append an toàn.
*   **Cảnh báo & Fallback thông minh:** Khả năng định tuyến dự phòng (Fallback Router + Error Handlers) chặt chẽ, không bị lỗi crash 500 ngay cả khi RAG Database thiếu API connection.

## 🛠️ Tech Stack & Requirements

| Component | Technology |
|-----------|-----------|
| API | FastAPI + Uvicorn |
| Orchestration | LangChain + LangGraph StateGraph |
| Code Agent | ReAct Pattern |
| Vector / Embedding | Qdrant / FAISS / OpenAI text-embedding-3 |
| Caching DB | Redis / In-memory |
| Long-term Users DB | PostgreSQL / JSON local |
| Observability | LangSmith |

## ⚙️ Hướng Dẫn Chạy (Quick Start)

### 1. Setup Môi trường (Environment)

```bash
# Create virtual environment
python -m venv .venv

# Activate Windows:
.venv\Scripts\activate
# Activate Linux/Mac: 
# source .venv/bin/activate  

# Install dependencies (Lưu ý: Nếu sử dụng Postgres/Redis ở production, cài thêm driver tương ứng)
pip install -e ".[dev]"
```

### 2. Cấu Hình Environment Variables

Khởi tạo cấu hình ban đầu:
```bash
cp .env.example .env
```
Mở `.env` và thiết lập (Đặc biệt đảm bảo có API Key hợp lệ và Model đúng):
```env
OPENAI_API_KEY="sk-..."
OPENAI_EMBEDDING_MODEL="text-embedding-3-small"
```

### 3. Start The Server

Khởi chạy hệ thống Workflow thông qua Uvicorn Web Server:
```bash
uvicorn app.main:app --reload
```

### 4. API Documentation
Swagger Endpoint: `http://localhost:8000/docs`
