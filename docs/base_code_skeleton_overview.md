# 🚀 Base Code Skeleton Production-Ready — Overview

Tài liệu này tổng hợp toàn bộ cấu trúc và các thành phần cốt lõi của hệ thống **Chatbot F&B Agentic RAG** đã được xây dựng sẵn sàng cho môi trường production.

## 1. Cấu trúc Project (Production-Ready)

Hệ thống tuân thủ Clean Architecture, phân tách rõ ràng các domain:

```text
chatbotF&B/
├── app/               # FastAPI layer, schemas, configs, router
├── workflows/         # LangGraph orchestration (StateGraph, nodes, edges)
├── agents/            # Core ReAct agents & prompts
├── tools/             # Action tools (Menu RAG, Booking, v.v.)
├── rag/               # Retrieval pipeline (VectorDB, Hybrid Search, Reranker, Cache)
├── memory/            # Long-term memory & LangGraph checkpointer
├── guardrails/        # Input & Output safety pipelines
├── observability/     # LangSmith tracing & logging
├── evaluation/        # Golden dataset & auto-evaluation
├── data/              # Nguyên liệu mẫu (menu.json)
├── tests/             # Unit & Integration tests
└── docs/              # Tài liệu dự án
```

## 2. Các Thành Phần Layer Cốt Lõi

### A. Application Layer (`app/`)
* **FastAPI Router**: Quản lý endpoint `/api/chat`, `/api/health`.
* **Rate Limiter**: Memory-based sliding window để chống spam.
* **Schemas & Config**: Sử dụng `pydantic` để validate API I/O và `pydantic-settings` map thông tin từ `.env`.

### B. Workflow Layer (`workflows/`)
* **LangGraph State Machine**: Orchestration với 12 logic nodes.
* **Conditional Edges**: Định tuyến động siêu phức tạp cho Router, Guardrails và Cache.

### C. Advanced RAG Pipeline (`rag/`)
Triển khai 7 modules tối ưu cho độ chính xác cao:
1. `EmbeddingManager`: Abstract factory hỗ trợ Local (Sentence Transformers) hoặc OpenAI API.
2. `FAISSVectorStore`: Quản lý index offline nhanh chóng.
3. `HybridSearch`: Kết hợp Dense Vector + Sparse BM25 cùng công thức `Reciprocal Rank Fusion (RRF)`.
4. `CrossEncoderReranker`: Sắp xếp lại top K kết quả search để tăng precision.
5. `SemanticCache`: Cache các câu hỏi tương tự dựa vào cosine similarity (kèm logic TTL + LRU).

### D. Security Guardrails (`guardrails/`)
Phòng thủ 2 lớp khép kín:
* **Input Guard**: Lọc độ dài, loại bỏ HTML/control chars, Regex chặn Prompt Injection, Toxic Content filler.
* **Output Guard**: Quét thông tin rác (PII masking), độ phân giải Hallucination check.

### E. Memory & Observability (`memory/` & `observability/`)
* **Checkpointer**: Persistent MemorySaver (có thể map sang Postgres cho Production) giúp Stateful chat.
* **User Store**: Lưu profile khách (dị ứng, list món tủ) chạy xuyên suốt session.
* **LangSmith Auto-tracing**: Bắt metrics latency, tokens, tool IO liên tục.

### F. Automated Evaluation (`evaluation/`)
* **Golden QA Dataset**: Bộ 28 test cases tiêu chuẩn F&B (Menu, Dị ứng, Out-of-scope).
* **Evaluator**: Logic chấm điểm precision, recall và guardrail fallback pass rate.

## 3. Tech Stack & Dependencies

Các công nghệ chủ chốt (yêu cầu tại `pyproject.toml` / `requirements.txt`):
* **Core Framework**: `langchain`, `langgraph`, `fastapi`, `pydantic`.
* **RAG & Search**: `faiss-cpu`, `sentence-transformers`, `rank-bm25`.
* **Telemtry**: `langsmith`.
* **Testing**: `pytest`.

> [!TIP]
> Việc xây dựng base kết nối sẵn qua Dependency Injection và Schema Validation giúp giai đoạn map LLM prompt (Anthropic/OpenAI) và triển khai Database thật ở Phase kế tiếp sẽ cực kỳ mượt mà.
