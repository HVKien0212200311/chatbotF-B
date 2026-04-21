# ADR 001: Architecture Audit & Codebase Baseline

**Date:** 2026-04-01
**Status:** Accepted
**Context:** 
Hệ thống **Chatbot F&B** đang trong quá trình chuyển đổi từ Prototype sang Production-ready. Hệ thống ứng dụng kiến trúc **Agentic RAG (Retrieval-Augmented Generation)** kết hợp sức mạnh luồng xử lý phi tuyến tính của **LangGraph**, **FAISS/BM25** (Hybrid Search), và an toàn dữ liệu qua **Guardrails**. 
Mục tiêu của chốt kiểm (audit) này là thiết lập một đường cơ sở (baseline) rõ ràng: ghi nhận các component đã được triển khai thành công, định diện các đoạn code đang ở dạng "skeleton" (khung xương/placeholder), và chính thức hóa danh sách các tác vụ (technical debt) cần làm cho phiên bản kế tiếp.

## Decision

Chúng ta quyết định giữ nguyên kiến trúc phân tầng (Clean Architecture) hiện tại do nó đã chứng minh được tính hiệu quả trong việc bóc tách logic (Routing, Tools, RAG, Memory, Safety). Các module hiện hành sẽ không bị thay đổi về mặt giao tiếp (interfaces) mà chỉ được "bơm" (inject) thêm logic thực tế (ví dụ: thay thế in-memory dict bằng Redis/PostgreSQL, kích hoạt API calls thực sự thay vì mock string).

### 1. System Architecture Diagram

Quyết định kiến trúc tổng thể của hệ thống tại thời điểm kiểm toán được mô phỏng theo flow sau:

```mermaid
graph TD
    %% User Boundary
    U[👤 User] --> API[FastAPI API Gateway]
    
    %% API & Edge 
    subgraph "Edge / Edge Security"
        API --> RL[⏱️ Rate Limiter: In-Memory]
        RL --> IG[🛡️ Input Guard: Regex/Sanitize]
    end
    
    IG -->|Safe| EMB[🔢 Embedding: Text2Vec]
    
    %% Cache & Orchestration
    subgraph "Core Orchestration"
        EMB --> CACHE[⚡ Semantic Cache]
        CACHE -->|Miss| WF[🔄 LangGraph StateGraph]
        
        WF --> MEM[📋 Load User Memory]
        MEM --> ROUTER[🧭 Semantic Router]
        
        ROUTER -->|menu / booking| AGENT[🤖 Core F&B ReAct Agent]
        
        AGENT --> TOOLS[🔧 Tool Registry]
        TOOLS -.-> RAG_TOOL[RAG Pipeline]
        TOOLS -.-> BOOK_TOOL[Booking Service]
    end
    
    %% Data & RAG
    subgraph "RAG Engine"
        RAG_TOOL --> REWRITE[✏️ Query Rewrite: Pending]
        REWRITE --> HYBRID[🔍 Hybrid Search]
        HYBRID -->|FAISS| DENSE[Dense Vector]
        HYBRID -->|BM25| SPARSE[Sparse Keyword]
        HYBRID -->|RRF| RERANK[⚙️ Cross-Encoder Reranker]
    end
    
    %% Generating & Output
    subgraph "Synthesis & Defense"
        RERANK --> GEN[💬 Generate Response]
        GEN --> OG[🛡️ Output Guard: PII Masking]
        OG --> SAVE[💾 Save Checkpoint & Cache]
    end
    
    SAVE --> RESP[💬 Final Output]
    RESP -.-> LSMITH[📊 LangSmith Tracing]
```

---

### 2. Component Implementation Baseline

Kiểm kê các tính năng hiện tại so với kiến trúc mục tiêu:

| Layer | Component | Status | Files | Notes |
|-------|-----------|--------|-------|-------|
| **Application** | FastAPI API Server | ✅ Implemented | `app/main.py, app/router.py` | API REST endpoints hoàn chỉnh. |
| **Application** | WebSocket / Streaming| ❌ Missing | - | Cần thiết cho real-time token streaming tới UI. |
| **Application** | Rate Limiter | ⚠️ Partially Impl | `app/router.py` | Đang dùng In-Memory Sliding Window local. Cần Redis. |
| **Safety** | Input Guardrails | ⚠️ Partially Impl | `guardrails/input_guard.py` | Chống prompt injection & regex có sẵn. Thiếu LLM toxic check. |
| **Safety** | Output Guardrails | ⚠️ Partially Impl | `guardrails/output_guard.py`| Có PII masking (hide email/phone). Thiếu Hallucination detection. |
| **Workflow** | LangGraph Orchestration| ✅ Implemented | `workflows/graph.py` | Compile graph ổn định với 12 logic nodes. |
| **Agent** | ReAct Agent | ✅ Implemented | `agents/fnb_agent.py` | Routing logic hoàn thiện, tự map allergy profile. |
| **Tools** | RAG / Booking Tool | ✅ Implemented | `tools/registry.py` | Mapping tool chính xác. |
| **RAG** | Vector Store (FAISS) | ✅ Implemented | `rag/vector_store.py` | Khởi tạo tốt với SentenceTransformers. |
| **RAG** | Hybrid Search / RRF | ✅ Implemented | `rag/hybrid_search.py` | Tích hợp FAISS + BM25 mượt mà. |
| **RAG** | Cross-Encoder Reranker | ✅ Implemented | `rag/reranker.py` | Lọc nhiễu semantic hiệu quả. |
| **RAG** | Query Rewrite | ❌ Missing | `rag/pipeline.py` | Hàm đang là placeholder, cần prompt LLM. |
| **Optimization**| Semantic Cache | ✅ Implemented | `rag/semantic_cache.py` | LRU + TTL embedding cache hoạt động. |
| **Memory** | Checkpointer (Session)| ⚠️ Partially Impl | `memory/checkpointer.py` | Có `MemorySaver` local, chưa nối Data persist (Postgres). |
| **Evaluation** | RAG Retrieval Metrics | ❌ Missing | `evaluation/evaluator.py` | Đã có dataset test định tính, THIẾU test định lượng (`Recall@K`, `MRR`). |

 *(Status Key: ✅ Đã có logic lõi; ⚠️ Đã có khung/chạy local; ❌ Hoàn toàn trống/chưa code).*

## Consequences & Next Steps

Dựa trên baseline phía trên, các hành động kỹ thuật ở chặng tiếp theo bắt buộc phải bao gồm:

* **Production Dependencies:** Triển khai các Redis Broker cho Rate Limiter và Semantic Cache. Triển khai PostgreSQL db cho LangGraph Checkpointers nhằm đảm bảo dữ liệu không mất đi khi restart service.
* **Activate LLM Engines:** Mở comment tất cả khối code placeholder gọi LLM ở Input/Output Guardrails và Query Rewrite, đồng thời cấu hình `OPENAI_API_KEY`.
* **Add Metrics Framework:** Mở rộng module `evaluator.py`, code các script tính Recall, MRR và Context Precision cho pipeline Vector Search hiện hành.
* **WebSocket Tích Hợp:** Khởi tạo Endpoint WebSocket trên FastAPI nhận `astream_events` của LangGraph, qua đó trả chữ trực tiếp cho màn hình người dùng.
