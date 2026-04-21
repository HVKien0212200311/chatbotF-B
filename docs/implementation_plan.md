# 🏗️ Chatbot F&B — Production Agentic RAG System Implementation Plan

## 1. System Overview

Hệ thống **Chatbot F&B thông minh** là một giải pháp production-ready sử dụng kiến trúc Agentic RAG. Tích hợp sâu các công nghệ lõi như LangChain, LangGraph, LangSmith, FAISS, cùng với Guardrails, Persistent Memory, Evaluation và Observability để mang đến trải nghiệm tư vấn thực đơn, hỗ trợ thông tin và đặt bàn tự động, an toàn và tối ưu hiệu suất.

## 2. High Level Architecture

Kiến trúc tổng thể được xây dựng theo hướng Event-Driven và State Machine thông qua LangGraph, kết hợp với các lớp bảo mật và tối ưu performance (Cache, Rate Limiting) tại API Gateway. Lõi xử lý (Core F&B Agent) sử dụng cơ chế tự suy luận để quyết định sử dụng các công cụ tìm kiếm hoặc API đặt bàn một cách mượt mà.

## 3. Updated Architecture Diagram

```mermaid
graph TD
    U[👤 User] --> API[API Gateway / FastAPI]
    
    subgraph "Application Layer"
        API --> RL[⏱️ Rate Limiter]
        RL -->|10 req/min/user| IG[🛡️ Input Guardrails]
    end
    
    IG -->|Blocked| REJ1[❌ Polite Rejection]
    IG -->|Passed| EMB[🔢 Embedding]
    
    subgraph "Cache Layer"
        EMB --> SC[⚡ Semantic Cache Check]
    end
    
    SC -->|Hit| RESP[✅ Cached Response]
    SC -->|Miss| WF[🔄 LangGraph Workflow]
    
    subgraph "Orchestration Layer (LangGraph)"
        WF --> MEM_LOAD[📋 Load Memory]
        MEM_LOAD --> SR[🧭 Semantic Router]
        
        SR -->|out_of_scope| REF[🚫 Polite Refusal]
        SR -->|menu_query / booking / general| AGENT[🤖 Core F&B Agent]
        
        AGENT --> TOOLS[🔧 Tools Layer]
        
        subgraph "Tools & RAG Layer"
            TOOLS --> RAG_TOOL[📚 RAG Tool]
            TOOLS --> BOOK[📅 Booking API]
            
            RAG_TOOL --> QR[✏️ Query Rewrite]
            QR --> HS[🔍 Hybrid Search]
            HS -->|FAISS + BM25 + RRF| RR[⚙️ Reranker]
            RR --> CTX[📄 Context]
        end
        
        CTX --> GEN[💬 Generate Response]
        GEN --> OG[🛡️ Output Guardrails]
    end
    
    OG -->|Blocked| REJ2[❌ Safe Fallback]
    OG -->|Passed| MEM_SAVE[💾 Save Memory & Write Cache]
    MEM_SAVE --> RESP
    
    RESP -.->|Tracing| LS[📊 LangSmith Observability]
```

## 4. Component Breakdown

### Application Layer
* **FastAPI**: REST API server hiệu suất cao. Xử lý các endpoint `/api/chat`, `/api/health`.
* **Schemas**: Sử dụng Pydantic để validate request/response.

### Workflow Layer
* **LangGraph**: Orchestrator chính sử dụng `StateGraph` để định tuyến luồng hội thoại. Quản lý trạng thái chia sẻ (AgentState) và các conditional edges phức tạp.

### Agent Layer
* **Core F&B Agent**: Quản lý reasoning/acting để phân tích ý định, quyết định gọi tool tìm kiếm menu (RAG), checking booking API, hoặc tra cứu kiến thức tĩnh của nhà hàng.

### Tools Layer
* **Tool Registry**: Quản lý tập trung các tools. Bao gồm `menu_rag_tool`, `booking_tool`, và `check_availability_tool`.

### RAG Layer
* Tích hợp Embedding Models (OpenAI/Local), FAISS Vector Store, BM25 Keyword Search, Reciprocal Rank Fusion (RRF), và Cross-Encoder Reranking để cho ra Context chính xác nhất.

### Memory Layer
* **Checkpointer**: Persistent memory (trước mắt là MemorySaver, chuyển tiếp sang PostgresSaver cho Data dài hạn) quản lý state hội thoại.
* **User Store**: Lưu preferences, dị ứng, thông tin personalized từng user.

### Guardrails
* **Input**: Prompt injection detection (Regex/LLM), rules filter độ dài text, toxic content sanitizer.
* **Output**: Hallucination check chống bịa thông tin, PII masking gỡ email/số điện thoại, content quality validation.

### Observability
* **LangSmith**: Tracing invocations, đo lường latency end-to-end, LLM token tracking, rate limit hits monitoring.

### Evaluation
* **Eval Pipeline**: Bộ "Golden QA Datasets" 28 testcases tiêu biểu đảm bảo system core luôn pass 100% qua pytest và self-evaluation.

## 5. Hybrid Search Design

Nhằm cải thiện khả năng RAG retrieval, hệ thống kết hợp Hybrid Search đa phương thức (Multi-Modal Search):

* **Query Rewrite Component**: Biến đổi câu hỏi gốc có thể không rõ ràng của user thành câu truy vấn chuẩn trước khi nạp vào Retriever (ví dụ: "món đó nhiêu tiền?" → "giá món phở bò").
* **Vector Search (FAISS)**: Tìm kiếm Dense Semantic. Có khả năng hiểu đồng nghĩa.
* **Keyword Search (BM25)**: Sparse Retrieval Keyword Matching. Bắt chính xác tên món, ingredients hiếm.
* **Fusion (RRF)**: Trộn kết quả FAISS và BM25 sử dụng Reciprocal Rank Fusion formula để dung hòa rank.
* **Reranker**: Đưa top fused results qua mô hình Cross-Encoder để score độ khớp ngữ cảnh tuyệt đối (Context Precision) cuối cùng và bóp lại còn top K.

## 6. Semantic Cache Design

* **Vị trí**: Nằm giữa Input Guardrails và LangGraph Workflow. Được check đầu tiên bằng `check_cache_node`.
* **Cơ chế**: Nhúng (embed) user query và tính `cosine_similarity` với các query trước đó.
* **Lợi ích Hit**: Nếu hit (ví dụ độ tự tin > 0.92), trả về Cached Response + Intent tức thì. Trả kết quả cực nhanh (chỉ mất latency của Embedding Search, <50ms) thay vì cả chain LangGraph tốn vài giây. Hỗ trợ save money.
* **Quản lý Vòng Đời**: `TTL` (Time To Live - mặc định tự expire) và `LRU Eviction` policy để list gọn nhẹ (<10,000 reqs).

## 7. Rate Limiter Design

* **Vị trí**: Application Layer, middleware trên FastAPI Router API Endpoints.
* **Luật (Rule)**: 10 requests / minute / user (dựa trên Request Client_ID/IP).
* **Mục tiêu**: Chống API Abuse, chống spam queries, bảo vệ System/LLM Limits và billing costs.
* **Hành động**: Khi Threshold đạt limit, trả về 429 Error Codes thay vì route tiếp user xuống LLM.

## 8. LangGraph Workflow

Sơ đồ trạng thái gồm 12 processing & terminal nodes:

1. `input_guard_node`: Chạy rules an ninh đầu vào.
2. `load_memory_node`: Nạp Preferences.
3. `check_cache_node`: Check Semantic Query Caching.
4. `semantic_router_node`: Định tuyến đa mục tiêu (Menu / Booking / General / Out-of-scope).
5. `core_agent_node`: Quyết định logic và payload chuẩn bị các tool.
6. `tool_executor_node`: Runner chạy các tool RAG hoặc external Booking APIs.
7. `generate_response_node`: Tổng hợp câu trả lời Natural Language.
8. `output_guard_node`: Fallback/Privacy masking checks ngõ ra.
9. `save_memory_node`: Ghi chép preferences và Write CACHE Update.
10. `blocked_response_node` (Term): Message Security Rejected.
11. `polite_refusal_node` (Term): Message Gracefully Refused.
12. `safe_fallback_node` (Term): Fallback khi hallucination / bad inputs.

## 9. Implementation Phases

* **Phase 1**: Base Skeleton & FastAPI Server Setup. Định nghĩa schemas `ChatRequest`, `ChatResponse`.
* **Phase 2**: Thiết kế 12 Roles trên LangGraph Workflow & Edge logic.
* **Phase 3**: RAG Core bao gồm Vector Store, Embedding Engines, Pipeline.
* **Phase 4**: Implement Advanced RAG Pattern: Hybrid Search, Semantic Cache, Query Rewrite.
* **Phase 5**: Actionable Tools + Output/Input Guardrails.
* **Phase 6**: Memories System, Evaluation Dataset Building.
* **Phase 7**: Load Testing, Tracing via LangSmith và Continuous Refinement.

## 10. Folder Structure

```text
chatbotF&B/
├── app/               # FastAPI layer, schemas, configs, router (Rate Limiter)
├── workflows/         # LangGraph orchestration (StateGraph, nodes, edges)
├── agents/            # Core ReAct agents & prompts
├── tools/             # Action tools (Menu RAG, Booking)
├── rag/               # VectorDB, Hybrid Search, Reranker, Cache, Rewrite
├── memory/            # Long-term memory & LangGraph checkpointer
├── guardrails/        # Input & Output safety pipelines
├── observability/     # LangSmith tracing & logging
├── evaluation/        # Golden dataset & auto-evaluation
├── data/              # Nguyên liệu mẫu (menu.json, vectorDB blob)
├── docs/              # Tài liệu dự án
└── tests/             # Unit, Workflow & Integration tests bằng pytest
```

## 11. Evaluation Strategy

Để đảm bảo Agent luôn response đúng insight, system kết hợp benchmark dựa trên các RAG Metrics sau:

* **Retrieval Metrics**: 
  * `Recall@K`: Khả năng lấy ra đầy đủ the Truth context.
  * `MRR (Mean Reciprocal Rank)`: Vị trí thứ hạng của relevant context.
  * `Context Precision`: Tỉ lệ context sạch (signal-to-noise ratio).
* **Generation Metrics**:
  * `Answer Relevance`: Đo bằng LLM as a Judge.
  * `Faithfulness`: Ngăn chặn ảo giác. Trả lời luôn dựa trên dữ liệu thật.
* **Tool Metrics**: `Tool Routing Accuracy` để coi `semantic_router` phân tích User Intent (Booking vs. Queries) chuẩn hay không.

## 12. Future Improvements

* Streaming chunk responses `Server-Sent-Events (SSE)` cho UI real-time rendering.
* Self-correction retry loops trong Graph nếu Tool execution fails.
* Live Agent Handoff integration (Chuyển tiếp cho tư vấn viên thật khi bot fail).
* Connect Production Database thực tế (PostgreSQL/Redis array).
