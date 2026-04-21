# 🍜 Chatbot F&B — Agentic RAG System

Production-ready F&B chatbot sử dụng kiến trúc **Agentic RAG** với LangChain, LangGraph, FAISS, LangSmith.

## 🏗️ Architecture

```
User → FastAPI → Input Guard → LangGraph Workflow → Semantic Router
                                                     ├── Menu Agent (RAG)
                                                     ├── Booking Agent
                                                     └── Out-of-scope → Refusal
       → Output Guard → Save Memory → Response
       → LangSmith Observability (cross-cutting)
```

## 📁 Project Structure

```
chatbot-fnb/
├── app/               # FastAPI application layer
├── workflows/         # LangGraph state machine
├── agents/            # ReAct F&B agent
├── tools/             # Menu RAG tool + Booking tool
├── rag/               # RAG pipeline (FAISS + BM25 + Reranker + Cache)
├── memory/            # Conversation persistence
├── guardrails/        # Input/output safety
├── observability/     # LangSmith tracing
├── evaluation/        # Golden QA datasets + metrics
├── data/              # Menu data + FAISS index
└── tests/             # Unit tests
```

## 🚀 Quick Start

### 1. Setup Environment

```bash
# Create virtual environment
python -m venv .venv
.venv\Scripts\activate    # Windows
# source .venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -e ".[dev]"
```

### 2. Configure Environment Variables

```bash
cp .env.example .env
# Edit .env with your API keys
```

### 3. Run the Server

```bash
uvicorn app.main:app --reload
```

### 4. Open API Docs

Navigate to: http://localhost:8000/docs

### 5. Run Tests

```bash
pytest tests/ -v
```

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| API | FastAPI + Uvicorn |
| Orchestration | LangGraph StateGraph |
| Agent | ReAct (LangChain) |
| Vector Search | FAISS |
| Keyword Search | BM25 (rank-bm25) |
| Reranker | Cross-encoder (sentence-transformers) |
| Semantic Cache | In-memory cosine similarity |
| Memory | MemorySaver / PostgresSaver |
| Guardrails | Regex + LLM classifier |
| Observability | LangSmith |
| Evaluation | Golden QA + custom metrics |

## 📊 Evaluation Metrics

| Metric | Target |
|--------|--------|
| Intent Accuracy | > 95% |
| Tool Accuracy | > 95% |
| Answer Relevance | > 85% |
| Faithfulness | > 90% |
| Latency (p95) | < 3s |

## 📝 License

MIT
