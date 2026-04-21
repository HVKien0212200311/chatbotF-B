# 🔗 LangGraph Workflow Orchestration — Walkthrough

## Summary

Triển khai đầy đủ **LangGraph workflow orchestration** cho Chatbot F&B, thay thế toàn bộ skeleton/placeholder code bằng logic thực tế. **62/62 tests passed** in 0.56s.

## Files Modified

| File | Action | Key Changes |
|------|--------|-------------|
| `workflows/state.py` | Rewrite | Fixed `TypedDict` (was `dict` subclass — `add_messages` reducer wouldn't work). Added node name constants. |
| `workflows/nodes.py` | Rewrite | Replaced all 12 TODO/placeholders with real integrations to InputGuard, OutputGuard, UserStore, ToolRegistry, SemanticCache |
| `workflows/graph.py` | Rewrite | Added ASCII flow diagram, `run_chat()` / `arun_chat()` high-level API, workflow singleton |
| `app/router.py` | Edit | Wired `/api/chat` endpoint to `arun_chat()` |
| `tests/test_workflow.py` | Rewrite | 37 tests covering structure, routing, nodes, E2E |

## Architecture: Flow Diagram

```
START
  │
  ▼
┌─────────────┐
│ input_guard  │──── unsafe ────▶ blocked_response ──▶ END
└──────┬──────┘
       │ safe
       ▼
┌─────────────┐
│ load_memory  │
└──────┬──────┘
       │
       ▼
┌─────────────┐
│ check_cache  │──── hit ──────▶ save_memory ────────▶ END
└──────┬──────┘
       │ miss
       ▼
┌──────────────────┐
│ semantic_router   │──── out_of_scope ──▶ polite_refusal ──▶ END
└──────┬───────────┘
       │ menu_query / booking_query / general_fnb
       ▼
┌─────────────┐
│ core_agent   │  (decides which tools to call)
└──────┬──────┘
       │
       ▼
┌──────────────┐
│ tool_executor │  (executes tools via ToolRegistry)
└──────┬───────┘
       │
       ▼
┌──────────────────┐
│ generate_response │  (synthesizes Vietnamese response)
└──────┬───────────┘
       │
       ▼
┌──────────────┐
│ output_guard  │──── unsafe ──▶ safe_fallback ──▶ END
└──────┬───────┘
       │ safe
       ▼
┌─────────────┐
│ save_memory  │
└──────┬──────┘
       │
       ▼
      END
```

## Node Integration Detail

### Node 1: `input_guard` → `guardrails.input_guard.InputGuard`
```python
# Runs 4 checks sequentially:
# 1. sanitize_input() — strip zero-width chars, control chars
# 2. check_text_length() — max 2000 chars
# 3. check_prompt_injection() — 13 regex patterns
# 4. _check_toxic_content() — placeholder for classifier
```

### Node 2: `load_memory` → `memory.user_store.get_user_store()`
```python
# Loads UserPreferences (allergies, favorites, dietary)
# LangGraph checkpointer handles short-term memory separately
```

### Node 3: `check_cache` → `rag.semantic_cache.SemanticCache`
```python
# Cosine similarity > 0.92 → cache hit → skip entire pipeline
# Saves ~2-3s latency + 0 LLM tokens
```

### Node 4: `semantic_router` → Keyword-based classification
```python
# Priority: booking > menu > general_fnb > out_of_scope
# LLM upgrade path: llm.with_structured_output(IntentClassification)
```

### Node 5: `core_agent` → Tool call preparation
```python
# menu_query → menu_rag_tool (enriches with allergy context)
# booking_query → check_availability_tool
# general_fnb → static knowledge (no tool needed)
```

### Node 6: `tool_executor` → `tools.registry.get_tool_registry()`
```python
# Iterates tool_calls[], executes each via registry.execute()
# Stores results in tool_outputs[] + retrieved_context
```

### Node 7: `generate_response` → Template-based synthesis
```python
# Assembles response from tool outputs + context + allergy warnings
# LLM upgrade path: ChatOpenAI + RESPONSE_GENERATION_PROMPT
```

### Node 8: `output_guard` → `guardrails.output_guard.OutputGuard`
```python
# 1. Quality check (length, non-empty)
# 2. PII masking (email, phone, ID)
# 3. Hallucination check (disabled until LLM configured)
```

### Node 9: `save_memory` → UserStore + SemanticCache
```python
# 1. Updates user preferences from conversation
# 2. Writes to semantic cache (only on cache miss)
```

## Conditional Routing Logic

| Edge | Condition | True Path | False Path |
|------|-----------|-----------|------------|
| `route_input_guard` | `state.input_safe` | `load_memory` | `blocked_response` |
| `route_cache_check` | `state.cache_hit` | `save_memory` (fast) | `semantic_router` |
| `route_intent` | `intent == "out_of_scope"` | `polite_refusal` | `core_agent` |
| `route_output_guard` | `state.output_safe` | `save_memory` | `safe_fallback` |

## High-Level API

```python
from workflows.graph import run_chat, arun_chat

# Synchronous (for scripts/testing)
result = run_chat("Phở bò giá bao nhiêu?", user_id="user-123")
print(result["response"])    # "..."
print(result["intent"])      # "menu_query"
print(result["cache_hit"])   # False

# Async (for FastAPI)
result = await arun_chat("Đặt bàn 2 người", user_id="user-123")
```

## Test Results

```
============================= 62 passed in 0.56s ==============================

tests/test_workflow.py  — 37 tests (structure, routing, nodes, E2E)
tests/test_guardrails.py — 13 tests (input/output guards, validators)
tests/test_rag.py        — 12 tests (data loading, retrieval, evaluation)
```

## Debugging Tips

### 1. Enable verbose logging
```python
import logging
logging.basicConfig(level=logging.INFO)
# Each node prints: ━━━ [Node] node_name ━━━
```

### 2. Inspect graph state after each node
```python
from workflows.graph import get_workflow
wf = get_workflow()

# Stream node-by-node to see state progression
for event in wf.stream(
    {"messages": [HumanMessage(content="Phở bò?")], "user_id": "debug"},
    config={"configurable": {"thread_id": "debug-1"}},
):
    node_name = list(event.keys())[0]
    state_update = event[node_name]
    print(f"[{node_name}] → {state_update}")
```

### 3. Visualize the graph
```python
from workflows.graph import build_workflow
graph = build_workflow()
graph.compile().get_graph().draw_mermaid()  # Returns Mermaid diagram string
```

### 4. Test individual nodes in isolation
```python
from workflows.nodes import semantic_router_node
from langchain_core.messages import HumanMessage

result = semantic_router_node({
    "messages": [HumanMessage(content="test query")]
})
print(result)  # {"intent": "..."}
```

### 5. Common issues

| Symptom | Cause | Fix |
|---------|-------|-----|
| `Cache always misses` | `embedding_manager=None` | Initialize RAG pipeline first |
| `Tool execution fails` | Tool not registered | Check `ToolRegistry.register_defaults()` |
| `Out-of-scope for valid query` | Missing keyword | Add to `_MENU_KEYWORDS` or use LLM router |
| `PII masked unexpectedly` | Phone/email in response | Check `guardrails.validators.PII_PATTERNS` |
