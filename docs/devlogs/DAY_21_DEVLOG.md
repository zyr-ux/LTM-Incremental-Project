# Day 21 Devlog — AI Agents: Tool Use

## Objective
Let the RetailMind assistant take actions — order status and inventory lookups — through LangChain tools, while keeping RAG Q&A available for policy and knowledge-base questions.

## What Was Built
1. **Order & Inventory Tools (`src/retail_tools.py`)**
   - Exposed `check_order_status(order_id)` and `check_inventory(product_query)` using LangChain's `@tool` decorator with clear descriptions for tool selection.
   - Backed by Online Retail II style transaction records (`DEFAULT_RETAIL_DATA`) with `load_retail_data` and `set_retail_data` helpers for loading CSVs or DataFrames.
   - Handled empty inputs and missing records gracefully (`"No order found with ID ..."`, `"No inventory record found for ..."`).

2. **Tool-Using Agent (`src/retail_agent.py`)**
   - Implemented `RetailToolAgent` supporting OpenAI function-calling via `convert_to_openai_tool` when an API key is configured.
   - Added an offline tool-routing fallback for single-tool and multi-tool queries (e.g., checking both an order status and product stock in one message).
   - Connected `RetailToolAgent` to `RAGAssistant` so policy and general knowledge-base questions fall back to grounded RAG.

3. **Service Integration (`src/assistant_service.py`)**
   - Wired `RetailToolAgent` into `RetailAssistantModule.chat(...)` and surfaced `tool_calls` and `used_rag` in the response payload.

## Verification
- `uv run ty check src/`: 0 errors in `src/retail_tools.py`, `src/retail_agent.py`, and `src/assistant_service.py`.
- `uv run ruff check src/retail_tools.py src/retail_agent.py tests/test_retail_agent.py`: 0 errors.
- `.venv\Scripts\python.exe -m pytest tests\test_retail_agent.py -q`: 8 passed.
