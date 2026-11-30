# Day 20 Devlog: Advanced RAG — Re-rank & Evaluate

## Objective
Improve RAG answer quality with hybrid (keyword + vector) retrieval, cross-encoder re-ranking, and RAGAS evaluation against the Day-19 baseline.

## What Was Built
- **`src/knowledge_base.py` (`RetailKnowledgeBase`)**:
  - Added `keyword_search()` for token-overlap matching over `chunks.json`.
  - Added `hybrid_search()` to merge vector search (`0.6` weight) and keyword search (`0.4` weight) results.
- **`src/rag_assistant.py` (`RAGAssistant`)**:
  - Added `use_hybrid`, `use_reranker`, `candidate_k`, and `reranker_model` (`cross-encoder/ms-marco-MiniLM-L-6-v2`) options.
  - Added `rerank()` using `sentence_transformers.CrossEncoder` so the highest-scoring passages reach the LLM.
- **`data/processed/rag_eval_set.json`**:
  - Curated a 6-question Q&A evaluation set grounded in `data/raw/policies/` (`returns_and_refunds.md`, `shipping_and_tracking.md`, `damaged_items.md`).
- **`src/rag_evaluator.py`**:
  - Evaluates `DAY19_BASELINE_CONFIG` vs `DAY20_HYBRID_RERANK_CONFIG` with RAGAS (`faithfulness`, `answer_relevancy`), locks `LOCKED_RETRIEVAL_CONFIG`, and writes results to `data/processed/rag_eval_results.json`.
- **`tests/test_rag_evaluator.py`**:
  - Added unit tests for cross-encoder re-ranking, keyword search, eval set loading, and RAG output collection.

## Verification
- Verified syntax with `python -m py_compile` on `src/knowledge_base.py`, `src/rag_assistant.py`, `src/rag_evaluator.py`, and `tests/test_rag_evaluator.py`.
- Note: `pytest` and `ragas` runtime execution require installing project dependencies in an online environment (`uv sync` or `pip install -r requirements.txt`).
