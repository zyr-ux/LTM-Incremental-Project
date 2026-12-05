# Day 24 Devlog — Prompt Engineering & LLM Eval (Day 38 Incremental Project)

## Objective
Systematise prompts into versioned templates and build an automated evaluation and A/B testing harness for the RetailMind assistant.

## What Was Built
1. **Versioned Prompt Templates (`src/prompt_templates.py`)**:
   - Extracted inline prompt strings into `PROMPT_VERSIONS` (`v1` baseline support, `v2` structured grounded support).
   - Added `get_prompt_template(version)` and `list_prompt_versions()` using `langchain_core.prompts.ChatPromptTemplate`.
   - Wired `RAGAssistant` (`src/rag_assistant.py`) to accept `prompt_version` (defaulting to `ACTIVE_PROMPT_VERSION = "v2"`).
2. **Curated Prompt Evaluation Set (`data/processed/prompt_eval_set.json`)**:
   - Added 5 curated test cases covering returns, refunds, express shipping, damaged items, and out-of-scope queries with `expected_keywords`, `max_sentences`, and `must_be_grounded`.
3. **Evaluation & A/B Testing Harness (`src/prompt_eval.py`)**:
   - Implemented `score_response`, `evaluate_prompt_version`, `run_ab_test`, and `check_prompt_gate` to measure prompt variants before shipping and persist A/B evidence to `data/processed/prompt_ab_results.json`.
4. **Tests (`tests/test_prompt_eval.py`)**:
   - Added unit tests for template lookup, eval set loading, scoring logic, A/B testing, and the prompt shipping gate.
