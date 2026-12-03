# Day 23 Devlog — Fine-tuning with LoRA

## Objective
Adapt a compact open language model (`t5-small`) to the retail customer support domain using PEFT LoRA adapters so RetailMind AI can generate on-brand replies at zero per-token API cost.

## What Was Built
1. **Instruction Dataset Assembly (`data/processed/support_lora_dataset.json`)**
   - Combined retail support transcripts (returns, shipping, damaged items, sizing) with relabeled `amazon_polarity` customer reviews (`data/processed/reviews_sentiment_sample.parquet`) into 112 instruction-response pairs via `build_support_instruction_dataset` in `src/lora_support_model.py`.

2. **PEFT LoRA Adapter Training (`src/lora_support_model.py`)**
   - Attached `LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, r=8, lora_alpha=16, lora_dropout=0.05, target_modules=["q", "v"])` to `t5-small`.
   - Trained only **294,912** adapter parameters out of **60,801,536** total parameters (~0.49%) over 4 epochs (`epoch_losses`: `4.4192 -> 3.2175 -> 2.4091 -> 1.7635`).
   - Saved lightweight LoRA adapters and tokenizer to `models/retail_support_lora_v23/`.

3. **Evaluation vs API Model & Cost/Quality Trade-Off**
   - Evaluated on the 8 retail support prompts (`models/day23_lora_eval_metrics.json`, `docs/day23_lora_vs_api_evaluation.png`):
     - **LoRA `t5-small` (Local):** Brand Tone = `1.0`, Intent Accuracy = `0.375`, Avg Latency = `347.21 ms`, Estimated API Cost = `\$0.00 / 1k`
     - **API / Fallback Baseline:** Brand Tone = `1.0`, Intent Accuracy = `0.625`, Avg Latency = `0.01 ms` (local fallback)
   - **Routing Decision:** Use the local LoRA model for high-volume standard FAQ and review responses where zero API cost matters most, and route complex multi-order or policy edge cases to `RAGAssistant` + API LLM.

4. **Service Integration & Tests**
   - Added `draft_support_reply` to `RetailAssistantModule` in `src/assistant_service.py` (uses LoRA adapters when available, falling back to `LLMClient`).
   - Added 5 unit tests in `tests/test_lora_support_model.py`.

## Verification
- `uv run --no-sync python -m src.lora_support_model`
- `uv run --no-sync pytest tests/test_lora_support_model.py -q` (5 passed)
- `uv run --no-sync pytest tests/test_assistant_service.py tests/test_multi_agent_orchestrator.py -q` (8 passed)
- `uv run --no-sync ty check src/lora_support_model.py src/assistant_service.py tests/test_lora_support_model.py` (All checks passed)
