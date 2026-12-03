from pathlib import Path

from src.assistant_service import RetailAssistantModule
from src.lora_support_model import (
    SUPPORT_TRANSCRIPTS,
    LoRASupportAssistant,
    build_support_instruction_dataset,
    score_reply_quality,
)


def test_build_support_instruction_dataset(tmp_path: Path):
    output_file = tmp_path / "support_lora_dataset.json"
    records = build_support_instruction_dataset(
        output_path=output_file,
        max_review_samples=10,
    )
    assert output_file.exists()
    assert len(records) >= len(SUPPORT_TRANSCRIPTS)
    assert all("instruction" in r and "response" in r and "category" in r for r in records)


def test_lora_adapter_parameter_efficiency():
    assistant = LoRASupportAssistant()
    counts = assistant.attach_lora_adapters()
    assert counts["total_params"] > 0
    assert counts["trainable_params"] > 0
    trainable_ratio = counts["trainable_params"] / counts["total_params"]
    assert trainable_ratio < 0.05


def test_lora_train_save_load_and_generate(tmp_path: Path):
    adapter_dir = tmp_path / "adapters"
    assistant = LoRASupportAssistant(adapter_dir=adapter_dir)
    sample_records = SUPPORT_TRANSCRIPTS[:4]
    train_metrics = assistant.train(sample_records, epochs=1, batch_size=2, learning_rate=1e-3)
    assert train_metrics["epochs"] == 1
    assert len(train_metrics["epoch_losses"]) == 1

    saved_path = assistant.save_adapters()
    assert (saved_path / "adapter_config.json").exists()

    reloaded = LoRASupportAssistant(adapter_dir=adapter_dir)
    assert reloaded.load_adapters() is True
    reply = reloaded.generate_reply("How do I return a jacket that does not fit?")
    assert isinstance(reply, str)
    assert len(reply) > 0


def test_score_reply_quality_and_evaluate_vs_api(tmp_path: Path):
    good_scores = score_reply_quality(
        "Thank you for contacting RetailMind Support. Returns are accepted within 30 days for a refund.",
        "returns",
    )
    assert good_scores["tone_score"] >= 0.5
    assert good_scores["accuracy_score"] >= 0.5

    assistant = LoRASupportAssistant(adapter_dir=tmp_path / "adapters")
    assistant.attach_lora_adapters()
    metrics_path = tmp_path / "eval_metrics.json"
    chart_path = tmp_path / "eval_chart.png"
    summary = assistant.evaluate_vs_api(
        eval_records=SUPPORT_TRANSCRIPTS[:2],
        metrics_path=metrics_path,
        chart_path=chart_path,
    )
    assert metrics_path.exists()
    assert chart_path.exists()
    assert "lora_model" in summary
    assert "api_model" in summary
    assert "routing_decision" in summary


def test_assistant_service_draft_support_reply_fallback(tmp_path: Path):
    missing_adapter_lora = LoRASupportAssistant(adapter_dir=tmp_path / "missing")
    service = RetailAssistantModule(lora_assistant=missing_adapter_lora)
    result = service.draft_support_reply("How do I return my order?", use_lora=True)
    assert result["model_used"] == "api_fallback"
    assert len(result["response"]) > 0
