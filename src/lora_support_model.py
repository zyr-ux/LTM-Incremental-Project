import json
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from src.llm_client import LLMClient

DEFAULT_BASE_MODEL = "t5-small"
DEFAULT_REVIEWS_PATH = Path("data/processed/reviews_sentiment_sample.parquet")
DEFAULT_DATASET_PATH = Path("data/processed/support_lora_dataset.json")
DEFAULT_ADAPTER_DIR = Path("models/retail_support_lora_v23")
DEFAULT_EVAL_METRICS_PATH = Path("models/day23_lora_eval_metrics.json")
DEFAULT_EVAL_CHART_PATH = Path("docs/day23_lora_vs_api_evaluation.png")

SUPPORT_TRANSCRIPTS: list[dict[str, str]] = [
    {
        "category": "returns",
        "instruction": "Respond to retail support customer: I bought a jacket last week and it does not fit. How do I return it?",
        "response": "Thank you for contacting RetailMind Support. You can return any unworn item within 30 days of delivery for a full refund, processed in 3 to 5 business days.",
    },
    {
        "category": "returns",
        "instruction": "Respond to retail support customer: When will my refund show up after I send back my shoes?",
        "response": "Thank you for reaching out to RetailMind Support. Once your returned shoes arrive at our warehouse, your refund is processed within 3 to 5 business days.",
    },
    {
        "category": "shipping",
        "instruction": "Respond to retail support customer: How long does express shipping take for domestic orders?",
        "response": "Thank you for shopping with RetailMind. Express shipping delivers within 1 to 2 business days with live tracking, while standard shipping takes 3 to 5 business days.",
    },
    {
        "category": "shipping",
        "instruction": "Respond to retail support customer: My package tracking has not updated in two days. What should I do?",
        "response": "We apologize for the shipping delay. Standard delivery takes 3 to 5 business days, and our team can check your tracking status or assist with a replacement if it stalls.",
    },
    {
        "category": "damaged",
        "instruction": "Respond to retail support customer: My ceramic mug arrived cracked in the box. Can I get a new one?",
        "response": "We sincerely apologize for the damaged item. Please share a quick photo within 48 hours of delivery and we will send an immediate replacement or full refund.",
    },
    {
        "category": "damaged",
        "instruction": "Respond to retail support customer: The zipper on my new backpack broke on the first day.",
        "response": "We are sorry your backpack arrived with a defect. RetailMind Support offers a free immediate replacement or full refund for damaged goods reported within 48 hours.",
    },
    {
        "category": "sizing",
        "instruction": "Respond to retail support customer: Should I order my usual size in the cotton denim jacket?",
        "response": "Thank you for asking RetailMind Support. Our apparel fits true to standard size, and we recommend checking the size chart or sizing up for a relaxed fit.",
    },
    {
        "category": "sizing",
        "instruction": "Respond to retail support customer: Are your running sneakers true to size for wide feet?",
        "response": "Thank you for contacting RetailMind Support. Our sneakers follow standard sizing; if you prefer extra room or have wide feet, we suggest ordering half a size up.",
    },
]

CATEGORY_KEYWORDS: dict[str, list[str]] = {
    "returns": ["return", "refund", "30 days", "business days"],
    "shipping": ["shipping", "delivery", "business days", "tracking"],
    "damaged": ["apologize", "sorry", "replacement", "refund", "48 hours", "damaged"],
    "sizing": ["size", "fit", "chart"],
    "positive_review": ["thank", "glad", "happy", "appreciate", "retailmind"],
    "negative_review": ["sorry", "apologize", "help", "replacement", "refund", "support"],
}

TONE_MARKERS = [
    "thank",
    "apologize",
    "sorry",
    "support",
    "retailmind",
    "happy",
    "glad",
    "assist",
    "help",
]


def build_support_instruction_dataset(
    reviews_path: Path = DEFAULT_REVIEWS_PATH,
    output_path: Path = DEFAULT_DATASET_PATH,
    max_review_samples: int = 80,
) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []

    for transcript in SUPPORT_TRANSCRIPTS:
        for _ in range(4):
            records.append(dict(transcript))

    if reviews_path.exists():
        reviews_df = pd.read_parquet(reviews_path)
        pos_df = reviews_df[reviews_df["label"] == 1].head(max_review_samples // 2)
        neg_df = reviews_df[reviews_df["label"] == 0].head(max_review_samples // 2)

        for text in pos_df["text"].tolist():
            snippet = str(text).strip().replace("\n", " ")[:180]
            records.append(
                {
                    "category": "positive_review",
                    "instruction": f"Respond to retail support customer review: {snippet}",
                    "response": "Thank you for your positive feedback! We are glad you loved your RetailMind purchase and appreciate your support.",
                }
            )

        for text in neg_df["text"].tolist():
            snippet = str(text).strip().replace("\n", " ")[:180]
            records.append(
                {
                    "category": "negative_review",
                    "instruction": f"Respond to retail support customer review: {snippet}",
                    "response": "We sincerely apologize for your experience. Please contact RetailMind Support so we can arrange a quick replacement or refund.",
                }
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    return records


class SupportInstructionDataset(Dataset):
    def __init__(
        self,
        records: list[dict[str, str]],
        tokenizer: Any,
        max_input_length: int = 128,
        max_target_length: int = 64,
    ):
        self.records = records
        self.tokenizer = tokenizer
        self.max_input_length = max_input_length
        self.max_target_length = max_target_length

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = self.records[index]
        model_inputs = self.tokenizer(
            item["instruction"],
            max_length=self.max_input_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        labels = self.tokenizer(
            text_target=item["response"],
            max_length=self.max_target_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        label_ids = labels["input_ids"].squeeze(0)
        pad_id = self.tokenizer.pad_token_id
        if pad_id is not None:
            label_ids = label_ids.masked_fill(label_ids == pad_id, -100)

        return {
            "input_ids": model_inputs["input_ids"].squeeze(0),
            "attention_mask": model_inputs["attention_mask"].squeeze(0),
            "labels": label_ids,
        }


def score_reply_quality(reply: str, category: str) -> dict[str, float]:
    lowered = reply.lower()
    tone_hits = sum(1 for marker in TONE_MARKERS if marker in lowered)
    tone_score = min(1.0, tone_hits / 2.0)

    expected_keywords = CATEGORY_KEYWORDS.get(category, ["support"])
    keyword_hits = sum(1 for kw in expected_keywords if kw in lowered)
    accuracy_score = min(1.0, keyword_hits / max(1, min(2, len(expected_keywords))))

    return {
        "tone_score": round(tone_score, 4),
        "accuracy_score": round(accuracy_score, 4),
    }


class LoRASupportAssistant:
    def __init__(
        self,
        base_model_name: str = DEFAULT_BASE_MODEL,
        adapter_dir: Path | str = DEFAULT_ADAPTER_DIR,
    ):
        self.base_model_name = base_model_name
        self.adapter_dir = Path(adapter_dir)
        self.tokenizer: Any = None
        self.model: Any = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _load_tokenizer_and_base(self) -> tuple[Any, Any]:
        try:
            tokenizer = AutoTokenizer.from_pretrained(self.base_model_name, local_files_only=True)
            base_model = AutoModelForSeq2SeqLM.from_pretrained(self.base_model_name, local_files_only=True)
        except OSError:
            tokenizer = AutoTokenizer.from_pretrained(self.base_model_name)
            base_model = AutoModelForSeq2SeqLM.from_pretrained(self.base_model_name)
        return tokenizer, base_model

    def attach_lora_adapters(
        self,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
    ) -> dict[str, int]:
        self.tokenizer, base_model = self._load_tokenizer_and_base()
        lora_config = LoraConfig(
            task_type=TaskType.SEQ_2_SEQ_LM,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=["q", "v"],
        )
        self.model = get_peft_model(base_model, lora_config)
        self.model.to(self.device)
        return self.get_parameter_counts()

    def get_parameter_counts(self) -> dict[str, int]:
        if self.model is None:
            return {"trainable_params": 0, "total_params": 0}
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.model.parameters())
        return {"trainable_params": trainable, "total_params": total}

    def train(
        self,
        records: list[dict[str, str]],
        epochs: int = 3,
        batch_size: int = 8,
        learning_rate: float = 1e-3,
    ) -> dict[str, Any]:
        if self.model is None or self.tokenizer is None:
            param_counts = self.attach_lora_adapters()
        else:
            param_counts = self.get_parameter_counts()

        dataset = SupportInstructionDataset(records, self.tokenizer)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        optimizer = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=learning_rate,
        )

        self.model.train()
        epoch_losses: list[float] = []
        for _ in range(epochs):
            running_loss = 0.0
            step_count = 0
            for batch in dataloader:
                optimizer.zero_grad()
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                loss = outputs.loss
                loss.backward()
                optimizer.step()
                running_loss += float(loss.item())
                step_count += 1
            epoch_losses.append(round(running_loss / max(1, step_count), 4))

        self.model.eval()
        return {
            "epochs": epochs,
            "samples": len(records),
            "epoch_losses": epoch_losses,
            "trainable_params": param_counts["trainable_params"],
            "total_params": param_counts["total_params"],
        }

    def save_adapters(self, output_dir: Path | str | None = None) -> Path:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Model must be initialized before saving adapters.")
        target_dir = Path(output_dir) if output_dir is not None else self.adapter_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(target_dir))
        self.tokenizer.save_pretrained(str(target_dir))
        return target_dir

    def load_adapters(self, adapter_dir: Path | str | None = None) -> bool:
        target_dir = Path(adapter_dir) if adapter_dir is not None else self.adapter_dir
        if not (target_dir / "adapter_config.json").exists():
            return False
        self.tokenizer, base_model = self._load_tokenizer_and_base()
        self.model = PeftModel.from_pretrained(base_model, str(target_dir))
        self.model.to(self.device)
        self.model.eval()
        return True

    def generate_reply(self, customer_message: str, max_new_tokens: int = 64) -> str:
        if self.model is None or self.tokenizer is None:
            loaded = self.load_adapters()
            if not loaded:
                raise RuntimeError("LoRA adapters are not loaded or saved on disk.")

        prompt = (
            customer_message
            if customer_message.startswith("Respond to retail support")
            else f"Respond to retail support customer: {customer_message}"
        )
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            max_length=128,
            truncation=True,
        ).to(self.device)

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                num_beams=2,
                early_stopping=True,
            )
        decoded = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)
        return str(decoded).strip()

    def evaluate_vs_api(
        self,
        eval_records: list[dict[str, str]] | None = None,
        llm_client: LLMClient | None = None,
        metrics_path: Path = DEFAULT_EVAL_METRICS_PATH,
        chart_path: Path = DEFAULT_EVAL_CHART_PATH,
    ) -> dict[str, Any]:
        records = eval_records or SUPPORT_TRANSCRIPTS
        client = llm_client or LLMClient()

        lora_tones: list[float] = []
        lora_accs: list[float] = []
        api_tones: list[float] = []
        api_accs: list[float] = []
        lora_latencies_ms: list[float] = []
        api_latencies_ms: list[float] = []

        for item in records:
            instruction = item["instruction"]
            category = item["category"]

            start_lora = time.perf_counter()
            lora_reply = self.generate_reply(instruction)
            lora_latencies_ms.append((time.perf_counter() - start_lora) * 1000.0)
            lora_scores = score_reply_quality(lora_reply, category)
            lora_tones.append(lora_scores["tone_score"])
            lora_accs.append(lora_scores["accuracy_score"])

            start_api = time.perf_counter()
            api_reply = client.generate(instruction)
            api_latencies_ms.append((time.perf_counter() - start_api) * 1000.0)
            api_scores = score_reply_quality(api_reply, category)
            api_tones.append(api_scores["tone_score"])
            api_accs.append(api_scores["accuracy_score"])

        avg_lora_tone = round(sum(lora_tones) / max(1, len(lora_tones)), 4)
        avg_lora_acc = round(sum(lora_accs) / max(1, len(lora_accs)), 4)
        avg_api_tone = round(sum(api_tones) / max(1, len(api_tones)), 4)
        avg_api_acc = round(sum(api_accs) / max(1, len(api_accs)), 4)

        summary = {
            "eval_samples": len(records),
            "lora_model": {
                "base_model": self.base_model_name,
                "avg_tone_score": avg_lora_tone,
                "avg_accuracy_score": avg_lora_acc,
                "avg_latency_ms": round(sum(lora_latencies_ms) / max(1, len(lora_latencies_ms)), 2),
                "estimated_cost_per_1k_usd": 0.0,
            },
            "api_model": {
                "provider": client.provider,
                "api_configured": client.is_configured(),
                "avg_tone_score": avg_api_tone,
                "avg_accuracy_score": avg_api_acc,
                "avg_latency_ms": round(sum(api_latencies_ms) / max(1, len(api_latencies_ms)), 2),
                "estimated_cost_per_1k_usd": 0.75 if client.is_configured() else 0.0,
            },
            "routing_decision": (
                "Use LoRA-tuned t5-small for high-volume standard FAQ, returns, and review responses; "
                "route complex multi-order or policy edge cases to RAG + API LLM."
            ),
        }

        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        self._save_comparison_chart(summary, chart_path)
        return summary

    def _save_comparison_chart(self, summary: dict[str, Any], chart_path: Path) -> None:
        chart_path.parent.mkdir(parents=True, exist_ok=True)
        metrics = ["Brand Tone", "Intent Accuracy"]
        lora_vals = [
            summary["lora_model"]["avg_tone_score"],
            summary["lora_model"]["avg_accuracy_score"],
        ]
        api_vals = [
            summary["api_model"]["avg_tone_score"],
            summary["api_model"]["avg_accuracy_score"],
        ]

        x_positions = [0, 1]
        bar_width = 0.35

        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.bar(
            [x - bar_width / 2 for x in x_positions],
            lora_vals,
            width=bar_width,
            label="LoRA t5-small (Local)",
            color="#2b7bba",
        )
        ax.bar(
            [x + bar_width / 2 for x in x_positions],
            api_vals,
            width=bar_width,
            label="API / Fallback Model",
            color="#e67e22",
        )
        ax.set_xticks(x_positions)
        ax.set_xticklabels(metrics)
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("Score (0.0 - 1.0)")
        ax.set_title("Day 23: LoRA-Tuned Support Model vs API Model")
        ax.legend()
        fig.tight_layout()
        fig.savefig(chart_path, dpi=150)
        plt.close(fig)


def run_day23_lora_pipeline(epochs: int = 4) -> dict[str, Any]:
    records = build_support_instruction_dataset()
    assistant = LoRASupportAssistant()
    train_metrics = assistant.train(records, epochs=epochs, batch_size=8, learning_rate=1e-3)
    adapter_path = assistant.save_adapters()
    eval_summary = assistant.evaluate_vs_api()
    return {
        "dataset_size": len(records),
        "adapter_dir": str(adapter_path),
        "training": train_metrics,
        "evaluation": eval_summary,
    }


if __name__ == "__main__":
    result = run_day23_lora_pipeline()
    print(json.dumps(result, indent=2))
