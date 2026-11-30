import json
from pathlib import Path
from typing import Any

from src.rag_assistant import RAGAssistant

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_EVAL_SET_PATH = ROOT_DIR / "data" / "processed" / "rag_eval_set.json"
DEFAULT_EVAL_RESULTS_PATH = ROOT_DIR / "data" / "processed" / "rag_eval_results.json"

DAY19_BASELINE_CONFIG = {
    "use_hybrid": False,
    "use_reranker": False,
    "top_k": 4,
    "candidate_k": 4,
    "min_score": 0.2,
}

DAY20_HYBRID_RERANK_CONFIG = {
    "use_hybrid": True,
    "use_reranker": True,
    "top_k": 4,
    "candidate_k": 8,
    "min_score": 0.2,
    "reranker_model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
}

LOCKED_RETRIEVAL_CONFIG = DAY20_HYBRID_RERANK_CONFIG


def load_eval_set(path: Path = DEFAULT_EVAL_SET_PATH) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Evaluation set not found at {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def collect_rag_outputs(
    assistant: RAGAssistant,
    eval_set: list[dict[str, str]],
) -> dict[str, list[Any]]:
    questions = []
    answers = []
    contexts = []
    ground_truths = []

    for item in eval_set:
        question = item["question"]
        result = assistant.ask(question)
        questions.append(question)
        answers.append(result["answer"])
        contexts.append([p.get("text", "") for p in result["passages"]])
        ground_truths.append(item["ground_truth"])

    return {
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths,
    }


def evaluate_with_ragas(records: dict[str, list[Any]]) -> dict[str, float]:
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import answer_relevancy, faithfulness

    dataset = Dataset.from_dict(records)
    result: Any = evaluate(dataset, metrics=[faithfulness, answer_relevancy])
    return {
        "faithfulness": float(result["faithfulness"]),
        "answer_relevancy": float(result["answer_relevancy"]),
    }


def build_assistant(config: dict[str, Any]) -> RAGAssistant:
    return RAGAssistant(
        use_hybrid=bool(config.get("use_hybrid", True)),
        use_reranker=bool(config.get("use_reranker", True)),
        top_k=int(config.get("top_k", 4)),
        candidate_k=int(config.get("candidate_k", 8)),
        min_score=float(config.get("min_score", 0.2)),
        reranker_model=str(config.get("reranker_model", "cross-encoder/ms-marco-MiniLM-L-6-v2")),
    )


def run_comparison(
    eval_set_path: Path = DEFAULT_EVAL_SET_PATH,
    results_path: Path = DEFAULT_EVAL_RESULTS_PATH,
) -> dict[str, Any]:
    eval_set = load_eval_set(eval_set_path)

    baseline_assistant = build_assistant(DAY19_BASELINE_CONFIG)
    baseline_records = collect_rag_outputs(baseline_assistant, eval_set)
    baseline_scores = evaluate_with_ragas(baseline_records)

    day20_assistant = build_assistant(DAY20_HYBRID_RERANK_CONFIG)
    day20_records = collect_rag_outputs(day20_assistant, eval_set)
    day20_scores = evaluate_with_ragas(day20_records)

    report = {
        "eval_set_size": len(eval_set),
        "day19_baseline": baseline_scores,
        "day20_hybrid_rerank": day20_scores,
        "locked_config": LOCKED_RETRIEVAL_CONFIG,
    }

    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    summary = run_comparison()
    print(json.dumps(summary, indent=2))
