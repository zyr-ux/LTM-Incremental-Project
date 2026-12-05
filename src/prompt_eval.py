import json
import re
from pathlib import Path
from typing import Any

from src.prompt_templates import ACTIVE_PROMPT_VERSION
from src.rag_assistant import RAGAssistant

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_PROMPT_EVAL_SET_PATH = ROOT_DIR / "data" / "processed" / "prompt_eval_set.json"
DEFAULT_PROMPT_AB_RESULTS_PATH = ROOT_DIR / "data" / "processed" / "prompt_ab_results.json"


def load_prompt_eval_set(path: Path = DEFAULT_PROMPT_EVAL_SET_PATH) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Prompt evaluation set not found at {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def count_sentences(text: str) -> int:
    parts = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
    return len(parts)


def score_response(
    answer: str,
    grounded: bool,
    expected_keywords: list[str],
    max_sentences: int,
    must_be_grounded: bool,
) -> dict[str, float]:
    lowered = answer.lower()
    if expected_keywords:
        hits = sum(1 for kw in expected_keywords if kw.lower() in lowered)
        keyword_recall = hits / len(expected_keywords)
    else:
        keyword_recall = 1.0

    sentence_count = count_sentences(answer)
    conciseness = 1.0 if sentence_count <= max_sentences else 0.0
    grounding = 1.0 if grounded == must_be_grounded else 0.0
    overall = (keyword_recall + conciseness + grounding) / 3.0

    return {
        "keyword_recall": round(keyword_recall, 4),
        "conciseness": round(conciseness, 4),
        "grounding": round(grounding, 4),
        "overall_score": round(overall, 4),
    }


def evaluate_prompt_version(
    version: str,
    eval_set: list[dict[str, Any]] | None = None,
    assistant: RAGAssistant | None = None,
) -> dict[str, Any]:
    cases = eval_set if eval_set is not None else load_prompt_eval_set()
    rag = assistant or RAGAssistant(prompt_version=version)

    case_results: list[dict[str, Any]] = []
    for case in cases:
        result = rag.ask(case["question"])
        metrics = score_response(
            answer=result["answer"],
            grounded=bool(result["grounded"]),
            expected_keywords=case.get("expected_keywords", []),
            max_sentences=int(case.get("max_sentences", 3)),
            must_be_grounded=bool(case.get("must_be_grounded", True)),
        )
        case_results.append({
            "id": case["id"],
            "question": case["question"],
            "answer": result["answer"],
            "metrics": metrics,
        })

    total = len(case_results)
    if total == 0:
        avg_metrics = {
            "keyword_recall": 0.0,
            "conciseness": 0.0,
            "grounding": 0.0,
            "overall_score": 0.0,
        }
    else:
        avg_metrics = {
            key: round(sum(item["metrics"][key] for item in case_results) / total, 4)
            for key in ("keyword_recall", "conciseness", "grounding", "overall_score")
        }

    return {
        "prompt_version": version,
        "num_cases": total,
        "average_metrics": avg_metrics,
        "cases": case_results,
    }


def run_ab_test(
    version_a: str = "v1",
    version_b: str = ACTIVE_PROMPT_VERSION,
    eval_set: list[dict[str, Any]] | None = None,
    output_path: Path = DEFAULT_PROMPT_AB_RESULTS_PATH,
) -> dict[str, Any]:
    cases = eval_set if eval_set is not None else load_prompt_eval_set()
    report_a = evaluate_prompt_version(version_a, eval_set=cases)
    report_b = evaluate_prompt_version(version_b, eval_set=cases)

    score_a = report_a["average_metrics"]["overall_score"]
    score_b = report_b["average_metrics"]["overall_score"]
    winner = version_b if score_b >= score_a else version_a

    ab_report = {
        "version_a": version_a,
        "version_b": version_b,
        "score_a": score_a,
        "score_b": score_b,
        "winner": winner,
        "delta": round(score_b - score_a, 4),
        "reports": {
            version_a: report_a["average_metrics"],
            version_b: report_b["average_metrics"],
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(ab_report, indent=2), encoding="utf-8")
    return ab_report


def check_prompt_gate(
    candidate_version: str,
    baseline_version: str = "v1",
    min_score: float = 0.6,
    eval_set: list[dict[str, Any]] | None = None,
) -> bool:
    cases = eval_set if eval_set is not None else load_prompt_eval_set()
    candidate_report = evaluate_prompt_version(candidate_version, eval_set=cases)
    baseline_report = evaluate_prompt_version(baseline_version, eval_set=cases)

    candidate_score = candidate_report["average_metrics"]["overall_score"]
    baseline_score = baseline_report["average_metrics"]["overall_score"]
    return candidate_score >= min_score and candidate_score >= baseline_score
