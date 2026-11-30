import json

from src.knowledge_base import RetailKnowledgeBase
from src.rag_assistant import RAGAssistant
from src.rag_evaluator import (
    DEFAULT_EVAL_SET_PATH,
    LOCKED_RETRIEVAL_CONFIG,
    collect_rag_outputs,
    load_eval_set,
)


class FakeReranker:
    def predict(self, pairs):
        scores = []
        for _, text in pairs:
            if "30 days" in text:
                scores.append(0.99)
            else:
                scores.append(0.10)
        return scores


class FakeHybridKnowledgeBase:
    def __init__(self, results):
        self.results = results

    def search(self, query: str, top_k: int = 4):
        return self.results[:top_k]

    def hybrid_search(self, query: str, top_k: int = 4):
        return self.results[:top_k]


class FakeLLMClient:
    def generate(self, prompt: str, system_prompt: str = "", max_tokens: int = 250) -> str:
        return "You can return unworn items within 30 days [returns_and_refunds.md]."


def test_rag_assistant_reranks_passages():
    passages = [
        {
            "score": 0.90,
            "text": "Express shipping takes 1 to 2 business days.",
            "metadata": {"source": "shipping_and_tracking.md"},
        },
        {
            "score": 0.60,
            "text": "Customers can return unworn items within 30 days.",
            "metadata": {"source": "returns_and_refunds.md"},
        },
    ]
    assistant = RAGAssistant(
        knowledge_base=FakeHybridKnowledgeBase(passages),
        llm_client=FakeLLMClient(),
        top_k=1,
        use_hybrid=True,
        use_reranker=True,
        reranker=FakeReranker(),
    )

    result = assistant.ask("How many days do I have to return an item?")

    assert result["grounded"] is True
    assert len(result["passages"]) == 1
    assert "30 days" in result["passages"][0]["text"]
    assert result["passages"][0]["rerank_score"] == 0.99


def test_keyword_search_matches_chunks(tmp_path):
    kb = RetailKnowledgeBase(store_dir=tmp_path)
    chunks = [
        {
            "text": "Standard shipping costs $4.99 and is free over $50.",
            "metadata": {"source": "shipping_and_tracking.md", "chunk": 0},
        },
        {
            "text": "Damaged items must be reported within 48 hours.",
            "metadata": {"source": "damaged_items.md", "chunk": 0},
        },
    ]
    kb.metadata_path.write_text(json.dumps(chunks), encoding="utf-8")

    results = kb.keyword_search("damaged items 48 hours", top_k=2)

    assert len(results) == 1
    assert results[0]["metadata"]["source"] == "damaged_items.md"
    assert results[0]["score"] == 1.0


def test_eval_set_and_collect_outputs():
    eval_set = load_eval_set(DEFAULT_EVAL_SET_PATH)

    assert len(eval_set) >= 5
    assert "question" in eval_set[0]
    assert "ground_truth" in eval_set[0]
    assert LOCKED_RETRIEVAL_CONFIG["use_hybrid"] is True
    assert LOCKED_RETRIEVAL_CONFIG["use_reranker"] is True

    passages = [
        {
            "score": 0.85,
            "text": "Customers can return unworn items within 30 days.",
            "metadata": {"source": "returns_and_refunds.md"},
        }
    ]
    assistant = RAGAssistant(
        knowledge_base=FakeHybridKnowledgeBase(passages),
        llm_client=FakeLLMClient(),
        reranker=FakeReranker(),
    )
    records = collect_rag_outputs(assistant, eval_set[:2])

    assert len(records["question"]) == 2
    assert len(records["answer"]) == 2
    assert len(records["contexts"]) == 2
    assert len(records["ground_truth"]) == 2
