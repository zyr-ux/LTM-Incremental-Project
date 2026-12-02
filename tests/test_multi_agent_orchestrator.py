from src.llm_client import LLMClient
from src.multi_agent_orchestrator import MultiAgentOrchestrator
from src.rag_assistant import RAGAssistant


def test_single_order_agent_route():
    orchestrator = MultiAgentOrchestrator(llm_client=LLMClient(api_key=""))
    result = orchestrator.run("What is the status of order 489435?")
    assert result["agents_used"] == ["order"]
    assert result["used_rag"] is False
    assert "Shipped" in result["answer"]
    assert len(result["tool_calls"]) == 1
    assert result["tool_calls"][0]["tool"] == "check_order_status"


def test_single_inventory_agent_route():
    orchestrator = MultiAgentOrchestrator(llm_client=LLMClient(api_key=""))
    result = orchestrator.run("Check stock for CAT BOWL")
    assert result["agents_used"] == ["inventory"]
    assert result["used_rag"] is False
    assert "In stock (120 units)" in result["answer"]
    assert len(result["tool_calls"]) == 1
    assert result["tool_calls"][0]["tool"] == "check_inventory"


def test_support_agent_rag_route():
    rag = RAGAssistant(llm_client=LLMClient(api_key=""))
    orchestrator = MultiAgentOrchestrator(rag_assistant=rag, llm_client=LLMClient(api_key=""))
    result = orchestrator.run("What is your return policy?")
    assert result["agents_used"] == ["support"]
    assert result["used_rag"] is True
    assert isinstance(result["grounded"], bool)
    assert len(result["answer"]) > 0


def test_multi_agent_end_to_end_handoff():
    rag = RAGAssistant(llm_client=LLMClient(api_key=""))
    orchestrator = MultiAgentOrchestrator(rag_assistant=rag, llm_client=LLMClient(api_key=""))
    result = orchestrator.run(
        "Check order 489437, check stock for CAT BOWL, and what is your return policy?"
    )
    assert result["agents_used"] == ["order", "inventory", "support"]
    assert result["used_rag"] is True
    assert "Cancelled" in result["answer"]
    assert "CAT BOWL" in result["answer"]
    assert len(result["tool_calls"]) == 2
    assert "order" in result["agent_outputs"]
    assert "inventory" in result["agent_outputs"]
    assert "support" in result["agent_outputs"]
