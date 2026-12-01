from src.assistant_service import RetailAssistantModule
from src.llm_client import LLMClient
from src.rag_assistant import RAGAssistant
from src.retail_agent import RetailToolAgent
from src.retail_tools import check_inventory, check_order_status


def test_check_order_status_found():
    result = check_order_status.invoke({"order_id": "489434"})
    assert "Order 489434" in result
    assert "Delivered" in result
    assert "PINK CHERRY LIGHTS" in result


def test_check_order_status_not_found():
    result = check_order_status.invoke({"order_id": "999999"})
    assert "No order found" in result


def test_check_inventory_by_code_and_name():
    by_code = check_inventory.invoke({"product_query": "22350"})
    assert "CAT BOWL" in by_code
    assert "In stock (120 units)" in by_code

    by_name = check_inventory.invoke({"product_query": "HOME BUILDING BLOCK"})
    assert "Out of stock (0 units)" in by_name


def test_check_inventory_not_found():
    result = check_inventory.invoke({"product_query": "NONEXISTENT_ITEM"})
    assert "No inventory record found" in result


def test_agent_single_and_multi_tool_questions():
    agent = RetailToolAgent(llm_client=LLMClient(api_key=""))

    order_reply = agent.run("What is the status of order 489435?")
    assert order_reply["used_rag"] is False
    assert len(order_reply["tool_calls"]) == 1
    assert order_reply["tool_calls"][0]["tool"] == "check_order_status"
    assert "Shipped" in order_reply["answer"]

    multi_reply = agent.run("Check order 489437 and also check stock for CAT BOWL")
    assert multi_reply["used_rag"] is False
    tool_names = [call["tool"] for call in multi_reply["tool_calls"]]
    assert "check_order_status" in tool_names
    assert "check_inventory" in tool_names
    assert "Cancelled" in multi_reply["answer"]
    assert "CAT BOWL" in multi_reply["answer"]


def test_agent_handles_missing_tool_results_gracefully():
    agent = RetailToolAgent(llm_client=LLMClient(api_key=""))
    reply = agent.run("Check order 000000")
    assert len(reply["tool_calls"]) == 1
    assert "No order found" in reply["answer"]


def test_agent_falls_back_to_rag_for_policy_questions():
    rag = RAGAssistant(llm_client=LLMClient(api_key=""))
    agent = RetailToolAgent(rag_assistant=rag, llm_client=LLMClient(api_key=""))
    reply = agent.run("What is your return policy?")
    assert reply["used_rag"] is True
    assert reply["tool_calls"] == []
    assert reply["answer"]


def test_assistant_service_uses_tool_agent():
    service = RetailAssistantModule(llm_client=LLMClient(api_key=""))
    result = service.chat("Check inventory for 85048")
    assert result["used_rag"] is False
    assert len(result["tool_calls"]) == 1
    assert "15CM CHRISTMAS GLASS BALL 20 LIGHTS" in result["response"]
