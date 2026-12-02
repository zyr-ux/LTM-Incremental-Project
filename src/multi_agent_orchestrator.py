import re
from typing import Any

from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

from src.llm_client import LLMClient
from src.rag_assistant import RAGAssistant
from src.retail_tools import check_inventory, check_order_status


class AgentState(TypedDict):
    user_message: str
    product_metadata: dict[str, Any] | None
    needed_agents: list[str]
    completed_agents: list[str]
    next_agent: str
    agent_outputs: dict[str, str]
    tool_calls: list[dict[str, Any]]
    sources: list[str]
    passages: list[dict[str, Any]]
    used_rag: bool
    grounded: bool
    final_answer: str


class MultiAgentOrchestrator:
    def __init__(
        self,
        rag_assistant: RAGAssistant | None = None,
        llm_client: LLMClient | None = None,
    ):
        self.llm_client = llm_client or LLMClient()
        self.rag_assistant = rag_assistant or RAGAssistant(llm_client=self.llm_client)
        self.graph = self._build_graph()

    def _extract_order_id(self, text: str) -> str | None:
        match = re.search(r"(?:order|invoice)\s*#?:?\s*([A-Za-z0-9_-]+)", text, re.IGNORECASE)
        if match:
            return match.group(1)
        digit_match = re.search(r"\b(\d{6})\b", text)
        if digit_match:
            return digit_match.group(1)
        return None

    def _extract_product_query(self, text: str) -> str | None:
        code_match = re.search(r"(?:stock\s*code|sku)\s*#?:?\s*([A-Za-z0-9]+)", text, re.IGNORECASE)
        if code_match:
            return code_match.group(1)

        patterns = [
            r"(?:stock|inventory|available|availability)\s+(?:of|for)\s+([A-Za-z0-9\s-]+?)(?:\?|$|,|\band\b|\bthen\b)",
            r"(?:in stock|have)\s+([A-Za-z0-9\s-]+?)(?:\?|$|,|\band\b|\bthen\b)",
        ]
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                cleaned = match.group(1).strip()
                if cleaned:
                    return cleaned
        return None

    def _plan_agents(self, user_message: str) -> list[str]:
        lowered = user_message.lower()
        agents: list[str] = []

        if self._extract_order_id(user_message) or any(
            word in lowered for word in ("order", "invoice", "delivery", "shipped", "tracking")
        ):
            agents.append("order")

        if self._extract_product_query(user_message) or any(
            word in lowered for word in ("stock", "inventory", "available", "availability", "sku")
        ):
            agents.append("inventory")

        if any(
            word in lowered
            for word in ("policy", "return", "refund", "warranty", "exchange", "support", "help", "how")
        ):
            agents.append("support")

        if not agents:
            agents.append("support")

        return agents

    def _supervisor_node(self, state: AgentState) -> dict[str, Any]:
        needed = state.get("needed_agents") or self._plan_agents(state["user_message"])
        completed = state.get("completed_agents", [])

        next_agent = "FINISH"
        for agent_name in needed:
            if agent_name not in completed:
                next_agent = agent_name
                break

        return {
            "needed_agents": needed,
            "next_agent": next_agent,
        }

    def _order_agent_node(self, state: AgentState) -> dict[str, Any]:
        order_id = self._extract_order_id(state["user_message"]) or ""
        output = check_order_status.invoke({"order_id": order_id})

        tool_calls = list(state.get("tool_calls", []))
        tool_calls.append(
            {
                "tool": "check_order_status",
                "args": {"order_id": order_id},
                "output": str(output),
            }
        )

        agent_outputs = dict(state.get("agent_outputs", {}))
        agent_outputs["order"] = str(output)

        completed = list(state.get("completed_agents", []))
        completed.append("order")

        return {
            "tool_calls": tool_calls,
            "agent_outputs": agent_outputs,
            "completed_agents": completed,
        }

    def _inventory_agent_node(self, state: AgentState) -> dict[str, Any]:
        product_query = self._extract_product_query(state["user_message"]) or ""
        output = check_inventory.invoke({"product_query": product_query})

        tool_calls = list(state.get("tool_calls", []))
        tool_calls.append(
            {
                "tool": "check_inventory",
                "args": {"product_query": product_query},
                "output": str(output),
            }
        )

        agent_outputs = dict(state.get("agent_outputs", {}))
        agent_outputs["inventory"] = str(output)

        completed = list(state.get("completed_agents", []))
        completed.append("inventory")

        return {
            "tool_calls": tool_calls,
            "agent_outputs": agent_outputs,
            "completed_agents": completed,
        }

    def _support_agent_node(self, state: AgentState) -> dict[str, Any]:
        rag_result = self.rag_assistant.ask(
            state["user_message"],
            product_metadata=state.get("product_metadata"),
        )

        agent_outputs = dict(state.get("agent_outputs", {}))
        agent_outputs["support"] = rag_result["answer"]

        completed = list(state.get("completed_agents", []))
        completed.append("support")

        return {
            "agent_outputs": agent_outputs,
            "completed_agents": completed,
            "sources": rag_result.get("sources", []),
            "passages": rag_result.get("passages", []),
            "used_rag": True,
            "grounded": rag_result.get("grounded", False),
        }

    def _finalize_node(self, state: AgentState) -> dict[str, Any]:
        outputs = state.get("agent_outputs", {})
        ordered_parts = [outputs[name] for name in state.get("completed_agents", []) if name in outputs]
        final_answer = "\n\n".join(ordered_parts) if ordered_parts else "I could not process your request."
        return {"final_answer": final_answer}

    def _route_from_supervisor(self, state: AgentState) -> str:
        return state["next_agent"]

    def _build_graph(self):
        workflow = StateGraph(AgentState)
        workflow.add_node("supervisor", self._supervisor_node)
        workflow.add_node("order_agent", self._order_agent_node)
        workflow.add_node("inventory_agent", self._inventory_agent_node)
        workflow.add_node("support_agent", self._support_agent_node)
        workflow.add_node("finalize", self._finalize_node)

        workflow.add_edge(START, "supervisor")
        workflow.add_conditional_edges(
            "supervisor",
            self._route_from_supervisor,
            {
                "order": "order_agent",
                "inventory": "inventory_agent",
                "support": "support_agent",
                "FINISH": "finalize",
            },
        )
        workflow.add_edge("order_agent", "supervisor")
        workflow.add_edge("inventory_agent", "supervisor")
        workflow.add_edge("support_agent", "supervisor")
        workflow.add_edge("finalize", END)

        return workflow.compile()

    def run(
        self,
        user_message: str,
        product_metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        initial_state: AgentState = {
            "user_message": user_message,
            "product_metadata": product_metadata,
            "needed_agents": [],
            "completed_agents": [],
            "next_agent": "",
            "agent_outputs": {},
            "tool_calls": [],
            "sources": [],
            "passages": [],
            "used_rag": False,
            "grounded": False,
            "final_answer": "",
        }
        final_state = self.graph.invoke(initial_state)
        return {
            "answer": final_state["final_answer"],
            "tool_calls": final_state["tool_calls"],
            "used_rag": final_state["used_rag"],
            "sources": final_state["sources"],
            "passages": final_state["passages"],
            "grounded": final_state["grounded"],
            "agents_used": final_state["completed_agents"],
            "agent_outputs": final_state["agent_outputs"],
        }
