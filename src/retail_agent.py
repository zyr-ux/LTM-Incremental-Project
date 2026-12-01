import json
import os
import re
from typing import Any

import httpx
from langchain_core.utils.function_calling import convert_to_openai_tool

from src.llm_client import LLMClient
from src.rag_assistant import RAGAssistant
from src.retail_tools import get_retail_tools


class RetailToolAgent:
    def __init__(
        self,
        rag_assistant: RAGAssistant | None = None,
        llm_client: LLMClient | None = None,
        tools: list | None = None,
    ):
        self.llm_client = llm_client or LLMClient()
        self.rag_assistant = rag_assistant or RAGAssistant(llm_client=self.llm_client)
        self.tools = tools or get_retail_tools()
        self.tools_by_name = {tool.name: tool for tool in self.tools}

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
            r"(?:stock|inventory|available|availability)\s+(?:of|for)\s+([A-Za-z0-9\s-]+?)(?:\?|$|,|\band\b)",
            r"(?:in stock|have)\s+([A-Za-z0-9\s-]+?)(?:\?|$|,|\band\b)",
        ]
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                cleaned = match.group(1).strip()
                if cleaned:
                    return cleaned
        return None

    def _run_tool(self, tool_name: str, args: dict[str, Any]) -> str:
        tool = self.tools_by_name.get(tool_name)
        if tool is None:
            return f"Tool '{tool_name}' is not available."
        try:
            result = tool.invoke(args)
            return str(result) if result else "Tool returned nothing."
        except (ValueError, KeyError, TypeError, RuntimeError) as exc:
            return f"Tool '{tool_name}' failed: {exc}"

    def _run_with_openai(self, user_message: str) -> tuple[str, list[dict[str, Any]]] | None:
        if not self.llm_client.is_configured() or self.llm_client.provider != "openai":
            return None

        openai_tools = [convert_to_openai_tool(tool) for tool in self.tools]
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "You are RetailMind Assistant. Use the available tools to look up "
                    "order status or inventory when asked. If a tool returns nothing or "
                    "not found, explain that clearly to the user."
                ),
            },
            {"role": "user", "content": user_message},
        ]
        url = "https://api.openai.com/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.llm_client.api_key}",
            "Content-Type": "application/json",
        }
        tool_records: list[dict[str, Any]] = []

        try:
            with httpx.Client(timeout=20.0) as client:
                for _ in range(4):
                    payload = {
                        "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                        "messages": messages,
                        "tools": openai_tools,
                        "tool_choice": "auto",
                        "temperature": 0.2,
                    }
                    resp = client.post(url, headers=headers, json=payload)
                    resp.raise_for_status()
                    message = resp.json()["choices"][0]["message"]
                    tool_calls = message.get("tool_calls") or []

                    if not tool_calls:
                        return str(message.get("content", "")).strip(), tool_records

                    messages.append(message)
                    for call in tool_calls:
                        fn_name = call["function"]["name"]
                        raw_args = call["function"].get("arguments", "{}")
                        args = json.loads(raw_args) if raw_args else {}
                        output = self._run_tool(fn_name, args)
                        tool_records.append({"tool": fn_name, "args": args, "output": output})
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": call["id"],
                                "content": output,
                            }
                        )
        except (httpx.HTTPError, KeyError, ValueError, json.JSONDecodeError):
            return None

        return None

    def _run_offline_tools(self, user_message: str) -> list[dict[str, Any]]:
        lowered = user_message.lower()
        tool_records: list[dict[str, Any]] = []

        wants_order = any(word in lowered for word in ["order", "invoice", "status", "shipment", "delivery"])
        wants_inventory = any(word in lowered for word in ["stock", "inventory", "available", "availability", "units"])

        if wants_order:
            order_id = self._extract_order_id(user_message)
            if order_id:
                args = {"order_id": order_id}
                output = self._run_tool("check_order_status", args)
                tool_records.append({"tool": "check_order_status", "args": args, "output": output})

        if wants_inventory:
            product_query = self._extract_product_query(user_message)
            if product_query:
                args = {"product_query": product_query}
                output = self._run_tool("check_inventory", args)
                tool_records.append({"tool": "check_inventory", "args": args, "output": output})

        return tool_records

    def run(
        self,
        user_message: str,
        product_metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        openai_result = self._run_with_openai(user_message)
        if openai_result is not None:
            answer, tool_records = openai_result
            if tool_records:
                return {
                    "answer": answer,
                    "tool_calls": tool_records,
                    "used_rag": False,
                    "sources": [],
                    "passages": [],
                    "grounded": True,
                }

        tool_records = self._run_offline_tools(user_message)
        if tool_records:
            answer = "\n\n".join(record["output"] for record in tool_records)
            return {
                "answer": answer,
                "tool_calls": tool_records,
                "used_rag": False,
                "sources": [],
                "passages": [],
                "grounded": True,
            }

        rag_result = self.rag_assistant.ask(user_message=user_message, product_metadata=product_metadata)
        return {
            "answer": rag_result["answer"],
            "tool_calls": [],
            "used_rag": True,
            "sources": rag_result["sources"],
            "passages": rag_result["passages"],
            "grounded": rag_result["grounded"],
        }
