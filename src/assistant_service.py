from typing import Any

from src.llm_client import LLMClient
from src.lora_support_model import LoRASupportAssistant
from src.multi_agent_orchestrator import MultiAgentOrchestrator
from src.rag_assistant import RAGAssistant
from src.review_summarizer import ReviewSummarizer
from src.tts_voice import VoiceSynthesizer


class RetailAssistantModule:
    def __init__(
        self,
        llm_client: LLMClient | None = None,
        summarizer: ReviewSummarizer | None = None,
        tts: VoiceSynthesizer | None = None,
        chatbot: RAGAssistant | None = None,
        orchestrator: MultiAgentOrchestrator | None = None,
        lora_assistant: LoRASupportAssistant | None = None,
    ):
        self.llm_client = llm_client or LLMClient()
        self.summarizer = summarizer or ReviewSummarizer()
        self.chatbot = chatbot or RAGAssistant(llm_client=self.llm_client)
        self.orchestrator = orchestrator or MultiAgentOrchestrator(
            rag_assistant=self.chatbot, llm_client=self.llm_client
        )
        self.tts = tts or VoiceSynthesizer()
        self.lora_assistant = lora_assistant or LoRASupportAssistant()

    def summarize_reviews(self, product_name: str, reviews: list[str]) -> dict:
        return self.summarizer.summarize_product_reviews(product_name=product_name, reviews=reviews)

    def speak_reply(self, text: str, output_path: str | None = None) -> dict[str, Any]:
        return self.tts.speak(text=text, output_path=output_path)

    def chat(
        self,
        user_message: str,
        product_metadata: dict | None = None,
        with_voice: bool = False,
        audio_output_path: str | None = None,
    ) -> dict[str, Any]:
        agent_result = self.orchestrator.run(user_message=user_message, product_metadata=product_metadata)
        response = agent_result["answer"]
        result: dict[str, Any] = {
            "user_message": user_message,
            "response": response,
            "tool_calls": agent_result["tool_calls"],
            "agents_used": agent_result["agents_used"],
            "used_rag": agent_result["used_rag"],
            "sources": agent_result["sources"],
            "passages": agent_result["passages"],
            "grounded": agent_result["grounded"],
            "conversation_turns": len(self.chatbot.history) // 2,
        }
        if with_voice:
            result["audio"] = self.speak_reply(response, output_path=audio_output_path)
        return result

    def reset_chat(self):
        self.chatbot.clear_history()

    def draft_support_reply(self, customer_message: str, use_lora: bool = True) -> dict[str, Any]:
        lora_ready = self.lora_assistant.model is not None or self.lora_assistant.load_adapters()
        if use_lora and lora_ready:
            reply = self.lora_assistant.generate_reply(customer_message)
            return {"response": reply, "model_used": "lora_t5_small"}
        reply = self.llm_client.generate(customer_message)
        return {"response": reply, "model_used": "api_fallback"}

_default_assistant: RetailAssistantModule | None = None

def get_assistant() -> RetailAssistantModule:
    global _default_assistant
    if _default_assistant is None:
        _default_assistant = RetailAssistantModule()
    return _default_assistant

def summarize_product_reviews(product_name: str, reviews: list[str]) -> dict:
    assistant = get_assistant()
    return assistant.summarize_reviews(product_name, reviews)

def chat_with_assistant(
    user_message: str,
    product_metadata: dict | None = None,
    with_voice: bool = False,
    audio_output_path: str | None = None,
) -> dict[str, Any]:
    assistant = get_assistant()
    return assistant.chat(
        user_message,
        product_metadata,
        with_voice=with_voice,
        audio_output_path=audio_output_path,
    )

def speak_assistant_reply(text: str, output_path: str | None = None) -> dict[str, Any]:
    assistant = get_assistant()
    return assistant.speak_reply(text=text, output_path=output_path)


def draft_support_reply(customer_message: str, use_lora: bool = True) -> dict[str, Any]:
    assistant = get_assistant()
    return assistant.draft_support_reply(customer_message, use_lora=use_lora)
