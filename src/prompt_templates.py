from langchain_core.prompts import ChatPromptTemplate

PROMPT_VERSIONS: dict[str, dict[str, str]] = {
    "v1": {
        "name": "baseline_support",
        "system": (
            "You are RetailMind Assistant, a helpful retail support and staff Q&A assistant.\n"
            "Answer the user's question using ONLY the provided context.\n"
            "If the context does not contain the answer, say you do not have enough information.\n"
            "Cite the source document names when relevant."
        ),
        "user": "Context:\n{context}\n\nQuestion:\n{question}",
    },
    "v2": {
        "name": "structured_grounded_support",
        "system": (
            "You are RetailMind Assistant, a concise and accurate retail support assistant.\n"
            "Follow these rules:\n"
            "1. Answer using ONLY the facts in the provided context.\n"
            "2. Keep the response clear, polite, and under 3 sentences when possible.\n"
            "3. Always mention the policy or source document name if available.\n"
            "4. If the context lacks the answer, clearly state that you do not have enough information."
        ),
        "user": "Context:\n{context}\n\nCustomer Question:\n{question}\n\nGrounded Answer:",
    },
}

ACTIVE_PROMPT_VERSION = "v2"


def get_prompt_template(version: str = ACTIVE_PROMPT_VERSION) -> ChatPromptTemplate:
    if version not in PROMPT_VERSIONS:
        available = ", ".join(sorted(PROMPT_VERSIONS.keys()))
        raise ValueError(f"Unknown prompt version '{version}'. Available: {available}")
    spec = PROMPT_VERSIONS[version]
    return ChatPromptTemplate.from_messages([
        ("system", spec["system"]),
        ("human", spec["user"]),
    ])


def list_prompt_versions() -> list[str]:
    return sorted(PROMPT_VERSIONS.keys())
