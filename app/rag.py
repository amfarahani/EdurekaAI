from typing import Protocol

from openai import OpenAI


class ChatProvider(Protocol):
    def answer(self, system_prompt: str, user_prompt: str) -> str: ...


class OpenAIChatProvider:
    def __init__(self, api_key: str, model: str) -> None:
        if not api_key:
            raise ValueError("LLM_API_KEY is required for RAG generation.")
        self.client = OpenAI(api_key=api_key, timeout=30)
        self.model = model

    def answer(self, system_prompt: str, user_prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0,
        )
        return response.choices[0].message.content or ""


def build_prompt(question: str, results: list[dict[str, object]]) -> tuple[str, str]:
    system_prompt = (
        "Answer only from the provided evidence. Cite evidence as [Source 1], [Source 2], "
        "etc. If the evidence is insufficient, say exactly: "
        "\"Insufficient evidence in the retrieved documents.\" Do not use outside knowledge."
    )
    evidence = "\n\n".join(
        f"[Source {index}] {result['text']}"
        for index, result in enumerate(results, start=1)
    )
    user_prompt = f"EVIDENCE:\n{evidence}\n\nQUESTION:\n{question}"
    return system_prompt, user_prompt
