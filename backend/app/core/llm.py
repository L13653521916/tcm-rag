from openai import OpenAI

from app.config import get_settings


def get_llm_client() -> OpenAI:
    settings = get_settings()
    return OpenAI(api_key=settings.llm_api_key or "sk-placeholder", base_url=settings.llm_api_base)


def chat_completion(messages: list[dict], temperature: float = 0.3) -> str:
    settings = get_settings()
    client = get_llm_client()
    response = client.chat.completions.create(
        model=settings.llm_model,
        messages=messages,
        temperature=temperature,
    )
    return response.choices[0].message.content or ""
