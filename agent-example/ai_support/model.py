"""Select the configured language-model provider and send completion requests."""
import logging
import os

import httpx

from .gigachat_client import GigaChatClient


logger = logging.getLogger("uvicorn.error")


class LanguageModel:
    def __init__(
        self, *, model_name: str, base_url: str, api_key: str, gigachat: GigaChatClient | None,
    ):
        self.model_name = model_name
        self.base_url = base_url
        self.api_key = api_key
        self.gigachat = gigachat

    @classmethod
    def from_environment(cls):
        credentials = os.getenv("GIGACHAT_CREDENTIALS", "")
        gigachat = None
        if credentials:
            gigachat = GigaChatClient(
                credentials, os.getenv("GIGACHAT_SCOPE") or "GIGACHAT_API_PERS",
                os.getenv("GIGACHAT_CA_PEM", ""),
            )
        return cls(
            model_name=os.getenv("LLM_MODEL", ""),
            base_url=os.getenv("LLM_BASE_URL", "").rstrip("/"),
            api_key=os.getenv("LLM_API_KEY", ""),
            gigachat=gigachat,
        )

    @property
    def configured(self) -> bool:
        return self.gigachat is not None or bool(self.base_url and self.model_name)

    async def complete(self, messages: list[dict]) -> str:
        if self.gigachat is not None:
            answer = await self.gigachat.complete(self.model_name or "GigaChat-2", messages)
            logger.info("Language model completion received: provider=gigachat")
            return answer
        if not self.configured:
            raise RuntimeError("Модель не настроена: задайте LLM_BASE_URL, LLM_API_KEY и LLM_MODEL в .env")
        answer = await self._complete_openai(messages)
        logger.info("Language model completion received: provider=openai-compatible")
        return answer

    async def _complete_openai(self, messages: list[dict]) -> str:
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        payload = {"model": self.model_name, "messages": messages, "temperature": 0.2}
        try:
            async with httpx.AsyncClient(base_url=self.base_url, timeout=120) as client:
                response = await client.post("/chat/completions", headers=headers, json=payload)
                response.raise_for_status()
                return response.json()["choices"][0]["message"]["content"] or ""
        except httpx.HTTPStatusError as error:
            raise RuntimeError(
                f"Модель ответила ошибкой {error.response.status_code}: {error.response.text[:200]}"
            ) from error
        except httpx.HTTPError as error:
            raise RuntimeError(f"Не удалось обратиться к модели ({self.base_url}): {error}") from error
