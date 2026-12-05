import asyncio
import ssl
import time
import uuid

import httpx


OAUTH_URL = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"
COMPLETIONS_URL = "https://api.giga.chat/v1/chat/completions"


class GigaChatClient:
    def __init__(self, credentials: str, scope: str, ca_pem: str = ""):
        self._credentials = credentials
        self._scope = scope
        self._ca_pem = ca_pem
        self._token = ""
        self._refresh_at = 0.0
        self._lock = asyncio.Lock()

    async def _access_token(self, client: httpx.AsyncClient, rejected: str = "") -> str:
        async with self._lock:
            if self._token and self._token != rejected and time.monotonic() < self._refresh_at:
                return self._token

            response = await client.post(
                OAUTH_URL,
                headers={
                    "Authorization": f"Basic {self._credentials}",
                    "RqUID": str(uuid.uuid4()),
                    "Accept": "application/json",
                },
                data={"scope": self._scope},
                timeout=15,
            )
            response.raise_for_status()
            payload = response.json()
            token = payload["access_token"]
            expires_at = float(payload["expires_at"])
            if expires_at >= 10_000_000_000:
                expires_at /= 1000
            remaining = expires_at - time.time()
            if not isinstance(token, str) or not token or remaining <= 0:
                raise ValueError("Invalid GigaChat access token")
            self._token = token
            self._refresh_at = time.monotonic() + max(0, remaining - 60)
            return token

    async def complete(self, model: str, messages: list[dict]) -> str:
        verify = True
        if self._ca_pem:
            verify = ssl.create_default_context()
            verify.load_verify_locations(cadata=self._ca_pem)
        payload = {"model": model, "messages": messages, "temperature": 0.2}
        try:
            async with httpx.AsyncClient(verify=verify, timeout=120) as client:
                token = await self._access_token(client)
                response = await client.post(
                    COMPLETIONS_URL, headers={"Authorization": f"Bearer {token}"}, json=payload
                )
                if response.status_code == 401:
                    token = await self._access_token(client, rejected=token)
                    response = await client.post(
                        COMPLETIONS_URL, headers={"Authorization": f"Bearer {token}"}, json=payload
                    )
                response.raise_for_status()
                return response.json()["choices"][0]["message"]["content"] or ""
        except httpx.HTTPStatusError as exc:
            operation = "авторизация" if str(exc.request.url) == OAUTH_URL else "запрос к модели"
            raise RuntimeError(f"GigaChat: {operation}, HTTP {exc.response.status_code}") from exc
        except httpx.RequestError as exc:
            raise RuntimeError(f"Ошибка соединения с GigaChat: {exc}") from exc
