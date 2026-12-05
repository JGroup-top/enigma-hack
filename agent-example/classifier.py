"""Adapter for the ENIGMA engine's POST /api/classify contract."""

import os
import math
from dataclasses import dataclass

import httpx


@dataclass(frozen=True)
class Classification:
    intent_id: int
    decision: str
    confidence: float


FALLBACK = Classification(0, "clarify", 0.0)


def normalize(payload: object, threshold: float = 0.0) -> Classification:
    """Convert engine confidence from percent to [0, 1]; reject malformed predictions."""
    if not isinstance(payload, dict) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or not 0 <= threshold <= 1:
        return FALLBACK
    intent = payload.get("intentId")
    decision = payload.get("decision")
    confidence = payload.get("confidence")
    if (type(intent) is not int or intent not in range(16)
            or decision not in ("self", "clarify", "handoff")
            or type(confidence) not in (int, float)
            or not 0 <= confidence <= 100):
        return FALLBACK
    score = confidence / 100
    if score < threshold:
        return Classification(intent, "clarify", score)
    return Classification(intent, decision, score)


async def classify(text: str, history: list[dict] | None = None, *,
                   base_url: str | None = None, username: str | None = None,
                   password: str | None = None, threshold: float = 0.0,
                   transport: httpx.AsyncBaseTransport | None = None) -> Classification:
    """Classify the latest message. The current engine does not accept history."""
    del history
    base_url = base_url if base_url is not None else os.getenv("ENGINE_URL", "")
    if not base_url or not text.strip():
        return FALLBACK
    auth_user = username if username is not None else os.getenv("ENGINE_ADMIN_USER", "")
    auth_password = password if password is not None else os.getenv("ENGINE_ADMIN_PASSWORD", "")
    if not auth_user or not auth_password:
        return FALLBACK
    try:
        async with httpx.AsyncClient(base_url=base_url.rstrip("/"), timeout=3,
                                     transport=transport, auth=(auth_user, auth_password)) as client:
            response = await client.post("/api/classify", json={"text": text})
            response.raise_for_status()
            return normalize(response.json(), threshold)
    except (httpx.HTTPError, ValueError, TypeError):
        return FALLBACK
