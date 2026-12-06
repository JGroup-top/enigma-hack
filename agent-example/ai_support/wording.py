"""Call a model with a deadline and accept only wording matching a reply contract."""
import asyncio
from collections.abc import Awaitable, Callable
import logging
import re


logger = logging.getLogger("uvicorn.error")


def validate_wording(answer: object, pattern: re.Pattern[str]) -> str | None:
    if not isinstance(answer, str):
        return None
    text = answer.strip()
    if pattern.fullmatch(text):
        return text.removesuffix(".") + "."
    return None


async def request_verified_wording(
    call_model: Callable[[list[dict]], Awaitable[str]],
    prompt: list[dict],
    pattern: re.Pattern[str],
    *,
    log_context: str,
) -> str | None:
    try:
        answer = await asyncio.wait_for(call_model(prompt), timeout=5)
    except (OSError, RuntimeError, ValueError, KeyError, IndexError, TypeError, ImportError) as error:
        logger.info("%s: fallback after model error (%s)", log_context, type(error).__name__)
        return None
    wording = validate_wording(answer, pattern)
    if wording is not None:
        logger.info("%s: verified model explanation", log_context)
    else:
        logger.info("%s: fallback after response validation", log_context)
    return wording
