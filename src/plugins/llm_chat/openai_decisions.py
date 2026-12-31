"""Single-shot planner choices via the official OpenAI Decisions API."""

import asyncio
import math

import httpx

from .config import config
from .llm_logger import finish_call, native_usage, start_call
from .network_retry import ResponseError
from .providers import PROVIDERS, get_provider_proxy, parse_spec


def _read_choice(payload: dict, options: dict[str, str]) -> tuple[str, float]:
    answers = payload.get("answers")
    if payload.get("error") or not isinstance(answers, list) or len(answers) != 1 or not isinstance(answers[0], dict):
        raise RuntimeError("Decisions returned invalid answers")
    answer = answers[0]
    if answer.get("type") == "refusal":
        raise RuntimeError("Decisions refused the question")
    choice = answer.get("choice")
    if answer.get("type") != "choice" or not isinstance(choice, str) or choice not in options:
        raise RuntimeError("Decisions returned an invalid choice")
    # Confidence is separate from the per-option probability distribution.
    confidence = answer.get("confidence")
    if type(confidence) not in (int, float) or not 0 <= confidence <= 1:
        raise RuntimeError("Decisions returned invalid confidence")
    return choice, float(confidence)


async def choose(
    spec: str, *, instructions: str, context: str, options: dict[str, str],
    session_id: str, caller: str, timeout: float,
) -> tuple[str, float]:
    """Ask exactly one question. The planner owns cooldown and fallback."""
    provider, model = parse_spec(spec)
    if provider != "openai":
        raise ValueError("Decisions requires the openai provider")
    if (
        not isinstance(options, dict) or not 2 <= len(options) <= 255
        or not all(isinstance(s, str) and s.strip() for pair in options.items() for s in pair)
    ):
        raise ValueError("Decisions requires 2 to 255 distinct choices with descriptions")
    if not math.isfinite(timeout) or timeout <= 0:
        raise TimeoutError("No time left for Decisions")
    settings = PROVIDERS[provider]
    api_key = (getattr(config, settings.api_key_attr) or "").strip()
    base_url = (getattr(config, settings.base_url_attr) or "").strip().rstrip("/")
    if not api_key or not base_url:
        raise RuntimeError("OpenAI Decisions credentials or endpoint not configured")

    body = {
        "model": model,
        "input": context,
        "questions": [{
            "type": "choice",
            "instructions": instructions,
            "choices": [{"value": key, "description": meaning} for key, meaning in options.items()],
        }],
    }
    call = start_call(role="participation", model=spec, messages=[], caller=f"{caller}:decision", session_id=session_id)
    usage = None
    try:
        async with asyncio.timeout(timeout), httpx.AsyncClient(
            proxy=get_provider_proxy(provider), timeout=timeout, trust_env=False,
        ) as client:
            response = await client.post(
                f"{base_url}/decisions", headers={"Authorization": f"Bearer {api_key}"}, json=body,
            )
            if not response.is_success:
                raise ResponseError.from_http(response, prefix="Decisions ")
            try:
                payload = response.json()
            except ValueError:
                raise RuntimeError("Decisions returned invalid JSON") from None
            if not isinstance(payload, dict):
                raise TypeError("Decisions returned an invalid response")
            usage = native_usage(payload.get("usage"))
            result = _read_choice(payload, options)
    except (asyncio.CancelledError, Exception) as error:
        finish_call(call, error=error, usage=usage)
        raise
    finish_call(call, response="choice", usage=usage)
    return result
