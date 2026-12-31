"""Choose a participation action before any tool or delivery is authorized."""
import asyncio
import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

from nonebot import logger

from .config import config
from .conversation import activity_scope, ensure_send_allowed
from .diagnostics import api_failure
from .model_types import Message, response_stage
from .providers import planner_decision_spec


@dataclass(frozen=True)
class ChoiceQuestion:
    """Descriptions belong to the question. The caller still limits executable actions."""

    instructions: str
    context: str
    options: dict[str, str]
    action_map: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ActionRequest:
    prompt: str
    actions: tuple[str, ...]
    session_id: str
    caller: str
    question: ChoiceQuestion | None = None
    role: str = "participation"
    output_schema: dict | None = None


class ActionBackend(Protocol):
    async def decide(self, request: ActionRequest) -> dict | None:
        """Return a planner payload or abstain. Side effects belong to the caller."""
        ...


class LLMBackend:
    """Both text routes use the same action contract."""

    def __init__(self, manager):
        self.manager = manager

    async def decide(self, request: ActionRequest) -> dict:
        schema_args = {"output_schema": request.output_schema} if request.output_schema is not None else {}
        result = await self.manager.chat(
            [Message(role="user", content=request.prompt)],
            role=request.role, caller=request.caller, session_id=request.session_id,
            **schema_args,
        )
        raw = (result or "").strip()
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            try:
                payload = json.loads(match.group(0)) if match else None
            except json.JSONDecodeError:
                payload = None
        if not isinstance(payload, dict) or payload.get("action") not in request.actions:
            raise ValueError("Planner 返回无效动作，终止本轮")
        # A model cannot nominate itself or another provider for the status card.
        payload.pop("_call_id", None)
        if call_id := getattr(result, "call_id", None):
            payload["_call_id"] = call_id
        payload.pop("_stage", None)
        if payload.get("route") == "chat":
            payload["_stage"] = response_stage(result)
        return payload


class DecisionsBackend:
    """Resolve ordinary participation. Only the existing repeat path can send verbatim."""

    def __init__(self, spec: str, timeout: float):
        self.spec = spec
        self.timeout = timeout

    async def decide(self, request: ActionRequest) -> dict | None:
        from .openai_decisions import choose

        question = request.question
        if question is None:
            return None
        choice, confidence = await choose(
            self.spec, instructions=question.instructions, context=question.context, options=question.options,
            caller=request.caller, session_id=request.session_id, timeout=self.timeout,
        )
        # Neither a new action nor tool arguments can come from the classifier.
        action = question.action_map.get(choice, choice)
        accepted = (choice in question.options and action in request.actions
                    and action in {"silent", "repeat", "reply"} and 0.5 <= confidence <= 1)
        logger.info(f"[participation] caller={request.caller} choice={choice} "
                    f"confidence={confidence:.3f} route={'decision' if accepted else 'llm'}")
        if not accepted:
            return None
        payload = {
            "action": action, "reason": f"分类判断 {choice} ({confidence:.2f})",
            "parts": ["text"] if action == "reply" else [],
            "reply_mode": "tiny" if choice == "tiny" else "sentence",
        }
        if choice == "tiny" and action == "reply":
            payload.update(route="chat", reason=question.options[choice],
                           _stage={"spec": self.spec, "attempt": 0, "role": "participation", "decision": True})
        return payload


def configured_shortcut(timeout: float) -> tuple[str, ActionBackend] | None:
    """Only this binding knows which optional protocol the deployment uses."""
    spec = planner_decision_spec(config.planner_decision_model, config.openai_api_key)
    return (spec, DecisionsBackend(spec, timeout)) if spec else None


class ParticipationRouter:
    """Short, optional first attempt. Never replay the complete planner."""

    def __init__(self, shortcut: Callable[[float], tuple[str, ActionBackend] | None] = configured_shortcut):
        self._shortcut = shortcut
        self._paused_until: dict[str, float] = {}

    async def decide(self, request: ActionRequest, planner: LLMBackend) -> dict:
        budget = max(0.1, float(config.planner_total_timeout))
        timeout = min(3.0, budget / 5, float(config.llm_request_timeout))
        shortcut = self._shortcut(timeout) if request.question else None
        if not shortcut:
            return await planner.decide(request)
        spec, backend = shortcut
        if time.monotonic() < self._paused_until.get(spec, 0):
            return await planner.decide(request)

        group_id = int(request.session_id[6:]) if request.session_id.startswith("group_") else None
        ensure_send_allowed(group_id)
        async with asyncio.timeout(budget):
            try:
                with activity_scope(request.caller + ":decision", kind="turn", session_id=request.session_id):
                    async with asyncio.timeout(timeout):
                        answer = await backend.decide(request)
            except Exception as error:  # noqa: BLE001 - isolate this optional backend, not planner failures
                # Cool down this endpoint, never the same model's normal LLM path.
                # Cancellation and TurnSuperseded are BaseExceptions and must escape.
                failure = api_failure(error, operation="participation")
                delay = 60 if failure["retryable"] else 300
                delay = max(delay, failure.get("retry_after_seconds", 0))
                self._paused_until[spec] = time.monotonic() + delay
                logger.warning(f"[participation] caller={request.caller} code={failure['code']} "
                               f"status={failure['http_status']} cooldown={delay}s route=llm")
                answer = None
            ensure_send_allowed(group_id)
            if answer is not None:
                return answer
            return await planner.decide(request)


participation_router = ParticipationRouter()
