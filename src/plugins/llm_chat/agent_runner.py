"""Provider-independent conversation/tool execution. Providers perform one request."""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
import uuid
from contextvars import ContextVar
from copy import deepcopy

from src.redaction import redact, redact_fields

from .config import config
from .delivery import has_message_receipt, is_definite_send_failure
from .logging_setup import general_logger
from .model_types import _step_tokens, current_model_call
from .network_retry import ResponseError
from .response_safety import INVALID_REPLY, is_tool_call_text
from .source_links import citation_tokens

current_run: ContextVar[AgentRunner | None] = ContextVar("agent_run", default=None)
_current_action: ContextVar[str | None] = ContextVar("agent_action", default=None)
from .capabilities import CAPABILITIES, READ_TOOLS, MEDIA_TOOLS, MEMORY_READ_TOOLS
from .execution import ExecutionPolicy, execution_scope

# Internal prompt/log budgets; deliberately not operator-facing settings.
CONTEXT_MAX_CHARS = 40000
TOOL_RESULT_LOG_MAX_CHARS = 2000
READ_STATES = {"original", "native_search", "community_summary"}

_runtime_path = None


def _context_chars(messages, sections, tools):
    """Count text on the final request. Never serialize image payloads for metrics."""
    sizes = {}
    for message in messages:
        role = message["role"]
        section, base = sections.get(id(message), (role, None))
        content = message.get("content") or ""
        size = len(content) if isinstance(content, str) else sum(
            len(part.get("text") or "") for part in content if isinstance(part, dict)
        )
        if role == "system" and base is not None and size > base:
            sizes["guidance"] = sizes.get("guidance", 0) + size - base
            size = base
        sizes[section] = sizes.get(section, 0) + size
        for call in message.get("tool_calls") or ():
            fn = call.get("function") or {}
            size = len(fn.get("name") or "") + len(fn.get("arguments") or "")
            sizes["tool_calls"] = sizes.get("tool_calls", 0) + size
    if tools:
        sizes["schemas"] = len(json.dumps(tools, ensure_ascii=False, separators=(",", ":")))
    return sizes


def configure_store(path):
    global _runtime_path
    _runtime_path = path


def recover_store(path):
    from .memory_index import connect

    with connect(path) as db:
        db.execute("UPDATE agent_runs SET status='interrupted' WHERE status='running'")
        db.execute("DELETE FROM agent_runs WHERE updated_at<?", (time.time() - 7 * 86400,))


def clear_store(path):
    if _runtime_path == path:
        configure_store(None)


class DeliveryUncertain(RuntimeError):
    """A side effect may have happened; automatic delivery replay is forbidden."""


async def record_tool_delivery(status, receipt):
    run, key = current_run.get(), _current_action.get()
    if run is not None and key in run.actions:
        action = run.actions[key]
        action.update(status="sent" if status == "sent" else "unknown", receipt=receipt)
        if action.get("name") in MEDIA_TOOLS:
            run.media_delivered = True
        await run.checkpoint()


class AgentRunner:
    def __init__(self, session_id="_unknown_", budget=None):
        self.id = uuid.uuid4().hex
        self.session_id = session_id
        self.started_at = time.monotonic()
        self.deadline = self.started_at + float(budget or config.chat_turn_timeout)
        self.render_started_at: float | None = None
        self.turn_timing: dict[str, int] = {}
        self.timeout_scope = None
        self.planning_active = False
        self.authorized_media_tool = None
        self.transcript: list[dict] = []
        self.tool_round = 0
        self.tool_calls = 0
        self.rejected_tool_calls = 0
        self.no_new_evidence_calls = 0
        self._result_fingerprints: set[int] = set()
        self.cache: dict[str, str] = {}
        self._pending_reads: dict[str, asyncio.Task] = {}
        self.evidence: dict[str, dict] = {}
        self.sources: dict[str, dict] = {}
        self.search_retry_at: dict[str, float] = {}
        # Per-run opaque handles (including note tokens) never enter a checkpoint.
        self.community_refs: dict[str, tuple[str, dict]] = {}
        self.actions: dict[str, dict] = {}
        self.status = "running"
        self._read_slots = asyncio.Semaphore(max(1, config.agent_read_concurrency))
        self.memory_path = _runtime_path
        self.memory_generation = None
        self.requester_id = None
        self.final_answer = None
        self.model_path = None
        self.outcomes = {}
        self.tool_metrics = []
        self.step_metrics = []
        self._context_sections = {}
        self.user_question = ""
        self.identity_question = False
        self.identity_verdict = None
        self.response_mode = "factual"
        self.planning_result = ""
        self.should_reply = True
        self.requested_image_from: int | None = None
        self.reply_requirements = []
        self.reply_mode = ""
        self.reply_format = "text"
        self.reply_format_choice = None
        self.answer_draft = ""
        self.reply_policy = None
        self.revise_output = False  # The staged planner can revise delivery after a tool result.
        self.text_parts = None
        self.media_delivered = False
        self.render_media_intro = None
        self.delivered_intro: tuple[str, dict, float] | None = None
        self.context_run_ids = []
        self.working_context = ""
        self.context_questions: list[str] = []
        self.injected_memories = []
        self.shared_impressions = {}  # Recheck at delivery. Never checkpoint another group's handles.
        self.request_source_ids = []
        self.memory_correction_epoch = ""
        self.api_errors = []
        self.progress_callback = None
        self.progress_count = 0
        self.progress_last_at = time.monotonic()
        self.progress_messages = []

    async def start(self, messages):
        from .model_types import current_user_message
        from .tools import _poke_context

        context = _poke_context.get() or {}
        request = current_user_message(messages)
        self.injected_memories = [ref for m in messages for ref in (getattr(m, "memory_refs", None) or [])
                                  if ref.get("id", "") in m.content]
        self.requester_id = context.get("user_id") or (request.sender_id if request else None)
        if self.memory_path and self.session_id != "_unknown_":
            from .memory_index import connect, generation

            def load():
                with connect(self.memory_path) as db:
                    from .memory_changes import correction_epoch
                    # Read the generation and the original request IDs from one snapshot.
                    # A later message can repeat the same text or amend an image caption.
                    db.execute("BEGIN")
                    ids = list(dict.fromkeys(
                        i for i in context.get("history_request_ids", ()) if type(i) is int and i > 0
                    ))[:30]
                    if ids:
                        placeholders = ",".join("?" for _ in ids)
                        rows = db.execute(
                            f"SELECT id FROM messages_detail WHERE session_id=? AND role='user' "
                            f"AND is_thinking=0 AND id IN ({placeholders})",
                            (self.session_id, *ids),
                        )
                        live = {row[0] for row in rows}
                        ids = [i for i in ids if i in live]
                    return generation(db, self.session_id), correction_epoch(db, self.session_id), ids

            try:
                self.memory_generation, self.memory_correction_epoch, self.request_source_ids = await asyncio.to_thread(load)
            except Exception as error:  # noqa: BLE001 -- persistence failure must not lose the current user turn.
                general_logger.warning(f"[agent_start] memory unavailable: {type(error).__name__}")
        self.user_question = request.content if request else ""
        from .working_context import restore_context
        from sqlite3 import Error as SQLiteError

        try:
            await restore_context(self)
        except (SQLiteError, OSError, ValueError) as error:
            general_logger.warning(f"[working_context] restore unavailable: {type(error).__name__}")
        from .web_search import register_user_links

        supplied = [m for m in messages if m.role == "user" and not (
            m.is_reference or m.is_summary or m.is_thinking
        )]
        for message in supplied[-12:]:
            register_user_links(self, message.content if message.user_link_text is None else message.user_link_text)
        await self.checkpoint()

    async def validate_scope(self):
        if not self.memory_path or self.memory_generation is None:
            return
        from .conversation import TurnSuperseded
        from .memory_changes import correction_epoch, enrichment_hash, supported_sql, version
        from .memory_index import SOURCE_TABLES, connect, digest, generation

        def valid_message(db, mid, expected, injected=None):
            row = db.execute(
                "SELECT role, sender_id, timestamp, content, enrichment_hash, is_thinking FROM messages_detail "
                "WHERE id=? AND session_id=? AND COALESCE(is_thinking,0)=0", (mid, self.session_id),
            ).fetchone()
            if not row:
                return False
            if injected is not None and (
                row["role"] != "user" or row["sender_id"] != injected["sender_id"] or row["is_thinking"] != 0
            ):
                return False
            if not expected:
                return injected is None
            current = digest(row["content"])
            if current == expected:
                return True
            # Accept only the exact expansion of the original this turn saw.
            # Keep the observed hash intact for later reads and attribution.
            return row["role"] == "user" and row["enrichment_hash"] == enrichment_hash(
                expected, current, row["sender_id"], row["timestamp"]
            )

        def valid():
            with connect(self.memory_path) as db:
                db.execute("BEGIN")
                if correction_epoch(db, self.session_id) != self.memory_correction_epoch:
                    return False
                if generation(db, self.session_id) != self.memory_generation:
                    return False
                for mid, expected in self.shared_impressions.items():
                    row = db.execute(
                        f"SELECT * FROM impressions WHERE id=? AND scope='public' AND {supported_sql('impressions')}",
                        (mid,),
                    ).fetchone()
                    if not row or version(row) != expected:
                        return False
                for item in self.injected_memories:
                    if item.get("invalidated_by"):
                        continue
                    _, gen, kind, mid = item["id"].split(":")
                    if int(gen) != self.memory_generation:
                        return False
                    if kind == "messages":
                        if not valid_message(db, int(mid), item["content_hash"], item):
                            return False
                        continue
                    if kind not in SOURCE_TABLES:
                        return False
                    row = db.execute(
                        f"SELECT * FROM {SOURCE_TABLES[kind]} WHERE id=? AND session_id=? AND {supported_sql(kind)}",
                        (int(mid), self.session_id),
                    ).fetchone()
                    if not row or version(row) != item["version"]:
                        return False
                # Windows are keyed by projection ID, not by the originals they cover.
                # Keep each observed version even when different reads overlap.
                refs = {
                    (ref, item.get("content_hash") if ref == key else item.get("source_hashes", {}).get(ref))
                    for key, item in self.evidence.items()
                    for ref in item.get("source_ids") or [key] if ref.startswith("h:")
                }
                for ref, expected in refs:
                    parts = ref.split(":")
                    if (len(parts) != 4 or parts[1] != str(self.memory_generation)
                            or parts[2] not in SOURCE_TABLES or not parts[3].isdigit()):
                        return False
                    kind = parts[2]
                    if kind == "messages":
                        if not valid_message(db, int(parts[3]), expected):
                            return False
                        continue
                    row = db.execute(
                        f"SELECT content FROM {SOURCE_TABLES[kind]} WHERE id=? AND session_id=? AND {supported_sql(kind)}",
                        (int(parts[3]), self.session_id),
                    ).fetchone()
                    if not row or (expected and digest(row[0]) != expected):
                        return False
                return True

        if not await asyncio.to_thread(valid):
            raise TurnSuperseded()

    async def checkpoint(self, *, strict=False):
        if not self.memory_path or self.memory_generation is None:
            if strict and self.memory_path:
                raise DeliveryUncertain("无法确认持久化会话状态，本次动作未执行")
            return
        from .memory_index import connect, encode, generation

        state = {
            "requester_id": self.requester_id,
            "transcript": self.transcript,
            "evidence": self.evidence,
            "sources": {key: {k: v for k, v in source.items() if k != "body"} for key, source in self.sources.items()},
            "actions": self.actions,
            "tool_calls": self.tool_calls,
            "tool_metrics": self.tool_metrics,
            "rejected_tool_calls": self.rejected_tool_calls,
            "tool_round": self.tool_round,
            "remaining": self.remaining(),
            "step_metrics": self.step_metrics,
            "turn_timing": self.turn_timing,
            "user_question": self.user_question,
            "identity_question": self.identity_question,
            "identity_verdict": self.identity_verdict,
            "response_mode": self.response_mode,
            "planning_result": self.planning_result,
            "should_reply": self.should_reply,
            "request_source_ids": self.request_source_ids,
            "reply_requirements": self.reply_requirements,
            "reply_mode": self.reply_mode,
            "reply_format": getattr(self.reply_policy, "reply_format", "text"),
            "reply_format_choice": self.reply_format_choice,
            "answer_draft": self.answer_draft,
            "context_run_ids": self.context_run_ids,
            "injected_memories": self.injected_memories,
            "memory_correction_epoch": self.memory_correction_epoch,
            "api_errors": self.api_errors,
            "progress_messages": self.progress_messages,
            "progress_count": self.progress_count,
            "final_answer": self.final_answer,
        }
        payload = encode(state)

        def save():
            with connect(self.memory_path, operation="agent.checkpoint") as db:
                db.execute("BEGIN IMMEDIATE")
                if generation(db, self.session_id) != self.memory_generation:
                    return False
                db.execute(
                    """INSERT INTO agent_runs VALUES(?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET
                    status=excluded.status,state_json=excluded.state_json,updated_at=excluded.updated_at""",
                    (self.id, self.session_id, self.memory_generation, self.status, payload, time.time()),
                )
                return True

        try:
            import sqlite3
            for attempt in range(3):
                try:
                    saved = await asyncio.to_thread(save)
                    break
                except sqlite3.OperationalError as error:
                    if "database is locked" not in str(error).lower() or attempt == 2:
                        raise
                    await asyncio.sleep(0.2 * (attempt + 1))
            if not saved:
                from .conversation import TurnSuperseded

                raise TurnSuperseded()
        except Exception as error:
            from .diagnostics import error_summary
            general_logger.warning(f"[agent_checkpoint] run={self.id} error={error_summary(error)}")
            if strict:
                raise DeliveryUncertain("无法持久化发送状态，本次动作未执行") from error

    async def finish(self, status, answer=None):
        from .conversation import current_queue_ms
        end = time.monotonic()
        render = self.render_started_at or end
        self.turn_timing = {
            "queue_ms": current_queue_ms(),
            "plan_ms": round((render - self.started_at) * 1000),
            "render_ms": round((end - render) * 1000),
        }
        self.status = status
        if answer is not None:
            intro = self.delivered_intro if self.media_delivered and not answer else None
            if intro:
                answer = intro[0]
            cutoff = time.time() - config.agent_context_ttl_seconds

            def attributable(key, item):
                if item.get("read_state") not in READ_STATES:
                    return False
                # A previous page may be cited again without being fetched again.
                if key.startswith("w:") and "context_origin_at" in item:
                    refs = item.get("source_ids") or [key]
                    return item["context_origin_at"] >= cutoff and all(
                        self.sources.get(ref, {}).get("created_at", 0) >= cutoff for ref in refs
                    )
                return True

            # Providers often list a clean URL as a browsed snippet and cite
            # the same page with tracking. Only the actual citation competes.
            eligible = {
                ref: self.sources.get(ref, {}).get("url") or value.get("url")
                for key, value in self.evidence.items() if attributable(key, value)
                for ref in (value.get("source_ids", [key]) if value.get("read_state") == "native_search" else [key])
            }
            cited_tokens = citation_tokens(str(answer), eligible)
            verdict = self.identity_verdict or {}
            if verdict.get("status") == "verified":
                cited_tokens.update(verdict["evidence_ids"])
            self.final_answer = {
                "answer": str(answer),
                **({"delivered_at": intro[2]} if intro else {}),
                "model_path": self.model_path,
                "evidence_ids": [ref for ref in eligible if ref in cited_tokens],
                "read_evidence_ids": [
                    key for key, value in self.evidence.items()
                    if value.get("read_state") in READ_STATES
                    and not (key.startswith("w:") and "context_origin_at" in value)
                ],
                "tool_limitations": [
                    value for value in self.outcomes.values() if value.get("status") in {"partial", "unavailable"}
                ],
            }
        await self.checkpoint()

    async def deliver(self, text, send):
        await self.validate_scope()
        key = "reply:" + hashlib.sha256(text.encode()).hexdigest()
        prior = self.actions.get(key)
        if prior:
            if prior["status"] == "sent":
                return prior.get("receipt")
            raise DeliveryUncertain("已有发送尝试，不能自动重复发送")
        # Checkpoint JSON sorts hash keys. Keep the explanation before the attached body on recall.
        self.actions[key] = {"status": "started", "text": text, "order": len(self.actions)}
        await self.checkpoint(strict=True)
        # Persistence yields to mute/reset commands. Check the live turn again
        # immediately before the transport call, after all awaited preparation.
        from .conversation import ensure_send_allowed

        ensure_send_allowed(int(self.session_id[6:]) if self.session_id.startswith("group_") else None)
        try:
            receipt = await send()
        except BaseException as error:
            rejected = isinstance(error, Exception) and is_definite_send_failure(error)
            self.actions[key]["status"] = "failed" if rejected else "unknown"
            await self.checkpoint()
            if isinstance(error, asyncio.CancelledError):
                raise
            if rejected:
                raise RuntimeError("QQ 拒绝了本次发送") from error
            raise DeliveryUncertain("发送结果未知，已保留记录且不自动重发") from error
        if not has_message_receipt(receipt):
            self.actions[key]["status"] = "unknown"
            await self.checkpoint()
            raise DeliveryUncertain("QQ 未返回消息编号，投递结果未知")
        self.actions[key].update(status="sent", receipt=receipt)
        if self.final_answer and self.model_path:
            # A progress receipt before finish() is not delivery of the final response.
            self.final_answer.setdefault("delivered_at", time.time())
        await self.checkpoint()
        return receipt

    def remaining(self) -> float:
        return max(0.0, self.deadline - time.monotonic())

    def render_reserve(self) -> float:
        reserve = min(20.0, (self.deadline - self.started_at) / 8)
        if (getattr(self.reply_policy, "detailed", False)
                or getattr(self.reply_policy, "requested_format", None) in ("forward", "markdown_card")):
            reserve *= 2
        return reserve

    def research_reserve(self) -> float:
        # A last search still needs a planner handoff before Chat can render.
        return self.render_reserve() + min(config.agent_search_step_timeout, (self.deadline - self.started_at) / 5)

    def planning_remaining(self) -> float:
        return max(0.0, self.remaining() - self.render_reserve())

    async def step(self, backend, client, kwargs):
        from .conversation import ensure_send_allowed
        from .progress import progress_ready

        group_id = int(self.session_id[6:]) if self.session_id.startswith("group_") else None
        ensure_send_allowed(group_id)
        await self.validate_scope()
        closing_research = self.planning_active and self.remaining() <= self.research_reserve()
        if kwargs.get("tools"):
            # Each step starts from the full catalog. Follow-up tools appear
            # once their inputs exist, without guessing intent from the query.
            unavailable = set()
            if closing_research:
                unavailable.update(READ_TOOLS | {"report_progress"})
            if not self.community_refs:
                unavailable.add("read_community")
            if not progress_ready(self):
                unavailable.add("report_progress")
            kwargs["tools"] = [t for t in kwargs["tools"]
                               if t["function"]["name"] not in unavailable]
            if not kwargs["tools"]:
                kwargs.pop("tools", None)
                kwargs.pop("tool_choice", None)
        if self.remaining() < 15 or self.tool_calls >= config.agent_max_tool_calls:
            kwargs.pop("tools", None)
            kwargs.pop("tool_choice", None)
        search_active = (self.planning_active or not self.revise_output) and any(
            m.get("role") == "tool" and m.get("name") in READ_TOOLS for m in self.transcript
        )
        model_remaining = self.planning_remaining() if self.planning_active else self.remaining()
        if model_remaining <= 0:
            raise asyncio.TimeoutError("planner budget exhausted; reserved time belongs to the final reply")
        timeout = min(config.llm_request_timeout, float(kwargs.get("timeout", config.llm_request_timeout)), model_remaining)
        if search_active:
            timeout = min(timeout, max(0.1, config.agent_search_step_timeout))
        kwargs = {**kwargs, "timeout": max(0.1, timeout)}
        messages = list(kwargs["messages"])
        if closing_research:
            messages.append({"role": "user", "content": (
                "本轮检索预算已结束，不再开启检索或发进展。现在用已获得的结果完成规划并交回答复；"
                "先交接能回答的发现和来源。缺口会改变答案时，用一句话指出具体缺什么。"
            )})
        if self.api_errors:
            messages.append({"role": "user", "content": "本轮 API 故障记录，仅作执行状态，不是事实证据。"
                             "区分请求失败与没有搜索结果；替代路径成功后不必向用户罗列故障。\n"
                             + json.dumps(self.api_errors[-4:], ensure_ascii=False)})
        if search_active and not closing_research:
            from .research_context import research_hint
            messages.append({"role": "user", "content": research_hint(self, kwargs.get("tools") or [])})
        if self.transcript:
            from .research_context import bound_research
            bound_research(messages, self.evidence, measure=lambda batch: sum(_context_chars(batch, {}, None).values()),
                           budget=CONTEXT_MAX_CHARS)
        kwargs["messages"] = messages
        await self.checkpoint()
        # Snapshot protects observations/tests from subsequent list mutation.
        started = time.monotonic()
        status = "ok"
        response = None
        try:
            from .network_retry import StepTimeout, request_with_retry
            remaining = self.planning_remaining if self.planning_active else self.remaining

            async def call_once():
                budget = max(0.01, min(timeout, remaining()))
                try:
                    return await asyncio.wait_for(
                        backend._create_completion(client, deepcopy(kwargs)), timeout=budget
                    )
                except StepTimeout:
                    raise
                except asyncio.TimeoutError as error:
                    # A locally enforced step deadline: the request was already
                    # submitted, so replaying it only burns the turn budget.
                    raise StepTimeout(f"step budget exhausted after {budget:g}s") from error

            response = await request_with_retry(call_once, operation=backend.model_name, remaining=remaining)
            return response
        except BaseException as error:
            status = type(error).__name__
            if isinstance(error, Exception):
                from .diagnostics import api_failure
                self.api_errors = (self.api_errors + [api_failure(error, operation=backend.model_name)])[-8:]
            raise
        finally:
            caller, call = current_model_call.get()
            call_id = getattr(call, "call_id", None)
            metric = {"model": backend.model_name, "round": self.tool_round, "caller": caller, "call_id": call_id,
                      "elapsed_ms": round((time.monotonic() - started) * 1000), "status": status,
                      **_step_tokens(response),
                      "context_chars": _context_chars(messages, self._context_sections, kwargs.get("tools"))}
            if getattr(call, "steps", None) is not None:
                call.steps.append(metric)
            self.step_metrics = (self.step_metrics + [metric])[-32:]
            general_logger.info(f"[agent_step] run={self.id} " + json.dumps(metric, ensure_ascii=False))

    async def execute(self, name, raw_args, execute_tool):
        from .community import search_target
        from .tools import MediaValidationFailure

        await self.validate_scope()
        if name in MEDIA_TOOLS and name != self.authorized_media_tool:
            self.rejected_tool_calls += 1
            return json.dumps({"status": "unavailable", "error": {
                "code": "media_not_authorized", "retryable": False,
                "message": "本轮回复计划未请求该媒体操作，请继续完成原问题。",
            }}, ensure_ascii=False)
        if self.tool_calls >= config.agent_max_tool_calls:
            self.rejected_tool_calls += 1
            return json.dumps({"status": "unavailable", "error": {"code": "tool_budget_exhausted", "retryable": False}})
        if name in READ_TOOLS and self.planning_active and self.remaining() <= self.research_reserve():
            self.rejected_tool_calls += 1
            return json.dumps({"status": "unavailable", "error": {
                "code": "research_budget_exhausted", "retryable": False,
                "message": "请用已有结果完成答复，保留尚未确认的部分，不再开启检索。",
            }}, ensure_ascii=False)
        self.tool_calls += 1
        call_number = self.tool_calls
        try:
            if len(raw_args) > 20000:
                raise ValueError("arguments_too_large")
            args = json.loads(raw_args)
            if not isinstance(args, dict):
                raise TypeError("arguments_must_be_object")
        except (ValueError, TypeError) as error:
            result = json.dumps(
                {"status": "invalid_arguments", "error": {"code": str(error), "retryable": False}}, ensure_ascii=False
            )
            return MediaValidationFailure(result) if name in MEDIA_TOOLS else result
        name, args = search_target(name, args)
        key = hashlib.sha256(json.dumps([name, args], ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        if name == "report_progress":
            from .progress import report_progress
            from .conversation import activity_scope
            if set(args) - {"summary", "source_ids"}:
                return json.dumps({"status": "invalid_arguments"})
            with activity_scope(name, kind="capability", run_id=self.id, session_id=self.session_id):
                return await report_progress(self, **args)
        if name in MEMORY_READ_TOOLS and self.memory_path:
            from .memory_index import connect

            def version():
                with connect(self.memory_path) as db:
                    return [
                        tuple(row)
                        for row in db.execute(
                            "SELECT key,value FROM kv_meta WHERE key IN (?, 'memory_active_embedding','memory_active_chunk') ORDER BY key",
                            ("memory_revision:" + self.session_id,),
                        )
                    ]

            key += hashlib.sha256(json.dumps(await asyncio.to_thread(version)).encode()).hexdigest()
        if name not in READ_TOOLS:
            return await self._execute_once(name, args, key, call_number, execute_tool)
        if key in self.cache:
            self.no_new_evidence_calls += 1
            return self.cache[key]
        if key in self._pending_reads:
            # Joining a read never transfers ownership of its cancellation.
            return await asyncio.shield(self._pending_reads[key])
        task = asyncio.create_task(self._execute_once(name, args, key, call_number, execute_tool))
        self._pending_reads[key] = task
        try:
            return await task
        finally:
            self._pending_reads.pop(key, None)

    async def _execute_once(self, name, args, key, call_number, execute_tool):
        from .tools import MediaValidationFailure

        if name in MEDIA_TOOLS and self.remaining() > 0:
            # Only planned media may extend the turn. Repeated calls do not
            # reset its start or grant more time to ordinary research.
            self.deadline = max(self.deadline, self.started_at + float(config.chat_media_turn_timeout))
            if self.timeout_scope is not None:
                self.timeout_scope.reschedule(asyncio.get_running_loop().time() + self.remaining())
        if name not in READ_TOOLS:
            prior = self.actions.get(key)
            if prior:
                return prior.get("result") or "已有执行尝试，状态未知；不得自动重复执行。"
            self.actions[key] = {"name": name, "status": "started"}
            await self.checkpoint(strict=True)
        started = time.monotonic()
        timings = {}
        try:
            policy = CAPABILITIES[name].execution if name in CAPABILITIES else ExecutionPolicy(name)
            reserve = self.research_reserve() if self.planning_active and name in READ_TOOLS else (1 if name in READ_TOOLS else 0)
            remaining = max(0.01, self.remaining() - reserve)
            limit = min(policy.timeout(), remaining) if policy.timeout else remaining
            async with execution_scope(policy, session_id=self.session_id, run_id=self.id,
                                       timeout=limit, slots=self._read_slots if name in READ_TOOLS else None,
                                       turn_deadline=asyncio.get_running_loop().time() + remaining,
                                       timings=timings if name in READ_TOOLS else None):
                if name in READ_TOOLS:
                    result = await execute_tool(name, args)
                else:
                    token = _current_action.set(key)
                    try:
                        result = await execute_tool(name, args)
                    finally:
                        _current_action.reset(token)
        except asyncio.TimeoutError:
            if name not in READ_TOOLS:
                action = self.actions[key]
                if action["status"] == "sent":
                    return json.dumps({"delivery_status": "sent", "receipt": action.get("receipt")})
                action["status"] = "unknown"
                await self.checkpoint()
            result = json.dumps({"status": "unavailable", "error": {"code": "tool_timeout", "retryable": name in READ_TOOLS}})
            if name not in READ_TOOLS:
                return result
        except BaseException:
            if name not in READ_TOOLS:
                if self.actions[key]["status"] != "sent":
                    self.actions[key]["status"] = "unknown"
                await self.checkpoint()
            raise
        if name in READ_TOOLS:
            timings["elapsed_ms"] = round((time.monotonic() - started) * 1000)
            try:
                data = json.loads(str(result))
            except (TypeError, ValueError):
                data = {}
            # Extension results may be plain text, including a number, null or a JSON array.
            if not isinstance(data, dict):
                data = {}
            # Tool diagnostics are replayed to other models and stored in the run.
            # Redact these fields before any copies, preserving successful results.
            for field in ("error", "backend_errors", "warnings"):
                if data.get(field):
                    data[field] = redact_fields(data[field])
            self.outcomes[key] = {
                "tool": name,
                "status": data.get("status"),
                "warnings": data.get("warnings", []),
                "error": data.get("error"),
            }
            if isinstance(data.get("error"), dict):
                # Preserve the sanitized records, never arbitrary tool payloads.
                detail = data["error"]
                timings["error_code"] = detail.get("code")
                if detail.get("observed_at") and detail.get("operation"):
                    self.api_errors = (self.api_errors + [detail])[-8:]
            if name == "search_web":
                timings["platform"] = "web"
            elif name == "search_community" and args.get("platform") in ("zhihu", "xhs"):
                timings["platform"] = args["platform"]
            elif name == "read_community" and isinstance(args.get("source_id"), str):
                ref = self.community_refs.get(args["source_id"])
                if ref:
                    timings["platform"] = ref[0]
            added = bool(name == "inspect_memory" and (
                data.get("request_interactions") or (data.get("research") or {}).get("sources")
            ))
            for item in data["items"] if isinstance(data.get("items"), list) else ():
                if isinstance(item, dict) and item.get("id"):
                    prior = self.evidence.get(item["id"])
                    added |= not prior or (
                        item.get("read_state") == "original" and prior.get("read_state") != "original"
                    ) or bool(item.get("comments") and not prior.get("comments"))
                    if prior and prior.get("read_state") in READ_STATES:
                        if item.get("read_state") == "search_snippet":
                            continue
                        if prior.get("comments") and item.get("provenance") == "xhs" and not item.get("comments"):
                            continue
                        if item.get("read_state") == "community_summary" and (
                            prior["read_state"] != "community_summary"
                            or len(prior["excerpt"]) >= len(item["excerpt"])
                        ):
                            continue
                    self.evidence[item["id"]] = item
            summary = data.get("search_summary")
            if name == "search_web" and isinstance(summary, dict) and isinstance(summary.get("content"), str):
                refs = [ref for ref in summary.get("related_source_ids", []) if ref in self.sources]
                if refs and summary["content"].strip():
                    # Multiple searches may share any or all of their URLs.
                    # The answer belongs to the call, never to one of those pages.
                    answer_id = "w:answer:" + uuid.uuid4().hex[:20]
                    summary["id"] = answer_id
                    self.evidence[answer_id] = {
                        "id": answer_id, "kind": "web",
                        "excerpt": summary["content"], "read_state": "native_search",
                        "provenance": "native_search_answer", "source_ids": refs,
                        "query": summary.get("query", ""), "searched_at": summary.get("searched_at"),
                        "truncated": bool(summary.get("truncated")),
                    }
                    added = True
            if isinstance(data.get("items"), list):
                from .research_context import model_result
                result = model_result(data)
            elif data.get("error") or data.get("backend_errors") or data.get("warnings"):
                result = json.dumps(data, ensure_ascii=False)
            if data.get("status") not in {"unavailable", "invalid_arguments"}:
                self.cache[key] = str(result)
            # SQL projections of previously read originals are not new sources.
            # Statistics without verified items contribute once per distinct result.
            if not data.get("items") and (data.get("rows") or data.get("aggregation")):
                projection = data.get("rows") or data["aggregation"]
                fingerprint = hash(json.dumps(projection, sort_keys=True, ensure_ascii=False))
                added |= fingerprint not in self._result_fingerprints
                self._result_fingerprints.add(fingerprint)
            timings["new_evidence"] = added
            self.tool_metrics.append({"call": call_number, "tool": name, "status": data.get("status"), **timings})
            self.no_new_evidence_calls = 0 if added else self.no_new_evidence_calls + 1
        else:
            if isinstance(result, MediaValidationFailure):
                self.actions.pop(key, None)
            else:
                value = str(result)
                try:
                    payload = json.loads(value)
                except ValueError:
                    payload = {}
                if not isinstance(payload, dict):
                    payload = {}
                delivery = getattr(result, "delivery_status", None) or payload.get("delivery_status")
                recorded = self.actions[key]["status"]
                if delivery == "unconfirmed" or recorded == "unknown":
                    status = "unknown"
                elif delivery in {"confirmed", "sent"} or recorded == "sent":
                    status = "sent"
                elif name == "revise_memory" and payload.get("status") in {"preview", "applied", "undone"}:
                    status = "completed"
                else:
                    status = "failed"
                self.actions[key].update(status=status, result=value)
            await self.checkpoint()
        return result

    async def run(
        self, backend, messages, extra_body=None, tools_enabled=False, required_tool=None, media_followup=True
    ):
        previous = self.planning_active
        previous_media_tool = self.authorized_media_tool
        self.planning_active = tools_enabled
        self.authorized_media_tool = required_tool if tools_enabled and required_tool in MEDIA_TOOLS else None
        try:
            return await self._run(backend, messages, extra_body, tools_enabled, required_tool, media_followup)
        finally:
            self.planning_active = previous
            self.authorized_media_tool = previous_media_tool

    async def _run(
        self, backend, messages, extra_body=None, tools_enabled=False, required_tool=None, media_followup=True
    ):
        from .model_types import ChatResponse, MediaFailureResponse, _add_usage, _extract_openai_usage
        from .model_adapters import _strip_fake_tool_calls
        from .tools import (MediaValidationFailure, MediaExecutionFailure,
                            execute_tool, image_was_sent_this_round, voice_was_sent_this_round)

        client, kwargs, formatted, supports_tools, selected_tools = backend.prepare_request(
            messages, extra_body, tools_enabled, required_tool,
            None if self.revise_output and required_tool else media_followup,
        )
        tool_choice = kwargs.get("tool_choice")
        provider = getattr(backend, "_provider", None)
        disable_parallel_tool_use = (
            tool_choice.get("disable_parallel_tool_use")
            if provider == "anthropic" and isinstance(tool_choice, dict)
            and isinstance(tool_choice.get("disable_parallel_tool_use"), bool)
            else None
        )
        # Preserve labels across context trimming without adding fields to the wire format.
        self._context_sections = {
            id(wire): (message.context_section or message.role, len(message.content or ""))
            for message, wire in zip(messages, formatted)
        }
        # Provider fallback within planning still needs the paired tool calls.
        # The separate chat stage receives their outcome in the handoff.
        if tools_enabled or not self.revise_output:
            formatted.extend(self.transcript)
        kwargs["messages"] = formatted
        log = general_logger.bind(category="llm")
        accumulated_usage: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        try:
            max_tool_rounds = max(1, int(config.llm_max_tool_rounds))
        except (TypeError, ValueError):
            max_tool_rounds = 3
        media_sent_during_call = False
        required_tool_attempted = False
        required_tool_forced = False
        suspended_output_config = None
        media_attempted_during_call = False
        identity_evidence = None
        identity_observation = ""
        media_failure_reply = (
            "语音生成或发送失败，请稍后再试。" if required_tool == "send_voice" else "图片生成或发送失败，请稍后再试。"
        )

        def force_required_tool():
            nonlocal required_tool_forced, suspended_output_config
            # Anthropic needs separate requests for a named tool and structured text.
            if provider == "anthropic":
                suspended_output_config = kwargs.pop("output_config", None)
            kwargs["tool_choice"] = {"type": "function", "function": {"name": required_tool}}
            required_tool_forced = True

        try:
            response = await self.step(backend, client, kwargs)
            accumulated_usage = _add_usage(accumulated_usage, _extract_openai_usage(response))
            tool_round = self.tool_round
            while True:
                choices = getattr(response, "choices", None) or []
                if not choices:
                    raise RuntimeError("上游返回空 choices（可能被安全过滤或服务异常）")
                message = choices[0].message
                if message is None:
                    finish_reason = getattr(choices[0], "finish_reason", None)
                    raise RuntimeError(f"上游返回空 message（finish_reason={finish_reason!r}，常见于安全过滤命中）")
                finish_reason = getattr(choices[0], "finish_reason", None)
                if finish_reason in {"length", "content_filter"}:
                    raise RuntimeError(f"模型输出未完整结束（finish_reason={finish_reason}），不能发送残缺正文或执行残缺工具")
                tool_calls = list(getattr(message, "tool_calls", None) or [])
                has_real_tool_calls = bool(tool_calls)
                log.debug(
                    f"[adapter] spec={backend.model_name} model_id={backend.model_id} "
                    f"supports_tools={supports_tools} returned_tool_calls={has_real_tool_calls} "
                    f"tool_round={tool_round}/{max_tool_rounds} "
                    f"content_len={len(getattr(message, 'content', None) or '')}"
                )

                if not has_real_tool_calls:
                    if required_tool and not required_tool_attempted:
                        if required_tool_forced or tool_round >= max_tool_rounds:
                            raise RuntimeError(f"模型未按要求调用 required_tool={required_tool}")
                        # 允许模型先自主 recall/search；只有它准备直接结束时，
                        # 才用 named tool_choice 保证 Planner 的媒体意图被执行。
                        kwargs["messages"] = formatted
                        kwargs["tools"] = selected_tools
                        force_required_tool()
                        log.debug(f"[adapter] 模型准备结束但尚未执行必需工具，强制调用 {required_tool}")
                        response = await self.step(backend, client, kwargs)
                        accumulated_usage = _add_usage(
                            accumulated_usage,
                            _extract_openai_usage(response),
                        )
                        continue
                    if tools_enabled and self.session_id.startswith("group_") and not media_attempted_during_call:
                        from .conversation_style import unpack_plan
                        from .identity_guard import review_sources, verify_identity

                        proposed = unpack_plan(message.content or "")
                        silent = (proposed and not proposed["should_reply"]
                                  and getattr(self.reply_policy, "optional_participation", False))
                        if proposed and not silent and (self.identity_question or (proposed["verify_group_identity"] and proposed["response_mode"] != "social")):
                            self.identity_question = True
                            refs = review_sources(self.evidence, proposed["content"])
                            if identity_evidence != frozenset(refs):
                                identity_observation, usage = await verify_identity(self, proposed["content"], backend, client, kwargs, refs=refs)
                                accumulated_usage = _add_usage(accumulated_usage, usage)
                                identity_evidence = frozenset(refs)
                                if ((self.identity_verdict or {}).get("status") == "insufficient"
                                        and kwargs.get("tools") and tool_round < max_tool_rounds):
                                    formatted.append({"role": "assistant", "content": message.content})
                                    formatted.append({"role": "user", "content": identity_observation +
                                                      "。沿已有候选查找能说明对应关系的原话；没有新线索时交接现有依据与疑点。"})
                                    response = await self.step(backend, client, kwargs)
                                    accumulated_usage = _add_usage(accumulated_usage, _extract_openai_usage(response))
                                    continue
                    break
                if not supports_tools:
                    log.warning(f"[adapter] 忽略 {backend.model_name} 在未授权情况下返回的 tool_calls")
                    break
                if not kwargs.get("tools"):
                    # A provider may ignore the tool-free final request. Never
                    # execute another side effect after media has completed.
                    log.warning("[adapter] 忽略无工具收尾请求中返回的 tool_calls")
                    if media_sent_during_call:
                        return ChatResponse("", usage=accumulated_usage)
                    break
                if tool_round >= max_tool_rounds:
                    log.warning(
                        f"[adapter] spec={backend.model_name} 达到工具轮次上限 {max_tool_rounds}，忽略额外 tool_calls"
                    )
                    break

                tool_round += 1
                self.tool_round = tool_round
                _, candidate = current_model_call.get()
                if getattr(candidate, "tool_rounds", None) is not None:
                    candidate.tool_rounds += 1
                tool_names = [str(call.function.name) for call in tool_calls]
                current_tool_names = {item["function"]["name"] for item in kwargs["tools"]}
                unexpected_tool_names = [name for name in tool_names if name not in current_tool_names
                                         or (name in MEDIA_TOOLS and name != self.authorized_media_tool)]
                if unexpected_tool_names:
                    raise RuntimeError(
                        f"模型返回了本轮未授权的工具 {unexpected_tool_names}；允许的工具为 {sorted(current_tool_names)}"
                    )
                if required_tool_forced and required_tool not in tool_names:
                    raise RuntimeError(f"模型忽略指定 required_tool，返回 {tool_names}，期望 {required_tool}")
                if backend._provider in {"nvidia", "anthropic"}:
                    kwargs["tool_choice"] = (
                        {"type": "auto", "disable_parallel_tool_use": disable_parallel_tool_use}
                        if backend._provider == "anthropic" and disable_parallel_tool_use is not None
                        else "auto"
                    )
                else:
                    kwargs.pop("tool_choice", None)
                if suspended_output_config is not None:
                    kwargs["output_config"] = suspended_output_config
                    suspended_output_config = None
                assistant_call = (
                    message.model_dump(exclude_none=True) if hasattr(message, "model_dump") else dict(message)
                )
                if getattr(response, "responses_items", None):
                    # Only the current adapter's local list carries this stateless replay.
                    assistant_call["_responses_items"] = response.responses_items
                formatted.append(assistant_call)
                # Provider reasoning is transient request state. Persist the
                # observable calls/content, not the provider's reasoning text.
                self.transcript.append(
                    {key: value for key, value in assistant_call.items() if key in {"role", "content", "tool_calls"}}
                )
                reads_before_media = bool(READ_TOOLS.intersection(tool_names) and MEDIA_TOOLS.intersection(tool_names))
                media_attempted = False
                media_sent_this_round = False
                preflight_failure = False

                # A progress send stays ordered. It must not make the independent
                # reads that follow it run serially, or share a batch with a send.
                parallel_results = {}
                for call_index, tool_call in enumerate(tool_calls):
                    func_name = tool_call.function.name
                    raw_args = tool_call.function.arguments
                    if func_name in READ_TOOLS and call_index not in parallel_results:
                        end = call_index + 1
                        while end < len(tool_calls) and tool_names[end] in READ_TOOLS:
                            end += 1
                        if end > call_index + 1:
                            results = await asyncio.gather(*(
                                self.execute(call.function.name, call.function.arguments, execute_tool)
                                for call in tool_calls[call_index:end]
                            ))
                            parallel_results.update(enumerate(results, start=call_index))
                    log.info(f"[tool_call] round={tool_round}/{max_tool_rounds} {func_name} args={redact(raw_args)[:200]}")
                    is_media = func_name in MEDIA_TOOLS
                    if is_media and media_attempted:
                        tool_result = "本轮已有媒体调用，其余媒体调用已跳过；不得重复生成或发送。"
                    elif reads_before_media and is_media:
                        tool_result = (
                            "本轮媒体调用已暂缓：请先读取同批查询的结果，再根据结果重新调用媒体工具。"
                        )
                    else:
                        if is_media:
                            media_attempted_during_call = True
                            media_failure_reply = (
                                "语音生成或发送失败，请稍后再试。" if func_name == "send_voice"
                                else "图片生成或发送失败，请稍后再试。"
                            )
                        tool_result = (
                            parallel_results[call_index]
                            if call_index in parallel_results
                            else await self.execute(func_name, raw_args, execute_tool)
                        )
                        if is_media:
                            media_attempted = True
                            if isinstance(tool_result, MediaExecutionFailure):
                                media_failure_reply = tool_result
                            elif isinstance(tool_result, MediaValidationFailure):
                                preflight_failure = True
                                media_failure_reply = str(tool_result)
                            if func_name == required_tool:
                                required_tool_attempted = True

                    max_tool_chars = TOOL_RESULT_LOG_MAX_CHARS
                    tool_result_text = redact(tool_result)
                    tool_result_truncated = False
                    if max_tool_chars > 0 and len(tool_result_text) > max_tool_chars:
                        tool_result_text = (
                            tool_result_text[:max_tool_chars]
                            + f"\n...<工具结果日志截断，原始长度 {len(str(tool_result))} 字，已保留前 {max_tool_chars} 字>"
                        )
                        tool_result_truncated = True
                    tool_result_block = "\n".join(f"  {line}" for line in tool_result_text.splitlines()) or "  <empty>"
                    log.info(
                        f"[tool_result] round={tool_round}/{max_tool_rounds} "
                        f"{func_name} len={len(str(tool_result))} "
                        f"truncated={tool_result_truncated}\n{tool_result_block}"
                    )

                    observation = {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "name": func_name,
                        "content": str(tool_result),
                    }
                    if isinstance(tool_result, (MediaValidationFailure, MediaExecutionFailure)):
                        observation["_is_error"] = True
                    else:
                        try:
                            tool_payload = json.loads(str(tool_result))
                        except (TypeError, ValueError):
                            tool_payload = None
                        if isinstance(tool_payload, dict) and tool_payload.get("status") in {
                            "invalid_arguments", "unavailable", "error", "failed", "failure",
                        }:
                            observation["_is_error"] = True
                    formatted.append(observation)
                    self.transcript.append(observation)

                    media_sent_this_round = self.media_delivered or image_was_sent_this_round() or voice_was_sent_this_round()
                    media_sent_during_call = media_sent_during_call or media_sent_this_round
                    self.media_delivered |= media_sent_this_round

                kwargs["messages"] = formatted
                if preflight_failure and tool_round >= max_tool_rounds:
                    return MediaFailureResponse(media_failure_reply, usage=accumulated_usage)
                if media_attempted and not preflight_failure:
                    kwargs.pop("tools", None)
                    kwargs.pop("tool_choice", None)
                    if not media_sent_during_call:
                        # Do not ask the model to invent a failure explanation,
                        # or fall back and risk a second billable generation.
                        return MediaFailureResponse(media_failure_reply, usage=accumulated_usage)
                    if media_sent_this_round and (self.render_media_intro is not None or
                                                  not (self.revise_output or media_followup)):
                        # No text part follows the media: the side effect itself
                        # completes the reply. Avoid another model request.
                        log.debug(f"[adapter] 媒体已发送，输出计划中无后续 text，结束 round={tool_round}")
                        return ChatResponse("", usage=accumulated_usage)

                    # One tool-free pass can refine the response after delivery.
                    log.debug(
                        f"[adapter] 媒体工具已执行，发起最终无工具回复 "
                        f"round={tool_round} sent={media_sent_this_round} "
                        f"followup={media_followup}"
                    )
                elif tool_round >= max_tool_rounds:
                    if required_tool and not required_tool_attempted:
                        raise RuntimeError(f"达到工具轮次上限前未执行 required_tool={required_tool}")
                    kwargs.pop("tools", None)
                    kwargs.pop("tool_choice", None)
                    log.debug(f"[adapter] 工具轮次已达上限，发起最终无工具请求 round={tool_round}")
                else:
                    kwargs["tools"] = selected_tools
                    if required_tool and not required_tool_attempted and tool_round >= max_tool_rounds - 1:
                        force_required_tool()
                    else:
                        if backend._provider in {"nvidia", "anthropic"}:
                            kwargs["tool_choice"] = (
                                {"type": "auto", "disable_parallel_tool_use": disable_parallel_tool_use}
                                if backend._provider == "anthropic" and disable_parallel_tool_use is not None
                                else "auto"
                            )
                        else:
                            kwargs.pop("tool_choice", None)
                    log.debug(f"[adapter] 继续下一轮工具请求 round={tool_round + 1}/{max_tool_rounds}")

                response = await self.step(backend, client, kwargs)
                accumulated_usage = _add_usage(accumulated_usage, _extract_openai_usage(response))
        except asyncio.CancelledError as error:
            error.usage = accumulated_usage
            raise
        except Exception as e:
            from .diagnostics import error_summary
            if media_sent_during_call or (tools_enabled and self.media_delivered):
                # Never retry the whole model fallback chain after the QQ media
                # has already been sent; doing so could generate a duplicate.
                log.warning(f"[adapter] 媒体已发送但最终收尾失败，保留媒体并返回空文字: {error_summary(e)}")
                return ChatResponse("", usage=accumulated_usage)
            if media_attempted_during_call:
                log.warning(f"[adapter] 媒体尝试后请求失败，禁止整条模型链重试: {error_summary(e)}")
                return MediaFailureResponse(media_failure_reply, usage=accumulated_usage)
            # 降为 warning：fallback 链会接管，最终全部失败时由 ModelManager 打 error
            log.warning(f"[adapter] {backend.model_name} API 调用异常: {error_summary(e)}")
            if isinstance(e, ResponseError):
                e.usage = accumulated_usage
                raise
            error = RuntimeError(f"API 请求出现错误: {error_summary(e)}")
            error.usage = accumulated_usage
            raise error from e

        content = message.content or ""
        if not content and not backend._uses_buffered_stream():
            for attr in ("output_text",):
                val = getattr(message, attr, None)
                if isinstance(val, str) and val.strip():
                    content = val
                    break
        if not content and not backend._uses_buffered_stream():
            try:
                if isinstance(message, dict):
                    content = message.get("content") or message.get("output_text") or ""
                elif hasattr(message, "model_dump"):
                    md = message.model_dump()
                    content = md.get("content") or md.get("output_text") or ""
            except (TypeError, ValueError, AttributeError) as error:
                log.debug(f"[adapter] final payload unavailable: {type(error).__name__}")
        if not content:
            log.warning(f"[adapter] {backend.model_name} 所有内容字段都为空")
            if not media_sent_during_call:
                if media_attempted_during_call:
                    return MediaFailureResponse(media_failure_reply, usage=accumulated_usage)
                error = RuntimeError("模型没有返回最终答复，不能使用推理字段替代")
                error.usage = accumulated_usage
                raise error

        if tools_enabled:
            from .conversation_style import unpack_plan, looks_like_plan
            proactive = getattr(self.reply_policy, "scene", None) == "proactive"
            plan = unpack_plan(content, require_reply_decision=proactive,
                               allow_silence=getattr(self.reply_policy, "optional_participation", False))
            if plan is None and looks_like_plan(content):
                from .memory_index import digest
                log.warning(f"[planner_format] run={self.id} model={backend.model_name} "
                            f"length={len(content)} hash={digest(content)[:16]} raw={content[:1200]!r}")
                error = ValueError("planner 返回了无效的规划格式")
                error.usage = accumulated_usage
                raise error
            if proactive and plan is None:
                self.should_reply = False
            if plan:
                addressing = getattr(self.reply_policy, "addressing", None)
                if addressing is not None and not self.media_delivered:
                    addressing.revise(plan.get("addressing"))
                if addressing is not None:
                    self.requested_image_from = next((
                        row.user_id for row in addressing.candidates
                        if str(row.user_id) == str(plan.get("requested_image_from"))
                        and not addressing.is_bot_user(row.user_id)
                    ), None)
                self.response_mode = plan["response_mode"]
                self.should_reply = plan["should_reply"]
                self.reply_requirements = plan["reply_requirements"]
                self.reply_mode = plan["reply_mode"]
                self.reply_format = plan["reply_format"]
                self.reply_format_choice = plan["reply_format_choice"]
                self.text_parts = plan["text_parts"]
                self.answer_draft = plan["answer_draft"]
                self.identity_question |= plan["verify_group_identity"] and self.response_mode != "social"
                content = plan["content"]
        if is_tool_call_text(content):
            if media_attempted_during_call and not media_sent_during_call:
                return MediaFailureResponse(media_failure_reply, usage=accumulated_usage)
            log.warning(f"[adapter] 拦截正文中的工具调用格式 spec={backend.model_name}")
            turn = current_run.get()
            media_delivered = self.media_delivered or (turn is not None and turn.media_delivered)
            return ChatResponse(
                "" if media_delivered else INVALID_REPLY,
                usage=accumulated_usage,
            )
        cleaned = _strip_fake_tool_calls(content or "")
        if cleaned != (content or ""):
            log.info(
                f"[adapter] 已剥离伪工具调用文本 spec={backend.model_name} "
                f"原长度={len(content or '')} 清理后={len(cleaned)}"
            )
        if identity_observation:
            cleaned += "\n身份核验记录（人物对应关系以此为准）：" + identity_observation
        if required_tool_attempted and not media_sent_during_call:
            cleaned += "\n媒体尚未送达。本轮工具反馈：" + str(media_failure_reply)
        return ChatResponse(
            cleaned,
            getattr(message, "reasoning_details", None),
            usage=accumulated_usage,
        )


async def deliver_reply(response,text,send, *, bot=None, group_id=None):
    from .model_identity import delivery_lock, update_group_card_for_response
    from .conversation import ensure_send_allowed
    async with delivery_lock(bot, group_id):
        sent = False
        async def transport():
            nonlocal sent
            ensure_send_allowed(group_id)
            receipt = await send()
            sent = True
            return receipt
        runner = getattr(response, "agent_run", None)
        receipt = await runner.deliver(text, transport) if runner else await transport()
        # Recovered receipts and ambiguous sends must not change the current card.
        if not has_message_receipt(receipt):
            raise DeliveryUncertain("QQ 未返回消息编号，投递结果未知")
        if sent and text:
            await update_group_card_for_response(bot, group_id, response)
        return receipt


def confirmed_reply(state):
    """Research completion does not imply successful delivery to the user."""
    actions = (state.get("actions") or {}).values()
    return "\n".join(
        action["text"] for action in sorted(actions, key=lambda a: a.get("order", -1))
        if action.get("status") == "sent" and isinstance(action.get("text"), str)
        # Older records without a receipt field only recorded a delivery status.
        and ("receipt" not in action or has_message_receipt(action["receipt"]))
    )
