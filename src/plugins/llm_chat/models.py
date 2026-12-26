"""多模型统一适配器 + ModelManager。

所有模型通过 spec 字符串引用，格式 `provider:model_id`，例如
`nvidia:moonshotai/kimi-k2.5`。Adapter 按 spec 懒建并缓存。

业务调用 `model_manager.chat(messages, role="planner", caller="...", session_id="...")`，
路由由 `roles.resolve_role(role)` 决定主+回退链。
"""
from typing import List, Optional, Dict
from collections import OrderedDict
from contextlib import asynccontextmanager
import asyncio
import math
import time

from . import vision_cache
from .model_turn import execute_model_call, render_attempt_messages, run_stages
from .diagnostics import error_summary
from .config import config
from .llm_logger import start_call, finish_call
from .logging_setup import general_logger
from .network_retry import prefer_fallback
from .roles import model_allowed_for_role, resolve_role
from .providers import (
    PROVIDERS,
    parse_spec,
    provider_configured,
    configured_providers,
    supports_vision,
    model_supports_tools,
    model_supports_forced_tools,
    web_search_backend,
    get_provider_proxy,
)


from .model_types import (
    Message as Message,
    ChatResponse as ChatResponse,
    ModelTurnTimeout as ModelTurnTimeout,
    current_session_id as current_session_id,
    current_model_call,
    REQUEST_TIMEOUT_EXTRA_KEY as REQUEST_TIMEOUT_EXTRA_KEY,
    REQUEST_MAX_RETRIES_EXTRA_KEY as REQUEST_MAX_RETRIES_EXTRA_KEY,
    OUTPUT_SCHEMA_EXTRA_KEY,
    _attach_response_context as _attach_response_context,
    _extract_openai_usage as _extract_openai_usage,
    _add_usage as _add_usage,
)
from .model_adapters import (
    ModelAdapter as ModelAdapter,
    OpenAICompatibleAdapter as OpenAICompatibleAdapter,
    VolcAdapter as VolcAdapter,
    ClaudeAdapter as ClaudeAdapter,
    _strip_fake_tool_calls as _strip_fake_tool_calls,
)

def _model_reset_delay(error: Exception) -> float:
    """Use structured provider errors only. A missing route can reappear."""
    current = error
    seen = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        body = getattr(current, "body", None)
        detail = body.get("error", body) if isinstance(body, dict) else None
        status = getattr(current, "status_code", None)
        if status in (400, 404) and isinstance(detail, dict) and detail.get("code") == "model_not_found":
            return 300.0
        if status == 429 and isinstance(detail, dict) and detail.get("code") == "model_cooldown":
            seconds = detail.get("reset_seconds")
            if isinstance(seconds, (int, float)) and not isinstance(seconds, bool) and math.isfinite(seconds) and seconds > 0:
                return float(seconds)
        current = current.__cause__
    return 0.0


class _VisionSlots:
    """Use every slot, prioritizing interactive waiters without preempting running calls."""

    def __init__(self, limit):
        self.loop = asyncio.get_running_loop()
        self.available = limit
        self.waiting = {}
        self.background = set()

    def _wake(self):
        while self.available and self.waiting:
            # Stable among peers. A direct waiter can promote a shared recognition.
            task = min(self.waiting, key=self.background.__contains__)
            waiter = self.waiting.pop(task)
            if not waiter.cancelled():
                self.available -= 1
                waiter.set_result(None)

    @asynccontextmanager
    async def claim(self):
        task = asyncio.current_task()
        waiter = self.waiting[task] = self.loop.create_future()
        self._wake()
        try:
            await waiter
            yield
        finally:
            self.waiting.pop(task, None)
            # A queued cancellation never took a slot. A granted one must return it
            # even if its task was cancelled before getting to run.
            if not waiter.cancelled():
                self.available += 1
            self._wake()


class ModelManager:
    """模型管理器：按 spec 懒建 adapter；提供 role 路由 + 多级回退。"""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._adapters: Dict[str, ModelAdapter] = {}
            cls._instance._model_cooldowns = {}
            cls._instance._vision_analysis_cache: OrderedDict[str, tuple[float, dict]] = OrderedDict()
            cls._instance._vision_pending: Dict[str, asyncio.Task[dict]] = {}
        return cls._instance

    # -------- spec / adapter 管理 --------
    def get_or_build_adapter(self, spec: str) -> ModelAdapter:
        provider, model_id = parse_spec(spec)
        spec = f"{provider}:{model_id}"
        if spec in self._adapters:
            return self._adapters[spec]
        pspec = PROVIDERS[provider]
        api_key = getattr(config, pspec.api_key_attr, "")
        base_url = getattr(config, pspec.base_url_attr, "")
        proxy_url = get_provider_proxy(provider)
        if not api_key:
            raise ValueError(
                f"provider {provider!r} 未配置 API key (需 .env 设置 {pspec.api_key_attr.upper()})"
            )

        if pspec.adapter_kind == "openai":
            adapter = OpenAICompatibleAdapter(
                model_name=spec,
                api_key=api_key,
                base_url=base_url,
                model_id=model_id,
                extra_body=dict(pspec.default_extra) if pspec.default_extra else None,
                auth_header=pspec.auth_header,
                proxy_url=proxy_url,
            )
        elif pspec.adapter_kind == "claude":
            adapter = ClaudeAdapter(
                model_name=spec,
                api_key=api_key,
                base_url=base_url,
                model_id=model_id,
                proxy_url=proxy_url,
            )
        elif pspec.adapter_kind == "volc":
            adapter = VolcAdapter(
                model_name=spec,
                api_key=api_key,
                base_url=base_url,
                model_id=model_id,
                proxy_url=proxy_url,
            )
        else:
            raise ValueError(f"未知 adapter_kind: {pspec.adapter_kind}")

        self._adapters[spec] = adapter
        return adapter

    @property
    def current_model(self) -> str:
        primary, _ = resolve_role("chat")
        return primary

    @property
    def available_providers(self) -> List[str]:
        return configured_providers()

    def _resolve_candidates(
        self,
        *,
        role: Optional[str],
        model: Optional[str] = None,
        require_vision: bool = False,
        allow_fallback: bool = True,
    ) -> tuple[str, List[str]]:
        if role:
            primary, fallback_chain = resolve_role(role)
        else:
            primary = model or self.current_model
            global_primary, global_chain = resolve_role("fallback")
            fallback_chain = [global_primary] + global_chain

        if model and model != primary:
            fallback_chain = [primary] + fallback_chain
            primary = model

        if not allow_fallback:
            fallback_chain = []

        candidates: List[str] = []
        for spec in [primary] + fallback_chain:
            try:
                provider, model_id = parse_spec(spec)
                spec = f"{provider}:{model_id}"
            except ValueError:
                continue
            if not provider_configured(provider):
                continue
            if role and not model_allowed_for_role(role, spec):
                continue
            if require_vision and not supports_vision(spec):
                continue
            candidates.append(spec)
        return primary, candidates

    def _cooling(self, spec):
        entry = self._model_cooldowns.get(spec)
        if entry and entry[0] > time.monotonic():
            return RuntimeError(entry[1])
        self._model_cooldowns.pop(spec, None)
        return None

    def _record_cooldown(self, spec, error):
        if delay := _model_reset_delay(error):
            # Avoid retaining the SDK traceback, request and possible images.
            self._model_cooldowns[spec] = (time.monotonic() + delay, error_summary(error))

    # -------- 主入口：chat --------
    async def run_turn(self, messages: List[Message], **kwargs) -> str:
        """Execute a conversational turn: planner owns tools; chat owns wording."""
        if kwargs.get("role") not in (None, "chat"):
            raise ValueError("run_turn only accepts conversational turns")
        return await self.chat(messages, **kwargs, _orchestrate=True)

    async def chat(
        self,
        messages: List[Message],
        model: Optional[str] = None,
        role: Optional[str] = None,
        caller: str = "?",
        session_id: Optional[str] = None,
        allow_fallback: bool = True,
        required_tool: Optional[str] = None,
        media_followup: bool = True,
        _orchestrate: bool = False,
        progress_callback=None,
        reply_policy=None,
        output_schema: dict | None = None,
    ) -> str:
        # 解析最终 session_id：显式 > contextvar > _unknown_
        return await execute_model_call(
            self,
            messages=messages,
            model=model,
            role=role,
            caller=caller,
            session_id=session_id,
            allow_fallback=allow_fallback,
            required_tool=required_tool,
            media_followup=media_followup,
            _orchestrate=_orchestrate,
            progress_callback=progress_callback,
            reply_policy=reply_policy,
            output_schema=output_schema,
        )

    async def _run_stages(self, messages, *, model, role, caller, session_id,
                          allow_fallback, required_tool, media_followup):
        return await run_stages(
            self,
            messages=messages,
            model=model,
            role=role,
            caller=caller,
            session_id=session_id,
            allow_fallback=allow_fallback,
            required_tool=required_tool,
            media_followup=media_followup,
        )

    async def _chat_impl(
        self,
        messages: List[Message],
        model: Optional[str],
        role: Optional[str],
        caller: str,
        session_id: str,
        allow_fallback: bool,
        required_tool: Optional[str],
        media_followup: bool,
        tools_enabled: bool = False,
        output_schema: dict | None = None,
    ) -> str:
        primary, candidates = self._resolve_candidates(
            role=role,
            model=model,
            allow_fallback=allow_fallback,
        )

        if not candidates:
            raise ValueError(
                f"role={role} 主 spec={primary} 没有任何可用候选（检查 provider API key 配置）"
            )

        candidate_count = len(candidates)
        per_call_extra_factory = self._extra_for_role(role)
        eligible_candidates = []
        for candidate_index, spec in enumerate(candidates):
            extra = per_call_extra_factory(spec) if per_call_extra_factory else None
            if required_tool and (
                not model_supports_tools(spec)
                or not model_supports_forced_tools(spec, extra)
            ):
                log = general_logger.bind(category="llm")
                log.info(f"[fallback] spec={spec} 不支持 required_tool={required_tool}，跳过")
                continue
            eligible_candidates.append((candidate_index, spec))
        if required_tool and not eligible_candidates:
            raise RuntimeError(f"role={role} 没有支持强制工具 {required_tool} 的模型候选")
        candidates = eligible_candidates

        last_err: Optional[Exception] = None
        log = general_logger.bind(category="llm")
        for idx, spec in candidates:
            if tools_enabled:
                from .agent_runner import current_run
                run = current_run.get()
                if run and run.planning_remaining() <= 0:
                    last_err = last_err or TimeoutError("planner budget exhausted; final reply time is reserved")
                    break
            if cooldown := self._cooling(spec):
                last_err = cooldown
                log.info(f"[fallback] spec={spec} 仍在冷却期，跳过")
                continue
            if role == "search" and web_search_backend(spec) == "openai_responses":
                from .native_search import native_search
                try:
                    native = await native_search(
                        spec, "\n".join(message.content for message in messages),
                        session_id=session_id, fallback_attempt=idx, caller=caller,
                    )
                    # The legacy string tool also exposes real, clickable API sources.
                    citations = "\n".join(
                        f"[{source['index']}] {source['title']}: {source['url']}"
                        for source in native["sources"]
                    )
                    return _attach_response_context(
                        ChatResponse(native["content"] + "\n\n来源：\n" + citations, usage=native.get("usage")),
                        model_spec=spec, primary_spec=primary, fallback_attempt=idx,
                        role=role, caller=caller, session_id=session_id,
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as error:
                    last_err = error
                    log.warning(f"[fallback] 原生搜索 spec={spec} 失败: {error_summary(error)}，尝试下一个")
                    continue
            try:
                adapter = self.get_or_build_adapter(spec)
            except Exception as e:
                last_err = e
                log.warning(f"[fallback] 构造 adapter 失败 spec={spec}: {error_summary(e)}")
                continue

            extra = per_call_extra_factory(spec) if per_call_extra_factory else None

            if role == "planner" and not tools_enabled:
                extra = {**(extra or {}), REQUEST_TIMEOUT_EXTRA_KEY: min(20.0, config.planner_total_timeout)}
            if output_schema is not None and parse_spec(spec)[0] == "anthropic":
                extra = {**(extra or {}), OUTPUT_SCHEMA_EXTRA_KEY: output_schema}

            attempt_messages = render_attempt_messages(messages) if role == "chat" else messages
            call = start_call(
                role=role or "ad-hoc",
                model=spec,
                messages=attempt_messages,
                caller=caller,
                session_id=session_id,
                extra={"attempt": idx, "primary": primary},
            )
            call_token = current_model_call.set((caller, call))
            try:
                # Short, tool-free planning and memory jobs must leave time
                # for a working alternative. Tool rounds own their own retries.
                use_next = (not tools_enabled and role in {"planner", "summary"}
                            and any(not self._cooling(candidate_spec)
                                    for candidate_index, candidate_spec in candidates if candidate_index > idx))
                with prefer_fallback(use_next):
                    resp = await adapter.chat(
                        attempt_messages,
                        extra_body=extra,
                        tools_enabled=tools_enabled,
                        required_tool=required_tool,
                        media_followup=media_followup,
                    )
                finish_call(
                    call,
                    response=resp,
                    fallback_used=(spec if idx > 0 else None),
                    fallback_attempt=idx,
                    usage=getattr(resp, "usage", None),
                )
                resp = _attach_response_context(
                    resp,
                    model_spec=spec,
                    primary_spec=primary,
                    fallback_attempt=idx,
                    role=role,
                    caller=caller,
                    session_id=session_id,
                )
                if idx > 0:
                    # The effective chain already includes any per-session override.
                    resp.candidate_count = candidate_count
                    log.warning(
                        f"[fallback] role={role or '-'} 主 {primary} 失败, "
                        f"成功落在 {spec} (尝试#{idx})"
                    )
                return resp
            except asyncio.CancelledError as error:
                finish_call(call, error=error, usage=getattr(error,"usage",None), fallback_attempt=idx)
                raise
            except Exception as e:
                last_err = e
                self._record_cooldown(spec, e)
                finish_call(call, error=e, usage=getattr(e,"usage",None), fallback_attempt=idx)
                log.warning(
                    f"[fallback] role={role or '-'} spec={spec} 失败: {error_summary(e)}, "
                    f"尝试下一个 (剩 {sum(candidate_index > idx for candidate_index, _ in candidates)})"
                )
            finally:
                current_model_call.reset(call_token)

        log.error(
            f"[fallback] role={role or '-'} 全部 {len(candidates)} 个候选都失败, "
            f"最后错误: {error_summary(last_err)}"
        )
        raise last_err if last_err else RuntimeError("所有候选模型均不可用")

    def _extra_for_role(self, role: Optional[str]):
        """按 role 决定每次调用要附加的 extra_body。"""
        if role == "important_info":
            def factory(spec: str):
                return {
                    REQUEST_TIMEOUT_EXTRA_KEY: config.important_info_request_timeout,
                    REQUEST_MAX_RETRIES_EXTRA_KEY: 0,
                }
            return factory
        if role == "search":
            def factory(spec: str):
                if web_search_backend(spec) == "dashscope":
                    return {
                        "enable_search": True,
                        "search_options": {
                            "forced_search": True,
                            "search_strategy": "max",
                        },
                    }
                return None
            return factory
        if role == "vision":
            def factory(spec: str):
                return {
                    REQUEST_TIMEOUT_EXTRA_KEY: config.vision_request_timeout,
                }
            return factory
        return None

    # -------- 视觉 --------
    async def describe_image(self, image_base64: str, session_id: Optional[str] = None) -> str:
        analysis = await self._get_image_analysis(
            image_base64,
            session_id=session_id,
            caller="vision:describe_image",
        )
        return str(analysis.get("description") or "")

    async def analyze_image_for_meme(self, image_base64: str, session_id: Optional[str] = None,
                                     *, background: bool = False) -> dict:
        """一次 vision 调用同时拿到：自然语言描述 + 表情包元数据。

        返回 {description: str, is_meme: bool, topic: str|None}
        - description: 给现有图片识别用途用（写入聊天上下文）
        - is_meme + topic: 给表情包采集用
        失败时降级为 {description: <原文或空>, is_meme: False, topic: None}
        """
        from .roles import role_available
        if not role_available("vision"):
            return {"description": "[图片：未配置识图模型]", "is_meme": False, "topic": None}

        return await self._get_image_analysis(
            image_base64,
            session_id=session_id,
            caller="vision:background" if background else "vision:analyze_image_for_meme",
            background=background,
        )

    def _vision_limiter(self):
        slots = getattr(self, "_vision_slots", None)
        if slots is None or slots.loop is not asyncio.get_running_loop():
            self._vision_slots = _VisionSlots(max(1, int(config.vision_max_concurrency)))
        return self._vision_slots

    def _vision_cache_limit(self) -> int:
        try:
            return max(0, int(config.vision_cache_size))
        except Exception:
            return 256

    def _get_cached_vision_analysis(self, key: str) -> Optional[dict]:
        cached = self._vision_analysis_cache.get(key)
        if cached is not None:
            expires, value = cached
            if expires > time.time():
                self._vision_analysis_cache.move_to_end(key)
                return dict(value)
            self._vision_analysis_cache.pop(key)
        return None

    def _remember_vision_analysis(self, key: str, expires: float, value: dict) -> None:
        limit = self._vision_cache_limit()
        if limit <= 0:
            return
        self._vision_analysis_cache[key] = (expires, dict(value))
        self._vision_analysis_cache.move_to_end(key)
        while len(self._vision_analysis_cache) > limit:
            self._vision_analysis_cache.popitem(last=False)

    async def _get_image_analysis(
        self,
        image_base64: str,
        *,
        session_id: Optional[str],
        caller: str,
        background: bool = False,
    ) -> dict:
        from .sent_cards import by_image

        sid = session_id or current_session_id.get() or "_unknown_"
        if card := by_image(sid, image_base64):
            return {"description": f"我发过的卡片：{card}", "is_meme": False, "topic": None}
        slots = self._vision_limiter()
        compact = background and vision_cache.compact_preview(image_base64)
        if self._vision_cache_limit() <= 0:
            task = asyncio.current_task()
            if background:
                slots.background.add(task)
            try:
                return await self._analyze_image_for_meme_uncached(
                    image_base64, session_id=session_id, caller=caller, compact=compact,
                )
            finally:
                slots.background.discard(task)

        durable = sid.startswith("group_") and sid[6:].isdecimal()
        full_key = key = vision_cache.cache_key(image_base64, sid)
        if compact and key not in self._vision_pending and not self._get_cached_vision_analysis(key):
            # A full-size result can serve background work, never the reverse.
            key = "preview1792:" + key
        cached = self._get_cached_vision_analysis(key)
        if cached is not None:
            general_logger.bind(category="llm").debug(
                f"[vision_cache] 命中图片识别缓存 key={key[:8]} caller={caller}"
            )
            return cached

        pending = self._vision_pending.get(key)
        if pending is not None:
            if not background:
                slots.background.discard(pending)
            return dict(await asyncio.shield(pending))

        async def analyze():
            try:
                stored = await asyncio.to_thread(vision_cache.read, full_key) if durable else None
                if durable and not stored and key != full_key:
                    stored = await asyncio.to_thread(vision_cache.read, key)
                if stored:
                    expires, result = stored
                    general_logger.bind(category="llm").debug(f"[vision_cache] 命中持久缓存 caller={caller}")
                else:
                    result = await self._analyze_image_for_meme_uncached(
                        image_base64, session_id=session_id, caller=caller, compact=compact,
                    )
                    if not vision_cache.cacheable(result):
                        return result
                    expires = time.time() + vision_cache.LIFETIME
                    if durable:
                        await asyncio.to_thread(vision_cache.write, key, expires, result)
                self._remember_vision_analysis(key, expires, result)
                return result
            finally:
                self._vision_pending.pop(key, None)

        task = asyncio.create_task(analyze())
        if background:
            slots.background.add(task)
            task.add_done_callback(slots.background.discard)
        self._vision_pending[key] = task
        # Shared recognition survives one caller timing out; always consume errors
        # even when all callers have already left.
        task.add_done_callback(lambda done: None if done.cancelled() else done.exception())
        return dict(await asyncio.shield(task))

    async def close_pending(self) -> None:
        tasks = list(self._vision_pending.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._vision_pending.clear()

    async def close_clients(self) -> None:
        """Release cached transports after all model consumers have stopped."""
        adapters = list(self._adapters.items())
        self._adapters.clear()
        for spec, adapter in adapters:
            close = getattr(getattr(adapter, "client", None), "close", None)
            if close is not None:
                try:
                    await close()
                except Exception as error:
                    general_logger.warning(f"[shutdown] 关闭模型客户端 {spec} 失败: {type(error).__name__}")

    async def _analyze_image_for_meme_uncached(
        self,
        image_base64: str,
        *,
        session_id: Optional[str],
        caller: str,
        compact: bool = False,
    ) -> dict:
        import json as _json
        import re as _re
        from .memes import ALLOWED_TOPICS, VISION_PROMPT

        msgs = [Message(role="user", content=VISION_PROMPT)]
        resp = await self._chat_with_images_impl(
            msgs,
            [image_base64],
            recognition=True,
            compact=compact,
            role="vision",
            session_id=session_id,
            caller=caller,
        )

        text = (resp or "").strip()
        # 提取最后一个 JSON 对象作为 metadata，前面其余文本作为 description
        m = _re.search(r"\{[^{}]*\"is_meme\"[^{}]*\}\s*$", text, _re.DOTALL)
        if not m:
            m = _re.search(r"\{[^{}]*\"is_meme\"[^{}]*\}", text, _re.DOTALL)
        meta = {"is_meme": False, "topic": None, "random_eligible": None}
        classification = {}
        if m:
            try:
                parsed = _json.loads(m.group(0))
                if isinstance(parsed, dict):
                    # 只接受 JSON 原生布尔值 true。字符串 "true"/"false"、
                    # 数字 1/0 等非规范输出一律按非表情包处理，避免 bool("false") == True。
                    raw_is_meme = parsed.get("is_meme")
                    sentence_count = parsed.get("text_sentence_count")
                    if type(sentence_count) is int and sentence_count >= 3:
                        parsed.update(is_meme=False, random_eligible=False, topic=None, meme_kind=None)
                        raw_is_meme = False
                    eligible = parsed.get("random_eligible")
                    t = parsed.get("topic")
                    if raw_is_meme is True and isinstance(t, str) and t in ALLOWED_TOPICS:
                        meta["is_meme"] = True
                        meta["topic"] = t
                    else:
                        meta["is_meme"] = False
                        meta["topic"] = None
                    if type(raw_is_meme) is bool and type(eligible) is bool:
                        meta["random_eligible"] = meta["is_meme"] and eligible
                    classification = {"meme_kind": parsed.get("meme_kind"),
                                      "classification_reason": str(parsed.get("reason") or "")[:400],
                                      "text_sentence_count": sentence_count if type(sentence_count) is int and sentence_count >= 0 else None}
                description = text[:m.start()].strip()
            except Exception:
                description = text
        else:
            description = text

        return {
            "description": description,
            **classification,
            "is_meme": meta["is_meme"],
            "topic": meta["topic"],
            "random_eligible": meta["random_eligible"],
        }

    async def _chat_with_images_impl(
        self,
        messages: List[Message],
        images: List[str],
        *,
        model: Optional[str] = None,
        role: str = "vision",
        session_id: Optional[str] = None,
        caller: str = "vision:chat_with_images",
        recognition: bool = False,
        compact: bool = False,
    ) -> ChatResponse:
        slots = self._vision_limiter()

        async def limited():
            async with slots.claim():
                inputs = images
                if recognition and len(images) == 1 and (compact or images[0].startswith("/9j/")):
                    preview = await asyncio.to_thread(vision_cache.recognition_copy, images[0], compact=compact)
                    inputs = [preview]
                    general_logger.bind(category="llm").debug(
                        f"[vision_input] caller={caller} compact={int(compact)} "
                        f"original_chars={len(images[0])} sent_chars={len(preview)}"
                    )
                return await self._chat_with_images_candidates(
                    messages, inputs, model=model, role=role, session_id=session_id, caller=caller,
                )

        from .network_retry import retry_scope
        budget = max(0.1, float(config.background_llm_total_timeout))
        with retry_scope(budget):
            scope = asyncio.timeout(budget)
            try:
                async with scope:
                    return await limited()
            except TimeoutError as error:
                if not scope.expired():
                    raise
                raise TimeoutError(f"识图总预算耗尽（{budget:g} 秒，包含排队、重试和备用模型）") from error

    async def _chat_with_images_candidates(
        self,
        messages: List[Message],
        images: List[str],
        *,
        model: Optional[str] = None,
        role: str = "vision",
        session_id: Optional[str] = None,
        caller: str = "vision:chat_with_images",
    ) -> ChatResponse:
        from .network_retry import retry_budget, retry_scope, remaining_retry_budget
        deadline = time.monotonic() + max(0.1, float(config.background_llm_total_timeout))
        sid = session_id or current_session_id.get() or "_unknown_"
        token = current_session_id.set(sid)
        try:
            primary, candidates = self._resolve_candidates(
                role=role,
                model=model,
                require_vision=True,
            )
            if not candidates:
                raise ValueError(
                    f"role={role} 主 spec={primary} 没有任何可用视觉候选"
                    "（检查 MODEL_VISION 配置、视觉白名单和 provider API key）"
                )

            per_call_extra_factory = self._extra_for_role(role)
            last_err: Optional[Exception] = None
            log = general_logger.bind(category="llm")
            for idx, spec in enumerate(candidates):
                if cooldown := self._cooling(spec):
                    last_err = cooldown
                    continue
                try:
                    adapter = self.get_or_build_adapter(spec)
                except Exception as e:
                    last_err = e
                    log.warning(f"[fallback] 构造 vision adapter 失败 spec={spec}: {error_summary(e)}")
                    continue

                extra = per_call_extra_factory(spec) if per_call_extra_factory else None
                call = start_call(
                    role=role,
                    model=spec,
                    messages=messages,
                    caller=caller,
                    session_id=sid,
                    extra={"attempt": idx, "primary": primary},
                )
                remaining = min(deadline - time.monotonic(), remaining_retry_budget())
                # Keep one full request for the next configured candidate.
                use_next = any(not self._cooling(s) for s in candidates[idx + 1:])
                reserve = min(float(config.vision_request_timeout), remaining / 2) if use_next else 0
                candidate_budget = max(0.001, min(retry_budget(config.vision_request_timeout), remaining - reserve))
                log.debug(f"[vision_budget] spec={spec} remaining={remaining:.2f}s "
                          f"candidate={candidate_budget:.2f}s reserved={reserve:.2f}s")
                call_token = current_model_call.set((caller, call))
                try:
                    with retry_scope(candidate_budget), prefer_fallback(use_next):
                        resp = await asyncio.wait_for(
                            adapter.chat_with_images(
                                messages, images, extra_body=extra, tools_enabled=False,
                            ),
                            timeout=candidate_budget,
                        )
                    finish_call(
                        call,
                        response=resp,
                        fallback_used=(spec if idx > 0 else None),
                        fallback_attempt=idx,
                        usage=getattr(resp, "usage", None),
                    )
                    resp = _attach_response_context(
                        resp,
                        model_spec=spec,
                        primary_spec=primary,
                        fallback_attempt=idx,
                        role=role,
                        caller=caller,
                        session_id=sid,
                    )
                    if idx > 0:
                        log.warning(
                            f"[fallback] role={role} 主 {primary} 失败, "
                            f"成功落在 {spec} (尝试#{idx})"
                        )
                    return resp
                except Exception as e:
                    last_err = e
                    self._record_cooldown(spec, e)
                    finish_call(call, error=e, usage=getattr(e, "usage", None), fallback_attempt=idx)
                    log.warning(
                        f"[fallback] role={role} vision spec={spec} 失败: {error_summary(e)}, "
                        f"尝试下一个 (剩 {len(candidates) - idx - 1})"
                    )
                except asyncio.CancelledError as error:
                    finish_call(call, error=error, usage=getattr(error, "usage", None), fallback_attempt=idx)
                    raise
                finally:
                    current_model_call.reset(call_token)

            log.error(
                f"[fallback] role={role} 全部 {len(candidates)} 个视觉候选都失败, "
                f"最后错误: {error_summary(last_err)}"
            )
            raise last_err if last_err else RuntimeError("所有视觉候选模型均不可用")
        finally:
            current_session_id.reset(token)

    async def chat_with_images(
        self,
        messages: List[Message],
        images: List[str],
        model: Optional[str] = None,
        session_id: Optional[str] = None,
        caller: str = "vision:chat_with_images",
    ) -> str:
        from .roles import role_available
        if not role_available("vision"):
            return "[图片：未配置识图模型]"
        target_model = model if model and supports_vision(model) else None
        return await self._chat_with_images_impl(
            messages,
            images,
            model=target_model,
            role="vision",
            session_id=session_id,
            caller=caller,
        )


# 全局模型管理器
model_manager = ModelManager()
