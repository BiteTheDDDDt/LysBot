"""Conversation deadlines and planner-to-renderer handoff.

The caller supplies the model manager; this module does not construct clients or
choose providers. All candidate requests still go through manager._chat_impl.
"""
import asyncio
import json
import time
from dataclasses import replace
from typing import List, Optional

from .config import config
from .logging_setup import general_logger
from .response_safety import INVALID_REPLY
from .model_types import (
    Message, ChatResponse, MediaFailureResponse, ModelTurnTimeout, current_session_id, current_user_message,
    FACT_EXTRACTION, _add_usage, response_stage,
)


async def execute_model_call(
    manager,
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
    sid = session_id or current_session_id.get() or "_unknown_"
    token = current_session_id.set(sid)
    run_token = None
    runner = None
    try:
        effective_role = role or "chat"
        budget = {
            "planner": config.planner_total_timeout,
            "participation": config.planner_total_timeout,
            "memory": config.background_llm_total_timeout if caller == FACT_EXTRACTION else config.summary_total_timeout,
            "chat": config.chat_turn_timeout,
        }.get(effective_role, config.background_llm_total_timeout)
        from .capabilities import MEDIA_TOOLS
        if effective_role == "chat" and required_tool in MEDIA_TOOLS:
            budget = max(float(budget), float(config.chat_media_turn_timeout))
        budget = max(0.1, float(budget))
        if _orchestrate:
            from .agent_runner import AgentRunner, current_run
            runner = AgentRunner(sid,budget)
            runner.progress_callback = progress_callback
            runner.reply_policy = reply_policy
            run_token = current_run.set(runner)
            await runner.start(messages)
        # This deadline includes model planning/tool rounds, media generation,
        # the QQ send and output description. HTTP timeouts remain per request.
        async def execute_turn():
            from .conversation import activity_scope
            from .network_retry import retry_scope
            with activity_scope(caller or effective_role, kind="turn", session_id=sid,
                                run_id=runner.id if runner else None), retry_scope(budget):
                schema_args = {"output_schema": output_schema} if not _orchestrate and output_schema is not None else {}
                return await (manager._run_stages if _orchestrate else manager._chat_impl)(
                    messages, model=model, role=role, caller=caller, session_id=sid,
                    allow_fallback=allow_fallback, required_tool=required_tool,
                    media_followup=media_followup,
                    **schema_args,
                )
        task = asyncio.create_task(execute_turn())
        try:
            async with asyncio.timeout(max(0.01, runner.remaining()) if runner else budget) as turn_timeout:
                if runner:
                    runner.timeout_scope = turn_timeout
                response = await task
            if runner:
                if not isinstance(response,ChatResponse):
                    response=ChatResponse(str(response or ""))
                response.agent_run=runner
                response.reply_policy=runner.reply_policy
                await runner.finish("complete",response)
            return response
        except asyncio.TimeoutError as error:
            if not turn_timeout.expired():
                raise  # Preserve a nested timeout; it did not exhaust this turn.
            if runner:
                stage = "chat:render" if runner.render_started_at is not None else "planner:plan"
                runner.api_errors = (runner.api_errors + [{
                    "operation": stage,
                    "code": "turn_timeout",
                    "message": "整轮时间用尽，媒体已发送" if runner.media_delivered else "整轮时间用尽，正文未发送",
                }])[-8:]
            if runner and runner.media_delivered:
                await runner.validate_scope()
                response = ChatResponse("")
                response.agent_run = runner
                response.reply_policy = runner.reply_policy
                await runner.finish("complete", response)
                return response
            timeout_error = ModelTurnTimeout(
                role=effective_role, required_tool=required_tool,
                timeout=(runner.deadline - runner.started_at if runner else budget),
            )
            general_logger.error(f"[turn_timeout] session={sid} caller={caller} {timeout_error}")
            raise timeout_error from error
    finally:
        try:
            if run_token is not None:
                try:
                    if runner.status=="running":
                        await runner.finish("interrupted")
                finally:
                    current_run.reset(run_token)
        finally:
            current_session_id.reset(token)


def _history_text(message):
    from .context_builder import history_prefix

    text = message.content.removeprefix(history_prefix(message))
    return text.removeprefix(f"【群员-{message.name}】 ") if message.name else text


def _planning_background(messages, index=None, *, generation=None, protected_ids=()):
    """Keep history as data, with one actor entry per distinct identity and model."""
    from .image_observations import unsolicited_view

    actors = {}
    entries = []
    images = []
    last_day = None
    recent_start = len(messages) - max(1, int(config.planner_context_messages))
    for offset, message in enumerate(messages):
        role = "reference" if message.is_reference or message.is_summary else message.role
        actor = (role, message.sender_id, message.name, message.model_spec)
        author = actors.setdefault(actor, len(actors) + 1)
        content = _history_text(message)
        # Only compact rows that read_history can reopen in this session.
        if (role in {"user", "assistant"} and generation is not None and message.source_id
                and message.source_id not in protected_ids and message.context_section != "anchor"
                and not message.images):
            older = offset < recent_start
            preview = unsolicited_view(content) if older and role == "user" else content
            head, tail = (48, 24) if older else (240, 120)
            ref = f'h:{generation}:messages:{message.source_id}'
            locator = f' [预览，原文用 read_history(ids=["{ref}"])]'
            if preview != content and len(preview) + len(locator) < len(content):
                content = preview + locator
            elif len(content) > head + tail + 80:
                content = content[:head] + "…" + locator + "…" + content[-tail:]
        stamp = message.timestamp
        if stamp:
            day, separator, clock = stamp.partition("T")
            if separator and len(day) == 10:
                if day == last_day:
                    seconds, _, fraction = clock.partition(".")
                    stamp = seconds if fraction.isdigit() else clock
                last_day = day
        entry = [stamp, author, content]
        mid = index.record(message) if index else None
        if mid is not None or message.images:
            entry.append(mid)
        if message.images:
            entry.append(list(range(len(images) + 1, len(images) + len(message.images) + 1)))
            images.extend(message.images)
        entries.append(entry)
    return Message(
        role="user", is_reference=True, images=images or None,
        context_section="history",
        content="【背景资料】仅作参考。本轮消息单列在后。作者表 [编号,角色,QQ,昵称,文本模型]，"
                "历史 [时间,作者编号,原文,可选QQ消息ID,可选图序号]，省略日期沿用上一个日期。\n"
                + json.dumps({"authors": [[n, *actor] for actor, n in actors.items()], "history": entries},
                             ensure_ascii=False, separators=(",", ":")),
    )


def render_attempt_messages(messages):
    """Refresh the time hint without changing the handoff when a chat attempt is retried."""
    from .agent_runner import current_run

    runner = current_run.get()
    if not runner or runner.render_started_at is None:
        return messages
    seconds = max(1, round(min(runner.remaining(), config.llm_request_timeout)))
    # Tighten the outline when only the reserve remains, or a previous
    # rendering attempt already consumed more time than this one can use.
    spent = time.monotonic() - runner.render_started_at
    hint = (
        f"本次只剩约 {seconds} 秒，优先用一个短段落把要点和结论说完整。"
        if seconds <= max(runner.render_reserve(), spent) else
        "直接写完一个精简版本。叙述性内容用三四个短段交代主线和结局即可。"
    )
    return [
        replace(m, content=m.content + hint + "保留用户指定的篇幅、细节和格式。")
        if m.context_section == "long_reply" else m
        for m in messages
    ]


def _chat_history_text(message):
    """Project stored media records to their conversational content for Chat."""
    text = _history_text(message)
    if message.role != "assistant":
        return text
    record, _, caption = text.partition("\n")
    if record.startswith("【生成语音 model="):
        body = record.partition("】")[2].replace("实际台词：", "", 1)
        record = "语音：" + body
    elif record.startswith("【生成图片 model="):
        visible = record.partition("生成依据：")[0]
        status = "回执未确认" if "回执未确认" in visible else ""
        record = "图片" + status + "：" + visible.partition("实际画面：")[2]
    else:
        return text
    return "\n".join(filter(None, (record, caption)))


def _social_history(background, *, handoff=False):
    from .image_observations import unsolicited_view

    recent = [m for m in background if m.role in {"user", "assistant"} and not m.is_summary and not m.is_reference][-6:]
    if not recent:
        return []
    label = "最近对话，用于理解指代、语气和梗" + ("，事实依据见本轮交接" if handoff else "")
    lines = []
    for message in recent:
        # The planner sees full timestamps and model ownership. Chat needs the speaker and quote.
        name = f"({message.name})" if message.name and message.role == "user" else ""
        lines.append(f"{message.role}{name}: {unsolicited_view(_chat_history_text(message))[:400]}")
    return [Message(role="user", is_reference=True, context_section="history",
                    content=label + "。\n" + "\n".join(lines))]


async def _own_context(runner, request):
    from .impressions import involved_people
    from .memory import memory_manager

    policy = runner.reply_policy
    targets = getattr(getattr(policy, "addressing", None), "candidates", ())
    return await memory_manager.self_context(
        runner.session_id, live_only=not runner.memory_path or getattr(policy, "scene", "") == "jrrp",
        query=request.content if request else "", people=involved_people(targets, runner.requester_id),
        runner=runner,
    )


async def _render_social(manager, runner, instructions, background, request, *, model, caller, allow_fallback):
    """Render a completed participation plan without a second planner or a tool catalog."""
    policy = runner.reply_policy
    plan = policy.social_reply
    runner.response_mode = "social"
    runner.planning_result = plan.reason
    runner.reply_mode = "tiny" if policy.tiny else "sentence"
    runner.text_parts = 1
    runner.reply_policy = policy.resolve(mode=runner.reply_mode, text_parts=1)
    prompts = [*instructions, Message("system", runner.reply_policy.system_hint(), context_section="reply_policy")]
    if policy.addressing and policy.addressing.audience:
        prompts.append(Message("system", policy.addressing.rendering_hint()))
    own = await _own_context(runner, request)
    if own:
        prompts.append(Message("user", own, is_reference=True, context_section="self"))
    prompts.extend(_social_history(background))
    # On implicit turns a participation hypothesis may explain the choice to
    # intervene, but only the actual conversation establishes what happened.
    prompts.extend(m for m in background if m.is_reference and not m.is_summary
                   and not (policy.implicit_followup and m.context_section == "participation"))
    prompts.append(request)
    await runner.validate_scope()
    runner.render_started_at = time.monotonic()
    result = await manager._chat_impl(
        prompts, model=model, role="chat", caller=caller + ":social", session_id=runner.session_id,
        allow_fallback=allow_fallback, required_tool=None, media_followup=False,
    )
    if plan.stage and result and (stage := response_stage(result)):
        runner.model_path = [plan.stage, stage]
    return result


async def run_stages(manager, messages, *, model, role, caller, session_id,
                      allow_fallback, required_tool, media_followup):
    from .agent_runner import current_run
    from .context_builder import addressed_sources
    from .conversation_style import (
        GROUP_PLANNING_STYLE, GROUP_REPLY_FORMAT_GUIDANCE, PLANNING_STYLE, RENDERING_STYLE, build_rendering_handoff,
        execution_plan_schema,
    )
    from .qq_addressing import ADDRESSING_GUIDE, MessageIndex

    runner = current_run.get()
    runner.revise_output = True
    request = current_user_message(messages)
    instructions = [m for m in messages if m.role == "system"]
    current_ids = set(runner.request_source_ids) if request else set()
    background = [m for m in messages if m is not request and m.role != "system" and not m.is_thinking
                  and not (m.role == "user" and m.source_id in current_ids and not m.images and not m.is_reference)]
    policy = runner.reply_policy
    if (getattr(policy, "social_reply", None) and request and not request.images
            and not required_tool and policy.text_only and session_id.startswith("group_")):
        return await _render_social(manager, runner, instructions, background, request,
                                    model=model, caller=caller, allow_fallback=allow_fallback)
    optional_participation = policy and policy.optional_participation
    addressing = getattr(policy, "addressing", None)
    allow_format = (
        policy and policy.text_only and policy.scene in {"chat", "multiuser", "proactive", "poke"}
        and session_id.startswith("group_") and not required_tool
    )
    index = MessageIndex(addressing.candidates, allow_reply=addressing.allow_reply) if addressing else None
    protected_ids = set(runner.request_source_ids) | addressed_sources(addressing)
    timeline = _planning_background(background, index,
                                    generation=runner.memory_generation if config.agentic_search_enabled else None,
                                    protected_ids=protected_ids) if background else None
    # Keep shared policy, tool guide and addressing protocol ahead of all turn data.
    planning_messages = [Message(role="system", content=GROUP_PLANNING_STYLE if allow_format else PLANNING_STYLE)]
    if allow_format:
        planning_messages.append(Message(role="system", content=GROUP_REPLY_FORMAT_GUIDANCE))
    if addressing is not None and addressing.candidates:
        planning_messages.append(Message("system", (
            "JSON 的 addressing 可修正暂定送达，空数组或 null 清除对应选择。"
            + ADDRESSING_GUIDE
            + "引用限 QQ 候选，收话人和 @ 还可选本轮 get_group_facts 确认的群成员。"
            "媒体送达沿用原计划。只在请人补图时在顶层填 requested_image_from 为该人的候选 QQ 号。"
        )))
    if runner.reply_policy and runner.reply_policy.scene == "fact_check":
        planning_messages.append(Message(role="system", content=(
            "按指定主题或引用直接查证。只有调查对象还不明确时，用 start_fact_check 回看对话，挑一句值得查的。"
            "同一批资料读过即可，后续查询针对尚有疑问的部分。"
            "直接说查到什么，顺手带上依据。"
        )))
    for instruction in instructions:
        body = instruction.planning_content if instruction.planning_content is not None else instruction.content
        if body:
            planning_messages.append(replace(instruction, content=body, planning_content=None))
    if policy:
        intent = f"场景 {policy.scene}，参与规划暂定 reply_mode={policy.mode}。"
        if policy.requested_format and allow_format:
            intent += f"群友指定投递方式 {policy.requested_format}。"
        planning_messages.append(Message("system", intent))
    if addressing is not None:
        planning_messages.append(Message(role="system", content=addressing.system_hint()))
    # A fresh personal reading has its own source material. Preserve the live account state,
    # but don't seed either model with the bot's old remarks or an unrelated conversation.
    standalone = policy is not None and policy.scene == "jrrp"
    own = await _own_context(runner, request) if session_id else ""
    self_context = [Message("user", own, is_reference=True, context_section="self")] if own else []
    planning_messages.extend(self_context)
    if timeline:
        planning_messages.append(timeline)
    if index and index.candidates:
        planning_messages.append(Message(role="user", is_reference=True, content=index.prompt(), context_section="addressing"))
    if runner.working_context and not standalone:
        planning_messages.append(Message(role="user", content=runner.working_context, is_reference=True, context_section="working"))
    if request is not None:
        label = "【本轮群聊消息】\n" if optional_participation else "【本轮请求】\n"
        planning_messages.append(replace(request, content=label + request.content))
    if runner.reply_policy and runner.reply_policy.text_before_media:
        async def render_intro(description: str = ""):
            from .utils import clean_response
            from .reply_policy import finalize_reply_text
            prompts = [*instructions, Message("system", policy.system_hint(), context_section="reply_policy"),
                       Message("system", "媒体已准备好，接下来由系统发送。写一句简短引言。"),
                       *_social_history(background), *self_context]
            if description:
                prompts.append(Message("user", "本次准备发送的媒体内容：\n" + description,
                                       is_reference=True, context_section="handoff"))
            if request is not None:
                prompts.append(Message("user", request.content))
            intro = await manager._chat_impl(
                prompts,
                model=model, role="chat", caller=caller + ":intro", session_id=session_id,
                allow_fallback=allow_fallback, required_tool=None, media_followup=False,
            )
            intro.agent_run = runner
            return finalize_reply_text(clean_response(intro)), intro
        runner.render_media_intro = render_intro

    plan = await manager._chat_impl(
        planning_messages, model=None, role="planner", caller=caller + ":plan",
        session_id=session_id, allow_fallback=allow_fallback,
        required_tool=required_tool, media_followup=media_followup, tools_enabled=True,
        output_schema=execution_plan_schema(
            allow_format=bool(allow_format),
            allow_addressing=addressing is not None,
        ),
    )
    media_failure = isinstance(plan, MediaFailureResponse)
    if runner.media_delivered:
        followup = media_followup if runner.text_parts is None else runner.text_parts > 0
        if not followup or runner.render_media_intro is not None:
            if runner.delivered_intro and (first := response_stage(plan)):
                runner.model_path = [first, runner.delivered_intro[1]]
            return ChatResponse("", usage=getattr(plan, "usage", None))
    if not str(plan).strip():
        return plan
    runner.planning_result = str(plan)[:4000]
    # Keep the planner's selected originals available to follow-ups. The rest
    # are candidates only. User-visible citations are recorded at delivery.
    if runner.injected_memories:
        from .source_links import citation_tokens
        selected = citation_tokens(runner.planning_result, {})
        for item in runner.injected_memories:
            if item.get("kind") == "messages" and item["id"] in selected and not item.get("invalidated_by"):
                runner.evidence.setdefault(item["id"], {**item, "stage": "selected", "read_state": "excerpt"})
    await runner.checkpoint()
    await runner.validate_scope()
    if optional_participation and not runner.should_reply:
        general_logger.info("[群聊参与] 执行规划选择旁听，跳过本轮文字生成")
        return ChatResponse("", usage=getattr(plan, "usage", None))
    can_attach = allow_format and runner.text_parts != 0 and not runner.media_delivered and not media_failure
    chosen = (policy.requested_format or runner.reply_format) if can_attach else "text"
    auto_layout = can_attach and chosen == "text" and not policy.requested_format
    if policy:
        runner.reply_policy = policy.resolve(mode=runner.reply_mode, text_parts=runner.text_parts,
                                             reply_format=chosen, required_tool=required_tool)
    long_reply = chosen != "text" or (runner.reply_policy and runner.reply_policy.detailed)
    draft = "" if runner.identity_verdict else runner.answer_draft
    rendering_messages = instructions.copy()
    if addressing is not None:
        allow_inline = not runner.media_delivered and runner.reply_policy.reply_format == "text"
        rendering_messages.append(Message(role="system", content=addressing.rendering_hint(allow_inline=allow_inline),
                                          context_section="addressing"))
    if runner.reply_policy:
        final_hint = runner.reply_policy.system_hint()
        if auto_layout and not runner.reply_policy.tiny and (long_reply or runner.reply_format_choice != "text"):
            final_hint += "按本轮原话决定需要交付什么，交接中无关的长篇材料略过。确需长文时，首行给简短结论，空一行再写完整正文。"
        if long_reply:
            final_hint += (
                "用户指定的长度和原文要求优先。未指定字数时，讲清就收。创作由你独立展开，调查数据和可用代码按需保留。"
            )
        rendering_messages.append(Message("system", final_hint, context_section="reply_policy"))
    if runner.response_mode in {"social", "mixed"}:
        rendering_messages.extend(_social_history(background, handoff=True))
    if runner.response_mode in {"social", "mixed"} or (policy and policy.implicit_followup):
        # Keep the pointed-to turn for a factual clarification, not the whole timeline.
        rendering_messages.extend(m for m in background if m.context_section == "thread")
    rendering_messages.extend([
        Message(role="system", content=RENDERING_STYLE, context_section="long_reply" if long_reply else None),
        Message(role="system", context_section="handoff", content=build_rendering_handoff(
            str(plan), response_mode=runner.response_mode,
            requirements=runner.reply_requirements, answer_draft=draft,
            identity=bool(runner.identity_verdict),
        ) + ("\n本轮已执行媒体操作。" if runner.media_delivered else "")),
    ])
    if media_failure:
        rendering_messages.append(Message(role="system", content=(
            "用一句群聊口语说明交接里的失败原因，讲清发生在哪一步，说完就停。"
        )))
    rendering_messages.extend(self_context)
    if request is not None:
        label = "群聊触发消息：" if optional_participation else "用户本轮问题："
        rendering_messages.append(Message(role="user", content=label + request.content))
    runner.render_started_at = time.monotonic()
    try:
        result = await manager._chat_impl(
            rendering_messages, model=model, role="chat", caller=caller + ":render",
            session_id=session_id, allow_fallback=allow_fallback,
            required_tool=None, media_followup=False,
        )
    except Exception:
        if runner.media_delivered:
            await runner.validate_scope()
            return ChatResponse("", usage=getattr(plan, "usage", None))
        raise
    render_usage = getattr(result, "usage", None)
    rendered = str(result).strip()
    if auto_layout:
        from .reply_documents import overflow_layout
        if layout := overflow_layout(rendered):
            runner.reply_policy = replace(runner.reply_policy, reply_format=layout, text_parts=1)
    invalid_explanation = media_failure and (not rendered or rendered == INVALID_REPLY
                                             or rendered.startswith(("{", "[", "```")))
    if invalid_explanation:
        raise ValueError("chat 未生成可投递的媒体失败说明")
    # Keep the two selected models together. Concurrent calls cannot be paired by time.
    if rendered and (first := response_stage(plan)) and (last := response_stage(result)):
        runner.model_path = [first, last]
    result.usage = _add_usage(getattr(plan, "usage", None) or {}, render_usage or {})
    return result
