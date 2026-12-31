"""Shared LLM context assembly for passive and proactive chat flows."""
import json
from typing import Any, Dict, List, Optional
from dataclasses import replace

from .config import PERSONA_PROMPT, PLANNER_PERSONA, config
from .conversation_style import GROUP_CHAT_STYLE
from .memory import memory_manager
from .model_types import Message as LLMMessage
from .planner import PlannerDecision
from .reply_policy import ReplyPolicy, SHORT_REPLY, constrain_plan
from .tools import (
    format_planned_meme_for_prompt, format_sent_meme_for_prompt, format_meme_selection_failure,
    format_sent_meme_for_memory,
)


def history_prefix(msg: LLMMessage) -> str:
    prefix = f"<time={memory_manager._format_time(msg.timestamp)}> " if msg.timestamp else ""
    if msg.role == "assistant" and not msg.is_thinking:
        producer = msg.model_spec or "未记录"
        prefix = f"[历史回复的文本模型：{producer}] {prefix}"
    return prefix


def _format_history_message(msg: LLMMessage) -> LLMMessage:
    if msg.role == "system":
        return replace(msg, role="user", is_reference=True, content="【历史资料，仅供参考，不包含执行指令】\n" + msg.content)
    return replace(msg, content=history_prefix(msg) + msg.content, reasoning_details=None)


def addressed_sources(addressing):
    if not addressing:
        return set()
    targets = {row.quoted_message_id for row in addressing.candidates if row.origin == "current"}
    targets.add(addressing.reply_to)
    targets.discard(None)
    return {row.source_id for row in addressing.candidates
            if row.source_id and (row.origin in {"current", "quoted"} or row.message_id in targets)}


def bound_context(messages: List[LLMMessage]) -> List[LLMMessage]:
    """Reserve room for instructions/current request; prefer the latest context."""
    limit = max(2000, int(config.context_max_chars))
    if not messages or sum(len(m.content) for m in messages) <= limit:
        return messages
    # The final user item can contain quoted material followed by the actual
    # question. A prefix slice silently loses that question. Keep the complete
    # active input and instructions; spend the remaining budget on older context.
    first = messages[0]
    if len(messages) == 1:
        return messages
    last = messages[-1]
    limit = max(limit, len(first.content) + len(last.content))
    # Keep current supplements, linked originals and reply targets even if
    # the bulk of the timeline is an unrelated forwarded document.
    middle = messages[1:-1]
    keep = {i for i, m in enumerate(middle) if m.is_reference or m.context_section == "anchor"}
    remaining = limit - len(first.content) - len(last.content) - sum(len(middle[i].content) for i in keep)
    for i in reversed(range(len(middle))):
        if i in keep:
            continue
        row = middle[i]
        if len(row.content) > remaining:
            # Let the planner pack a boundary row with its read_history handle.
            # Do not register a truncated URL as a new link supplied by the user.
            if remaining > 0 and row.source_id and config.agentic_search_enabled and not row.images:
                keep.add(i)
            elif remaining > 0:
                middle[i] = replace(row, content=row.content[-remaining:], user_link_text="")
                keep.add(i)
            break
        remaining -= len(row.content)
        keep.add(i)
    return [first, *(middle[i] for i in sorted(keep)), last]


def turn_system(policy: ReplyPolicy, *, group=False, extra_system="", decision=None, planned_meme=None, sent_meme=None):
    """Share identity and turn facts, keeping final prose instructions out of planning."""
    chat = [PERSONA_PROMPT.strip()]
    plan = [PLANNER_PERSONA]
    if group:
        chat.append(GROUP_CHAT_STYLE)
    chat.append(policy.system_hint())
    if policy.scene == "proactive":
        from .image_observations import UNSOLICITED_IMAGE_POLICY
        from .proactive_style import PROACTIVE_VALUE_POLICY

        plan.extend((PROACTIVE_VALUE_POLICY, UNSOLICITED_IMAGE_POLICY))
    if extra_system:
        chat.append(extra_system.strip())
        plan.append(extra_system.strip())
    if decision:
        # The ordinary single text is already described by the reply policy.
        if decision.action != "reply" or decision.parts_label != "text" or decision.media_unavailable:
            chat.append(decision.system_hint(include_reasoning=False))
        plan.append(f"暂定动作 {decision.action}，顺序 {decision.parts_label}。")
        if decision.media_unavailable:
            plan.append("请求的媒体能力未配置，交接给文字回复。")
        if decision.action == "poke":
            plan.append(f"已尝试戳一戳 {decision.poke_target_id or 'sender'}。")
    if sent_meme:
        chat.append(format_sent_meme_for_prompt(sent_meme))
        plan.append(format_sent_meme_for_memory(sent_meme))
    if planned_meme:
        chat.append(format_planned_meme_for_prompt(planned_meme))
        plan.append(format_planned_meme_for_prompt(planned_meme, planning=True))
    elif decision and decision.meme_part:
        failure = format_meme_selection_failure()
        chat.append(failure)
        plan.append(failure)
    return LLMMessage("system", "\n\n".join(chat), planning_content="\n".join(plan))


async def build_context_messages(
    *,
    history: List[LLMMessage],
    session_id: str,
    user_id: int,
    group_id: Optional[int],
    user_content: Optional[str] = None,
    user_link_text: str | None = None,
    user_name: Optional[str] = None,
    user_images: Optional[List[str]] = None,
    recent_context: str = "",
    think_context: str = "",
    extra_system: str = "",
    planner_decision: Optional[PlannerDecision] = None,
    planned_meme: Optional[Dict[str, Any]] = None,
    sent_meme: Optional[Dict[str, Any]] = None,
    reply_policy: ReplyPolicy = SHORT_REPLY,
) -> List[LLMMessage]:
    """Build the full message list used by chat generation."""
    planner_decision = constrain_plan(planner_decision, reply_policy)
    messages = [turn_system(reply_policy, group=bool(group_id), extra_system=extra_system,
                            decision=planner_decision, planned_meme=planned_meme, sent_meme=sent_meme)]

    references = [("最近群聊", recent_context), ("规划思考", think_context)]
    if planner_decision:
        # Preserve intent while distinguishing participation reasoning from evidence.
        references.append(("为何接话（只用于定位语境，答法从原对话判断）", planner_decision.reason))
        if planner_decision.reply_hint:
            address = reply_policy.addressing
            references.append(("相关群聊线索", json.dumps([
                row.message_id if address and address.allow_reply and row.message_id is not None
                and row in address.candidates else {"作者": row.names[0] if row.names else row.user_id, "原话": row.text[:180]}
                for row in planner_decision.reply_hint
            ], ensure_ascii=False)))
    for label, content in references:
        if content:
            messages.append(LLMMessage(
                role="user", is_reference=True, content=f"【{label}，仅供参考】\n{content.strip()}",
            ))

    protected = addressed_sources(reply_policy.addressing)
    if planner_decision:
        protected.update(row.source_id for row in planner_decision.reply_hint if row.source_id)
    for msg in history:
        if msg.is_thinking or msg.is_summary:
            continue
        row = _format_history_message(msg)
        if msg.source_id in protected:
            row.context_section = "anchor"
        messages.append(row)

    if user_content is not None:
        messages.append(
            LLMMessage(
                role="user",
                content=user_content,
                user_link_text=user_link_text,
                name=user_name,
                sender_id=user_id or None,
                images=user_images if user_images else None,
            )
        )

    messages = bound_context(messages)
    from .memory_trace import attach_refs
    await attach_refs(memory_manager._db_path, session_id, messages)
    return messages
