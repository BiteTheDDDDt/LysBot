"""聊天处理核心逻辑"""
import asyncio
import json
from collections import OrderedDict
from typing import Optional
from dataclasses import dataclass, field
from datetime import datetime

from nonebot import on_message, logger
from nonebot.adapters.onebot.v11 import (
    Bot,
    GroupMessageEvent,
    PrivateMessageEvent,
    MessageEvent,
)
from nonebot.exception import FinishedException
from nonebot.rule import Rule

from .models import ModelTurnTimeout, model_manager, Message as LLMMessage
from .memory import memory_manager
from .interaction import DecisionTrace, end_wait, track_decision
from .config import config
from .context_builder import build_context_messages
from .reply_policy import (
    constrain_plan, current_request_text, finalize_reply_text,
    select_reply_policy,
)
from src.onebot_accounts import group_bot_ids, group_is_muted

from .planner import PlannerDecision, execute_planned_side_effect, plan_chat_action
from .qq_addressing import MessageTarget, QQAddressing
from .proactive import proactive_manager
from .repeat import repeat_manager
from .turns import is_meme_only, make_turn_sender, prepare_planned_meme, send_response_turn
from .utils import clean_response
from .conversation import (
    TurnSuperseded, current_generation, ensure_current_session, ensure_send_allowed,
    serialized_turn, session_key, session_scope,
)
from .agent_runner import DeliveryUncertain, deliver_reply as _deliver_agent_reply
from .incoming import (
    ResolvedIncomingMessage, format_sender_name, resolve_incoming_message, user_link_text,
    object_value, segment_type_and_data, as_segment_list, clear_mention_cache,
)
from .image_references import ImageReference, image_reference_store, reference_marker


REQUEST_FAILURE = "刚才没处理成功，可以再发一次。"
IMAGE_FAILURE = "这次没能读到图片，可以重新发一下。"
MISSING_IMAGE_GUIDANCE = "按每条消息的原始图片编号回答可见内容，简短指出需要重发的图片编号。"


async def _send_request_notice(bot, event, group_id, text, *, requests_image=False):
    ensure_send_allowed(group_id)
    try:
        receipt = await bot.send(event, text)
        if group_id and requests_image:
            from . import followups
            message_id = _get_event_message_id(receipt)
            followups.answered(group_id, text, direct=True, requested_image_from=event.user_id,
                               source_ids=_current_source_ids([event]),
                               message_ids=(message_id,) if message_id is not None else ())
        return _get_event_message_id(receipt)
    except Exception as error:
        logger.warning(f"[聊天反馈] 发送失败 group={group_id}: {type(error).__name__}")


async def _plan_chat_request(bot, event, *, group_id, is_direct, **kwargs) -> Optional[PlannerDecision]:
    notice_id = None
    try:
        decision = await plan_chat_action(group_id=group_id, is_direct=is_direct, **kwargs)
    except Exception as error:
        logger.warning(f"[聊天规划] 本轮结束 group={group_id}: {type(error).__name__}")
        decision = None
        if is_direct:
            notice_id = await _send_request_notice(bot, event, group_id, REQUEST_FAILURE)
    # Terminal plans and waits never enter the delivery path. A replan replaces the wait.
    if group_id and (decision is None or not decision.should_continue):
        trace = DecisionTrace(f"group_{group_id}", kwargs.get("current_source_ids"),
                              mode="direct" if is_direct else "followup")
        trace.plan(decision)
        if notice_id is not None:
            trace.data["notice_message_id"] = notice_id
        await trace.save()
    return decision


async def _send_research_progress(bot, event, text, user_id, group_id, *, payload=None):
    ensure_send_allowed(group_id)
    receipt = await _deliver_agent_reply(text, str(text), lambda: bot.send(event, str(text) if payload is None else payload),
                                         bot=bot, group_id=group_id)
    await memory_manager.add_message(0 if group_id else user_id, "assistant", "[检索进展，非最终结论] " + text, group_id, model_spec=getattr(text, "model_spec", None))
    return receipt


def _with_faces(text: str, faces: list[str]) -> str:
    return f"{text.rstrip()} [收到QQ表情：{'，'.join(faces)}]".strip() if faces else text


# ===== 消息聚合缓冲区 =====
@dataclass
class PendingMessage:
    """待处理的消息"""
    user_id: int
    sender_name: str
    message: str
    event: GroupMessageEvent
    group_message_order: int = 0
    images_base64: list = field(default_factory=list)
    faces: list = field(default_factory=list)
    planner_decision: Optional[PlannerDecision] = None

    @property
    def directed_to_bot(self) -> bool:
        text = getattr(self.event, "get_plaintext", lambda: self.message)()
        return _group_message_direction(self.event, text)[0]

    @property
    def requested(self) -> bool:
        return self.directed_to_bot or bool(getattr(self.event, "_llm_image_followups", None))


@dataclass
class AggregationBuffer:
    """聚合缓冲区"""
    messages: list[PendingMessage] = field(default_factory=list)
    task: Optional[asyncio.Task] = None
    first_received_at: float = 0.0
    last_received_at: float = 0.0
    wakeup: asyncio.Event = field(default_factory=asyncio.Event)
    pending_images: set[tuple[float, int]] = field(default_factory=set)

    def update_window(self):
        if self.messages:
            now = asyncio.get_running_loop().time()
            self.first_received_at = getattr(self.messages[0].event, "_llm_received_at", now)
            self.last_received_at = getattr(self.messages[-1].event, "_llm_received_at", now)

    def first_requested(self) -> int | None:
        return next((i for i, item in enumerate(self.messages) if item.requested), None)


# 群消息聚合缓冲区：{group_id: AggregationBuffer}
aggregation_buffers: dict[int, AggregationBuffer] = {}


def _release_image_slot(group_id, slot):
    buffer = aggregation_buffers.get(group_id)
    if not buffer or slot not in buffer.pending_images:
        return
    buffer.pending_images.remove(slot)
    buffer.wakeup.set()
    if not buffer.messages and not buffer.pending_images and buffer.task is None:
        aggregation_buffers.pop(group_id, None)


def _reserve_image_slot(event):
    # The listener and the reply matcher run separately. Keep an in-flight
    # image in the same window as ready text, even if the text finished first.
    group_id, arrival = event.group_id, event._llm_received_at
    buffer = aggregation_buffers.setdefault(group_id, AggregationBuffer())
    slot = (arrival, id(event))
    buffer.pending_images.add(slot)
    buffer.wakeup.set()
    # The matcher may not run (e.g. a mute). Never retain an orphaned slot.
    asyncio.get_running_loop().call_at(arrival + config.aggregation_max_wait_seconds,
                                      _release_image_slot, group_id, slot)


# A new request can replace its own wait, not another speaker's.
WaitKey = tuple[int, frozenset[int]]
planner_wait_tasks: dict[WaitKey, asyncio.Task] = {}

# Arrival order is fixed before image downloads or any other awaited work.
group_message_orders: dict[int, int] = {}
_latest_direct: dict[int, OrderedDict[int, int]] = {}
GROUP_MESSAGE_ORDER_CACHE_SIZE = 500
# How much recent group chatter the passive planner reads when re-checking.
REPLY_JUDGE_WINDOW_SECONDS = 120


def _cancel_planner_wait(group_id: int, authors: frozenset[int] | None = None) -> None:
    """Only a group-wide pause cancels every speaker's wait."""
    keys = [(group_id, authors)] if authors is not None else [key for key in planner_wait_tasks if key[0] == group_id]
    for key in keys:
        task = planner_wait_tasks.pop(key, None)
        if task and not task.done() and task is not asyncio.current_task():
            task.cancel()


def _release_planner_wait(key: WaitKey) -> None:
    if planner_wait_tasks.get(key) is asyncio.current_task():
        planner_wait_tasks.pop(key)


def pause_group_replies(group_id: int) -> None:
    """Drop pending speech without erasing received messages or confirmed deliveries."""
    from . import followups
    from .conversation import invalidate
    invalidate(session_key(0, group_id))
    _cancel_planner_wait(group_id)
    proactive_manager.cancel_wait(group_id)
    followups.windows.pop(group_id, None)


async def _resume_after_planner_wait(
    *,
    bot: Bot,
    event: GroupMessageEvent,
    message: str,
    images_base64: list,
    faces: list,
    initial_decision: PlannerDecision,
) -> None:
    """Sleep as planned, then re-run Planner with the latest group context."""
    group_id = event.group_id
    key = (group_id, frozenset((event.user_id,)))
    loop = asyncio.get_running_loop()
    started_at = loop.time()
    decision = initial_decision
    max_total = max(1, int(config.planner_wait_max_seconds))
    max_replans = max(1, int(config.planner_wait_max_replans))
    mode = "direct" if _group_message_direction(event, event.get_plaintext())[0] else "followup"

    try:
        for replan_index in range(1, max_replans + 1):
            remaining = max_total - (loop.time() - started_at)
            if remaining <= 0:
                logger.info(
                    f"[被动发言] 群 {group_id} wait 累计达到 {max_total}s，结束本轮"
                )
                await end_wait(f"group_{group_id}", _current_source_ids([event]), mode, decision, "not_sent")
                return
            delay = min(float(decision.wait_delay_seconds), remaining)
            logger.info(
                f"[被动发言] 群 {group_id} wait {delay:.1f}s 后重规划 "
                f"({replan_index}/{max_replans})"
            )
            await asyncio.sleep(delay)
            ensure_send_allowed(group_id)

            recent_context = proactive_manager.get_recent_messages_text(
                group_id,
                REPLY_JUDGE_WINDOW_SECONDS,
            )
            direct, elsewhere = _group_message_direction(event, event.get_plaintext())
            anchors, followup_context, represented = _followup_inputs(group_id, [event]) if not direct else ((), "", {})
            if not direct and (elsewhere or not anchors):
                await _skip_group_events(group_id, [event], "等待期间接话窗口已结束或另有对象")
                return
            decision = await _plan_chat_request(
                bot, event,
                session_id=f"group_{group_id}",
                group_id=group_id,
                current_message=_planner_message(event, message),
                current_targets=_event_message_targets(event, message),
                bot_self_id=str(getattr(bot, "self_id", "")),
                recent_context=recent_context,
                mode="passive",
                is_direct=direct,
                followup_context=followup_context,
                followup_anchors=anchors,
                represented=represented, replan=True,
                current_source_ids=_current_source_ids([event]),
                has_images=bool(images_base64),
                faces=faces,
                default_action="reply" if direct else "silent",
            )
            if decision is None:
                return
            if decision.action == "wait":
                continue
            if not decision.should_continue:
                logger.info(
                    f"[被动发言] 群 {group_id} wait 重规划 action={decision.action}，结束本轮"
                )
                return

            logger.info(
                f"[被动发言] 群 {group_id} wait 重规划 action={decision.action}，继续执行"
            )
            # From here the serialized conversation owns the work. A newer
            # message may cancel a waiting plan, but must not cancel execution.
            _release_planner_wait(key)
            await handle_single_chat(
                bot,
                event,
                message,
                images_base64,
                faces,
                decision,
            )
            return

        logger.info(
            f"[被动发言] 群 {group_id} wait 重规划达到 {max_replans} 次，结束本轮"
        )
        await end_wait(f"group_{group_id}", _current_source_ids([event]), mode, decision, "not_sent")
    except asyncio.CancelledError:
        if decision and decision.action == "wait":
            await end_wait(f"group_{group_id}", _current_source_ids([event]), mode, decision, "cancelled")
        logger.debug(f"[被动发言] 群 {group_id} 的 wait 被更新消息取消")
        raise
    except Exception as exc:
        logger.exception(f"[被动发言] 群 {group_id} wait 重规划失败: {exc}")
    finally:
        _release_planner_wait(key)


def _schedule_planner_wait(
    *,
    bot: Bot,
    event: GroupMessageEvent,
    message: str,
    images_base64: list,
    faces: list,
    decision: PlannerDecision,
) -> None:
    """Keep only the newest delayed passive turn for this speaker."""
    group_id = event.group_id
    key = (group_id, frozenset((event.user_id,)))
    _cancel_planner_wait(*key)
    planner_wait_tasks[key] = asyncio.create_task(
        _resume_after_planner_wait(
            bot=bot,
            event=event,
            message=message,
            images_base64=list(images_base64),
            faces=list(faces),
            initial_decision=decision,
        ),
        name=f"planner-wait-passive-{group_id}",
    )


def _get_event_message_id(event: MessageEvent) -> Optional[int]:
    message_id = object_value(event, "message_id", None)
    if message_id is None:
        return None
    try:
        return int(message_id)
    except (TypeError, ValueError):
        return None


def _event_reply(event: MessageEvent):
    resolved = getattr(event, "_llm_resolved_incoming_message", None)
    return getattr(event, "reply", None) or getattr(resolved, "reply_info", None)


def _event_message_targets(event: MessageEvent, message: str, *, user_id: int | None = None) -> tuple[MessageTarget, ...]:
    sender = getattr(event, "sender", None)
    names = tuple(name for key in ("card", "nickname") if (name := object_value(sender, key, "")))
    reply = _event_reply(event)
    quoted_message_id = _get_event_message_id(reply)
    sender_id = str(object_value(object_value(reply, "sender"), "user_id", ""))
    quoted_user_id = int(sender_id) if sender_id.isdecimal() and int(sender_id) > 0 else None
    mentioned = []
    for segment in getattr(event, "original_message", None) or getattr(event, "message", ()):
        if segment.type == "reply" and quoted_message_id is None:
            quoted_message_id = _get_event_message_id({"message_id": segment.data.get("id")})
        if segment.type == "at":
            raw_id = str(segment.data.get("qq", ""))
            if raw_id.isdecimal() and (uid := int(raw_id)) > 0 and uid not in mentioned:
                mentioned.append(uid)
    current = MessageTarget(_get_event_message_id(event), user_id if user_id is not None else event.user_id,
                            current_request_text(event, message), names, "current", quoted_message_id,
                            quoted_user_id, tuple(mentioned), source_id=getattr(event, "_llm_memory_source_id", None))
    targets = [current, *(MessageTarget(None, uid, "本轮消息原生 @ 的对象", origin="mentioned") for uid in mentioned)]
    if quoted_message_id is not None and quoted_user_id is not None:
        segments = as_segment_list(object_value(reply, "message"))
        excerpt = "".join(str(data.get("text", "")) for kind, data in map(segment_type_and_data, segments)
                          if kind == "text")
        targets.append(MessageTarget(quoted_message_id, quoted_user_id, excerpt or "本轮所引用的消息", origin="quoted"))
    return tuple(targets)


def _group_interaction(event, text):
    # OneBot may already have stripped a leading/trailing @ from event.message.
    target = _event_message_targets(event, text)[0]
    bot_ids = group_bot_ids(event.self_id)
    return {
        "message_id": target.message_id, "mentioned_user_ids": target.mentioned_user_ids,
        "has_authored_text": bool((target.text or "").strip()),
        "quoted_message_id": target.quoted_message_id, "quoted_user_id": target.quoted_user_id,
        "directed_to_bot": _group_message_direction(event, text)[0],
        "mentioned_bot": any(str(uid) in bot_ids for uid in target.mentioned_user_ids),
        "quoted_bot": str(target.quoted_user_id) in bot_ids if target.quoted_user_id else None,
    }


async def _skip_group_events(group_id, events, reason):
    trace = DecisionTrace(f"group_{group_id}", _current_source_ids(events), mode="filter")
    trace.skip(reason)
    await trace.save()


def _current_source_ids(events) -> tuple[int, ...]:
    return tuple(source_id for event in events
                 if (source_id := getattr(event, "_llm_memory_source_id", None)) is not None)


def _mark_group_message_seen(event: GroupMessageEvent) -> int:
    group_id = event.group_id
    next_order = group_message_orders.get(group_id, 0) + 1
    group_message_orders[group_id] = next_order
    event._llm_group_order = next_order
    return next_order


def _note_direct_request(event: GroupMessageEvent) -> None:
    latest = _latest_direct.setdefault(event.group_id, OrderedDict())
    order = getattr(event, "_llm_group_order", None) or _mark_group_message_seen(event)
    if order <= latest.get(event.user_id, 0):
        return
    latest[event.user_id] = order
    latest.move_to_end(event.user_id)
    if len(latest) > GROUP_MESSAGE_ORDER_CACHE_SIZE:
        latest.popitem(last=False)
    _cancel_planner_wait(event.group_id, frozenset((event.user_id,)))
    proactive_manager.cancel_wait(event.group_id)


def _build_assistant_history_text(response_text: str, sent_meme: Optional[dict]) -> str:
    from .tools import format_sent_meme_for_memory

    meme_text = format_sent_meme_for_memory(sent_meme)
    reply_text = str(response_text or "").strip()
    if meme_text and reply_text:
        return f"{meme_text}\n{reply_text}"
    if meme_text:
        return meme_text
    return str(response_text or "")


async def _finalize_immediate_tool_turn(
    user_id, group_id, *, bot=None, followup_text="", send_followup=None, trace=None,
    direct=True, anchor_id=None, closed=False,
) -> bool:
    """Record immediate media and its optional caption as one delivered turn."""
    from . import followups
    from .delivery import is_definite_send_failure
    from .tools import (
        format_sent_image_for_memory, format_sent_voice_for_memory,
        get_last_sent_image, get_last_sent_voice,
    )

    image, voice = get_last_sent_image(), get_last_sent_voice()
    media = image or voice
    if not media:
        return False

    trace = trace or DecisionTrace(session_key(user_id, group_id), (), mode="direct")
    caption = finalize_reply_text(clean_response(followup_text))
    sent_caption = ""
    caption_id = None
    interrupted = cancelled = None
    if caption and send_followup:
        try:
            receipt = await _deliver_agent_reply(
                followup_text, caption, lambda: send_followup(QQAddressing().text(caption)),
                bot=bot, group_id=group_id,
            )
            caption_id = _get_event_message_id(receipt)
            sent_caption = caption
        except asyncio.CancelledError as exc:
            # Finish bookkeeping for the media, then propagate cancellation.
            cancelled = exc
            interrupted = ("text", "unconfirmed")
        except Exception as exc:
            status = "failed" if is_definite_send_failure(exc.__cause__ or exc) else "unconfirmed"
            interrupted = ("text", status)
            logger.warning(f"[媒体回复] 收尾文字发送失败 group={group_id}: {exc}")

    trace.sent(followup_text, image=image, voice=voice, text=sent_caption, interrupted=interrupted,
               message_ids=() if caption_id is None else (caption_id,))
    media_id = _get_event_message_id(media) if media.get("delivery_status", "sent") == "sent" else None
    if group_id and (media_id is not None or sent_caption):
        # The next message can refer to either QQ receipt. Expose only visible
        # content, never generation instructions or internal tool metadata.
        summary = ""
        if media_id is not None:
            tag, content = ("图片", image.get("description")) if image else ("语音", voice.get("text"))
            summary = f"【我发了{tag}】" + " ".join((content or "").split())[:240]
        run = getattr(followup_text, "agent_run", None)
        followups.answered(
            group_id, "\n".join(filter(None, (sent_caption, summary))),
            direct=direct, closed=closed, anchor_id=anchor_id, source_ids=trace.source_ids,
            requested_image_from=getattr(run, "requested_image_from", None) if sent_caption else None,
            message_ids=tuple(mid for mid in (media_id, caption_id) if mid is not None),
        )

    memory = format_sent_image_for_memory(image) if image else format_sent_voice_for_memory(voice)
    metadata = trace.reply_interaction(media=True)
    producer = getattr(followup_text, "model_spec", None) if sent_caption else None
    if not sent_caption and metadata.get("drawing"):
        producer = image["model"]
    try:
        await memory_manager.add_message(
            0 if group_id else user_id, "assistant", "\n".join(filter(None, (memory, sent_caption))), group_id,
            model_spec=producer, interaction=metadata,
        )
    except Exception as exc:
        logger.warning(f"[媒体回复] 写入记忆失败 group={group_id}: {exc}")
    if cancelled is not None:
        raise cancelled
    return True


def _direct_followup_anchor(group_id, events, addressing):
    """Bind the next reply to the request QQ addressed, not the batch's first event."""
    from . import followups

    selected = [event for event in events if addressing.reply_to is not None
                and _get_event_message_id(event) == addressing.reply_to]
    if selected:
        quoted = followups.quoted_anchor(group_id, _get_event_message_id(_event_reply(selected[0])))
        if quoted is not None:
            return quoted
        # A separate message from the same author may carry the requested picture.
        events = [e for e in events if getattr(e, "_llm_image_followups", None)
                  and e.user_id == selected[0].user_id]
    elif len({getattr(e, "user_id", None) for e in events}) > 1:
        events = [e for e in events if e.user_id in addressing.audience]
    anchors = set()
    for event in events:
        quoted = followups.quoted_anchor(group_id, _get_event_message_id(_event_reply(event)))
        if quoted is not None:
            anchors.add(quoted)
        if getattr(event, "_llm_image_followups", None):
            anchors.update(_event_followups(event))
    return next(iter(anchors)) if len(anchors) == 1 else None


def _reply_anchor(group_id, direct, events, decision):
    if not direct:
        return decision.followup_anchor if decision else None
    if group_id:
        return _direct_followup_anchor(group_id, events, decision.addressing if decision else QQAddressing())


async def _finish_response_turn(bot, event, user_id, group_id, *, direct, response,
                                reply_policy, planner_decision, planned_meme, trace=None, source_events=()):
    """Deliver the planned reply and record whichever parts were sent."""
    trace = trace or DecisionTrace(session_key(user_id, group_id), (), mode="direct")
    run = getattr(response, "agent_run", None)
    trace.finish("not_sent", run_id=getattr(run, "id", None))
    reply_policy = getattr(response, "reply_policy", None) or reply_policy
    model_spec = getattr(response, "model_spec", None)
    anchor_id = _reply_anchor(group_id, direct, source_events or (event,), planner_decision)
    closed = bool(planner_decision and planner_decision.action == "close")

    async def send(payload):
        return await bot.send(event, payload)

    if await _finalize_immediate_tool_turn(user_id, group_id, bot=bot, followup_text=response, send_followup=send,
                                           trace=trace, direct=direct, anchor_id=anchor_id, closed=closed):
        return

    if reply_policy.optional_participation and not getattr(run, "should_reply", True):
        trace.finish("silent")
        return
    sent_ids = []
    send_text = make_turn_sender(bot, group_id, response, send, sent_ids)
    sent_turn = await send_response_turn(text=response, decision=planner_decision, planned_meme=planned_meme,
                                         send_text=send_text, reply_policy=reply_policy, group_chat=bool(group_id))
    trace.record_turn(response, sent_turn, sent_ids, planned_meme)
    if not sent_turn.sent_anything:
        return
    try:
        window = None
        if group_id:
            meme_id = _get_event_message_id(sent_turn.sent_meme)
            if meme_id is not None:
                sent_ids.append(meme_id)
            anchor = sent_turn.text_for_memory or ("【我发了一张表情包】" + (sent_turn.sent_meme.get("description") or ""))
            from . import followups
            window = followups.answered(
                group_id, anchor, direct=direct, closed=closed, anchor_id=anchor_id, message_ids=sent_ids,
                source_ids=trace.source_ids,
                requested_image_from=getattr(run, "requested_image_from", None)
                if sent_turn.sent_texts and sent_turn.all_text_sent else None,
            )
        history_text = _build_assistant_history_text(sent_turn.text_for_memory, sent_turn.sent_meme)
        stored = await memory_manager.add_message(
            0 if group_id else user_id, "assistant", history_text, group_id,
            model_spec=model_spec if sent_turn.text_for_memory else None,
            interaction=trace.reply_interaction(media=bool(sent_turn.sent_meme)),
        )
        if window:
            window.answer_source_id = getattr(stored, "source_id", None)
    except Exception as error:
        logger.error(f"回复已发送，后续记忆记录失败: {error}")


async def _report_response_failure(bot, event, user_id, group_id, *, direct, error, trace,
                                   planner_decision=None, source_events=()):
    if isinstance(error, DeliveryUncertain):
        trace.finish("unconfirmed")
        logger.warning(f"[agent_delivery] {error}")
        return
    anchor_id = _reply_anchor(group_id, direct, source_events or (event,), planner_decision)
    if await _finalize_immediate_tool_turn(user_id, group_id, trace=trace, direct=direct, anchor_id=anchor_id):
        logger.warning(f"模型后处理失败，但本轮即时媒体已经发送: {error}")
        return
    logger.error(f"模型调用或投递失败: {error}")
    notice_id = None
    if direct:
        notice = error.user_message if isinstance(error, ModelTurnTimeout) else REQUEST_FAILURE
        notice_id = await _send_request_notice(bot, event, group_id, notice)
    trace.failure("回复生成超时" if isinstance(error, ModelTurnTimeout) else "生成或发送失败", notice_id)


def _drop_current_turn_from_history(
    history: list[LLMMessage],
    events,
) -> list[LLMMessage]:
    """Only remove records known to be represented in the current prompt."""
    ids = {getattr(event, "_llm_memory_source_id", None) for event in events}
    ids.discard(None)
    return [message for message in history if message.source_id not in ids]


async def process_aggregated_messages(bot: Bot, group_id: int):
    buffer = aggregation_buffers.get(group_id)
    if not buffer or not buffer.messages:
        return
    count = max(1, int(config.aggregation_max_messages))
    first_requested = buffer.first_requested()
    # Ordinary follow-ups share a decision. Keep requested turns on their
    # existing batch budget even when several bystanders spoke first.
    count = len(buffer.messages) if first_requested is None else first_requested + count
    batch = buffer.messages[:count]
    del buffer.messages[:count]
    sid = session_key(0, group_id)
    generation = current_generation(sid)
    batch = [item for item in batch
             if getattr(item.event, "_llm_generation", generation) == generation]
    # Preserve chronological order, including A -> B -> A exchanges.
    batch.sort(key=lambda item: item.group_message_order)
    buffer.update_window()
    if batch:
        # The long-lived worker may have inherited a previous event's scope.
        # Each accepted batch retains its own arrival generation instead.
        with session_scope(sid, generation=generation):
            next_event = buffer.messages[0].event if buffer.messages else None
            collected_until = getattr(next_event, "_llm_received_at", asyncio.get_running_loop().time())
            await handle_merged_chat(bot, group_id, batch, _collected_until=collected_until)


async def delayed_process(bot: Bot, group_id: int):
    buffer = aggregation_buffers[group_id]
    loop = asyncio.get_running_loop()
    try:
        while buffer.messages:
            while True:
                quiet_deadline = buffer.last_received_at + max(0, float(config.aggregation_window))
                hard_deadline = buffer.first_received_at + max(0.1, float(config.aggregation_max_wait_seconds))
                waiting = any(arrival <= quiet_deadline for arrival, _ in buffer.pending_images)
                delay = (hard_deadline if waiting else min(quiet_deadline, hard_deadline)) - loop.time()
                if delay <= 0:
                    break
                buffer.wakeup.clear()
                try:
                    await asyncio.wait_for(buffer.wakeup.wait(), timeout=delay)
                except asyncio.TimeoutError:
                    break
            try:
                await process_aggregated_messages(bot, group_id)
            except FinishedException:
                pass
            except Exception as error:
                logger.exception(f"[消息聚合] 处理失败 group={group_id}: {error}")
    finally:
        if buffer.task is asyncio.current_task():
            buffer.task = None
        if aggregation_buffers.get(group_id) is buffer and not buffer.messages and not buffer.pending_images:
            aggregation_buffers.pop(group_id, None)


async def close_chat_tasks() -> None:
    from . import followups
    followups.windows.clear()
    tasks = [*planner_wait_tasks.values(), *(b.task for b in aggregation_buffers.values() if b.task)]
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    planner_wait_tasks.clear()
    aggregation_buffers.clear()
    _latest_direct.clear()
    image_reference_store.clear()
    clear_mention_cache()


async def add_to_aggregation_buffer(bot: Bot, event: GroupMessageEvent,
                                     message: str, images_base64: list, faces: list):
    group_id = event.group_id
    ensure_current_session()
    if not hasattr(event, "_llm_generation"):
        event._llm_generation = current_generation(session_key(event.user_id, group_id))
    buffer = aggregation_buffers.setdefault(group_id, AggregationBuffer())
    if not hasattr(event, "_llm_received_at"):
        event._llm_received_at = asyncio.get_running_loop().time()
    buffer.pending_images.discard((event._llm_received_at, id(event)))
    buffer.messages.append(PendingMessage(
        user_id=event.user_id,
        sender_name=event.sender.card or event.sender.nickname or str(event.user_id),
        message=message, event=event, group_message_order=getattr(event, "_llm_group_order", 0),
        images_base64=images_base64, faces=faces,
        # Plan the complete batch after collecting it.
        planner_decision=None,
    ))
    # Apply both the capacity limit and the batch limit in arrival order.
    buffer.messages.sort(key=lambda pm: (pm.event._llm_received_at, pm.group_message_order))
    hard_cap = max(config.aggregation_max_messages * 3, 30)
    dropped = None
    if len(buffer.messages) > hard_cap:
        # Evict ordinary candidates before a direct request or a requested upload.
        index = next((i for i, item in enumerate(buffer.messages) if not item.requested), 0)
        dropped = buffer.messages.pop(index)
        logger.warning(f"[消息聚合] 群 {group_id} 缓冲区达到上限 {hard_cap}")
    buffer.update_window()
    buffer.wakeup.set()
    if buffer.task is None or buffer.task.done():
        buffer.task = asyncio.create_task(delayed_process(bot, group_id), name=f"aggregation-{group_id}")
    if dropped:
        await _skip_group_events(group_id, [dropped.event], "消息聚合队列已满")


# ===== 消息记录 =====



# 群聊消息监听器 - 记录所有群聊消息（不阻塞，只记录）
group_message_listener = on_message(priority=5, block=False)


async def _listen_only(event: GroupMessageEvent) -> bool:
    return bool(getattr(event, "_llm_listen_only", False) or group_is_muted(event.group_id))


# Capture muted traffic before priority-1 commands, including /jrrp.
muted_group_listener = on_message(rule=Rule(_listen_only), priority=0, block=True)


def _group_message_direction(
    event: GroupMessageEvent,
    message: str,
) -> tuple[bool, bool]:
    """Return (targets_bot, targets_other_user) for one group message."""
    bot_ids = group_bot_ids(getattr(event, "self_id", ""))
    targets_other = False
    reply = _event_reply(event)
    reply_sender = object_value(object_value(reply, "sender", None), "user_id", None)
    # Quoting one's own picture can identify the image we just asked to see.
    own_image = bool(getattr(event, "_llm_image_followups", None)) and str(reply_sender) == str(event.user_id)
    targets_bot = str(reply_sender) in bot_ids
    if reply_sender and not targets_bot and not own_image:
        targets_other = True
    segment_sources = [getattr(event, "message", [])]
    original_message = getattr(event, "original_message", None)
    if original_message is not None and original_message is not event.message:
        segment_sources.append(original_message)

    for segments in segment_sources:
        for segment in segments:
            if segment.type != "at":
                continue
            if str(segment.data.get("qq", "")) in bot_ids:
                targets_bot = True
            elif not (own_image and str(segment.data.get("qq", "")) == str(event.user_id)):
                targets_other = True

    if getattr(event, "to_me", False):
        targets_bot = True
    if not targets_bot:
        targets_bot = any(
            str(message or "").startswith(word)
            for word in config.trigger_words
        )
    return targets_bot, targets_other


def _image_positions(resolved: ResolvedIncomingMessage) -> dict[str, int]:
    positions = {}
    for index, url in enumerate(resolved.image_slots, 1):
        if url:
            positions.setdefault(url, index)
    return positions


def _capture_incoming_images(event: MessageEvent, downloaded: list[tuple[str, str]]) -> list[ImageReference]:
    sid = session_key(event.user_id, getattr(event, "group_id", None))
    sender = getattr(event, "sender", {})
    name = object_value(sender, "card", "") or object_value(sender, "nickname", "") or str(event.user_id)
    resolved = getattr(event, "_llm_resolved_incoming_message", None)
    quoted_urls = set(resolved.context_image_urls) if resolved else set()
    positions = _image_positions(resolved) if resolved else {}
    references = []
    previous = {ref.base64: ref for ref in getattr(event, "_llm_image_references", [])}
    for index, (url, encoded) in enumerate(downloaded, 1):
        index = positions.get(url, index)
        source = "引用/转发图片" if url in quoted_urls else "附图"
        label = previous[encoded].label if encoded in previous else (
            f"{name}(QQ:{event.user_id}) 消息{getattr(event, 'message_id', '?')} {source}{index}"
        )
        ref = image_reference_store.remember(sid, encoded, label)
        references.append(ref)
    event._llm_image_references = references
    return references


def _current_image_references(event: MessageEvent, images: list[str]) -> list[ImageReference]:
    references = getattr(event, "_llm_image_references", [])
    if [ref.base64 for ref in references] == images:
        return references
    return _capture_incoming_images(event, [("", encoded) for encoded in images])


def _missing_image_references(event: MessageEvent, images: list[str]) -> bool:
    resolved = getattr(event, "_llm_resolved_incoming_message", None)
    return bool(resolved and (resolved.unavailable_images or len(resolved.image_urls) > len(images)))


def _image_reference_text(references: list[ImageReference]) -> str:
    return "\n".join(f"{reference_marker(ref)} {ref.label}" for ref in references)


def _planner_message(event, message: str) -> str:
    observation = getattr(event, "_llm_planner_observation", "")
    return f"{message}\n[图片自动识别，仅作背景：{observation}]" if observation else message


def _group_image_context(event: MessageEvent, images: list[str]) -> str:
    references = _current_image_references(event, images)
    slots = getattr(event, "_llm_image_slots", None)
    if not slots:
        return _image_reference_text(references)
    by_image = {ref.base64: ref for ref in references}
    return "\n".join(
        f"图片{index}: {reference_marker(by_image[encoded])} {by_image[encoded].label}"
        if encoded in by_image else f"图片{index}: 未能读取"
        for index, encoded in enumerate(slots, 1)
    )


_incoming_tasks: set[asyncio.Task] = set()
_incoming_image_tasks: set[asyncio.Task] = set()


def _start_incoming_task(coroutine, *, image_work: bool = False) -> asyncio.Task:
    task = asyncio.create_task(coroutine, name="incoming-enrichment")
    _incoming_tasks.add(task)
    if image_work:
        _incoming_image_tasks.add(task)

    def finished(done):
        _incoming_tasks.discard(done)
        _incoming_image_tasks.discard(done)
        if not done.cancelled() and (error := done.exception()):
            logger.warning(f"[入站补充] 后台处理失败: {type(error).__name__}: {error}")
    task.add_done_callback(finished)
    return task


async def close_incoming_tasks() -> None:
    tasks = list(_incoming_tasks)
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


@muted_group_listener.handle()
@group_message_listener.handle()
async def record_group_message(bot: Bot, event: GroupMessageEvent):
    sid = session_key(event.user_id, event.group_id)
    event._llm_generation = getattr(event, "_llm_generation", current_generation(sid))
    with session_scope(sid, generation=event._llm_generation):
        try:
            ensure_current_session()
            await _record_group_message(bot, event)
        except TurnSuperseded:
            event._llm_record_obsolete = True


def _slash_message(event: MessageEvent) -> bool:
    # Only the sender's own text matters, before expanding replies and forwards.
    return event.get_plaintext().lstrip().startswith("/")


async def _record_group_message(bot: Bot, event: GroupMessageEvent):
    """记录群聊中的所有消息到记忆中"""
    user_id = event.user_id
    group_id = event.group_id

    # 防御：某些 OneBot 适配器会把 bot 自己发的消息也以 message 事件回灌，
    # 这会污染记忆 + 干扰复读计数。直接短路。
    if str(user_id) == str(event.self_id):
        return
    # The priority-0 listener still archives traffic during a group mute.
    if _slash_message(event) and not await _listen_only(event):
        return
    _mark_group_message_seen(event)
    # Freeze the conversation that existed on arrival, before any awaited work.
    # A proactive reply to this event must not make the same event its own followup.
    from . import followups
    event._llm_followup_snapshot = followups.snapshot(group_id)
    event._llm_followup_sources = followups.answer_sources(group_id)
    requested_images = followups.snapshot(group_id, requested_image_from=user_id)
    event._llm_received_at = asyncio.get_running_loop().time()

    # Persist arrival order before reference expansion, downloads or model calls.
    raw_sender_name = event.sender.card or event.sender.nickname or str(user_id)
    sender_name = format_sender_name(raw_sender_name)
    raw_text = event.get_plaintext().strip()
    if _group_message_direction(event, raw_text)[0]:
        _note_direct_request(event)
    segments = event.message if raw_text else getattr(event, "original_message", None) or event.message
    kinds = {segment_type_and_data(seg)[0] for seg in as_segment_list(segments)}
    if not raw_text and not kinds:
        return
    placeholders = {"image": "[收到图片，等待识别]", "forward": "[收到合并转发，等待展开]",
                    "reply": "[引用消息，等待展开]", "face": "[收到QQ表情]", "at": "[收到提及消息]"}
    raw_body = " ".join([raw_text, *(text for kind, text in placeholders.items() if kind in kinds)]).strip()
    initial_content = f"【群员-{sender_name}】 {raw_body}"
    event_time = getattr(event, "time", None)
    received_at = (datetime.fromtimestamp(event_time) if isinstance(event_time, (int, float))
                   else datetime.now()).isoformat()
    stored_message = await memory_manager.add_message(
        0, "user", initial_content, group_id, name=sender_name, sender_id=user_id, timestamp=received_at,
        interaction=_group_interaction(event, raw_text),
    )
    ensure_current_session()
    event._llm_memory_source_id = getattr(stored_message, "source_id", None)

    # OneBot reply/forward 只在这里展开一次；后续响应 matcher 复用事件缓存。
    resolved = await resolve_incoming_message(bot, event)
    ensure_current_session()
    plain_message = resolved.plain_text
    message = resolved.compose()
    event._llm_image_followups = requested_images if resolved.image_slots else {}
    is_to_bot, directed_at_other = _group_message_direction(event, plain_message)
    if directed_at_other:
        event._llm_image_followups = {}
    if directed_at_other and not is_to_bot and _eligible_event_followup(event):
        followups.skip(group_id, _event_followups(event))
    image_urls = resolved.image_urls

    # Non-directed pictures enrich their original row in the background. Direct
    # questions still wait for observations before planner/chat consume them.
    followup_input = plain_message.strip() or event._llm_image_followups
    if image_urls and not is_to_bot and not (followup_input and _eligible_event_followup(event, directed_at_other)):
        if len(_incoming_image_tasks) >= max(1, config.incoming_image_max_pending):
            content = f"【群员-{sender_name}】 {message} [图片暂未识别：后台繁忙]".strip()
            if stored_message is not None:
                updated = await memory_manager.enrich_message(
                    0, stored_message, content, group_id, interaction=_group_interaction(event, plain_message))
                ensure_current_session()
                if not updated:
                    return
            await _skip_group_events(group_id, [event], "图片处理队列已满")
            return
        _start_incoming_task(
            _complete_group_record(bot, event, resolved, stored_message, sender_name), image_work=True,
        )
        return
    if image_urls and not await _listen_only(event):
        _reserve_image_slot(event)
    await _complete_group_record(bot, event, resolved, stored_message, sender_name)


async def _complete_group_record(bot, event, resolved, stored_message, sender_name):
    from .conversation import session_scope, ensure_current_session
    with session_scope(session_key(event.user_id, event.group_id)):
        await _enrich_group_record(bot, event, resolved, stored_message, sender_name)
        ensure_current_session()


async def _enrich_group_record(bot, event, resolved, stored_message, sender_name):
    from .conversation import ensure_current_session

    user_id, group_id = event.user_id, event.group_id
    plain_message, message = resolved.plain_text, resolved.compose()
    is_to_bot, directed_at_other = _group_message_direction(event, plain_message)
    direct_image_urls = set(resolved.direct_image_urls)

    downloaded_images = await _download_event_images(event, resolved)
    images_base64 = [b64 for _, b64 in downloaded_images]
    references = _current_image_references(event, images_base64)

    faces = resolved.faces

    # 忽略空消息（没有文字、没有图片、没有表情）
    if not message and not resolved.image_slots and not faces:
        await _skip_group_events(group_id, [event], "没有可处理的消息内容")
        return


    # 构建完整消息内容
    body = message
    formatted_content = f"【群员-{sender_name}】 {body}"
    if resolved.image_slots and not images_base64 and not body:
        formatted_content = f"【群员-{sender_name}】 [图片下载失败]"

    has_meme_image = False
    # 如果有图片，识别图片内容（同时顺手判定是否表情包并入库）
    if images_base64:
        from .memes import meme_manager
        image_descriptions = {}
        background = not is_to_bot and not getattr(event, "_llm_image_followups", None)
        analyses = await asyncio.gather(*(
            model_manager.analyze_image_for_meme(encoded, session_id=f"group_{group_id}", background=background)
            for _, encoded in downloaded_images
        ), return_exceptions=True)
        ensure_current_session()
        for idx, (url, img_b64) in enumerate(downloaded_images):
            ensure_current_session()
            try:
                meta = analyses[idx]
                if isinstance(meta, BaseException):
                    raise meta
                # Keep the vision transcript intact. Only meme storage needs a short label.
                desc = (meta.get("description") or "").strip()
                if not desc:
                    logger.warning(f"[图片识别] 空描述，已忽略: group_id={group_id}, index={idx}")
                    continue
                ref = image_reference_store.remember(
                    session_key(user_id, group_id), img_b64, f"{references[idx].label}：{desc}",
                )
                references[idx] = ref
                image_descriptions[url] = (reference_marker(ref), desc)
                is_direct_image = url in direct_image_urls
                classified_meme = (meta.get("is_meme") and meta.get("topic")
                                   and meta.get("meme_kind") in {"reaction", "joke"})
                if not classified_meme and meta.get("random_eligible") is False:
                    import base64 as _b64
                    await meme_manager.update_random_eligibility(
                        _b64.b64decode(img_b64), meta["random_eligible"],
                        classification=meta,
                    )
                if is_direct_image and meta.get("is_meme"):
                    has_meme_image = True
                # 表情包采集
                if classified_meme:
                    try:
                        import base64 as _b64
                        raw = _b64.b64decode(img_b64)
                        ext = "jpg"
                        if url:
                            low = url.lower().split("?")[0]
                            for cand in ("png", "gif", "webp", "jpeg", "jpg"):
                                if low.endswith(f".{cand}"):
                                    ext = "jpeg" if cand == "jpeg" else cand
                                    break
                        await meme_manager.add_meme(
                            image_data=raw,
                            topic=meta["topic"],
                            description=desc,
                            source_url=url,
                            source_user_id=user_id,
                            source_group_id=group_id,
                            ext=ext,
                            random_eligible=meta.get("random_eligible"),
                            meme_kind=meta.get("meme_kind"),
                            classification_reason=meta.get("classification_reason", ""),
                            text_sentence_count=meta.get("text_sentence_count"),
                            existing_only=not is_direct_image,
                        )
                    except Exception as e:
                        logger.warning(f"[meme] 入库失败: {e}")
            except Exception as e:
                logger.warning(f"[图片识别] 失败，已忽略该图片: group_id={group_id}, index={idx}, error={e}")
        if image_descriptions:
            observations = [(index, *image_descriptions[url])
                            for index, url in enumerate(resolved.image_slots, 1) if url in image_descriptions]
            desc_text = "\n".join(
                f"图片{index}（自动识别，仅作背景）: {marker} {desc}" for index, marker, desc in observations
            )
            # The participation prompt omits this row from history. Carry its
            # observations with the author's own message, not the QQ targets.
            limit = 240 // len(observations)
            event._llm_planner_observation = "；".join(
                f"图{index} {' '.join(desc.split())[:limit]}" for index, _, desc in observations
            )
            no_caption = "[未附文字]" if getattr(event, "_llm_image_followups", None) else "[仅分享图片，未提出问题]"
            formatted_content = f"[{sender_name}] {desc_text}\n\n用户消息: {body or no_caption}"
        elif not body and not faces:
            formatted_content = f"【群员-{sender_name}】 [图片识别失败]"

    unmentioned_refs = [ref for ref in references if reference_marker(ref) not in formatted_content]
    if unmentioned_refs:
        formatted_content += "\n" + _image_reference_text(unmentioned_refs)

    formatted_content = _with_faces(formatted_content, faces)

    # 群聊使用 user_id=0 表示群组会话，而不是发送者的 user_id
    logger.info(f"[群聊记忆] 记录消息: group_id={group_id}, sender={sender_name}, msg={formatted_content[:50]}...")
    ensure_current_session()
    if stored_message is not None and formatted_content != stored_message.content:
        updated = await memory_manager.enrich_message(
            0, stored_message, formatted_content, group_id, interaction=_group_interaction(event, plain_message))
        ensure_current_session()
        if not updated:
            return
    logger.info(f"[群聊记忆] 消息已保存")
    ensure_current_session()
    if await _listen_only(event):
        await _skip_group_events(group_id, [event], "群内处于只听状态")
        return

    from .image_observations import unsolicited_view
    proactive_content = unsolicited_view(formatted_content)
    proactive_manager.add_recent_message(
        group_id, proactive_content, user_id, _get_event_message_id(event), sender_name=sender_name,
        directed=is_to_bot or directed_at_other, arrived_at=getattr(event, "_llm_received_at", None),
        source_id=getattr(event, "_llm_memory_source_id", None),
    )

    if is_to_bot or ((plain_message.strip() or getattr(event, "_llm_image_followups", None))
                     and _eligible_event_followup(event, directed_at_other)):
        # The passive planner owns the result, including requested pictures.
        return
    if (resolved.image_slots and not plain_message.strip()) or has_meme_image:
        await _skip_group_events(group_id, [event], "未主动评论表情包" if has_meme_image else "未主动评论纯图片")
        return
    buffer = aggregation_buffers.get(group_id)
    if plain_message.strip() and not directed_at_other and buffer and any(pm.directed_to_bot for pm in buffer.messages):
        await _skip_group_events(group_id, [event], "已有直接请求在聚合，本条仅作旁文候选")
        return
    plain_only = not directed_at_other and all(
        segment_type_and_data(segment)[0] == "text" for segment in as_segment_list(event.message)
    )
    repeat = plain_only and repeat_manager.is_candidate(group_id, plain_message, user_id)
    # A caption and its image arrive together. The planner needs the same
    # bounded visual background it already sees for a caption sent just after a picture.
    trigger_content = proactive_content
    if resolved.image_urls and plain_message.strip():
        trigger_content = unsolicited_view(formatted_content, include_observation=True)
    await proactive_manager.try_proactive(
        bot, group_id, trigger_content, user_id, request_text=plain_message, _recorded=True,
        current_targets=_event_message_targets(event, plain_message),
        source_id=getattr(event, "_llm_memory_source_id", None), repeat_candidate=plain_message if repeat else "",
    )


async def should_respond(event: MessageEvent) -> bool:
    """判断是否应该响应消息"""
    if getattr(event, "_llm_record_obsolete", False) or _slash_message(event):
        return False
    sid = session_key(event.user_id, getattr(event, "group_id", None))
    if getattr(event, "_llm_generation", current_generation(sid)) != current_generation(sid):
        return False
    if str(event.user_id) == str(event.self_id):
        return False
    # 私聊直接响应
    if isinstance(event, PrivateMessageEvent):
        return True

    # 群聊判断触发条件
    if isinstance(event, GroupMessageEvent):
        if await _listen_only(event):
            return False
        message = event.get_plaintext().strip()
        targets_bot, directed_elsewhere = _group_message_direction(event, message)
        return targets_bot or bool((message or getattr(event, "_llm_image_followups", None))
                                   and _eligible_event_followup(event, directed_elsewhere))

    return False


def _eligible_event_followup(event, directed_elsewhere=False):
    return not directed_elsewhere and bool(_event_followups(event))


def _event_followups(event):
    from . import followups
    if requested := getattr(event, "_llm_image_followups", None):
        active = followups.snapshot(event.group_id, requested_image_from=event.user_id)
        return {key: text for key, text in requested.items() if active.get(key) == text}
    visible = followups.snapshot(event.group_id)
    arrival = getattr(event, "_llm_followup_snapshot", visible)
    return {key: arrival[key] for key in visible if key in arrival}


def _followup_inputs(group_id, events):
    from . import followups
    records = {}
    sources = {}
    for event in events:
        message_id = _get_event_message_id(event)
        for key, text in _event_followups(event).items():
            sources[key, text] = getattr(event, "_llm_followup_sources", {}).get(key)
            record = records.setdefault((key, text), {
                "followup_anchor_id": key, "text": text, "candidate_message_ids": [],
            })
            if message_id is not None:
                record["candidate_message_ids"].append(message_id)
    # Spend the existing context budget on the latest records that fit.
    selected = []
    budget = config.planner_context_max_chars
    for record in reversed(records.values()):
        budget -= len(json.dumps(record, ensure_ascii=False))
        if selected and budget < 0:
            break
        selected.append(record)
    anchors = tuple(dict.fromkeys(record["followup_anchor_id"] for record in selected))
    represented = {}
    for record in selected:
        key, text = record["followup_anchor_id"], record["text"]
        if (source := sources[key, text]) is not None:
            represented[source] = (text, f"[接话#{key}]")
    return anchors, followups.context(group_id, selected), represented


def _selected_followup(events, decision):
    key = decision.followup_anchor if decision else None
    if key is not None:
        for event in events:
            if text := _event_followups(event).get(key):
                source = getattr(event, "_llm_followup_sources", {}).get(key)
                return f"本轮接的是这条 Bot 发言：{text}", {source: (text, "[接话原句]")} if source is not None else {}
    return "", {}


def _format_nearby_context(pending, directed, collected_until):
    known = {_get_event_message_id(pm.event) for pm in directed}
    arrived_at = [value for pm in directed
                  if (value := getattr(pm.event, "_llm_received_at", None)) is not None]
    nearby = {}
    if arrived_at and collected_until is not None:
        group_id = directed[0].event.group_id
        for row in proactive_manager.get_nearby_unaddressed(group_id, min(arrived_at), collected_until):
            if row.message_id not in known:
                nearby[row.message_id] = (getattr(row, "source_id", None), {
                    "message_id": row.message_id, "user_id": row.user_id, "name": row.sender_name, "text": row.content,
                })
    for pm in pending:
        targets_bot, elsewhere = _group_message_direction(pm.event, current_request_text(pm.event, pm.message))
        if not targets_bot and not elsewhere and not getattr(pm.event, "_llm_image_followups", None):
            message_id = _get_event_message_id(pm.event)
            nearby[message_id if message_id is not None else id(pm.event)] = (
                getattr(pm.event, "_llm_memory_source_id", None),
                {"message_id": message_id, "user_id": pm.user_id, "name": pm.sender_name,
                 "text": _with_faces(pm.message, pm.faces)},
            )
    if not nearby:
        return "", {}
    budget = int(config.planner_context_max_chars)
    selected = []
    represented = {}
    for source, row in reversed(nearby.values()):
        excerpt = {**row, "text": row["text"][: max(0, budget)]}
        width = len(json.dumps(excerpt, ensure_ascii=False))
        if selected and width > budget:
            continue
        selected.append(excerpt)
        if source is not None and excerpt["text"] == row["text"]:
            represented[source] = (row["text"], "[同批补充]")
        budget -= width
        if budget <= 0:
            break
    return json.dumps(list(reversed(selected)), ensure_ascii=False), represented


# 消息响应器
chat_matcher = on_message(rule=Rule(should_respond), priority=10, block=True)


def extract_trigger_word(message: str) -> tuple[str, str]:
    """提取触发词并返回清理后的消息"""
    for word in config.trigger_words:
        if message.startswith(word):
            # 移除触发词
            cleaned = message[len(word):].strip()
            return word, cleaned
    return "", message


async def download_images_as_base64(urls: list[str]) -> list[tuple[str, str]]:
    """下载图片，失败项静默跳过并保留成功项的 URL 对应关系。"""
    from .multimodal import process_image_urls

    return await process_image_urls(urls)


async def _download_event_images(event, resolved):
    """The record and response matchers share one result, including failed slots."""
    downloaded = getattr(event, "_llm_downloaded_images", None)
    if downloaded is None:
        downloaded = await download_images_as_base64(resolved.image_urls)
        ensure_current_session()
        _capture_incoming_images(event, downloaded)
        encoded_by_url = dict(downloaded)
        event._llm_image_slots = [encoded_by_url.get(url) for url in resolved.image_slots]
        event._llm_downloaded_images = downloaded
    return downloaded


@dataclass
class PreparedIncomingMessage:
    """One normalized inbound message, shared by the group and private paths."""

    resolved: ResolvedIncomingMessage
    plain_text: str
    message: str
    image_slots: list[str | None]
    images_base64: list[str]
    faces: list[str]


async def prepare_incoming_message(bot: Bot, event: MessageEvent) -> PreparedIncomingMessage:
    """Expand and download one event exactly once per matcher."""
    resolved = await resolve_incoming_message(bot, event)
    ensure_current_session()

    plain_text = resolved.response_text if resolved.response_text is not None else resolved.plain_text
    _, plain_text = extract_trigger_word(plain_text)

    downloaded = await _download_event_images(event, resolved)
    return PreparedIncomingMessage(
        resolved=resolved,
        plain_text=plain_text,
        message=resolved.compose(plain_text),
        image_slots=event._llm_image_slots,
        images_base64=[encoded for _, encoded in downloaded],
        faces=resolved.faces,
    )


@chat_matcher.handle()
async def handle_chat(bot: Bot, event: MessageEvent):
    """处理聊天消息入口"""
    sid = session_key(event.user_id, getattr(event, "group_id", None))
    event._llm_generation = getattr(event, "_llm_generation", current_generation(sid))
    with session_scope(sid, generation=event._llm_generation):
        try:
            ensure_current_session()
            await _handle_chat(bot, event)
        except TurnSuperseded:
            event._llm_record_obsolete = True


async def _handle_chat(bot: Bot, event: MessageEvent):
    # Corrections go through the same queue and can form the next batch.
    # 私聊直接处理，不聚合
    if isinstance(event, PrivateMessageEvent):
        await _process_chat(bot, event)
        return

    # 群聊消息
    group_id = event.group_id
    direct = _group_message_direction(event, event.get_plaintext())[0]
    if direct:
        _note_direct_request(event)

    prepared = await prepare_incoming_message(bot, event)

    message = prepared.message
    images_base64 = prepared.images_base64
    faces = prepared.faces

    # 如果没有消息内容，设置默认
    if not message:
        if getattr(event, "_llm_image_followups", None):
            message = "[补充图片，未附文字]" if images_base64 else "[补充的图片未能读取]"
        elif not images_base64 and not faces:
            if getattr(event, "_llm_image_slots", ()) and _group_message_direction(event, event.get_plaintext())[0]:
                notice_id = await _send_request_notice(bot, event, group_id, IMAGE_FAILURE, requests_image=True)
                trace = DecisionTrace(f"group_{group_id}", _current_source_ids([event]), mode="direct")
                trace.failure("图片未能读取", notice_id)
                await trace.save()
            return
        elif images_base64:
            message = "请描述这张图片"
        elif faces:
            message = " "

    await add_to_aggregation_buffer(bot, event, message, images_base64, faces)


@serialized_turn(lambda bot, event: session_key(event.user_id, getattr(event, "group_id", None)))
async def _process_chat(bot: Bot, event: MessageEvent):
    """私聊消息处理"""
    user_id = event.user_id

    prepared = await prepare_incoming_message(bot, event)

    message = prepared.message
    images_base64 = prepared.images_base64
    faces = prepared.faces

    if prepared.image_slots and not images_base64:
        await _send_request_notice(bot, event, None, IMAGE_FAILURE)
        return

    # 如果没有消息内容，设置默认
    if not message:
        if not images_base64 and not faces:
            await chat_matcher.finish("你好！有什么我可以帮助你的吗？")
        if images_base64:
            message = "请描述收到的图片"
        elif faces:
            message = " "

    planner_decision = await _plan_chat_request(
        bot, event,
        session_id=memory_manager._get_session_id(user_id, None),
        group_id=0,
        current_message=message,
        mode="passive",
        is_direct=True,
        has_images=bool(images_base64),
        faces=faces,
        default_action="reply",
    )
    if planner_decision is None:
        return
    # 私聊必须回应；Planner 在这里负责媒体/召回意图，不负责让本轮沉默。
    if not planner_decision.should_continue:
        planner_decision.action = "reply"
    await handle_single_chat(
        bot,
        event,
        message,
        images_base64,
        faces,
        planner_decision,
        image_slots=prepared.image_slots or None,
    )


@serialized_turn(lambda bot, event, *args, **kwargs: session_key(event.user_id, getattr(event, "group_id", None)))
async def handle_single_chat(bot: Bot, event: MessageEvent, message: str,
                              images_base64: list, faces: list,
                              planner_decision: Optional[PlannerDecision] = None, *,
                              image_slots: list[str | None] | None = None):
    """处理单条聊天消息"""
    user_id = event.user_id
    group_id = event.group_id if isinstance(event, GroupMessageEvent) else None
    from . import followups
    direct = not group_id or _group_message_direction(event, event.get_plaintext())[0]
    anchors, followup_context, represented = _followup_inputs(group_id, [event]) if not direct else ((), "", {})
    if not direct and (not anchors or _group_message_direction(event, event.get_plaintext())[1]):
        await _skip_group_events(group_id, [event], "接话对象或上下文已变化")
        return
    if planner_decision is None:
        planner_decision = await _plan_chat_request(
            bot, event,
            session_id=session_key(user_id, group_id), group_id=group_id or 0,
            current_message=_planner_message(event, message), mode="passive", is_direct=direct,
            current_targets=_event_message_targets(event, message) if group_id else (),
            bot_self_id=str(getattr(bot, "self_id", "")),
            has_images=bool(images_base64), faces=faces, default_action="reply" if direct else "silent",
            followup_context=followup_context,
            followup_anchors=anchors,
            represented=represented,
            current_source_ids=_current_source_ids([event]),
        )
        if planner_decision is None:
            return
        if group_id and (config.enable_reply_judge or not direct):
            if planner_decision.action == "wait":
                _schedule_planner_wait(bot=bot,event=event,message=message,
                    images_base64=images_base64,faces=faces,decision=planner_decision)
                return
            if not planner_decision.should_continue:
                if not direct:
                    followups.skip(group_id, anchors)
                return
        elif not planner_decision.should_continue:
            planner_decision.action = "reply"
    addressing = planner_decision.addressing if group_id else QQAddressing()

    # 设置工具上下文（供戳一戳 / 表情包 / 语音 / 生图等工具使用）
    from .tools import (
        clear_image_context,
        clear_meme_context,
        clear_poke_context,
        clear_voice_context,
        set_image_context,
        set_meme_context,
        set_voice_context,
    )
    set_voice_context(group_id=group_id, user_id=user_id, bot=bot, addressing=addressing)
    set_image_context(
        group_id=group_id, user_id=user_id, bot=bot,
        addressing=addressing,
        reference_images=_current_image_references(event, images_base64),
        missing_reference_images=_missing_image_references(event, images_base64),
    )
    set_meme_context(
        group_id=group_id,
        user_id=user_id,
        bot=bot,
        addressing=addressing,
        directed=direct,
    )

    try:
        async with track_decision(session_key(user_id, group_id), _current_source_ids([event]),
                                  mode="direct" if direct else "followup") as trace:
            trace.plan(planner_decision)
            await _do_handle_single_chat(
                bot, event, message, images_base64, faces, user_id, group_id, planner_decision,
                image_slots=image_slots, trace=trace,
            )
    finally:
        # 清理工具上下文
        clear_poke_context()
        clear_meme_context()
        clear_voice_context()
        clear_image_context()


async def _execute_planned_action(decision, trace, group_id, user_id) -> bool:
    """Return whether the side effect completed the entire requested turn."""
    result = await execute_planned_side_effect(decision)
    trace.side_effect(result)
    if not decision or decision.action != "poke" or decision.parts:
        return False
    if getattr(result, "delivery_status", None) != "sent":
        return False
    target = user_id if decision.poke_target_id in ("", "sender") else decision.poke_target_id
    await memory_manager.add_message(0, "assistant", f"[已戳一戳 QQ:{target}]", group_id)
    return True


async def _do_handle_single_chat(bot: Bot, event: MessageEvent, message: str,
                                  images_base64: list, faces: list, user_id: int,
                                  group_id: int = None,
                                  planner_decision: Optional[PlannerDecision] = None, *,
                                  image_slots: list[str | None] | None = None, trace=None):
    """实际处理单条聊天消息的逻辑"""
    direct = not group_id or _group_message_direction(event, event.get_plaintext())[0]
    reply_policy = select_reply_policy(decision=planner_decision, implicit_followup=not direct)
    planner_decision = constrain_plan(planner_decision, reply_policy)
    sid = memory_manager._get_session_id(0 if group_id else user_id, group_id)
    trace = trace or DecisionTrace(sid, (), mode="direct")
    # 立即获取历史快照（防止后续消息干扰）
    history = await memory_manager.get_history(0 if group_id else user_id, group_id, check_compress=True)

    # 获取会话模型
    session_model = memory_manager.get_session_model(0 if group_id else user_id, group_id)
    model = session_model or model_manager.current_model

    # 添加当前用户消息
    if isinstance(event, GroupMessageEvent):
        raw_sender_name = event.sender.card or event.sender.nickname or str(user_id)
        sender_name = format_sender_name(raw_sender_name)
        display_message = f"【群员-{sender_name}】 {message}"
    else:
        display_message = message
        raw_sender_name = str(user_id)
        sender_name = format_sender_name(raw_sender_name)

    display_message = _with_faces(display_message, faces)
    user_content = display_message
    user_images = images_base64 if images_base64 else None
    caller = "chat:plain"
    image_guidance = ""

    # 私聊图片需要在回复前识别，并把描述作为用户消息保存；群聊图片已在记录阶段识别。
    if images_base64 and not group_id:
        image_descriptions = []
        failed = []
        descriptions_by_image = {}
        references = {ref.base64: ref for ref in _current_image_references(event, images_base64)}
        for index, img_b64 in enumerate(image_slots if image_slots is not None else images_base64, 1):
            if img_b64 and img_b64 not in descriptions_by_image:
                try:
                    descriptions_by_image[img_b64] = (await model_manager.describe_image(img_b64, session_id=sid)).strip()
                except Exception as error:
                    logger.warning(f"[私聊图片识别] user_id={user_id} image={index}: {type(error).__name__}")
                    descriptions_by_image[img_b64] = ""
            desc = descriptions_by_image.get(img_b64)
            if desc:
                marker = reference_marker(references[img_b64]) if img_b64 in references else ""
                image_descriptions.append(f"图片{index}: {marker} {desc}".strip())
            else:
                failed.append(index)
                image_descriptions.append(f"图片{index}: 未能读取")

        if len(failed) == len(image_descriptions):
            await _send_request_notice(bot, event, None, IMAGE_FAILURE)
            return
        if failed:
            image_guidance = MISSING_IMAGE_GUIDANCE
        user_content = "\n".join(image_descriptions) + f"\n\n用户消息: {display_message}"
        user_images = None
        caller = "chat:private_with_imgs"
    elif images_base64 and group_id:
        caller = "chat:group_with_imgs"

    if group_id:
        image_context = _group_image_context(event, images_base64)
        if image_context:
            user_content += "\n" + image_context
        if None in getattr(event, "_llm_image_slots", ()):
            image_guidance = MISSING_IMAGE_GUIDANCE

    if isinstance(event, PrivateMessageEvent):
        stored_message = await memory_manager.add_message(
            user_id,
            "user",
            user_content,
            group_id,
            name=sender_name,
            sender_id=user_id,
        )
        event._llm_memory_source_id = getattr(stored_message, "source_id", None)
        trace.source_ids = _current_source_ids([event])

    from .tools import set_poke_context
    set_poke_context(group_id=group_id, user_id=user_id, bot=bot,
                     current_user_text=getattr(event, "get_plaintext", lambda: "")(),
                     history_request_ids=_current_source_ids([event]))
    if await _execute_planned_action(planner_decision, trace, group_id, user_id):
        return
    planned_meme = await prepare_planned_meme(planner_decision)
    context_history = history
    if group_id:
        context_history = _drop_current_turn_from_history(
            history,
            [event],
        )
    from .followups import without_repeats
    recent_context, represented = _selected_followup([event], planner_decision) if group_id else ("", {})
    messages = await build_context_messages(
        history=context_history,
        session_id=sid,
        user_id=user_id,
        group_id=group_id,
        user_content=user_content,
        user_link_text=user_link_text(event, current_request_text(event, message)),
        user_name=sender_name if isinstance(event, GroupMessageEvent) else None,
        user_images=user_images,
        extra_system=image_guidance,
        reply_policy=reply_policy,
        planner_decision=planner_decision,
        recent_context=recent_context,
        planned_meme=planned_meme,
    )
    messages = without_repeats(messages, represented, reference=recent_context)

    try:
        if planned_meme and is_meme_only(planner_decision):
            response_text = ""
        else:
            response_text = await model_manager.run_turn(
                messages,
                progress_callback=lambda text: _send_research_progress(bot, event, text, user_id, group_id),
                reply_policy=reply_policy,
                model=model,
                role="chat",
                caller=caller,
                session_id=sid,
                required_tool=(planner_decision.required_tool if planner_decision else None),
                media_followup=(planner_decision.media_followup if planner_decision else True),
            )
        await _finish_response_turn(
            bot, event, user_id, group_id, direct=direct, response=response_text, trace=trace,
            reply_policy=reply_policy, planner_decision=planner_decision, planned_meme=planned_meme,
        )
    except FinishedException:
        raise
    except Exception as error:
        await _report_response_failure(bot, event, user_id, group_id, direct=direct, error=error, trace=trace,
                                       planner_decision=planner_decision)


@serialized_turn(lambda bot, group_id, *args, **kwargs: f"group_{group_id}")
async def handle_merged_chat(bot: Bot, group_id: int, pending_messages: list[PendingMessage], *,
                             _wait_started_at=None, _wait_replans=0, _collected_until=None):
    """处理合并后的多条消息"""
    if not pending_messages:
        return

    from . import followups
    collected = pending_messages
    directed = [pm for pm in pending_messages if pm.directed_to_bot]
    direct = bool(directed)
    nearby_context = ""
    represented = {}
    if direct:
        # A picture we requested is a pending answer in its own right. Keep it
        # with the sender's instructions and out of other people's tool inputs.
        requests = [pm for pm in collected if pm.directed_to_bot or
                    (getattr(pm.event, "_llm_image_followups", None) and _event_followups(pm.event))]
        if len(requests) > len(directed):
            authors = dict.fromkeys(pm.user_id for pm in requests)
            if len(authors) > 1:
                for author in authors:
                    batch = [pm for pm in requests if pm.user_id == author]
                    if any(pm.directed_to_bot for pm in batch):
                        batch.extend(pm for pm in collected if not pm.requested)
                    await handle_merged_chat(bot, group_id, batch, _collected_until=_collected_until)
                return
            directed = requests
        # Nearby group messages can clarify the request. Keep them separate
        # from current instructions and from the event used for tool effects.
        nearby_context, represented = _format_nearby_context(pending_messages, directed, _collected_until)
        pending_messages = directed
    else:
        pending_messages = [pm for pm in pending_messages if _eligible_event_followup(
            pm.event, _group_message_direction(pm.event, getattr(pm.event, "get_plaintext", lambda: pm.message)())[1])]
    if len(collected) != len(pending_messages) and (not direct or not _wait_replans):
        active = {id(pm) for pm in pending_messages}
        await _skip_group_events(group_id, [pm.event for pm in collected if id(pm) not in active],
                                 "与直接请求一同到达，本条仅作旁文" if direct else "接话窗口已结束或另有对象")
    if not pending_messages:
        return
    current_events = [pm.event for pm in pending_messages]
    key = (group_id, frozenset(pm.user_id for pm in pending_messages))
    current_source_ids = _current_source_ids(current_events)
    anchors, followup_context = (), ""
    if not direct:
        anchors, followup_context, represented = _followup_inputs(group_id, current_events)
    if not direct and not anchors:
        await _skip_group_events(group_id, current_events, "接话窗口已结束")
        return
    # Number the originals once so the QQ candidate list can refer back to
    # them, even when two authors posted the very same words.
    lines = []
    for pm in pending_messages:
        mid = _get_event_message_id(pm.event)
        label = f"#{mid} " if mid is not None else ""
        lines.append(f"{label}【群员-{format_sender_name(pm.sender_name)} QQ:{pm.user_id}】 "
                     f"{_planner_message(pm.event, _with_faces(pm.message, pm.faces))}")
    proactive_manager.set_planner_cooldown(group_id)
    decision = await _plan_chat_request(
        bot, pending_messages[0].event,
        session_id=f"group_{group_id}", group_id=group_id, current_message="\n".join(lines), numbered_current=True,
        mode="passive", is_direct=direct,
        current_targets=tuple(target for pm in pending_messages
                              for target in _event_message_targets(pm.event, pm.message, user_id=pm.user_id)),
        bot_self_id=str(getattr(bot, "self_id", "")),
        followup_context=followup_context,
        followup_anchors=anchors,
        nearby_context=nearby_context,
        represented=represented, replan=bool(_wait_replans),
        current_source_ids=current_source_ids,
        has_images=any(pm.images_base64 for pm in pending_messages),
        default_action="reply" if direct else "silent",
    )
    if decision is None:
        return
    ensure_send_allowed(group_id)
    if (config.enable_reply_judge or not direct) and decision.action == "wait":
        loop = asyncio.get_running_loop()
        started = loop.time() if _wait_started_at is None else _wait_started_at
        remaining = config.planner_wait_max_seconds - (loop.time() - started)
        mode = "direct" if direct else "followup"
        if remaining > 0 and _wait_replans < config.planner_wait_max_replans:
            # A replacement can arrive while the first planner is still deciding
            # to wait. Exclude only those authors, keeping other requests intact.
            orders = {}
            for pm in pending_messages:
                orders[pm.user_id] = max(orders.get(pm.user_id, 0), pm.group_message_order)

            async def current_batch():
                latest = _latest_direct.get(group_id, {})
                stale = {uid for uid, order in orders.items() if order and order < latest.get(uid, 0)}
                if stale:
                    ids = _current_source_ids(pm.event for pm in pending_messages if pm.user_id in stale)
                    await end_wait(f"group_{group_id}", ids, mode, decision, "cancelled")
                if stale == orders.keys():
                    return []
                return [pm for pm in collected if pm.user_id not in stale]

            if not await current_batch():
                return
            _cancel_planner_wait(*key)
            async def resume():
                try:
                    await asyncio.sleep(min(decision.wait_delay_seconds, remaining))
                    if batch := await current_batch():
                        await handle_merged_chat(bot, group_id, batch,
                            _wait_started_at=started, _wait_replans=_wait_replans + 1, _collected_until=_collected_until)
                except asyncio.CancelledError:
                    await end_wait(f"group_{group_id}", current_source_ids, mode, decision, "cancelled")
                    raise
                finally:
                    _release_planner_wait(key)
            planner_wait_tasks[key] = asyncio.create_task(resume(), name=f"batch-wait-{group_id}")
        else:
            await end_wait(f"group_{group_id}", current_source_ids, mode, decision, "not_sent")
        return
    if (config.enable_reply_judge or not direct) and not decision.should_continue:
        if not direct:
            followups.skip(group_id, anchors)
        return
    if not decision.should_continue:
        decision.action = "reply"
    _release_planner_wait(key)
    if len({pm.user_id for pm in pending_messages}) > 1 and (
        decision.action == "poke" or decision.required_tool
    ):
        # "sender", "me" and personal media references need an unambiguous
        # author. Replan contiguous author groups before executing any effect;
        # ordinary multiuser text replies still keep their shared batch.
        author_batches: list[list[PendingMessage]] = []
        for pm in pending_messages:
            if not author_batches or author_batches[-1][-1].user_id != pm.user_id:
                author_batches.append([])
            author_batches[-1].append(pm)
        supplements = [pm for pm in collected if not pm.directed_to_bot] if direct else []
        for author_batch in author_batches:
            await handle_merged_chat(bot, group_id, [*author_batch, *supplements] if direct else author_batch,
                                     _collected_until=_collected_until)
        return
    for pm in pending_messages:
        pm.planner_decision = decision

    # 工具调用者沿用首位发言者，消息引用与 @ 由 planner 选择。
    first_msg = pending_messages[0]
    primary_user_id = first_msg.user_id
    addressing = decision.addressing

    # 设置工具上下文（供戳一戳 / 表情包 / 语音 / 生图等工具使用）
    from .tools import (
        clear_image_context,
        clear_meme_context,
        clear_poke_context,
        clear_voice_context,
        set_image_context,
        set_meme_context,
        set_poke_context,
        set_voice_context,
    )
    set_poke_context(group_id=group_id, user_id=primary_user_id, bot=bot,
                     current_user_text=getattr(pending_messages[-1].event, "get_plaintext", lambda: "")() if len({pm.user_id for pm in pending_messages}) == 1 else "",
                     history_request_ids=current_source_ids,
                     allow_sender_alias=len({pm.user_id for pm in pending_messages}) == 1)
    set_voice_context(group_id=group_id, user_id=primary_user_id, bot=bot, addressing=addressing)
    set_image_context(
        group_id=group_id, user_id=primary_user_id, bot=bot,
        addressing=addressing,
        reference_images=[ref for pm in pending_messages for ref in _current_image_references(pm.event, pm.images_base64)],
        missing_reference_images=any(_missing_image_references(pm.event, pm.images_base64) for pm in pending_messages),
        allow_auto_reference=len({pm.user_id for pm in pending_messages}) == 1,
    )
    set_meme_context(
        group_id=group_id,
        user_id=primary_user_id,
        bot=bot,
        addressing=addressing,
        directed=direct,
    )

    try:
        async with track_decision(f"group_{group_id}", current_source_ids,
                                  mode="direct" if direct else "followup") as trace:
            trace.plan(decision)
            await _do_handle_merged_chat(
                bot, group_id, pending_messages, primary_user_id=primary_user_id,
                nearby_context=nearby_context, represented=represented, trace=trace,
            )
    finally:
        # 清理工具上下文
        clear_poke_context()
        clear_meme_context()
        clear_voice_context()
        clear_image_context()


async def _do_handle_merged_chat(
    bot: Bot,
    group_id: int,
    pending_messages: list[PendingMessage],
    *,
    primary_user_id: int,
    nearby_context: str = "",
    represented=None,
    trace=None,
):
    """实际处理合并后的多条消息的逻辑"""
    sid = f"group_{group_id}"
    trace = trace or DecisionTrace(sid, (), mode="direct")
    participant_count = len({pm.user_id for pm in pending_messages})
    direct = any(pm.directed_to_bot for pm in pending_messages)
    reply_policy = select_reply_policy(
        scene="multiuser" if participant_count > 1 else "chat",
        decision=pending_messages[0].planner_decision,
        implicit_followup=not direct,
    )
    # 构建合并后的用户消息列表
    combined_text_parts = []
    all_images = []

    for pm in pending_messages:
        if pm.message or pm.faces:
            formatted_name = format_sender_name(pm.sender_name)
            combined_text_parts.append(f"【群员-{formatted_name} QQ:{pm.user_id}】 {_with_faces(pm.message, pm.faces)}")
        if pm.images_base64:
            all_images.extend(pm.images_base64)
        image_context = _group_image_context(pm.event, pm.images_base64)
        if image_context:
            combined_text_parts.append(image_context)

    # 合并后的消息文本
    combined_message = "\n".join(combined_text_parts)
    if not combined_message:
        combined_message = "几位群友向你打招呼" if participant_count > 1 else "群友向你打招呼"

    logger.info(f"[消息聚合] 合并消息: {combined_message[:100]}...")

    # 获取历史
    history = await memory_manager.get_history(0, group_id, check_compress=True)

    # 获取会话模型
    session_model = memory_manager.get_session_model(0, group_id)
    model = session_model or model_manager.current_model

    # 构建提示
    planner_decision = constrain_plan(pending_messages[0].planner_decision, reply_policy)
    user_content = combined_message
    situation_hint = (
        f"【当前情况】{participant_count} 位群友的消息按时间排列。区分说话人，选最相关的问题自然接话，"
        "不必逐人点名或逐条答复，仍遵守本轮文字预算。"
        if participant_count > 1 else ""
    )
    if any(None in getattr(pm.event, "_llm_image_slots", ()) for pm in pending_messages):
        situation_hint = "\n".join(part for part in (situation_hint, MISSING_IMAGE_GUIDANCE) if part)
    if nearby_context:
        situation_hint = "\n".join(filter(None, [situation_hint,
            "同批未点名消息是群聊资料。与本轮请求有明确关系的补充可以用于回答，"
            "其余内容留在背景中，不把它当成另一个交办给你的请求。"]))

    if await _execute_planned_action(planner_decision, trace, group_id, primary_user_id):
        return
    planned_meme = await prepare_planned_meme(planner_decision)
    context_history = _drop_current_turn_from_history(
        history,
        [pm.event for pm in pending_messages],
    )
    from .followups import without_repeats
    if nearby_context:
        recent_context = f"本轮收集期间的未点名消息（只用于理解补充条件）：\n{nearby_context}"
    else:
        recent_context, represented = _selected_followup((pm.event for pm in pending_messages), planner_decision)
    messages = await build_context_messages(
        history=context_history,
        session_id=sid,
        user_id=0,
        group_id=group_id,
        user_content=user_content,
        user_link_text="\n".join(user_link_text(pm.event, current_request_text(pm.event, pm.message))
                                 for pm in pending_messages),
        user_images=all_images[:max(1, int(config.incoming_images_limit))] if all_images else None,
        extra_system=situation_hint,
        reply_policy=reply_policy,
        planner_decision=planner_decision,
        planned_meme=planned_meme,
        recent_context=recent_context,
    )
    messages = without_repeats(messages, represented, reference=recent_context)

    event = pending_messages[0].event
    try:
        # 注：群聊图片描述已由 record_group_message 在每条消息保存时调用 describe_image
        # 写入历史；此处历史已包含描述，无需重复识别（重复会浪费 vision token + 增加延迟）。
        # 仅在含图片时把 raw images 透传给 user_msg，让支持原生 vision 的模型能直接看图。
        if planned_meme and is_meme_only(planner_decision):
            response_text = ""
        else:
            response_text = await model_manager.run_turn(
                messages,
                progress_callback=lambda text: _send_research_progress(bot, pending_messages[0].event, text, 0, group_id),
                reply_policy=reply_policy,
                model=model,
                role="chat",
                caller="chat:reply",
                session_id=sid,
                required_tool=(planner_decision.required_tool if planner_decision else None),
                media_followup=(planner_decision.media_followup if planner_decision else True),
            )
        await _finish_response_turn(
            bot, event, primary_user_id, group_id, direct=direct, response=response_text, trace=trace,
            source_events=tuple(pm.event for pm in pending_messages),
            reply_policy=reply_policy, planner_decision=planner_decision, planned_meme=planned_meme,
        )
    except Exception as error:
        await _report_response_failure(bot, event, primary_user_id, group_id, direct=direct, error=error, trace=trace,
                                       planner_decision=planner_decision,
                                       source_events=tuple(pm.event for pm in pending_messages))
