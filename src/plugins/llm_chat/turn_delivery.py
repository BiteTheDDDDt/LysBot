"""Complete one reply across direct chat, follow-ups, unsolicited turns and pokes."""
import asyncio

from nonebot import logger

from . import followups
from .agent_runner import deliver_reply
from .conversation import session_key
from .delivery import is_definite_send_failure
from .incoming import event_message_id
from .interaction import DecisionTrace
from .memory import memory_manager
from .qq_addressing import QQAddressing
from .reply_policy import finalize_reply_text
from .turns import make_turn_sender, send_response_turn
from .utils import clean_response


async def _remember(user_id, group_id, trace, window, history, model, *, media):
    """History failure cannot roll back a QQ delivery or trigger a second send."""
    try:
        stored = await memory_manager.add_message(
            0 if group_id else user_id, "assistant", history, group_id,
            model_spec=model, interaction=trace.reply_interaction(media=media),
        )
        if window:
            window.answer_source_id = getattr(stored, "source_id", None)
    except Exception as error:
        logger.error(f"回复已发送，后续记忆记录失败: {error}")


async def perform_interaction(decision, trace, group_id, user_id) -> bool:
    """Perform a planned poke once and return whether it completed the whole turn."""
    from .planner import execute_planned_side_effect

    if not group_id or decision.action != "poke":
        return False
    decision.poke_target_id = decision.poke_target_id or "sender"
    result = await execute_planned_side_effect(decision)
    trace.side_effect(result)
    if not trace.delivered:
        return False
    target = user_id if decision.poke_target_id == "sender" else decision.poke_target_id
    try:
        await memory_manager.add_message(0, "assistant", f"[已戳一戳 QQ:{target}]", group_id)
    except Exception as error:
        logger.warning(f"[poke] 已发送，后续记忆记录失败: {error}")
    return not decision.parts


async def finalize_media(
    user_id, group_id, *, bot=None, followup_text="", send_followup=None, trace=None,
    previous=None, closed=False,
) -> bool:
    """Record immediate media and its optional caption as one delivered turn."""

    from .tools import (
        format_sent_image_for_memory, format_sent_voice_for_memory,
        get_last_sent_image, get_last_sent_voice, get_media_intro,
    )

    image, voice = get_last_sent_image(), get_last_sent_voice()
    media = image or voice
    intro = get_media_intro()
    if not media and not (intro and intro.text):
        return False

    trace = trace or DecisionTrace(session_key(user_id, group_id), (), mode="direct")
    caption = finalize_reply_text(clean_response(followup_text))
    sent_caption = intro.text if intro else ""
    text_ids = [intro.message_id] if sent_caption else []
    producer = intro.model_spec if sent_caption else None
    interrupted = cancelled = None
    if intro and not intro.text:
        interrupted = ("text", intro.status)
    if not media:
        # A delivered introduction survives a rejected media send. The
        # model may still provide a separate explanation of the failure.
        trace.data["failed_parts"] = [intro.media_type]
    if caption and send_followup and not (media and intro):
        try:
            receipt = await deliver_reply(
                followup_text, caption, lambda: send_followup(QQAddressing().text(caption)),
                bot=bot, group_id=group_id,
            )
            if (caption_id := event_message_id(receipt)) is not None:
                text_ids.append(caption_id)
            sent_caption = "\n".join(filter(None, (sent_caption, caption)))
            producer = getattr(followup_text, "model_spec", None)
        except asyncio.CancelledError as exc:
            # Finish bookkeeping for the media, then propagate cancellation.
            cancelled = exc
            interrupted = ("text", "unconfirmed")
        except Exception as exc:
            status = "failed" if is_definite_send_failure(exc.__cause__ or exc) else "unconfirmed"
            interrupted = ("text", status)
            logger.warning(f"[媒体回复] 收尾文字发送失败 group={group_id}: {exc}")

    trace.sent(followup_text, image=image, voice=voice, text=sent_caption, interrupted=interrupted,
               message_ids=text_ids, text_first=bool(intro))
    media_id = event_message_id(media) if media and media.get("delivery_status", "sent") == "sent" else None
    window = None
    if group_id and (media_id is not None or sent_caption):
        # The next message can refer to either QQ receipt. Expose only visible
        # content, never generation instructions or internal tool metadata.
        summary = ""
        if media_id is not None:
            tag, content = ("图片", image.get("description")) if image else ("语音", voice.get("text"))
            summary = f"【我发了{tag}】" + " ".join((content or "").split())[:240]
        run = getattr(followup_text, "agent_run", None)
        window = followups.answered(
            group_id, "\n".join(filter(None, (sent_caption, summary))),
            closed=closed, previous=previous, source_ids=trace.source_ids,
            requested_image_from=getattr(run, "requested_image_from", None) if sent_caption else None,
            message_ids=tuple(mid for mid in trace.data.get("message_ids", ()) if mid is not None),
        )

    memory = format_sent_image_for_memory(image) if image else format_sent_voice_for_memory(voice)
    if not sent_caption and trace.reply_interaction(media=True).get("drawing"):
        producer = image["model"]
    await _remember(user_id, group_id, trace, window, "\n".join(filter(None, (memory, sent_caption))),
                    producer, media=bool(media))
    if cancelled is not None:
        raise cancelled
    return True


async def finish_response_turn(bot, event, user_id, group_id, *, response, reply_policy,
                               planner_decision, planned_meme, trace=None, previous=None) -> bool:
    """Send the planned parts once. Only visible, confirmed content can open a new window."""
    from .tools import format_sent_meme_for_memory

    if planner_decision is not None and not planner_decision.should_continue:
        return False
    trace = trace or DecisionTrace(session_key(user_id, group_id), (), mode="direct")
    run = getattr(response, "agent_run", None)
    policy = getattr(response, "reply_policy", None) or reply_policy
    trace.execution(policy, run)
    closed = bool(planner_decision and planner_decision.action == "close")

    def send(payload):
        if event is not None:
            return bot.send(event, payload)
        if group_id:
            return bot.send_group_msg(group_id=group_id, message=payload)
        return bot.send_private_msg(user_id=user_id, message=payload)

    if await finalize_media(user_id, group_id, bot=bot, followup_text=response, send_followup=send,
                            trace=trace, previous=previous, closed=closed):
        return trace.delivered

    if policy.optional_participation and not getattr(run, "should_reply", True):
        if policy.implicit_followup and previous is not None:
            followups.skip(group_id, (previous,))
        trace.data["adjustment"] = "execution_silent"
        trace.finish("silent")
        return False

    sent_ids = []
    turn = await send_response_turn(
        text=response, decision=planner_decision, planned_meme=planned_meme, reply_policy=policy,
        send_text=make_turn_sender(bot, group_id, response, send, sent_ids), group_chat=bool(group_id),
    )
    trace.record_turn(response, turn, sent_ids, planned_meme)
    if not turn.sent_anything:
        return False

    text, meme = turn.text_for_memory, turn.sent_meme
    window = None
    if group_id:
        meme_id = event_message_id(meme)
        if meme_id is not None:
            sent_ids.append(meme_id)
        visible = text or ("【我发了一张表情包】" + (meme.get("description") or ""))
        window = followups.answered(
            group_id, visible, closed=closed, previous=previous, message_ids=sent_ids,
            source_ids=trace.source_ids, requested_image_from=getattr(run, "requested_image_from", None)
            if text and turn.all_text_sent else None,
        )
    history = "\n".join(filter(None, (format_sent_meme_for_memory(meme), text)))
    await _remember(user_id, group_id, trace, window, history,
                    getattr(response, "model_spec", None) if text else None, media=bool(meme))
    return True
