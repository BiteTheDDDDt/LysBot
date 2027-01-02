"""Offer one participation opportunity after a quiet group interval."""
import time
from datetime import datetime

from src.onebot_accounts import group_service_bots as get_bots, owned_group_lists
from nonebot import logger, require

from .config import PERSONA_PROMPT, config
from .models import Message, model_manager
from .agent_runner import deliver_reply
from . import followups
from .delivery import has_message_receipt, is_definite_send_failure
from .utils import clean_response
from .response_safety import INVALID_REPLY
from .reply_policy import finalize_reply_text, select_reply_policy
from nonebot.adapters.onebot.v11 import MessageSegment
from .conversation import serialized_turn, tracked_job
from .memory import memory_manager
from .memory_schema import interaction_id_sql
from .memes import meme_manager
from .planner import plan_chat_action, _format_planner_history, _group_pace

require("nonebot_plugin_apscheduler")
from nonebot_plugin_apscheduler import scheduler


def quiet_enough(latest, previous_human, last_delivery, now):
    if not latest or (previous_human and latest <= previous_human):
        return False
    ended = datetime.fromisoformat(latest).timestamp()
    # Offer one quiet interval after the pause. Missed opportunities expire
    # instead of resurfacing hours later when the cooldown or night ends.
    return (ended > last_delivery
            and config.idle_meme_threshold <= now - ended < 2 * config.idle_meme_threshold
            and now - last_delivery >= config.idle_meme_cooldown)


async def activity(group_id):
    db = await memory_manager._get_db()
    # QQ timestamps are second-resolution. Compare row ids too before sending.
    async with db.execute(
        """SELECT id,timestamp FROM messages_detail WHERE session_id=? AND is_thinking=0
           ORDER BY timestamp DESC, id DESC LIMIT 1""",
        (f"group_{group_id}",),
    ) as cur:
        return await cur.fetchone() or (None, None)


async def _idle_context(group_id, latest_id, latest, previous_human, last_delivery):
    """Only consider the recent exchange that actually went quiet."""
    since = max(datetime.fromisoformat(latest).timestamp() - config.idle_meme_threshold,
                datetime.fromisoformat(previous_human).timestamp() if previous_human else 0, last_delivery)
    db = await memory_manager._get_db()
    async with db.execute(
        f"""SELECT id,role,timestamp,sender_id,name,content,
                   {interaction_id_sql('has_authored_text')}, {interaction_id_sql('directed_to_bot')},
                   {interaction_id_sql('decision.delivery')}
            FROM messages_detail WHERE session_id=? AND is_thinking=0 AND id<=?
            ORDER BY id DESC LIMIT ?""",
        (f"group_{group_id}", latest_id, config.planner_context_messages),
    ) as cur:
        rows = await cur.fetchall()

    recent, exchange = [], []
    for source, role, stamp, sender, name, content, authored, direct, delivery in reversed(rows):
        # Count earlier Bot turns in the pace signal, without reviving their topics.
        message = Message(role, content, name=name, timestamp=stamp, sender_id=sender, source_id=source)
        recent.append(message)
        if role == "assistant" or delivery in ("sent", "partial", "unconfirmed"):
            exchange.clear()
        # Only ordinary group messages carry the sender's own text marker.
        # Pictures, pokes and commands can delay the scan but never start one.
        elif role == "user" and sender and authored and not direct and datetime.fromisoformat(stamp).timestamp() > since:
            exchange.append(message)
    if not exchange or exchange[-1].source_id != latest_id or len({m.sender_id for m in exchange}) < 2:
        return ""
    return _group_pace(recent) + _format_planner_history(
        exchange, max_chars=min(1200, config.planner_context_max_chars), hide_image_observations=True,
    )


async def _record_idle_state(db, group_id, human, delivery_at):
    await db.execute("INSERT OR REPLACE INTO idle_meme_state VALUES(?,?,?)", (group_id, human, delivery_at))
    await db.commit()


@serialized_turn(lambda bot, group_id: f"group_{group_id}", background=True)
async def share_idle_meme(bot, group_id):
    from .tools import (_meme_context, set_meme_context, send_picked_meme,
                        get_last_sent_meme, format_sent_meme_for_memory)

    if not config.enable_proactive or not config.idle_meme_enabled:
        return False
    # Use local time consistently with message timestamps. Avoid waking quiet groups overnight.
    if not 9 <= datetime.now().hour < 23:
        return False
    db = await meme_manager._get_db()
    await db.execute("CREATE TABLE IF NOT EXISTS idle_meme_state (group_id INTEGER PRIMARY KEY, human_at TEXT, attempted_at REAL)")
    async with db.execute("SELECT human_at,attempted_at FROM idle_meme_state WHERE group_id=?", (group_id,)) as cur:
        previous_human, last_delivery = await cur.fetchone() or (None, 0)
    latest_id, human = await activity(group_id)
    if not quiet_enough(human, previous_human, last_delivery, time.time()):
        return False
    history = await _idle_context(group_id, latest_id, human, previous_human, last_delivery)
    if not history:
        return False
    # Check eligibility and file availability once, then reuse the draw if no topic is requested.
    picked = None if meme_manager.is_on_cooldown(group_id) else await meme_manager.pick_random(None, meme_kind="joke")
    decision = await plan_chat_action(
        session_id=f"group_{group_id}", group_id=group_id, current_message="", recent_context=history,
        mode="proactive", is_direct=False, trigger_kind="idle", bot_self_id=str(bot.self_id),
        idle_meme_available=picked is not None,
    )
    logger.info(f"[idle_share] group={group_id} choice={decision.action} parts={[p.type for p in decision.parts]}")
    if decision.action == "silent" or (decision.meme_part and not picked):
        await _record_idle_state(db, group_id, human, last_delivery)
        return False

    async def claim():
        await _record_idle_state(db, group_id, human, time.time())
        if tuple(await activity(group_id)) == (latest_id, human):
            return True
        await _record_idle_state(db, group_id, previous_human, last_delivery)
        return False

    if not decision.meme_part:
        sid = f"group_{group_id}"
        policy = select_reply_policy(scene="proactive", decision=decision).resolve(text_parts=1)
        response = await model_manager.chat([
            Message(role="system", content=PERSONA_PROMPT + "\n" + policy.system_hint()),
            Message(role="user", content=f"刚才的群聊：\n{history}\n本次分享意图：{decision.reason}"),
        ], role="chat", caller="idle_share:text", session_id=sid)
        cleaned = clean_response(response)
        if cleaned == INVALID_REPLY:
            return False
        text = finalize_reply_text(cleaned)
        if not text or not await claim():
            return False
        try:
            receipt = await deliver_reply(response, text, lambda: bot.send_group_msg(
                group_id=group_id, message=MessageSegment.text(text)), bot=bot, group_id=group_id)
        except Exception as error:
            cause = error.__cause__ or error
            info = getattr(cause, "info", None)
            code = info.get("retcode") if isinstance(info, dict) else None
            status = "failed" if is_definite_send_failure(cause) else "unconfirmed"
            logger.warning(f"[idle_share] group={group_id} stage=send_text error_type={type(cause).__name__} "
                           f"retcode={code if type(code) is int else '-'} delivery={status}")
            if status == "failed":
                await _record_idle_state(db, group_id, previous_human, last_delivery)
            return False
        if not has_message_receipt(receipt):
            return False
        followups.record_delivery(group_id, text, receipt)
        await memory_manager.add_message(
            0, "assistant", text, group_id, model_spec=getattr(response, "model_spec", None),
            interaction={"kind": "reply", "origin": "idle", "message_ids": [int(receipt["message_id"])]},
        )
        return True

    if meme_manager.is_on_cooldown(group_id):
        return False
    if decision.meme_topic:
        picked = await meme_manager.pick_random(decision.meme_topic, meme_kind="joke") or picked
    meme_id, path, description = picked
    async with db.execute("SELECT topic FROM memes WHERE id=?", (meme_id,)) as cur:
        row = await cur.fetchone()
    if not row:
        return False
    token = _meme_context.set(None)
    try:
        set_meme_context(group_id, 0, bot)
        if not await claim():
            return False
        result = await send_picked_meme({"id": meme_id, "file_path": path, "topic": row[0],
                                      "description": description, "reason": decision.reason}, allow_reply=False)
        sent = get_last_sent_meme()
        if not sent:
            status = getattr(result, "delivery_status", "unconfirmed")
            if status == "failed":
                # The existing five-minute scan can retry a confirmed failure.
                await _record_idle_state(db, group_id, previous_human, last_delivery)
            logger.info(f"[idle_meme] group={group_id} delivery={status}: {result[:100]}")
            return False
        text = format_sent_meme_for_memory(sent)
        followups.record_delivery(group_id, text, sent)
        await memory_manager.add_message(
            0, "assistant", text, group_id,
            interaction={"kind": "reply", "origin": "idle", "message_ids": [int(sent["message_id"])]},
        )
        return True
    finally:
        _meme_context.reset(token)


@scheduler.scheduled_job("interval", minutes=5, id="idle_meme_share", coalesce=True, max_instances=1, misfire_grace_time=60)
@tracked_job
async def check_idle_groups():
    if not config.enable_proactive or not config.idle_meme_enabled:
        return
    routed = [(bot, group) async for bot, groups in owned_group_lists(get_bots()) for group in groups]
    for bot, group in routed:
        try:
            await share_idle_meme(bot, int(group["group_id"]))
        except Exception as error:
            logger.warning(f"[idle_meme] group={group.get('group_id')} failed: {type(error).__name__}")
