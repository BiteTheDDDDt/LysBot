"""事件处理器"""
from .incoming import format_sender_name
from .conversation import serialized_turn, session_key

from nonebot import get_driver, on_request, on_notice, logger
from nonebot.adapters.onebot.v11 import (
    Bot,
    FriendRequestEvent,
    GroupRequestEvent,
    PokeNotifyEvent,
)

logger.info("[events] 模块已加载")


def _is_superuser(user_id: int | str) -> bool:
    superusers = getattr(get_driver().config, "superusers", set()) or set()
    return str(user_id) in {str(uid) for uid in superusers}


# 群请求处理器（包括群邀请和入群申请）
group_req = on_request()


@group_req.handle()
async def handle_group_request(bot: Bot, event: GroupRequestEvent):
    logger.info(f"[events] 收到群请求: type={event.sub_type}, group={event.group_id}")
    approved = _is_superuser(event.user_id)
    await bot.set_group_add_request(
        flag=event.flag,
        sub_type=event.sub_type,
        approve=approved
    )
    if approved:
        logger.info(f"[events] 已同意超级用户群请求: user={event.user_id}, group={event.group_id}")
    else:
        logger.warning(f"[events] 已拒绝非超级用户群请求: user={event.user_id}, group={event.group_id}")


# 好友请求处理器
friend_req = on_request()


@friend_req.handle()
async def handle_friend_request(bot: Bot, event: FriendRequestEvent):
    logger.info(f"[events] 收到好友请求: {event.user_id}")
    approved = _is_superuser(event.user_id)
    await bot.set_friend_add_request(
        flag=event.flag,
        approve=approved
    )
    if approved:
        logger.info(f"[events] 已同意超级用户好友请求: user={event.user_id}")
    else:
        logger.warning(f"[events] 已拒绝非超级用户好友请求: user={event.user_id}")


# 戳一戳事件处理器
poke_notice = on_notice()
_poke_inflight: set[tuple[str, str]] = set()


@poke_notice.handle()
async def handle_poke(bot: Bot, event: PokeNotifyEvent):
    """处理戳一戳事件（包括群聊和私聊戳一戳）"""
    # 只处理别人戳机器人的情况
    if event.target_id != event.self_id:
        return

    user_id = event.user_id
    group_id = event.group_id if hasattr(event, 'group_id') else None

    logger.info(f"[poke] 收到戳一戳: user={user_id}, group={group_id}")
    key = (str(event.self_id), session_key(user_id, group_id))
    # Admit before the serialized conversation queue: bursts must not queue up
    # and produce delayed replies one by one. Group members share this limit.
    if key in _poke_inflight:
        logger.info(f"[poke] 忽略连续戳一戳: user={user_id}, group={group_id}")
        return
    _poke_inflight.add(key)

    try:
        await _handle_poke_chat(bot, user_id, group_id)
    finally:
        _poke_inflight.discard(key)


@serialized_turn(lambda bot, user_id, group_id=None: session_key(user_id, group_id))
async def _handle_poke_chat(bot: Bot, user_id: int, group_id: int = None):
    """处理戳一戳触发的聊天"""
    from .context_builder import build_context_messages
    from .reply_policy import select_reply_policy
    from . import turn_delivery
    from .interaction import track_decision
    from .models import model_manager
    from .memory import memory_manager

    sender_name = str(user_id)
    if group_id:
        try:
            member_info = await bot.get_group_member_info(group_id=group_id, user_id=user_id, no_cache=True)
            raw_name = member_info.get("card") or member_info.get("nickname") or str(user_id)
            sender_name = format_sender_name(raw_name, fallback=str(user_id))
        except Exception as e:
            logger.warning(f"[poke] 获取群成员信息失败: {e}")

    # 获取历史
    history = await memory_manager.get_history(0 if group_id else user_id, group_id, check_compress=True)

    session_id = memory_manager._get_session_id(0 if group_id else user_id, group_id)
    poke_message = f"【群员-{sender_name}】 [戳了戳你]" if group_id else "[戳了戳你]"
    from .planner import plan_chat_action
    from .qq_addressing import MessageTarget
    # Preserve ignored events as context for later participation decisions.
    request = await memory_manager.add_message(
        0 if group_id else user_id, "user", poke_message, group_id,
        name=sender_name if group_id else "系统", sender_id=user_id,
    )
    from .tools import turn_tools
    from .qq_addressing import QQAddressing
    from .turns import prepare_planned_meme, is_meme_only

    sid = getattr(request, "source_id", None)
    async with track_decision(session_id, (sid,) if sid is not None else (), mode="poke") as trace:
        decision = await plan_chat_action(
            session_id=session_id, group_id=group_id or 0, current_source_ids=trace.source_ids,
            current_message=poke_message, mode="passive", is_direct=True,
            default_action="silent", trigger_kind="poke",
            bot_self_id=str(getattr(bot, "self_id", "")),
            current_targets=(MessageTarget(None, user_id, poke_message),),
        )
        trace.plan(decision)
        if not decision.should_continue:
            if decision.action == "wait":
                trace.finish("silent")
            return
        with turn_tools(bot, group_id, user_id, addressing=decision.addressing if group_id else QQAddressing(),
                        history_request_ids=trace.source_ids):
            if decision.action == "poke":
                if not group_id:
                    return
                await turn_delivery.perform_interaction(decision, trace, group_id, user_id)
                if not decision.parts:
                    return
            planned_meme = await prepare_planned_meme(decision)
            reply_policy = select_reply_policy(scene="poke", decision=decision)
            messages = await build_context_messages(
                history=history,
                session_id=session_id,
                user_id=user_id,
                group_id=group_id,
                user_content=poke_message,
                user_name=sender_name,
                reply_policy=reply_policy,
                planner_decision=decision,
                planned_meme=planned_meme,
            )

            # 调用模型
            try:
                response_text = "" if is_meme_only(decision) else await model_manager.run_turn(
                    messages, model=memory_manager.get_session_model(user_id, group_id) or None,
                    role="chat", caller="events:trigger", session_id=session_id,
                    reply_policy=reply_policy, required_tool=decision.required_tool,
                    media_followup=decision.media_followup,
                )
                await turn_delivery.finish_response_turn(
                    bot, None, user_id, group_id, response=response_text, trace=trace,
                    reply_policy=reply_policy, planner_decision=decision, planned_meme=planned_meme,
                )
            except Exception as error:
                from .agent_runner import DeliveryUncertain
                if not await turn_delivery.finalize_media(user_id, group_id, trace=trace):
                    trace.finish("unconfirmed" if isinstance(error, DeliveryUncertain) else "failed")
                logger.error(f"[poke] 处理戳一戳失败: {error}")
