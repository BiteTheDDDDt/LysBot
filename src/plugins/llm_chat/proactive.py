"""主动发言模块 - 智能判断版"""
import asyncio
import time
from typing import Dict, List, Optional
from dataclasses import dataclass

from nonebot import logger
from nonebot.adapters.onebot.v11 import Bot, MessageSegment

from .models import model_manager
from .memory import memory_manager
from .interaction import DecisionTrace, end_wait, track_decision
from .config import config
from .delivery import deliver_once
from .repeat import WINDOW_SECONDS as REPEAT_WINDOW_SECONDS, repeat_manager
from .context_builder import build_context_messages
from .reply_policy import select_reply_policy
from .planner import PlannerDecision, plan_chat_action, plan_repeat
from .qq_addressing import MessageTarget
from . import turn_delivery
from .turns import is_meme_only, prepare_planned_meme
from .conversation import ensure_send_allowed, serialized_turn

# Internal participation tuning; not operator-facing settings.
PLANNER_COOLDOWN_SECONDS = 30 * 60
CHECK_WINDOW_SECONDS = 5 * 60


@dataclass
class RecentMessage:
    """最近消息记录"""
    content: str
    timestamp: float
    user_id: int
    message_id: int | None = None
    sender_name: str = ""
    directed: bool = False
    arrived_at: float | None = None
    source_id: int | None = None


class ProactiveManager:
    """主动发言管理器 - 智能判断版"""

    def __init__(self):
        # Confirmed unsolicited deliveries and planning attempts have separate pacing.
        self.cooldowns: Dict[int, float] = {}
        self.planner_cooldowns: Dict[int, float] = {}
        # 最近消息缓存 {group_id: [RecentMessage]}，用于判断窗口
        self._recent_messages: Dict[int, List[RecentMessage]] = {}
        # Planner 主动选择 wait 后的延迟重规划任务。
        self._wait_tasks: Dict[int, asyncio.Task] = {}

    def cancel_wait(self, group_id: int) -> None:
        """Cancel a pending proactive wait, normally because a direct turn won."""
        task = self._wait_tasks.pop(group_id, None)
        if task and not task.done() and task is not asyncio.current_task():
            task.cancel()

    async def close_waits(self) -> None:
        """Drain deferred participation before the conversation and database shut down."""
        tasks = list(self._wait_tasks.items())
        for group_id, _ in tasks:
            self.cancel_wait(group_id)
        await asyncio.gather(*(task for _, task in tasks if task is not asyncio.current_task()),
                             return_exceptions=True)

    def _schedule_wait_replan(
        self,
        *,
        bot: Bot,
        group_id: int,
        message: str,
        request_text: str,
        user_id: int,
        source_id: int | None,
        current_targets: tuple[MessageTarget, ...],
        decision: PlannerDecision,
        wait_started_at: Optional[float],
        wait_replans: int,
    ) -> bool:
        """Schedule one bounded proactive replan while preserving a 120s deadline."""
        loop = asyncio.get_running_loop()
        started_at = wait_started_at if wait_started_at is not None else loop.time()
        max_total = max(1, int(config.planner_wait_max_seconds))
        max_replans = max(1, int(config.planner_wait_max_replans))
        elapsed = loop.time() - started_at
        remaining = max_total - elapsed
        if remaining <= 0 or wait_replans >= max_replans:
            logger.info(
                f"[主动发言] 群 {group_id} wait 已结束 "
                f"(elapsed={elapsed:.1f}s replans={wait_replans}/{max_replans})"
            )
            self.cancel_wait(group_id)
            return False

        delay = min(float(decision.wait_delay_seconds), remaining)
        self.cancel_wait(group_id)

        async def resume() -> None:
            try:
                logger.info(
                    f"[主动发言] 群 {group_id} wait {delay:.1f}s 后重规划 "
                    f"({wait_replans + 1}/{max_replans})"
                )
                await asyncio.sleep(delay)
                await self.try_proactive(
                    bot,
                    group_id,
                    message,
                    user_id,
                    request_text=request_text,
                    source_id=source_id,
                    current_targets=current_targets,
                    _deferred=True,
                    _wait_started_at=started_at,
                    _wait_replans=wait_replans + 1,
                )
            except asyncio.CancelledError:
                await end_wait(f"group_{group_id}", (source_id,), "proactive", decision, "cancelled")
                logger.debug(f"[主动发言] 群 {group_id} 的 wait 被取消")
                raise
            finally:
                if self._wait_tasks.get(group_id) is asyncio.current_task():
                    self._wait_tasks.pop(group_id, None)

        self._wait_tasks[group_id] = asyncio.create_task(
            resume(),
            name=f"planner-wait-proactive-{group_id}",
        )
        return True


    def is_on_cooldown(self, group_id: int) -> bool:
        """Throttle delivered proactive actions within each group."""
        if group_id not in self.cooldowns:
            return False
        return time.monotonic() - self.cooldowns[group_id] < config.proactive_cooldown


    def set_cooldown(self, group_id: int):
        """设置冷却"""
        self.cooldowns[group_id] = time.monotonic()

    def is_on_planner_cooldown(self, group_id: int) -> bool:
        """检查是否处于主动发言规划冷却期。"""
        if group_id not in self.planner_cooldowns:
            return False
        return time.monotonic() - self.planner_cooldowns[group_id] < PLANNER_COOLDOWN_SECONDS

    def set_planner_cooldown(self, group_id: int):
        """设置主动发言规划冷却。"""
        self.planner_cooldowns[group_id] = time.monotonic()

    def add_recent_message(self, group_id: int, content: str, user_id: int, message_id: int | None = None,
                           *, sender_name: str = "", directed: bool = False, arrived_at: float | None = None,
                           source_id: int | None = None):

        """添加最近消息到缓存"""
        from .image_observations import unsolicited_view
        content = unsolicited_view(content)
        if group_id not in self._recent_messages:
            self._recent_messages[group_id] = []

        self._recent_messages[group_id].append(RecentMessage(
            content=content,
            timestamp=time.time(),
            user_id=user_id,
            message_id=message_id,
            sender_name=sender_name,
            directed=directed,
            arrived_at=arrived_at,
            source_id=source_id,
        ))

        # 清理超过检查窗口的旧消息
        cutoff = time.time() - CHECK_WINDOW_SECONDS
        self._recent_messages[group_id] = [
            m for m in self._recent_messages[group_id]
            if m.timestamp > cutoff
        ][-100:]

    def get_recent_targets(self, group_id: int):
        cutoff = time.time() - CHECK_WINDOW_SECONDS
        return [MessageTarget(m.message_id, m.user_id, m.content, (m.sender_name,), source_id=m.source_id)
                for m in self._recent_messages.get(group_id, [])[-12:] if m.timestamp > cutoff]

    def get_nearby_unaddressed(self, group_id: int, from_arrival: float, to_arrival: float) -> list[RecentMessage]:
        return sorted(
            (message for message in self._recent_messages.get(group_id, ())
             if not message.directed and message.arrived_at is not None
             and from_arrival <= message.arrived_at < to_arrival),
            key=lambda message: message.arrived_at,
        )

    def get_recent_messages_text(self, group_id: int, window_seconds: int = None, *, exclude_ids=()) -> str:
        """获取最近检查窗口内的消息文本

        Args:
            group_id: 群号
            window_seconds: 时间窗口秒数，默认使用 CHECK_WINDOW_SECONDS
        """
        if window_seconds is None:
            window_seconds = CHECK_WINDOW_SECONDS

        if group_id not in self._recent_messages:
            return ""

        cutoff = time.time() - window_seconds
        recent = [m for m in self._recent_messages[group_id] if m.timestamp > cutoff and m.source_id not in exclude_ids]

        if not recent:
            return ""

        # 格式化为简洁的上下文
        lines = []
        for m in recent:
            lines.append(f"用户{m.user_id}: {m.content}")
        return "\n".join(lines)

    async def generate_proactive_response(
        self,
        group_id: int,
        recent_context: str,
        trigger_message: str = "",
        planner_decision: Optional[PlannerDecision] = None,
        planned_meme: Optional[dict] = None,
        reply_policy=None,
    ) -> str:
        """生成主动发言内容"""
        session_id = f"group_{group_id}"

        # 获取历史记录作为上下文（主动发言时检查压缩）
        history = await memory_manager.get_history(0, group_id, check_compress=True)

        # Previous participation decisions are not user requests or fresh evidence.
        from .image_observations import unsolicited_view
        recent_context = unsolicited_view(recent_context)
        trigger_message = unsolicited_view(trigger_message)

        extra_system = "自然接话，不复述群友或主动解说图片。"
        # 主动发言原本只把最近 5 条普通历史交给 chat 模型；保留这个 token 边界。
        # Participation hides image observations to avoid unsolicited narration;
        # execution still needs the actual nearby evidence to answer a question.
        trigger_ids = {row.source_id for row in planner_decision.addressing.candidates
                       if row.origin == "current" and row.source_id is not None} if planner_decision else set()
        context_history = [m for m in history if not m.is_thinking and m.source_id not in trigger_ids][-5:]
        if trigger_message and trigger_ids:
            covered = trigger_ids | {m.source_id for m in context_history if m.source_id is not None}
            recent_context = self.get_recent_messages_text(group_id, exclude_ids=covered)
        reply_policy = reply_policy or select_reply_policy(scene="proactive", decision=planner_decision)
        messages = await build_context_messages(
            history=context_history,
            session_id=session_id,
            user_id=0,
            group_id=group_id,
            user_content=trigger_message.strip() or recent_context.strip(),
            recent_context=recent_context if trigger_message.strip() else "",
            extra_system=extra_system,
            reply_policy=reply_policy,
            planner_decision=planner_decision,
            planned_meme=planned_meme,
        )

        return await model_manager.run_turn(
            messages, model=memory_manager.get_session_model(0, group_id) or None,
            role="chat", caller="proactive:speak", reply_policy=reply_policy, session_id=session_id,
            required_tool=(planner_decision.required_tool if planner_decision else None),
            media_followup=(planner_decision.media_followup if planner_decision else True),
        )

    async def try_proactive(self, bot: Bot, group_id: int, message: str, user_id: int = 0, *,
                            request_text: Optional[str] = None,
                            source_id: int | None = None,
                            current_targets: tuple[MessageTarget, ...] = (),
                            _deferred: bool = False, _wait_started_at=None, _wait_replans=0,
                            _recorded: bool = False, repeat_candidate: str = "") -> bool:
        if not _deferred and not _recorded:
            self.add_recent_message(group_id, message, user_id, source_id=source_id)
        source_ids = (source_id,) if source_id is not None else ()
        # The serialized background turn can also be skipped before its body runs.
        async with track_decision(f"group_{group_id}", source_ids, mode="proactive") as trace:
            if repeat_candidate:
                trace.data["trigger"] = "repeat"
            trace.skip("会话正忙或暂不可用")
            return await self._try_proactive(
                bot, group_id, message, user_id, trace=trace,
                request_text=message if request_text is None else request_text,
                source_id=source_id, current_targets=current_targets,
                _deferred=_deferred, _wait_started_at=_wait_started_at, _wait_replans=_wait_replans,
                repeat_candidate=repeat_candidate,
            )

    async def _try_repeat(self, bot: Bot, group_id: int, text: str, trace: DecisionTrace) -> bool:
        started = time.monotonic()
        nearby = self.get_recent_messages_text(group_id, REPEAT_WINDOW_SECONDS, exclude_ids=trace.source_ids)
        try:
            decision = await plan_repeat(group_id=group_id, text=text, recent_context=nearby[-400:])
        except Exception:
            trace.plan(None)
            return False
        trace.plan(decision)
        if decision.action != "repeat":
            return False
        if time.monotonic() - started > REPEAT_WINDOW_SECONDS:
            trace.skip("复读窗口已结束")
            return False

        async def send():
            ensure_send_allowed(group_id)
            repeat_manager.mark_attempted(group_id)
            return await bot.send_group_msg(group_id=group_id, message=MessageSegment.text(text))

        try:
            status, receipt = await deliver_once(send, session_id=trace.session_id)
        except Exception as error:
            logger.warning(f"[复读] 发送失败 group={group_id} type={type(error).__name__}")
            trace.finish("failed")
            return False
        if status != "sent":
            trace.finish(status)
            return False
        trace.sent(message_ids=(receipt["message_id"],), text=True)
        self.set_cooldown(group_id)
        await memory_manager.add_message(0, "assistant", text, group_id)
        return True

    @serialized_turn(lambda self, bot, group_id, *args, **kwargs: f"group_{group_id}", background=True)
    async def _try_proactive(
        self,
        bot: Bot,
        group_id: int,
        message: str,
        user_id: int = 0,
        *,
        trace: DecisionTrace,
        request_text: str,
        source_id: int | None = None,
        current_targets: tuple[MessageTarget, ...] = (),
        _deferred: bool = False,
        _wait_started_at: Optional[float] = None,
        _wait_replans: int = 0,
        repeat_candidate: str = "",
    ) -> bool:
        """尝试主动发言，返回是否触发了发言

        Args:
            bot: 机器人实例
            group_id: 群号
            message: 当前收到的消息
            user_id: 发送者ID
        """
        if not config.enable_proactive:
            trace.skip("主动发言未启用")
            return False

        if self.is_on_cooldown(group_id):
            trace.skip("主动发言冷却中")
            return False
        if not _deferred and group_id in self._wait_tasks:
            trace.skip("已有主动发言在等待重规划")
            return False
        # A wave lasts a minute. Never spend or reset the ordinary 30-minute
        # planning interval or advance the unread cursor for a repeat decision.
        if repeat_candidate:
            repeat_manager.mark_checked(group_id, repeat_candidate)
            return await self._try_repeat(bot, group_id, repeat_candidate, trace)
        if not _deferred and self.is_on_planner_cooldown(group_id):
            trace.skip("主动判断冷却中")
            return False

        # Events accumulate in the same recent group context between planner calls.
        recent_context = self.get_recent_messages_text(group_id)
        if not recent_context:
            trace.skip("没有近期群聊上下文")
            return False

        self.set_planner_cooldown(group_id)
        trigger_reason = "Planner wait 延迟重规划" if _deferred else "近期群聊"
        planner_decision = None
        try:
            logger.info(f"[主动发言] 触发判断: {trigger_reason}, 群: {group_id}")

            current_source_ids = (source_id,) if source_id is not None else ()
            planner_decision = await plan_chat_action(
                session_id=f"group_{group_id}",
                group_id=group_id,
                current_message=message,
                recent_context=recent_context,
                mode="proactive",
                replan=_deferred,
                unread_through=None if _deferred else source_id,
                bot_self_id=str(bot.self_id),
                is_direct=False,
                default_action="silent",
                current_targets=current_targets,
                current_source_ids=current_source_ids,
            )
            trace.plan(planner_decision)
            if planner_decision.action == "wait":
                scheduled = self._schedule_wait_replan(
                    bot=bot,
                    group_id=group_id,
                    message=message,
                    request_text=request_text,
                    user_id=user_id,
                    source_id=source_id,
                    current_targets=current_targets,
                    decision=planner_decision,
                    wait_started_at=_wait_started_at,
                    wait_replans=_wait_replans,
                )
                trace.finish("waiting" if scheduled else "not_sent")
                return False

            if not planner_decision.should_continue:
                return False
            from .tools import turn_tools

            with turn_tools(bot, group_id, user_id, addressing=planner_decision.addressing,
                            current_user_text=request_text, history_request_ids=current_source_ids):
                poke_sent = False
                if planner_decision.action == "poke":
                    # Unsolicited interaction is scoped to the current speaker.
                    if not user_id:
                        return False
                    planner_decision.poke_target_id = "sender"
                    done = await turn_delivery.perform_interaction(planner_decision, trace, group_id, user_id)
                    if not trace.delivered:
                        return False
                    poke_sent = True
                    self.set_cooldown(group_id)
                    if done:
                        return True

                planned_meme = await prepare_planned_meme(planner_decision)
                policy = select_reply_policy(scene="proactive", decision=planner_decision)
                response = ""
                if is_meme_only(planner_decision):
                    if not planned_meme:
                        return poke_sent
                else:
                    try:
                        response = await self.generate_proactive_response(
                            group_id, recent_context, trigger_message=message, planner_decision=planner_decision,
                            planned_meme=planned_meme, reply_policy=policy,
                        )
                    except Exception:
                        if not await turn_delivery.finalize_media(user_id, group_id, trace=trace):
                            raise
                        if trace.delivered:
                            self.set_cooldown(group_id)
                        return trace.delivered

                sent = await turn_delivery.finish_response_turn(
                    bot, None, user_id, group_id, response=response, trace=trace, reply_policy=policy,
                    planner_decision=planner_decision, planned_meme=planned_meme,
                )
                if sent:
                    self.set_cooldown(group_id)
                return sent or poke_sent

        except Exception as e:
            from .agent_runner import DeliveryUncertain

            if planner_decision is None:
                trace.plan(None)
            else:
                trace.finish("unconfirmed" if isinstance(e, DeliveryUncertain) else "failed")
            logger.exception(f"[主动发言] 群 {group_id} 处理异常")

        return trace.delivered


# 全局管理器实例
proactive_manager = ProactiveManager()
