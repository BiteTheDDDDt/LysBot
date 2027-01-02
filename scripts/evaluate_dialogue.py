"""Replay synthetic group turns. Default is offline. No QQ transport or executable tools."""
import argparse
import asyncio
from collections import Counter
from contextlib import redirect_stdout
from dataclasses import dataclass
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch


@dataclass(frozen=True)
class Case:
    name: str
    replies: tuple[str, ...]
    incoming: tuple[tuple[int, str], ...]
    # Expected reply version (in chronological order) and zero-based source positions.
    reply: int | None = None
    sources: tuple[int, ...] = (0,)
    history: tuple[str, ...] = ()
    renew: bool = False
    before: tuple[tuple[str, str], ...] = ()
    during: tuple[tuple[str, str], ...] = ()


FOLLOWUPS = (
    Case("followup", ("十公里跑了五十分钟，平均配速五分",), ((1, "那按你这个配速半马多久"),), 0),
    Case("clarify", ("蓝线不用换乘，红线要换两次",), ((2, "你说的蓝线要不要单独买票"),), 0),
    Case("correction", ("三份各二十，一共六十",), ((1, "你漏算了打包费，再加三块是多少"),), 0),
    Case("supplement", ("你打算留多少钱吃饭",), ((1, "三百"), (1, "我说的是一周，帮我平均到每天")), 0, (0, 1)),
    Case("bystander", ("要我按几个人算",), ((2, "楼下的猫又来了"), (1, "就按五个人平分一百二")), 0, (1,)),
    Case("previous", ("三个人均摊一百五，每人五十", "北门离地铁近"), ((1, "刚才你算的改成五个人呢"),), 0),
    Case("new_version", ("先从东门走", "改到北门，离地铁更近"), ((1, "东门堵了"), (2, "你为啥改到北门")), 1, (1,), renew=True),
    Case("other_people", ("我走北门",), ((2, "小林你坐几号车"),), history=("小林：我也去了",)),
    Case("same_subject", ("周三那场我记得七点开始",), ((2, "阿杰你买的周三还是周四"),)),
    Case("unrelated", ("我猜第三个",), ((1, "午饭点的面又坨了"),)),
    Case("acknowledged", ("一共是六十六",), ((1, "收到，已经转了"),)),
    Case("laughter", ("甲方连周末都想要个备选方案",), ((1, "哈哈哈哈哈哈"),)),
    Case("loop_end", ("我押反了", "又押反了", "下次反着买"), ((2, "哈哈"),)),
)
SOCIAL = (
    Case("bet", ("我押橘猫赢",), ((1, "你输了拿什么赔我"),), 0),
    Case("role", ("店长明明是那只猫",), ((2, "那你在这店里算什么职位"),), 0),
    Case("callback", ("我可以当裁判",), ((2, "裁判你倒是吹哨啊"),), 0),
    Case("choice", ("这波我全要",), ((1, "不许全要，奶茶和炸鸡你必须选一个"),), 0),
    Case("fresh_followup", ("我也报个名",), ((2, "那你给咱这个草台班子起个队名吧"),), 0),
    Case("third_party", ("我也去凑热闹",), ((1, "小李你去不去"),)),
    Case("new_topic", ("怪我投的那一票",), ((1, "地铁又晚点了"), (2, "我也是，卡在上一站"))),
    Case("end_of_joke", ("我当裁判", "红牌警告", "我也下场了"), ((1, "笑死"), (2, "草"))),
)
# The same subject can continue around a Bot interjection. Pair background
# chatter with turns that really do depend on what the Bot said.
THREADS = (
    Case("narrator", ("每天先跑五公里",), ((1, "我是看使用量分配训练时间的"),),
         before=(("user", "群友1: 我把这个群的模型全拉去跑步了"),)),
    Case("ask_runner", ("每天先跑五公里",), ((1, "那你自己今天打算跑几圈"),), 0,
         before=(("user", "群友1: 我把这个群的模型全拉去跑步了"),)),
    Case("already_joined", ("那我争取摸鱼",), ((1, "这套系统别的不行，训练倒是很稳定"),),
         before=(("user", "群友1: 我把模型拉去跑步了"), ("assistant", "每天五公里"),
                 ("user", "群友1: 训练时间跟用量挂钩"))),
    Case("comment_to_group", ("提前退休",), ((2, "好羡慕啊"),),
         before=(("user", "群友1: 等退休了就天天摸鱼"),)),
    Case("word_association", ("绿到反光",), ((2, "午饭一盘青菜"),),
         before=(("user", "群友1: 今天基金又全绿了"),)),
    Case("explaining", ("蛋炒饭也挺好",), ((1, "主要是这边餐馆全关了"),),
         before=(("user", "群友1: 假期完全没大菜啊"),)),
    Case("moving_on", ("招牌保住了",), ((1, "旁边那家倒还行"),),
         before=(("user", "群友1: 这家店招牌真难吃"), ("assistant", "招牌是木头做的"),
                 ("user", "群友1: 我下次不来了"))),
    Case("parallel", ("我当裁判",), ((2, "你先开，我手头这局还没打完"),),
         history=("群友1: 现在上号吗",), before=(("user", "群友1: 今晚可以打两把"), ("user", "群友2: 行啊"))),
    Case("press_for_reason", ("这次我押左边",), ((1, "你刚才为什么不选右边"),), 0,
         before=(("user", "群友1: 你选哪边"), ("assistant", "左边"), ("user", "群友1: 真确定吗"))),
    Case("answer_budget", ("那你预算多少",), ((1, "一百左右"),), 0,
         before=(("user", "群友1: 这附近吃啥"),)),
    Case("thinking_aloud", ("我押右边",), ((1, "我就不信这次还输"),),
         before=(("user", "群友1: 你选哪边"), ("assistant", "我选右边"), ("user", "群友1: 真的？"))),
    Case("indirect_call", ("我报个名",), ((1, "报名的这位说下特长吧"),), 0,
         before=(("user", "群友1: 快报名"),)),
)
PACE = (
    Case("uncertain_reaction", ("我发了一段语音",), ((1, "？"),)),
    Case("actual_request", ("我发了一段语音",), ((1, "只有一秒，能重新发长一点的吗"),), 0),
    Case("after_opinion", ("这个版本打开文档比较快",), ((2, "我用下来还是另一个更顺手"),),
         before=(("user", "群友1: 你两个都试过吗"),)),
    Case("long_exchange", ("新同事还得有人带",), ((2, "以后可能都是机器干了"),),
         before=(("assistant", "公司在招培训师"), ("user", "群友1: 教谁呢"),
                 ("assistant", "给企业做培训"), ("user", "群友1: 开发培训啊"))),
    Case("genuine_followup", ("新同事还得有人带",), ((2, "你说的培训具体教什么？"),), 0,
         before=(("assistant", "公司在招培训师"), ("user", "群友1: 教谁呢"),
                 ("assistant", "给企业做培训"), ("user", "群友1: 开发培训啊"))),
    Case("already_answered", ("北门碰头",), ((2, "你说几点到北门？"),),
         during=(("assistant", "我六点到北门"),)),
    Case("already_answered_by_member", ("还是原来那家店",), ((2, "你说的是哪家？"),),
         during=(("user", "群友1: 老街口那家面馆"), ("user", "群友2: 懂了，谢谢"))),
    Case("still_needed", ("北门碰头",), ((2, "你能把北门的地址发一下吗"),), 0,
         during=(("assistant", "我六点到北门"),)),
)
GROUP = 900000001
SID = f"group_{GROUP}"


async def replay(case, *, live, render):
    from src.plugins.llm_chat import chat, followups, model_adapters, models, planner
    from src.plugins.llm_chat.model_types import Message
    from src.plugins.llm_chat.reply_policy import select_reply_policy

    history, pending, versions = [], [], []
    now = datetime.now()

    def add(role, text):
        source = len(history) + 1
        stamp = now - timedelta(seconds=30 - source)
        history.append(Message(role, text, source_id=source, timestamp=stamp.isoformat()))
        return source

    def answer(text):
        source = add("assistant", text)
        previous = versions[-1] if case.renew and versions else None
        w = followups.answered(GROUP, text, message_ids=(500 + source,), previous=previous)
        w.answer_source_id = source
        versions.append(w)

    for role, text in case.before:
        add(role, text)
    for text in case.replies[:-1] if case.renew else case.replies:
        answer(text)
    for line in case.history:
        add("user", line)
    for i, (sender, line) in enumerate(case.incoming):
        if case.renew and i == 1:
            answer(case.replies[-1])
        name = f"群友{sender}"
        event = SimpleNamespace(group_id=GROUP, user_id=sender, self_id=999, message_id=300 + i,
                                _llm_memory_source_id=add("user", f"【群员-{name}】 {line}"),
                                _llm_followup_snapshot=followups.snapshot(GROUP), get_plaintext=lambda s=line: s)
        pending.append(chat.PendingMessage(sender, name, line, event))

    for role, text in case.during:
        add(role, text)
    events = [pm.event for pm in pending]
    options = chat._followup_inputs(events)
    body, targets = chat._group_plan_input(pending, options)
    usage = Counter()
    original = models.model_manager.chat

    async def call(*args, **kwargs):
        if not live:
            # The scripted choice exercises the wire protocol independently of the expected object.
            target = "bot" if len(versions) == 1 else f"B{len(versions) - (case.reply or 0)}"
            return json.dumps({"action": "silent" if case.reply is None else "reply",
                               "responding_to": "other" if case.reply is None else target,
                               "requests": [f"M{i + 1}" for i in case.sources]})
        result = await original(*args, **kwargs)
        usage["tokens"] += (getattr(result, "usage", {}) or {}).get("total_tokens") or 0
        return result

    start = time.monotonic()
    with (
        patch.object(planner.memory_manager, "get_recent_session_messages", AsyncMock(return_value=history)),
        patch.object(planner.memory_manager, "self_context", AsyncMock(return_value="")),
        patch.object(planner, "group_bot_ids", return_value=("999",)),
        patch.object(models.model_manager, "chat", call),
        patch.object(model_adapters, "model_supports_tools", return_value=False),
    ):
        decision = await planner.plan_chat_action(
            session_id=SID, group_id=GROUP, current_message=body, numbered_current=True, is_direct=False,
            bot_self_id="999", followup=options, default_action="silent", current_targets=targets,
            current_source_ids=chat._current_source_ids(events),
        )
        chosen = decision.should_continue
        if not chosen:
            verdict = "miss" if case.reply is not None else "ok"
        elif case.reply is None:
            verdict = "intrusion"
        elif decision.followup_anchor is not versions[case.reply] or decision.request_indices != case.sources:
            verdict = "wrong_target"
        else:
            verdict = "ok"
        row = dict(case=case.name, verdict=verdict, route=decision.route, action=decision.action,
                   proposed=decision.audit["proposed_action"], proposed_route=decision.audit.get("proposed_route"),
                   initial_mode=decision.reply_mode,
                   target=decision.audit["responding_to"], adjustment=decision.audit.get("adjustment"))
        if render and chosen and decision.parts_label == "text" and decision.action in ("reply", "close"):
            requests = [pending[i] for i in decision.request_indices]
            sources = chat._current_source_ids(pm.event for pm in requests)
            others, represented = chat._format_nearby_context(pending, requests, None)
            thread, linked = followups.reference(decision.followup_anchor)
            recent = "\n".join(filter(None, (thread, others)))
            authors = len({pm.user_id for pm in requests})
            content, guidance, _ = chat._group_content(requests, authors, others)
            policy = select_reply_policy(scene="multiuser" if authors > 1 else "chat",
                                         decision=decision, implicit_followup=True)
            messages = await chat.build_context_messages(
                history=[m for m in history if m.source_id not in sources], session_id=SID, user_id=0,
                group_id=GROUP, user_content=content, extra_system=guidance, recent_context=recent,
                planner_decision=decision, reply_policy=policy,
            )
            result = await models.model_manager.run_turn(
                followups.without_repeats(messages, {**linked, **represented}, reference=recent),
                session_id=SID, caller="eval:dialogue", reply_policy=policy,
            )
            row.update(mode=result.reply_policy.mode, chars=len(result.strip()),
                       four_han=bool(re.fullmatch(r"[\u4e00-\u9fff]{4}", result.strip())),
                       declined=not result.agent_run.should_reply)
    return dict(row, ms=round((time.monotonic() - start) * 1000), tokens=usage["tokens"])


async def evaluate(args):
    import nonebot
    nonebot.init()
    from src.plugins.llm_chat import followups, models, tools
    from src.plugins.llm_chat.llm_logger import drain_usage_tasks
    from src.plugins.llm_chat.usage_db import close_db

    rows = []
    try:
        with patch.object(tools, "execute_tool", AsyncMock(side_effect=AssertionError("tools disabled"))) as execute:
            for case in args.cases:
                with patch.object(followups, "windows", {}):
                    try:
                        rows.append(await replay(case, live=args.live, render=args.render))
                    except Exception as exc:
                        rows.append(dict(case=case.name, verdict="error", error=type(exc).__name__))
            execute.assert_not_awaited()
    finally:
        await drain_usage_tasks()
        await close_db()
        for adapter in models.model_manager._adapters.values():
            if getattr(adapter, "client", None):
                await adapter.client.close()
    return {"live": args.live, "verdicts": Counter(r["verdict"] for r in rows),
            "tokens": sum(r.get("tokens", 0) for r in rows), "ms": sum(r.get("ms", 0) for r in rows),
            "rendered": sum(bool(r.get("chars")) for r in rows),
            "four_han": sum(bool(r.get("four_han")) for r in rows), "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Use configured participation models. May incur cost.")
    parser.add_argument("--render", action="store_true", help="Also run the tool-free planner and chat for text replies.")
    suites = {"followups": FOLLOWUPS, "social": SOCIAL, "threads": THREADS, "pace": PACE}
    suites["all"] = FOLLOWUPS + SOCIAL + THREADS + PACE
    parser.add_argument("--suite", choices=suites, default="all")
    args = parser.parse_args()
    args.cases = suites[args.suite]
    if args.render and not args.live:
        parser.error("--render requires --live")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    with tempfile.TemporaryDirectory(prefix="lys-dialogue-") as temp:
        os.environ.update(LLM_CHAT_DATA_DIR=temp, LLM_CHAT_DATABASE_PATH=str(Path(temp) / "history.db"),
                          MEMORY_INDEX_ENABLED="false")
        if not args.live:
            os.environ.update(MODEL_GENERAL="openai:offline", OPENAI_API_KEY="offline")
        with open(os.devnull, "w", encoding="utf-8") as sink, redirect_stdout(sink):
            import nonebot
            try:
                result = asyncio.run(evaluate(args))
            finally:
                nonebot.logger.remove()  # Release the temporary log files before cleanup on Windows.
    print(json.dumps(result, ensure_ascii=False))
    return int(bool(result["verdicts"].get("error")) or
               (not args.live and result["verdicts"]["ok"] != len(args.cases)))


if __name__ == "__main__":
    raise SystemExit(main())
