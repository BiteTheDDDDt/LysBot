import unittest
from datetime import datetime
from unittest.mock import AsyncMock, patch

import nonebot

nonebot.init()

from src.plugins.llm_chat import followups, planner, proactive
from src.plugins.llm_chat.model_types import Message


class ParticipationPaceTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        clock = self.enterContext(patch.object(planner, "datetime", wraps=datetime))
        clock.now.side_effect = lambda tz: datetime(2026, 12, 27, 13, 20, 0, tzinfo=tz)
        self.history = self.enterContext(patch.object(
            planner.memory_manager, "get_recent_session_messages", AsyncMock(return_value=[])))
        self.enterContext(patch.object(planner.memory_manager, "self_context", AsyncMock(return_value="")))
        self.enterContext(patch.object(proactive.proactive_manager, "get_recent_targets", return_value=[]))
        self.ask = self.enterContext(patch.object(
            planner, "_request_action", AsyncMock(return_value={"action": "silent"})))

    async def test_followup_pace_precedes_thread_filter_and_excludes_current_batch(self):
        self.history.return_value = [
            Message("assistant" if i in (1, 2, 5, 9) else "user", f"此前第{i}条",
                    source_id=i, timestamp="2026-12-27T13:19:47")
            for i in range(1, 10)
        ] + [
            Message("assistant", "内部判断", is_thinking=True, timestamp="2026-12-27T13:19:58"),
            Message("user", "第一句", source_id=10), Message("user", "第二句", source_id=11),
        ]
        previous = followups.Window(1, "接上轮", request_start=8)
        await planner.plan_chat_action(
            session_id="group_7", group_id=7, current_message="第一句，第二句", current_source_ids=(10, 11),
            is_direct=False, followup=followups.Options.collect([(1, (previous,)), (1, (previous,))]),
        )
        prompt = self.ask.await_args.args[0]
        self.assertIn("本群最近 8 条（不含本批请求）里你发了 3 条，距你上次发言 13 秒", prompt)
        self.assertNotIn("此前第5条", prompt)
        self.assertIn("此前第9条", prompt)
        self.assertEqual(prompt.count("第一句"), 1)
        self.history.assert_awaited_once()

    async def test_queued_followup_distinguishes_intervening_answer_and_current_batch(self):
        self.history.return_value = [
            Message("user", "准备出门了", sender_id=10, source_id=1, timestamp="2026-12-27T13:17:00"),
            Message("assistant", "北门见", source_id=2, timestamp="2026-12-27T13:18:00"),
            Message("user", "几点到", sender_id=10, source_id=3, timestamp="2026-12-27T13:19:00"),
            Message("assistant", "六点到", source_id=4, timestamp="2026-12-27T13:19:30"),
            Message("user", "谢谢", sender_id=12, source_id=5, timestamp="2026-12-27T13:19:35"),
        ]
        options = followups.Options.collect([(10, (followups.Window(1, "北门见", answer_source_id=2),))])
        await planner.plan_chat_action(session_id="group_7", group_id=7, current_message="几点到",
                                       is_direct=False, current_source_ids=(3,), followup=options)
        prompt = self.ask.await_args.args[0]
        self.assertIn("[本批第1条到达后] Bot: 六点到", prompt)
        self.assertIn("[本批第1条到达后] 谢谢", prompt)
        self.assertIn("2 条群友发言来自 2 人", prompt)
        self.assertIn("最早一条距今 180 秒", prompt)
        self.assertEqual(prompt.count("几点到"), 1)

    async def test_idle_uses_only_preselected_exchange(self):
        await planner.plan_chat_action(session_id="group_7", group_id=7, current_message="",
                                       recent_context="刚聊完的片段", mode="proactive", is_direct=False, trigger_kind="idle")
        self.history.assert_not_awaited()
        self.assertIn("刚聊完的片段", self.ask.await_args.args[0])
        self.assertEqual(self.ask.await_args.kwargs["role"], "participation")

    async def test_proactive_judgment_uses_only_contiguous_tail_for_pace(self):
        sampled = Message("assistant", "较早采样", timestamp="2026-12-27T12:00:00")
        tail = [Message("assistant", "上次回复", timestamp="2026-12-27T13:19:25+08:00"),
                Message("user", "上一句", timestamp="2026-12-27T13:19:50+08:00")]
        with (
            patch.object(planner.memory_manager, "proactive_window", AsyncMock(return_value=([sampled, *tail], 65, 1))),
            patch.object(planner.memory_manager, "advance_proactive_cursor", AsyncMock()),
        ):
            await planner.plan_chat_action(
                session_id="group_7", group_id=7, current_message="当前发言", mode="proactive",
                is_direct=False, unread_through=89, current_source_ids=(89,),
            )
        self.assertIsNone(self.ask.await_args.kwargs.get("question"))
        text = self.ask.await_args.args[0]
        self.assertIn("本群最近 2 条（不含本批请求）里你发了 1 条，距你上次发言 35 秒", text)
        self.assertIn("较早采样", text)
        self.history.assert_not_awaited()

    async def test_pace_is_limited_to_group_conversation(self):
        self.history.return_value = [Message("assistant", "上次回复", timestamp="2026-12-27T13:18:00")]
        for group, trigger in [(0, "message"), (7, "idle"), (7, "message")]:
            with self.subTest(group=group, trigger=trigger):
                await planner.plan_chat_action(
                    session_id="group_7" if group else "private_7", group_id=group,
                    current_message="来啦", trigger_kind=trigger,
                )
                prompt = self.ask.await_args.args[0]
                self.assertEqual("距你上次发言 120 秒" in prompt, bool(group))

    def test_unreliable_time_or_no_own_turn_gives_no_pace(self):
        self.assertEqual(planner._group_pace([Message("user", "第一句")]), "")
        for stamp in (None, "invalid", "2026-12-27T13:20:01"):
            self.assertEqual(planner._group_pace([Message("assistant", "上一句", timestamp=stamp)]), "")
