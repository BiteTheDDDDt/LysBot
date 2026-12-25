import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import nonebot

nonebot.init()
from src.plugins.llm_chat import chat, commands, events, followups, planner
from src.plugins.llm_chat.model_types import Message


class FollowupSourceTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(patch.object(followups, "windows", {}))
        self.event = SimpleNamespace(group_id=7, message_id=80, user_id=42, self_id=11,
                                     to_me=True, sender=SimpleNamespace(card="甲", nickname="甲"),
                                     _llm_memory_source_id=41, _llm_received_at=3.0,
                                     get_plaintext=lambda: "查预算")

    async def test_same_wording_other_sender_keeps_its_own_message(self):
        pending = chat.PendingMessage(42, "甲", "查预算", self.event)
        row = SimpleNamespace(source_id=42, message_id=81, user_id=43, sender_name="乙", content="先按三百元算")
        with patch.object(chat.proactive_manager, "get_nearby_unaddressed", return_value=[row]):
            nearby, shown = chat._format_nearby_context([pending], [pending], 5)
        self.assertEqual(json.loads(nearby)[0]["user_id"], 43)
        history = [
            Message("user", "【群员-甲】 查预算", source_id=41, name="甲"),
            Message("user", "【群员-乙】 先按三百元算", source_id=42, name="乙"),
            Message("user", "【群员-丙】 先按三百元算", source_id=43, name="丙"),
        ]
        with patch.object(chat.memory_manager, "get_recent_session_messages", AsyncMock(return_value=history)):
            prompt = await planner._resolve_planner_context(
                session_id="group_7", current_source_ids=(41,), fallback_context="", represented=shown)
        self.assertNotIn("查预算", prompt)
        self.assertIn("【群员-丙】 先按三百元算", prompt)
        self.assertEqual((prompt + nearby).count("先按三百元算"), 2)
        messages = await chat.build_context_messages(
            history=history[1:], session_id="group_7", user_id=42, group_id=7,
            recent_context=nearby, user_content="查预算")
        result = followups.without_repeats(messages, shown, reference=nearby)
        self.assertEqual(sum(m.content.count("先按三百元算") for m in result), 2)
        self.assertIn(nearby, next(m.content for m in result if m.context_section == "thread"))
        self.assertEqual(history[1].content, "【群员-乙】 先按三百元算")

    def test_preserve_images_enriched_rows_and_truncated_or_missing_context(self):
        pending = chat.PendingMessage(42, "甲", "查预算", self.event)
        row = SimpleNamespace(source_id=42, message_id=81, user_id=43, sender_name="乙", content="原文" * 20)
        with (
            patch.object(chat.proactive_manager, "get_nearby_unaddressed", return_value=[row]),
            patch.object(chat.config, "planner_context_max_chars", 20),
        ):
            nearby, shown = chat._format_nearby_context([pending], [pending], 5)
        self.assertTrue(nearby)
        self.assertFalse(shown)
        history = [Message("user", "原文", source_id=42, images=["photo"]),
                   Message("assistant", "原文及补充说明", source_id=43),
                   Message("user", "原文")]
        shown = {42: ("原文", "补充"), 43: ("原文", "接话")}
        self.assertEqual(followups.without_repeats(history, shown), history)
        bounded = [Message("user", "剩余半段", is_reference=True), Message("assistant", "原文", source_id=43)]
        self.assertEqual(followups.without_repeats(bounded, shown, reference="完整补充\n剩余半段"), bounded)
        full = [Message("user", "资料\n原文", is_reference=True), *history]
        self.assertEqual(followups.without_repeats(full, shown, reference="原文"), full)

    async def test_same_anchor_renewal_cannot_change_the_arrival_source(self):
        reply = "周六下午开门，几点出发？"
        window = followups.answered(7, reply, direct=True, anchor_id=1, source_ids=(30,))
        window.answer_source_id = 31
        self.event._llm_followup_snapshot = followups.snapshot(7)
        self.event._llm_followup_sources = followups.answer_sources(7)
        renewed = followups.answered(7, reply, direct=False, anchor_id=1, source_ids=(45,))
        self.assertIsNone(renewed.answer_source_id)
        renewed.answer_source_id = 46
        anchors, context, shown = chat._followup_inputs(7, [self.event])
        self.assertEqual(anchors, (1,))
        self.assertIn(reply, context)
        self.assertEqual(list(shown), [31])
        self.assertEqual(followups.request_start(7, anchors), 30)
        selected, linked = chat._selected_followup([self.event], planner.PlannerDecision(action="reply", followup_anchor=1))
        messages = await chat.build_context_messages(
            history=[Message("assistant", reply, source_id=31, model_spec="test:first"),
                     Message("assistant", reply, source_id=46, model_spec="test:second")],
            session_id="group_7", user_id=42, group_id=7, user_content="两点", recent_context=selected)
        result = followups.without_repeats(messages, linked, reference=selected)
        by_id = {m.source_id: m for m in result}
        self.assertNotIn(reply, by_id[31].content)
        self.assertIn("test:first", by_id[31].content)
        self.assertIn(reply, by_id[46].content)
        self.assertIn(selected, next(m.content for m in result if m.context_section == "thread"))
        self.assertEqual(result[-1].content, "两点")

    async def test_command_and_poke_link_requests_and_replies(self):
        ids = iter(range(31, 37))

        async def record(*args, **kwargs):
            return SimpleNamespace(source_id=next(ids))

        bot = SimpleNamespace(send_group_msg=AsyncMock(return_value={"message_id": 83}),
                              get_group_member_info=AsyncMock(return_value={}))
        with (
            patch.object(commands, "GroupMessageEvent", SimpleNamespace),
            patch.object(commands, "_build_jrrp_memory_context", AsyncMock(return_value=("", []))),
            patch.object(commands, "_command_card", AsyncMock(return_value="card")),
            patch.object(commands.jrrp_cmd, "send", AsyncMock(return_value={"message_id": 81})),
            patch.object(commands.dczx_cmd, "send", AsyncMock(return_value={"message_id": 82})),
            patch.object(chat.model_manager, "run_turn", AsyncMock(return_value="回复")),
            patch.object(chat.memory_manager, "get_session_model", return_value=None),
            patch.object(chat.memory_manager, "get_history", AsyncMock(return_value=[])),
            patch.object(chat.memory_manager, "add_message", side_effect=record),
            patch.object(planner, "plan_chat_action", AsyncMock(return_value=planner.PlannerDecision(action="reply"))),
            patch("src.plugins.llm_chat.model_identity.update_group_card_for_response", AsyncMock()),
        ):
            await commands.handle_jrrp(self.event, bot)
            await commands._investigate_recent(bot, self.event, "话题")
            await events.handle_poke(bot, SimpleNamespace(user_id=42, group_id=7, self_id=11, target_id=11))
        for mid, source in ((81, 31), (82, 33), (83, 35)):
            anchor = followups.quoted_anchor(7, mid)
            self.assertEqual(followups.request_start(7, (anchor,)), source)
            self.assertEqual(followups.answer_sources(7)[anchor], source + 1)
        self.assertIsNone(followups.record_delivery(7, "未确认", {}))
        self.assertEqual(len(followups.snapshot(7)), 3)
