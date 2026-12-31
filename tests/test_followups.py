import json
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import nonebot
from nonebot.adapters.onebot.v11 import Message

nonebot.init()

from src.plugins.llm_chat import turn_delivery
from src.plugins.llm_chat import chat, followups, planner
from src.plugins.llm_chat.models import Message as LLMMessage
from src.plugins.llm_chat.planner import PlannerDecision


class FollowupTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        followups.windows.clear()
        self.addCleanup(followups.windows.clear)
        self.event = SimpleNamespace(group_id=7, user_id=42, self_id=999, to_me=False,
                                     message=Message("那为什么呢"), get_plaintext=lambda: "那为什么呢")

    def open(self):
        followups.answered(7, "因为输入格式不同。")

    def test_implicit_replies_refresh_the_same_window_without_a_turn_limit(self):
        with patch.object(followups.time, "monotonic", return_value=100):
            self.open()
            window = followups.active(7)
            self.event._llm_followup_snapshot = followups.snapshot(7)
        for i in range(1, 6):
            now = 100 + 150 * i
            with patch.object(followups.time, "monotonic", return_value=now):
                self.assertTrue(chat._eligible_event_followup(self.event))
                prior = window
                window = followups.answered(7, f"补充说明 {i}", previous=prior)
                self.event._llm_followup_snapshot = followups.snapshot(7)
                self.assertIs(followups.active(7), window)
                self.assertEqual(window.thread, prior.thread)
                self.assertIsNot(window, prior)
                self.assertEqual(window.expires, now + 600)
        self.assertEqual(window.answer, "补充说明 5")

    def test_expiry_and_group_isolation(self):
        with patch.object(followups.time, "monotonic", return_value=100):
            self.open()
            self.assertIsNone(followups.active(8))
        with patch.object(followups.time, "monotonic", return_value=221):
            self.assertIsNotNone(followups.active(7))
        with patch.object(followups.time, "monotonic", return_value=701):
            self.assertIsNone(followups.active(7))

    def test_late_skip_leaves_time_for_a_followup_without_renewing_the_window(self):
        with patch.object(followups.time, "monotonic", return_value=100):
            self.open()
        with patch.object(followups.time, "monotonic", return_value=350):
            followups.skip(7)
            self.assertEqual(followups.active(7).expires, 470)
        with patch.object(followups.time, "monotonic", return_value=360):
            followups.skip(7)
            self.assertEqual(followups.active(7).expires, 470)
        with patch.object(followups.time, "monotonic", return_value=471):
            self.assertIsNone(followups.active(7))

    def test_zero_window_still_disables_implicit_followups(self):
        with patch.object(followups.config, "followup_window_seconds", 0):
            self.open()
        self.assertIsNone(followups.active(7))

    def test_implicit_followup_remains_eligible_after_several_skipped_turns(self):
        self.open()
        window = followups.active(7)
        self.event._llm_followup_snapshot = followups.snapshot(7)
        for _ in range(5):
            followups.skip(7)
        self.assertTrue(chat._eligible_event_followup(self.event))
        self.assertEqual(window.answer, "因为输入格式不同。")

    def test_explicit_other_target_and_close_stop_continuation(self):
        self.open()
        self.assertFalse(chat._eligible_event_followup(self.event, directed_elsewhere=True))
        followups.answered(7, "那先这样", closed=True, previous=followups.active(7))
        self.assertIsNone(followups.active(7))

    async def test_unmentioned_followup_enters_passive_path(self):
        self.open()
        with patch.object(chat, 'GroupMessageEvent', SimpleNamespace):
            self.assertTrue(await chat.should_respond(self.event))
        followups.windows.clear()
        with patch.object(chat, 'GroupMessageEvent', SimpleNamespace):
            self.assertFalse(await chat.should_respond(self.event))

    async def test_quiet_delayed_answer_reaches_passive_planner_and_delivery(self):
        for message, target, evidence, should_send in [('你来改', 'bot', '回答你刚才问的怎么参与，让你来改 vllm/sglang', True), ('今晚吃面', 'unclear', '没有回应 bot 上条的具体内容', False)]:
            with self.subTest(message=message):
                followups.windows.clear()
                with patch.object(followups.time, 'monotonic', return_value=100):
                    followups.answered(7, '哦vllm sglang这个我有点感兴趣，怎么参与？')
                with patch.object(followups.time, "monotonic", return_value=323):
                    window = followups.active(7)
                event = SimpleNamespace(group_id=7, user_id=55, self_id=999, to_me=False, message=Message(message), get_plaintext=lambda: message, sender=SimpleNamespace(card='甲', nickname='甲'))
                resolved = chat.ResolvedIncomingMessage(plain_text=message)
                bot = SimpleNamespace(send=AsyncMock(return_value={"message_id": 51}))

                def stored_message(_user_id, role, content, *args, **kwargs):
                    return LLMMessage(role=role, content=content, source_id=1)
                proactive = AsyncMock()
                generate = AsyncMock(return_value='把代码发来，我看看')
                plan_call = AsyncMock(return_value=json.dumps({'action': 'reply', 'parts': [{'type': 'text'}], 'responding_to': target, 'followup_evidence': evidence}))
                with ExitStack() as stack:
                    for patcher in (patch.object(followups.time, 'monotonic', return_value=323), patch.object(chat, 'GroupMessageEvent', SimpleNamespace), patch.object(chat, 'resolve_incoming_message', AsyncMock(return_value=resolved)), patch.object(chat, 'download_images_as_base64', AsyncMock(return_value=[])), patch.object(chat, '_capture_incoming_images', return_value=[]), patch.object(chat.config, 'enable_group_repeat', False), patch.object(chat.memory_manager, 'add_message', AsyncMock(side_effect=stored_message)), patch.object(chat.memory_manager, 'enrich_message', AsyncMock(return_value=True)), patch.object(chat.memory_manager, 'get_history', AsyncMock(return_value=[])), patch.object(chat.memory_manager, 'get_session_model', return_value='test-model'), patch.object(chat.proactive_manager, 'add_recent_message'), patch.object(chat.proactive_manager, 'is_explicitly_muted', return_value=False, create=True), patch.object(chat.proactive_manager, 'try_proactive', proactive), patch.object(planner, '_resolve_planner_context', AsyncMock(return_value='')), patch.object(planner.model_manager, 'chat', plan_call), patch.object(chat, 'prepare_planned_meme', AsyncMock(return_value=None)), patch.object(chat, 'build_context_messages', AsyncMock(return_value=[])), patch.object(chat.model_manager, 'run_turn', generate), patch.object(turn_delivery, 'finalize_media', AsyncMock(return_value=False)), patch('src.plugins.llm_chat.model_identity.update_group_card_for_response', AsyncMock())):
                        stack.enter_context(patcher)
                    await chat.record_group_message(bot, event)
                    self.assertEqual(event._llm_followup_snapshot, (window,))
                    self.assertTrue(await chat.should_respond(event))
                    await chat.handle_merged_chat(bot, 7, [chat.PendingMessage(55, "甲", message, event)])
                    proactive.assert_not_awaited()
                    plan_call.assert_awaited_once()
                    self.assertEqual(plan_call.await_args.kwargs['caller'], 'planner:passive:followup')
                    prompt = plan_call.await_args.args[0][0].content
                    self.assertIn('怎么参与', prompt)
                    self.assertIn(message, prompt)
                    if should_send:
                        bot.send.assert_awaited_once_with(event, '把代码发来，我看看')
                        generate.assert_awaited_once()
                        window = followups.active(7)
                        self.assertEqual(window.expires, 923)
                        self.assertEqual(window.answer, '把代码发来，我看看')
                    else:
                        bot.send.assert_not_awaited()
                        generate.assert_not_awaited()
                        self.assertEqual(window.expires, 443)
                        self.assertEqual(window.answer, '哦vllm sglang这个我有点感兴趣，怎么参与？')

    async def test_implicit_single_can_stay_silent_even_when_reply_judge_disabled(self):
        self.open()
        window = followups.active(7)
        deadline = window.expires
        with (
            patch.object(chat, "GroupMessageEvent", SimpleNamespace),
            patch.object(chat.config, "enable_reply_judge", False),
            patch.object(chat, "plan_chat_action", AsyncMock(return_value=PlannerDecision(action="silent"))) as plan,
        ):
            await chat.handle_merged_chat(object(), 7, [chat.PendingMessage(42, "甲", "那为什么呢", self.event)])
        self.assertFalse(plan.await_args.kwargs["is_direct"])
        self.assertEqual(plan.await_args.kwargs["default_action"], "silent")
        self.assertIs(followups.active(7), window)
        self.assertLess(window.expires, deadline)

    async def test_execution_silence_shortens_only_the_selected_implicit_thread(self):
        from src.plugins.llm_chat.models import ChatResponse
        from src.plugins.llm_chat.reply_policy import select_reply_policy

        bot = SimpleNamespace(send=AsyncMock())
        response = ChatResponse("")
        response.agent_run = SimpleNamespace(should_reply=False)
        with patch.object(followups, "time", SimpleNamespace(monotonic=lambda: 100)):
            first = followups.answered(7, "第一条", message_ids=(23,))
            second = followups.answered(7, "第二条")
            anchor = followups.quoted_anchor(7, 23)
            self.event.reply = SimpleNamespace(message_id=23)
            for scene, direct, selected, expiry in (
                ("chat", False, None, 700),
                ("proactive", False, None, 700),
                ("chat", True, anchor, 700),
                ("chat", False, anchor, 220),
            ):
                decision = PlannerDecision(followup_anchor=selected)
                policy = select_reply_policy(
                    scene=scene, decision=decision, implicit_followup=not direct and scene == "chat",
                )
                await turn_delivery.finish_response_turn(
                    bot, self.event, 42, 7, previous=None if direct else selected, response=response,
                    reply_policy=policy, planner_decision=decision, planned_meme=None,
                )
                self.assertEqual(first.expires, expiry)
                self.assertEqual(second.expires, 700)
            self.assertEqual(followups.quoted_anchor(7, 23), anchor)
        bot.send.assert_not_awaited()

    async def test_implicit_batch_can_stay_silent_without_generating(self):
        self.open()
        pending = chat.PendingMessage(event=self.event, message="那为什么呢", sender_name="甲", user_id=42,
                                  images_base64=[], faces=[])
        with (
            patch.object(chat.config, "enable_reply_judge", False),
            patch.object(chat, "plan_chat_action", AsyncMock(return_value=PlannerDecision(action="silent"))) as plan,
            patch.object(chat.model_manager, "run_turn", AsyncMock()) as generate,
        ):
            await chat.handle_merged_chat(object(), 7, [pending, chat.PendingMessage(42, "甲", "不明白", self.event)])
        self.assertFalse(plan.await_args.kwargs["is_direct"])
        generate.assert_not_awaited()

    async def test_implicit_planner_requires_explicit_addressee_evidence(self):
        self.open()
        for fields, expected in [
            ({}, "silent"),
            ({"responding_to": "unknown"}, "silent"),
            ({"responding_to": -1}, "silent"),
            ({"responding_to": "other", "followup_evidence": "延续同一话题"}, "silent"),
            ({"responding_to": "unclear", "followup_evidence": "时间相邻"}, "silent"),
            ({"responding_to": "bot", "followup_evidence": ""}, "reply"),
            ({"responding_to": "bot", "followup_evidence": "追问你所说的输入格式差异为什么存在"}, "reply"),
        ]:
            with (
                self.subTest(fields=fields),
                patch.object(planner, "_resolve_planner_context", AsyncMock(return_value="")),
                patch.object(planner.model_manager, "chat", AsyncMock(return_value=json.dumps(
                    {"action": "reply", "parts": [{"type": "text"}], **fields}))),
            ):
                result = await planner.plan_chat_action(session_id="group_7", group_id=7,
                    current_message="那为什么呢", is_direct=False, default_action="silent",
                    followup=chat._followup_inputs([self.event]))
                self.assertEqual(result.action, expected)

    async def test_closed_window_drops_queued_implicit_messages(self):
        pending = chat.PendingMessage(event=self.event, message="那为什么呢", sender_name="甲", user_id=42,
                                  images_base64=[], faces=[])
        with (
            patch.object(chat, "GroupMessageEvent", SimpleNamespace),
            patch.object(chat, "plan_chat_action", AsyncMock()) as plan,
        ):
            await chat.handle_merged_chat(object(), 7, [pending])
        plan.assert_not_awaited()

    async def test_proactive_reply_cannot_turn_its_trigger_into_a_followup(self):
        self.event.sender = SimpleNamespace(card='甲', nickname='甲')
        resolved = chat.ResolvedIncomingMessage(plain_text='xp是自由的')

        async def proactive_reply(*args, **kwargs):
            followups.answered(7, 'XP自由，钱包可不自由。')
            return True

        def stored_message(_user_id, role, content, *args, **kwargs):
            return LLMMessage(role=role, content=content, source_id=1, timestamp=kwargs.get('timestamp'))
        with patch.object(chat, 'GroupMessageEvent', SimpleNamespace), patch.object(chat, 'resolve_incoming_message', AsyncMock(return_value=resolved)), patch.object(chat, 'download_images_as_base64', AsyncMock(return_value=[])), patch.object(chat, '_capture_incoming_images', return_value=[]), patch.object(chat.config, 'enable_group_repeat', False), patch.object(chat.memory_manager, 'add_message', AsyncMock(side_effect=stored_message)), patch.object(chat.memory_manager, 'enrich_message', AsyncMock(return_value=True)) as enriched, patch.object(chat.proactive_manager, 'add_recent_message'), patch.object(chat.proactive_manager, 'try_proactive', AsyncMock(side_effect=proactive_reply)) as proactive, patch.object(chat, 'plan_chat_action', AsyncMock()) as plan:
            await chat.record_group_message(object(), self.event)
            self.assertIn('xp是自由的', enriched.await_args.args[2])
            proactive.assert_awaited_once()
            self.assertIsNotNone(followups.active(7))
            self.assertFalse(await chat.should_respond(self.event))
            pending = chat.PendingMessage(event=self.event, message='xp是自由的', sender_name='甲', user_id=42, images_base64=[], faces=[])
            await chat.handle_merged_chat(object(), 7, [pending])
            plan.assert_not_awaited()
            next_event = SimpleNamespace(**vars(self.event))
            next_event._llm_followup_snapshot = followups.snapshot(7)
            self.assertTrue(await chat.should_respond(next_event))
            self.event.to_me = True
            self.assertTrue(await chat.should_respond(self.event))

    def test_independent_reply_does_not_remove_earlier_queued_followup(self):
        self.open()
        self.event._llm_followup_snapshot = followups.snapshot(7)
        self.assertTrue(chat._eligible_event_followup(self.event))
        followups.answered(7, "另一次对话的回答")
        self.assertTrue(chat._eligible_event_followup(self.event))
        self.assertEqual([w.answer for w in chat._event_followups(self.event)], ["因为输入格式不同。"])

    def test_closing_one_topic_keeps_the_other(self):
        followups.answered(7, "甲的讨论", message_ids=[123])
        followups.answered(7, "乙的讨论", message_ids=[124])
        first = followups.quoted_anchor(7, 123)
        self.assertIsNotNone(first)
        followups.answered(7, "那先这样", closed=True, previous=first)
        self.assertEqual([w.answer for w in followups.snapshot(7)], ["乙的讨论"])
        self.assertIsNotNone(followups.quoted_anchor(7, 124))

    async def test_aggregated_plain_supplement_is_separate_from_direct_request(self):
        manager = chat.proactive_manager
        direct = self.event
        direct.to_me = True
        direct.message_id = 10
        direct._llm_received_at = 100
        direct._llm_memory_source_id = 52
        direct.get_plaintext = lambda: "查预算"
        pending = chat.PendingMessage(42, "甲", "查预算", direct)
        chat_context = SimpleNamespace(
            message_id=11, user_id=42, sender_name="甲", content="按300元算",
        )
        plan = AsyncMock(return_value=PlannerDecision(action="silent"))
        with (
            patch.object(manager, "get_nearby_unaddressed", return_value=[chat_context]) as lookup,
            patch.object(chat, "plan_chat_action", plan),
            patch.object(chat.config, "enable_reply_judge", True),
        ):
            await chat.handle_merged_chat(object(), 7, [pending], _collected_until=110)
        lookup.assert_called_once_with(7, 100, 110)
        fields = plan.await_args.kwargs
        self.assertNotIn("按300元算", fields["current_message"])
        self.assertEqual(json.loads(fields["nearby_context"]),
                         [{"message_id": 11, "user_id": 42, "name": "甲", "text": "按300元算"}])
        self.assertEqual(fields["current_source_ids"], (52,))
