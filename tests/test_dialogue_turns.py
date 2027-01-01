"""Group turns under a fixed sequence of incoming messages and model decisions."""
import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import nonebot
from nonebot.adapters.onebot.v11 import Message

nonebot.init()

from src.plugins.llm_chat import chat, followups, planner, turn_delivery, working_context
from src.plugins.llm_chat.interaction import DecisionTrace
from src.plugins.llm_chat.model_types import ChatResponse
from src.plugins.llm_chat.reply_policy import select_reply_policy


class DialogueTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(patch.object(followups, "windows", {}))
        self.enterContext(patch.object(planner.memory_manager, "self_context", AsyncMock(return_value="")))
        self.enterContext(patch.object(planner, "_resolve_planner_context", AsyncMock(return_value="")))
        self.enterContext(patch.object(chat.proactive_manager, "get_recent_targets", return_value=[]))
        self.ask = self.enterContext(patch.object(planner.model_manager, "chat", AsyncMock()))
        self.store = self.enterContext(patch.object(chat.memory_manager, "record_decision", AsyncMock()))
        self.execute = self.enterContext(patch.object(chat, "_reply_to_messages", AsyncMock()))
        self.enterContext(patch.object(chat.proactive_manager, "set_planner_cooldown"))
        self.bot = SimpleNamespace(self_id="999", send=AsyncMock())

    def incoming(self, mid, sender=22, text="那为什么？"):
        event = SimpleNamespace(group_id=7, message_id=mid, self_id=999, user_id=sender,
                                message=Message(text), to_me=False, get_plaintext=lambda: text,
                                _llm_followup_snapshot=followups.snapshot(7), _llm_memory_source_id=mid + 100)
        return chat.PendingMessage(sender, "群友", text, event)

    async def play(self, messages, **payload):
        result = ChatResponse(json.dumps({"action": "reply", "parts": ["text"]} | payload))
        result.call_id = "1234567890abcdef"
        self.ask.return_value = result
        await chat.handle_merged_chat(self.bot, 7, messages)
        return self.ask.await_args.args[0][0].content

    async def test_one_reply_has_no_numeric_choice_and_qq_is_orthogonal(self):
        answer = followups.answered(7, "周六见", message_ids=(111,))
        prompt = await self.play([self.incoming(3521)], responding_to="bot", reply_to_message_id=3521,
                                 followup_anchor_id=3521, route="chat", reply_mode="tiny")
        self.assertNotIn("followup_anchor_id", prompt)
        self.assertNotIn("candidate_message_ids", prompt)
        self.assertIn('"responding_to":"bot|other|unclear"', prompt)
        self.assertNotIn("是否明确指向 bot: False", prompt)
        self.assertIn('"route":"chat|plan"', prompt)
        self.assertEqual(self.ask.await_count, 1)
        self.execute.assert_awaited_once()
        decision = self.execute.await_args.args[3]
        self.assertIs(decision.followup_anchor, answer)
        self.assertEqual(decision.addressing.reply_to, 3521)
        self.assertEqual(decision.audit["proposed_route"], "chat")
        self.assertEqual(decision.route, "chat")

    async def test_two_deliveries_on_one_thread_have_distinct_sources_and_receipts(self):
        first = followups.answered(7, "先去东门", message_ids=(111,), source_ids=(1,))
        first.answer_source_id = 2
        a = self.incoming(17, text="东门太远")
        last = followups.answered(7, "改去北门", previous=first, message_ids=(112,))
        last.answer_source_id = 4
        b = self.incoming(18, sender=33, text="北门在哪")
        prompt = await self.play([a, b], responding_to="B1", requests=["M2"])
        self.assertIn("B2", prompt)
        self.assertNotIn('"route":"chat|plan"', prompt)
        self.assertIn("改去北门", prompt)
        self.assertIn("先去东门", prompt)
        self.execute.assert_awaited_once()
        selected, decision = self.execute.await_args.args[2:4]
        self.assertEqual(selected, [b])
        self.assertIs(decision.followup_anchor, last)
        self.assertIn("东门太远", self.execute.await_args.kwargs["nearby_context"])
        self.assertNotIn("北门在哪", self.execute.await_args.kwargs["nearby_context"])
        self.assertEqual(last.request_start, 1)
        policy = select_reply_policy(decision=decision)
        newest = followups.answered(7, "又换了", previous=last, message_ids=(113,))
        self.assertEqual(working_context._targets(SimpleNamespace(reply_policy=policy, session_id="group_7")),
                         (("112",), "followup"))
        self.assertEqual(followups.reference(decision.followup_anchor)[1], {4: ("改去北门", "[接话原句]")})
        deadline = newest.expires
        followups.skip(7, [first, last])
        self.assertEqual(newest.expires, deadline)
        followups.answered(7, "收尾", closed=True, previous=last)
        self.assertIs(followups.active(7), newest)

    async def test_ambiguous_or_invisible_choices_never_reach_execution(self):
        followups.answered(7, "旧话题")
        a = self.incoming(17)
        followups.answered(7, "新话题")
        b = self.incoming(18, sender=33)
        for target, requests in (("bot", ["M2"]), ("17", ["M1"]), ("B1", ["M1"]),
                                 ("B2", ["M3"]), ("B2", []), ("unclear", ["M2"])):
            with self.subTest(target=target, requests=requests):
                await self.play([a, b], responding_to=target, requests=requests, parts=["image"])
        self.execute.assert_not_awaited()
        self.bot.send.assert_not_awaited()

    async def test_silence_shortens_only_matching_versions_visible_to_the_batch(self):
        self.enterContext(patch.object(followups, "time", SimpleNamespace(monotonic=lambda: now)))
        self.enterContext(patch.object(followups.config, "followup_window_seconds", 120))
        for target in ("other", "unclear", "B1"):
            with self.subTest(target=target):
                followups.windows.clear()
                now = 100
                old = followups.answered(7, "周六见")
                first = followups.answered(7, "要带伞吗")
                followups.answered(7, "还有票吗")  # B1 is the newest reply visible on arrival.
                pending = self.incoming(17)
                updated = followups.answered(7, "改周日了", previous=old)
                now = 110
                await self.play([pending], action="silent", responding_to=target, parts=[])
                now += 121
                expected = (first, updated) if target == "B1" else (updated,)
                self.assertEqual(followups.snapshot(7), expected)
        self.execute.assert_not_awaited()

    async def test_one_decision_records_raw_and_effective_outcome_without_trusting_model_ids(self):
        followups.answered(7, "前文")
        await self.play([self.incoming(17), self.incoming(18)], responding_to="other",
                        _call_id="model-chosen", reply_mode="tiny")
        self.execute.assert_not_awaited()
        data = self.store.await_args.args[2]
        self.assertEqual(data["decision_id"], "1234567890abcdef")
        self.assertEqual(data["proposed_action"], "reply")
        self.assertEqual(data["action"], "silent")
        self.assertEqual(data["responding_to"], "other")
        self.assertEqual(data["adjustment"], "other")
        self.assertEqual(data["proposed_mode"], "tiny")
        self.assertEqual(data["candidate_count"], 1)
        self.assertEqual(data["delivery"], "silent")

    async def test_one_speaker_supplements_are_one_request(self):
        followups.answered(7, "预算呢")
        rows = [self.incoming(17, text="三百"), self.incoming(18, text="按人民币")]
        await self.play(rows, responding_to="bot")
        self.assertEqual(self.execute.await_args.args[2], rows)
        self.ask.assert_awaited_once()
        trace = DecisionTrace("group_7", (117, 118), mode="followup")
        trace.plan(self.execute.await_args.args[3])
        self.assertEqual(trace.data["route"], "plan")

    async def test_wait_keeps_bystanders_out_of_the_resumed_request(self):
        followups.answered(7, "你觉得哪款好")
        rows = [self.incoming(17, text="我选"), self.incoming(18, sender=33, text="还没下班")]
        self.ask.side_effect = [
            '{"action":"wait","responding_to":"bot","requests":["M1"],"parts":["voice"]}',
            '{"action":"reply","responding_to":"bot","parts":["text"]}',
        ]
        with patch.object(planner.PlannerDecision, "wait_delay_seconds", 0):
            await chat.handle_merged_chat(self.bot, 7, rows)
            self.execute.assert_not_awaited()
            await asyncio.wait_for(chat.planner_wait_tasks[7, frozenset({22})], timeout=2)
        self.execute.assert_awaited_once()
        self.assertEqual(self.execute.await_args.args[2], rows[:1])
        self.assertEqual(self.ask.await_count, 2)
        self.assertNotIn("M2 #18", self.ask.await_args.args[0][0].content)

    async def test_expired_window_cannot_be_replaced_by_a_new_candidate(self):
        old = followups.answered(7, "你们周几去")
        pending = self.incoming(17, text="周日")
        old.expires = 0
        current = followups.answered(7, "还有票吗")
        await chat.handle_merged_chat(self.bot, 7, [pending])
        self.ask.assert_not_awaited()
        self.execute.assert_not_awaited()
        self.assertIs(followups.active(7), current)
        self.assertEqual(self.store.await_args.args[2]["delivery"], "skipped")

    async def test_no_judge_only_limits_the_available_actions_for_direct_requests(self):
        with patch.object(planner.config, "enable_reply_judge", False):
            event = self.incoming(17)
            event.event.to_me = True
            with patch.object(chat, "_group_message_direction", return_value=(True, False)):
                prompt = await self.play([event], topic_state="exhausted")
            self.assertIn("可选 action：reply | close | poke", prompt)
            self.assertNotIn("wait_seconds", prompt)
            self.execute.assert_awaited_once()
            self.assertEqual(self.execute.await_args.args[3].action, "reply")

            self.execute.reset_mock()
            followups.answered(7, "旧问题")
            prompt = await self.play([self.incoming(18)], responding_to="bot", action="silent", parts=["image"])
            self.assertIn("可选 action：reply | close | silent | wait | poke", prompt)
            self.execute.assert_not_awaited()
            self.bot.send.assert_not_awaited()

    async def test_terminal_decisions_do_not_send_even_with_leftover_text_or_document_policy(self):
        from src.plugins.llm_chat.reply_policy import ReplyPolicy

        with patch.object(chat.memory_manager, "add_message", AsyncMock()) as save:
            for action in ("silent", "wait"):
                for fmt in ("text", "forward"):
                    decision = planner.PlannerDecision(action=action)
                    sent = await turn_delivery.finish_response_turn(
                        self.bot, self.incoming(17).event, 22, 7, response="上轮残留",
                        reply_policy=ReplyPolicy(reply_format=fmt, text_only=True),
                        planner_decision=decision, planned_meme={"topic": "funny"},
                    )
                    self.assertFalse(sent)
            self.bot.send.assert_not_awaited()
            save.assert_not_awaited()

    async def test_delivery_records_the_final_policy_and_real_receipt(self):
        anchor = followups.answered(7, "预算呢")
        anchor.answer_source_id = 116
        await self.play([self.incoming(17)], responding_to="bot", reply_mode="tiny")
        decision = self.execute.await_args.args[3]
        trace = DecisionTrace("group_7", (117,), mode="followup")
        trace.plan(decision)
        policy = select_reply_policy(decision=decision)
        result = ChatResponse("按三百算")
        result.reply_policy = policy.resolve(mode="sentence", text_parts=1)
        result.agent_run = SimpleNamespace(id="run-1", should_reply=True)
        self.bot.send.return_value = {"message_id": 901}
        with (
            patch.object(chat.memory_manager, "add_message", AsyncMock(return_value=SimpleNamespace(source_id=118))),
            patch("src.plugins.llm_chat.agent_runner.deliver_reply", AsyncMock(return_value={"message_id": 901})),
        ):
            sent = await turn_delivery.finish_response_turn(
                self.bot, self.incoming(17).event, 22, 7, response=result, trace=trace, previous=anchor,
                reply_policy=policy, planner_decision=decision, planned_meme=None,
            )
        self.assertTrue(sent)
        self.assertEqual(trace.data["decision_id"], "1234567890abcdef")
        self.assertEqual(trace.data["responding_to_source_id"], 116)
        self.assertEqual((trace.data["proposed_mode"], trace.data["final_mode"]), ("tiny", "sentence"))
        self.assertEqual((trace.data["final_format"], trace.data["run_id"]), ("text", "run-1"))
        self.assertEqual((trace.data["delivery"], trace.data["message_ids"]), ("sent", [901]))
        self.assertEqual(followups.quoted_anchor(7, 901).answer_source_id, 118)
        self.assertEqual(followups.active(7).thread, anchor.thread)
