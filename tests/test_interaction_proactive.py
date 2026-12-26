import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import nonebot

nonebot.init()

from src.plugins.llm_chat import followups, proactive, tools
from src.plugins.llm_chat.models import ChatResponse
from src.plugins.llm_chat.planner import PlannerDecision, ReplyPart


class ProactiveDecisionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.manager = proactive.ProactiveManager()
        self.bot = SimpleNamespace(self_id="999", send_group_msg=AsyncMock())
        self.enterContext(patch.object(proactive.config, "enable_proactive", True))
        self.plan = self.enterContext(patch.object(proactive, "plan_chat_action", AsyncMock()))
        self.record = self.enterContext(patch.object(proactive.memory_manager, "record_decision", AsyncMock()))
        self.enterContext(patch.object(proactive.memory_manager, "add_message", AsyncMock()))
        self.addCleanup(followups.windows.pop, 517, None)

    async def attempt(self, source_id=81):
        self.record.reset_mock()
        await self.manager.try_proactive(self.bot, 517, "新消息", 42, source_id=source_id)
        self.record.assert_awaited_once()
        session_id, source_ids, decision = self.record.await_args.args
        self.assertEqual((session_id, tuple(source_ids), decision["mode"]), ("group_517", (source_id,), "proactive"))
        return decision

    async def test_silence_and_cooldown_are_distinct(self):
        self.plan.return_value = PlannerDecision(action="silent", reason="大家在接彼此的话")
        decision = await self.attempt()
        self.assertEqual((decision["delivery"], decision["reason"]), ("silent", "大家在接彼此的话"))
        skipped = await self.attempt(82)
        self.assertEqual(skipped["delivery"], "skipped")
        self.assertIn("冷却", skipped["reason"])
        self.plan.assert_awaited_once()

    async def test_proactive_text_preserves_the_trigger_row_for_the_reply(self):
        self.bot.send_group_msg.return_value = {"message_id": 76}
        self.plan.return_value = PlannerDecision(action="reply", parts=[ReplyPart("text")])
        with (
            patch.object(self.manager, "generate_proactive_response", AsyncMock(return_value="出发")),
            patch("src.plugins.llm_chat.model_identity.update_group_card_for_response", AsyncMock()),
        ):
            self.assertEqual((await self.attempt())["delivery"], "sent")
        self.assertEqual(proactive.memory_manager.add_message.await_args.kwargs["interaction"],
                         {"kind": "reply", "request_source_ids": [81], "message_ids": [76], "origin": "proactive"})

    async def test_unconfirmed_repeat_never_records_a_reply_or_retries(self):
        self.manager.set_planner_cooldown(517)
        before = self.manager.planner_cooldowns.copy()
        for result in ({}, TimeoutError("lost acknowledgement")):
            self.bot.send_group_msg.reset_mock()
            self.bot.send_group_msg.side_effect = [result]
            with (
                patch.object(proactive, "plan_repeat", AsyncMock(return_value=PlannerDecision(action="repeat"))),
                patch.object(proactive.repeat_manager, "mark_attempted") as mark,
            ):
                sent = await self.manager.try_proactive(self.bot, 517, "好耶", 42, source_id=81, repeat_candidate="好耶")
            self.assertFalse(sent)
            mark.assert_called_once_with(517)
            self.bot.send_group_msg.assert_awaited_once()
            decision = self.record.await_args.args[-1]
            self.assertEqual((decision["trigger"], decision["action"], decision["delivery"]),
                             ("repeat", "repeat", "unconfirmed"))
            self.assertNotIn("message_ids", decision)
            self.assertNotIn("sent_parts", decision)
            self.assertFalse(self.manager.is_on_cooldown(517))
            self.assertEqual(self.manager.planner_cooldowns, before)
            proactive.memory_manager.add_message.assert_not_awaited()
            self.plan.assert_not_awaited()

    async def test_repeat_silent_and_failure_do_not_fall_through_to_chat(self):
        choices = [PlannerDecision(action="silent"), ValueError("invalid action")]
        with patch.object(proactive, "plan_repeat", AsyncMock(side_effect=choices)):
            for delivery in ("silent", "failed"):
                sent = await self.manager.try_proactive(self.bot, 517, "好耶", 42, source_id=81, repeat_candidate="好耶")
                self.assertFalse(sent)
                self.assertEqual(self.record.await_args.args[-1]["delivery"], delivery)
        self.bot.send_group_msg.assert_not_awaited()
        self.plan.assert_not_awaited()
        self.assertFalse(self.manager.planner_cooldowns)

    async def test_repeat_respects_delivery_cooldown_and_wait(self):
        self.manager.set_cooldown(517)
        with patch.object(proactive, "plan_repeat", AsyncMock()) as plan:
            self.assertFalse(await self.manager.try_proactive(self.bot, 517, "好耶", 42, repeat_candidate="好耶"))
            self.manager.cooldowns.clear()
            self.manager._wait_tasks[517] = object()
            self.assertFalse(await self.manager.try_proactive(self.bot, 517, "好耶", 42, repeat_candidate="好耶"))
        plan.assert_not_awaited()
        self.plan.assert_not_awaited()

    async def test_expired_repeat_is_not_sent_after_a_slow_plan(self):
        clock = SimpleNamespace(time=lambda: 1000, monotonic=lambda: 1000)

        async def late(**kwargs):
            clock.monotonic = lambda: 1061
            return PlannerDecision(action="repeat")

        with patch.object(proactive, "time", clock), patch.object(proactive, "plan_repeat", late):
            self.assertFalse(await self.manager.try_proactive(self.bot, 517, "好耶", 42, source_id=81, repeat_candidate="好耶"))
        self.bot.send_group_msg.assert_not_awaited()
        self.assertEqual(self.record.await_args.args[-1]["delivery"], "skipped")

    async def test_wait_is_only_pending_when_a_replan_was_scheduled(self):
        self.plan.return_value = PlannerDecision(action="wait", wait_seconds=10)
        with patch.object(self.manager, "_schedule_wait_replan", return_value=True) as schedule:
            self.assertEqual((await self.attempt())["delivery"], "waiting")
            self.manager.planner_cooldowns.clear()
            schedule.return_value = False
            self.assertEqual((await self.attempt())["delivery"], "not_sent")

    async def test_planning_failure_does_not_look_like_silence_or_expose_exception_details(self):
        self.plan.side_effect = RuntimeError("private error payload")
        decision = await self.attempt()
        self.assertEqual(decision["delivery"], "failed")
        self.assertIn("规划", decision["reason"])
        self.assertNotIn("private error payload", str(decision))

    async def test_meme_only_tracks_actual_receipt_without_model_run(self):
        self.plan.return_value = PlannerDecision(parts=[ReplyPart("meme", "funny")])
        meme = {"id": 5, "topic": "funny", "message_id": -317}
        with (
            patch.object(proactive, "prepare_planned_meme", AsyncMock(return_value=meme)),
            patch.object(self.manager, "generate_proactive_response", AsyncMock()) as generate,
            patch.object(tools, "send_picked_meme", AsyncMock(side_effect=[
                tools.ToolDeliveryResult("failed", "failed"), tools.ToolDeliveryResult("ok", "sent")
            ])),
            patch.object(tools, "get_last_sent_meme", return_value=meme),
        ):
            failed = await self.attempt()
            self.assertEqual(failed["delivery"], "failed")
            self.assertFalse(failed.get("message_ids"))
            self.manager.planner_cooldowns.clear()
            sent = await self.attempt(82)
            self.assertEqual(sent["delivery"], "sent")
            self.assertEqual(sent["sent_parts"], ["meme"])
            self.assertEqual(sent["message_ids"], [-317])
            self.assertFalse(sent.get("run_id"))
            generate.assert_not_awaited()

    def test_partial_turn_distinguishes_confirmed_text_and_uncertain_meme(self):
        from src.plugins.llm_chat.turns import SentTurn

        trace = proactive.DecisionTrace("group_517", (81,), mode="proactive")
        trace.plan(PlannerDecision(parts=[ReplyPart("text"), ReplyPart("meme", "funny")]))
        with patch.object(tools, "meme_was_sent_this_round", return_value=True):
            trace.record_turn("行", SentTurn(["行"], None), [31], {"id": 5})
        self.assertEqual(trace.data["sent_parts"], ["text"])
        self.assertEqual(trace.data["unconfirmed_parts"], ["meme"])
        self.assertEqual(trace.data["message_ids"], [31])

    async def test_execution_can_decline_after_planner_selected_reply(self):
        self.plan.return_value = PlannerDecision(action="reply")
        response = ChatResponse("")
        response.agent_run = SimpleNamespace(should_reply=False, id="run-3")
        with patch.object(self.manager, "generate_proactive_response", AsyncMock(return_value=response)):
            decision = await self.attempt()
        self.assertEqual((decision["action"], decision["delivery"], decision["run_id"]), ("reply", "silent", "run-3"))
        self.bot.send_group_msg.assert_not_awaited()

    async def test_uncertain_media_receipt_never_claims_delivery(self):
        self.plan.return_value = PlannerDecision(parts=[ReplyPart("image")])
        response = ChatResponse("")
        response.agent_run = SimpleNamespace(id="run-4")
        with (
            patch.object(self.manager, "generate_proactive_response", AsyncMock(return_value=response)),
            patch.object(tools, "image_was_sent_this_round", return_value=True),
            patch.object(tools, "get_last_sent_image", return_value={"delivery_status": "unconfirmed"}),
        ):
            decision = await self.attempt()
        self.assertEqual((decision["delivery"], decision["run_id"]), ("unconfirmed", "run-4"))
        self.assertFalse(decision.get("message_ids"))
        self.assertFalse(decision.get("sent_parts"))
