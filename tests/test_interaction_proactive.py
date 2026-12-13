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
