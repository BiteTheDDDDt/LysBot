import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import nonebot

nonebot.init()

from src.plugins.llm_chat import planner, proactive
from src.plugins.llm_chat.proactive_style import PROACTIVE_VALUE_POLICY


class ProactiveValueTests(unittest.IsolatedAsyncioTestCase):
    async def plan(self, payload, *, mode="proactive", message="门票180真贵", **kwargs):
        with (
            patch.object(planner, "_resolve_planner_context", AsyncMock(return_value="")),
            patch.object(planner.model_manager, "chat", AsyncMock(return_value=json.dumps(payload))),
        ):
            return await planner.plan_chat_action(session_id="group_7", group_id=7,
                current_message=message, mode=mode, is_direct=mode != "proactive", **kwargs)

    async def test_proactive_reaction_does_not_require_a_separate_contribution(self):
        for part in [{"type": "text"}, {"type": "meme", "topic": "shock"}]:
            decision = await self.plan({"action": "reply", "reason": "群友在吐槽票价", "parts": [part]})
            self.assertEqual(decision.action, "reply")
            self.assertEqual(decision.parts[0].type, part["type"])
            self.assertEqual(decision.reason, "群友在吐槽票价")
            self.assertEqual(decision.reply_hint, ())

    async def test_direct_requests_and_wait_unaffected(self):
        self.assertEqual((await self.plan({"action": "reply"}, mode="passive")).action, "reply")
        self.assertEqual((await self.plan({"action": "wait"})).action, "wait")

    async def test_proactive_plans_on_recent_activity_without_message_counts(self):
        manager = proactive.ProactiveManager()
        bot = SimpleNamespace(self_id=999)
        now = 1000
        clock = SimpleNamespace(time=lambda: now, monotonic=lambda: now)
        plan = AsyncMock(return_value=planner.PlannerDecision(action="silent"))
        with patch.object(proactive, "time", clock), patch.object(proactive, "plan_chat_action", plan):
            self.assertFalse(await manager.try_proactive(bot, 7, "群友第一句", 42, source_id=13))
            now += 30 * 60 - 1
            self.assertFalse(await manager.try_proactive(bot, 7, "中间的补充", 43, source_id=14))
            plan.assert_awaited_once()
            now += 1
            self.assertFalse(await manager.try_proactive(bot, 7, "最新一句", 42, source_id=15))
            self.assertEqual(plan.await_count, 2)
            self.assertIn("中间的补充", plan.await_args.kwargs["recent_context"])
            self.assertEqual(plan.await_args.kwargs["current_source_ids"], (15,))
            self.assertFalse(manager.is_on_cooldown(7))

    async def test_failed_proactive_planner_aborts_without_default_decision(self):
        with (
            patch.object(planner, "_resolve_planner_context", AsyncMock(return_value="")),
            patch.object(planner.model_manager, "chat", AsyncMock(side_effect=RuntimeError("offline"))),
        ):
            with self.assertRaisesRegex(RuntimeError, "offline"):
                await planner.plan_chat_action(session_id="group_7", group_id=7,
                    current_message="好贵", mode="proactive", default_action="reply")

    async def test_repeat_is_only_available_with_a_detected_candidate(self):
        payload = {"action": "repeat", "parts": [{"type": "text"}]}
        with self.assertRaisesRegex(ValueError, "无效动作"):
            await self.plan(payload)

    async def test_repeat_decision_never_runs_ordinary_planning_or_rendering(self):
        manager = proactive.ProactiveManager()
        bot = SimpleNamespace(self_id=999, send_group_msg=AsyncMock(return_value={"message_id": -71}))
        with (
            patch.object(proactive, "plan_chat_action", AsyncMock()) as ordinary,
            patch.object(proactive, "plan_repeat", AsyncMock(return_value=planner.PlannerDecision(action="repeat"))) as plan,
            patch.object(proactive.repeat_manager, "mark_attempted") as mark,
            patch.object(proactive.memory_manager, "add_message", AsyncMock()) as save,
            patch.object(manager, "generate_proactive_response", AsyncMock()) as generate,
        ):
            self.assertTrue(await manager.try_proactive(bot, 7, "我也一样", 42, repeat_candidate="我也一样"))
        plan.assert_awaited_once()
        ordinary.assert_not_awaited()
        self.assertFalse(manager.planner_cooldowns)
        self.assertTrue(manager.is_on_cooldown(7))
        mark.assert_called_once_with(7)
        bot.send_group_msg.assert_awaited_once()
        self.assertEqual(str(bot.send_group_msg.await_args.kwargs["message"]), "我也一样")
        generate.assert_not_awaited()
        save.assert_awaited_once_with(0, "assistant", "我也一样", 7)

    async def test_idle_plan_allows_one_joke_one_text_or_silence(self):
        decision = await self.plan({"action": "reply", "parts": [{"type": "meme"}]}, trigger_kind="idle")
        self.assertEqual((decision.action, decision.meme_part.type, decision.meme_topic), ("reply", "meme", ""))
        decision = await self.plan({"action": "silent"}, trigger_kind="idle")
        self.assertEqual(decision.action, "silent")
        decision = await self.plan({"action": "reply", "parts": [{"type": "text"}]}, trigger_kind="idle")
        self.assertEqual(decision.text_part_count, 1)
        decision = await self.plan({"action": "reply", "parts": [{"type": "voice"}]}, trigger_kind="idle")
        self.assertTrue(decision.media_unavailable)
        self.assertEqual(decision.text_part_count, 1)

    async def test_idle_planner_only_offers_available_actions(self):
        with (
            patch.object(planner, "_resolve_planner_context", AsyncMock(return_value="")),
            patch.object(planner, "_request_action", AsyncMock(return_value={"action": "silent"})) as request,
        ):
            await planner.plan_chat_action(session_id="group_7", group_id=7, current_message="", mode="proactive",
                                           trigger_kind="idle", idle_meme_available=False)
        prompt = request.await_args.args[0]
        self.assertNotIn("meme", prompt)
        self.assertIn('"type":"text"', prompt)
        self.assertEqual(request.await_args.kwargs["actions"], ("silent", "reply"))

    async def test_proactive_value_judgment_only_goes_to_planning(self):
        with (
            patch.object(proactive.memory_manager, "get_history", AsyncMock(return_value=[])),
            patch.object(proactive.memory_manager, "get_session_model", return_value=""),
            patch.object(proactive.model_manager, "run_turn", AsyncMock(return_value="一句新内容")) as turn,
        ):
            await proactive.ProactiveManager().generate_proactive_response(7, "群友讨论")
        messages = turn.await_args.args[0]
        self.assertIn(PROACTIVE_VALUE_POLICY, messages[0].planning_content)
        self.assertNotIn(PROACTIVE_VALUE_POLICY, messages[0].content)
        self.assertIn("不复述群友或主动解说图片", messages[0].content)
        self.assertEqual(messages[-1].content, "群友讨论")
        self.assertEqual(sum(m.content.count("群友讨论") for m in messages), 1)
