"""Exercise the optional participation gate without sending requests or reading history."""
import unittest
from unittest.mock import AsyncMock, patch

import nonebot

nonebot.init()

from src.plugins.llm_chat import openai_decisions, participation, planner, proactive


class DecisionIntegrationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(patch.multiple(
            planner.config, planner_decision_model="openai:gpt-6-luna", openai_api_key="test",
        ))
        self.enterContext(patch.dict(participation.participation_router._paused_until, clear=True))
        self.choose = self.enterContext(patch.object(
            openai_decisions, "choose", AsyncMock(return_value=("silent", .99)),
        ))
        self.chat = self.enterContext(patch.object(
            planner.model_manager, "chat", AsyncMock(return_value='{"action":"reply","parts":["text"]}'),
        ))
        previous = planner.LLMMessage("user", "触发前的讨论", timestamp="2026-01-01T12:00:00", source_id=40)
        self.window = self.enterContext(patch.object(
            planner.memory_manager, "proactive_window", AsyncMock(return_value=([previous], 0, 0)),
        ))
        self.advance = self.enterContext(patch.object(planner.memory_manager, "advance_proactive_cursor", AsyncMock()))
        self.own = self.enterContext(patch.object(planner.memory_manager, "self_context", AsyncMock(return_value="")))
        self.history = self.enterContext(patch.object(planner, "_resolve_planner_context", AsyncMock(return_value="")))
        self.enterContext(patch.object(proactive.proactive_manager, "get_recent_targets", return_value=[]))

    async def proactive_message(self):
        return await planner.plan_chat_action(
            session_id="group_7", group_id=7, current_message="本轮触发原话",
            mode="proactive", is_direct=False, default_action="silent",
            unread_through=41, current_source_ids=(41,),
        )

    async def test_unconfigured_gate_keeps_both_original_planners(self):
        self.chat.side_effect = ['{"action":"reply"}', '{"action":"repeat"}']
        with patch.object(planner.config, "planner_decision_model", ""):
            reply = await self.proactive_message()
            wave = await planner.plan_repeat(group_id=7, text="原文", recent_context="")
        self.assertEqual((reply.action, wave.action), ("reply", "repeat"))
        self.assertEqual([c.kwargs["caller"] for c in self.chat.await_args_list], ["planner:proactive", "planner:repeat"])
        self.choose.assert_not_awaited()
        self.advance.assert_awaited_once_with("group_7", 41)

    async def test_confident_silence_consumes_only_the_observed_window_without_full_planning(self):
        decision = await self.proactive_message()
        self.assertEqual((decision.action, decision.parts), ("silent", []))
        self.choose.assert_awaited_once()
        args = self.choose.await_args.kwargs
        self.assertEqual(set(args["options"]), {"silent", "tiny", "reply", "plan"})
        self.assertIn("表情", args["options"]["plan"])
        self.assertEqual(args["session_id"], "group_7")
        self.assertIn("触发前的讨论", args["context"])
        self.assertIn("本轮触发原话", args["context"])
        self.chat.assert_not_awaited()
        self.advance.assert_awaited_once_with("group_7", 41)

    async def test_shortcut_and_full_planner_share_one_lightweight_self_context(self):
        self.own.return_value = "我想试着给大家的涂鸦配音"
        self.choose.return_value = ("plan", .95)
        await self.proactive_message()
        self.own.assert_awaited_once_with("group_7", include_dreams=False, query="本轮触发原话", people=())
        self.assertEqual(self.choose.await_args.kwargs["context"].count(self.own.return_value), 1)
        self.assertEqual(self.chat.await_args.args[0][0].content.count(self.own.return_value), 1)

    async def test_only_a_pure_reaction_can_skip_execution_planning(self):
        from src.plugins.llm_chat.reply_policy import select_reply_policy

        for choice, mode in (("tiny", "tiny"), ("reply", "sentence")):
            self.choose.return_value = (choice, .64)
            decision = await self.proactive_message()
            self.assertEqual((decision.action, decision.reply_mode), ("reply", mode))
            self.assertEqual([p.type for p in decision.parts], ["text"])
            self.assertEqual(decision.required_tool, "")
            self.assertIsNone(decision.addressing.reply_to)
            policy = select_reply_policy(scene="proactive", decision=decision)
            self.assertTrue(policy.optional_participation)
            self.assertEqual(policy.tiny, choice == "tiny")
            if choice == "tiny":
                self.assertEqual(policy.social_reply.stage, {"spec": "openai:gpt-6-luna", "attempt": 0})
            else:
                self.assertIsNone(policy.social_reply)
        self.assertEqual(self.advance.await_count, 2)
        self.chat.assert_not_awaited()

    async def test_plan_or_uncertain_silence_preserves_the_full_wait_decision(self):
        async def full_planner(*args, **kwargs):
            self.advance.assert_not_awaited()
            return '{"action":"wait","wait_seconds":7,"reason":"还在输入"}'

        self.chat.side_effect = full_planner
        for answer in (("plan", .99), ("silent", .25), ("reply", .49), ("tiny", .08)):
            with self.subTest(answer=answer):
                self.choose.return_value = answer
                self.choose.reset_mock()
                self.chat.reset_mock()
                self.advance.reset_mock()
                decision = await self.proactive_message()
                self.assertEqual((decision.action, decision.wait_seconds, decision.reason), ("wait", 7, "还在输入"))
                self.choose.assert_awaited_once()
                self.chat.assert_awaited_once()
                self.assertEqual(self.chat.await_args.kwargs["caller"], "planner:proactive")
                prompt = self.chat.await_args.args[0][0].content
                self.assertIn("触发前的讨论", prompt)
                self.assertIn("本轮触发原话", prompt)
                self.advance.assert_awaited_once_with("group_7", 41)

    async def test_repeat_only_uses_the_binary_gate_and_supplied_context(self):
        for choice, action in (("玩梗", "repeat"), ("办事", "silent")):
            with self.subTest(action=action):
                self.choose.return_value = (choice, .68)
                self.choose.reset_mock()
                decision = await planner.plan_repeat(group_id=7, text="原文", recent_context="最近的梗")
                self.assertEqual((decision.action, decision.parts), (action, []))
                self.choose.assert_awaited_once()
                args = self.choose.await_args.kwargs
                self.assertEqual(set(args["options"]), {"玩梗", "办事"})
                self.assertIn("庆祝", args["options"]["玩梗"])
                self.assertIn("原文", args["context"])
                self.assertIn("最近的梗", args["context"])
        for other in (self.chat, self.window, self.advance, self.history, self.own):
            other.assert_not_awaited()

    async def test_uncertain_repeat_uses_the_original_repeat_prompt_not_the_general_planner(self):
        self.choose.return_value = ("玩梗", .1)
        self.chat.return_value = '{"action":"silent","reason":"认真求助"}'
        decision = await planner.plan_repeat(group_id=7, text="原文", recent_context="求助")
        self.assertEqual((decision.action, decision.reason), ("silent", "认真求助"))
        self.choose.assert_awaited_once()
        self.chat.assert_awaited_once()
        self.assertEqual(self.chat.await_args.kwargs["caller"], "planner:repeat")
        self.advance.assert_not_awaited()

    async def test_direct_incomplete_followup_idle_and_wait_replan_bypass_gate(self):
        cases = {
            "direct": {"is_direct": True},
            "private": {"session_id": "private_1", "group_id": 0, "is_direct": True},
            "poke": {"is_direct": True, "trigger_kind": "poke"},
            "followup": {"followup_context": "等待答复", "followup_anchors": (9,)},
            "idle": {"mode": "proactive", "trigger_kind": "idle", "current_message": ""},
            "replan": {"mode": "proactive", "unread_through": None, "current_source_ids": (41,)},
        }
        defaults = {"session_id": "group_7", "group_id": 7, "current_message": "试试", "is_direct": False}
        for case, overrides in cases.items():
            with self.subTest(case=case):
                self.chat.reset_mock()
                self.own.reset_mock()
                decision = await planner.plan_chat_action(**(defaults | overrides))
                self.assertEqual(decision.action, "reply")
                self.chat.assert_awaited_once()
                self.choose.assert_not_awaited()
                self.advance.assert_not_awaited()
                if case == "private":
                    self.own.assert_not_awaited()
                else:
                    self.own.assert_awaited_once_with("group_7", include_dreams=case == "idle",
                                                      query="" if case == "idle" else "试试", people=())

    async def test_missing_window_cannot_silently_consume_a_trigger(self):
        self.window.return_value = None
        decision = await self.proactive_message()
        self.assertEqual(decision.action, "reply")
        self.chat.assert_awaited_once()
        self.choose.assert_not_awaited()
        self.advance.assert_not_awaited()
