"""Exercise the optional participation gate without sending requests or reading history."""
import unittest
from unittest.mock import AsyncMock, patch

import nonebot

nonebot.init()

from src.plugins.llm_chat import followups, openai_decisions, participation, planner, proactive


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

    async def test_open_ended_window_has_one_model_pass_and_keeps_its_self_context(self):
        self.own.return_value = "我想试着给大家的涂鸦配音"
        for action in ("silent", "reply", "wait"):
            with self.subTest(action=action):
                self.chat.return_value = '{"action":"' + action + '","reason":"看群聊语境","wait_seconds":7}'
                self.chat.reset_mock()
                self.own.reset_mock()
                self.advance.reset_mock()
                decision = await self.proactive_message()
                self.assertEqual((decision.action, decision.reason), (action, "看群聊语境"))
                if action == "wait":
                    self.assertEqual(decision.wait_seconds, 7)
                self.own.assert_awaited_once_with("group_7", include_dreams=False, query="本轮触发原话", people=())
                self.choose.assert_not_awaited()
                self.chat.assert_awaited_once()
                self.assertEqual(self.chat.await_args.kwargs["caller"], "planner:proactive")
                self.assertEqual(self.chat.await_args.kwargs["role"], "participation")
                prompt = self.chat.await_args.args[0][0].content
                for text in (self.own.return_value, "触发前的讨论", "本轮触发原话"):
                    self.assertEqual(prompt.count(text), 1)
                self.advance.assert_awaited_once_with("group_7", 41)

    async def test_only_an_explicit_reaction_can_skip_execution_planning(self):
        from src.plugins.llm_chat.reply_policy import select_reply_policy
        from src.plugins.llm_chat.models import ChatResponse

        for route in ("chat", "plan"):
            self.chat.return_value = ChatResponse(
                '{"action":"reply","reply_mode":"tiny","parts":["text"],"route":"' + route + '"}',
                role="participation", model_spec="openai:judge",
            )
            decision = await self.proactive_message()
            policy = select_reply_policy(scene="proactive", decision=decision)
            self.assertTrue(policy.optional_participation)
            self.assertTrue(policy.tiny)
            if route == "chat":
                self.assertEqual(policy.social_reply.stage,
                                 {"spec": "openai:judge", "attempt": 0, "role": "participation"})
            else:
                self.assertIsNone(policy.social_reply)
        self.assertEqual(self.advance.await_count, 2)
        self.choose.assert_not_awaited()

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
        self.assertEqual(self.chat.await_args.kwargs["role"], "participation")
        self.advance.assert_not_awaited()

    async def test_direct_incomplete_followup_idle_and_wait_replan_bypass_gate(self):
        cases = {
            "direct": {"is_direct": True},
            "private": {"session_id": "private_1", "group_id": 0, "is_direct": True},
            "poke": {"is_direct": True, "trigger_kind": "poke"},
            "followup": {"followup": followups.Options.collect([(1, (followups.Window(1, "等待答复"),))])},
            "idle": {"mode": "proactive", "trigger_kind": "idle", "current_message": ""},
            "replan": {"mode": "proactive", "unread_through": None, "current_source_ids": (41,)},
        }
        defaults = {"session_id": "group_7", "group_id": 7, "current_message": "试试", "is_direct": False}
        for case, overrides in cases.items():
            with self.subTest(case=case):
                self.chat.reset_mock()
                self.own.reset_mock()
                self.chat.return_value = (
                    '{"action":"reply","parts":["text"],"responding_to":"bot"}'
                    if case == "followup" else '{"action":"reply","parts":["text"]}'
                )
                decision = await planner.plan_chat_action(**(defaults | overrides))
                self.assertEqual(decision.action, "reply")
                self.chat.assert_awaited_once()
                self.choose.assert_not_awaited()
                self.advance.assert_not_awaited()
                expected = "planner" if case in ("direct", "private", "poke", "followup") else "participation"
                self.assertEqual(self.chat.await_args.kwargs["role"], expected)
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
