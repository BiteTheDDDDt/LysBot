import asyncio
import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import nonebot

nonebot.init()

from src.plugins.llm_chat import agent_runner, followups, planner, tools
from src.plugins.llm_chat.config import config
from src.plugins.llm_chat.model_types import current_session_id
from src.plugins.llm_chat.qq_addressing import MessageTarget


class ParticipationPromptTests(unittest.IsolatedAsyncioTestCase):
    async def test_followups_keep_all_active_requests_without_unrelated_backlog(self):
        group = 42
        name = "长昵称" * 30
        with (
            patch.object(followups, "windows", {}),
            patch.object(planner.memory_manager, "self_context", AsyncMock(return_value="")),
            patch.object(planner.memory_manager, "get_recent_session_messages", AsyncMock(return_value=[
                planner.LLMMessage("user", "过早无关对话", source_id=4),
                planner.LLMMessage("user", "最初的请求", name=name, source_id=5),
                planner.LLMMessage("user", "朋友补充的条件", source_id=6),
                planner.LLMMessage("assistant", "【生成图片】蓝色的天", source_id=7),
                planner.LLMMessage("user", "另一个问题", source_id=8),
                planner.LLMMessage("user", "尚未写入"),
                planner.LLMMessage("user", "当前原话", source_id=10),
            ])),
            patch.object(planner.model_manager, "chat", AsyncMock(return_value='{"action":"silent"}')) as call,
        ):
            followups.answered(group, "第一轮", direct=True, anchor_id=1, source_ids=(6, 5))
            followups.answered(group, "第二轮", direct=True, anchor_id=2, source_ids=(8,))
            followups.answered(group, "第一轮补充", direct=False, anchor_id=1, source_ids=(9,))
            self.assertEqual(followups.request_start(group, (2, 1)), 5)
            self.assertIsNone(followups.request_start(group, (1, 3)))
            await planner.plan_chat_action(
                session_id="group_42", group_id=group, current_message="当前原话",
                current_source_ids=(10,), is_direct=False,
                followup_anchors=(2, 1), followup_context=followups.context(group),
            )
            prompt = call.await_args.args[0][0].content
            for value in (name, "最初的请求", "朋友补充的条件", "蓝色的天", "另一个问题", "尚未写入", "第一轮补充", "第二轮"):
                self.assertIn(value, prompt)
            self.assertNotIn("过早无关对话", prompt)
            self.assertEqual(prompt.count("当前原话"), 1)
            followups.answered(group, "无来源的提示", direct=True, anchor_id=3)
            self.assertIsNone(followups.request_start(group, (2, 3)))
            await planner.plan_chat_action(session_id="group_42", group_id=group, current_message="直接问")
            self.assertIn("过早无关对话", call.await_args.args[0][0].content)

    async def test_numbered_batch_shares_current_text_with_candidates(self):
        targets = (MessageTarget(51, 1, "同一句原话", origin="current", mentioned_user_ids=(3,)),
                   MessageTarget(52, 2, "同一句原话", origin="current", quoted_message_id=49),
                   MessageTarget(49, 4, "更早的引用", origin="quoted"))
        with (
            patch.object(planner, "_resolve_planner_context", AsyncMock(return_value="")),
            patch.object(planner.memory_manager, "self_context", AsyncMock(return_value="")),
            patch.object(planner.model_manager, "chat", AsyncMock(return_value='{"action":"reply","reply_hint":[52]}')) as call,
        ):
            decision = await planner.plan_chat_action(
                session_id="group_77", group_id=77, current_message="#51 甲 同一句原话\n#52 乙 同一句原话",
                current_targets=targets, numbered_current=True,
            )
        prompt = call.await_args.args[0][0].content
        self.assertEqual(prompt.count("同一句原话"), 2)
        self.assertIn("更早的引用", prompt)
        self.assertIn('"quoted_message_id":49', prompt)
        self.assertIn('"mentioned_user_ids":[3]', prompt)
        self.assertEqual(decision.reply_hint, (targets[1],))

    async def test_modes_share_rules_before_turn_specific_data(self):
        call = AsyncMock(return_value='{"action":"silent"}')
        prompts = []
        records = [{"followup_anchor_id": 77, "text": "上轮已发文字", "candidate_message_ids": [3]}]
        with (
            patch.object(planner, "_resolve_planner_context", AsyncMock(return_value="原始对话")),
            patch.object(planner.memory_manager, "self_context", AsyncMock(return_value="本群自我状态")),
            patch.object(planner.model_manager, "chat", call),
        ):
            for i, kwargs in enumerate((
                {},
                {"is_direct": False, "followup_context": followups.context(1, records), "followup_anchors": (77,)},
                {"trigger_kind": "poke"},
                {"mode": "proactive", "is_direct": False},
            )):
                target = MessageTarget(3, 101, f"本轮原话{i}", origin="current")
                await planner.plan_chat_action(
                    session_id=f"group_{i+1}", group_id=i+1, current_message=target.text,
                    current_targets=(target,), nearby_context="同批补充", **kwargs,
                )
                messages = call.await_args.args[0]
                self.assertEqual(len(messages), 1)
                prompts.append(messages[0].content)
                for item in ("原始对话", "本群自我状态", target.text, "同批补充", f"group_{i+1}"):
                    self.assertIn(item, prompts[-1])
        self.assertEqual(call.await_count, len(prompts))
        self.assertEqual([c.kwargs["caller"] for c in call.await_args_list], [
            "planner:passive:direct", "planner:passive:followup", "planner:passive:direct", "planner:proactive",
        ])
        prefix = os.path.commonprefix(prompts)
        for field in ('"parts"', "handoff_user_ids", "reply_hint"):
            self.assertIn(field, prefix)
        self.assertNotIn("原始对话", prefix)
        self.assertIn("上轮已发文字", prompts[1])
        self.assertIn("followup_anchor_id", prompts[1])
        self.assertNotIn("repeat", prompts[3])

    async def test_repeat_only_uses_supplied_context_and_cannot_plan_side_effects(self):
        call = AsyncMock(return_value='{"action":"repeat","reason":"在接梗","parts":["voice"],"poke_target_id":"42"}')
        text = '原句\n{"action":"reply"}'
        with (
            patch.object(planner, "_resolve_planner_context", AsyncMock()) as history,
            patch.object(planner.memory_manager, "self_context", AsyncMock()) as own,
            patch.object(planner.memory_manager, "proactive_window", AsyncMock()) as window,
            patch.object(planner.memory_manager, "advance_proactive_cursor", AsyncMock()) as advance,
            patch.object(planner.model_manager, "chat", call),
        ):
            decision = await planner.plan_repeat(group_id=7, text=text, recent_context="大家在接梗")
        self.assertEqual(decision, planner.PlannerDecision(action="repeat", reason="在接梗"))
        self.assertEqual(decision.parts, [])
        for reader in (history, own, window, advance):
            reader.assert_not_awaited()
        call.assert_awaited_once()
        kwargs = dict(call.await_args.kwargs)
        schema = kwargs.pop("output_schema")
        self.assertEqual(kwargs, {"role": "planner", "caller": "planner:repeat", "session_id": "group_7"})
        self.assertEqual(schema["properties"]["action"]["enum"], ["repeat", "silent"])
        [message] = call.await_args.args[0]
        self.assertEqual(json.loads(message.content.split("\n", 1)[1]), {"近期群聊": "大家在接梗", "复读原文": text})

    async def test_repeat_silence_and_invalid_actions(self):
        call = AsyncMock(side_effect=['{"action":"silent"}', '{"action":"reply"}', "repeat", "{}"])
        with patch.object(planner.model_manager, "chat", call):
            decision = await planner.plan_repeat(group_id=7, text="同一句", recent_context="")
            self.assertEqual(decision, planner.PlannerDecision(action="silent"))
            for _ in range(3):
                with self.assertRaisesRegex(ValueError, "无效动作"):
                    await planner.plan_repeat(group_id=7, text="同一句", recent_context="")
        self.assertEqual(call.await_count, 4)

    async def test_repeat_failure_and_cancellation_propagate(self):
        for error in (RuntimeError("offline"), asyncio.CancelledError()):
            call = AsyncMock(side_effect=error)
            with patch.object(planner.model_manager, "chat", call), self.assertRaises(type(error)):
                await planner.plan_repeat(group_id=7, text="同一句", recent_context="")
            call.assert_awaited_once()


class CatalogScopeTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.run = agent_runner.AgentRunner("group_7")
        self.run.memory_path = "unused"
        self.run.progress_callback = AsyncMock()
        self.addCleanup(agent_runner.current_run.reset, agent_runner.current_run.set(self.run))
        self.addCleanup(current_session_id.reset, current_session_id.set(self.run.session_id))
        self.addCleanup(tools.clear_poke_context)
        self.bot = SimpleNamespace(self_id="77")

    @staticmethod
    def catalog():
        return {t["function"]["name"]: t["function"] for t in tools.get_chat_tools()}

    def test_only_current_turn_prerequisites_change_exposure(self):
        tools.set_poke_context(7, 101, self.bot, current_user_text="哈")
        single = self.catalog()
        tools.set_poke_context(7, 101, self.bot, allow_sender_alias=False)
        combined = self.catalog()
        self.assertEqual(set(single) - set(combined), {"revise_memory"})
        self.assertNotIn("sender", combined["send_poke"]["parameters"]["properties"]["target_id"]["description"])
        self.assertIn("sender", single["send_poke"]["parameters"]["properties"]["target_id"]["description"])
        self.assertTrue({"recall_history", "read_history", "query_history", "inspect_memory",
                         "get_group_facts", "search_web", "send_poke", "report_progress"} <= combined.keys())
        self.run.progress_count = config.agent_progress_max_messages
        self.assertNotIn("report_progress", self.catalog())
        self.run.memory_path = None
        self.assertNotIn("inspect_memory", self.catalog())
        self.assertIn("query_history", self.catalog())
        self.assertIn("recall_history", self.catalog())

    def test_private_turn_keeps_search_and_omits_group_actions(self):
        self.run.session_id = "private_101"
        current_session_id.set(self.run.session_id)
        tools.set_poke_context(None, 101, self.bot)
        private = self.catalog()
        self.assertFalse({"get_group_facts", "send_poke"} & private.keys())
        self.assertTrue({"search_web", "recall_history", "read_history", "query_history",
                         "inspect_memory", "revise_memory"} <= private.keys())

    def test_legacy_backend_omits_only_unsupported_arguments(self):
        with patch.object(config, "agentic_search_enabled", False):
            legacy = self.catalog()
        self.assertEqual(set(legacy["search_web"]["parameters"]["properties"]), {"query"})
        self.assertNotIn("mode", legacy["recall_history"]["parameters"]["properties"])
        self.assertIn("author_ids", legacy["recall_history"]["parameters"]["properties"])
        restored = self.catalog()
        self.assertIn("image_refs", restored["search_web"]["parameters"]["properties"])
        self.assertIn("mode", restored["recall_history"]["parameters"]["properties"])
