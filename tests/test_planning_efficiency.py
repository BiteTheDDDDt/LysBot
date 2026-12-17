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
                {"mode": "proactive", "is_direct": False, "repeat_candidate": "复读正文"},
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
        prefix = os.path.commonprefix(prompts)
        for field in ('"parts"', "handoff_user_ids", "reply_hint"):
            self.assertIn(field, prefix)
        self.assertNotIn("原始对话", prefix)
        self.assertIn("上轮已发文字", prompts[1])
        self.assertIn("followup_anchor_id", prompts[1])
        self.assertIn("复读正文", prompts[3])
        self.assertNotIn("复读正文", prompts[0])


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
