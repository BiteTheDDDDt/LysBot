"""Check search dispatch at the registered tool boundary, across mode switches."""

import json
import sys
import unittest
from unittest.mock import AsyncMock, patch

import nonebot

nonebot.init()

from src.plugins.llm_chat import memory, models, tools, web_search
from src.plugins.llm_chat.agent_runner import AgentRunner, current_run
from src.plugins.llm_chat.config import config
from src.plugins.llm_chat.model_types import current_session_id
from src.plugins.llm_chat.retrieval import HistorySearch


class SearchToolTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(patch.object(config, "agentic_search_enabled", False))
        self.addCleanup(current_session_id.reset, current_session_id.set("group_7"))

    async def test_recall_switches_backend_preserving_session_and_author(self):
        run = AgentRunner("group_7")
        run.request_source_ids = [41]
        self.addCleanup(current_run.reset, current_run.set(run))
        basic = self.enterContext(patch.object(memory.memory_manager, "recall_memory", AsyncMock(
            return_value={"hits": [{"id": 4, "content": "茶"}]},
        )))
        self.enterContext(patch.object(memory.memory_manager, "_get_db", AsyncMock()))
        hybrid = self.enterContext(patch.object(HistorySearch, "search", AsyncMock(return_value={"status": "ok"})))

        args = {"keyword": "茶", "author_ids": ["111"], "since": "2026-01-03T03:00:00+00:00"}
        first = json.loads(await tools.execute_tool("recall_history", args))
        self.assertEqual(first["hits"][0]["content"], "茶")
        self.assertEqual(basic.await_args.kwargs["sender_ids"], ["111"])
        self.assertEqual(basic.await_args.kwargs["session_id"], "group_7")
        self.assertEqual(basic.await_args.kwargs["since"], "2026-01-03T11:00:00")
        hybrid.assert_not_awaited()

        config.agentic_search_enabled = True
        second = json.loads(await tools.execute_tool("recall_history", args))
        self.assertEqual(second["session_id"], "group_7")
        self.assertEqual(hybrid.await_args.kwargs["query"], "茶")
        self.assertEqual(hybrid.await_args.kwargs["author_ids"], ["111"])
        self.assertEqual(hybrid.await_args.kwargs["exclude_message_ids"], [41])
        basic.assert_awaited_once()

    async def test_basic_web_is_text_only_and_structured_web_receives_images(self):
        with (
            patch.object(models.model_manager, "chat", AsyncMock(return_value="摘要")) as basic,
            patch.object(web_search, "search", AsyncMock(return_value={"status": "ok"})) as structured,
        ):
            args = {"query": "茶", "image_refs": ["img_123"]}
            rejected = json.loads(await tools.execute_tool("search_web", args))
            self.assertEqual(rejected["error"]["code"], "image_search_requires_agentic_mode")
            basic.assert_not_awaited()
            self.assertIn("摘要", await tools.execute_tool("search_web", {"query": "茶"}))
            self.assertEqual(basic.await_args.kwargs["role"], "search")
            structured.assert_not_awaited()

            config.agentic_search_enabled = True
            result = json.loads(await tools.execute_tool("search_web", args))
            self.assertEqual(result["status"], "ok")
            self.assertEqual(structured.await_args.kwargs["image_refs"], ["img_123"])
            basic.assert_awaited_once()

    async def test_basic_web_failure_keeps_reason_without_echoing_provider_body(self):
        with (
            patch.dict(sys.modules, {"duckduckgo_search": None}),
            patch.object(models.model_manager, "chat", AsyncMock(side_effect=RuntimeError("HTTP 503 private-data"))),
        ):
            result = await tools.execute_tool("search_web", {"query": "茶"})
        self.assertIn("upstream_unavailable", result)
        self.assertNotIn("private-data", result)
