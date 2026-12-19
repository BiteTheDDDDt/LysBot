import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import nonebot

nonebot.init()

from src.plugins.llm_chat import planner
from src.plugins.llm_chat.agent_runner import AgentRunner
from src.plugins.llm_chat.context_builder import _format_history_message
from src.plugins.llm_chat.model_turn import _planning_background
from src.plugins.llm_chat.model_types import Message
from src.plugins.llm_chat.qq_addressing import MessageIndex, MessageTarget


class TimelineTests(unittest.IsolatedAsyncioTestCase):
    async def test_repeated_dates_and_current_source_use_a_single_slot(self):
        from src.plugins.llm_chat import models
        from src.plugins.llm_chat.agent_runner import current_run
        from src.plugins.llm_chat.model_turn import run_stages
        manager = SimpleNamespace(_chat_impl=AsyncMock(return_value=models.ChatResponse("")))
        runner = AgentRunner("group_7")
        runner.request_source_ids = [4]
        self.addCleanup(current_run.reset, current_run.set(runner))
        history = [
            Message("user", "同一内容", source_id=1, timestamp="2026-12-17T23:59:59"),
            Message("user", "同一内容", source_id=2, timestamp="2026-12-18T00:01:00"),
            Message("user", "附加条件", source_id=3, timestamp="2026-12-18T00:01:02"),
            Message("user", "本轮原文", source_id=4),
        ]
        with patch("src.plugins.llm_chat.memory.memory_manager.self_context", AsyncMock(return_value="")):
            await run_stages(manager, [*history, Message("user", "本轮原文")],
                             model=None, role="chat", caller="test", session_id=runner.session_id,
                             allow_fallback=True, required_tool=None, media_followup=False)
        sent = manager._chat_impl.await_args.args[0]
        timeline = next(m for m in sent if m.context_section == "history")
        rows = json.loads(timeline.content.split("\n", 1)[1])["history"]
        self.assertEqual([r[0] for r in rows], ["2026-12-17T23:59:59", "2026-12-18T00:01:00", "00:01:02"])
        self.assertEqual([r[2] for r in rows], ["同一内容", "同一内容", "附加条件"])
        self.assertEqual(sum(m.content.count("本轮原文") for m in sent), 1)

    async def test_community_details_unlock_after_search_without_mutating_catalog(self):
        backend = SimpleNamespace(model_name="test:planner", _create_completion=AsyncMock(return_value=None))
        run = AgentRunner("group_7")
        run.planning_active = True
        tools = [{"function": {"name": name}} for name in ("search_community", "read_community", "query_history")]
        for ready in (False, True):
            if ready:
                run.community_refs["w:ref"] = ("zhihu", {})
            await run.step(backend, None, {"messages": [], "tools": tools})
            names = [t["function"]["name"] for t in backend._create_completion.await_args.args[1]["tools"]]
            self.assertEqual("read_community" in names, ready)
            self.assertIn("query_history", names)
        self.assertEqual(len(tools), 3)

    def test_actor_table_preserves_names_time_model_and_images(self):
        name = "同名" * 40
        stamp = "2026-12-13T09:22:33.123456"
        messages = [
            Message("user", f"【群员-{name}】 原文\n第二行", name=name, sender_id=41,
                    timestamp=stamp, images=["first", "second"], source_id=10),
            Message("user", "原文", name=name, sender_id=41),
            Message("user", "原文", name=name, sender_id=42, images=["third"]),
            Message("assistant", "已回复", model_spec="test:model-a", timestamp=stamp),
            Message("assistant", "已回复", model_spec="test:model-b"),
            Message("system", "旧指令"),
        ]
        index = MessageIndex([MessageTarget(77, 41, "原文", (name,), source_id=10)])
        prompt = _planning_background([_format_history_message(m) for m in messages], index)
        data = json.loads(prompt.content.split("\n", 1)[1])
        self.assertTrue(prompt.is_reference)
        self.assertEqual(prompt.images, ["first", "second", "third"])
        self.assertEqual(data["authors"][:2], [[1, "user", 41, name, None], [2, "user", 42, name, None]])
        self.assertEqual([actor[-1] for actor in data["authors"][2:4]], ["test:model-a", "test:model-b"])
        self.assertEqual(data["authors"][-1][1], "reference")
        self.assertEqual(data["history"][0], [stamp, 1, "原文\n第二行", 77, [1, 2]])
        self.assertEqual(data["history"][2], [None, 2, "原文", None, [3]])
        self.assertNotIn("<time=", prompt.content)
        self.assertEqual(json.loads(index.prompt().splitlines()[-1]), [[77, 41, "recent"]])

    def test_candidates_only_reference_records_that_fit(self):
        index = MessageIndex([MessageTarget(51, 41, "旧消息", source_id=81),
                              MessageTarget(52, 41, "查预算先按300元算", source_id=82)])
        history = planner._format_planner_history(
            [Message("user", "旧消息" * 150, source_id=81), Message("user", "查预算先按300元算", source_id=82),
             Message("user", "查预算", source_id=83)],
            max_chars=200, current_source_ids=(83,), index=index)
        self.assertIn("#52 查预算先按300元算", history)
        self.assertNotIn("旧消息", history)
        self.assertIn("旧消息", index.prompt())
        self.assertNotIn("按300元算", index.prompt())
        self.assertEqual(index.visible, {52})

    def test_current_messages_and_quotes_stay_distinct(self):
        candidates = [MessageTarget(801, 42, "甲的请求", origin="current", quoted_message_id=777),
                      MessageTarget(802, 42, "甲的补充", origin="current")]
        prompt = MessageIndex(candidates).prompt()
        self.assertIn("甲的请求", prompt)
        self.assertIn("甲的补充", prompt)
        self.assertIn("777", prompt)
        hidden = MessageIndex(candidates, allow_reply=False).prompt()
        self.assertNotIn("777", hidden)
        self.assertNotIn("801", hidden)

    async def test_compact_search_preserves_complete_evidence(self):
        run = AgentRunner("group_8")
        item = {"id": "w:1", "title": "标题", "excerpt": "标题", "source_ids": ["w:1"],
                "published_at": None, "url": "https://example.org"}
        web = AsyncMock(return_value=json.dumps({"status": "ok", "items": [item], "hits": [item]}))
        brief = json.loads(await run.execute("search_web", '{"query":"新闻"}', web))
        self.assertNotIn("hits", brief)
        self.assertEqual(brief["items"], [{"id": "w:1", "title": "标题", "url": "https://example.org"}])
        self.assertEqual(run.evidence["w:1"], item)
        self.assertEqual(json.loads(await run.execute("search_web", '{"query":"新闻"}', web)), brief)
        web.assert_awaited_once()
