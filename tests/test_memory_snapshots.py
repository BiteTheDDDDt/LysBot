"""Regression cases for history visibility across the chat and index writers."""

import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import nonebot

nonebot.init()

from src.plugins.llm_chat import retrieval, tools
from src.plugins.llm_chat.agent_runner import AgentRunner
from src.plugins.llm_chat.conversation import TurnSuperseded
from src.plugins.llm_chat.memory import MemoryManager
from src.plugins.llm_chat.memory_changes import version
from src.plugins.llm_chat.memory_index import MAX_ATTEMPTS, MemoryIndex, connect, digest
from src.plugins.llm_chat.retrieval import HistorySearch


class MemorySnapshotTests(unittest.IsolatedAsyncioTestCase):
    sid = "group_7"

    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "history.db"
        self.memory = object.__new__(MemoryManager)
        self.memory._init()
        self.memory._db_path = self.path
        self.memory._closing = True
        self.addAsyncCleanup(self.memory.close)
        await self.memory._get_db()
        self.search = HistorySearch(self.path)
        self.index = MemoryIndex(self.path)
        self.index._bootstrap()

    def project(self):
        while self.index._project_one():
            pass

    async def window(self):
        await self.memory.add_message(1, "user", "红茶", 7, sender_id=1)
        second = await self.memory.add_message(2, "user", "等待识图", 7, sender_id=2)
        self.project()
        hits = await self.search.search(self.sid, sources=["messages"], mode="keyword", query="红茶")
        return second, next(item for item in hits["items"] if item["id"].startswith("i:"))

    async def test_window_read_cannot_pick_up_appended_or_enriched_sources(self):
        second, item = await self.window()
        ids = [item["id"]]
        first = await self.search.read(self.sid, ids=ids)
        self.assertEqual([r["id"] for r in first["items"]], item["source_ids"])
        await self.memory.add_message(3, "user", "无关新消息", 7, sender_id=3)
        self.project()
        stale = await self.search.read(self.sid, ids=ids)
        self.assertEqual(stale["error"]["code"], "window_expired_retry_search")
        found = await self.search.search(self.sid, mode="keyword", query="红茶")
        fresh = next(row["id"] for row in found["items"] if row["id"].startswith("i:"))
        self.assertEqual(len((await self.search.read(self.sid, ids=[fresh]))["items"]), 3)
        await self.memory.enrich_message(2, second, "已识图", 7)
        # Source has changed but the index worker hasn't run yet.
        stale = await self.search.read(self.sid, ids=[fresh])
        self.assertEqual(stale["error"]["code"], "window_expired_retry_search")

    async def test_continuation_checks_body_version_but_ignores_unrelated_append(self):
        msg = await self.memory.add_message(1, "user", "甲" * 12000 + "尾" * 42, 7)
        ids = [f"h:0:messages:{msg.source_id}"]
        cursor = (await self.search.read(self.sid, ids=ids))["next_cursor"]
        await self.memory.add_message(2, "user", "新消息", 7)
        page = await self.search.read(self.sid, ids=ids, cursor=cursor)
        self.assertEqual(page["items"][0]["content"], "尾" * 42)
        await self.memory.enrich_message(1, msg, "!" + msg.content, 7)
        stale = await self.search.read(self.sid, ids=ids, cursor=cursor)
        self.assertEqual(stale["error"]["code"], "cursor_expired_retry_read")
        self.assertFalse(stale["items"])

    async def test_unversioned_projection_returns_originals_with_stable_ids(self):
        await self.window()
        with connect(self.path) as db:
            db.execute("UPDATE memory_items SET metadata_json=json_remove(metadata_json,'$.source_hashes')")
        hits = await self.search.search(self.sid, sources=["messages"], mode="keyword", query="红茶")
        self.assertEqual({row["id"] for row in hits["items"]}, {"h:0:messages:1", "h:0:messages:2"})
        read = await self.search.read(self.sid, ids=[row["id"] for row in hits["items"]])
        self.assertEqual(read["status"], "ok")

    async def test_delivery_checks_windows_and_derived_support_not_the_whole_session(self):
        msg, window = await self.window()
        provenance = json.dumps({"source_ids": [msg.source_id], "source_hashes": {msg.source_id: digest(msg.content)}})
        with connect(self.path) as db:
            db.execute("INSERT INTO important_info(session_id,user_id,info_type,content,created_at,provenance_json) "
                       "VALUES(?,2,'key_event','等图片','2026-12-25',?)", (self.sid, provenance))
            snapshot = version(db.execute("SELECT * FROM important_info").fetchone())
        ref = "h:0:important_info:1"
        fact = (await self.search.read(self.sid, ids=[ref]))["items"][0]
        runs = [AgentRunner(self.sid) for _ in range(3)]
        runs[0].evidence = {window["id"]: window}
        runs[1].evidence = {ref: fact}
        runs[2].injected_memories = [{"id": ref, "version": snapshot}]
        await self.memory.add_message(3, "user", "无关新消息", 7)
        self.project()
        for run in runs:
            run.memory_path, run.memory_generation = self.path, 0
            await run.validate_scope()
        await self.memory.enrich_message(2, msg, "已识图", 7)
        # The observed window still covers the same incoming messages. A
        # derived assertion must retain exact support even after enrichment.
        await runs[0].validate_scope()
        for run in runs[1:]:
            with self.assertRaises(TurnSuperseded):
                await run.validate_scope()
        with connect(self.path) as db:
            db.execute("UPDATE messages_detail SET content='改口了' WHERE id=?", (msg.source_id,))
        for run in runs:
            send = AsyncMock()
            with self.assertRaises(TurnSuperseded):
                await run.deliver("旧结果", send)
            send.assert_not_awaited()

    async def test_generated_media_matches_receipts_and_legacy_formats(self):
        for content in (tools.format_sent_voice_for_memory({"text": "红茶"}),
                        tools.format_sent_image_for_memory({"prompt": "红茶"}),
                        tools.format_sent_meme_for_memory({"id": 2, "description": "红茶"}) + "\n一起喝"):
            await self.memory.add_message(0, "assistant", content, 7)
        await self.memory.add_message(0, "assistant", "红茶配图", 7, interaction={"kind": "media"})
        await self.memory.add_message(0, "assistant", "【生成图片】红茶仅为例子", 7, interaction={"kind": "reply"})
        await self.memory.add_message(1, "user", "【生成图片】红茶", 7)
        self.project()
        sources = ["generated_media"]
        for mode in ("timeline", "keyword"):
            result = await self.search.search(self.sid, sources=sources, mode=mode, query="红茶")
            self.assertEqual({item["id"] for item in result["items"]}, {f"h:0:messages:{i}" for i in range(1, 5)})
            self.assertNotIn("fts_backend_unavailable", result["warnings"])
        legacy = await self.memory.recall_memory(session_id=self.sid, sources=sources)
        self.assertEqual({r["message_id"] for r in legacy["hits"]}, {1, 2, 3, 4})

    async def test_empty_knn_distinguishes_missing_vectors_and_retries_keyword(self):
        vector = struct.pack("<512f", 1.0, *([0.0] * 511))
        self.index._prepare_vectors()
        await self.memory.add_message(1, "user", "我最喜欢火车", 7)
        await self.memory.add_message(2, "user", "别的群", 8)
        self.project()
        rows = [r for r in self.index._pending_vectors() if r["session_id"] == self.sid]
        with patch.object(retrieval, "embed", AsyncMock(return_value=[vector])):
            for attempts in (0, MAX_ATTEMPTS):
                with connect(self.path) as db:
                    db.execute("UPDATE memory_items SET vector_attempts=? WHERE session_id=?", (attempts, self.sid))
                found = await self.search.search(self.sid, mode="semantic", query="火车")
                self.assertEqual(found["status"], "partial")
                self.assertEqual(found["effective_mode"], "keyword")
                self.assertEqual(len(found["items"]), 1)
                hybrid = await self.search.search(self.sid, mode="hybrid", query="铁路")
                self.assertEqual(hybrid["status"], "partial")
                self.assertIn("vector_coverage_incomplete", hybrid["warnings"])
            self.index._commit_vectors(rows, [vector])
            for mode in ("semantic", "hybrid"):
                ready = await self.search.search(self.sid, mode=mode, query="铁路")
                self.assertEqual(ready["status"], "ok")
                self.assertEqual(len(ready["items"]), 1)
            empty = await self.search.search(self.sid, mode="semantic", query="火车", author_ids=[999])
            self.assertEqual(empty["status"], "empty")
            self.assertEqual(empty["warnings"], [])
