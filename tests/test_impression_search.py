"""Subjective impressions are opt-in history, always checked against the live originals."""
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import aiosqlite
import nonebot

nonebot.init()

from src.plugins.llm_chat import memory_index as index
from src.plugins.llm_chat.agent_runner import AgentRunner
from src.plugins.llm_chat.config import config
from src.plugins.llm_chat.conversation import TurnSuperseded
from src.plugins.llm_chat.memory_changes import version
from src.plugins.llm_chat.memory_schema import initialize_schema
from src.plugins.llm_chat.retrieval import HistorySearch


class ImpressionSearchTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.enterContext(patch.object(config, "enable_reflections", True))
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "history.db"
        async with aiosqlite.connect(self.path) as db:
            await initialize_schema(db)
        self.search = HistorySearch(self.path)
        self.index = index.MemoryIndex(self.path)
        self.index._bootstrap()
        when = "2026-12-22T10:00:00"
        with index.connect(self.path) as db:
            for mid, uid in enumerate((42, 43), 1):
                text = f"稿子改到第{mid}版了"
                db.execute("""INSERT INTO messages_detail(id,session_id,role,sender_id,name,content,timestamp)
                              VALUES (?,'group_7','user',?,'青',?,?)""", (mid, uid, text, when))
                meta = {"source_ids": [mid], "source_hashes": {str(mid): index.digest(text)},
                        "event_start": when, "provenance": "persona_impression", "assertion": "subjective"}
                db.execute("""INSERT INTO impressions(persona,session_id,scope,subject_id,subject,
                              content,created_at,provenance_json)
                              VALUES (?,'group_7','person',?,'青','青：我觉得挺靠谱',?,?)""",
                           (config.persona_file, uid, when, index.encode(meta)))
        while self.index._project_one():
            pass
        self.filters = {"sources": ["impressions"], "subject_ids": ["42"], "since": "2026-12-21"}

    async def test_subject_is_not_a_fact_or_a_speaker_and_the_original_is_readable(self):
        normal = await self.search.search("group_7", query="靠谱", mode="keyword")
        self.assertFalse(normal["items"])
        for channels in ({"original"}, {"fts"}):
            self.search.lexical_sources = channels
            found = await self.search.search("group_7", query="靠谱", mode="keyword", **self.filters)
            self.assertEqual(found["status"], "ok", found)
            hit, = found["items"]
            self.assertEqual((hit["subjects"], hit["subject"], hit["scope"]), (["42"], "青", "person"))
            self.assertEqual((hit["evidence_kind"], hit["assertion"]), ("persona_impression", "subjective"))
            self.assertEqual(hit["supporting_source_ids"], ["h:0:messages:1"])
            opened = await self.search.read("group_7", ids=[hit["id"], *hit["supporting_source_ids"]])
            self.assertEqual([item["content"] for item in opened["items"]], ["青：我觉得挺靠谱", "稿子改到第1版了"])
            excluded = await self.search.search("group_7", mode="keyword", query="靠谱",
                                                exclude_message_ids=[1], **self.filters)
            self.assertFalse(excluded["items"])

    async def test_semantic_search_scopes_subject_before_knn_and_keeps_default_search_clean(self):
        self.index._prepare_vectors()
        rows = self.index._pending_vectors()
        vector = struct.pack("<512f", 1.0, *([0.0] * 511))
        self.index._commit_vectors(rows, [vector] * len(rows))
        with patch("src.plugins.llm_chat.retrieval.embed", AsyncMock(return_value=[vector])):
            found = await self.search.search("group_7", query="信得过", mode="semantic", **self.filters)
            self.assertEqual(found["effective_mode"], "semantic", found)
            self.assertEqual([item["subjects"] for item in found["items"]], [["42"]])
            self.assertEqual(found["metrics"]["candidate_counts"]["vector"], 1)
            normal = await self.search.search("group_7", query="信得过", mode="semantic")
            self.assertEqual(normal["status"], "ok", normal)
            self.assertEqual({item["kind"] for item in normal["items"]}, {"messages"})

    async def test_import_legacy_snapshot_requeues_new_impressions_without_overwriting_them(self):
        from scripts.agentic_search_ops import import_index

        older = self.path.with_name("legacy.db")
        with index.connect(self.path) as db, index.connect(older) as stage:
            db.backup(stage)
            for table in ("memory_items", "memory_links", "memory_fts"):
                db.execute(f"DELETE FROM {table}")
            stage.execute("DROP TABLE impressions")
            stage.execute("DELETE FROM memory_items WHERE kind='impressions'")
            stage.execute("DELETE FROM memory_links WHERE item_id NOT IN (SELECT id FROM memory_items)")
            stage.execute("DELETE FROM memory_fts WHERE rowid NOT IN (SELECT id FROM memory_items)")
        report = import_index(self.path, older)
        self.assertEqual(report["catchup_jobs"], 2)
        while self.index._project_one():
            pass
        self.search.lexical_sources = {"fts"}
        found = await self.search.search("group_7", query="靠谱", mode="keyword", **self.filters)
        self.assertEqual([item["subjects"] for item in found["items"]], [["42"]])

    async def test_identity_scope_and_stale_sources_apply_to_search_read_and_delivery(self):
        hit, = (await self.search.search("group_7", mode="timeline", **self.filters))["items"]
        runner = AgentRunner("group_7")
        runner.memory_path, runner.memory_generation = self.path, 0
        runner.evidence = {hit["id"]: hit}
        with index.connect(self.path) as db:
            row = db.execute("SELECT * FROM impressions WHERE id=1").fetchone()
            runner.injected_memories = [{"id": hit["id"], "version": version(row)}]
        await runner.validate_scope()

        async def invisible(sid):
            self.assertFalse((await self.search.read(sid, ids=[hit["id"]]))["items"])
            found = await self.search.search(sid, mode="keyword", query="靠谱", **self.filters)
            self.assertEqual(found["status"], "empty", found)

        await invisible("group_8")
        with patch.object(config, "persona_file", "other.toml"):
            await invisible("group_7")
        with patch.object(config, "enable_reflections", False):
            await invisible("group_7")
            with self.assertRaises(TurnSuperseded):
                await runner.validate_scope()
        runner.injected_memories = []
        with index.connect(self.path) as db:
            db.execute("UPDATE messages_detail SET content='撤回旧说法' WHERE id=1")
        while self.index._project_one():
            pass
        await invisible("group_7")
        with self.assertRaises(TurnSuperseded):
            await runner.validate_scope()
