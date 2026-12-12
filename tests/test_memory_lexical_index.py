"""Exercise the real FTS5 migration, including writes between its batches."""
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import aiosqlite
import nonebot

nonebot.init()

from src.plugins.llm_chat import memory_index as index
from src.plugins.llm_chat.memory_schema import initialize_schema
from src.plugins.llm_chat.retrieval import HistorySearch


class LexicalIndexTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "history.db"
        await self.restart()

    async def restart(self):
        async with aiosqlite.connect(self.path) as db:
            await initialize_schema(db)
        self.worker = index.MemoryIndex(self.path)
        self.worker._bootstrap()

    def seed(self):
        # Three separate windows in the same 128-ID block.
        with index.connect(self.path) as db:
            db.executemany(
                """INSERT INTO messages_detail(session_id,role,sender_id,name,content,timestamp)
                VALUES ('group_7','user',7654321,?,?,?)""",
                [("Finch", "【群员-Finch】 苹果 苹果 苹果", "2026-10-01T10:00:00"),
                 ("Wren", "second", "2026-10-01T11:00:00"),
                 ("Owl", "third", "2026-10-01T12:00:00")],
            )
        self.assertTrue(self.worker._project_one())

    def legacy_fts(self):
        with index.connect(self.path) as db:
            db.execute("DROP TABLE memory_fts")
            db.execute("CREATE VIRTUAL TABLE memory_fts USING fts5(text, session_id UNINDEXED)")
            db.execute("INSERT INTO memory_fts(rowid,text,session_id) SELECT id,'obsolete',session_id FROM memory_items")

    def fields(self):
        with index.connect(self.path) as db:
            return [tuple(row) for row in db.execute("SELECT rowid,text,names FROM memory_fts ORDER BY rowid")]

    def vectors(self):
        with index.connect(self.path, vectors=True) as db:
            return [tuple(row) for row in db.execute(f"""
                SELECT m.id,m.content_hash,m.vector_version,m.vector_hash,v.content_hash,v.embedding
                FROM memory_items m JOIN memory_vec_{self.worker.version} v ON v.item_id=m.id
                ORDER BY m.id""")]

    async def test_upgrade_resumes_newest_first_without_rebuilding_vectors(self):
        self.seed()
        with index.connect(self.path) as db:
            db.execute("""INSERT INTO summaries(session_id,content,created_at)
                VALUES ('group_7','summary summary','2026-10-01T13:00:00')""")
        self.assertTrue(self.worker._project_one())
        self.worker._prepare_vectors()
        rows = self.worker._pending_vectors()
        vector = struct.pack("<512f", 1.0, *([0.0] * 511))
        self.worker._commit_vectors(rows, [vector] * len(rows))
        original = self.vectors()
        self.assertEqual(len(original), 4)
        expected = self.fields()
        self.legacy_fts()

        await self.restart()
        self.assertTrue(self.worker._fts_pending)
        self.assertEqual(self.fields(), [])
        self.assertTrue(self.worker._backfill_fts(batch=1))
        self.assertEqual(self.fields(), expected[-1:])
        await self.restart()
        self.assertTrue(self.worker._fts_pending)
        self.assertEqual(self.fields(), expected[-1:])
        self.assertTrue(self.worker._backfill_fts(batch=1))
        self.assertEqual(self.fields(), expected[-2:])
        self.assertFalse(self.worker._backfill_fts())
        self.assertEqual(self.fields(), expected)

        await self.restart()
        self.worker._prepare_vectors()
        self.assertFalse(self.worker._fts_pending)
        self.assertFalse(self.worker._project_one())
        self.assertEqual(self.fields(), expected)
        self.assertEqual(self.vectors(), original)
        self.assertEqual(self.worker._pending_vectors(), [])

    async def test_edits_deletions_and_new_messages_during_backfill(self):
        self.seed()
        self.legacy_fts()
        await self.restart()
        self.assertTrue(self.worker._backfill_fts(batch=1))
        # One change affects an already migrated row, others are still pending.
        with index.connect(self.path) as db:
            db.execute("UPDATE messages_detail SET content='changed' WHERE id=1")
            db.execute("DELETE FROM messages_detail WHERE id=2")
            db.execute("UPDATE messages_detail SET name='Robin' WHERE id=3")
            db.execute("""INSERT INTO messages_detail(session_id,role,name,content,timestamp)
                VALUES ('group_7','user','Swift','fourth','2026-10-01T13:00:00')""")
        self.assertTrue(self.worker._backfill_fts(batch=1))
        self.assertEqual(self.fields(), [(3, "third", "owl")])
        self.assertTrue(self.worker._project_one())
        self.assertFalse(self.worker._backfill_fts())
        with index.connect(self.path) as db:
            # Projection rowids can have gaps from UPSERTs. Link the new source by its own ID.
            newest = db.execute(
                "SELECT item_id FROM memory_links WHERE source_kind='messages' AND source_id=4"
            ).fetchone()[0]
        self.assertEqual(self.fields(), [(1, "changed", "finch"), (3, "third", "robin"), (newest, "fourth", "swift")])

    async def test_term_frequency_and_separate_names_without_projection_metadata(self):
        self.seed()
        self.assertEqual(self.fields()[0], (1, "苹果 苹果 苹果", "finch"))
        with index.connect(self.path) as db:
            def matches(query):
                return [row[0] for row in db.execute(
                    "SELECT rowid FROM memory_fts WHERE memory_fts MATCH ?", (query,)
                )]

            self.assertEqual(matches("names:finch"), [1])
            self.assertEqual(matches("text:finch OR 7654321 OR 2026 OR user"), [])
            content = db.execute("SELECT content FROM memory_items WHERE id=1").fetchone()[0]
            self.assertIn("2026-10-01T10:00:00", content)
            self.assertIn("id=7654321", content)
        found = await HistorySearch(self.path).search("group_7", query="finch", mode="keyword", sources=["messages"])
        self.assertEqual(found["metrics"]["candidate_counts"]["fts"], 1)
        self.assertEqual([item["source_ids"] for item in found["items"]], [["h:0:messages:1"]])

    async def test_bm25_uses_frequency_and_keeps_names_separate(self):
        with index.connect(self.path) as db:
            db.executemany("""INSERT INTO messages_detail(session_id,role,name,content,timestamp)
                VALUES ('group_7','user',?,?,?)""", [
                ("Ada", "ruby jade opal", "2026-10-01T00:00:00"),
                ("Ada", "ruby ruby ruby", "2026-10-01T01:00:00"),
                ("ruby", "jade jade opal", "2026-10-01T02:00:00"),
                *(("Ada", "jade jade opal", f"2026-10-01T{i:02d}:00:00") for i in range(3, 12)),
            ])
        self.worker._project_one()
        search = HistorySearch(self.path)
        search.lexical_sources = {"fts"}
        result = await search.search("group_7", query="ruby", mode="keyword")
        self.assertEqual([row["source_ids"][0] for row in result["items"]],
                         [f"h:0:messages:{i}" for i in (2, 1, 3)])

    async def test_fusion_checks_one_batch_and_pages_stably_without_losing_pending_messages(self):
        with index.connect(self.path) as db:
            db.executemany("""INSERT INTO messages_detail(session_id,role,sender_id,name,content,timestamp)
                VALUES ('group_7','user',42,'Ada',?,?)""", [
                (f"quartz {i}", f"2026-10-{i // 24 + 1:02d}T{i % 24:02d}:00:00") for i in range(64)
            ])
        self.worker._prepare_vectors()
        self.worker._project_one()
        vector = struct.pack("<512f", 1.0, *([0.0] * 511))
        while rows := self.worker._pending_vectors():
            self.worker._commit_vectors(rows, [vector] * len(rows))
        search = HistorySearch(self.path)
        with patch("src.plugins.llm_chat.retrieval.embed", AsyncMock(return_value=[vector])):
            first = await search.search("group_7", query="quartz", limit=5)
            self.assertEqual(first["effective_mode"], "hybrid")
            self.assertEqual(first["metrics"]["candidate_counts"]["vector"], 64)
            self.assertLessEqual(first["metrics"]["windows_checked"], 16)
            self.assertTrue(first["next_cursor"])
            second = await search.search("group_7", query="quartz", limit=5, cursor=first["next_cursor"])
            whole = await search.search("group_7", query="quartz", limit=10)
            self.assertEqual([x["id"] for x in first["items"] + second["items"]],
                             [x["id"] for x in whole["items"]])
            with index.connect(self.path) as db:
                db.execute("""INSERT INTO messages_detail(id,session_id,role,sender_id,content,timestamp)
                    VALUES (130,'group_7','user',51,'new quartz','2026-11-01')""")
            pending = await search.search("group_7", query="quartz")
            self.assertEqual(pending["metrics"]["candidate_counts"]["original_messages"], 65)
            self.assertIn("index_incomplete_original_search_included", pending["warnings"])
            newest = await search.search("group_7", query="quartz", sort="newest")
            self.assertEqual(newest["items"][0]["id"], "h:0:messages:130")

    async def test_tokenize_only_changed_windows_in_existing_block(self):
        self.seed()
        with patch.object(index, "document_tokens", wraps=index.document_tokens) as tokenize:
            with index.connect(self.path) as db:
                db.execute("UPDATE messages_detail SET content=content WHERE id=1")
            self.assertTrue(self.worker._project_one())
            tokenize.assert_not_called()
            with index.connect(self.path) as db:
                db.execute("UPDATE messages_detail SET content='updated' WHERE id=2")
            self.assertTrue(self.worker._project_one())
            self.assertCountEqual([call.args[0] for call in tokenize.call_args_list], ["updated", "Wren"])

    async def test_message_block_seeks_only_128_primary_keys_and_filters_session(self):
        with index.connect(self.path) as db:
            db.executemany(
                """INSERT INTO messages_detail(id,session_id,role,content,is_thinking,timestamp)
                VALUES (?,?,'user','body',?,'2026-10-01T10:00:00')""",
                [(mid, "group_8" if mid == 130 else "group_7", int(mid == 131))
                 for mid in (127, 128, 130, 131, 255, 256)],
            )
            statements = []
            db.set_trace_callback(statements.append)
            chunks = index._message_block(db, "group_7", 128)
            db.set_trace_callback(None)
            self.assertEqual([chunk["source_ids"] for chunk in chunks], [[128, 255]])
            plan = " ".join(row[3] for row in db.execute("EXPLAIN QUERY PLAN " + statements[0]))
            self.assertIn("INTEGER PRIMARY KEY (rowid>? AND rowid<?)", plan)
            self.assertNotIn("TEMP B-TREE", plan)
