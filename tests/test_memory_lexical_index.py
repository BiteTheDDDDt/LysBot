"""Exercise the real FTS5 migration, including writes between its batches."""
import sqlite3
import struct
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import aiosqlite
import nonebot

nonebot.init()

from src.plugins.llm_chat import memory_index as index
from src.plugins.llm_chat.memory_schema import initialize_schema
from src.plugins.llm_chat.retrieval import HistorySearch

VECTOR = struct.pack("<512f", 1.0, *([0.0] * 511))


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

    async def test_native_rank_keeps_scoped_bm25_order_after_out_of_scope_hits(self):
        self.seed()
        with index.connect(self.path) as db:
            # The native rank cursor must not apply LIMIT to all sessions first.
            db.executemany("INSERT INTO memory_fts(rowid,text,names,session_id) VALUES (?, 'ruby ruby ruby', '', 'group_8')",
                           [(n,) for n in range(1000, 1400)])
            db.execute("UPDATE messages_detail SET content='ruby jade' WHERE id IN (1,2)")
            db.execute("UPDATE messages_detail SET content='ruby ruby' WHERE id=3")
        self.worker._project_one()
        search = HistorySearch(self.path)
        search.lexical_sources = {"fts"}
        found = await search.search("group_7", query="ruby", mode="keyword")
        with index.connect(self.path) as db:
            expected = [row[0] for row in db.execute(
                """SELECT m.id FROM memory_fts f JOIN memory_items m ON m.id=f.rowid
                   WHERE memory_fts MATCH 'ruby' AND m.session_id='group_7'
                   ORDER BY bm25(memory_fts,1.0,0.4),m.id"""
            )]
        self.assertEqual(len(expected), 3)
        self.assertEqual([item["id"].rsplit(":", 1)[0] for item in found["items"]], [f"i:0:{i}" for i in expected])
        self.assertEqual(found["warnings"], [])

    async def test_knn_rejects_stale_hashes_and_excluded_sources_with_and_without_preselection(self):
        self.seed()
        self.worker._prepare_vectors()
        rows = self.worker._pending_vectors()
        self.worker._commit_vectors(rows, [VECTOR] * len(rows))
        with index.connect(self.path) as db:
            db.execute("UPDATE memory_items SET content_hash='changed' WHERE id=1")
        with patch("src.plugins.llm_chat.retrieval.embed", AsyncMock(return_value=[VECTOR])):
            for authors in ([], [7654321]):
                found = await HistorySearch(self.path).search(
                    "group_7", query="gem", mode="semantic", author_ids=authors, exclude_message_ids=[2],
                )
                self.assertEqual([item["source_ids"] for item in found["items"]], [["h:0:messages:3"]])
                self.assertIn("stale_vectors_skipped", found["warnings"])
                self.assertEqual(found["metrics"]["candidate_counts"]["vector"], 2 if authors else 3)

    async def test_interrupted_knn_keeps_only_verified_rows_and_does_not_offer_pagination(self):
        self.seed()
        self.worker._prepare_vectors()
        rows = self.worker._pending_vectors()
        self.worker._commit_vectors(rows, [VECTOR] * len(rows))
        search = HistorySearch(self.path)
        connect = search._connect

        @contextmanager
        def interrupted(**kwargs):
            with connect(**kwargs) as db:
                if not kwargs.get("vectors"):
                    yield db
                    return

                def fetch(sql, args):
                    cursor = db.execute(sql, args)
                    yield next(cursor)
                    yield next(cursor)
                    raise sqlite3.OperationalError("interrupted")

                wrapper = Mock(wraps=db)
                wrapper.execute.side_effect = lambda sql, args=(): (
                    fetch(sql, args) if "v.embedding MATCH" in sql else db.execute(sql, args)
                )
                yield wrapper

        with patch.object(search, "_connect", side_effect=interrupted), patch(
            "src.plugins.llm_chat.retrieval.embed", AsyncMock(return_value=[VECTOR])
        ):
            found = await search.search("group_7", query="gem", mode="semantic", limit=1)
        self.assertEqual(found["status"], "partial")
        self.assertEqual(found["effective_mode"], "semantic")
        self.assertEqual(len(found["items"]), 1)
        self.assertEqual(found["metrics"]["candidate_counts"]["vector"], 2)
        self.assertIn("vector_partial_query_budget_exhausted", found["warnings"])
        self.assertIsNone(found["next_cursor"])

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

    async def test_derived_hits_keep_their_body_and_do_not_consume_the_last_correction(self):
        sid = "group_7"
        first = "2026-10-01T10:00:00"
        correction = "Correction: quartz replaces jade"
        summary = "quartz quartz quartz"
        with index.connect(self.path) as db:
            db.executemany("""INSERT INTO messages_detail(session_id,role,sender_id,content,timestamp)
                VALUES ('group_7','user',42,?,?)""",
                [("earlier discussion", first)] * 49 + [(correction, "2026-10-01T11:00:00")])
            meta = {"source_ids": list(range(1, 51)), "event_start": first, "event_end": "2026-10-01T11:00:00",
                    "source_hashes": {"50": index.digest(correction)}, "provenance": "derived"}
            db.execute("INSERT INTO summaries(session_id,content,created_at,provenance_json) VALUES(?,?,?,?)",
                       (sid, summary, first, index.encode(meta)))
            db.execute("""INSERT INTO important_info(session_id,user_id,info_type,content,created_at,provenance_json)
                VALUES(?,42,'user_preference','quartz preference',?,?)""",
                (sid, first, index.encode(dict(meta, source_ids=[50]))))
        while self.worker._project_one():
            pass
        search = HistorySearch(self.path)
        opts = {"query": "quartz", "mode": "keyword", "since": first}
        for channels in ({"fts"}, {"original"}, {"fts", "original"}):
            search.lexical_sources = channels
            found = await search.search(sid, **opts, exclude_message_ids=[999])
            self.assertEqual(len(found["items"]), 3, found)
            hits = {item["kind"]: item for item in found["items"]}
            for kind, text, size in (("summaries", summary, 50), ("important_info", "quartz preference", 1)):
                hit = hits[kind]
                self.assertEqual(hit["excerpt"], text)
                self.assertEqual(hit["source_ids"], [f"h:0:{kind}:1"])
                self.assertEqual(len(hit["supporting_source_ids"]), size)
                self.assertEqual(hit["supporting_source_ids"][-1], "h:0:messages:50")
                opened = await search.read(sid, ids=[hit["id"], hits["messages"]["id"]])
                self.assertEqual([row["content"] for row in opened["items"]], [text, correction])
            hidden = await search.search(sid, **opts, exclude_message_ids=[50])
            self.assertEqual(hidden["status"], "empty", hidden)
            earlier = await search.search(sid, **opts, sources=["summaries"], until="2026-10-01T10:15:00")
            self.assertEqual(earlier["status"], "empty", earlier)
        with index.connect(self.path) as db:
            db.execute("UPDATE messages_detail SET content='revoked' WHERE id=50")
        invalid = await search.search(sid, **opts)
        self.assertEqual(invalid["items"], [])

    async def test_author_preselection_preserves_scoped_fts_and_vector_hits(self):
        with index.connect(self.path) as db:
            db.executemany("""INSERT INTO messages_detail(session_id,role,sender_id,name,content,timestamp)
                VALUES (?,'user',?,'Finch',?,?)""", [
                (f"group_{group}", author, f"quartz {i}", f"2026-10-01T{hour:02d}:00:00")
                for i, (group, author, hour) in enumerate([
                    (7, 42, 8), (7, 42, 9), (7, 55, 9), (7, 43, 10), (7, 42, 11), (8, 42, 9),
                ])
            ])
        self.worker._prepare_vectors()
        while self.worker._project_one():
            pass
        rows = self.worker._pending_vectors()
        self.worker._commit_vectors(rows, [VECTOR] * len(rows))
        search = HistorySearch(self.path)
        search.lexical_sources = {"fts"}
        with patch("src.plugins.llm_chat.retrieval.embed", AsyncMock(return_value=[VECTOR])):
            for authors, expected in [([42, "43"], [2, 4]), ([42], [2]), ([999], [])]:
                opts = {"query": "quartz", "author_ids": authors, "since": "2026-10-01T09:00:00",
                        "sender_names": ["Finch"], "exclude_message_ids": [5]}
                found = await search.search("group_7", **opts)
                with patch.object(search, "_message_candidates", return_value=("", [])):
                    reference = await search.search("group_7", **opts)
                self.assertEqual(found["items"], reference["items"])
                self.assertEqual(found["warnings"], [], found)
                for key in ("fts", "vector"):
                    self.assertEqual(found["metrics"]["candidate_counts"][key], len(expected))
                self.assertCountEqual([ref for item in found["items"] for ref in item["source_ids"]],
                                      [f"h:0:messages:{mid}" for mid in expected])

    async def test_recent_message_shortlist_matches_full_scan_without_dropping_boundary_hits(self):
        self.seed()
        self.worker._prepare_vectors()
        rows = self.worker._pending_vectors()
        self.worker._commit_vectors(rows, [VECTOR] * len(rows))
        search = HistorySearch(self.path)
        search.lexical_sources = {"fts"}
        with patch("src.plugins.llm_chat.retrieval.embed", AsyncMock(return_value=[VECTOR])):
            for scope in ({"roles": ["user"]}, {"sources": ["messages"]}, {"author_ids": [7654321]}):
                opts = dict(query="second", since="2026-10-01T11:00:00", until="2026-10-01T11:00:00", **scope)
                found = await search.search("group_7", **opts)
                with patch.object(search, "_message_candidates", return_value=("", [])):
                    full = await search.search("group_7", **opts)
                self.assertEqual(found["items"], full["items"])
                self.assertEqual(found["items"][0]["source_ids"], ["h:0:messages:2"])
                for key in ("fts", "vector"):
                    self.assertEqual(found["metrics"]["candidate_counts"][key], 1)
                with index.connect(self.path) as db:
                    prefix, params = search._message_candidates(db, "group_7", 0, found["effective_filters"])
                    candidates = list(db.execute(f"SELECT source_id FROM memory_items m WHERE {prefix} 1", params))
                self.assertEqual(len(candidates), 1)

    async def test_mixed_time_shortlist_keeps_straddling_windows_and_unlinked_derived_items(self):
        before, at, after = (f"2026-10-01T10:0{minute}:00" for minute in range(3))
        with index.connect(self.path) as db:
            db.executemany("""INSERT INTO messages_detail(session_id,role,content,timestamp)
                VALUES (?,'user','quartz',?)""",
                [("group_7", before), ("group_7", at), ("group_7", after), ("group_8", at)])
            db.executemany("""INSERT INTO summaries(session_id,content,created_at,provenance_json)
                VALUES ('group_7','quartz summary',?,?)""",
                [(end, index.encode({"event_start": at, "event_end": end})) for end in (at, after)])
            db.execute("""INSERT INTO important_info(session_id,user_id,info_type,content,created_at,provenance_json)
                VALUES ('group_7',42,'user_preference','quartz fact',?,?)""",
                (at, index.encode({"event_start": at})))
        self.worker._prepare_vectors()
        while self.worker._project_one():
            pass
        rows = self.worker._pending_vectors()
        self.worker._commit_vectors(rows, [VECTOR] * len(rows))
        search = HistorySearch(self.path)
        search.lexical_sources = {"fts"}
        with patch("src.plugins.llm_chat.retrieval.embed", AsyncMock(return_value=[VECTOR])):
            recent = await search.search("group_7", query="quartz", since=at, limit=5)
            self.assertEqual(recent["metrics"]["candidate_counts"], {"fts": 4, "vector": 4})
            opts = {"query": "quartz", "since": at, "until": at}
            found = await search.search("group_7", **opts)
            with patch.object(search, "_message_candidates", return_value=("", [])):
                reference = await search.search("group_7", **opts)
            self.assertEqual(found["items"], reference["items"])
            self.assertEqual(found["metrics"]["candidate_counts"], {"fts": 3, "vector": 3})
            self.assertCountEqual([item["source_ids"][0] for item in found["items"]],
                                  ["h:0:messages:2", "h:0:summaries:1", "h:0:important_info:1"])
            filtered = await search.search("group_7", **opts, exclude_message_ids=[2], subject_ids=[42])
            self.assertEqual([item["source_ids"] for item in filtered["items"]], [["h:0:important_info:1"]])
        with index.connect(self.path) as db:
            prefix, args = search._message_candidates(db, "group_7", 0, found["effective_filters"])
            query = f"SELECT m.id FROM memory_items m NOT INDEXED WHERE {prefix} 1"
            plan = " ".join(row[3] for row in db.execute("EXPLAIN QUERY PLAN " + query, args))
            self.assertIn("idx_md_session_ts", plan)
            self.assertIn("idx_memory_items_scope", plan)

    async def test_wide_time_range_switches_plans_without_capping_candidates(self):
        self.seed()
        search = HistorySearch(self.path)
        search.lexical_sources = {"fts"}
        with patch("src.plugins.llm_chat.retrieval._TIME_SHORTLIST_ROWS", 1):
            found = await search.search("group_7", query="second third", mode="keyword", since="2026-10-01")
            self.assertEqual(found["metrics"]["candidate_counts"]["fts"], 2)
            with index.connect(self.path) as db:
                self.assertEqual(search._message_candidates(db, "group_7", 0, found["effective_filters"]), ("", []))

    async def test_fts_deadline_leaves_time_for_original_scan(self):
        self.seed()
        search = HistorySearch(self.path)
        found = await search.search("group_7", query="second", mode="keyword", author_ids=[7654321])
        metrics, warnings = {"candidate_counts": {}}, []
        with index.connect(self.path) as db, patch("src.plugins.llm_chat.retrieval.time") as clock:
            db.execute("SELECT 1 FROM memory_fts LIMIT 1").fetchone()
            # Run SQLite's actual interrupt callback on every VM step, already
            # inside the last second of the keyword budget.
            clock.monotonic.return_value = 6.5
            connection = Mock(wraps=db)
            connection.set_progress_handler.side_effect = lambda handler, _: db.set_progress_handler(handler, 1)
            channels = search._lexical(connection, "group_7", 0, "second", "keyword", found["effective_filters"],
                                       metrics, warnings, limit=8, deadline=7)
        self.assertEqual(warnings, ["fts_query_budget_exhausted"])
        self.assertEqual(channels[0][0]["id"], "h:0:messages:2")
        self.assertIn("original_important_info", metrics["candidate_counts"])

    async def test_vector_delete_queue_is_atomic_and_survives_restart_and_version_changes(self):
        self.seed()
        self.worker._prepare_vectors()
        rows = self.worker._pending_vectors()
        self.worker._commit_vectors(rows, [VECTOR] * len(rows))
        table = f"memory_vec_{self.worker.version}"
        previous = "memory_vec_aaaaaaaaaaaaaaaa"
        with index.connect(self.path, vectors=True) as db:
            db.execute(f"""CREATE VIRTUAL TABLE {previous} USING vec0(
                item_id INTEGER PRIMARY KEY, embedding float[512], session_id TEXT PARTITION KEY)""")
            db.execute(f"INSERT INTO {previous}(item_id,embedding,session_id) VALUES(1,?,'group_7')", (VECTOR,))
            db.execute("DELETE FROM messages_detail WHERE id=1")
        self.assertTrue(self.worker._project_one())
        self.worker._purge()  # extension unavailable
        with index.connect(self.path) as db:
            self.assertEqual([r[0] for r in db.execute("SELECT item_id FROM memory_vector_deletes")], [1])
            self.assertFalse(db.execute("SELECT 1 FROM kv_meta WHERE key LIKE 'memory_purge:%'").fetchone())
            db.execute("""CREATE TRIGGER break_delete BEFORE DELETE ON memory_vector_deletes
                BEGIN SELECT RAISE(ABORT,'interrupted purge'); END""")
        self.worker.vector_available = True
        with self.assertRaisesRegex(sqlite3.IntegrityError, "interrupted purge"):
            self.worker._purge()
        with index.connect(self.path, vectors=True) as db:
            db.execute("DROP TRIGGER break_delete")
            for name in (table, previous):
                self.assertTrue(db.execute(f"SELECT 1 FROM {name} WHERE item_id=1").fetchone())
            # A still-live ID cannot be removed even if the queue contains it.
            db.execute("INSERT INTO memory_vector_deletes VALUES(2)")
        await self.restart()
        self.worker.vector_available = True
        self.worker._purge()
        with index.connect(self.path, vectors=True) as db:
            self.assertFalse(db.execute("SELECT 1 FROM memory_vector_deletes").fetchone())
            self.assertFalse(db.execute(f"SELECT 1 FROM {previous}").fetchone())
            self.assertCountEqual([r[0] for r in db.execute(f"SELECT item_id FROM {table}")], [2, 3])
            db.execute(f"""INSERT INTO {table}(item_id,embedding,session_id,content_hash)
                VALUES(999,?,'group_7','legacy orphan')""", (VECTOR,))
            db.execute("INSERT INTO kv_meta VALUES('memory_purge:group_7','pending')")
        self.worker._purge()
        with index.connect(self.path, vectors=True) as db:
            self.assertCountEqual([r[0] for r in db.execute(f"SELECT item_id FROM {table}")], [2, 3])
            self.assertEqual(db.execute("SELECT value FROM kv_meta WHERE key='memory_purge:group_7'").fetchone()[0],
                             "complete")
