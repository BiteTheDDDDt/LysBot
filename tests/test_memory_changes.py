import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import nonebot
from memory_fixtures import queued_fact_job

nonebot.init()

from src.plugins.llm_chat.memory import MemoryManager, config, model_manager
from src.plugins.llm_chat.memory_changes import change, inspect
from src.plugins.llm_chat.memory_index import connect, MemoryIndex
from src.plugins.llm_chat.history_sql import query_history_sql
from src.plugins.llm_chat.retrieval import HistorySearch
from src.plugins.llm_chat.agent_runner import AgentRunner, current_run
from src.plugins.llm_chat.models import Message
from src.plugins.llm_chat.memory_trace import attach_refs
from src.plugins.llm_chat.working_context import restore_context
from src.plugins.llm_chat import tools


class MemoryCommandTests(unittest.TestCase):
    def test_no_chat_command_for_clearing_session_memory(self):
        from nonebot.rule import TrieRule

        self.assertIn("/memory", TrieRule.prefix)
        for command in ("/clear", "/清空", "/清除记忆"):
            self.assertNotIn(command, TrieRule.prefix)


class MemoryChangesTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        MemoryManager._instance = None
        self.manager = MemoryManager()
        self.manager._closing = True
        self.path = self.manager._db_path = Path(self.tmp.name) / "memory.db"
        db = await self.manager._get_db()
        await db.executemany(
            "INSERT INTO messages_detail(session_id,role,sender_id,content,timestamp) VALUES(?,?,?,?,'2026-10-17T12:00:00')",
            [("group_7", "user", 101, "他说喜欢咖啡"), ("group_7", "user", 202, "大家好")],
        )
        await db.execute(
            "INSERT INTO important_info(session_id,user_id,info_type,content,provenance_json,created_at) VALUES(?,?,?,?,?,'2026-10-17T12:00:00')",
            (
                "group_7",
                101,
                "user_preference",
                "喜欢咖啡",
                json.dumps({"source_ids": [1], "assertion": "asserted", "provenance": "derived"}),
            ),
        )
        await db.execute(
            "INSERT INTO summaries(session_id,content,created_at) VALUES('group_7','甲喜欢咖啡','2026-10-17T12:00:00')"
        )
        await db.commit()

    async def asyncTearDown(self):
        await self.manager.close()
        MemoryManager._instance = None
        tools.clear_poke_context()
        self.tmp.cleanup()

    def preview(self, **kwargs):
        return change(
            self.path, "group_7", 101, action="preview", ref="h:0:important_info:1", reason="原来是转述", **kwargs
        )

    def apply(self, preview):
        return change(
            self.path,
            "group_7",
            101,
            action="apply",
            operation_id=preview["operation_id"],
            confirmation=preview["confirm_text"],
        )

    async def test_attribution_preview_apply_and_undo_preserve_original(self):
        preview = self.preview(owner_id=202)
        def facts(user_id):
            return inspect(self.path, "group_7", owner_id=user_id)["memories"]

        self.assertEqual(facts(101)[0]["content"], "喜欢咖啡")
        self.assertEqual(json.loads(preview["after"]["provenance_json"])["assertion"], "reported")
        applied = self.apply(preview)
        self.assertEqual(facts(101), [])
        self.assertEqual(facts(202)[0]["provenance"]["assertion"], "reported")
        stale = await query_history_sql(self.path, "group_7", "SELECT * FROM summaries")
        self.assertEqual(stale["rows"], [])
        sql = await query_history_sql(self.path, "group_7", "SELECT user_id,content FROM facts")
        self.assertEqual(sql["rows"], [["202", "喜欢咖啡"]])
        with connect(self.path) as db:
            self.assertEqual(
                tuple(db.execute("SELECT sender_id,content FROM messages_detail WHERE id=1").fetchone()),
                (101, "他说喜欢咖啡"),
            )
        undone = change(
            self.path,
            "group_7",
            101,
            action="undo",
            operation_id=preview["operation_id"],
            confirmation=applied["undo_text"],
        )
        self.assertEqual(undone["status"], "undone")
        self.assertEqual(facts(101)[0]["content"], "喜欢咖啡")
        self.assertEqual(facts(202), [])
        self.assertEqual(self.apply_error(preview), "operation_state_conflict")

    def apply_error(self, preview):
        try:
            self.apply(preview)
        except ValueError as error:
            return str(error)
        self.fail("expected conflict")

    async def test_confirmation_scope_permissions_and_conflicting_undo(self):
        p = self.preview(content="喜欢茶")
        with self.assertRaisesRegex(ValueError, "user_must_send"):
            change(self.path, "group_7", 101, action="apply", operation_id=p["operation_id"], confirmation="确认")
        with self.assertRaises(ValueError):
            change(
                self.path,
                "group_8",
                101,
                action="apply",
                operation_id=p["operation_id"],
                confirmation=p["confirm_text"],
            )
        with self.assertRaises(ValueError):
            change(self.path, "group_7", 202, action="preview", ref="h:0:important_info:1", content="x", reason="x")
        self.apply(p)
        self.assertTrue(self.apply(p)["already_done"])
        p2 = self.preview(content="喜欢牛奶")
        self.apply(p2)
        with self.assertRaisesRegex(ValueError, "memory_changed"):
            change(
                self.path,
                "group_7",
                101,
                action="undo",
                operation_id=p["operation_id"],
                confirmation="撤销记忆 " + p["operation_id"],
            )

    async def test_withdrawal_hides_all_search_paths_and_stale_projection(self):
        index = MemoryIndex(self.path)
        while await asyncio.to_thread(index._project_one):
            pass
        self.apply(self.preview(assertion="withdrawn"))
        search = HistorySearch(self.path)
        found = await search.search("group_7", query="咖啡", mode="keyword", sources=["important_info", "summaries"])
        self.assertEqual(found["items"], [])
        self.assertNotEqual((await search.read("group_7", ids=["h:0:important_info:1"]))["status"], "ok")
        for table in ("facts", "summaries"):
            self.assertEqual((await query_history_sql(self.path, "group_7", f"SELECT * FROM {table}"))["rows"], [])
        self.assertTrue(inspect(self.path, "group_7", owner_id=101)["memories"])

        legacy = await self.manager.recall_memory(
            session_id="group_7", query="咖啡", sources=["summaries", "important_info"],
        )
        self.assertEqual(legacy["hits"], [])
        new = await self.manager.add_message(101, "user", "我喜欢坐地铁", 7, sender_id=101)
        with patch.object(config, "enable_important_info", True), patch.object(
            model_manager, "chat", AsyncMock(return_value="[]")
        ) as llm:
            await self.manager._extract_important_info("group_7", [new])
        self.assertNotIn("喜欢咖啡", llm.await_args.args[0][0].content)

    async def test_replacement_is_visible_from_either_fact_even_during_index_lag(self):
        sid = "group_7"
        db = await self.manager._get_db()
        new = await self.manager.add_message(101, "user", "我现在只喝茶", 7, sender_id=101)
        for group, owner in [(sid, 101), (sid, 202), ("group_8", 101)]:
            await db.execute(
                "INSERT INTO important_info(session_id,user_id,info_type,content,created_at,provenance_json) "
                "VALUES(?,?,'user_preference','现在只喝茶','2026-12-19',?)",
                (group, owner, json.dumps({"supersedes": [1], "source_ids": [new.source_id] if group == sid else []})),
            )
        await db.commit()
        search, index = HistorySearch(self.path), MemoryIndex(self.path)
        old_id, new_id = "h:0:important_info:1", "h:0:important_info:2"
        for indexed in (False, True):
            if indexed:
                while await asyncio.to_thread(index._project_one):
                    pass
            found = await search.search(sid, query="咖啡", mode="keyword", sources=["important_info"])
            self.assertEqual(len(found["items"]), 1)
            self.assertEqual(found["items"][0]["superseded_by"], [new_id])
            old, replacement = (await search.read(sid, ids=[old_id, new_id]))["items"]
            self.assertEqual(old["superseded_by"], [new_id])
            self.assertEqual(replacement["supersedes"], [old_id])
        await db.execute("UPDATE messages_detail SET is_thinking=1 WHERE id=?", (new.source_id,))
        await db.commit()
        old = (await search.read(sid, ids=[old_id]))["items"][0]
        self.assertNotIn("superseded_by", old)

    async def test_correction_and_undo_keep_only_independent_verified_pending_work(self):
        sid = "group_7"
        db = await self.manager._get_db()
        other = await self.manager.add_message(202, "user", "我在学德语", 7, sender_id=202)
        stale = await self.manager.add_message(202, "user", "等待图片", 7, sender_id=202)
        affected = await self.manager.add_message(101, "user", "我的偏好", 7, sender_id=101)
        for index, batch in enumerate(([other], [stale], [other, affected]), 1):
            await self.manager._insert_important_info_job(db, sid, batch, 0, index, index, "2026-12-19")
        await db.execute("UPDATE important_info_jobs SET attempts=2, next_retry_at='2027-01-01'")
        await db.commit()
        await self.manager.enrich_message(202, stale, "已收到图片", 7)
        applied = self.apply(self.preview(content="喜欢茶"))
        change(self.path, sid, 101, action="undo", operation_id=applied["operation_id"], confirmation=applied["undo_text"])
        rows = await db.execute_fetchall("SELECT job_key,attempts,next_retry_at FROM important_info_jobs")
        self.assertEqual(rows, [("group_7:1-1", 2, "2027-01-01")])

    async def test_trace_survives_checkpoint_and_correction_blocks_old_working_context(self):
        messages = [
            Message("user", "喜欢咖啡 [h:0:important_info:1]", is_reference=True),
            Message("user", "你觉得我喜欢啥", sender_id=101),
        ]
        await attach_refs(self.path, "group_7", messages)
        run = AgentRunner("group_7")
        run.memory_path = self.path
        await run.start(messages)
        run.planning_result = "他喜欢咖啡"
        await run.finish("complete", "咖啡")
        records = inspect(self.path, "group_7", run_id=run.id)
        self.assertEqual(records["injected_memories"][0]["id"], "h:0:important_info:1")
        self.assertTrue(records["injected_memories"][0]["version"])
        self.apply(self.preview(assertion="withdrawn"))
        following = AgentRunner("group_7")
        following.memory_path, following.memory_generation, following.requester_id = self.path, 0, 101
        await restore_context(following)
        self.assertEqual(following.transcript, [])
        from src.plugins.llm_chat.conversation import TurnSuperseded

        with self.assertRaises(TurnSuperseded):
            await run.validate_scope()

    async def test_tool_confirmation_cannot_be_fabricated_by_model(self):
        run = AgentRunner("group_7")
        run.memory_path, run.memory_generation, run.requester_id = self.path, 0, 101
        token = current_run.set(run)
        tools.set_poke_context(7, 101, current_user_text="还没确认")
        try:
            p = json.loads(
                await tools.revise_memory("preview", ref="h:0:important_info:1", content="喜欢茶", reason="本人纠正")
            )
            rejected = json.loads(await tools.revise_memory("apply", operation_id=p["operation_id"]))
            self.assertEqual(rejected["status"], "invalid_arguments")
            tools.set_poke_context(7, 101, current_user_text=p["confirm_text"])
            applied = json.loads(await tools.revise_memory("apply", operation_id=p["operation_id"]))
            self.assertEqual(applied["status"], "applied")
            await run.validate_scope()
        finally:
            current_run.reset(token)

    async def test_correction_discards_inflight_extraction_of_the_old_fact(self):
        job = await queued_fact_job(self.manager, "group_7", [Message(role="user", content="他说喜欢咖啡")])
        self.apply(self.preview(content="喜欢茶"))
        await self.manager._complete_important_info_job(job, [(101, "user_preference", "喜欢咖啡")])
        with connect(self.path) as db:
            self.assertEqual([r[0] for r in db.execute("SELECT content FROM important_info")], ["喜欢茶"])
            self.assertEqual(db.execute("SELECT count(*) FROM important_info_jobs").fetchone()[0], 0)
