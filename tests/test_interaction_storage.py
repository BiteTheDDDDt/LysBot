import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import aiosqlite
import nonebot

nonebot.init()

from src.plugins.llm_chat.memory import MemoryManager
from src.plugins.llm_chat.memory_schema import initialize_schema


class InteractionStorageTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.manager = object.__new__(MemoryManager)
        self.manager._init()
        self.manager._db_path = Path(self.temp.name) / "history.db"

    async def asyncTearDown(self):
        await self.manager.close()
        self.temp.cleanup()

    async def interactions(self):
        db = await self.manager._get_db()
        rows = await db.execute_fetchall("SELECT interaction_json FROM messages_detail ORDER BY id")
        return [json.loads(raw) if raw else None for (raw,) in rows]

    async def test_migration_keeps_legacy_interaction_unknown(self):
        async with aiosqlite.connect(self.manager._db_path) as db:
            await db.execute("""CREATE TABLE messages_detail (
                id INTEGER PRIMARY KEY, session_id TEXT, role TEXT, name TEXT,
                content TEXT, is_thinking INTEGER DEFAULT 0, timestamp TEXT)""")
            await db.execute("INSERT INTO messages_detail(session_id,role,content) VALUES('group_71','user','旧消息')")
            await db.commit()
            await initialize_schema(db)
            await initialize_schema(db)
        self.assertEqual(await self.interactions(), [None])

    async def test_native_metadata_and_decision_stay_out_of_prompts_and_indexes(self):
        native = {"message_id": -12, "mentioned_user_ids": [98], "directed_to_bot": True}
        msg = await self.manager.add_message(1, "user", "在吗", 71, interaction=native)
        db = await self.manager._get_db()
        await db.execute("DELETE FROM memory_index_jobs")
        await db.commit()
        keys = "SELECT key,value FROM kv_meta WHERE key LIKE 'memory_%' ORDER BY key"
        revisions = await db.execute_fetchall(keys)
        decision = {"mode": "direct", "action": "reply", "delivery": "meme", "reason": "打招呼"}
        await self.manager.record_decision("group_71", [msg.source_id], decision)
        self.assertEqual(await self.interactions(), [{**native, "decision": decision}])
        self.assertEqual(await db.execute_fetchall(keys), revisions)
        self.assertEqual(await db.execute_fetchall("SELECT id FROM memory_index_jobs"), [])
        [(cached,)] = await db.execute_fetchall("SELECT messages FROM sessions WHERE session_id='group_71'")
        self.assertNotIn("mentioned_user_ids", cached)
        self.assertNotIn("decision", cached)
        self.assertEqual(json.loads(cached)[0]["content"], "在吗")

        await self.manager.enrich_message(1, msg, "引用补全 在吗", 71, interaction={
            "quoted_message_id": 123, "quoted_user_id": 98, "decision": None,
        })
        self.assertEqual(await self.interactions(), [
            {**native, "quoted_message_id": 123, "quoted_user_id": 98, "decision": decision},
        ])
        self.assertNotEqual(await db.execute_fetchall(keys), revisions)

    async def test_batch_scope_and_late_proactive_check(self):
        user = await self.manager.add_message(1, "user", "一", 71)
        other = await self.manager.add_message(1, "user", "二", 72)
        reply = await self.manager.add_message(1, "assistant", "三", 71)
        nearby = await self.manager.add_message(2, "user", "四", 71)
        ids = [user.source_id, other.source_id, reply.source_id, nearby.source_id, None]
        direct = {"mode": "direct", "delivery": "sent"}
        proactive = {"mode": "proactive", "action": "silent"}
        await self.manager.record_decision("group_71", ids, proactive)
        await self.manager.record_decision("group_71", [user.source_id], direct)
        await self.manager.record_decision("group_71", ids, proactive)
        self.assertEqual(await self.interactions(), [
            {"decision": direct}, None, None, {"decision": proactive},
        ])

    async def test_pending_retry_and_nonfatal_decision_write_failure(self):
        native = {"message_id": 123}
        db = await self.manager._get_db()
        with patch.object(self.manager, "_save_session", AsyncMock(
            side_effect=aiosqlite.OperationalError("database is locked"),
        )):
            msg = await self.manager.add_message(1, "user", "一", 71, interaction=native)
        await self.manager._save_session("group_71")
        await db.execute("""CREATE TRIGGER fail_receipt BEFORE UPDATE OF interaction_json ON messages_detail
            BEGIN SELECT RAISE(FAIL,'fixture'); END""")
        await db.commit()
        await self.manager.record_decision("group_71", [msg.source_id], {"mode": "direct"})
        self.assertFalse(db.in_transaction)
        await self.manager.add_message(1, "assistant", "二", 71)
        self.assertEqual(await self.interactions(), [native, None])

    async def test_late_receipt_does_not_reopen_database_after_shutdown(self):
        msg = await self.manager.add_message(1, "user", "一", 71)
        await self.manager.close()
        await self.manager.record_decision("group_71", [msg.source_id], {"mode": "direct"})
        self.assertIsNone(self.manager._db)
