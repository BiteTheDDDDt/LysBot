import asyncio
import json
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, patch

import aiosqlite
import nonebot

nonebot.init()

from src.plugins.llm_chat import briefing, conversation
from src.plugins.llm_chat.memory import MemoryManager
from src.plugins.llm_chat.memory_schema import initialize_schema


class MemoryRepositoryTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.manager = object.__new__(MemoryManager)
        self.manager._init()
        self.manager._db_path = Path(self.temp.name) / "history.db"
        conversation.start()

    async def asyncTearDown(self):
        await self.manager.close()
        self.temp.cleanup()

    async def test_session_id_index_supports_ordered_blocks_and_source_navigation(self):
        db = await self.manager._get_db()
        for query, params in (
            ("SELECT * FROM messages_detail WHERE session_id=? AND id>=? AND id<? "
             "AND COALESCE(is_thinking,0)=0 ORDER BY id", ("group_71", 128, 256)),
            ("SELECT id FROM messages_detail WHERE session_id=? AND id<? "
             "AND COALESCE(is_thinking,0)=0 ORDER BY id DESC LIMIT 3", ("group_71", 128)),
            ("SELECT MAX(id) FROM messages_detail WHERE session_id=?", ("group_71",)),
        ):
            rows = await db.execute_fetchall("EXPLAIN QUERY PLAN " + query, params)
            plan = " ".join(row[3] for row in rows)
            self.assertIn("idx_md_session ", plan)
            self.assertNotIn("TEMP B-TREE", plan)

    async def test_request_ids_keep_earlier_and_later_repeats_separate(self):
        from src.plugins.llm_chat import tools
        from src.plugins.llm_chat.agent_runner import AgentRunner
        from src.plugins.llm_chat.models import Message
        from src.plugins.llm_chat.retrieval import HistorySearch

        self.addCleanup(tools.clear_poke_context)
        old, current, later = [
            await self.manager.add_message(0, "user", "又来", 71, sender_id=user)
            for user in (42, 42, 84)
        ]
        reply = await self.manager.add_message(0, "assistant", "又来", 71)
        tools.set_poke_context(71, 42, history_request_ids=(current.source_id, reply.source_id, current.source_id))
        run = AgentRunner("group_71")
        run.memory_path = self.manager._db_path
        await run.start([Message("user", "又来")])
        await run.finish("complete")
        self.assertEqual(run.request_source_ids, [current.source_id])
        found = await HistorySearch(run.memory_path).search(
            run.session_id, mode="timeline", sources=["messages"], roles=["user"], exclude_message_ids=run.request_source_ids,
        )
        self.assertEqual([row["id"] for row in found["items"]],
                         [f"h:0:messages:{m.source_id}" for m in (later, old)])

        db = await self.manager._get_db()
        await db.execute("DELETE FROM messages_detail WHERE id=?", (current.source_id,))
        await db.commit()
        await self.manager.add_message(0, "user", "又来", 71, sender_id=42)
        fresh = AgentRunner("group_71")
        fresh.memory_path = self.manager._db_path
        await fresh.start([Message("user", "又来")])
        await fresh.finish("complete")
        self.assertEqual(fresh.request_source_ids, [])

    async def test_repositories_follow_connection_reopening(self):
        # Construction must not open SQLite or start another connection owner.
        self.assertIsNone(self.manager._db)
        when = datetime(2026, 1, 2, 12)
        await self.manager.save_published_briefing(
            71, {"topics": ["fixture"]}, sent_as="image", published_at=when,
        )
        db = await self.manager._get_db()
        await db.execute(
            "INSERT INTO messages_detail(session_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
            ("group_71", "user", "fixture", when.isoformat()),
        )
        await db.commit()
        await self.manager.close()
        # Repositories must resolve the current connection, not retain the closed one.
        result = await self.manager.recall_memory(session_id="group_71", query="fixture", sources=["messages"])
        self.assertEqual([hit["content"] for hit in result["hits"]], ["fixture"])
        self.assertIsNot(await self.manager._get_db(), db)
        card = await self.manager.get_latest_published_briefing(71, published_after=datetime(2026, 1, 1))
        self.assertEqual(card["card_data"], {"topics": ["fixture"]})

    async def test_query_context_and_digest_reads_remain_group_scoped(self):
        db = await self.manager._get_db()
        await db.executemany(
            "INSERT INTO messages_detail(session_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
            [("group_71", "user", "before", "2026-01-02T11:00:00"),
             ("group_72", "user", "private fixture", "2026-01-02T11:30:00"),
             ("group_71", "user", "fixture", "2026-01-02T12:00:00"),
             ("group_72", "user", "private after", "2026-01-02T12:30:00"),
             ("group_71", "user", "after", "2026-01-02T13:00:00")],
        )
        await db.commit()
        recalled = await self.manager.recall_memory(
            session_id="group_71", query="fixture", sources=["messages"],
            context_before=2, context_after=2,
        )
        self.assertEqual(recalled["count"], 1)
        self.assertEqual([row["content"] for row in recalled["hits"][0]["context"]], ["before", "after"])
        messages, count = await self.manager.get_digest_messages(
            "group_71", datetime(2026, 1, 2), datetime(2026, 1, 3),
        )
        self.assertEqual(count, 3)
        self.assertEqual([message.content for message in messages], ["before", "fixture", "after"])

    async def test_briefing_activity_preserves_zero_days_and_group_scope(self):
        db = await self.manager._get_db()
        def row(ts, sender, *, group="group_71", role="user"):
            return group, role, sender, "fixture", f"2026-11-{ts}"

        await db.executemany(
            "INSERT INTO messages_detail(session_id,role,sender_id,content,timestamp) VALUES(?,?,?,?,?)",
            [row("09T23:59:59", 12), row("10T00:00:00", 12), row("10T12:00:00", 10),
             row("10T13:00:00", 10), row("10T15:00:00", 10, role="assistant"),
             row("10T16:00:00", 99, group="group_72"), row("16T23:59:59", 12),
             row("17T00:00:00", 12), row("17T23:30:00", 12)],
        )
        await db.commit()
        days = await self.manager.briefing_activity("group_71", datetime(2026, 11, 17))
        self.assertEqual(len(days), 7)
        self.assertEqual(days[0], {"date": "2026-11-10", "total": 3, "leader_id": 10, "leader_count": 2})
        self.assertEqual(days[1], {"date": "2026-11-11", "total": 0, "leader_id": None, "leader_count": 0})
        self.assertEqual(days[-1], {"date": "2026-11-16", "total": 1, "leader_id": 12, "leader_count": 1})
        evening = await self.manager.briefing_activity("group_71", datetime(2026, 11, 17, 23, 30))
        self.assertEqual(evening[0]["date"], "2026-11-11")
        self.assertEqual(evening[-1], {"date": "2026-11-17", "total": 1, "leader_id": 12, "leader_count": 1})

    async def test_digest_budgets_whole_visible_rows_and_validates_only_those_sources(self):
        db = await self.manager._get_db()
        start = datetime(2026, 12, 17, 23, 30)
        name = "很长的群昵称" * 9
        await db.executemany(
            "INSERT INTO messages_detail(session_id,role,name,sender_id,content,timestamp) "
            "VALUES('group_71','user',?,123456789,?,?)",
            [(name, f"【群员-{name}】 今天的天气还不错", (start + timedelta(hours=h, minutes=m)).isoformat())
             for h in range(6, 24) for m in range(44)],
        )
        await db.commit()
        with patch.object(briefing.config, "briefing_context_max_chars", 40000):
            sampled, count = await self.manager.get_digest_messages("group_71", start, start + timedelta(days=1))
        self.assertEqual(count, 792)
        rendered = "\n".join(map(briefing.digest_line, sampled))
        self.assertLessEqual(len(rendered), 40000)
        self.assertGreater(len(rendered), 39500)
        self.assertEqual({(datetime.fromisoformat(m.timestamp) - start) // timedelta(hours=1) for m in sampled},
                         set(range(6, 24)))
        ids = [m.source_id for m in sampled]
        self.assertEqual(ids, sorted(ids))
        self.assertEqual(rendered.count(name), 2 * len(ids))
        self.assertTrue(all(m.content.endswith("还不错") for m in sampled))
        missing_id = next(i for i in range(1, count + 1) if i not in ids)
        payload = json.dumps({"topics": ["天气"], "active_members": [
            {"user_id": 123456789, "source_ids": [missing_id], "personality_tag": "晴天", "comment": "不在输入里"},
            {"user_id": 123456789, "source_ids": [ids[-1]], "personality_tag": "晴天", "comment": "晚上说天气"},
        ]})
        members = briefing.parse_briefing_payload(payload, source_messages=sampled)["active_members"]
        self.assertEqual([m["source_ids"] for m in members], [[ids[-1]]])

    async def test_digest_covers_each_quarter_in_busy_hours_and_keeps_adjacent_replies(self):
        db = await self.manager._get_db()
        start = datetime(2026, 12, 19, 23, 30)
        end = start + timedelta(hours=2)
        await db.executemany(
            "INSERT INTO messages_detail(session_id,role,sender_id,content,timestamp) "
            "VALUES('group_71','user',?,?,?)",
            [(101 + i % 2, "同一段对话" * 20, (start + timedelta(seconds=30*i)).isoformat()) for i in range(240)],
        )
        await db.commit()
        with patch.object(briefing.config, "briefing_context_max_chars", 7500):
            sample, count = await self.manager.get_digest_messages("group_71", start, end, minimum_users=200)
            again, _ = await self.manager.get_digest_messages("group_71", start, end)
            self.assertEqual(await self.manager.get_digest_messages("group_71", start, end, minimum_users=241),
                             ([], 240))
        self.assertEqual(count, 240)
        self.assertEqual(sample, again)
        ids = {msg.source_id for msg in sample}
        for slot in range(8):
            selected = ids.intersection(range(1 + 30 * slot, 31 + 30 * slot))
            self.assertTrue(any(i + 1 in selected for i in selected))
        self.assertLessEqual(len("\n".join(map(briefing.digest_line, sample))), 7500)

    async def test_digest_reserves_captions_and_never_attributes_observations_or_placeholders(self):
        db = await self.manager._get_db()
        start = datetime(2026, 12, 18)
        images = "[甲] " + "\n".join(
            f"图片{n}（自动识别，仅作背景）: [图片引用:img_{n}] " + "说明" * 145 for n in range(1, 5)
        )
        cases = [
            (images + "\n\n用户消息: [仅分享图片，未提出问题]", None, ""),
            (images + "\n\n用户消息: 我周末才去", True, "我周末才去"),
            ("【群员-甲】 [合并转发]\n" + "原文" * 800 + "\n\n[当前消息]\n我看法不同", True, "我看法不同"),
            ("【群员-甲】 [图片下载失败]", None, ""),
            ("【群员-甲】 [未附文字]", None, ""),
            ("【群员-甲】 [收到图片，等待识别]", None, ""),
            ("【群员-甲】 其他自动生成的背景", False, ""),
        ]
        await db.executemany(
            "INSERT INTO messages_detail(session_id,role,name,sender_id,content,timestamp,interaction_json) "
            "VALUES('group_71','user','甲',101,?,?,?)",
            [(content, start.isoformat(), json.dumps({"has_authored_text": flag}) if flag is not None else None)
             for content, flag, _ in cases],
        )
        await db.commit()
        messages, _ = await self.manager.get_digest_messages("group_71", start, start + timedelta(days=1))
        self.assertEqual([briefing._member_own_text(msg) for msg in messages], [case[2] for case in cases])
        for msg, (_, _, text) in zip(messages, cases, strict=True):
            self.assertLessEqual(len(msg.content), 1200)
            self.assertIn(text, briefing.digest_line(msg))
            members = briefing._parse_members(
                [{"user_id": 101, "personality_tag": "体验派", "comment": "自己走一趟", "source_ids": [msg.source_id]}],
                messages,
            )
            self.assertEqual(bool(members), bool(text))

    async def test_migration_resumes_verified_prefix_once_even_with_old_completion_marker(self):
        db = await self.manager._get_db()
        await db.execute("DELETE FROM kv_meta WHERE key LIKE 'messages_detail_%'")
        old = [{"role": "user", "content": str(i // 2)} for i in range(201)]
        await db.execute("INSERT INTO sessions(session_id,messages) VALUES('group_7',?)", (json.dumps(old),))
        await db.commit()
        with patch("asyncio.sleep", AsyncMock(side_effect=asyncio.CancelledError())), self.assertRaises(asyncio.CancelledError):
            await self.manager._migrate_messages_detail_once()
        query = "SELECT content FROM messages_detail ORDER BY id"
        self.assertEqual(len(await db.execute_fetchall(query)), 200)
        await db.execute("INSERT INTO kv_meta VALUES('messages_detail_migrated_v1','1')")
        await db.commit()
        await self.manager._migrate_messages_detail_once()
        await self.manager._migrate_messages_detail_once()
        self.assertEqual(await db.execute_fetchall(query), [(m["content"],) for m in old])

    async def test_migration_does_not_guess_when_existing_details_are_not_a_prefix(self):
        db = await self.manager._get_db()
        await db.execute("DELETE FROM kv_meta WHERE key LIKE 'messages_detail_%'")
        old = [{"role": "user", "content": "甲"}, {"role": "user", "content": "乙"}]
        await db.execute("INSERT INTO sessions(session_id,messages) VALUES('group_7',?)", (json.dumps(old),))
        await db.execute("INSERT INTO messages_detail(session_id,role,content,timestamp) VALUES('group_7','user','乙','t')")
        await db.commit()
        await self.manager._migrate_messages_detail_once()
        self.assertEqual(await db.execute_fetchall("SELECT content FROM messages_detail"), [("乙",)])
        self.assertFalse(await db.execute_fetchall("SELECT key FROM kv_meta WHERE key LIKE 'messages_detail_%'"))

    async def test_schema_migrates_legacy_rows_and_is_repeatable(self):
        async with aiosqlite.connect(self.manager._db_path) as db:
            await db.execute("""CREATE TABLE messages_detail (
                id INTEGER PRIMARY KEY, session_id TEXT, role TEXT, name TEXT,
                content TEXT, is_thinking INTEGER DEFAULT 0, timestamp TEXT)""")
            await db.execute(
                "INSERT INTO messages_detail(id,session_id,role,content,timestamp) VALUES (1,?,?,?,?)",
                ("group_71", "user", "retained", "2026-01-02T12:00:00"),
            )
            await db.commit()
            await initialize_schema(db)
            await initialize_schema(db)
            async with db.execute("SELECT content,sender_id,model_spec FROM messages_detail WHERE id=1") as cursor:
                self.assertEqual(await cursor.fetchone(), ("retained", None, None))


if __name__ == "__main__":
    unittest.main()
