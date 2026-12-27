"""A late image description must not cancel a turn that saw the incoming placeholder."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import nonebot

nonebot.init()

from src.plugins.llm_chat import agent_runner, commands, memory, models
from src.plugins.llm_chat.conversation import TurnSuperseded
from src.plugins.llm_chat.memory import MemoryManager
from src.plugins.llm_chat.memory_index import connect, digest
from src.plugins.llm_chat.reply_policy import ReplyPolicy
from src.plugins.llm_chat.retrieval import HistorySearch


class EnrichmentScopeTests(unittest.IsolatedAsyncioTestCase):
    sid = "group_7"

    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "history.db"
        self.store = object.__new__(MemoryManager)
        self.store._init()
        self.store._db_path = self.path
        self.store._closing = True
        self.addAsyncCleanup(self.store.close)
        self.msg = await self.store.add_message(
            0, "user", "【群员-甲】 [收到图片，等待识别]", 7, name="甲", sender_id=101,
        )
        self.ref = f"h:0:messages:{self.msg.source_id}"

    async def test_jrrp_selected_original_survives_enrichment_during_planning(self):
        manager = models.ModelManager()
        initial = self.msg.content

        async def generate(messages, *, role, **kwargs):
            if role == "planner":
                self.assertIn(self.ref, "".join(m.content for m in messages))
                self.assertTrue(await self.store.enrich_message(0, self.msg, "图片是一只猫", 7))
                return models.ChatResponse(f"沿用原话 [{self.ref}]")
            return models.ChatResponse("今日人品 77")

        with (
            patch.object(commands, "memory_manager", self.store),
            patch.object(memory, "memory_manager", self.store),
            patch.object(agent_runner, "_runtime_path", self.path),
            patch.object(manager, "_chat_impl", side_effect=generate),
        ):
            text, refs = await commands._build_jrrp_memory_context(101, 7)
            response = await manager.run_turn([
                models.Message("user", text, is_reference=True, memory_refs=refs),
                models.Message("user", "今日人品", sender_id=101),
            ], session_id=self.sid, reply_policy=ReplyPolicy(scene="jrrp"))
            run = response.agent_run
            self.assertEqual(run.injected_memories[0]["content_hash"], digest(initial))
            self.assertEqual(run.evidence[self.ref]["content_hash"], digest(initial))
            send = AsyncMock(return_value={"message_id": 77})
            await run.deliver(str(response), send)
            send.assert_awaited_once()

    async def test_read_original_accepts_only_the_recorded_transition(self):
        run = agent_runner.AgentRunner(self.sid)
        run.memory_path, run.memory_generation = self.path, 0
        read = await HistorySearch(self.path).read(self.sid, ids=[self.ref])
        run.evidence[self.ref] = read["items"][0]
        self.assertTrue(await self.store.enrich_message(0, self.msg, "图片是一只猫", 7))
        await run.validate_scope()
        with patch.dict(run.evidence[self.ref], content_hash=digest("另一条原文")), self.assertRaises(TurnSuperseded):
            await run.validate_scope()
        for sql in (
            "UPDATE messages_detail SET content='改口了'",
            "UPDATE messages_detail SET sender_id=202",
            "UPDATE messages_detail SET timestamp='2000-01-01'",
            "UPDATE messages_detail SET role='assistant'",
            "UPDATE messages_detail SET is_thinking=1",
            "INSERT INTO kv_meta VALUES('memory_generation:group_7','1')",
            "INSERT INTO kv_meta VALUES('memory_correction:group_7','changed')",
            "DELETE FROM messages_detail",
        ):
            with self.subTest(sql=sql), connect(self.path) as db:
                db.execute(sql)
                db.commit()
                send = AsyncMock()
                with self.assertRaises(TurnSuperseded):
                    await run.deliver("旧回复", send)
                send.assert_not_awaited()
                # Each mutation is tested independently against the same expansion.
                db.execute("DELETE FROM kv_meta WHERE key IN ('memory_generation:group_7','memory_correction:group_7')")
                db.execute("UPDATE messages_detail SET content=?, timestamp=?, sender_id=101, role='user', is_thinking=0",
                           (self.msg.content, self.msg.timestamp))

    async def test_late_enrichment_cannot_overwrite_an_intervening_edit(self):
        with connect(self.path) as db:
            db.execute("UPDATE messages_detail SET content='改口了'")
        self.assertFalse(await self.store.enrich_message(0, self.msg, "图片是一只猫", 7))
        with connect(self.path) as db:
            self.assertEqual(tuple(db.execute("SELECT content,enrichment_hash FROM messages_detail").fetchone()),
                             ("改口了", None))
