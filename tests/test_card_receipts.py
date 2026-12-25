import json
import tempfile
import time
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import aiosqlite
import nonebot

nonebot.init()
from src.plugins.llm_chat import card_receipts
from src.plugins.llm_chat.card_receipts import lookup_card
from src.plugins.llm_chat.delivery_outbox import DeliveryOutbox
from src.plugins.llm_chat.memory_schema import initialize_schema


class CardReceiptTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "history.db"
        self.db = await aiosqlite.connect(self.path)
        self.addAsyncCleanup(self.db.close)
        await initialize_schema(self.db)
        self.manager = SimpleNamespace(_db=self.db, _db_initialized=True)
        self.enterContext(patch.object(card_receipts, "memory_manager", self.manager))

    async def report(self, *, reply_format="markdown_card", status="sent", extra=None):
        state = {
            "reply_format": reply_format, "final_answer": {"answer": "草稿", "delivered_at": time.time()},
            "actions": {
                "reply:progress": {"text": "progress:核对中", "status": "sent", "receipt": {"message_id": 41}},
                "reply:body": {"text": "结论\n\n# 标题\n卡片正文\n\nhttps://example.test/a",
                               "status": status, "receipt": {"message_id": -42}},
                **(extra or {}),
            },
        }
        await self.db.execute("INSERT OR REPLACE INTO agent_runs VALUES(?,?,?,?,?,?)",
                              ("run", "group_7", 0, "complete", json.dumps(state), time.time()))

    async def test_exact_scoped_receipt_without_creating_outbox(self):
        await self.report()
        self.assertEqual(await lookup_card("group_7", -42), "# 标题\n卡片正文")
        for sid, mid in (("group_7", 41), ("group_7", 42), ("group_7", -4), ("group_8", -42),
                         ("user_7", -42), ("group_07", -42), ("group_", -42)):
            self.assertIsNone(await lookup_card(sid, mid))
        self.assertFalse(await self.db.execute_fetchall("SELECT 1 FROM sqlite_schema WHERE name='delivery_outbox'"))
        self.manager._db_initialized = False
        self.assertIsNone(await lookup_card("group_7", -42))

    async def test_other_media_unconfirmed_and_forward_fallback_are_not_cards(self):
        for options in ({"reply_format": "text"}, {"reply_format": "forward"}, {"status": "unknown"},
                        {"extra": {"reply:forward": {"status": "sent", "receipt": {"message_id": 43}, "text": "正文"}}}):
            await self.report(**options)
            self.assertIsNone(await lookup_card("group_7", -42))
            self.assertIsNone(await lookup_card("group_7", 43))

    async def test_expired_corrected_or_replaced_report_is_ignored(self):
        await self.report()
        await self.db.execute("UPDATE agent_runs SET updated_at=?", (time.time() - 8 * 86400,))
        self.assertIsNone(await lookup_card("group_7", -42))
        await self.report()
        await self.db.execute("INSERT INTO kv_meta VALUES('memory_generation:group_7','2')")
        self.assertIsNone(await lookup_card("group_7", -42))
        await self.db.execute("UPDATE agent_runs SET generation=2")
        self.assertIsNotNone(await lookup_card("group_7", -42))
        await self.db.execute("INSERT INTO kv_meta VALUES('memory_correction:group_7','new')")
        self.assertIsNone(await lookup_card("group_7", -42))

    async def test_briefing_requires_the_image_receipt_and_unchanged_payload(self):
        outbox = DeliveryOutbox(self.path)
        today = datetime.now().date().isoformat()
        key = "briefing:7:" + today
        data = {"active_members": ["例子"]}
        token = await outbox.claim(key, group_id=7, medium="image", payload=data)
        await outbox.finish(key, "sent", attempt_token=token, message_id=50)
        stored = {**data, "dream_source_id": 1, "dream_persona": "test"}
        await self.db.execute("INSERT INTO daily_briefings VALUES(NULL,7,?,?,'image',?)",
                              (today, json.dumps(stored), datetime.now().isoformat()))
        self.assertIn("例子", await lookup_card("group_7", 50))
        self.assertIsNone(await lookup_card("group_8", 50))
        await self.db.execute("UPDATE delivery_outbox SET status='unknown'")
        self.assertIsNone(await lookup_card("group_7", 50))
        await self.db.execute("UPDATE delivery_outbox SET status='sent', medium='text'")
        self.assertIsNone(await lookup_card("group_7", 50))
        await self.db.execute("UPDATE delivery_outbox SET medium='image'")
        await self.db.execute("UPDATE daily_briefings SET card_json='{}'")
        self.assertIsNone(await lookup_card("group_7", 50))
