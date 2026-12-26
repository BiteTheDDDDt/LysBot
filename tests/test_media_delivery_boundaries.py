"""Regression cases for receipts, image observations and conversation-local downloads."""
import tempfile
import time
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import aiosqlite
import nonebot
from nonebot.adapters.onebot.v11 import Message
from nonebot.adapters.onebot.v11.exception import ActionFailed

nonebot.init()

from src.plugins.llm_chat import briefing, card_receipts, chat, idle_memes, memes, paths, tools, turns
from src.plugins.llm_chat.image_references import ImageReferenceStore
from src.plugins.llm_chat.incoming import ResolvedIncomingMessage
from src.plugins.llm_chat.interaction import DecisionTrace
from src.plugins.llm_chat.memory_schema import initialize_schema
from src.plugins.llm_chat.planner import PlannerDecision, ReplyPart


class MediaBoundaryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    async def test_one_download_batch_preserves_failed_positions_and_ocr_digits(self):
        urls = ["https://example.test/missing", "https://example.test/receipt"]
        resolved = ResolvedIncomingMessage("总共多少？", direct_image_urls=urls)
        event = SimpleNamespace(user_id=42, group_id=7, self_id=11, message_id=33,
                                sender={"nickname": "甲"}, to_me=True, message=Message(resolved.plain_text),
                                _llm_resolved_incoming_message=resolved)
        transcript = "300元预算\n2026年12月25日\n-2.5℃\n12345\n1. 编号列表"
        with (
            patch.object(chat, "image_reference_store", ImageReferenceStore()),
            patch.object(chat.proactive_manager, "add_recent_message"),
            patch.object(chat.memory_manager, "enrich_message", AsyncMock(return_value=True)) as saved,
            patch.object(chat.model_manager, "analyze_image_for_meme",
                         AsyncMock(return_value={"description": transcript, "is_meme": False})) as vision,
            patch.object(chat, "download_images_as_base64", AsyncMock(return_value=[(urls[1], "second")])) as load,
        ):
            await chat._enrich_group_record(object(), event, resolved, SimpleNamespace(content="等待识别"), "甲")
            prepared = await chat.prepare_incoming_message(object(), event)
            load.assert_awaited_once_with(urls)
            vision.assert_awaited_once()
            self.assertEqual(prepared.image_slots, [None, "second"])
            self.assertIn(transcript, saved.await_args.args[2])
            context = chat._group_image_context(event, prepared.images_base64)
            self.assertIn("图片1: 未能读取", context)
            self.assertIn("附图2", context)
            for text in (context, chat._planner_message(event, prepared.message)):
                self.assertIn(" ".join(transcript.split()), text)
        self.assertIn("300元预算；2026年12月25日；-2.5℃；12345", memes.clean_meme_memory_description(transcript))

    async def test_failed_download_expires_with_event(self):
        resolved = ResolvedIncomingMessage("", direct_image_urls=["https://example.test/one"])
        event = SimpleNamespace(user_id=42, group_id=7, _llm_resolved_incoming_message=resolved)
        other = SimpleNamespace(**vars(event))
        with (
            patch.object(chat, "image_reference_store", ImageReferenceStore()),
            patch.object(chat, "download_images_as_base64",
                         AsyncMock(side_effect=[[], [(resolved.image_urls[0], "ok")]])) as load,
        ):
            await chat._download_event_images(event, resolved)
            self.assertEqual((await chat.prepare_incoming_message(None, event)).image_slots, [None])
            self.assertEqual((await chat.prepare_incoming_message(None, other)).image_slots, ["ok"])
            self.assertEqual(load.await_count, 2)

    def library(self, name):
        with patch.object(paths, "DATA_DIR", self.root / name):
            manager = object.__new__(memes.MemeManager)
            manager._init()
        self.addAsyncCleanup(manager.close)
        return manager

    async def test_reclassification_moves_topic_preserving_id_and_target_capacity(self):
        library = self.library("one")
        self.assertEqual(library._files_dir, self.root / "one" / "memes")
        self.assertEqual(Path(library._db_path), self.root / "one" / "memes.db")
        await library.add_meme(b"old", "sad", "旧图", random_eligible=True)
        original = await library.add_meme(b"same", "happy", "在笑", random_eligible=False)
        with patch.object(chat.config, "meme_max_per_topic", 1):
            updated = await library.add_meme(b"same", "sad", "落泪", random_eligible=True)
        self.assertEqual(updated, original)
        self.assertIsNone(await library.pick_random("happy"))
        self.assertEqual((await library.pick_random("sad"))[2], "落泪")
        self.assertEqual((await library.stats())["sad"], 1)
        self.assertIsNone(await library.add_meme(b"quote", "sad", "引用", random_eligible=True, existing_only=True))
        self.assertIsNone(await self.library("two").pick_random("sad"))

    async def test_confirmed_text_and_failed_or_unconfirmed_reaction_record_partial(self):
        for status in ("failed", "unconfirmed"):
            for order in (["text", "meme"], ["meme", "text"]):
                decision = PlannerDecision(parts=[ReplyPart(kind) for kind in order])
                planned = {"id": 12}
                send = AsyncMock()
                with patch.object(tools, "send_picked_meme", AsyncMock(return_value=tools.ToolDeliveryResult("", status))):
                    turn = await turns.send_response_turn(text="到了", decision=decision, planned_meme=planned,
                                                          send_text=send, delay_range=(0, 0), group_chat=True)
                trace = DecisionTrace("group_7", (10,), mode="direct")
                trace.plan(decision)
                trace.record_turn("到了", turn, [33], planned)
                send.assert_awaited_once()
                self.assertEqual(trace.data["delivery"], "partial")
                self.assertEqual(trace.data["sent_parts"], ["text"])
                self.assertEqual(trace.data[status + "_parts"], ["meme"])

    async def test_cold_briefing_receipt_tracks_generation_and_correction_at_send(self):
        db_path = self.root / "history.db"
        db = await aiosqlite.connect(db_path)
        self.addAsyncCleanup(db.close)
        await initialize_schema(db)
        await db.executemany("INSERT INTO kv_meta VALUES(?,?)",
                             [("memory_correction:group_7", "before"), ("memory_generation:group_7", "2")])
        await db.commit()
        image = self.root / "digest.png"
        image.write_bytes(b"fixture")
        bot = SimpleNamespace(send_group_msg=AsyncMock(return_value={"message_id": 77}))
        manager = briefing.memory_manager
        with (
            patch.object(manager, "_db", db),
            patch.object(manager, "_db_initialized", True),
            patch.object(manager, "_db_path", db_path),
            patch.object(manager, "add_message", AsyncMock()),
        ):
            outcome = await briefing.deliver_briefing(bot, 7, {"subtitle": "新卡"}, image)
            self.assertEqual(outcome, "image")
            self.assertIn("新卡", await card_receipts.lookup_card("group_7", 77))
            await db.execute("UPDATE kv_meta SET value='after' WHERE key='memory_correction:group_7'")
            self.assertIsNone(await card_receipts.lookup_card("group_7", 77))
            await db.execute("UPDATE kv_meta SET value='before' WHERE key='memory_correction:group_7'")
            await db.execute("UPDATE kv_meta SET value='3' WHERE key='memory_generation:group_7'")
            self.assertIsNone(await card_receipts.lookup_card("group_7", 77))

    async def test_idle_rejection_logs_only_delivery_metadata(self):
        db = await aiosqlite.connect(":memory:")
        self.addAsyncCleanup(db.close)
        old = datetime.fromtimestamp(time.time() - 7400).isoformat()
        clock = SimpleNamespace(now=lambda: SimpleNamespace(hour=12), fromisoformat=datetime.fromisoformat)
        bot = SimpleNamespace(self_id="11", send_group_msg=AsyncMock())
        bot.send_group_msg.side_effect = [ActionFailed(status="failed", retcode=100, message=detail)
                                         for detail in ("private detail", "timeout private detail")]
        with (
            patch.object(idle_memes, "datetime", clock),
            patch.object(idle_memes, "activity", AsyncMock(return_value=(old, old))),
            patch.object(idle_memes.meme_manager, "_get_db", AsyncMock(return_value=db)),
            patch.object(idle_memes.meme_manager, "is_on_cooldown", return_value=True),
            patch.object(idle_memes, "plan_chat_action", AsyncMock(return_value=PlannerDecision())),
            patch.object(idle_memes, "_resolve_planner_context", AsyncMock(return_value="")),
            patch.object(idle_memes.memory_manager, "self_context", AsyncMock(return_value="")),
            patch.object(idle_memes.model_manager, "chat", AsyncMock(return_value="私有正文")),
            patch.object(idle_memes, "logger") as log,
        ):
            for status in ("failed", "unconfirmed"):
                self.assertFalse(await idle_memes.share_idle_meme(bot, 7))
                warning = log.warning.call_args.args[0]
                self.assertIn("stage=send_text error_type=ActionFailed retcode=100 delivery=" + status, warning)
                self.assertNotIn("private", warning)
                self.assertNotIn("私有正文", warning)
            self.assertFalse(await idle_memes.share_idle_meme(bot, 7))
            self.assertEqual(bot.send_group_msg.await_count, 2)
