import base64
import unittest
from collections import OrderedDict
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import nonebot
from nonebot.adapters.onebot.v11 import Bot, Message, MessageSegment
from PIL import Image

nonebot.init()

from src.plugins.llm_chat import card_renderer, incoming, models, sent_cards


class SentCardTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        for name in ("_sent", "_rendered"):
            self.enterContext(patch.object(sent_cards, name, OrderedDict()))
        self.enterContext(patch("src.plugins.llm_chat.card_receipts.lookup_card", AsyncMock(return_value=None)))
        self.png = card_renderer.render_command_card("报告", "说明文字")
        self.encoded = base64.b64encode(self.png).decode()
        self.segment = MessageSegment.image(self.png)
        self.api = AsyncMock(return_value={"message_id": 35})
        self.bot = Bot(adapter=SimpleNamespace(_call_api=self.api), self_id="999")

    async def test_receipt_and_exact_reupload_require_success_in_same_conversation(self):
        with Image.open(BytesIO(self.png)) as card:
            self.assertNotIn("card_text", card.info)
        self.api.return_value = {}
        await self.bot.send_group_msg(group_id=7, message=self.segment)
        self.assertIsNone(sent_cards.by_image("group_7", self.encoded))
        self.api.return_value = {"message_id": -23}
        await self.bot.send_msg(group_id=7, user_id=12, message=Message("摘要") + self.segment)
        self.assertIn("说明文字", await sent_cards.by_receipt("group_7", -23))
        self.assertIsNone(await sent_cards.by_receipt("group_8", -23))
        self.assertIsNone(sent_cards.by_image("user_12", self.encoded))
        manager = models.ModelManager()
        with patch.object(manager, "_analyze_image_for_meme_uncached", AsyncMock()) as vision:
            info = await manager._get_image_analysis(self.encoded, session_id="group_7", caller="test", background=True)
            self.assertFalse(info["is_meme"])
            self.assertIn("说明文字", info["description"])
            self.assertIn("说明文字", await manager.describe_image(self.encoded, "group_7"))
            vision.assert_not_awaited()

    async def test_single_segment_private_send_and_digest_cq_image(self):
        await self.bot.send_private_msg(user_id=9, message=self.segment)
        self.assertIn("说明文字", await sent_cards.by_receipt("user_9", 35))
        self.assertIsNone(await sent_cards.by_receipt("group_9", 35))
        self.assertIsNone(await sent_cards.by_receipt("user_8", 35))
        await self.bot.send_group_msg(group_id=8, message=f"[CQ:image,file=base64://{self.encoded}]")
        self.assertIn("说明文字", await sent_cards.by_receipt("group_8", 35))

    async def test_only_card_removed_from_quoted_message_even_after_account_switch(self):
        await self.bot.send_group_msg(group_id=7, message=Message(self.segment))
        self.api.return_value = {"message_id": 8, "sender": {"user_id": 91},
                                 "message": MessageSegment.image("https://example.org/nested") + "别人的图"}
        reply = MessageSegment.reply(8) + "说明" + MessageSegment.image("https://example.org/card")
        event = SimpleNamespace(self_id=998, user_id=42, group_id=7, to_me=False)
        event.reply = {"message_id": 35, "sender": {"user_id": 999}, "message": reply}
        event.message = MessageSegment.image("https://example.org/new") + "这张呢"
        event.get_plaintext = event.message.extract_plain_text
        with patch.object(incoming, "group_bot_ids", return_value=("998", "999")):
            result = await incoming.resolve_incoming_message(self.bot, event)
        self.assertTrue(event.to_me)
        self.assertEqual(result.image_slots, ["https://example.org/new", "https://example.org/nested"])
        self.assertIn("说明文字", result.compose())
        self.assertIn("这张呢", result.compose())
        self.assertEqual(event.reply["message"][-1].type, "image")

    async def test_unknown_image_and_other_sender_keep_the_normal_vision_path(self):
        await self.bot.send_group_msg(group_id=7, message=self.segment)
        budget = incoming._ExpansionBudget(group_id=7, self_id="999", session_id="group_7")
        segments = Message(MessageSegment.image("https://example.org/normal"))
        for sender, mid in [(42, 35), (999, 87)]:
            message = {"message_id": mid, "sender": {"user_id": sender}, "message": segments}
            self.assertIs(await incoming._quoted_message(message, budget), segments)
