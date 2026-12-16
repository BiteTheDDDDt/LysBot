import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import nonebot
from nonebot.utils import DataclassEncoder

nonebot.init()

from src.plugins.llm_chat import conversation
from src.plugins.llm_chat.config import PERSONA
from src.plugins.llm_chat.forward_reply import send_group_forward


class ForwardReplyTests(unittest.IsolatedAsyncioTestCase):
    async def test_wire_body_is_one_literal_text_node_from_the_serving_account(self):
        receipt = {"message_id": 42, "res_id": "resource", "forward_id": "resource"}
        text = "```html\n" + "    <p>例子 [CQ:at,qq=123] 🌿</p>\n" * 300 + "```\n\n下一段"
        for account in ("1234", "5678"):
            with self.subTest(account=account):
                send = AsyncMock(return_value=receipt)
                bot = SimpleNamespace(self_id=account, send_group_forward_msg=send)
                self.assertIs(await send_group_forward(bot, 77, text), receipt)
                send.assert_awaited_once()
                params = json.loads(json.dumps(send.await_args.kwargs, cls=DataclassEncoder))
                self.assertEqual(params["group_id"], 77)
                self.assertEqual(params["news"], [{"text": "html 代码"}])
                self.assertEqual(params["messages"], [{
                    "type": "node",
                    "data": {
                        "user_id": account,
                        "nickname": PERSONA.name,
                        "content": [{"type": "text", "data": {"text": text}}],
                    },
                }])

    async def test_only_the_preview_is_shortened(self):
        bot = SimpleNamespace(self_id="1234", send_group_forward_msg=AsyncMock())
        text = "## " + "章节" * 100 + "\n\n    缩进\n\n结尾。"
        await send_group_forward(bot, 7, text)
        params = bot.send_group_forward_msg.await_args.kwargs
        self.assertLessEqual(len(params["news"][0]["text"]), 40)
        self.assertTrue(params["news"][0]["text"].startswith("章节"))
        self.assertEqual(params["messages"][0].data["content"][0].data["text"], text)

    async def test_muted_or_blank_turn_cannot_send(self):
        bot = SimpleNamespace(self_id="1234", send_group_forward_msg=AsyncMock())
        with self.assertRaises(ValueError):
            await send_group_forward(bot, 7, " \n ")
        with (
            patch.object(conversation, "group_is_muted", return_value=True),
            self.assertRaises(conversation.TurnSuperseded),
        ):
            await send_group_forward(bot, 7, "完整回答")
        bot.send_group_forward_msg.assert_not_awaited()

    async def test_transport_does_not_replay_an_unknown_result(self):
        bot = SimpleNamespace(self_id="1234", send_group_forward_msg=AsyncMock(side_effect=TimeoutError()))
        with self.assertRaises(TimeoutError):
            await send_group_forward(bot, 7, "完整回答")
        bot.send_group_forward_msg.assert_awaited_once()
