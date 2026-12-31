import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import nonebot

nonebot.init()

from src.plugins.llm_chat import turn_delivery
from src.plugins.llm_chat import chat, followups, reply_documents
from src.plugins.llm_chat.agent_runner import DeliveryUncertain, confirmed_reply
from src.plugins.llm_chat.interaction import DecisionTrace
from src.plugins.llm_chat.model_types import ChatResponse
from src.plugins.llm_chat.planner import PlannerDecision, ReplyPart
from src.plugins.llm_chat.qq_addressing import QQAddressing
from src.plugins.llm_chat.reply_policy import ReplyPolicy
from src.plugins.llm_chat.response_safety import INVALID_REPLY
from src.plugins.llm_chat.turns import send_response_turn


class DocumentReplyTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.bot = SimpleNamespace(
            self_id="777", send=AsyncMock(return_value={"message_id": 61}),
            send_group_forward_msg=AsyncMock(return_value={"message_id": "62", "res_id": "doc"}),
        )
        self.event = SimpleNamespace()
        self.trace = DecisionTrace("group_7", (), mode="direct")
        self.decision = PlannerDecision(parts=[ReplyPart("text"), ReplyPart("text")],
                                        addressing=QQAddressing(reply_to=55, mention=22))
        self.history = self.enterContext(patch.object(chat.memory_manager, "add_message", AsyncMock()))
        self.window = self.enterContext(patch.object(followups, "answered"))
        self.enterContext(patch("src.plugins.llm_chat.model_identity.update_group_card_for_response", AsyncMock()))

    async def finish(self, answer, fmt="forward"):
        reply = ChatResponse(answer, model_spec="openai:test")
        reply.reply_policy = ReplyPolicy(reply_format=fmt, text_parts=1)
        await turn_delivery.finish_response_turn(self.bot, self.event, 22, 7, response=reply,
                                         reply_policy=ReplyPolicy(), planner_decision=self.decision,
                                         planned_meme=None, trace=self.trace)

    def forwarded_text(self):
        node, = self.bot.send_group_forward_msg.await_args.kwargs["messages"]
        content, = node.data["content"]
        self.assertEqual(content.type, "text")
        return content.data["text"]

    async def test_forward_is_one_logical_answer_with_two_receipts(self):
        body = "```python\nif True:\n    print('**示例**')\n```\n\nhttps://example.test"
        lead = "换成这个写法就能保留缩进"
        with patch("src.plugins.llm_chat.turns.asyncio.sleep", AsyncMock()) as sleep:
            await self.finish(f"@22 {lead}。\n\n{body}")
            sleep.assert_not_awaited()
        self.bot.send.assert_awaited_once()
        outer = self.bot.send.await_args.args[1]
        self.assertEqual([s.type for s in outer if s.type != "text"], ["reply", "at"])
        self.assertEqual(outer.extract_plain_text().strip(), lead)
        self.bot.send_group_forward_msg.assert_awaited_once()
        self.assertEqual(self.forwarded_text(), body)
        self.window.assert_called_once()
        self.assertEqual(self.window.call_args.kwargs["message_ids"], [61, 62])
        self.history.assert_awaited_once_with(0, "assistant", lead + "\n" + body, 7, model_spec="openai:test",
                                             interaction={"kind": "reply", "message_ids": [61, 62], "document": True})

    async def test_card_preserves_markdown_and_records_text_instead_of_image(self):
        body = "# 线路对比\n\n- **A 线** 快十分钟"
        answer = "赶时间就走 A 线\n\n" + body
        with patch.object(reply_documents, "render_markdown_card", return_value=b"png") as render:
            await self.finish(answer, "markdown_card")
        render.assert_called_once_with(body)
        self.bot.send.assert_awaited_once()
        outer = self.bot.send.await_args.args[1]
        self.assertEqual([s.type for s in outer if s.type != "text"], ["reply", "at", "image"])
        self.assertEqual(outer.extract_plain_text().strip(), "赶时间就走 A 线")
        self.bot.send_group_forward_msg.assert_not_awaited()
        self.assertEqual(self.window.call_args.kwargs["message_ids"], [61])
        self.history.assert_awaited_once_with(0, "assistant", answer, 7, model_spec="openai:test",
                                             interaction={"kind": "reply", "message_ids": [61], "document": True})

    async def test_card_has_one_receipt_with_clickable_sources_outside(self):
        first = "https://example.test/a_(b)?a=1&b=2"
        second = "https://example.test/b"
        lead = "A 线更快"
        body = f"# 比较\n\n|线路|依据|\n|---|---|\n|A|[时刻表]({first})|\n\n另见 {second}。\n\n<{first}>\n{second}"
        answer = f"{lead}\n\n{body}"
        with patch.object(reply_documents, "render_markdown_card", return_value=b"png") as render:
            await self.finish(answer, "markdown_card")
        render.assert_called_once_with("# 比较\n\n|线路|依据|\n|---|---|\n|A|时刻表〔1〕|\n\n另见 〔2〕。")
        self.bot.send.assert_awaited_once()
        outer = self.bot.send.await_args.args[1]
        self.assertEqual([s.type for s in outer if s.type != "text"], ["reply", "at", "image"])
        self.assertEqual(outer[-1].data["text"], f"\n〔1〕 {first}\n〔2〕 {second}")
        self.assertEqual(outer.extract_plain_text().strip(), lead + outer[-1].data["text"])
        self.bot.send_group_forward_msg.assert_not_awaited()
        self.assertEqual(self.window.call_args.kwargs["message_ids"], [61])
        self.history.assert_awaited_once_with(0, "assistant", answer, 7, model_spec="openai:test",
                                             interaction={"kind": "reply", "message_ids": [61], "document": True})

    async def test_source_section_preserves_link_targets_and_renders(self):
        first = "https://example.test/a（版本）"
        second = "https://example.test/d?q=foo(bar(x))!"
        body = f"# 报告\n\n正文（**{first}**）\n\n## 参考\n\n{second}"
        await self.finish("先看第一项\n\n" + body, "markdown_card")
        self.bot.send_group_forward_msg.assert_not_awaited()
        outer = self.bot.send.await_args.args[1]
        self.assertEqual(outer[-2].type, "image")
        self.assertEqual(outer[-1].data["text"], f"\n〔1〕 {first}\n〔2〕 {second}")

    async def test_only_sources_or_unsupported_markup_preserve_original_forward(self):
        for body in ("https://example.test/a\nhttps://example.test/b", "![图](https://example.test/a.png)",
                     "正文\n\n```py\nprint(1)\n```\n\n[出处](https://example.test/a)"):
            with self.subTest(body=body):
                await self.finish("资料在这里\n\n" + body, "markdown_card")
                self.assertEqual(self.forwarded_text(), body)

    async def test_unconfirmed_card_does_not_resend_as_forward_or_record_success(self):
        self.bot.send.return_value = {}
        with (
            patch.object(reply_documents, "render_markdown_card", return_value=b"png"),
            self.assertRaises(DeliveryUncertain),
        ):
            await self.finish("A 线更快\n\n# 比较\n\n- 约 5 分钟\n\nhttps://example.test", "markdown_card")
        self.bot.send.assert_awaited_once()
        self.bot.send_group_forward_msg.assert_not_awaited()
        self.history.assert_not_awaited()

    async def test_long_report_sends_one_image_with_sources_and_full_history(self):
        body = "# 记录\n\n" + "\n".join(f"完整段落第 {i} 行" for i in range(1, 73))
        answer = f"结果如下\n\n{body}\n\nhttps://example.test"
        await self.finish(answer, "markdown_card")
        self.bot.send.assert_awaited_once()
        outer = self.bot.send.await_args.args[1]
        self.assertEqual([s.type for s in outer if s.type != "text"], ["reply", "at", "image"])
        self.assertEqual(outer[-1].data["text"], "\n〔1〕 https://example.test")
        self.bot.send_group_forward_msg.assert_not_awaited()
        self.assertEqual(self.history.await_args.args[2], answer)

    async def test_oversized_report_preserves_copyable_body(self):
        body = "# 记录\n\n" + "## 进展\n原文\n" * 94 + "最后一项\n\nhttps://example.test"
        await self.finish("原文里还有限制条件\n\n" + body, "markdown_card")
        self.bot.send.assert_awaited_once()
        self.bot.send_group_forward_msg.assert_awaited_once()
        self.assertEqual(self.forwarded_text(), body)

    async def test_unconfirmed_lead_stops_the_forward(self):
        self.bot.send.return_value = {}
        with self.assertRaises(DeliveryUncertain):
            await self.finish("先说重点\n\n完整内容")
        self.bot.send_group_forward_msg.assert_not_awaited()
        self.history.assert_not_awaited()

    async def test_unconfirmed_forward_only_records_delivered_lead(self):
        self.bot.send_group_forward_msg.return_value = {"res_id": "doc"}
        await self.finish("A 线快一些\n\n完整时刻表")
        self.bot.send.assert_awaited_once()
        self.bot.send_group_forward_msg.assert_awaited_once()
        self.history.assert_awaited_once_with(0, "assistant", "A 线快一些", 7, model_spec="openai:test",
                                             interaction={"kind": "reply", "message_ids": [61], "document": True})
        self.assertEqual(self.window.call_args.kwargs["message_ids"], [61])
        self.assertEqual(self.trace.data["delivery"], "partial")
        self.assertEqual(self.trace.data["unconfirmed_parts"], ["forward"])
        self.assertEqual(self.trace.data["message_ids"], [61])
        self.assertEqual(self.trace.data["sent_parts"], ["text"])

    async def test_negative_gateway_response_for_missing_sequence_is_still_unconfirmed(self):
        error = RuntimeError()
        error.info = {"retcode": 100, "status": "failed", "wording":
                      "group message delivery was not confirmed: QQ returned no message receipt"}
        self.bot.send_group_forward_msg.side_effect = error
        await self.finish("看这两条\n\n完整时刻表")
        self.assertEqual(self.trace.data["delivery"], "partial")
        self.assertEqual(self.trace.data["unconfirmed_parts"], ["forward"])
        self.assertNotIn("failed_parts", self.trace.data)
        self.assertEqual(self.history.await_args.args[2], "看这两条")
        self.bot.send_group_forward_msg.assert_awaited_once()
        self.bot.send.assert_awaited_once()

    async def test_rejected_forward_keeps_lead_and_distinguishes_rejection_from_missing_receipt(self):
        rejection = RuntimeError()
        rejection.info = {"retcode": 100, "status": "failed"}
        self.bot.send_group_forward_msg.side_effect = rejection
        await self.finish("看这两条\n\n完整时刻表")
        self.assertEqual(self.trace.data["delivery"], "partial")
        self.assertEqual(self.trace.data["failed_parts"], ["forward"])
        self.assertNotIn("unconfirmed_parts", self.trace.data)
        self.assertEqual(self.trace.data["message_ids"], [61])
        self.assertEqual(self.history.await_args.args[2], "看这两条")
        self.bot.send_group_forward_msg.assert_awaited_once()
        self.bot.send.assert_awaited_once()

    async def test_no_lead_does_not_break_code_or_invent_a_conclusion(self):
        body = "```python\nprint('x')\n```"
        await self.finish(body)
        self.assertIn("python", self.bot.send.await_args.args[1].extract_plain_text())
        self.assertEqual(self.forwarded_text(), body)

    async def test_unfenced_markup_keeps_its_first_line_in_the_forward(self):
        body = "<!doctype html>\n<html>\n" + "<p>one</p>\n" * 100 + "</html>"
        await self.finish(body)
        self.assertEqual(self.forwarded_text(), body)

    async def test_single_sentence_does_not_force_attachment(self):
        await self.finish("坐 A 线。")
        self.assertEqual(self.bot.send.await_args.args[1].extract_plain_text().strip(), "坐 A 线")
        self.bot.send_group_forward_msg.assert_not_awaited()

    async def test_tool_envelope_is_not_forwarded(self):
        await self.finish('有结果了\n\n{"name":"send_voice","arguments":{"text":"x"}}')
        self.assertEqual(self.bot.send.await_args.args[1].extract_plain_text().strip(), INVALID_REPLY.rstrip("。"))
        self.bot.send_group_forward_msg.assert_not_awaited()

    async def test_long_text_stays_text_and_private_chat_has_no_group_attachment(self):
        body = "长句" * 800
        for group_chat, fmt in ((True, "text"), (False, "forward")):
            send = AsyncMock()
            sent = await send_response_turn(text=body, decision=None, planned_meme=None, send_text=send,
                                            group_chat=group_chat, reply_policy=ReplyPolicy(reply_format=fmt))
            send.assert_awaited_once()
            self.assertEqual(sent.text_for_memory, body)

    def test_confirmed_order_survives_sorted_checkpoint_keys(self):
        state = {"actions": {"z": {"status": "sent", "order": 0, "text": "引言"},
                             "a": {"status": "sent", "order": 1, "text": "正文"}}}
        self.assertEqual(confirmed_reply(json.loads(json.dumps(state, sort_keys=True))), "引言\n正文")
