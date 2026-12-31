"""End-to-end boundaries between QQ aggregation, planner inputs and tool registration."""
import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, PropertyMock, patch

import nonebot
from nonebot.adapters.onebot.v11 import Message as QQMessage, MessageSegment

nonebot.init()

from src.plugins.llm_chat import turn_delivery
from src.plugins.llm_chat import (
    agent_runner, chat, commands, followups, model_adapters, response_safety, tools,
)
from src.plugins.llm_chat.model_types import Message
from src.plugins.llm_chat.proactive import ProactiveManager
from src.plugins.llm_chat.utils import clean_response
from test_turn_lifecycle import event


class TurnBoundaryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.bot = SimpleNamespace(self_id="999", send=AsyncMock(return_value={"message_id": 88}))
        self.enterContext(patch.object(agent_runner, "_runtime_path", None))
        self.enterContext(patch.object(chat, "proactive_manager", ProactiveManager()))
        self.enterContext(patch.object(chat, "group_message_orders", {}))
        self.enterContext(patch.object(chat, "_latest_direct", {}))
        self.enterContext(patch.object(followups, "windows", {}))
        self.enterContext(patch.multiple(chat.config, aggregation_window=0, enable_reply_judge=True,
                                         agentic_search_enabled=True))
        self.enterContext(patch.object(chat.memory_manager, "get_history", AsyncMock(return_value=[])))
        self.enterContext(patch.object(chat.memory_manager, "get_session_model", return_value=None))
        self.record = self.enterContext(patch.object(chat.memory_manager, "record_decision", AsyncMock()))
        self.plan = self.enterContext(patch.object(chat, "plan_chat_action", AsyncMock(return_value=chat.PlannerDecision())))
        self.model = self.enterContext(patch.object(chat.model_manager, "run_turn", AsyncMock(return_value="答复")))
        self.enterContext(patch.object(turn_delivery, "finish_response_turn", AsyncMock()))

    async def asyncTearDown(self):
        await chat.close_chat_tasks()

    async def registered(self, messages):
        runner = agent_runner.AgentRunner("group_9701", 30)
        await runner.start(messages)
        token = agent_runner.current_run.set(runner)
        try:
            urls = {row["url"] for row in runner.sources.values() if row.get("input_url")}
            names = {tool["function"]["name"] for tool in tools.get_chat_tools()}
            self.assertEqual("read_web" in names, bool(urls))
            return urls
        finally:
            agent_runner.current_run.reset(token)

    async def test_user_link_survives_nearby_pointer_without_trusting_reference_blocks(self):
        url = "https://example.test/article"
        a = event("读这个网页")
        a._llm_received_at = 1
        a._llm_memory_source_id = 1
        chat.proactive_manager.add_recent_message(9701, url, 42, 2, arrived_at=2, source_id=2)
        chat.memory_manager.get_history.return_value = [
            Message("user", url, sender_id=42, source_id=2),
            Message("assistant", "https://example.test/answer"),
            Message("user", "https://example.test/search", is_reference=True),
        ]
        pending = chat.PendingMessage(42, "甲", a.get_plaintext(), a)
        await chat.handle_merged_chat(self.bot, 9701, [pending], _collected_until=3)
        messages = self.model.await_args.args[0]
        self.assertIn("[同批补充]", next(m.content for m in messages if m.source_id == 2))
        self.assertEqual(sum(m.content.count(url) for m in messages), 1)
        self.assertEqual(await self.registered(messages), {url})
        self.assertEqual(await self.registered(chat.memory_manager.get_history.return_value), {url})

    async def test_fact_check_registers_human_quote_but_not_bot_quote(self):
        url = "https://example.test/source"
        a = event("/dczx")
        self.model.return_value = ""
        for sender, expected in ((43, {url}), (999, set())):
            a.reply = SimpleNamespace(sender=SimpleNamespace(user_id=sender), message=QQMessage(url))
            await commands._investigate_recent(self.bot, a, "")
            messages = self.model.await_args.args[0]
            self.assertTrue(any(url in m.content for m in messages if m.is_reference))
            self.assertEqual(await self.registered(messages), expected)

    async def test_ordinary_request_does_not_promote_bot_links_from_expanded_quotes(self):
        original = "https://example.test/from-user"
        event_with_quote = event(f"比较一下 {original}")
        event_with_quote.reply = SimpleNamespace(
            sender=SimpleNamespace(user_id=999), message=QQMessage("https://example.test/from-bot"),
        )
        await chat.handle_chat(self.bot, event_with_quote)
        await asyncio.wait_for(chat.aggregation_buffers[9701].task, 2)
        messages = self.model.await_args.args[0]
        self.assertIn("https://example.test/from-bot", messages[-1].content)
        self.assertEqual(await self.registered(messages), {original})

    async def test_late_wait_cannot_resurrect_a_replaced_request(self):
        entered, release = asyncio.Event(), asyncio.Event()
        async def plan(**kwargs):
            if not entered.is_set():
                entered.set()
                await release.wait()
                return chat.PlannerDecision(action="wait", wait_seconds=15)
            return chat.PlannerDecision()

        self.plan.side_effect = plan
        a, b = event("查上周"), event("改查下周", message_id=2)
        a._llm_memory_source_id, b._llm_memory_source_id = 1, 2
        await chat.handle_chat(self.bot, a)
        worker = chat.aggregation_buffers[9701].task
        try:
            await asyncio.wait_for(entered.wait(), 2)
            await chat.handle_chat(self.bot, b)
        finally:
            release.set()
        await asyncio.wait_for(worker, 2)
        self.assertFalse(chat.planner_wait_tasks)
        self.assertEqual(self.plan.await_count, 2)
        self.model.assert_awaited_once()
        self.assertIn("改查下周", self.model.await_args.args[0][-1].content)
        self.assertTrue(any(c.args[1] == (1,) and c.args[2]["delivery"] == "cancelled"
                            for c in self.record.await_args_list))

    async def test_multiple_messages_already_in_one_batch_can_wait_together(self):
        self.plan.side_effect = [chat.PlannerDecision(action="wait"), chat.PlannerDecision()]
        with patch.object(chat.PlannerDecision, "wait_delay_seconds", new_callable=PropertyMock, return_value=0):
            await chat.handle_chat(self.bot, event("查上周"))
            await chat.handle_chat(self.bot, event("加上下周", message_id=2))
            await asyncio.wait_for(chat.aggregation_buffers[9701].task, 2)
            await asyncio.gather(*list(chat.planner_wait_tasks.values()))
        self.assertEqual(self.plan.await_count, 2)
        self.assertTrue(self.plan.await_args.kwargs["replan"])
        self.assertIn("查上周", self.plan.await_args.kwargs["current_message"])
        self.assertIn("加上下周", self.plan.await_args.kwargs["current_message"])

    async def test_new_request_during_mixed_wait_preserves_the_other_author(self):
        self.plan.side_effect = [chat.PlannerDecision(action="wait"), chat.PlannerDecision()]
        a, b = event("甲的旧请求"), event("乙的请求", user_id=84, message_id=2)
        for incoming in (a, b):
            chat._note_direct_request(incoming)
        pending = [chat.PendingMessage(e.user_id, str(e.user_id), e.get_plaintext(), e, e._llm_group_order)
                   for e in (a, b)]
        original_key = (9701, frozenset({42, 84}))
        executing = []

        async def execute(*args, **kwargs):
            executing.append(original_key not in chat.planner_wait_tasks)
            return "继续处理乙的请求"

        self.model.side_effect = execute
        with patch.object(chat.PlannerDecision, "wait_delay_seconds", new_callable=PropertyMock, return_value=0):
            await chat.handle_merged_chat(self.bot, 9701, pending)
            worker = chat.planner_wait_tasks[9701, frozenset({42, 84})]
            chat._note_direct_request(event("甲的新请求", message_id=3))
            await asyncio.wait_for(worker, 2)
        self.assertEqual(self.plan.await_count, 2)
        replan = self.plan.await_args.kwargs["current_message"]
        self.assertEqual(executing, [True])
        self.assertIn("乙的请求", replan)
        self.assertNotIn("甲的旧请求", replan)

    async def test_replacement_during_replan_discards_the_mixed_decision(self):
        a, b = event("甲的旧请求"), event("乙的请求", user_id=84, message_id=2)
        for incoming in (a, b):
            chat._note_direct_request(incoming)
        pending = [chat.PendingMessage(e.user_id, "成员", e.get_plaintext(), e, e._llm_group_order)
                   for e in (a, b)]

        async def plan(**kwargs):
            if not kwargs["replan"]:
                return chat.PlannerDecision(action="wait")
            if "甲的旧请求" in kwargs["current_message"]:
                chat._note_direct_request(event("甲的新请求", message_id=3))
                return chat.PlannerDecision(reason="旧计划")
            return chat.PlannerDecision(reason="只给乙")

        self.plan.side_effect = plan
        with (
            patch.object(chat.PlannerDecision, "wait_delay_seconds", new_callable=PropertyMock, return_value=0),
            patch.object(chat, "_reply_to_messages", AsyncMock()) as execute,
        ):
            await chat.handle_merged_chat(self.bot, 9701, pending)
            await asyncio.wait_for(chat.planner_wait_tasks[9701, frozenset({42, 84})], 2)
        execute.assert_awaited_once()
        self.assertEqual(execute.await_args.args[2], [pending[1]])
        self.assertEqual(execute.await_args.args[3].reason, "只给乙")
        self.assertFalse(chat.planner_wait_tasks)

    async def test_each_qq_face_reaches_both_planners_with_its_own_author(self):
        a, b = event(""), event("看", user_id=84, message_id=2)
        a.message = QQMessage(MessageSegment.face(14))
        b.message += MessageSegment.face(66)
        for incoming in (a, b):
            await chat.handle_chat(self.bot, incoming)
        await asyncio.wait_for(chat.aggregation_buffers[9701].task, 2)
        self.plan.assert_awaited_once()
        for text in (self.plan.await_args.kwargs["current_message"], self.model.await_args.args[0][-1].content):
            first, second = text.splitlines()
            self.assertIn("QQ:42】 [收到QQ表情：奖杯]", first)
            self.assertIn("QQ:84】 看 [收到QQ表情：举爪]", second)


class ToolEnvelopeTests(unittest.TestCase):
    def test_protocol_uses_live_tool_catalog_including_extensions(self):
        with patch.dict(tools.CAPABILITIES, {"demo2": object()}):
            for name in [*tools.CAPABILITIES, "send_meme"]:
                with self.subTest(name=name):
                    text = json.dumps({"name": name, "parameters": {"key": "value"}})
                    for envelope in (text, text[:-2], f"<{name}>{{}}</{name}>"):
                        self.assertEqual(clean_response(envelope), response_safety.INVALID_REPLY)

    def test_inline_protocol_examples_keep_explanation(self):
        for text in ("例如 `<function=x>` 后面是答案", "参数 <parameter=x> 在这里",
                     '普通示例 {"name":"read_web","arguments":{}}', '{"name":"Bob","arguments":[]}'):
            self.assertEqual(clean_response(model_adapters._strip_fake_tool_calls(text)), text)
        self.assertEqual(model_adapters._strip_fake_tool_calls("<tool_call>unfinished"), response_safety.INVALID_REPLY)
