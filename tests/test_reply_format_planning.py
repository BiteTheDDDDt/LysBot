import json
import unittest
from unittest.mock import AsyncMock, patch

import nonebot

nonebot.init()

from src.plugins.llm_chat import models
from src.plugins.llm_chat.agent_runner import current_run
from src.plugins.llm_chat.context_builder import turn_system
from src.plugins.llm_chat.conversation_style import GROUP_REPLY_FORMAT_GUIDANCE, plan_marker, unpack_plan
from src.plugins.llm_chat.planner import PlannerDecision, ReplyPart, _normalize_decision
from src.plugins.llm_chat.qq_addressing import QQAddressing
from src.plugins.llm_chat.reply_policy import ReplyPolicy, select_reply_policy
from test_tool_rounds import FakeToolMessage, make_response


class ReplyFormatPlanningTests(unittest.IsolatedAsyncioTestCase):
    async def test_long_reply_has_room_for_handoff_and_updates_time_on_chat_fallback(self):
        manager = models.ModelManager()
        planner, first, second = AsyncMock(), AsyncMock(), AsyncMock()

        async def plan(*args, **kwargs):
            run = current_run.get()
            self.assertEqual(run.render_reserve(), 40)
            self.assertEqual(run.research_reserve() - run.render_reserve(), 30)
            self.assertIn("answer_draft 留空", "".join(m.content for m in args[0]))
            return models.ChatResponse("按三个阶段交代主要变化")

        async def expire_attempt(*args, **kwargs):
            run = current_run.get()
            run.started_at -= 125
            run.render_started_at -= 125
            run.deadline -= 125
            raise RuntimeError("unavailable")

        planner.chat.side_effect = plan
        first.chat.side_effect = expire_attempt
        second.chat.return_value = models.ChatResponse("精简版完整答复")
        with (
            patch.object(models.config, "chat_turn_timeout", 180),
            patch.object(models.config, "llm_request_timeout", 120),
            patch.object(models.config, "agent_search_step_timeout", 30),
            patch.object(manager, "_resolve_candidates", side_effect=[
                ("openai:p", ["openai:p"]), ("openai:a", ["openai:a", "openai:b"]),
            ]),
            patch.object(manager, "get_or_build_adapter", side_effect=[planner, first, second]),
        ):
            result = await manager.run_turn([models.Message("user", "展开讲讲，写八百字")], session_id="group_7",
                                            reply_policy=ReplyPolicy(detailed=True))
        self.assertEqual(str(result), "精简版完整答复")
        messages = [a.chat.await_args.args[0] for a in (first, second)]
        for attempt in messages:
            self.assertIn("写八百字", attempt[-1].content)
            self.assertIn("保留用户指定的篇幅", "".join(m.content for m in attempt))
        self.assertIn("精简版本", "".join(m.content for m in messages[0]))
        self.assertIn("未指定字数时", "".join(m.content for m in messages[0]))
        self.assertIn("一个短段落", "".join(m.content for m in messages[1]))
        self.assertRegex("".join(m.content for m in messages[1]), r"约 (?:55|54) 秒")
        self.assertEqual(messages[0][-2], messages[1][-2])
        self.assertIn("render_ms", result.agent_run.turn_timing)

    async def test_long_code_uses_forward_unless_user_requests_text(self):
        from src.plugins.llm_chat.reply_documents import GroupForward, prepare_document

        manager = models.ModelManager()
        adapter = models.OpenAICompatibleAdapter("openai:test", "dummy", "https://example.test/v1", "test")
        self.addAsyncCleanup(adapter.client.close)
        body = "```python\n" + "print('hello')\n" * 450 + "```"
        answer = "这个版本可以直接运行\n\n" + body
        plan = {"response_mode": "factual", "verify_group_identity": False, "content": "交付代码"}
        for payload, requested, rendered, expected in (
            (body, None, answer, "forward"),
            (body, None, "一句足够", "text"),
            (body, "text", answer, "text"),
            (json.dumps(plan), None, answer, "forward"),
            (json.dumps({**plan, "reply_format": "text"}), None, answer, "forward"),
            (json.dumps({**plan, "reply_format": "forward"}), "text", answer, "text"),
            (json.dumps({**plan, "reply_format": "text"}), "markdown_card", answer, "markdown_card"),
        ):
            decision = _normalize_decision({"action": "reply", "requested_format": requested}, "silent")
            with (
                self.subTest(requested=requested, expected=expected),
                patch.object(manager, "_resolve_candidates", return_value=("openai:test", ["openai:test"])),
                patch.object(manager, "get_or_build_adapter", return_value=adapter),
                patch.object(adapter, "_create_completion", AsyncMock(side_effect=[
                    make_response(FakeToolMessage([], content=payload)),
                    make_response(FakeToolMessage([], content=rendered)),
                ])) as complete,
            ):
                result = await manager.run_turn([models.Message("user", "给我完整版本")], session_id="group_7",
                                                reply_policy=select_reply_policy(decision=decision))
                self.assertEqual(complete.await_count, 2)
                self.assertEqual(str(result), rendered)
                self.assertEqual(result.reply_policy.reply_format, expected)
                if expected == "forward":
                    lead, attachment = await prepare_document(result, expected, QQAddressing())
                    self.assertEqual(lead.text, "这个版本可以直接运行")
                    self.assertEqual(attachment.payload, GroupForward(body))

    async def test_long_group_report_underestimated_by_planner_keeps_sources_outside(self):
        from src.plugins.llm_chat.reply_documents import overflow_layout, prepare_document

        manager = models.ModelManager()
        adapter = models.OpenAICompatibleAdapter("openai:test", "dummy", "https://example.test/v1", "test")
        self.addAsyncCleanup(adapter.client.close)
        plan = json.dumps({"response_mode": "factual", "verify_group_identity": False,
                           "content": "比较几条路线", "reply_format": "text", "reply_mode": "detailed"})
        links = ["https://example.test/a", "https://example.test/b"]
        answer = "坐地铁最快\n\n" + "\n".join([f"- 线路 {i}，约 {10+i} 分钟" for i in range(20)] + links)
        self.assertLess(len(answer), 500)
        self.assertIsNone(overflow_layout("直达车快十分钟\n\n" + links[0]))
        for requested in (None, "text"):
            with (
                self.subTest(requested=requested),
                patch.object(manager, "_resolve_candidates", return_value=("openai:test", ["openai:test"])),
                patch.object(manager, "get_or_build_adapter", return_value=adapter),
                patch.object(adapter, "_create_completion", AsyncMock(side_effect=[
                    make_response(FakeToolMessage([], content=plan)),
                    make_response(FakeToolMessage([], content=answer)),
                ])) as complete,
            ):
                result = await manager.run_turn([models.Message("user", "比较一下")], session_id="group_7",
                                                reply_policy=ReplyPolicy(requested_format=requested))
                self.assertEqual(complete.await_count, 2)
                self.assertEqual(result.agent_run.reply_format_choice, "text")
                self.assertEqual(result.reply_policy.reply_format, requested or "markdown_card")
                self.assertEqual(str(result), answer)
                if not requested:
                    with patch("src.plugins.llm_chat.reply_documents.render_markdown_card", return_value=b"png") as draw:
                        doc, = await prepare_document(result, "markdown_card", QQAddressing(mention=55))
                    self.assertEqual([seg.data["qq"] for seg in doc.payload if seg.type == "at"], ["55"])
                    self.assertEqual([seg.type for seg in doc.payload[-2:]], ["image", "text"])
                    self.assertEqual(doc.payload[:-2].extract_plain_text().strip(), "坐地铁最快")
                    self.assertIn("线路 19", draw.call_args.args[0])
                    for link in links:
                        self.assertNotIn(link, draw.call_args.args[0])
                        self.assertIn(link, doc.payload[-1].data["text"])

    async def test_explicit_empty_silence_skips_fallback_and_chat_only_for_optional_turns(self):
        manager = models.ModelManager()
        adapter = models.OpenAICompatibleAdapter("openai:test", "dummy", "https://example.test/v1", "test")
        self.addAsyncCleanup(adapter.client.close)
        plan = {"response_mode": "social", "verify_group_identity": False, "content": "", "should_reply": False}
        self.assertIsNone(unpack_plan(json.dumps(plan)))
        for invalid in (True, "false", None):
            self.assertIsNone(unpack_plan(json.dumps({**plan, "should_reply": invalid}), allow_silence=True))
        for policy in (ReplyPolicy(scene="proactive"), ReplyPolicy(implicit_followup=True)):
            with (
                self.subTest(policy=policy),
                patch.object(manager, "_resolve_candidates", return_value=("openai:test", ["openai:test", "openai:other"])),
                patch.object(manager, "get_or_build_adapter", return_value=adapter),
                patch.object(adapter, "_create_completion", AsyncMock(return_value=
                    make_response(FakeToolMessage([], content=json.dumps(plan))))) as complete,
            ):
                result = await manager.run_turn([models.Message("user", "说完了")], session_id="group_7",
                                                reply_policy=policy)
                self.assertFalse(result.agent_run.should_reply)
                self.assertEqual(str(result), "")
                complete.assert_awaited_once()

    def test_format_is_optional_and_invalid_values_keep_the_answer(self):
        plan = {"response_mode": "factual", "verify_group_identity": False, "content": "事实依据"}
        self.assertEqual(unpack_plan(json.dumps(plan))["reply_format"], "text")
        self.assertEqual(unpack_plan(json.dumps(plan))["reply_format_choice"], "omitted")
        for value in ("text", None, "image", ["forward"]):
            parsed = unpack_plan(json.dumps({**plan, "reply_format": value}))
            self.assertEqual((parsed["reply_format"], parsed["content"]), ("text", "事实依据"))
            self.assertEqual(parsed["reply_format_choice"], "text" if value == "text" else "invalid")
        self.assertTrue(plan_marker('{"reply_format":"forward",'))

    async def test_group_plan_and_chat_produce_one_composite_without_extra_call(self):
        manager = models.ModelManager()
        adapter = models.OpenAICompatibleAdapter("openai:test", "dummy", "https://example.test/v1", "test")
        self.addAsyncCleanup(adapter.client.close)
        decision = PlannerDecision(parts=[ReplyPart("text"), ReplyPart("text")],
                                   addressing=QQAddressing(mention=123))
        policy = select_reply_policy(scene="multiuser", decision=decision)
        for fmt, body, hint in (
            ("markdown_card", "# 路线对比\n\n- A 线快十分钟\n\n[线路图](https://example.test/a)", "# 标题"),
            ("forward", "A 线快十分钟\n\n线路图 https://example.test/a", "合并转发"),
        ):
            payload = json.dumps({"response_mode": "factual", "verify_group_identity": False,
                                  "content": "A 线快十分钟", "reply_mode": "detailed",
                                  "reply_format": fmt, "text_parts": 2})
            answer = "赶时间就走 A 线\n\n" + body
            with (
                self.subTest(fmt=fmt),
                patch.object(manager, "_resolve_candidates", return_value=("openai:test", ["openai:test"])),
                patch.object(manager, "get_or_build_adapter", return_value=adapter),
                patch.object(adapter, "_create_completion", AsyncMock(side_effect=[
                    make_response(FakeToolMessage([], content=payload)),
                    make_response(FakeToolMessage([], content=answer)),
                ])) as complete,
            ):
                result = await manager.run_turn([
                    turn_system(policy, group=True, decision=decision),
                    models.Message("user", "比较一下两条路线"),
                ], session_id="group_7", reply_policy=policy)
                self.assertEqual(str(result), answer)
                self.assertEqual(result.reply_policy.reply_format, fmt)
                self.assertTrue(result.reply_policy.detailed)
                self.assertEqual(result.reply_policy.text_parts, 1)
                self.assertEqual(result.reply_policy.addressing.mentions, (123,))
                self.assertEqual(policy.reply_format, "text")
                planner, chat = [str(call.args[1]["messages"]) for call in complete.await_args_list]
                self.assertIn("暂定 reply_mode=sentence", planner)
                self.assertNotIn("尽量不超过60字", planner)
                self.assertIn("横向对比", planner)
                self.assertIn(hint, chat)
                self.assertIn("空一行", chat)
                self.assertEqual("每行写一个完整 URL" in chat, fmt == "markdown_card")
                for conflict in ("⟦at1⟧", "reply_format", "两句短话", "本轮发两条", "通常一句自然短话"):
                    self.assertNotIn(conflict, chat)

    async def test_format_is_confined_to_regular_group_text_turns(self):
        manager = models.ModelManager()
        meme = PlannerDecision(parts=[ReplyPart("text"), ReplyPart("meme", "开心")])
        for session, policy, required, eligible in (
            ("user_7", ReplyPolicy(), None, False),
            ("group_7", ReplyPolicy(), None, True),
            ("group_7", ReplyPolicy(scene="multiuser"), None, True),
            ("group_7", ReplyPolicy(scene="jrrp"), None, False),
            ("group_7", ReplyPolicy(scene="fact_check"), None, False),
            ("group_7", select_reply_policy(decision=meme), None, False),
            ("group_7", select_reply_policy(decision=PlannerDecision(parts=[])), None, False),
            ("group_7", ReplyPolicy(), "send_voice", False),
            ("group_7", ReplyPolicy(scene="poke"), None, True),
            ("group_7", ReplyPolicy(scene="proactive"), None, True),
        ):
            async def call(messages, **kwargs):
                if kwargs["role"] == "planner":
                    example = next(json.loads(line) for line in messages[0].content.splitlines()
                                   if line.startswith('{"response_mode"'))
                    self.assertEqual(example.get("reply_format"), "text|markdown_card|forward" if eligible else None)
                    self.assertEqual(GROUP_REPLY_FORMAT_GUIDANCE in [m.content for m in messages], eligible)
                    current_run.get().reply_format = "forward"
                    current_run.get().should_reply = True
                return models.ChatResponse("答复")

            with self.subTest(session=session, policy=policy, tool=required), patch.object(manager, "_chat_impl", side_effect=call):
                result = await manager.run_turn([models.Message("user", "测试")], session_id=session,
                                                reply_policy=policy, required_tool=required)
                self.assertEqual(result.reply_policy.reply_format, "forward" if eligible else "text")

    async def test_media_or_zero_text_after_planning_cannot_make_a_document(self):
        manager = models.ModelManager()
        for delivered, parts in ((True, 1), (False, 0)):
            async def call(messages, **kwargs):
                if kwargs["role"] == "planner":
                    current_run.get().media_delivered = delivered
                    current_run.get().reply_format = "markdown_card"
                    current_run.get().text_parts = parts
                return models.ChatResponse("补充")

            with patch.object(manager, "_chat_impl", side_effect=call):
                result = await manager.run_turn([models.Message("user", "还要文字说明")],
                                                session_id="group_7", reply_policy=ReplyPolicy())
            self.assertEqual(result.reply_policy.reply_format, "text")
