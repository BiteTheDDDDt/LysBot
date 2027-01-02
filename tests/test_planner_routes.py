"""Planner routing boundaries, with the real model-turn bookkeeping and no network."""
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import nonebot

nonebot.init()

from src.plugins.llm_chat import agent_runner, followups, openai_decisions, participation, planner, proactive
from src.plugins.llm_chat.context_builder import build_context_messages
from src.plugins.llm_chat.models import ChatResponse, Message, ModelManager
from src.plugins.llm_chat.qq_addressing import MessageTarget
from src.plugins.llm_chat.reply_policy import select_reply_policy


class PlannerRouteTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(patch.multiple(planner.config, openai_api_key="test", planner_decision_model="openai:example"))
        self.enterContext(patch.dict(participation.participation_router._paused_until, clear=True))
        self.choose = self.enterContext(patch.object(openai_decisions, "choose", AsyncMock()))
        self.prior = followups.Window(1, "Bot 刚才说饭店还开着", request_start=11)
        self.plan = AsyncMock()
        self.enterContext(patch.object(planner, "model_manager", SimpleNamespace(chat=self.plan)))
        self.enterContext(patch.object(planner.memory_manager, "self_context", AsyncMock(return_value="")))
        self.enterContext(patch.object(planner, "_resolve_planner_context", AsyncMock(return_value="甲刚提到午饭")))
        self.enterContext(patch.object(proactive.proactive_manager, "get_recent_targets", return_value=[]))
        self.enterContext(patch.object(agent_runner, "_runtime_path", None))
        self.plan.return_value = '{"action":"reply","parts":["text"],"responding_to":"bot"}'

    async def followup(self, **kwargs):
        return await planner.plan_chat_action(**({
            "group_id": 7, "session_id": "group_7", "current_message": "下午几点开会",
            "followup": followups.Options.collect([(3, (self.prior,))]),
            "is_direct": False, "current_source_ids": (56,),
        } | kwargs))

    async def test_followup_relevance_and_action_share_one_call(self):
        self.plan.return_value = '{"action":"silent","reason":"另一段对话"}'
        self.assertEqual((await self.followup()).action, "silent")
        self.plan.assert_awaited_once()
        self.assertEqual(self.plan.await_args.kwargs["caller"], "planner:passive:followup")
        self.assertEqual(self.plan.await_args.kwargs["role"], "planner")
        for text in ("甲刚提到午饭", "饭店还开着", "几点开会"):
            self.assertIn(text, self.plan.await_args.args[0][0].content)
        self.plan.return_value = '{"action":"reply","parts":["text"],"responding_to":"bot","reason":"在继续问"}'
        decision = await self.followup(current_message="那还去吃吗")
        self.assertEqual((decision.action, decision.followup_anchor), ("reply", self.prior))
        self.assertEqual(self.plan.await_count, 2)
        self.choose.assert_not_awaited()

    async def test_qq_destination_does_not_establish_an_implicit_followup(self):
        target = MessageTarget(51, 11, "这下好了", origin="current")
        base = {"action": "reply", "reply_mode": "tiny", "parts": ["text"], "route": "chat",
                "reply_to_message_id": 51}
        for extra in ({}, {"followup_anchor_id": 31}, {"responding_to": "B99"},
                      {"action": "close"}, {"action": "poke"}, {"action": "wait"}, {"parts": ["image"]}):
            with self.subTest(extra=extra):
                self.plan.return_value = json.dumps(base | extra)
                decision = await self.followup(current_targets=(target,))
                self.assertEqual(decision.action, "silent")
                self.assertIsNone(decision.social_reply)
                self.assertIsNone(decision.followup_anchor)
                self.assertFalse(decision.parts)
        prompt = self.plan.await_args.args[0][0].content
        schema = json.loads(next(line for line in prompt.splitlines() if line.startswith('{"responding_to"')))
        self.assertEqual(list(schema)[:2], ["responding_to", "action"])
        structured = self.plan.await_args.kwargs["output_schema"]
        self.assertEqual(list(structured["properties"])[:2], ["responding_to", "action"])
        self.assertNotIn("current 待回应", prompt)
        self.assertNotIn("followup_anchor_id", schema)
        self.plan.return_value = json.dumps(base)
        direct = await self.followup(current_targets=(target,), is_direct=True, followup=None)
        self.assertEqual(direct.action, "reply")
        self.assertIsNotNone(direct.social_reply)
        self.assertNotIn("responding_to", self.plan.await_args.args[0][0].content)

    async def test_ambiguous_threads_and_direct_tasks_go_to_planner(self):
        for extra in (dict(is_direct=True), dict(replan=True), dict(has_images=True),
                      dict(current_source_ids=(56, 57)),
                      dict(current_targets=(MessageTarget(12, 3, "这句", quoted_message_id=43),))):
            self.assertEqual((await self.followup(**extra)).action, "reply")
        self.choose.assert_not_awaited()

    async def test_candidate_excerpts_follow_thread_boundaries_unless_explicitly_quoted(self):
        targets = [
            MessageTarget(42, 1, "无关旧话题", source_id=7),
            MessageTarget(43, 2, "本轮引用的旧话", source_id=8),
            MessageTarget(44, 3, "线程内发言", source_id=11),
            MessageTarget(45, 4, "未落库发言"),
        ]
        with (
            patch.object(proactive.proactive_manager, "get_recent_targets", return_value=targets),
        ):
            self.plan.return_value = '{"action":"reply","responding_to":"bot","reply_hint":[42,43,44]}'
            decision = await self.followup(current_targets=(
                MessageTarget(51, 11, "这句呢", origin="current", quoted_message_id=43),
                MessageTarget(43, 2, "本轮引用的旧话", origin="quoted"),
            ))
        prompt = self.plan.await_args.args[0][0].content
        self.assertNotIn("无关旧话题", prompt)
        for text in ("本轮引用的旧话", "线程内发言", "未落库发言"):
            self.assertIn(text, prompt)
        self.assertEqual([t.message_id for t in decision.reply_hint], [43, 44])
        self.assertEqual(decision.reply_hint[0].source_id, 8)

    async def test_tiny_is_not_a_shortcut_and_tools_or_targeting_keep_the_execution_stage(self):
        base = {"action": "reply", "parts": ["text"], "reply_mode": "tiny", "reason": "接一下梗"}
        target = MessageTarget(51, 11, "这下好了", origin="current")
        for change in (dict(route=None), dict(parts=["image"]), dict(parts=["text", "meme"]),
                       dict(reply_mode="detailed"), dict(requested_format="markdown_card"),
                       dict(required_tool="search_web"), dict(mention_user_ids=[11])):
            with self.subTest(change=change):
                self.plan.return_value = json.dumps(dict(base, route="chat") | change)
                decision = await planner.plan_chat_action(session_id="group_7", group_id=7,
                    current_message=target.text, current_targets=(target,))
                self.assertIsNone(decision.social_reply)

    async def test_single_recipient_delivery_does_not_need_an_execution_planner(self):
        speaker = MessageTarget(51, 11, "这下好了", origin="current", mentioned_user_ids=(77,))
        bot = MessageTarget(None, 77, "机器人", origin="mentioned")
        other = MessageTarget(42, 12, "顺便一提", source_id=10)
        base = {"action": "reply", "reply_mode": "tiny", "parts": ["text"], "route": "chat"}
        with patch.object(proactive.proactive_manager, "get_recent_targets", return_value=[other]):
            for targets, extra, social in (
                ((speaker, bot), {}, True),
                ((speaker, bot), {"reply_to_message_id": 51, "audience_user_ids": [11]}, True),
                ((speaker, bot), {"reply_to_message_id": 42}, False),
                ((speaker, bot), {"audience_user_ids": [12]}, False),
                ((speaker, bot), {"handoff_user_ids": [12]}, False),
                ((speaker, bot), {"handoff_user_ids": [33]}, False),
                ((speaker, bot), {"reply_hint": [42]}, False),
                ((speaker, MessageTarget(None, 12, "另一个人", origin="mentioned")), {}, False),
                ((MessageTarget(51, 11, "看看", origin="current", mentioned_user_ids=(12,)),), {}, False),
                ((MessageTarget(51, 11, "看看", origin="current", quoted_message_id=42),), {}, False),
            ):
                with self.subTest(extra=extra, targets=targets):
                    self.plan.return_value = json.dumps(base | extra)
                    decision = await planner.plan_chat_action(
                        session_id="group_7", group_id=7, bot_self_id="77", current_message=speaker.text,
                        current_targets=targets,
                    )
                    self.assertEqual(bool(decision.social_reply), social)
                    if social:
                        self.assertEqual(decision.addressing.reply_to, extra.get("reply_to_message_id"))

    async def test_social_turn_keeps_real_models_and_receipt_without_executing_tools(self):
        choice = ChatResponse(json.dumps({"action": "reply", "parts": ["text"], "route": "chat", "responding_to": "bot",
                              "reply_mode": "tiny", "reason": "顺着开店的梗", "_stage": {"spec": "fake"}}),
                              model_spec="openai:judge", fallback_attempt=1)
        choice.candidate_count = 2
        self.plan.return_value = choice
        self.choose.return_value = ("plan", .96)
        decision = await self.followup(current_message="那你来开店")
        policy = select_reply_policy(decision=decision)
        self.assertIsNotNone(policy.social_reply)
        messages = await build_context_messages(history=[], session_id="group_7", user_id=11, group_id=7,
            user_content="那你来开店", recent_context="本轮接的是这条 Bot 发言：店面空着呢",
            planner_decision=decision, reply_policy=policy)
        manager = ModelManager()
        with patch.object(manager, "_chat_impl", AsyncMock(return_value=ChatResponse(
                "开业", model_spec="openai:writer"))) as call:
            answer = await manager.run_turn(messages, session_id="group_7", caller="chat:reply", reply_policy=policy)
        call.assert_awaited_once()
        self.assertEqual(call.await_args.kwargs["caller"], "chat:reply:social")
        self.assertEqual(call.await_args.kwargs["role"], "chat")
        self.assertFalse(call.await_args.kwargs.get("tools_enabled"))
        rendered = "\n".join(m.content for m in call.await_args.args[0])
        self.assertIn("店面空着呢", rendered)
        self.assertIn("那你来开店", rendered)
        self.assertNotIn("顺着开店的梗", rendered)
        run = answer.agent_run
        self.assertEqual(run.planning_result, "顺着开店的梗")
        self.assertEqual(run.response_mode, "social")
        self.assertEqual(run.model_path, [{"spec": "openai:judge", "attempt": 1, "count": 2},
                                          {"spec": "openai:writer", "attempt": 0}])
        self.assertNotIn("delivered_at", run.final_answer)
        await run.deliver(str(answer), AsyncMock(return_value={"message_id": 9}))
        self.assertIn("delivered_at", run.final_answer)

    async def test_media_intro_uses_ready_content_and_plain_history(self):
        from src.plugins.llm_chat import tools

        manager = ModelManager()
        decision = planner._normalize_decision({"action": "reply", "parts": ["text", "voice"]}, "reply")
        policy = select_reply_policy(decision=decision)
        voice = tools.format_sent_voice_for_memory(
            {"text": "昨天的台词", "model": "private:model", "voice": "speaker", "emotion": "neutral"})
        image = tools.format_sent_image_for_memory(
            {"description": "一颗小行星", "model": "private:draw", "prompt": "旧绘图指令"})
        messages = await build_context_messages(
            session_id="group_7", user_id=11, group_id=7,
            history=[Message("assistant", voice, source_id=1, timestamp="2027-01-01T22:08:00"),
                     Message("assistant", image + "\n配图说明", source_id=2, model_spec="private:chat")],
            user_content="上条太短，再来一版吧", planner_decision=decision, reply_policy=policy)

        async def complete(batch, *, role, caller, **kwargs):
            runner = agent_runner.current_run.get()
            text = "\n".join(m.content for m in batch)
            if role == "planner":
                self.assertIn("private:model", text)
                self.assertIn("private:chat", text)
                await runner.render_media_intro("今天新合成的台词")
                runner.media_delivered = True
                return ChatResponse("")
            self.assertTrue(caller.endswith(":intro"))
            self.assertFalse(any(m.role == "assistant" for m in batch))
            for phrase in ("昨天的台词", "一颗小行星", "配图说明", "今天新合成的台词", "上条太短"):
                self.assertIn(phrase, text)
            for marker in ("实际台词：", "【生成语音", "历史回复的文本模型", "private:", "旧绘图指令", "<time="):
                self.assertNotIn(marker, text)
            return ChatResponse("这版长一点")

        with patch.object(manager, "_chat_impl", side_effect=complete) as call:
            await manager.run_turn(messages, session_id="group_7", reply_policy=policy,
                                   required_tool="send_voice", media_followup=False)
        self.assertEqual(call.await_count, 2)

    async def test_regular_renderer_still_sees_the_original_behind_a_thread_pointer(self):
        manager = ModelManager()
        messages = [Message("user", "同批补充：按300元", is_reference=True, context_section="thread"),
                    Message("user", "[同批补充]"), Message("user", "预算呢")]

        async def complete(batch, *, role, **kwargs):
            runner = agent_runner.current_run.get()
            if role == "planner":
                runner.response_mode = "mixed"
                return ChatResponse("按约定回答")
            self.assertEqual("\n".join(m.content for m in batch).count("按300元"), 1)
            return ChatResponse("按300元")

        with patch.object(manager, "_chat_impl", side_effect=complete):
            answer = await manager.run_turn(messages, session_id="group_7")
        self.assertEqual(answer, "按300元")

    async def test_direct_and_followup_reactions_share_tiny_guidance_in_both_planners(self):
        from src.plugins.llm_chat.reply_policy import REPLY_MODE_GUIDANCE

        manager = ModelManager()
        for direct in (True, False):
            with self.subTest(direct=direct):
                self.plan.return_value = json.dumps({"action": "reply", "parts": ["text"],
                    "reason": "对上一句表示惊讶", "reply_mode": "sentence", "responding_to": "bot"})
                decision = await self.followup(current_message="真的假的", is_direct=direct)
                prompt = self.plan.await_args.args[0][0].content
                self.assertIn(REPLY_MODE_GUIDANCE, prompt)
                self.assertIn("优先 tiny", prompt)
                self.assertIn("按原话和依据判断", prompt)
                policy = select_reply_policy(decision=decision)
                messages = await build_context_messages(history=[], session_id="group_7", user_id=11,
                    group_id=7, user_content="真的假的", planner_decision=decision, reply_policy=policy)

                async def complete(batch, *, role, **kwargs):
                    text = "\n".join(m.content for m in batch if m.role == "system")
                    if role == "planner":
                        self.assertIn(REPLY_MODE_GUIDANCE, text)
                        run = agent_runner.current_run.get()
                        run.response_mode, run.reply_mode, run.text_parts = "social", "tiny", 2
                        return ChatResponse("跟着惊讶")
                    self.assertIn("不带标点符号", text)
                    self.assertEqual(text.count("【本轮回复规则"), 1)
                    for conflict in ("通常一句自然短话", "本轮发两条", "确需长文", "完成理解与核查",
                                     "认真问答保留必要来源", "可以在消息内分段"):
                        self.assertNotIn(conflict, text)
                    return ChatResponse("嚯")

                with patch.object(manager, "_chat_impl", side_effect=complete):
                    result = await manager.run_turn(messages, session_id="group_7", reply_policy=policy)
                self.assertTrue(result.reply_policy.tiny)
                self.assertEqual(result.reply_policy.text_parts, 1)
                self.assertEqual(str(result), "嚯")

    async def test_factual_followup_can_check_the_previous_answer_without_replaying_history(self):
        manager = ModelManager()
        messages = [Message("assistant", "更早的无关话题"),
                    Message("user", "本轮接的是这条 Bot 发言：周末有两班", is_reference=True, context_section="thread"),
                    Message("assistant", "[接话原句]"), Message("user", "我问的是周六")]

        async def complete(batch, *, role, **kwargs):
            if role == "planner":
                agent_runner.current_run.get().response_mode = "factual"
                return ChatResponse("只补充周六的班次")
            rendered = "\n".join(m.content for m in batch)
            self.assertEqual(rendered.count("周末有两班"), 1)
            self.assertNotIn("更早的无关话题", rendered)
            self.assertIn("我问的是周六", rendered)
            return ChatResponse("周六一班")

        with patch.object(manager, "_chat_impl", side_effect=complete):
            await manager.run_turn(messages, session_id="group_7",
                                   reply_policy=select_reply_policy(implicit_followup=True))
