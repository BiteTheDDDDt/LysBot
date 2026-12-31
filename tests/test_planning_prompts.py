import unittest
from unittest.mock import AsyncMock, patch

import nonebot

nonebot.init()

from src.plugins.llm_chat import context_builder, models
from src.plugins.llm_chat.config import PERSONA
from src.plugins.llm_chat.conversation_style import GROUP_CHAT_STYLE, build_rendering_handoff
from src.plugins.llm_chat.model_turn import _planning_background, _social_history
from src.plugins.llm_chat.persona import SYSTEM_RULES
from src.plugins.llm_chat.planner import PlannerDecision, ReplyPart
from src.plugins.llm_chat.qq_addressing import MessageTarget, QQAddressing
from src.plugins.llm_chat.reply_policy import select_reply_policy


class PlanningPromptTests(unittest.IsolatedAsyncioTestCase):
    async def prompts(self, *, meme=False, mode="sentence"):
        manager = models.ModelManager()
        decision = PlannerDecision(
            action="reply", reply_mode=mode, reason="接住刚才的主张",
            parts=[ReplyPart("text")] + ([ReplyPart("meme", topic="开心")] if meme else []),
            addressing=QQAddressing(reply_to=77, candidates=(MessageTarget(77, 42, "这件事", origin="current"),)),
        )
        policy = select_reply_policy(decision=decision)
        messages = await context_builder.build_context_messages(
            history=[], session_id="group_7", user_id=42, group_id=7, user_content="这件事",
            planner_decision=decision, reply_policy=policy, extra_system="会话信息",
            planned_meme={"topic": "开心", "description": "举着花束"} if meme else None,
        )
        calls = {}

        async def call(messages, **kwargs):
            calls[kwargs["role"]] = [m.content for m in messages]
            return models.ChatResponse("回复内容")

        with patch.object(manager, "_chat_impl", side_effect=call), patch.object(
            context_builder.memory_manager, "self_context", AsyncMock(return_value="当前状态")
        ):
            await manager.run_turn(messages, session_id="group_7", reply_policy=policy)
        return calls

    async def test_meme_and_role_instructions_have_separate_outputs(self):
        calls = await self.prompts(meme=True)
        plan, chat = ("\n".join(calls[key]) for key in ("planner", "chat"))
        for value in (PERSONA.prompt, PERSONA.appearance, "举着花束", "会话信息", "当前状态"):
            self.assertIn(value, plan)
            self.assertIn(value, chat)
        for value in (SYSTEM_RULES, GROUP_CHAT_STYLE, "不要输出 JSON", "只需要输出自然语言文字", "【本轮回复规则："):
            self.assertNotIn(value, plan)
            self.assertIn(value, chat)
        self.assertIn("接住刚才的主张", plan)
        self.assertIn("reply_to_message_id", plan)
        self.assertIn("尚未发送", plan)

    async def test_mode_changes_keep_the_same_system_prefix(self):
        normal = (await self.prompts())["planner"]
        detailed = (await self.prompts(mode="detailed"))["planner"]
        self.assertEqual(normal[:4], detailed[:4])
        self.assertIn("暂定 reply_mode=sentence", "\n".join(normal))
        self.assertIn("暂定 reply_mode=detailed", "\n".join(detailed))
        self.assertNotIn("本轮允许展开", "\n".join(detailed))

    async def test_chat_prefix_stable_across_modes_and_empty_requirements_omitted(self):
        for mode in ("tiny", "sentence", "detailed"):
            first = (await self.prompts(mode=mode))["chat"][0]
            self.assertTrue(first.startswith(context_builder.PERSONA_PROMPT.strip() + "\n\n" + GROUP_CHAT_STYLE))
            self.assertNotIn("暂定输出顺序", first)
        handoff = build_rendering_handoff("接梗", response_mode="social", requirements=[])
        self.assertNotIn("reply_requirements", handoff)

    async def test_linked_original_and_current_correction_survive_context_pressure(self):
        original = "报价" * 300 + "唯一条件" + "附件" * 400
        quote = MessageTarget(70, 20, "报价", source_id=5)
        request = MessageTarget(71, 42, "帮我问问", origin="current", quoted_message_id=70)
        decision = PlannerDecision(addressing=QQAddressing(candidates=(quote, request)))
        with patch.object(context_builder.config, "context_max_chars", 2000):
            messages = await context_builder.build_context_messages(
                history=[models.Message("user", original, source_id=5), models.Message("user", "长转发" * 900, source_id=6)],
                session_id="group_7", user_id=42, group_id=7, user_content=request.text,
                recent_context="更正，按300元", reply_policy=select_reply_policy(decision=decision),
                planner_decision=decision,
            )
        timeline = _planning_background(messages[1:-1], generation=0)
        self.assertIn(original, timeline.content)
        self.assertIn("更正，按300元", timeline.content)
        self.assertEqual(messages[-1].content, request.text)

    def test_oversized_last_history_message_remains_recoverable(self):
        original = models.Message("user", "长文开头" + "略" * 30000 + "最后一点", source_id=17)
        prompt = [models.Message("system", "规则"), original, models.Message("user", "上一篇说了什么")]
        with patch.object(context_builder.config, "agentic_search_enabled", True):
            bounded = context_builder.bound_context(prompt)
        projected = _planning_background(bounded[1:-1], generation=3).content
        for marker in ("长文开头", "最后一点", "h:3:messages:17"):
            self.assertIn(marker, projected)
        self.assertLess(len(projected), 1200)

    def test_older_recoverable_images_keep_caption_and_id_while_chat_keeps_speaker(self):
        photo = "[甲] 图片1（自动识别，仅作背景）: [图片引用:img_a] " + "风景" * 130 + "\n\n用户消息: 认得这里吗"
        rows = [
            models.Message("user", photo, name="甲", source_id=5, timestamp="2026-12-27T10:01:00.010121"),
            models.Message("assistant", "去过这里", model_spec="test:old", timestamp="2026-12-27T10:02:00.123456"),
        ]
        history = [context_builder._format_history_message(m) for m in rows]
        with patch.object(context_builder.config, "planner_context_messages", 1):
            compact = _planning_background(history, generation=2).content
            self.assertIn("风景", _planning_background(history).content)
        for text in ("认得这里吗", "图片引用:img_a", "h:2:messages:5", "10:02:00", "test:old"):
            self.assertIn(text, compact)
        self.assertNotIn("风景", compact)
        self.assertNotIn("123456", compact)
        chat = _social_history(history)[0].content
        for text in ("认得这里吗", "甲", "去过这里"):
            self.assertIn(text, chat)
        for text in ("test:old", "<time=", "风景"):
            self.assertNotIn(text, chat)
