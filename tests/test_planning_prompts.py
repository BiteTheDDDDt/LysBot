import unittest
from unittest.mock import AsyncMock, patch

import nonebot

nonebot.init()

from src.plugins.llm_chat import context_builder, models
from src.plugins.llm_chat.config import PERSONA
from src.plugins.llm_chat.conversation_style import GROUP_CHAT_STYLE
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
