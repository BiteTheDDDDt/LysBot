"""Planner routing boundaries, with the real model-turn bookkeeping and no network."""
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import nonebot

nonebot.init()

from src.plugins.llm_chat import agent_runner, openai_decisions, participation, planner, proactive
from src.plugins.llm_chat.context_builder import build_context_messages
from src.plugins.llm_chat.models import ChatResponse, Message, ModelManager
from src.plugins.llm_chat.qq_addressing import MessageTarget
from src.plugins.llm_chat.reply_policy import select_reply_policy


class PlannerRouteTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(patch.multiple(planner.config, openai_api_key="test", planner_decision_model="openai:example"))
        self.enterContext(patch.dict(participation.participation_router._paused_until, clear=True))
        self.choose = self.enterContext(patch.object(openai_decisions, "choose", AsyncMock()))
        self.plan = AsyncMock()
        self.enterContext(patch.object(planner, "model_manager", SimpleNamespace(chat=self.plan)))
        self.enterContext(patch.object(planner.memory_manager, "self_context", AsyncMock(return_value="")))
        self.enterContext(patch.object(planner, "_resolve_planner_context", AsyncMock(return_value="甲刚提到午饭")))
        self.enterContext(patch.object(proactive.proactive_manager, "get_recent_targets", return_value=[]))
        self.enterContext(patch.object(agent_runner, "_runtime_path", None))
        self.plan.return_value = '{"action":"reply","parts":["text"],"reason":"在继续问"}'

    async def followup(self, **kwargs):
        return await planner.plan_chat_action(**({
            "group_id": 7, "session_id": "group_7", "current_message": "下午几点开会",
            "followup_anchors": (31,), "followup_context": "Bot 刚才说饭店还开着",
            "is_direct": False, "current_source_ids": (56,),
        } | kwargs))

    async def test_only_clear_unrelated_followups_end_early(self):
        self.choose.return_value = ("silent", .98)
        self.assertEqual((await self.followup()).action, "silent")
        self.plan.assert_not_awaited()
        args = self.choose.await_args.kwargs
        self.assertEqual(set(args["options"]), {"silent", "plan"})
        self.assertEqual(args["caller"], "planner:passive:followup")
        for text in ("甲刚提到午饭", "饭店还开着", "几点开会"):
            self.assertIn(text, args["context"])
        for answer in (("silent", .52), ("plan", .99), ("reply", .99)):
            self.choose.return_value = answer
            decision = await self.followup(current_message="那还去吃吗")
            self.assertEqual((decision.action, decision.followup_anchor), ("reply", 31))
        self.assertEqual(self.plan.await_count, 3)

    async def test_ambiguous_threads_and_direct_tasks_go_to_planner(self):
        for extra in (dict(is_direct=True), dict(replan=True), dict(has_images=True),
                      dict(followup_anchors=(11, 31)), dict(current_source_ids=(56, 57)),
                      dict(current_targets=(MessageTarget(12, 3, "这句", quoted_message_id=43),))):
            self.assertEqual((await self.followup(**extra)).action, "reply")
        self.choose.assert_not_awaited()

    async def test_tiny_is_not_a_shortcut_and_tools_or_targeting_keep_the_execution_stage(self):
        base = {"action": "reply", "parts": ["text"], "reply_mode": "tiny", "reason": "接一下梗"}
        target = MessageTarget(51, 11, "这下好了", origin="current")
        for change in (dict(route=None), dict(parts=["image"]), dict(parts=["text", "meme"]),
                       dict(reply_mode="detailed"), dict(requested_format="markdown_card"),
                       dict(reply_to_message_id=51), dict(mention_user_ids=[11])):
            with self.subTest(change=change):
                self.plan.return_value = json.dumps(dict(base, route="chat") | change)
                decision = await planner.plan_chat_action(session_id="group_7", group_id=7,
                    current_message=target.text, current_targets=(target,))
                self.assertIsNone(decision.social_reply)

    async def test_social_turn_keeps_real_models_and_receipt_without_executing_tools(self):
        choice = ChatResponse(json.dumps({"action": "reply", "parts": ["text"], "route": "chat",
                              "reply_mode": "tiny", "reason": "顺着开店的梗", "_stage": {"spec": "fake"}}),
                              model_spec="openai:judge", fallback_attempt=1)
        choice.candidate_count = 2
        self.plan.return_value = choice
        self.choose.return_value = ("plan", .96)
        decision = await self.followup(current_message="那你来开店")
        policy = select_reply_policy(decision=decision)
        self.assertIsNotNone(policy.social_reply)
        messages = await build_context_messages(history=[], session_id="group_7", user_id=11, group_id=7,
            user_content="那你来开店", planner_decision=decision, reply_policy=policy)
        manager = ModelManager()
        with patch.object(manager, "_chat_impl", AsyncMock(return_value=ChatResponse(
                "开业", model_spec="openai:writer"))) as call:
            answer = await manager.run_turn(messages, session_id="group_7", caller="chat:reply", reply_policy=policy)
        call.assert_awaited_once()
        self.assertEqual(call.await_args.kwargs["caller"], "chat:reply:social")
        self.assertEqual(call.await_args.kwargs["role"], "chat")
        self.assertFalse(call.await_args.kwargs.get("tools_enabled"))
        self.assertIn("顺着开店的梗", "\n".join(m.content for m in call.await_args.args[0]))
        run = answer.agent_run
        self.assertEqual(run.response_mode, "social")
        self.assertEqual(run.model_path, [{"spec": "openai:judge", "attempt": 1, "count": 2},
                                          {"spec": "openai:writer", "attempt": 0}])
        self.assertNotIn("delivered_at", run.final_answer)
        await run.deliver(str(answer), AsyncMock(return_value={"message_id": 9}))
        self.assertIn("delivered_at", run.final_answer)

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
