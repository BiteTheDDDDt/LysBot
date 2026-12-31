import asyncio
import json
import os
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, patch

import aiosqlite
import nonebot
from model_env import TEST_MODEL_ENV

nonebot.init()

from src.plugins.llm_chat import agent_runner, memory, models, status
from src.plugins.llm_chat.memory_schema import initialize_schema
from src.plugins.llm_chat.model_types import response_stage
from src.plugins.llm_chat.reply_policy import PROACTIVE_REPLY, ReplyPolicy, SocialReply


class StatusPathTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "history.db"
        self.db = await self.enterAsyncContext(aiosqlite.connect(path))
        await initialize_schema(self.db)
        self.enterContext(patch.object(agent_runner, "_runtime_path", path))
        self.enterContext(patch.object(memory.memory_manager, "_get_db", AsyncMock(return_value=self.db)))
        self.enterContext(patch.object(memory.memory_manager, "self_context", AsyncMock(return_value="")))
        self.manager = models.ModelManager()
        self.messages = [models.Message("user", "在吗")]

    async def stored_answer(self, response):
        async with self.db.execute(
            "SELECT state_json FROM agent_runs WHERE id=? AND status='complete'", (response.agent_run.id,)
        ) as cursor:
            return json.loads((await cursor.fetchone())[0])["final_answer"]

    async def test_interleaved_turns_persist_their_own_planning_and_rendering_candidates(self):
        both_planned = asyncio.Barrier(2)
        positions = {"group_1": {"planner": 2, "chat": 0}, "group_2": {"planner": 0, "chat": 1}}

        async def complete(messages, *, session_id, role, **kwargs):
            if role == "chat":
                await asyncio.wait_for(both_planned.wait(), timeout=5)
            return models.ChatResponse(
                "好", model_spec=f"openai:{session_id}-{role}", fallback_attempt=positions[session_id][role],
            )

        with patch.object(self.manager, "_chat_impl", side_effect=complete):
            first, second = await asyncio.gather(
                self.manager.run_turn(self.messages, session_id="group_1"),
                self.manager.run_turn(self.messages, session_id="group_2"),
            )
        for result, group in ((first, "group_1"), (second, "group_2")):
            expected = [
                {"spec": f"openai:{group}-{role}", "attempt": positions[group][role]} for role in ("planner", "chat")
            ]
            self.assertEqual(result.agent_run.model_path, expected)
            self.assertEqual((await self.stored_answer(result))["model_path"], expected)

    async def test_global_positions_include_session_override_and_repeated_specs(self):
        adapter = AsyncMock()
        adapter.chat.side_effect = [
            RuntimeError("failed"), models.ChatResponse("计划"),
            RuntimeError("failed"), RuntimeError("failed"), RuntimeError("failed"), models.ChatResponse("好"),
        ]
        with (
            patch.dict(os.environ, {**TEST_MODEL_ENV, "MODEL_CHAT": "openai:test-fallback | openai:b"}, clear=True),
            patch.object(models, "provider_configured", return_value=True),
            patch.object(self.manager, "get_or_build_adapter", return_value=adapter),
            patch.object(models, "start_call"), patch.object(models, "finish_call"),
            patch.object(status.usage_db, "recent_candidates", AsyncMock(return_value=[])),
        ):
            answer = await self.manager.run_turn(self.messages, model="openai:private", session_id="group_1")
            await answer.agent_run.deliver("好", AsyncMock(return_value={"message_id": 21}))
            snapshot = await status.status_snapshot(12, 34, 1)
        self.assertEqual(snapshot["path"]["stages"], [
            {"spec": "openai:test-fallback", "attempt": 1, "count": 2, "global_slot": 1},
            {"spec": "openai:test-fallback", "attempt": 3, "count": 4, "global_slot": 1},
        ])

    async def test_direct_social_handoff_preserves_participation_and_decision_stage(self):
        stage = response_stage(models.ChatResponse("参与", role="participation", model_spec="openai:light"))
        self.assertEqual(stage, {"spec": "openai:light", "attempt": 0, "role": "participation"})
        for first in (stage, {**stage, "decision": True}):
            with self.subTest(first=first), patch.object(
                self.manager, "_chat_impl", return_value=models.ChatResponse("好", model_spec="openai:chat"),
            ) as render:
                response = await self.manager.run_turn(
                    self.messages, session_id="group_1", reply_policy=ReplyPolicy(social_reply=SocialReply("接话", first)),
                )
                render.assert_awaited_once()
                self.assertEqual((await self.stored_answer(response))["model_path"],
                                 [first, {"spec": "openai:chat", "attempt": 0}])

    async def test_only_final_delivery_with_receipt_can_publish_this_sessions_path(self):
        since = datetime.now().astimezone() - timedelta(hours=24)
        run = agent_runner.AgentRunner("group_1")
        run.model_path = [{"spec": "openai:plan", "attempt": 0}, {"spec": "openai:chat", "attempt": 1}]
        run.memory_generation = 0
        await run.deliver("进度", AsyncMock(return_value={"message_id": 87}))
        await run.finish("complete", "好了")
        self.assertIsNone(await status.last_reply_path("group_1", since))
        with self.assertRaises(agent_runner.DeliveryUncertain):
            await run.deliver("发失败了", AsyncMock(return_value={}))
        self.assertIsNone(await status.last_reply_path("group_1", since))
        await run.deliver("好了", AsyncMock(return_value={"message_id": -88}))
        path = await status.last_reply_path("group_1", since)
        self.assertEqual(path["stages"], run.model_path)
        self.assertIsNone(await status.last_reply_path("group_2", since))
        self.assertIsNone(await status.last_reply_path("group_1", since + timedelta(days=2)))

    async def test_listening_and_media_only_have_no_successful_text_path(self):
        for media in (False, True):
            async def plan(messages, *, media=media, **kwargs):
                run = agent_runner.current_run.get()
                run.should_reply = media
                run.media_delivered = media
                return models.ChatResponse("已规划", model_spec="openai:plan")

            with self.subTest(media=media), patch.object(self.manager, "_chat_impl", side_effect=plan) as call:
                result = await self.manager.run_turn(
                    self.messages, session_id="group_1", reply_policy=PROACTIVE_REPLY, media_followup=False,
                )
                call.assert_awaited_once()
                self.assertEqual(result, "")
                self.assertIsNone((await self.stored_answer(result)).get("model_path"))

    async def test_empty_render_does_not_create_a_successful_path(self):
        responses = [
            models.ChatResponse("已规划", model_spec="openai:plan"),
            models.ChatResponse("  ", model_spec="openai:chat"),
        ]
        with patch.object(self.manager, "_chat_impl", side_effect=responses):
            result = await self.manager.run_turn(self.messages, session_id="group_1")
        self.assertIsNone((await self.stored_answer(result)).get("model_path"))
