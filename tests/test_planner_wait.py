import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import nonebot


nonebot.init()

from src.plugins.llm_chat import chat, planner, proactive
from src.plugins.llm_chat.planner import PlannerDecision
from src.plugins.llm_chat.qq_addressing import MessageTarget


class PlannerWaitTests(unittest.IsolatedAsyncioTestCase):
    def test_wait_delay_is_clamped_to_120_seconds(self):
        with (
            patch.object(planner.config, "planner_wait_default_seconds", 8),
            patch.object(planner.config, "planner_wait_max_seconds", 120),
        ):
            explicit = planner._normalize_decision(
                {"action": "wait", "wait_seconds": 999},
                "reply",
            )
            defaulted = planner._normalize_decision(
                {"action": "wait", "wait_seconds": 0},
                "reply",
            )

        self.assertEqual(explicit.wait_seconds, 120)
        self.assertEqual(explicit.wait_delay_seconds, 120)
        self.assertEqual(defaulted.wait_delay_seconds, 8)

    async def test_passive_wait_replans_with_latest_context_then_replies(self):
        event = SimpleNamespace(group_id=77, user_id=42, to_me=True, get_plaintext=lambda: "先等等")
        pending = chat.PendingMessage(42, "甲", "先等等", event)
        with (
            patch.object(chat.config, "enable_reply_judge", True),
            patch.object(chat.asyncio, "sleep", AsyncMock()),
            patch.object(planner, "_resolve_planner_context", side_effect=["第一轮", "用户2: 后续补充"]),
            patch.object(planner, "_request_action", side_effect=[
                {"action": "wait", "wait_seconds": 15}, {"action": "reply"},
            ]) as plan,
            patch.object(chat, "_reply_to_messages", AsyncMock()) as handle,
        ):
            await chat.handle_merged_chat(object(), 77, [pending])
            await chat.planner_wait_tasks[77, frozenset({42})]
        self.assertEqual(plan.await_count, 2)
        self.assertIn("用户2: 后续补充", plan.await_args.args[0])
        handle.assert_awaited_once()
        self.assertEqual(handle.await_args.args[-1].action, "reply")
        self.assertNotIn((77, frozenset({42})), chat.planner_wait_tasks)

    async def test_repeated_wait_stops_at_replan_limit(self):
        event = SimpleNamespace(group_id=78, user_id=42, to_me=True, get_plaintext=lambda: "等等")
        pending = chat.PendingMessage(42, "甲", "等等", event)
        key = (78, frozenset({42}))
        with (
            patch.object(chat.config, "enable_reply_judge", True),
            patch.object(chat.config, "planner_wait_max_replans", 2),
            patch.object(chat.asyncio, "sleep", AsyncMock()),
            patch.object(chat, "plan_chat_action", AsyncMock(return_value=PlannerDecision(action="wait"))) as plan,
            patch.object(chat, "_reply_to_messages", AsyncMock()) as handle,
            patch.object(chat, "end_wait", AsyncMock()) as ended,
        ):
            await chat.handle_merged_chat(object(), 78, [pending])
            # Zero-delay replans can finish before this test task resumes.
            tasks = 0
            while key in chat.planner_wait_tasks:
                tasks += 1
                self.assertLessEqual(tasks, 2)
                await chat.planner_wait_tasks[key]
        self.assertEqual(plan.await_count, 3)
        self.assertNotIn(key, chat.planner_wait_tasks)
        ended.assert_awaited_once()
        self.assertEqual(ended.await_args.args[-1], "not_sent")
        handle.assert_not_awaited()

    async def test_shutdown_drains_waiting_proactive_tasks(self):
        manager = proactive.ProactiveManager()
        started = asyncio.Event()
        finished = asyncio.Event()

        async def waiting():
            try:
                started.set()
                await asyncio.Event().wait()
            finally:
                finished.set()

        task = asyncio.create_task(waiting())
        manager._wait_tasks[79] = task
        await started.wait()
        await manager.close_waits()
        self.assertTrue(task.cancelled())
        self.assertTrue(finished.is_set())
        self.assertFalse(manager._wait_tasks)

    async def test_proactive_wait_schedules_a_fresh_planner_pass(self):
        manager = proactive.ProactiveManager()
        gate = asyncio.Event()

        async def gated_sleep(_delay):
            await gate.wait()
        plan = AsyncMock(side_effect=[PlannerDecision(action='wait', wait_seconds=10), PlannerDecision(action='silent')])
        targets = (MessageTarget(31, 101, '群友还在分段输入', origin='current', mentioned_user_ids=(202,)),)
        with patch.object(proactive.config, 'enable_proactive', True), patch.object(proactive.config, 'planner_wait_max_seconds', 120), patch.object(proactive.config, 'planner_wait_max_replans', 3), patch.object(manager, 'is_on_cooldown', return_value=False), patch.object(manager, 'is_on_planner_cooldown', return_value=False), patch.object(proactive, 'plan_chat_action', plan), patch.object(proactive.asyncio, 'sleep', side_effect=gated_sleep):
            result = await manager.try_proactive(SimpleNamespace(self_id='999'), group_id=79, message='群友还在分段输入',
                                                 user_id=101, current_targets=targets)
            self.assertFalse(result)
            wait_task = manager._wait_tasks[79]
            gate.set()
            await wait_task
        self.assertEqual(plan.await_count, 2)
        self.assertIs(plan.await_args_list[1].kwargs['current_targets'], targets)
        self.assertEqual(plan.await_args_list[1].kwargs['recent_context'], '用户101: 群友还在分段输入')
        self.assertNotIn(79, manager._wait_tasks)


if __name__ == "__main__":
    unittest.main()
