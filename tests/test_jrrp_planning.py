from datetime import datetime, timezone
import json
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

import nonebot
nonebot.init()
from src.plugins.llm_chat import agent_runner, commands, daily_luck, models, tools
from test_tool_rounds import FakeToolMessage, make_response, make_tool_call


class DailyLuckTests(unittest.TestCase):
    def test_score_rolls_over_at_beijing_midnight(self):
        # UTC instants bracket Beijing midnight, the old 20:00 boundary and the next midnight.
        for instant, expected in (
            ("2024-12-31 15:59:59", 12),
            ("2024-12-31 16:00:00", 92),
            ("2025-01-01 11:59:59", 92),
            ("2025-01-01 12:00:00", 92),
            ("2025-01-01 15:59:59", 92),
            ("2025-01-01 16:00:00", 56),
        ):
            with self.subTest(utc=instant), patch.object(daily_luck, "datetime") as clock:
                clock.now.side_effect = datetime.fromisoformat(instant).replace(tzinfo=timezone.utc).astimezone
                self.assertEqual(daily_luck.daily_luck_score(101), expected)

    def test_explicit_day_still_uses_the_same_score(self):
        with patch.object(daily_luck, "datetime") as clock:
            self.assertEqual(daily_luck.daily_luck_score(101, day_index=20089), 92)
            clock.now.assert_not_called()


class JrrpPlanningTests(unittest.IsolatedAsyncioTestCase):
    async def test_jrrp_keeps_live_group_status_for_both_stages(self):
        from src.plugins.llm_chat import memory
        from src.plugins.llm_chat.reply_policy import ReplyPolicy

        manager = models.ModelManager()
        with (
            patch.object(agent_runner, "_runtime_path", None),
            patch.object(memory.memory_manager, "self_context", AsyncMock(return_value="刚解除禁言")),
            patch.object(manager, "_chat_impl", return_value=models.ChatResponse("好")) as call,
        ):
            await manager.run_turn([models.Message("user", "今日人品", sender_id=101)],
                                   session_id="group_7", reply_policy=ReplyPolicy(scene="jrrp"))
        self.assertEqual(call.await_count, 2)
        for stage in call.await_args_list:
            self.assertTrue(any("刚解除禁言" in m.content for m in stage.args[0]))

    async def test_luck_tool_shares_command_score_and_uses_current_group_candidates(self):
        from src.plugins.llm_chat.qq_addressing import MessageTarget, QQAddressing
        from src.plugins.llm_chat.reply_policy import ReplyPolicy

        run = agent_runner.AgentRunner("group_7", 60)
        run.requester_id = 101
        run.reply_policy = ReplyPolicy(addressing=QQAddressing(candidates=(MessageTarget(None, 202, "被点名"),)))
        token = agent_runner.current_run.set(run)
        try:
            self.assertIn("get_daily_luck", {item["function"]["name"] for item in tools.get_chat_tools()})
            for args, target in [({}, 101), ({"user_id": "202"}, 202)]:
                result = json.loads(await tools.execute_tool("get_daily_luck", args))
                self.assertEqual(result, {"status": "ok", "user_id": str(target),
                                          "score": commands.daily_luck_score(target)})
            result = json.loads(await tools.execute_tool("get_daily_luck", {"user_id": "999"}))
            self.assertEqual(result["status"], "invalid_arguments")
        finally:
            agent_runner.current_run.reset(token)

    async def test_jrrp_planner_can_query_then_render_and_keep_selected_evidence(self):
        manager = models.ModelManager()
        adapter = models.OpenAICompatibleAdapter('openai:test', 'dummy', 'https://example.test/v1', 'test')
        event = SimpleNamespace(user_id=101, sender=SimpleNamespace(card='', nickname='甲'))
        query = make_tool_call('query', 'query_history', {'sql': 'SELECT content FROM messages_detail WHERE sender_id=101 LIMIT 1'})
        # Keep the chosen source beyond the old 650-character overwrite boundary.
        selected = '理解本轮互动。' * 100 + '选用本人原话“准备买车” [h:0:messages:81]，用于调侃买车预算。'
        plan = json.dumps({'response_mode': 'social', 'verify_group_identity': False, 'content': selected})
        saved = []
        real_run = manager.run_turn
        async def run(*a, **kw):
            result = await real_run(*a, **kw)
            saved.append(result.agent_run)
            return result
        try:
            with patch.object(agent_runner, '_runtime_path', None), \
                 patch.object(commands, '_build_jrrp_memory_context', AsyncMock(return_value=('本人近况尚待查找', []))), \
                 patch.object(commands, 'daily_luck_score', return_value=49), \
                 patch.object(commands, '_record_command_interaction', AsyncMock()), \
                 patch.object(commands.jrrp_cmd, 'send', AsyncMock(return_value={'message_id': 9})) as send, \
                 patch.object(commands.model_manager, 'run_turn', side_effect=run), \
                 patch.object(manager, '_resolve_candidates', return_value=('openai:test', ['openai:test'])), \
                 patch.object(manager, 'get_or_build_adapter', return_value=adapter), \
                 patch.object(adapter, '_create_completion', AsyncMock(side_effect=[
                     make_response(FakeToolMessage([query])),
                     make_response(FakeToolMessage([], content=plan)),
                     make_response(FakeToolMessage([], content='车还没买，预算先被你开跑了')),
                 ])) as completion, \
                 patch.object(tools, 'execute_tool', AsyncMock(return_value=json.dumps({
                     'status': 'ok', 'items': [{'id': 'h:0:messages:81', 'kind': 'messages',
                     'content': '准备买车', 'sender_id': 101, 'role': 'user'}],
                 }, ensure_ascii=False))) as query_tool:
                await commands.handle_jrrp(event)
            self.assertEqual(completion.await_count, 3)
            query_tool.assert_awaited_once()
            self.assertEqual(query_tool.await_args.args[0], 'query_history')
            self.assertIn('准备买车', saved[0].planning_result)
            self.assertIn('h:0:messages:81', saved[0].planning_result)
            self.assertIn('与聊天内容无因果关系', saved[0].planning_result)
            send.assert_awaited_once_with('车还没买，预算先被你开跑了')
        finally:
            await adapter.client.close()
