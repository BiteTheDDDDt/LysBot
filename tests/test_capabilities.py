import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import nonebot

nonebot.init()

from src.plugins.llm_chat import capabilities, conversation, tools


class CapabilityTests(unittest.TestCase):
    def test_unknown_mute_values_are_distinct_from_unmuted(self):
        from src.group_speech import all_muted, mute_until

        self.assertIsNone(all_muted({}))
        self.assertIsNone(all_muted({"group_all_shut": "unknown"}))
        self.assertIs(all_muted({"group_all_shut": 0}), False)
        self.assertIs(all_muted({"group_all_shut": True}), True)
        self.assertEqual(mute_until({"shut_up_timestamp": "0"}), 0)
        for value in (None, -1, False, "unknown", 2**32):
            self.assertIsNone(mute_until({"shut_up_timestamp": value}))

    def test_every_declared_tool_has_one_schema_and_execution_owner(self):
        names = [item["function"]["name"] for item in tools.AVAILABLE_TOOLS]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(set(names), set(capabilities.CAPABILITIES))
        self.assertEqual(
            set(tools.TOOL_FUNCTIONS),
            {name for name, cap in capabilities.CAPABILITIES.items() if not cap.runner_managed},
        )
        self.assertTrue(capabilities.MEDIA_TOOLS.isdisjoint(capabilities.READ_TOOLS))

    def test_missing_implementation_fails_at_binding(self):
        with self.assertRaisesRegex(ValueError, "Missing capability handler"):
            capabilities.bind_handlers({})


class TaskOwnershipTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        conversation.start()

    async def test_nested_and_child_activities_keep_ownership_on_cancel(self):
        entered = asyncio.Event()

        async def child():
            with conversation.activity_scope("search_web", kind="capability", run_id="run-test"):
                entered.set()
                await asyncio.Event().wait()

        with conversation.session_scope("group_987654"):
            parent = conversation.task_snapshot()["activities"][-1]
            task = asyncio.create_task(child())
            try:
                await asyncio.wait_for(entered.wait(), 2)
                rows = conversation.task_snapshot()["activities"]
                owned = next(row for row in rows if row["run_id"] == "run-test")
                self.assertEqual(owned["parent_id"], parent["id"])
                self.assertEqual(owned["session_id"], "group_987654")
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                self.assertIn(parent["id"], {r["id"] for r in conversation.task_snapshot()["activities"]})
                self.assertNotIn(owned["id"], {r["id"] for r in conversation.task_snapshot()["activities"]})
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        self.assertEqual(conversation.task_snapshot()["activity_count"], 0)

    async def test_tracking_does_not_refresh_an_invalidated_session(self):
        with conversation.session_scope("group_987655"):
            conversation.invalidate("group_987655")
            with conversation.activity_scope("generate_image", kind="capability"):
                with self.assertRaises(conversation.TurnSuperseded):
                    conversation.ensure_send_allowed()
        self.assertEqual(conversation.task_snapshot()["activity_count"], 0)

    async def test_shutdown_waits_for_owned_cleanup(self):
        entered, cleaned = asyncio.Event(), asyncio.Event()

        @conversation.tracked_job
        async def news():
            try:
                entered.set()
                await asyncio.Event().wait()
            finally:
                cleaned.set()

        task = asyncio.create_task(news())
        try:
            await asyncio.wait_for(entered.wait(), 2)
            await conversation.close()
            self.assertTrue(cleaned.is_set())
            self.assertTrue(task.cancelled())
            self.assertEqual(conversation.task_snapshot()["task_count"], 0)
            self.assertEqual(conversation.task_snapshot()["activity_count"], 0)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            conversation.start()

    async def test_group_directory_and_notices_are_scoped_and_pageable(self):
        from src.plugins.llm_chat.model_types import current_session_id

        members = [{"group_id": group, "user_id": uid, "nickname": name, "role": "member"}
                   for group, uid, name in [(7, 21, "Alex B"), (7, 20, "Alex A"), (8, 22, "Alex C")]]
        bot = SimpleNamespace(self_id=999, get_group_member_list=AsyncMock(return_value=members),
                              get_group_info=AsyncMock(return_value={"group_id": 7, "group_name": "测试群",
                                                                     "member_count": 10, "group_all_shut": -1}),
                              call_api=AsyncMock(return_value=[{"notice_id": "a", "publish_time": 5,
                                                                "message": {"text": "周六活动"}}]))
        token = current_session_id.set("group_7")
        self.addCleanup(current_session_id.reset, token)
        tools.set_poke_context(7, 42, bot)
        self.addCleanup(tools.clear_poke_context)
        async def read(scope, **args):
            return json.loads(await tools.execute_tool("get_group_facts", {"scope": scope, **args}))
        group = await read("group")
        self.assertEqual(group["items"][0]["member_count"], 10)
        self.assertIn("全员禁言开启", group["items"][0]["excerpt"])
        first = await read("members", query="aleX", role="member", limit=1)
        self.assertEqual((first["total"], first["items"][0]["user_id"]), (2, "20"))
        second = await read("members", query="alex", offset=first["next_offset"], limit=1)
        self.assertEqual(second["items"][0]["user_id"], "21")
        self.assertNotIn("next_offset", second)
        self.assertEqual((await read("members", query="missing"))["total"], 0)
        self.assertEqual((await read("notices"))["items"][0]["excerpt"], "周六活动")
        bot.call_api.assert_awaited_once_with("_get_group_notice", group_id=7)
        self.assertEqual((await read("group", group_id=8))["status"], "invalid_arguments")

    async def test_member_list_from_gensokyo_seen_cache_is_labeled(self):
        from src.plugins.llm_chat.model_types import current_session_id

        bot = SimpleNamespace(
            self_id=999,
            get_group_member_list=AsyncMock(return_value=[{
                "group_id": 7, "user_id": 42, "nickname": "未知", "card": "未知",
                "role": "member", "source": "local_seen_cache",
            }]),
        )
        token = current_session_id.set("group_7")
        tools.set_poke_context(7, 42, bot)
        try:
            result = json.loads(await tools.get_group_facts("members"))
        finally:
            tools.clear_poke_context()
            current_session_id.reset(token)
        self.assertEqual(result["items"][0]["read_state"], "cached")
        self.assertIn("本地已见成员缓存（非全群实时名单）", result["items"][0]["excerpt"])

    async def test_group_facts_use_actual_group_and_preserve_displayed_model_suffix(self):
        from src.plugins.llm_chat.model_types import current_session_id

        bot = SimpleNamespace(
            self_id=999,
            get_group_member_info=AsyncMock(return_value={
                "user_id": 999, "card": "磷叶石 [GPT-6.1 Sol]", "nickname": "磷叶石", "role": "member",
            }),
            get_group_member_list=AsyncMock(return_value=[
                {"user_id": 2, "nickname": "管理员", "role": "admin"},
                {"user_id": 3, "nickname": "普通成员", "role": "member"},
                {"user_id": 4, "card": "群主名片", "nickname": "群主", "role": "owner"},
            ]),
        )
        token = current_session_id.set("group_7")
        try:
            tools.set_poke_context(7, 42, bot)
            own = json.loads(await tools.execute_tool("get_group_facts", {"scope": "bot"}))
            self.assertEqual(own["items"][0]["display_name"], "磷叶石 [GPT-6.1 Sol]")
            self.assertTrue(own["items"][0]["is_bot"])
            self.assertIsNone(own["items"][0]["shut_up_timestamp"])
            self.assertIn("个人禁言状态未知", own["items"][0]["excerpt"])
            bot.get_group_member_info.assert_awaited_once_with(group_id=7, user_id=999, no_cache=True)
            roles = json.loads(await tools.execute_tool("get_group_facts", {"scope": "leadership"}))
            self.assertEqual([item["role"] for item in roles["items"]], ["owner", "admin"])
            bot.get_group_member_list.assert_awaited_once_with(group_id=7, no_cache=True)
            bad = json.loads(await tools.execute_tool("get_group_facts", {"scope": "bot", "group_id": 8}))
            self.assertEqual(bad["status"], "invalid_arguments")
            tools.set_poke_context(8, 42, bot)
            bad = json.loads(await tools.execute_tool("get_group_facts", {"scope": "bot"}))
            self.assertEqual(bad["status"], "unavailable")
            self.assertNotIn("get_group_facts", {t["function"]["name"] for t in tools.get_chat_tools()})
            self.assertEqual(bot.get_group_member_info.await_count, 1)
        finally:
            tools.clear_poke_context()
            current_session_id.reset(token)

    async def test_operator_is_confirmed_in_the_current_group_before_addressing(self):
        from src.plugins.llm_chat.agent_runner import AgentRunner, current_run
        from src.plugins.llm_chat.model_types import current_session_id
        from src.plugins.llm_chat.qq_addressing import QQAddressing
        from src.plugins.llm_chat.reply_policy import ReplyPolicy

        run = AgentRunner("group_7")
        run.reply_policy = ReplyPolicy(addressing=QQAddressing(bot_self_id="999"))
        self.addCleanup(current_run.reset, current_run.set(run))
        self.addCleanup(current_session_id.reset, current_session_id.set("group_7"))
        members = AsyncMock(return_value=[
            {"group_id": 7, "user_id": 11, "nickname": "群主", "role": "owner"},
            {"group_id": 8, "user_id": 45678, "nickname": "异群"},
        ])
        tools.set_poke_context(7, 42, SimpleNamespace(self_id=999, get_group_member_list=members))
        self.addCleanup(tools.clear_poke_context)
        with patch("src.plugins.llm_chat.qq_group.get_driver") as driver:
            driver.return_value.config.superusers = {"45678"}
            hidden = await tools.execute_tool("get_group_facts", {"scope": "bot_admin"})
            self.assertEqual(json.loads(hidden)["status"], "empty")
            self.assertNotIn("45678", hidden)
            self.assertFalse(run.reply_policy.addressing.candidates)
            members.assert_awaited_once_with(group_id=7, no_cache=True)
            members.return_value.append({"group_id": 7, "user_id": 45678, "card": "同群", "role": "member"})
            data = json.loads(await tools.execute_tool("get_group_facts", {"scope": "bot_admin"}))
            item, = data["items"]
            self.assertEqual(item["display_name"], "同群")
            self.assertIn("管理者", item["excerpt"])
            self.assertEqual(item["role"], "member")
            target, = run.reply_policy.addressing.candidates
            self.assertEqual((target.user_id, target.origin), (45678, "verified_member"))
            bad = await tools.get_group_facts("bot_admin", user_id="11")
            self.assertEqual(json.loads(bad)["status"], "invalid_arguments")
            tools.clear_poke_context()
            self.assertEqual(json.loads(await tools.get_group_facts("bot_admin"))["status"], "unavailable")

    async def test_member_and_bot_mutes_are_refreshed_and_expire(self):
        from datetime import UTC, datetime

        from src.plugins.llm_chat.model_types import current_session_id

        expiry = int(datetime.now(UTC).timestamp()) + 3600
        expiry_text = datetime.fromtimestamp(expiry, UTC).astimezone().strftime("%Y-%m-%d %H:%M:%S")
        lookup = AsyncMock()
        bot = SimpleNamespace(self_id=999, get_group_member_info=lookup)
        self.addCleanup(current_session_id.reset, current_session_id.set("group_7"))
        tools.set_poke_context(7, 42, bot)
        self.addCleanup(tools.clear_poke_context)
        for scope, target, until in [("bot", 999, expiry), ("member", 42, 1), ("bot", 999, 0)]:
            lookup.return_value = {"group_id": 7, "user_id": target, "nickname": "甲", "shut_up_timestamp": until}
            result = json.loads(await tools.get_group_facts(scope, target if scope == "member" else ""))
            lookup.assert_awaited_with(group_id=7, user_id=target, no_cache=True)
            item = result["items"][0]
            self.assertEqual(item["shut_up_timestamp"], until)
            expected = f"个人禁言至 {expiry_text}" if until == expiry else "无个人禁言"
            self.assertIn(expected, item["excerpt"])
        lookup.return_value = None
        self.assertEqual(json.loads(await tools.get_group_facts("bot"))["status"], "unavailable")

    async def test_tool_error_does_not_leak_activity_or_arguments(self):
        async def failing(query):
            snapshot = conversation.task_snapshot()
            self.assertNotIn("private-input", str(snapshot))
            self.assertEqual(snapshot["activities"][-1]["name"], "search_web")
            raise RuntimeError("upstream failed")

        with patch.dict(tools.TOOL_FUNCTIONS, search_web=failing):
            result = await tools.execute_tool("search_web", {"query": "private-input"})
        self.assertIn("unavailable", result)
        self.assertEqual(conversation.task_snapshot()["activity_count"], 0)
