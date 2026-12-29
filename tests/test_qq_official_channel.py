import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, call, patch

import nonebot
from nonebot.adapters.onebot.v11 import GroupMessageEvent
from nonebot.adapters.onebot.v11.exception import ActionFailed

nonebot.init()

from src.plugins.llm_chat import capabilities, incoming, planner, tools
from src.plugins.llm_chat.model_types import current_session_id
from src.plugins.llm_chat.qq_group import group_notices
from src.qq_official_cache import find_message


def array_event(message, *, message_id="m-1", user_id=123, group_id=456, sender_name="测试成员", message_idx=None,
                reply=None, avatar=""):
    event = SimpleNamespace(
        self_id="999",
        user_id=user_id,
        group_id=group_id,
        message_id=message_id,
        message=message,
        original_message=message,
        reply=reply,
        to_me=False,
        sender=SimpleNamespace(user_id=user_id, card=sender_name, nickname=sender_name, avatar=avatar),
    )
    if message_idx:
        event.message_scene = SimpleNamespace(ext=[f"msg_idx={message_idx}"])
    return event


def text_segment(text):
    return {"type": "text", "data": {"text": text}}


def at_segment(user_id, name=""):
    data = {"qq": str(user_id)}
    if name:
        data["name"] = name
    return {"type": "at", "data": data}


class QQOfficialIncomingTests(unittest.IsolatedAsyncioTestCase):
    async def test_array_group_other_at_and_pure_bot_at(self):
        bot = SimpleNamespace(call_api=AsyncMock())
        with patch.dict(os.environ, {"QQ_OFFICIAL_CHANNEL": "true"}):
            plain = await incoming.resolve_incoming_message(
                bot, array_event([text_segment("全量群消息")], message_id="full")
            )
            other_at = await incoming.resolve_incoming_message(
                bot, array_event([text_segment("看 "), at_segment(321, "小明")], message_id="other-at")
            )
            pure_at = await incoming.resolve_incoming_message(
                bot, array_event([at_segment(999)], message_id="pure-at")
            )
            pure_at_space = await incoming.resolve_incoming_message(
                bot, array_event([at_segment(999), text_segment("  ")], message_id="pure-at-space")
            )
            stripped_at_event = array_event([], message_id="pure-at-stripped")
            stripped_at_event.original_message = [at_segment(999), text_segment(" ")]
            stripped_at = await incoming.resolve_incoming_message(bot, stripped_at_event)

        self.assertEqual(plain.plain_text, "全量群消息")
        self.assertIn("@小明(QQ:321)", other_at.plain_text)
        self.assertEqual(pure_at.response_text, "[只 @ 了你，未附文字]")
        self.assertIn("@你(QQ:999)", pure_at.plain_text)
        self.assertEqual(pure_at_space.response_text, "[只 @ 了你，未附文字]")
        self.assertEqual(stripped_at.response_text, "[只 @ 了你，未附文字]")
        self.assertEqual(stripped_at.plain_text, "[只 @ 了你，未附文字]")
        bot.call_api.assert_not_awaited()

    async def test_msg_idx_cache_restores_quoted_author_and_excerpt(self):
        def group_event(message, message_id, user_id, sender_name, **extensions):
            return GroupMessageEvent.model_validate({
                "time": 1, "self_id": 999, "post_type": "message", "message_type": "group",
                "sub_type": "normal", "message_id": message_id, "group_id": 456, "user_id": user_id,
                "message": message, "raw_message": "", "font": 0,
                "sender": {"user_id": user_id, "nickname": sender_name}, **extensions,
            })

        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "qq-official-cache.sqlite3"
            bot = SimpleNamespace(call_api=AsyncMock())
            with (
                patch("src.qq_official_cache._database_path", return_value=database),
                patch.dict(os.environ, {"QQ_OFFICIAL_CHANNEL": "true"}),
            ):
                original = group_event(
                    [text_segment("缓存中的原话")], 1, 123, "甲", msg_idx="REFIDX_a",
                )
                await incoming.resolve_incoming_message(bot, original)
                reply = group_event(
                    [{"type": "reply", "data": {"msg_idx": "REFIDX_a", "content": "事件里的短引用"}},
                     text_segment("这是什么意思")],
                    2, 200, "乙",
                )
                resolved = await incoming.resolve_incoming_message(bot, reply)
                cached = await find_message("group", "456", msg_idx="REFIDX_a")

        self.assertIn("被回复者：甲", resolved.compose())
        self.assertIn("原消息：缓存中的原话", resolved.compose())
        self.assertEqual(cached["sender_id"], "123")
        self.assertFalse(cached["is_bot"])
        bot.call_api.assert_not_awaited()

    async def test_msg_idx_cache_miss_uses_quote_text_and_unknown_author(self):
        bot = SimpleNamespace(call_api=AsyncMock())
        reply = array_event(
            [{"type": "reply", "data": {"msg_idx": "REFIDX_miss", "content": "随事件到达的引用正文"}},
             text_segment("补充说明")],
            message_id="message-3", user_id=200, sender_name="当前发言者",
        )
        with patch.dict(os.environ, {"QQ_OFFICIAL_CHANNEL": "true"}):
            resolved = await incoming.resolve_incoming_message(bot, reply)
        self.assertIn("被回复者：未知（QQ 官方未提供）", resolved.compose())
        self.assertIn("原消息：随事件到达的引用正文", resolved.compose())
        self.assertNotIn("被回复者：当前发言者", resolved.compose())
        bot.call_api.assert_not_awaited()

    async def test_official_numeric_reply_id_does_not_call_get_msg(self):
        bot = SimpleNamespace(call_api=AsyncMock())
        event = array_event(
            [{"type": "reply", "data": {"id": "123456", "content": "附带引用正文"}},
             text_segment("回复")],
            message_id="message-4", user_id=200,
        )
        with patch.dict(os.environ, {"QQ_OFFICIAL_CHANNEL": "true"}):
            resolved = await incoming.resolve_incoming_message(bot, event)
        self.assertIn("未知（QQ 官方未提供）", resolved.compose())
        self.assertIn("附带引用正文", resolved.compose())
        bot.call_api.assert_not_awaited()

    async def test_empty_reply_segment_is_ignored_outside_official_mode(self):
        bot = SimpleNamespace(call_api=AsyncMock())
        event = array_event([{"type": "reply", "data": {"id": ""}}, text_segment("正文")])
        with patch.dict(os.environ, {"QQ_OFFICIAL_CHANNEL": "false"}):
            resolved = await incoming.resolve_incoming_message(bot, event)
        self.assertEqual(resolved.compose(), "正文")
        self.assertIsNone(resolved.reply_info)
        bot.call_api.assert_not_awaited()

    async def test_sender_avatar_url_is_cached_with_message_context(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "qq-official-cache.sqlite3"
            with (
                patch("src.qq_official_cache._database_path", return_value=database),
                patch.dict(os.environ, {"QQ_OFFICIAL_CHANNEL": "true"}),
            ):
                await incoming.resolve_incoming_message(
                    SimpleNamespace(call_api=AsyncMock()),
                    array_event([text_segment("你好")], avatar="https://cdn.example/avatar.png"),
                )
                avatar = await incoming.cached_qq_avatar_url(456, 123)
        self.assertEqual(avatar, "https://cdn.example/avatar.png")


class QQOfficialCapabilityAndDeliveryTests(unittest.IsolatedAsyncioTestCase):
    async def test_send_poke_is_unavailable_to_tools_and_planner(self):
        with patch.dict(os.environ, {"QQ_OFFICIAL_CHANNEL": "true"}):
            self.assertFalse(capabilities.capability_available("send_poke"))
            names = {tool["function"]["name"] for tool in tools.get_chat_tools()}
            self.assertNotIn("send_poke", names)
            actions = planner._available_planner_actions(
                group_id=456, idle=False,
            )
            self.assertNotIn("poke", actions)
            self.assertEqual(planner._normalize_decision({"action": "poke"}, "reply").action, "reply")
            self.assertIn("不可用", await tools.send_poke("sender"))
            with (
                patch.object(planner, "_resolve_planner_context", new=AsyncMock(return_value="")),
                patch.object(planner.memory_manager, "self_context", new=AsyncMock(return_value="")),
                patch.object(planner, "_request_action", new=AsyncMock(return_value={"action": "silent"})) as decide,
            ):
                await planner.plan_chat_action(session_id="group_456", group_id=456, current_message="你好")
            self.assertNotIn("poke_target_id", decide.await_args.args[0])
            self.assertNotIn("poke", decide.await_args.kwargs["actions"])

    async def test_official_scope_avatar_does_not_call_qq_profile_endpoint(self):
        bot = SimpleNamespace(self_id="999", get_group_member_info=AsyncMock())
        token = current_session_id.set("group_456")
        tools.set_poke_context(456, 123, bot)
        try:
            with (
                patch.dict(os.environ, {"QQ_OFFICIAL_CHANNEL": "true"}),
                patch("src.plugins.llm_chat.qq_avatar.fetch_qq_avatar", new=AsyncMock()) as qlogo,
            ):
                result = json.loads(await tools.get_group_facts("avatar", user_id="123"))
            self.assertEqual(result["error"]["code"], "qq_avatar_unavailable")
            bot.get_group_member_info.assert_not_awaited()
            qlogo.assert_not_awaited()
        finally:
            tools.clear_poke_context()
            current_session_id.reset(token)

    async def test_official_member_query_rejects_non_numeric_ids_without_raising(self):
        bot = SimpleNamespace(self_id="999", get_group_member_info=AsyncMock())
        token = current_session_id.set("group_456")
        tools.set_poke_context(456, 123, bot)
        try:
            with patch.dict(os.environ, {"QQ_OFFICIAL_CHANNEL": "true"}):
                result = json.loads(await tools.get_group_facts("member", user_id="not-a-virtual-id"))
            self.assertEqual(result["status"], "invalid_arguments")
            bot.get_group_member_info.assert_not_awaited()
        finally:
            tools.clear_poke_context()
            current_session_id.reset(token)

    async def test_notices_use_group_announces_and_return_structured_11253(self):
        failure = {
            "status": "failed", "retcode": 100,
            "message": 'QQ response: {"code":11253,"message":"fixture error detail"}',
        }
        for as_exception in (True, False):
            if as_exception:
                action = AsyncMock(side_effect=ActionFailed(**failure))
            else:
                action = AsyncMock(return_value=failure)
            with self.subTest(as_exception=as_exception), patch.dict(os.environ, {"QQ_OFFICIAL_CHANNEL": "true"}):
                result = await group_notices(SimpleNamespace(call_api=action), 456, 0, 15)
                self.assertEqual(result["status"], "unavailable")
                self.assertEqual(result["error"]["upstream_code"], 11253)
                self.assertIn("权限", result["error"]["reason"])
                self.assertNotIn("fixture error detail", str(result))
                action.assert_awaited_once_with("get_group_announces", group_id=456, cursor="", limit=50)

    async def test_official_announcements_without_ids_keep_publisher_and_distinct_evidence(self):
        rows = [
            {"content": text, "publish_time": "2026-01-01T00:00:00Z", "type": "announcement",
             "publisher_openid": "fixture_publisher", "publisher_name": "测试管理员", "images": []}
            for text in ("周六活动", "周日活动")
        ]
        bot = SimpleNamespace(call_api=AsyncMock(return_value={"announces": rows, "next_cursor": ""}))
        with patch.dict(os.environ, {"QQ_OFFICIAL_CHANNEL": "true"}):
            all_items = (await group_notices(bot, 456, 0, 2))["items"]
            second = (await group_notices(bot, 456, 1, 1))["items"][0]
        self.assertNotEqual(all_items[0]["id"], all_items[1]["id"])
        self.assertEqual(all_items[1]["id"], second["id"])
        self.assertEqual(second["sender_id"], "fixture_publisher")
        self.assertEqual(second["sender_name"], "测试管理员")

    async def test_notices_official_channel_translates_offset_to_gateway_cursor(self):
        first_page = {"announces": [{"id": "a", "content": "周六活动"}], "next_cursor": "next-page"}
        second_page = {"announces": [{"id": "b", "content": "周日活动"}], "next_cursor": ""}
        bot = SimpleNamespace(call_api=AsyncMock(side_effect=[first_page, first_page, second_page]))
        with patch.dict(os.environ, {"QQ_OFFICIAL_CHANNEL": "true"}):
            first = await group_notices(bot, 456, 0, 1)
            result = await group_notices(bot, 456, first["next_offset"], 1)
        self.assertEqual(first["items"][0]["excerpt"], "周六活动")
        self.assertNotIn("total", first)
        self.assertEqual(result["items"][0]["excerpt"], "周日活动")
        self.assertEqual(result["total"], 2)
        self.assertEqual(bot.call_api.await_args_list, [
            call("get_group_announces", group_id=456, cursor="", limit=50),
            call("get_group_announces", group_id=456, cursor="", limit=50),
            call("get_group_announces", group_id=456, cursor="next-page", limit=50),
        ])

    async def test_ordinary_onebot_member_failure_reaches_the_tool_error_handler(self):
        bot = SimpleNamespace(self_id="999", get_group_member_info=AsyncMock(
            side_effect=ActionFailed(retcode=1500, message="fixture error"),
        ))
        token = current_session_id.set("group_456")
        tools.set_poke_context(456, 123, bot)
        try:
            with patch.dict(os.environ, {"QQ_OFFICIAL_CHANNEL": "false"}), self.assertRaises(ActionFailed):
                await tools.get_group_facts("member", user_id="123")
        finally:
            tools.clear_poke_context()
            current_session_id.reset(token)


if __name__ == "__main__":
    unittest.main()
