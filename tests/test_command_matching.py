import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import nonebot
from nonebot.adapters.onebot.v11 import Bot, GroupMessageEvent, Message, MessageSegment, PrivateMessageEvent
from nonebot.adapters.onebot.v11.bot import _check_at_me
from nonebot.rule import TrieRule

nonebot.init()

from src.plugins.llm_chat import chat, commands, memes


def message_event(content, *, private=False, user_id=123):
    event_type = PrivateMessageEvent if private else GroupMessageEvent
    return event_type(
        time=1, self_id=999, user_id=user_id, post_type="message", message_id=11, font=0,
        message=Message(content), raw_message=str(content), sender={"user_id": user_id},
        **({"message_type": "private", "sub_type": "friend"} if private else
           {"message_type": "group", "sub_type": "normal", "group_id": 7}),
    )


class CommandMatchingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.bot = Mock(spec=Bot)
        self.bot.self_id = "999"
        self.bot.adapter = Mock()
        self.bot.adapter.get_name.return_value = "OneBot V11"
        self.bot.config = SimpleNamespace(superusers={"42"})

    async def matches(self, matcher, event):
        state = {}
        TrieRule.get_value(self.bot, event, state)
        return await matcher.check_perm(self.bot, event) and await matcher.check_rule(self.bot, event, state)

    async def test_public_status_in_group_and_private_but_admin_commands_stay_private(self):
        for private in (False, True):
            for text in ("/status", "/状态", "  /status  "):
                self.assertTrue(await self.matches(commands.status_cmd, message_event(text, private=private)))
            for name in ("model", "help", "summary", "usage", "meme", "self"):
                matcher = getattr(commands, name + "_cmd")
                event = message_event("/" + name, private=private)
                self.assertFalse(await self.matches(matcher, event))
                self.assertFalse(await chat.should_respond(event))
                self.assertTrue(await self.matches(matcher, message_event("/" + name, user_id=42, private=private)))

    async def test_help_tracks_public_commands_and_optional_group_triggers(self):
        with (
            patch.object(commands, "_finish_card", AsyncMock()) as finish,
            patch.object(commands.config, "trigger_words", []),
        ):
            await commands.handle_help(message_event("/help", user_id=42))
            text = finish.await_args.args[2]
            public, admin = text.split("【仅管理员可用】")
            self.assertNotIn("这些词开头", text)
            for name in ("status", "memory", "jrrp", "dczx"):
                self.assertIn("/" + name, public)
            for name in ("help", "model", "summary", "usage", "meme", "self"):
                self.assertIn("/" + name, admin)
            commands.config.trigger_words = ["小助手"]
            await commands.handle_help(message_event("/help", user_id=42))
            self.assertIn("小助手", finish.await_args.args[2])
            await commands.handle_help(message_event("/help", user_id=42, private=True))
            self.assertNotIn("小助手", finish.await_args.args[2])

    async def test_command_card_has_one_delivery_even_when_text_is_long(self):
        matcher = SimpleNamespace(send=AsyncMock(), finish=AsyncMock())
        text = "\n".join(f"[CQ:at,qq={i}]" for i in range(60))
        await commands._finish_card(matcher, "使用帮助", text)
        matcher.send.assert_not_awaited()
        matcher.finish.assert_awaited_once()
        segment, = matcher.finish.await_args.args[0]
        self.assertEqual(segment.type, "image")
        with patch("src.plugins.llm_chat.card_renderer.MAX_CARD_HEIGHT", 1000):
            segment, = await commands._command_card("调查真相", text)
        self.assertEqual(segment, MessageSegment.text(text))

    async def test_group_summary_sends_only_requested_card_in_private(self):
        sender = SimpleNamespace(send_private_msg=AsyncMock())
        event = message_event("/summary detail 2", user_id=42)
        with (
            patch.object(commands.memory_manager, "get_all_summaries", AsyncMock(
                return_value=[{"time_range": "今天", "content": "私人详情"}] * 42)),
            patch.object(commands.memory_manager, "get_all_important_info", AsyncMock(return_value=[])),
            patch.object(commands.memory_manager, "get_history", AsyncMock(return_value=[])),
            patch("src.plugins.llm_chat.card_renderer.MAX_CARD_HEIGHT", 1000),
            patch.object(commands, "_finish_card", AsyncMock()) as notice,
        ):
            await commands.handle_summary(event, Message("detail 2"), sender)
        sender.send_private_msg.assert_awaited_once()
        sent = sender.send_private_msg.await_args.kwargs
        self.assertEqual(sent["user_id"], 42)
        segment, = sent["message"]
        self.assertEqual(segment.type, "image")
        notice.assert_awaited_once()
        self.assertNotIn("私人详情", str(notice.await_args))

    async def test_command_boundaries_and_aliases(self):
        for matcher, name in (
            (commands.status_cmd, "/status"), (commands.status_cmd, "/状态"),
            (commands.help_cmd, "/帮助"), (commands.jrrp_cmd, "/-jrrp"),
            (commands.jrrp_cmd, "/今日人品"), (commands.memory_card_cmd, "/记忆回顾"),
        ):
            self.assertTrue(await self.matches(matcher, message_event(name, user_id=42)))
            for extra in ("123", "?", " 多余", "\n参数"):
                self.assertFalse(await self.matches(matcher, message_event(name + extra, user_id=42)))
            mixed = Message(name) + MessageSegment.face(1)
            self.assertFalse(await self.matches(matcher, message_event(mixed, user_id=42)))
        for matcher, name, arg in (
            (commands.dczx_cmd, "/调查真相", "一个 主题"), (commands.model_cmd, "/模型", "openai:org/id"),
            (commands.summary_cmd, "/summary", "detail"), (commands.usage_cmd, "/用量", "global 7d"),
            (commands.self_cmd, "/自我认知", "2"), (commands.self_cmd, "/随笔", "3"),
            (commands.self_cmd, "/自述", "1"),
        ):
            self.assertFalse(await self.matches(matcher, message_event(name + arg, user_id=42)))
            self.assertTrue(await self.matches(matcher, message_event(name + " " + arg, user_id=42)))

    async def test_journal_only_goes_to_master_in_private(self):
        from src.plugins.llm_chat import reflections
        from nonebot.adapters.onebot.v11 import MessageEvent
        sender = SimpleNamespace(send_private_msg=AsyncMock(return_value={"message_id": 20}))
        db = object()
        with (
            patch.object(commands.memory_manager, "_get_db", AsyncMock(return_value=db)),
            patch.object(commands.self_cmd, "finish", AsyncMock()) as finish,
            patch.object(commands, "_finish_card", AsyncMock()) as notice,
            patch("lysbot.get_service_bot", return_value=sender),
            patch.object(reflections, "journal_snapshot", AsyncMock(return_value={
                "page": 2, "pages": 2, "days": 30, "total": 4, "notes": [("2026-05-26T08:00", "私密随笔")],
                "active": None, "dream": None,
            })) as read,
        ):
            await commands.handle_self(message_event("/self 2", private=True, user_id=42), Message("2"))
            read.assert_awaited_once_with(db, None, page=2)
            self.assertEqual(sender.send_private_msg.await_args.kwargs["message"].type, "image")
            sender.send_private_msg.reset_mock()
            group = message_event("/self", user_id=42)
            await commands.handle_self(MessageEvent(**dict(group)), Message())
            sender.send_private_msg.assert_not_awaited()
            await commands.handle_self(group, Message())
            read.assert_awaited_with(db, 7, page=1)
            sent = sender.send_private_msg.await_args.kwargs
            self.assertEqual((sent["user_id"], sent["message"].type), (42, "image"))
            notice.assert_not_awaited()
            sender.send_private_msg.side_effect = [{}, RuntimeError("私密随笔")]
            for _ in range(2):
                await commands.handle_self(group, Message())
                notice.assert_awaited_once()
                self.assertNotIn("私密随笔", str(notice.await_args))
                notice.reset_mock()
            finish.assert_not_awaited()

    async def test_unmatched_slashes_never_start_chat_or_proactive_work(self):
        with (
            patch.object(chat, "_event_followups", return_value={"1": "上一句"}),
            patch.object(chat, "_mark_group_message_seen") as seen,
            patch.object(chat.memory_manager, "add_message", AsyncMock()) as save,
            patch.object(chat.proactive_manager, "try_proactive", AsyncMock()) as proactive,
        ):
            for text in ("/", " /other", "/status123", "/状态 多余", "/usage", "//abc"):
                self.assertFalse(await chat.should_respond(message_event(text, private=True)))
                for content in (text, MessageSegment.at(999) + Message(" " + text)):
                    event = message_event(content)
                    _check_at_me(self.bot, event)
                    await chat.record_group_message(self.bot, event)
                    self.assertFalse(await chat.should_respond(event))
            seen.assert_not_called()
            save.assert_not_awaited()
            proactive.assert_not_awaited()
            self.assertTrue(await chat.should_respond(message_event("怎么用 /status")))
            self.assertTrue(await chat.should_respond(message_event("https://example.org/", private=True)))

    async def test_only_current_text_counts_when_replying_to_a_message(self):
        reply = SimpleNamespace(sender=SimpleNamespace(user_id=999), message=Message("/earlier"))
        question = message_event("这条是什么意思")
        question.reply = reply
        self.assertTrue(await chat.should_respond(question))
        unknown = message_event("/earlier")
        unknown.reply = reply
        self.assertFalse(await chat.should_respond(unknown))
        investigation = message_event("/dczx")
        investigation.reply = reply
        self.assertTrue(await self.matches(commands.dczx_cmd, investigation))

    async def test_invalid_arguments_do_not_fall_back_to_defaults_or_mutate_data(self):
        event = message_event("/usage", user_id=42)
        with (
            patch.object(commands, "_finish_card", AsyncMock()) as send,
            patch.object(commands.memory_manager, "get_all_summaries", AsyncMock()) as read,
            patch.object(commands.memory_manager, "set_session_model", AsyncMock()) as set_model,
            patch.object(commands.usage_db, "query_session", AsyncMock()) as usage,
        ):
            await commands.handle_usage(event, Message("7d extra"))
            await commands.handle_summary(event, Message("detail extra"))
            await commands.handle_summary(event, Message("detail 0"))
            await commands.handle_summary(event, Message("detail 2 extra"))
            await commands.handle_model(event, Message("openai:a extra"))
            with patch.object(commands.memory_manager, "_get_db", AsyncMock()) as db:
                for arg in ("0", "01", "-1", "2 3", "其他群", "123456"):
                    await commands.handle_self(event, Message(arg))
                db.assert_not_awaited()
            for action in (send, read, set_model, usage):
                action.assert_not_awaited()

    async def test_gallery_commands_are_read_only_even_for_master(self):
        for text in ("/meme", "/meme stats"):
            self.assertTrue(await self.matches(commands.meme_cmd, message_event(text, user_id=42)))
            self.assertFalse(await self.matches(commands.meme_cmd, message_event(text)))
        for text in ("/meme prune", "/meme forget 12", "/meme stats extra", "/memestats"):
            event = message_event(text, user_id=42, private=True)
            self.assertFalse(await self.matches(commands.meme_cmd, event))
            self.assertFalse(await chat.should_respond(event))
        recent = [{"topic": "开心", "description": "笑脸", "used_count": 2}]
        with (
            patch.object(memes.meme_manager, "stats", AsyncMock(return_value={"开心": 1})),
            patch.object(memes.meme_manager, "recent", AsyncMock(return_value=recent)),
            patch.object(commands, "_finish_card", AsyncMock()) as send,
        ):
            await commands.handle_meme()
            self.assertIn("笑脸", send.await_args.args[2])
