import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import nonebot


nonebot.init()

from src.plugins.llm_chat import followups, proactive, tools
from src.plugins.llm_chat.planner import PlannerDecision, _normalize_decision


class ProactiveMediaTests(unittest.IsolatedAsyncioTestCase):
    async def test_image_invitation_tracks_only_delivered_text(self):
        from src.plugins.llm_chat.models import ChatResponse
        from src.plugins.llm_chat.planner import ReplyPart

        async def deliver(_text, send):
            return await send()

        for failed_part in (1, 2, None):
            with self.subTest(failed_part=failed_part):
                followups.windows.pop(99, None)
                manager = proactive.ProactiveManager()
                response = ChatResponse("这个位置我看不清\n\n图可以再发一次吗")
                response.agent_run = SimpleNamespace(should_reply=True, requested_image_from=42, deliver=deliver)
                receipts = [RuntimeError("发送失败") if part == failed_part else {"message_id": part} for part in (1, 2)]
                bot = SimpleNamespace(self_id=999, send_group_msg=AsyncMock(side_effect=receipts))
                decision = PlannerDecision(parts=[ReplyPart("text"), ReplyPart("text")])
                with (
                    patch.object(proactive.config, "enable_proactive", True),
                    patch.object(proactive, "plan_chat_action", AsyncMock(return_value=decision)),
                    patch.object(manager, "generate_proactive_response", AsyncMock(return_value=response)),
                    patch.object(proactive.memory_manager, "add_message", AsyncMock()),
                    patch("src.plugins.llm_chat.turns.asyncio.sleep", AsyncMock()),
                ):
                    await manager.try_proactive(bot, 99, "图里那块干什么用", user_id=42)
                self.assertEqual(bool(followups.snapshot(99, requested_image_from=42)), failed_part is None)

    async def test_meme_only_skips_generation_and_records_only_success(self):
        from src.plugins.llm_chat.planner import ReplyPart
        for picked, sent in ((True, True), (True, False), (False, False)):
            manager = proactive.ProactiveManager()
            followups.windows.pop(99, None)
            meme = {'id': 1, 'topic': 'funny', 'description': '笑哭', 'message_id': 456}
            decision = PlannerDecision(parts=[ReplyPart('meme', 'funny')])
            bot = SimpleNamespace(self_id='999', send_group_msg=AsyncMock())
            with patch.object(proactive.config, 'enable_proactive', True), patch.object(manager, 'is_on_planner_cooldown', return_value=False), patch.object(proactive, 'plan_chat_action', AsyncMock(return_value=decision)), patch.object(proactive, 'prepare_planned_meme', AsyncMock(return_value=meme if picked else None)), patch.object(manager, 'generate_proactive_response', AsyncMock()) as generate, patch.object(tools, 'send_picked_meme', AsyncMock(return_value=tools.ToolDeliveryResult('表情包', 'sent' if sent else 'failed'))) as send, patch.object(tools, 'get_last_sent_meme', return_value=meme), patch.object(proactive.memory_manager, 'add_message', AsyncMock()) as save:
                result = await manager.try_proactive(bot, 99, '夫目前犯的背德感', user_id=42)
            self.assertEqual(result, sent)
            generate.assert_not_awaited()
            self.assertEqual(send.await_count, int(picked))
            self.assertEqual(save.await_count, int(sent))
            self.assertEqual(manager.is_on_cooldown(99), sent)
            self.assertEqual(followups.quoted_anchor(99, 456) is not None, sent)
            bot.send_group_msg.assert_not_awaited()

    async def test_planner_skipping_participation_does_not_retry(self):
        from src.plugins.llm_chat.models import ChatResponse
        manager = proactive.ProactiveManager()
        response = ChatResponse('')
        response.agent_run = SimpleNamespace(should_reply=False)
        with patch.object(proactive.config, 'enable_proactive', True), patch.object(manager, 'is_on_planner_cooldown', return_value=False), patch.object(proactive, 'plan_chat_action', AsyncMock(return_value=PlannerDecision())), patch.object(proactive, 'prepare_planned_meme', AsyncMock(return_value=None)), patch.object(manager, 'generate_proactive_response', AsyncMock(return_value=response)) as generate:
            self.assertFalse(await manager.try_proactive(SimpleNamespace(self_id='999'), 99, '下半张没转发', user_id=42))
        generate.assert_awaited_once()
        self.assertFalse(manager.is_on_cooldown(99))

    async def test_generation_passes_actual_trigger_and_proactive_policy(self):
        from src.plugins.llm_chat.models import Message
        from src.plugins.llm_chat.reply_policy import PROACTIVE_REPLY
        trigger = "[引用回复] 克洛耶 [当前消息] 这是什么呢"
        manager = proactive.ProactiveManager()
        with (
            patch.object(proactive.memory_manager, "get_history", AsyncMock(return_value=[])),
            patch.object(proactive.memory_manager, "get_session_model", return_value=None),
            patch.object(proactive, "build_context_messages", AsyncMock(return_value=[Message("user", trigger)])) as build,
            patch.object(proactive.model_manager, "run_turn", AsyncMock(return_value="")) as run,
        ):
            await manager.generate_proactive_response(99, recent_context="", trigger_message=trigger)
        self.assertEqual(build.call_args.kwargs["user_content"], trigger)
        self.assertEqual(run.call_args.kwargs["reply_policy"], PROACTIVE_REPLY)

    async def test_poke_target_is_deduplicated_across_reasons_and_sender_alias(self):
        bot = SimpleNamespace(call_api=AsyncMock(return_value={"message_id": 1}))
        tools.set_poke_context(group_id=99, user_id=42, bot=bot)
        first = await tools.send_poke("sender", reason="接梗")
        second = await tools.send_poke("42", reason="回戳")
        self.assertEqual(first, second)
        bot.call_api.assert_awaited_once()
        tools.set_poke_context(group_id=99, user_id=42, bot=bot)
        with patch.object(tools, "_send_poke_once", AsyncMock(side_effect=RuntimeError("unknown"))) as send:
            with self.assertRaises(RuntimeError):
                await tools.send_poke("sender")
            self.assertIn("结果未知", await tools.send_poke("42", reason="retry"))
            send.assert_awaited_once()
    async def test_poke_only_delivery_and_cooldown_require_success(self):
        for success in (True, False):
            with self.subTest(success=success):
                manager = proactive.ProactiveManager()
                decision = _normalize_decision({'action': 'poke', 'parts': [], 'poke_target_id': '999'}, 'silent')
                self.assertEqual(decision.parts, [])
                bot = SimpleNamespace(self_id='999', send_group_msg=AsyncMock())
                result_text = tools.ToolDeliveryResult('戳一戳结果', 'sent' if success else 'failed')
                with patch.object(proactive.config, 'enable_proactive', True), patch.object(proactive.config, 'proactive_cooldown', 60), patch.object(manager, 'is_on_planner_cooldown', return_value=False), patch.object(proactive, 'plan_chat_action', AsyncMock(return_value=decision)), patch.object(tools, 'send_poke', AsyncMock(return_value=result_text)) as poke, patch.object(manager, 'generate_proactive_response', AsyncMock()) as generate, patch.object(proactive.memory_manager, 'add_message', AsyncMock()) as save:
                    result = await manager.try_proactive(bot, 99, '又被自己蠢笑了', user_id=42)
                    self.assertEqual(result, success)
                    poke.assert_awaited_once_with('sender', reason='')
                    generate.assert_not_awaited()
                    bot.send_group_msg.assert_not_awaited()
                    self.assertEqual(manager.is_on_cooldown(99), success)
                    if success:
                        save.assert_awaited_once_with(0, 'assistant', '[已戳一戳 QQ:42]', 99)
                        self.assertFalse(await manager.try_proactive(bot, 99, '还在笑', user_id=42))
                        self.assertEqual(poke.await_count, 1)
                    else:
                        save.assert_not_awaited()
                    self.assertIsNone(tools._poke_context.get())

    def tearDown(self):
        followups.windows.pop(99, None)
        tools.clear_poke_context()
        tools.clear_meme_context()
        tools.clear_voice_context()
        tools.clear_image_context()

    async def test_proactive_voice_without_caption_opens_a_followup_window(self):
        manager = proactive.ProactiveManager()
        bot = SimpleNamespace(self_id="999", send_group_msg=AsyncMock())

        async def generate(*args, **kwargs):
            context = tools._voice_context.get()
            context["sent_in_round"] = True
            context["last_sent"] = {"message_id": 311, "delivery_status": "sent", "text": "这段是我唱的"}
            return ""

        with (
            patch.object(proactive.config, "enable_proactive", True),
            patch.object(proactive, "plan_chat_action", AsyncMock(return_value=PlannerDecision(action="reply"))),
            patch.object(manager, "generate_proactive_response", AsyncMock(side_effect=generate)),
            patch.object(proactive.memory_manager, "add_message", AsyncMock()) as save,
            patch.object(proactive.memory_manager, "record_decision", AsyncMock()),
        ):
            self.assertTrue(await manager.try_proactive(bot, 99, "歌唱比赛", user_id=42, source_id=33))
        bot.send_group_msg.assert_not_awaited()
        self.assertIn("这段是我唱的", followups.active(99).answer)
        self.assertIsNotNone(followups.quoted_anchor(99, 311))
        self.assertEqual(save.await_args.kwargs["interaction"],
                         {"kind": "media", "request_source_ids": [33], "message_ids": [311]})

    async def test_generation_failure_preserves_confirmed_media_only(self):
        for status in ("sent", "unconfirmed"):
            manager = proactive.ProactiveManager()
            bot = SimpleNamespace(self_id="999", send_group_msg=AsyncMock())

            async def generate(*args, **kwargs):
                context = tools._voice_context.get()
                context["sent_in_round"] = True
                context["last_sent"] = {"message_id": 311, "delivery_status": status, "text": "刚唱了一句"}
                raise TimeoutError("caption timed out")

            with (
                self.subTest(status=status), patch.object(followups, "windows", {}),
                patch.object(proactive.config, "enable_proactive", True),
                patch.object(proactive, "plan_chat_action", AsyncMock(return_value=PlannerDecision())),
                patch.object(manager, "generate_proactive_response", AsyncMock(side_effect=generate)) as run,
                patch.object(proactive.memory_manager, "add_message", AsyncMock(
                    return_value=SimpleNamespace(source_id=34))) as save,
                patch.object(proactive.memory_manager, "record_decision", AsyncMock()) as record,
            ):
                result = await manager.try_proactive(bot, 99, "来一句", user_id=42, source_id=33)
                self.assertEqual(result, status == "sent")
                run.assert_awaited_once()
                bot.send_group_msg.assert_not_awaited()
                save.assert_awaited_once()
                self.assertEqual(record.await_args.args[2]["delivery"], status)
                window = followups.quoted_anchor(99, 311)
                if status == "sent":
                    self.assertEqual((window.answer_source_id, window.request_start), (34, 33))
                else:
                    self.assertIsNone(window)

    async def test_proactive_image_gets_send_context_and_finishes_without_retry(self):
        manager = proactive.ProactiveManager()
        bot = SimpleNamespace(self_id='999', send_group_msg=AsyncMock(return_value={"message_id": 789}))

        async def generate_media(*args, **kwargs):
            context = tools._image_context.get()
            self.assertIsNotNone(context)
            self.assertIs(context['bot'], bot)
            self.assertEqual(context['group_id'], 99)
            self.assertEqual(context['user_id'], 42)
            context['sent_in_round'] = True
            context['last_sent'] = {'message_id': 788, 'prompt': '主动发言生成的群聊合影', 'description': '四位群友的动漫群像海报。', 'model': 'cliproxyapi:gpt-image-2', 'size': '1536x1024'}
            tools._image_context.set(context)
            return '喏，群友合影给你们整出来了。接下来再详细解释这张图的构思。'
        add_message = AsyncMock()
        generate_mock = AsyncMock(side_effect=generate_media)
        with patch.object(proactive.config, 'enable_proactive', True), patch.object(manager, 'is_on_cooldown', return_value=False), patch.object(manager, 'is_on_planner_cooldown', return_value=False), patch.object(proactive, 'plan_chat_action', AsyncMock(return_value=PlannerDecision(action='reply'))), patch.object(proactive, 'prepare_planned_meme', AsyncMock(return_value=None)), patch.object(manager, 'generate_proactive_response', generate_mock), patch.object(proactive.memory_manager, 'add_message', add_message):
            result = await manager.try_proactive(bot, group_id=99, message='生成一下你想象中的群友图片', user_id=42)
        self.assertTrue(result)
        self.assertEqual(generate_mock.await_count, 1)
        add_message.assert_awaited_once()
        memory_text = add_message.await_args.args[2]
        self.assertIn('主动发言生成的群聊合影', memory_text)
        self.assertIn('四位群友的动漫群像海报', memory_text)
        self.assertIn('喏，群友合影给你们整出来了', memory_text)
        self.assertIn('详细解释', memory_text)
        self.assertIsNotNone(followups.quoted_anchor(99, 788))
        self.assertEqual(followups.quoted_anchor(99, 788), followups.quoted_anchor(99, 789))
        self.assertEqual(len(followups.snapshot(99)), 1)
        self.assertEqual(add_message.await_args.kwargs["interaction"]["kind"], "media")
        bot.send_group_msg.assert_awaited_once_with(group_id=99, message='喏，群友合影给你们整出来了。接下来再详细解释这张图的构思')
        self.assertIsNone(tools._image_context.get())
        self.assertIsNone(tools._voice_context.get())


if __name__ == "__main__":
    unittest.main()
