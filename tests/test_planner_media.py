import json
import unittest
from unittest.mock import AsyncMock, patch

import nonebot


nonebot.init()

from src.plugins.llm_chat import planner, followups
from src.plugins.llm_chat import llm_logger
from src.plugins.llm_chat.config import get_tool_usage_prompt
from src.plugins.llm_chat.tools import get_chat_tools
from src.plugins.llm_chat.qq_addressing import MessageTarget, QQAddressing


class PlannerMediaTests(unittest.IsolatedAsyncioTestCase):
    async def test_group_image_drops_reply_segment_and_keeps_explicit_mention(self):
        from types import SimpleNamespace
        from src.plugins.llm_chat.delivery import deliver_media

        bot = SimpleNamespace(send_group_msg=AsyncMock(return_value={"message_id": 61}))
        status, _ = await deliver_media(
            bot, group_id=7, user_id=101, media_type="image", data=b"test-image",
            addressing=QQAddressing(reply_to=49, mention=202),
        )
        self.assertEqual(status, "sent")
        message = bot.send_group_msg.await_args.kwargs["message"]
        self.assertEqual([segment.type for segment in message], ["at", "text", "image"])
        self.assertEqual(message[0].data["qq"], "202")

    async def test_media_intro_is_delivered_before_image(self):
        from types import SimpleNamespace
        from src.plugins.llm_chat import agent_runner, models
        from src.plugins.llm_chat.delivery import deliver_media
        from src.plugins.llm_chat.reply_policy import select_reply_policy

        decision = planner._normalize_decision({"action": "reply", "parts": ["text", "image"]}, "reply")
        policy = select_reply_policy(decision=decision)
        manager = models.ModelManager()
        bot = SimpleNamespace(send_private_msg=AsyncMock(return_value={"message_id": 7}))

        async def respond(messages, **kwargs):
            if kwargs["role"] == "chat":
                return models.ChatResponse("这是第一版", model_spec="test:chat")
            await deliver_media(bot, group_id=None, user_id=101, media_type="image", data=b"image")
            agent_runner.current_run.get().media_delivered = True
            return models.ChatResponse("完成")

        with patch.object(manager, "_chat_impl", side_effect=respond), patch(
            "src.plugins.llm_chat.memory.memory_manager.add_message", AsyncMock()
        ):
            result = await manager.run_turn([models.Message("user", "先介绍，再发图")], reply_policy=policy,
                                            required_tool=decision.required_tool, media_followup=decision.media_followup)
        self.assertEqual(str(result), "")
        intro, image = [call.kwargs["message"] for call in bot.send_private_msg.await_args_list]
        self.assertEqual(intro.data["text"], "这是第一版")
        self.assertEqual(image[0].type, "image")

    async def test_slow_intro_leaves_time_to_send_ready_image(self):
        import asyncio
        from types import SimpleNamespace
        from src.plugins.llm_chat import agent_runner
        from src.plugins.llm_chat.delivery import deliver_media

        bot = SimpleNamespace(send_private_msg=AsyncMock(return_value={"message_id": 61}))
        run = agent_runner.AgentRunner("private_101")
        run.render_media_intro = lambda description: asyncio.sleep(10)
        token = agent_runner.current_run.set(run)
        try:
            with patch.object(run, "remaining", return_value=0.01):
                status, _ = await asyncio.wait_for(
                    deliver_media(bot, group_id=None, user_id=101, media_type="image", data=b"image"), 1,
                )
            self.assertEqual(status, "sent")
            bot.send_private_msg.assert_awaited_once()
            self.assertEqual(bot.send_private_msg.await_args.kwargs["message"][0].type, "image")
        finally:
            agent_runner.current_run.reset(token)

    async def test_voice_intro_and_media_share_one_history_and_followup(self):
        from types import SimpleNamespace
        from src.plugins.llm_chat import agent_runner, models, tools, tts, turn_delivery
        from src.plugins.llm_chat.interaction import DecisionTrace

        rejected = RuntimeError("QQ rejected")
        rejected.info = {"retcode": 100}
        first, second = {"message_id": 51}, {"message_id": 52}
        voice = tts.GeneratedSpeech(wav_bytes=b"audio", source_mime_type="audio/wav")
        for receipts, sent, ids, issue in (
            ((first, second), ["text", "voice"], [51, 52], None),
            ((None, second), ["voice"], [52], ("unconfirmed", "text")),
            ((rejected, second), ["voice"], [52], ("failed", "text")),
            ((first, None), ["text"], [51], ("unconfirmed", "voice")),
            ((first, rejected), ["text"], [51], ("failed", "voice")),
        ):
            bot = SimpleNamespace(send_group_msg=AsyncMock(side_effect=receipts))
            run = agent_runner.AgentRunner("group_7")
            response = models.ChatResponse("先听这句", model_spec="test:chat")
            response.agent_run = run
            run.render_media_intro = AsyncMock(return_value=(str(response), response))
            trace = DecisionTrace("group_7", (17,), mode="direct")
            send_caption = AsyncMock()
            with (
                self.subTest(issue=issue),
                tools.turn_tools(bot, 7, 101),
                patch.object(followups, "windows", {}),
                patch.object(tools, "_voice_last_sent_at", {}),
                patch.object(tts, "generate_speech", AsyncMock(return_value=voice)),
                patch("src.plugins.llm_chat.roles.role_available", return_value=True),
                patch("src.plugins.llm_chat.model_identity.update_group_card_for_response", AsyncMock()),
                patch.object(turn_delivery.memory_manager, "add_message", AsyncMock(
                    return_value=SimpleNamespace(source_id=18),
                )) as store,
            ):
                token = agent_runner.current_run.set(run)
                try:
                    await tools.send_voice("真正送去合成的台词")
                finally:
                    agent_runner.current_run.reset(token)
                self.assertTrue(await turn_delivery.finalize_media(
                    101, 7, bot=bot, trace=trace, send_followup=send_caption,
                ))
                run.render_media_intro.assert_awaited_once_with("真正送去合成的台词")
                self.assertEqual(bot.send_group_msg.await_count, 2)
                send_caption.assert_not_awaited()
                self.assertEqual(trace.data["sent_parts"], sent)
                self.assertEqual(trace.data["message_ids"], ids)
                self.assertEqual(trace.data["delivery"], "partial" if issue else "sent")
                if issue:
                    self.assertEqual(trace.data[issue[0] + "_parts"], [issue[1]])
                store.assert_awaited_once()
                saved = store.await_args
                self.assertEqual(saved.kwargs["interaction"]["request_source_ids"], [17])
                self.assertEqual(saved.kwargs["interaction"]["message_ids"], ids)
                self.assertEqual(saved.kwargs["model_spec"], "test:chat" if 51 in ids else None)
                self.assertEqual(saved.args[2].count("先听这句"), int(51 in ids))
                window = followups.active(7)
                self.assertEqual(window.message_ids, tuple(ids))
                self.assertEqual(window.answer_source_id, 18)
                self.assertEqual("先听这句" in window.answer, 51 in ids)
                self.assertEqual("真正送去合成的台词" in window.answer, 52 in ids)

    async def test_group_addressing_resolves_only_candidates_shown_to_planner(self):
        from src.plugins.llm_chat.proactive import proactive_manager

        current = MessageTarget(51, 101, "这是什么？")
        previous = MessageTarget(49, 202, "上一个问题")
        model = AsyncMock(return_value='{"action":"reply","reply_to_message_id":"49","mention_user_id":101,"reply_hint":["49",49,999,"问他为什么"]}')
        with (
            patch.object(planner, "_resolve_planner_context", AsyncMock(return_value="")),
            patch.object(planner.model_manager, "chat", model),
            patch.object(proactive_manager, "get_recent_targets", side_effect=lambda group: [previous] if group == 7 else []),
        ):
            decision = await planner.plan_chat_action(
                session_id="group_7", group_id=7, current_message=current.text, current_targets=(current,),
            )
            self.assertEqual(decision.addressing, QQAddressing(reply_to=49, mention=101))
            self.assertEqual(decision.reply_hint, (previous,))
            self.assertEqual([s.type for s in decision.addressing.text("接上一条")], ["reply", "at", "text", "text"])
            self.assertEqual(decision.addressing.text("补一句", first=False), "补一句")
            decision = await planner.plan_chat_action(session_id="group_8", group_id=8, current_message="继续")
            self.assertEqual(decision.addressing, QQAddressing())
            self.assertEqual(decision.reply_hint, ())
            model.return_value = '{"action":"reply","reply_to_message_id":51,"mention_user_id":101,"reply_hint":"问他为什么"}'
            decision = await planner.plan_chat_action(
                session_id="group_7", group_id=7, current_message=current.text, current_targets=(current,),
            )
            self.assertEqual(decision.addressing, QQAddressing(reply_to=51))
            self.assertEqual(decision.reply_hint, ())
            self.assertEqual([s.type for s in QQAddressing().text("[CQ:at,qq=all]")], ["text"])

    async def test_message_wording_does_not_override_planner_output(self):
        with (
            patch.object(planner.memory_manager, "get_recent_session_messages", AsyncMock(return_value=[])),
            patch.object(planner.model_manager, "chat", AsyncMock(return_value='{"action":"reply","parts":[{"type":"text"}]}')),
        ):
            for message in ["发个自拍", "把这张图的衣服换成红色", "给我来段语音"]:
                with self.subTest(message=message):
                    decision = await planner.plan_chat_action(
                        session_id="user_42", group_id=0, current_message=message, is_direct=True,
                    )
                    self.assertEqual([part.type for part in decision.parts], ["text"])

    async def test_later_quote_preserves_earlier_current_messages_recipients(self):
        first = MessageTarget(81, 101, "去问问她", origin="current", mentioned_user_ids=(303,))
        second = MessageTarget(82, 202, "我也想知道", origin="current", quoted_message_id=81, quoted_user_id=101)
        quoted = MessageTarget(81, 101, "去问问她", origin="quoted")
        with (
            patch.object(planner, "_resolve_planner_context", AsyncMock(return_value="")),
            patch.object(planner.model_manager, "chat", AsyncMock(return_value='{"action":"reply"}')),
        ):
            plan = await planner.plan_chat_action(
                session_id="group_7", group_id=7, current_message=second.text,
                current_targets=(first, second, quoted),
            )
        row, = [target for target in plan.addressing.candidates if target.message_id == 81]
        self.assertEqual((row.origin, row.mentioned_user_ids), ("current", (303,)))

    async def test_selects_existing_followup_anchor_instead_of_assuming_latest(self):
        with (
            patch.object(planner, "_resolve_planner_context", AsyncMock(return_value="")),
            patch.object(planner.model_manager, "chat", AsyncMock()) as model,
        ):
            old, new = followups.Window(1, "旧方案"), followups.Window(2, "其他问题")
            options = followups.Options.collect([(11, (old, new))])
            for label, expected in (("B2", old), ("B1", new), ("B99", None), (17, None), (None, None)):
                model.return_value = json.dumps({"action": "reply", "responding_to": label})
                decision = await planner.plan_chat_action(
                    session_id="group_7", group_id=7, current_message="那个方案还能改吗",
                    is_direct=False, followup=options,
                )
                self.assertEqual(decision.action, "reply" if expected else "silent")
                self.assertIs(decision.followup_anchor, expected)

    def test_planner_log_preview_keeps_recent_context_visible(self):
        prompt = (
            "规划规则" * 1000
            + "\n最近对话（不含下面单列的当前消息）:\n"
            + "【群员-甲】 上一张图是麦当劳薯条海报\n"
            + "当前消息:\n把这个薯条数量翻十倍"
        )

        preview = llm_logger._planner_prompt_preview(prompt)

        self.assertIn("保留最近对话", preview)
        self.assertIn("最近对话（不含下面单列的当前消息）", preview)
        self.assertIn("上一张图是麦当劳薯条海报", preview)
        self.assertIn("把这个薯条数量翻十倍", preview)

    def test_planner_history_includes_bot_media_and_excludes_current_message(self):
        history = [
            planner.LLMMessage(role="user", content="【群员-甲】 我喜欢蓝色", name="甲"),
            planner.LLMMessage(
                role="assistant",
                content="【生成图片 model=test】实际画面：蓝色汉服自拍",
            ),
            planner.LLMMessage(role="assistant", content="内部判断", is_thinking=True),
            planner.LLMMessage(role="user", content="【群员-乙】 按刚才那个来", name="乙", source_id=101),
            planner.LLMMessage(role="user", content="【群员-甲】 按刚才那个来", name="甲", source_id=102),
        ]

        context = planner._format_planner_history(
            history,
            current_source_ids=(102,),
            max_chars=6000,
        )

        self.assertIn("我喜欢蓝色", context)
        self.assertIn("蓝色汉服自拍", context)
        self.assertNotIn("内部判断", context)
        self.assertIn("【群员-乙】 按刚才那个来", context)
        self.assertNotIn("【群员-甲】 按刚才那个来", context)

    async def test_planner_prompt_loads_recent_session_history(self):
        recent = [
            planner.LLMMessage(role="user", content="我想要安静一点的语气", name="用户"),
            planner.LLMMessage(role="assistant", content="好，我记下了。", model_spec="example:writer-a"),
            planner.LLMMessage(role="assistant", content="嗯，照之前说的来。"),
        ]
        planner_call = AsyncMock(
            return_value=(
                '{"action":"reply","reason":"延续上文语气",'
                '"parts":[{"type":"voice"}]}'
            )
        )
        with (
            patch.object(
                planner.memory_manager,
                "get_recent_session_messages",
                AsyncMock(return_value=recent),
            ) as get_recent,
            patch.object(planner.model_manager, "chat", planner_call),
        ):
            await planner.plan_chat_action(
                session_id="private_42",
                group_id=0,
                current_message="那就念给我听",
                is_direct=True,
            )

        get_recent.assert_awaited_once_with(
            "private_42",
            limit=planner.config.planner_context_messages,
        )
        prompt = planner_call.await_args.args[0][0].content
        self.assertIn("我想要安静一点的语气", prompt)
        self.assertIn("Bot（writer-a）: 好，我记下了", prompt)
        self.assertIn("Bot: 嗯，照之前说的来", prompt)
        self.assertIn("当前消息:\n那就念给我听", prompt)
        self.assertIn("可选 action：reply | close\n", prompt)
        self.assertNotIn("这句没必要接时用 silent", prompt)
        self.assertNotIn("wait_seconds", prompt)
        self.assertIn('"parts"', prompt)
        self.assertNotIn("meme", prompt)
        self.assertNotIn('"response_shape"', prompt)

    def test_close_action_produces_one_terminal_text_reply(self):
        decision = planner._normalize_decision(
            {
                "action": "close",
                "topic_state": "closing",
                "reply_hint": "自然结束斗嘴",
                "parts": [{"type": "text"}, {"type": "text"}],
            },
            "reply",
        )

        self.assertTrue(decision.should_continue)
        self.assertEqual(decision.action, "close")
        self.assertEqual(decision.topic_state, "closing")
        self.assertEqual([part.type for part in decision.parts], ["text"])
        self.assertIn("不提出新问题", decision.system_hint())

    def test_exhausted_topic_suppresses_a_contradictory_reply(self):
        decision = planner._normalize_decision(
            {
                "action": "reply",
                "topic_state": "exhausted",
                "reason": "已经连续斗嘴很多轮，没有新信息",
            },
            "reply",
        )

        self.assertEqual(decision.action, "silent")
        self.assertEqual(decision.topic_state, "exhausted")
        self.assertFalse(decision.should_continue)

    def test_terminal_actions_never_authorize_tools(self):
        for action in ("silent", "wait"):
            for media in ("image", "web_image", "voice", "meme"):
                with self.subTest(action=action, media=media):
                    decision = planner._normalize_decision(
                        {"action": action, "parts": ["text", {"type": media}]}, "reply")
                    self.assertEqual(decision.action, action)
                    self.assertFalse(decision.parts)
                    self.assertFalse(decision.required_tool)
                    self.assertFalse(decision.should_continue)

    def test_new_media_request_reopens_an_exhausted_topic(self):
        decision = planner._normalize_decision(
            {
                "action": "reply",
                "topic_state": "exhausted",
                "parts": [{"type": "image"}],
            },
            "reply",
        )

        self.assertEqual(decision.action, "reply")
        self.assertEqual(decision.topic_state, "active")
        self.assertEqual(decision.required_tool, "generate_image")

    def test_media_tools_are_only_exposed_when_planner_requires_them(self):
        def names(required_tool=None):
            return {
                item["function"]["name"]
                for item in get_chat_tools(required_tool)
            }

        normal = names()
        image = names("generate_image")
        voice = names("send_voice")

        self.assertNotIn("generate_image", normal)
        self.assertNotIn("send_voice", normal)
        self.assertIn("generate_image", image)
        self.assertNotIn("send_voice", image)
        self.assertIn("send_voice", voice)
        self.assertNotIn("generate_image", voice)
        self.assertTrue({"search_web", "send_poke", "recall_history"} <= normal)

    def test_tool_prompt_matches_selected_media_tool(self):
        normal = get_tool_usage_prompt()
        image = get_tool_usage_prompt("generate_image")
        voice = get_tool_usage_prompt("send_voice")
        image_only = get_tool_usage_prompt(
            "generate_image",
            media_followup=False,
        )

        self.assertNotIn("`generate_image`", normal)
        self.assertNotIn("`send_voice`", normal)
        self.assertIn("`generate_image`", image)
        self.assertNotIn("`send_voice`", image)
        self.assertIn("`send_voice`", voice)
        self.assertNotIn("`generate_image`", voice)
        self.assertIn("媒体后面没有 text", image_only)
        self.assertNotIn("media_only", image_only)

    def test_recall_is_not_a_planner_action_and_media_still_runs(self):
        decision = planner._normalize_decision(
            {
                "action": "recall",
                "parts": [{"type": "image"}],
            },
            "reply",
        )

        self.assertEqual(decision.action, "reply")
        self.assertEqual(decision.required_tool, "generate_image")
        self.assertEqual([part.type for part in decision.parts], ["image"])
        self.assertFalse(decision.media_followup)
        self.assertNotIn("recall", planner.CHAT_ACTIONS)

    def test_media_can_be_followed_by_an_explicit_text_part(self):
        decision = planner._normalize_decision(
            {
                "action": "reply",
                "parts": [{"type": "image"}, {"type": "text"}],
            },
            "reply",
        )

        self.assertEqual([part.type for part in decision.parts], ["image", "text"])
        self.assertTrue(decision.media_followup)

    def test_meme_is_an_ordered_reply_part_not_an_action(self):
        decision = planner._normalize_decision(
            {
                "action": "reply",
                "reason": "适合先接一句再用表情包收尾",
                "parts": [
                    {"type": "text"},
                    {"type": "meme", "topic": "funny"},
                ],
            },
            "reply",
        )

        self.assertEqual(decision.action, "reply")
        self.assertEqual(
            [(part.type, part.topic) for part in decision.parts],
            [("text", ""), ("meme", "funny")],
        )
        self.assertEqual(decision.meme_topic, "funny")
        self.assertNotIn("meme", planner.CHAT_ACTIONS)

    def test_legacy_meme_action_is_converted_to_reply_parts(self):
        decision = planner._normalize_decision(
            {
                "action": "meme",
                "meme_topic": "shock",
                "response_shape": "meme_then_text",
            },
            "reply",
        )

        self.assertEqual(decision.action, "reply")
        self.assertEqual(
            [(part.type, part.topic) for part in decision.parts],
            [("meme", "shock"), ("text", "")],
        )

    async def test_planner_output_exposes_required_tool(self):
        with (
            patch.object(
                planner.memory_manager,
                "get_recent_session_messages",
                AsyncMock(return_value=[]),
            ),
            patch.object(
                planner.model_manager,
                "chat",
                AsyncMock(
                    return_value=(
                        '{"action":"reply","reason":"用户想听声音",'
                        '"parts":[{"type":"voice"}]}'
                    )
                ),
            ),
        ):
            decision = await planner.plan_chat_action(
                session_id="private_42",
                group_id=0,
                current_message="念给我听",
                is_direct=True,
            )

        self.assertEqual(decision.action, "reply")
        self.assertEqual(decision.required_tool, "send_voice")
        self.assertEqual([part.type for part in decision.parts], ["voice"])
        self.assertFalse(decision.media_followup)


if __name__ == "__main__":
    unittest.main()
