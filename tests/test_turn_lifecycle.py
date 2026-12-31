import asyncio
import unittest
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, PropertyMock, patch

import nonebot
from nonebot.adapters.onebot.v11 import Message as QQMessage

nonebot.init()

from src.plugins.llm_chat import turn_delivery
from src.plugins.llm_chat import agent_runner, chat, conversation, models, tools
from src.plugins.llm_chat.planner import PlannerDecision


def event(text, *, user_id=42, group_id=9701, message_id=1):
    return SimpleNamespace(
        group_id=group_id, user_id=user_id, self_id=999, message_id=message_id,
        sender=SimpleNamespace(card=str(user_id), nickname=str(user_id)),
        message=QQMessage(text), to_me=True, get_plaintext=lambda: text,
    )


@contextmanager
def chat_dependencies():

    async def context(**kwargs):
        return [models.Message('user', kwargs['user_content'])]
    with ExitStack() as stack:
        for name, value in (('get_history', AsyncMock(return_value=[])), ('get_session_model', lambda *args: None), ('add_message', AsyncMock())):
            stack.enter_context(patch.object(chat.memory_manager, name, value))
        stack.enter_context(patch.object(chat, 'build_context_messages', side_effect=context))
        stack.enter_context(patch.object(chat, 'prepare_planned_meme', AsyncMock(return_value=None)))
        stack.enter_context(patch('src.plugins.llm_chat.model_identity.update_group_card_for_response', AsyncMock()))
        stack.enter_context(patch.object(agent_runner, '_runtime_path', None))
        yield


class TurnLifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def asyncTearDown(self):
        await chat.close_chat_tasks()
        conversation.start()
        for clear in (tools.clear_poke_context, tools.clear_meme_context,
                      tools.clear_image_context, tools.clear_voice_context):
            clear()

    async def test_turn_tools_restore_outer_scope_on_cancellation_and_setup_failure(self):
        contexts = (tools._poke_context, tools._meme_context, tools._voice_context, tools._image_context)
        with tools.turn_tools(object(), 77, 42, history_request_ids=(13,)):
            outer = [var.get() for var in contexts]
            with self.assertRaises(asyncio.CancelledError):
                with tools.turn_tools(object(), 88, 10, single_author=False):
                    self.assertFalse(tools._poke_context.get()["allow_sender_alias"])
                    self.assertFalse(tools._image_context.get()["allow_auto_reference"])
                    raise asyncio.CancelledError
            with patch.object(tools, "set_image_context", side_effect=ValueError):
                with self.assertRaises(ValueError), tools.turn_tools(object(), None, 14):
                    self.fail("failed to initialize")
            for var, old in zip(contexts, outer):
                self.assertIs(var.get(), old)
        self.assertTrue(all(var.get() is None for var in contexts))

    async def test_current_sources_follow_single_merged_private_and_proactive_turns(self):
        from src.plugins.llm_chat import proactive

        sent = []

        async def capture(*args, **kwargs):
            sent.append(tools._poke_context.get()["history_request_ids"])
            return ""

        first, second = event("一样"), event("一样", user_id=84, message_id=2)
        first._llm_memory_source_id, second._llm_memory_source_id = 201, 205
        batch = [chat.PendingMessage(item.user_id, "甲", "一样", item) for item in (first, second)]
        with (
            chat_dependencies(),
            patch.object(chat, "plan_chat_action", AsyncMock(return_value=PlannerDecision())),
            patch.object(chat.model_manager, "run_turn", side_effect=capture),
            patch.object(turn_delivery, "finish_response_turn", AsyncMock()),
        ):
            with patch.object(chat, "GroupMessageEvent", SimpleNamespace):
                await chat.handle_merged_chat(object(), 9701, batch[:1])
                await chat.handle_merged_chat(object(), 9701, batch)
            with patch.object(chat, "PrivateMessageEvent", SimpleNamespace):
                chat.memory_manager.add_message.return_value = models.Message("user", "一样", source_id=207)
                private = chat.PendingMessage(42, "42", "一样", event("一样", group_id=None))
                await chat._reply_to_messages(object(), None, [private], PlannerDecision())
            manager = proactive.ProactiveManager()
            with (
                patch.object(proactive.config, "enable_proactive", True),
                patch.object(proactive, "plan_chat_action", AsyncMock(return_value=PlannerDecision())),
                patch.object(manager, "generate_proactive_response", side_effect=capture),
            ):
                await manager.try_proactive(SimpleNamespace(self_id=999), 9701, "一样", 42, source_id=208)
        self.assertEqual(sent, [(201,), (201, 205), (207,), (208,)])
        self.assertIsNone(tools._poke_context.get())

    async def test_correction_arriving_during_render_becomes_the_next_batch(self):
        entered, release = asyncio.Event(), asyncio.Event()
        rendered_questions = []
        bot = SimpleNamespace(send=AsyncMock())

        async def model_call(messages, **kwargs):
            if kwargs["role"] == "planner":
                return models.ChatResponse("已整理回答依据")
            question = next(m.content for m in messages if m.content.startswith("用户本轮问题："))
            rendered_questions.append(question)
            if len(rendered_questions) == 1:
                entered.set()
                await release.wait()
                return models.ChatResponse("第一轮回答")
            return models.ChatResponse("更正后的回答")

        async def resolve(_bot, incoming):
            return chat.ResolvedIncomingMessage(plain_text=incoming.get_plaintext())

        with (
            chat_dependencies(),
            patch.object(chat, "GroupMessageEvent", SimpleNamespace),
            patch.object(chat.config, "aggregation_window", 0),
            patch.object(chat, "resolve_incoming_message", side_effect=resolve),
            patch.object(chat, "download_images_as_base64", AsyncMock(return_value=[])),
            patch.object(chat, "plan_chat_action", AsyncMock(return_value=PlannerDecision())),
            patch.object(chat.model_manager, "_chat_impl", side_effect=model_call),
        ):
            await chat.handle_chat(bot, event("查询今年的结果"))
            worker = chat.aggregation_buffers[9701].task
            try:
                await asyncio.wait_for(entered.wait(), 2)
                await chat.handle_chat(bot, event("我说的是去年", message_id=2))
                self.assertFalse(worker.done())
                release.set()
                await asyncio.wait_for(worker, 2)
            finally:
                release.set()
                if not worker.done():
                    worker.cancel()
                    await asyncio.gather(worker, return_exceptions=True)
        self.assertEqual(len(rendered_questions), 2)
        self.assertIn("查询今年的结果", rendered_questions[0])
        self.assertIn("我说的是去年", rendered_questions[1])
        self.assertEqual([call.args[1] for call in bot.send.await_args_list],
                         ["第一轮回答", "更正后的回答"])

    async def test_started_wait_turns_survive_new_messages_and_remain_shutdown_tracked(self):
        for merged in (False, True):
            with self.subTest(merged=merged):
                entered = asyncio.Event()

                async def executing(*args, **kwargs):
                    entered.set()
                    await asyncio.Event().wait()

                incoming = event("继续这个请求", group_id=9702)
                decisions = [PlannerDecision(action="wait"), PlannerDecision()]
                with (
                    patch.object(chat, "GroupMessageEvent", SimpleNamespace),
                    patch.object(chat, "plan_chat_action", AsyncMock(side_effect=decisions)),
                    patch.object(chat.config, "enable_reply_judge", True),
                    patch.object(PlannerDecision, "wait_delay_seconds", new_callable=PropertyMock, return_value=0),
                    patch.object(chat, "_reply_to_messages", side_effect=executing),
                    patch.object(chat, "end_wait", AsyncMock()) as settle_wait,
                ):
                    batch = [chat.PendingMessage(42, "甲", "继续这个请求", incoming)]
                    if merged:
                        batch.append(chat.PendingMessage(42, "甲", "补充", event("补充", group_id=9702, message_id=2)))
                    await chat.handle_merged_chat(object(), 9702, batch)
                    key = (9702, frozenset({42}))
                    worker = chat.planner_wait_tasks[key]
                    try:
                        await asyncio.wait_for(entered.wait(), 2)
                        self.assertNotIn(key, chat.planner_wait_tasks)
                        self.assertIn(worker, conversation._active_tasks)
                        chat._cancel_planner_wait(9702)
                        self.assertFalse(worker.cancelling())
                        await conversation.close()
                        self.assertTrue(worker.done())
                        settle_wait.assert_not_awaited()
                    finally:
                        conversation.start()
                        if not worker.done():
                            worker.cancel()
                        await asyncio.gather(worker, return_exceptions=True)

    async def test_wait_does_not_let_another_speaker_cancel_or_replace_the_request(self):
        key = (9702, frozenset({42}))
        other_key = (9702, frozenset({84}))
        first = event("等我补一下条件", group_id=9702)
        other = event("另一件事", group_id=9702, user_id=84, message_id=2)

        async def wait_for(incoming):
            pending = chat.PendingMessage(incoming.user_id, "成员", incoming.get_plaintext(), incoming)
            await chat.handle_merged_chat(object(), 9702, [pending])
            await asyncio.sleep(0)

        with (
            patch.object(chat.config, "enable_reply_judge", True),
            patch.object(chat, "plan_chat_action", AsyncMock(return_value=PlannerDecision(action="wait", wait_seconds=30))),
            patch.object(chat, "resolve_incoming_message", AsyncMock(return_value=chat.ResolvedIncomingMessage(plain_text="新请求"))),
            patch.object(chat, "add_to_aggregation_buffer", AsyncMock()),
        ):
            await wait_for(first)
            old = chat.planner_wait_tasks[key]
            await chat._handle_chat(object(), other)
            await wait_for(other)
            second = chat.planner_wait_tasks[other_key]
            self.assertFalse(old.cancelling())
            await chat._handle_chat(object(), first)
            await wait_for(first)
            replacement = chat.planner_wait_tasks[key]
            await asyncio.gather(old, return_exceptions=True)
            self.assertTrue(old.cancelled())
            self.assertIs(chat.planner_wait_tasks[key], replacement)
            self.assertFalse(second.cancelling())
            chat._cancel_planner_wait(9702)
            await asyncio.gather(replacement, second, return_exceptions=True)
            self.assertTrue(replacement.cancelled() and second.cancelled())

    async def test_unresolved_implicit_thread_can_still_be_declined(self):
        from src.plugins.llm_chat import followups

        group = 9784
        self.addCleanup(followups.windows.pop, group, None)
        for text in ("第一条", "第二条"):
            followups.answered(group, text)
        incoming = event("这段已经讲过了", group_id=group)
        incoming.to_me = False
        pending = chat.PendingMessage(42, "甲", incoming.get_plaintext(), incoming)
        bot = SimpleNamespace(send=AsyncMock(return_value={"message_id": 551}))

        async def model_call(messages, **kwargs):
            if kwargs["role"] == "planner":
                agent_runner.current_run.get().should_reply = False
            return models.ChatResponse("上次已经解释过了")

        with (
            chat_dependencies(),
            patch.object(chat, "GroupMessageEvent", SimpleNamespace),
            patch.object(chat, "plan_chat_action", AsyncMock(return_value=PlannerDecision())),
            patch.object(chat.model_manager, "_chat_impl", side_effect=model_call) as generate,
        ):
            await chat.handle_merged_chat(bot, group, [pending])
            extra = event("嗯", group_id=group, message_id=2)
            extra.to_me = False
            await chat.handle_merged_chat(bot, group, [pending, chat.PendingMessage(42, "甲", "嗯", extra)])
        self.assertEqual([call.kwargs["role"] for call in generate.await_args_list], ["planner", "planner"])
        bot.send.assert_not_awaited()
        self.assertEqual(len(followups.snapshot(group)), 2)

    async def test_poke_only_request_finishes_after_confirmed_poke(self):
        for merged in (False, True):
            incoming = event("只戳一下", group_id=9703)
            decision = PlannerDecision(action="poke", poke_target_id="sender", parts=[])
            bot = SimpleNamespace(call_api=AsyncMock(return_value={"ok": True}), send=AsyncMock())
            with (
                self.subTest(merged=merged),
                chat_dependencies(),
                patch.object(chat, "GroupMessageEvent", SimpleNamespace),
                patch.object(chat, "plan_chat_action", AsyncMock(return_value=decision)),
                patch.object(chat.model_manager, "run_turn", AsyncMock(return_value="多余的话")) as generate,
            ):
                batch = [chat.PendingMessage(42, "甲", incoming.get_plaintext(), incoming)]
                if merged:
                    batch.append(chat.PendingMessage(42, "甲", "一下", event("一下", group_id=9703, message_id=2)))
                await chat.handle_merged_chat(bot, 9703, batch)
                bot.call_api.assert_awaited_once_with("send_poke", group_id=9703, user_id=42)
                chat.memory_manager.add_message.assert_awaited_once_with(0, "assistant", "[已戳一戳 QQ:42]", 9703)
                generate.assert_not_awaited()
                bot.send.assert_not_awaited()

    async def test_multiuser_poke_is_replanned_for_the_actual_request_author(self):
        first = chat.PendingMessage(101, "甲", "普通问题", event("普通问题", user_id=101, group_id=9703))
        second = chat.PendingMessage(202, "乙", "戳我", event("戳我", user_id=202, group_id=9703, message_id=2))
        bot = SimpleNamespace(call_api=AsyncMock(return_value={"ok": True}), send=AsyncMock())
        plan = AsyncMock(side_effect=[
            PlannerDecision(action="poke", poke_target_id="sender", parts=[]),
            PlannerDecision(),
            PlannerDecision(action="poke", poke_target_id="sender", parts=[]),
        ])
        with (
            chat_dependencies(),
            patch.object(chat, "plan_chat_action", plan),
            patch.object(chat.model_manager, "run_turn", AsyncMock(return_value="")),
        ):
            await chat.handle_merged_chat(bot, 9703, [first, second])
        bot.call_api.assert_awaited_once_with("send_poke", group_id=9703, user_id=202)
        self.assertEqual(plan.await_count, 3)
        self.assertNotIn("戳我", plan.await_args_list[1].kwargs["current_message"])
        self.assertNotIn("普通问题", plan.await_args_list[2].kwargs["current_message"])

    async def test_reset_during_delivery_checkpoint_prevents_transport_send(self):
        entered, release = asyncio.Event(), asyncio.Event()
        run = agent_runner.AgentRunner("user_9704")
        send = AsyncMock()

        async def checkpoint(*, strict=False):
            if strict:
                entered.set()
                await release.wait()

        @conversation.serialized_turn(lambda: "user_9704")
        async def deliver():
            conversation.ensure_send_allowed()
            await run.deliver("旧回复", send)

        with patch.object(run, "checkpoint", side_effect=checkpoint), \
                patch.object(run, "validate_scope", AsyncMock()):
            task = asyncio.create_task(deliver())
            try:
                await asyncio.wait_for(entered.wait(), 2)
                conversation.invalidate("user_9704")
                release.set()
                await asyncio.wait_for(task, 2)
            finally:
                release.set()
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
        send.assert_not_awaited()

    async def test_multiuser_dynamic_poke_rejects_ambiguous_sender_without_api_call(self):
        bot = SimpleNamespace(call_api=AsyncMock(), send_group_msg=AsyncMock())
        tools.set_poke_context(9705, 101, bot, allow_sender_alias=False)
        for alias in ("sender", "SENDER"):
            result = await tools.send_poke(alias)
            self.assertIn("明确指定目标QQ号", result)
        bot.call_api.assert_not_awaited()
        bot.send_group_msg.assert_not_awaited()
        self.assertEqual(tools._poke_context.get()["poke_results"], {})

    async def test_multiuser_dynamic_poke_allows_an_explicit_qq_target(self):
        bot = SimpleNamespace(call_api=AsyncMock(return_value={"ok": True}))
        tools.set_poke_context(9706, 101, bot, allow_sender_alias=False)
        result = await tools.send_poke("202")
        self.assertIn("已发送给 202", result)
        bot.call_api.assert_awaited_once_with("send_poke", group_id=9706, user_id=202)


if __name__ == "__main__":
    unittest.main()
