import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import nonebot


nonebot.init()

from src.plugins.llm_chat import turn_delivery
from src.plugins.llm_chat import chat, tools
from src.plugins.llm_chat.planner import PlannerDecision


class AggregatedChatTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        patcher = patch.object(chat, "plan_chat_action", AsyncMock(return_value=PlannerDecision(action="reply")))
        self.planner = patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self):
        tools.clear_poke_context()
        tools.clear_meme_context()
        tools.clear_voice_context()
        tools.clear_image_context()

    async def asyncTearDown(self):
        await chat.close_chat_tasks()

    async def test_new_message_does_not_cancel_active_batch(self):
        started, release = asyncio.Event(), asyncio.Event()
        batches = []
        async def process(bot, group_id, messages, *, _collected_until=None):
            batches.append([message.message for message in messages])
            if len(batches) == 1:
                started.set()
                await release.wait()
        event = SimpleNamespace(group_id=919,user_id=42,sender=SimpleNamespace(card="甲",nickname="甲"))
        with patch.object(chat.config,"aggregation_window",0), patch.object(chat,"handle_merged_chat",AsyncMock(side_effect=process)):
            await chat.add_to_aggregation_buffer(object(),event,"first",[],[])
            await started.wait()
            worker = chat.aggregation_buffers[919].task
            await chat.add_to_aggregation_buffer(object(),event,"second",[],[])
            self.assertIs(chat.aggregation_buffers[919].task, worker)
            self.assertFalse(worker.cancelled())
            release.set()
            await worker
        self.assertEqual(batches, [["first"],["second"]])

    async def test_direct_and_implicit_use_the_same_quiet_and_hard_deadlines(self):
        now = asyncio.get_running_loop().time()
        with (
            patch.object(chat.config, "aggregation_window", 10),
            patch.object(chat.config, "aggregation_max_wait_seconds", 15),
            patch.object(chat, "handle_merged_chat", AsyncMock()) as handle,
        ):
            for direct in (True, False):
                for first_age, last_age in ((30, 0), (12, 12)):
                    item = self._pending_message(42, "甲", "still typing")
                    item.event.to_me = direct
                    chat.aggregation_buffers[918] = chat.AggregationBuffer(
                        messages=[item], first_received_at=now - first_age, last_received_at=now - last_age,
                    )
                    await asyncio.wait_for(chat.delayed_process(object(), 918), timeout=0.5)
                    handle.assert_awaited_once()
                    handle.reset_mock()

    async def test_arrival_order_and_elapsed_wait_survive_enrichment_and_batch_split(self):
        now = asyncio.get_running_loop().time()
        sender = SimpleNamespace(card="甲", nickname="甲")
        with (
            patch.object(chat.config, "aggregation_max_messages", 1),
            patch.object(chat.config, "aggregation_window", 10),
            patch.object(chat.config, "aggregation_max_wait_seconds", 15),
            patch.object(chat, "handle_merged_chat", AsyncMock()) as handle,
        ):
            for message, age in (("后来补充", 11), ("识图较慢", 12)):
                event = SimpleNamespace(group_id=912, user_id=42, sender=sender, to_me=True,
                                        _llm_received_at=now - age)
                await chat.add_to_aggregation_buffer(None, event, message, [], [])
            await asyncio.wait_for(chat.aggregation_buffers[912].task, timeout=1)
        self.assertEqual([call.args[2][0].message for call in handle.await_args_list], ["识图较慢", "后来补充"])
        self.assertEqual(handle.await_args_list[0].kwargs["_collected_until"], now - 11)

    async def test_unready_image_does_not_extend_batch_past_hard_deadline(self):
        now = asyncio.get_running_loop().time()
        sender = SimpleNamespace(card="甲", nickname="甲")
        event = SimpleNamespace(group_id=913, user_id=42, sender=sender, to_me=True, _llm_received_at=now - 16)
        with (
            patch.object(chat.config, "aggregation_window", 10),
            patch.object(chat.config, "aggregation_max_wait_seconds", 15),
            patch.object(chat, "handle_merged_chat", AsyncMock()) as handle,
        ):
            chat._reserve_image_slot(SimpleNamespace(group_id=913, _llm_received_at=now - 8))
            await chat.add_to_aggregation_buffer(None, event, "先发的请求", [], [])
            await asyncio.wait_for(chat.aggregation_buffers[913].task, timeout=1)
        handle.assert_awaited_once()

    async def test_busy_implicit_window_uses_one_decision_and_requested_turns_keep_their_budget(self):
        items = [self._pending_message(42, "甲", str(i)) for i in range(9)]
        for item in items:
            item.event.to_me = False
            item.event.user_id = item.user_id
        buffer = chat.AggregationBuffer(messages=items.copy())
        chat.aggregation_buffers[916] = buffer
        handle = AsyncMock()
        with patch.object(chat.config, "aggregation_max_messages", 3), patch.object(chat, "handle_merged_chat", handle):
            self.assertIsNone(buffer.first_requested())
            await chat.process_aggregated_messages(object(), 916)
            self.assertEqual(handle.await_args.args[2], items)
            buffer.messages = items.copy()
            items[2].event._llm_image_followups = {1: "请补图"}
            self.assertEqual(buffer.first_requested(), 2)
            items[0].event.to_me = True
            self.assertEqual(buffer.first_requested(), 0)
            await chat.process_aggregated_messages(object(), 916)
            self.assertEqual(handle.await_args.args[2], items[:3])

    async def test_implicit_messages_use_the_group_aggregation_window(self):
        bot = object()
        handle = AsyncMock()
        sender = SimpleNamespace(card="甲", nickname="甲")
        events = [SimpleNamespace(group_id=917, user_id=uid, sender=sender, to_me=False,
                                  get_plaintext=lambda text=text: text)
                  for uid, text in [(42, "是接上句"), (84, "再补一句")]]

        async def prepare(bot, event):
            return SimpleNamespace(message=event.get_plaintext(), images_base64=[], faces=[])

        with (
            patch.object(chat.config, "aggregation_window", 0.05),
            patch.object(chat, "prepare_incoming_message", side_effect=prepare),
            patch.object(chat, "handle_merged_chat", handle),
        ):
            for event in events:
                await chat._handle_chat(bot, event)
            handle.assert_not_awaited()
            await asyncio.wait_for(chat.aggregation_buffers[917].task, timeout=1)
        handle.assert_awaited_once()
        self.assertEqual([item.user_id for item in handle.await_args.args[2]], [42, 84])

    async def test_full_buffer_keeps_direct_requests_and_requested_uploads_ahead_of_chatter(self):
        sender = SimpleNamespace(card="甲", nickname="甲")
        with patch.object(chat.config, "aggregation_max_messages", 5), patch.object(chat, "_skip_group_events", AsyncMock()) as skip:
            for i in range(32):
                event = SimpleNamespace(group_id=914, user_id=42, sender=sender, message_id=i, to_me=i == 0)
                if i == 1:
                    event._llm_image_followups = {3: "发张图"}
                await chat.add_to_aggregation_buffer(None, event, str(i), [], [])
            buffer = chat.aggregation_buffers[914]
            self.assertEqual(len(buffer.messages), 30)
            self.assertEqual([pm.event.message_id for pm in buffer.messages[:3]], [0, 1, 4])
            self.assertEqual([call.args[1][0].message_id for call in skip.await_args_list], [2, 3])

    @staticmethod
    def _pending_message(user_id: int, sender_name: str, message: str):
        return chat.PendingMessage(
            user_id=user_id,
            sender_name=sender_name,
            message=message,
            event=SimpleNamespace(to_me=True),
        )

    async def test_merged_text_reply_uses_first_message_user_context(self):
        first = self._pending_message(42, "甲", "第一条")
        second = self._pending_message(84, "乙", "第二条")
        bot = SimpleNamespace(send=AsyncMock(return_value={"message_id": 700}))
        finalize_turn = AsyncMock(return_value=False)
        add_message = AsyncMock()

        with (
            patch.object(chat.memory_manager, "get_history", AsyncMock(return_value=[])),
            patch.object(chat.memory_manager, "get_session_model", return_value="test-model"),
            patch.object(chat.memory_manager, "add_message", add_message),
            patch.object(chat, "prepare_planned_meme", AsyncMock(return_value=None)),
            patch.object(chat, "build_context_messages", AsyncMock(return_value=[])),
            patch.object(chat.model_manager, "run_turn", AsyncMock(return_value="聚合回复")),
            patch("src.plugins.llm_chat.model_identity.update_group_card_for_response", AsyncMock()),
            patch.object(turn_delivery, "finalize_media", finalize_turn),
        ):
            await chat.handle_merged_chat(bot, 99, [first, second])

        self.assertEqual(finalize_turn.await_count, 1)
        self.assertEqual(finalize_turn.await_args.args, (42, 99))
        self.assertEqual(finalize_turn.await_args.kwargs["followup_text"], "聚合回复")
        self.assertTrue(callable(finalize_turn.await_args.kwargs["send_followup"]))
        bot.send.assert_awaited_once_with(first.event, "聚合回复")
        add_message.assert_awaited_once_with(0, "assistant", "聚合回复", 99, model_spec=None,
                                             interaction={"kind": "reply", "message_ids": [700]})
        self.planner.assert_awaited_once()
        self.assertIn("第一条", self.planner.await_args.kwargs["current_message"])
        self.assertIn("第二条", self.planner.await_args.kwargs["current_message"])

    async def test_delivered_image_question_replaces_previous_followup(self):
        from src.plugins.llm_chat import followups
        from src.plugins.llm_chat.reply_policy import MEDIA_REPLY

        event = self._pending_message(42, "甲", "发张图").event
        followups.answered(99, "晚饭吃什么？")
        self.addCleanup(followups.windows.pop, 99, None)
        bot = SimpleNamespace(send=AsyncMock(return_value={"message_id": 700}))
        with (patch("src.plugins.llm_chat.tools.get_last_sent_image", return_value={"model": "test"}),
              patch.object(chat.memory_manager, "add_message", AsyncMock())):
            await turn_delivery.finish_response_turn(bot, event, 42, 99, response="天空换成什么颜色？",
                                             reply_policy=MEDIA_REPLY, planner_decision=None, planned_meme=None)
        bot.send.assert_awaited_once()
        self.assertEqual(followups.active(99).answer, "天空换成什么颜色？")

    async def test_media_followup_tracks_only_confirmed_parts_and_the_right_thread(self):
        from src.plugins.llm_chat import followups
        from src.plugins.llm_chat.reply_policy import MEDIA_REPLY

        for kind, caption, confirmed, caption_ok in (
            ("image", "", True, False), ("voice", "", True, False),
            ("image", "还要一张吗", True, True), ("voice", "还要一段吗", True, False),
            ("image", "", False, False), ("image", "这次发到了吗", False, True),
        ):
            with self.subTest(kind=kind, caption=caption, confirmed=confirmed):
                followups.windows.clear()
                followups.answered(99, "另一个话题", message_ids=(400,))
                followups.answered(99, "原问题", message_ids=(401,))
                anchor = followups.quoted_anchor(99, 401)
                event = self._pending_message(42, "甲", "换成蓝色").event
                receipt = {"message_id": "501", "delivery_status": "sent" if confirmed else "unconfirmed",
                           "description": "蓝色的天空", "text": "蓝色的天空", "prompt": "内部生成参数"}
                bot = SimpleNamespace(send=AsyncMock(return_value={"message_id": 502} if caption_ok else {}))
                trace = chat.DecisionTrace("group_99", (1234,), mode="followup")
                with (
                    patch.object(tools, f"get_last_sent_{kind}", return_value=receipt),
                    patch.object(chat.memory_manager, "add_message", AsyncMock()) as save,
                ):
                    await turn_delivery.finish_response_turn(
                        bot, event, 42, 99, previous=anchor, response=caption, reply_policy=MEDIA_REPLY,
                        planner_decision=PlannerDecision(followup_anchor=anchor), planned_meme=None, trace=trace,
                    )
                self.assertEqual(bot.send.await_count, int(bool(caption)))
                latest = next(w for w in followups.snapshot(99) if w.thread == anchor.thread)
                self.assertEqual(followups.quoted_anchor(99, 501), latest if confirmed else None)
                self.assertEqual(followups.quoted_anchor(99, 502), latest if caption_ok else None)
                self.assertEqual(len(followups.snapshot(99)), 2)
                answer = latest.answer
                self.assertEqual("蓝色的天空" in answer, confirmed)
                self.assertNotIn("内部生成参数", answer)
                if caption:
                    self.assertEqual(caption in answer, caption_ok)
                detail = save.await_args.kwargs["interaction"]
                self.assertEqual(detail["kind"], "media")
                self.assertEqual(detail["request_source_ids"], [1234])
                self.assertEqual({int(mid) for mid in detail.get("message_ids", ())},
                                 ({501} if confirmed else set()) | ({502} if caption_ok else set()))
                if not confirmed and not caption_ok:
                    self.assertEqual(answer, "原问题")
                    self.assertEqual(trace.data["delivery"], "unconfirmed")
                elif (caption and not caption_ok) or not confirmed:
                    self.assertEqual(trace.data["delivery"], "partial")

    def test_unaddressed_merged_answer_does_not_consume_either_quoted_thread(self):
        from src.plugins.llm_chat import followups

        self.addCleanup(followups.windows.pop, 912, None)
        events = []
        for user, message_id in ((42, 105), (84, 106)):
            followups.answered(912, str(user), message_ids=(message_id,))
            events.append(SimpleNamespace(user_id=user, reply=SimpleNamespace(message_id=message_id)))
        self.assertIsNone(chat._direct_followup_anchor(912, events, chat.QQAddressing()))
        self.assertEqual(chat._direct_followup_anchor(912, events, chat.QQAddressing(audience=(84,))),
                         followups.quoted_anchor(912, 106))

    async def test_declined_implicit_reply_does_not_deliver_its_preselected_meme(self):
        from src.plugins.llm_chat.models import ChatResponse
        from src.plugins.llm_chat.planner import PlannerDecision, ReplyPart
        from src.plugins.llm_chat.reply_policy import select_reply_policy

        from src.plugins.llm_chat.followups import Window
        decision = PlannerDecision(parts=[ReplyPart("text"), ReplyPart("meme", "funny")], followup_anchor=Window(1, "回答"))
        response = ChatResponse("")
        response.agent_run = SimpleNamespace(should_reply=False)
        with (patch.object(turn_delivery, "finalize_media", AsyncMock(return_value=False)) as finalize,
              patch.object(turn_delivery, "send_response_turn", AsyncMock()) as send,
              patch.object(chat.memory_manager, "add_message", AsyncMock()) as save):
            await turn_delivery.finish_response_turn(
                SimpleNamespace(), self._pending_message(42, "甲", "还是那个条件").event, 42, 99,
                previous=decision.followup_anchor, response=response, reply_policy=select_reply_policy(decision=decision),
                planner_decision=decision, planned_meme={"topic": "funny"},
            )
        finalize.assert_awaited_once()
        send.assert_not_awaited()
        save.assert_not_awaited()

    async def test_merged_model_error_can_finalize_media_for_primary_user(self):
        pending = self._pending_message(42, "甲", "请发语音")
        bot = SimpleNamespace(send=AsyncMock())
        finalize_turn = AsyncMock(return_value=True)

        with (
            patch.object(chat.memory_manager, "get_history", AsyncMock(return_value=[])),
            patch.object(chat.memory_manager, "get_session_model", return_value="test-model"),
            patch.object(chat, "prepare_planned_meme", AsyncMock(return_value=None)),
            patch.object(chat, "build_context_messages", AsyncMock(return_value=[])),
            patch.object(
                chat.model_manager,
                "chat",
                AsyncMock(side_effect=RuntimeError("provider failed after tool call")),
            ),
            patch.object(turn_delivery, "finalize_media", finalize_turn),
        ):
            await chat.handle_merged_chat(bot, 99, [pending])

        finalize_turn.assert_awaited_once()
        self.assertEqual(finalize_turn.await_args.args, (42, 99))
        self.assertIsNone(finalize_turn.await_args.kwargs["previous"])
        bot.send.assert_not_awaited()

    async def test_media_timeout_reports_cause_without_large_exception_trace(self):
        pending = self._pending_message(42, "甲", "改这张图")
        bot = SimpleNamespace(send=AsyncMock())
        timeout = chat.ModelTurnTimeout(role="chat", required_tool="generate_image", timeout=600)
        with (
            patch.object(chat.memory_manager, "get_history", AsyncMock(return_value=[])),
            patch.object(chat.memory_manager, "get_session_model", return_value="test"),
            patch.object(chat, "build_context_messages", AsyncMock(return_value=[])),
            patch.object(chat.model_manager, "run_turn", AsyncMock(side_effect=timeout)),
            patch.object(turn_delivery, "finalize_media", AsyncMock(return_value=False)),
            patch.object(chat.logger, "exception") as exception_log,
        ):
            await chat.handle_merged_chat(bot, 99, [pending])
        bot.send.assert_awaited_once_with(pending.event, timeout.user_message)
        exception_log.assert_not_called()


if __name__ == "__main__":
    unittest.main()
