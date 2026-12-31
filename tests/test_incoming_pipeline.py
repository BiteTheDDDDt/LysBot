import asyncio
import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import nonebot
from nonebot.adapters.onebot.v11 import GroupMessageEvent, Message, MessageSegment
from nonebot.adapters.onebot.v11.bot import _check_at_me

nonebot.init()

from src.plugins.llm_chat import turn_delivery
from src.plugins.llm_chat import chat, conversation, followups, incoming, interaction
from src.plugins.llm_chat.memory import MemoryManager


class FakeGroupEvent(SimpleNamespace):
    def get_plaintext(self):
        return self.message.extract_plain_text()


class IncomingPipelineTests(unittest.IsolatedAsyncioTestCase):
    group_id = 17018
    session_id = "group_17018"
    image_url = "https://example.com/synthetic.png"

    async def asyncSetUp(self):
        await chat.close_incoming_tasks()
        self.tmp = tempfile.TemporaryDirectory()
        self.previous_instance = MemoryManager._instance
        MemoryManager._instance = None
        self.manager = MemoryManager()
        self.manager._db_path = Path(self.tmp.name) / 'history.db'
        self.manager._closing = True
        self.patches = ExitStack()
        self.patches.enter_context(patch.object(chat, 'memory_manager', self.manager))
        self.patches.enter_context(patch.object(turn_delivery, 'memory_manager', self.manager))
        self.patches.enter_context(patch.object(interaction, 'memory_manager', self.manager))
        self.patches.enter_context(patch.object(chat, 'GroupMessageEvent', FakeGroupEvent))
        self.patches.enter_context(patch.object(conversation, '_closing', False))
        for setting in ('enable_summary', 'enable_important_info', 'enable_group_repeat'):
            self.patches.enter_context(patch.object(chat.config, setting, False))
        self.patches.enter_context(patch.object(chat.proactive_manager, 'add_recent_message'))
        self.patches.enter_context(patch.object(chat.proactive_manager, 'try_proactive', AsyncMock(return_value=False)))
        self.patches.enter_context(patch.object(chat, 'download_images_as_base64', AsyncMock(side_effect=lambda urls: [(url, 'c3ludGhldGljLWltYWdl') for url in urls])))
        self.patches.enter_context(patch.object(chat.model_manager, 'analyze_image_for_meme', AsyncMock(return_value={'description': '一只猫', 'is_meme': False})))
        self.bot = SimpleNamespace(call_api=AsyncMock(return_value={'messages': [{'sender': {'nickname': '甲', 'user_id': 1}, 'content': '转发中的实际内容'}]}), send=AsyncMock(return_value={"message_id": 700}))
        self.tasks, self.gates = ([], [])
        followups.windows.pop(self.group_id, None)
        self.db = await self.manager._get_db()

    async def asyncTearDown(self):
        for gate in self.gates:
            gate.set()
        for task in self.tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        await chat.close_incoming_tasks()
        await self.manager.close()
        self.patches.close()
        MemoryManager._instance = self.previous_instance
        chat.image_reference_store.clear()
        incoming._mention_names.clear()
        chat.group_message_orders.pop(self.group_id, None)
        chat.aggregation_buffers.pop(self.group_id, None)
        followups.windows.pop(self.group_id, None)
        self.tmp.cleanup()

    def event(self, content, *, message_id=1, direct=True):
        message = Message(content)
        return FakeGroupEvent(
            self_id=999, user_id=123, group_id=self.group_id, message_id=message_id,
            message=message, original_message=Message(message), reply=None, to_me=direct,
            sender=SimpleNamespace(card="测试成员", nickname="测试成员", user_id=123),
            time=1792202400 + message_id,
        )

    def spawn_record(self, event):
        task = asyncio.create_task(chat.record_group_message(self.bot, event))
        self.tasks.append(task)
        return task

    async def rows(self):
        async with self.db.execute(
            "SELECT id,content,timestamp FROM messages_detail WHERE session_id=? ORDER BY id", (self.session_id,)
        ) as cursor:
            return await cursor.fetchall()

    async def interaction_for(self, event):
        async with self.db.execute(
            "SELECT interaction_json FROM messages_detail WHERE session_id=? AND id=?",
            (self.session_id, event._llm_memory_source_id),
        ) as cursor:
            return json.loads((await cursor.fetchone())[0])

    async def test_authored_text_survives_image_enrichment_and_decision_updates(self):
        image = MessageSegment.image(self.image_url)
        for mid, (content, authored) in enumerate((
            (MessageSegment.at(999) + "  ", False),
            (image, False),
            (image + "这张是什么", True),
            (MessageSegment.at(999) + "问个问题", True),
        ), 1):
            event = self.event(content, message_id=mid)
            await self.spawn_record(event)
            await self.manager.record_decision(self.session_id, [event._llm_memory_source_id],
                                               {"mode": "direct", "delivery": "silent"})
            self.assertEqual((await self.interaction_for(event))["has_authored_text"], authored)

    async def test_repeat_counter_only_sees_ordinary_plain_text(self):
        with patch.object(chat.repeat_manager, "is_candidate", return_value=False) as candidate:
            for i, (content, direct) in enumerate((
                ("好耶", True),
                (MessageSegment.at(321) + "好耶", False),
                (MessageSegment.face(14) + "好耶", False),
                ("好耶", False),
            ), start=1):
                await chat.record_group_message(self.bot, self.event(content, message_id=i, direct=direct))
            candidate.assert_called_once_with(self.group_id, "好耶", 123)

    async def test_three_speakers_form_one_wave_despite_a_silent_ordinary_check(self):
        from src.plugins.llm_chat import planner, proactive, repeat

        manager, detector = proactive.ProactiveManager(), repeat.RepeatManager()
        self.bot.self_id = "999"
        self.bot.send_group_msg = AsyncMock(return_value={"message_id": -77})
        events = []
        with (
            patch.object(chat.config, "enable_group_repeat", True),
            patch.object(chat.config, "enable_proactive", True),
            patch.object(chat, "proactive_manager", manager),
            patch.object(chat, "repeat_manager", detector),
            patch.object(proactive, "repeat_manager", detector),
            patch.object(proactive, "memory_manager", self.manager),
            patch.object(proactive, "plan_chat_action", AsyncMock(return_value=planner.PlannerDecision(action="silent"))) as normal,
            patch.object(planner.model_manager, "chat", AsyncMock(return_value='{"action":"repeat"}')) as plan,
        ):
            for i, uid in enumerate((101, 101, 102, 103, 104, 105, 106), start=1):
                event = self.event("好耶", message_id=i, direct=False)
                event.user_id = event.sender.user_id = uid
                events.append(event)
                await chat.record_group_message(self.bot, event)
                if i == 1:
                    cooldown = manager.planner_cooldowns.copy()
                if i < 4:
                    plan.assert_not_awaited()
        normal.assert_awaited_once()
        plan.assert_awaited_once()
        self.assertEqual(plan.await_args.kwargs["caller"], "planner:repeat")
        self.assertEqual(manager.planner_cooldowns, cooldown)
        self.bot.send_group_msg.assert_awaited_once_with(group_id=self.group_id, message=MessageSegment.text("好耶"))
        decision = (await self.interaction_for(events[3]))["decision"]
        self.assertEqual((decision["trigger"], decision["delivery"], decision["message_ids"]),
                         ("repeat", "sent", [-77]))
        self.assertEqual(sum(row[1] == "好耶" for row in await self.rows()), 1)

    async def test_busy_session_does_not_consume_unjudged_repeat(self):
        from src.plugins.llm_chat import planner, proactive, repeat

        manager, detector = proactive.ProactiveManager(), repeat.RepeatManager()
        self.bot.self_id = "999"
        self.bot.send_group_msg = AsyncMock(return_value={"message_id": -77})

        def say(uid):
            event = self.event("好耶", message_id=uid, direct=False)
            event.user_id = event.sender.user_id = uid
            return self.spawn_record(event)

        @conversation.serialized_turn(lambda: self.session_id)
        async def busy_turn():
            await say(102)
            await say(103)

        with (
            patch.object(chat.config, "enable_group_repeat", True),
            patch.object(chat.config, "enable_proactive", True),
            patch.object(chat, "proactive_manager", manager),
            patch.object(chat, "repeat_manager", detector),
            patch.object(proactive, "repeat_manager", detector),
            patch.object(proactive, "memory_manager", self.manager),
            patch.object(proactive, "plan_chat_action", AsyncMock(return_value=planner.PlannerDecision(action="silent"))) as normal,
            patch.object(proactive, "plan_repeat", AsyncMock(return_value=planner.PlannerDecision(action="repeat"))) as plan,
        ):
            await say(101)
            await busy_turn()
            plan.assert_not_awaited()
            await say(104)
            await say(105)
        normal.assert_awaited_once()
        plan.assert_awaited_once()
        self.bot.send_group_msg.assert_awaited_once()

    def adapted_group_event(self, mid, content):
        event = GroupMessageEvent(
            time=1792202400 + mid, self_id=int(self.bot.self_id), post_type="message", message_type="group",
            sub_type="normal", group_id=self.group_id, user_id=123, message_id=-mid,
            message=content, raw_message=str(content), font=0, sender={"nickname": "成员", "user_id": 123},
        )
        _check_at_me(self.bot, event)
        return event

    async def test_mention_only_reaches_passive_planner_for_either_bot_account(self):
        from src.onebot_accounts import Accounts
        from src.plugins.llm_chat import planner

        self.bot.self_id = "999"
        pair = Accounts("999", "888", Path(self.tmp.name) / "accounts.json")
        cases = [([999], ""), ([999], "  "), ([888], ""), ([999, 888], "")]
        with (
            patch("src.onebot_accounts.accounts", pair),
            patch.object(chat, "GroupMessageEvent", GroupMessageEvent),
            patch.object(chat.config, "aggregation_window", 0),
            patch.object(chat.config, "enable_reply_judge", True),
            patch.object(planner, "memory_manager", self.manager),
            patch.object(planner.model_manager, "chat", AsyncMock(return_value='{"action":"silent"}')) as plan,
        ):
            for mid, (mentions, suffix) in enumerate(cases, 1):
                with self.subTest(mentions=mentions, suffix=suffix):
                    plan.reset_mock()
                    content = Message([MessageSegment.at(uid) for uid in mentions]) + Message(suffix)
                    event = self.adapted_group_event(mid, content)
                    await chat.record_group_message(self.bot, event)
                    self.assertTrue(await chat.should_respond(event))
                    await chat.handle_chat(self.bot, event)
                    self.assertIn(self.group_id, chat.aggregation_buffers)
                    await chat.aggregation_buffers[self.group_id].task
                    plan.assert_awaited_once()
                    self.assertEqual(plan.await_args.kwargs["caller"], "planner:passive:direct")
                    self.assertIn("未附文字", plan.await_args.args[0][0].content)
                    meta = await self.interaction_for(event)
                    self.assertTrue(meta["directed_to_bot"] and meta["mentioned_bot"])
                    self.assertFalse(meta["has_authored_text"])
                    self.assertEqual(meta["mentioned_user_ids"], mentions)
                    self.assertEqual((meta["decision"]["mode"], meta["decision"]["delivery"]), ("direct", "silent"))
        self.bot.send.assert_not_awaited()

    async def test_native_at_survives_adapter_cleanup_and_silence_without_an_agent_run(self):
        self.patches.enter_context(patch.object(chat, "GroupMessageEvent", GroupMessageEvent))
        self.bot.self_id = "999"
        events = []
        for mid, content in enumerate((MessageSegment.at(999) + Message("行"), Message("好") + MessageSegment.at(999)), 1):
            event = self.adapted_group_event(mid, content)
            self.assertTrue(event.to_me)
            self.assertFalse(any(seg.type == "at" for seg in event.message))
            await self.spawn_record(event)
            events.append(event)
        decision = chat.PlannerDecision(action="silent", reason="对方在收尾")
        with patch.object(chat.config, "enable_reply_judge", True), \
             patch.object(chat, "plan_chat_action", AsyncMock(return_value=decision)):
            await chat.handle_merged_chat(self.bot, self.group_id, [
                chat.PendingMessage(123, "成员", e.get_plaintext(), e) for e in events
            ])
        for event in events:
            meta = await self.interaction_for(event)
            self.assertEqual(meta["message_id"], event.message_id)
            self.assertTrue(meta["directed_to_bot"] and meta["mentioned_bot"])
            self.assertEqual(meta["mentioned_user_ids"], [999])
            self.assertEqual(meta["decision"]["delivery"], "silent")
            self.assertEqual(meta["decision"]["reason"], decision.reason)
        self.bot.send.assert_not_awaited()

    async def test_meme_only_and_quote_can_be_matched_even_without_text_generation(self):
        from src.plugins.llm_chat import planner, tools
        from src.plugins.llm_chat.history_sql import query_history_sql

        event = self.event("笑死")
        await self.spawn_record(event)
        decision = chat.PlannerDecision(parts=[planner.ReplyPart("meme", "大笑")], reason="接这个梗")
        meme = {"message_id": -700, "topic": "大笑"}
        with (
            patch.object(chat, "plan_chat_action", AsyncMock(return_value=decision)),
            patch.object(chat, "build_context_messages", AsyncMock(return_value=[])),
            patch.object(chat, "prepare_planned_meme", AsyncMock(return_value=meme)),
            patch.object(chat.model_manager, "run_turn", AsyncMock()) as generate,
            patch.object(tools, "send_picked_meme", AsyncMock(return_value=tools.ToolDeliveryResult("ok", "sent"))),
            patch.object(tools, "get_last_sent_meme", return_value=meme),
        ):
            await chat.handle_merged_chat(self.bot, self.group_id, [chat.PendingMessage(123, "成员", "笑死", event)])
        generate.assert_not_awaited()
        self.assertIsNotNone(followups.quoted_anchor(self.group_id, -700))
        quote = self.event(MessageSegment.reply(-700) + Message("为什么"), message_id=2, direct=False)
        self.bot.call_api.return_value = {"sender": {"user_id": 999}, "message": Message("表情")}
        await self.spawn_record(quote)
        meta = await self.interaction_for(quote)
        self.assertTrue(meta["quoted_bot"] and meta["directed_to_bot"])
        self.assertFalse(meta["mentioned_bot"])
        result = await query_history_sql(self.manager._db_path, self.session_id,
            "SELECT decision_json FROM messages, json_each(decision_json, '$.message_ids') r WHERE r.value=:id",
            {"id": meta["quoted_message_id"]})
        stored = json.loads(result["rows"][0][0])
        self.assertEqual((stored["delivery"], stored["sent_parts"], stored["reason"]), ("sent", ["meme"], "接这个梗"))
        self.assertNotIn("run_id", stored)

    async def test_planner_failure_is_distinct_from_silence_and_only_records_notice_receipt(self):
        event = self.event("请查一下")
        await self.spawn_record(event)
        with patch.object(chat, "plan_chat_action", AsyncMock(side_effect=TimeoutError("private error"))):
            await chat.handle_merged_chat(self.bot, self.group_id, [chat.PendingMessage(123, "成员", "请查一下", event)])
        record = (await self.interaction_for(event))["decision"]
        self.assertEqual((record["delivery"], record["notice_message_id"]), ("failed", 700))
        self.assertNotIn("private error", str(record))
        self.assertNotIn("sent_parts", record)

    async def test_passive_wait_is_closed_when_cancelled_or_out_of_replans(self):
        plan = chat.PlannerDecision(action="wait", wait_seconds=30, reason="还在分段输入")
        with (
            patch.object(chat.config, "enable_reply_judge", True),
            patch.object(chat.config, "planner_wait_max_replans", 2),
            patch.object(chat, "plan_chat_action", AsyncMock(return_value=plan)),
        ):
            event = self.event("等一下")
            await self.spawn_record(event)
            batch = [chat.PendingMessage(123, "成员", "等一下", event)]
            await chat.handle_merged_chat(self.bot, self.group_id, batch)
            worker = chat.planner_wait_tasks[self.group_id, frozenset({event.user_id})]
            self.assertEqual((await self.interaction_for(event))["decision"]["delivery"], "waiting")
            chat._cancel_planner_wait(self.group_id)
            await asyncio.gather(worker, return_exceptions=True)
            self.assertEqual((await self.interaction_for(event))["decision"]["delivery"], "cancelled")
            with patch.object(chat.config, "planner_wait_max_replans", 0):
                await chat.handle_merged_chat(self.bot, self.group_id, batch)
            self.assertEqual((await self.interaction_for(event))["decision"]["delivery"], "not_sent")

    async def test_followup_that_expired_before_replan_does_not_stay_waiting(self):
        event = self.event("对", direct=False)
        await self.spawn_record(event)
        await self.manager.record_decision(self.session_id, [event._llm_memory_source_id],
                                           {"mode": "followup", "action": "wait", "delivery": "waiting"})
        batch = [chat.PendingMessage(123, "成员", "对", event)]
        wait = chat._GroupWait((self.group_id, frozenset({123})), batch, chat.PlannerDecision(action="wait"),
                               "followup", asyncio.get_running_loop().time(), 0)
        await chat.handle_merged_chat(self.bot, self.group_id, batch, _wait=wait)
        self.assertEqual((await self.interaction_for(event))["decision"]["delivery"], "skipped")

    async def test_text_decision_follows_delivery_receipt_not_planned_output(self):
        from src.plugins.llm_chat.models import ChatResponse

        response = ChatResponse("行")
        with (
            patch.object(chat, "plan_chat_action", AsyncMock(return_value=chat.PlannerDecision(reason="接一下"))),
            patch.object(chat, "build_context_messages", AsyncMock(return_value=[])),
            patch.object(chat.model_manager, "run_turn", AsyncMock(return_value=response)),
        ):
            for mid, receipt in enumerate(({"message_id": -400}, {}), 1):
                event = self.event("好了吗", message_id=mid)
                await self.spawn_record(event)
                response.agent_run = SimpleNamespace(id=f"run{mid}", deliver=AsyncMock(return_value=receipt))
                await chat.handle_merged_chat(self.bot, self.group_id, [chat.PendingMessage(123, "成员", "好了吗", event)])
                record = (await self.interaction_for(event))["decision"]
                self.assertEqual(record["run_id"], f"run{mid}")
                if receipt:
                    self.assertEqual((record["delivery"], record["sent_parts"], record["message_ids"]),
                                     ("sent", ["text"], [-400]))
                else:
                    self.assertEqual(record["delivery"], "unconfirmed")
                    self.assertNotIn("sent_parts", record)

    async def test_proactive_planner_sees_who_was_asked_to_pass_on_a_task(self):
        from src.plugins.llm_chat import planner, proactive

        event = self.event("帮忙问问她明天来不来", message_id=82, direct=False)
        event.original_message = MessageSegment.reply(81) + MessageSegment.at(456) + event.message
        self.bot.self_id = "999"
        self.bot.call_api.return_value = {
            "sender": {"user_id": 456, "nickname": "乙"},
            "message": [{"type": "text", "data": {"text": "我明天去找她"}}],
        }
        manager = proactive.ProactiveManager()
        with (
            patch.object(chat, "proactive_manager", manager),
            patch.object(proactive, "proactive_manager", manager),
            patch.object(chat.config, "enable_proactive", True),
            patch.object(planner, "memory_manager", self.manager),
            patch.object(planner.model_manager, "chat", AsyncMock(return_value='{"action":"silent"}')) as plan,
        ):
            await chat.record_group_message(self.bot, event)
        prompt = plan.await_args.args[0][0].content
        candidates = json.loads(prompt.splitlines()[-1])
        current = next(row for row in candidates if row[2] == "current")
        self.assertEqual(current[:2], [82, 123])
        self.assertEqual((current[3]["quoted_message_id"], current[3]["quoted_user_id"]), (81, 456))
        self.assertEqual(current[3]["mentioned_user_ids"], [456])
        quoted = next(row for row in candidates if row[2] == "quoted")
        self.assertEqual((quoted[0], quoted[3]["text"]), (81, "我明天去找她"))
        self.bot.call_api.assert_awaited_once_with("get_msg", message_id=81)
        meta = await self.interaction_for(event)
        self.assertEqual((meta["quoted_message_id"], meta["quoted_user_id"]), (81, 456))
        self.assertFalse(meta["directed_to_bot"] or meta["mentioned_bot"] or meta["quoted_bot"])

    async def test_image_only_delivery_makes_unmentioned_edit_eligible_for_planning(self):
        from src.plugins.llm_chat import tools
        from src.plugins.llm_chat.reply_policy import MEDIA_REPLY

        request = self.event("画张天空")
        await self.spawn_record(request)
        trace = interaction.DecisionTrace(self.session_id, (request._llm_memory_source_id,), mode="direct")
        image = {"message_id": 712, "description": "橙色的天空", "delivery_status": "sent"}
        with patch.object(tools, "get_last_sent_image", return_value=image):
            await turn_delivery.finish_response_turn(
                self.bot, request, 123, self.group_id, response="", trace=trace,
                reply_policy=MEDIA_REPLY, planner_decision=chat.PlannerDecision(), planned_meme=None,
            )
        edit = self.event("换成蓝色", message_id=2, direct=False)
        await self.spawn_record(edit)
        self.assertTrue(await chat.should_respond(edit))
        with (
            patch.object(chat.config, "aggregation_window", 0),
            patch.object(chat, "plan_chat_action", AsyncMock(return_value=chat.PlannerDecision(action="silent"))) as plan,
        ):
            await chat.handle_chat(self.bot, edit)
            await chat.aggregation_buffers[self.group_id].task
        plan.assert_awaited_once()
        self.assertFalse(plan.await_args.kwargs["is_direct"])
        self.assertIn("橙色的天空", plan.await_args.kwargs["followup"].prompt())
        self.assertEqual(tuple(plan.await_args.kwargs["followup"].choices.values()), (followups.quoted_anchor(self.group_id, 712),))
        self.bot.send.assert_not_awaited()

    async def test_participation_sees_current_short_observation_once_under_its_original_index(self):
        from src.plugins.llm_chat import planner

        content = MessageSegment.at(999) + "第二张呢" + MessageSegment.image("https://example.com/missing.png")
        event = self.event(content + MessageSegment.image(self.image_url))
        description = "一只蓝色的猫" + "很长" * 250
        with (
            patch.object(chat.config, "aggregation_window", 0),
            patch.object(chat, "download_images_as_base64", AsyncMock(return_value=[(self.image_url, "eA==")])),
            patch.object(chat.model_manager, "analyze_image_for_meme", AsyncMock(return_value={
                "description": description, "is_meme": False,
            })) as vision,
            patch.object(planner, "memory_manager", self.manager),
            patch.object(planner, "_request_action", AsyncMock(return_value={"action": "silent", "parts": []})) as plan,
        ):
            await self.spawn_record(event)
            await chat.handle_chat(self.bot, event)
            await chat.aggregation_buffers[self.group_id].task
        vision.assert_awaited_once()
        plan.assert_awaited_once()
        prompt = plan.await_args.args[0]
        self.assertIn("图2 一只蓝色的猫", prompt)
        self.assertEqual(prompt.count("一只蓝色的猫"), 1)
        self.assertNotIn("很长" * 125, prompt)
        self.bot.send.assert_not_awaited()

    async def test_unreadable_group_image_only_notifies_a_direct_request(self):
        with patch.object(chat, "download_images_as_base64", AsyncMock(return_value=[])), \
             patch.object(chat, "plan_chat_action", AsyncMock()) as plan:
            direct = self.event(MessageSegment.at(999) + MessageSegment.image(self.image_url))
            ordinary = self.event(MessageSegment.image(self.image_url), message_id=2, direct=False)
            await chat.handle_chat(self.bot, direct)
            await chat.handle_chat(self.bot, ordinary)
        self.bot.send.assert_awaited_once_with(direct, chat.IMAGE_FAILURE)
        plan.assert_not_awaited()
        self.assertEqual(followups.active(self.group_id).requested_image_from, direct.user_id)

    async def test_requested_image_and_own_quoted_image_reach_the_same_followup(self):
        followups.answered(self.group_id, "刚才那张图能再发一次吗",
                           requested_image_from=123, message_ids=(55,))
        anchor = followups.quoted_anchor(self.group_id, 55)
        followups.answered(self.group_id, "另一件事")
        image = self.event(MessageSegment.image(self.image_url), message_id=2, direct=False)
        quote = self.event(MessageSegment.reply(2) + Message("这张"), message_id=3, direct=False)
        quote.reply = SimpleNamespace(message_id=2, sender=image.sender, message=image.message)
        with (
            patch.object(chat.config, "aggregation_window", 0.1),
            patch.object(chat, "plan_chat_action", AsyncMock(return_value=chat.PlannerDecision(followup_anchor=anchor))) as plan,
            patch.object(chat, "build_context_messages", AsyncMock(return_value=[])) as context,
            patch.object(chat.model_manager, "run_turn", AsyncMock(return_value="图里的是操纵杆")),
        ):
            for event in (image, quote):
                await chat.record_group_message(self.bot, event)
                self.assertTrue(await chat.should_respond(event))
                await chat.handle_chat(self.bot, event)
            await chat.aggregation_buffers[self.group_id].task
        plan.assert_awaited_once()
        self.assertEqual(tuple(plan.await_args.kwargs["followup"].choices.values()), (anchor,))
        self.assertFalse(plan.await_args.kwargs["is_direct"])
        self.assertIn("补充图片", plan.await_args.kwargs["current_message"])
        self.assertIn("图1 一只猫", plan.await_args.kwargs["current_message"])
        self.assertIn("这张", plan.await_args.kwargs["current_message"])
        self.assertIn("再发一次", context.await_args.kwargs["recent_context"])
        self.assertIn("一只猫", context.await_args.kwargs["user_content"])
        self.assertTrue(context.await_args.kwargs["user_images"])
        self.bot.send.assert_awaited_once()
        self.assertFalse(await chat.should_respond(image))  # The request was answered.

    async def test_unrelated_pictures_are_not_offered_as_requested_input(self):
        followups.answered(self.group_id, "发张图看看", requested_image_from=123)
        other_author = self.event(MessageSegment.image(self.image_url), direct=False)
        other_author.user_id = 321
        to_another_member = self.event(MessageSegment.image(self.image_url) + MessageSegment.at(456),
                                       message_id=2, direct=False)
        for event in (other_author, to_another_member):
            await chat.record_group_message(self.bot, event)
            self.assertFalse(await chat.should_respond(event))
        await self.finish_background()

    async def test_slow_requested_picture_and_later_text_are_planned_together(self):
        followups.answered(self.group_id, "请补图", requested_image_from=123)
        image = self.event(MessageSegment.image(self.image_url), message_id=2, direct=False)
        request = self.event("看上面的图", message_id=3)
        started, release = asyncio.Event(), asyncio.Event()
        self.gates.append(release)

        async def vision(*args, **kwargs):
            started.set()
            await release.wait()
            return {"description": "测试图片", "is_meme": False}

        with (
            patch.object(chat.config, "aggregation_window", 0.01),
            patch.object(chat.model_manager, "analyze_image_for_meme", side_effect=vision),
            patch.object(chat, "handle_merged_chat", AsyncMock()) as handle,
        ):
            recording = self.spawn_record(image)
            await asyncio.wait_for(started.wait(), timeout=2)
            await chat.record_group_message(self.bot, request)
            await chat.handle_chat(self.bot, request)
            worker = chat.aggregation_buffers[self.group_id].task
            self.tasks.append(worker)
            await asyncio.sleep(0.05)
            handle.assert_not_awaited()
            release.set()
            await recording
            await chat.handle_chat(self.bot, image)
            await asyncio.wait_for(worker, timeout=2)
        handle.assert_awaited_once()
        self.assertEqual([item.event.message_id for item in handle.await_args.args[2]], [2, 3])
        self.assertNotIn(self.group_id, chat.aggregation_buffers)

    async def test_requested_upload_and_same_sender_direct_text_share_images_and_sources(self):
        followups.answered(self.group_id, "请补图", requested_image_from=123, message_ids=(55,))
        image = self.event(MessageSegment.image(self.image_url), message_id=2, direct=False)
        request = self.event(Message("看我刚发的图"), message_id=3)
        decision = chat.PlannerDecision(addressing=chat.QQAddressing(reply_to=3))
        with (
            patch.object(chat.config, "aggregation_window", 0.1),
            patch.object(chat, "plan_chat_action", AsyncMock(return_value=decision)) as plan,
            patch.object(chat, "build_context_messages", AsyncMock(return_value=[])) as context,
            patch.object(chat.model_manager, "run_turn", AsyncMock(return_value="那只猫在打哈欠")),
        ):
            for event in (image, request):
                await chat.record_group_message(self.bot, event)
                self.assertTrue(await chat.should_respond(event))
                await chat.handle_chat(self.bot, event)
            await chat.aggregation_buffers[self.group_id].task
        plan.assert_awaited_once()
        self.assertTrue(plan.await_args.kwargs["has_images"])
        self.assertTrue(context.await_args.kwargs["user_images"])
        self.assertFalse(chat.model_manager.analyze_image_for_meme.await_args.kwargs["background"])
        self.assertIn("看我刚发的图", context.await_args.kwargs["user_content"])
        self.assertFalse(followups.snapshot(self.group_id, requested_image_from=123))
        self.assertEqual((await self.interaction_for(image))["decision"]["delivery"], "sent")
        async with self.db.execute("SELECT interaction_json FROM messages_detail WHERE role='assistant'") as cur:
            metadata = json.loads((await cur.fetchone())[0])
        self.assertEqual(metadata, {"kind": "reply", "message_ids": [700], "request_source_ids": [
            image._llm_memory_source_id, request._llm_memory_source_id]})

    async def test_requested_upload_is_independent_from_another_members_direct_question(self):
        followups.answered(self.group_id, "请补图", requested_image_from=123, message_ids=(55,))
        anchor = followups.quoted_anchor(self.group_id, 55)
        image = self.event(MessageSegment.image(self.image_url), message_id=2, direct=False)
        request = self.event(Message("几点出发"), message_id=3)
        request.user_id = request.sender.user_id = 321
        with (
            patch.object(chat.config, "aggregation_window", 0.1),
            patch.object(chat, "plan_chat_action", AsyncMock(side_effect=[
                chat.PlannerDecision(followup_anchor=anchor), chat.PlannerDecision()])) as plan,
            patch.object(chat, "build_context_messages", AsyncMock(return_value=[])) as context,
            patch.object(chat.model_manager, "run_turn", AsyncMock(side_effect=["是只猫", "下午三点"])),
        ):
            for event in (image, request):
                await chat.record_group_message(self.bot, event)
                await chat.handle_chat(self.bot, event)
            await chat.aggregation_buffers[self.group_id].task
        self.assertEqual([(c.kwargs["is_direct"], c.kwargs["has_images"]) for c in plan.await_args_list],
                         [(False, True), (True, False)])
        self.assertEqual([bool(c.kwargs["user_images"]) for c in context.await_args_list], [True, False])
        self.assertEqual((await self.interaction_for(image))["decision"]["delivery"], "sent")
        self.assertEqual((await self.interaction_for(request))["decision"]["delivery"], "sent")

    async def test_merged_reply_renews_the_quoted_thread_of_the_selected_request(self):
        followups.answered(self.group_id, "请补图", requested_image_from=123, message_ids=(55,))
        followups.answered(self.group_id, "几点出发", message_ids=(56,))
        anchor = followups.quoted_anchor(self.group_id, 56)
        first = self.event(Message("稍等"), message_id=2)
        second = self.event(Message("六点"), message_id=3)
        second.user_id = second.sender.user_id = 321
        decision = chat.PlannerDecision(addressing=chat.QQAddressing(reply_to=3))
        with (
            patch.object(chat.config, "aggregation_window", 0.1),
            patch.object(chat, "plan_chat_action", AsyncMock(return_value=decision)),
            patch.object(chat, "build_context_messages", AsyncMock(return_value=[])),
            patch.object(chat.model_manager, "run_turn", AsyncMock(return_value="行，那就六点")),
        ):
            for event, quoted in ((first, 55), (second, 56)):
                event.reply = SimpleNamespace(message_id=quoted, sender=SimpleNamespace(user_id=999), message=Message("问"))
                await chat.record_group_message(self.bot, event)
                await chat.handle_chat(self.bot, event)
            await chat.aggregation_buffers[self.group_id].task
        renewed = followups.quoted_anchor(self.group_id, 700)
        self.assertEqual(renewed.thread, anchor.thread)
        self.assertEqual(renewed.answer, "行，那就六点")
        self.assertTrue(followups.snapshot(self.group_id, requested_image_from=123))

    async def test_direct_prompt_keeps_a_plain_budget_condition_without_a_followup_window(self):
        request = self.event(Message("查预算"))
        condition = self.event(Message("查预算先按300元算"), message_id=2, direct=False)
        other = self.event(MessageSegment.at(777) + Message("按500元算"), message_id=3, direct=False)
        manager = chat.proactive_manager
        with (
            # A zero window can close on the same Windows clock tick as the
            # supplement. The end of the collection interval is exclusive.
            patch.object(chat.config, "aggregation_window", 0.05),
            patch.object(chat, "plan_chat_action", AsyncMock(return_value=chat.PlannerDecision())) as plan,
            patch.object(manager, "_recent_messages", {}),
            patch.object(manager, "add_recent_message", lambda *args, **kwargs: type(manager).add_recent_message(manager, *args, **kwargs)),
            patch.object(chat, "build_context_messages", AsyncMock(return_value=[])) as context,
            patch.object(chat.model_manager, "run_turn", AsyncMock(return_value="按300元算")),
        ):
            await chat.record_group_message(self.bot, request)
            await chat.record_group_message(self.bot, condition)
            await chat.record_group_message(self.bot, other)
            self.assertFalse(await chat.should_respond(condition))
            await chat.handle_chat(self.bot, request)
            await chat.aggregation_buffers[self.group_id].task
        prompt = context.await_args.kwargs
        self.assertIn("查预算", prompt["user_content"])
        self.assertIn("按300元算", plan.await_args.kwargs["nearby_context"])
        self.assertNotIn("按500元算", plan.await_args.kwargs["nearby_context"])
        self.assertIn("按300元算", prompt["recent_context"])
        self.assertEqual([m.source_id for m in prompt["history"]],
                         [condition._llm_memory_source_id, other._llm_memory_source_id])

    async def test_group_partial_download_preserves_position_in_history_and_reply(self):
        second = "https://example.com/second.png"
        event = self.event(Message("第二张写了什么？") + MessageSegment.image(self.image_url) + MessageSegment.image(second))
        with (
            patch.object(chat, "download_images_as_base64", AsyncMock(return_value=[(second, "c2Vjb25k")])),
            patch.object(chat.config, "aggregation_window", 0),
            patch.object(chat, "plan_chat_action", AsyncMock(return_value=chat.PlannerDecision())),
            patch.object(chat, "build_context_messages", AsyncMock(return_value=[])) as context,
            patch.object(chat.model_manager, "run_turn", AsyncMock(return_value="第一张没读到，第二张是一只猫")),
        ):
            await chat.record_group_message(self.bot, event)
            await chat.handle_chat(self.bot, event)
            await chat.aggregation_buffers[self.group_id].task
        content = context.await_args.kwargs["user_content"]
        self.assertIn("图片1: 未能读取\n图片2:", content)
        self.assertIn("附图2", content)
        self.assertIn(chat.MISSING_IMAGE_GUIDANCE, context.await_args.kwargs["extra_system"])
        self.assertIn("图片2（自动识别，仅作背景）", (await self.rows())[0][1])
        self.bot.send.assert_awaited_once()

    def blocked_vision(self):
        entered, release = asyncio.Event(), asyncio.Event()
        self.gates.append(release)

        async def analyze(*args, **kwargs):
            entered.set()
            await release.wait()
            return {"description": "一只猫", "is_meme": False}

        self.patches.enter_context(patch.object(chat.model_manager, "analyze_image_for_meme", AsyncMock(side_effect=analyze)))
        return entered, release

    async def finish_background(self):
        await asyncio.wait_for(asyncio.gather(*tuple(chat._incoming_tasks)), timeout=5)

    async def test_captioned_picture_reaches_planner_with_observation_as_background(self):
        picture = MessageSegment.image(self.image_url)
        await chat.record_group_message(self.bot, self.event(picture, direct=False))
        await self.finish_background()
        chat.proactive_manager.try_proactive.assert_not_awaited()
        await chat.record_group_message(self.bot, self.event(
            Message("它在干嘛") + picture, message_id=2, direct=False,
        ))
        await self.finish_background()
        trigger = chat.proactive_manager.try_proactive.await_args.args[2]
        self.assertIn("自动识别背景", trigger)
        self.assertIn("一只猫", trigger)
        self.assertIn("它在干嘛", trigger)
        self.assertNotIn("一只猫", chat.proactive_manager.add_recent_message.call_args.args[1])

    async def test_raw_message_is_saved_before_forward_expansion_and_keeps_arrival_order(self):
        entered, release = asyncio.Event(), asyncio.Event()
        self.gates.append(release)
        original_resolve = chat.resolve_incoming_message

        async def delayed_resolve(bot, event):
            if event.message_id == 1:
                entered.set()
                await release.wait()
            return await original_resolve(bot, event)

        with patch.object(chat, "resolve_incoming_message", AsyncMock(side_effect=delayed_resolve)):
            first = self.spawn_record(self.event(MessageSegment.forward("synthetic-forward")))
            await asyncio.wait_for(entered.wait(), timeout=5)
            raw = await self.rows()
            self.assertEqual(len(raw), 1)
            self.assertIn("等待展开", raw[0][1])
            self.assertFalse(first.done())
            await asyncio.wait_for(chat.record_group_message(self.bot, self.event("后到的文本", message_id=2)), timeout=5)
            before = await self.rows()
            self.assertEqual(len(before), 2)
            self.assertIn("后到的文本", before[1][1])
            release.set()
            await asyncio.wait_for(first, timeout=5)
        after = await self.rows()
        self.assertEqual([(r[0], r[2]) for r in after], [(r[0], r[2]) for r in before])
        self.assertIn("转发中的实际内容", after[0][1])
        self.assertIn("后到的文本", after[1][1])

    async def test_non_direct_image_returns_before_vision_and_enriches_its_original_row(self):
        entered, release = self.blocked_vision()
        event = self.event(MessageSegment.image(self.image_url), direct=False)
        await asyncio.wait_for(chat.record_group_message(self.bot, event), timeout=5)
        await asyncio.wait_for(entered.wait(), timeout=5)
        self.assertTrue(chat.model_manager.analyze_image_for_meme.await_args.kwargs["background"])
        raw = await self.rows()
        self.assertIn("等待识别", raw[0][1])
        self.assertFalse(await chat.should_respond(event))
        await asyncio.wait_for(chat.record_group_message(self.bot, self.event("后到的文本", message_id=2)), timeout=5)
        before = await self.rows()
        self.assertEqual(len(before), 2)
        release.set()
        await self.finish_background()
        after = await self.rows()
        self.assertEqual([(r[0], r[2]) for r in after], [(r[0], r[2]) for r in before])
        self.assertIn("一只猫", after[0][1])
        self.assertIn("后到的文本", after[1][1])

    async def test_direct_image_waits_for_vision_after_raw_record_is_persisted(self):
        entered, release = self.blocked_vision()
        event = self.event(Message("这张是什么") + MessageSegment.image(self.image_url))
        recording = self.spawn_record(event)
        await asyncio.wait_for(entered.wait(), timeout=5)
        self.assertFalse(chat.model_manager.analyze_image_for_meme.await_args.kwargs["background"])
        raw = await self.rows()
        self.assertEqual(len(raw), 1)
        self.assertIn("等待识别", raw[0][1])
        self.assertFalse(recording.done())
        release.set()
        await asyncio.wait_for(recording, timeout=5)
        enriched = await self.rows()
        self.assertEqual([(r[0], r[2]) for r in enriched], [(r[0], r[2]) for r in raw])
        self.assertIn("一只猫", enriched[0][1])
        self.assertTrue(await chat.should_respond(event))

    async def test_mute_during_vision_discards_old_enrichment_and_passive_reply(self):
        entered, release = self.blocked_vision()
        event = self.event(Message("这张是什么") + MessageSegment.image(self.image_url))
        recording = self.spawn_record(event)
        await asyncio.wait_for(entered.wait(), timeout=5)
        raw = await self.rows()
        self.assertIn("等待识别", raw[0][1])
        chat.pause_group_replies(self.group_id)
        release.set()
        await asyncio.wait_for(recording, timeout=5)
        self.assertEqual(await self.rows(), raw)
        self.assertTrue(event._llm_record_obsolete)
        self.assertFalse(await chat.should_respond(event))
        self.bot.send.assert_not_awaited()

    async def test_mute_after_recording_rejects_the_same_event_at_chat_matcher(self):
        event = self.event("请回答这个问题")
        await chat.record_group_message(self.bot, event)
        self.assertTrue(await chat.should_respond(event))
        raw = await self.rows()
        chat.pause_group_replies(self.group_id)
        self.assertFalse(await chat.should_respond(event))
        with (
            patch.object(chat, "resolve_incoming_message", AsyncMock()) as resolve,
            patch.object(chat, "add_to_aggregation_buffer", AsyncMock()) as aggregate,
            patch.object(chat, "_reply_to_messages", AsyncMock()) as execute,
        ):
            await chat.handle_chat(self.bot, event)
        resolve.assert_not_awaited()
        aggregate.assert_not_awaited()
        execute.assert_not_awaited()
        self.assertTrue(event._llm_record_obsolete)
        self.assertEqual(await self.rows(), raw)

    async def test_mute_during_chat_download_prevents_image_cache_and_aggregation(self):
        event = self.event(Message("看看这张图") + MessageSegment.image(self.image_url))
        entered, release = asyncio.Event(), asyncio.Event()
        self.gates.append(release)

        async def download(urls):
            entered.set()
            await release.wait()
            return [(url, "c3ludGhldGljLWltYWdl") for url in urls]

        with (
            patch.object(chat, "download_images_as_base64", AsyncMock(side_effect=download)) as fetch,
            patch.object(chat, "_capture_incoming_images") as capture,
            patch.object(chat, "add_to_aggregation_buffer", AsyncMock()) as aggregate,
            patch.object(chat, "_reply_to_messages", AsyncMock()) as execute,
        ):
            # The chat matcher now shares the listener's download, including failures.
            task = self.spawn_record(event)
            await asyncio.wait_for(entered.wait(), timeout=5)
            raw = await self.rows()
            self.assertIn("等待识别", raw[0][1])
            chat.pause_group_replies(self.group_id)
            release.set()
            await asyncio.wait_for(task, timeout=5)
            self.assertTrue(event._llm_record_obsolete)
            self.assertFalse(hasattr(event, "_llm_downloaded_images"))
            await chat.handle_chat(self.bot, event)
        fetch.assert_awaited_once()
        capture.assert_not_called()
        aggregate.assert_not_awaited()
        execute.assert_not_awaited()
        self.assertFalse(await chat.should_respond(event))
        self.assertEqual(await self.rows(), raw)

    async def test_background_image_capacity_keeps_busy_placeholder_without_extra_vision(self):
        entered, release = self.blocked_vision()
        with patch.object(chat.config, "incoming_image_max_pending", 1):
            await chat.record_group_message(self.bot, self.event(MessageSegment.image(self.image_url), direct=False))
            await asyncio.wait_for(entered.wait(), timeout=5)
            image_tasks = set(chat._incoming_image_tasks)
            all_tasks = set(chat._incoming_tasks)
            self.assertEqual(len(image_tasks), 1)
            self.assertEqual(chat.model_manager.analyze_image_for_meme.await_count, 1)
            second = self.event(MessageSegment.image("https://example.com/second.png"), message_id=2, direct=False)
            await asyncio.wait_for(chat.record_group_message(self.bot, second), timeout=5)
            rows = await self.rows()
            self.assertEqual(len(rows), 2)
            self.assertIn("后台繁忙", rows[1][1])
            self.assertEqual(chat._incoming_image_tasks, image_tasks)
            self.assertEqual(chat._incoming_tasks, all_tasks)
            self.assertEqual(chat.model_manager.analyze_image_for_meme.await_count, 1)
            self.assertEqual(chat.download_images_as_base64.await_count, 1)
            release.set()
            await self.finish_background()
        self.assertIn("后台繁忙", (await self.rows())[1][1])

    async def test_rejected_enrichment_does_not_publish_to_proactive_cache(self):
        event = self.event(MessageSegment.forward("synthetic-forward"), direct=False)
        with patch.object(self.manager, "enrich_message", AsyncMock(return_value=False)) as enrich:
            await chat.record_group_message(self.bot, event)
        enrich.assert_awaited_once()
        self.assertIn("转发中的实际内容", enrich.await_args.args[2])
        chat.proactive_manager.add_recent_message.assert_not_called()
        chat.proactive_manager.try_proactive.assert_not_awaited()
        rows = await self.rows()
        self.assertIn("等待展开", rows[0][1])

    async def test_existing_aggregation_worker_accepts_a_new_generation_after_mute(self):
        accepted = []

        async def merged(_bot, _group_id, batch, *, _collected_until=None):
            conversation.ensure_current_session()
            accepted.extend(item.message for item in batch)
            await self.manager.add_message(0, "assistant", "已处理新批次", self.group_id)

        with (
            patch.object(chat.config, "aggregation_window", 60),
            patch.object(chat.config, "aggregation_max_wait_seconds", 60),
            patch.object(chat, "handle_merged_chat", AsyncMock(side_effect=merged)),
        ):
            with conversation.session_scope(self.session_id):
                await chat.add_to_aggregation_buffer(self.bot, self.event("旧批次"), "旧批次", [], [])
            worker = chat.aggregation_buffers[self.group_id].task
            self.tasks.append(worker)
            chat.pause_group_replies(self.group_id)
            self.assertFalse(worker.done())
            with conversation.session_scope(self.session_id):
                await chat.add_to_aggregation_buffer(
                    self.bot, self.event("新批次", message_id=2), "新批次", [], [],
                )
            buffer = chat.aggregation_buffers[self.group_id]
            self.assertIs(buffer.task, worker)
            buffer.first_received_at = buffer.last_received_at = asyncio.get_running_loop().time() - 100
            buffer.wakeup.set()
            await asyncio.wait_for(worker, timeout=5)
        self.assertEqual(accepted, ["新批次"])
        self.assertEqual([row[1] for row in await self.rows()], ["已处理新批次"])


if __name__ == "__main__":
    unittest.main()
