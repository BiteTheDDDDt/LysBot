from contextlib import closing
import asyncio
import json
import os
from pathlib import Path
import sqlite3
import tempfile
from datetime import datetime
import unittest
from unittest.mock import AsyncMock, patch

import nonebot
from memory_fixtures import queued_fact_job

nonebot.init()

from src.plugins.llm_chat import memory as memory_module, conversation
from src.plugins.llm_chat.memory import MemoryManager
from src.plugins.llm_chat.models import Message, ModelManager
from src.plugins.llm_chat import models as models_module
from src.plugins.llm_chat.planner import PlannerDecision, ReplyPart
from src.plugins.llm_chat.turns import send_response_turn
from src.plugins.llm_chat.reply_policy import DETAILED_REPLY
from src.plugins.llm_chat.news_sources import extract_publication_date
from src.plugins.llm_chat import news_broadcast
from src.plugins.llm_chat import health
from src.onebot_accounts import Accounts
from scripts.healthcheck import check
from scripts.database_maintenance import reindex_copy, snapshot


class MemoryReliabilityTests(unittest.IsolatedAsyncioTestCase):
    async def test_online_probe_distinguishes_offline_and_unavailable(self):
        bot = AsyncMock(self_id="123")
        accounts = Accounts("", "", Path(self.directory.name) / "onebot-accounts.json")
        bots = {bot.self_id: bot}
        with (
            patch.object(health, "accounts", accounts),
            patch.object(health, "get_bots", return_value=bots),
        ):
            accounts.connection_opened(bot)
            bot.get_status.return_value = {"online": False, "good": True}
            self.assertIs(await health.check_onebot_online(), False)
            bot.get_status.return_value = {"online": True}
            bot.get_version_info.return_value = {"app_version": "test-node"}
            self.assertIs(await health.check_onebot_online(), True)
            self.assertIs(await health.check_onebot_online(), True)
            self.assertEqual(accounts.gateway_versions["123"], "test-node")
            bot.get_version_info.assert_awaited_once()
            bot.get_status.return_value = {"online": True, "good": False}
            self.assertIsNone(await health.check_onebot_online())
            bot.get_status.return_value = {"online": "true"}
            self.assertIsNone(await health.check_onebot_online())
            bot.get_status.side_effect = TimeoutError()
            self.assertIsNone(await health.check_onebot_online())

    async def asyncSetUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.manager = object.__new__(MemoryManager)
        self.manager._init()
        self.manager._db_path = Path(self.directory.name) / "history.db"
        self.manager._closing = True
        self.db = await self.manager._get_db()

    async def asyncTearDown(self):
        await self.manager.close()
        self.directory.cleanup()

    async def test_proactive_cursor_advances_only_on_success_and_preserves_unread_range(self):
        from src.plugins.llm_chat import planner
        async def append(minute, text, session="group_77"):
            cur = await self.db.execute(
                "INSERT INTO messages_detail(session_id,role,content,timestamp,is_thinking) VALUES (?,'user',?,?,0)",
                (session, text, f"2026-11-28T10:{minute:02d}:00"),
            )
            await self.db.commit()
            return cur.lastrowid

        first = await append(0, "上一轮触发")
        await self.manager.advance_proactive_cursor("group_77", first)
        await append(2, "中间曾经聊过")
        await append(3, "别的群", "group_78")
        for minute in range(4, 28):
            await append(minute, "历史记录" * 80)
            await append(minute, "同分钟的另一条")
        await append(29, "紧接触发前的原话")
        anchor = await append(30, "本轮触发")
        later = await append(31, "判断期间稍后到达")
        window = await self.manager.proactive_window("group_77", anchor, 6, 1800)
        self.assertEqual(len(window[0]), 6)
        preview = planner._format_proactive_window(window, 400)
        self.assertLessEqual(len(preview), 400)
        self.assertIn("中间曾经聊过", preview)
        self.assertIn("紧接触发前的原话", preview)
        model = AsyncMock(side_effect=[RuntimeError("offline"), '{"action":"silent","reason":"话题已结束"}'])
        with patch.object(planner, "memory_manager", self.manager), patch.object(planner.model_manager, "chat", model):
            args = dict(session_id="group_77", group_id=77, current_message="本轮触发",
                        mode="proactive", is_direct=False, unread_through=anchor, current_source_ids=(anchor,))
            with self.assertRaises(RuntimeError):
                await planner.plan_chat_action(**args)
            await planner.plan_chat_action(**args)
        prompt = model.await_args.args[0][0].content
        self.assertIn("中间曾经聊过", prompt)
        self.assertIn("紧接触发前的原话", prompt)
        self.assertNotIn("别的群", prompt)
        self.assertNotIn("判断期间稍后到达", prompt)
        self.assertNotIn("上一轮触发", prompt)
        self.assertEqual(prompt.count("本轮触发"), 1)
        self.assertIsNone(await self.manager.proactive_window("group_77", anchor, 6, 1800))
        self.assertEqual(await self.manager.proactive_window("group_77", later, 6, 1800), ([], 0, 0))
        await self.manager.advance_proactive_cursor("group_77", later)
        await append(32, "旧话题过夜了")
        next_day = await append(33, "隔天新的话题")
        await self.db.execute("UPDATE messages_detail SET timestamp=? WHERE id=?",
                              ("2026-11-29T10:00:00", next_day))
        await self.db.commit()
        self.assertEqual(await self.manager.proactive_window("group_77", next_day, 6, 1800), ([], 0, 0))

    async def scalar(self, sql, params=()):
        async with self.db.execute(sql, params) as cursor:
            return (await cursor.fetchone())[0]

    async def restart_manager(self):
        await self.manager.close()
        self.manager = object.__new__(MemoryManager)
        self.manager._init()
        self.manager._db_path = Path(self.directory.name) / "history.db"
        self.manager._closing = True
        self.db = await self.manager._get_db()

    async def test_cancelled_compression_rolls_back_summary_fact_job_and_cursor(self):
        for text in ("first", "second", "third"):
            await self.manager.add_message(0, "user", text, 71)

        async def cancel_at_commit():
            self.assertEqual(await self.scalar("SELECT COUNT(*) FROM summaries"), 1)
            self.assertEqual(await self.scalar("SELECT COUNT(*) FROM important_info_jobs"), 1)
            self.assertEqual(await self.scalar("SELECT compressed_count FROM sessions"), 2)
            raise asyncio.CancelledError

        with (
            patch.object(memory_module.config, "enable_summary", True),
            patch.object(memory_module.config, "enable_important_info", True),
            patch.object(memory_module.config, "summary_threshold", 2),
            patch.object(memory_module.config, "summary_messages", 2),
            patch.object(memory_module.config, "max_history_messages", 1),
            patch.object(memory_module.model_manager, "chat", AsyncMock(
                return_value='{"summary":"摘要","memory_candidates":[1]}',
            )),
            patch.object(self.db, "commit", cancel_at_commit),
            self.assertRaises(asyncio.CancelledError),
        ):
            await self.manager._compress_history("group_71")
        self.assertFalse(self.db.in_transaction)
        self.assertEqual(await self.scalar("SELECT COUNT(*) FROM summaries"), 0)
        self.assertEqual(await self.scalar("SELECT COUNT(*) FROM important_info_jobs"), 0)
        self.assertEqual(await self.scalar("SELECT compressed_count FROM sessions"), 0)
        self.assertEqual(len(await self.manager.get_history(0, 71)), 3)
        with closing(sqlite3.connect(self.manager._db_path, timeout=0.1)) as other, other:
            other.execute("INSERT INTO kv_meta(key,value) VALUES('cancel_test','ok')")

    async def test_enrichment_retries_locked_write_without_duplicating_message(self):
        message = await self.manager.add_message(0, 'user', '待识别', 71)
        original = self.db.execute
        failures = 0
        async def execute(sql, *args, **kwargs):
            nonlocal failures
            if sql.startswith('UPDATE messages_detail') and failures == 0:
                failures += 1
                raise sqlite3.OperationalError('database is locked')
            return await original(sql, *args, **kwargs)
        with patch.object(self.db, 'execute', side_effect=execute):
            self.assertTrue(await self.manager.enrich_message(0, message, '识别完成', 71))
        self.assertEqual(failures, 1)
        self.assertEqual(await self.scalar('SELECT count(*) FROM messages_detail'), 1)
        self.assertEqual(await self.scalar('SELECT content FROM messages_detail'), '识别完成')
        self.assertEqual((await self.manager.get_history(0, 71))[0].content, '识别完成')

    async def test_summary_commit_retry_reuses_generation_and_remains_atomic(self):
        for text in ('first', 'second', 'third'):
            await self.manager.add_message(0, 'user', text, 71)
        original = self.db.commit
        attempts = 0
        async def commit():
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise sqlite3.OperationalError('database is locked')
            await original()
        with patch.object(memory_module.config, 'enable_summary', True), \
             patch.object(memory_module.config, 'summary_threshold', 2), \
             patch.object(memory_module.config, 'summary_messages', 2), \
             patch.object(memory_module.config, 'max_history_messages', 1), \
             patch.object(memory_module.model_manager, 'chat', AsyncMock(return_value='{"summary":"摘要","memory_candidates":[]}')) as generate, \
             patch.object(self.db, 'commit', side_effect=commit):
            await self.manager._compress_history('group_71')
        generate.assert_awaited_once()
        self.assertEqual(await self.scalar('SELECT count(*) FROM summaries'), 1)
        self.assertEqual(await self.scalar('SELECT count(*) FROM messages_detail'), 3)
        self.assertEqual(len(await self.manager.get_history(0, 71)), 1)
        self.assertFalse(self.db.in_transaction)

    async def test_jrrp_uses_same_sender_and_group_beyond_a_busy_chat_window(self):
        from src.plugins.llm_chat import commands

        own = await self.manager.add_message(101, "user", "【群员-旧昵称】 周末准备露营", 71, name="旧昵称", sender_id=101)
        await self.manager.add_message(101, "user", "另一个群", 72, name="甲", sender_id=101)
        await self.db.executemany(
            "INSERT INTO messages_detail(session_id,role,sender_id,name,content,timestamp) "
            "VALUES('group_71','user',202,'甲','同名群友发言',?)",
            [(datetime.now().isoformat(),) for _ in range(60)],
        )
        await self.manager.add_message(101, "user", "【群员-甲】 查询今日人品", 71, name="甲", sender_id=101)
        await self.manager.add_message(0, "assistant", "上次评语", 71)
        await self.db.execute("INSERT OR REPLACE INTO kv_meta(key,value) VALUES('memory_generation:group_71','4')")
        await self.db.commit()
        with patch.object(commands, "memory_manager", self.manager):
            text, refs = await commands._build_jrrp_memory_context(101, 71)
            self.assertEqual(await commands._build_jrrp_memory_context(999, 71), ("", []))
        self.assertEqual([r["id"] for r in refs], [f"h:4:messages:{own.source_id}"])
        self.assertIn(f"h:4:messages:{own.source_id}", text)
        self.assertIn("周末准备露营", text)
        for other in ("同名群友", "另一个群", "查询今日人品", "上次评语"):
            self.assertNotIn(other, text)

    async def test_private_jrrp_uses_only_personal_messages_in_chronological_order(self):
        from src.plugins.llm_chat import commands

        for role, content in [("user", "准备露营"), ("assistant", "上次评语"), ("user", "到山顶了"), ("user", "查询今日人品")]:
            await self.manager.add_message(101, role, content)
        with patch.object(commands, "memory_manager", self.manager):
            text, refs = await commands._build_jrrp_memory_context(101)
        self.assertEqual(len(refs), 2)
        self.assertLess(text.index("准备露营"), text.index("到山顶了"))
        self.assertNotIn("上次评语", text)
        self.assertNotIn("查询今日人品", text)

    async def test_valid_empty_fact_result_completes_job(self):
        job = await queued_fact_job(self.manager, "group_71", [Message(role="user", content="hello")])
        with patch.object(memory_module.model_manager, "chat", AsyncMock(return_value="[]")):
            await self.manager._process_important_info_job(job)
        self.assertEqual(await self.scalar("SELECT COUNT(*) FROM important_info_jobs"), 0)

    async def test_restart_resets_model_but_preserves_history_and_compression_cursor(self):
        await self.manager.add_message(0, "user", "first", 71)
        self.manager._compressed_count["group_71"] = 150
        await self.manager.set_session_model(0, "openai:test", 71)
        await self.manager.add_message(0, "user", "second", 71)
        self.assertEqual(await self.scalar("SELECT compressed_count FROM sessions"), 150)
        self.assertEqual(self.manager.get_session_model(0, 71), "openai:test")
        self.assertFalse(await self.scalar("SELECT model FROM sessions"))
        await self.restart_manager()
        self.assertEqual(self.manager.get_session_model(0, 71), "")
        history = await self.manager.get_history(0, 71)
        self.assertEqual([message.content for message in history], ["first", "second"])
        self.assertEqual(self.manager.get_session_model(0, 71), "")
        self.assertEqual(self.manager._compressed_count["group_71"], 150)

    async def test_legacy_model_is_ignored_in_group_and_private_sessions_after_restart(self):
        for group_id in (None, 71):
            await self.manager.add_message(42, "user", "history", group_id)
        await self.db.execute("UPDATE sessions SET model='openai:legacy'")
        await self.db.commit()
        await self.restart_manager()
        for group_id in (None, 71):
            await self.manager.get_history(42, group_id)
            override = self.manager.get_session_model(42, group_id)
            self.assertEqual(override, "")
            with patch.object(models_module, "resolve_role", return_value=("openai:configured-default", [])):
                primary, _ = ModelManager()._resolve_candidates(role="chat", model=override or None)
            self.assertEqual(primary, "openai:configured-default")
        self.assertEqual(await self.scalar("SELECT COUNT(*) FROM messages_detail"), 2)

    async def test_runtime_overrides_survive_history_reload_and_stay_scoped(self):
        await self.manager.add_message(42, "user", "private history")
        await self.manager.add_message(42, "user", "group history", 71)
        await self.db.execute("UPDATE sessions SET model='openai:legacy'")
        await self.db.commit()
        self.manager._cache.clear()
        with patch.object(self.manager, "_get_db", AsyncMock(side_effect=AssertionError("Model switching must not access the database"))):
            await self.manager.set_session_model(42, "openai:private")
            await self.manager.set_session_model(42, "openai:group", 71)
        for group_id in (None, 71):
            await self.manager.get_history(42, group_id)
            await self.manager.add_message(42, "user", "next message", group_id)
        self.assertEqual(self.manager.get_session_model(42), "openai:private")
        self.assertEqual(self.manager.get_session_model(84, 71), "openai:group")
        self.assertEqual(self.manager.get_session_model(84), "")
        self.assertEqual(self.manager.get_session_model(42, 72), "")
        self.assertEqual(await self.scalar("SELECT COUNT(*) FROM sessions WHERE model='openai:legacy'"), 2)
        await self.restart_manager()
        for group_id in (None, 71):
            await self.manager.get_history(42, group_id)
            self.assertEqual(self.manager.get_session_model(42, group_id), "")

    async def test_detail_failure_rolls_back_session_and_retries_both(self):
        await self.manager.add_message(0, "user", "first", 71)
        await self.db.execute("CREATE TRIGGER reject_detail BEFORE INSERT ON messages_detail BEGIN SELECT RAISE(ABORT,'synthetic failure'); END")
        await self.db.commit()
        with self.assertRaises(sqlite3.IntegrityError):
            await self.manager.add_message(0, "user", "second", 71)
        stored = json.loads(await self.scalar("SELECT messages FROM sessions"))
        self.assertEqual([m["content"] for m in stored], ["first"])
        await self.db.execute("DROP TRIGGER reject_detail")
        await self.db.commit()
        await self.manager.add_message(0, "user", "third", 71)
        self.assertEqual(await self.scalar("SELECT COUNT(*) FROM messages_detail"), 3)
        self.assertEqual(len(json.loads(await self.scalar("SELECT messages FROM sessions"))), 3)

    async def test_concurrent_append_keeps_every_detail_once(self):
        await asyncio.gather(*(self.manager.add_message(0, "user", str(i), 71) for i in range(20)))
        history = await self.manager.get_history(0, 71)
        self.assertEqual(len(history), 20)
        self.assertEqual(await self.scalar("SELECT COUNT(DISTINCT content) FROM messages_detail"), 20)
        history.clear()
        self.assertEqual(len(await self.manager.get_history(0, 71)), 20)

    async def test_failed_summary_keeps_originals_and_cursor(self):
        for i in range(4):
            await self.manager.add_message(0, "user", str(i), 71)
        with patch.object(memory_module.config, "summary_threshold", 2), patch.object(memory_module.config, "max_history_messages", 1), patch.object(memory_module.model_manager, "chat", AsyncMock(side_effect=TimeoutError())):
            await self.manager._compress_history("group_71")
        self.assertEqual(len(await self.manager.get_history(0, 71)), 4)
        self.assertEqual(await self.scalar("SELECT compressed_count FROM sessions"), 0)
        self.assertEqual(await self.scalar("SELECT COUNT(*) FROM summaries"), 0)

    async def test_summary_commit_preserves_messages_arriving_during_generation(self):
        for i in range(4):
            await self.manager.add_message(0, "user", str(i), 71)
        async def generate(*args, **kwargs):
            await self.manager.add_message(0, "user", "arrived while summarizing", 71)
            return "summary"
        with patch.object(memory_module.config, "summary_threshold", 4), patch.object(memory_module.config, "max_history_messages", 2), patch.object(memory_module.config, "summary_messages", 3), patch.object(memory_module.model_manager, "chat", AsyncMock(side_effect=generate)):
            await self.manager.add_message(0, "user", "trigger", 71)
            await self.manager._compress_history("group_71")
        contents = [m.content for m in await self.manager.get_history(0, 71)]
        self.assertIn("arrived while summarizing", contents)
        self.assertEqual(await self.scalar("SELECT compressed_count FROM sessions"), 3)
        self.assertEqual(await self.scalar("SELECT COUNT(*) FROM messages_detail"), 6)
        self.assertEqual(await self.scalar("SELECT COUNT(*) FROM important_info_jobs"), 1)

    async def test_digest_uses_event_time_not_summary_creation_time(self):
        await self.db.executemany(
            "INSERT INTO messages_detail(session_id,role,content,timestamp,is_thinking) VALUES ('group_71','user',?,?,0)",
            [("old", "2026-09-03T23:29:59"), ("included", "2026-09-04T10:00:00"), ("later", "2026-09-04T23:30:00")],
        )
        await self.db.commit()
        messages, count = await self.manager.get_digest_messages("group_71", datetime(2026,9,3,23,30), datetime(2026,9,4,23,30))
        self.assertEqual(count, 1)
        self.assertEqual([m.content for m in messages], ["included"])
        expected_id = await self.scalar("SELECT id FROM messages_detail WHERE content='included'")
        self.assertEqual(messages[0].source_id, expected_id)


class TurnReliabilityTests(unittest.IsolatedAsyncioTestCase):
    async def test_mute_cancels_waiting_plans_and_prevents_late_sends_after_lift(self):
        from src.plugins.llm_chat import chat
        group = 72408
        waiting = asyncio.create_task(asyncio.sleep(30))
        chat.planner_wait_tasks[group, frozenset({42})] = waiting
        with conversation.session_scope(f"group_{group}"):
            chat.pause_group_replies(group)
            with self.assertRaises(conversation.TurnSuperseded):
                conversation.ensure_send_allowed(group)
        await asyncio.gather(waiting, return_exceptions=True)
        self.assertTrue(waiting.cancelled())
        with conversation.session_scope(f"group_{group}"):
            conversation.ensure_send_allowed(group)

    async def test_same_session_serializes_but_other_sessions_progress(self):
        entered, release = asyncio.Event(), asyncio.Event()
        order = []
        @conversation.serialized_turn(lambda sid, name: sid)
        async def work(sid, name):
            order.append(name)
            if name == "first":
                entered.set()
                await release.wait()
        first = asyncio.create_task(work("user_900", "first"))
        await entered.wait()
        second = asyncio.create_task(work("user_900", "second"))
        await work("user_901", "other")
        self.assertEqual(order, ["first", "other"])
        release.set()
        await asyncio.gather(first, second)
        self.assertEqual(order, ["first", "other", "second"])

    async def test_lock_wait_is_local_to_the_serialized_turn(self):
        entered = asyncio.Event()
        release = asyncio.Event()
        waits = []

        @conversation.serialized_turn(lambda: "user_wait")
        async def turn():
            wait = conversation.current_queue_ms()
            with conversation.session_scope("user_wait"):
                self.assertEqual(conversation.current_queue_ms(), wait)
            waits.append(wait)
            entered.set()
            await release.wait()

        first = asyncio.create_task(turn())
        await entered.wait()
        second = asyncio.create_task(turn())
        await asyncio.sleep(0.02)
        release.set()
        await asyncio.gather(first, second)
        self.assertGreater(waits[1], 0)
        self.assertEqual(conversation.current_queue_ms(), 0)

    async def test_reset_invalidates_active_and_queued_sends(self):
        entered, release = asyncio.Event(), asyncio.Event()
        sent = []
        @conversation.serialized_turn(lambda: "user_902")
        async def work():
            entered.set()
            await release.wait()
            conversation.ensure_send_allowed()
            sent.append(True)
        first = asyncio.create_task(work())
        await entered.wait()
        second = asyncio.create_task(work())
        await asyncio.sleep(0)
        conversation.invalidate("user_902")
        release.set()
        await asyncio.gather(first, second)
        self.assertEqual(sent, [])

    async def test_second_send_failure_retains_first_message(self):
        sender = AsyncMock(side_effect=[None, RuntimeError("send rejected")])
        turn = await send_response_turn(text="第一句。第二句。", decision=PlannerDecision(action="reply", parts=[ReplyPart("text"), ReplyPart("text")]), planned_meme=None, send_text=sender, delay_range=(0,0), reply_policy=DETAILED_REPLY)
        self.assertEqual(turn.sent_texts, ["第一句"])
        self.assertEqual(sender.await_count, 2)

    async def test_cancellation_between_sends_retains_first_message(self):
        sender = AsyncMock()
        with patch("src.plugins.llm_chat.turns.asyncio.sleep", AsyncMock(side_effect=asyncio.CancelledError)):
            turn = await send_response_turn(text="第一句。第二句。", decision=PlannerDecision(action="reply", parts=[ReplyPart("text"), ReplyPart("text")]), planned_meme=None, send_text=sender, reply_policy=DETAILED_REPLY)
        self.assertEqual(turn.sent_texts, ["第一句"])
        sender.assert_awaited_once()

    async def test_shutdown_drains_scheduled_producers(self):
        started, stopped = asyncio.Event(), asyncio.Event()
        @conversation.tracked_job
        async def produce():
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()
        task = asyncio.create_task(produce())
        await started.wait()
        try:
            await conversation.close()
            self.assertTrue(task.done())
            self.assertTrue(stopped.is_set())
        finally:
            conversation.start()


class ModelReliabilityTests(unittest.IsolatedAsyncioTestCase):
    async def test_media_turn_can_outlive_normal_chat_budget(self):
        manager = ModelManager()
        async def finish_media(*args, **kwargs):
            await asyncio.sleep(0.2)
            return "media completed"
        with (
            patch.object(models_module.config, "chat_turn_timeout", 0.1),
            patch.object(models_module.config, "chat_media_turn_timeout", 1.0),
            patch.object(manager, "_chat_impl", AsyncMock(side_effect=finish_media)),
        ):
            for role, required_tool in [("chat", "generate_image"), (None, "generate_image"), ("chat", "send_voice")]:
                result = await manager.chat([], role=role, required_tool=required_tool)
                self.assertEqual(result, "media completed")

    async def test_stuck_media_is_still_cancelled_with_clear_timeout(self):
        stopped = asyncio.Event()
        manager = ModelManager()
        async def stuck(*args, **kwargs):
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()
        with (
            patch.object(models_module.config, "chat_turn_timeout", 0.1),
            patch.object(models_module.config, "chat_media_turn_timeout", 0.15),
            patch.object(manager, "_chat_impl", AsyncMock(side_effect=stuck)) as call,
        ):
            with self.assertRaises(models_module.ModelTurnTimeout) as caught:
                await manager.chat([], role="chat", required_tool="generate_image")
        self.assertTrue(stopped.is_set())
        self.assertIn("generate_image", str(caught.exception))
        self.assertEqual(caught.exception.timeout, 0.15)
        self.assertIn("图片生成", caught.exception.user_message)
        call.assert_awaited_once()

    async def test_media_budget_does_not_extend_planner_or_background_calls(self):
        manager = ModelManager()
        async def stuck(*args, **kwargs):
            await asyncio.Event().wait()
        with (
            patch.object(models_module.config, "planner_total_timeout", 0.1),
            patch.object(models_module.config, "background_llm_total_timeout", 0.1),
            patch.object(models_module.config, "chat_media_turn_timeout", 1.0),
            patch.object(manager, "_chat_impl", AsyncMock(side_effect=stuck)),
        ):
            for role in ["planner", "vision"]:
                with self.assertRaises(models_module.ModelTurnTimeout) as caught:
                    await manager.chat([], role=role, required_tool="generate_image")
                self.assertEqual(caught.exception.timeout, 0.1)

    async def test_nested_request_timeout_is_not_misreported_as_turn_timeout(self):
        manager = ModelManager()
        original = asyncio.TimeoutError("nested request timeout")
        with patch.object(manager, "_chat_impl", AsyncMock(side_effect=original)):
            with self.assertRaises(asyncio.TimeoutError) as caught:
                await manager.chat([], required_tool="generate_image")
        self.assertIs(caught.exception, original)

    async def test_external_cancellation_propagates_without_becoming_timeout(self):
        started, stopped = asyncio.Event(), asyncio.Event()
        manager = ModelManager()
        async def stuck(*args, **kwargs):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()
        with patch.object(manager, "_chat_impl", AsyncMock(side_effect=stuck)):
            task = asyncio.create_task(manager.chat([], required_tool="generate_image"))
            await started.wait()
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assertTrue(stopped.is_set())

    async def test_timeout_restores_parent_session_context(self):
        manager = ModelManager()
        outer = models_module.current_session_id.set("user_parent")
        async def stuck(*args, **kwargs):
            self.assertEqual(models_module.current_session_id.get(), "user_child")
            await asyncio.Event().wait()
        try:
            with (
                patch.object(models_module.config, "chat_turn_timeout", 0.1),
                patch.object(manager, "_chat_impl", AsyncMock(side_effect=stuck)),
            ):
                with self.assertRaises(models_module.ModelTurnTimeout):
                    await manager.chat([], session_id="user_child")
            self.assertEqual(models_module.current_session_id.get(), "user_parent")
        finally:
            models_module.current_session_id.reset(outer)

    async def test_total_chat_budget_cancels_the_candidate_loop(self):
        cancelled = asyncio.Event()
        async def slow(*args, **kwargs):
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()
        manager = ModelManager()
        with patch.object(models_module.config, "chat_turn_timeout", 0.1), patch.object(manager, "_chat_impl", AsyncMock(side_effect=slow)):
            with self.assertRaises(TimeoutError):
                await manager.chat([Message(role="user", content="hello")])
        self.assertTrue(cancelled.is_set())

    async def test_one_vision_caller_cancelling_does_not_cancel_shared_recognition(self):
        manager = ModelManager()
        entered, release = asyncio.Event(), asyncio.Event()
        expected = {"description":"a cat", "is_meme":False, "topic":None, "random_eligible":False}
        async def recognize(*args, **kwargs):
            entered.set()
            await release.wait()
            return expected
        manager._vision_analysis_cache.clear()
        with patch.object(manager,"_vision_cache_limit",return_value=5), patch.object(manager,"_analyze_image_for_meme_uncached",AsyncMock(side_effect=recognize)) as generate:
            first = asyncio.create_task(manager._get_image_analysis("test-image",session_id="private_71",caller="test"))
            await entered.wait()
            second = asyncio.create_task(manager._get_image_analysis("test-image",session_id="private_71",caller="test"))
            await asyncio.sleep(0)
            first.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await first
            release.set()
            self.assertEqual(await second, expected)
            self.assertEqual(await manager._get_image_analysis("test-image",session_id="private_71",caller="test"), expected)
            generate.assert_awaited_once()
            self.assertEqual(manager._vision_pending, {})
        manager._vision_analysis_cache.clear()


class OperationalTests(unittest.TestCase):
    def test_config_loads_process_environment_without_dotenv_file(self):
        import nonebot
        from nonebot.config import Config as DriverConfig
        from src.plugins.llm_chat.config import Config, RuntimeConfig
        # Create the driver config before injecting plugin settings so that
        # get_plugin_config has to load them from the process environment.
        with patch.dict(os.environ, {}, clear=True):
            driver_config = DriverConfig(_env_file=None)
        with patch.object(nonebot.get_driver(), "config", driver_config), patch.dict(os.environ, {
            "OPENAI_API_KEY": "isolated-key", "CONTEXT_MAX_CHARS": "7654", "CHAT_TURN_TIMEOUT": "123",
        }, clear=True):
            value = nonebot.get_plugin_config(Config)
        self.assertEqual(value.openai_api_key, "isolated-key")
        self.assertEqual(value.chat_turn_timeout, 123)
        runtime = RuntimeConfig(**value.model_dump(exclude_unset=True))
        self.assertEqual(runtime.context_max_chars, 18000)

    def test_source_date_overrides_model_date_and_missing_evidence_is_rejected(self):
        raw = json.dumps({"items":[{"source_index":1,"published_at":"2026-09-05","summary":"A factual update"}]})
        source = {"index":1,"title":"New release","site_name":"Publisher","url":"https://example.com/release"}
        parse = lambda: news_broadcast.parse_native_news_selection(raw,[source],interest_label="AI",earliest_date=datetime(2026,9,3).date(),latest_date=datetime(2026,9,5).date())
        self.assertEqual(parse(), [])
        source["published_at"] = "2020-01-01"
        self.assertEqual(parse(), [])
        source["published_at"] = "2026-09-04"
        self.assertEqual(parse()[0]["published_at"], "2026-09-04")

    def test_article_metadata_conflicts_fail_closed(self):
        html = '<script type="application/ld+json">{"@type":"NewsArticle","datePublished":"2026-09-04T10:00:00+08:00"}</script>'
        self.assertEqual(extract_publication_date(html), "2026-09-04")
        self.assertEqual(extract_publication_date(html + '<meta property="article:published_time" content="2026-09-05">'), "")

    def test_health_checks_database_and_onebot(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state = {"updated_at":100,"plugin_ready":True,"database_ok":False,"onebot_connected":True}
            (root/"health.json").write_text(json.dumps(state))
            self.assertEqual(check(root,now=101), (False,"database unhealthy"))
            state.update(database_ok=True,onebot_connected=False)
            (root/"health.json").write_text(json.dumps(state))
            self.assertEqual(check(root,now=101), (False,"OneBot disconnected"))
            state.update(onebot_connected=True)
            for qq_online, expected in (
                (False, (False, "QQ offline")),
                (None, (False, "QQ status unavailable")),
                (True, (True, "ready")),
            ):
                state["qq_online"] = qq_online
                (root / "health.json").write_text(json.dumps(state))
                self.assertEqual(check(root, now=101), expected)

    def test_maintenance_only_repairs_a_new_copy(self):
        with tempfile.TemporaryDirectory() as directory:
            source, destination = Path(directory)/"source.db", Path(directory)/"copy.db"
            with sqlite3.connect(source) as db:
                db.execute("CREATE TABLE sample(id INTEGER PRIMARY KEY, content TEXT)")
                db.execute("CREATE INDEX content_index ON sample(content)")
                db.execute("INSERT INTO sample(content) VALUES ('preserve this')")
            db.close()
            original = source.read_bytes()
            result = reindex_copy(source, destination)
            self.assertTrue(result["valid"])
            self.assertEqual(source.read_bytes(), original)
            with self.assertRaises(FileExistsError):
                snapshot(source,destination)
            with self.assertRaises(ValueError):
                snapshot(source,source)

    def test_snapshot_pins_wal_view_while_live_writer_continues(self):
        from contextlib import closing

        with tempfile.TemporaryDirectory() as tmp:
            source, destination = Path(tmp) / "history.db", Path(tmp) / "snapshot.db"
            with closing(sqlite3.connect(source)) as writer:
                writer.execute("PRAGMA journal_mode=WAL")
                writer.execute("CREATE TABLE sample(payload BLOB)")
                writer.execute("INSERT INTO sample VALUES (zeroblob(2097152))")
                writer.commit()

                class LiveReader(sqlite3.Connection):
                    def backup(self, target, **kwargs):
                        def commit_mid_copy(status, remaining, total):
                            if remaining and writer.total_changes == 1:
                                writer.execute("INSERT INTO sample VALUES (NULL)")
                                writer.commit()
                        super().backup(target, progress=commit_mid_copy, **kwargs)

                reader = sqlite3.connect(source.as_uri() + "?mode=ro", uri=True, factory=LiveReader)
                with patch("scripts.database_maintenance.connect_readonly", return_value=reader):
                    snapshot(source, destination)
                self.assertEqual(writer.execute("SELECT count(*) FROM sample").fetchone()[0], 2)
            with closing(sqlite3.connect(destination)) as copy:
                self.assertEqual(copy.execute("SELECT count(*) FROM sample").fetchone()[0], 1)
