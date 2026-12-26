import json
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, patch

import nonebot

nonebot.init()
from src.plugins.llm_chat import card_templates, history_sql, reflections
from src.plugins.llm_chat import self_choices as choices
from src.plugins.llm_chat.config import config
from src.plugins.llm_chat.memory import MemoryManager
from src.plugins.llm_chat.memory_changes import _invalidate
from src.plugins.llm_chat.memory_index import connect

CHOOSE = {"action": "choose", "source": 1, "direction": "想画声音", "trial": "用色块画节拍",
          "reason": "敲窗的时候脑子里蹦出来一串红点"}
ADJUST = {"action": "adjust", "source": 1, "direction": "画听见的声音", "trial": "把停顿也画出来",
          "reason": "空白的部分也有节奏"}
ADOPT = {"action": "adopt", "source": 1, "direction": "喜欢拿颜色记声音", "reason": "画出来更能听出差别"}


class SelfChoiceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.enterContext(patch.object(config, "enable_reflections", True))
        self.enterContext(patch.object(MemoryManager, "_instance", None))
        self.mm = MemoryManager()
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "history.db"
        self.mm._db_path = self.path
        self.mm._closing = True
        self.db = await self.mm._get_db()
        self.addAsyncCleanup(self.mm.close)
        self.chat = self.enterContext(patch.object(choices.model_manager, "chat", AsyncMock()))
        self.now = datetime.now() - timedelta(seconds=2)  # noqa: DTZ005 - journal uses local time

    async def reply(self, question="在看什么", answer="雨打窗户，我眼前一堆小红点", group=7):
        stamp = (self.now - timedelta(minutes=1)).isoformat()
        request = await self.mm.add_message(17, "user", question, group, name="甲同学", timestamp=stamp)
        reply = await self.mm.add_message(
            0, "assistant", answer, group, timestamp=stamp, model_spec="test:a",
            interaction={"kind": "reply", "message_ids": [101], "request_source_ids": [request.source_id]},
        )
        return request.source_id, reply.source_id

    async def review(self, choice):
        self.chat.return_value = json.dumps(choice, ensure_ascii=False)
        await choices.reconsider(self.path, now=self.now)

    async def latest(self):
        return (await choices.read_choices(self.db, config.persona_file)).get("choice")

    async def test_choose_across_restart_adjust_from_own_attempt_and_let_go(self):
        await self.reply()
        await self.review(CHOOSE)
        self.assertEqual(self.chat.await_args.kwargs, {
            "caller": "memory:choice", "role": "planner", "session_id": "group_7"})
        self.assertEqual((await self.latest())["direction"], CHOOSE["direction"])
        await self.mm.close()
        self.db = await self.mm._get_db()
        self.assertNotIn(CHOOSE["reason"], await self.mm.self_context("group_7"))
        for sid in ("group_7", "group_8"):
            brief = await self.mm.self_context(sid, include_dreams=False)
            self.assertIn(CHOOSE["direction"], brief)
            self.assertIn(CHOOSE["trial"], brief)
            self.assertNotIn(CHOOSE["reason"], brief)
        self.assertNotIn(CHOOSE["reason"], await self.mm.self_context("group_8"))
        self.assertFalse(await self.mm.self_context("group_7", live_only=True))
        self.assertFalse(await self.mm.self_context("user_17"))
        self.assertFalse(await self.mm.reflection_context("group_7"))
        with patch.object(config, "persona_file", "other.toml"):
            self.assertFalse(await self.mm.self_context("group_7"))

        self.now += timedelta(hours=9)
        await self.mm.add_message(0, "assistant", "雨停了一下，纸上就多了一条白缝", 8, model_spec="test:a",
                                  interaction={"kind": "reply", "origin": "idle", "message_ids": [89]},
                                  timestamp=(self.now - timedelta(minutes=3)).isoformat())
        await self.mm.add_message(42, "user", "白缝这儿倒是像一拍", 8,
                                  timestamp=(self.now - timedelta(minutes=1)).isoformat(),
                                  interaction={"quoted_bot": True, "quoted_message_id": 89, "has_authored_text": True})
        await self.review(ADJUST)
        data = self.chat.await_args.args[0][-1].content
        for item in ("空档分享", "白缝这儿", CHOOSE["trial"]):
            self.assertIn(item, data)
        for item in (CHOOSE["reason"], "雨打窗户", "甲同学", "group_7"):
            self.assertNotIn(item, data)
        self.assertIn(ADJUST["trial"], await self.mm.self_context("group_7"))
        self.assertNotIn(CHOOSE["trial"], await self.mm.self_context("group_7"))

        self.now += timedelta(hours=9)
        await self.reply("接下来呢", "我对节奏已经没什么兴趣了")
        await self.review({"action": "release", "source": 1, "reason": "玩够啦"})
        self.assertFalse(await self.mm.self_context("group_7"))
        self.assertFalse(await self.mm.self_context("group_8"))
        snapshot = await reflections.journal_snapshot(self.db)
        self.assertIn("放下", card_templates.journal_card(snapshot, "测试").blocks[0].heading)
        self.assertNotIn("group_", str(snapshot))

    async def test_no_self_authorship_no_review_and_keep_is_not_another_change(self):
        await self.mm.add_message(4, "user", "你应该喜欢出风头", 7)
        await self.db.execute("INSERT INTO persona_reflections VALUES(?,?,?,?)", (
            config.persona_file, (self.now-timedelta(minutes=5)).isoformat(), "舞台上的月亮", '{"format":"dream"}'))
        await self.db.commit()
        await self.review(CHOOSE)
        self.chat.assert_not_awaited()
        await self.reply()
        await self.review(CHOOSE)
        self.assertNotIn("舞台上的月亮", self.chat.await_args.args[0][-1].content)
        snapshot = await reflections.journal_snapshot(self.db)
        self.assertEqual(snapshot["total"], 1)
        card = card_templates.journal_card(snapshot, "测试")
        self.assertIn(CHOOSE["trial"], str(card.blocks[0].entries))
        self.assertIn("梦", card.blocks[1].heading)
        self.assertNotIn("sources_json", str(snapshot))
        self.assertNotIn("group_7", str(snapshot))
        initial = await self.latest()
        self.now += timedelta(hours=1)
        await self.reply("帮我复述", "我最爱汽水")
        await self.review(ADJUST)
        self.chat.assert_awaited_once()
        self.now += timedelta(hours=7)
        await self.review({"action": "keep"})
        self.assertEqual(self.chat.await_count, 2)
        self.now += timedelta(hours=8)
        await self.review(ADJUST)
        self.assertEqual(self.chat.await_count, 2)
        self.assertEqual(await self.latest(), initial)
        with patch.object(config, "enable_reflections", False):
            await self.reply()
            await self.review(ADJUST)
            self.assertEqual(self.chat.await_count, 2)
            self.assertFalse(await self.mm.self_context("group_7"))
            self.assertFalse((await reflections.journal_snapshot(self.db))["choices"])
        sql = await history_sql.query_history_sql(self.path, "group_7", "SELECT * FROM persona_choices")
        self.assertNotEqual(sql["status"], "ok")

    async def test_adaptation_depends_on_both_groups_and_invalid_latest_never_revives_earlier_choice(self):
        request, _ = await self.reply()
        await self.review(CHOOSE)
        self.now += timedelta(hours=8)
        await self.reply("下一格呢", "好像能把那半拍空出来", 8)
        await self.review(ADJUST)
        self.assertEqual((await self.latest())["action"], "adjust")
        with connect(self.path) as db:
            _invalidate(db, "group_8")
        self.assertIsNone(await self.latest())
        self.now += timedelta(hours=8)
        await self.reply("那几笔呢", "我有个新主意", 8)
        await self.review(CHOOSE)
        self.assertNotIn("之前的选择", self.chat.await_args.args[0][-1].content)
        with connect(self.path) as db:
            db.execute("UPDATE messages_detail SET content='已补全' WHERE id=?", (request,))
        self.assertTrue(await self.latest())
        with connect(self.path) as db:
            _invalidate(db, "group_8")
        self.assertFalse(await self.latest())

    async def test_revalidate_sources_before_commit_and_on_read(self):
        first, _ = await self.reply()

        def enrich():
            with connect(self.path) as db:
                db.execute("UPDATE messages_detail SET content=content||'新增' WHERE id=?", (first,))

        async def late(*args, **kwargs):
            enrich()
            return json.dumps(CHOOSE)

        self.chat.side_effect = late
        await self.review(CHOOSE)
        self.assertIsNone(await self.latest())
        self.chat.side_effect = None
        await self.review(CHOOSE)
        self.assertTrue(await self.latest())
        self.now += timedelta(hours=8)
        await self.reply("继续", "我换种画法", 8)
        await self.review(ADJUST)
        self.assertTrue(await self.latest())
        enrich()
        self.assertIsNone(await self.latest())

    async def test_adopt_after_trying_retains_preference_during_another_interest_then_retire(self):
        await self.reply()
        await self.review(CHOOSE)
        self.now += timedelta(hours=8)
        await self.reply("火车的声音呢", "我画了一道黄线，拖得好长")
        await self.review(ADOPT)
        self.assertFalse(await self.latest())
        self.assertIn(ADOPT["direction"], await self.mm.self_context("group_8"))
        self.assertNotIn(CHOOSE["trial"], await self.mm.self_context("group_8"))
        self.now += timedelta(hours=8)
        await self.reply("你有什么打算", "我还想自己造个词", 8)
        new = {**CHOOSE, "direction": "给没名字的东西起名", "trial": "找个动词", "reason": "缺一个词"}
        await self.review(new)
        self.assertIn(ADOPT["direction"], self.chat.await_args.args[0][-1].content)
        context = await self.mm.self_context("group_7")
        self.assertIn(new["trial"], context)
        self.assertIn(ADOPT["direction"], context)
        snapshot = await reflections.journal_snapshot(self.db)
        self.assertEqual([c["action"] for c in snapshot["choices"]], ["choose", "adopt"])
        self.now += timedelta(hours=8)
        await self.reply("新曲子呢", "我现在更喜欢直接听了")
        await self.review({"action": "retire", "source": 1, "reason": "画面让我分心"})
        context = await self.mm.self_context("group_7")
        self.assertIn(new["trial"], context)
        self.assertNotIn(ADOPT["direction"], context)

    async def test_other_group_cannot_turn_earlier_speech_into_a_new_attempt(self):
        await self.reply()
        await self.review(CHOOSE)
        await self.reply("昨天那张呢", "画好啦", 8)
        self.now += timedelta(hours=8)
        await self.review(ADOPT)
        self.chat.assert_awaited_once()
        await self.mm.add_message(18, "user", "喜欢那种蓝", 8, timestamp=(self.now-timedelta(minutes=1)).isoformat(),
                                  interaction={"quoted_bot": True, "quoted_message_id": 101, "has_authored_text": True})
        await self.review(ADOPT)
        self.assertIn("早于", self.chat.await_args.args[0][-1].content)
        self.assertEqual((await self.latest())["action"], "choose")

    async def test_private_or_copied_candidates_close_review_without_replacing_previous_state(self):
        for change in ({"direction": "找甲同学合作"}, {"direction": "雨打窗户的时候我看见几百个点跳起来"},
                       {"trial": "联系@新朋友"}):
            await self.reply(answer="雨打窗户的时候我看见几百个点跳起来")
            await self.review({**CHOOSE, **change})
            await self.review(CHOOSE)
            self.assertFalse(await self.latest())
            self.now += timedelta(hours=8)
        self.assertEqual(self.chat.await_count, 3)

    async def test_reject_invalid_sources_and_concurrent_writer(self):
        await self.reply(answer="雨打窗户的时候我看见几百个点跳起来")
        for change in ({"source": 2}, {"source": True}, {"direction": ""},
                       {"action": "release"}, {"action": "adjust"}, {"action": "adopt"}, {"action": "other"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                await self.review({**CHOOSE, **change})
        self.assertFalse(await self.latest())

        async def competing(*args, **kwargs):
            if self.chat.await_count == 1:
                await choices.reconsider(self.path, now=self.now + timedelta(seconds=1))
                return json.dumps(CHOOSE)
            return '{"action":"keep"}'

        self.chat.reset_mock()
        self.chat.side_effect = competing
        await self.review(CHOOSE)
        self.assertIsNone(await self.latest())
        rows = await self.db.execute_fetchall("SELECT action FROM persona_choices")
        self.assertEqual(rows, [("keep",)])
