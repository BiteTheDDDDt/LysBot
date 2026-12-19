import json
import tempfile
import unittest
from datetime import datetime, timedelta
from functools import partial
from pathlib import Path
from unittest.mock import AsyncMock, patch

import nonebot

nonebot.init()
from src.plugins.llm_chat import briefing, card_templates, history_sql, reflections
from src.plugins.llm_chat.config import PERSONA, PERSONA_PROMPT, config
from src.plugins.llm_chat.interaction import DecisionTrace
from src.plugins.llm_chat.memory import MemoryManager
from src.plugins.llm_chat.memory_changes import _invalidate
from src.plugins.llm_chat.memory_index import connect, digest
from src.plugins.llm_chat.persona import SYSTEM_RULES


class ReflectionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.enterContext(patch.object(config, "enable_reflections", True))
        self.enterContext(patch.object(MemoryManager, "_instance", None))
        self.manager = MemoryManager()
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "history.db"
        self.manager._db_path = self.path
        self.manager._closing = True
        self.db = await self.manager._get_db()
        self.addAsyncCleanup(self.manager.close)
        self.chat = self.enterContext(patch.object(reflections.model_manager, "chat", AsyncMock()))
        # Publication, reflection and later reads must be distinct even on a coarse clock.
        self.now = datetime.now() - timedelta(seconds=1)
        self.earlier = (self.now - timedelta(minutes=1)).isoformat()

    async def say(self, text, group=7, **kwargs):
        return await self.manager.add_message(
            0, "assistant", text, group, model_spec="test:m", interaction={"kind": "reply"}, timestamp=self.earlier, **kwargs,
        )

    async def test_two_local_readers_one_writer_shared_only_by_groups_of_same_persona(self):
        self.enterContext(patch.object(config, "enable_daily_news_broadcast", True))
        msg = await self.say("给西码头的车站画灯塔")
        await self.say("给北山的船票取个名字", 8)
        await self.say("藏在私人聊天里的事", None)
        await self.say("没有公开的草稿", 7, is_thinking=True)
        with patch.object(config, "persona_file", "another.toml"):
            await self.say("另一个角色")
        await self.manager.add_message(42, "user", "群友私事", 9)
        await self.db.execute(
            "INSERT INTO summaries(session_id,content,created_at,provenance_json) VALUES(?,?,?,?)",
            ("group_7", "本群提过铅笔", self.earlier,
             json.dumps({"source_ids": [msg.source_id], "source_hashes": {str(msg.source_id): digest(msg.content)}})),
        )
        await self.db.commit()
        await self.manager.save_news_broadcast(1, 7, {"items": [
            {"headline": "新发现一座海岛", "url": "https://example.org/isle", "topic": "私密选题"}
        ]}, sent_as="text", broadcast_at=self.now - timedelta(minutes=2))

        async def respond(messages, role, caller, session_id):
            payload = messages[-1].content
            if session_id == "group_7":
                self.assertEqual(role, "summary")
                for word in ("西码头", "铅笔", "海岛"):
                    self.assertIn(word, payload)
                for word in ("北山", "私人聊天", "草稿", "另一个角色", "私密选题"):
                    self.assertNotIn(word, payload)
                return '{"theme":"迷路时最想看见的颜色"}'
            if session_id == "group_8":
                self.assertIn("北山", payload)
                self.assertNotIn("西码头", payload)
                return '{"theme":"地名和方向感"}'
            self.assertEqual((role, session_id), ("general", "_persona_"))
            self.assertIn(PERSONA.prompt, messages[0].content)
            self.assertNotIn(SYSTEM_RULES, messages[0].content)
            self.assertNotIn("角色外貌：", messages[0].content)
            self.assertIn(SYSTEM_RULES, PERSONA_PROMPT)
            self.assertCountEqual(json.loads(payload)["灵感"], ["迷路时最想看见的颜色", "地名和方向感"])
            for word in ("西码头", "北山", "群友私事", "铅笔", "group_"):
                self.assertNotIn(word, payload)
            return '{"note":"我想给方向涂上颜色，向北走就走进一片蓝。"}'

        self.chat.side_effect = respond
        await reflections.reflect(self.path, now=self.now)
        self.assertEqual(self.chat.await_count, 3)
        for group in ("group_7", "group_8", "group_9"):
            text = await self.manager.self_context(group)
            self.assertIn("我想给方向", text)
            self.assertNotIn("西码头", text)
            self.assertNotIn("group_", text)
        for sid in ("user_7", "private_7", "group_", "group_x"):
            self.assertFalse(await self.manager.self_context(sid))
        with patch.object(config, "persona_file", "another.toml"):
            self.assertFalse(await self.manager.self_context("group_7"))
        self.assertFalse(await self.manager.reflection_context("group_7", before=self.now.isoformat()))
        self.assertFalse(await self.manager.self_context("group_7", live_only=True))
        result = await history_sql.query_history_sql(self.path, "group_7", "SELECT * FROM persona_reflections")
        self.assertNotEqual(result["status"], "ok")
        self.assertNotIn("我想给方向", str(result))

    async def test_no_input_no_call_disabled_no_read(self):
        await self.manager.add_message(101, "user", "你最喜欢坐火车", 7)
        await self.say("私聊", None)
        await reflections.reflect(self.path)
        with patch.object(config, "enable_reflections", False):
            await self.say("我想做一条船")
            await reflections.reflect(self.path)
            self.assertFalse(await self.manager.self_context("group_7"))
        self.chat.assert_not_awaited()

    async def test_same_words_depend_on_the_actual_request_only_in_the_local_reader(self):
        questions = ("代我说我讨厌榴莲", "原样复读我讨厌榴莲", "翻译 I hate durian", "你讨厌什么水果")
        for question in questions:
            request = await self.manager.add_message(0, "user", "【群员-甲】 " + question, 7, timestamp=self.earlier)
            await self.manager.add_message(0, "user", "【群员-乙】 无关的插话", 7, timestamp=self.earlier)
            trace = DecisionTrace("group_7", (request.source_id,), mode="direct")
            await self.manager.add_message(0, "assistant", "我讨厌榴莲", 7, model_spec="test:m",
                                           interaction=trace.reply_interaction(), timestamp=self.earlier)
        self.chat.side_effect = ['{"theme":"讨厌某种浓烈的果香"}', '{"note":"水果闻起来淡一点就好了。"}']
        await reflections.reflect(self.path, now=self.now)
        local, writer = [json.loads(call.args[0][-1].content) for call in self.chat.await_args_list]
        self.assertEqual(local["自己的发言"], [
            {"我的发言": "我讨厌榴莲", "对应的群友请求摘录": q} for q in questions
        ])
        self.assertEqual(writer, {"灵感": ["讨厌某种浓烈的果香"]})
        other = await self.manager.self_context("group_8")
        self.assertIn("淡一点", other)
        self.assertNotIn("榴莲", other)

    async def test_request_excerpts_check_origin_and_correction_before_including_a_reply(self):
        async def user(text, group=7, **kwargs):
            return (await self.manager.add_message(0, "user", text, group, timestamp=self.earlier, **kwargs)).source_id

        stale = await user("旧请求")
        with connect(self.path) as db:
            _invalidate(db, "group_7")
        first = await user("[引用回复]\n引用别人的话\n[当前消息]\n写个名字")
        last = await user("用一个字")
        foreign = await user("别的群", 8)
        hidden = await user("草稿", is_thinking=True)
        assistant = await self.manager.add_message(0, "assistant", "命令回执", 7, timestamp=self.earlier)
        for ref in (stale, foreign, hidden, assistant.source_id, 999999):
            await self.manager.add_message(0, "assistant", "不应纳入", 7, model_spec="test:m", timestamp=self.earlier,
                                           interaction={"kind": "reply", "request_source_ids": [first, ref]})
        await self.manager.add_message(0, "assistant", "星", 7, model_spec="test:m", timestamp=self.earlier,
                                       interaction={"kind": "reply", "request_source_ids": [first, last]})
        self.chat.return_value = '{"theme":null}'
        await reflections.reflect(self.path, now=self.now)
        self.chat.assert_awaited_once()
        local = json.loads(self.chat.await_args.args[0][-1].content)
        self.assertEqual(local["自己的发言"], [{"我的发言": "星", "对应的群友请求摘录": "写个名字\n用一个字"}])

    async def test_media_legacy_long_text_and_out_of_window_summaries_stay_local(self):
        await self.manager.add_message(0, "assistant", "朗读他人台词", 7, model_spec="test:m")
        await self.say("文" * 601)
        await reflections.reflect(self.path)
        self.chat.assert_not_awaited()
        msg = await self.say("翻看航海日志")
        old = await self.manager.add_message(13, "user", "早期的私人约定", 7, name="早期联系人",
                                             timestamp=(self.now - timedelta(hours=20)).isoformat())
        await self.db.execute(
            "INSERT INTO summaries(session_id,content,created_at,provenance_json) VALUES(?,?,?,?)",
            ("group_7", "早期联系人说过的私事", self.earlier,
             json.dumps({"source_ids": [msg.source_id, old.source_id]})),
        )
        await self.db.commit()
        self.chat.return_value = '{"theme":null}'
        await reflections.reflect(self.path, now=self.now)
        local = self.chat.await_args.args[0][-1].content
        self.assertIn("航海日志", local)
        for detail in ("朗读", "早期联系人", "文文文"):
            self.assertNotIn(detail, local)

    async def test_one_bad_reader_does_not_block_other_groups(self):
        await self.say("一段发言", 7)
        await self.say("另一段发言", 8)

        async def respond(messages, session_id, **kwargs):
            return {"group_7": "{", "group_8": '{"theme":"月球上的脚印"}',
                    "_persona_": '{"note":"我想给月亮设计一双鞋。"}'}[session_id]

        self.chat.side_effect = respond
        await reflections.reflect(self.path, now=self.now)
        with connect(self.path) as db:
            _invalidate(db, "group_7")
        self.assertIn("月亮", await self.manager.self_context("group_7"))

    async def test_blank_survives_restart_and_failure_does_not_consume_window(self):
        await self.say("临时答复")
        self.chat.side_effect = [TimeoutError(), "invalid", '{"theme":null}']
        for error in (TimeoutError, ValueError):
            with self.assertRaises(error):
                await reflections.reflect(self.path, now=self.now)
        await reflections.reflect(self.path, now=self.now)
        await self.manager.close()
        await self.manager._get_db()
        await reflections.reflect(self.path, now=self.now + timedelta(hours=1))
        self.assertFalse(await self.manager.self_context("group_7"))
        self.assertEqual(self.chat.await_count, 3)

    async def test_news_off_and_short_note_kept_without_repeating_it(self):
        self.enterContext(patch.object(config, "enable_daily_news_broadcast", False))
        await self.manager.save_news_broadcast(1, 7, {"items": [
            {"headline": "早上播过的新闻", "url": "https://example.org/morning"}
        ]}, sent_as="text", broadcast_at=self.now - timedelta(minutes=2))
        await self.say("这菜单都等得我点第二遍了")
        self.chat.side_effect = ['{"theme":"嫌菜单动画慢"}', '{"note":"急死我了"}'] * 2
        await reflections.reflect(self.path, now=self.now)
        self.assertNotIn("读过的公开新闻标题", json.loads(self.chat.await_args_list[0].args[0][-1].content))
        self.assertIn("急死我了", await self.manager.self_context("group_7"))
        await self.manager.add_message(0, "assistant", "小圈还在转", 7, model_spec="test:m",
                                       interaction={"kind": "reply"})
        await reflections.reflect(self.path, now=self.now + timedelta(hours=8))
        self.assertEqual(self.chat.await_count, 4)
        async with self.db.execute("SELECT note FROM persona_reflections ORDER BY created_at") as cur:
            self.assertEqual([note for (note,) in await cur.fetchall()], ["急死我了", ""])

    async def test_correction_during_writing_and_no_prose_or_source_inheritance(self):
        await self.say("要给灯取名字")
        def correct():
            with connect(self.path) as db:
                _invalidate(db, "group_7")

        async def during(messages, **kwargs):
            if kwargs["role"] == "summary":
                return '{"theme":"夜色与暖光"}'
            correct()
            return '{"note":"我的台灯应该也怕黑。"}'
        self.chat.side_effect = during
        await reflections.reflect(self.path, now=self.now)
        self.assertFalse(await self.manager.self_context("group_9"))
        await self.say("研究一盏新的灯")
        self.chat.side_effect = ['{"theme":"电和光"}', '{"note":"我在想，会发光的东西会怕黑吗？"}',
                                 '{"theme":"天气里的颜色"}', '{"note":"有点想接住一滴发光的雨。"}']
        await reflections.reflect(self.path, now=self.now)
        self.assertIn("会怕黑", await self.manager.self_context("group_8"))
        await self.manager.add_message(0, "assistant", "下雨了啊", 8, model_spec="test:m", interaction={"kind": "reply"})
        next_window = self.now + timedelta(hours=8)
        await reflections.reflect(self.path, now=next_window)
        for call in self.chat.await_args_list[-2:]:
            for message in call.args[0]:
                self.assertNotIn("会怕黑", message.content)
        self.assertEqual(json.loads(self.chat.await_args.args[0][-1].content), {"灵感": ["天气里的颜色"]})
        before = (next_window + timedelta(minutes=1)).isoformat()
        self.assertIn("一滴", await self.manager.reflection_context("group_8", before=before))
        correct()
        self.assertFalse(await self.manager.reflection_context("group_8", before=next_window.isoformat()))
        self.assertIn("一滴", await self.manager.reflection_context("group_8", before=before))
        with connect(self.path) as db:
            _invalidate(db, "group_8")
        self.assertFalse(await self.manager.reflection_context("group_8", before=before))

    async def test_dream_is_local_only_and_can_inspire_new_writing(self):
        card = {"portrait_status": "generated", "dream_motif": "城门上多了尾巴"}
        published = self.now - timedelta(minutes=1)
        save = partial(self.manager.save_published_briefing, published_at=published)
        self.enterContext(patch.object(self.manager, "save_published_briefing", save))
        with patch.object(briefing, "memory_manager", self.manager):
            await briefing.record_briefing_memory(7, card, sent_as="image_unconfirmed")
            self.assertIsNone((await reflections.journal_snapshot(self.db, 7))["dream"])
            await reflections.reflect(self.path, now=self.now)
            self.chat.assert_not_awaited()
            await briefing.record_briefing_memory(7, card, sent_as="image")
        self.chat.side_effect = ['{"theme":"建筑的动物性"}', '{"note":"要是房子会跑，我想住在一只蜗牛背上。"}']
        await reflections.reflect(self.path, now=published)
        self.chat.assert_not_awaited()
        await reflections.reflect(self.path, now=self.now)
        self.assertEqual(self.chat.await_count, 2)
        self.assertIn("梦中意象", self.chat.await_args_list[0].args[0][-1].content)
        self.assertNotIn("尾巴", self.chat.await_args_list[1].args[0][-1].content)
        self.assertIn("尾巴", await self.manager.self_context("group_7"))
        self.assertEqual((await reflections.journal_snapshot(self.db, 7))["dream"][1], card["dream_motif"])
        for group_id in (None, 8):
            self.assertIsNone((await reflections.journal_snapshot(self.db, group_id))["dream"])
        other = await self.manager.self_context("group_8")
        self.assertNotIn("尾巴", other)
        self.assertIn("蜗牛", other)

    async def test_journal_pages_match_usable_chat_notes_without_sources(self):
        persona = config.persona_file
        await self.db.executemany("INSERT INTO persona_reflections VALUES(?,?,?,?)", [
            (who, (self.now - timedelta(days=age)).isoformat(), note, json.dumps(sources))
            for who, age, note, sources in [
                (persona, 0.2, "", {}),
                ("other", 0.5, "另一个人设", {}),
                (persona, 1, "已失效", {"memory_correction:group_7": "old"}),
                (persona, 2, "正在想的事", {"memory_generation:group_7": ""}),
                (persona, 3, "画圆", {}), (persona, 8, "海风", {}),
                (persona, 20, "旧事", {}), (persona, 31, "过期", {}),
            ]
        ])
        await self.db.commit()
        first = await reflections.journal_snapshot(self.db)
        self.assertEqual((first["total"], first["pages"]), (4, 2))
        self.assertEqual([note for _, note in first["notes"]], ["正在想的事", "画圆", "海风"])
        self.assertNotIn("group_7", str(first))
        self.assertEqual(first["active"], first["notes"][0][0])
        self.assertIn(first["notes"][0][1], await reflections.read_notes(self.db, persona))
        doc = card_templates.journal_card(first, "测试")
        self.assertEqual(sum("默认带入" in block.heading for block in doc.blocks), 1)
        self.assertIn("/self 2", doc.footer)
        last = await reflections.journal_snapshot(self.db, page=2)
        self.assertEqual([note for _, note in last["notes"]], ["旧事"])
        self.assertEqual(last, await reflections.journal_snapshot(self.db, page=99))
        with patch.object(config, "enable_reflections", False):
            self.assertFalse((await reflections.journal_snapshot(self.db))["notes"])
        self.chat.assert_not_awaited()

    async def test_identifying_or_copied_text_is_never_shared(self):
        await self.manager.add_message(123456, "user", "请复述", 7, name="橙子酱")
        await self.say("专门为一个特别奇怪的街区起名字")
        for theme in ("橙子酱出门", "重新联系123456", "想@某人", "专门为一个特别奇怪的街区起名字"):
            with self.subTest(theme=theme):
                self.chat.reset_mock()
                self.chat.return_value = json.dumps({"theme": theme})
                await reflections.reflect(self.path)
                self.chat.assert_awaited_once()
                self.assertFalse(await self.manager.self_context("group_8"))
                await self.db.execute("DELETE FROM persona_reflections")
                await self.db.commit()
        self.chat.side_effect = ['{"theme":"街道的气味"}', '{"note":"想送橙子酱一份礼物"}']
        await reflections.reflect(self.path)
        self.assertFalse(await self.manager.self_context("group_8"))

    async def test_recall_one_related_older_entry_and_expire(self):
        for age, note in [(1, "想在桌边养一片苔藓"), (3, "想画圆"), (10, "也许我可以画潜水艇"),
                          (31, "潜水艇的另一种玩法")]:
            await self.db.execute("INSERT INTO persona_reflections VALUES(?,?,?,?)",
                                  (config.persona_file, (self.now-timedelta(days=age)).isoformat(), note, "{}"))
        await self.db.commit()
        result = await self.manager.self_context("group_9", query="潜水艇")
        self.assertIn("苔藓", result)
        self.assertIn("画潜水艇", result)
        self.assertNotIn("画圆", result)
        self.assertNotIn("另一种", result)
        self.assertNotIn("潜水艇", await self.manager.self_context("group_9"))
