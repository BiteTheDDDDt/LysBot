import json
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import nonebot

nonebot.init()
from src.plugins.llm_chat import agent_runner, card_templates, memory, models, reflections, self_choices, tools
from src.plugins.llm_chat.config import config
from src.plugins.llm_chat.conversation import TurnSuperseded
from src.plugins.llm_chat.impressions import involved_people
from src.plugins.llm_chat.memory_changes import _invalidate, inspect
from src.plugins.llm_chat.memory_index import connect
from src.plugins.llm_chat.qq_addressing import MessageTarget, QQAddressing
from src.plugins.llm_chat.reply_policy import ReplyPolicy, SocialReply
from src.plugins.llm_chat.retrieval import HistorySearch


class ImpressionContextTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.enterContext(patch.object(config, "enable_reflections", True))
        self.enterContext(patch.object(config, "agentic_search_enabled", True))
        self.enterContext(patch.object(memory.MemoryManager, "_instance", None))
        self.mm = memory.MemoryManager()
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "memory.db"
        self.mm._db_path = self.path
        self.mm._closing = True
        self.db = await self.mm._get_db()
        self.addAsyncCleanup(self.mm.close)
        self.enterContext(patch.object(memory, "memory_manager", self.mm))
        self.enterContext(patch.object(agent_runner, "_runtime_path", self.path))
        self.now = datetime.now() - timedelta(hours=20)  # noqa: DTZ005 - local message timestamps

    async def review(self, *, web_title="", **proposal):
        stamp = (self.now - timedelta(minutes=1)).isoformat()
        interaction = {"has_authored_text": True}
        if web_title:
            sources = {"w:test": {"kind": "web", "title": web_title, "url": "https://example.test/article"}}
            await self.db.execute("INSERT INTO agent_runs VALUES('r1','group_7',0,'complete',?,?)",
                                  (json.dumps({"sources": sources}), self.now.timestamp()))
            await self.db.commit()
            interaction["decision"] = {"run_id": "r1"}
        user = await self.mm.add_message(0, "user", "下周排练想用这把电吉他", 7, sender_id=17, name="小桔",
                                         timestamp=stamp, interaction=interaction)
        await self.mm.add_message(0, "assistant", "我想听听", 7, timestamp=stamp, model_spec="test:a",
                                  interaction={"kind": "reply", "request_source_ids": [user.source_id]})
        answer = {"action": "keep", "impression": {"source": 1, **proposal}}
        with patch.object(self_choices.model_manager, "chat", return_value=json.dumps(answer)) as call:
            await self_choices.reconsider(self.path, now=self.now)
            call.assert_awaited_once()
        self.now += timedelta(hours=8)
        return user.source_id

    async def test_only_public_subjects_cross_groups_and_never_bring_source_handles(self):
        await self.review(scope="public", subject="电吉他", content="我还是喜欢它破音的那一下", web_title="电吉他失真原理")
        await self.review(scope="topic", subject="排练", content="这次听起来挺悬")
        await self.review(scope="person", person="P1", content="他对乐器挺认真")
        local = await self.mm.self_context("group_7", query="排练", people=(17,))
        self.assertIn("挺悬", local)
        self.assertIn("挺认真", local)
        self.assertNotIn("破音", local)
        outside = await self.mm.self_context("group_8", query="排练的电吉他", people=(17,))
        self.assertIn("破音", outside)
        for hidden in ("挺悬", "认真", "小桔", "impressions:", "group_7", "QQ"):
            self.assertNotIn(hidden, outside)
        self.assertFalse(await self.mm.self_context("private_17", query="电吉他", people=(17,)))
        self.assertFalse(await self.mm.self_context("group_7", query="晚安", people=(41,)))
        self.assertFalse(await self.mm.self_context("group_7", query="排练", people=(17,), live_only=True))
        state = await reflections.journal_snapshot(self.db)
        self.assertEqual(len(state["impressions"]), 3)
        card = card_templates.journal_card(state, "Lys")
        self.assertIn("小桔", str(card.blocks))
        self.assertNotIn("group_7", str(card.blocks))
        with patch.object(config, "persona_file", "another.toml"):
            self.assertFalse(await self.mm.self_context("group_7", query="电吉他", people=(17,)))
            self.assertFalse((await reflections.journal_snapshot(self.db))["impressions"])

    async def test_correction_retires_only_the_view_supported_by_those_words(self):
        first = await self.review(scope="public", subject="电吉他", content="我更喜欢不插电的版本", web_title="电吉他分类")
        await self.review(scope="person", person="P1", content="他对音色比较在意")
        run = agent_runner.AgentRunner("group_8")
        run.memory_path, run.memory_generation = self.path, 0
        self.assertIn("不插电", await self.mm.self_context("group_8", query="电吉他", runner=run))
        self.assertFalse(run.injected_memories)
        await run.validate_scope()
        with connect(self.path) as db:
            _invalidate(db, "group_7", {"user_id": 17, "provenance_json": json.dumps({"source_ids": [first]})})
        self.assertFalse(await self.mm.self_context("group_8", query="电吉他"))
        with self.assertRaises(TurnSuperseded):
            await run.validate_scope()
        self.assertIn("音色", await self.mm.self_context("group_7", people=(17,)))
        self.assertEqual(len((await reflections.journal_snapshot(self.db))["impressions"]), 1)

    async def test_updated_and_retired_views_never_revive(self):
        await self.review(scope="topic", subject="排练", content="我觉得节奏太快")
        await self.review(scope="topic", subject="排练", content="现在听着刚好", replaces=1)
        view = await self.mm.self_context("group_7", query="排练")
        self.assertNotIn("太快", view)
        self.assertIn("刚好", view)
        await self.review(replaces=2, retire=True)
        self.assertFalse(await self.mm.self_context("group_7", query="排练"))
        search = HistorySearch(self.path)
        self.assertFalse((await search.search("group_7", sources=["impressions"], mode="timeline"))["items"])
        self.assertFalse((await search.read("group_7", ids=["h:0:impressions:1"]))["items"])

    async def test_review_why_can_reopen_the_original_until_it_changes(self):
        mid = await self.review(scope="person", person="P1", content="我觉得他喜欢现场演奏")
        run = agent_runner.AgentRunner("group_7")
        run.memory_path, run.memory_generation = self.path, 0
        await self.mm.self_context("group_7", people=(17,), runner=run)
        search = HistorySearch(self.path)
        hit, = (await search.search("group_7", sources=["impressions"], mode="timeline"))["items"]
        run.evidence[hit["id"]] = hit
        await run.checkpoint()
        record = inspect(self.path, "group_7", run_id=run.id)
        refs = record["injected_memories"][0]["supporting_source_ids"]
        self.assertEqual(refs, hit["supporting_source_ids"])
        self.assertIn("下周排练", (await search.read("group_7", ids=refs))["items"][0]["content"])
        await self.db.execute("UPDATE messages_detail SET content='改为别的曲目' WHERE id=?", (mid,))
        await self.db.commit()
        changed = inspect(self.path, "group_7", run_id=run.id)
        self.assertFalse(changed["injected_memories"])
        self.assertFalse(changed["retrieved_evidence"])
        with self.assertRaises(TurnSuperseded):
            await run.validate_scope()

    async def test_private_or_unrelated_public_proposals_dont_travel(self):
        await self.review(scope="public", subject="电吉他", content="小桔那次排练迟到了")
        await self.review(scope="public", subject="萨克斯", content="我喜欢音色尖一点的")
        await self.review(scope="public", subject="电吉他", content="P1 真有趣")
        self.assertFalse(await self.db.execute_fetchall("SELECT id FROM impressions"))

    async def test_unverified_public_subject_stays_local_even_when_model_marks_it_public(self):
        await self.review(scope="public", subject="排练", content="我觉得还差个鼓手", web_title="电吉他介绍")
        self.assertIn("鼓手", await self.mm.self_context("group_7", query="排练"))
        self.assertFalse(await self.mm.self_context("group_8", query="排练"))
        await self.review(scope="topic", subject="想听", content="我自己说的话")
        self.assertEqual(len(await self.db.execute_fetchall("SELECT id FROM impressions")), 1)

    async def test_luck_excludes_impressions_even_if_tool_arguments_are_supplied(self):
        await self.review(scope="person", person="P1", content="听得挺仔细")
        run = agent_runner.AgentRunner("group_7")
        run.reply_policy = ReplyPolicy(scene="jrrp")
        token = agent_runner.current_run.set(run)
        self.addCleanup(agent_runner.current_run.reset, token)
        search = HistorySearch(self.path)
        self.assertFalse((await search.search("group_7", sources=["impressions"], mode="timeline"))["items"])
        self.assertFalse((await search.read("group_7", ids=["h:0:impressions:1"]))["items"])

    async def test_current_people_only_in_planning_chat_and_shortcut(self):
        await self.review(scope="person", person="P1", content="对音色有自己的要求")
        targets = (MessageTarget(7, 29, "旧话"), MessageTarget(8, 23, "问题", origin="current",
                                                              mentioned_user_ids=(17,), quoted_user_id=16))
        self.assertEqual(set(involved_people(targets)), {16, 17, 23})
        manager = models.ModelManager()
        addressing = QQAddressing(candidates=targets)
        for policy in (ReplyPolicy(addressing=addressing),
                       ReplyPolicy(addressing=addressing, social_reply=SocialReply("随口一提", None)),
                       ReplyPolicy(scene="jrrp", addressing=addressing)):
            async def answer(batch, policy=policy, **kwargs):
                run = agent_runner.current_run.get()
                self.assertEqual("对音色有自己的要求" in str(batch), policy.scene != "jrrp")
                self.assertEqual("impressions" in str(tools.get_chat_tools()), policy.scene != "jrrp")
                if policy.scene != "jrrp":
                    [item] = run.injected_memories
                    self.assertEqual(item["id"], "h:0:impressions:1")
                    self.assertEqual(item["assertion"], "subjective")
                return models.ChatResponse("我觉得可以")

            with self.subTest(scene=policy.scene), patch.object(manager, "_chat_impl", side_effect=answer) as call:
                await manager.run_turn([models.Message("user", "你觉得他呢", sender_id=23)],
                                       session_id="group_7", reply_policy=policy)
                self.assertEqual(call.await_count, 1 if policy.social_reply else 2)
