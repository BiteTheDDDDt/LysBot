import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import nonebot

nonebot.init()

from src.plugins.llm_chat import agent_runner, models
from src.plugins.llm_chat.config import config
from src.plugins.llm_chat.memory import MemoryManager
from src.plugins.llm_chat.retrieval import HistorySearch
from src.plugins.llm_chat.working_context import expand_context, restore_context


class WorkingContextTests(unittest.IsolatedAsyncioTestCase):
    async def test_turn_timeout_recovers_stage_elapsed_and_no_phantom_delivery(self):
        import asyncio
        from src.plugins.llm_chat import memory
        from src.plugins.llm_chat.reply_policy import DETAILED_REPLY

        manager = models.ModelManager()
        async def slow_render(messages, **kwargs):
            if kwargs["role"] == "planner":
                return models.ChatResponse("引言、三条线索和结尾")
            self.assertIn("用户指定的长度", "".join(m.content for m in messages))
            await asyncio.sleep(5)

        with (
            patch.object(agent_runner, "_runtime_path", self.manager._db_path),
            patch.object(memory, "memory_manager", self.manager),
            patch.object(config, "chat_turn_timeout", 0.6),
            patch.object(manager, "_chat_impl", side_effect=slow_render),
            patch("src.plugins.llm_chat.conversation.current_queue_ms", return_value=1234),
            self.assertRaises(models.ModelTurnTimeout),
        ):
            await manager.run_turn([models.Message("user", "完整讲一遍", sender_id=101)],
                                   session_id="group_7", reply_policy=DETAILED_REPLY)
        fresh = self.runner()
        await restore_context(fresh)
        note, = json.loads(fresh.working_context.split("\n", 1)[1])
        self.assertEqual(note["status"], "interrupted")
        self.assertEqual(note["answer"], "")
        self.assertIn("线索", note["planning_result"])
        self.assertEqual(note["api_errors"][-1]["operation"], "chat:render")
        self.assertEqual(note["api_errors"][-1]["code"], "turn_timeout")
        self.assertEqual(note["turn_timing"]["queue_ms"], 1234)
        self.assertGreater(note["turn_timing"]["render_ms"], 0)
        self.assertGreaterEqual(note["turn_timing"]["plan_ms"], 0)

    async def test_prefetched_candidates_restore_only_selected_original_and_check_scope(self):
        from unittest.mock import AsyncMock

        from src.plugins.llm_chat import commands, memory
        from src.plugins.llm_chat.conversation import TurnSuperseded
        from src.plugins.llm_chat.reply_policy import ReplyPolicy

        await self.db.execute(
            "INSERT INTO messages_detail(id,session_id,role,sender_id,content,timestamp) "
            "VALUES(10,'group_7','user',101,'周末去露营','2026-09-02T11:00:00')"
        )
        await self.db.commit()
        manager = models.ModelManager()
        with (
            patch.object(agent_runner, "_runtime_path", self.manager._db_path),
            patch.object(memory, "memory_manager", self.manager),
            patch.object(commands, "memory_manager", self.manager),
            patch.object(manager, "_chat_impl", AsyncMock(side_effect=[
                models.ChatResponse("调侃露营 [h:0:messages:10]"), models.ChatResponse("帐篷都搭好了"),
            ])),
        ):
            text, refs = await commands._build_jrrp_memory_context(101, 7)
            result = await manager.run_turn([
                models.Message("user", text, is_reference=True, memory_refs=refs),
                models.Message("user", "今日人品", sender_id=101),
            ], session_id="group_7", reply_policy=ReplyPolicy(scene="jrrp"))
            run = result.agent_run
            self.assertEqual(len(run.injected_memories), 2)
            self.assertEqual(list(run.evidence), ["h:0:messages:10"])
            self.assertEqual(run.final_answer["evidence_ids"], [])
            await run.deliver(str(result), AsyncMock(return_value={"message_id": 99}))
            followup = self.runner()
            await restore_context(followup)
            note = await expand_context(followup, run.id)
            self.assertEqual([row["excerpt"] for row in note["sources"]], ["周末去露营"])
            await self.db.execute("UPDATE messages_detail SET content='已改口' WHERE id=10")
            await self.db.commit()
            with self.assertRaises(TurnSuperseded):
                await run.validate_scope()

    async def test_jrrp_delivery_and_basis_are_restored_for_followup(self):
        from types import SimpleNamespace
        from unittest.mock import AsyncMock

        from src.plugins.llm_chat import commands, followups
        class GroupEvent(SimpleNamespace):
            pass
        event = GroupEvent(message_id=77, user_id=101, group_id=7, sender=SimpleNamespace(card='', nickname='甲'))
        async def generate(messages, **kwargs):
            run = agent_runner.AgentRunner(kwargs['session_id'])
            await run.start(messages)
            run.planning_result = '用本人旧评价“模型凑合用”作玩笑，与49分没有因果关系'
            await run.finish('complete')
            result = models.ChatResponse('49，跟那个模型一样凑合用', model_spec='test:actual-fallback')
            result.agent_run = run
            return result
        with (
            patch.object(agent_runner, '_runtime_path', self.manager._db_path),
            patch.object(commands, 'GroupMessageEvent', GroupEvent),
            patch.object(commands, 'daily_luck_score', return_value=49),
            patch.object(commands, '_build_jrrp_memory_context', AsyncMock(return_value=('旧记忆：本人说模型凑合用', []))),
            patch.object(commands, '_record_command_interaction', AsyncMock()) as record,
            patch('src.plugins.llm_chat.model_identity.update_group_card_for_response', AsyncMock()) as card,
            patch.object(commands.model_manager, 'run_turn', side_effect=generate),
            patch.object(commands.jrrp_cmd, 'send', AsyncMock(return_value={'message_id': 99})) as send,
        ):
            bot = SimpleNamespace(self_id='42')
            await commands.handle_jrrp(event, bot)
            message = send.await_args.args[0]
            self.assertEqual(message[0].type, 'reply')
            self.assertEqual(str(message[0].data['id']), '77')
            self.assertTrue(all(segment.is_text() for segment in message[1:]))
            self.assertEqual(message.extract_plain_text().strip(), '49，跟那个模型一样凑合用')
            self.assertEqual(card.await_args.args[2].model_spec, 'test:actual-fallback')
            self.assertIs(card.await_args.args[0], bot)
            self.assertEqual(record.await_args.kwargs['model_spec'], 'test:actual-fallback')
        try:
            self.assertIsNotNone(followups.quoted_anchor(7, 99))
            next_run = self.runner()
            await restore_context(next_run)
            note = await expand_context(next_run, next_run.context_run_ids[0])
            self.assertEqual(note['answer'], '49，跟那个模型一样凑合用')
            self.assertIn('本人旧评价', note['planning_result'])
            self.assertIn('与聊天内容无因果关系', note['planning_result'])
        finally:
            followups.windows.pop(7, None)

    async def test_jrrp_omits_journal_and_unrelated_turn_without_erasing_either(self):
        from src.plugins.llm_chat import memory
        from src.plugins.llm_chat.reply_policy import ReplyPolicy

        await self.save()
        from datetime import datetime
        await self.db.execute(
            "INSERT INTO persona_reflections VALUES(?,?,?,?)",
            (config.persona_file, datetime.now().isoformat(), "旧车站里全是水", '{"format":"dream"}'),
        )
        await self.db.commit()
        manager = models.ModelManager()
        for scene in ("jrrp", "chat"):
            with (
                self.subTest(scene=scene),
                patch.object(config, "enable_reflections", True),
                patch.object(agent_runner, "_runtime_path", self.manager._db_path),
                patch.object(memory, "memory_manager", self.manager),
                patch.object(manager, "_chat_impl", return_value=models.ChatResponse("好的")) as call,
            ):
                await manager.run_turn([models.Message("user", "今天呢", sender_id=101)],
                                       session_id="group_7", reply_policy=ReplyPolicy(scene=scene))
                self.assertEqual([c.kwargs["role"] for c in call.await_args_list], ["planner", "chat"])
                planner, chat = ["".join(m.content for m in c.args[0]) for c in call.await_args_list]
                self.assertEqual("R姐是谁" in planner, scene == "chat")
                for stage in (planner, chat):
                    self.assertEqual("旧车站" in stage, scene == "chat")
                    self.assertEqual("自己做过的梦" in stage, scene == "chat")

    async def test_restore_only_claims_confirmed_delivery(self):
        await self.save()
        r = self.runner()
        await restore_context(r)
        note = await expand_context(r, r.context_run_ids[0])
        self.assertEqual(note["answer"], "")
        self.assertIn("直接称呼", note["planning_result"])
        state = {"final_answer": {"answer": "没发出去的全文"}, "actions": {
            "a": {"status": "sent", "text": "实际发出的短回复"},
            "b": {"status": "unknown", "text": "发送结果未知"},
        }}
        self.assertEqual(agent_runner.confirmed_reply(state), "实际发出的短回复")
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        MemoryManager._instance = None
        self.manager = MemoryManager()
        self.manager._db_path = Path(self.tmp.name) / "history.db"
        self.manager._closing = True
        self.db = await self.manager._get_db()
        await self.db.execute(
            "INSERT INTO messages_detail(session_id,role,name,sender_id,content,timestamp) VALUES(?,?,?,?,?,?)",
            ("group_7", "user", "甲", 101, "@RiverFox(QQ:20202) R姐下楼吃饭", "2026-09-01T10:00:00"),
        )
        await self.db.commit()
        found = await HistorySearch(self.manager._db_path).read("group_7", ids=["h:0:messages:1"])
        self.item = found["items"][0]

    async def test_legacy_quote_candidates_never_become_journal_entries(self):
        from unittest.mock import AsyncMock
        from src.plugins.llm_chat import memory

        with patch.object(config, "summary_threshold", 2), patch.object(config, "max_history_messages", 1), patch.object(
            memory.model_manager, "chat", AsyncMock(return_value='{"summary":"起站名","memory_candidates":[],"self_candidates":[1,2]}')
        ) as call, patch.object(config, "enable_reflections", True):
            await self.manager.add_message(101, "assistant", "我选空站", 7, model_spec="test:a")
            await self.manager.add_message(202, "user", "我更喜欢末铃", 7, sender_id=202)
            await self.manager.add_message(202, "assistant", "我改投末铃", 7, model_spec="test:b")
            await self.manager._compress_history("group_7")
            self.assertNotIn("self_candidates", call.await_args.args[0][0].content)
            self.assertFalse(await self.manager.self_context("group_7"))
            async with self.db.execute("SELECT count(*) FROM messages_detail WHERE self_quote IS NOT NULL") as cur:
                self.assertEqual((await cur.fetchone())[0], 0)

    async def test_mute_experience_is_group_local_and_reaches_both_planners_and_chat_once(self):
        from unittest.mock import AsyncMock

        from src import onebot_accounts
        from src.group_speech import GroupSpeech
        from src.plugins.llm_chat import memory, planner

        now = int(time.time())
        state = GroupSpeech(since=now - 3601, until=now - 1, operator=123)
        note = state.context(now)
        self.assertIn("到期", note)
        with (
            patch.object(onebot_accounts.accounts, "group_speech",
                         side_effect=lambda gid: state if gid == 7 else GroupSpeech()),
            patch.object(memory, "memory_manager", self.manager),
            patch.object(planner, "memory_manager", self.manager),
            patch.object(planner, "_resolve_planner_context", AsyncMock(return_value="")),
        ):
            self.assertFalse(await self.manager.self_context("group_8"))
            self.assertFalse(await self.manager.self_context("private_7"))
            with patch.object(planner.model_manager, "chat", return_value='{"action":"silent"}') as decide:
                for mode in ("passive", "proactive"):
                    await planner.plan_chat_action(session_id="group_7", group_id=7, current_message="刚才呢", mode=mode)
                    self.assertEqual(decide.await_args.args[0][0].content.count(note), 1)

            manager = models.ModelManager()
            with patch.object(agent_runner, "_runtime_path", None), patch.object(
                manager, "_chat_impl", return_value=models.ChatResponse("刚解禁")
            ) as call:
                await manager.run_turn([models.Message("user", "刚才呢")], session_id="group_7")
                self.assertEqual([c.kwargs["role"] for c in call.await_args_list], ["planner", "chat"])
                for c in call.await_args_list:
                    self.assertEqual(sum(m.content.count(note) for m in c.args[0] if m.is_reference), 1)

    async def test_self_context_reaches_each_writer_once_including_media_intro(self):
        from datetime import datetime, timedelta

        from src.plugins.llm_chat import memory, self_choices
        from src.plugins.llm_chat.reply_policy import ReplyPolicy, SocialReply

        manager = models.ModelManager()
        direction = "我想试试给涂鸦配音"
        self.enterContext(patch.object(config, "enable_reflections", True))
        source = await self.manager.add_message(
            0, "assistant", "这张图我都能听到声音了", 7, model_spec="test:a",
            interaction={"kind": "reply", "origin": "idle", "message_ids": [36]},
        )
        now = datetime.fromisoformat(source.timestamp) + timedelta(seconds=1)
        choice = {"action": "choose", "source": 1, "direction": direction,
                  "trial": "试着配个音效", "reason": "我看画的时候已经在想象声音了"}
        with patch.object(self_choices.model_manager, "chat", return_value=json.dumps(choice)):
            await self_choices.reconsider(self.manager._db_path, now=now)

        async def respond(batch, *, role, **kwargs):
            run = agent_runner.current_run.get()
            if role == "planner" and run.render_media_intro:
                await run.render_media_intro()
                run.media_delivered = True
            return models.ChatResponse("听这个")

        for policy, roles in (
            (ReplyPolicy(), ["planner", "chat"]),
            (ReplyPolicy(social_reply=SocialReply("接梗", None)), ["chat"]),
            (ReplyPolicy(text_before_media=True, text_only=False), ["planner", "chat"]),
            (ReplyPolicy(scene="jrrp"), ["planner", "chat"]),
        ):
            with (
                self.subTest(policy=policy),
                patch.object(agent_runner, "_runtime_path", self.manager._db_path),
                patch.object(memory, "memory_manager", self.manager),
                patch.object(self.manager, "self_context", wraps=self.manager.self_context) as own,
                patch.object(manager, "_chat_impl", side_effect=respond) as call,
            ):
                await manager.run_turn([models.Message("user", "这个呢")], session_id="group_7", reply_policy=policy)
                own.assert_awaited_once()
                self.assertEqual([c.kwargs["role"] for c in call.await_args_list], roles)
                if policy.text_before_media:
                    self.assertTrue(call.await_args.kwargs["caller"].endswith(":intro"))
                for stage in call.await_args_list:
                    if policy.scene == "jrrp":
                        self.assertNotIn(direction, "".join(m.content for m in stage.args[0]))
                        continue
                    refs = [m.content for m in stage.args[0] if m.is_reference and m.context_section == "self"]
                    self.assertEqual(len(refs), 1)
                    self.assertIn(direction, refs[0])
                    users = [m for m in stage.args[0] if m.role == "user"]
                    self.assertIn("这个呢", users[-1].content)

    async def test_only_confirmed_dream_reaches_current_persona_and_group(self):
        from src.plugins.llm_chat import briefing
        card = {"topics": ["夜车"], "portrait_status": "generated", "dream_motif": "站牌长出翅膀"}
        with patch.object(briefing, "memory_manager", self.manager):
            await briefing.record_briefing_memory(7, card, sent_as="image_unconfirmed")
            self.assertFalse(await self.manager.self_context("group_7"))
            await briefing.record_briefing_memory(7, card, sent_as="image")
        self.assertIn("站牌长出翅膀", await self.manager.self_context("group_7"))
        self.assertFalse(await self.manager.self_context("group_8"))
        with patch.object(config, "persona_file", "another.toml"):
            self.assertFalse(await self.manager.self_context("group_7"))

    async def asyncTearDown(self):
        await self.manager.close()
        MemoryManager._instance = None
        self.tmp.cleanup()

    async def test_reply_model_survives_reload_and_history_retrieval(self):
        from src.plugins.llm_chat.context_builder import _format_history_message
        with patch.object(self.manager, '_schedule_summary'):
            msg = await self.manager.add_message(0, 'assistant', '这是回答', 7, model_spec='test:actual-fallback')
        self.manager._cache.pop('group_7', None)
        await self.manager._load_session('group_7')
        loaded = self.manager._cache['group_7'][-1]
        self.assertEqual(loaded.model_spec, 'test:actual-fallback')
        self.assertIn('test:actual-fallback', _format_history_message(loaded).content)
        found = await HistorySearch(self.manager._db_path).read('group_7', ids=[f'h:0:messages:{msg.source_id}'])
        self.assertEqual(found['items'][0]['model_spec'], 'test:actual-fallback')
        old = _format_history_message(models.Message('assistant', '旧回答'))
        self.assertIn('未记录', old.content)

    async def save(self, rid="previous", uid=101, sid="group_7", age=0, generation=0, item=None):
        state = {
            "requester_id": uid, "user_question": "R姐是谁", "planning_result": "直接称呼支持身份，外号由来未知",
            "final_answer": {"answer": "是RiverFox。"},
            "evidence": {"h:0:messages:1": item or self.item},
            "identity_verdict": {"status": "verified", "person_id": "20202", "evidence_ids": ["h:0:messages:1"]},
            "actions": {"old": {"status": "sent"}}, "cache": {"old": "stale"},
        }
        await self.db.execute("INSERT INTO agent_runs VALUES(?,?,?,?,?,?)", (
            rid, sid, generation, "complete", json.dumps(state), time.time() - age,
        ))
        await self.db.commit()

    def runner(self):
        r = agent_runner.AgentRunner("group_7")
        r.memory_path = self.manager._db_path
        r.memory_generation = 0
        r.requester_id = 101
        return r

    async def test_long_background_can_be_reopened_only_in_its_session(self):
        from src.plugins.llm_chat.model_turn import _planning_background
        text = "介绍" * 400 + "中间的重要补充" + "附录" * 450
        msg = await self.manager.add_message(0, "assistant", text, 7)
        timeline = _planning_background([msg], generation=0)
        source = f"h:0:messages:{msg.source_id}"
        self.assertIn(source, timeline.content)
        self.assertNotIn("中间的重要补充", timeline.content)
        history = HistorySearch(self.manager._db_path)
        self.assertEqual((await history.read("group_7", ids=[source]))["items"][0]["excerpt"], text)
        self.assertFalse((await history.read("group_8", ids=[source]))["items"])

    async def test_static_evidence_is_revalidated_and_removed_after_file_changes(self):
        from src.plugins.llm_chat.knowledge import KnowledgeStore
        root = Path(self.tmp.name) / "knowledge"
        root.mkdir()
        path = root / "project.md"
        path.write_text("# 项目信息\n静态来源", encoding="utf-8")
        store = KnowledgeStore(root)
        doc = store.search()["items"][0]["document_id"]
        item = store.read(doc)["items"][0]
        state = {"requester_id": 101, "evidence": {item["id"]: item}, "actions": {}}
        await self.db.execute("INSERT INTO agent_runs VALUES(?,?,?,?,?,?)", (
            "static-previous", "group_7", 0, "complete", json.dumps(state), time.time(),
        ))
        await self.db.commit()
        with patch.object(config, "knowledge_dir", str(root)):
            run = self.runner()
            await restore_context(run)
            self.assertFalse(run.evidence)
            self.assertIn("项目信息", run.working_context)
            self.assertNotIn("静态来源", run.working_context)
            note = await expand_context(run, "static-previous")
            self.assertEqual(note["sources"][0]["document_id"], doc)
            self.assertIn(item["id"], run.evidence)
            self.assertEqual(run.evidence[item["id"]]["provenance"], "static_knowledge")
            path.write_text("# 已更新\n新版本资料", encoding="utf-8")
            run = self.runner()
            await restore_context(run)
            note = await expand_context(run, "static-previous")
            self.assertFalse(note["sources"])
            self.assertNotIn(item["id"], run.evidence)

    async def test_source_context_prioritizes_reads_and_preserves_location_under_budget(self):
        item = {"id": "k:z:version:80", "document_id": "k:z:version", "title": "demo.py",
                "kind": "knowledge", "path": "src/demo.py", "provenance": "project_source",
                "location": {"start": 80, "end": 2080, "line_start": 6, "line_end": 205},
                "excerpt": "value = 1\n" * 200, "read_state": "original", "truncated": True}
        evidence = {}
        for i in range(9):
            key = f"k:{i}:version:0"
            evidence[key] = {**item, "id": key, "document_id": key[:-2], "read_state": "search_snippet",
                             "excerpt": "hit", "location": {"start": 0, "end": 3}}
        evidence[item["id"]] = item
        state = {"requester_id": 101, "evidence": evidence, "actions": {}}
        await self.db.execute("INSERT INTO agent_runs VALUES(?,?,?,?,?,?)", (
            "source-run", "group_7", 0, "complete", json.dumps(state), time.time(),
        ))
        await self.db.commit()
        with patch("src.plugins.llm_chat.knowledge.refresh_evidence", side_effect=lambda old: old):
            run = self.runner()
            await restore_context(run)
            self.assertNotIn("value = 1", run.working_context)
            note = await expand_context(run, "source-run")
            first, second = note["sources"][:2]
            self.assertEqual(first["document_id"], item["document_id"])
            self.assertEqual(first["path"], item["path"])
            self.assertEqual(first["location"], {"start": 80, "end": 980, "line_start": 6, "line_end": 95})
            self.assertEqual(first["excerpt"], item["excerpt"][:900])
            self.assertTrue(first["truncated"])
            self.assertEqual(second["read_state"], "search_snippet")
            self.assertEqual(run.evidence[item["id"]]["location"], item["location"])
            with patch.object(config, "agent_context_carry_chars", 420):
                run = self.runner()
                await restore_context(run)
                note = await expand_context(run, "source-run")
                locator, = note["sources"]
                self.assertEqual(locator["offset"], 80)
                self.assertEqual(locator["document_id"], item["document_id"])
                self.assertNotIn("excerpt", locator)
                self.assertNotIn(item["id"], run.evidence)

    async def test_plain_followup_restores_checked_evidence_without_replaying_actions(self):
        await self.save()
        with patch.object(agent_runner, "_runtime_path", self.manager._db_path):
            r = agent_runner.AgentRunner("group_7")
        await r.start([models.Message("user", "原因是什么", sender_id=101)])
        try:
            self.assertEqual(r.context_run_ids, ["previous"])
            self.assertFalse(r.evidence)
            self.assertIn("R姐是谁", r.working_context)
            self.assertIn("inspect_memory", r.working_context)
            self.assertNotIn("外号由来未知", r.working_context)
            from src.plugins.llm_chat import tools
            token = agent_runner.current_run.set(r)
            try:
                payload = json.loads(await tools.inspect_memory())
            finally:
                agent_runner.current_run.reset(token)
            self.assertNotIn("retrieved_evidence", payload)
            self.assertIn("外号由来未知", payload["research"]["planning_result"])
            self.assertIn("h:0:messages:1", r.evidence)
            self.assertEqual(r.evidence["h:0:messages:1"]["read_state"], "original")
            self.assertFalse(r.actions)
            self.assertFalse(r.cache)
            self.assertEqual(r.tool_calls, 0)
            self.assertIsNone(r.identity_verdict)  # Explanation must not be locked to a bare name.
        finally:
            await r.finish("complete")

    async def test_other_user_group_expired_and_reset_generation_are_not_loaded(self):
        await self.save("other-user", uid=202)
        await self.save("other-group", sid="group_8")
        await self.save("expired", age=3600)
        await self.save("reset", generation=1)
        r = self.runner()
        await restore_context(r)
        self.assertFalse(r.working_context)
        self.assertFalse(r.evidence)

    async def test_group_followup_can_restore_another_members_delivered_reply_and_errors(self):
        await self.save("other-user", uid=202)
        row = await (await self.db.execute("SELECT state_json FROM agent_runs WHERE id='other-user'")).fetchone()
        state = json.loads(row[0])
        state["actions"] = {"reply": {"status": "sent", "text": "图片发送失败"}}
        state["api_errors"] = [{"operation": "image", "code": "invalid_size", "message": "图片尺寸超限"}]
        await self.db.execute("UPDATE agent_runs SET state_json=? WHERE id='other-user'", (json.dumps(state),))
        await self.db.commit()
        r = self.runner()
        await restore_context(r)
        self.assertNotIn("图片尺寸超限", r.working_context)
        note = await expand_context(r, "other-user")
        self.assertEqual(note["answer"], "图片发送失败")
        self.assertEqual(note["api_errors"][0]["code"], "invalid_size")
        self.assertFalse(r.actions)

    async def test_correction_recovers_quoted_request_beyond_recent_context_limit(self):
        from types import SimpleNamespace
        from unittest.mock import AsyncMock

        from src.plugins.llm_chat.model_turn import run_stages
        from src.plugins.llm_chat.qq_addressing import MessageTarget, QQAddressing
        from src.plugins.llm_chat.reply_policy import ReplyPolicy

        question = "抽一个给他"
        correction = "我是说从角色池抽"
        recent = [(f"recent-{index}", index + 2, 200 + index, "另一个话题", "group_7", 0, "sent")
                  for index in range(51)]
        for rid, age, qq_message, original, sid, generation, action_status in (
            *recent,
            ("quoted", 90, 101, question, "group_7", 0, "sent"),
            ("other-group", 1, 101, "外群话题", "group_8", 0, "sent"),
            ("other-generation", 1, 101, "已重置话题", "group_7", 1, "sent"),
            ("unconfirmed", 1, 101, "未确认投递", "group_7", 0, "unknown"),
        ):
            state = {"requester_id": 202, "user_question": original, "actions": {
                "reply": {"status": action_status, "text": "抽到了", "receipt": {"message_id": qq_message}},
            }}
            await self.db.execute("INSERT INTO agent_runs VALUES(?,?,?,?,?,?)",
                                  (rid, sid, generation, "complete", json.dumps(state), time.time() - age))
        await self.db.commit()
        run = self.runner()
        run.reply_policy = ReplyPolicy(addressing=QQAddressing(
            candidates=(MessageTarget(301, 101, correction, origin="current", quoted_message_id=101),),
        ))
        await restore_context(run)
        notes = json.loads(run.working_context.split("\n", 1)[1])
        self.assertEqual([n["run_id"] for n in notes], ["quoted"])
        self.assertEqual(notes[0]["question"], question)
        self.assertTrue(notes[0]["quoted_by_current_request"])
        self.assertFalse(run.transcript)

        manager = SimpleNamespace(_chat_impl=AsyncMock(side_effect=[
            models.ChatResponse("用角色池抽取"), models.ChatResponse("抽到了林"),
        ]))
        token = agent_runner.current_run.set(run)
        try:
            await run_stages(manager, [models.Message("user", correction)], model=None, role="chat",
                             caller="test", session_id="group_7", allow_fallback=False,
                             required_tool=None, media_followup=False)
        finally:
            agent_runner.current_run.reset(token)
        planning, rendering = [call.args[0] for call in manager._chat_impl.await_args_list]
        self.assertIn(question, planning[-2].content)
        self.assertTrue(planning[-2].is_reference)
        self.assertEqual(planning[-1].content, "【本轮请求】\n" + correction)
        self.assertNotIn(question, "\n".join(m.content for m in rendering))

    async def test_thread_receipt_selects_exact_research_but_native_quote_wins(self):
        from src.plugins.llm_chat import followups
        from src.plugins.llm_chat.qq_addressing import MessageTarget, QQAddressing
        from src.plugins.llm_chat.reply_policy import ReplyPolicy

        for rid, mid, seconds in (("thread", 81, 10), ("quoted", 82, 5), ("nearby", 83, 1)):
            await self.save(rid, age=seconds)
            actions = {"reply": {"status": "sent", "text": rid, "receipt": {"message_id": mid}}}
            await self.db.execute("UPDATE agent_runs SET state_json=json_set(state_json, '$.actions',json(?)) "
                                  "WHERE id=?", (json.dumps(actions), rid))
        await self.db.commit()
        with patch.object(followups, "windows", {}):
            followups.answered(7, "thread", direct=True, message_ids=(81,))
            thread = followups.quoted_anchor(7, 81)
            self.assertIsNotNone(thread)
            for expected, mid in (("thread", None), ("quoted", 82)):
                run = self.runner()
                run.reply_policy = ReplyPolicy(followup_anchor=thread, addressing=QQAddressing(
                    candidates=(MessageTarget(100, 101, "依据呢", origin="current", quoted_message_id=mid),),
                ))
                await restore_context(run)
                notes = json.loads(run.working_context.split("\n", 1)[1])
                self.assertEqual(notes[0]["answer"], expected)
                self.assertEqual(notes[0]["identity"]["status"], "verified")
                self.assertIn("h:0:messages:1", run.evidence)
                self.assertEqual(sum("sources" in note for note in notes), 1)
                self.assertEqual(run.working_context.count("R姐下楼吃饭"), 1)

    async def test_index_does_not_copy_research_or_relabel_inherited_sources(self):
        await self.save(age=5)
        followup = self.runner()
        await restore_context(followup)
        await expand_context(followup, "previous")
        followup.user_question = "那就好"
        await followup.finish("complete")
        ordinary = self.runner()
        await restore_context(ordinary)
        self.assertFalse(ordinary.evidence)
        self.assertFalse(ordinary.sources)
        notes = {n["run_id"]: n for n in json.loads(ordinary.working_context.split("\n", 1)[1])}
        self.assertIn("sources_available", notes["previous"])
        self.assertNotIn("sources_available", notes[followup.id])
        self.assertNotIn("R姐下楼吃饭", ordinary.working_context)
        self.assertNotIn("外号由来未知", ordinary.working_context)
        self.assertLess(len(ordinary.working_context), 500)

    async def test_expand_rechecks_index_membership_expiry_reset_and_corrections(self):
        await self.save()
        await self.save("elsewhere", sid="group_8")
        run = self.runner()
        await restore_context(run)
        self.assertEqual(run.context_run_ids, ["previous"])
        self.assertIsNone(await expand_context(run, "elsewhere"))
        await self.save("not-indexed")
        self.assertIsNone(await expand_context(run, "not-indexed"))
        with patch.object(config, "agent_context_ttl_seconds", 0):
            self.assertIsNone(await expand_context(run, "previous"))
        for prefix in ("memory_generation:", "memory_correction:"):
            key = prefix + run.session_id
            await self.db.execute("INSERT OR REPLACE INTO kv_meta(key,value) VALUES(?, '1')", (key,))
            await self.db.commit()
            self.assertIsNone(await expand_context(run, "previous"))
            await self.db.execute("DELETE FROM kv_meta WHERE key=?", (key,))
            await self.db.commit()
        self.assertFalse(run.evidence)
        self.assertIsNotNone(await expand_context(run, "previous"))

    async def test_changed_or_deleted_evidence_does_not_preserve_verified_identity(self):
        await self.save()
        for sql in ("UPDATE messages_detail SET content='修改后的消息' WHERE id=1", "DELETE FROM messages_detail WHERE id=1"):
            await self.db.execute(sql)
            await self.db.commit()
            r = self.runner()
            await restore_context(r)
            note = await expand_context(r, "previous")
            self.assertFalse(r.evidence)
            self.assertIsNone(note["identity"])
            self.assertEqual(note["sources"], [])

    async def test_shared_message_id_is_checked_against_each_turns_version(self):
        ref = "h:0:messages:1"
        for stale_first in (False, True):
            with self.subTest(stale_first=stale_first):
                await self.db.execute("DELETE FROM agent_runs")
                await self.save("stale", age=0 if stale_first else 5, item={**self.item, "content_hash": "obsolete"})
                await self.save("current", age=5 if stale_first else 0)
                run = self.runner()
                await restore_context(run)
                notes = {rid: await expand_context(run, rid) for rid in run.context_run_ids}
                self.assertFalse(notes["stale"]["sources"])
                self.assertIsNone(notes["stale"]["identity"])
                self.assertEqual(notes["current"]["sources"][0]["id"], ref)
                self.assertEqual(notes["current"]["identity"]["status"], "verified")

    async def test_context_is_bounded_and_inherited_evidence_keeps_original_expiry(self):
        for i in range(5):
            await self.save(str(i), item={**self.item, "context_origin_at": time.time() - 3600})
        r = self.runner()
        with patch.object(config, "agent_context_carry_chars", 1800):
            await restore_context(r)
        self.assertLessEqual(len(r.context_run_ids), 3)
        for rid in r.context_run_ids:
            note = await expand_context(r, rid)
            self.assertFalse(note["sources"])
        self.assertFalse(r.evidence)
        payload = r.working_context.split("\n", 1)[1]
        self.assertLess(len(payload), 1850)

    async def test_reopen_fts_window_checks_each_original_and_never_impersonates_first_speaker(self):
        from src.plugins.llm_chat import memory, tools
        from src.plugins.llm_chat.memory_index import MemoryIndex
        from src.plugins.llm_chat.model_types import current_session_id

        sid = "group_7"
        self.enterContext(patch.object(memory, "memory_manager", self.manager))
        self.addCleanup(current_session_id.reset, current_session_id.set(sid))
        worker = MemoryIndex(self.manager._db_path)
        worker._bootstrap()
        rows = [(202, "Dove", "中午吃什么"), (303, "Finch", "我喜欢喝咖啡"), (404, "Wren", "下午见")]
        await self.db.executemany(
            "INSERT INTO messages_detail(session_id,role,sender_id,name,content,timestamp) VALUES ('group_7','user',?,?,?,?)",
            [(*row, f"2026-11-04T11:00:{i}0") for i, row in enumerate(rows)],
        )
        await self.db.commit()
        self.assertTrue(worker._project_one())
        expected = [f"h:0:messages:{i}" for i in (2, 3, 4)]

        async def search(**kwargs):
            run = self.runner()
            token = agent_runner.current_run.set(run)
            try:
                payload = json.dumps(dict(mode="keyword", sources=["messages"], **kwargs))
                raw = await run.execute("recall_history", payload, tools.execute_tool)
                self.assertNotIn("source_hashes", raw)
                await run.finish("complete", "已查")
                return run
            finally:
                agent_runner.current_run.reset(token)

        async def reopen(run):
            fresh = self.runner()
            await restore_context(fresh)
            note = await expand_context(fresh, run.id)
            return fresh, note

        for _, name, _ in rows:
            run = await search(query=name)
            window, = run.evidence
            self.assertTrue(window.startswith("i:"))
            fresh, note = await reopen(run)
            self.assertEqual([s["id"] for s in note["sources"]], expected)
            self.assertEqual([(s["sender_id"], s["name"], s["excerpt"]) for s in note["sources"]], rows)
            for i, item in enumerate(note["sources"]):
                self.assertEqual(item["event_time"], f"2026-11-04T11:00:{i}0")
                self.assertEqual(item["window_id"], window)
                self.assertEqual(item["relation"], "window_member")
                self.assertEqual(fresh.evidence[item["id"]]["id"], item["id"])
            self.assertNotIn(window, fresh.evidence)

        run = await search(query="咖啡")
        fresh, note = await reopen(run)
        self.assertEqual([s["id"] for s in note["sources"] if s["relation"] == "hit"], [expected[1]])
        self.assertEqual(len(note["sources"]), 3)
        with patch.object(config, "agent_context_carry_chars", 400):
            fresh, note = await reopen(run)
            self.assertTrue(note["sources_truncated"])
            self.assertEqual(set(fresh.evidence), {s["id"] for s in note["sources"]})
        filtered = await search(query="Finch", author_ids=["303"])
        fresh, note = await reopen(filtered)
        self.assertEqual(list(fresh.evidence), [expected[1]])
        original = await search(query="Finch")
        await self.db.execute("UPDATE messages_detail SET content='改过的偏好' WHERE id=3")
        await self.db.commit()
        fresh, note = await reopen(original)
        self.assertTrue(note["sources_truncated"])
        self.assertNotIn(expected[1], fresh.evidence)
        self.assertNotIn("咖啡", str(note))
        self.assertNotIn("改过的偏好", str(note))

    async def test_web_followup_keeps_source_id_but_does_not_claim_freshness(self):
        await self.save()
        row = await (await self.db.execute("SELECT state_json FROM agent_runs WHERE id='previous'")).fetchone()
        state = json.loads(row[0])
        state["evidence"] = {"w:old": {"excerpt": "上轮网页内容", "read_state": "original"}}
        state["sources"] = {"w:old": {"id": "w:old", "url": "https://example.org/article",
                                          "created_at": time.time(), "body": "不应整页装入上下文"}}
        state["identity_verdict"] = None
        await self.db.execute("UPDATE agent_runs SET state_json=? WHERE id='previous'", (json.dumps(state),))
        await self.db.commit()
        r = self.runner()
        await restore_context(r)
        self.assertFalse(r.evidence)
        note = await expand_context(r, "previous")
        self.assertEqual(r.evidence["w:old"]["read_state"], "original")
        self.assertNotIn("body", r.sources["w:old"])
        self.assertEqual(note["sources"][0]["freshness"], "previous_turn_not_refetched")
        self.assertEqual(note["sources"][0]["retrieved_at"], state["sources"]["w:old"]["created_at"])
        await r.finish("complete", "https://example.org/article.pdf")
        self.assertFalse(r.final_answer["evidence_ids"])
        await r.finish("complete", "https://example.org/article")
        self.assertEqual(r.final_answer["evidence_ids"], ["w:old"])
        self.assertFalse(r.final_answer["read_evidence_ids"])
        r.sources["w:old"]["created_at"] -= config.agent_context_ttl_seconds + 1
        await r.finish("complete", "https://example.org/article")
        self.assertFalse(r.final_answer["evidence_ids"])

    async def test_followup_preserves_title_only_leads_without_promoting_them_to_read_evidence(self):
        from src.plugins.llm_chat.web_search import register_url

        run = self.runner()
        url = "https://www.xiaohongshu.com/explore/a"
        ref = register_url(run, url, query="旅行")
        run.evidence[ref] = {"id": ref, "kind": "web", "read_state": "search_snippet",
                             "title": "路线", "excerpt": "仅标题", "provenance": "xhs", "expand": "note"}
        await run.finish("complete", url)
        self.assertFalse(run.final_answer["evidence_ids"])
        fresh = self.runner()
        await restore_context(fresh)
        note = await expand_context(fresh, run.id)
        source, = note["sources"]
        self.assertEqual(source["read_state"], "search_snippet")
        self.assertEqual(source["freshness"], "previous_turn_not_refetched")
        self.assertNotIn("expand", fresh.evidence[ref])
        await fresh.finish("complete", f"{url} {ref}")
        self.assertFalse(fresh.final_answer["evidence_ids"])
        self.assertFalse(fresh.final_answer["read_evidence_ids"])

    async def test_group_notice_index_opens_the_observed_snapshot(self):
        from unittest.mock import AsyncMock
        from src.plugins.llm_chat import qq_group, tools

        bot = AsyncMock()
        bot.call_api.return_value = [{"notice_id": "5", "message": {"text": "周四截止"}, "publish_time": 1}]
        notices = await qq_group.group_notices(bot, 7, 0, 5)
        run = self.runner()
        await run.execute("get_group_facts", '{"scope":"notices"}', AsyncMock(return_value=json.dumps(notices)))
        await run.finish("complete", "周四")
        fresh = self.runner()
        self.addCleanup(agent_runner.current_run.reset, agent_runner.current_run.set(fresh))
        await restore_context(fresh)
        self.assertIn("group_notice", fresh.working_context)
        detail = json.loads(await tools.inspect_memory(run_id=run.id))["research"]
        self.assertEqual(detail["sources"], [{**notices["items"][0], "freshness": "previous_turn_not_refetched"}])
        bot.call_api.assert_awaited_once()

    async def test_reopen_last_read_page_and_continue_from_visible_boundary(self):
        from src.plugins.llm_chat import memory, tools
        from src.plugins.llm_chat.model_types import current_session_id

        self.enterContext(patch.object(memory, "memory_manager", self.manager))
        self.addCleanup(current_session_id.reset, current_session_id.set("group_7"))
        text = "原约周日" + "甲" * 11996 + "最后改周五" + "乙" * 895 + "记得带伞"
        msg = await self.manager.add_message(101, "user", text, 7)
        ref = f"h:0:messages:{msg.source_id}"
        run = self.runner()
        self.addCleanup(agent_runner.current_run.reset, agent_runner.current_run.set(run))
        args = {"ids": [ref]}
        page = json.loads(await run.execute("read_history", json.dumps(args), tools.execute_tool))
        args["cursor"] = page["next_cursor"]
        await run.execute("read_history", json.dumps(args), tools.execute_tool)
        await run.finish("complete", "周五 " + ref)
        fresh = self.runner()
        await restore_context(fresh)
        note = await expand_context(fresh, run.id)
        source, = note["sources"]
        self.assertTrue(source["excerpt"].startswith("最后改周五"))
        self.assertEqual(source["location"], {"start": 12000, "end": 12900})
        self.assertEqual(fresh.evidence[ref]["location"], source["location"])
        self.assertTrue(source["truncated"])
        more = json.loads(await tools.read_history(ids=[ref], cursor=source["next_cursor"]))
        self.assertEqual(more["items"][0]["excerpt"], "记得带伞")
        await self.db.execute("UPDATE messages_detail SET content=? WHERE id=?", ("改" + text[1:], msg.source_id))
        await self.db.commit()
        after = self.runner()
        await restore_context(after)
        self.assertFalse((await expand_context(after, run.id))["sources"])

    async def test_inspect_prioritizes_the_one_cited_result_across_ten_answers(self):
        from src.plugins.llm_chat import tools
        from src.plugins.llm_chat.web_search import register_url

        run = self.runner()
        for i in range(10):
            ref = register_url(run, f"https://www.zhihu.com/question/1/answer/{i}")
            run.evidence[ref] = {"id": ref, "provenance": "zhihu", "read_state": "community_summary",
                                 "excerpt": "观点" + str(i) + "证" * 500}
        cited = max(run.evidence)
        url = run.sources[cited]["url"]
        await run.finish("complete", url)
        fresh = self.runner()
        self.addCleanup(agent_runner.current_run.reset, agent_runner.current_run.set(fresh))
        await restore_context(fresh)
        payload = json.loads(await tools.inspect_memory(run_id=run.id))
        self.assertEqual(payload["cited_evidence_ids"], [cited])
        self.assertEqual(payload["research"]["sources"][0]["url"], url)
        self.assertTrue(payload["research"]["sources_truncated"])
        self.assertEqual(len(payload["research"]["sources"]), 8)
        with patch.object(config, "agent_context_carry_chars", 540):
            compact = await expand_context(fresh, run.id)
            self.assertEqual(compact["sources"][0]["url"], url)
            self.assertEqual(compact["sources"][0]["provenance"], "zhihu")
            self.assertEqual(compact["sources"][0]["read_state"], "community_summary")
            self.assertTrue(compact["sources"][0]["truncated"])

    async def test_mixed_search_preserves_citations_and_distinct_sources_within_limits(self):
        from src.plugins.llm_chat.web_search import register_url

        run = self.runner()
        for i in range(9):
            ref = register_url(run, f"https://example.org/{i}")
            run.evidence[f"w:answer:{i}"] = {
                "kind": "web", "read_state": "native_search", "query": f"公告{i}",
                "excerpt": f"第{i}条公告", "source_ids": [ref],
            }
        cited = run.sources[ref]["url"]
        for platform, state in (("zhihu", "community_summary"), ("xhs", "original")):
            key = register_url(run, f"https://example.org/{platform}", query="实际体验")
            run.evidence[key] = {"kind": "web", "read_state": state, "provenance": platform,
                                 "excerpt": f"{platform}的社区内容"}
        await run.finish("complete", cited)
        fresh = self.runner()
        await restore_context(fresh)
        note = await expand_context(fresh, run.id)
        self.assertEqual(len(note["sources"]), 8)
        self.assertTrue(note["sources_truncated"])
        self.assertEqual(note["sources"][0]["id"], "w:answer:8")
        self.assertEqual({s["provenance"] for s in note["sources"]}, {"native_search_answer", "zhihu", "xhs"})
        index, = json.loads(fresh.working_context.split("\n", 1)[1])
        self.assertCountEqual(index["sources_available"], ["web", "xhs", "zhihu"])
        self.assertCountEqual(index["searched"], ["公告0", "zhihu:实际体验", "xhs:实际体验"])
        self.assertNotIn("社区内容", fresh.working_context)

    async def test_index_skips_expired_and_inherited_community_sources(self):
        from src.plugins.llm_chat.web_search import register_url

        run = self.runner()
        for i in range(3):
            ref = register_url(run, f"https://example.org/{i}", query="车展现场")
            run.evidence[ref] = {"kind": "web", "provenance": "xhs", "read_state": "search_snippet",
                                 "excerpt": "仅标题，正文未读取"}
        await run.finish("complete", "")
        first = self.runner()
        await restore_context(first)
        self.assertEqual(first.working_context.count("xhs:车展现场"), 1)
        for source in run.sources.values():
            source["created_at"] -= config.agent_context_ttl_seconds + 1
        inherited = register_url(run, "https://example.org/other", query="车展点评")
        run.evidence[inherited] = {"kind": "web", "provenance": "zhihu", "read_state": "recovered_lead",
                                   "context_origin_at": time.time()}
        await run.checkpoint()
        fresh = self.runner()
        await restore_context(fresh)
        self.assertNotIn("车展", fresh.working_context)
        self.assertNotIn("sources_available", fresh.working_context)

    async def test_community_detail_survives_but_note_token_never_leaves_the_run(self):
        import os

        from src.plugins.llm_chat import community_xhs, tools

        run = self.runner()
        self.addCleanup(agent_runner.current_run.reset, agent_runner.current_run.set(run))
        item = {"title": "旅行清单", "url": "https://www.xiaohongshu.com/explore/abc", "author": "舟"}
        handle = {"feed_id": "abc", "xsec_token": "secret-handle"}
        with (
            patch.dict(os.environ, XHS_MCP_URL="http://xhs:18060"),
            patch.object(community_xhs, "search", return_value=[{**item, "excerpt": "仅标题", "_ref": handle}]),
            patch.object(community_xhs, "read", return_value=[{**item, "excerpt": "带两把伞"}]) as read,
        ):
            search = await run.execute("search_community", '{"platform":"xhs","query":"旅行"}', tools.execute_tool)
            sid = json.loads(search)["items"][0]["id"]
            args = json.dumps({"source_id": sid, "include_comments": True})
            details = await run.execute("read_community", args, tools.execute_tool)
            run.transcript = [{"role": "tool", "content": s} for s in (search, details)]
            await run.finish("complete", item["url"])
            self.assertEqual(run.final_answer["evidence_ids"], [sid])
            row = await (await self.db.execute("SELECT state_json FROM agent_runs WHERE id=?", (run.id,))).fetchone()
            self.assertNotIn("secret-handle", row[0])
            fresh = self.runner()
            self.addCleanup(agent_runner.current_run.reset, agent_runner.current_run.set(fresh))
            await restore_context(fresh)
            note = await expand_context(fresh, run.id)
            self.assertEqual(note["sources"][0]["excerpt"], "带两把伞")
            self.assertEqual(note["sources"][0]["author"], "舟")
            self.assertNotIn("expand", note["sources"][0])
            await fresh.finish("complete", item["url"])
            self.assertEqual(fresh.final_answer["evidence_ids"], [sid])
            self.assertFalse(fresh.final_answer["read_evidence_ids"])
            denied = await fresh.execute("read_community", args, tools.execute_tool)
            self.assertEqual(json.loads(denied)["status"], "invalid_arguments")
            read.assert_awaited_once_with("http://xhs:18060", handle, True)

    async def test_long_note_retains_sampled_comments_and_search_but_not_the_handle(self):
        import os
        from src.plugins.llm_chat import community_xhs, tools

        run = self.runner()
        self.addCleanup(agent_runner.current_run.reset, agent_runner.current_run.set(run))
        search = {"feeds": [{"id": "one", "modelType": "note", "noteCard": {"title": "雨天出行"},
                             "xsecToken": "private-token"}]}
        detail = {"data": {"note": {"noteId": "one", "desc": "图" * 960},
                           "comments": {"list": [{"content": "蓝色雨衣"}]}}}
        with patch.dict(os.environ, XHS_MCP_URL="http://xhs"), patch.object(
            community_xhs, "_post", side_effect=[search, detail, detail]
        ):
            found = await run.execute("search_community", '{"platform":"xhs","query":"徒步装备"}', tools.execute_tool)
            key = json.loads(found)["items"][0]["id"]
            args = json.dumps({"source_id": key, "include_comments": True})
            self.assertIn("蓝色雨衣", await run.execute("read_community", args, tools.execute_tool))
            await run.execute("read_community", json.dumps({"source_id": key}), tools.execute_tool)
            await run.finish("complete", "雨衣")
            fresh = self.runner()
            self.addCleanup(agent_runner.current_run.reset, agent_runner.current_run.set(fresh))
            await restore_context(fresh)
            self.assertIn("xhs:徒步装备", fresh.working_context)
            note = await expand_context(fresh, run.id)
            source, = note["sources"]
            self.assertEqual(source["query"], "徒步装备")
            self.assertIn("蓝色雨衣", source["comments"][0])
            self.assertTrue(source["truncated"])
            self.assertEqual(source["read_state"], "original")
            self.assertNotIn("private-token", str((note, fresh.sources, fresh.evidence)))
            self.assertFalse(fresh.community_refs)
            denied = json.loads(await fresh.execute("read_community", args, tools.execute_tool))
            self.assertEqual(denied["error"]["code"], "community_source_not_expandable")

    async def test_previous_checkpoint_formats_reopen_url_anchored_summary_and_joined_comments(self):
        run = self.runner()
        run.sources = {ref: {"url": "https://example.org/" + ref, "created_at": time.time()}
                       for ref in ("w:a", "w:b", "w:note")}
        run.evidence = {
            "w:a": {"read_state": "native_search", "source_ids": ["w:a", "w:b"], "excerpt": "旧摘要"},
            "w:note": {"read_state": "original", "provenance": "xhs", "title": "旅行笔记",
                       "excerpt": "文" * 1000 + "\n评论（访客） 记得带伞"},
        }
        await run.finish("complete", "旧答复")
        fresh = self.runner()
        await restore_context(fresh)
        note = await expand_context(fresh, run.id)
        answer, post = note["sources"]
        self.assertEqual(answer["excerpt"], "旧摘要")
        self.assertEqual([s["id"] for s in answer["related_sources"]], ["w:a", "w:b"])
        self.assertTrue(post["truncated"])
        self.assertIn("记得带伞", post["comments"][0])
        self.assertEqual(post["query"], "旅行笔记")

    async def test_citation_matching_changes_only_tracking_and_requires_an_unambiguous_read_source(self):
        from src.plugins.llm_chat.web_search import register_url

        run = self.runner()
        base = "https://example.org/question/1/answer/2"
        url = base + "?lang=zh&utm_source=provider&page=2#price"
        display = base + "?lang=zh&page=2#price"
        key = register_url(run, url)
        run.evidence[key] = {"id": key, "kind": "web", "read_state": "original"}
        for answer in (url, f"〔1〕 {display}", f"[查阅]({display})", f"<{display}>", display + "。",
                       url.replace("provider", "chat")):
            with self.subTest(answer=answer):
                await run.finish("complete", answer)
                self.assertEqual(run.final_answer["evidence_ids"], [key])
                self.assertEqual(run.sources[key]["url"], url)
        for other in (display.replace("lang=zh", "lang=en"), display.replace("page=2", "page=20"),
                      display.replace("#price", ""), display + "s", display.replace("answer/2", "answer/3"),
                      display.replace("page=2", "page=2&utm_medium=x"), f"https://example.org/?id={key}"):
            with self.subTest(other=other):
                await run.finish("complete", other)
                self.assertFalse(run.final_answer["evidence_ids"])
        other_url = url.replace("provider", "other")
        other_key = register_url(run, other_url)
        run.evidence[other_key] = {"id": other_key, "kind": "web", "read_state": "original"}
        await run.finish("complete", display)
        self.assertFalse(run.final_answer["evidence_ids"])
        await run.finish("complete", other_url)
        self.assertEqual(run.final_answer["evidence_ids"], [other_key])
        await run.finish("complete", f"{key} {display}")
        self.assertEqual(run.final_answer["evidence_ids"], [key])
        run.evidence[other_key]["read_state"] = "search_snippet"
        await run.finish("complete", other_url)
        self.assertEqual(run.final_answer["evidence_ids"], [key])
        run.evidence[key]["read_state"] = "search_snippet"
        await run.finish("complete", other_url)
        self.assertFalse(run.final_answer["evidence_ids"])

    async def test_browsed_clean_url_does_not_mask_tracked_native_citation(self):
        from src.plugins.llm_chat.web_search import register_url
        run = self.runner()
        url = "https://example.org/news?page=2"
        browsed = register_url(run, url)
        cited = register_url(run, url + "&utm_source=provider")
        for ref in (browsed, cited):
            run.evidence[ref] = {"id": ref, "kind": "web", "read_state": "search_snippet"}
        run.evidence["w:summary"] = {"read_state": "native_search", "source_ids": [cited]}
        await run.finish("complete", url)
        self.assertEqual(run.final_answer["evidence_ids"], [cited])

    async def test_native_search_answer_and_all_citations_survive_followup(self):
        from unittest.mock import AsyncMock

        from src.plugins.llm_chat.web_search import register_url
        run = self.runner()
        first = register_url(run, "https://example.org/prices", title="Price table")
        second = register_url(run, "https://example.org/regions?utm_source=provider", title="Regions")
        answer = "输入每百万2美元；欧洲地区另外增加10%，这一条件来自第二个来源。"
        payload = {"status": "ok", "items": [
            {"id": first, "kind": "web", "excerpt": "Price table", "url": run.sources[first]["url"],
             "read_state": "search_snippet", "source_ids": [first]},
            {"id": second, "kind": "web", "excerpt": "Regions", "url": run.sources[second]["url"],
             "read_state": "search_snippet", "source_ids": [second]},
        ], "search_summary": {"content": answer, "query": "定价", "searched_at": "2026-10-21T00:00:00+08:00",
                              "related_source_ids": [first, second]}}
        response = await run.execute("search_web", '{"query":"定价"}', AsyncMock(return_value=json.dumps(payload)))
        answer_id = json.loads(response)["search_summary"]["id"]
        self.assertNotIn(answer_id, run.sources)
        await run.finish("complete", "输入2美元 https://example.org/regions")
        self.assertEqual(run.final_answer["evidence_ids"], [second])
        self.assertEqual(run.final_answer["read_evidence_ids"], [answer_id])
        fresh = self.runner()
        await restore_context(fresh)
        self.assertFalse(fresh.sources)
        self.assertNotIn(answer, fresh.working_context)
        self.assertIn('"searched":["定价"]', fresh.working_context)
        note = await expand_context(fresh, run.id)
        self.assertEqual(len(note["sources"]), 1)
        summary = next(source for source in note["sources"] if source["id"] == answer_id)
        self.assertEqual(summary["excerpt"], answer)
        self.assertEqual(summary["provenance"], "native_search_answer")
        self.assertEqual({source["id"] for source in summary["related_sources"]}, {first, second})
        self.assertEqual(fresh.evidence[answer_id]["read_state"], "native_search")
        self.assertEqual(summary["searched_at"], payload["search_summary"]["searched_at"])
        # An older source cannot be silently detached from a composite answer.
        run.sources[second]["created_at"] = time.time() - 3600
        await run.checkpoint()
        expired = self.runner()
        await restore_context(expired)
        self.assertNotIn('"searched"', expired.working_context)
        await expand_context(expired, run.id)
        self.assertNotIn(first, expired.evidence)
        self.assertNotIn(answer_id, expired.evidence)

    async def test_followup_prioritizes_native_answer_for_url_beyond_display_limit(self):
        from src.plugins.llm_chat import native_search, tools

        run = self.runner()
        self.addCleanup(agent_runner.current_run.reset, agent_runner.current_run.set(run))
        for i in range(9):
            payload = {"content": f"答案{i}", "sources": [
                {"url": f"https://example.org/{i}/{k}", "title": f"页{k}", "cited": k < 2} for k in range(3)
            ]}
            with patch.object(native_search, "native_search", return_value=payload):
                await run.execute("search_web", json.dumps({"query": str(i), "limit": 1}), tools.execute_tool)
        answer = max(k for k in run.evidence if k.startswith("w:answer:"))
        first, second = run.evidence[answer]["source_ids"]
        self.assertNotIn(second, run.evidence)
        url = run.sources[second]["url"]
        await run.finish("complete", url)
        self.assertEqual(run.final_answer["evidence_ids"], [second])
        fresh = self.runner()
        await restore_context(fresh)
        note = await expand_context(fresh, run.id)
        self.assertEqual(note["sources"][0]["id"], answer)
        self.assertEqual([s["id"] for s in note["sources"][0]["related_sources"]], [first, second])
        await fresh.finish("complete", url)
        self.assertEqual(fresh.final_answer["evidence_ids"], [second])
        self.assertFalse(fresh.final_answer["read_evidence_ids"])

    async def test_two_searches_share_url_without_overwriting_answers_or_citations(self):
        from unittest.mock import AsyncMock
        from src.plugins.llm_chat.web_search import register_url

        for order in (("cost", "weather"), ("weather", "cost")):
            run = self.runner()
            answers = {}
            for query in order:
                urls = ["https://example.org/" + suffix for suffix in ("shared", query)]
                refs = [register_url(run, url) for url in urls]
                payload = {"status": "ok", "items": [
                    {"id": key, "kind": "web", "url": url, "read_state": "search_snippet", "excerpt": "标题"}
                    for key, url in zip(refs, urls)
                ], "search_summary": {"query": query, "content": "答案-" + query + "文" * 3900 + "结尾-" + query,
                                      "related_source_ids": refs}}
                tool = AsyncMock(return_value=json.dumps(payload))
                response = await run.execute("search_web", json.dumps({"query": query}), tool)
                answers[query] = (json.loads(response)["search_summary"]["id"], refs)
            self.assertEqual(len(run.sources), 3)
            for query in order:
                await run.finish("complete", "见 https://example.org/" + query)
                self.assertEqual(run.final_answer["evidence_ids"], [answers[query][1][1]])
            fresh = self.runner()
            await restore_context(fresh)
            details = await expand_context(fresh, run.id)
            self.assertEqual(len(details["sources"]), 2)
            for source in details["sources"]:
                query = source["query"]
                self.assertTrue(source["truncated"])
                self.assertTrue(source["excerpt"].startswith("答案-" + query))
                self.assertTrue(source["excerpt"].endswith("结尾-" + query))
                self.assertEqual((source["id"], [s["id"] for s in source["related_sources"]]), answers[query])
                await fresh.finish("complete", "见 https://example.org/" + query)
                self.assertEqual(fresh.final_answer["evidence_ids"], [answers[query][1][1]])

    async def test_title_only_search_result_does_not_replace_saved_search_answer(self):
        from unittest.mock import AsyncMock
        run = self.runner()
        run.evidence["w:old"] = {"id": "w:old", "read_state": "native_search", "excerpt": "完整查证结果"}
        payload = {"status": "ok", "items": [{"id": "w:old", "read_state": "search_snippet", "excerpt": "标题"}]}
        await run.execute("search_web", '{"query":"补充"}', AsyncMock(return_value=json.dumps(payload)))
        self.assertEqual(run.evidence["w:old"]["excerpt"], "完整查证结果")
