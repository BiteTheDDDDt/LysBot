import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import nonebot

nonebot.init()

from src.plugins.llm_chat import history_sql, memory, tools
from src.plugins.llm_chat.agent_runner import AgentRunner, current_run
from src.plugins.llm_chat.model_types import current_session_id
from src.plugins.llm_chat.qq_addressing import MessageTarget, QQAddressing
from src.plugins.llm_chat.reply_policy import ReplyPolicy
from src.plugins.llm_chat.working_context import restore_context


class InteractionQueryTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        with patch.object(memory.MemoryManager, "_instance", None):
            manager = memory.MemoryManager()
        manager._closing = True
        self.addAsyncCleanup(manager.close)
        self.path = manager._db_path = Path(tmp.name) / "history.db"
        self.enterContext(patch.object(memory, "memory_manager", manager))
        self.addCleanup(current_session_id.reset, current_session_id.set("group_7"))
        db = await manager._get_db()
        self.silent = {
            "message_id": -11, "mentioned_user_ids": [42], "directed_to_bot": True,
            "quoted_message_id": 44, "quoted_user_id": 42, "mentioned_bot": True, "quoted_bot": True,
            "decision": {"action": "silent", "delivery": "silent", "reason": "对方已经结束话题"},
        }
        self.meme = {
            "message_id": 12, "directed_to_bot": False, "mentioned_user_ids": [],
            "decision": {"delivery": "sent", "sent_parts": ["meme"], "message_ids": [-30]},
        }
        self.trigger = {
            "message_id": 18, "directed_to_bot": True, "mentioned_bot": False,
            "decision": {"delivery": "sent", "sent_parts": ["text"], "message_ids": [44], "run_id": "recent"},
        }
        await db.executemany(
            """INSERT INTO messages_detail(session_id,role,sender_id,content,timestamp,is_thinking,interaction_json)
               VALUES(?,'user',101,?,'2026-12-13T16:12:00',?,?)""",
            [("group_7", "旧消息", 0, None), ("group_7", "明白了", 0, json.dumps(self.silent)),
             ("group_7", "开个玩笑", 0, json.dumps(self.meme)), ("group_8", "其他群", 0, json.dumps(self.silent)),
             ("group_7", "内部", 1, json.dumps(self.silent)), ("group_7", "帮忙看看", 0, json.dumps(self.trigger))],
        )
        state = {"requester_id": 101, "request_source_ids": [6, 4, 5],
                 "actions": {"reply": {"status": "sent", "text": "收到", "receipt": {"message_id": 44}}}}
        await db.execute("INSERT INTO agent_runs VALUES('recent','group_7',0,'complete',?,?)",
                         (json.dumps(state), time.time()))
        await db.commit()

    async def test_sql_uses_native_fields_when_text_lacks_mentions_and_rereads_real_decision(self):
        payload = json.loads(await tools.query_history("""
            SELECT source_id,qq_message_id,quoted_message_id,quoted_user_id,mentioned_user_ids,
                   json_extract(decision_json,'$.delivery'), '编造' AS reason
            FROM messages WHERE mentioned_bot=1 AND quoted_bot=1
        """))
        self.assertEqual(payload["rows"], [["h:0:messages:2", -11, 44, 42, "[42]", "silent", "编造"]])
        self.assertEqual(payload["items"][0]["content"], "明白了")
        self.assertEqual(payload["items"][0]["interaction"], self.silent)

    async def test_read_distinguishes_unknown_legacy_from_not_directed(self):
        payload = json.loads(await tools.read_history(anchor_id="h:0:messages:2", after=1))
        previous, current, following = payload["items"]
        self.assertNotIn("interaction", previous)
        self.assertEqual(current["interaction"], self.silent)
        self.assertEqual(following["interaction"], self.meme)
        rows = json.loads(await tools.query_history("SELECT directed_to_bot FROM messages ORDER BY id"))
        self.assertEqual(rows["rows"], [[None], [1], [0], [1]])

    async def inspect_quote(self, message_id):
        run = AgentRunner("group_7")
        run.memory_path, run.memory_generation, run.requester_id = self.path, 0, 101
        run.reply_policy = ReplyPolicy(addressing=QQAddressing(candidates=(
            MessageTarget(99, 101, "为什么", origin="current", quoted_message_id=message_id),
        )))
        await restore_context(run)
        self.assertEqual(run.context_run_ids, ["recent"])
        token = current_run.set(run)
        try:
            return json.loads(await tools.inspect_memory())
        finally:
            current_run.reset(token)

    async def test_inspect_without_research_still_finds_scoped_trigger(self):
        payload = await self.inspect_quote(44)
        self.assertEqual(payload["research"]["sources"], [])
        self.assertEqual([r["source_id"] for r in payload["request_interactions"]], ["h:0:messages:6"])
        self.assertEqual(payload["request_interactions"][0]["interaction"], self.trigger)

    async def test_quoted_meme_without_run_never_defaults_to_unrelated_answer(self):
        payload = await self.inspect_quote(-30)
        self.assertEqual(payload["status"], "ok")
        self.assertNotIn("research", payload)
        self.assertEqual(payload["items"][0]["interaction"], self.meme)
        found = json.loads(await tools.query_history(
            history_sql.describe()["examples"][-1], {"reply_id": -30},
        ))
        self.assertEqual(found["items"][0]["interaction"], self.meme)

    async def test_unknown_quote_cannot_borrow_a_recent_run(self):
        payload = await self.inspect_quote(777)
        self.assertEqual(payload["status"], "empty")
        self.assertEqual(payload["quoted_message_ids"], ["777"])
        self.assertNotIn("research", payload)

    async def test_unmatched_quote_cannot_read_a_different_session(self):
        token = current_session_id.set("group_8")
        try:
            payload = await self.inspect_quote(-30)
        finally:
            current_session_id.reset(token)
        self.assertEqual(payload["status"], "unavailable")
        self.assertNotIn("items", payload)
