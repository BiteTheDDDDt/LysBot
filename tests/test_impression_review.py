import json
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, patch

import nonebot

nonebot.init()
from src.plugins.llm_chat import self_choices
from src.plugins.llm_chat.config import config
from src.plugins.llm_chat.memory import MemoryManager


class ImpressionReviewTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.enterContext(patch.object(config, "enable_reflections", True))
        self.enterContext(patch.object(MemoryManager, "_instance", None))
        self.mm = MemoryManager()
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "memory.db"
        self.mm._db_path = self.path
        self.mm._closing = True
        self.db = await self.mm._get_db()
        self.addAsyncCleanup(self.mm.close)
        self.chat = self.enterContext(patch.object(self_choices.model_manager, "chat", AsyncMock()))
        self.now = datetime.now() - timedelta(seconds=1)  # noqa: DTZ005 - local timestamps in messages_detail

    async def user(self, uid, text, name="蓝靴子", **interaction):
        row = await self.mm.add_message(
            0, "user", text, 7, sender_id=uid, name=name,
            timestamp=(self.now - timedelta(minutes=1)).isoformat(),
            interaction={"has_authored_text": True, **interaction},
        )
        return row.source_id

    async def reply(self, *sources):
        row = await self.mm.add_message(
            0, "assistant", "三拍也成", 7, model_spec="test:chat",
            timestamp=(self.now - timedelta(seconds=30)).isoformat(),
            interaction={"kind": "reply", "message_ids": [len(sources) + 10], "request_source_ids": list(sources)},
        )
        return row.source_id

    async def review(self, impression, **choice):
        self.chat.return_value = json.dumps({"action": "keep", **choice, "impression": impression})
        await self_choices.reconsider(self.path, now=self.now)
        return json.loads(self.chat.await_args.args[0][-1].content)

    async def test_keep_and_revise_identify_the_right_speaker_in_a_merged_turn(self):
        first = await self.user(123456, "【群员-蓝靴子】 我还没决定", name="蓝靴子")
        second = await self.user(654321, "【群员-白手套】 换个拍子试试", name="白手套")
        other = await self.user(123456, "随你")
        answer = await self.reply(first, second, other)
        view = {"scope": "person", "source": 1, "person": "P2", "content": "我觉得他挺爱试新花样"}
        data = await self.review(view)
        self.chat.assert_awaited_once()
        self.assertEqual(data["经历"][0]["对应的群友请求摘录"], [
            {"person": "P1", "text": "我还没决定"},
            {"person": "P2", "text": "换个拍子试试"},
            {"person": "P1", "text": "随你"},
        ])
        (mid, uid, meta), = await self.db.execute_fetchall("SELECT id,subject_id,provenance_json FROM impressions")
        self.assertEqual(uid, 654321)
        self.assertEqual(json.loads(meta)["source_ids"], [second, answer])

        self.now += timedelta(hours=8)
        await self.reply(await self.user(654321, "试完还是原来的拍子好", name="新手套"))
        update = {**view, "person": "P1", "replaces": mid, "content": "我看他倒也不迷信新花样"}
        fresh = await self.review(update, action="adjust", source=99)
        self.assertEqual(fresh["已有印象"], [
            {"id": mid, "scope": "person", "person": "P1", "content": view["content"]},
        ])
        for value in ("蓝靴子", "白手套", "新手套", "123456", "654321"):
            self.assertNotIn(value, str((data, fresh)))
        rows = await self.db.execute_fetchall("SELECT subject_id,supersedes FROM impressions ORDER BY id")
        self.assertEqual(rows, [(654321, None), (654321, mid)])
        self.assertEqual(await self.db.execute_fetchall("SELECT action FROM persona_choices"), [("keep",), ("keep",)])
        self.assertEqual(self.chat.await_count, 2)

    async def test_only_new_authored_feedback_can_own_a_late_quote(self):
        request = await self.user(123456, "还是两拍好吧")
        answer = await self.reply(request)
        await self.review(None)
        self.now += timedelta(hours=8)
        quote = await self.user(777777, "[引用回复]\n引文\n[当前消息]\n三拍更有意思", name="小紫",
                                quoted_bot=True, quoted_message_id=11)
        data = await self.review({"source": 1, "scope": "person", "person": "P1", "content": "我喜欢她改编的节奏"})
        (pair,) = data["经历"]
        self.assertIsNone(pair["对应的群友请求摘录"][0]["person"])
        self.assertEqual(pair["后来明确引用这次发言的回应"], {"person": "P1", "text": "三拍更有意思"})
        (uid, meta), = await self.db.execute_fetchall("SELECT subject_id,provenance_json FROM impressions")
        self.assertEqual(uid, 777777)
        self.assertEqual(json.loads(meta)["source_ids"], [answer, quote])

    async def test_invalid_impression_does_not_cancel_a_choice(self):
        await self.reply(await self.user(123456, "你想怎么改"))
        await self.reply(await self.user(654321, "一幅画", has_authored_text=False))
        data = await self.review(
            {"source": 2, "scope": "person", "person": "P1", "content": "这人应该很爱画画"},
            action="choose", source=1, direction="把声音画出来", trial="用颜色表示音高", reason="我能看见节拍",
        )
        self.assertNotIn("一幅画", str(data))
        self.assertFalse(await self.db.execute_fetchall("SELECT id FROM impressions"))
        self.assertEqual(await self.db.execute_fetchall("SELECT action FROM persona_choices"), [("choose",)])

    async def test_late_edits_invalidate_both_proposals(self):
        msg_id = await self.user(123456, "叫我再唱一遍")
        await self.reply(msg_id)

        async def edit(*args, **kwargs):
            await self.db.execute("UPDATE messages_detail SET content='别唱了' WHERE id=?", (msg_id,))
            await self.db.commit()
            return json.dumps({"action": "keep", "impression": {
                "source": 1, "person": "P1", "scope": "person", "content": "他对唱歌还挺有兴趣",
            }})

        self.chat.side_effect = edit
        await self_choices.reconsider(self.path, now=self.now)
        self.assertFalse(await self.db.execute_fetchall("SELECT id FROM impressions"))
        self.assertFalse(await self.db.execute_fetchall("SELECT action FROM persona_choices"))
