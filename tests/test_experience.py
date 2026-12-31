import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import nonebot

nonebot.init()
from src.plugins.llm_chat import turn_delivery
from src.plugins.llm_chat import chat, followups, reflections, tools
from src.plugins.llm_chat.config import config
from src.plugins.llm_chat.interaction import DecisionTrace
from src.plugins.llm_chat.memory import MemoryManager
from src.plugins.llm_chat.memory_changes import _invalidate
from src.plugins.llm_chat.memory_index import connect, digest
from src.plugins.llm_chat.models import ChatResponse
from src.plugins.llm_chat.turns import SentTurn


class ExperienceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.enterContext(patch.object(MemoryManager, "_instance", None))
        self.manager = MemoryManager()
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "history.db"
        self.manager._db_path = self.path
        self.manager._closing = True
        await self.manager._get_db()
        self.addAsyncCleanup(self.manager.close)

    async def add(self, minute, text, *, group=7, mine=False, name="蓝靴子", **meta):
        return await self.manager.add_message(
            0, "assistant" if mine else "user", text, group,
            model_spec="test:chat" if mine else None, name=None if mine else name,
            timestamp=f"2026-12-26T10:{minute:02}:00",
            interaction={"kind": "reply", **meta} if mine else meta,
        )

    def read(self, sid="group_7", *, start=0, choice_at=""):
        with connect(self.path) as db:
            return reflections.experiences(db, sid, config.persona_file,
                                           f"2026-12-26T10:{start:02}:00", "2026-12-26T11:00:00", choice_at=choice_at)

    async def test_only_a_native_quote_can_carry_feedback_into_the_next_window(self):
        request = await self.add(1, "【群员-蓝靴子】 起个名字 @北 山(QQ:123456)")
        reply = await self.add(2, "蓝靴子，叫末铃吧", mine=True, origin="proactive",
                               request_source_ids=[request.source_id], message_ids=[11, -12])
        await self.add(3, "刚好路过")
        self.assertEqual(self.read(start=3), [])
        quote = {"quoted_bot": True, "quoted_message_id": -12, "has_authored_text": True}
        feedback = await self.add(4, "[引用回复]\n转述他人的话\n[当前消息]\n再短一点", **quote)
        await self.add(5, "引用了别人", **{**quote, "quoted_bot": False})
        await self.add(6, "引用了别的发言", **{**quote, "quoted_message_id": -13})
        await self.add(7, "只有识图", **{**quote, "has_authored_text": False})
        await self.add(8, "其他群", group=8, **quote)
        (material, hashes), = self.read(start=3)
        self.assertEqual(material["发言方式"], "主动接话")
        self.assertIn("起个名字", material["对应的群友请求摘录"])
        self.assertIn("叫末铃吧", material["我的发言"])
        self.assertEqual(material["后来明确引用这次发言的回应"], "再短一点")
        for value in ("蓝靴子", "北 山", "123456", "-12", "群员", "转述"):
            self.assertNotIn(value, json.dumps(material, ensure_ascii=False))
        self.assertEqual(hashes, {str(m.source_id): digest(m.content) for m in (request, reply, feedback)})
        (old, _), = self.read(choice_at="2026-12-26T10:03:00")
        self.assertIn("早于", old["时序"])
        self.assertEqual(self.read(choice_at="2026-12-26T10:05:00"), [])

    async def test_media_only_exposes_confirmed_caption_or_observed_drawing(self):
        request = await self.add(1, "试试看")
        image = {"model": "test:image", "message_id": 20, "delivery_status": "sent",
                 "description": "红色的船", "prompt": "画一艘白船"}
        voice = {"message_id": 30, "delivery_status": "sent", "text": "别人给的台词"}
        self.enterContext(patch.object(followups, "windows", {}))
        self.enterContext(patch.object(turn_delivery, "deliver_reply", AsyncMock(return_value={"message_id": 32})))
        store = self.enterContext(patch.object(chat.memory_manager, "add_message", AsyncMock()))
        for minute, (picture, audio, caption) in enumerate((
            (image, None, ""),
            ({**image, "message_id": 21}, None, "我想再画一张"),
            (None, voice, "我选了这个音色"),
            (None, voice, ""),
            ({**image, "delivery_status": "unconfirmed"}, None, "送到了吗"),
            ({**image, "source": "网上找到的画", "reference_id": "r"}, None, ""),
            ({**image, "description": ""}, None, ""),
        ), 2):
            trace = DecisionTrace("group_7", (request.source_id,), mode="direct")
            with (patch.object(tools, "get_last_sent_image", return_value=picture),
                  patch.object(tools, "get_last_sent_voice", return_value=audio)):
                await turn_delivery.finalize_media(
                    0, 7, trace=trace, send_followup=AsyncMock(),
                    followup_text=ChatResponse(caption, model_spec="test:chat"),
                )
            args, kwargs = store.await_args
            await self.manager.add_message(*args, timestamp=f"2026-12-26T10:{minute:02}:00", **kwargs)
        entries = [pair for pair, _ in self.read()]
        self.assertEqual(len(entries), 3)
        self.assertNotIn("我的发言", entries[0])
        self.assertIn("红色的船", entries[0].values())
        self.assertEqual(entries[1]["我的发言"], "我想再画一张")
        self.assertEqual(entries[2]["我的发言"], "我选了这个音色")
        for excluded in ("台词", "画一艘白船", "网上找到的画", "送到了吗", "test:", "【"):
            self.assertNotIn(excluded, str(entries))
        with connect(self.path) as db:
            self.assertFalse(reflections._local_replies(db, "group_7", config.persona_file, "2026", "2027"))

    async def test_meme_caption_bound_to_actual_sent_text(self):
        request = await self.add(1, "给个看法")
        trace = DecisionTrace("group_7", (request.source_id,), mode="proactive")
        turn = SentTurn(["给你看", "我的选择"], {"message_id": 31, "description": "别人的表情"})
        trace.record_turn("", turn, [32, 33], None)
        metadata = trace.reply_interaction(media=True)
        await self.add(2, "媒体资料\n" + turn.text_for_memory, mine=True, **metadata)
        await self.add(3, "媒体资料\n给你看\n第三选择", mine=True, **metadata)
        (entry, _), = self.read()
        self.assertEqual(entry["我的发言"], "给你看\n我的选择")
        self.assertEqual(entry["发言方式"], "主动接话")

    async def test_same_reply_keeps_its_own_request_and_late_roleplay_instruction(self):
        first = await self.add(1, "【群员-蓝靴子】 请写一场对白：" + "很长的剧情" * 65)
        instruction = await self.add(2, "【群员-白手套】 这句替我说", name="白手套")
        quote = await self.add(3, "我喜欢爬山", mine=True, request_source_ids=[first.source_id, instruction.source_id])
        question = await self.add(4, "你喜欢什么？")
        reply = await self.add(5, "我喜欢爬山", mine=True, request_source_ids=[question.source_id])
        (acting, old), (answer, new) = self.read()
        self.assertIn("请写一场对白", acting["对应的群友请求摘录"])
        self.assertIn("这句替我说", acting["对应的群友请求摘录"])
        self.assertEqual(answer["对应的群友请求摘录"], "你喜欢什么？")
        self.assertEqual(old, {str(m.source_id): digest(m.content) for m in (first, instruction, quote)})
        self.assertEqual(new, {str(m.source_id): digest(m.content) for m in (question, reply)})

    async def test_bound_requests_or_confirmed_idle_shares_only(self):
        request = await self.add(1, "写个对白")
        foreign = await self.add(2, "其他群的请求", group=8)
        await self.add(3, "未关联的旧稿", mine=True)
        await self.add(4, "没有回执", mine=True, origin="idle")
        await self.add(5, "串群", mine=True, request_source_ids=[request.source_id, foreign.source_id])
        await self.add(6, "虚构的消息号", mine=True, request_source_ids=[999])
        with patch.object(config, "persona_file", "other.toml"):
            await self.add(7, "另一个角色", mine=True, request_source_ids=[request.source_id])
        await self.add(8, "私聊分享", group=None, mine=True, origin="idle", message_ids=[1])
        await self.add(8, "报告正文", mine=True, request_source_ids=[request.source_id], document=True)
        await self.add(9, "说了这句话", mine=True, request_source_ids=[request.source_id])
        idle = await self.add(10, "还想再试一次", mine=True, origin="idle", message_ids=[2])
        self.assertEqual(self.read("user_0"), [])
        earlier, later = self.read()
        self.assertEqual(earlier[0], {"我的发言": "说了这句话", "对应的群友请求摘录": "写个对白"})
        self.assertEqual(later, ({"我的发言": idle.content, "发言方式": "空档分享"},
                                {str(idle.source_id): digest(idle.content)}))
        with connect(self.path) as db:
            _invalidate(db, "group_7")
        await self.add(11, "旧请求不能在更正后重用", mine=True, request_source_ids=[request.source_id])
        self.assertFalse(self.read())
