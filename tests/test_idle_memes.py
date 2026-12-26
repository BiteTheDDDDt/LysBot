import time
import unittest
from contextlib import ExitStack
from datetime import datetime
from unittest.mock import AsyncMock, patch
from types import SimpleNamespace
import aiosqlite
import nonebot

nonebot.init()

from src.plugins.llm_chat import idle_memes as idle, tools
from src.plugins.llm_chat.memory_schema import initialize_schema
from src.plugins.llm_chat.planner import PlannerDecision, ReplyPart


class IdleActivityTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.db = await aiosqlite.connect(":memory:")
        self.addAsyncCleanup(self.db.close)
        await initialize_schema(self.db)
        self.enterContext(patch.object(idle.memory_manager, "_get_db", AsyncMock(return_value=self.db)))

    async def test_latest_visible_message_and_latest_human_are_group_local(self):
        await self.db.executemany(
            "INSERT INTO messages_detail(session_id, role, timestamp, is_thinking, content) VALUES (?,?,?,?,'x')",
            [
                ("group_1", "assistant", "2026-12-12T11:00", 0),
                ("group_1", "user", "2026-12-12T10:00", 0),
                ("group_1", "user", "2026-12-12T12:00", 1),
                ("group_2", "assistant", "2026-12-12T13:00", 0),
                ("group_3", "user", "2026-12-12T14:00", 0),
            ],
        )
        self.assertEqual(await idle.activity(1), ("2026-12-12T11:00", "2026-12-12T10:00"))
        self.assertEqual(await idle.activity(2), ("2026-12-12T13:00", None))
        self.assertEqual(await idle.activity(3), ("2026-12-12T14:00", "2026-12-12T14:00"))
        self.assertEqual(await idle.activity(4), (None, None))

    async def test_idle_probe_stops_after_recent_matches_in_a_long_history(self):
        await self.db.executemany(
            "INSERT INTO messages_detail(session_id, role, timestamp, content) VALUES ('group_1','user',?,'x')",
            ((f"2026-12-12T10:{n // 60:02}:{n % 60:02}",) for n in range(3000)),
        )
        # Use SQLite work units rather than a timing threshold sensitive to CI load.
        steps = 0

        def count_steps():
            nonlocal steps
            steps += 1000
            return 0

        await self.db.set_progress_handler(count_steps, 1000)
        latest = "2026-12-12T10:49:59"
        self.assertEqual(await idle.activity(1), (latest, latest))
        self.assertLess(steps, 3000)


class IdleMemeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.enterContext(patch.object(idle.followups, "windows", {}))
        self.db = await aiosqlite.connect(':memory:')
        self.addAsyncCleanup(self.db.close)
        await self.db.execute('CREATE TABLE memes(id INTEGER PRIMARY KEY, topic TEXT)')
        await self.db.execute("INSERT INTO memes VALUES(1,'funny')")
        await self.db.commit()
        self.bot = AsyncMock()
        self.old = datetime.fromtimestamp(time.time() - 7400).isoformat()
        patches = ExitStack()
        self.addCleanup(patches.close)
        patches.enter_context(patch.object(idle, 'datetime', SimpleNamespace(
            now=lambda: SimpleNamespace(hour=12), fromisoformat=datetime.fromisoformat)))
        patches.enter_context(patch.object(idle, 'activity', AsyncMock(return_value=(self.old, self.old))))
        patches.enter_context(patch.object(idle.meme_manager, 'is_on_cooldown', return_value=False))
        patches.enter_context(patch.object(idle.meme_manager, '_get_db', AsyncMock(return_value=self.db)))
        self.decision = PlannerDecision(parts=[ReplyPart("meme")])
        self.plan = patches.enter_context(patch.object(idle, 'plan_chat_action', AsyncMock(return_value=self.decision)))
        self.meme = (1, 'path.jpg', '独立笑话')
        self.pick = patches.enter_context(patch.object(idle.meme_manager, 'pick_random', AsyncMock(return_value=self.meme)))
        self.send = patches.enter_context(patch.object(tools, 'send_picked_meme', AsyncMock(side_effect=self.mark_sent)))
        self.remember = patches.enter_context(patch.object(idle.memory_manager, 'add_message', AsyncMock()))

    async def mark_sent(self, *args, **kwargs):
        tools._meme_context.get()['last_sent'] = {
            'id': 1, 'description': '独立笑话', 'topic': 'funny', 'message_id': 2,
        }
        return tools.ToolDeliveryResult('已发送', 'sent')

    async def test_successful_idle_send_is_persistent_and_not_repeated_without_humans(self):
        self.assertTrue(await idle.share_idle_meme(self.bot, 98765))
        self.assertFalse(await idle.share_idle_meme(self.bot, 98765))
        self.assertIsNotNone(idle.followups.quoted_anchor(98765, 2))
        self.pick.assert_awaited_once_with(None, meme_kind='joke')
        self.assertFalse(self.send.await_args.kwargs['allow_reply'])
        self.remember.assert_awaited_once()
        self.assertEqual((await (await self.db.execute('SELECT human_at FROM idle_meme_state')).fetchone())[0], self.old)

    async def test_planner_or_selection_failure_leaves_quiet_group_eligible(self):
        self.plan.side_effect = [RuntimeError('temporary'), self.decision]
        self.pick.side_effect = [self.meme, OSError("temporary"), self.meme]
        with self.assertRaisesRegex(RuntimeError, 'temporary'):
            await idle.share_idle_meme(self.bot, 98765)
        with self.assertRaisesRegex(OSError, 'temporary'):
            await idle.share_idle_meme(self.bot, 98765)
        self.assertTrue(await idle.share_idle_meme(self.bot, 98765))
        self.send.assert_awaited_once()

    async def test_empty_library_does_not_repeat_idle_plan_even_if_model_asks_for_meme(self):
        self.pick.return_value = None
        for _ in range(12):
            self.assertFalse(await idle.share_idle_meme(self.bot, 98765))
        self.plan.assert_awaited_once()
        self.assertFalse(self.plan.await_args.kwargs["idle_meme_available"])
        self.send.assert_not_awaited()
        self.bot.send_group_msg.assert_not_awaited()

    async def test_missing_topic_reuses_the_available_random_joke(self):
        self.plan.return_value = PlannerDecision(parts=[ReplyPart("meme", "shock")])
        self.pick.side_effect = [self.meme, None]
        self.assertTrue(await idle.share_idle_meme(self.bot, 98765))
        self.assertTrue(self.plan.await_args.kwargs["idle_meme_available"])
        self.assertEqual([call.args[0] for call in self.pick.await_args_list], [None, "shock"])
        self.send.assert_awaited_once()

    async def test_only_definite_delivery_failure_allows_another_attempt(self):
        self.send.side_effect = [
            tools.ToolDeliveryResult('被拒绝', 'failed'),
            tools.ToolDeliveryResult('回执未知', 'unconfirmed'),
        ]
        for _ in range(3):
            self.assertFalse(await idle.share_idle_meme(self.bot, 98765))
        self.assertEqual(self.send.await_count, 2)
        self.remember.assert_not_awaited()

    async def test_intentional_silence_handles_episode_without_delivery_cooldown(self):
        self.plan.return_value = PlannerDecision(action='silent')
        self.assertFalse(await idle.share_idle_meme(self.bot, 98765))
        self.assertFalse(await idle.share_idle_meme(self.bot, 98765))
        self.plan.assert_awaited_once()
        self.send.assert_not_awaited()
        row = await (await self.db.execute('SELECT human_at,attempted_at FROM idle_meme_state')).fetchone()
        self.assertEqual(row, (self.old, 0))

    async def test_share_text_during_shorter_pause_without_meme(self):
        self.old = datetime.fromtimestamp(time.time() - 1900).isoformat()
        idle.activity.return_value = (self.old, self.old)
        idle.meme_manager.is_on_cooldown.return_value = True
        self.plan.return_value = PlannerDecision(reason="想到了一个站名")
        self.bot.send_group_msg.return_value = {"message_id": 8}
        with patch.object(idle, "_resolve_planner_context", AsyncMock(return_value="昨天给站起名")), patch.object(
            idle.memory_manager, "self_context", AsyncMock(return_value="梦里画过铃")), patch.object(
            idle.model_manager, "chat", AsyncMock(return_value="就叫末铃吧")) as render:
            self.assertTrue(await idle.share_idle_meme(self.bot, 98765))
            self.assertFalse(await idle.share_idle_meme(self.bot, 98765))
        self.assertIn("梦里画过铃", render.await_args.args[0][-1].content)
        self.assertIsNotNone(idle.followups.quoted_anchor(98765, 8))
        self.assertEqual(self.remember.await_args.kwargs["interaction"],
                         {"kind": "reply", "origin": "idle", "message_ids": [8]})
        self.bot.send_group_msg.assert_awaited_once()
        self.assertFalse(self.plan.await_args.kwargs["idle_meme_available"])
        self.pick.assert_not_awaited()

    def test_quiet_interval_requires_no_recent_bot_or_human_activity(self):
        now = time.time()
        old = datetime.fromtimestamp(now - 7300).isoformat()
        recent = datetime.fromtimestamp(now - 100).isoformat()
        self.assertTrue(idle.quiet_enough(old, old, None, 0, now))
        self.assertFalse(idle.quiet_enough(recent, old, None, 0, now))
        self.assertFalse(idle.quiet_enough(old, old, old, 0, now))
        self.assertFalse(idle.quiet_enough(old, old, None, now - 4000, now))
        self.assertFalse(idle.quiet_enough(None, None, None, 0, now))

    def test_eight_hours_only_reopens_sharing_after_a_new_human_message(self):
        sent = datetime(2026, 12, 10, 10).timestamp()
        before = datetime.fromtimestamp(sent - 3600).isoformat()
        after = datetime.fromtimestamp(sent + 60).isoformat()
        ready = sent + 8 * 3600
        self.assertFalse(idle.quiet_enough(after, None, None, 0, ready))
        self.assertFalse(idle.quiet_enough(after, before, before, sent, ready + 86400))
        self.assertFalse(idle.quiet_enough(after, before, None, sent, ready))
        self.assertFalse(idle.quiet_enough(after, after, before, sent, ready - 1))
        self.assertTrue(idle.quiet_enough(after, after, before, sent, ready))

    async def test_disabled_feature_does_not_fetch_groups(self):
        with patch.object(idle.config, 'idle_meme_enabled', False), \
             patch.object(idle, 'get_bots') as bots:
            await idle.check_idle_groups()
        bots.assert_not_called()
