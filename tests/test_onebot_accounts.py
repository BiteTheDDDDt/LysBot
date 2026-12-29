import asyncio
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from nonebot.adapters.onebot.v11 import Adapter, Bot, GroupMessageEvent, Message, MessageSegment
from nonebot.adapters.onebot.v11.exception import ActionFailed
from nonebot.exception import IgnoredException

from lysbot import get_service_bot
from src.onebot_accounts import (
    Accounts, AccountAdapter, account_events, active_bots, group_is_muted, group_mute_context,
    owned_group_lists, status_accounts,
)


def make_bot(account, groups):
    return Mock(
        self_id=account,
        get_status=AsyncMock(return_value={"online": True, "good": True}),
        get_group_list=AsyncMock(return_value=[{"group_id": i} for i in groups]),
        get_group_member_info=AsyncMock(return_value={"user_id": int(account), "role": "member",
                                                     "shut_up_timestamp": 0}),
        get_group_info=AsyncMock(return_value={"group_all_shut": 0}),
        send_private_msg=AsyncMock(),
    )


def message(group):
    return Mock(group_id=group, user_id=33, time=int(time.time()) + 1,
                post_type="message", notice_type=None)


def mute(when, duration=3600, target=11):
    return Mock(post_type="notice", notice_type="group_ban", time=when, group_id=2,
                user_id=target, operator_id=44, duration=duration, sub_type="ban" if duration else "lift_ban")


class AccountTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "state.json"
        self.main, self.spare = make_bot("11", [1, 2]), make_bot("22", [2, 3])
        self.bots = {"11": self.main, "22": self.spare}
        self.accounts = Accounts("11", "22", self.path)
        self.bind_accounts()
        self.enterContext(patch("src.onebot_accounts.get_bots", return_value=self.bots))
        self.enterContext(patch.dict("os.environ", MASTER_QQ="33"))
        self.wire = self.enterContext(patch.object(Adapter, "_call_api", new_callable=AsyncMock))
        self.adapter = object.__new__(AccountAdapter)

    def bind_accounts(self):
        self.enterContext(patch("src.onebot_accounts.accounts", self.accounts))
        for bot in self.bots.values():
            self.accounts.connection_opened(bot)

    async def assert_business_access(self, bot, allowed):
        for group in (2, None):
            event = message(group)
            api, params = ("send_group_msg", {"group_id": group}) if group else ("send_private_msg", {"user_id": 33})
            with self.subTest(account=bot.self_id, group=group):
                self.assertEqual(self.accounts.can_serve(bot, group), allowed)
                if allowed:
                    await account_events(bot, event)
                    await self.adapter._call_api(bot, api, **params)
                    self.wire.assert_awaited_once()
                else:
                    with self.assertRaises(IgnoredException):
                        await account_events(bot, event)
                    with self.assertRaises(RuntimeError):
                        await self.adapter._call_api(bot, api, **params)
                    self.wire.assert_not_awaited()
                self.wire.reset_mock()

    async def test_status_shows_group_owner_and_mute_separately_without_probes(self):
        await self.accounts.observe(self.bots, 0)
        self.accounts.group_notice(self.main, mute(int(time.time()), target=22))
        self.assertEqual(status_accounts(22, 3), [
            {"suffix": "11", "status": "online", "serving": False, "member": False, "muted": False},
            {"suffix": "22", "status": "online", "serving": True, "member": True, "muted": False},
        ])
        main, spare = status_accounts(11, 2)
        self.assertTrue(main["serving"] and not main["muted"])
        self.assertTrue(spare["member"] and spare["muted"] and not spare["serving"])
        private = status_accounts(11)
        self.assertTrue(all(row["member"] is None and not row["muted"] for row in private))
        self.assertEqual([row["serving"] for row in private], [True, False])
        for bot in self.bots.values():
            bot.get_status.assert_awaited_once()
            bot.get_group_list.assert_awaited_once()

    async def test_status_never_marks_an_unavailable_account_as_serving(self):
        self.assertEqual([row["status"] for row in status_accounts(11)], ["unknown", "unknown"])
        await self.accounts.observe(self.bots, 0)
        self.main.get_status.return_value = {"online": True, "good": False}
        await self.accounts.observe(self.bots, 1)
        self.assertEqual(status_accounts(11)[0]["status"], "degraded")
        self.assertFalse(any(row["serving"] for row in status_accounts(11)))
        self.main.get_status.return_value = {"online": False}
        await self.accounts.observe(self.bots, 2)
        self.assertEqual(status_accounts(11)[0]["status"], "offline")
        self.assertFalse(any(row["serving"] for row in status_accounts(11)))
        await self.accounts.observe(self.bots, 92)
        self.assertEqual([row["serving"] for row in status_accounts(22)], [False, True])
        self.accounts.forced_offline("22")
        self.assertEqual(status_accounts(22)[1]["status"], "blocked")
        self.assertFalse(any(row["serving"] for row in status_accounts(22)))

    async def test_single_account_status_masks_id_and_keeps_unknown_membership(self):
        bot = make_bot("123456789", [2])
        self.accounts = Accounts("", "", self.path)
        self.bots = {bot.self_id: bot}
        self.bind_accounts()
        await self.accounts.observe(self.bots, 0)
        self.assertEqual(status_accounts(123456789, 2), [
            {"suffix": "6789", "status": "online", "serving": True, "member": None, "muted": False},
        ])

    async def test_offline_or_unknown_stops_group_private_background_and_extension_sends(self):
        await self.accounts.observe(self.bots, 0)
        self.assertIs(get_service_bot(), self.main)
        await self.assert_business_access(self.main, True)
        await self.assert_business_access(self.spare, False)
        for raw, expected in (({"online": False}, "offline"), ({}, "unknown"), ({"online": True}, "online")):
            self.main.get_status.return_value = raw
            await self.accounts.observe(self.bots, 10)
            self.assertEqual(self.accounts.status("11"), expected)
            ready = expected == "online"
            self.assertEqual(active_bots(), {"11": self.main} if ready else {})
            self.assertIs(get_service_bot(), self.main if ready else None)
            await self.assert_business_access(self.main, ready)

    async def test_official_speech_refresh_skips_virtual_member_lookup_by_default(self):
        await self.accounts.observe(self.bots, 0)
        with patch.dict("os.environ", QQ_OFFICIAL_CHANNEL="true", QQ_OFFICIAL_ALLOW_VIRTUAL_IDS="false"):
            await self.accounts.refresh_speech(self.main, 2)
        self.main.get_group_member_info.assert_not_awaited()
        self.main.get_group_info.assert_awaited()

    async def test_official_speech_refresh_can_try_configured_virtual_numeric_id(self):
        await self.accounts.observe(self.bots, 0)
        with patch.dict("os.environ", QQ_OFFICIAL_CHANNEL="true", QQ_OFFICIAL_ALLOW_VIRTUAL_IDS="true"):
            await self.accounts.refresh_speech(self.main, 2)
        self.main.get_group_member_info.assert_awaited_once()
        self.main.get_group_info.assert_awaited()

    async def test_exclusive_group_uses_its_member_and_shared_group_has_one_owner(self):
        from src.onebot_accounts import owned_group_lists
        await self.accounts.observe(self.bots, 0)
        routed = [(bot.self_id, g["group_id"]) async for bot, groups in owned_group_lists(self.bots) for g in groups]
        self.assertEqual(routed, [("11", 1), ("11", 2), ("22", 3)])
        await account_events(self.spare, message(3))
        await self.adapter._call_api(self.spare, "send_group_msg", group_id=3, message="ok")
        with self.assertRaises(RuntimeError):
            await self.adapter._call_api(self.spare, "get_msg", message_id=100)
        with self.assertRaises(RuntimeError):
            await self.adapter._call_api(self.spare, "send_private_msg", user_id=33)
        with self.assertRaises(IgnoredException):
            await account_events(self.spare, message(2))
        self.main.get_group_list.side_effect = RuntimeError("timeout")
        await self.accounts.observe(self.bots, 61)
        self.assertTrue(self.accounts.can_serve(self.spare, 3))
        self.main.get_group_list.side_effect = None
        self.main.get_group_list.return_value.append({"group_id": 3})
        await self.accounts.observe(self.bots, 122)
        self.assertTrue(self.accounts.can_serve(self.main, 3))
        self.assertFalse(self.accounts.can_serve(self.spare, 3))

    async def test_native_reply_uses_exclusive_group_owner_during_adapter_preprocessing(self):
        self.adapter.driver = Mock(config=Mock(nickname=set()))
        spare = Bot(self.adapter, "22")
        self.bots["22"] = spare
        with patch.object(Adapter, "bot_connect"):
            self.adapter.bot_connect(spare)
        self.wire.side_effect = lambda bot, api, **kwargs: {
            "get_status": {"online": True},
            "get_group_list": [{"group_id": 2}, {"group_id": 3}],
            "get_msg": {"time": 1, "message_type": "group", "message_id": 99, "real_id": 99,
                        "sender": {"user_id": 22}, "message": "原话"},
        }[api]
        await self.accounts.observe(self.bots, 0)
        self.wire.reset_mock()

        def reply(group):
            content = Message([MessageSegment.reply(99), MessageSegment.text("接上句")])
            return GroupMessageEvent(time=1, self_id=22, post_type="message", sub_type="normal",
                                     group_id=group, user_id=33, message_type="group", message_id=100,
                                     message=content, original_message=content.copy(), raw_message=str(content),
                                     font=0, sender={"user_id": 33})

        with patch("nonebot.adapters.onebot.v11.bot.handle_event", new_callable=AsyncMock) as dispatch:
            await spare.handle_event(reply(2))
            self.wire.assert_not_awaited()
            dispatch.assert_not_awaited()
            event = reply(3)
            await spare.handle_event(event)
            self.wire.assert_awaited_once_with(spare, "get_msg", message_id=99)
            dispatch.assert_awaited_once_with(spare, event)
            self.assertTrue(event.to_me)
            self.assertEqual(event.reply.message_id, 99)
        with self.assertRaises(RuntimeError):
            await self.adapter._call_api(spare, "get_msg", message_id=99)

    async def test_failover_then_preferred_recovers_after_restart(self):
        await self.accounts.observe(self.bots, 0)
        self.main.get_status.return_value = {"online": False}
        for t in (1, 90):
            await self.accounts.observe(self.bots, t)
            self.assertEqual(self.accounts.active, "11")
        await self.accounts.observe(self.bots, 91)
        self.spare.send_private_msg.assert_awaited_once()
        self.accounts = Accounts("11", "22", self.path)
        self.bind_accounts()
        self.main.get_status.return_value = {"online": True, "good": False}
        await self.accounts.observe(self.bots, 120)
        self.assertIs(get_service_bot(), self.spare)
        self.assertFalse(self.accounts.owns("11", 2))
        self.assertTrue(self.accounts.can_serve(self.spare, 2))
        self.assertTrue(self.accounts.can_serve(self.spare, 3))
        await self.assert_business_access(self.spare, True)
        await self.assert_business_access(self.main, False)
        self.main.get_status.return_value = {"online": True}
        self.main.get_group_list.side_effect = TimeoutError
        await self.accounts.observe(self.bots, 150)
        self.assertIs(get_service_bot(), self.spare)
        self.main.get_group_list.side_effect = None
        await self.accounts.observe(self.bots, 155)
        await self.accounts.observe(self.bots, 160)
        self.assertIs(get_service_bot(), self.main)
        await self.assert_business_access(self.main, True)
        await self.assert_business_access(self.spare, False)
        self.assertTrue(self.accounts.can_serve(self.main, 1))
        self.assertTrue(self.accounts.can_serve(self.spare, 3))
        self.main.send_private_msg.assert_awaited_once()

    async def test_startup_waits_for_connected_primary_with_unknown_or_degraded_status(self):
        for start, raw, expected in ((1, {}, "unknown"), (130, {"online": True, "good": False}, "degraded")):
            self.main.get_status.return_value = raw
            for now in (start, start + 100):
                await self.accounts.observe(self.bots, now)
                self.assertEqual(self.accounts.status("11"), expected)
                self.assertEqual(self.accounts.active, "11")
                self.assertIsNone(get_service_bot())
                self.assertFalse(self.accounts.can_serve(self.spare, 2))
        self.main.get_status.return_value = {"online": False}
        await self.accounts.observe(self.bots, 240)
        self.assertTrue(self.accounts.can_serve(self.spare, 2))

    async def test_degraded_owner_after_startup_never_donates_work_to_the_standby(self):
        await self.accounts.observe(self.bots, 0)
        self.main.get_status.return_value = {"online": True, "good": False}
        for now in (10, 150):
            await self.accounts.observe(self.bots, now)
            self.assertEqual(self.accounts.active, "11")
            self.assertEqual(self.accounts.status("11"), "degraded")
            self.assertIsNone(get_service_bot())
            await self.assert_business_access(self.main, False)
        self.assertTrue(self.accounts.can_serve(self.spare, 3))

    async def test_first_online_account_serves_until_preferred_is_ready(self):
        self.bots.pop("11")
        self.accounts.connection_closed(self.main)
        await self.accounts.observe(self.bots, 1)
        self.assertTrue(self.accounts.can_serve(self.spare, 2))
        self.bots["11"] = self.main
        self.accounts = Accounts("11", "22", self.path)
        self.bind_accounts()
        await self.accounts.observe(self.bots, 10)
        self.assertEqual(self.accounts.active, "11")
        self.assertTrue(self.accounts.can_serve(self.main, 1))

    async def test_forced_offline_during_startup_membership_lookup_prevents_takeover(self):
        async def read_groups(**kwargs):
            self.accounts.forced_offline("11")
            return [{"group_id": 2}]

        self.spare.get_group_list.side_effect = read_groups
        self.main.get_status.return_value = {"online": False}
        await self.accounts.observe(self.bots, 1)
        self.spare.get_group_list.assert_awaited()
        self.spare.send_private_msg.assert_awaited_once()
        for accounts in (self.accounts, Accounts("11", "22", self.path)):
            self.assertEqual(accounts.active, "11")
            self.assertEqual(accounts.status("11"), "blocked")
            self.assertFalse(accounts.owns("11", 2))
            self.assertFalse(accounts.owns("22", 2))

    async def test_legacy_block_survives_restart_and_reconnection(self):
        self.path.write_text(json.dumps({
            "pair": ["11", "22"], "active": "11", "groups": [2], "served": [2],
            "blocked": ["11"], "cutover": 0, "pending": [],
        }), encoding="utf-8")
        self.accounts = Accounts("11", "22", self.path)
        self.bind_accounts()
        for now in (10, 120):
            await self.accounts.observe(self.bots, now)
            self.assertEqual(self.accounts.status("11"), "blocked")
            self.assertIsNone(get_service_bot())
            await self.assert_business_access(self.main, False)
        self.assertEqual(self.accounts.status("22"), "online")
        self.assertEqual(self.accounts.active, "11")

    async def test_old_connection_probe_and_disconnect_cannot_change_replacement_session(self):
        started, release = asyncio.Event(), asyncio.Event()

        async def slow_status(**kwargs):
            started.set()
            await release.wait()
            return {"online": True, "good": True}

        self.main.get_status.side_effect = slow_status
        pending = asyncio.create_task(self.accounts.observe(self.bots.copy(), 1))
        try:
            await asyncio.wait_for(started.wait(), timeout=2)
            self.accounts.connection_closed(self.main)
            replacement = self.bots["11"] = make_bot("11", [1, 2])
            self.accounts.connection_opened(replacement)
        finally:
            release.set()
            await pending
        self.assertEqual(self.accounts.status("11"), "unknown")
        await self.accounts.observe(self.bots, 2)
        self.accounts.connection_closed(self.main)
        self.assertEqual(self.accounts.status("11"), "online")
        self.assertIs(get_service_bot(), replacement)
        await self.assert_business_access(self.main, False)
        await self.assert_business_access(replacement, True)
        with self.assertRaises(RuntimeError):
            await self.adapter._call_api(self.main, "get_status")
        self.wire.assert_not_awaited()
        await self.adapter._call_api(replacement, "get_status")
        self.wire.assert_awaited_once()

    async def test_offline_result_takes_effect_while_other_account_probe_is_pending(self):
        await self.accounts.observe(self.bots, 0)
        standby_started, main_sampled, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def slow_standby(**kwargs):
            standby_started.set()
            await release.wait()
            return {"online": True}

        async def offline_main(**kwargs):
            await standby_started.wait()
            main_sampled.set()
            return {"online": False}

        self.main.get_status.side_effect = offline_main
        self.spare.get_status.side_effect = slow_standby
        pending = asyncio.create_task(self.accounts.observe(self.bots, 1))
        try:
            await asyncio.wait_for(main_sampled.wait(), timeout=2)
            self.assertFalse(pending.done())
            self.assertEqual(self.accounts.status("11"), "offline")
            self.assertIsNone(get_service_bot())
            await self.assert_business_access(self.main, False)
        finally:
            release.set()
            await pending

    async def test_offline_notice_beats_an_older_probe_then_fresh_probe_can_recover(self):
        await self.accounts.observe(self.bots, 0)
        notice = Mock(notice_type="bot_status", sub_type="offline", post_type="notice",
                      time=int(time.time()), group_id=None, user_id=11)

        async def stale_online(**kwargs):
            try:
                await account_events(self.main, notice)
            except IgnoredException:
                pass
            return {"online": True, "good": True}

        self.main.get_status.side_effect = stale_online
        await self.accounts.observe(self.bots, 2)
        self.assertEqual(self.accounts.status("11"), "offline")
        self.assertIsNone(get_service_bot())
        self.main.get_status.side_effect = None
        await self.accounts.observe(self.bots, 3)
        self.assertIs(get_service_bot(), self.main)

    async def test_single_account_block_from_notice_beats_probe_and_persists(self):
        del self.bots["22"]
        self.accounts = Accounts("", "", self.path)
        self.bind_accounts()
        await self.accounts.observe(self.bots, 0)
        self.assertIs(get_service_bot(), self.main)
        notice = Mock(notice_type="bot_offline", post_type="notice", time=int(time.time()),
                      group_id=None, user_id=11)

        async def late_online(**kwargs):
            try:
                await account_events(self.main, notice)
            except IgnoredException:
                pass
            return {"online": True}

        self.main.get_status.side_effect = late_online
        await self.accounts.observe(self.bots, 1)
        self.assertEqual(self.accounts.status("11"), "blocked")
        await self.assert_business_access(self.main, False)
        self.accounts = Accounts("", "", self.path)
        self.bind_accounts()
        self.main.get_status.side_effect = None
        await self.accounts.observe(self.bots, 2)
        self.assertEqual(self.accounts.status("11"), "blocked")
        self.assertIsNone(get_service_bot())
        await self.assert_business_access(self.main, False)

    async def test_blocked_standby_does_not_disable_healthy_owner(self):
        await self.accounts.observe(self.bots, 0)
        self.accounts.forced_offline("22")
        await self.accounts.observe(self.bots, 1)
        self.assertEqual(self.accounts.status("22"), "blocked")
        self.assertIs(get_service_bot(), self.main)
        await self.assert_business_access(self.main, True)

    async def test_group_permission_error_leaves_account_online_for_other_destinations(self):
        await self.accounts.observe(self.bots, 0)
        self.wire.side_effect = ActionFailed(status="failed", retcode=100, wording="群内禁言")
        with self.assertRaises(ActionFailed):
            await self.adapter._call_api(self.main, "send_group_msg", group_id=1, message="one")
        self.wire.side_effect = None
        self.wire.reset_mock()
        self.assertEqual(self.accounts.status("11"), "online")
        await self.assert_business_access(self.main, True)

    async def test_dual_account_mute_records_once_and_stops_only_group_speech(self):
        await self.accounts.observe(self.bots, 0)
        await account_events(self.main, message(2))
        stop = self.accounts.on_group_muted = Mock()
        start = int(time.time())
        with self.assertRaises(IgnoredException):
            await account_events(self.spare, mute(start))
        await account_events(self.main, mute(start))
        stop.assert_called_once_with(2)
        event = message(2)
        await account_events(self.main, event)
        self.assertTrue(event._llm_listen_only)
        self.assertIn("44", group_mute_context(2))
        self.assertFalse(group_mute_context(1))
        self.assertTrue(self.accounts.can_serve(self.main, 2))
        self.assertFalse(self.accounts.can_serve(self.spare, 2))
        for api in ("send_group_msg", "send_msg", "send_group_forward_msg", "group_poke", "send_poke"):
            with self.assertRaises(RuntimeError):
                await self.adapter._call_api(self.main, api, group_id=2)
        self.wire.assert_not_awaited()
        await self.adapter._call_api(self.main, "get_group_info", group_id=2)
        await self.adapter._call_api(self.main, "send_group_msg", group_id=1)
        await self.adapter._call_api(self.main, "send_private_msg", user_id=33)
        groups = [g["group_id"] async for _, rows in owned_group_lists(self.bots) for g in rows]
        self.assertEqual(groups, [1, 3])
        self.assertEqual(self.accounts.active, "11")
        self.main.send_private_msg.assert_not_awaited()
        with patch("time.time", return_value=start + 3600):
            self.assertFalse(group_is_muted(2))
            self.assertIn("到期", group_mute_context(2))
            await self.adapter._call_api(self.main, "send_group_msg", group_id=2)
        with patch("time.time", return_value=start + 3600 + 86400):
            self.assertFalse(group_mute_context(2))

    async def test_group_mute_respects_roles_independent_bans_and_early_lift(self):
        await self.accounts.observe(self.bots, 0)
        await account_events(self.main, message(2))
        start = int(time.time()) - 10
        self.accounts.group_notice(self.main, mute(start, target=33))
        self.accounts.group_notice(self.main, mute(start, target=22))
        self.assertFalse(group_is_muted(2))
        self.accounts.group_notice(self.main, mute(int(time.time()), target=0))
        self.assertTrue(group_is_muted(2))
        self.accounts.group_notice(self.main, Mock(notice_type="group_admin", group_id=2, user_id=11, sub_type="set"))
        self.assertFalse(group_is_muted(2))
        self.accounts.group_notice(self.main, mute(start))
        self.accounts.group_notice(self.main, mute(int(time.time()), 0, target=0))
        self.assertTrue(group_is_muted(2))
        self.accounts.group_notice(self.main, mute(start + 2, 0))
        self.accounts.group_notice(self.spare, mute(start))
        self.assertFalse(group_is_muted(2))
        self.assertIn("解除", group_mute_context(2))
        self.assertNotIn("全员", group_mute_context(2))

    async def test_single_account_reconciles_after_disconnect_without_polling_per_message(self):
        self.bots.pop("22")
        self.accounts = Accounts("", "", self.path)
        self.bind_accounts()
        await self.accounts.observe(self.bots, 0)
        self.main.get_group_member_info.return_value["shut_up_timestamp"] = int(time.time()) + 500
        await asyncio.gather(*(account_events(self.main, message(2)) for _ in range(4)))
        self.main.get_group_member_info.assert_awaited_once()
        self.assertTrue(group_is_muted(2))
        self.accounts = Accounts("", "", self.path)
        self.bind_accounts()
        await self.accounts.observe(self.bots, 0)
        self.main.get_group_member_info.side_effect = TimeoutError
        await account_events(self.main, message(2))
        self.assertTrue(group_is_muted(2))
        self.main.get_group_member_info.side_effect = None
        self.main.get_group_member_info.return_value["shut_up_timestamp"] = 0
        self.accounts.connection_closed(self.main)
        self.accounts.connection_opened(self.main)
        await self.accounts.observe(self.bots, 1)
        await account_events(self.main, message(2))
        self.assertFalse(group_is_muted(2))
        self.assertIn("解除", group_mute_context(2))

    async def test_live_mute_beats_in_flight_refresh(self):
        await self.accounts.observe(self.bots, 0)
        async def stale_member(**params):
            self.accounts.group_notice(self.spare, mute(int(time.time())))
            return {"user_id": 11, "shut_up_timestamp": 0}
        self.main.get_group_member_info.side_effect = stale_member
        await account_events(self.main, message(2))
        self.assertTrue(group_is_muted(2))

    async def test_block_stops_non_message_writes_and_still_allows_status_diagnostics(self):
        await self.accounts.observe(self.bots, 0)
        self.accounts.forced_offline("11")
        with self.assertRaises(RuntimeError):
            await self.adapter._call_api(self.main, "set_group_card", group_id=2, user_id=11)
        with self.assertRaises(RuntimeError):
            await self.adapter._call_api(self.main, "get_group_msg_history", group_id=2)
        self.wire.assert_not_awaited()
        await self.adapter._call_api(self.main, "get_status")
        self.wire.assert_awaited_once()

    async def test_notice_retries_only_a_confirmed_rejection_even_after_restart(self):
        await self.accounts.observe(self.bots, 0)
        self.accounts.forced_offline("11")
        message, = self.accounts.pending
        rejected = ActionFailed(status="failed", retcode=100, message="rejected")
        self.spare.send_private_msg.side_effect = [rejected, {"message_id": 15}]
        await self.accounts.observe(self.bots, 1)
        self.accounts = Accounts("11", "22", self.path)
        self.bind_accounts()
        self.assertEqual(self.accounts.pending, [message])
        await self.accounts.observe(self.bots, 2)
        await self.accounts.observe(self.bots, 3)
        self.assertEqual(self.spare.send_private_msg.await_count, 2)
        self.assertEqual(self.accounts.pending, [])
        self.assertEqual(self.accounts.last_notice["message_id"], 15)

    async def test_notice_never_loops_or_replays_uncertain_delivery(self):
        await self.accounts.observe(self.bots, 0)
        for outcome, expected, calls in [
            (ActionFailed(status="failed", retcode=100, message="rejected"), "failed", 2),
            (ActionFailed(status="failed", retcode=1200, message="sendMsg timeout"), "unconfirmed", 1),
            (TimeoutError(), "unconfirmed", 1),
            ({}, "unconfirmed", 1),
        ]:
            self.accounts.notice("alert")
            self.main.send_private_msg = AsyncMock(side_effect=[outcome] * 3)
            for tick in range(1, 4):
                await self.accounts.observe(self.bots, tick)
            reloaded = Accounts("11", "22", self.path)
            self.assertEqual(reloaded.pending, [])
            self.assertEqual(reloaded.last_notice["status"], expected)
            self.assertEqual(self.main.send_private_msg.await_count, calls)

    async def test_cancelled_notice_is_claimed_before_io(self):
        await self.accounts.observe(self.bots, 0)
        self.accounts.notice("alert")
        self.main.send_private_msg.side_effect = asyncio.CancelledError()
        with self.assertRaises(asyncio.CancelledError):
            await self.accounts.observe(self.bots, 1)
        state = Accounts("11", "22", self.path)
        self.assertEqual(state.pending, [])
        self.assertEqual(state.last_notice["status"], "unconfirmed")

    async def test_account_notice_only_allows_connected_standby_to_notify_master(self):
        checked = False

        async def check_alert(user_id, **kwargs):
            nonlocal checked
            self.assertEqual(user_id, 33)
            await self.adapter._call_api(self.spare, "send_private_msg", user_id=user_id, message="alert")
            self.wire.assert_awaited_once()
            self.wire.reset_mock()
            for bot, api, params in (
                (self.spare, "send_private_msg", {"user_id": 44}),
                (self.spare, "send_group_msg", {"group_id": 2}),
                (self.main, "send_private_msg", {"user_id": 33}),
            ):
                with self.assertRaises(RuntimeError):
                    await self.adapter._call_api(bot, api, **params)
            self.wire.assert_not_awaited()
            checked = True

        await self.accounts.observe(self.bots, 0)
        self.accounts.forced_offline("11")
        self.spare.send_private_msg.side_effect = check_alert
        await self.accounts.observe(self.bots, 1)
        self.spare.send_private_msg.assert_awaited_once()
        self.main.send_private_msg.assert_not_awaited()
        self.assertTrue(checked, "The notice must pass all checks at the transport boundary")
