import asyncio
import json
import sqlite3
import tempfile
import threading
import unittest
from contextlib import closing
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import nonebot

nonebot.init()

from src.plugins.llm_chat import health


class HealthMonitorTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.directory = Path(folder)
        self.enterContext(patch.object(health, "data_path", self.directory.joinpath))
        self.db = self.directory / "history.db"

    def test_probe_uses_the_message_table_without_checking_every_page(self):
        with self.assertRaises(sqlite3.OperationalError):
            health.check_database()
        self.assertFalse(self.db.exists())
        with closing(sqlite3.connect(self.db)) as db:
            db.execute("CREATE TABLE other(id INTEGER PRIMARY KEY)")
            with self.assertRaises(sqlite3.OperationalError):
                health.check_database()
            db.execute("CREATE TABLE messages_detail(id INTEGER PRIMARY KEY, content TEXT)")
            self.assertTrue(health.check_database())
            db.executemany("INSERT INTO messages_detail VALUES (?, 'text')", [(i,) for i in range(10000)])
            db.commit()
        with closing(sqlite3.connect(self.db)) as reader:
            # Abort anything near a table scan, including quick_check.
            reader.set_progress_handler(lambda: 1, 1000)
            with patch.object(sqlite3, "connect", return_value=reader) as connect:
                self.assertTrue(health.check_database())
                self.assertIn("mode=ro", connect.call_args.args[0])
        self.assertTrue(health.check_database(integrity=True))

    async def test_first_deadline_survives_restart_and_missed_check_runs_once(self):
        local_tz = datetime.now().astimezone().tzinfo
        with patch.object(health, "datetime") as clock, patch.object(health, "check_database") as check:
            clock.now.return_value = datetime(2026, 12, 12, 8, tzinfo=local_tz)
            first = health._DatabaseHealth(probe_error="")
            self.assertIsNone(first.integrity["ok"])
            self.assertEqual(first.integrity["next_at"], datetime(2026, 12, 13, 4, tzinfo=local_tz).timestamp())
            self.assertEqual(health._DatabaseHealth().integrity, first.integrity)
            with patch.object(health.time, "time", return_value=clock.now.return_value.timestamp()):
                await first.check_if_due()
                check.assert_not_called()
            clock.now.return_value = datetime(2026, 12, 14, 5, tzinfo=local_tz)
            with patch.object(health.time, "time", return_value=clock.now.return_value.timestamp()):
                check.return_value = True
                await health._DatabaseHealth(probe_error="").check_if_due()
                restarted = health._DatabaseHealth(probe_error="")
                await restarted.check_if_due()
                self.assertTrue(restarted.integrity["ok"])
                self.assertEqual(restarted.integrity["next_at"], datetime(2026, 12, 15, 4, tzinfo=local_tz).timestamp())
                check.assert_called_once()
                self.assertTrue(check.call_args.kwargs["integrity"])

    async def test_failed_integrity_stays_visible_until_recheck_and_does_not_spin(self):
        state = health._DatabaseHealth(probe_error="", integrity={"next_at": 0})
        with patch.object(health, "check_database", side_effect=[False, True]) as check:
            await state.check_if_due()
            restored = health._DatabaseHealth(probe_error="")
            await restored.check_if_due()
            self.assertEqual(check.call_count, 1)
            self.assertIn("integrity", restored.error)
            self.assertFalse(restored.integrity["ok"])
            restored.integrity["next_at"] = 0
            await restored.check_if_due()
            self.assertTrue(restored.integrity["ok"])
            self.assertFalse(restored.error)

    async def test_running_scan_does_not_delay_account_checks_and_stops_on_shutdown(self):
        started, finished = threading.Event(), threading.Event()
        wake = asyncio.Event()
        observed = asyncio.Event()

        def probe(*, integrity=False, stop=None):
            if integrity:
                started.set()
                stop.wait(5)
                finished.set()
                raise sqlite3.OperationalError("interrupted")
            return True

        async def observe():
            if started.is_set():
                observed.set()

        state = health._DatabaseHealth(probe_error="", integrity={"next_at": 0})
        with (
            patch.object(health, "check_database", side_effect=probe),
            patch.object(health, "check_onebot_online", side_effect=observe),
            patch.object(health.accounts, "connections_changed", wake),
            patch.object(health, "get_bots", return_value={}),
            patch.object(state, "daily", state.check_if_due),
            patch.object(health, "_DatabaseHealth", return_value=state),
        ):
            health.start()
            try:
                self.assertTrue(await asyncio.to_thread(started.wait, 2))
                wake.set()
                await asyncio.wait_for(observed.wait(), 2)
                snapshot = json.loads((self.directory / "health.json").read_text(encoding="utf-8"))
                self.assertTrue(snapshot["database_ok"])
                self.assertFalse(finished.is_set())
            finally:
                await asyncio.wait_for(health.close(), 2)
            self.assertTrue(finished.is_set())
            self.assertFalse((self.directory / "health.json").exists())
            self.assertFalse((self.directory / "database-integrity.json").exists())
