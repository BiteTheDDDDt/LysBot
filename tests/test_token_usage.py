import json
import os
import sqlite3
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from datetime import datetime
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from scripts import token_usage


class TokenUsageTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "usage #1.db"
        self.start = datetime.fromisoformat("2026-10-20")
        self.end = datetime.fromisoformat("2026-10-22")

    def test_only_complete_cache_measurements_share_a_denominator(self):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("CREATE TABLE llm_usage(ts, role, caller, success, prompt_tokens, completion_tokens, "
                       "total_tokens, usage_known, cached_tokens, api_steps, tool_rounds, context_chars)")
            db.executemany("INSERT INTO llm_usage VALUES(?,?,?,?,?,?,?,?,?,?,?,?)", [
                ("2026-10-19T23:59:59", "chat", "reply", 1, 500, 0, 500, 1, 0, 1, 0, None),
                ("2026-10-20T00:00:00", "planner", "reply", 1, 100, 3, 103, 1, 60, 2, 1, '{"history":42}'),
                ("2026-10-20T00:02:00", "planner", "reply", 1, 50, 1, 51, 1, 0, 1, 0, '{"history":10,"tool":6}'),
                ("2026-10-21T00:00:00", "chat", "reply", 1, 500, 5, 505, 1, None, 1, 0, None),
                ("2026-10-21T00:01:00", "planner", "passive", 0, 10, 0, 10, 0, 1, 2, 0, "bad-json"),
                ("2026-10-22T00:00:00", "chat", "reply", 1, 500, 0, 500, 1, 0, 1, 0, None),
            ])
        result = token_usage.report(self.path, self.start, self.end)
        total = result["totals"]
        self.assertEqual((total["calls"], total["failures"], total["unknown_usage_calls"]), (4, 1, 1))
        self.assertEqual((total["total_tokens"], total["api_steps"], total["tool_rounds"]), (669, 6, 1))
        self.assertEqual((total["cache_calls"], total["cache_prompt_tokens"], total["cache_ratio"]), (2, 150, .4))
        self.assertEqual(total["context_chars"], {"history": 52, "tool": 6})
        self.assertEqual([item["calls"] for item in result["by_caller"]], [1, 2, 1])
        self.assertIsNone(result["by_role"][0]["cache_ratio"])
        self.assertEqual([item["day"] for item in result["by_day"]], ["2026-10-21", "2026-10-20"])

    def test_legacy_database_is_read_only_and_unknown_metrics_remain_null(self):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("CREATE TABLE llm_usage(ts, role, total_tokens)")
            db.execute("INSERT INTO llm_usage VALUES('2020-01-01T00:00:00', 'chat', 0)")
        before = self.path.read_bytes()
        with (
            redirect_stdout(StringIO()) as output,
            patch.dict(os.environ, LLM_CHAT_DATABASE_PATH=str(self.path)),
            patch("sys.argv", ["token_usage.py", "--since", "2020-01-01"]),
        ):
            token_usage.main()
        total = json.loads(output.getvalue())["totals"]
        self.assertEqual(total["unknown_usage_calls"], 1)
        for key in ("cache_ratio", "cached_tokens", "api_steps", "tool_rounds", "context_chars"):
            self.assertIsNone(total[key])
        self.assertEqual(before, self.path.read_bytes())
        missing = self.path.with_name("missing.db")
        with self.assertRaises(sqlite3.OperationalError):
            token_usage.report(missing, self.start, self.end)
        with redirect_stdout(StringIO()) as output, patch("sys.argv", ["token_usage.py", "--db", str(missing)]):
            self.assertEqual(token_usage.main(), 1)
        self.assertEqual(json.loads(output.getvalue())["code"], "usage_unavailable")
        self.assertFalse(missing.exists())
