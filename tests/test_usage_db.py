import asyncio
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import nonebot

nonebot.init()

from src.plugins.llm_chat import llm_logger, models, usage_db
from src.plugins.llm_chat.agent_runner import AgentRunner
from src.plugins.llm_chat.model_types import current_model_call


class UsageLifecycleTests(unittest.TestCase):
    def test_concurrent_recording_survives_restart_on_another_loop(self):
        async def write():
            try:
                await asyncio.gather(*(usage_db.record_usage(
                    session_id="group_1", role="planner", spec="test:model", caller="planner",
                    usage={"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
                    latency_ms=1, success=True,
                ) for _ in range(3)))
            finally:
                await usage_db.close_db()

        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "history.db"
            with patch.object(usage_db, "DB_PATH", path):
                asyncio.run(write())
                asyncio.run(write())
            with closing(sqlite3.connect(path)) as db:
                self.assertEqual(db.execute("SELECT COUNT(*) FROM llm_usage").fetchone()[0], 6)


class UsageDatabaseTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        await usage_db.close_db()
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name) / "history.db"
        self.patcher = patch.object(usage_db, "DB_PATH", self.path)
        self.patcher.start()

    async def asyncTearDown(self):
        await llm_logger.drain_usage_tasks()
        await usage_db.close_db()
        self.patcher.stop()
        self.directory.cleanup()

    async def test_step_totals_belong_to_their_candidate_even_for_nested_vision_and_failure(self):
        outer = llm_logger.start_call(role="planner", model="openai:plan", caller="planner", messages=[])
        run = AgentRunner()
        backend = SimpleNamespace(model_name="openai:test", _create_completion=AsyncMock(side_effect=[
            {"usage": {"prompt_tokens": 10, "completion_tokens": 1, "prompt_tokens_details": {"cached_tokens": 4}}},
            ValueError("failed step"),
            {"usage": {"prompt_tokens": 20, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 8}}},
            {"usage": {"prompt_tokens": 30, "completion_tokens": 3, "prompt_tokens_details": {"cached_tokens": 0}}},
        ]))

        async def vision(*args, **kwargs):
            wire = {"messages": [{"role": "user", "content": "secret"}]}
            await run.step(backend, None, wire)
            await run.step(backend, None, wire)
            # Even if the adapter returns a running total it must not be added again.
            return models.ChatResponse("ok", usage={"prompt_tokens": 60, "completion_tokens": 6, "total_tokens": 66})

        manager = models.model_manager
        token = current_model_call.set(("planner", outer))
        try:
            candidates = ["openai:first", "openai:second"]
            with (
                patch.object(manager, "_resolve_candidates", return_value=(candidates[0], candidates)),
                patch.object(manager, "get_or_build_adapter", return_value=SimpleNamespace(chat_with_images=vision)),
            ):
                await manager._chat_with_images_candidates([], [], caller="vision")
            self.assertIs(current_model_call.get()[1], outer)
            self.assertFalse(outer.steps)
        finally:
            current_model_call.reset(token)
        await llm_logger.drain_usage_tasks()
        db = await usage_db._get_db()
        async with db.execute(
            "SELECT call_id, success, total_tokens, usage_known, cached_tokens, api_steps, tool_rounds, context_chars "
            "FROM llm_usage ORDER BY fallback_attempt"
        ) as cursor:
            first, second = await cursor.fetchall()
        self.assertNotEqual(first[0], second[0])
        self.assertEqual([step["call_id"] for step in run.step_metrics], [first[0]] * 2 + [second[0]] * 2)
        self.assertEqual(first[1:-1], (0, 11, 0, None, 2, 0))
        self.assertEqual(second[1:-1], (1, 55, 1, 8, 2, 0))
        self.assertEqual(json.loads(first[-1]), {"user": 12})
        self.assertNotIn("secret", second[-1])

    async def test_missing_adapter_usage_is_unknown_and_duplicate_finish_is_ignored(self):
        call = llm_logger.start_call(role="chat", model="test:chat", messages=[])
        response = models.ChatResponse("ok")
        llm_logger.finish_call(call, response=response, usage=response.usage)
        llm_logger.finish_call(call, error=RuntimeError("late failure"))
        await llm_logger.drain_usage_tasks()
        db = await usage_db._get_db()
        async with db.execute(
            "SELECT call_id, success, usage_known, cached_tokens, context_chars FROM llm_usage"
        ) as cursor:
            self.assertEqual(await cursor.fetchall(), [(call.call_id, 1, 0, None, None)])

    async def test_fixed_window_is_half_open_and_session_scoped(self):
        db = await usage_db._get_db()
        for session, ts, tokens in (
            ("group_123", "2026-10-19T23:59:59", 100),
            ("group_123", "2026-10-20T00:00:00", 1),
            ("group_123", "2026-10-20T23:59:59", 2),
            ("group_123", "2026-10-21T00:00:00", 100),
            ("group_456", "2026-10-20T12:00:00", 100),
        ):
            await db.execute(
                "INSERT INTO llm_usage(ts,session_id,role,spec,provider,model_id,total_tokens,usage_known) "
                "VALUES(?,?,'chat','test:model','test','model',?,1)", (ts, session, tokens),
            )
        await db.commit()
        result = await usage_db.query_session(
            "group_123", start=datetime(2026, 10, 20), end=datetime(2026, 10, 21),
        )
        self.assertEqual(result["totals"]["calls"], 2)
        self.assertEqual(result["totals"]["total_tokens"], 3)
        self.assertEqual(result["by_spec"][0]["total_tokens"], 3)
        with self.assertRaises(ValueError):
            await usage_db.query_session("group_123", start=datetime(2026, 10, 20))

    async def test_recent_candidates_keep_each_position_and_outcome_across_sessions(self):
        db = await usage_db._get_db()
        start = datetime(2026, 10, 20)  # noqa: DTZ001 - llm_usage stores local wall time.
        first = start.isoformat()
        last = "2026-10-20T00:00:30"
        await db.executemany(
            "INSERT INTO llm_usage(ts,session_id,role,spec,provider,model_id,fallback_attempt,success) "
            "VALUES(?,?,?,?,'test','model',?,?)",
            [
                ("2026-10-19T23:59:59", "group_1", "chat", "test:expired", 0, 1),
                (first, "group_1", "planner", "test:model", 0, 1),
                (first, "group_1", "chat", "test:model", 0, 0),
                (first, "group_1", "chat", "test:model", 0, 1),
                (last, "group_2", "chat", "test:model", 0, 0),
                (last, "group_2", "chat", "test:model", 2, 1),
                (last, "group_2", "chat", "test:model", 0, 1),
                (first, "group_2", "chat", "test:other", 0, 1),
            ],
        )
        await db.commit()
        self.assertEqual(await usage_db.recent_candidates(start), [
            ("chat", "test:model", 0, 1, last),
            ("chat", "test:model", 2, 1, last),
            ("chat", "test:model", 0, 0, last),
            ("chat", "test:other", 0, 1, first),
            ("planner", "test:model", 0, 1, first),
        ])

    async def test_decisions_and_participation_can_share_model_and_position(self):
        db = await usage_db._get_db()
        await db.executemany(
            "INSERT INTO llm_usage(ts,session_id,role,caller,spec,provider,model_id,fallback_attempt,success) "
            "VALUES('2026-10-20T00:00:00','group_7','participation',?,'test:model','test','model',0,1)",
            [("planner:repeat:decision",), ("planner:proactive",)],
        )
        await db.commit()
        rows = await usage_db.recent_candidates(datetime(2026, 10, 20))
        self.assertEqual({row[0] for row in rows}, {"participation", "decision"})

    async def test_missing_usage_is_distinct_from_measured_zero_in_all_aggregates(self):
        for usage, success in (
            (None, True), (None, False),
            ({"completion_tokens": 2}, True),
            ({"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}, True),
            ({"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}, True),
        ):
            await usage_db.record_usage(
                session_id="group_123", role="image_gen", spec="test:image",
                caller="test", usage=usage, latency_ms=1, success=success,
            )
        result = await usage_db.query_session("group_123", "all")
        self.assertEqual(result["totals"]["calls"], 5)
        self.assertEqual(result["totals"]["unknown_usage_calls"], 3)
        self.assertEqual(result["totals"]["total_tokens"], 5)
        self.assertEqual(result["totals"]["completion_tokens"], 4)
        self.assertEqual(result["totals"]["failures"], 1)
        for key in ("by_provider", "by_model", "by_spec", "by_role"):
            self.assertEqual(result[key][0]["unknown_usage_calls"], 3)

    async def test_migration_preserves_old_rows_without_claiming_old_zeroes_are_known(self):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "CREATE TABLE llm_usage(id INTEGER PRIMARY KEY, ts TEXT, session_id TEXT, role TEXT, "
                "spec TEXT, provider TEXT, model_id TEXT, caller TEXT, prompt_tokens INTEGER, "
                "completion_tokens INTEGER, total_tokens INTEGER, latency_ms INTEGER, "
                "success INTEGER, fallback_attempt INTEGER)"
            )
            for tokens in (0, 4):
                db.execute(
                    "INSERT INTO llm_usage VALUES(NULL,'2026-10-20','group_123','chat','test:model',"
                    "'test','model','test',?,0,?,1,1,0)", (tokens, tokens),
                )
        result = await usage_db.query_session("group_123", "all")
        self.assertEqual(result["totals"]["calls"], 2)
        self.assertEqual(result["totals"]["total_tokens"], 4)
        self.assertEqual(result["totals"]["unknown_usage_calls"], 1)
        db = await usage_db._get_db()
        async with db.execute(
            "SELECT call_id, cached_tokens, api_steps, tool_rounds, context_chars FROM llm_usage"
        ) as cursor:
            self.assertEqual(await cursor.fetchall(), [(None,) * 5] * 2)
        await usage_db.close_db()
        result = await usage_db.query_session("group_123", "all")
        self.assertEqual(result["totals"]["unknown_usage_calls"], 1)

    async def test_cancelled_usage_commit_rolls_back_and_releases_writer(self):
        db = await usage_db._get_db()
        with patch.object(db, 'commit', AsyncMock(side_effect=asyncio.CancelledError)):
            with self.assertRaises(asyncio.CancelledError):
                await usage_db.record_usage(session_id='group_123', role='chat', spec='test:model',
                                            caller='test', usage=None, latency_ms=1, success=True)
        self.assertFalse(db.in_transaction)
        with closing(sqlite3.connect(self.path, timeout=0.1)) as other, other:
            other.execute("INSERT INTO llm_usage(ts,session_id,role,spec,provider,model_id) VALUES('now','other','chat','test:model','test','model')")
        result = await usage_db.query_session('group_123', 'all')
        self.assertEqual(result['totals']['calls'], 0)
