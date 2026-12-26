import asyncio
import unittest
from unittest.mock import AsyncMock, patch

import nonebot

nonebot.init()

from src.plugins.llm_chat import agent_runner


class SharedReadsTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(patch.object(agent_runner, "_runtime_path", None))
        self.run_turn = agent_runner.AgentRunner("group_7")
        self.enterContext(patch.object(agent_runner, "READ_TOOLS", {"extension"}))

    async def test_plain_extension_replies_are_not_evidence_objects(self):
        for i, value in enumerate(('3', 'null', '["a","b"]', 'true', 'no results')):
            result = await self.run_turn.execute("extension", '{"index":%d}' % i, AsyncMock(return_value=value))
            self.assertEqual(result, value)
        self.assertFalse(self.run_turn.evidence)

    async def test_same_read_is_shared_even_with_reordered_keys(self):
        started, ready = asyncio.Event(), asyncio.Event()

        async def read(name, args):
            started.set()
            await ready.wait()
            return '["first"]'

        execute = AsyncMock(side_effect=read)
        first = asyncio.create_task(self.run_turn.execute("extension", '{"a":1,"b":2}', execute))
        await asyncio.wait_for(started.wait(), 2)
        second, cancelled = [asyncio.create_task(self.run_turn.execute("extension", '{"b":2,"a":1}', execute))
                             for _ in range(2)]
        await asyncio.sleep(0)
        cancelled.cancel()
        ready.set()
        with self.assertRaises(asyncio.CancelledError):
            await cancelled
        self.assertEqual(await asyncio.gather(first, second), ['["first"]'] * 2)
        execute.assert_awaited_once()
        self.assertFalse(self.run_turn._pending_reads)

    async def test_failure_does_not_poison_retry_or_another_turn(self):
        read = AsyncMock(side_effect=[ValueError("no result"), "first", "second"])
        with self.assertRaises(ValueError):
            await self.run_turn.execute("extension", "{}", read)
        self.assertEqual(await self.run_turn.execute("extension", "{}", read), "first")
        self.assertEqual(await agent_runner.AgentRunner("group_7").execute("extension", "{}", read), "second")
