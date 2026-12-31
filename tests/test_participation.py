"""Failure isolation for the optional participation classifier."""
import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import nonebot

nonebot.init()

from src.plugins.llm_chat import openai_decisions, participation
from src.plugins.llm_chat.config import config
from src.plugins.llm_chat.conversation import TurnSuperseded
from src.plugins.llm_chat.network_retry import ResponseError
from src.plugins.llm_chat.participation import ActionRequest, ChoiceQuestion, LLMBackend, ParticipationRouter


async def stalled(*args, **kwargs):
    await asyncio.Event().wait()


class RouterTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(patch.multiple(
            config, planner_decision_model="openai:gpt-6-luna", openai_api_key="test-key",
            planner_total_timeout=15.0, llm_request_timeout=10,
        ))
        self.native = self.enterContext(patch.object(openai_decisions, "choose", AsyncMock()))
        self.full = AsyncMock(return_value='{"action":"reply","reply_mode":"detailed"}')
        self.planner = LLMBackend(manager=SimpleNamespace(chat=self.full))
        self.router = ParticipationRouter()
        self.request = ActionRequest(
            "full prompt", ("silent", "reply"), "group_7", "planner:proactive",
            ChoiceQuestion("instructions", "sample text", {"silent": "listen", "plan": "defer"}),
        )

    async def route(self):
        return await self.router.decide(self.request, self.planner)

    async def test_disallowed_action_cannot_skip_full_planning(self):
        for choice in ("reply", "tiny", "repeat", "poke", "silent "):
            self.native.return_value = (choice, 1.0)
            self.assertEqual((await self.route())["reply_mode"], "detailed")
        self.assertEqual(self.full.await_count, 5)

    async def test_native_action_provenance_is_distinct_from_a_text_route(self):
        self.request = ActionRequest(
            "full prompt", ("silent", "reply"), "group_7", "planner:example",
            ChoiceQuestion("instructions", "sample text", {"tiny": "reaction", "silent": "listen"},
                           action_map={"tiny": "reply"}),
        )
        self.native.return_value = ("tiny", .92)
        result = await self.route()
        self.assertEqual(result["_stage"], {"spec": "openai:gpt-6-luna", "attempt": 0,
                                            "role": "participation", "decision": True})
        self.full.assert_not_awaited()

    async def test_ordinary_llm_can_serve_the_same_contract_without_decisions(self):
        alternative = SimpleNamespace(chat=AsyncMock(return_value='{"action":"silent"}'))
        self.router = ParticipationRouter(lambda _: ("other", LLMBackend(alternative)))
        self.assertEqual(await self.route(), {"action": "silent"})
        alternative.chat.assert_awaited_once()
        self.native.assert_not_awaited()
        self.full.assert_not_awaited()

    async def test_missing_key_or_misconfigured_provider_stays_on_the_existing_chain(self):
        for spec, key in [("openai:gpt-6-luna", ""), ("cliproxyapi:gpt-6-luna", "test-key"), ("", "test-key")]:
            with patch.multiple(config, planner_decision_model=spec, openai_api_key=key):
                self.assertEqual((await self.route())["reply_mode"], "detailed")
        self.native.assert_not_awaited()
        self.assertEqual(self.full.await_count, 3)

    async def test_quota_failure_falls_back_once_and_only_pauses_classifier_until_recovery(self):
        error = ResponseError("HTTP 429", status_code=429)
        error.body = {"code": "insufficient_quota"}
        self.native.side_effect = [error, ("silent", .99)]
        with patch.object(participation, "time") as clock:
            clock.monotonic.return_value = 10
            self.assertEqual((await self.route())["action"], "reply")
            clock.monotonic.return_value = 200
            self.assertEqual((await self.route())["action"], "reply")
            self.native.assert_awaited_once()
            clock.monotonic.return_value = 311
            self.assertEqual((await self.route())["action"], "silent")
        self.assertEqual(self.full.await_count, 2)
        self.assertEqual(self.native.await_count, 2)

    async def test_slow_classifier_reserves_budget_for_llm(self):
        self.native.side_effect = stalled
        with patch.object(config, "planner_total_timeout", .25):
            answer = await self.route()
        self.assertEqual(answer["action"], "reply")
        self.assertAlmostEqual(self.native.await_args.kwargs["timeout"], .05)
        self.full.assert_awaited_once()

    async def test_classifier_and_planner_share_one_outer_deadline(self):
        self.native.return_value = ("plan", .99)
        self.full.side_effect = stalled
        with patch.object(config, "planner_total_timeout", .1), self.assertRaises(TimeoutError):
            await self.route()
        self.native.assert_awaited_once()
        self.full.assert_awaited_once()

    async def test_cancellation_does_not_trigger_fallback_or_pause(self):
        for exc in (asyncio.CancelledError(), TurnSuperseded()):
            self.native.side_effect = exc
            with self.assertRaises(type(exc)):
                await self.route()
        self.full.assert_not_awaited()
        self.assertEqual(self.native.await_count, 2)

    async def test_session_superseded_during_request_cannot_consume_silence(self):
        self.native.return_value = ("silent", .99)
        with (
            patch.object(participation, "ensure_send_allowed", side_effect=[None, TurnSuperseded()]),
            self.assertRaises(TurnSuperseded),
        ):
            await self.route()
        self.full.assert_not_awaited()

    async def test_complete_planner_failure_propagates_without_replay_or_synthetic_action(self):
        self.native.side_effect = ConnectionError()
        self.full.side_effect = RuntimeError("offline")
        with self.assertRaisesRegex(RuntimeError, "offline"):
            await self.route()
        self.full.assert_awaited_once()
        self.native.assert_awaited_once()
