"""Protocol tests for the native Decisions endpoint; no SDK or live requests."""

import asyncio
import json
import unittest
from unittest.mock import AsyncMock, patch

import httpx
import nonebot

nonebot.init()

from src.plugins.llm_chat import openai_decisions as decisions
from src.plugins.llm_chat.diagnostics import api_failure
from src.plugins.llm_chat.network_retry import ResponseError

SPEC = "openai:decision-test"
USAGE = {
    "input_tokens": 1450, "output_tokens": 0, "total_tokens": 1450,
    "input_tokens_details": {"cached_tokens": 1024, "cache_write_tokens": 128},
}
ANSWER = {
    "type": "choice", "choice": "reply", "confidence": 0.83, "name": None,
    "probabilities": [{"value": "reply", "probability": 0.92}, {"value": "wait", "probability": 0.08}],
}


class OpenAIDecisionsTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.params = {
            "instructions": "private-instructions", "context": "private-context",
            "options": {"reply": "reply in text", "wait": "more to come"},
            "session_id": "group-test", "caller": "chat:route", "timeout": 5.0,
        }
        self.enterContext(patch.object(decisions.config, "openai_api_key", "test-credential"))
        self.enterContext(patch.object(decisions.config, "openai_base_url", "https://test.invalid/v1/"))
        self.proxy = self.enterContext(patch.object(decisions, "get_provider_proxy", return_value="http://proxy.test"))
        self.start = self.enterContext(patch.object(decisions, "start_call"))
        self.finish = self.enterContext(patch.object(decisions, "finish_call"))
        self.dispatch = AsyncMock(return_value=httpx.Response(200, json={
            "model": "decision-test", "answers": [ANSWER], "usage": USAGE,
        }))
        client = httpx.AsyncClient
        self.client = self.enterContext(patch.object(
            decisions.httpx, "AsyncClient", side_effect=lambda **_: client(transport=httpx.MockTransport(self.dispatch)),
        ))

    async def test_single_native_question_no_input_logging_and_usage(self):
        self.assertEqual(await decisions.choose(SPEC, **self.params), ("reply", 0.83))
        self.proxy.assert_called_once_with("openai")
        self.assertEqual(self.client.call_args.kwargs["proxy"], "http://proxy.test")
        self.assertEqual(self.client.call_args.kwargs["timeout"], 5)
        self.dispatch.assert_awaited_once()
        request = self.dispatch.await_args.args[0]
        self.assertEqual((request.method, str(request.url)), ("POST", "https://test.invalid/v1/decisions"))
        self.assertEqual(request.headers["Authorization"], "Bearer test-credential")
        self.assertEqual(json.loads(request.content), {
            "model": "decision-test", "input": "private-context", "questions": [{
                "type": "choice", "instructions": "private-instructions",
                "choices": [{"value": "reply", "description": "reply in text"},
                            {"value": "wait", "description": "more to come"}],
            }],
        })
        self.start.assert_called_once_with(
            role="participation", model=SPEC, messages=[], caller="chat:route:decision", session_id="group-test",
        )
        self.finish.assert_called_once()
        self.assertEqual(self.finish.call_args.kwargs["usage"], {
            "prompt_tokens": 1450, "completion_tokens": 0, "total_tokens": 1450, "cached_tokens": 1024,
        })
        self.assertNotIn("private", str(self.finish.call_args))

    async def test_disallowed_provider_invalid_choices_or_no_key_never_sent(self):
        with self.assertRaises(ValueError):
            await decisions.choose("cliproxyapi:gpt-6-luna", **self.params)
        for options in ({"reply": "speak"}, ("wait", "wait"), {"reply": "speak", "wait": True},
                        {"reply": "speak", "wait": " "}, {"": "speak", "wait": "later"},
                        {str(i): "test" for i in range(256)}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                await decisions.choose(SPEC, **{**self.params, "options": options})
        with patch.object(decisions.config, "openai_api_key", ""), self.assertRaises(RuntimeError):
            await decisions.choose(SPEC, **self.params)
        self.dispatch.assert_not_awaited()

    async def test_invalid_answers_and_refusal_never_default_to_a_choice(self):
        for answers in (
            [], [None], [ANSWER, ANSWER], [{"type": "refusal"}],
            [{**ANSWER, "type": "score"}], [{**ANSWER, "choice": "private-bad-choice"}],
            *([{**ANSWER, "confidence": value}] for value in (None, True, "0.9", -0.1, 1.01)),
        ):
            with self.subTest(answers=answers):
                self.dispatch.return_value = httpx.Response(200, json={"answers": answers, "usage": USAGE})
                with self.assertRaises(RuntimeError):
                    await decisions.choose(SPEC, **self.params)
                self.assertEqual(self.finish.call_args.kwargs["usage"]["total_tokens"], 1450)
                self.assertIn("error", self.finish.call_args.kwargs)
                self.assertNotIn("private", str(self.finish.call_args))

    async def test_malformed_payload_does_not_leak_or_retry(self):
        for data in (b"private-body", b"[]", b'{"answers":[{"type":"choice","choice":"reply","confidence":NaN}]}'):
            with self.subTest(data=data):
                self.dispatch.return_value = httpx.Response(200, content=data)
                with self.assertRaises((TypeError, RuntimeError)):
                    await decisions.choose(SPEC, **self.params)
                self.assertNotIn("private", str(self.finish.call_args))
        self.assertEqual(self.dispatch.await_count, 3)

    async def test_http_error_retains_code_and_status_without_echo_or_retry(self):
        self.dispatch.return_value = httpx.Response(429, json={
            "error": {"code": "insufficient_quota", "message": "private-message test-credential"},
        })
        with self.assertRaises(ResponseError) as caught:
            await decisions.choose(SPEC, **self.params)
        self.dispatch.assert_awaited_once()
        self.assertEqual(caught.exception.status_code, 429)
        self.assertEqual(api_failure(caught.exception, operation="test")["code"], "quota_exhausted")
        self.assertIs(self.finish.call_args.kwargs["error"], caught.exception)
        self.assertNotIn("private", str(caught.exception))
        self.assertNotIn("test-credential", str(caught.exception))

    async def test_cancellation_propagates_and_is_logged_once(self):
        self.dispatch.side_effect = asyncio.CancelledError()
        with self.assertRaises(asyncio.CancelledError):
            await decisions.choose(SPEC, **self.params)
        self.dispatch.assert_awaited_once()
        self.finish.assert_called_once()
        self.assertIsInstance(self.finish.call_args.kwargs["error"], asyncio.CancelledError)

    async def test_total_timeout_is_bounded_even_if_transport_does_not_enforce_it(self):
        async def hang(request):
            await asyncio.Event().wait()

        self.dispatch.side_effect = hang
        with self.assertRaises(TimeoutError):
            await decisions.choose(SPEC, **{**self.params, "timeout": 0.05})
        self.dispatch.assert_awaited_once()
        self.finish.assert_called_once()
        self.assertIsInstance(self.finish.call_args.kwargs["error"], TimeoutError)
