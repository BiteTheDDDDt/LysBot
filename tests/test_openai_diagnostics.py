"""API errors must retain actionable codes, not upstream echoes or credentials."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import nonebot
import openai

nonebot.init()

from src.plugins.llm_chat import agent_runner, llm_logger, models, native_search, network_retry, openai_compat, working_context
from src.plugins.llm_chat.diagnostics import api_failure, error_summary, failure_summary


def sdk_error(kind, status, body, headers=None):
    response = httpx.Response(status, headers=headers, request=httpx.Request("POST", "https://test.invalid"))
    return kind("upstream echoed private-message", response=response, body=body)


class OpenAIDiagnosticsTests(unittest.TestCase):
    def test_sdk_errors_keep_actionable_details_not_raw_echoes(self):
        for role, cause, expected in (
            ("chat", sdk_error(openai.AuthenticationError, 401, {"code": "invalid_api_key"}), "HTTP 401 invalid_api_key"),
            ("planner", sdk_error(openai.BadRequestError, 400, {
                "code": "unsupported_parameter", "param": "max_tokens",
            }), "HTTP 400 unsupported_parameter param=max_tokens"),
            ("search", httpx.ConnectError("https://private.invalid?key=private-message"), "connection_failed"),
        ):
            with self.subTest(role=role), patch.object(llm_logger, "llm_logger") as sink:
                error = RuntimeError(f"API 请求出现错误: {cause}")
                error.__cause__ = cause
                call = llm_logger.start_call(role=role, model="openai:test", messages=[])
                llm_logger.finish_call(call, error=error)
                self.assertIn(expected, sink.log.call_args.kwargs["detail"])
                self.assertNotIn("private", str(sink.mock_calls))
                self.assertNotIn("private", json.dumps(api_failure(error, operation=role)))

    def test_untrusted_metadata_is_not_a_log_escape_hatch(self):
        payload = {"code": "private-message", "param": "private-message"}
        self.assertNotIn("private", error_summary(sdk_error(openai.BadRequestError, 400, payload)))
        with self.assertRaisesRegex(RuntimeError, "request_failed") as caught:
            native_search._terminal_event(json.dumps({"type": "error", **payload}))
        self.assertNotIn("private", str(caught.exception))

    def test_only_redacted_previews_reach_the_logger(self):
        credential = "sk-proj-" + "secret" * 70
        messages = [{"role": "user", "content": credential}]
        with patch.object(llm_logger, "llm_logger") as sink:
            call = llm_logger.start_call(role="planner", model="openai:test", messages=messages)
            llm_logger.finish_call(call, response=credential, tool_calls=[{"query": "Bearer secret-value"}])
        self.assertIn("[REDACTED]", str(sink.mock_calls))
        self.assertNotIn("secret", str(sink.mock_calls))
        self.assertEqual(messages[0]["content"], credential)

    def test_structured_quota_and_retry_hints(self):
        for body in ({"code": "insufficient_quota"}, {"error": {"code": "insufficient_quota"}}):
            error = sdk_error(openai.RateLimitError, 429, body)
            self.assertEqual(api_failure(error, operation="planner")["code"], "quota_exhausted")
            self.assertIsNone(network_retry.retry_delay(error))
        limited = sdk_error(openai.RateLimitError, 429, {"code": "rate_limit_exceeded"}, {"Retry-After": "2"})
        self.assertEqual(network_retry.retry_delay(limited), 2)
        denied = sdk_error(openai.InternalServerError, 503, {}, {"x-should-retry": "false"})
        self.assertIsNone(network_retry.retry_delay(denied))

    def test_bad_header_wrapped_as_sdk_connection_error_does_not_retry(self):
        error = openai.APIConnectionError(request=httpx.Request("POST", "https://test.invalid"))
        error.__cause__ = httpx.LocalProtocolError("Illegal header value: Bearer private-message")
        self.assertIsNone(network_retry.retry_delay(error))
        self.assertIn("invalid_request", error_summary(error))
        self.assertNotIn("private", error_summary(error))

    def test_long_proxy_cooldown_remains_structured_without_echoing_body(self):
        response = httpx.Response(429, json={
            "error": {"code": "model_cooldown", "reset_seconds": 3600, "message": "private-message"},
        })
        error = network_retry.ResponseError.from_http(response)
        self.assertIsNone(network_retry.retry_delay(error))
        self.assertEqual(api_failure(error, operation="search")["retry_after_seconds"], 3600)
        self.assertEqual(error.body, {"code": "model_cooldown", "reset_seconds": 3600})
        self.assertNotIn("private", str(error))

    def test_public_failure_text_keeps_only_status_code_and_classification(self):
        error = RuntimeError("HTTP 403 private upstream text")
        self.assertIn("HTTP 403 access_denied", failure_summary(error))
        self.assertNotIn("private", failure_summary(error))
        error = RuntimeError("arbitrary provider response containing private text")
        self.assertNotIn("private", failure_summary(error))
        self.assertIn("request_failed", failure_summary(error))

    def test_generic_failure_and_log_previews_use_shared_redaction(self):
        secret = "opaque-" * 45
        with patch("src.redaction.runtime_credentials", return_value=(secret,)), patch.object(llm_logger, "llm_logger") as sink:
            call = llm_logger.start_call(role="planner", model="test", messages=[{"role": "tool", "content": secret}])
            llm_logger.finish_call(call, error=RuntimeError(f"unavailable: {secret}"))
            self.assertNotIn("opaque", str(sink.mock_calls))
            self.assertIn("unavailable", str(sink.mock_calls))
            self.assertNotIn("opaque", str(api_failure(ValueError(), operation=f"test:{secret}")))

    def test_retry_headers_do_not_keep_provider_cookies(self):
        error = network_retry.ResponseError.from_http(httpx.Response(
            429, headers={"Retry-After": "7", "Set-Cookie": "private", "X-Api-Key": "private"}, json={},
        ))
        self.assertEqual(network_retry.retry_delay(error), 7)
        self.assertNotIn("private", str(vars(error)))


class ToolDiagnosticsTests(unittest.IsolatedAsyncioTestCase):
    async def test_tool_diagnostics_are_clean_before_replay_and_distinct_from_evidence(self):
        for with_items in (True, False):
            with self.subTest(with_items=with_items):
                run = agent_runner.AgentRunner()
                run.memory_path = None
                payload = {
                    "status": "partial", "error": {"operation": "search", "code": "rate_limited",
                        "message": "服务限流 x-api-key: private", "observed_at": 1, "http_status": 429},
                    "warnings": ["https://example.test?key=private"],
                    "backend_errors": [{"headers": {"Authorization": "private"}}],
                }
                if with_items:
                    payload["items"] = [{"id": "test", "excerpt": "ordinary upstream evidence"}]
                tool = AsyncMock(return_value=json.dumps(payload))
                result = await run.execute("search_web", "{}", tool)
                self.assertNotIn("private", str((result, run.api_errors, run.outcomes, run.cache)))
                self.assertEqual(run.api_errors[-1]["http_status"], 429)
                self.assertIn("rate_limited", result)
                if with_items:
                    self.assertIn("ordinary upstream evidence", result)

    async def test_old_diagnostic_is_scrubbed_before_truncation(self):
        state = {"api_errors": [{"message": "x-api-key: " + "private" * 70, "operation": "vision", "code": "old"}]}
        note = await working_context._details(agent_runner.AgentRunner(), "test", state, 1, "complete", 0, 3000)
        self.assertNotIn("private", str(note))
        self.assertEqual(note["api_errors"][0]["operation"], "vision")

    async def test_unrecognized_responses_status_is_not_echoed(self):
        client = SimpleNamespace(responses=SimpleNamespace(create=AsyncMock(
            return_value=SimpleNamespace(status="private"))))
        with self.assertRaisesRegex(RuntimeError, "status=unknown") as caught:
            await openai_compat.tool_completion(client, {"model": "test", "messages": [], "max_completion_tokens": 5})
        self.assertNotIn("private", str(caught.exception))

    async def test_anthropic_failure_preserves_status_without_request_url_or_payload(self):
        response = httpx.Response(401, json={"error": {"code": "invalid_api_key", "message": "private"}})
        with patch("httpx.AsyncClient") as client:
            client.return_value.__aenter__.return_value.post.return_value = response
            adapter = models.ClaudeAdapter("test", "demo", "https://private.example", "demo")
            with self.assertRaises(network_retry.ResponseError) as caught:
                await adapter.chat([models.Message("user", "hi")])
        self.assertIn("HTTP 401: invalid_api_key", str(caught.exception))
        self.assertNotIn("private", str(caught.exception))
