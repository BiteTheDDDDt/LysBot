"""API errors must retain actionable codes, not upstream echoes or credentials."""

import json
import unittest
from unittest.mock import patch

import httpx
import nonebot
import openai

nonebot.init()

from src.plugins.llm_chat import llm_logger, native_search, network_retry
from src.plugins.llm_chat.diagnostics import api_failure, error_summary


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
