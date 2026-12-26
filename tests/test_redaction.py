"""All values are synthetic. Never copy real credentials into test fixtures."""
import json
import unittest
from io import StringIO
from unittest.mock import patch

import nonebot

nonebot.init()

from nonebot import logger
from src.redaction import MASK, credential_values, redact, redact_fields
from src.plugins.llm_chat import logging_setup
from src.plugins.llm_chat.config import config, get_tool_usage_prompt


class RedactionTests(unittest.TestCase):
    def test_opaque_and_url_encoded_values_and_overlapping_secrets(self):
        values = credential_values({
            "PROXY_API_KEY": "opaque+a/b", "ACCESS_TOKEN": "opaque+a",
            "ZHIHU_ACCESS_SECRET": "community secret", "XHS_MCP_TOKEN": "opaque+mcp",
            "MODEL_GENERAL": "provider:model",
        })
        with patch("src.redaction.runtime_credentials", return_value=values):
            text = "opaque+a/b opaque%2Ba%2Fb community+secret opaque+mcp provider:model"
            self.assertEqual(redact(text), f"{MASK} {MASK} {MASK} {MASK} provider:model")

    def test_diagnostics_are_safe_to_filter_more_than_once(self):
        for sample in (
            "Authorization: Bearer hidden",
            "Basic hidden",
            "x-goog-api-key=hidden",
            "https://person:hidden@api.invalid/?key=hidden&http=401",
            "https://example.invalid?q=x&X-Amz-Signature=hidden",
            "api_key: 'hidden value'",
            "OPENAI_API_KEY=hidden",
            "sk-" + "hidden" * 3,
        ):
            with self.subTest(shape=sample.split("hidden")[0]):
                safe = redact(sample)
                self.assertNotIn("hidden", safe)
                self.assertIn(MASK, safe)
                self.assertEqual(redact(safe), safe)
        self.assertEqual(redact("Authorization: Bearer hidden"), "Authorization: " + MASK)
        value = json.dumps({"token": 'hidden "value"', "status": 401})
        self.assertEqual(json.loads(redact(value)), {"token": MASK, "status": 401})

    def test_nested_diagnostic_fields_leave_original_and_numbers_intact(self):
        original = {"error": {"API-Key": "not-for-log", "details": [{"authorization": "unknown"}]},
                    "retryable": False, "http_status": 429}
        safe = redact_fields(original)
        self.assertEqual(safe["error"], {"API-Key": MASK, "details": [{"authorization": MASK}]})
        self.assertIs(safe["retryable"], False)
        self.assertEqual(safe["http_status"], 429)
        self.assertEqual(original["error"]["API-Key"], "not-for-log")

    def test_sink_keeps_stack_locations_without_serializing_raw_exceptions_or_locals(self):
        output = StringIO()
        sink = logger.add(output, format="{message}", diagnose=True, backtrace=True)
        try:
            secret = "fake-private-opaque-token"
            with patch("src.redaction.runtime_credentials", return_value=(secret,)):
                try:
                    try:
                        raise ValueError("private raw cause")
                    except ValueError as cause:
                        raise RuntimeError(f"HTTP 503 {secret}") from cause
                except RuntimeError:
                    logging_setup.general_logger.exception("test request {}", secret)
        finally:
            logger.remove(sink)
        text = output.getvalue()
        self.assertIn("test_redaction.py:", text)
        self.assertIn("HTTP 503", text)
        self.assertNotIn(secret, text)
        self.assertNotIn("private raw cause", text)

    def test_overview_is_not_sent_if_it_contains_a_credential(self):
        secret = "opaque-test-secret"
        with patch("src.plugins.llm_chat.config.runtime_credentials", return_value=(secret,)), \
                patch.object(config, "knowledge_dir", "knowledge"), \
                patch.object(config, "knowledge_overview", "guide " + secret):
            self.assertNotIn(secret, get_tool_usage_prompt())
