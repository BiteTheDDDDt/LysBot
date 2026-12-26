"""Diagnostic branches use synthetic provider and gateway failures only."""
import time
import unittest
from unittest.mock import AsyncMock, patch

import httpx
import nonebot

nonebot.init()

from src.plugins.llm_chat import agent_runner, image_generation, news_sources, planner, public_net, tools, tts, web_search
from src.plugins.llm_chat.diagnostics import api_failure


ECHO = "unexpected body from upstream https://test.invalid/file?key=synthetic-query"


class ToolErrorPrivacyTests(unittest.IsolatedAsyncioTestCase):
    def assert_private(self, *values):
        for value in values:
            self.assertNotIn("unexpected body", str(value))
            self.assertNotIn("test.invalid", str(value))
            self.assertNotIn("synthetic-query", str(value))

    async def test_side_effect_error_keeps_status_without_body(self):
        failed = AsyncMock(side_effect=RuntimeError("HTTP 503 " + ECHO))
        with patch.dict(tools.TOOL_FUNCTIONS, {"send_poke": failed}):
            output = await tools.execute_tool("send_poke", {"target_id": "sender"})
        self.assertIn("HTTP 503", output)
        self.assertIn("upstream_unavailable", output)
        self.assert_private(output)

    async def test_gateway_fallback_and_planned_action_return_safe_details(self):
        bot = AsyncMock()
        unsupported = RuntimeError(ECHO)
        unsupported.info = {"retcode": 1404}
        bot.call_api.side_effect = unsupported
        bot.send_group_msg.side_effect = RuntimeError("HTTP 401 " + ECHO)
        with patch.object(tools, "logger") as sink:
            result = await tools._send_poke_once({"group_id": 1, "bot": bot}, 42, "")
        self.assertEqual(result.delivery_status, "unconfirmed")
        self.assertIn("HTTP 401", result)
        self.assert_private(result, sink.mock_calls)
        with patch.object(tools, "send_poke", side_effect=RuntimeError("HTTP 401 " + ECHO)):
            notice = await planner.execute_planned_side_effect(planner.PlannerDecision(action="poke"))
        self.assertIn("HTTP 401", notice)
        self.assert_private(notice)

    async def test_meme_failure_never_relays_qq_diagnostics(self):
        tools.set_meme_context(1, 42, bot=AsyncMock())
        self.addCleanup(tools.clear_meme_context)
        with patch.object(tools, "deliver_once", side_effect=RuntimeError("HTTP 503 " + ECHO)), \
             patch.object(tools, "logger") as sink:
            result = await tools.send_picked_meme({"id": 1, "file_path": __file__})
        self.assertEqual(result.delivery_status, "failed")
        self.assertIn("HTTP 503", result)
        self.assert_private(result, sink.mock_calls)

    async def test_voice_and_image_transport_errors_preserve_cause_only(self):
        client = AsyncMock()
        client.post.side_effect = httpx.ReadTimeout(ECHO)
        with self.assertRaises(tts.TTSGenerationError) as speech:
            await tts._post_with_retries(client, "https://test.invalid", headers={}, body={})
        with patch.object(public_net, "fetch_pinned_bytes", side_effect=httpx.ReadTimeout(ECHO)):
            with self.assertRaises(image_generation.ImageGenerationError) as image:
                await image_generation._download_remote_image("https://test.invalid", client)
        for error in (speech.exception, image.exception):
            self.assertEqual(api_failure(error, operation="test")["code"], "timeout")
            self.assertIsInstance(error.__cause__, httpx.ReadTimeout)
            self.assert_private(error)

    def test_provider_finish_and_mime_fields_are_not_error_messages(self):
        with self.assertRaises(tts.TTSGenerationError) as speech:
            tts._extract_audio({"candidates": [{"finishReason": ECHO}]})
        with self.assertRaises(tts.TTSGenerationError) as media:
            tts._audio_to_wav(b"test", ECHO)
        self.assertEqual(api_failure(speech.exception, operation="test")["code"], "empty_audio")
        self.assert_private(speech.exception, media.exception)

    async def test_page_errors_do_not_repeat_upstream_text_and_cursor_errors_remain_actionable(self):
        run = agent_runner.AgentRunner()
        run.memory_path = None
        run.sources["w:1"] = {"input_url": True, "url": "https://test.invalid", "created_at": time.time()}
        self.addCleanup(agent_runner.current_run.reset, agent_runner.current_run.set(run))
        with patch.object(news_sources, "fetch_public_page", side_effect=ValueError(ECHO)):
            result = await web_search.read("w:1")
        self.assertEqual(result["error"]["code"], "page_invalid_response")
        self.assert_private(result)
        run.sources["w:1"].update(body="known text", content_hash="hash")
        cursor = await web_search.read("w:1", cursor="wrong")
        self.assertEqual(cursor["error"]["code"], "invalid_cursor")
