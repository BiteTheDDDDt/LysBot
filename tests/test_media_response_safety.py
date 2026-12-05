import json
import unittest
from copy import deepcopy
from unittest.mock import AsyncMock, patch

import nonebot

nonebot.init()

from src.plugins.llm_chat import image_generation, tools, tts
from src.plugins.llm_chat.config import config
from src.plugins.llm_chat.reply_policy import enforce_reply_budget
from src.plugins.llm_chat.response_safety import INVALID_REPLY, is_tool_call_text
from src.plugins.llm_chat.utils import clean_response


class MediaPreflightTests(unittest.IsolatedAsyncioTestCase):
    def tearDown(self):
        tools.clear_image_context()
        tools.clear_voice_context()

    def test_schema_limits_follow_config_without_mutating_shared_definitions(self):
        original = deepcopy(tools.MEDIA_CHAT_TOOLS)
        for limit in (1000, 123):
            with patch.object(config, "image_gen_max_prompt_chars", limit), patch.object(config, "google_tts_max_chars", limit):
                for name, field in (("generate_image", "prompt"), ("send_voice", "text")):
                    schema = tools.get_chat_tools(name)[-1]["function"]["parameters"]["properties"][field]
                    self.assertEqual(schema["maxLength"], limit)
                    self.assertEqual(schema["minLength"], 1)
                    self.assertIn(f"最多 {limit} 字", schema["description"])
        self.assertEqual(tools.MEDIA_CHAT_TOOLS, original)

    async def test_invalid_image_arguments_do_not_generate_send_or_reserve_quota(self):
        bot = AsyncMock()
        tools.set_image_context(group_id=None, user_id=42, bot=bot)
        usage = deepcopy(image_generation._daily_usage)
        generate = AsyncMock()
        with patch.dict("os.environ", {"MODEL_IMAGE_GEN": "cliproxyapi:gpt-image-test"}), patch.object(config, "image_gen_max_prompt_chars", 1000), patch.object(image_generation, "generate_image", generate):
            for arguments in ({}, [], {"prompt": " "}, {"prompt": "画" * 1001}, {"prompt": 42}, {"prompt": "漫画", "orientation": "invalid"}, {"prompt": "漫画", "extra": True}):
                with self.subTest(arguments=str(arguments)[:80]):
                    result = await tools.execute_tool("generate_image", arguments)
                    self.assertIsInstance(result, tools.MediaValidationFailure)
        generate.assert_not_awaited()
        bot.send_private_msg.assert_not_awaited()
        self.assertEqual(image_generation._daily_usage, usage)
        self.assertFalse(tools.image_was_sent_this_round())

    async def test_invalid_voice_arguments_do_not_generate_or_send(self):
        bot = AsyncMock()
        tools.set_voice_context(group_id=None, user_id=42, bot=bot)
        generate = AsyncMock()
        with patch.dict("os.environ", {"MODEL_TTS": "google:test-tts"}), patch.object(config, "google_tts_max_chars", 200), patch.object(tts, "generate_speech", generate):
            for arguments in ({}, {"text": " "}, {"text": "说" * 201}, {"text": None}, {"text": "你好", "emotion": []}):
                with self.subTest(arguments=str(arguments)[:80]):
                    self.assertIsInstance(await tools.execute_tool("send_voice", arguments), tools.MediaValidationFailure)
        generate.assert_not_awaited()
        bot.send_private_msg.assert_not_awaited()

    async def test_voice_error_handoff_uses_sanitized_reason(self):
        bot = AsyncMock()
        tools.set_voice_context(group_id=None, user_id=42, bot=bot)
        for detail, expected in (
            (tts.TTSGenerationError("Gemini 没有返回音频：内部响应内容"), "这次语音服务没返回音频。"),
            (tts.TTSContentFilteredError("Gemini 没有返回音频，原因：SAFETY"), "这段被语音服务拦了，没生成音频。"),
        ):
            error = tts.TTSGenerationError("请求失败")
            error.__cause__ = detail
            with self.subTest(detail=detail), patch.dict("os.environ", {"MODEL_TTS": "google:test-tts"}), \
                 patch.object(tts, "generate_speech", AsyncMock(side_effect=error)):
                result = await tools.execute_tool("send_voice", {"text": "你好"})
            self.assertIsInstance(result, tools.MediaExecutionFailure)
            self.assertEqual(str(result), expected)
        bot.send_private_msg.assert_not_awaited()


class ToolTextGuardTests(unittest.TestCase):
    def test_tool_envelopes_are_blocked_before_reply_truncation(self):
        call = {"name": "generate_image", "parameters": {"prompt": "群聊漫画"}}
        for payload in (call, [call], {"function": call}, {"tool_calls": [{"function": call}]}, {"name": "functions.send_voice", "arguments": '{"text":"你好"}'}):
            for fenced in (False, True):
                text = json.dumps(payload, ensure_ascii=False)
                if fenced:
                    text = f"```json\n{text}\n```"
                text += "\nWait, I need to use the actual function call format."
                with self.subTest(text=text):
                    self.assertTrue(is_tool_call_text(text))
                    self.assertEqual(clean_response(text), INVALID_REPLY)
                    self.assertEqual(enforce_reply_budget(text), INVALID_REPLY.rstrip("。"))
        self.assertEqual(clean_response('<think>internal</think>```json\n' + json.dumps(call) + '\n```'), INVALID_REPLY)

    def test_incomplete_tool_json_is_also_blocked(self):
        self.assertTrue(is_tool_call_text('```json\n{"name":"generate_image","parameters":{"prompt":"unfinished'))

    def test_tool_name_tags_with_json_arguments_are_blocked(self):
        leaked = '<send_voice>{"text": "Saro，重音我放在第一个音节上。"}</send_voice>'
        for text in (leaked, f"```\n{leaked}\n```", '<get_group_facts>{"scope":"group"}</get_group_facts>'):
            with self.subTest(text=text):
                self.assertTrue(is_tool_call_text(text))
                self.assertEqual(clean_response(text), INVALID_REPLY)
        for text in (f"调用格式是 {leaked}", "这次用的是 send_voice", '<example>{"text":"你好"}</example>', '<send_voice>语音工具</send_voice>'):
            with self.subTest(text=text):
                self.assertFalse(is_tool_call_text(text))

    def test_invoke_envelope_with_trailing_tool_marker_is_blocked(self):
        leaked = '<invoke name="send_voice">\n<parameter name="text">老吴？</parameter>\n</invoke>\n_tool_calls'
        self.assertTrue(is_tool_call_text(leaked))
        self.assertEqual(clean_response(leaked), INVALID_REPLY)
        self.assertFalse(is_tool_call_text("这个模型用了以下工具格式：\n" + leaked))

    def test_ordinary_json_and_explained_examples_are_not_tool_leaks(self):
        for text in ('{"name":"Alice","age":3}', '{"name":"generate_image","description":"工具名称"}', '```json\n{"result":"ok"}\n```', '下面是调用格式示例：\n```json\n{"name":"generate_image","parameters":{}}\n```', '画面是四格群聊漫画。'):
            with self.subTest(text=text):
                self.assertFalse(is_tool_call_text(text))


if __name__ == "__main__":
    unittest.main()
