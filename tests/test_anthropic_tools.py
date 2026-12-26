"""Offline regression tests for the native Anthropic Messages adapter."""
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import nonebot

nonebot.init()

from src.plugins.llm_chat import model_adapters, models, providers, tools
from src.plugins.llm_chat.agent_runner import AgentRunner, current_run
from src.plugins.llm_chat.openai_compat import chat_wire_message
from src.plugins.llm_chat.providers import model_supports_forced_tools
from src.plugins.llm_chat.model_types import _step_tokens


def tool_completion(tool_id="toolu_cross"):
    call = SimpleNamespace(
        id=tool_id, type="function",
        function=SimpleNamespace(name="search_web", arguments='{"query":"cross-provider"}'),
    )
    def model_dump(exclude_none=True):
        return {
            "role": "assistant", "content": None,
            "tool_calls": [{"id": tool_id, "type": "function",
                            "function": {"name": "search_web", "arguments": call.function.arguments}}],
            "_anthropic_content": [{"type": "thinking", "thinking": "private", "signature": "sig"},
                                    {"type": "tool_use", "id": tool_id, "name": "search_web",
                                     "input": {"query": "cross-provider"}}],
            "_anthropic_prefix": "private",
        }
    message = SimpleNamespace(content=None, tool_calls=[call], reasoning_details=None, role="assistant")
    message.model_dump = model_dump
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="tool_calls")], usage=None)


class AnthropicToolsTests(unittest.IsolatedAsyncioTestCase):
    def adapter(self, model_id="claude-sonnet-4-6"):
        return model_adapters.ClaudeAdapter(
            f"anthropic:{model_id}", "test-key", "https://example.test", model_id,
        )

    def test_forced_tool_capability_matrix(self):
        unsupported = (
            "claude-sonnet-5-5", "claude-sonnet-5.6", "claude-opus-5-5", "claude-opus-5.6",
            "claude-fable-5-1", "claude-fable-5.2", "claude-mythos-5-1", "claude-mythos-5.2",
        )
        for model_id in unsupported:
            with self.subTest(model_id=model_id):
                self.assertFalse(model_supports_forced_tools(f"anthropic:{model_id}"))
        for model_id in ("claude-haiku-5-5", "claude-sonnet-4-6"):
            self.assertTrue(model_supports_forced_tools(f"anthropic:{model_id}"))
        self.assertFalse(model_supports_forced_tools(
            "anthropic:claude-sonnet-4-6", {"thinking": {"type": "enabled", "budget_tokens": 4000}},
        ))
        self.assertTrue(model_supports_forced_tools(
            "anthropic:claude-sonnet-4-6", {"thinking": {"type": "adaptive"}},
        ))
        self.assertTrue(model_supports_forced_tools(
            "anthropic:claude-haiku-5-5", {"thinking": {"type": "adaptive"}},
        ))
        with patch.object(providers, "TOOL_UNSUPPORTED_RULES", [("anthropic", "blocked")]):
            self.assertFalse(model_supports_forced_tools("anthropic:blocked-model"))

    def test_request_defaults_and_native_extra_fields(self):
        adapter = self.adapter()
        _, kwargs, _, _, _ = adapter.prepare_request(
            [models.Message("system", "base"), models.Message("user", "hello")],
        )
        self.assertEqual(kwargs["max_tokens"], models.config.model_max_tokens)
        self.assertNotIn("temperature", kwargs)
        self.assertNotIn("top_p", kwargs)
        _, kwargs, _, _, _ = adapter.prepare_request(
            [models.Message("user", "hello")],
            {"thinking": {"type": "adaptive"}, "metadata": {"user_id": "u1"},
             "temperature": 0.2, "max_tokens": 1234, "stop_sequences": ["done"]},
        )
        self.assertEqual(kwargs["thinking"], {"type": "adaptive"})
        self.assertEqual(kwargs["metadata"], {"user_id": "u1"})
        self.assertEqual(kwargs["temperature"], 0.2)
        self.assertEqual(kwargs["max_tokens"], 1234)
        self.assertEqual(kwargs["stop_sequences"], ["done"])

    def test_anthropic_endpoint_defaults_and_prefix_variants(self):
        self.assertEqual(models.config.anthropic_base_url, "https://api.anthropic.com")
        cases = {
            "https://api.anthropic.com": "https://api.anthropic.com/v1/messages",
            "https://api.anthropic.com/v1": "https://api.anthropic.com/v1/messages",
            "https://api.anthropic.com/v1/": "https://api.anthropic.com/v1/messages",
            "https://gateway.example/proxy/v1": "https://gateway.example/proxy/v1/messages",
            "https://gateway.example/anthropic": "https://gateway.example/anthropic/v1/messages",
            "https://gateway.example/anthropic/": "https://gateway.example/anthropic/v1/messages",
        }
        for base_url, expected in cases.items():
            with self.subTest(base_url=base_url):
                self.assertEqual(self.adapter_for_base_url(base_url).messages_url, expected)

    def adapter_for_base_url(self, base_url):
        return model_adapters.ClaudeAdapter(
            "anthropic:claude-sonnet-4-6", "test-key", base_url, "claude-sonnet-4-6",
        )

    def test_tool_schema_and_choice_mapping_and_force_guards(self):
        adapter = self.adapter()
        _, kwargs, _, enabled, selected = adapter.prepare_request(
            [models.Message("system", "instructions"), models.Message("user", "find")],
            tools_enabled=True,
        )
        self.assertTrue(enabled)
        self.assertTrue(selected)
        self.assertEqual(kwargs["tools"][0]["function"]["name"], selected[0]["function"]["name"])
        self.assertEqual(adapter._anthropic_tool_choice("auto"), {"type": "auto"})
        self.assertEqual(adapter._anthropic_tool_choice("required"), {"type": "any"})
        self.assertEqual(adapter._anthropic_tool_choice({"type": "tool", "name": "search_web"}),
                         {"type": "tool", "name": "search_web"})
        for choice in ("required", {"type": "any"}, {"type": "tool", "name": "search_web"}):
            with self.subTest(choice=choice), self.assertRaises(RuntimeError):
                self.adapter("claude-sonnet-5-5").prepare_request(
                    [models.Message("user", "go")], {"tool_choice": choice}, tools_enabled=True,
                )
        with self.assertRaises(RuntimeError):
            adapter.prepare_request([models.Message("user", "go")], required_tool="send_voice")
        with self.assertRaises(RuntimeError):
            adapter.prepare_request([models.Message("user", "go")], tools_enabled=False,
                                    required_tool="send_voice")
        for choice in ("required", {"type": "any"}, {"type": "tool", "name": "search_web"}):
            with self.subTest(tools_disabled_choice=choice), self.assertRaises(RuntimeError):
                adapter.prepare_request([models.Message("user", "go")], {"tool_choice": choice})
        with self.assertRaisesRegex(RuntimeError, "AgentRunner 管理"):
            adapter.prepare_request([models.Message("user", "go")], {"tools": []})
        _, kwargs, _, _, _ = adapter.prepare_request(
            [models.Message("user", "go")],
            {"tool_choice": {"type": "auto", "disable_parallel_tool_use": True}},
            tools_enabled=True,
        )
        self.assertEqual(kwargs["tool_choice"], {"type": "auto", "disable_parallel_tool_use": True})
        self.assertEqual(adapter._anthropic_tool_choice({"type": "none", "disable_parallel_tool_use": True}),
                         {"type": "none"})
        with self.assertRaises(RuntimeError):
            adapter.prepare_request([models.Message("user", "go")],
                                    {"thinking": {"type": "enabled", "budget_tokens": 4096},
                                     "tool_choice": "required"}, tools_enabled=True)

    def test_content_blocks_and_tool_pair_serialization(self):
        adapter = self.adapter()
        blocks = [
            {"type": "thinking", "thinking": "private", "signature": "sig"},
            {"type": "text", "text": "part one"},
            {"type": "text", "text": "part two"},
            {"type": "tool_use", "id": "toolu_1", "name": "search_web", "input": {"query": "q"}},
        ]
        messages = [models.Message("system", "sys"), models.Message("user", "question")]
        _, kwargs, formatted, _, _ = adapter.prepare_request(messages, tools_enabled=True)
        prior = adapter._anthropic_messages(formatted, kwargs["system"], kwargs["tools"])
        prefix = adapter._prefix_digest(kwargs["system"], prior, kwargs["tools"])
        assistant = {"role": "assistant", "content": "part one\npart two",
                     "tool_calls": [{"id": "toolu_1", "type": "function",
                                     "function": {"name": "search_web", "arguments": '{"query":"q"}'}}],
                     "_anthropic_content": blocks, "_anthropic_prefix": prefix}
        wire = adapter._anthropic_messages([*formatted, assistant,
                {"role": "tool", "tool_call_id": "toolu_1", "name": "search_web", "content": "result"}],
                kwargs["system"], kwargs["tools"])
        self.assertEqual(wire[1]["content"], blocks)
        self.assertEqual(wire[2]["role"], "user")
        self.assertEqual(wire[2]["content"][0]["tool_use_id"], "toolu_1")
        self.assertEqual(wire[2]["content"][0]["content"], "result")

    def test_tool_results_are_never_appended_to_an_ordinary_user_message(self):
        adapter = self.adapter()
        messages = [
            {"role": "user", "content": "original request"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "toolu_1", "type": "function", "function": {"name": "search_web", "arguments": "{}"}},
                {"id": "toolu_2", "type": "function", "function": {"name": "search_web", "arguments": "{}"}},
            ]},
            {"role": "tool", "tool_call_id": "toolu_1", "content": "first result"},
            {"role": "tool", "tool_call_id": "toolu_2", "content": "second result"},
        ]
        wire = adapter._anthropic_messages(messages, "", [])
        self.assertEqual(wire[0], {"role": "user", "content": [{"type": "text", "text": "original request"}]})
        self.assertEqual(wire[1]["role"], "assistant")
        self.assertEqual([block["id"] for block in wire[1]["content"]], ["toolu_1", "toolu_2"])
        self.assertEqual(wire[2]["role"], "user")
        self.assertEqual([block["tool_use_id"] for block in wire[2]["content"]], ["toolu_1", "toolu_2"])
        malformed = adapter._anthropic_messages([
            {"role": "user", "content": "ordinary"},
            {"role": "tool", "tool_call_id": "toolu_orphan", "content": "result"},
        ], "", [])
        self.assertEqual(malformed[0]["content"], [{"type": "text", "text": "ordinary"}])
        self.assertEqual(malformed[1]["content"][0]["tool_use_id"], "toolu_orphan")

    def test_changed_prefix_strips_only_thinking_blocks(self):
        adapter = self.adapter()
        blocks = [{"type": "thinking", "thinking": "old", "signature": "sig"},
                  {"type": "redacted_thinking", "data": "opaque"},
                  {"type": "text", "text": "kept"},
                  {"type": "tool_use", "id": "t1", "name": "search_web", "input": {}}]
        assistant = {"role": "assistant", "content": "kept", "tool_calls": [],
                     "_anthropic_content": blocks, "_anthropic_prefix": "stale"}
        wire = adapter._anthropic_messages([assistant], "changed system", [])
        self.assertEqual([block["type"] for block in wire[0]["content"]], ["text", "tool_use"])

    def test_openai_and_anthropic_tool_history_fallback_serialization(self):
        assistant = {"role": "assistant", "content": "checking",
                     "tool_calls": [{"id": "call_1", "type": "function",
                                     "function": {"name": "search_web", "arguments": '{"query":"q"}'}}],
                     "_anthropic_content": [{"type": "thinking", "thinking": "private", "signature": "sig"},
                                             {"type": "text", "text": "checking"},
                                             {"type": "tool_use", "id": "call_1", "name": "search_web",
                                              "input": {"query": "q"}}],
                     "_anthropic_prefix": "private", "_provider_private": "retain-in-local-data"}
        openai_wire = chat_wire_message(assistant)
        self.assertNotIn("_anthropic_content", openai_wire)
        self.assertNotIn("_anthropic_prefix", openai_wire)
        self.assertNotIn("_provider_private", openai_wire)
        adapter = self.adapter()
        anthropic_wire = adapter._anthropic_messages([
            assistant, {"role": "tool", "tool_call_id": "call_1", "name": "search_web", "content": "result"},
        ], "", [])
        self.assertEqual(anthropic_wire[0]["content"][0]["type"], "text")
        self.assertEqual(anthropic_wire[0]["content"][1]["type"], "tool_use")
        self.assertEqual(anthropic_wire[0]["content"][1]["input"], {"query": "q"})
        self.assertEqual(anthropic_wire[1]["content"][0]["tool_use_id"], "call_1")
        for arguments in ("not-json", "[]", "null"):
            with self.subTest(arguments=arguments), self.assertRaises(RuntimeError):
                adapter._anthropic_messages([{
                    "role": "assistant", "content": None, "tool_calls": [{
                        "id": "call_bad", "function": {"name": "search_web", "arguments": arguments},
                    }],
                }], "", [])

    async def test_text_blocks_are_joined_and_thinking_only_is_rejected(self):
        adapter = self.adapter()
        _, kwargs, _, _, _ = adapter.prepare_request([models.Message("user", "hi")])

        class FakeResponse:
            status_code = 200
            def __init__(self, content): self.content = content
            def raise_for_status(self): pass
            def json(self): return {"content": self.content, "stop_reason": "end_turn"}

        class FakeHTTP:
            def __init__(self, content): self.content = content
            async def __aenter__(self): return self
            async def __aexit__(self, *args): return False
            async def post(self, url, **request): return FakeResponse(self.content)

        response = [{"type": "thinking", "thinking": "private", "signature": "sig"},
                    {"type": "text", "text": ""},
                    {"type": "text", "text": "first"}, {"type": "text", "text": "second"}]
        with patch.object(model_adapters.httpx, "AsyncClient", side_effect=lambda **kw: FakeHTTP(response)):
            completion = await adapter._create_completion(None, kwargs)
        self.assertEqual(completion.choices[0].message.content, "first\nsecond")
        for content in ([{"type": "thinking", "thinking": "private", "signature": "sig"}], []):
            with self.subTest(content=content), patch.object(
                model_adapters.httpx, "AsyncClient", side_effect=lambda **kw: FakeHTTP(content),
            ):
                with self.assertRaisesRegex(RuntimeError, "纯 thinking 或空 content"):
                    await adapter._create_completion(None, kwargs)

    async def test_dynamic_system_and_tool_choice_without_tools(self):
        adapter = self.adapter()
        _, kwargs, _, _, _ = adapter.prepare_request([models.Message("user", "hi")])
        kwargs["messages"] = [
            {"role": "system", "content": "updated system"},
            {"role": "user", "content": "hello"},
        ]
        kwargs["system"] = "stale system"
        requests = []

        class FakeResponse:
            def raise_for_status(self): pass
            def json(self): return {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"}

        class FakeHTTP:
            async def __aenter__(self): return self
            async def __aexit__(self, *args): return False
            async def post(self, url, **request):
                requests.append(request["json"])
                return FakeResponse()

        for choice in ("auto", "none"):
            kwargs["tool_choice"] = choice
            with patch.object(model_adapters.httpx, "AsyncClient", side_effect=lambda **kw: FakeHTTP()):
                await adapter._create_completion(None, kwargs)
            self.assertEqual(requests[-1]["system"], "updated system")
            self.assertNotIn("tool_choice", requests[-1])

        kwargs["messages"] = [{"role": "user", "content": "hello"}]
        kwargs["system"] = "stale system"
        kwargs["tool_choice"] = "auto"
        with patch.object(model_adapters.httpx, "AsyncClient", side_effect=lambda **kw: FakeHTTP()):
            await adapter._create_completion(None, kwargs)
        self.assertNotIn("system", requests[-1])
        self.assertNotIn("tool_choice", requests[-1])

        kwargs["tool_choice"] = "required"
        with self.assertRaisesRegex(RuntimeError, "需要在同一请求中启用 tools"):
            await adapter._create_completion(None, kwargs)

    async def test_anthropic_auto_tool_result_round_trip_and_multiple_rounds(self):
        adapter = self.adapter()
        payloads = []
        blocks = [
            [{"type": "thinking", "thinking": "t1", "signature": "sig1"},
             {"type": "text", "text": "looking"},
             {"type": "tool_use", "id": "toolu_1", "name": "search_web", "input": {"query": "one"}}],
            [{"type": "thinking", "thinking": "t2", "signature": "sig2"},
             {"type": "tool_use", "id": "toolu_2", "name": "search_web", "input": {"query": "two"}}],
            [{"type": "text", "text": "finished"}],
        ]

        class FakeResponse:
            status_code = 200
            def __init__(self, content): self.content = content
            def raise_for_status(self): pass
            def json(self): return {"content": self.content, "stop_reason": "tool_use" if any(
                block["type"] == "tool_use" for block in self.content) else "end_turn",
                "usage": {"input_tokens": 10, "output_tokens": 2,
                          "cache_read_input_tokens": 3, "cache_creation_input_tokens": 4}}

        class FakeHTTP:
            async def __aenter__(self): return self
            async def __aexit__(self, *args): return False
            async def post(self, url, **kwargs):
                payloads.append(kwargs["json"])
                return FakeResponse(blocks[len(payloads) - 1])

        with patch.object(model_adapters.httpx, "AsyncClient", side_effect=lambda **kw: FakeHTTP()), \
             patch.object(tools, "execute_tool", AsyncMock(return_value="result")) as execute:
            answer = await adapter.chat([models.Message("system", "sys"), models.Message("user", "question")],
                                        extra_body={"tool_choice": {
                                            "type": "auto", "disable_parallel_tool_use": True,
                                        }}, tools_enabled=True)
        self.assertEqual(answer, "finished")
        self.assertEqual(len(payloads), 3)
        self.assertEqual(payloads[0]["tool_choice"], {
            "type": "auto", "disable_parallel_tool_use": True,
        })
        second_assistant = next(message for message in payloads[1]["messages"] if message["role"] == "assistant")
        self.assertEqual(second_assistant["content"][-1]["type"], "tool_use")
        self.assertEqual(second_assistant["content"][0]["signature"], "sig1")
        self.assertEqual(second_assistant["content"][-1]["id"], "toolu_1")
        self.assertEqual(second_assistant["content"][-1]["name"], "search_web")
        self.assertTrue(any(block.get("type") == "tool_result" and block.get("tool_use_id") == "toolu_1"
                            for message in payloads[1]["messages"] for block in message.get("content", [])
                            if isinstance(message.get("content"), list)))
        third_assistants = [message for message in payloads[2]["messages"] if message["role"] == "assistant"]
        self.assertEqual(third_assistants[0]["content"][0].get("signature"), "sig1")
        self.assertNotIn("sig2", {block.get("signature") for block in third_assistants[1]["content"]})
        self.assertTrue(all(payload["tool_choice"] == {
            "type": "auto", "disable_parallel_tool_use": True,
        } for payload in payloads))
        execute.assert_awaited()
        self.assertEqual(answer.usage["prompt_tokens"], 51)

    async def test_required_tool_is_named_by_runner_after_auto_first_request(self):
        adapter = self.adapter()
        payloads = []
        responses = [
            {"content": [{"type": "text", "text": "我准备好了"}], "stop_reason": "end_turn"},
            {"content": [{"type": "tool_use", "id": "toolu_voice", "name": "send_voice",
                          "input": {"text": "你好"}}], "stop_reason": "tool_use"},
            {"content": [{"type": "text", "text": "语音已发送"}], "stop_reason": "end_turn"},
        ]

        class FakeResponse:
            status_code = 200
            def __init__(self, data): self.data = data
            def raise_for_status(self): pass
            def json(self): return self.data

        class FakeHTTP:
            async def __aenter__(self): return self
            async def __aexit__(self, *args): return False
            async def post(self, url, **request):
                payloads.append(request["json"])
                return FakeResponse(responses[len(payloads) - 1])

        with patch.object(model_adapters.httpx, "AsyncClient", side_effect=lambda **kw: FakeHTTP()), \
             patch.object(tools, "execute_tool", AsyncMock(return_value="sent")) as execute, \
             patch.object(tools, "voice_was_sent_this_round", return_value=True):
            answer = await adapter.chat([models.Message("user", "发语音")], tools_enabled=True,
                                        required_tool="send_voice", media_followup=True)
        self.assertEqual(answer, "语音已发送")
        self.assertEqual(payloads[0]["tool_choice"], {"type": "auto"})
        self.assertEqual(payloads[1]["tool_choice"], {"type": "tool", "name": "send_voice"})
        self.assertNotIn("tool_choice", payloads[2])
        self.assertTrue(any(block.get("type") == "tool_result" and block.get("tool_use_id") == "toolu_voice"
                            for message in payloads[2]["messages"] for block in message.get("content", [])
                            if isinstance(message.get("content"), list)))
        execute.assert_awaited_once()

    async def test_parallel_mixed_authorization_rejects_the_whole_tool_batch(self):
        adapter = self.adapter()
        response = {
            "content": [
                {"type": "tool_use", "id": "read_1", "name": "search_web", "input": {"query": "q"}},
                {"type": "tool_use", "id": "media_1", "name": "send_voice", "input": {"text": "x"}},
            ],
            "stop_reason": "tool_use",
        }
        class FakeResponse:
            status_code = 200
            def raise_for_status(self): pass
            def json(self): return response
        class FakeHTTP:
            async def __aenter__(self): return self
            async def __aexit__(self, *args): return False
            async def post(self, url, **kwargs): return FakeResponse()
        execute = AsyncMock(return_value="should not execute")
        with patch.object(model_adapters.httpx, "AsyncClient", side_effect=lambda **kw: FakeHTTP()), \
             patch.object(tools, "execute_tool", execute), self.assertRaises(RuntimeError):
            await adapter.chat([models.Message("user", "search and speak")], tools_enabled=True)
        execute.assert_not_awaited()

    async def test_runner_marks_tool_errors_for_anthropic_and_compat_wire_strips_them(self):
        for tool_result in (
            '{"status":"unavailable","error":{"code":"not_found"}}',
            tools.MediaExecutionFailure("delivery failed"),
        ):
            with self.subTest(result=str(tool_result)):
                adapter = self.adapter()
                payloads = []
                responses = [
                    {"content": [{"type": "tool_use", "id": "toolu_err", "name": "search_web",
                                  "input": {"query": "q"}}], "stop_reason": "tool_use"},
                    {"content": [{"type": "text", "text": "finished"}], "stop_reason": "end_turn"},
                ]
                class FakeResponse:
                    status_code = 200
                    def __init__(self, data): self.data = data
                    def raise_for_status(self): pass
                    def json(self): return self.data
                class FakeHTTP:
                    async def __aenter__(self): return self
                    async def __aexit__(self, *args): return False
                    async def post(self, url, **request):
                        payloads.append(request["json"])
                        return FakeResponse(responses[len(payloads) - 1])
                with patch.object(model_adapters.httpx, "AsyncClient", side_effect=lambda **kw: FakeHTTP()), \
                     patch.object(tools, "execute_tool", AsyncMock(return_value=tool_result)):
                    self.assertEqual(await adapter.chat([models.Message("user", "look")], tools_enabled=True),
                                     "finished")
                results = [block for message in payloads[1]["messages"]
                           for block in message.get("content", []) if isinstance(message.get("content"), list)
                           and block.get("type") == "tool_result"]
                self.assertEqual(results[0]["is_error"], True)

        deepseek = model_adapters.OpenAICompatibleAdapter(
            "deepseek:test", "key", "https://deepseek.test/v1", "test",
        )
        sdk_response = SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content="ok", tool_calls=None), finish_reason="stop",
        )], usage=None)
        create = AsyncMock(return_value=sdk_response)
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        await deepseek._create_completion(client, {"model": "test", "messages": [
            {"role": "assistant", "content": "prior", "_anthropic_content": [],
             "_anthropic_prefix": "secret", "reasoning_content": "keep reasoning",
             "reasoning_details": [{"text": "keep details"}]},
            {"role": "tool", "tool_call_id": "toolu_err", "content": "failed", "_is_error": True},
        ]})
        sent = create.await_args.kwargs["messages"]
        self.assertNotIn("_anthropic_content", sent[0])
        self.assertNotIn("_anthropic_prefix", sent[0])
        self.assertIn("reasoning_content", sent[0])
        self.assertIn("reasoning_details", sent[0])
        self.assertNotIn("_is_error", sent[1])

    def test_step_tokens_reads_native_cached_tokens_and_preserves_zero(self):
        self.assertEqual(_step_tokens({"usage": {"cached_tokens": 8}})["cached_tokens"], 8)
        self.assertEqual(_step_tokens({"usage": {"cached_tokens": 0}})["cached_tokens"], 0)
        self.assertEqual(_step_tokens({"usage": {"prompt_tokens_details": {"cached_tokens": 5}}})[
            "cached_tokens"], 5)
        self.assertIsNone(_step_tokens({"usage": {}})["cached_tokens"])

    async def test_forced_candidate_filter_preserves_fallback_attempt_and_count(self):
        manager = models.ModelManager()
        primary = "anthropic:claude-sonnet-5-5"
        fallback = "anthropic:claude-sonnet-4-6"
        adapter = SimpleNamespace(
            model_name=fallback,
            chat=AsyncMock(return_value=models.ChatResponse("done")),
        )
        with patch.object(manager, "_resolve_candidates", return_value=(primary, [primary, fallback])), \
             patch.object(manager, "get_or_build_adapter", return_value=adapter):
            result = await manager._chat_impl(
                [models.Message("user", "send it")], None, "planner", "test", "_unknown_",
                True, "send_voice", True, tools_enabled=True,
            )
        self.assertEqual(result.primary_spec, primary)
        self.assertEqual(result.model_spec, fallback)
        self.assertEqual(result.fallback_attempt, 1)
        self.assertEqual(result.candidate_count, 2)
        adapter.chat.assert_awaited_once()

    async def test_model_manager_runner_fallbacks_rebuild_history_both_directions(self):
        manager = models.ModelManager()
        deepseek_kwargs = []
        anthropic_payloads = []

        class DeepSeekCreate:
            async def create(self, **kwargs):
                deepseek_kwargs.append(kwargs)
                message = SimpleNamespace(content="DeepSeek finished", tool_calls=None)
                return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")], usage=None)

        class FakeAnthropicResponse:
            status_code = 200
            def raise_for_status(self): pass
            def json(self): return {"content": [{"type": "text", "text": "Claude finished"}], "stop_reason": "end_turn"}

        class FakeAnthropicHTTP:
            async def __aenter__(self): return self
            async def __aexit__(self, *args): return False
            async def post(self, url, **kwargs):
                anthropic_payloads.append(kwargs["json"])
                return FakeAnthropicResponse()

        async def run_fallback(source_name, target_name):
            messages = [models.Message("system", "system"), models.Message("user", "search")]
            runner = AgentRunner("_unknown_", budget=120)
            await runner.start(messages)
            token = current_run.set(runner)
            try:
                if source_name == "anthropic":
                    source = self.adapter()
                    source.model_name = "anthropic:claude-sonnet-4-6"
                    source_call = AsyncMock(side_effect=[tool_completion(), RuntimeError("provider failed")])
                    source._create_completion = source_call
                else:
                    source = model_adapters.OpenAICompatibleAdapter(
                        "deepseek:test", "key", "https://deepseek.test/v1", "test",
                    )
                    source._create_completion = AsyncMock(
                        side_effect=[tool_completion("call_deepseek"), RuntimeError("provider failed")],
                    )
                if target_name == "deepseek":
                    target = model_adapters.OpenAICompatibleAdapter(
                        "deepseek:test", "key", "https://deepseek.test/v1", "test",
                    )
                    target.client = SimpleNamespace(
                        chat=SimpleNamespace(completions=DeepSeekCreate()),
                    )
                else:
                    target = self.adapter()
                adapters = {source_name: source, target_name: target}
                primary = f"{source_name}:test-model"
                backup = f"{target_name}:test-model"
                def get_adapter(spec): return adapters[source_name if spec == primary else target_name]
                with patch.object(manager, "_resolve_candidates", return_value=(primary, [primary, backup])), \
                     patch.object(manager, "get_or_build_adapter", side_effect=get_adapter), \
                     patch.object(tools, "execute_tool", AsyncMock(return_value="cross-provider result")), \
                     patch.object(model_adapters.httpx, "AsyncClient",
                                  side_effect=lambda **kw: FakeAnthropicHTTP()):
                    result = await manager._chat_impl(
                        messages, None, "planner", "fallback-test", "_unknown_", True,
                        None, True, tools_enabled=True,
                    )
                self.assertEqual(result.model_spec, backup)
            finally:
                await runner.finish("complete")
                current_run.reset(token)

        await run_fallback("anthropic", "deepseek")
        sent_messages = deepseek_kwargs[-1]["messages"]
        serialized = repr(sent_messages)
        self.assertIn("tool_calls", serialized)
        self.assertIn("tool_call_id", serialized)
        for field_name in ("_anthropic_content", "_anthropic_prefix", "_is_error"):
            self.assertNotIn(field_name, serialized)

        await run_fallback("deepseek", "anthropic")
        anthropic_history = anthropic_payloads[-1]["messages"]
        assistant = next(message for message in anthropic_history if message["role"] == "assistant")
        tool_result = next(block for message in anthropic_history for block in message.get("content", [])
                           if isinstance(message.get("content"), list) and block.get("type") == "tool_result")
        self.assertEqual(assistant["content"][0]["type"], "tool_use")
        self.assertEqual(assistant["content"][0]["id"], tool_result["tool_use_id"])

    async def test_network_retry_counts_503_and_does_not_retry_400(self):
        adapter = self.adapter()
        calls = []
        class FakeHTTP:
            async def __aenter__(self): return self
            async def __aexit__(self, *args): return False
            async def post(self, url, **kwargs):
                calls.append(url)
                response = httpx.Response(503 if len(calls) <= 2 else 400,
                                          request=httpx.Request("POST", url))
                raise httpx.HTTPStatusError("failed", request=response.request, response=response)
        with patch.object(models.config, "network_max_retries", 1), \
             patch.object(models.config, "network_retry_delay", 0), \
             patch.object(model_adapters.httpx, "AsyncClient", side_effect=lambda **kw: FakeHTTP()):
            with self.assertRaises(RuntimeError):
                await adapter.chat([models.Message("user", "hi")])
        self.assertEqual(len(calls), 2)

        calls.clear()
        class BadRequestHTTP:
            async def __aenter__(self): return self
            async def __aexit__(self, *args): return False
            async def post(self, url, **kwargs):
                calls.append(url)
                response = httpx.Response(400, request=httpx.Request("POST", url))
                raise httpx.HTTPStatusError("bad request", request=response.request, response=response)
        with patch.object(models.config, "network_max_retries", 1), \
             patch.object(models.config, "network_retry_delay", 0), \
             patch.object(model_adapters.httpx, "AsyncClient", side_effect=lambda **kw: BadRequestHTTP()):
            with self.assertRaises(RuntimeError):
                await adapter.chat([models.Message("user", "hi")])
        self.assertEqual(len(calls), 1)

    async def test_stop_reasons_reject_partial_or_paused_answers(self):
        adapter = self.adapter()
        executed = AsyncMock(return_value="should not execute")

        async def reject_response(data, *, choice=None):
            class FakeResponse:
                status_code = 200
                def raise_for_status(self): pass
                def json(self): return data
            class FakeHTTP:
                async def __aenter__(self): return self
                async def __aexit__(self, *args): return False
                async def post(self, url, **kwargs): return FakeResponse()
            with patch.object(model_adapters.httpx, "AsyncClient", side_effect=lambda **kw: FakeHTTP()):
                with self.assertRaises(RuntimeError):
                    await adapter.chat([models.Message("user", "hi")], extra_body=choice,
                                       tools_enabled=True)

        for stop_reason in ("max_tokens", "model_context_window_exceeded", "server_timeout",
                            "refusal", "schema_enforcement_failed", "pause_turn"):
            with self.subTest(stop_reason=stop_reason), patch.object(tools, "execute_tool", executed):
                content = [{"type": "text", "text": "partial"}]
                await reject_response({"content": content, "stop_reason": stop_reason})
                executed.assert_not_awaited()

        valid_tool = {"type": "tool_use", "id": "toolu_partial", "name": "search_web",
                      "input": {"query": "q"}}
        invalid_responses = [
            {"content": [valid_tool], "stop_reason": "end_turn"},
            {"content": [valid_tool, dict(valid_tool)], "stop_reason": "tool_use"},
            *({"content": [{**valid_tool, "input": value}], "stop_reason": "tool_use"}
              for value in ([], False, None, 0, "{}")),
            {"content": [{**valid_tool, "id": ""}], "stop_reason": "tool_use"},
            {"content": [{**valid_tool, "name": " "}], "stop_reason": "tool_use"},
        ]
        for data in invalid_responses:
            with self.subTest(data=data), patch.object(tools, "execute_tool", executed):
                await reject_response(data)
                executed.assert_not_awaited()

        with patch.object(tools, "execute_tool", executed):
            await reject_response({"content": [valid_tool], "stop_reason": "tool_use"},
                                  choice={"tool_choice": "none"})
            executed.assert_not_awaited()

    async def test_images_do_not_mutate_messages_or_emit_empty_text(self):
        adapter = self.adapter()
        message = models.Message("user", "", images=None)
        captured = {}
        async def fake_chat(messages, **kwargs):
            captured["messages"] = messages
            return "ok"
        with patch.object(adapter, "chat", side_effect=fake_chat):
            await adapter.chat_with_images([message], ["/9j/"], tools_enabled=False)
        self.assertIsNone(message.images)
        formatted = model_adapters.OpenAICompatibleAdapter._format_messages(adapter, captured["messages"])
        self.assertEqual([part["type"] for part in formatted[0]["content"]], ["image_url"])


if __name__ == "__main__":
    unittest.main()
