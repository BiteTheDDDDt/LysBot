"""Exercise the final Chat Completions wire format using the real SDK offline."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import nonebot
from openai import AsyncOpenAI

nonebot.init()

from src.plugins.llm_chat import identity_guard, models, tools
from src.plugins.llm_chat.agent_runner import AgentRunner
from src.plugins.llm_chat.openai_compat import normalize_chat_kwargs


class OpenAICompatibilityTests(unittest.IsolatedAsyncioTestCase):
    async def make_adapter(self, *messages, model="gpt-6.3-astra"):
        requests = []

        async def handle(request):
            self.assertEqual(request.url.path, "/v1/chat/completions")
            message = messages[len(requests)]
            requests.append(json.loads(request.content))
            finish = "tool_calls" if message.get("tool_calls") else "stop"
            return httpx.Response(200, json={
                "id": "test-response", "model": "gpt-6.3-astra", "object": "chat.completion", "created": 1,
                "choices": [{"index": 0, "message": {"role": "assistant", **message}, "finish_reason": finish}],
                "usage": {"prompt_tokens": 6, "completion_tokens": 2, "total_tokens": 8},
            })

        adapter = models.OpenAICompatibleAdapter(
            "openai:" + model, "test-only", "https://example.test/v1", model
        )
        await adapter.client.close()
        adapter.client = AsyncOpenAI(
            api_key="test-only", base_url="https://example.test/v1", max_retries=0,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)),
        )
        self.addAsyncCleanup(adapter.client.close)
        return adapter, requests

    def test_non_reasoning_and_compatible_provider_defaults_remain_intact(self):
        original = {"max_tokens": 40, "top_p": .9}
        for provider, name in [("openai", "gpt-4o"), ("cliproxyapi", "gpt-6.3-astra"), ("openrouter", "o3")]:
            self.assertEqual(normalize_chat_kwargs(provider, name, dict(original)), original)
        for name in ["gpt-5.6-luna", "gpt-6.3-astra", "o1", "o3-mini", "o4-mini"]:
            self.assertEqual(normalize_chat_kwargs("openai", name, original), {"max_completion_tokens": 40})

    async def test_caller_override_cannot_restore_legacy_fields_via_sdk_extra_body(self):
        adapter, requests = await self.make_adapter({"content": "OK"})
        extra = {"max_tokens": 256, "temperature": .7, "reasoning_effort": "low"}
        await adapter.chat([models.Message("user", "hi")], extra_body=extra)
        self.assertEqual(requests[0]["max_completion_tokens"], 256)
        self.assertEqual(requests[0]["reasoning_effort"], "low")
        self.assertNotIn("temperature", requests[0])
        self.assertNotIn("max_tokens", requests[0])
        self.assertIn("max_tokens", extra)

    async def test_tool_followup_preserves_paired_ids_and_usage_but_not_provider_metadata(self):
        call = {"type": "function", "id": "call_test", "function": {"name": "search_web", "arguments": '{"query":"x"}'}}
        adapter, requests = await self.make_adapter(
            {"content": None, "tool_calls": [{**call, "index": 0, "extra_content": {"provider": "private"}}],
             "reasoning_content": "private", "annotations": []},
            {"content": "OK"}, model="gpt-4o",
        )
        messages = [
            models.Message("assistant", "prior", reasoning_details=[{"text": "private"}]),
            models.Message("user", "test", name="user_1"),
        ]
        with patch.object(tools, "execute_tool", AsyncMock(return_value="result")) as execute:
            answer = await adapter.chat(messages, tools_enabled=True)
        execute.assert_awaited_once_with("search_web", {"query": "x"})
        self.assertEqual(answer.usage["total_tokens"], 16)
        self.assertEqual(len(requests), 2)
        for req in requests:
            self.assertEqual(req["max_tokens"], models.config.model_max_tokens)
            self.assertNotIn("private", json.dumps(req["messages"]))
            self.assertEqual(req["messages"][1]["name"], "user_1")
        followup = requests[1]["messages"]
        self.assertEqual(followup[2], {"role": "assistant", "tool_calls": [call]})
        self.assertEqual(followup[3], {"role": "tool", "tool_call_id": "call_test", "content": "result"})
        self.assertTrue(messages[0].reasoning_details)

    async def test_identity_verifier_overrides_only_the_active_budget_field(self):
        adapter, _ = await self.make_adapter()
        client, kwargs, *_ = adapter.prepare_request([models.Message("user", "test")], tools_enabled=True)
        review = SimpleNamespace(memory_path="stub", session_id="group_1", remaining=lambda: 20,
                                 user_question="test", context_questions=[], step=AsyncMock())
        review.step.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="{}"))], usage=None,
        )
        item = {"kind": "messages", "role": "user", "content": "test", "sender_id": 12345, "id": "h:0:messages:1"}
        with (
            patch.object(identity_guard, "HistorySearch") as history,
            patch.object(identity_guard, "_accounts", return_value=({"12345": "test"}, {})),
        ):
            history.return_value.read = AsyncMock(return_value={"status": "ok", "items": [item]})
            await identity_guard.verify_identity(review, "draft", adapter, client, kwargs, refs=[item["id"]])
        sent = review.step.await_args.args[2]
        self.assertNotIn("max_tokens", sent)
        self.assertEqual(sent["max_completion_tokens"], 500)
        self.assertNotIn("tools", sent)
        self.assertEqual(kwargs["max_completion_tokens"], models.config.model_max_tokens)


class OpenAIResponsesTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.requests = []
        self.output = [
            {"type": "reasoning", "id": "rs_1", "encrypted_content": "opaque", "summary": []},
            {"type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
             "phase": "commentary", "content": [{"type": "output_text", "text": "checking", "annotations": []}]},
            {"type": "function_call", "id": "fc_1", "call_id": "call_1", "status": "completed",
             "name": "search_web", "arguments": '{"query":"x"}'},
        ]
        self.adapter = models.OpenAICompatibleAdapter(
            "openai:gpt-6.3-astra", "test-only", "https://example.test/v1", "gpt-6.3-astra",
        )
        await self.adapter.client.close()
        self.adapter.client = AsyncOpenAI(
            api_key="test-only", base_url="https://example.test/v1", max_retries=0,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(self.handle)),
        )
        self.addAsyncCleanup(self.adapter.client.close)

    def handle(self, request):
        self.assertEqual(request.url.path, "/v1/responses")
        self.requests.append(json.loads(request.content))
        return httpx.Response(200, json={
            "id": "resp_1", "model": "gpt-6.3-astra", "object": "response", "created_at": 1,
            "status": "completed", "output": self.output if len(self.requests) == 1 else [
                {"type": "message", "id": "msg_2", "role": "assistant", "status": "completed",
                 "phase": "final_answer", "content": [{"type": "output_text", "text": "OK", "annotations": []}]},
            ],
            "usage": {"input_tokens": 6, "output_tokens": 2, "total_tokens": 8,
                      "input_tokens_details": {"cached_tokens": 3}, "output_tokens_details": {"reasoning_tokens": 1}},
        })

    async def test_stateless_tool_loop_preserves_reasoning_only_on_local_wire(self):
        messages = [models.Message("user", "test", name="alice", images=["/9j/"])]
        runner = AgentRunner("test")
        with (
            patch.object(tools, "execute_tool", AsyncMock(return_value="result")) as execute,
            patch.object(models.config, "llm_max_tool_rounds", 1),
        ):
            await runner.start(messages)
            try:
                answer = await runner.run(self.adapter, messages, None, True, None, True)
            finally:
                await runner.finish("complete")
        execute.assert_awaited_once_with("search_web", {"query": "x"})
        self.assertEqual(answer, "OK")
        self.assertEqual(answer.usage["total_tokens"], 16)
        self.assertEqual(runner.step_metrics[0]["cached_tokens"], 3)
        first, last = self.requests
        self.assertFalse(first["store"])
        self.assertEqual(first["max_output_tokens"], models.config.model_max_tokens)
        self.assertNotIn("max_tokens", first)
        self.assertNotIn("max_completion_tokens", first)
        self.assertFalse(first["tools"][0]["strict"])
        self.assertIn("alice", first["input"][0]["content"][0]["text"])
        self.assertEqual(first["input"][0]["content"][-1]["type"], "input_image")
        self.assertNotIn("tools", last)
        self.assertEqual(last["input"][1:4], self.output)
        self.assertEqual(last["input"][4]["type"], "function_call_output")
        self.assertEqual(last["input"][4]["call_id"], "call_1")
        self.assertNotIn("opaque", json.dumps(runner.transcript))

    async def test_forced_tool_and_cross_provider_history(self):
        client, kwargs, *_ = self.adapter.prepare_request([models.Message("user", "hi")], tools_enabled=True)
        kwargs["tool_choice"] = {"type": "function", "function": {"name": "search_web"}}
        kwargs["messages"].extend([
            {"role": "assistant", "reasoning_content": "private", "tool_calls": [
                {"type": "function", "id": "old", "function": {"name": "other", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "old", "name": "other", "content": "found"},
        ])
        await self.adapter._create_completion(client, kwargs)
        body = self.requests[0]
        self.assertEqual(body["tool_choice"], {"type": "function", "name": "search_web"})
        self.assertEqual([item["call_id"] for item in body["input"][-2:]], ["old", "old"])
        self.assertNotIn("private", json.dumps(body))

    async def test_partial_call_is_never_executed(self):
        self.output[-1]["status"] = "incomplete"
        with patch.object(tools, "execute_tool", AsyncMock()) as execute, self.assertRaises(RuntimeError):
            await self.adapter.chat([models.Message("user", "test")], tools_enabled=True)
        execute.assert_not_awaited()
