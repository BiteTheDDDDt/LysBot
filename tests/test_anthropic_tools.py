"""Offline regression tests for the native Anthropic Messages adapter."""
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import nonebot

nonebot.init()

from src.plugins.llm_chat import identity_guard, model_adapters, models, participation, planner, providers, tools
from src.plugins.llm_chat import anthropic_compat as anthropic, followups, turn_delivery
from src.plugins.llm_chat.followups import Options, Window
from src.plugins.llm_chat.interaction import DecisionTrace
from src.plugins.llm_chat.agent_runner import AgentRunner, current_run
from src.plugins.llm_chat.openai_compat import chat_wire_message
from src.plugins.llm_chat.providers import model_supports_forced_tools
from src.plugins.llm_chat.model_types import OUTPUT_SCHEMA_EXTRA_KEY, _step_tokens
from src.plugins.llm_chat.network_retry import ResponseError
from src.plugins.llm_chat.qq_addressing import MessageTarget, QQAddressing
from src.plugins.llm_chat.reply_policy import ReplyPolicy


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
    def test_group_speakers_are_preserved_in_native_messages(self):
        adapter = self.adapter()
        _, _, formatted, _, _ = adapter.prepare_request([
            models.Message("user", "hello", name="Alice"),
            models.Message("user", "【发言人：Bob】\nhello", name="Alice"),
            models.Message("user", "【发言人：小明】\n你好", name="小明"),
        ])
        self.assertEqual(anthropic.wire_messages(formatted, "", []), [
            {"role": "user", "content": [{"type": "text", "text": "【发言人：Alice】\nhello"}]},
            {"role": "user", "content": [{"type": "text", "text": "【发言人：Alice】\n【发言人：Bob】\nhello"}]},
            {"role": "user", "content": [{"type": "text", "text": "【发言人：小明】\n你好"}]},
        ])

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

    def anthropic_transport(self, handler):
        client = httpx.AsyncClient
        return patch.object(model_adapters.httpx, "AsyncClient", side_effect=lambda **options: client(
            transport=httpx.MockTransport(handler), **options,
        ))

    @staticmethod
    def text_response(value):
        return httpx.Response(200, json={
            "content": [{"type": "text", "text": json.dumps(value, ensure_ascii=False)}],
            "stop_reason": "end_turn",
        })

    async def test_output_config_normalizes_nested_schemas_and_preserves_native_options(self):
        schema = {
            "type": "object",
            "properties": {
                "format": {"type": "string", "minLength": 1},
                "nested": {"type": "array", "maxItems": 2, "items": {"anyOf": [
                    {"type": "object", "properties": {"value": {"type": "integer", "minimum": 1}}},
                    {"type": "null"},
                ]}},
            },
            "required": ["format"], "additionalProperties": True,
        }
        adapter = self.adapter()
        payloads = []

        def endpoint(request):
            payloads.append(json.loads(request.content))
            return self.text_response({"format": "test"})

        with self.anthropic_transport(endpoint):
            for options in (
                {OUTPUT_SCHEMA_EXTRA_KEY: schema, "output_config": {"effort": "low"}},
                {"output_config": {"effort": "low", "format": {"type": "json_schema", "schema": schema}}},
            ):
                await adapter.chat([models.Message("user", "plan")], extra_body=options)

        self.assertEqual(payloads[0], payloads[1])
        self.assertNotIn(OUTPUT_SCHEMA_EXTRA_KEY, payloads[0])
        output_config = payloads[0]["output_config"]
        self.assertEqual(output_config["effort"], "low")
        self.assertEqual(output_config["format"]["type"], "json_schema")
        normalized = output_config["format"]["schema"]
        self.assertIs(normalized["additionalProperties"], False)
        self.assertEqual(normalized["properties"]["format"], {"type": "string"})
        nested = normalized["properties"]["nested"]
        self.assertNotIn("maxItems", nested)
        item = nested["items"]["anyOf"][0]
        self.assertIs(item["additionalProperties"], False)
        self.assertEqual(item["properties"]["value"], {"type": "integer"})
        self.assertIs(schema["additionalProperties"], True)
        self.assertIn("minLength", schema["properties"]["format"])

    async def test_planning_schema_stays_off_openai_and_deepseek_wire(self):
        manager = models.ModelManager()
        for provider in ("openai", "deepseek"):
            with self.subTest(provider=provider):
                spec = f"{provider}:test"
                adapter = models.OpenAICompatibleAdapter(spec, "key", "https://example.test/v1", "test")
                self.addAsyncCleanup(adapter.client.close)
                sdk_answer = SimpleNamespace(choices=[SimpleNamespace(
                    message=SimpleNamespace(content='{"action":"silent"}'), finish_reason="stop",
                )], usage=None)
                sdk = AsyncMock(return_value=sdk_answer)
                client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=sdk)))
                client.with_options = lambda **_: client
                with (
                    patch.object(adapter, "client", client),
                    patch.object(manager, "_resolve_candidates", return_value=(spec, [spec])),
                    patch.object(manager, "get_or_build_adapter", return_value=adapter),
                ):
                    await manager.chat([models.Message("user", "plan")], role="planner",
                                       output_schema={"type": "object"})
                    await adapter.chat([models.Message("user", "plan")],
                                       extra_body={OUTPUT_SCHEMA_EXTRA_KEY: {"type": "object"}})
                self.assertEqual(sdk.await_count, 2)
                for call in sdk.await_args_list:
                    for options in (call.kwargs, call.kwargs.get("extra_body", {})):
                        self.assertNotIn(OUTPUT_SCHEMA_EXTRA_KEY, options)
                        self.assertNotIn("output_config", options)

    async def test_output_config_proxy_downgrade_retries_once_and_caches(self):
        errors = (
            {"error": {"message": "output_config is not supported"}},
            {"error": "unknown field: format"},
            {"error": "format is not supported by this endpoint"},
            {"error": "unrecognized request argument supplied: output_config"},
            {"error": "json_schema is not supported"},
            {"detail": [{"loc": ["body", "output_config", "format"], "type": "extra_forbidden",
                         "msg": "Extra inputs are not permitted"}]},
        )
        for error in errors:
            with self.subTest(error=error):
                adapter = self.adapter()
                requests = []

                def endpoint(request):
                    requests.append(json.loads(request.content))
                    if len(requests) == 1:
                        return httpx.Response(400, json=error)
                    return self.text_response({"action": "reply"})

                with self.anthropic_transport(endpoint):
                    for _ in range(2):
                        answer = await adapter.chat(
                            [models.Message("user", "plan")], tools_enabled=True,
                            extra_body={OUTPUT_SCHEMA_EXTRA_KEY: {"type": "object"}},
                        )
                        self.assertEqual(json.loads(answer), {"action": "reply"})
                first, retry, cached = requests
                self.assertIn("output_config", first)
                self.assertEqual(retry, {k: v for k, v in first.items() if k != "output_config"})
                self.assertEqual(cached, retry)
                self.assertEqual(retry["tool_choice"], {"type": "auto"})

    async def test_output_config_does_not_retry_unrelated_400s_or_a_second_rejection(self):
        schema_extra = {OUTPUT_SCHEMA_EXTRA_KEY: {"type": "object"}}
        for extra, error in (
            (schema_extra, "unknown field: max_tokens"),
            (schema_extra, "invalid image format not supported"),
            (schema_extra, "json_schema has invalid properties"),
            ({}, "output_config is not supported"),
        ):
            with self.subTest(extra=extra, error=error):
                adapter = self.adapter()
                requests = []

                def endpoint(request):
                    requests.append(request)
                    return httpx.Response(400, json={"error": error})

                with self.anthropic_transport(endpoint), self.assertRaises(ResponseError):
                    _, kwargs, *_ = adapter.prepare_request([models.Message("user", "plan")], extra)
                    await adapter._create_completion(None, kwargs)
                self.assertEqual(len(requests), 1)
                self.assertFalse(adapter._output_config_unsupported)

        adapter = self.adapter()
        requests = []

        def reject_both(request):
            requests.append(json.loads(request.content))
            return httpx.Response(400, json={"error": "output_config is not supported"})

        with self.anthropic_transport(reject_both), self.assertRaises(ResponseError):
            _, kwargs, *_ = adapter.prepare_request([models.Message("user", "plan")], schema_extra)
            await adapter._create_completion(None, kwargs)
        self.assertEqual(len(requests), 2)
        self.assertNotIn("output_config", requests[-1])
        self.assertFalse(adapter._output_config_unsupported)

    async def test_participation_plans_send_schemas_for_repeat_idle_group_and_private(self):
        manager = models.ModelManager()
        adapter = self.adapter("claude-sonnet-5-5")
        spec = adapter.model_name
        candidate = MessageTarget(91, 12345, "接着问", origin="current")
        anchor = Window(float("inf"), "上轮")
        followup = Options.collect([(12345, (anchor,))])
        newer = Window(float("inf"), "本轮", answer_source_id=88, thread=anchor.thread)
        batch = Options.collect([(23456, (anchor,)), (12345, (newer,))])
        cases = (
            ("repeat", {}, {"action": "repeat", "reason": "接梗"}, {"action", "reason"}),
            ("idle", {"trigger_kind": "idle", "idle_meme_available": False},
             {"action": "reply", "reason": "想分享", "parts": [{"type": "text"}]},
             {"action", "reason", "parts", "reply_mode"}),
            ("followup", {"is_direct": False, "followup": followup,
                          "current_targets": (candidate,)},
             {"action": "reply", "reason": "正在追问", "parts": [{"type": "text"}],
              "reply_hint": [91], "audience_user_ids": [12345], "requested_format": "forward",
              "responding_to": "bot"},
             {"action", "reason", "parts", "reply_mode", "topic_state", "wait_seconds", "route",
              "poke_target_id", "requested_format", "reply_hint", "reply_to_message_id",
              "audience_user_ids", "mention_user_ids", "handoff_user_ids", "responding_to"}),
            ("batch", {"is_direct": False, "followup": batch},
             {"action": "reply", "reason": "第二人追问了新回复", "parts": [{"type": "text"}],
              "responding_to": "B1", "requests": ["M2"]},
             {"action", "reason", "parts", "reply_mode", "topic_state", "wait_seconds", "poke_target_id",
              "requested_format", "responding_to", "requests"}),
            ("private", {"group_id": 0, "session_id": "user_1"},
             {"action": "reply", "reason": "回答", "parts": [{"type": "text"}]},
             {"action", "reason", "parts", "reply_mode", "topic_state"}),
            ("proactive", {"mode": "proactive", "is_direct": False},
             {"action": "silent", "reason": "旁听", "parts": []},
             {"action", "reason", "parts", "reply_mode", "topic_state", "wait_seconds", "route", "poke_target_id"}),
        )
        with (
            patch.object(manager, "_resolve_candidates", return_value=(spec, [spec])),
            patch.object(manager, "get_or_build_adapter", return_value=adapter),
            patch.object(planner, "participation_router", participation.ParticipationRouter(lambda _: None)),
            patch.object(planner.memory_manager, "get_recent_session_messages", AsyncMock(return_value=[])),
            patch.object(planner.memory_manager, "self_context", AsyncMock(return_value="")),
            patch("src.plugins.llm_chat.proactive.proactive_manager.get_recent_targets", return_value=[]),
        ):
            for kind, options, answer, fields in cases:
                with self.subTest(kind=kind):
                    requests = []

                    def endpoint(request):
                        requests.append(json.loads(request.content))
                        return self.text_response(answer)

                    with self.anthropic_transport(endpoint):
                        if kind == "repeat":
                            decision = await planner.plan_repeat(group_id=7, text="原文", recent_context="上下文")
                        else:
                            defaults = {"session_id": "group_7", "group_id": 7, "current_message": "你好"}
                            decision = await planner.plan_chat_action(**(defaults | options))

                    self.assertEqual(decision.action, answer["action"])
                    self.assertEqual(decision.reason, answer["reason"])
                    payload, = requests
                    self.assertNotIn("tools", payload)
                    self.assertNotIn("tool_choice", payload)
                    schema = payload["output_config"]["format"]["schema"]
                    self.assertEqual(set(schema["properties"]), fields)
                    actions = {
                        "repeat": ("repeat", "silent"), "idle": ("silent", "reply"), "private": ("reply", "close"),
                    }.get(kind, (*planner.CHAT_ACTIONS, "poke"))
                    self.assertEqual(schema["properties"]["action"]["enum"], list(actions))
                    if kind == "idle":
                        self.assertEqual(schema["properties"]["parts"]["items"]["properties"]["type"]["enum"], ["text"])
                    if kind == "followup":
                        self.assertIn("responding_to", schema["required"])
                        self.assertEqual(schema["properties"]["responding_to"]["enum"], ["bot", "other", "unclear"])
                        self.assertIs(decision.followup_anchor, anchor)
                        self.assertEqual(decision.reply_hint, (candidate,))
                        self.assertEqual(decision.addressing.audience, (12345,))
                        self.assertEqual(decision.requested_format, "forward")
                    if kind == "batch":
                        self.assertTrue({"responding_to", "requests"} <= set(schema["required"]))
                        self.assertEqual(schema["properties"]["responding_to"]["enum"],
                                         ["B1", "B2", "other", "unclear"])
                        self.assertEqual(schema["properties"]["requests"]["items"]["enum"], ["M1", "M2"])
                        self.assertIs(decision.followup_anchor, newer)
                        self.assertEqual(decision.request_indices, (1,))
                        self.assertEqual(decision.route, "plan")
                    if kind == "proactive":
                        self.assertEqual(schema["properties"]["poke_target_id"]["enum"], ["sender"])

    async def test_native_followup_decline_never_forces_media_or_renders_text(self):
        manager = models.ModelManager()
        adapter = self.adapter()
        bodies = []

        def endpoint(request):
            bodies.append(json.loads(request.content))
            return self.text_response({
                "response_mode": "social", "content": "", "verify_group_identity": False,
                "should_reply": False, "answer_draft": "", "reply_requirements": [],
                "reply_mode": "sentence", "text_parts": 0,
            })

        with (
            self.anthropic_transport(endpoint),
            patch.object(manager, "_resolve_candidates", return_value=(adapter.model_name, [adapter.model_name])),
            patch.object(manager, "get_or_build_adapter", return_value=adapter),
            patch.object(planner.memory_manager, "self_context", AsyncMock(return_value="")),
            patch.object(tools, "execute_tool", AsyncMock()) as execute,
        ):
            answer = await manager.run_turn(
                [models.Message("user", "说给其他人听的")], session_id="group_7", required_tool="send_voice",
                reply_policy=ReplyPolicy(implicit_followup=True),
            )
        self.assertEqual(answer, "")
        self.assertFalse(answer.agent_run.should_reply)
        self.assertEqual(len(bodies), 1)
        self.assertIn("should_reply", bodies[0]["output_config"]["format"]["schema"]["required"])
        execute.assert_not_awaited()

    async def test_proactive_execution_keeps_schema_after_tools_and_renders_an_approved_reply(self):
        manager = models.ModelManager()
        adapter = self.adapter("claude-sonnet-5-5")
        spec = adapter.model_name
        answer = {
            "response_mode": "factual", "verify_group_identity": False, "content": "查到正在维护",
            "should_reply": True, "reply_requirements": ["交代进度"], "reply_mode": "sentence",
            "reply_format": "text", "text_parts": 1, "answer_draft": "",
            "addressing": None, "requested_image_from": None,
        }
        for round_limit in (2, 3):
            with self.subTest(round_limit=round_limit):
                requests = []

                def endpoint(request):
                    requests.append(json.loads(request.content))
                    if len(requests) <= 2:
                        n = len(requests)
                        return httpx.Response(200, json={"content": [{
                            "type": "tool_use", "id": f"toolu_{n}", "name": "search_web", "input": {"query": f"q{n}"},
                        }], "stop_reason": "tool_use"})
                    return self.text_response(answer)

                renderer = SimpleNamespace(chat=AsyncMock(return_value="还在维护呢"))
                with (
                    self.anthropic_transport(endpoint),
                    patch.object(models.config, "llm_max_tool_rounds", round_limit),
                    patch.object(manager, "_resolve_candidates", side_effect=lambda *, role, **_: (
                        (spec, [spec]) if role == "planner" else ("openai:test", ["openai:test"])
                    )),
                    patch.object(manager, "get_or_build_adapter", side_effect=lambda name: (
                        adapter if name == spec else renderer
                    )),
                    patch.object(planner.memory_manager, "self_context", AsyncMock(return_value="")),
                    patch.object(tools, "execute_tool", AsyncMock(return_value="正在维护")) as execute,
                ):
                    result = await manager.run_turn(
                        [models.Message("system", "按角色口吻表达"), models.Message("user", "现在什么进度")],
                        session_id="group_7", caller="proactive:speak",
                        reply_policy=ReplyPolicy(scene="proactive", addressing=QQAddressing()),
                    )

                self.assertEqual(result, "还在维护呢")
                self.assertIs(result.agent_run.should_reply, True)
                self.assertEqual(result.agent_run.planning_result, answer["content"])
                self.assertEqual(execute.await_count, 2)
                renderer.chat.assert_awaited_once()
                self.assertIsNone(renderer.chat.await_args.kwargs["extra_body"])
                first, second, final = requests
                self.assertTrue(first["tools"])
                self.assertEqual(first["tool_choice"], {"type": "auto"})
                self.assertEqual(second["tool_choice"], {"type": "auto"})
                self.assertEqual(final.get("tool_choice"), {"type": "auto"} if round_limit == 3 else None)
                self.assertEqual(first["output_config"], second["output_config"])
                self.assertEqual(second["output_config"], final["output_config"])
                schema = final["output_config"]["format"]["schema"]
                self.assertIn("should_reply", schema["required"])
                self.assertIs(schema["properties"]["addressing"]["additionalProperties"], False)
                self.assertEqual(schema["properties"]["text_parts"]["enum"], [0, 1, 2])
                self.assertEqual(schema["properties"]["requested_image_from"]["type"], ["integer", "string", "null"])
                result_ids = [block["tool_use_id"] for message in final["messages"] for block in message["content"]
                              if block["type"] == "tool_result"]
                self.assertEqual(result_ids, ["toolu_1", "toolu_2"])

    async def test_native_chat_fallback_records_the_actual_producer_and_one_receipt(self):
        manager = models.ModelManager()
        adapter = self.adapter()
        primary = adapter.model_name
        backup = "openai:test"
        renderer = SimpleNamespace(chat=AsyncMock(return_value="去北门"))
        plan = {
            "response_mode": "social", "verify_group_identity": False, "content": "改去北门",
            "should_reply": True, "reply_requirements": [], "reply_mode": "sentence",
            "reply_format": "text", "text_parts": 1, "answer_draft": "",
        }
        attempts = []

        def endpoint(request):
            payload = json.loads(request.content)
            attempts.append(payload)
            if "tools" in payload:
                return self.text_response(plan)
            return httpx.Response(400, json={"error": "unsupported model"})

        policy = ReplyPolicy(implicit_followup=True)
        trace = DecisionTrace("group_7", (6,), mode="followup")
        with (
            self.anthropic_transport(endpoint),
            patch.dict(followups.windows, {}, clear=True),
            patch.object(manager, "_resolve_candidates", return_value=(primary, [primary, backup])),
            patch.object(manager, "get_or_build_adapter", side_effect=lambda spec: adapter if spec == primary else renderer),
            patch.object(planner.memory_manager, "self_context", AsyncMock(return_value="")),
            patch.object(turn_delivery.memory_manager, "add_message", AsyncMock(return_value=SimpleNamespace(source_id=7))) as save,
            patch("src.plugins.llm_chat.agent_runner.deliver_reply", AsyncMock(return_value={"message_id": 901})) as send,
        ):
            anchor = followups.answered(7, "东门太远了", message_ids=(81,))
            anchor.answer_source_id = 5
            decision = planner.PlannerDecision(action="reply", followup_anchor=anchor)
            trace.plan(decision)
            result = await manager.run_turn(
                [models.Message("user", "那去哪")], session_id="group_7", reply_policy=policy,
            )
            self.assertEqual(result.model_spec, backup)
            self.assertEqual(result.fallback_attempt, 1)
            delivered = await turn_delivery.finish_response_turn(
                SimpleNamespace(), None, 8, 7, response=result, reply_policy=policy,
                planner_decision=decision, planned_meme=None, trace=trace, previous=anchor,
            )
            self.assertTrue(delivered)
            self.assertEqual(followups.quoted_anchor(7, 901).answer_source_id, 7)
        first, second = attempts
        self.assertIn("output_config", first)
        self.assertNotIn("output_config", second)
        renderer.chat.assert_awaited_once()
        send.assert_awaited_once()
        save.assert_awaited_once()
        self.assertEqual(save.await_args.kwargs["model_spec"], backup)
        self.assertEqual(save.await_args.kwargs["interaction"]["message_ids"], [901])
        self.assertEqual(trace.data["responding_to_source_id"], 5)

    async def test_structured_execution_suspends_schema_only_for_the_named_tool_step(self):
        manager = models.ModelManager()
        adapter = self.adapter("claude-sonnet-4-6")
        handoff = {
            "response_mode": "social", "verify_group_identity": False, "content": "语音后补一句问候",
            "should_reply": True, "reply_requirements": [], "reply_mode": "sentence",
            "text_parts": 1, "answer_draft": "",
        }

        def tool_response(name, arguments):
            return httpx.Response(200, json={
                "content": [{"type": "tool_use", "id": f"toolu_{name}", "name": name, "input": arguments}],
                "stop_reason": "tool_use",
            })

        for reads_first in (False, True):
            with self.subTest(reads_first=reads_first):
                first_response = (
                    tool_response("search_web", {"query": "问候"}) if reads_first else self.text_response(handoff)
                )
                responses = iter((first_response, tool_response("send_voice", {"text": "你好"}),
                                  self.text_response(handoff)))
                requests = []

                def endpoint(request):
                    requests.append(json.loads(request.content))
                    return next(responses)

                renderer = SimpleNamespace(chat=AsyncMock(return_value="也祝你今天顺利"))
                execute = AsyncMock(return_value="完成")
                with (
                    self.anthropic_transport(endpoint),
                    patch.object(models.config, "llm_max_tool_rounds", 2),
                    patch.object(manager, "_resolve_candidates", side_effect=lambda *, role, **_: (
                        (adapter.model_name, [adapter.model_name]) if role == "planner" else ("openai:test", ["openai:test"])
                    )),
                    patch.object(manager, "get_or_build_adapter", side_effect=lambda name: (
                        adapter if name == adapter.model_name else renderer
                    )),
                    patch.object(planner.memory_manager, "self_context", AsyncMock(return_value="")),
                    patch.object(tools, "execute_tool", execute),
                    patch.object(tools, "voice_was_sent_this_round", side_effect=lambda: any(
                        call.args[0] == "send_voice" for call in execute.await_args_list
                    )),
                ):
                    reply = await manager.run_turn(
                        [models.Message("user", "发段语音，再补一句")],
                        session_id="group_7", required_tool="send_voice",
                    )

                initial, forced, final = requests
                self.assertEqual(initial["tool_choice"], {"type": "auto"})
                self.assertEqual(initial["output_config"]["format"]["type"], "json_schema")
                self.assertEqual(forced["tool_choice"], {"type": "tool", "name": "send_voice"})
                self.assertNotIn("output_config", forced)
                self.assertNotIn("tools", final)
                self.assertNotIn("tool_choice", final)
                self.assertEqual(final["output_config"], initial["output_config"])
                result_ids = [block["tool_use_id"] for message in final["messages"] for block in message["content"]
                              if block["type"] == "tool_result"]
                self.assertEqual(result_ids, ["toolu_search_web", "toolu_send_voice"] if reads_first
                                 else ["toolu_send_voice"])
                self.assertEqual([call.args[0] for call in execute.await_args_list],
                                 ["search_web", "send_voice"] if reads_first else ["send_voice"])
                self.assertEqual(reply.agent_run.planning_result, handoff["content"])
                self.assertEqual(reply, "也祝你今天顺利")

    async def test_identity_verification_excludes_planner_output_config(self):
        adapter = self.adapter()
        schema = {"type": "object", "properties": {"action": {"type": "string"}}}
        client, kwargs, *_ = adapter.prepare_request(
            [models.Message("user", "plan")], {OUTPUT_SCHEMA_EXTRA_KEY: schema}, tools_enabled=True,
        )
        kwargs[OUTPUT_SCHEMA_EXTRA_KEY] = schema
        requests = []

        def endpoint(request):
            requests.append(json.loads(request.content))
            return self.text_response({"person_id": None, "evidence_ids": []})

        review = SimpleNamespace(
            memory_path="stub", session_id="group_1", remaining=lambda: 20,
            user_question="测试", context_questions=[],
            step=AsyncMock(),
        )
        async def step(backend, client, request):
            return await backend._create_completion(client, request)

        review.step.side_effect = step
        item = {"kind": "messages", "role": "user", "content": "测试", "sender_id": 12345, "id": "h:0:messages:1"}
        with (
            self.anthropic_transport(endpoint),
            patch.object(identity_guard, "HistorySearch") as history,
            patch.object(identity_guard, "_accounts", return_value=({"12345": "test"}, {})),
        ):
            history.return_value.read = AsyncMock(return_value={"status": "ok", "items": [item]})
            await identity_guard.verify_identity(review, "draft", adapter, client, kwargs, refs=[item["id"]])

        sent = review.step.await_args.args[2]
        payload, = requests
        for key in ("output_config", OUTPUT_SCHEMA_EXTRA_KEY, "tools", "tool_choice"):
            self.assertNotIn(key, sent)
            self.assertNotIn(key, payload)
        self.assertEqual(payload["max_tokens"], 500)
        self.assertIn("身份核验器", payload["system"])
        self.assertIn("output_config", kwargs)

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
        self.assertEqual(anthropic.tool_choice("auto"), {"type": "auto"})
        self.assertEqual(anthropic.tool_choice("required"), {"type": "any"})
        self.assertEqual(anthropic.tool_choice({"type": "tool", "name": "search_web"}),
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
        self.assertEqual(anthropic.tool_choice({"type": "none", "disable_parallel_tool_use": True}),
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
        prior = anthropic.wire_messages(formatted, kwargs["system"], kwargs["tools"])
        prefix = anthropic.prefix_digest(kwargs["system"], prior, kwargs["tools"])
        assistant = {"role": "assistant", "content": "part one\npart two",
                     "tool_calls": [{"id": "toolu_1", "type": "function",
                                     "function": {"name": "search_web", "arguments": '{"query":"q"}'}}],
                     "_anthropic_content": blocks, "_anthropic_prefix": prefix}
        wire = anthropic.wire_messages([*formatted, assistant,
                {"role": "tool", "tool_call_id": "toolu_1", "name": "search_web", "content": "result"}],
                kwargs["system"], kwargs["tools"])
        self.assertEqual(wire[1]["content"], blocks)
        self.assertEqual(wire[2]["role"], "user")
        self.assertEqual(wire[2]["content"][0]["tool_use_id"], "toolu_1")
        self.assertEqual(wire[2]["content"][0]["content"], "result")

    def test_tool_results_are_never_appended_to_an_ordinary_user_message(self):
        messages = [
            {"role": "user", "content": "original request"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "toolu_1", "type": "function", "function": {"name": "search_web", "arguments": "{}"}},
                {"id": "toolu_2", "type": "function", "function": {"name": "search_web", "arguments": "{}"}},
            ]},
            {"role": "tool", "tool_call_id": "toolu_1", "content": "first result"},
            {"role": "tool", "tool_call_id": "toolu_2", "content": "second result"},
        ]
        wire = anthropic.wire_messages(messages, "", [])
        self.assertEqual(wire[0], {"role": "user", "content": [{"type": "text", "text": "original request"}]})
        self.assertEqual(wire[1]["role"], "assistant")
        self.assertEqual([block["id"] for block in wire[1]["content"]], ["toolu_1", "toolu_2"])
        self.assertEqual(wire[2]["role"], "user")
        self.assertEqual([block["tool_use_id"] for block in wire[2]["content"]], ["toolu_1", "toolu_2"])
        malformed = anthropic.wire_messages([
            {"role": "user", "content": "ordinary"},
            {"role": "tool", "tool_call_id": "toolu_orphan", "content": "result"},
        ], "", [])
        self.assertEqual(malformed[0]["content"], [{"type": "text", "text": "ordinary"}])
        self.assertEqual(malformed[1]["content"][0]["tool_use_id"], "toolu_orphan")

    def test_changed_prefix_strips_only_thinking_blocks(self):
        blocks = [{"type": "thinking", "thinking": "old", "signature": "sig"},
                  {"type": "redacted_thinking", "data": "opaque"},
                  {"type": "text", "text": "kept"},
                  {"type": "tool_use", "id": "t1", "name": "search_web", "input": {}}]
        assistant = {"role": "assistant", "content": "kept", "tool_calls": [],
                     "_anthropic_content": blocks, "_anthropic_prefix": "stale"}
        wire = anthropic.wire_messages([assistant], "changed system", [])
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
        anthropic_wire = anthropic.wire_messages([
            assistant, {"role": "tool", "tool_call_id": "call_1", "name": "search_web", "content": "result"},
        ], "", [])
        self.assertEqual(anthropic_wire[0]["content"][0]["type"], "text")
        self.assertEqual(anthropic_wire[0]["content"][1]["type"], "tool_use")
        self.assertEqual(anthropic_wire[0]["content"][1]["input"], {"query": "q"})
        self.assertEqual(anthropic_wire[1]["content"][0]["tool_use_id"], "call_1")
        for arguments in ("not-json", "[]", "null"):
            with self.subTest(arguments=arguments), self.assertRaises(RuntimeError):
                anthropic.wire_messages([{
                    "role": "assistant", "content": None, "tool_calls": [{
                        "id": "call_bad", "function": {"name": "search_web", "arguments": arguments},
                    }],
                }], "", [])

    async def test_text_blocks_are_joined_and_thinking_only_is_rejected(self):
        adapter = self.adapter()
        _, kwargs, _, _, _ = adapter.prepare_request([models.Message("user", "hi")])

        class FakeResponse:
            status_code = 200
            is_success = True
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
            is_success = True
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
            is_success = True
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
            is_success = True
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
            is_success = True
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
                    is_success = True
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
            is_success = True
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
                is_success = True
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
            {"content": [{"type": "text", "text": "partial"}], "stop_reason": "tool_use"},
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
