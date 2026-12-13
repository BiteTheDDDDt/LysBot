import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import nonebot

nonebot.init()

from src.plugins.llm_chat import models
from src.plugins.llm_chat.agent_runner import AgentRunner
from src.plugins.llm_chat.model_types import _add_usage, _extract_openai_usage, current_model_call


class StepMetricTests(unittest.IsolatedAsyncioTestCase):
    async def test_step_usage_and_request_sizes_do_not_duplicate_cached_tokens_or_log_media(self):
        first = SimpleNamespace(usage=SimpleNamespace(
            prompt_tokens=100, completion_tokens=4, prompt_tokens_details=SimpleNamespace(cached_tokens=60),
        ))
        second = SimpleNamespace(usage=SimpleNamespace(
            prompt_tokens=120, completion_tokens=5, prompt_tokens_details={"cached_tokens": 0},
        ))
        backend = SimpleNamespace(model_name="openai:test", _create_completion=AsyncMock(side_effect=[first, second]))
        run = AgentRunner()
        messages = [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "private-media" * 10000}},
            {"type": "text", "text": "private-input"},
        ]}]
        schema = [{"function": {"name": "search_web", "description": "private-tool"}}]
        one = await run.step(backend, None, {"messages": messages, "tools": schema})
        messages.append({"role": "tool", "content": "private-result"})
        two = await run.step(backend, None, {"messages": messages})
        self.assertEqual(_add_usage(_extract_openai_usage(one), _extract_openai_usage(two)), {
            "prompt_tokens": 220, "completion_tokens": 9, "total_tokens": 229,
        })
        a, b = run.step_metrics
        self.assertEqual((a["prompt_tokens"], a["completion_tokens"], a["cached_tokens"]), (100, 4, 60))
        self.assertEqual((b["prompt_tokens"], b["completion_tokens"], b["cached_tokens"]), (120, 5, 0))
        self.assertEqual(a["context_chars"], {
            "user": len("private-input"), "schemas": len(json.dumps(schema, separators=(",", ":"))),
        })
        self.assertEqual(b["context_chars"], {"user": len("private-input"), "tool": len("private-result")})
        self.assertNotIn("private", json.dumps(run.step_metrics))

    async def test_participation_call_attribution_and_unknown_usage(self):
        manager = models.model_manager
        run = AgentRunner()
        wire = [{"role": "system", "content": "rules+tools"}, {"role": "user", "content": "chat"}]
        backend = SimpleNamespace(
            model_name="openai:test", model_id="test",
            prepare_request=lambda *_: (None, {}, wire, False, []),
            _create_completion=AsyncMock(return_value=SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))], usage=None,
            )),
        )

        async def chat(messages, **kwargs):
            return await run.run(backend, messages)

        with (
            patch.object(manager, "get_or_build_adapter", return_value=SimpleNamespace(chat=chat)),
            patch.object(models, "start_call", return_value=SimpleNamespace(call_id="test-id")),
            patch.object(models, "finish_call"),
        ):
            await manager.chat([models.Message("system", "rules"), models.Message("user", "chat", context_section="history")],
                               role="planner", caller="planner:passive")
        self.assertEqual(current_model_call.get(), ("", None))
        metric, = run.step_metrics
        self.assertEqual((metric["caller"], metric["call_id"]), ("planner:passive", "test-id"))
        self.assertEqual(metric["context_chars"], {"system": 5, "guidance": 6, "history": 4})
        for key in ("prompt_tokens", "completion_tokens", "cached_tokens"):
            self.assertIsNone(metric[key])
        self.assertNotIn("context_section", json.dumps(backend._create_completion.await_args.args[1]))
