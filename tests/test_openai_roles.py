"""Exercise model routing and delivery identity without external credentials or HTTP."""
import base64
import json
import os
import time
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import nonebot
from openai import AsyncOpenAI

nonebot.init()

from src.plugins.llm_chat import model_adapters, model_identity, models, native_search, roles
from src.plugins.llm_chat.config import config

MODEL = "gpt-6.3-astra"
DIRECT = f"openai:{MODEL}"
PROXY = f"cliproxyapi:{MODEL}"


class OpenAIRoleTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {
            "MODEL_GENERAL": DIRECT, "MODEL_VISION": DIRECT, "MODEL_SEARCH": DIRECT,
        }, clear=True))
        self.enterContext(patch.multiple(
            config, openai_base_url="https://direct.test/v1", openai_api_key="direct-test",
            cliproxyapi_base_url="https://proxy.test/v1", cliproxyapi_api_key="proxy-test",
            enable_model_card=True, vision_cache_size=0, enable_daily_news_broadcast=False,
        ))
        self.manager = models.ModelManager()
        self.enterContext(patch.multiple(self.manager, _adapters={}, _model_cooldowns={}))
        self.enterContext(patch.object(model_adapters, "AsyncOpenAI", self.make_client))
        self.requests = []
        self.fail_host = None

    def make_client(self, **kwargs):
        client = AsyncOpenAI(**kwargs, http_client=httpx.AsyncClient(transport=httpx.MockTransport(self.handle)))
        self.addAsyncCleanup(client.close)
        return client

    def handle(self, request):
        self.requests.append(request)
        if request.url.host == self.fail_host:
            return httpx.Response(400, json={"error": {"message": "test provider unavailable"}})
        return httpx.Response(200, json={
            "id": "test", "model": MODEL, "object": "chat.completion", "created": 1,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
        })

    def test_missing_direct_key_cannot_be_replaced_by_proxy_key(self):
        with patch.object(config, "openai_api_key", ""):
            errors = roles.validate_all()
            for key in ("MODEL_GENERAL", "MODEL_VISION", "MODEL_SEARCH"):
                self.assertTrue(any(key in message and "API key" in message for message in errors))
            for role in ("chat", "vision", "search"):
                self.assertEqual(self.manager._resolve_candidates(role=role), (DIRECT, []))

    async def test_general_inheritance_reaches_official_api_for_each_text_role(self):
        with patch.object(config, "cliproxyapi_api_key", ""):
            self.assertEqual(roles.validate_all(), [])
            for role in ("chat", "planner", "participation", "memory", "general"):
                with self.subTest(role=role):
                    answer = await self.manager.chat([models.Message("user", "test")], role=role)
                    self.assertEqual((answer.role, answer.model_spec, answer.fallback_attempt), (role, DIRECT, 0))
                    request = self.requests[-1]
                    self.assertEqual(request.url.host, "direct.test")
                    payload = json.loads(request.content)
                    self.assertEqual(payload["model"], MODEL)
                    self.assertIn("max_completion_tokens", payload)
                    self.assertNotIn("max_tokens", payload)
                    self.assertFalse({"_request_timeout", "_request_max_retries"} & payload.keys())

    def test_memory_uses_one_chain_with_task_specific_limits(self):
        from src.plugins.llm_chat.model_types import FACT_EXTRACTION
        from src.plugins.llm_chat.models import REQUEST_MAX_RETRIES_EXTRA_KEY, REQUEST_TIMEOUT_EXTRA_KEY
        for caller in ("memory:incremental_summary", "memory:dream"):
            self.assertIsNone(self.manager._extra_for_role("memory", caller))
        opts = self.manager._extra_for_role("memory", FACT_EXTRACTION)(DIRECT)
        self.assertEqual(opts[REQUEST_TIMEOUT_EXTRA_KEY], config.important_info_request_timeout)
        self.assertEqual(opts[REQUEST_MAX_RETRIES_EXTRA_KEY], 0)

    async def test_same_model_fallback_uses_credentials_and_label_of_each_provider(self):
        direct = ("direct.test", "Bearer direct-test")
        proxy = ("proxy.test", "Bearer proxy-test")
        for first, fallback, expected in [(DIRECT, PROXY, [direct, proxy]), (PROXY, DIRECT, [proxy, direct])]:
            with self.subTest(first=first):
                os.environ.update(MODEL_CHAT=first, MODEL_FALLBACK=fallback)
                self.fail_host = expected[0][0]
                self.requests.clear()
                reply = await self.manager.chat([models.Message("user", "test")], role="chat")
                self.assertEqual([(r.url.host, r.headers["Authorization"]) for r in self.requests], expected)
                self.assertEqual((reply.primary_spec, reply.model_spec, reply.fallback_attempt), (first, fallback, 1))

    async def test_direct_reply_replaces_cached_proxy_card_without_proxy_catalog(self):
        old_label = f"CLIProxyAPI/Codex:{MODEL}"
        target = f"磷叶石（{DIRECT}）"
        bot = SimpleNamespace(
            self_id="42", set_group_card=AsyncMock(),
            get_group_member_info=AsyncMock(side_effect=[{"card": f"磷叶石（{old_label}）"}, {"card": target}]),
        )
        reply = await self.manager.chat([models.Message("user", "test")], role="chat")
        stats = {"by_spec": [{"spec": reply.model_spec}]}
        with (
            patch.object(model_identity, "_group_last_cards", {("42", 7): (old_label, time.monotonic())}),
            patch.object(model_identity, "_group_base_cards", {}),
            patch.object(model_identity, "refresh_proxy_model_identity", AsyncMock()) as refresh,
        ):
            await model_identity.update_group_card_for_response(bot, 7, reply)
            await model_identity.label_usage_models(stats)
        refresh.assert_not_awaited()
        bot.set_group_card.assert_awaited_once_with(group_id=7, user_id=42, card=target)
        self.assertEqual(stats["by_spec"][0]["display_label"], DIRECT)

    async def test_vision_preserves_png_and_webp_mime_types(self):
        for mime, signature in [("png", b"\x89PNG\r\n\x1a\n"), ("webp", b"RIFF0000WEBP")]:
            with self.subTest(mime=mime):
                encoded = base64.b64encode(signature + b"test").decode("ascii")
                self.assertEqual(await self.manager.describe_image(encoded), "OK")
                request = self.requests[-1]
                self.assertEqual(request.url.host, "direct.test")
                parts = json.loads(request.content)["messages"][-1]["content"]
                self.assertEqual(parts[-1]["image_url"]["url"], f"data:image/{mime};base64,{encoded}")

    async def test_search_routes_to_native_backend_not_text_fallback(self):
        os.environ["MODEL_FALLBACK"] = PROXY
        source = {"index": 1, "title": "Test", "url": "https://source.test/"}
        with patch.object(native_search, "native_search", AsyncMock(return_value={
            "content": "OK", "sources": [source],
        })) as search:
            reply = await self.manager.chat([models.Message("user", "query")], role="search")
        self.assertEqual(search.await_args.args, (DIRECT, "query"))
        self.assertEqual(reply.model_spec, DIRECT)
        self.assertIn(source["url"], reply)
        self.assertEqual(self.requests, [])
