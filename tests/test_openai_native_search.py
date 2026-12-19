"""Exercise the official Responses route without sending prompts or using a live key."""

import json
import os
import unittest
from unittest.mock import patch

import httpx
import nonebot

nonebot.init()

from model_env import TEST_MODEL_ENV

from src.plugins.llm_chat import native_search, providers, roles, web_search
from src.plugins.llm_chat.agent_runner import AgentRunner, current_run
from src.plugins.llm_chat.config import config

OFFICIAL = "openai:gpt-6.3-astra"
PROXY = "cliproxyapi:gpt-6-luna"
URL = "https://example.org/report"


def completed():
    return {
        "status": "completed",
        "output": [
            {
                "type": "message", "phase": "commentary",
                "content": [{"type": "output_text", "text": "Checking...", "annotations": []}],
            },
            {
                "type": "web_search_call", "status": "completed",
                "action": {"type": "search", "sources": [
                    *({"url": f"https://example.org/other/{i}"} for i in range(65)),
                    {"url": URL, "title": "Catalog title", "snippet": "Original source excerpt"},
                ]},
            },
            {
                "type": "message", "phase": "final_answer", "status": "completed",
                "content": [{"type": "output_text", "text": "Final answer.", "annotations": [
                    {"type": "url_citation", "url": URL, "title": "Cited report"},
                ]}],
            },
        ],
    }


class OpenAISearchTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        token = current_run.set(AgentRunner("official-search-test"))
        self.addCleanup(current_run.reset, token)
        self.enterContext(patch.dict(web_search._search_pause_until, {}, clear=True))
        self.enterContext(patch.dict(os.environ, {
            **TEST_MODEL_ENV, "MODEL_SEARCH": OFFICIAL + " | " + PROXY,
        }, clear=True))
        self.enterContext(patch.object(native_search, "finish_call"))
        for key, value in {
            "openai_api_key": "official-test", "openai_base_url": "https://api.openai.com/v1/",
            "cliproxyapi_api_key": "proxy-test", "cliproxyapi_base_url": "https://proxy.test/v1",
        }.items():
            self.enterContext(patch.object(config, key, value))

    def test_role_validation_preserves_model_and_provider_boundaries(self):
        self.assertEqual(roles.validate_all(), [])
        for provider in ("openai", "cliproxyapi"):
            for model in ("gpt-6.3-astra", "gpt-6.2-sol-2026-12-09", "gpt-6.1-terra", "gpt-6-luna"):
                self.assertEqual(providers.web_search_backend(f"{provider}:{model}"), "openai_responses")
        for spec in ("openai:gpt-6.3-astra-healthcare", "openai:gpt-image-2", "cliproxyapi:copilot/gpt-6-luna",
                     "openrouter:gpt-6.3-astra", "openai:gpt-6.3-astra-unknown"):
            self.assertFalse(providers.supports_web_search(spec))

    async def test_official_search_prefers_cited_source_and_excludes_commentary(self):
        def respond(request):
            self.assertEqual(str(request.url), "https://api.openai.com/v1/responses")
            self.assertEqual(request.headers["authorization"], "Bearer official-test")
            body = json.loads(request.content)
            self.assertEqual(body["model"], "gpt-6.3-astra")
            self.assertEqual(body["tools"], [{"type": "web_search", "filters": {"allowed_domains": ["example.org"]}}])
            self.assertEqual(body["include"], ["web_search_call.action.sources"])
            self.assertFalse(body["store"])
            self.assertTrue(body["stream"])
            self.assertFalse({"max_tokens", "max_completion_tokens", "enable_search"} & body.keys())
            event = {"type": "response.completed", "response": completed()}
            return httpx.Response(200, text="data: " + json.dumps(event) + "\n\n")

        with patch.object(native_search.httpx, "AsyncClient",
                          return_value=httpx.AsyncClient(transport=httpx.MockTransport(respond))):
            result = await web_search.search("query", domains=["example.org"], limit=1)
        self.assertEqual(result["search_summary"]["content"], "Final answer.")
        self.assertEqual(result["items"][0]["url"], URL)
        self.assertEqual(result["items"][0]["title"], "Cited report")
        self.assertEqual(result["items"][0]["excerpt"], "Original source excerpt")

    async def test_stream_quota_error_falls_back_using_separate_proxy_credentials(self):
        attempts = []

        def respond(request):
            attempts.append((request.url.host, request.headers["authorization"]))
            if request.url.host == "api.openai.com":
                event = {"type": "error", "code": "insufficient_quota", "message": "private request text"}
                return httpx.Response(200, text="data: " + json.dumps(event) + "\n\n")
            return httpx.Response(200, json=completed())

        client = httpx.AsyncClient
        with patch.object(native_search.httpx, "AsyncClient",
                          side_effect=lambda **kw: client(transport=httpx.MockTransport(respond), **kw)):
            for _ in range(2):
                self.assertEqual((await web_search.search("query"))["status"], "ok")
        self.assertEqual(attempts, [("api.openai.com", "Bearer official-test"),
                                    ("proxy.test", "Bearer proxy-test"), ("proxy.test", "Bearer proxy-test")])
        self.assertNotIn("private request text", str(current_run.get().api_errors))
