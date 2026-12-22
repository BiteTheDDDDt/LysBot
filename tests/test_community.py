import asyncio
import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import nonebot

nonebot.init()

from src.plugins.llm_chat import community, community_xhs, community_zhihu, tools, web_search
from src.plugins.llm_chat.agent_runner import AgentRunner, current_run
from src.plugins.llm_chat.config import config, get_tool_usage_prompt


class CommunitySearchTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, ZHIHU_ACCESS_SECRET="dummy", XHS_MCP_URL=""))
        self.enterContext(patch.object(config, "agentic_search_enabled", True))
        self.which = self.enterContext(patch.object(community.shutil, "which", return_value="/bin/zhihu-cli"))
        self.run = AgentRunner("group_1")
        self.addCleanup(current_run.reset, current_run.set(self.run))

    def catalog(self):
        return {item["function"]["name"]: item["function"]["parameters"]["properties"]
                for item in tools.get_chat_tools()}

    async def call(self, name, **args):
        return json.loads(await self.run.execute(name, json.dumps(args), tools.execute_tool))

    def test_search_guidance_matches_available_sources(self):
        from itertools import product

        for web, zhihu, xhs in product((False, True), repeat=3):
            with self.subTest(web=web, zhihu=zhihu, xhs=xhs), patch.dict(
                os.environ, MODEL_SEARCH="openai:test" if web else "",
                ZHIHU_ACCESS_SECRET="dummy" if zhihu else "", XHS_MCP_URL="http://xhs:18060" if xhs else "",
            ):
                guide = get_tool_usage_prompt()
                schemas = {item["function"]["name"]: item["function"] for item in tools.get_chat_tools()}
                self.assertEqual("search_web" in guide, web)
                self.assertEqual("search_community" in guide, not web and (zhihu or xhs))
                self.assertEqual("search_web" in schemas, web)
                self.assertEqual("search_community" in schemas, not web and (zhihu or xhs))
                if zhihu or xhs:
                    params = schemas["search_web" if web else "search_community"]["parameters"]
                    platform = params["properties"]["platform"]
                    self.assertIn("platform", params["required"])
                    self.assertEqual(platform["enum"], community.platforms() + (["web"] if web else []))
                    for name in platform["enum"]:
                        self.assertIn(community.SOURCE_FOCUS[name], platform["description"])
                        self.assertIn(community.SOURCE_FOCUS[name], guide)
                for label, topic, enabled in (("小红书", "非官方传闻", xhs), ("知乎", "时政", zhihu)):
                    self.assertEqual(label in guide, enabled)
                    self.assertEqual(topic in guide, enabled)
                    if not enabled:
                        self.assertNotIn(label, str(schemas))

    async def test_catalog_allows_both_hops_in_fact_check_only_if_configured(self):
        self.enterContext(patch.dict(os.environ, MODEL_SEARCH=""))
        self.run.reply_policy = SimpleNamespace(scene="fact_check")
        catalog = self.catalog()
        self.assertEqual(catalog["search_community"]["platform"]["enum"], ["zhihu"])
        self.assertNotIn("include_comments", catalog["read_community"])
        self.which.return_value = None
        self.assertNotIn("search_community", self.catalog())
        self.assertNotIn("search_community", get_tool_usage_prompt())
        os.environ["XHS_MCP_URL"] = "http://xhs:18060"
        self.assertEqual(self.catalog()["search_community"]["platform"]["enum"], ["xhs"])
        self.assertIn("include_comments", self.catalog()["read_community"])
        config.agentic_search_enabled = False
        self.assertNotIn("read_community", self.catalog())
        self.assertNotIn("search_community", self.catalog())
        self.assertEqual((await self.call("search_community", platform="xhs", query="a"))["status"], "unavailable")

    async def test_web_results_do_not_hide_community_search_and_note_read(self):
        backend = SimpleNamespace(model_name="test:planner", _create_completion=AsyncMock(return_value=None))
        self.run.planning_active = True
        item = {"url": "https://www.xiaohongshu.com/explore/abc", "title": "实地走访",
                "excerpt": "仅标题", "_ref": {"feed_id": "abc", "xsec_token": "local-only"}}
        with (
            patch.dict(os.environ, MODEL_SEARCH="openai:test", XHS_MCP_URL="http://xhs:18060"),
            patch.object(community_xhs, "search", return_value=[item]),
        ):
            self.run.transcript = [{"role": "tool", "name": "search_web", "content": "公开公告"}]
            catalog = tools.get_chat_tools()
            for expanded in (False, True):
                await self.run.step(backend, None, {"messages": list(self.run.transcript), "tools": catalog})
                request = backend._create_completion.await_args.args[1]
                names = {t["function"]["name"] for t in request["tools"]}
                self.assertIn("search_web", names)
                self.assertNotIn("search_community", names)
                self.assertEqual(self.catalog()["search_web"]["platform"]["enum"], ["zhihu", "xhs", "web"])
                self.assertEqual("read_community" in names, expanded)
                self.assertNotIn("local-only", str(request))
                if not expanded:
                    result = await self.call("search_web", platform="xhs", query="现场")
                    self.run.transcript.append({"role": "tool", "name": "search_web", "content": json.dumps(result)})

    async def test_selected_channel_dispatches_exactly_once_and_shares_legacy_cache(self):
        with (
            patch.dict(os.environ, MODEL_SEARCH="openai:test", XHS_MCP_URL="http://xhs:18060"),
            patch.object(community_xhs, "search", return_value=[]) as xhs,
            patch.object(community_zhihu, "search", return_value=[]) as zhihu,
            patch.object(web_search, "search", return_value={"status": "ok", "items": []}) as web,
        ):
            self.run.reply_policy = SimpleNamespace(scene="proactive")
            self.assertIn("xhs", self.catalog()["search_web"]["platform"]["enum"])
            for platform in ("xhs", "zhihu"):
                await self.call("search_web", platform=platform, query="近况")
                await self.call("search_community", platform=platform, query="近况")
            xhs.assert_awaited_once()
            zhihu.assert_awaited_once()
            web.assert_not_awaited()
            await self.call("search_web", platform="web", query="公告")
            await self.call("search_web", query="公告")
            web.assert_awaited_once()
            self.assertEqual([(m["tool"], m["platform"]) for m in self.run.tool_metrics],
                             [("search_community", "xhs"), ("search_community", "zhihu"), ("search_web", "web")])
            invalid = await self.call("search_web", platform="xhs", query="笔记", image_refs=["img_1"])
            self.assertEqual(invalid["status"], "invalid_arguments")
            os.environ["XHS_MCP_URL"] = ""
            missing = await self.call("search_web", platform="xhs", query="换个平台")
            self.assertEqual(missing["status"], "unavailable")
            xhs.assert_awaited_once()
            web.assert_awaited_once()

    async def test_progress_does_not_serialize_independent_searches(self):
        from test_tool_rounds import FakeToolMessage, make_response, make_tool_call
        from src.plugins.llm_chat import models

        run = self.run
        run.progress_callback = AsyncMock(return_value={"message_id": 123})
        run.progress_last_at -= 30
        run.evidence["h:0:messages:1"] = {"excerpt": "有条相关记录"}
        calls = [
            make_tool_call("notice", "report_progress", {"summary": "有相关记录", "source_ids": ["h:0:messages:1"]}),
            make_tool_call("field", "search_web", {"platform": "xhs", "query": "出行体验"}),
            make_tool_call("official", "search_web", {"platform": "web", "query": "官方数据"}),
        ]
        adapter = models.OpenAICompatibleAdapter("openai:one", "dummy", "https://example.test/v1", "one")
        self.addAsyncCleanup(adapter.client.close)
        entered = asyncio.Barrier(2)
        order = []

        async def search(name, args):
            order.append(name)
            await asyncio.wait_for(entered.wait(), 2)
            return '{"status":"empty","items":[]}'

        async def notify(*args, **kwargs):
            order.append("progress")
            return '{"status":"sent"}'

        with (
            patch.dict(os.environ, MODEL_SEARCH="openai:test", XHS_MCP_URL="http://xhs:18060"),
            patch.object(tools, "execute_tool", side_effect=search),
            patch("src.plugins.llm_chat.progress.report_progress", side_effect=notify),
            patch.object(adapter, "_create_completion", side_effect=[
                make_response(FakeToolMessage(calls)), make_response(FakeToolMessage([], content="调查结束")),
            ]),
        ):
            await adapter.chat([models.Message("user", "最近交通有何变化")], tools_enabled=True)
        self.assertEqual(order[0], "progress")
        self.assertCountEqual(order[1:], ["search_web", "search_community"])
        self.assertEqual([m["tool_call_id"] for m in run.transcript if m["role"] == "tool"],
                         ["notice", "field", "official"])

    async def test_search_expand_reuse_and_cite_summaries(self):
        url = "https://www.zhihu.com/question/1/answer/2"
        ref = {"question_url": "https://www.zhihu.com/question/1", "title": "选购"}
        item = {"url": url, "title": "选购", "author": "山", "excerpt": "第一篇回答的长摘要"}
        with (
            patch.object(community_zhihu, "search", return_value=[{**item, "_ref": ref}]) as search,
            patch.object(community_zhihu, "read", return_value=[
                {**item, "excerpt": "短摘要"}, {**item, "url": url + "0", "excerpt": "另一个观点"},
            ]) as read,
        ):
            found = await self.call("search_community", platform="zhihu", query="选购")
            self.assertEqual(found, await self.call("search_community", platform="zhihu", query="选购"))
            search.assert_awaited_once()
            first = found["items"][0]
            self.assertEqual(first["expand"], "question_answers")
            self.assertEqual((await web_search.read(first["id"]))["status"], "invalid_arguments")
            others = await self.call("read_community", source_id=first["id"])
            read.assert_awaited_once_with(ref)
            self.assertEqual(len(others["items"]), 2)
            self.assertEqual(self.run.evidence[first["id"]]["excerpt"], item["excerpt"])
            await self.run.finish("complete", "见 " + url)
            self.assertEqual(self.run.final_answer["evidence_ids"], [first["id"]])
            await self.run.finish("complete", "见 " + url + "0")
            self.assertEqual(self.run.final_answer["evidence_ids"], [others["items"][1]["id"]])

    async def test_bad_arguments_and_errors_do_not_expose_request_data(self):
        os.environ["XHS_MCP_URL"] = "http://xhs:18060"
        with patch.object(community_xhs, "search", side_effect=RuntimeError("xhs_login_required")) as search:
            for args in ({"query": ""}, {"query": "a", "limit": True}, {"query": "a", "limit": 11}):
                self.assertEqual((await self.call("search_community", platform="xhs", **args))["status"], "invalid_arguments")
            search.assert_not_awaited()
            failure = await self.call("search_community", platform="xhs", query="公开话题")
            self.assertEqual(failure["error"]["code"], "xhs_login_required")
            search.side_effect = RuntimeError("hidden body")
            self.assertNotIn("hidden", str(await self.call("search_community", platform="xhs", query="词")))
