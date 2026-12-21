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
                self.assertEqual("search_community" in guide, zhihu or xhs)
                self.assertEqual("search_web" in schemas, web)
                self.assertEqual("search_community" in schemas, zhihu or xhs)
                if zhihu or xhs:
                    platform = schemas["search_community"]["parameters"]["properties"]["platform"]
                    self.assertEqual(platform["enum"], community.platforms())
                    for name in platform["enum"]:
                        self.assertIn(community.SOURCE_FOCUS[name], platform["description"])
                        self.assertIn(community.SOURCE_FOCUS[name], guide)
                for label, topic, enabled in (("小红书", "非官方传闻", xhs), ("知乎", "时政", zhihu)):
                    self.assertEqual(label in guide, enabled)
                    self.assertEqual(topic in guide, enabled)
                    if not enabled:
                        self.assertNotIn(label, str(schemas))

    async def test_catalog_allows_both_hops_in_fact_check_only_if_configured(self):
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
                self.assertTrue({"search_community", "search_web"} <= names)
                self.assertEqual("read_community" in names, expanded)
                self.assertNotIn("local-only", str(request))
                if not expanded:
                    result = await self.call("search_community", platform="xhs", query="现场")
                    self.run.transcript.append({"role": "tool", "name": "search_community", "content": json.dumps(result)})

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
