import asyncio
import json
import os
import unittest
from functools import partial
from unittest.mock import AsyncMock, patch

import httpx
import nonebot

nonebot.init()

from src.plugins.llm_chat import community_xhs as xhs

BASE = "http://xhs.test:18060/"
NOTE = "64f1a2b3c4d5e6f7a8b9c0d1"
REF = {"feed_id": NOTE, "xsec_token": "mock-read-token"}


def success(**data):
    return httpx.Response(200, json={"success": True, "data": data})


class XiaohongshuTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, XHS_MCP_TOKEN="mock-service-key"))
        self.request = AsyncMock()
        client = partial(httpx.AsyncClient, transport=httpx.MockTransport(self.request))
        self.enterContext(patch.object(httpx, "AsyncClient", client))

    async def test_search_exposes_only_note_metadata_and_private_read_reference(self):
        feed = {"id": NOTE, "modelType": "note", "xsecToken": REF["xsec_token"], "noteCard": {
            "displayTitle": "旅行清单", "user": {"nickname": "舟", "userId": "hidden"},
            "interactInfo": {"likedCount": "1.2万", "liked": True}, "cover": {"url": "hidden"},
        }}
        self.request.return_value = success(feeds=[
            {"modelType": "hot_query"}, {**feed, "id": "bad?token=hidden"}, feed,
            {**feed, "id": "next"},
        ])
        items = await xhs.search(BASE, "旅行", 1)
        request = self.request.await_args.args[0]
        self.assertEqual((request.method, str(request.url)), ("POST", BASE + "api/v1/feeds/search"))
        self.assertEqual(request.headers["authorization"], "Bearer mock-service-key")
        self.assertEqual(json.loads(request.content), {"keyword": "旅行"})
        self.assertEqual(items, [{
            "title": "旅行清单", "author": "舟", "url": f"https://www.xiaohongshu.com/explore/{NOTE}",
            "likes": "1.2万", "excerpt": "仅标题，正文未读取", "_ref": REF,
        }])

    async def test_detail_binds_note_id_and_only_includes_requested_comment_sample(self):
        note = {"noteId": NOTE, "xsecToken": REF["xsec_token"], "title": "清单", "desc": "记得带伞",
                "user": {"nickName": "舟"}, "time": 1702195200000, "ipLocation": "hidden"}
        comments = [{"content": f"第{i}条", "userInfo": {"nickname": "路人"}} for i in range(6)]
        self.request.side_effect = [
            success(feed_id=NOTE, data={"note": note, "comments": {"list": comments}}),
            success(feed_id=NOTE, data={"note": note, "comments": {"list": comments}}),
            success(feed_id=NOTE, data={"note": {**note, "noteId": "wrong"}}),
        ]
        first, = await xhs.read(BASE, REF, False)
        request = self.request.await_args.args[0]
        self.assertEqual(str(request.url), BASE + "api/v1/feeds/detail")
        self.assertEqual(json.loads(request.content), {**REF, "load_all_comments": False})
        self.assertEqual(first["excerpt"], "记得带伞")
        self.assertEqual(first["author"], "舟")
        self.assertIn("2023-12", first["published_at"])
        second, = await xhs.read(BASE, REF, True)
        self.assertEqual(second["excerpt"], "记得带伞")
        self.assertEqual(second["comments"], [f"评论（路人） 第{i}条" for i in range(3)])
        self.assertTrue(second["comments_truncated"])
        self.assertNotIn("comments", first)
        self.assertNotIn("hidden", str(second))
        self.assertNotIn(REF["xsec_token"], str(second))
        with self.assertRaisesRegex(RuntimeError, "^xhs_invalid_response$"):
            await xhs.read(BASE, REF, True)

    async def test_errors_are_sanitized_and_redirects_never_followed(self):
        cases = [
            (httpx.Response(401), "xhs_auth_failed"),
            (httpx.Response(500, json={"details": "等待搜索结果失败: 未登录或登录态已失效…"}), "xhs_login_required"),
            (httpx.Response(500, json={"details": "小红书要求安全验证：hidden"}), "xhs_verification_required"),
            (httpx.Response(307, headers={"location": "https://other.test/"}), "xhs_unavailable"),
            (httpx.ReadTimeout("hidden"), "xhs_timeout"),
        ]
        self.request.side_effect = [result for result, _ in cases] + [asyncio.CancelledError()]
        for _, code in cases:
            with self.assertRaisesRegex(RuntimeError, f"^{code}$"):
                await xhs.search(BASE, "旅行", 1)
        with self.assertRaises(asyncio.CancelledError):
            await xhs.search(BASE, "旅行", 1)
        self.assertEqual(self.request.await_count, len(cases) + 1)

    async def test_queued_and_inflight_timeouts_are_counted_without_exposing_args(self):
        from src.plugins.llm_chat import tools
        from src.plugins.llm_chat.agent_runner import AgentRunner, current_run
        from src.plugins.llm_chat.config import config

        self.enterContext(patch.dict(os.environ, XHS_MCP_URL=BASE))
        self.enterContext(patch.object(config, "agentic_search_enabled", True))
        self.enterContext(patch.object(config, "agent_tool_timeout", 0.06))
        run = AgentRunner("group_1")
        self.addCleanup(current_run.reset, current_run.set(run))

        async def slow(request):
            await asyncio.Event().wait()

        self.request.side_effect = slow
        for i, stage in enumerate(("outer", "browser", "request")):
            with (
                self.subTest(stage=stage),
                patch.object(run, "_read_slots", asyncio.Semaphore(int(stage != "outer"))),
                patch.object(xhs, "_browser", asyncio.Semaphore(int(stage != "browser"))),
            ):
                args = json.dumps({"platform": "xhs", "query": f"private-{i}"})
                result = await run.execute("search_community", args, tools.execute_tool)
                self.assertEqual(json.loads(result)["error"]["code"], "tool_timeout")
                metric = run.tool_metrics[-1]
                self.assertEqual(metric["call"], i + 1)
                self.assertEqual(metric["error_code"], "tool_timeout")
                self.assertGreater(metric["request_ms" if stage == "request" else "queue_ms"], 0)
                self.assertEqual("request_ms" in metric, stage == "request")
        self.request.assert_awaited_once()
        await run.finish("complete", "ok")
        self.assertEqual(len(run.final_answer["tool_limitations"]), 3)
        self.assertNotIn("private-", str(run.tool_metrics))
        self.assertNotIn("mock-service-key", str(run.tool_metrics))

    async def test_parallel_browser_reads_share_one_slot(self):
        active = 0

        async def respond(request):
            nonlocal active
            active += 1
            await asyncio.sleep(0)
            self.assertEqual(active, 1)
            active -= 1
            return success(feeds=[])

        self.request.side_effect = respond
        with patch.object(xhs, "_browser", asyncio.Semaphore(1)):
            results = await asyncio.gather(xhs.search(BASE, "路线", 5), xhs.search(BASE, "交通", 5))
        self.assertEqual(results, [[], []])
