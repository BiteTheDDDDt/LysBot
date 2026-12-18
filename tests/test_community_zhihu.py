import asyncio
import json
import os
import unittest
from unittest.mock import AsyncMock, Mock, patch

import nonebot

nonebot.init()
from src.plugins.llm_chat import community_zhihu as zhihu

QUESTION = "https://www.zhihu.com/question/123"


def reply(*items):
    return json.dumps({"Code": 0, "Data": {"Items": items}}).encode(), None


class ZhihuTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, ZHIHU_ACCESS_SECRET="test-value", OTHER_SECRET="not-for-cli"))
        self.child = Mock(returncode=0, communicate=AsyncMock())
        self.spawn = self.enterContext(patch.object(asyncio, "create_subprocess_exec", return_value=self.child))

    async def test_search_and_expand_same_question(self):
        self.child.communicate.side_effect = [
            reply({"Url": QUESTION + "/answer/456?utm_medium=api", "Title": "<em>选型</em>",
                   "ContentText": "A &amp; B", "VoteUpCount": 0, "CreateTime": 1704067200,
                   "AuthorName": "甲", "AuthorAvatar": "not for the model"},
                  {"Url": "https://zhuanlan.zhihu.com/p/567", "Title": "文章", "ContentText": "摘要"}),
            reply({"Url": QUESTION + "/answer/789", "Summary": "另一种经验", "ContentToken": "opaque"}),
        ]
        query = "多词搜索 & --help"
        answer, article = await zhihu.search(query, 12)
        args, kwargs = self.spawn.await_args
        self.assertEqual(args[:7], ("zhihu-cli", "search", "zhihu", "--query", query, "--count", "10"))
        self.assertNotIn("test-value", args)
        self.assertNotIn("OTHER_SECRET", kwargs["env"])
        self.assertEqual(kwargs["env"]["ZHIHU_ACCESS_SECRET"], "test-value")
        self.assertEqual(answer, {"url": QUESTION + "/answer/456", "title": "选型", "excerpt": "A & B",
                                  "author": "甲", "likes": 0, "published_at": "2024-01-01T00:00:00+00:00",
                                  "_ref": {"question_url": QUESTION, "title": "选型"}})
        self.assertNotIn("_ref", article)
        expanded = await zhihu.read(answer["_ref"])
        self.assertEqual(self.spawn.await_args.args[1:7], ("question", "answers", "--question-url", QUESTION, "--limit", "6"))
        self.assertEqual(expanded, [{"url": QUESTION + "/answer/789", "title": "选型", "excerpt": "另一种经验"}])

    async def test_bounded_evidence_and_only_official_urls(self):
        self.child.communicate.return_value = reply(
            {"Url": "https://www.zhihu.com.example.org/question/123", "Title": "假链接"},
            {"Url": QUESTION + "#comments", "Title": "题" * 500, "AuthorName": "名" * 400, "ContentText": "文" * 1200},
        )
        item, = await zhihu.search("问题", 3)
        self.assertEqual(item["url"], QUESTION)
        self.assertEqual(item["_ref"]["question_url"], QUESTION)
        for key, size in (("title", 160), ("author", 160), ("excerpt", 600)):
            self.assertEqual(len(item[key]), size)
            self.assertTrue(item[key].endswith("…"))

    async def test_untrusted_reference_and_missing_env_do_not_start_cli(self):
        with self.assertRaisesRegex(RuntimeError, "^zhihu_invalid_reference$"):
            await zhihu.read({"question_url": "https://example.org/question/123"})
        os.environ.pop("ZHIHU_ACCESS_SECRET")
        with self.assertRaisesRegex(RuntimeError, "^zhihu_auth_required$"):
            await zhihu.search("查询", 3)
        self.spawn.assert_not_awaited()

    async def test_errors_are_not_exposed_or_silently_treated_as_empty(self):
        for status, output, code in (
            (3, b"secret details", "zhihu_auth_required"),
            (4, b'{"Code":30002,"Message":"secret details"}', "zhihu_quota_exhausted"),
            (4, b"secret details", "zhihu_rate_limited"),
            (5, b'{"error":{"code":"TIMEOUT"}}', "zhihu_timeout"),
            (6, b"secret details", "zhihu_unavailable"),
            (0, b'{"Code":0,"Data":"secret details"}', "zhihu_invalid_response"),
        ):
            self.child.returncode = status
            self.child.communicate.return_value = output, None
            with self.assertRaisesRegex(RuntimeError, f"^{code}$"):
                await zhihu.search("查询", 3)
        self.child.communicate.return_value = reply()
        self.assertEqual(await zhihu.search("查询", 3), [])

    async def test_turn_cancellation_kills_and_reaps_child(self):
        self.child.returncode = None
        self.child.communicate.side_effect = [asyncio.CancelledError(), (b"", None)]
        with self.assertRaises(asyncio.CancelledError):
            await zhihu.search("查询", 2)
        self.child.kill.assert_called_once()
        self.assertEqual(self.child.communicate.await_count, 2)
