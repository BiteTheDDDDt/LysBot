import json
import unittest

import nonebot

nonebot.init()

from src.plugins.llm_chat.agent_runner import _context_chars
from src.plugins.llm_chat.model_turn import _planning_background
from src.plugins.llm_chat.model_types import Message
from src.plugins.llm_chat.research_context import bound_research, model_result


def measure(messages):
    return sum(_context_chars(messages, {}, None).values())


def exchange(name, key, payload):
    return [{"role": "assistant", "tool_calls": [{"id": key, "function": {"name": name, "arguments": "{}"}}]},
            {"role": "tool", "name": name, "tool_call_id": key, "content": json.dumps(payload, ensure_ascii=False)}]


class ResearchContextTests(unittest.TestCase):
    def test_old_repeated_history_keeps_source_and_changed_evidence(self):
        repeated = {"id": "h:0:messages:7", "excerpt": "完整记录" * 120}
        before = {"id": "h:0:messages:8", "excerpt": "旧计划"}
        after = dict(before, excerpt="已作废")
        first = exchange("recall_history", "a", {"status": "ok", "items": [repeated, before]})
        latest = exchange("recall_history", "b", {"status": "ok", "items": [repeated, after]})
        prior_size = measure(first + latest)
        messages = first + latest
        bound_research(messages, {}, measure=measure, budget=40000)
        old = json.loads(messages[1]["content"])["items"]
        self.assertEqual(old, [{"id": repeated["id"], "repeated_in_latest": True}, before])
        self.assertEqual(messages[2:], latest)
        self.assertLess(measure(messages), prior_size)
        self.assertIn(repeated["excerpt"], first[1]["content"])

    def test_sql_excerpt_reuses_only_an_exact_row_with_its_own_id(self):
        items = [{"id": "h:0:messages:1", "excerpt": "同文"}, {"id": "h:0:messages:2", "excerpt": "同文"}]
        rows = [["h:0:messages:2", "同文补充"], ["h:0:messages:1", "同文"]]
        result = json.loads(model_result({"rows": rows, "items": items}))
        self.assertEqual(result["rows"], rows)
        self.assertEqual(result["items"][0], {"id": items[0]["id"], "row_index": 1})
        self.assertEqual(result["items"][1], items[1])
        self.assertEqual(items[0]["excerpt"], "同文")

    def test_projection_preserves_scope_sql_and_verification(self):
        items = [{"id": f"h:2:messages:{i}", "kind": "messages", "excerpt": "相同内容", "sender_id": i,
                  "content_hash": "hash", "read_state": "original", "authors": [str(i)]} for i in (1, 2)]
        data = {"items": items, "rows": [["a", None]], "effective_filters": {"sender_ids": [1, 2]},
                "next_cursor": "next", "metrics": {"latency": 3}, "warnings": ["index_pending"]}
        projected = json.loads(model_result(data))
        self.assertEqual(projected["item_defaults"], {"kind": "messages", "read_state": "original"})
        self.assertEqual([i["sender_id"] for i in projected["items"]], [1, 2])
        self.assertNotIn("content_hash", projected["items"][0])
        self.assertNotIn("metrics", projected)
        for key in ("rows", "effective_filters", "next_cursor", "warnings"):
            self.assertEqual(projected[key], data[key])
        self.assertEqual(items[0]["content_hash"], "hash")
        self.assertEqual(items[0]["kind"], "messages")

    def test_exchange_preview_retains_citations_latest_and_original(self):
        old = exchange("search_web", "a", {"status": "ok", "items": [{"id": "w:1", "title": "标题"}],
                      "search_summary": {"content": "正文" * 1800, "related_source_ids": ["w:1", "w:2"]}})
        recent = exchange("query_history", "b", {"status": "ok", "rows": [["新资料" * 500]]})
        messages = [*old, *recent]
        bound_research(messages, {}, measure=measure, budget=9000)
        self.assertEqual(messages[-2:], recent)
        summary = json.loads(messages[1]["content"])["search_summary"]
        self.assertTrue(summary["truncated"])
        self.assertEqual(summary["related_source_ids"], ["w:1", "w:2"])
        self.assertEqual(json.loads(old[1]["content"])["search_summary"]["content"], "正文" * 1800)
        # A subsequent read receives the original result as the newest batch.
        messages = [*recent, *old]
        bound_research(messages, {}, measure=measure, budget=9000)
        self.assertEqual(messages[-2:], old)

    def test_budget_only_evicts_paired_reads_and_notes_dropped_sources(self):
        prefix = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "a" * 80000}}]}]
        receipt = exchange("generate_image", "a", {"delivery_status": "sent", "prompt": "a" * 1200})
        old = exchange("query_history", "b", {"status": "ok", "items": [{"id": "h:1:messages:2"}],
                                              "rows": [["b" * 5000]]})
        recent = exchange("read_history", "c", {"status": "ok", "items": [{"id": "h:1:messages:3"}]})
        messages = [*prefix, *receipt, *old, *recent]
        bound_research(messages, {"h:1:messages:2": {"excerpt": "应保留"},
                                  "h:1:messages:3": {"excerpt": "不要重复"}}, measure=measure, budget=3000)
        self.assertEqual(messages[:-1], [*prefix, *receipt, *recent])
        self.assertIn("应保留", messages[-1]["content"])
        self.assertNotIn("不要重复", messages[-1]["content"])
        self.assertLessEqual(measure(messages), 3000)
        # Image bytes alone never cause eviction.
        messages = [*prefix, *old, *recent]
        bound_research(messages, {}, measure=measure, budget=8500)
        self.assertEqual(messages, [*prefix, *old, *recent])

    def test_eviction_preserves_per_call_conclusion_instead_of_shared_url_title(self):
        evidence = {"w:url": {"excerpt": "公共标题"}}
        messages = []
        for key in ("w:answer:a", "w:answer:b"):
            evidence[key] = {"excerpt": "结论" + key, "source_ids": ["w:url"]}
            messages += exchange("search_web", key, {"status": "ok", "items": [{"id": "w:url"}],
                                "search_summary": {"id": key, "content": "正文" * 2000}})
        messages += exchange("read_history", "c", {"status": "empty", "items": []})
        bound_research(messages, evidence, measure=measure, budget=900)
        for key in ("w:answer:a", "w:answer:b"):
            self.assertIn("结论" + key, messages[-1]["content"])
        self.assertNotIn("公共标题", messages[-1]["content"])

    def test_source_preview_preserves_reread_offset_and_contiguous_lines(self):
        item = {"id": "k:demo:version:80", "kind": "knowledge", "provenance": "project_source",
                "document_id": "k:demo:version", "path": "src/demo.py", "read_state": "original",
                "location": {"start": 80, "end": 2080, "line_start": 6, "line_end": 205},
                "excerpt": "value = 1\n" * 200, "truncated": True}
        old = exchange("read_knowledge", "a", {"status": "ok", "items": [item], "next_offset": 2080})
        latest = exchange("read_history", "b", {"status": "ok", "items": []})
        evidence = {item["id"]: item}
        messages = old + latest
        bound_research(messages, evidence, measure=measure, budget=3500)
        preview = json.loads(messages[1]["content"])
        clipped, = preview["items"]
        self.assertEqual(clipped["excerpt"], item["excerpt"][:240])
        self.assertEqual(clipped["location"], {"start": 80, "end": 320, "line_start": 6, "line_end": 29})
        self.assertEqual(preview["next_offset"], 320)
        self.assertEqual(item["location"]["line_end"], 205)

        messages = old + latest
        budget = measure(latest) + 310
        bound_research(messages, evidence, measure=measure, budget=budget)
        self.assertEqual(messages[:2], latest)
        locator, = json.loads(messages[-1]["content"].split("：", 1)[1])
        self.assertEqual(locator["document_id"], item["document_id"])
        self.assertEqual(locator["path"], item["path"])
        self.assertEqual(locator["offset"], 80)
        self.assertNotIn("excerpt", locator)
        self.assertLessEqual(measure(messages), budget)

    def test_preview_only_for_recoverable_background(self):
        text = "开头" * 400 + "中间" * 500 + "结尾" * 150
        old = Message("assistant", text, source_id=17)
        ref = Message("user", text, is_reference=True)
        protected = Message("user", text, source_id=18)
        prompt = _planning_background([old, ref, protected, Message("user", text)],
                                      generation=0, protected_ids={18})
        rows = json.loads(prompt.content.split("\n", 1)[1])["history"]
        self.assertIn('read_history(ids=["h:0:messages:17"])', rows[0][2])
        self.assertNotIn("中间", rows[0][2])
        self.assertTrue(rows[0][2].startswith("开头"))
        self.assertTrue(rows[0][2].endswith("结尾"))
        self.assertTrue(all(row[2] == text for row in rows[1:]))
        self.assertIn(text, _planning_background([old]).content)
        self.assertEqual(old.content, text)
