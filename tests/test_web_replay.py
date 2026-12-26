import json
import unittest
from copy import deepcopy

import nonebot

nonebot.init()

from src.plugins.llm_chat.agent_runner import _context_chars
from src.plugins.llm_chat.research_context import bound_research, model_result


def measure(messages):
    return sum(_context_chars(messages, {}, None).values())


def read(call_id, start, text, source="w:1"):
    args = json.dumps({"source_id": source, "cursor": call_id})
    item = {"id": source, "excerpt": text, "read_state": "original", "fetched_at": "today",
            "location": {"start": start, "end": start + len(text)}}
    return [
        {"role": "assistant", "tool_calls": [{"id": call_id, "function": {"name": "read_web", "arguments": args}}]},
        {"role": "tool", "name": "read_web", "tool_call_id": call_id,
         "content": model_result({"status": "ok", "items": [item], "next_cursor": "next" + call_id})},
    ]


class WebReplayTests(unittest.TestCase):
    def test_repeated_sources_keep_distinct_answers_and_changed_details(self):
        def search(call, changed):
            items = [{"id": "w:same", "url": "https://example.test/a", "title": "标题" * 60},
                     {"id": "w:changed", "url": "https://example.test/b", "excerpt": changed}]
            result = {"status": "partial", "warnings": ["freshness_is_prompt_only"], "items": items,
                      "searched_at": "today", "search_summary": {"content": call, "searched_at": "today",
                      "related_source_ids": ["w:same", "w:changed"]}}
            return [{"role": "assistant", "tool_calls": [{"id": call}]},
                    {"role": "tool", "name": "search_web", "tool_call_id": call, "content": model_result(result)}]

        original = search("第一问", "旧版") + search("第二问", "新版")
        messages = original.copy()
        bound_research(messages, {}, measure=measure, budget=40000)
        self.assertLess(measure(messages), measure(original))
        self.assertEqual(messages[2:], original[2:])
        old = json.loads(messages[1]["content"])
        self.assertEqual(old["items"][0], {"id": "w:same", "repeated_in_latest": True})
        self.assertEqual(old["items"][1]["excerpt"], "旧版")
        self.assertEqual(old["search_summary"]["content"], "第一问")
        self.assertEqual(old["search_summary"]["related_source_ids"], ["w:same", "w:changed"])
        self.assertIn("标题", original[1]["content"])
        self.assertEqual(messages[1]["content"].count("today"), 1)

    def test_overlapping_reads_only_share_the_same_source_range_and_text(self):
        original = read("a", 0, "前半段相同") + read("b", 3, "相同后半段")
        messages = original.copy()
        bound_research(messages, {}, measure=measure, budget=40000)
        old = json.loads(messages[1]["content"])
        self.assertEqual(old["items"][0]["excerpt"], "前半段")
        self.assertEqual(old["items"][0]["excerpt_location"], {"start": 0, "end": 3})
        self.assertEqual(old["next_cursor"], "nexta")
        self.assertEqual(messages[2:], original[2:])
        for other in (read("b", 0, "前半段相同", "w:2"), read("c", 0, "不同的页面"), read("d", 5, "前半段相同")):
            messages = original[:2] + other
            bound_research(messages, {}, measure=measure, budget=40000)
            self.assertEqual(messages, original[:2] + other)

    def test_full_reread_is_available_and_immutable_in_each_projection(self):
        original = read("a", 582, "内容" * 3000) + read("b", 582, "内容" * 3000)
        snapshot = deepcopy(original)
        messages = original.copy()
        bound_research(messages, {}, measure=measure, budget=40000)
        self.assertEqual(json.loads(messages[1]["content"])["items"][0]["excerpt"], "")
        self.assertEqual(messages[2:], original[2:])
        self.assertEqual(original, snapshot)

    def test_mixed_cursor_focus_and_progress_keep_pairing_and_latest_complete(self):
        transcript = [{"role": "user", "content": "上下文" * 6000}]
        page = "abcdefghijklmnopqrstuvwxyz" * 1000
        for i, offset in enumerate((0, 6000, 582, 12000, 582, 18000)):
            latest = read(str(i), offset, page[offset:offset + 6000])
            if i == 2:
                latest[0]["tool_calls"].append({"id": "p", "function": {"name": "report_progress", "arguments": "{}"}})
                latest.append({"role": "tool", "tool_call_id": "p", "name": "report_progress", "content": "已投递"})
            transcript.extend(latest)
            messages = transcript.copy()
            bound_research(messages, {}, measure=measure, budget=40000)
            self.assertLessEqual(measure(messages), 40000)
            self.assertEqual(messages[-len(latest):], latest)
            self.assertEqual([m.get("tool_call_id") for m in messages], [m.get("tool_call_id") for m in transcript])
        self.assertEqual(next(m for m in messages if m.get("name") == "report_progress")["content"], "已投递")
        self.assertTrue(json.loads(messages[2]["content"])["preview"])
        self.assertLess(measure(messages), 31500)

    def test_eviction_retains_failure_and_notes_the_actual_page(self):
        old = read("a", 6000, "旧页" * 3000)
        error = read("b", 0, "")
        error[1]["content"] = json.dumps({"status": "invalid_arguments", "error": {"code": "bad_cursor"}})
        fresh = read("c", 12000, "新页" * 300)
        messages = old + error + fresh
        evidence = {"w:1": {"excerpt": "新页" * 300}}
        bound_research(messages, evidence, measure=measure, budget=measure(error + fresh) + 400)
        self.assertEqual(messages[:4], error + fresh)
        self.assertIn("旧页", messages[-1]["content"])
        self.assertIn('"start":6000', messages[-1]["content"])
        self.assertNotIn("新页", messages[-1]["content"])
