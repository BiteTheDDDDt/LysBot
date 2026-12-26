import os
import time
import unittest
from datetime import datetime
from io import BytesIO
from unittest.mock import patch

import nonebot
from model_env import TEST_MODEL_ENV
from PIL import Image

nonebot.init()

from src.plugins.llm_chat import models, status, status_card, web_search
from src.plugins.llm_chat.card_text import graphemes, text_width
from src.plugins.llm_chat.status_card import _route_symbol, render_status_card


class StatusCardTests(unittest.TestCase):
    def test_long_model_label_keeps_emoji_intact_on_both_sides_of_ellipsis(self):
        label = "🧑🏼‍🚀" * 60 + "🇨🇳000123"
        # A platform without a color ligature can use a much wider text label.
        width = round(text_width("🧑🏼‍🚀…🇨🇳000123", status_card._get_font(21))) + 1
        image = Image.new("RGBA", (width + 60, 60))
        with patch.object(status_card, "draw_text", wraps=status_card.draw_text) as paint:
            status_card._text(image, width + 30, 30, label, 26, width=width, align="r")
        text = paint.call_args.args[2]
        head, tail = text.split("…")
        self.assertEqual(set(graphemes(head)), {"🧑🏼‍🚀"})
        self.assertEqual(tail, "🇨🇳000123")
        self.assertLessEqual(text_width(text, paint.call_args.kwargs["font"]), width)
        self.assertEqual(paint.call_args.kwargs["anchor"], "ra")

    def test_route_symbols_have_smooth_transparent_edges(self):
        for state in ("ok", "error", "paused", "idle", "arrow"):
            with self.subTest(state=state):
                symbol = _route_symbol(state, 24)
                alpha = symbol.getchannel("A")
                self.assertEqual(alpha.getextrema(), (0, 255))
                self.assertGreater(sum(alpha.histogram()[16:240]), 12)

    def setUp(self):
        self.enterContext(patch.dict(os.environ, {
            **TEST_MODEL_ENV, "MODEL_CHAT": "openai:a | openai:a", "MODEL_TTS": "",
        }, clear=True))
        self.enterContext(patch.object(models, "provider_configured", return_value=True))
        self.enterContext(patch.object(status.model_manager, "_model_cooldowns", {}))
        self.enterContext(patch.object(web_search, "_search_pause_until", {}))

    def test_success_is_distinct_from_latest_outcome_at_each_position(self):
        routes = {r["label"]: r for r in status.model_routes([
            ("chat", "openai:previous", 0, True, "2026-01-01T10:05:00"),
            ("chat", "openai:a", 4, True, "2026-01-01T10:04:00"),
            ("chat", "openai:a", 1, False, "2026-01-01T10:03:00"),
            ("chat", "openai:a", 1, True, "2026-01-01T10:02:00"),
            ("chat", "openai:a", 0, True, "2026-01-01T10:01:00"),
            ("briefing", "cliproxyapi:test-general", 0, True, "2026-01-01T10:00:00"),
        ])["routes"]}
        self.assertEqual(routes["聊天"]["states"], ["ok", "error", "idle"])
        self.assertEqual(routes["聊天"]["success"], {
            "spec": "openai:a", "attempt": 1, "at": "2026-01-01T10:02:00",
        })
        self.assertEqual(routes["通用"]["states"], ["ok", "idle"])
        self.assertNotIn("语音", routes)

    def test_live_cooldowns_follow_each_routes_actual_policy(self):
        until = time.monotonic() + 60
        status.model_manager._model_cooldowns.update({
            "openai:a": (until, None), "google:gemma-test": (until, None),
            "openai:test-fallback": (0, None),
        })
        web_search._search_pause_until["dashscope"] = until
        routes = {r["label"]: r for r in status.model_routes([
            ("search", "dashscope:test-search", 0, False, "2026-01-01T10:03:00"),
        ])["routes"]}
        self.assertEqual(routes["搜索"]["states"], ["paused"])
        self.assertEqual(routes["聊天"]["states"], ["paused", "paused", "idle"])
        self.assertEqual(routes["识图"]["states"], ["idle"])

    def test_shared_slots_are_relative_to_each_role_and_skip_tools(self):
        os.environ["MODEL_FALLBACK"] = "openai:a | openai:b"
        data = status.model_routes([
            ("chat", "openai:a", 1, True, "2026-01-01T10:06:00"),
            ("vision", "openai:b", 2, True, "2026-01-01T10:05:00"),
            ("planner", "openai:a", 1, False, "2026-01-01T10:04:00"),
            ("chat", "openai:a", 2, True, "2026-01-01T10:03:00"),
            ("chat", "openai:b", 3, False, "2026-01-01T10:02:00"),
        ])
        self.assertEqual(data["fallback"], [{"spec": "openai:a", "state": "error"},
                                            {"spec": "openai:b", "state": "error"}])
        rows = {r["label"]: r for r in data["routes"]}
        self.assertEqual(rows["聊天"]["local"], 2)
        self.assertEqual(rows["规划"]["local"], 1)
        self.assertEqual(rows["识图"]["local"], len(rows["识图"]["states"]))
        self.assertEqual(rows["聊天"]["states"], ["idle", "ok", "ok", "error"])

    def test_single_page_with_no_activity_and_with_long_routes(self):
        now = datetime.now().astimezone()
        os.environ.pop("MODEL_FALLBACK")
        data = dict(now=now, group=False, available=True, override=None, path=None,
                    accounts=[{"suffix": "1234", "status": "online", "serving": True, "muted": False, "member": None}],
                    **status.model_routes([]))
        self.assertEqual(data["fallback"], [])
        with Image.open(BytesIO(render_status_card(data))) as image:
            self.assertEqual(image.format, "PNG")
            self.assertEqual(image.width, 1080)
            height = image.height
        long_spec = "cliproxyapi:example/" + "model-" * 40
        stage = {"spec": long_spec, "attempt": 17}
        data.update(group=True, override=long_spec, path={"at": now, "stages": [stage, stage]})
        data["accounts"].append({"suffix": "5678", "status": "online", "serving": False, "muted": True, "member": True})
        data["routes"][0].update(candidates=[long_spec] * 20, local=20, states=["error", "ok", "paused", "idle"] * 5,
                                 success=dict(**stage, at=now.isoformat()))
        with Image.open(BytesIO(render_status_card(data))) as image:
            self.assertEqual(image.width, 1080)
            self.assertGreater(image.height, height)
            image.verify()
