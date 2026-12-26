import os
import unittest
from unittest.mock import patch

import nonebot
from PIL import Image, ImageDraw, features

nonebot.init()
from src.plugins.llm_chat import card_renderer as cards
from src.plugins.llm_chat import card_text as ct
from src.plugins.llm_chat.card_templates import build_card


class CardEmojiTests(unittest.TestCase):
    def test_wrapping_truncation_and_word_edges_preserve_clusters(self):
        font = cards._get_font(26)
        pen = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
        for icon in ("👩🏽‍💻", "🏳️‍🌈", "🇨🇳", "1️⃣", "❤️‍🔥", "👨‍👩‍👧‍👦", "e\u0301"):
            with self.subTest(icon=icon):
                self.assertEqual(ct.graphemes(icon), [icon])
                self.assertEqual(list(ct.words("abc29" + icon + "好")), ["abc29", icon, "好"])
                self.assertEqual(ct.prefix("好" + icon, len(icon)), "好")
                width = max(ct.text_bbox(icon, font)[2], ct.text_bbox("好", font)[2])
                self.assertEqual(cards.wrap_card_text("好" + icon, font, width, pen), ["好", icon])
                self.assertEqual(cards.wrap_text_pixel("好" + icon, font, width, pen), ["好", icon])
                clipped = cards._clamp_wrapped_lines(["好" + icon, "后文"], 1, font, font.getbbox("好…")[2])
                self.assertEqual(clipped, ["好…"])
        self.assertEqual(list(ct.words("1,230.5%👍🏽！", markdown=True)), ["1,230.5%", "👍🏽！"])
        doc = build_card("news", {}, group_name="群" * 47 + "🇨🇳", group_id=7, date_label="今天")
        self.assertTrue(doc.label.endswith("群" * 47))

    def test_missing_font_uses_measured_label_without_altering_history(self):
        icon = "👩🏽‍💻"
        font = cards._get_font(26)
        self.addCleanup(ct._glyph.cache_clear)
        ct._glyph.cache_clear()
        with patch.object(ct, "_emoji_font", return_value=None):
            fallback = ct._glyph(icon, 26)
            self.assertIsInstance(fallback, str)
            self.assertIn("程序员", fallback)
            self.assertAlmostEqual(ct.text_width(icon, font), font.getlength(fallback))
            rendered = cards.render_document(cards.CardDocument(icon, "", [cards.CardBlock("", [icon])]))
        self.assertEqual(rendered.info["card_text"], f"{icon}\n{icon}")

    def test_deployed_font_draws_one_color_glyph_and_respects_alignment(self):
        if os.environ.get("REQUIRE_CARD_EMOJI") != "1" and (
            not features.check("raqm") or not ct._emoji_font() or "Noto" not in ct._emoji_font().getname()[0]
        ):
            self.skipTest("The production font and shaping engine are tested on Linux")
        self.assertTrue(features.check("raqm"))
        self.assertIsNotNone(ct._emoji_font())
        font = cards._get_font(32)
        for icon in ("😂", "👩🏽‍💻", "🇨🇳", "❤️‍🔥", "1️⃣", "🏳️‍🌈"):
            with self.subTest(icon=icon):
                self.assertEqual(ct.text_width(icon, font), 34)
                image = Image.new("RGBA", (120, 64))
                ct.draw_text(image, (100, 32), icon, anchor="rm", font=font, fill="black")
                left, top, right, bottom = image.getbbox()
                self.assertTrue(66 <= left < right <= 100)
                self.assertTrue(7 <= top < bottom <= 57)
                colors = image.getcolors(120 * 64)
                self.assertTrue(any(a > 200 and max(r, g, b) - min(r, g, b) > 60 for _, (r, g, b, a) in colors))
        for text in ("©", "™", "123 # *"):
            self.assertEqual(ct.text_width(text, font), font.getlength(text))
