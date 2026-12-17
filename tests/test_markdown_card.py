import unittest
from io import BytesIO
from unittest.mock import patch

import nonebot
from PIL import Image, ImageDraw, ImageFont

nonebot.init()

from src.plugins.llm_chat.markdown_card import MarkdownCardUnsupported, render_markdown_card, render_markdown_cards


def _ranking(count):
    rows = [f"| {i} | team{i:03} |" for i in range(1, count + 1)]
    return "# 今日排名\n\n## 详细名单\n\n| 名次 | 参赛队 |\n|---:|---|\n" + "\n".join(rows)


class MarkdownCardTests(unittest.TestCase):
    def test_report_preserves_rich_text_lists_and_table_cells_on_one_sheet(self):
        source = """# 消息量统计

过去一周，**总量**有所上升。

## 每日观察

| 日期 | 合计 | 说明 |
| --- | ---: | :---: |
| 周二 | 1,600 | 安静 |
| 周三 | **2,300** | 比上一天略多，较长的表格单元也要完整换行 |

## 接下来

3. 先核对日期
4. 再看变化

- 看看午后活跃度

> 只计有回执的记录。
"""
        runs = []
        original = ImageDraw.ImageDraw.text

        def capture(draw, xy, text, *args, **kwargs):
            box = draw.textbbox(xy, text, font=kwargs["font"], anchor=kwargs["anchor"])
            runs.append((text, kwargs["fill"], box))
            return original(draw, xy, text, *args, **kwargs)

        with patch.object(ImageDraw.ImageDraw, "text", capture):
            data = render_markdown_card(source)
        with Image.open(BytesIO(data)) as card:
            self.assertEqual((card.format, card.mode, card.width), ("PNG", "RGB", 1080))
            card.verify()
            for text, _, (x1, y1, x2, y2) in runs:
                with self.subTest(text=text):
                    self.assertTrue(0 <= x1 <= x2 <= card.width)
                    self.assertTrue(0 <= y1 <= y2 <= card.height)
        visible = "".join(text for text, _, _ in runs)
        for expected in ("消息量统计", "过去一周，总量有所上升", "每日观察", "周三2,300", "较长的表格单元也要完整换行",
                         "3.先核对日期", "4.再看变化", "看看午后活跃度", "只计有回执的记录"):
            self.assertIn(expected, visible)
        for markup in ("**", "|", "#", ">"):
            self.assertNotIn(markup, visible)
        colors = {text: color for text, color, _ in runs}
        self.assertNotEqual(colors["总量"], colors["有所上升。"])

    def _render_with_text(self, source):
        drawn = []
        original = ImageDraw.ImageDraw.text

        def capture(draw, xy, text, *args, **kwargs):
            drawn.append(text)
            return original(draw, xy, text, *args, **kwargs)

        with patch.object(ImageDraw.ImageDraw, "text", capture):
            cards = render_markdown_cards(source)
        return cards, drawn

    def test_report_without_heading_keeps_lines_and_does_not_crop_after_sixteen(self):
        source = "\r\n".join(f"记录 {item}" for item in range(1, 21))
        measure = ImageFont.FreeTypeFont.getlength

        def measure_glyphs(font, text, *args, **kwargs):
            self.assertNotIn("\n", text)
            return measure(font, text, *args, **kwargs)

        with patch.object(ImageFont.FreeTypeFont, "getlength", measure_glyphs):
            _, drawn = self._render_with_text(source)
        self.assertEqual(drawn, source.splitlines())

    def test_rankings_fit_one_sheet_with_a_wide_name_column(self):
        long_name = "SyntheticResearchLongModelVersion"
        source = _ranking(25).replace("team001", long_name) + (
            "\n\n## 分组统计\n\n| 组别 | 数量 |\n|---|---:|\n"
            + "\n".join(f"| 第{i}组 | {i} |" for i in range(1, 6))
            + "\n\n> " + "仅统计当日已完成测试的队伍。" * 9
        )
        cards, drawn = self._render_with_text(source)
        self.assertEqual(len(cards), 1)
        self.assertIn(long_name, drawn)
        self.assertIn("team025", drawn)
        self.assertIn("第5组", drawn)
        self.assertEqual("".join(drawn).count("仅统计当日已完成测试的队伍。"), 9)

    def test_single_page_does_not_reserve_space_for_an_unused_page_number(self):
        with Image.open(BytesIO(render_markdown_card(_ranking(42)))) as card:
            self.assertEqual(card.height, 2676)

    def test_long_table_pages_repeat_headers_without_losing_or_duplicating_rows(self):
        for count, total in ((60, 2), (100, 3)):
            with self.subTest(rows=count):
                cards, drawn = self._render_with_text(_ranking(count))
                self.assertEqual(len(cards), total)
                start = 0
                for number in range(1, total + 1):
                    end = drawn.index(f"{number} / {total}", start)
                    page = drawn[start:end]
                    for header in ("今日排名", "详细名单", "名次", "参赛队"):
                        self.assertEqual(page.count(header), 1)
                    self.assertTrue(any(t.startswith("team") for t in page))
                    start = end + 1
                self.assertEqual(start, len(drawn))
                self.assertEqual([t for t in drawn if t.startswith("team")],
                                 [f"team{i:03}" for i in range(1, count + 1)])

    def test_page_limits_reject_the_whole_report(self):
        with self.assertRaises(MarkdownCardUnsupported):
            render_markdown_card(_ranking(60))
        with self.assertRaises(MarkdownCardUnsupported):
            render_markdown_cards(_ranking(150))

    def test_code_links_math_and_raw_html_require_copyable_delivery(self):
        for fragment in (
            "~~~python\n    print(1)\n~~~", "    indentation", "`value`",
            "[资料](/local)", "[ref]: /source", "https://example.org", "![图](file:///private)",
            r"\[x^2\]", r"\(a+b\)", "$x+y$", "$$E=mc^2$$", "<script>alert(1)</script>", "内联 <b>标签</b>",
        ):
            with self.subTest(fragment=fragment), self.assertRaises(MarkdownCardUnsupported):
                render_markdown_card("## 不能省略附件\n\n前面内容正常\n\n" + fragment)

    def test_title_over_two_lines_is_rejected(self):
        # Setext preserves explicit line breaks even with Pillow's narrow fallback font.
        for title in ("第一行\n第二行\n第三行\n===", "# " + "长标题" * 200):
            with self.subTest(title=title[:12]), self.assertRaisesRegex(MarkdownCardUnsupported, "^title_height$"):
                render_markdown_card(title)

    def test_no_partial_output_for_oversize_or_unsupported_structure(self):
        for text in (
            "", "#", "标题\n\n>", "字" * 9000, "行\n" * 72, "x" * 400,
            "1. 一\n   - 嵌套", "A|B\n---|---\n1|2|不可丢失的列", "|".join("ABCDEF") + "\n" + "|".join(["---"] * 6),
        ):
            with self.subTest(text=text[:40]), self.assertRaises(MarkdownCardUnsupported):
                render_markdown_card(text)
