import unittest
from io import BytesIO
from unittest.mock import patch

import nonebot
from PIL import Image, ImageDraw

nonebot.init()

from src.plugins.llm_chat.markdown_card import MarkdownCardUnsupported, render_markdown_card  # noqa: E402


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

    def test_report_without_heading_keeps_lines_and_does_not_crop_after_sixteen(self):
        source = "\r\n".join(f"记录 {item}" for item in range(1, 21))
        drawn = []
        original = ImageDraw.ImageDraw.text

        def capture(draw, xy, text, *args, **kwargs):
            drawn.append(text)
            return original(draw, xy, text, *args, **kwargs)

        with patch.object(ImageDraw.ImageDraw, "text", capture):
            render_markdown_card(source)
        self.assertEqual(drawn, source.splitlines())

    def test_code_links_math_and_raw_html_require_copyable_delivery(self):
        for fragment in (
            "~~~python\n    print(1)\n~~~", "    indentation", "`value`",
            "[资料](/local)", "[ref]: /source", "https://example.org", "![图](file:///private)",
            r"\[x^2\]", r"\(a+b\)", "$x+y$", "$$E=mc^2$$", "<script>alert(1)</script>", "内联 <b>标签</b>",
        ):
            with self.subTest(fragment=fragment), self.assertRaises(MarkdownCardUnsupported):
                render_markdown_card("## 不能省略附件\n\n前面内容正常\n\n" + fragment)

    def test_no_partial_output_for_oversize_or_unsupported_structure(self):
        for text in (
            "", "#", "标题\n\n>", "字" * 9000, "行\n" * 72, "x" * 200, "# " + "长标题" * 24,
            "1. 一\n   - 嵌套", "A|B\n---|---\n1|2|不可丢失的列", "|".join("ABCDEF") + "\n" + "|".join(["---"] * 6),
        ):
            with self.subTest(text=text[:40]), self.assertRaises(MarkdownCardUnsupported):
                render_markdown_card(text)
