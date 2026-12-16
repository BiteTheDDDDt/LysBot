"""One offline report image. Unsupported Markdown stays available as the original message."""
import re

from markdown_it import MarkdownIt
from markdown_it.tree import SyntaxTreeNode
from PIL import Image, ImageDraw

from .card_renderer import (
    ACCENT_CYAN, ACCENT_VIOLET, SVG_WIDTH, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY,
    _draw_translucent_panel, _get_font, _paint_editorial_background, card_png, rounded_box,
)
from .config import PERSONA
from .status_card import _header_art


class MarkdownCardUnsupported(ValueError):
    """The complete reply should be delivered in a copyable format."""


# A single screen-friendly sheet. Never paginate, shrink the type or ellipsize the answer.
_MAX_HEIGHT = 2240
_LEFT, _WIDTH = 68, SVG_WIDTH - 136
_COPYABLE = re.compile(r"://|www\.|\]\(|\\(?:\[|\(|begin\{)|\$\$|(?<!\\)\$[^\s$][^$\n]*\$(?!\d)", re.I)
_WORD = re.compile(r"\n|(?:[A-Za-z0-9]+(?:[.,:][0-9]+)*%?|.)[，。！？、；：,.!?）】」]*")


def _parse(text):
    # Bound table amplification before parsing. Markdown permits padding every short row with empty cells.
    if (not text.strip() or len(text) > 6000 or text.count("\n") > 200 or text.count("|") > 256
            or _COPYABLE.search(text)):
        raise MarkdownCardUnsupported("copyable_or_oversize")
    env = {}
    # Parse only. Raw HTML tokens, links, images and code are rejected by the block/inline visitors.
    tokens = MarkdownIt("commonmark").enable("table").parse(text, env)
    if not tokens or env.get("references"):
        raise MarkdownCardUnsupported("empty_or_reference")
    root = SyntaxTreeNode(tokens)
    if not any(n.type == "text" and n.content.strip() for n in root.walk()):
        raise MarkdownCardUnsupported("empty")
    source = text.split("\n")
    for row in (n for n in root.walk() if n.type == "tr"):
        # Markdown parsers silently drop cells after the last column defined in the header.
        raw = source[row.map[0]].strip().replace(r"\|", "x")
        columns = raw.removeprefix("|").removesuffix("|").count("|") + 1
        if columns != len(row.children) or columns > 5:
            raise MarkdownCardUnsupported("table_columns")
    return root.children


def _runs(node, bold=False):
    if node.type == "text":
        yield node.content, bold
    elif node.type in {"hardbreak", "softbreak"}:
        yield "\n", bold
    elif node.type in {"heading", "paragraph", "th", "td", "inline", "strong", "em"}:
        for child in node.children:
            yield from _runs(child, bold or node.type in {"strong", "em"})
    else:
        raise MarkdownCardUnsupported(node.type)


def _lines(node, size, width, bold=False):
    """Measure styled text once, preserving English words, numeric units and closing punctuation."""
    rows = []
    line, used = [], 0
    for text, strong in _runs(node, bold):
        font = _get_font(size, strong)
        for word in _WORD.findall(text):
            length = font.getlength(word)
            if length > width:
                raise MarkdownCardUnsupported("unbreakable_word")
            if word == "\n" or used + length > width:
                rows.append((line, used))
                line, used = [], 0
            if not line and word.isspace():
                continue
            if line and line[-1][1] == strong:
                line[-1] = (line[-1][0] + word, strong)
            else:
                line.append((word, strong))
            used += length
    rows.append((line, used))
    return rows


def _write(draw, rows, x, y, width, size, *, color=TEXT_SECONDARY, highlight="#087b68", align="left"):
    for line, length in rows:
        offset = width - length
        at = x + (offset if align == "right" else offset / 2 if align == "center" else 0)
        for text, bold in line:
            font = _get_font(size, bold)
            bounds = draw.textbbox((at, y), text, anchor="lm", font=font)
            if bounds[0] < x - 6 or bounds[2] > x + width + 6 or bounds[3] > _MAX_HEIGHT:
                raise MarkdownCardUnsupported("text_overflow")
            draw.text((at, y), text, font=font, fill=highlight if bold else color, anchor="lm")
            at += font.getlength(text)
        y += size + 16
    return y


def _table(layer, draw, node, y):
    for index, row in enumerate(row for section in node.children for row in section.children):
        cell_width = _WIDTH // len(row.children)
        width = cell_width - 32
        cells = [_lines(cell, 29, width, bold=not index) for cell in row.children]
        height = max(map(len, cells)) * 45 + 14
        if not index:
            rounded_box(layer, (_LEFT, y, _LEFT + _WIDTH, y + height), 14, "#d8eee9")
        elif index > 1:
            draw.line((_LEFT + 8, y, _LEFT + _WIDTH - 8, y), fill="#cddfdf")
        for col, (cell, rows) in enumerate(zip(row.children, cells)):
            align = cell.attrs.get("style", "").removeprefix("text-align:")
            mid = y + (height - (len(rows) - 1) * 45) // 2
            _write(draw, rows, _LEFT + col * cell_width + 16, mid, width, 29, align=align,
                   highlight="#315e5b" if not index else "#087b68")
        y += height
    return y + 12


def _block(layer, draw, node, y, accent):
    if node.type == "table":
        return _table(layer, draw, node, y)
    if node.type == "hr":
        draw.line((_LEFT, y + 7, _LEFT + _WIDTH, y + 7), fill="#b8d0c9", width=2)
        return y + 26
    if node.type == "paragraph":
        return _write(draw, _lines(node, 32, _WIDTH), _LEFT, y + 24, _WIDTH, 32) - 10
    if node.type == "blockquote" and node.children:
        start = y
        for child in node.children:
            y = _write(draw, _lines(child, 28, _WIDTH - 28), _LEFT + 28, y + 22, _WIDTH - 28, 28, color=TEXT_MUTED) - 14
        rounded_box(layer, (_LEFT, start, _LEFT + 5, y - 8), 2, accent)
        return y + 4
    if node.type in {"ordered_list", "bullet_list"}:
        ordered = node.type == "ordered_list"
        first = int(node.attrs.get("start", 1))
        indent = round(_get_font(30, True).getlength(str(first + len(node.children)) + ".")) + 16 if ordered else 36
        for index, item in enumerate(node.children, first):
            if len(item.children) != 1 or item[0].type != "paragraph":
                raise MarkdownCardUnsupported("nested_list")
            if ordered:
                draw.text((_LEFT, y + 24), f"{index}.", font=_get_font(30, True), fill=accent, anchor="lm")
            else:
                rounded_box(layer, (_LEFT + 4, y + 17, _LEFT + 18, y + 31), 7, accent)
            rows = _lines(item[0], 32, _WIDTH - indent)
            y = _write(draw, rows, _LEFT + indent, y + 24, _WIDTH - indent, 32) - 16
        return y + 4
    raise MarkdownCardUnsupported(node.type)


def render_markdown_card(text: str) -> bytes:
    """Render one complete PNG or raise MarkdownCardUnsupported before any delivery."""
    blocks = _parse(text.replace("\r\n", "\n").replace("\r", "\n"))
    layer = Image.new("RGBA", (SVG_WIDTH, _MAX_HEIGHT))
    draw = ImageDraw.Draw(layer)
    y = 28
    if blocks[0].type == "heading":
        title = _lines(blocks.pop(0), 44, _WIDTH, bold=True)
        if len(title) > 2:
            raise MarkdownCardUnsupported("title_height")
        rounded_box(layer, (28, 28, 1052, 242), 34, _header_art())
        font = _get_font(32, True)
        if "\n" in PERSONA.name or font.getlength(PERSONA.name) > 850:
            raise MarkdownCardUnsupported("name_width")
        draw.text((154, 80), PERSONA.name, font=font, fill="#d4fff5", anchor="lm")
        _write(draw, title, _LEFT, 168 if len(title) == 1 else 139, _WIDTH, 44, highlight="white")
        y = 260

    sections = []
    for node in blocks:
        if not sections or node.type == "heading":
            sections.append([])
        sections[-1].append(node)

    panels = []
    number = 0
    for section in sections:
        top = y
        y += 29
        accent = (ACCENT_CYAN, ACCENT_VIOLET)[number % 2]
        if section[0].type == "heading":
            number += 1
            rows = _lines(section.pop(0), 35, _WIDTH - 86, bold=True)
            rounded_box(layer, (_LEFT, y + 3, _LEFT + 66, y + 48), 15, accent)
            draw.text((_LEFT + 33, y + 25), f"{number:02d}", font=_get_font(24, True), fill="white", anchor="mm")
            y = _write(draw, rows, _LEFT + 86, y + 25, _WIDTH - 86, 35, highlight=TEXT_PRIMARY) - 10
        for node in section:
            y = _block(layer, draw, node, y, accent)
        panels.append(((32, top, SVG_WIDTH - 32, y + 14), accent))
        y += 32

    if y + 10 > _MAX_HEIGHT:
        raise MarkdownCardUnsupported("page_height")
    image = _paint_editorial_background(y + 10)
    for box, accent in panels:
        _draw_translucent_panel(image, box, accent=accent, radius=30)
    image.alpha_composite(layer)
    return card_png(image.convert("RGB"))
