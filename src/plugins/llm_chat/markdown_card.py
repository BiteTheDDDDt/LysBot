"""Offline report cards. Unsupported Markdown stays available as the original message."""
import re
from collections.abc import Callable
from dataclasses import dataclass
from math import ceil

from markdown_it import MarkdownIt
from markdown_it.tree import SyntaxTreeNode
from PIL import ImageDraw

from .card_renderer import (
    ACCENT_CYAN,
    ACCENT_VIOLET,
    MAX_CARD_HEIGHT,
    SVG_WIDTH,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    _draw_translucent_panel,
    _get_font,
    _paint_editorial_background,
    card_png,
    rounded_box,
)
from .card_text import draw_text, text_bbox, text_width, words
from .config import PERSONA
from .status_card import _header_art


class MarkdownCardUnsupported(ValueError):
    """The complete reply should be delivered in a copyable format."""


_LEFT, _WIDTH = 68, SVG_WIDTH - 136
_PANEL_TOP, _PANEL_BOTTOM = 29, 32
_COPYABLE = re.compile(r"://|www\.|\]\(|\\(?:\[|\(|begin\{)|\$\$|(?<!\\)\$[^\s$][^$\n]*\$(?!\d)", re.IGNORECASE)


def _parse(text):
    # Bound table amplification before parsing. Markdown permits padding every short row with empty cells.
    if (not text.strip() or len(text) > 6000 or text.count("\n") > 200 or text.count("|") > 768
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
        for word in words(text, markdown=True):
            # A line break has no advance. Some RAQM builds reject it as a glyph.
            length = 0 if word == "\n" else text_width(word, font)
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


def _write(image, rows, x, y, width, size, *, color=TEXT_SECONDARY, highlight="#087b68", align="left"):
    for line, length in rows:
        offset = width - length
        at = x + (offset if align == "right" else offset / 2 if align == "center" else 0)
        for text, bold in line:
            font = _get_font(size, bold)
            left, _, right, bottom = text_bbox(text, font, anchor="lm")
            if at + left < x - 6 or at + right > x + width + 6 or y + bottom > MAX_CARD_HEIGHT:
                raise MarkdownCardUnsupported("text_overflow")
            draw_text(image, (at, y), text, font=font, fill=highlight if bold else color, anchor="lm")
            at += text_width(text, font)
        y += size + 16
    return y


@dataclass
class _Band:
    """A measured row, heading or paragraph and its drawing operation."""
    height: int
    paint: Callable


def _column_widths(rows):
    """Reserve unbreakable words, then share the rest according to column demand."""
    minimum = [90] * len(rows[0].children)
    preferred = minimum.copy()
    for index, row in enumerate(rows):
        for col, cell in enumerate(row.children):
            lengths = [text_width(word, _get_font(29, strong))
                       for text, strong in _runs(cell, bold=not index)
                       for word in words(text, markdown=True) if word != "\n"]
            minimum[col] = max(minimum[col], ceil(max(lengths, default=0)) + 32)
            preferred[col] = max(preferred[col], ceil(sum(lengths)) + 32)
    if sum(minimum) > _WIDTH:
        raise MarkdownCardUnsupported("table_width")
    # If every column fits on one line, keep the relative widths. Otherwise
    # allocate only to columns which would still wrap at their minimum.
    if sum(preferred) <= _WIDTH:
        base = weights = preferred
    else:
        base = minimum
        weights = [p - m for p, m in zip(preferred, minimum)]
    spare = _WIDTH - sum(base)
    total = sum(weights)
    widths = [w + spare * weight // total for w, weight in zip(base, weights)]
    widths[-1] += _WIDTH - sum(widths)
    return widths


def _table_row(row, widths, *, header):
    cells = [_lines(cell, 29, width - 32, bold=header)
             for cell, width in zip(row.children, widths)]
    height = max(map(len, cells)) * 45 + 8

    def paint(layer, draw, y):
        if header:
            rounded_box(layer, (_LEFT, y, _LEFT + _WIDTH, y + height), 14, "#d8eee9")
        else:
            draw.line((_LEFT + 8, y + height, _LEFT + _WIDTH - 8, y + height), fill="#cddfdf")
        x = _LEFT + 16
        for cell, lines, width in zip(row.children, cells, widths):
            align = cell.attrs.get("style", "").removeprefix("text-align:")
            mid = y + (height - (len(lines) - 1) * 45) // 2
            _write(layer, lines, x, mid, width - 32, 29, align=align,
                   highlight="#315e5b" if header else "#087b68")
            x += width

    return _Band(height, paint)


def _heading(node, number, accent):
    rows = _lines(node, 35, _WIDTH - 86, bold=True)

    def paint(layer, draw, y):
        rounded_box(layer, (_LEFT, y + 3, _LEFT + 66, y + 48), 15, accent)
        draw.text((_LEFT + 33, y + 25), f"{number:02d}", font=_get_font(24, True), fill="white", anchor="mm")
        _write(layer, rows, _LEFT + 86, y + 25, _WIDTH - 86, 35, highlight=TEXT_PRIMARY)

    return _Band(len(rows) * 51 + 15, paint)


def _list_item(item, index, ordered, indent, accent):
    if len(item.children) != 1 or item[0].type != "paragraph":
        raise MarkdownCardUnsupported("nested_list")
    lines = _lines(item[0], 32, _WIDTH - indent)

    def paint(layer, draw, y):
        if ordered:
            draw.text((_LEFT, y + 24), f"{index}.", font=_get_font(30, True), fill=accent, anchor="lm")
        else:
            rounded_box(layer, (_LEFT + 4, y + 17, _LEFT + 18, y + 31), 7, accent)
        _write(layer, lines, _LEFT + indent, y + 24, _WIDTH - indent, 32)

    return _Band(len(lines) * 48 + 8, paint)


def _bands(node, accent):
    if node.type == "table":
        rows = [row for section in node.children for row in section.children]
        widths = _column_widths(rows)
        for index, row in enumerate(rows):
            yield _table_row(row, widths, header=index == 0)
    elif node.type == "hr":
        yield _Band(26, lambda layer, draw, y: draw.line((_LEFT, y + 7, _LEFT + _WIDTH, y + 7), fill="#b8d0c9", width=2))
    elif node.type == "paragraph":
        rows = _lines(node, 32, _WIDTH)
        yield _Band(len(rows) * 48 + 14, lambda layer, draw, y: _write(layer, rows, _LEFT, y + 24, _WIDTH, 32))
    elif node.type == "blockquote" and node.children:
        quotes = [_lines(child, 28, _WIDTH - 28) for child in node.children]

        def paint(layer, draw, y):
            start = y
            for lines in quotes:
                y = _write(layer, lines, _LEFT + 28, y + 22, _WIDTH - 28, 28, color=TEXT_MUTED) - 14
            rounded_box(layer, (_LEFT, start, _LEFT + 5, y - 8), 2, accent)

        yield _Band(sum(len(lines) * 44 + 8 for lines in quotes) + 4, paint)
    elif node.type in {"ordered_list", "bullet_list"}:
        ordered = node.type == "ordered_list"
        first = int(node.attrs.get("start", 1))
        indent = round(_get_font(30, True).getlength(str(first + len(node.children)) + ".")) + 16 if ordered else 36
        for index, item in enumerate(node.children, first):
            yield _list_item(item, index, ordered, indent, accent)
    else:
        raise MarkdownCardUnsupported(node.type)


def _panels(blocks):
    sections = []
    for node in blocks:
        if not sections or node.type == "heading":
            sections.append([])
        sections[-1].append(node)

    number = 0
    for section in sections:
        accent = (ACCENT_CYAN, ACCENT_VIOLET)[number % 2]
        bands = []
        if section[0].type == "heading":
            number += 1
            if len(section) == 1:
                raise MarkdownCardUnsupported("empty_section")
            bands.append(_heading(section.pop(0), number, accent))
        for node in section:
            bands.extend(_bands(node, accent))
        height = _PANEL_TOP + sum(band.height for band in bands) + _PANEL_BOTTOM
        yield accent, bands, height


def render_markdown_card(text: str) -> bytes:
    """Measure the full report before allocating a single canvas at its natural height."""
    blocks = _parse(text.replace("\r\n", "\n").replace("\r", "\n"))
    title = _lines(blocks.pop(0), 44, _WIDTH, bold=True) if blocks[0].type == "heading" else None
    if title and len(title) > 2:
        raise MarkdownCardUnsupported("title_height")
    panels = list(_panels(blocks))
    y = 260 if title else 28
    height = y + sum(h for _, _, h in panels) + 10
    if height > MAX_CARD_HEIGHT:
        raise MarkdownCardUnsupported("card_too_tall")

    image = _paint_editorial_background(height)
    draw = ImageDraw.Draw(image)
    if title:
        rounded_box(image, (28, 28, 1052, 242), 34, _header_art())
        font = _get_font(32, True)
        if "\n" in PERSONA.name or text_width(PERSONA.name, font) > 850:
            raise MarkdownCardUnsupported("name_width")
        draw_text(image, (154, 80), PERSONA.name, font=font, fill="#d4fff5", anchor="lm")
        _write(image, title, _LEFT, 168 if len(title) == 1 else 139, _WIDTH, 44, highlight="white")

    for accent, bands, height in panels:
        bottom = y + height - _PANEL_BOTTOM + 14
        _draw_translucent_panel(image, (32, y, SVG_WIDTH - 32, bottom), accent=accent, radius=30)
        y += _PANEL_TOP
        for band in bands:
            band.paint(image, draw, y)
            y += band.height
        y += _PANEL_BOTTOM
    return card_png(image.convert("RGB"), text=text)
