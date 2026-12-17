"""Offline report cards. Unsupported Markdown stays available as the original message."""
import re
from collections.abc import Callable
from dataclasses import dataclass
from math import ceil

from markdown_it import MarkdownIt
from markdown_it.tree import SyntaxTreeNode
from PIL import Image, ImageDraw

from .card_renderer import (
    ACCENT_CYAN,
    ACCENT_VIOLET,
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
from .config import PERSONA
from .status_card import _header_art


class MarkdownCardUnsupported(ValueError):
    """The complete reply should be delivered in a copyable format."""


# Keep the same readable type size on every page. Never ellipsize the answer.
_MAX_HEIGHT = 2680
_MAX_PAGES = 3
_LEFT, _WIDTH = 68, SVG_WIDTH - 136
_PANEL_TOP, _PANEL_BOTTOM = 29, 32
_PAGE_NUMBER_HEIGHT = 42
_COPYABLE = re.compile(r"://|www\.|\]\(|\\(?:\[|\(|begin\{)|\$\$|(?<!\\)\$[^\s$][^$\n]*\$(?!\d)", re.IGNORECASE)
_WORD = re.compile(r"\n|(?:[A-Za-z0-9]+(?:[.,:][0-9]+)*%?|.)[，。！？、；：,.!?）】」]*")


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
        for word in _WORD.findall(text):
            # A line break has no advance. Some RAQM builds reject it as a glyph.
            length = 0 if word == "\n" else font.getlength(word)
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


@dataclass
class _Band:
    """An indivisible unit: a table row, list item, heading or paragraph."""
    height: int
    paint: Callable
    header: "_Band | None" = None


def _column_widths(rows):
    """Reserve unbreakable words, then share the rest according to column demand."""
    minimum = [90] * len(rows[0].children)
    preferred = minimum.copy()
    for index, row in enumerate(rows):
        for col, cell in enumerate(row.children):
            lengths = [_get_font(29, strong).getlength(word)
                       for text, strong in _runs(cell, bold=not index) for word in _WORD.findall(text) if word != "\n"]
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


def _table_row(row, widths, header=None):
    cells = [_lines(cell, 29, width - 32, bold=header is None)
             for cell, width in zip(row.children, widths)]
    height = max(map(len, cells)) * 45 + 8

    def paint(layer, draw, y):
        if header is None:
            rounded_box(layer, (_LEFT, y, _LEFT + _WIDTH, y + height), 14, "#d8eee9")
        else:
            draw.line((_LEFT + 8, y + height, _LEFT + _WIDTH - 8, y + height), fill="#cddfdf")
        x = _LEFT + 16
        for cell, lines, width in zip(row.children, cells, widths):
            align = cell.attrs.get("style", "").removeprefix("text-align:")
            mid = y + (height - (len(lines) - 1) * 45) // 2
            _write(draw, lines, x, mid, width - 32, 29, align=align,
                   highlight="#315e5b" if header is None else "#087b68")
            x += width

    return _Band(height, paint, header)


def _heading(node, number, accent):
    rows = _lines(node, 35, _WIDTH - 86, bold=True)

    def paint(layer, draw, y):
        rounded_box(layer, (_LEFT, y + 3, _LEFT + 66, y + 48), 15, accent)
        draw.text((_LEFT + 33, y + 25), f"{number:02d}", font=_get_font(24, True), fill="white", anchor="mm")
        _write(draw, rows, _LEFT + 86, y + 25, _WIDTH - 86, 35, highlight=TEXT_PRIMARY)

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
        _write(draw, lines, _LEFT + indent, y + 24, _WIDTH - indent, 32)

    return _Band(len(lines) * 48 + 8, paint)


def _bands(node, accent):
    if node.type == "table":
        rows = [row for section in node.children for row in section.children]
        widths = _column_widths(rows)
        header = _table_row(rows[0], widths)
        if len(rows) == 1:
            yield header
        for row in rows[1:]:
            yield _table_row(row, widths, header)
    elif node.type == "hr":
        yield _Band(26, lambda layer, draw, y: draw.line((_LEFT, y + 7, _LEFT + _WIDTH, y + 7), fill="#b8d0c9", width=2))
    elif node.type == "paragraph":
        rows = _lines(node, 32, _WIDTH)
        yield _Band(len(rows) * 48 + 14, lambda layer, draw, y: _write(draw, rows, _LEFT, y + 24, _WIDTH, 32))
    elif node.type == "blockquote" and node.children:
        quotes = [_lines(child, 28, _WIDTH - 28) for child in node.children]

        def paint(layer, draw, y):
            start = y
            for lines in quotes:
                y = _write(draw, lines, _LEFT + 28, y + 22, _WIDTH - 28, 28, color=TEXT_MUTED) - 14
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


def _paginate(blocks, top, limit):
    sections = []
    for node in blocks:
        if not sections or node.type == "heading":
            sections.append([])
        sections[-1].append(node)

    pages = [[]]
    y = top
    number = 0
    for section in sections:
        accent = (ACCENT_CYAN, ACCENT_VIOLET)[number % 2]
        heading = []
        if section[0].type == "heading":
            number += 1
            heading = [_heading(section.pop(0), number, accent)]
        bands = [band for node in section for band in _bands(node, accent)]
        if not bands:
            raise MarkdownCardUnsupported("empty_section")
        start = 0
        while start < len(bands):
            # Keep section titles and table headers with at least one content row.
            panel = heading.copy()
            height = _PANEL_TOP + sum(b.height for b in panel) + _PANEL_BOTTOM
            end = start
            while end < len(bands):
                band = bands[end]
                header = band.header if end == start or band.header is not bands[end - 1].header else None
                extra = band.height + (header.height if header else 0)
                last = section is sections[-1] and end == len(bands) - 1
                footer = 0 if last and len(pages) == 1 else _PAGE_NUMBER_HEIGHT
                if y + height + extra + footer + 10 > _MAX_HEIGHT:
                    break
                if header:
                    panel.append(header)
                panel.append(band)
                height += extra
                end += 1
            if end > start:
                pages[-1].append((accent, panel))
                y += height
                start = end
            if start < len(bands):
                if not pages[-1] or len(pages) == limit:
                    raise MarkdownCardUnsupported("page_height")
                pages.append([])
                y = top
    return pages


def _render_page(title, panels, index, total):
    layer = Image.new("RGBA", (SVG_WIDTH, _MAX_HEIGHT))
    draw = ImageDraw.Draw(layer)
    y = 28
    if title:
        rounded_box(layer, (28, 28, 1052, 242), 34, _header_art())
        font = _get_font(32, True)
        if "\n" in PERSONA.name or font.getlength(PERSONA.name) > 850:
            raise MarkdownCardUnsupported("name_width")
        draw.text((154, 80), PERSONA.name, font=font, fill="#d4fff5", anchor="lm")
        _write(draw, title, _LEFT, 168 if len(title) == 1 else 139, _WIDTH, 44, highlight="white")
        y = 260

    boxes = []
    for accent, bands in panels:
        top = y
        y += _PANEL_TOP
        for band in bands:
            band.paint(layer, draw, y)
            y += band.height
        boxes.append(((32, top, SVG_WIDTH - 32, y + 14), accent))
        y += _PANEL_BOTTOM
    if total > 1:
        draw.text((SVG_WIDTH // 2, y + 12), f"{index} / {total}", font=_get_font(26, True), fill=TEXT_MUTED, anchor="mm")
        y += _PAGE_NUMBER_HEIGHT
    image = _paint_editorial_background(y + 10)
    for box, accent in boxes:
        _draw_translucent_panel(image, box, accent=accent, radius=30)
    image.alpha_composite(layer)
    return card_png(image.convert("RGB"))


def render_markdown_cards(text: str, *, max_pages: int = _MAX_PAGES) -> list[bytes]:
    """Plan all sheets before painting. Unsupported content falls back as one whole reply."""
    blocks = _parse(text.replace("\r\n", "\n").replace("\r", "\n"))
    title = _lines(blocks.pop(0), 44, _WIDTH, bold=True) if blocks[0].type == "heading" else None
    if title and len(title) > 2:
        raise MarkdownCardUnsupported("title_height")
    pages = _paginate(blocks, 260 if title else 28, max(1, min(max_pages, _MAX_PAGES)))
    return [_render_page(title, panels, i, len(pages)) for i, panels in enumerate(pages, 1)]


def render_markdown_card(text: str) -> bytes:
    """Single-sheet callers must never receive only the first page of a report."""
    return render_markdown_cards(text, max_pages=1)[0]
