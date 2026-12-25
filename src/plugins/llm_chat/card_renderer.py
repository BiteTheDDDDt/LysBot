"""Shared Pillow card layout. Pure rendering: no LLM calls, network or delivery."""

from dataclasses import dataclass, field
from functools import lru_cache
from datetime import datetime
from io import BytesIO
from itertools import islice
from pathlib import Path
import re
import uuid
from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageFilter
from .paths import data_path


@dataclass
class CardBlock:
    heading: str
    entries: list[str] = field(default_factory=list)
    metadata: list[str] = field(default_factory=list)
    accent: tuple = (47, 139, 123)
    body_color: tuple = (54, 76, 71)
    image: Image.Image | None = None
    image_max_height: int = 600
    body_size: int = 26
    entry_lines: int = 16
    wrapped_body: list[str] | None = None


@dataclass
class CardDocument:
    title: str
    label: str
    blocks: list[CardBlock]
    subtitle: str = ""
    activity: str = ""
    footer: str = ""


def render_document(document: CardDocument) -> Image.Image:
    """Measure and draw once, using the same wrapping and spacing for every template."""
    if len(document.blocks) > 30:
        raise ValueError("too_many_card_blocks")
    measure = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    content_width = SVG_WIDTH - 2 * SVG_HORIZONTAL_PADDING
    left, right = SVG_HORIZONTAL_PADDING, SVG_WIDTH - SVG_HORIZONTAL_PADDING
    text_left, text_width = left + PANEL_INSET, CARD_BODY_WIDTH

    def lines(text, size, width, maximum, bold=False):
        font = _get_font(size, bold)
        wrapped = wrap_card_text(str(text)[:6000], font, width, measure)
        return _clamp_wrapped_lines(wrapped, maximum, font, width)

    labels = lines(document.label, 20, content_width, 2)
    titles = lines(document.title, 48, content_width, 3, True)
    subtitles = lines(document.subtitle, 26, content_width, 3)
    activity = lines(document.activity, 20, content_width, 2)
    footer = lines(document.footer, 18, content_width, 2)
    label_gap = 8 if labels else 0
    footer_gap = 10 if footer else 0
    header_height = len(labels) * 26 + label_gap + len(titles) * 56 + 6 + len(subtitles) * 32 + 16 + len(activity) * 26 + 12
    prepared = []
    for block in document.blocks:
        headings = lines(block.heading, 30, text_width - 76, 3, True)
        body = block.wrapped_body if block.wrapped_body is not None else [
            line for entry in block.entries for line in lines(entry, block.body_size, text_width, block.entry_lines)
        ]
        meta = [line for entry in block.metadata for line in lines(entry, 19, text_width, 3)]
        thumbnail = (
            ImageOps.contain(block.image, (text_width, block.image_max_height), Image.Resampling.LANCZOS).convert("RGBA")
            if block.image
            else None
        )
        body_offset = PANEL_TOP + (len(headings) * 36 + 6 if headings else 0)
        height = body_offset + len(body) * (block.body_size + 10) + 18
        if thumbnail is not None:
            height += thumbnail.height + (10 if body else 0)
        if meta:
            height += 8 + len(meta) * 25
        prepared.append((block, headings, body, meta, thumbnail, body_offset, height))
    height = (
        SVG_TOP_PADDING
        + header_height
        + sum(p[-1] for p in prepared)
        + max(0, len(prepared) - 1) * SECTION_GAP
        + SVG_BOTTOM_PADDING
        + footer_gap + len(footer) * 26
    )
    if height > MAX_CARD_HEIGHT:
        raise ValueError("card_too_tall")
    image = _paint_editorial_background(height)
    draw = ImageDraw.Draw(image)
    y = SVG_TOP_PADDING
    for text in labels:
        draw.text((SVG_HORIZONTAL_PADDING, y), text, font=_get_font(20), fill=TEXT_MUTED)
        y += 26
    y += label_gap
    for text in titles:
        draw.text((SVG_HORIZONTAL_PADDING, y), text, font=_get_font(48, True), fill=TEXT_PRIMARY)
        y += 56
    y += 6
    for text in subtitles:
        draw.text((SVG_HORIZONTAL_PADDING, y), text, font=_get_font(26), fill=TEXT_SECONDARY)
        y += 32
    _draw_accent_rule(image, y + 4)
    y += 16
    for text in activity:
        draw.text((SVG_HORIZONTAL_PADDING, y), text, font=_get_font(20), fill=TEXT_ACCENT)
        y += 26
    y += 12
    for index, (block, headings, body, meta, thumbnail, body_offset, height) in enumerate(prepared, 1):
        _draw_translucent_panel(image, (left, y, right, y + height), accent=block.accent)
        draw = ImageDraw.Draw(image)
        if headings:
            _draw_pill(
                image,
                (text_left, y + PANEL_TOP + 2),
                f"{index:02d}",
                _get_font(17, True),
                outline=block.accent,
                text_fill=block.accent,
                padding_x=12,
                padding_y=5,
            )
        for i, text in enumerate(headings):
            draw.text((text_left + 76, y + PANEL_TOP + i * 36), text, font=_get_font(30, True), fill=TEXT_PRIMARY)
        text_y = y + body_offset
        if thumbnail is not None:
            image.alpha_composite(thumbnail, (text_left + (text_width - thumbnail.width) // 2, text_y))
            text_y += thumbnail.height + (10 if body else 0)
            draw = ImageDraw.Draw(image)
        for text in body:
            draw.text((text_left, text_y), text, font=_get_font(block.body_size), fill=block.body_color)
            text_y += block.body_size + 10
        if meta:
            text_y += 8
        for text in meta:
            draw.text((text_left, text_y), text, font=_get_font(19), fill=TEXT_MUTED)
            text_y += 25
        y += height + (SECTION_GAP if index < len(prepared) else 0)
    y += footer_gap
    for text in footer:
        width = draw.textlength(text, font=_get_font(18))
        draw.text((SVG_WIDTH - SVG_HORIZONTAL_PADDING - width, y), text,
                  font=_get_font(18), fill=TEXT_MUTED)
        y += 26
    rendered = image.convert("RGB")
    # Only text that actually made it onto this page. No metadata is embedded in the PNG.
    visible = [*labels, *titles, *subtitles, *activity]
    for _, headings, body, meta, *_ in prepared:
        visible.extend((*headings, *body, *meta))
    rendered.info["card_text"] = "\n".join(visible + footer)
    return rendered


def card_png(image: Image.Image, *, text: str = "") -> bytes:
    from .sent_cards import rendered

    output = BytesIO()
    image.save(output, format="PNG", optimize=True)
    png = output.getvalue()
    rendered(png, text or image.info.get("card_text") or "我发的卡片")
    return png


def render_command_card(title: str, text: str, *, page: int = 1, more: str = "") -> bytes | None:
    """Render one image. Only an explicitly browsable history may have a continuation."""
    body_size = 24
    draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    font = _get_font(body_size)
    # A single-line heading, optional continuation, and all padding take 238 px.
    capacity = (MAX_CARD_HEIGHT - 238) // (body_size + 10)
    rows = (line for paragraph in text.strip().split("\n")
            for line in (wrap_card_text(paragraph, font, CARD_BODY_WIDTH, draw) or [""]))
    # Stop measuring a long archive once the requested card and one extra line are known.
    body = list(islice(rows, (page - 1) * capacity, page * capacity + 1))
    if len(body) > capacity and not more:
        return None
    block = CardBlock("", body_size=body_size, wrapped_body=body[:capacity] or ["没有更多记录"])
    return card_png(render_document(CardDocument(title, "", [block], footer=more if len(body) > capacity else "")))


def save_card_image(image: Image.Image, directory: Path, prefix: str, group_id: int) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{prefix}_{int(group_id)}_{datetime.now():%Y%m%d_%H%M%S_%f}_{uuid.uuid4().hex[:8]}.png"
    path.write_bytes(card_png(image))
    return path


SVG_WIDTH = 1080
MAX_CARD_HEIGHT = 16000
SVG_HORIZONTAL_PADDING = 36
SVG_TOP_PADDING = 36
SVG_BOTTOM_PADDING = 36
PANEL_INSET = 20
PANEL_TOP = 22
CARD_BODY_WIDTH = SVG_WIDTH - 2 * (SVG_HORIZONTAL_PADDING + PANEL_INSET)
SECTION_GAP = 14
# Mineral-white paper, ink-green typography and restrained crystal accents.
ACCENT_CYAN = (47, 139, 123)
ACCENT_BLUE = (78, 119, 143)
ACCENT_VIOLET = (127, 118, 155)
ACCENT_CORAL = (153, 115, 123)
TEXT_PRIMARY = (28, 57, 53)
TEXT_SECONDARY = (54, 76, 71)
TEXT_MUTED = (96, 115, 109)
TEXT_ACCENT = ACCENT_CYAN
TEXT_MEMBER = TEXT_SECONDARY
RUNTIME_FONT_DIR = data_path("fonts")
FONT_CANDIDATES = [
    str(RUNTIME_FONT_DIR / "msyh.ttc"),
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/simsun.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
]
FONT_BOLD_CANDIDATES = [
    str(RUNTIME_FONT_DIR / "msyhbd.ttc"),
    "C:/Windows/Fonts/msyhbd.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
]


def wrap_text_pixel(text: str, font, max_pixel_width: int, draw: ImageDraw.ImageDraw) -> list[str]:
    """按真实字体像素宽度换行，避免和画布宽度脱节导致文字挤在一侧。"""
    if not text:
        return []

    def _measure(s: str) -> int:
        if not s:
            return 0
        bbox = draw.textbbox((0, 0), s, font=font)
        return bbox[2] - bbox[0]

    wrapped_lines: list[str] = []
    for raw_line in str(text).splitlines() or [str(text)]:
        line = raw_line.strip()
        if not line:
            wrapped_lines.append("")
            continue

        current = ""
        for char in line:
            candidate = current + char
            if current and _measure(candidate) > max_pixel_width:
                wrapped_lines.append(current)
                current = char
            else:
                current = candidate
        if current:
            wrapped_lines.append(current)

    # 避免中文标点单独落在新行开头，卡片里会显得像排版断裂。
    no_line_start = set("，。！？；：、）》】」』…—,.!?;:")
    normalized: list[str] = []
    for line in wrapped_lines:
        if normalized and line and line[0] in no_line_start:
            normalized[-1] += line[0]
            line = line[1:]
        if line or not normalized:
            normalized.append(line)

    return normalized or [""]


@lru_cache(maxsize=32)
def _get_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """加载适合中文显示的字体。"""
    preferred_fonts = FONT_CANDIDATES[:]
    if bold:
        preferred_fonts = [*FONT_BOLD_CANDIDATES, *preferred_fonts]

    for font_path in preferred_fonts:
        if Path(font_path).exists():
            try:
                return ImageFont.truetype(font_path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


@lru_cache(maxsize=16)
def _rounded_corners(radius: int):
    """Only the four corners need supersampling, even on very tall panels."""
    diameter = radius * 2
    size = diameter * 4
    disk = Image.new("L", (size, size))
    ImageDraw.Draw(disk).ellipse((0, 0, size - 1, size - 1), fill=255)
    disk = disk.resize((diameter, diameter), Image.Resampling.LANCZOS)
    return tuple(disk.crop((x, y, x + radius, y + radius))
                 for y in (0, radius) for x in (0, radius))


def rounded_mask(size, radius):
    width, height = size
    radius = min(radius, width // 2, height // 2)
    mask = Image.new("L", size, 255)
    if radius > 0:
        positions = ((x, y) for y in (0, height - radius) for x in (0, width - radius))
        for corner, position in zip(_rounded_corners(radius), positions):
            mask.paste(corner, position)
    return mask


def rounded_box(image, box, radius, fill, *, outline=None, width=1):
    """Draw a filled, antialiased box using Pillow's exclusive paste bounds."""
    left, top, right, bottom = box
    if outline:
        image.paste(outline, box, rounded_mask((right - left, bottom - top), radius))
        left, top, right, bottom = left + width, top + width, right - width, bottom - width
        radius -= width
    mask = rounded_mask((right - left, bottom - top), radius)
    image.paste(fill, (left, top, right, bottom), mask)


@lru_cache(maxsize=1)
def _paper_facets():
    # Repeat the same small tile instead of allocating a second full-page image.
    scale = 3
    tile = Image.new("RGBA", (304 * scale, 400 * scale))
    draw = ImageDraw.Draw(tile)
    draw.polygon([(0, 0), (255 * scale, 65 * scale), (170 * scale, 360 * scale)],
                 fill=(255, 255, 255, 65), outline=(255, 255, 255, 150), width=2 * scale)
    draw.polygon([(255 * scale, 65 * scale), (300 * scale, 300 * scale), (170 * scale, 360 * scale)],
                 fill=(116, 191, 198, 35))
    for x, y in [(40, 95), (210, 390)]:
        draw.polygon([((x + dx) * scale, (y + dy) * scale)
                      for dx, dy in [(0, -8), (1.5, -1.5), (7, 0), (1.5, 1.5),
                                     (0, 8), (-1.5, 1.5), (-7, 0), (-1.5, -1.5)]],
                     fill=(255, 255, 255, 220))
    return tile.resize((304, 400), Image.Resampling.LANCZOS)


def _paint_editorial_background(total_height: int) -> Image.Image:
    """Low-resolution aurora light, enlarged once; deterministic and inexpensive."""
    width, height = SVG_WIDTH // 4, max(1, total_height // 4)
    small = Image.new("RGB", (width, height))
    draw = ImageDraw.Draw(small)
    for y in range(height):
        t = y / max(1, height - 1)
        color = tuple(round(a * (1 - t) + b * t) for a, b in zip((220, 244, 238), (229, 223, 245)))
        draw.line((0, y, width, y), fill=color)
    glow = Image.new("RGBA", small.size)
    gd = ImageDraw.Draw(glow)
    for index, y in enumerate(range(-50, height, 210)):
        x = -65 if index % 2 == 0 else width - 130
        color = [(87, 215, 185, 120), (175, 140, 238, 100), (255, 212, 150, 95)][index % 3]
        gd.ellipse((x, y, x + 230, y + 200), fill=color)
    small = Image.alpha_composite(small.convert("RGBA"), glow.filter(ImageFilter.GaussianBlur(32)))
    image = small.resize((SVG_WIDTH, total_height), Image.Resampling.BICUBIC)
    for index, y in enumerate(range(0, total_height, 720)):
        x = 790 if index % 2 == 0 else -80
        image.alpha_composite(_paper_facets(), (x, y))
    return image


def _draw_translucent_panel(image, box, *, accent, radius=24):
    """Frosted background, a soft local shadow, and a luminous glass rim."""
    left, top, right, bottom = map(int, box)
    width, height = right - left, bottom - top
    shadow = Image.new("RGBA", (width + 32, height + 32))
    ImageDraw.Draw(shadow).rounded_rectangle((16, 16, width + 16, height + 16), radius=radius, fill=(*accent, 38))
    shadow = shadow.filter(ImageFilter.GaussianBlur(9))
    image.alpha_composite(shadow, (left - 16, top - 8))
    shadow.close()
    glass = image.crop((left + 2, top + 2, right - 2, bottom - 2)).filter(ImageFilter.GaussianBlur(14))
    glass.alpha_composite(Image.new("RGBA", glass.size, (255, 255, 255, 182)))
    rounded_box(image, box, radius, glass, outline="white", width=2)
    rounded_box(image, (left + PANEL_INSET, top + 12, left + PANEL_INSET + 44, top + 16), 2, accent)


def _draw_pill(
    image: Image.Image,
    position: tuple[int, int],
    text: str,
    font,
    *,
    fill: tuple[int, int, int] = (236, 245, 238),
    outline: tuple[int, int, int] = (172, 206, 191),
    text_fill: tuple[int, int, int] = TEXT_ACCENT,
    padding_x: int = 15,
    padding_y: int = 7,
) -> tuple[int, int, int, int]:
    """绘制用于日期、统计或编号的小胶囊。"""
    x, y = position
    draw = ImageDraw.Draw(image)
    bbox = draw.textbbox((0, 0), text, font=font)
    width = bbox[2] - bbox[0] + padding_x * 2
    height = bbox[3] - bbox[1] + padding_y * 2
    pill_box = (x, y, x + width, y + height)
    rounded_box(image, pill_box, 10, fill, outline=outline)
    draw.text((x + padding_x, y + padding_y - bbox[1]), text, font=font, fill=text_fill)
    return pill_box


def _draw_accent_rule(image: Image.Image, y: int) -> None:
    """绘制青—蓝—紫的短色带与延伸细线。"""
    x = SVG_HORIZONTAL_PADDING
    for start, end, color in ((0, 76, ACCENT_CYAN), (70, 150, ACCENT_BLUE), (144, 224, ACCENT_VIOLET)):
        rounded_box(image, (x + start, y, x + end, y + 4), 2, color)
    ImageDraw.Draw(image).line((x + 240, y + 2, SVG_WIDTH - x, y + 2), fill=(211, 227, 218))


def _clamp_wrapped_lines(lines: list[str], max_lines: int, font, width: int) -> list[str]:
    """限制卡片中的文字行数，并在截断时添加省略号。"""
    if len(lines) <= max_lines:
        return lines
    clamped = lines[:max_lines]
    last = clamped[-1].rstrip()
    # The ellipsis can be wider than several narrow Latin characters.
    while last and font.getbbox(last + "…")[2] > width:
        last = last[:-1].rstrip()
    clamped[-1] = last + "…"
    return clamped


def wrap_card_text(text: str, font, width: int, draw) -> list[str]:
    """Keep ordinary Latin words intact while wrapping mixed Chinese text."""
    lines, current = [], ""
    for token in re.findall(r"[A-Za-z0-9]+|[^A-Za-z0-9]", text):
        if token == "\n":
            lines.append(current.rstrip())
            current = ""
            continue
        candidate = current + token
        box = draw.textbbox((0, 0), candidate, font=font)
        if current and box[2] - box[0] > width:
            lines.append(current.rstrip())
            current = token.lstrip()
        else:
            current = candidate
        # Very long identifiers still have to fit within the card.
        box = draw.textbbox((0, 0), current, font=font)
        if box[2] - box[0] > width:
            pieces = wrap_text_pixel(current, font, width, draw)
            lines.extend(pieces[:-1])
            current = pieces[-1]
    if current:
        lines.append(current.rstrip())
    return lines
