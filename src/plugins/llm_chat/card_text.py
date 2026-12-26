"""Measurement and painting for single card lines, including offline color emoji."""

import re
from functools import lru_cache
from pathlib import Path

import regex
from PIL import Image, ImageDraw, ImageFont

from .paths import data_path

_CLUSTER = regex.compile(r"\X")
_WORD = re.compile(r"[A-Za-z0-9]+|.", re.DOTALL)
_MARKDOWN = re.compile(r"\n|(?:[A-Za-z0-9]+(?:[.,:][0-9]+)*%?|.)[，。！？、；：,.!?）】」]*")
_PICTOGRAPH = regex.compile(r"[\p{Extended_Pictographic}\p{Emoji_Presentation}\u20e3]")
_COLOR = regex.compile(r"[\p{Emoji_Presentation}\ufe0f\u20e3\u200d]")


def graphemes(text):
    return _CLUSTER.findall(text)


def prefix(text, limit):
    """Keep the original code point budget without cutting a grapheme in half."""
    if len(text) <= limit:
        return text
    for match in _CLUSTER.finditer(text):
        if match.end() > limit:
            return text[:match.start()]
    return text


def words(text, *, markdown=False):
    pattern = _MARKDOWN if markdown else _WORD
    clusters = graphemes(text)
    if len(clusters) == len(text):
        yield from pattern.findall(text)
        return
    # Match words against one position per cluster. A keycap after a number
    # mustn't lose its first digit to the previous word.
    skeleton = "".join(c if len(c) == 1 else "\n" if c == "\r\n" else "_" for c in clusters)
    for match in pattern.finditer(skeleton):
        yield "\n" if match[0] == "\n" else "".join(clusters[match.start():match.end()])


@lru_cache(maxsize=1)
def _emoji_font():
    # Noto's bitmap strikes are fixed at 109 ppem. Scale the finished glyph,
    # not the font. The Docker image supplies FriBidi for Pillow's RAQM shaper.
    for path, size in (
        (data_path("fonts", "NotoColorEmoji.ttf"), 109),
        (Path("/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf"), 109),
        (Path("C:/Windows/Fonts/seguiemj.ttf"), 96),
    ):
        if path.is_file():
            try:
                return ImageFont.truetype(str(path), size)
            except OSError:
                continue
    return None


@lru_cache(maxsize=512)
def _glyph(cluster, size):
    font = _emoji_font()
    if font and len(cluster) <= 32:
        try:
            left, top, right, bottom = font.getbbox(cluster)
            if 0 < right - left <= font.size * 3 and bottom > top and not _missing(font, cluster):
                tile = Image.new("RGBA", (right - left, bottom - top))
                ImageDraw.Draw(tile).text((-left, -top), cluster, font=font, embedded_color=True)
                box = tile.getbbox()
                # A font without the ligature may paint several adjacent icons.
                if box and box[2] - box[0] <= font.size * 1.5:
                    tile = tile.crop(box)
                    tile.thumbnail((size, size), Image.Resampling.LANCZOS)
                    return tile.getchannel("A") if cluster.endswith("\ufe0e") else tile
        except (OSError, ValueError):
            pass
    # Missing font or a newer sequence. Keep one readable label in the image
    # and leave the original Unicode in the card receipt.
    from emoji import demojize

    name = demojize(cluster, language="zh", delimiters=("", "")) if len(cluster) <= 32 else ""
    if not name or _PICTOGRAPH.search(name):
        name = f"U+{ord(cluster[0]):04X}"
    return f"[{name}]"


@lru_cache(maxsize=256)
def _missing(font, char):
    return bytes(font.getmask(char)) == bytes(font.getmask("\U0010ffff"))


def _parts(text, font):
    """Use the exact same font runs, fallback labels and advances for both passes."""
    start = 0
    for m in _CLUSTER.finditer(text):
        cluster = m[0]
        if not _PICTOGRAPH.search(cluster):
            continue
        # Keep ordinary text symbols (©, ™, arrows) in the body font.
        if (cluster.endswith("\ufe0e") or not _COLOR.search(cluster)) and not _missing(font, cluster[0]):
            continue
        if m.start() > start:
            yield text[start:m.start()]
        yield _glyph(cluster, font.size)
        start = m.end()
    if start < len(text):
        yield text[start:]


def _advance(part, font):
    return font.getlength(part) if isinstance(part, str) else font.size + 2


def text_width(text, font):
    if not _PICTOGRAPH.search(text):
        return font.getlength(text)
    return sum(_advance(part, font) for part in _parts(text, font))


def _center(font, vertical):
    _, top, _, bottom = font.getbbox("国", anchor="l" + vertical)
    return (top + bottom) / 2


def text_bbox(text, font, anchor="la"):
    if not _PICTOGRAPH.search(text):
        return font.getbbox(text) if anchor == "la" else font.getbbox(text, anchor=anchor)
    width = text_width(text, font)
    x = -width * {"l": 0, "m": 0.5, "r": 1}[anchor[0]]
    top = _center(font, anchor[1]) - font.size / 2
    return x, top, x + width, top + font.size


def draw_text(image, xy, text, *, font, fill, anchor="la"):
    draw = ImageDraw.Draw(image)
    if not _PICTOGRAPH.search(text):
        draw.text(xy, text, font=font, fill=fill, anchor=anchor)
        return
    x, y = xy
    if anchor[0] != "l":
        x += text_bbox(text, font, anchor)[0]
    mid = y + _center(font, anchor[1])
    for part in _parts(text, font):
        advance = _advance(part, font)
        if isinstance(part, str):
            draw.text((x, y), part, font=font, fill=fill, anchor="l" + anchor[1])
        else:
            pos = (round(x + (advance - part.width) / 2), round(mid - part.height / 2))
            if part.mode == "L":
                image.paste(fill, pos, part)
            else:
                image.alpha_composite(part, pos)
        x += advance
