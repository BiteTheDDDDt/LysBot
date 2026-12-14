"""Render daily message counts and the most active member's QQ avatar."""
import asyncio
import math
from functools import lru_cache
from io import BytesIO

import httpx
from PIL import Image, ImageDraw, ImageOps

from .card_renderer import (
    ACCENT_CYAN, ACCENT_VIOLET, CARD_BODY_WIDTH, TEXT_MUTED, TEXT_PRIMARY, _get_font, rounded_box, rounded_mask,
)

from .qq_avatar import fetch_qq_avatar

AVATAR_SIZE = 68
CHART_HEIGHT = 475


async def fetch_leader_avatars(days, cache):
    """Fetch each distinct avatar once per briefing run."""
    leaders = {day["leader_id"] for day in days if day["leader_id"]}
    missing = leaders - cache.keys()
    if missing:
        async with httpx.AsyncClient(timeout=3) as client:
            async def fetch(user_id):
                cache[user_id] = await fetch_qq_avatar(client, user_id, size=100)

            await asyncio.gather(*(fetch(user_id) for user_id in missing))
    return {user_id: cache[user_id] for user_id in leaders if cache.get(user_id)}


@lru_cache(maxsize=1)
def _crown():
    x, y, scale = 16, 1, 4
    tile = Image.new("RGBA", (32 * scale, 22 * scale))
    draw = ImageDraw.Draw(tile)
    points = [(-14, 3), (-7, 8), (0, 0), (7, 8), (14, 3), (10, 15), (-10, 15)]
    draw.polygon([((x + dx) * scale, (y + dy) * scale) for dx, dy in points],
                 fill=(244, 199, 96), outline=(176, 119, 42), width=scale)
    draw.line(((x - 9) * scale, (y + 18) * scale, (x + 9) * scale, (y + 18) * scale),
              fill=(172, 120, 48), width=2 * scale)
    draw.ellipse(((x - 2) * scale, (y + 8) * scale, (x + 2) * scale, (y + 12) * scale),
                 fill=(255, 247, 204))
    return tile.resize((32, 22), Image.Resampling.LANCZOS)


def _avatar_thumbnail(raw):
    if not raw:
        return None
    try:
        with Image.open(BytesIO(raw)) as original:
            if max(original.size) > 1024:
                return None
            return ImageOps.fit(original.convert("RGB"), (AVATAR_SIZE, AVATAR_SIZE), Image.Resampling.LANCZOS)
    except (Image.DecompressionBombError, OSError, ValueError):
        return None


def _draw_plot(chart, points, top, bottom):
    """Supersample just the line and its shaded area, keeping text at native size."""
    if len(points) < 2:
        return
    left, right = points[0][0], points[-1][0]
    scale = 3
    plot = Image.new("RGBA", (CARD_BODY_WIDTH * scale, (bottom - top + 8) * scale))
    pen = ImageDraw.Draw(plot)
    origin = top - 4
    path = [(x * scale, (y - origin) * scale) for x, y in points]
    baseline = (bottom - origin) * scale
    for row in range(baseline):
        opacity = round(66 * (baseline - row) / ((bottom - top) * scale)) + 12
        pen.line((left * scale, row, right * scale, row), fill=(84, 168, 146, opacity))
    pen.polygon([*path, (right * scale, 0), (left * scale, 0)], fill=(0, 0, 0, 0))
    pen.line(path, fill=ACCENT_CYAN, width=4 * scale, joint="curve")
    chart.alpha_composite(plot.resize((CARD_BODY_WIDTH, bottom - top + 8), Image.Resampling.LANCZOS), (0, origin))


def _avatar_badge(raw, color):
    # Composite the outer edge with straight alpha so transparent corners don't acquire a dark fringe.
    badge = Image.new("RGBA", (76, 76), color)
    badge.putalpha(rounded_mask(badge.size, 38))
    rounded_box(badge, (2, 2, 74, 74), 36, (251, 253, 250))
    avatar = _avatar_thumbnail(raw)
    if avatar is None:
        rounded_box(badge, (11, 11, 65, 65), 27, (217, 232, 225))
    else:
        with avatar:
            rounded_box(badge, (4, 4, 72, 72), AVATAR_SIZE // 2, avatar)
    return badge


def render_activity_chart(days, avatars):
    left, right, top, bottom = 96, CARD_BODY_WIDTH - 54, 143, 368
    peak = max(day["total"] for day in days)
    unit = 100 if peak >= 300 else 10 if peak >= 30 else 1
    step = max(1, math.ceil(peak / (3 * unit))) * unit
    ceiling = 3 * step

    def y_at(amount):
        return round(bottom - (bottom - top) * amount / ceiling)

    points = [(round(left + (right - left) * i / max(1, len(days) - 1)), y_at(day["total"]))
              for i, day in enumerate(days)]
    chart = Image.new("RGBA", (CARD_BODY_WIDTH, CHART_HEIGHT))
    draw = ImageDraw.Draw(chart)

    def label(x, y, value, size, color=TEXT_PRIMARY, *, bold=False, anchor="lt"):
        draw.text((x, y), str(value), font=_get_font(size, bold), fill=color, anchor=anchor)

    label(4, 5, f"近 {len(days)} 日消息量", 27, bold=True)
    label(CARD_BODY_WIDTH - 6, 8, f"累计 {sum(day['total'] for day in days):,} 条", 24, ACCENT_CYAN, anchor="rt")
    for tick in range(0, ceiling + 1, step):
        y = y_at(tick)
        draw.line([(left, y), (right, y)], fill=(128, 161, 153, 95))
        label(54, y - 8, f"{tick:,}", 17, TEXT_MUTED, anchor="rt")
    _draw_plot(chart, points, top, bottom)

    for index, ((x, y), day) in enumerate(zip(points, days)):
        color = ACCENT_VIOLET if index == len(days) - 1 else ACCENT_CYAN
        leader = day.get("leader_id")
        label(x, y - (87 if leader else 34), f"{day['total']:,}", 23, color, bold=True, anchor="mt")
        if leader:
            chart.alpha_composite(_crown(), (x - 16, y - 61))
            chart.alpha_composite(_avatar_badge(avatars.get(leader), color), (x - 38, y - 38))
            label(x, y + 46, f"{day['leader_count']:,}", 19, color, anchor="mt")
        else:
            dot = Image.new("RGBA", (10, 10), color)
            dot.putalpha(rounded_mask(dot.size, 5))
            chart.alpha_composite(dot, (x - 5, y - 5))
        label(x, CHART_HEIGHT - 17, day["date"][5:].replace("-", "/"), 21, TEXT_MUTED, anchor="mb")
    return chart
