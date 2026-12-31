"""Compact one-page status card for QQ, drawn with the shared card palette and fonts."""
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageOps

from .card_renderer import (
    TEXT_MUTED,
    TEXT_PRIMARY,
    _draw_translucent_panel,
    _get_font,
    _paint_editorial_background,
    card_png,
    rounded_box,
)
from .card_text import draw_text, graphemes, text_bbox, text_width
from .model_identity import format_provider_label

GREEN = "#07846e"
RED = "#cf5362"
GOLD = "#c17b18"
GRAY = "#a2b7bc"
INK = TEXT_PRIMARY
MUTED = TEXT_MUTED
STATUS = {"online": "在线", "offline": "离线", "blocked": "受限", "degraded": "异常", "unknown": "未知"}
ROW = 98
MARKER_COLORS = {"idle": GRAY, "ok": GREEN, "error": RED, "paused": GOLD}


def _text(image, x, y, value, size, color=INK, *, bold=False, width=None, align="l"):
    """Fit a single label without allowing a long provider/model ID into the next column."""
    font = _get_font(size, bold)
    if width:
        while size > 21 and text_width(value, font) > width:
            size -= 1
            font = _get_font(size, bold)
        if text_width(value, font) > width:
            clusters = graphemes(value)
            head, tail = clusters[:-7][:40], clusters[-7:]
            while tail and text_width("…" + "".join(tail), font) > width:
                tail.pop(0)
            end = "…" + "".join(tail)
            while head and text_width("".join(head) + end, font) > width:
                head.pop()
            value = "".join(head) + end
    box = text_bbox(value, font)
    draw_text(image, (x, y - (box[1] + box[3]) // 2), value, anchor=align + "a", font=font, fill=color)


def _model(spec):
    provider, _, name = spec.partition(":")
    label = format_provider_label(provider, name)
    namespace, _, model = name.rpartition("/")
    if namespace and label == "CLIProxyAPI":
        label += "/" + namespace
    return model or spec, label


def _slot(index, global_slot=0):
    if global_slot > 0:
        return f"全局 {global_slot}"
    return f"备选 {index}" if index else "首选"


@lru_cache(maxsize=1)
def _header_art():
    """Static mineral artwork. The cached tile contains no account data."""
    ramp = Image.linear_gradient("L").transpose(Image.Transpose.ROTATE_90)
    art = ImageOps.colorize(ramp, "#0c343f", "#12635e").resize((1024, 214)).convert("RGBA")
    scale = 3
    facets = Image.new("RGBA", (550 * scale, 214 * scale))
    pen = ImageDraw.Draw(facets)
    for color, points in (
        ((22, 58, 79, 96), [(0, 0), (382, 0), (195, 214)]),
        ((107, 245, 214, 34), [(0, 0), (238, 0), (195, 214)]),
        ((142, 248, 218, 44), [(238, 0), (382, 0), (220, 91)]),
        ((178, 255, 227, 35), [(382, 0), (457, 0), (220, 91)]),
        ((71, 157, 168, 55), [(550, 47), (550, 150), (220, 91)]),
    ):
        pen.polygon([(x * scale, y * scale) for x, y in points], fill=color)
    art.alpha_composite(facets.resize((550, 214), Image.Resampling.LANCZOS), (474, 0))
    with Image.open(Path(__file__).with_name("assets") / "phosphophyllite.png") as mineral:
        stone = mineral.resize((88, 88), Image.Resampling.LANCZOS)
    halo = Image.new("RGBA", (144, 144), "#64ffca")
    alpha = Image.new("L", halo.size)
    alpha.paste(stone.getchannel("A"), (28, 28))
    halo.putalpha(alpha.filter(ImageFilter.GaussianBlur(13)).point(lambda a: a // 3))
    art.alpha_composite(halo, (-3, -20))
    art.alpha_composite(stone, (25, 8))
    return art


def _header(image, data):
    rounded_box(image, (28, 28, 1052, 242), 34, _header_art())
    _text(image, 154, 80, "Lys 运行状态", 42, "white", bold=True)
    _text(image, 1012, 81, data["now"].strftime("%m.%d    %H:%M:%S"), 26, "#defcf5", align="r")
    accounts = data["accounts"]
    for i, account in enumerate(accounts):
        x = 54 + i * 496
        right = 1026 if len(accounts) == 1 else x + 476
        rounded_box(image, (x, 133, right, 217), 22, "#22565a", outline="#427577", width=2)
        state = account["status"]
        light = {"online": "#7df8ca", "unknown": "#d3dfe0", "degraded": "#ffe492"}.get(state, "#ff9f9f")
        rounded_box(image, (x + 21, 155, x + 61, 195), 20, "#16434a")
        rounded_box(image, (x + 31, 165, x + 51, 185), 10, light)
        _text(image, x + 75, 175, "··" + account["suffix"], 32, "white", bold=True)
        _text(image, x + 213, 175, STATUS.get(state, "未知"), 26, light, bold=True)
        serving = account["serving"]
        if account["muted"]:
            label = "本群禁言"
        elif serving:
            label = "本群服务" if data["group"] else "当前服务"
        elif account["member"] is False:
            label = "未入群"
        else:
            label = "待命" if state == "online" else "未接入"
        _text(image, right - 26, 175, label, 25, "#ffffff" if serving else "#c2dbdc", align="r")


def _stage_name(stage, index):
    if stage.get("decision"):
        return "预判"
    if stage.get("role") == "participation":
        return "参与"
    # Older two-stage paths only recorded the models and their positions.
    return "聊天" if index else "规划"


def _path(image, data, top):
    path = data["path"]
    scope = "本群" if data["group"] else "私聊"
    _text(image, 62, top + 49, "最近成功链路", 32, bold=True)
    _text(image, 1016, top + 49, scope + path["at"].strftime("  ·  %m.%d  %H:%M:%S"), 22, MUTED, align="r")
    y = top + 84
    for i, stage in enumerate(path["stages"]):
        x = 60 + 508 * i
        color, bg = (GREEN, "#ddf5ed") if not i else ("#64579d", "#eeebfc")
        rounded_box(image, (x, y, x + 452, y + 116), 20, bg)
        model, platform = _model(stage["spec"])
        slot = _slot(stage["attempt"], stage.get("global_slot", 0))
        _text(image, x + 22, y + 32, _stage_name(stage, i) + "  ·  " + slot,
              23, color, bold=True)
        _text(image, x + 428, y + 32, platform, 21, color, width=218, align="r")
        _text(image, x + 22, y + 77, model, 31, bold=True, width=410)
    image.alpha_composite(_route_symbol("arrow", 40), (518, y + 38))


@lru_cache(maxsize=32)
def _route_symbol(state, size):
    """Rasterize each small symbol once, including its strokes and round caps."""
    edge = 4 * size
    tile = Image.new("RGBA", (edge, edge))
    draw = ImageDraw.Draw(tile)

    def stroke(points, color="white"):
        xy = [(round(x * edge), round(y * edge)) for x, y in points]
        r = round(edge * .052)
        draw.line(xy, fill=color, width=2 * r + 1, joint="curve")
        for x, y in xy:
            draw.ellipse((x - r, y - r, x + r, y + r), fill=color)

    if state == "arrow":
        stroke([(0.12, .50), (.90, .50)], GREEN)
        stroke([(.62, .21), (.91, .50), (.62, .79)], GREEN)
    else:
        color = MARKER_COLORS[state]
        draw.ellipse((0, 0, edge - 1, edge - 1), fill=color)
        if state == "idle":
            inset = 8
            draw.ellipse((inset, inset, edge - 1 - inset, edge - 1 - inset), fill="#f6f9fa")
            dot = round(edge * .39)
            draw.ellipse((dot, dot, edge - 1 - dot, edge - 1 - dot), fill=color)
        elif state == "ok":
            stroke([(.26, .51), (.43, .68), (.75, .32)])
        elif state == "error":
            stroke([(.31, .31), (.69, .69)])
            stroke([(.31, .69), (.69, .31)])
        else:
            for x in (.38, .62):
                stroke([(x, .31), (x, .69)])
    return tile.resize((size, size), Image.Resampling.LANCZOS)


def _marker(image, x, y, state, r=15):
    image.alpha_composite(_route_symbol(state, 2 * r), (x - r, y - r))


def _rail(image, states, y, left, width, *, center=False):
    """One position per candidate, including explicitly repeated models."""
    draw = ImageDraw.Draw(image)
    if not states:
        _text(image, left, y, "无可用候选", 22, RED)
        return
    if len(states) > width // 23:
        # A dense strip keeps long or repeated routes inside the same column.
        for i, state in enumerate(states):
            x = left + i * width // len(states)
            draw.rectangle((x, y - 10, x + max(0, width // len(states) - 3), y + 10), fill=MARKER_COLORS[state])
        return
    step = min(54, (width - 32) / max(1, len(states) - 1))
    radius = min(15, int(step * .41))
    span = round((len(states) - 1) * step)
    x = left + ((width - span) // 2 if center else 16)
    draw.line((x, y, x + span, y), fill="#b5cdd0", width=4)
    for i, state in enumerate(states):
        _marker(image, x + round(i * step), y, state, radius)


def _routes(image, data, top):
    draw = ImageDraw.Draw(image)
    _text(image, 62, top + 50, "模型回退", 33, bold=True)
    _text(image, 220, top + 51, "全局  ·  近 24 小时" if data["available"] else "调用记录不可用", 22, MUTED)
    for i, (state, label) in enumerate((("ok", "成功"), ("error", "失败"), ("paused", "冷却"), ("idle", "无记录"))):
        x = 552 + 116 * i
        _marker(image, x, top + 50, state, 12)
        _text(image, x + 20, top + 50, label, 22, MUTED)
    rounded_box(image, (54, top + 90, 1026, top + 146), 15, "#e3f1f0")
    shared = data["fallback"]
    for x, text in ((76, "用途"), (212, "最近成功"), (620, "最近结果  ·  首选 → 备选")):
        _text(image, x, top + 118, text, 23, "#46716f", bold=True)
    if shared:
        rounded_box(image, (900, top + 90, 1026, top + 146), 15, "#e1dcf9")
        _text(image, 963, top + 118, "全局备用", 23, "#64579d", bold=True, align="m")
    y = top + 146
    for i, route in enumerate(data["routes"]):
        if i:
            draw.line((68, y, 1010, y), fill="#dae6e6", width=2)
        _text(image, 76, y + ROW//2, route["label"], 29, bold=True)
        success = route["success"]
        local = route["local"]
        if success:
            model, provider = _model(success["spec"])
            _text(image, 212, y + 32, model, 27, bold=True, width=380)
            index = success["attempt"]
            slot = _slot(index, index - local + 1)
            detail = f'{success["at"][11:19]} · {slot} · {provider}'
            _text(image, 212, y + 69, detail, 21, MUTED, width=380)
        else:
            _text(image, 212, y + ROW//2, "暂无成功" if route["latest"] else "—", 25, MUTED)
        show_primary = route["candidates"] and (not success or success["attempt"] > 0)
        has_shared = len(route["states"]) > local
        _rail(image, route["states"][:local], y + (32 if show_primary else ROW//2), 620, 266 if has_shared else 390)
        if has_shared:
            rounded_box(image, (900, y + 18, 1026, y + ROW - 18), 16, "#ece9fb")
            _rail(image, route["states"][local:], y + ROW//2, 910, 106, center=True)
        if show_primary:
            primary = _model(route["candidates"][0])[0]
            _text(image, 620, y + 69, "首选  " + primary, 21, MUTED, width=266 if has_shared else 390)
        y += ROW
    if shared:
        _text(image, 62, y + 37, "全局备用", 29, "#64579d", bold=True)
        _text(image, 212, y + 38, "各用途合并的最近结果", 22, MUTED)
        for i, item in enumerate(shared):
            x, row = 54 + 494 * (i % 2), y + 72 + 102 * (i // 2)
            rounded_box(image, (x, row, x + 478, row + 92), 18, "#ece9fb")
            model, provider = _model(item["spec"])
            _marker(image, x + 32, row + 46, item["state"])
            _text(image, x + 62, row + 27, f"{i+1}  ·  {provider}", 21, "#64579d", width=400)
            _text(image, x + 62, row + 63, model, 26, bold=True, width=400)


def render_status_card(data) -> bytes:
    top = 260
    table = top + (240 if data["path"] else 0) + (62 if data["override"] else 0)
    height = table + 162 + len(data["routes"]) * ROW + 28
    if data["fallback"]:
        height += 72 + 102 * ((len(data["fallback"]) + 1) // 2)
    image = _paint_editorial_background(height)
    _header(image, data)
    if data["override"]:
        _text(image, 62, top + 23, "会话指定  ·  " + data["override"], 25, bold=True, width=948)
        top += 62
    if data["path"]:
        _draw_translucent_panel(image, (28, top, 1052, top + 222), accent=(20, 149, 126))
        _path(image, data, top)
    _draw_translucent_panel(image, (28, table, 1052, height - 28), accent=(102, 109, 168))
    _routes(image, data, table)
    accounts = "，".join(f"尾号{row['suffix']} {STATUS.get(row['status'], '未知')}" for row in data["accounts"])
    lines = ["运行状态卡（发送时）", accounts]
    if path := data["path"]:
        lines.append("最近成功链路 " + " → ".join(
            f"{_stage_name(stage, i)} {_model(stage['spec'])[0]}" for i, stage in enumerate(path["stages"])
        ))
    for route in data["routes"]:
        if success := route["success"]:
            model, provider = _model(success["spec"])
            lines.append(f"{route['label']}最近成功 {model} · {provider} · "
                         + _slot(success["attempt"], success["attempt"] - route["local"] + 1))
    return card_png(image.convert("RGB"), text="\n".join(lines))
