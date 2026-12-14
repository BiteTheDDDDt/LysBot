"""Compact one-page status card for QQ, drawn with the shared card palette and fonts."""
from PIL import ImageDraw

from .card_renderer import (
    TEXT_MUTED,
    TEXT_PRIMARY,
    _draw_translucent_panel,
    _get_font,
    _paint_editorial_background,
    card_png,
)
from .model_identity import format_provider_label

GREEN = "#07846e"
RED = "#cf5362"
GOLD = "#c17b18"
GRAY = "#a2b7bc"
INK = TEXT_PRIMARY
MUTED = TEXT_MUTED
STATUS = {"online": "在线", "offline": "离线", "blocked": "受限", "degraded": "异常", "unknown": "未知"}
ROW = 98


def _text(draw, x, y, value, size, color=INK, *, bold=False, width=None, align="l"):
    """Fit a single label without allowing a long provider/model ID into the next column."""
    font = _get_font(size, bold)
    if width:
        while size > 21 and draw.textlength(value, font) > width:
            size -= 1
            font = _get_font(size, bold)
        if draw.textlength(value, font) > width:
            end = value[-7:]
            value = value[:-7][:40]
            while value and draw.textlength(value + "…" + end, font) > width:
                value = value[:-1]
            value += "…" + end
    box = draw.textbbox((0, 0), value, font=font)
    draw.text((x, y - (box[1] + box[3]) // 2), value, anchor=align + "a", font=font, fill=color)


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


def _header(draw, data):
    # A cut stone on the left, with a wider translucent-looking facet on the right.
    draw.rounded_rectangle((28, 28, 1052, 242), 34, "#103d44")
    for color, points in (
        ("#15555a", [(538, 28), (899, 28), (756, 242)]),
        ("#1b6767", [(764, 28), (994, 28), (801, 164)]),
        ("#2e7673", [(900, 28), (986, 28), (850, 114)]),
        ("#245962", [(1052, 78), (1052, 178), (789, 170)]),
        ("#93ffe1", [(62, 74), (79, 53), (112, 53), (102, 74)]),
        ("#49cfbc", [(112, 53), (128, 74), (102, 74)]),
        ("#6de6c8", [(62, 74), (83, 74), (95, 111)]),
        ("#effff9", [(83, 74), (102, 74), (95, 111)]),
        ("#38b5b2", [(102, 74), (128, 74), (95, 111)]),
    ):
        draw.polygon(points, fill=color)
    _text(draw, 148, 80, "Lys 运行状态", 42, "white", bold=True)
    _text(draw, 1012, 81, data["now"].strftime("%m.%d    %H:%M:%S"), 26, "#defcf5", align="r")
    accounts = data["accounts"]
    for i, account in enumerate(accounts):
        x = 54 + i * 496
        right = 1026 if len(accounts) == 1 else x + 476
        draw.rounded_rectangle((x, 133, right, 217), 22, "#22565a", outline="#427577", width=2)
        state = account["status"]
        light = {"online": "#7df8ca", "unknown": "#d3dfe0", "degraded": "#ffe492"}.get(state, "#ff9f9f")
        draw.ellipse((x + 21, 155, x + 61, 195), fill="#16434a")
        draw.ellipse((x + 31, 165, x + 51, 185), fill=light)
        _text(draw, x + 75, 175, "··" + account["suffix"], 32, "white", bold=True)
        _text(draw, x + 213, 175, STATUS.get(state, "未知"), 26, light, bold=True)
        serving = account["serving"]
        if account["muted"]:
            label = "本群禁言"
        elif serving:
            label = "本群服务" if data["group"] else "当前服务"
        elif account["member"] is False:
            label = "未入群"
        else:
            label = "待命" if state == "online" else "未接入"
        _text(draw, right - 26, 175, label, 25, "#ffffff" if serving else "#c2dbdc", align="r")


def _path(draw, data, top):
    path = data["path"]
    scope = "本群" if data["group"] else "私聊"
    _text(draw, 62, top + 49, "最近成功链路", 32, bold=True)
    _text(draw, 1016, top + 49, scope + path["at"].strftime("  ·  %m.%d  %H:%M:%S"), 22, MUTED, align="r")
    y = top + 84
    for i, stage in enumerate(path["stages"]):
        x = 60 + 508 * i
        color, bg = (GREEN, "#ddf5ed") if not i else ("#64579d", "#eeebfc")
        draw.rounded_rectangle((x, y, x + 452, y + 116), 20, bg)
        model, platform = _model(stage["spec"])
        slot = _slot(stage["attempt"], stage.get("global_slot", 0))
        _text(draw, x + 22, y + 32, ("规划" if not i else "聊天") + "  ·  " + slot,
              23, color, bold=True)
        _text(draw, x + 428, y + 32, platform, 21, color, width=218, align="r")
        _text(draw, x + 22, y + 77, model, 31, bold=True, width=410)
    draw.line((522, y + 58, 554, y + 58), fill=GREEN, width=4)
    draw.line([(543, y + 46), (555, y + 58), (543, y + 70)], fill=GREEN, width=4)


def _marker(draw, x, y, state, r=15):
    color = {"idle": GRAY, "ok": GREEN, "error": RED, "paused": GOLD}[state]
    if state == "idle":
        draw.ellipse((x-r, y-r, x+r, y+r), fill="#f6f9fa", outline=color, width=2)
        draw.ellipse((x-3, y-3, x+3, y+3), fill=color)
        return
    draw.ellipse((x-r, y-r, x+r, y+r), fill=color)
    t = r // 2
    if state == "ok":
        draw.line([(x-t, y), (x-2, y+t-1), (x+t, y-t+1)], "white", 3)
    elif state == "error":
        for side in (-1, 1):
            draw.line((x-t+1, y-side*(t-1), x+t-1, y+side*(t-1)), "white", 3)
    else:
        for dx in (-3, 3):
            draw.line((x+dx, y-t, x+dx, y+t), "white", 3)


def _rail(draw, states, y, left, width, *, center=False):
    """One position per candidate, including explicitly repeated models."""
    if not states:
        _text(draw, left, y, "无可用候选", 22, RED)
        return
    if len(states) > width // 23:
        # A dense strip keeps long or repeated routes inside the same column.
        colors = {"idle": GRAY, "ok": GREEN, "error": RED, "paused": GOLD}
        for i, state in enumerate(states):
            x = left + i * width // len(states)
            draw.rectangle((x, y - 10, x + max(0, width // len(states) - 3), y + 10), fill=colors[state])
        return
    step = min(54, (width - 32) / max(1, len(states) - 1))
    radius = min(15, int(step * .41))
    span = round((len(states) - 1) * step)
    x = left + ((width - span) // 2 if center else 16)
    draw.line((x, y, x + span, y), fill="#b5cdd0", width=4)
    for i, state in enumerate(states):
        _marker(draw, x + round(i * step), y, state, radius)


def _routes(draw, data, top):
    _text(draw, 62, top + 50, "模型回退", 33, bold=True)
    _text(draw, 220, top + 51, "全局  ·  近 24 小时" if data["available"] else "调用记录不可用", 22, MUTED)
    for i, (state, label) in enumerate((("ok", "成功"), ("error", "失败"), ("paused", "冷却"), ("idle", "无记录"))):
        x = 552 + 116 * i
        _marker(draw, x, top + 50, state, 12)
        _text(draw, x + 20, top + 50, label, 22, MUTED)
    draw.rounded_rectangle((54, top + 90, 1026, top + 146), 15, "#e3f1f0")
    shared = data["fallback"]
    for x, text in ((76, "用途"), (212, "最近成功"), (620, "最近结果  ·  首选 → 备选")):
        _text(draw, x, top + 118, text, 23, "#46716f", bold=True)
    if shared:
        draw.rounded_rectangle((900, top + 90, 1026, top + 146), 15, "#e1dcf9")
        _text(draw, 963, top + 118, "全局备用", 23, "#64579d", bold=True, align="m")
    y = top + 146
    for i, route in enumerate(data["routes"]):
        if i:
            draw.line((68, y, 1010, y), fill="#dae6e6", width=2)
        _text(draw, 76, y + ROW//2, route["label"], 29, bold=True)
        success = route["success"]
        local = route["local"]
        if success:
            model, provider = _model(success["spec"])
            _text(draw, 212, y + 32, model, 27, bold=True, width=380)
            index = success["attempt"]
            slot = _slot(index, index - local + 1)
            detail = f'{success["at"][11:19]} · {slot} · {provider}'
            _text(draw, 212, y + 69, detail, 21, MUTED, width=380)
        else:
            _text(draw, 212, y + ROW//2, "暂无成功" if route["latest"] else "—", 25, MUTED)
        show_primary = route["candidates"] and (not success or success["attempt"] > 0)
        has_shared = len(route["states"]) > local
        _rail(draw, route["states"][:local], y + (32 if show_primary else ROW//2), 620, 266 if has_shared else 390)
        if has_shared:
            draw.rounded_rectangle((900, y + 18, 1026, y + ROW - 18), 16, "#ece9fb")
            _rail(draw, route["states"][local:], y + ROW//2, 910, 106, center=True)
        if show_primary:
            primary = _model(route["candidates"][0])[0]
            _text(draw, 620, y + 69, "首选  " + primary, 21, MUTED, width=266 if has_shared else 390)
        y += ROW
    if shared:
        _text(draw, 62, y + 37, "全局备用", 29, "#64579d", bold=True)
        _text(draw, 212, y + 38, "各用途合并的最近结果", 22, MUTED)
        for i, item in enumerate(shared):
            x, row = 54 + 494 * (i % 2), y + 72 + 102 * (i // 2)
            draw.rounded_rectangle((x, row, x + 478, row + 92), 18, "#ece9fb")
            model, provider = _model(item["spec"])
            _marker(draw, x + 32, row + 46, item["state"])
            _text(draw, x + 62, row + 27, f"{i+1}  ·  {provider}", 21, "#64579d", width=400)
            _text(draw, x + 62, row + 63, model, 26, bold=True, width=400)


def render_status_card(data) -> bytes:
    top = 260
    table = top + (240 if data["path"] else 0) + (62 if data["override"] else 0)
    height = table + 162 + len(data["routes"]) * ROW + 28
    if data["fallback"]:
        height += 72 + 102 * ((len(data["fallback"]) + 1) // 2)
    image = _paint_editorial_background(height)
    draw = ImageDraw.Draw(image)
    _header(draw, data)
    if data["override"]:
        _text(draw, 62, top + 23, "会话指定  ·  " + data["override"], 25, bold=True, width=948)
        top += 62
    if data["path"]:
        _draw_translucent_panel(image, (28, top, 1052, top + 222), accent=(20, 149, 126))
        _path(draw, data, top)
    _draw_translucent_panel(image, (28, table, 1052, height - 28), accent=(102, 109, 168))
    _routes(draw, data, table)
    return card_png(image.convert("RGB"))
