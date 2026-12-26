"""Normalize OneBot messages, mentions, quotes and forwards within bounded budgets.

Normalizes messages for handlers and uses bounded local quote and mention caches.
"""
import asyncio
import json
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Optional

from src.onebot_accounts import group_bot_ids
from src.qq_official import qq_official_channel_enabled
from src.qq_official_cache import find_message, find_sender, remember_message

from nonebot import logger
from nonebot.adapters.onebot.v11 import Bot, Message, MessageEvent


def format_sender_name(name: str, fallback: str = "未知用户") -> str:
    return (name or "").strip() or fallback


@dataclass
class ResolvedIncomingMessage:
    """One normalized view shared by record/planner/chat paths."""

    plain_text: str
    response_text: Optional[str] = None
    context_blocks: list[str] = field(default_factory=list)
    direct_image_urls: list[str | None] = field(default_factory=list)
    context_image_urls: list[str | None] = field(default_factory=list)
    unavailable_images: bool = False
    faces: list[str] = field(default_factory=list)
    reply_info: Any = None

    @property
    def image_slots(self) -> list[str | None]:
        return [*self.direct_image_urls, *self.context_image_urls]

    @property
    def image_urls(self) -> list[str]:
        return list(dict.fromkeys(url for url in self.image_slots if url))

    def compose(self, plain_text: Optional[str] = None) -> str:
        current_text = self.plain_text if plain_text is None else plain_text
        parts = [block.strip() for block in self.context_blocks if block.strip()]
        if current_text.strip():
            if parts:
                parts.append(f"[当前消息]\n{current_text.strip()}")
            else:
                parts.append(current_text.strip())
        return "\n\n".join(parts)


@dataclass
class _ExpansionBudget:
    group_id: Optional[int] = None
    self_id: str = ""
    session_id: str = ""
    mention_calls_left: int = 2
    known_names: dict[str, str] = field(default_factory=dict)
    unavailable_images: bool = False
    nodes_left: int = 30
    chars_left: int = 6000
    images_left: int = 6
    api_calls_left: int = 4
    max_depth: int = 2

    def take_text(self, value: str, *, preserve_whitespace: bool = False) -> str:
        text = str(value or "")
        if not preserve_whitespace:
            text = text.strip()
        if not text or self.chars_left <= 0:
            return ""
        if len(text) > self.chars_left:
            suffix = "…[内容过长，已截断]"
            keep = max(0, self.chars_left - len(suffix))
            text = text[:keep] + suffix
        self.chars_left -= len(text)
        return text

    def take_image(self, url: Any) -> Optional[str]:
        value = str(url or "").strip()
        if (
            not value
            or not value.startswith(("http://", "https://"))
            or self.images_left <= 0
        ):
            self.unavailable_images = True
            return None
        self.images_left -= 1
        return value


def object_value(value: Any, key: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(key, default)
    return getattr(value, key, default)


def segment_type_and_data(segment: Any) -> tuple[str, dict[str, Any]]:
    if isinstance(segment, dict):
        seg_type = segment.get("type")
        data = segment.get("data")
    else:
        seg_type = getattr(segment, "type", None)
        data = getattr(segment, "data", None)
    return str(seg_type or ""), data if isinstance(data, dict) else {}


def as_segment_list(message: Any) -> list[Any]:
    if message is None:
        return []
    if isinstance(message, dict) and "type" in message:
        return [message]
    if isinstance(message, (list, tuple, Message)):
        return list(message)
    if isinstance(message, str):
        return list(Message(message))
    return []


def _image_url_from_data(data: dict) -> Optional[str]:
    for value in (data.get("url"), data.get("file")):
        if isinstance(value, str) and value.startswith(("http://", "https://")):
            return value
    return None


# Names are scoped to the bot and group: a member can use different cards in different groups.
_mention_names: OrderedDict[tuple, tuple[float, str]] = OrderedDict()
UNKNOWN_OFFICIAL_REPLY_AUTHOR = "未知（QQ 官方未提供）"


def _remember_sender(sender: Any, budget: _ExpansionBudget, *, cache: bool = False) -> None:
    user_id = str(object_value(sender, "user_id", ""))
    name = object_value(sender, "card", "") or object_value(sender, "nickname", "")
    if user_id and name:
        budget.known_names[user_id] = format_sender_name(str(name))
        if not cache:
            return
        key = (budget.self_id, budget.group_id, user_id)
        _mention_names[key] = (time.monotonic(), format_sender_name(str(name)))
        _mention_names.move_to_end(key)
        while len(_mention_names) > 2048:
            _mention_names.popitem(last=False)


async def _render_mention(bot: Bot, data: dict, budget: _ExpansionBudget) -> str:
    qq = str(data.get("qq", "")).strip()
    if qq == "all":
        return "@全体成员"
    if not qq:
        return "@某人"
    if qq in _message_bot_ids(budget):
        return f"@你(QQ:{qq})"
    name = data.get("name") or data.get("nickname") or budget.known_names.get(qq)
    key = (budget.self_id, budget.group_id, qq)
    cached = _mention_names.get(key)
    if not name and cached and time.monotonic() - cached[0] < 3600:
        name = cached[1]
    if not name and budget.group_id and qq.isdigit() and budget.mention_calls_left > 0:
        budget.mention_calls_left -= 1
        try:
            member = await asyncio.wait_for(bot.call_api(
                "get_group_member_info", group_id=budget.group_id, user_id=int(qq),
            ), timeout=2.0)
            name = object_value(member, "card", "") or object_value(member, "nickname", "")
            if name:
                _remember_sender({"user_id": qq, "nickname": name}, budget, cache=True)
        except Exception as exc:
            logger.debug(f"[message_expand] 获取提及对象失败 qq={qq}: {exc}")
    return f"@{format_sender_name(str(name))}(QQ:{qq})" if name else f"@QQ:{qq}"


def _only_bot_mentions(event: MessageEvent, bot_ids) -> bool:
    # OneBot strips leading/trailing mentions of the current account. to_me
    # also covers replies and nicknames, so check the original segments.
    mentioned = False
    for segment in as_segment_list(getattr(event, "original_message", None) or event.message):
        kind, data = segment_type_and_data(segment)
        if kind == "text" and not str(data.get("text", "")).strip():
            continue
        if kind != "at" or str(data.get("qq", "")) not in bot_ids:
            return False
        mentioned = True
    return mentioned


async def _render_current_text(bot: Bot, event: MessageEvent, budget: _ExpansionBudget) -> tuple[str, str]:
    """Render remaining mentions. Native addressing is recorded from original_message."""
    bot_ids = _message_bot_ids(budget)
    parts, response_parts = [], []
    for segment in as_segment_list(event.message):
        seg_type, data = segment_type_and_data(segment)
        if seg_type == "text":
            text = str(data.get("text", ""))
        elif seg_type == "at":
            text = await _render_mention(bot, data, budget) + " "
        else:
            continue
        parts.append(text)
        if seg_type != "at" or str(data.get("qq", "")) not in bot_ids:
            response_parts.append(text)
    plain_text, response_text = "".join(parts).strip(), "".join(response_parts).strip()
    if (budget.group_id and not response_text and not getattr(event, "reply", None)
            and _only_bot_mentions(event, bot_ids)):
        response_text = "[只 @ 了你，未附文字]"
        plain_text = plain_text or response_text
    return plain_text, response_text


def _message_bot_ids(context):
    return group_bot_ids(context.self_id) if getattr(context, "group_id", None) else (str(context.self_id),)


def _message_cache_scope(event):
    group_id = getattr(event, "group_id", None)
    if group_id is not None:
        return "group", str(group_id)
    return "private", str(getattr(event, "user_id", ""))


def _event_message_indexes(event) -> list[str]:
    values = []
    direct = object_value(event, "msg_idx", "") or object_value(event, "message_idx", "")
    if direct:
        values.append(str(direct))
    scene = object_value(event, "message_scene", None)
    for item in object_value(scene, "ext", []) or []:
        if isinstance(item, str) and item.startswith("msg_idx="):
            values.append(item.partition("=")[2])
    return list(dict.fromkeys(value for value in values if value))


async def _cache_incoming_message(event: MessageEvent, excerpt: str) -> None:
    if not qq_official_channel_enabled():
        return
    message_id = object_value(event, "message_id", None)
    if message_id is None:
        return
    scope_type, scope_id = _message_cache_scope(event)
    sender = object_value(event, "sender", {}) or {}
    sender_id = str(object_value(sender, "user_id", "") or getattr(event, "user_id", ""))
    sender_name = format_sender_name(
        str(object_value(sender, "card", "") or object_value(sender, "nickname", "") or "")
    )
    avatar_url = str(
        object_value(sender, "avatar", "") or object_value(event, "avatar", "") or ""
    )
    message = {
        "message_id": str(message_id),
        "sender_id": sender_id,
        "sender_name": sender_name,
        "excerpt": str(excerpt or "")[:500],
        "is_bot": sender_id in _message_bot_ids(event),
        "avatar_url": avatar_url,
    }
    lookups = [("message_id", message["message_id"])]
    lookups.extend(("msg_idx", value) for value in _event_message_indexes(event))
    lookups.append(("sender", sender_id))
    await remember_message(scope_type, scope_id, lookups, message)


async def cached_qq_sender(group_id, user_id) -> Optional[dict[str, Any]]:
    return await find_sender(group_id, user_id)


async def cached_qq_avatar_url(group_id, user_id) -> Optional[str]:
    row = await cached_qq_sender(group_id, user_id)
    if row and row.get("avatar_url", "").startswith("https://"):
        return row["avatar_url"]
    return None


def user_link_text(event, text: str) -> str:
    """Only the author's text and explicitly quoted human text supply readable URLs."""
    resolved = getattr(event, "_llm_resolved_incoming_message", None)
    reply = getattr(event, "reply", None) or getattr(resolved, "reply_info", None)
    sender_id = object_value(object_value(reply, "sender"), "user_id")
    if not sender_id or str(sender_id) in group_bot_ids(getattr(event, "self_id", "")):
        return text
    quoted = as_segment_list(object_value(reply, "message"))
    return "\n".join([text, *(str(data.get("text", "")) for kind, data in map(segment_type_and_data, quoted)
                              if kind == "text")])


def _sender_label(sender: Any, event: MessageEvent) -> str:
    user_id = object_value(sender, "user_id", "")
    if user_id and str(user_id) in _message_bot_ids(event):
        return "你"
    raw_name = (
        object_value(sender, "card", "")
        or object_value(sender, "nickname", "")
        or str(user_id or "")
    )
    return format_sender_name(str(raw_name)) if raw_name else "某人"


async def _call_message_api(
    bot: Bot,
    api: str,
    budget: _ExpansionBudget,
    **kwargs: Any,
) -> Any:
    if budget.api_calls_left <= 0:
        raise RuntimeError("消息展开 API 调用次数已达上限")
    budget.api_calls_left -= 1
    return await asyncio.wait_for(bot.call_api(api, **kwargs), timeout=3.0)


def _extract_forward_nodes(payload: Any) -> list[Any]:
    if isinstance(payload, list):
        return payload
    if not isinstance(payload, dict):
        return []
    for key in ("messages", "content"):
        value = payload.get(key)
        if isinstance(value, list):
            return value
    nested = payload.get("data")
    if isinstance(nested, dict):
        return _extract_forward_nodes(nested)
    return []


def _is_forward_json(data: dict[str, Any]) -> tuple[bool, list[str]]:
    raw = data.get("data")
    if isinstance(raw, str):
        try:
            payload = json.loads(raw)
        except (TypeError, ValueError):
            return False, []
    elif isinstance(raw, dict):
        payload = raw
    else:
        return False, []

    config_data = payload.get("config") if isinstance(payload, dict) else {}
    app = str(payload.get("app", "")) if isinstance(payload, dict) else ""
    is_forward = bool(
        (isinstance(config_data, dict) and config_data.get("forward"))
        or app == "com.tencent.multimsg"
    )
    if not is_forward:
        return False, []

    meta = payload.get("meta") if isinstance(payload, dict) else {}
    detail = meta.get("detail", {}) if isinstance(meta, dict) else {}
    previews = []
    if isinstance(detail, dict):
        news = detail.get("news")
        if isinstance(news, list):
            for item in news:
                text = object_value(item, "text", "")
                if text:
                    previews.append(str(text).strip())
    return True, previews


async def _render_forward_payload(
    bot: Bot,
    payload: Any,
    budget: _ExpansionBudget,
    *,
    depth: int,
) -> tuple[str, list[str | None]]:
    nodes = _extract_forward_nodes(payload)
    if not nodes:
        return "", []

    # Some implementations embed one ordinary message chain directly rather
    # than wrapping it in forward-node objects.
    if all(
        segment_type_and_data(node)[0]
        and segment_type_and_data(node)[0] != "node"
        for node in nodes
    ):
        return await _render_message_value(bot, nodes, budget, depth=depth)

    lines: list[str] = []
    image_urls: list[str | None] = []
    for node in nodes[:budget.nodes_left]:
        seg_type, seg_data = segment_type_and_data(node)
        node_data = seg_data if seg_type == "node" else node
        sender = object_value(node_data, "sender", {}) or {}
        _remember_sender(sender, budget)
        _remember_sender({
            "user_id": object_value(node_data, "uin", ""),
            "nickname": object_value(node_data, "name", "") or object_value(node_data, "nickname", ""),
        }, budget)
    for node in nodes:
        if budget.nodes_left <= 0 or budget.chars_left <= 0:
            lines.append("…[后续转发节点已省略]")
            break
        budget.nodes_left -= 1

        seg_type, seg_data = segment_type_and_data(node)
        node_data = seg_data if seg_type == "node" else node
        sender = object_value(node_data, "sender", {}) or {}
        _remember_sender(sender, budget)
        nickname = (
            object_value(sender, "card", "")
            or object_value(sender, "nickname", "")
            or object_value(node_data, "name", "")
            or object_value(node_data, "nickname", "")
            or str(
                object_value(sender, "user_id", "")
                or object_value(node_data, "uin", "")
                or "某人"
            )
        )
        content = object_value(node_data, "content", None)
        if content is None:
            content = object_value(node_data, "message", None)

        rendered, nested_images = await _render_message_value(
            bot,
            content,
            budget,
            depth=depth,
        )
        rendered = rendered or "[空消息]"
        lines.append(f"{format_sender_name(str(nickname))}: {rendered}")
        image_urls.extend(nested_images)

    return "\n".join(lines), image_urls


async def _quoted_message(info, budget, fallback_id=None):
    """Replace only the confirmed card image. A nested reply can contain unrelated images."""
    message = object_value(info, "message", None)
    sender = object_value(info, "sender", {}) or {}
    if str(object_value(sender, "user_id", "")) not in _message_bot_ids(budget):
        return message
    try:
        mid = int(object_value(info, "message_id", None) or fallback_id)
    except (ValueError, TypeError):
        return message
    segments = as_segment_list(message)
    images = [i for i, seg in enumerate(segments) if segment_type_and_data(seg)[0] == "image"]
    if mid and len(images) == 1:
        from .sent_cards import by_receipt
        if card := await by_receipt(budget.session_id, mid):
            segments[images[0]] = {"type": "text", "data": {"text": f"\n[我发的卡片]\n{card}\n"}}
            return segments
    return message


async def _render_message_value(
    bot: Bot,
    message: Any,
    budget: _ExpansionBudget,
    *,
    depth: int,
) -> tuple[str, list[str | None]]:
    if isinstance(message, str):
        if "[CQ:" in message:
            try:
                parsed = Message(message)
                if any(segment.type != "text" for segment in parsed):
                    return await _render_message_value(
                        bot,
                        parsed,
                        budget,
                        depth=depth,
                    )
            except Exception as exc:
                logger.debug(f"[message_expand] CQ 字符串解析失败: {exc}")
        return budget.take_text(message), []

    segments = as_segment_list(message)
    if not segments:
        return budget.take_text(str(message or "")), []

    parts: list[str] = []
    image_urls: list[str | None] = []
    for segment in segments:
        if budget.chars_left <= 0:
            break
        seg_type, data = segment_type_and_data(segment)
        if seg_type == "text":
            text = budget.take_text(data.get("text", ""), preserve_whitespace=True)
            if text:
                parts.append(text)
        elif seg_type == "at":
            parts.append(budget.take_text(await _render_mention(bot, data, budget)))
        elif seg_type == "image":
            parts.append(budget.take_text("[图片]"))
            image_urls.append(budget.take_image(_image_url_from_data(data)))
        elif seg_type == "face":
            face_id = str(data.get("id") or data.get("emoji_id") or "")
            face_name = FACE_EMOJI_MAP.get(face_id, f"表情{face_id}")
            parts.append(budget.take_text(f"[收到QQ表情：{face_name}]"))
        elif seg_type in {"record", "voice"}:
            parts.append(budget.take_text("[语音]"))
        elif seg_type == "video":
            parts.append(budget.take_text("[视频]"))
        elif seg_type == "file":
            name = data.get("name") or data.get("file") or ""
            parts.append(budget.take_text(f"[文件: {name}]" if name else "[文件]"))
        elif seg_type == "reply":
            reply_id = data.get("id")
            if not reply_id or depth >= budget.max_depth:
                parts.append(budget.take_text("[回复了一条消息]"))
                continue
            try:
                info = await _call_message_api(
                    bot,
                    "get_msg",
                    budget,
                    message_id=int(reply_id),
                )
                quoted, nested_images = await _render_message_value(
                    bot,
                    await _quoted_message(info, budget, reply_id),
                    budget,
                    depth=depth + 1,
                )
                parts.append(f"[回复: {quoted or '空消息'}]")
                image_urls.extend(nested_images)
            except Exception as exc:
                logger.debug(f"[message_expand] 展开嵌套回复失败 id={reply_id}: {exc}")
                parts.append(budget.take_text("[回复了一条无法读取的消息]"))
        elif seg_type == "forward":
            if depth >= budget.max_depth:
                parts.append(budget.take_text("[嵌套合并转发已省略]"))
                continue
            forward_id = data.get("id")
            payload = data.get("content")
            try:
                if not isinstance(payload, list) and forward_id:
                    payload = await _call_message_api(
                        bot,
                        "get_forward_msg",
                        budget,
                        id=str(forward_id),
                    )
                rendered, nested_images = await _render_forward_payload(
                    bot,
                    payload,
                    budget,
                    depth=depth + 1,
                )
                parts.append(
                    f"[嵌套合并转发]\n{rendered}"
                    if rendered
                    else "[无法读取嵌套合并转发]"
                )
                image_urls.extend(nested_images)
            except Exception as exc:
                logger.debug(f"[message_expand] 展开嵌套转发失败 id={forward_id}: {exc}")
                parts.append(budget.take_text("[无法读取嵌套合并转发]"))
        elif seg_type == "json":
            is_forward, previews = _is_forward_json(data)
            if is_forward:
                preview = "\n".join(previews)
                parts.append(
                    budget.take_text(
                        f"[合并转发预览]\n{preview}"
                        if preview
                        else "[合并转发卡片]"
                    )
                )
            else:
                parts.append(budget.take_text("[JSON 卡片]"))
        elif seg_type:
            parts.append(budget.take_text(f"[{seg_type}]"))

    return "".join(parts).strip(), image_urls


async def _resolve_reply_context(
    bot: Bot,
    event: MessageEvent,
    budget: _ExpansionBudget,
) -> tuple[Optional[str], list[str | None], Any]:
    reply_info = getattr(event, "reply", None)
    reply_data = {}
    for source in (
        getattr(event, "original_message", None),
        getattr(event, "message", None),
    ):
        for segment in as_segment_list(source):
            seg_type, data = segment_type_and_data(segment)
            if seg_type == "reply":
                reply_data = data
                break
        if reply_data:
            break

    reply_id = str(reply_data.get("id") or object_value(reply_info, "message_id", "") or "")
    msg_idx = str(reply_data.get("msg_idx") or "")
    has_reply_segment = bool(reply_data)
    official_channel = qq_official_channel_enabled()

    if reply_info is None and not has_reply_segment:
        return None, [], None

    scope_type, scope_id = _message_cache_scope(event)
    cached = None
    if official_channel and (msg_idx or reply_id):
        cached = await find_message(scope_type, scope_id, msg_idx=msg_idx, message_id=reply_id)
    if cached is not None and (msg_idx or official_channel or reply_info is None):
        reply_info = {
            "message_id": cached["message_id"],
            "msg_idx": msg_idx,
            "sender": {
                "user_id": cached["sender_id"],
                "card": cached["sender_name"],
                "nickname": cached["sender_name"],
            },
            "message": cached["excerpt"],
            "is_bot": cached["is_bot"],
            "avatar": cached["avatar_url"],
        }
    elif (official_channel or msg_idx) and not object_value(reply_info, "sender", None):
        attached_content = reply_data.get("content")
        if attached_content is None:
            attached_content = object_value(reply_info, "message", None)
        if attached_content is None:
            attached_content = "[引用正文未随事件提供]"
        reply_info = {
            "message_id": reply_id,
            "msg_idx": msg_idx,
            "sender": {"nickname": UNKNOWN_OFFICIAL_REPLY_AUTHOR},
            "message": attached_content,
            "author_unknown": True,
        }
    elif reply_info is None and (reply_id.isdecimal() or (reply_id.startswith("-") and reply_id[1:].isdecimal())):
        try:
            reply_info = await _call_message_api(
                bot,
                "get_msg",
                budget,
                message_id=int(reply_id),
            )
            if isinstance(reply_info, dict) and reply_info.get("message_id") is None:
                reply_info = {**reply_info, "message_id": reply_id}
        except Exception as exc:
            logger.debug(f"[message_expand] get_msg 失败 id={reply_id}: {exc}")
            budget.unavailable_images = True
            return "[引用回复]\n原消息：[无法读取，可能已撤回]", [], {"message_id": reply_id}
    elif reply_info is None:
        return None, [], None

    sender = object_value(reply_info, "sender", {}) or {}
    _remember_sender(sender, budget)
    replied_user_id = object_value(sender, "user_id", "")
    if (replied_user_id and str(replied_user_id) in _message_bot_ids(event)) or object_value(reply_info, "is_bot", False):
        event.to_me = True
    name = (
        UNKNOWN_OFFICIAL_REPLY_AUTHOR
        if object_value(reply_info, "author_unknown", False)
        else _sender_label(sender, event)
    )
    quoted, image_urls = await _render_message_value(
        bot,
        await _quoted_message(reply_info, budget, reply_id),
        budget,
        depth=0,
    )
    return f"[引用回复]\n被回复者：{name}\n原消息：{quoted or '[空消息]'}", image_urls, reply_info


async def _resolve_forward_contexts(
    bot: Bot,
    event: MessageEvent,
    budget: _ExpansionBudget,
) -> tuple[list[str], list[str | None]]:
    blocks: list[str] = []
    image_urls: list[str | None] = []

    for segment in as_segment_list(getattr(event, "message", None)):
        seg_type, data = segment_type_and_data(segment)
        if seg_type == "forward":
            forward_id = data.get("id")
            payload = data.get("content")
            try:
                if not isinstance(payload, list) and forward_id:
                    payload = await _call_message_api(
                        bot,
                        "get_forward_msg",
                        budget,
                        id=str(forward_id),
                    )
                rendered, nested_images = await _render_forward_payload(
                    bot,
                    payload,
                    budget,
                    depth=1,
                )
                blocks.append(
                    f"[合并转发]\n{rendered}"
                    if rendered
                    else "[合并转发]\n[无法读取内容]"
                )
                image_urls.extend(nested_images)
            except Exception as exc:
                logger.debug(f"[message_expand] get_forward_msg 失败 id={forward_id}: {exc}")
                blocks.append("[合并转发]\n[无法读取内容]")
        elif seg_type == "json":
            is_forward, previews = _is_forward_json(data)
            if not is_forward:
                continue
            rendered = ""
            nested_images: list[str | None] = []
            message_id = getattr(event, "message_id", None)
            if message_id is not None:
                try:
                    payload = await _call_message_api(
                        bot,
                        "get_forward_msg",
                        budget,
                        message_id=str(message_id),
                    )
                    rendered, nested_images = await _render_forward_payload(
                        bot,
                        payload,
                        budget,
                        depth=1,
                    )
                except Exception as exc:
                    logger.debug(
                        f"[message_expand] JSON 转发展开失败 message_id={message_id}: {exc}"
                    )
            if not rendered:
                rendered = "\n".join(
                    text for text in (budget.take_text(item) for item in previews) if text
                )
            blocks.append(
                f"[合并转发]\n{rendered}"
                if rendered
                else "[合并转发]\n[只能识别到转发卡片，无法读取内容]"
            )
            image_urls.extend(nested_images)

    return blocks, image_urls


async def resolve_incoming_message(
    bot: Bot,
    event: MessageEvent,
) -> ResolvedIncomingMessage:
    """Expand OneBot reply/forward data once and cache it on the event."""
    cached = getattr(event, "_llm_resolved_incoming_message", None)
    if isinstance(cached, ResolvedIncomingMessage):
        return cached

    from .conversation import session_key
    group = getattr(event, "group_id", None)
    budget = _ExpansionBudget(group_id=group, self_id=str(event.self_id),
                              session_id=session_key(getattr(event, "user_id", 0), group))
    _remember_sender(getattr(event, "sender", {}), budget, cache=True)
    reply_block, reply_images, reply_info = await _resolve_reply_context(bot, event, budget)
    forward_blocks, forward_images = await _resolve_forward_contexts(
        bot,
        event,
        budget,
    )
    plain_text, response_text = await _render_current_text(bot, event, budget)
    direct_images = await get_images_from_message(event)
    result = ResolvedIncomingMessage(
        plain_text=plain_text,
        response_text=response_text,
        context_blocks=[
            *([reply_block] if reply_block else []),
            *forward_blocks,
        ],
        direct_image_urls=direct_images,
        context_image_urls=[*reply_images, *forward_images],
        unavailable_images=budget.unavailable_images or None in direct_images,
        faces=await get_faces_from_message(event),
        reply_info=reply_info,
    )
    await _cache_incoming_message(event, plain_text)
    try:
        setattr(event, "_llm_resolved_incoming_message", result)
    except Exception as exc:
        logger.debug(f"[message_expand] 无法缓存规范化事件: {exc}")
    return result


async def get_images_from_message(event: MessageEvent) -> list[str | None]:
    """Read attachment URLs in OneBot order, including unavailable slots."""
    images = []
    for seg in as_segment_list(event.message):
        seg_type, data = segment_type_and_data(seg)
        if seg_type == "image":
            images.append(_image_url_from_data(data) or None)
    return images


# QQ 内置表情映射（常见表情）
FACE_EMOJI_MAP = {
    "0": "微笑", "1": "偷笑", "2": "大笑", "3": "抠鼻", "4": "擦汗",
    "5": "鼓掌", "6": "啤酒", "7": "瓢虫", "8": "睡", "9": "爱心",
    "10": "玫瑰", "11": "小星星", "12": "月亮", "13": "太阳", "14": "奖杯",
    "15": "蛋糕", "16": "炸弹", "17": "刀", "18": "足球", "19": "便便",
    "20": "咖啡", "21": "音乐", "22": "灯泡", "23": "纸巾", "24": "药水",
    "25": "口罩", "26": "电话", "27": "时钟", "28": "包裹", "29": "书本",
    "30": "铅笔", "31": "考试", "32": "画板", "33": "追", "34": "期待",
    "35": "甩", "36": "得意", "37": "恼火", "38": "石化", "39": "擦汗",
    "40": "无奈", "41": "流汗", "42": "呕吐", "43": "抓狂", "44": "囧",
    "45": "尴尬", "46": "微笑", "47": "难过", "48": "伤心", "49": "哭了",
    "50": "生气", "51": "白眼", "52": "左哼", "53": "右哼", "54": "哈欠",
    "55": "折磨", "56": "悠闲", "57": "惊讶", "58": "疑问", "59": "冻僵",
    "60": "恐惧", "61": "发呆", "62": "挥手", "63": "再见", "64": "亲亲",
    "65": "抱抱", "66": "举爪", "67": "商务", "68": "NO", "69": "OK",
    "70": "握手", "71": "献花", "72": "献玫瑰", "73": "差评", "74": "好评",
    "75": "加油", "76": "点赞", "77": "weak", "78": "good", "79": "抱拳",
    "80": "查看", "81": "发怒", "82": "爱心", "83": "心碎", "84": "允悲",
    "85": "托腮", "86": "吃瓜", "87": "加油", "88": "打call", "89": "崇拜",
    "90": "比心", "91": "点赞", "92": "社会社会", "93": "旺柴", "94": "好的",
    "95": "打工人", "96": "加油打工人", "97": "我裂开了", "98": "摊手",
    "99": "ohhh", "100": "呜呜", "101": "好累", "102": "药丸", "103": "老爷爷",
    "104": "吸入", "105": "抛出", "106": "妙啊", "107": "梭哈", "108": "精神",
    "109": "蔫了", "110": "嗯嗯", "111": "no", "112": "甩锅", "113": "无奈",
    "114": "嗨呀", "115": "谢谢你", "116": "夸夸", "117": "么么哒", "118": "收下",
    "119": "比心", "120": "胡瓜", "121": "发箍", "122": "二哈", "123": "雕塑",
    "124": "铃铛", "125": "便捷", "126": "便捷", "127": "二维码", "128": "文件夹",
    "129": "芯片", "130": "放大镜", "131": "云", "132": "及时雨", "133": "太阳",
    "134": "小中风", "135": "脑瓜疼", "136": "吃瓜", "137": "996", "138": "加油",
}


async def get_faces_from_message(event: MessageEvent) -> list[str]:
    """从消息中提取QQ内置表情"""
    faces = []
    for segment in as_segment_list(event.message):
        seg_type, data = segment_type_and_data(segment)
        if seg_type == "face":
            emoji_id = str(data.get("id") or data.get("emoji_id") or "")
            face_name = FACE_EMOJI_MAP.get(emoji_id, f"表情{emoji_id}")
            faces.append(face_name)
    return faces




def clear_mention_cache() -> None:
    """Release cached names when the chat lifecycle stops."""
    _mention_names.clear()
