"""Short-lived links between rendered cards, their QQ receipts and exact reuploads."""

import base64
import hashlib
import threading
import time
from collections import OrderedDict

from nonebot.adapters.onebot.v11 import Bot

from .conversation import current_generation, session_key

# Rendering runs in worker threads. Only confirmed sends are available to readers.
_rendered = OrderedDict()
_lock = threading.Lock()
_sent = OrderedDict()


def rendered(png: bytes, text: str) -> None:
    key = hashlib.sha256(base64.b64encode(png)).digest()
    with _lock:
        _rendered[key] = text[:6000]
        _rendered.move_to_end(key)
        if len(_rendered) > 32:
            _rendered.popitem(last=False)


def _digest(encoded: str) -> bytes | None:
    if encoded.startswith("iVBORw0KGgo"):
        return hashlib.sha256(encoded.encode()).digest()
    return None


@Bot.on_called_api
async def remember_send(bot, exception, api, data, result):
    """Match only our own PNGs, never infer a card from an arbitrary outbound image."""
    if exception or api not in {"send_msg", "send_group_msg", "send_private_msg"} or not isinstance(result, dict):
        return
    mid = result.get("message_id")
    group = data.get("group_id") if api != "send_private_msg" and data.get("message_type") != "private" else None
    try:
        mid = int(mid)
    except (ValueError, TypeError):
        return
    if not (group or data.get("user_id")) or not mid:
        return
    from .incoming import as_segment_list, segment_type_and_data

    message = data.get("message")
    # Scheduled cards are a single CQ segment, sometimes several MB long.
    prefix = "[CQ:image,file=base64://"
    if isinstance(message, str) and message.startswith(prefix) and message.endswith("]"):
        digest = _digest(message[len(prefix):-1])
    else:
        segments = map(segment_type_and_data, as_segment_list(message) or [message])
        images = [str(item.get("file", "")) for kind, item in segments if kind == "image"]
        if len(images) != 1 or not images[0].startswith("base64://"):
            return
        digest = _digest(images[0][9:])
    with _lock:
        text = _rendered.get(digest)
    if not text:
        return
    sid = session_key(data.get("user_id"), group)
    for identity in (mid, digest):
        key = (sid, current_generation(sid), identity)
        _sent[key] = time.monotonic() + 7 * 86400, text
        _sent.move_to_end(key)
        if len(_sent) > 256:
            _sent.popitem(last=False)


def _find(sid: str, identity: int | bytes) -> str | None:
    expires, text = _sent.get((sid, current_generation(sid), identity), (0, None))
    return text if time.monotonic() < expires else None


async def by_receipt(sid: str, mid: int) -> str | None:
    if text := _find(sid, mid):
        return text
    from .card_receipts import lookup_card
    return await lookup_card(sid, mid)


def by_image(sid: str, encoded: str) -> str | None:
    digest = _digest(encoded) if _sent else None
    return _find(sid, digest) if digest else None
