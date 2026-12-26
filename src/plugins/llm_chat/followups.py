"""Short-lived eligibility for implicit followups, not automatic replies."""
import time
from dataclasses import dataclass, replace
from itertools import count
import json

from .config import config
from .delivery import has_message_receipt


@dataclass
class Window:
    expires: float
    answer: str
    message_ids: tuple[int, ...] = ()
    requested_image_from: int | None = None
    request_start: int | None = None
    answer_source_id: int | None = None


windows: dict[int, dict[int, Window]] = {}
_ids = count(1)


def _active(group) -> dict[int, Window]:
    matches = windows.get(group)
    if not matches:
        return {}
    now = time.monotonic()
    for key in [key for key, window in matches.items() if now >= window.expires]:
        del matches[key]
    if not matches:
        windows.pop(group, None)
    return matches


def active(group):
    return next(reversed(_active(group).values()), None)


def snapshot(group, *, requested_image_from=None) -> dict[int, str]:
    return {key: window.answer for key, window in _active(group).items()
            if requested_image_from is None or window.requested_image_from == requested_image_from}


def answer_sources(group) -> dict[int, int]:
    return {key: window.answer_source_id for key, window in _active(group).items()
            if window.answer_source_id is not None}


def without_repeats(messages, represented, *, reference=None):
    """Point to complete, separately shown rows, retaining their position and speaker."""
    if not represented:
        return messages
    ref_index = None
    if reference is not None:
        # Execution context is bounded independently. Keep the history if
        # the separately supplied reference was itself cut or omitted.
        ref_index = next((i for i, m in enumerate(messages)
                          if m.is_reference and m.content.endswith("\n" + reference.strip())), None)
        if not reference or ref_index is None:
            return messages
        from .context_builder import history_prefix

    result = []
    changed = False
    for message in messages:
        match = represented.get(message.source_id)
        if match and not message.images and message.role in {"assistant", "user"}:
            expected, pointer = match
            prefix = history_prefix(message) if reference is not None else ""
            if message.role == "user" and message.name and message.content != prefix + expected:
                prefix += f"【群员-{message.name}】 "
            if message.content == prefix + expected:
                # Keep the original user row as the source of readable links.
                # The separately rendered reference also contains unrelated data.
                links = message.user_link_text
                if message.role == "user" and links is None:
                    links = message.content
                message = replace(message, content=prefix + pointer, user_link_text=links)
                changed = True
        result.append(message)
    if changed and ref_index is not None:
        result[ref_index] = replace(result[ref_index], context_section="thread")
    return result


def request_start(group, anchors) -> int | None:
    """Keep history from the first request of every eligible conversation."""
    active_windows = _active(group)
    starts = [active_windows[key].request_start for key in anchors if key in active_windows]
    if len(starts) != len(anchors) or None in starts:
        return None
    return min(starts, default=None)


def quoted_anchor(group, message_id: int | None) -> int | None:
    if message_id is None:
        return None
    return next((key for key, window in _active(group).items() if message_id in window.message_ids), None)


def skip(group, anchor_ids=None):
    """Shorten the grace period of the threads that could have been addressed."""
    deadline = time.monotonic() + config.followup_window_seconds
    for key, window in _active(group).items():
        if anchor_ids is None or key in anchor_ids:
            window.expires = min(window.expires, deadline)


def answered(group, text, *, direct, closed=False, anchor_id=None, message_ids=(), requested_image_from=None,
             source_ids=()):
    if not group:
        return
    matches = _active(group)
    if anchor_id is None and not direct and len(matches) == 1:
        anchor_id = next(iter(matches))
    if closed:
        matches.pop(anchor_id, None)
        if not matches:
            windows.pop(group, None)
        return
    if not text:
        return
    timeout = config.followup_window_seconds
    expires = time.monotonic() + (max(timeout, 600) if timeout > 0 else 0)
    if group not in windows:
        for key in list(windows):
            _active(key)
    if group not in windows and len(windows) >= 1024:
        windows.pop(next(iter(windows)))
    anchor_id = anchor_id if anchor_id is not None else next(_ids)
    # Keep the match ID on renewal so events already collected can continue it.
    previous = matches.pop(anchor_id, None)
    if previous:
        previous.answer = text[:600]
        previous.answer_source_id = None
        previous.expires = expires
        previous.requested_image_from = requested_image_from
        if message_ids:
            previous.message_ids = tuple(message_ids)
    matches[anchor_id] = previous or Window(
        expires, text[:600], tuple(message_ids), requested_image_from,
        request_start=min((sid for sid in source_ids if sid is not None), default=None),
    )
    windows[group] = matches
    return matches[anchor_id]


def record_delivery(group, text, receipt):
    if has_message_receipt(receipt):
        return answered(group, text, direct=True, message_ids=(int(receipt["message_id"]),))


def context(group, records=None):
    if records is None:
        records = [{"followup_anchor_id": key, "text": text} for key, text in snapshot(group).items()]
    if not records:
        return ""
    return "近期 Bot 回复及能看到它的 candidate_message_ids：\n" + json.dumps(
        records, ensure_ascii=False, separators=(",", ":"))
