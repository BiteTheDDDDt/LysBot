"""Short-lived eligibility for implicit followups, not automatic replies."""
import json
import time
from dataclasses import dataclass, field, replace
from itertools import count

from .config import config
from .delivery import has_message_receipt


_ids = count(1)


@dataclass(eq=False)
class Window:
    """One delivery. A renewed thread gets a new object, even for identical text.

    Only the expiry and the link added by the history writer change in place.
    Events retain exactly the version that was visible on arrival.
    """

    expires: float
    answer: str
    message_ids: tuple[int, ...] = ()
    requested_image_from: int | None = None
    request_start: int | None = None
    answer_source_id: int | None = None
    thread: int = field(default_factory=lambda: next(_ids))


windows: dict[int, dict[int, Window]] = {}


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


def snapshot(group, *, requested_image_from=None) -> tuple[Window, ...]:
    return tuple(window for window in _active(group).values()
                 if requested_image_from is None or window.requested_image_from == requested_image_from)


def visible(group, arrival, *, requested_image=False) -> tuple[Window, ...]:
    """The thread must still be open. A pending image request must also be current."""
    live = _active(group)
    now = time.monotonic()
    return tuple(w for w in arrival if w.thread in live and w.expires > now
                 and (not requested_image or live[w.thread] is w))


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


def quoted_anchor(group, message_id: int | None, arrival=None) -> Window | None:
    if message_id is None:
        return None
    candidates = snapshot(group) if arrival is None else arrival
    return next((w for w in candidates if message_id in w.message_ids), None)


def skip(group, candidates=None):
    """A decision on an old delivery must never shorten a newer one."""
    live = _active(group)
    deadline = time.monotonic() + config.followup_window_seconds
    for w in live.values() if candidates is None else candidates:
        if live.get(w.thread) is w:
            w.expires = min(w.expires, deadline)


def answered(group, text, *, previous=None, closed=False, message_ids=(), requested_image_from=None,
             source_ids=()) -> Window | None:
    if not group:
        return None
    matches = _active(group)
    current = previous is not None and matches.get(previous.thread) is previous
    if closed:
        if current:
            del matches[previous.thread]
        if not matches:
            windows.pop(group, None)
        return None
    if not text:
        return None
    timeout = config.followup_window_seconds
    expires = time.monotonic() + (max(timeout, 600) if timeout > 0 else 0)
    if group not in windows:
        for key in list(windows):
            _active(key)
    if group not in windows and len(windows) >= 1024:
        windows.pop(next(iter(windows)))
    # A delayed answer can branch from an older delivery but cannot overwrite the latest one.
    if current:
        del matches[previous.thread]
    start = previous.request_start if previous else min((sid for sid in source_ids if sid is not None), default=None)
    w = Window(expires, text[:600], tuple(message_ids), requested_image_from, start,
               thread=previous.thread if current else next(_ids))
    matches[w.thread] = w
    windows[group] = matches
    return w


def record_delivery(group, text, receipt):
    if has_message_receipt(receipt):
        return answered(group, text, message_ids=(int(receipt["message_id"]),))


def reference(anchor: Window | None):
    if not anchor:
        return "", {}
    source = anchor.answer_source_id
    linked = {source: (anchor.answer, "[接话原句]")} if source is not None else {}
    return f"本轮接的是这条 Bot 发言：{anchor.answer}", linked


@dataclass(frozen=True)
class Options:
    """Batch-local labels, unrelated to QQ recipients, history IDs or thread keys."""

    authors: tuple[int, ...]
    choices: dict[str, Window]
    visible_to: dict[Window, tuple[int, ...]]

    @classmethod
    def collect(cls, rows):
        authors = []
        seen = {}
        for i, (author, replies) in enumerate(rows):
            authors.append(author)
            for reply in replies:
                seen.setdefault(reply, []).append(i)
        selected = {}
        budget = config.planner_context_max_chars
        for reply, indices in reversed(seen.items()):
            budget -= len(json.dumps(reply.answer, ensure_ascii=False)) + 32 + 8 * len(indices)
            if selected and budget < 0:
                break
            selected[reply] = tuple(indices)
        labels = {"bot": next(iter(selected))} if len(selected) == 1 else {
            f"B{i}": w for i, w in enumerate(selected, 1)
        }
        return cls(tuple(authors), labels, selected)

    @property
    def request_start(self):
        starts = [w.request_start for w in self.choices.values()]
        return min(starts, default=None) if None not in starts else None

    @property
    def represented(self):
        return {w.answer_source_id: (w.answer, f"[接话 {label}]") for label, w in self.choices.items()
                if w.answer_source_id is not None}

    @property
    def multiple(self):
        return len(self.authors) > 1

    def prompt(self):
        rows = {}
        for label, w in self.choices.items():
            row = {"text": w.answer}
            if self.multiple:
                row["visible_to"] = [f"M{i+1}" for i in self.visible_to[w]]
            rows[label] = row
        return "群友发言前看得到的 Bot 回复：\n" + json.dumps(rows, ensure_ascii=False, separators=(",", ":"))

    def requests(self, anchor, labels):
        """Resolve selected messages in event order, never promoting a bystander to requester."""
        eligible = self.visible_to[anchor]
        if not self.multiple:
            return eligible
        if labels is None or labels == []:
            return eligible if len({self.authors[i] for i in eligible}) == 1 else ()
        if not isinstance(labels, list) or not all(isinstance(s, str) for s in labels):
            return ()
        selected = tuple(i for i in eligible if f"M{i+1}" in labels)
        return selected if len(selected) == len(set(labels)) else ()
