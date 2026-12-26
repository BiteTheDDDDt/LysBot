"""Reuse summary reading to select original messages for durable memory."""
import json
from dataclasses import dataclass

from .model_types import Message


def visible_messages(messages):
    return [m for m in messages if m.role in {"user", "assistant"} and not m.is_thinking]


@dataclass
class SummaryBatch:
    messages: list[Message]
    conversations: list[str]
    stale: bool
    split_at_correction: bool
    original_contents: list[str]

    def remaining_if_unchanged(self, current):
        """New arrivals can stay, but enrichment or replacement invalidates our snapshot."""
        visible = visible_messages(current)
        if ([id(m) for m in visible[:len(self.messages)]] != [id(m) for m in self.messages]
                or [m.content for m in self.messages] != self.original_contents):
            return None
        removed = {id(m) for m in self.messages}
        return [m for m in current if id(m) not in removed]


def select_summary_batch(visible, *, budget, cutoff):
    """Keep a nonempty prefix on one side of a correction, respecting the input budget."""
    def predates_correction(message):
        return cutoff is not None and (message.source_id or 0) <= cutoff

    stale = predates_correction(visible[0])
    messages, lines = [], []
    size = 0
    split = False
    for index, message in enumerate(visible, 1):
        if predates_correction(message) != stale:
            split = True
            break
        prefix = f"#{index} {message.role}[id={message.sender_id}, name={message.name or '-'}]: "
        line = prefix + message.content
        if lines and size + 1 + len(line) > budget:
            break
        messages.append(message)
        if len(line) > budget:
            # All chunks refer to the same message. Advance once, after every chunk succeeds.
            chunk_prefix = prefix[:budget // 2]
            chunk_size = budget - len(chunk_prefix)
            lines.extend(chunk_prefix + message.content[offset:offset + chunk_size]
                         for offset in range(0, len(message.content) or 1, chunk_size))
            break
        lines.append(line)
        size += len(line) + (len(lines) > 1)
    conversations = lines if len(messages) == 1 else ["\n".join(lines)]
    return SummaryBatch(messages, conversations, stale, split, [m.content for m in messages])


def parse_summary_selection(raw, messages):
    text = str(raw).strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    try:
        data = json.loads(text)
    except (ValueError, TypeError):
        if text.startswith(("{", "[")):
            raise ValueError("invalid_summary_json")
        return text, messages  # Legacy plain summaries preserve the extraction job.
    if not isinstance(data, dict) or not isinstance(data.get("summary"), str) or not data["summary"].strip():
        raise ValueError("invalid_summary")
    selected = data.get("memory_candidates")
    if not isinstance(selected, list) or any(type(i) is not int or not 1 <= i <= len(messages) for i in selected):
        raise ValueError("invalid_memory_candidates")
    indices = set()
    for i in selected:
        if messages[i - 1].role != "user" or messages[i - 1].is_thinking:
            continue
        indices.update(range(max(0, i - 2), min(len(messages), i + 1)))
    return data["summary"].strip(), [m for i, m in enumerate(messages) if i in indices and not m.is_thinking]
