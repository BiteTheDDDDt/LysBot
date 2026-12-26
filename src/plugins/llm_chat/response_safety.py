"""Recognize tool-call envelopes accidentally emitted as visible reply text."""

import json
import re

from .capabilities import CAPABILITIES


INVALID_REPLY = "这次回复异常，请稍后再试。"
_LEADING_FENCE = re.compile(r"^```(?:json)?\s*", re.IGNORECASE)
_INVOKE_CALL = re.compile(r"""^<invoke\s+name=["']([a-z0-9_]+)["']\s*>\s*(?:<parameter\b|</invoke>)""")
_TAGGED_CALL = re.compile(r"^<(?P<name>[a-z0-9_]+)>\s*(?P<arguments>\{.*\})\s*</(?P=name)>\s*(?:```\s*)?$", re.DOTALL)
_PARTIAL_CALL = re.compile(
    r'^\{\s*"name"\s*:\s*"(?:functions\.)?([a-z0-9_]+)"\s*,\s*"(?:parameters|arguments)"\s*:',
)


def _known_tool(name: str) -> bool:
    # Extensions can register after import. Older models also remember send_meme.
    return name in CAPABILITIES or name == "send_meme"


def _is_tool_envelope(value) -> bool:
    if isinstance(value, list):
        return bool(value) and any(_is_tool_envelope(item) for item in value)
    if not isinstance(value, dict):
        return False
    name = value.get("name")
    if isinstance(name, str) and _known_tool(name.removeprefix("functions.")):
        return "parameters" in value or "arguments" in value
    return any(_is_tool_envelope(value.get(key)) for key in ("function", "tool_calls", "tool_call"))


def is_tool_call_text(text: str) -> bool:
    """Reject a leading call envelope, not ordinary JSON or explained code examples.

    Inspect the full reply before cleanup/truncation, and discard the whole
    malformed reply (including any self-correction/reasoning after the JSON).
    Never turn this text into an executable tool call.
    """
    candidate = _LEADING_FENCE.sub("", (text or "").lstrip(), count=1).lstrip()
    if candidate.startswith("<"):
        invoke_call = _INVOKE_CALL.match(candidate)
        if invoke_call and _known_tool(invoke_call[1]):
            return True
        tagged_call = _TAGGED_CALL.fullmatch(candidate)
        if not tagged_call or not _known_tool(tagged_call["name"]):
            return False
        try:
            return isinstance(json.loads(tagged_call["arguments"]), dict)
        except ValueError:
            return False
    if not candidate.startswith(("{", "[")):
        return False
    try:
        value, _ = json.JSONDecoder().raw_decode(candidate)
    except ValueError:
        match = _PARTIAL_CALL.match(candidate)
        return bool(match and _known_tool(match[1]))
    return _is_tool_envelope(value)
