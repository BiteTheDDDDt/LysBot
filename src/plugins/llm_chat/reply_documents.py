"""Prepare a group document before the first network send, keeping its readable text for memory."""
import asyncio
from dataclasses import dataclass

from nonebot import logger
from nonebot.adapters.onebot.v11 import Message, MessageSegment

from .markdown_card import MarkdownCardUnsupported, render_markdown_card
from .qq_addressing import MENTION_SLOT, QQAddressing
from .reply_policy import SHORT_REPLY, finalize_reply_text
from .response_safety import INVALID_REPLY, is_tool_call_text
from .utils import clean_response, normalize_qq_text


@dataclass(frozen=True)
class GroupForward:
    body: str


@dataclass(frozen=True)
class PreparedText:
    text: str
    payload: Message | str | GroupForward


def _split_document(text: str) -> tuple[str, str]:
    # Chat writes a standalone lead followed by a blank line. Tolerate a single newline.
    first, _, rest = text.partition("\n")
    first = first.strip()
    rest = rest.lstrip("\r\n")
    if (rest and first.rstrip("。") and len(first) <= SHORT_REPLY.max_chars
            and not first.startswith(("```", "~~~", "|", "$$", "\\["))):
        return first, rest
    if not rest and len(first) <= SHORT_REPLY.max_chars:
        return first, ""
    # A bare code block / table must survive intact. Describe its size instead of
    # extracting an arbitrary prefix from inside the document or inventing an answer.
    lines = text.splitlines()
    language = first[3:].strip() if first.startswith(("```", "~~~")) else ""
    size = f"{len(lines):,} 行 · {len(text):,} 字符"
    return (f"{language} · {size}" if language.isalnum() else size), text


async def prepare_document(text: str, reply_format: str, addressing: QQAddressing) -> list[PreparedText]:
    """A card has one receipt. A native forward follows a separately confirmed lead."""
    text = clean_response(text, preserve_markdown=True)
    if MENTION_SLOT.search(text):
        # All native mentions live on the outer lead. Resolve any stray slots to names.
        text, _ = addressing.place_text(text, first=False, reserved=frozenset(), mentioned=set(addressing.mentions))
    text = addressing.strip_repeated_mentions(text)
    lead, body = _split_document(text)
    if is_tool_call_text(body) or is_tool_call_text(lead):
        lead, body = INVALID_REPLY, ""
    lead = finalize_reply_text(normalize_qq_text(lead))
    if not lead:
        return []
    outer = addressing.prefix() + MessageSegment.text(lead)
    if not body or body == lead:
        return [PreparedText(lead, outer)]

    if reply_format == "markdown_card":
        try:
            png = await asyncio.to_thread(render_markdown_card, body)
        except MarkdownCardUnsupported as exc:
            logger.info(f"[turn] 报告改用可复制的合并转发 reason={exc}")
        except Exception as exc:
            logger.warning(f"[turn] 本地卡片排版失败，保留原文转发 type={type(exc).__name__}")
        else:
            return [PreparedText(f"{lead}\n\n{body}", outer + MessageSegment.image(png))]
    return [PreparedText(lead, outer), PreparedText(body, GroupForward(body))]
