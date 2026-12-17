"""Prepare a group document before the first network send, keeping its readable text for memory."""
import asyncio
import re
from dataclasses import dataclass
from urllib.parse import urlsplit

from nonebot import logger
from nonebot.adapters.onebot.v11 import Message, MessageSegment

from .markdown_card import MarkdownCardUnsupported, render_markdown_cards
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


# Only extract complete HTTP(S) destinations. Leave other Markdown to the
# renderer's normal copyable fallback. No URL is opened during rendering.
_SOURCE = re.compile(
    r"^[ \t]*(?P<standalone>https?://[^\s<>|｜]+)[ \t]*\r?$"
    r"|(?P<image>!)?\[(?P<label>[^\[\]\n]*)\]\((?P<link>https?://(?:[^\s<>()]|\([^\s<>()]*\))+)\)"
    r"|<(?P<auto>https?://[^\s<>]+)>"
    r"|(?P<bare>https?://[^\s<>|`，。；！？、【】《》“”｜]+)",
    re.I | re.M,
)


def _card_sources(body: str) -> tuple[str, list[str]]:
    """Replace URLs with numbered references only in the copy used for drawing."""
    sources: dict[str, str] = {}

    def reference(match: re.Match) -> str:
        if match["image"]:
            raise MarkdownCardUnsupported("image")
        raw = match["standalone"] or match["link"] or match["auto"] or match["bare"]
        url = raw
        if match["bare"]:
            url = raw.rstrip(".,;!")
            # Preserve parentheses in the address, including nested ones. Only
            # peel a closing delimiter supplied by the surrounding sentence.
            for left, right in (("(", ")"), ("（", "）")):
                if url.endswith(right) and url.count(right) > url.count(left):
                    url = url[:-1]
            if match.start() and body[match.start() - 1] == "*":
                url = url.rstrip("*")
        try:
            parsed = urlsplit(url)
            if not parsed.hostname or parsed.username is not None:
                raise ValueError
        except ValueError as error:
            raise MarkdownCardUnsupported("invalid_link") from error
        marker = sources.setdefault(url, f"〔{len(sources) + 1}〕")
        label = match["label"] or ""
        return (label if label != url else "") + marker + raw[len(url):]

    page = _SOURCE.sub(reference, body)
    if not sources:
        return page, []
    lines = page.rstrip().splitlines()
    while lines and (not lines[-1].strip() or lines[-1].strip() in sources.values()):
        lines.pop()
    # A dedicated references section still needs its numbered entries.
    if not lines or not lines[-1].lstrip().startswith("#"):
        page = "\n".join(lines)
    return page, [f"{marker} {url}" for url, marker in sources.items()]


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
            page, sources = _card_sources(body)
            images = await asyncio.to_thread(render_markdown_cards, page)
        except MarkdownCardUnsupported as exc:
            logger.info(f"[turn] 报告改用可复制的合并转发 reason={exc}")
        except Exception as exc:
            logger.warning(f"[turn] 本地卡片排版失败，保留原文转发 type={type(exc).__name__}")
        else:
            for png in images:
                outer.append(MessageSegment.image(png))
            if sources:
                outer.append(MessageSegment.text("\n" + "\n".join(sources)))
            return [PreparedText(f"{lead}\n\n{body}", outer)]
    return [PreparedText(lead, outer), PreparedText(body, GroupForward(body))]
