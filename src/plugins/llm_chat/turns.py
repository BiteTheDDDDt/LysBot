"""Reply turn planning and execution helpers."""
import asyncio
import random
import re
from dataclasses import dataclass, replace
from typing import Awaitable, Callable, Optional

from nonebot import logger
from nonebot.adapters.onebot.v11 import Message

from .delivery import is_definite_send_failure
from .forward_reply import send_group_forward
from .planner import PlannerDecision, ReplyPart
from .qq_addressing import MENTION_SLOT, QQAddressing
from .reply_documents import GroupForward, prepare_document
from .reply_policy import ReplyPolicy, SHORT_REPLY, constrain_plan, finalize_reply_text
from .utils import clean_response


TextSender = Callable[[str, Message | str | GroupForward], Awaitable[None]]


def make_turn_sender(bot, group_id, response, send, sent_ids: list[int]) -> TextSender:
    """Keep ordinary messages, cards and native forwards in the same delivery ledger."""
    from .agent_runner import deliver_reply

    async def send_text(text, payload):
        async def transport():
            if isinstance(payload, GroupForward):
                return await send_group_forward(bot, group_id, payload.body)
            return await send(payload)

        receipt = await deliver_reply(response, text, transport, bot=bot, group_id=group_id)
        planned = getattr(getattr(response, "reply_policy", None), "reply_format", "text")
        if planned in ("markdown_card", "forward"):
            pages = sum(part.type == "image" for part in payload) if isinstance(payload, Message) else 0
            actual = "forward" if isinstance(payload, GroupForward) else "markdown_card" if pages else "text"
            run_id = getattr(getattr(response, "agent_run", None), "id", "-")
            logger.info(f"[turn] 报告投递确认 run={run_id} planned={planned} delivered={actual} pages={pages}")
        try:
            sent_ids.append(int(receipt["message_id"]))
        except (TypeError, ValueError):
            pass  # Only numeric receipts can be targeted by QQ replies.

    return send_text


@dataclass
class SentTurn:
    """What was actually sent for one reply turn."""

    sent_texts: list[str]
    sent_meme: Optional[dict]
    all_text_sent: bool = True
    interrupted: tuple[str, str] | None = None

    @property
    def sent_anything(self) -> bool:
        return bool(self.sent_texts or self.sent_meme)

    @property
    def text_for_memory(self) -> str:
        return "\n".join(self.sent_texts).strip()


def wants_meme(decision: Optional[PlannerDecision]) -> bool:
    return bool(
        decision
        and decision.should_continue
        and decision.meme_part
        and decision.meme_topic
    )


def is_meme_only(decision: Optional[PlannerDecision]) -> bool:
    """A picked reaction needs no factual planning or text generation."""
    return bool(wants_meme(decision) and all(part.type == "meme" for part in decision.parts))


async def prepare_planned_meme(decision: Optional[PlannerDecision]) -> Optional[dict]:
    """Pick a meme before generation so the LLM can know what may be sent."""
    if not wants_meme(decision):
        return None

    try:
        from .tools import pick_meme

        planned = await pick_meme(decision.meme_topic, reason=decision.reason)
        if planned:
            logger.info(
                f"[turn] 预选表情包 topic={decision.meme_topic} "
                f"parts={decision.parts_label} id={planned.get('id')}"
            )
        else:
            logger.info(f"[turn] 表情包预选为空 topic={decision.meme_topic}")
        return planned
    except Exception as e:
        logger.warning(f"[turn] 预选表情包失败: {e}")
        return None


def _first_nonempty_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def split_two_texts(text: str, *, preserve_paragraphs: bool = False, sentence_only: bool = False) -> list[str]:
    """Split natural language into at most two short messages."""
    raw = (text or "").strip()
    clean = _first_nonempty_text(raw)
    if not clean:
        return []
    if "```" in raw or "$$" in raw:
        return [raw]  # Never break a fenced code/math block across messages.

    paragraphs = re.split(r"\n\s*\n", raw, maxsplit=1)
    if len(paragraphs) == 2 and all(part.strip() for part in paragraphs):
        return [part.strip() for part in paragraphs]

    def cap_two(parts: list[str]) -> list[str]:
        cleaned = [_first_nonempty_text(p) for p in parts if _first_nonempty_text(p)]
        if len(cleaned) <= 2:
            return cleaned
        return [cleaned[0], ("\n" if preserve_paragraphs else " ").join(cleaned[1:])]

    line_parts = cap_two(re.split(r"[\r\n]+", raw))
    if len(line_parts) >= 2:
        return line_parts

    sentence_parts = []
    start = 0
    for match in re.finditer(r"[。！？]+|[.!?]+(?=\s|$)", clean):
        end = match.end()
        part = clean[start:end].strip()
        if part:
            sentence_parts.append(part)
        start = end
    tail = clean[start:].strip()
    if tail:
        sentence_parts.append(tail)
    if len(sentence_parts) >= 2:
        return cap_two(sentence_parts)

    if sentence_only:
        return [raw]

    soft_parts = [p.strip() for p in re.split(r"[，,；;]\s*", clean, maxsplit=1) if p.strip()]
    if len(soft_parts) >= 2 and all(len(p) <= 60 for p in soft_parts[:2]):
        return soft_parts[:2]

    return [clean]


def build_turn_items(
    *,
    text: str,
    decision: Optional[PlannerDecision],
    planned_meme: Optional[dict],
    reply_policy: ReplyPolicy = SHORT_REPLY,
    group_chat: bool = False,
) -> list[tuple[str, str | dict]]:
    """Return ordered ('text'|'meme', payload) items, capped at two."""
    if decision:
        text = decision.addressing.strip_repeated_mentions(text)
    text = finalize_reply_text(text)
    decision = constrain_plan(decision, reply_policy)
    clean_text = text.strip()
    # The content planner can expand a one-text participation plan. Natural
    # paragraph breaks then suffice; no additional output schema is needed.
    if (reply_policy.text_parts is None and reply_policy.detailed and clean_text and not planned_meme
            and (not decision or all(p.type == "text" for p in decision.parts))
            and "```" not in clean_text and "$$" not in clean_text):
        paragraphs = re.split(r'\n\s*\n', clean_text, maxsplit=1)
        if len(paragraphs) == 2 and all(p.strip() for p in paragraphs):
            return [("text", p.strip().rstrip("。")) for p in paragraphs]
    if (group_chat and reply_policy.scene in {"chat", "multiuser", "proactive", "poke"}
            and reply_policy.text_parts is None
            and not reply_policy.detailed and not reply_policy.tiny and not planned_meme
            and len(clean_text) <= reply_policy.max_chars
            and (not decision or (decision.parts and all(p.type == "text" for p in decision.parts)))):
        sentences = split_two_texts(clean_text, sentence_only=True)
        if len(sentences) == 2:
            return [("text", sentence.rstrip("。")) for sentence in sentences]
    if not decision:
        return [("text", clean_text)] if clean_text else []

    if reply_policy.text_parts and decision.action in {"reply", "close", "poke"} and not decision.meme_part and not decision.required_tool:
        decision = replace(decision, parts=[ReplyPart("text")] * reply_policy.text_parts)
    text_slots = decision.text_part_count
    text_parts = (
        split_two_texts(text, preserve_paragraphs=reply_policy.detailed)[:text_slots]
        if text_slots >= 2
        else ([clean_text] if text_slots == 1 and clean_text else [])
    )
    text_index = 0
    items: list[tuple[str, str | dict]] = []
    for part in decision.parts:
        if part.type == "text":
            if text_index < len(text_parts):
                items.append(("text", text_parts[text_index].rstrip("。")))
                text_index += 1
        elif part.type == "meme" and planned_meme:
            items.append(("meme", planned_meme))
        # image/voice are side effects performed inside the Chat LLM tool loop.

    # A failed media tool produces a textual error even for an image-only or
    # voice-only plan. Never discard that explanation just because no text
    # output was originally requested.
    if not items and clean_text:
        items.append(("text", clean_text))
    return items[:2]


async def send_response_turn(
    *,
    text: str,
    decision: Optional[PlannerDecision],
    planned_meme: Optional[dict],
    send_text: TextSender,
    delay_range: tuple[float, float] = (0.7, 2.0),
    allow_addressing: bool = True,
    reply_policy: ReplyPolicy = SHORT_REPLY,
    group_chat: bool = False,
) -> SentTurn:
    """Send complete text in the planned order and record delivered content."""
    from .tools import send_picked_meme

    addressing = (decision.addressing if decision else reply_policy.addressing) if allow_addressing else None
    addressing = addressing or QQAddressing()
    if (group_chat and reply_policy.reply_format in {"markdown_card", "forward"}
            and not planned_meme and reply_policy.text_only
            and (not decision or all(part.type == "text" for part in decision.parts))):
        documents = await prepare_document(text, reply_policy.reply_format, addressing)
        items = [("document", part) for part in documents]
    else:
        items = build_turn_items(text=clean_response(text or ""), decision=decision, planned_meme=planned_meme,
                                 reply_policy=reply_policy, group_chat=group_chat)
    slots = addressing.mention_slots()
    reserved = frozenset(slots[marker] for kind, value in items if kind == "text"
                         for marker in MENTION_SLOT.findall(str(value)) if marker in slots)
    mentioned: set[int] = set()
    sent_texts: list[str] = []
    sent_meme: Optional[dict] = None
    interrupted = None

    for idx, (kind, payload) in enumerate(items):
        is_first = not (sent_texts or sent_meme)
        try:
            if kind == "document":
                await send_text(payload.text, payload.payload)
                sent_texts.append(payload.text)
                continue

            if idx > 0:
                await asyncio.sleep(random.uniform(*delay_range))

            if kind == "text":
                msg = str(payload or "").strip()
                if not msg:
                    continue
                msg, outgoing = addressing.place_text(msg, first=is_first, reserved=reserved, mentioned=mentioned)
                if outgoing:
                    await send_text(msg, outgoing)
                    sent_texts.append(msg)
                continue

            if kind == "meme":
                meme = payload if isinstance(payload, dict) else None
                result = await send_picked_meme(meme, allow_reply=is_first and allow_addressing,
                                                skip_mentions=reserved)
                logger.info(f"[turn] 发送表情包结果: {result[:100]}")
                status = getattr(result, "delivery_status", None)
                if status == "sent":
                    from .tools import get_last_sent_meme

                    sent_meme = get_last_sent_meme()
                elif status in {"failed", "unconfirmed"}:
                    interrupted = ("meme", status)
        except (Exception, asyncio.CancelledError) as error:
            # Deliberate: a partial send already happened, so stop sending but
            # still return what was delivered for the caller to record. Nothing
            # else runs after this loop, so the cancelled task ends here.
            if not sent_texts and not sent_meme:
                raise
            part = "forward" if kind == "document" and isinstance(payload.payload, GroupForward) else kind
            status = "failed" if is_definite_send_failure(error.__cause__ or error) else "unconfirmed"
            interrupted = (part, status)
            logger.warning(f"[turn] 后续发送中断 part={part} status={status}，保留已确认的回复")
            break

    planned_texts = sum(kind in {"text", "document"} for kind, _ in items)
    return SentTurn(sent_texts=sent_texts, sent_meme=sent_meme, all_text_sent=len(sent_texts) == planned_texts,
                    interrupted=interrupted)
