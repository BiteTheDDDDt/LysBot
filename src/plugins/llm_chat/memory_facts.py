"""Validate and attribute durable memories against one scoped extraction batch.

No model calls, writes or queue state here. MemoryManager owns those operations.
"""
import json
import re
from datetime import datetime

from .logging_setup import memory_logger as _log
from .memory_changes import supported_sql
from .memory_index import digest


def source_provenance(messages):
    """Use the same receipt for summaries and facts as the history readers verify."""
    sources = [message for message in messages if message.source_id]
    return {
        "source_ids": [m.source_id for m in sources],
        "source_hashes": {str(m.source_id): digest(m.content) for m in sources},
        "provenance": "derived" if sources else "legacy_unlinked",
    }


async def verified_sources(db, session_id, messages):
    """Check linked originals in one scoped read. Only backfill unambiguous legacy ids."""
    ids = [m.source_id for m in messages if m.source_id and not m.is_thinking]
    originals = {}
    if ids:
        rows = await db.execute_fetchall(
            """SELECT id, role, content FROM messages_detail
               WHERE session_id=? AND id IN (SELECT value FROM json_each(?))""",
            (session_id, json.dumps(ids)),
        )
        originals = {mid: (role, content) for mid, role, content in rows}

    valid = {}
    for message in messages:
        if message.is_thinking:
            continue
        if message.source_id:
            if originals.get(message.source_id) != (message.role, message.content):
                continue
        else:
            rows = await db.execute_fetchall(
                """SELECT id FROM messages_detail
                   WHERE session_id=? AND timestamp=? AND content=? AND role=? LIMIT 2""",
                (session_id, message.timestamp, message.content, message.role),
            )
            if len(rows) != 1:
                continue
            message.source_id = rows[0][0]
        valid[message.source_id] = message
    return valid


async def previous_facts(db, session_id, owners):
    """Limit replacements to the same recent, supported facts shown to the model."""
    previous = {}
    for owner in sorted(owners):
        rows = await db.execute_fetchall(
            f"""SELECT id,user_id,info_type,content FROM important_info
                WHERE session_id=? AND user_id=? AND {supported_sql("important_info")}
                ORDER BY id DESC LIMIT 2""", (session_id, owner),
        )
        for mid, uid, kind, content in rows:
            previous[mid] = {"id": mid, "user_id": uid, "type": kind, "content": content[:180]}
    return dict(sorted(previous.items(), reverse=True)[:12])


def fact_prompt(messages, user_id, time_range, participant_ids, previous):
    time_hint = f"[{time_range}]" if time_range else ""
    participant_text = "、".join(str(uid) for uid in sorted(participant_ids)) or "无稳定ID"
    conversation_lines = []
    for message in messages:
        if message.role == "user":
            sender_id = message.sender_id if message.sender_id is not None else user_id
            sender_name = message.name or "未知"
            conversation_lines.append(
                f"消息[source_id={message.source_id}] 用户[id={sender_id}, name={sender_name}]: {message.content}"
            )
        elif message.role == "assistant":
            conversation_lines.append(f"消息[source_id={message.source_id}] 助手: {message.content}")
    conversation_text = "\n".join(conversation_lines)

    return f"""从以下对话中提取适合长期保存的重要信息。

可选类型：user_preference（用户偏好）, user_agreement（用户约定）, user_identity（身份信息）, key_event（重要事件）, emotion_state（情绪状态）
已知群成员ID：{participant_text}
已有记忆（只能明确纠正时引用其 id 作为 supersedes）：{json.dumps(list(previous.values()),ensure_ascii=False)}
这里只提供有限的近期记忆，未列出不代表不存在；不确定是否替换时 supersedes 留空。

对话内容（时间范围：{time_hint}）：
{conversation_text}

注意：
- 严格输出 JSON 数组，不要输出解释或 Markdown。
- 每项格式：{{"user_id":123,"type":"user_preference","content":"喜欢吃火锅","source_ids":[本批原消息ID],"assertion":"asserted","attribute":"饮食偏好","event_start":null,"event_end":null,"supersedes":[]}}。
- source_ids 必须是本批真实原消息ID；没有可定位来源时才允许留空，不能编造。
- assertion 只能是 asserted（实际陈述）、planned（计划）、negated（否定）、reported（转述）、uncertain（推断/不确定）。计划购买不是已经购买，助手猜测不能成为用户事实。
- attribute 是具体事项，如显卡型号、饮食偏好；同一事项使用已有稳定名称。event_start / event_end 用 ISO 日期或时间，只知道年或月时在内容里保留原精度，日期字段留 null。消息时间不能自动当成事件发生时间。
- 仅在原消息明确纠正/替换已有事实时提供 supersedes；相互冲突但无法确认的说法并存。
- 个人信息必须归属给对话中对应的稳定 user_id；群体共识或无法可靠归属的信息使用 user_id=0。
- user_id 只能使用 0 或上面列出的已知群成员ID，不得编造。
- 如果事件有具体时间，请在内容中体现（如"用户在春节期间感冒"）
- 只提取确实重要且未来可能有用的信息，避免保存普通闲聊。
- 没有则返回 []。"""


class FactRecord(tuple):
    """A legacy-compatible three-field record with explicit provenance."""
    def __new__(cls, owner, kind, content, provenance):
        obj = super().__new__(cls, (owner, kind, content))
        obj.provenance = provenance
        return obj


def _event_dates(item):
    """Keep partial precision without inventing a day for time filters."""
    dates = {"event_start": None, "event_end": None}
    for field in ("event_start", "event_end"):
        value = item.get(field)
        if not value:
            continue
        text = str(value).strip()
        if re.fullmatch(r"[0-9]{4}(?:-(?:0[1-9]|1[0-2]))?", text):
            dates[field + "_hint"] = text
            continue
        try:
            dates[field] = datetime.fromisoformat(text).isoformat()
        except ValueError:
            _log.warning(f"[important_info] ignored invalid optional {field}")
    return dates


def _parse_important_info_entries(
    result: str,
    allowed_types: list[str],
) -> list[tuple[str, str]]:
    """解析模型输出，并兼容类型后的主体说明及同一行多条记录。"""
    info_types = sorted(
        {str(info_type).strip() for info_type in allowed_types if str(info_type).strip()},
        key=len,
        reverse=True,
    )
    if not result or not info_types:
        return []

    type_pattern = "|".join(re.escape(info_type) for info_type in info_types)
    marker_pattern = re.compile(
        rf"(?<![A-Za-z0-9_])(?P<info_type>{type_pattern})"
        r"(?:\s*[（(](?P<subject>[^）)\r\n]{1,120})[）)])?"
        r"\s*[:：]\s*"
    )
    markers = list(marker_pattern.finditer(result))
    entries: list[tuple[str, str]] = []
    for index, marker in enumerate(markers):
        content_end = markers[index + 1].start() if index + 1 < len(markers) else len(result)
        content = result[marker.end():content_end].strip(" \t\r\n-*•`")
        subject = (marker.group("subject") or "").strip()
        if not content:
            continue
        if subject:
            content = f"{subject}：{content}"
        entries.append((marker.group("info_type"), content))
    return entries


def _parse_scoped_important_info_entries(
    result: str,
    allowed_types: list[str],
    *,
    fallback_user_id: int,
    allowed_user_ids: set[int],
) -> list[tuple[int, str, str, dict]]:
    """Parse structured profile facts while keeping legacy model output compatible."""
    raw = (result or "").strip()
    if not raw:
        return []

    parsed = None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\[[\s\S]*\]", raw)
        if match:
            try:
                parsed = json.loads(match.group(0))
            except json.JSONDecodeError:
                parsed = None

    allowed_type_set = {
        str(info_type).strip()
        for info_type in allowed_types
        if str(info_type).strip()
    }
    records = []
    if isinstance(parsed, dict):
        parsed = parsed.get("items")
    if isinstance(parsed, list):
        if not parsed:
            return []
        for item in parsed:
            if not isinstance(item, dict):
                continue
            info_type = str(item.get("type") or item.get("info_type") or "").strip()
            content = str(item.get("content") or "").strip()
            try:
                owner_id = int(item.get("user_id", fallback_user_id))
            except (TypeError, ValueError):
                owner_id = fallback_user_id
            if owner_id not in allowed_user_ids:
                owner_id = fallback_user_id
            if info_type in allowed_type_set and content:
                records.append((owner_id, info_type, content, item))
        if records:
            return records

    legacy_records = [
        (fallback_user_id, info_type, content, {})
        for info_type, content in _parse_important_info_entries(raw, allowed_types)
    ]
    if not legacy_records:
        preview = raw.replace("\n", " ")[:200]
        raise ValueError(f"重要信息返回格式无法解析: {preview}")
    return legacy_records


def _fact_record(owner, kind, content, item, valid_sources, previous):
    support = item.get("source_ids") or []
    if not isinstance(support, list) or any(type(mid) is not int or mid not in valid_sources for mid in support):
        raise ValueError("事实来源不在本批可验证消息中")
    if valid_sources and not support:
        raise ValueError("新事实缺少原消息来源")
    sources = [valid_sources[mid] for mid in support]
    assertion = item.get("assertion", "uncertain" if support else "legacy")
    if support and assertion not in ("asserted", "planned", "negated", "reported", "uncertain"):
        raise ValueError("未知事实断言类型")
    if support and not any(m.role == "user" for m in sources):
        assertion = "uncertain"

    supersedes = item.get("supersedes") or []
    if supersedes and assertion not in {"asserted", "negated"}:
        raise ValueError("计划、转述或推断不能替换已确认事实")
    if not isinstance(supersedes, list) or any(
        type(mid) is not int or mid not in previous or previous[mid]["user_id"] != owner
        for mid in supersedes
    ):
        raise ValueError("被替换事实不在同一人物的已知记忆中")
    return FactRecord(owner, kind, content, {
        **source_provenance(sources),
        "authors": list(dict.fromkeys(str(m.sender_id) for m in sources if m.sender_id is not None)),
        "assertion": assertion,
        "attribute": str(item.get("attribute") or kind)[:100],
        "supersedes": supersedes,
        **_event_dates(item),
    })


def parse_facts(result, allowed_types, *, user_id, owners, valid_sources, previous):
    entries = _parse_scoped_important_info_entries(
        result, allowed_types, fallback_user_id=int(user_id), allowed_user_ids=owners,
    )
    records = []
    for index, entry in enumerate(entries):
        try:
            records.append(_fact_record(*entry, valid_sources, previous))
        except ValueError as error:
            # A completely unusable model response can still be retried.
            if not records and index == len(entries) - 1:
                raise
            _log.warning(f"[important_info] skipped candidate {index}: {error}")
    return records
