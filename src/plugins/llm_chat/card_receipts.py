"""Recover a rendered card only from a confirmed, conversation-local QQ receipt."""

import hashlib
import json
import re
import sqlite3
import time
from datetime import datetime

from .memory import memory_manager


_REPORT = """
    SELECT json_extract(r.state_json,'$.actions')
    FROM agent_runs r
    WHERE r.session_id=:sid AND r.updated_at BETWEEN :cutoff AND :now AND r.status='complete'
      AND r.generation=COALESCE((SELECT value FROM kv_meta WHERE key='memory_generation:'||:sid),0)
      AND instr(r.state_json,:mid)>0
      AND coalesce(json_extract(r.state_json,'$.memory_correction_epoch'),'')=
          coalesce((SELECT value FROM kv_meta WHERE key='memory_correction:'||:sid),'')
      AND json_extract(r.state_json,'$.reply_format')='markdown_card'
      AND json_extract(r.state_json,'$.final_answer.delivered_at') IS NOT NULL
      AND EXISTS (SELECT 1 FROM json_each(r.state_json,'$.actions') a
                  WHERE CAST(json_extract(a.value,'$.receipt.message_id') AS TEXT)=:mid)
    LIMIT 2
"""

_VERSION = """
    COALESCE((SELECT value FROM kv_meta WHERE key='memory_generation:'||:sid), '0')
    || ':' || COALESCE((SELECT value FROM kv_meta WHERE key='memory_correction:'||:sid), '')
"""


async def versioned_briefing(group_id: int, card_data: dict) -> dict:
    """Include the version in both the claimed payload hash and the stored snapshot."""
    db = memory_manager._db
    if db is None or not memory_manager._db_initialized:
        return card_data
    rows = await db.execute_fetchall("SELECT " + _VERSION, {"sid": f"group_{group_id}"})
    version = rows[0][0]
    return {**card_data, "memory_version": version} if version != "0:" else card_data


_BRIEFING = f"""
    SELECT b.card_json, o.payload_sha256
    FROM delivery_outbox o JOIN daily_briefings b ON b.group_id=o.group_id
      AND o.delivery_key='briefing:'||b.group_id||':'||b.briefing_date
    WHERE o.group_id=:gid AND o.message_id=:mid AND o.medium='image' AND o.status='sent'
      AND b.sent_as='image' AND o.updated_at BETWEEN :start AND :end
      AND b.published_at BETWEEN :start AND :end
      AND COALESCE(json_extract(b.card_json,'$.memory_version'),'0:') = ({_VERSION})
    LIMIT 2
"""


async def lookup_card(session_id: str, message_id: int) -> str | None:
    db = memory_manager._db
    if (db is None or not memory_manager._db_initialized or not isinstance(session_id, str) or type(message_id) is not int
            or not message_id or not re.fullmatch(r"group_[1-9][0-9]*", session_id)):
        return None
    now = time.time()
    cutoff = now - 7 * 86400  # Same horizon as the retained agent runs.
    params = dict(sid=session_id, mid=str(message_id), gid=session_id[6:], cutoff=cutoff, now=now,
                  start=datetime.fromtimestamp(cutoff).isoformat(), end=datetime.fromtimestamp(now).isoformat())
    try:
        rows = await db.execute_fetchall(_REPORT, params)
        if rows:
            # Multiple non-progress replies mean the card fell back to a forward.
            replies = [a for key, a in json.loads(rows[0][0]).items()
                       if key.startswith("reply:") and not a["text"].startswith("progress:")]
            if len(rows) != 1 or len(replies) != 1:
                return None
            action = replies[0]
            receipt = action.get("receipt") or {}
            if (action["status"] == "sent" and str(receipt.get("message_id")) == params["mid"]
                    and not receipt.get("res_id")):
                # The quote already contains the outer lead and clickable URLs.
                from .reply_documents import _card_sources, _split_document
                _, body = _split_document(action["text"])
                return _card_sources(body)[0] or None
            return None

        # Legacy snapshots are valid only in groups with no reset or correction.
        rows = await db.execute_fetchall(_BRIEFING, params)
        if len(rows) == 1:
            from .briefing import build_briefing_text
            data = json.loads(rows[0][0])
            for field in ("dream_source_id", "dream_persona"):
                data.pop(field, None)
            raw = json.dumps(data, ensure_ascii=False, sort_keys=True).encode()
            if hashlib.sha256(raw).hexdigest() == rows[0][1]:
                return build_briefing_text(data)
    except (sqlite3.Error, ValueError, TypeError, KeyError, AttributeError, RuntimeError):
        # Older stores may have no outbox. Leave the incoming image intact.
        return None
    return None
