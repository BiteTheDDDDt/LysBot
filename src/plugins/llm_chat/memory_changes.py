"""Small, transactional edits to extracted facts; original messages stay immutable."""

from __future__ import annotations

import json
import re
import time
import uuid

from .memory_index import connect, digest, encode, generation


def active_sql(kind, alias=None):
    """Apply the same correction visibility to search and statistics."""
    if kind == "messages":
        return "1"
    table = alias or kind
    active = f"COALESCE(json_extract({table}.provenance_json,'$.memory_state'),'active')='active'"
    if kind == "impressions":
        return f"""({active} AND {table}.persona=impression_persona()
            AND {table}.session_id GLOB 'group_[0-9]*'
            AND COALESCE(json_extract({table}.provenance_json,'$.generation'),0)=COALESCE(
                (SELECT CAST(value AS INTEGER) FROM kv_meta WHERE key='memory_generation:'||{table}.session_id),0))"""
    return active


def supported_sql(kind):
    """A derived record is visible while its scoped original sources still match."""
    meta = f"{kind}.provenance_json"
    expected = f"json_extract({meta}, '$.source_hashes.' || ref.value)"
    return f"""({active_sql(kind)} AND NOT EXISTS (
        SELECT 1 FROM json_each({meta}, '$.source_ids') AS ref
        LEFT JOIN main.messages_detail AS orig
          ON orig.id=ref.value AND orig.session_id={kind}.session_id AND COALESCE(orig.is_thinking,0)=0
        WHERE orig.id IS NULL OR ({expected} IS NOT NULL AND {expected} <> memory_digest(orig.content))
    ))"""


def correction_epoch(db, sid):
    row = db.execute("SELECT value FROM kv_meta WHERE key=?", ("memory_correction:" + sid,)).fetchone()
    return row[0] if row else ""


def snapshot(row):
    return {key: row[key] for key in ("user_id", "info_type", "content", "provenance_json")}


def version(row):
    return digest(encode(dict(row)))


def enrichment_hash(before_hash, after_hash, sender_id, timestamp):
    """Bind one incoming-message expansion to both bodies and their original author and time."""
    return digest(encode([before_hash, after_hash, sender_id, timestamp]))


def _independent_job(db, sid, job, owners, affected):
    """Keep only batches of other members' unchanged, attributable originals."""
    if not owners or 0 in owners or job["user_id"] in owners:
        return False
    try:
        batch = json.loads(job["messages_json"])
    except (ValueError, TypeError):
        return False
    if not isinstance(batch, list) or not batch:
        return False
    for msg in batch:
        if not isinstance(msg, dict) or msg.get("role") != "user" or msg.get("is_thinking"):
            return False
        mid, author = msg.get("source_id"), msg.get("sender_id")
        if type(mid) is not int or mid in affected or type(author) is not int or author <= 0 or author in owners:
            return False
        row = db.execute(
            """SELECT sender_id,content,timestamp FROM messages_detail
               WHERE session_id=? AND id=? AND role='user' AND is_thinking=0""", (sid, mid)
        ).fetchone()
        if not row or tuple(row) != (author, msg.get("content"), msg.get("timestamp")):
            return False
    return True


def _invalidate(db, sid, *facts):
    # Summaries may contain indirect conclusions with incomplete dependency metadata.
    # Quarantine existing summaries rather than launch a background LLM rewrite.
    db.execute(
        "UPDATE summaries SET provenance_json=json_set(provenance_json,'$.memory_state','stale') WHERE session_id=?",
        (sid,),
    )
    db.execute(
        "INSERT INTO kv_meta(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        ("memory_correction:" + sid, uuid.uuid4().hex),
    )
    cutoff = db.execute("SELECT COALESCE(max(id),0) FROM messages_detail WHERE session_id=?", (sid,)).fetchone()[0]
    db.execute(
        "INSERT INTO kv_meta(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        ("memory_corrected_through:" + sid, str(cutoff)),
    )
    # The worker checks job existence again before committing an in-flight result.
    # Neither requeue old jobs nor change the backoff of independent work.
    owners = {fact["user_id"] for fact in facts}
    affected = {mid for fact in facts for mid in json.loads(fact["provenance_json"]).get("source_ids", [])}
    if affected:
        # A correction can change attribution without touching the text of the original.
        db.execute("""
            UPDATE impressions SET provenance_json=json_set(provenance_json,'$.memory_state','stale')
            WHERE session_id=? AND EXISTS (
                SELECT 1 FROM json_each(provenance_json,'$.source_ids')
                WHERE value IN (SELECT value FROM json_each(?)))
        """, (sid, encode(sorted(affected))))
    jobs = db.execute(
        "SELECT id,user_id,messages_json FROM important_info_jobs WHERE session_id=? AND dead_letter_at IS NULL", (sid,)
    )
    obsolete = [(job["id"],) for job in jobs if not _independent_job(db, sid, job, owners, affected)]
    db.executemany("DELETE FROM important_info_jobs WHERE id=?", obsolete)


def change(
    path,
    sid,
    actor,
    *,
    action,
    ref="",
    content=None,
    owner_id=None,
    assertion=None,
    reason="",
    operation_id="",
    confirmation="",
    admin=False,
    correction_source_ids=(),
):
    """One fact per preview. Execute/undo require the exact user-visible receipt."""
    if not actor:
        raise ValueError("missing_actor")
    with connect(path, operation="memory_changes.change") as db:
        db.execute("BEGIN IMMEDIATE")
        gen = generation(db, sid)
        if action == "preview":
            match = re.fullmatch(r"h:(\d+):important_info:(\d+)", ref)
            if not match or int(match[1]) != gen:
                raise ValueError("current_fact_reference_required")
            row = db.execute(
                "SELECT * FROM important_info WHERE session_id=? AND id=?", (sid, int(match[2]))
            ).fetchone()
            if not row or (not admin and str(row["user_id"]) != str(actor)):
                raise ValueError("only_own_memory_or_admin_can_change")
            before = snapshot(row)
            after = dict(before)
            meta = json.loads(after["provenance_json"])
            if content is not None:
                if not isinstance(content, str) or not 1 <= len(content.strip()) <= 1000:
                    raise ValueError("content_must_be_1_to_1000_chars")
                after["content"] = content.strip()
            if owner_id is not None:
                if type(owner_id) is not int or owner_id <= 0:
                    raise ValueError("invalid_owner")
                if not db.execute(
                    "SELECT 1 FROM messages_detail WHERE session_id=? AND sender_id=? LIMIT 1", (sid, owner_id)
                ).fetchone():
                    raise ValueError("owner_not_known_in_current_chat")
                after["user_id"] = owner_id
            if assertion is not None:
                if assertion not in {"asserted", "negated", "planned", "reported", "uncertain", "withdrawn"}:
                    raise ValueError("invalid_assertion")
                if assertion == "withdrawn":
                    meta["memory_state"] = "withdrawn"
                else:
                    meta["assertion"] = assertion
            # Attribution corrections must not silently strengthen reported claims.
            if owner_id is not None and owner_id != before["user_id"] and assertion is None:
                meta["assertion"] = "reported"
            op = uuid.uuid4().hex[:12]
            meta["manual_change"] = op
            support = []
            hashes = {}
            for mid in correction_source_ids:
                source = db.execute(
                    "SELECT content FROM messages_detail WHERE id=? AND session_id=? AND sender_id=? AND role='user'",
                    (mid, sid, actor),
                ).fetchone()
                if source:
                    support.append(mid)
                    hashes[str(mid)] = digest(source[0])
            meta.update(
                provenance="manual",
                source_ids=support,
                source_hashes=hashes,
                authors=[str(actor)],
                correction={"actor": str(actor), "reason": reason, "operation_id": op},
            )
            after["provenance_json"] = encode(meta)
            if not reason.strip() or len(reason) > 500:
                raise ValueError("correction_reason_required_max_500")
            db.execute(
                "INSERT INTO memory_changes VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    op,
                    sid,
                    gen,
                    str(actor),
                    row["id"],
                    "preview",
                    encode(before),
                    encode(after),
                    reason,
                    time.time(),
                    None,
                    correction_epoch(db, sid),
                ),
            )
            return {
                "status": "preview",
                "operation_id": op,
                "before": before,
                "after": after,
                "confirm_text": "确认记忆 " + op,
                "note": "请展示修改前后内容；用户发送 confirm_text 后执行。原消息不变，旧摘要暂停使用。",
            }
        if action not in {"apply", "undo"}:
            raise ValueError("invalid_change_action")
        op = db.execute(
            "SELECT * FROM memory_changes WHERE id=? AND session_id=? AND generation=?", (operation_id, sid, gen)
        ).fetchone()
        if not op or (not admin and op["actor"] != str(actor)):
            raise ValueError("operation_not_available")
        expected_text = ("确认记忆 " if action == "apply" else "撤销记忆 ") + operation_id
        if confirmation.strip() != expected_text:
            raise ValueError("user_must_send: " + expected_text)
        target_status = "applied" if action == "apply" else "undone"
        if op["status"] == target_status:
            return {"status": target_status, "operation_id": operation_id, "already_done": True}
        if op["status"] != ("preview" if action == "apply" else "applied"):
            raise ValueError("operation_state_conflict")
        if action == "apply" and (time.time() - op["created_at"] > 1800 or op["epoch"] != correction_epoch(db, sid)):
            raise ValueError("preview_expired_recreate")
        row = db.execute("SELECT * FROM important_info WHERE session_id=? AND id=?", (sid, op["fact_id"])).fetchone()
        expected = json.loads(op["before_json"] if action == "apply" else op["after_json"])
        replacement = json.loads(op["after_json"] if action == "apply" else op["before_json"])
        if not row or snapshot(row) != expected:
            raise ValueError("memory_changed_since_preview_or_edit")
        db.execute(
            "UPDATE important_info SET user_id=?,info_type=?,content=?,provenance_json=? WHERE id=? AND session_id=?",
            (*[replacement[k] for k in ("user_id", "info_type", "content", "provenance_json")], op["fact_id"], sid),
        )
        db.execute(
            "UPDATE memory_changes SET status=?,changed_at=? WHERE id=?", (target_status, time.time(), operation_id)
        )
        _invalidate(db, sid, expected, replacement)
        return {
            "status": target_status,
            "operation_id": operation_id,
            "memory": replacement,
            "undo_text": "撤销记忆 " + operation_id,
        }


def inspect(path, sid, *, owner_id=None, run_id=None):
    with connect(path) as db:
        gen = generation(db, sid)
        if run_id:
            row = db.execute(
                "SELECT state_json FROM agent_runs WHERE id=? AND session_id=? AND generation=?", (run_id, sid, gen)
            ).fetchone()
            if not row:
                raise ValueError("answer_record_unavailable")
            state = json.loads(row[0])

            def visible(ref):
                if not ref.startswith(f"h:{gen}:impressions:"):
                    return True
                return db.execute(
                    f"SELECT 1 FROM impressions WHERE session_id=? AND id=? AND {supported_sql('impressions')}",
                    (sid, ref.rpartition(":")[2]),
                ).fetchone() is not None

            # A turn can have no research sources and still have a delivery record.
            requests = db.execute(
                """SELECT id,sender_id,timestamp,interaction_json FROM messages_detail
                   WHERE session_id=? AND role='user' AND COALESCE(is_thinking,0)=0
                   AND id IN (SELECT value FROM json_each(?)) AND interaction_json IS NOT NULL
                   ORDER BY id DESC LIMIT 8""",
                (sid, encode(state.get("request_source_ids", []))),
            )
            return {
                "status": "ok",
                "request_interactions": [
                    {"source_id": f"h:{gen}:messages:{r['id']}", "sender_id": r["sender_id"],
                     "timestamp": r["timestamp"], "interaction": json.loads(r["interaction_json"])}
                    for r in requests
                ],
                "injected_memories": [item for item in state.get("injected_memories", [])
                                      if visible(item.get("id", ""))],
                "retrieved_evidence": [
                    {
                        "id": key,
                        "excerpt": value.get("excerpt", "")[:500],
                        "source_ids": value.get("source_ids", [])[:20],
                        "read_state": value.get("read_state"),
                    }
                    for key, value in list(state.get("evidence", {}).items())[:10]
                    if visible(key)
                ],
                "cited_evidence_ids": [key for key in (state.get("final_answer") or {}).get("evidence_ids", [])
                                       if visible(key)],
                "note": "注入、检索与明确引用是不同记录；不能把进入上下文解释为确定的因果。检索依据最多展示10条短摘录，完整内容用 read_history。",
            }
        if owner_id is None:
            raise ValueError("owner_id_or_run_id_required")
        rows = db.execute(
            "SELECT * FROM important_info WHERE session_id=? AND user_id=? ORDER BY id DESC LIMIT 30", (sid, owner_id)
        ).fetchall()
        return {
            "status": "ok",
            "memories": [
                {
                    "ref": f"h:{gen}:important_info:{r['id']}",
                    "user_id": r["user_id"],
                    "content": r["content"][:200],
                    "created_at": r["created_at"],
                    "provenance": {
                        key: value
                        for key, value in json.loads(r["provenance_json"]).items()
                        if key in {"assertion", "source_ids", "memory_state", "correction", "supersedes"}
                    },
                }
                for r in rows
            ],
            "note": "仅最近30条，正文最多200字；历史或撤回记录不是当前事实。更多记录用 query_history，原文用 read_history。",
            "changes": [
                dict(r)
                for r in db.execute(
                    "SELECT id,fact_id,status,reason,created_at,changed_at FROM memory_changes WHERE session_id=? AND generation=? AND fact_id IN (SELECT id FROM important_info WHERE session_id=? AND user_id=?) ORDER BY created_at DESC LIMIT 20",
                    (sid, gen, sid, owner_id),
                )
            ],
        }
