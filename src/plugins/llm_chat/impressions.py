"""Lys's subjective views, with local evidence. Never promote them to user facts."""

import json
import re
import sqlite3

from .config import config
from .digest_repository import authored_text
from .memory_changes import supported_sql, version
from .memory_index import encode, generation


def current_persona():
    if not config.enable_reflections:
        return None
    from .agent_runner import current_run
    run = current_run.get()
    if getattr(getattr(run, "reply_policy", None), "scene", None) != "jrrp":
        return config.persona_file
    return None


async def install_impressions(db):
    await db.create_function("impression_persona", 0, current_persona)
    await db.execute("""
        CREATE TABLE IF NOT EXISTS impressions (
            id INTEGER PRIMARY KEY AUTOINCREMENT, persona TEXT NOT NULL,
            session_id TEXT NOT NULL, scope TEXT NOT NULL CHECK(scope IN ('person','topic','public')),
            subject_id INTEGER, subject TEXT NOT NULL, content TEXT NOT NULL,
            created_at TEXT NOT NULL, supersedes INTEGER, provenance_json TEXT NOT NULL,
            CHECK ((scope='person')=(subject_id IS NOT NULL))
        )
    """)
    await db.execute("CREATE INDEX IF NOT EXISTS idx_impressions_scope ON impressions(persona,session_id,subject_id,id)")
    await db.execute("CREATE INDEX IF NOT EXISTS idx_impressions_topic ON impressions(persona,scope,subject,id)")


def _authors(db, sid, participants):
    """Only the original author of an attributed message can own its anonymous handle."""
    ids = {mid for by_source in participants.values() for group in by_source.values() for mid in group}
    rows = db.execute("""
        SELECT id, sender_id, name, content FROM messages_detail
        WHERE session_id=? AND role='user' AND sender_id>0 AND is_thinking=0
          AND id IN (SELECT value FROM json_each(?)) ORDER BY id
    """, (sid, encode(sorted(ids))))
    return {row["id"]: row for row in rows}


def _mentioned(subject, messages):
    from .reflections import _normalized
    return any(_normalized(subject) in _normalized(authored_text(row["content"])) for row in messages)


def _public_title(db, sid, ids, subject):
    """An independent public search result must name the subject in this exchange."""
    from .reflections import _normalized
    titles = db.execute("""
        SELECT json_extract(src.value,'$.title') FROM messages_detail AS m
        JOIN agent_runs AS r ON r.id=json_extract(m.interaction_json,'$.decision.run_id')
          AND r.session_id=m.session_id AND r.status='complete'
        JOIN json_each(r.state_json,'$.sources') AS src
        WHERE m.session_id=? AND m.id IN (SELECT value FROM json_each(?))
          AND json_extract(src.value,'$.kind')='web'
          AND NOT coalesce(json_extract(src.value,'$.input_url'),0)
    """, (sid, encode(ids)))
    return any(_normalized(subject) in _normalized(title) for (title,) in titles if title)


def _view(row):
    return row["content"].removeprefix(row["subject"] + "：")


def review_candidates(db, persona, sid, participants):
    """Only this group's prior views are editable. Keep names and IDs out of the prompt."""
    if not participants or persona != current_persona():
        return []
    authors = _authors(db, sid, participants)
    people = {authors[mid]["sender_id"]: handle for handle, sources in participants.items()
              for ids in sources.values() for mid in ids if mid in authors}
    rows = db.execute(f"""
        SELECT * FROM impressions WHERE session_id=? AND {supported_sql("impressions")}
          AND (subject_id IS NULL OR subject_id IN (SELECT value FROM json_each(?)))
        ORDER BY subject_id IS NULL, id DESC
    """, (sid, encode(list(people))))
    result = []
    for row in rows:
        if row["subject_id"] is None and not _mentioned(row["subject"], authors.values()):
            continue
        target = {"person": people[row["subject_id"]]} if row["subject_id"] else {"subject": row["subject"]}
        result.append({"id": row["id"], "scope": row["scope"], "content": _view(row), **target})
        if len(result) == 8:
            break
    return result


def _text(value, limit):
    if not isinstance(value, str) or not 0 < len(value.strip()) <= limit:
        return ""
    if re.search(r"(?<![a-zA-Z])P[0-9]+|@|://|\d{5,}|\[cq:|[<>]", value, re.IGNORECASE):
        return ""
    return " ".join(value.split())


def save_impression(db, review, now, proposal):
    """Apply one optional proposal inside the existing, revalidated review transaction."""
    from .reflections import _normalized, _portable

    if not isinstance(proposal, dict) or review.persona != current_persona():
        return False
    source = proposal.get("source")
    if type(source) is not int or not 1 <= source <= len(review.hashes):
        return False
    previous = proposal.get("replaces")
    retire = proposal.get("retire", False)
    if type(retire) is not bool or (retire and previous is None):
        return False
    prior = None
    if previous is not None:
        if type(previous) is not int or not any(c["id"] == previous for c in review.candidates):
            return False
        prior = db.execute(f"SELECT * FROM impressions WHERE id=? AND session_id=? AND {supported_sql('impressions')}",
                           (previous, review.sid)).fetchone()
        if not prior:
            return False

    scope = proposal.get("scope", prior["scope"] if prior else None)
    if scope not in ("person", "topic", "public") or (prior and scope != prior["scope"]):
        return False
    hashes = review.hashes[source - 1]
    authors = _authors(db, review.sid, review.participants)
    participants = {key: [mid for mid in sources.get(source, []) if str(mid) in hashes and mid in authors]
                    for key, sources in review.participants.items()}
    if not any(participants.values()):
        return False
    uid = None
    if scope == "person":
        person = proposal.get("person")
        if retire and person is None:
            person = next(c["person"] for c in review.candidates if c["id"] == previous)
        ids = participants.get(person) if isinstance(person, str) else None
        if not ids or len({authors[mid]["sender_id"] for mid in ids}) != 1:
            return False
        author = authors[ids[-1]]
        uid, name = author["sender_id"], author["name"]
        if prior and prior["subject_id"] != uid:
            return False
        subject = " ".join((name or "群友").split())
        # In a merged request only this member's words and Lys's reply support their impression.
        owned = {r[0] for r in db.execute("""
            SELECT id FROM messages_detail WHERE session_id=? AND role='assistant' AND self_persona=?
              AND id IN (SELECT CAST(key AS INTEGER) FROM json_each(?))
        """, (review.sid, review.persona, encode(hashes)))}
        hashes = {key: value for key, value in hashes.items() if int(key) in owned or int(key) in ids}
    else:
        subject = _text(proposal.get("subject", prior["subject"] if prior else None), 60)
        if not subject or proposal.get("person") or (prior and _normalized(subject) != _normalized(prior["subject"])):
            return False
        ids = [mid for batch in participants.values() for mid in batch]
        if not _mentioned(subject, (authors[mid] for mid in ids)):
            return False

    if not retire:
        view = _text(proposal.get("content"), 180)
        if not view or (prior and _normalized(view) == _normalized(_view(prior))):
            return False
        if any(_normalized(name) in _normalized(view) for name in review.material.names if name.strip()):
            return False
        if scope == "public":
            # Only a topic explicitly present in the experience may travel. No origin or identifiers
            # accompany it. Apply the same portability checks as for shared personal choices.
            if len(subject) < 2 or not _portable(subject + "：" + view, [review.material]):
                return False
            if not _public_title(db, review.sid, ids, subject):
                scope = "topic"
        elif scope == "topic" and any(_normalized(n) in _normalized(subject) for n in review.material.names if n.strip()):
            return False
        content = subject + "：" + view
        if db.execute(f"""SELECT 1 FROM impressions
            WHERE session_id=? AND subject_id IS ? AND content=? AND {supported_sql("impressions")} LIMIT 1""",
                      (review.sid, uid, content)).fetchone():
            return False

    stamp = now.isoformat()
    if prior:
        meta = json.loads(prior["provenance_json"])
        meta.update(memory_state="retired" if retire else "superseded", changed_at=stamp)
        db.execute("UPDATE impressions SET provenance_json=? WHERE id=?", (encode(meta), previous))
        if retire:
            return True
    meta = {"source_ids": sorted(map(int, hashes)), "source_hashes": hashes,
            "event_start": stamp, "event_end": stamp, "generation": generation(db, review.sid),
            "provenance": "persona_impression", "assertion": "subjective", "memory_state": "active"}
    db.execute("""
        INSERT INTO impressions(persona,session_id,scope,subject_id,subject,content,created_at,supersedes,provenance_json)
        VALUES(?,?,?,?,?,?,?,?,?)
    """, (review.persona, review.sid, scope, uid, subject, content, stamp, previous, encode(meta)))
    return True


def involved_people(targets, requester=None):
    """Only people in this turn. Recent addressing candidates belong to other conversations too."""
    ids = []
    for target in targets:
        if target.origin == "current":
            ids.extend((*target.mentioned_user_ids, target.quoted_user_id, target.user_id))
    return tuple(dict.fromkeys(i for i in (*ids, requester) if type(i) is int and i > 0))


async def relevant(db, sid, query, people, runner):
    """Short, targeted context only. Cross-group topics have no handles into another session."""
    if not current_persona() or not sid.startswith("group_") or not (people or query):
        return ""
    # The corpus grows by at most one row per review. Use exact author IDs and topic
    # names here, leaving broader lexical and semantic matching to recall_history.
    async with db.execute(f"""
        SELECT * FROM impressions
        WHERE (session_id=? OR scope='public') AND (
            subject_id IN (SELECT value FROM json_each(?))
            OR (subject_id IS NULL AND instr(lower(?), lower(subject))>0)
        ) AND {supported_sql("impressions")}
        ORDER BY subject_id IS NULL DESC, session_id=? DESC, id DESC LIMIT 8
    """, (sid, encode(people), query, sid)) as cursor:
        cursor.row_factory = sqlite3.Row
        rows = await cursor.fetchall()
    lines = []
    seen = set()
    for row in rows:
        key = row["subject_id"] or row["subject"].casefold()
        if key in seen:
            continue
        seen.add(key)
        if row["session_id"] != sid:
            lines.append(row["content"])
            if runner is not None:
                runner.shared_impressions[row["id"]] = version(row)
        else:
            meta = json.loads(row["provenance_json"])
            gen = meta.get("generation", 0)
            ref = f"h:{gen}:impressions:{row['id']}"
            label = row["subject"] + (f"（QQ {row['subject_id']}）" if row["subject_id"] else "")
            lines.append(f"{label}：{_view(row)} [{ref}]")
            if runner is not None:
                runner.injected_memories.append({
                    "id": ref, "kind": "impressions", "version": version(row),
                    "content": row["content"], "source_ids": meta["source_ids"],
                    "supporting_source_ids": [f"h:{gen}:messages:{i}" for i in meta["source_ids"]],
                    "assertion": "subjective", "stage": "injected",
                })
        if len(lines) == 2:
            break
    return "我的印象（主观看法，按这次的情况取舍）\n" + "\n".join(lines) if lines else ""
