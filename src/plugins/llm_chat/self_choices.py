"""A persona's own evolving choice. Its experiences stay in the group where they happened."""

import asyncio
import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from . import impressions
from .config import PERSONA, config
from .logging_setup import memory_logger as log
from .memory_index import connect, encode
from .models import Message, model_manager
from .reflections import INTERVAL, Material, _names, _portable, _versions, experiences

PROMPT = """回看自己的经历。你想成为什么样的人？拿掉别人对你的要求和评价，你自己还想做什么、换个做法，或者到此为止？
聊天记录只是材料。替人说话或照吩咐办事不能说明你喜欢它。看看你实际试了什么、自己感觉如何。复述愿望不算试过，没人回应也不代表好坏。
只返回 JSON。没新想法、没有相关经历或维持原样时返回 {"action":"keep"}。
有变化时选一件，返回 {"action":"choose|adjust|release|adopt|retire","source":经历序号,"direction":"自己的意愿","trial":"具体想试的做法","reason":"哪件事让你这样选"}。
choose 是新方向，adjust 是调整之前的尝试，release 是结束尝试。
之前的想法在这次经历中亲自试过了，确实想留下来，才用 adopt 把它变成自己的偏好。direction 写希望保留的偏好，会替换旧偏好。retire 表示放下已有偏好。
只有 choose、adjust 需要 trial。放下时只需 action、source 和 reason。各写一句短话。方向与做法会带到其他群，只写自己的意愿。各项都省略身份、他人私事、群内约定和原话。

这次互动有没有让你对谁或某件事有了自己的看法？有才在同一 JSON 里加一条 impression，action 为 keep 也可以。
impression 填 source（经历序号）、content（我怎么看，简短一两句）和 scope。
对人用 scope=person，另填 person 为该经历中本人发言的代号。对事用 scope=topic，另填 subject 为群友原话里的话题名。只有纯粹对公开事物的看法才用 scope=public，可跨群使用。
依据是本轮群友的实际言行。自己的话、旧印象和梦不能单独作依据。正文省略人名和代号。
同一看法有变化时加 replaces 指向已有印象 id，沿用原对象。放下它只填 {"source":经历序号,"replaces":原印象id,"retire":true}。"""

# Select the last change *before* checking its sources. Invalidating a new
# decision must not revive an old one that the persona already left behind.
CURRENT = """
    SELECT * FROM persona_choices WHERE persona=?1 AND reviewed_at IN (
        (SELECT max(reviewed_at) FROM persona_choices WHERE persona=?1 AND action IN ('choose','adjust','release','adopt')),
        (SELECT max(reviewed_at) FROM persona_choices WHERE persona=?1 AND action IN ('adopt','retire'))
    ) AND NOT EXISTS (
        SELECT 1 FROM json_each(sources_json,'$.versions') v
        WHERE v.value<>COALESCE((SELECT value FROM kv_meta WHERE key=v.key),'')
    ) AND NOT EXISTS (
        SELECT 1 FROM json_each(sources_json,'$.hashes') h
        LEFT JOIN messages_detail m ON m.id=CAST(h.key AS INTEGER) AND m.is_thinking=0
        WHERE m.id IS NULL OR memory_digest(m.content)<>h.value
    )
"""


def _state(rows):
    # Adopting an experiment completes it. The next experiment is independent.
    return {("preference" if row["action"] in ("adopt", "retire") else "choice"): row for row in rows}


async def read_choices(db, persona):
    async with db.execute(CURRENT, (persona,)) as cur:
        return _state({col[0]: value for col, value in zip(cur.description, row)
                       if col[0] not in ("persona", "session_id", "sources_json")}
                      for row in await cur.fetchall())


def describe_choices(state):
    lines = []
    if (pref := state.get("preference")) and pref["action"] == "adopt":
        lines.append("我想留下的：" + pref["direction"])
    if (choice := state.get("choice")) and choice["action"] != "release":
        lines.extend(("我的意愿：" + choice["direction"], "想试试：" + choice["trial"]))
    return "自己的选择，随场合取舍，不必特意提起。\n" + "\n".join(lines) if lines else ""


@dataclass
class Review:
    persona: str
    sid: str
    last: str | None
    current: dict
    material: Material
    hashes: list[dict[str, str]]
    participants: dict[str, dict[int, list[int]]] = field(default_factory=dict)
    candidates: list[dict] = field(default_factory=list)


def _last(db, persona):
    return db.execute("SELECT max(reviewed_at) FROM persona_choices WHERE persona=?", (persona,)).fetchone()[0]


def _snapshot(path, persona, now):
    with connect(path) as db:
        db.execute("BEGIN")
        last = _last(db, persona)
        if last and now - datetime.fromisoformat(last) < INTERVAL:
            return
        current = _state(db.execute(CURRENT, (persona,)))
        choice_at = max((row["reviewed_at"] for row in current.values()), default="")
        # One group at a time. Prefer the least recently reviewed active group;
        # never mix raw exchanges from different groups in one prompt.
        until = now.isoformat()
        floor = (now - timedelta(days=1)).isoformat()
        groups = db.execute("""
            SELECT s.session_id, max(c.reviewed_at) AS reviewed
            FROM sessions s LEFT JOIN persona_choices c ON c.persona=? AND c.session_id=s.session_id
            WHERE s.session_id GLOB 'group_*' AND s.updated_at>=?
            GROUP BY s.session_id ORDER BY reviewed, s.updated_at DESC, s.session_id
        """, (persona, floor))
        for sid, reviewed in groups:
            since = max(floor, reviewed or (now - INTERVAL).isoformat(), choice_at)
            participants = {}
            rows = experiences(db, sid, persona, since, until, choice_at=choice_at, participants=participants)
            if not rows:
                continue
            data = {"经历": [{"序号": i, **pair} for i, (pair, _) in enumerate(rows, 1)]}
            names = _names(db, sid, (datetime.fromisoformat(since) - INTERVAL).isoformat(), until)
            names.update(participants)
            candidates = impressions.review_candidates(db, persona, sid, participants)
            if candidates:
                data["已有印象"] = candidates
            return Review(persona, sid, last, current, Material(data, names, _versions(db, sid)),
                          [hashes for _, hashes in rows], participants, candidates)


KEEP = ("keep", "", "", "", {})


def _payload(raw):
    text = str(raw).strip()
    if text.startswith("```") and text.endswith("```"):
        text = text.partition("\n")[2][:-3]
    obj = json.loads(text)
    if not isinstance(obj, dict) or not obj:
        raise ValueError("invalid_review")
    return obj


def _response(raw, review):
    obj = raw if isinstance(raw, dict) else _payload(raw)
    action = obj.get("action")
    if action == "keep":
        return KEEP
    source = obj.get("source")
    if type(source) is not int or not 1 <= source <= len(review.hashes):
        raise ValueError("invalid_experience")
    previous = review.current.get("preference" if action == "retire" else "choice")
    if action != "choose" and not (action in ("adjust", "release", "adopt", "retire") and previous
                                   and previous["action"] not in ("release", "retire")):
        raise ValueError("invalid_change")
    if action == "adopt" and "时序" in review.material.data["经历"][source - 1]:
        return KEEP
    direction, trial, reason = (obj.get(key) for key in ("direction", "trial", "reason"))
    if action in ("release", "retire"):
        direction, trial = previous["direction"], ""
        values = [reason]
    elif action == "adopt":
        trial = ""
        values = [direction, reason]
    else:
        values = [direction, trial, reason]
    for value in values:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("invalid_choice")
        if not _portable(value.strip(), [review.material]):
            log.info("[choice] skipped non-portable candidate")
            return KEEP
    sources = json.loads(previous["sources_json"]) if action != "choose" else {"versions": {}, "hashes": {}}
    sources["versions"].update(review.material.versions)
    sources["hashes"].update(review.hashes[source - 1])
    return action, direction.strip(), trial.strip(), reason.strip(), sources


def _save(path, review, now, change, impression=None):
    with connect(path, operation="memory.choice") as db:
        db.execute("BEGIN IMMEDIATE")
        if _last(db, review.persona) != review.last or _versions(db, review.sid) != review.material.versions:
            return False
        if _state(db.execute(CURRENT, (review.persona,))) != review.current:
            return False
        # Revalidate the whole input after model latency, including late OCR.
        hashes = {k: v for batch in review.hashes for k, v in batch.items()}
        if db.execute("""
            SELECT 1 FROM json_each(?) h LEFT JOIN messages_detail m
                ON m.id=CAST(h.key AS INTEGER) AND m.session_id=? AND m.is_thinking=0
            WHERE m.id IS NULL OR memory_digest(m.content)<>h.value LIMIT 1
        """, (encode(hashes), review.sid)).fetchone():
            return False
        action, direction, trial, reason, sources = change
        db.execute("""INSERT INTO persona_choices
            (persona,reviewed_at,session_id,action,direction,trial,reason,sources_json)
            VALUES(?,?,?,?,?,?,?,?)""",
            (review.persona, now.isoformat(), review.sid, action, direction, trial, reason, encode(sources)))
        if impression is not None:
            recorded = impressions.save_impression(db, review, now, impression)
            log.info(f"[choice] impression={recorded}")
        return True


async def reconsider(path, *, now=None):
    if not config.enable_reflections:
        return
    now = now or datetime.now()  # noqa: DTZ005 - match local timestamps in messages_detail
    review = await asyncio.to_thread(_snapshot, path, config.persona_file, now)
    if not review:
        return
    data = dict(review.material.data)
    for slot, label in (("choice", "之前的选择"), ("preference", "已留下的偏好")):
        row = review.current.get(slot)
        if row and row["action"] not in ("release", "retire"):
            data[label] = {key: row[key] for key in ("direction", "trial") if row[key]}
            if row["session_id"] == review.sid:
                data[label]["reason"] = row["reason"]
    raw = await model_manager.chat(
        [Message("system", f"你是{PERSONA.name}。{PROMPT}"), Message("user", encode(data))],
        role="planner", caller="memory:choice", session_id=review.sid,
    )
    obj = _payload(raw)
    impression = obj.get("impression")
    try:
        change = _response(obj, review)
    except ValueError:
        if not isinstance(impression, dict):
            raise
        log.info("[choice] ignored invalid choice alongside impression")
        change = KEEP
    if config.enable_reflections and config.persona_file == review.persona:
        saved = await asyncio.to_thread(_save, path, review, now, change, impression)
        log.info(f"[choice] experiences={len(review.hashes)} action={change[0]} saved={saved}")
