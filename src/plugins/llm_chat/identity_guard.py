"""Verify a group-person answer against independently reread message evidence.

The answering model's draft and old extracted memories cannot establish an
identity. A separate, tool-free pass selects an account and cited relationship;
the visible name is then rendered from the scoped canonical account lookup.
"""

from __future__ import annotations

import asyncio
import json
import re

from .memory_index import connect
from .retrieval import HistorySearch

UNCERTAIN = "现有原话尚未证实称呼和账号的对应关系"
MESSAGE_REF = re.compile(r"h:\d+:messages:\d+")


def _accounts(path, sid, items):
    names = set()
    for item in items:
        names.update(re.findall(r"^被回复者[：:]([^\n]+)", item["content"], re.MULTILINE))
    with connect(path) as db:
        by_name = {}
        ids = set()
        for name in names:
            found = db.execute(
                "SELECT DISTINCT sender_id FROM messages_detail WHERE session_id=? AND name=? "
                "AND role='user' AND sender_id IS NOT NULL LIMIT 3",
                (sid, name.strip()),
            ).fetchall()
            by_name[name] = [str(r[0]) for r in found]
            ids.update(by_name[name])
        for item in items:
            if item.get("sender_id"):
                ids.add(str(item["sender_id"]))
            ids.update(re.findall(r"(?:QQ[：:]\s*|@)(\d{5,15})", item["content"]))
        accounts = {}
        for uid in ids:
            row = db.execute(
                "SELECT name FROM messages_detail WHERE session_id=? AND sender_id=? "
                "AND role='user' AND name IS NOT NULL AND name<>'' ORDER BY id DESC LIMIT 1",
                (sid, int(uid)),
            ).fetchone()
            if row:
                accounts[uid] = row[0]
    return accounts, by_name


def review_sources(evidence, draft):
    # Explicitly cited sources and reread originals take precedence over broad
    # recall hits. Resolve every reference against the current run before use.
    originals = (item for item in reversed(evidence.values()) if item.get("read_state") == "original")
    leads = sorted(
        (item for item in evidence.values() if item.get("read_state") != "original"),
        key=lambda item: ("QQ:" in item.get("excerpt", ""), "[引用回复]" in item.get("excerpt", "")),
        reverse=True,
    )
    available = dict.fromkeys(
        ref for item in (*originals, *leads) for ref in item.get("source_ids", [])
        if isinstance(ref, str) and MESSAGE_REF.fullmatch(ref)
    )
    cited = (ref for ref in MESSAGE_REF.findall(draft) if ref in available)
    return tuple(dict.fromkeys((*cited, *available)))[:12]


async def verify_identity(run, draft, backend, client, kwargs, *, refs=None):
    from .model_types import OUTPUT_SCHEMA_EXTRA_KEY, _extract_openai_usage

    run.identity_verdict = {"status": "insufficient"}
    if not run.memory_path or run.remaining() < 4:
        return UNCERTAIN, {}
    if refs is None:
        refs = review_sources(run.evidence, draft)
    if not refs:
        return UNCERTAIN, {}
    read = await HistorySearch(run.memory_path).read(run.session_id, ids=list(refs), limit=12)
    if read.get("status") != "ok":
        return UNCERTAIN, {}
    originals = [i for i in read.get("items", []) if i.get("kind") == "messages" and i.get("role") == "user"]
    accounts, by_name = await asyncio.to_thread(_accounts, run.memory_path, run.session_id, originals)
    evidence, addressed, speakers = [], {}, {}
    for item in originals:
        text = item["content"]
        related = set(re.findall(r"(?:QQ[：:]\s*|@)(\d{5,15})", text))
        for name in re.findall(r"^被回复者[：:]([^\n]+)", text, re.MULTILINE):
            # An ambiguous display name is not an account mapping.
            matched = by_name.get(name, [])
            if len(matched) == 1:
                related.update(matched)
        related &= accounts.keys()
        sender = str(item.get("sender_id") or "")
        speakers[item["id"]] = {sender} if sender in accounts else set()
        addressed[item["id"]] = related
        candidates = related | speakers[item["id"]]
        if not candidates:
            continue
        visible = text if len(text) <= 1800 else text[:900] + "\n[中段省略]\n" + text[-900:]
        evidence.append(
            {
                "id": item["id"],
                "sender_id": item.get("sender_id"),
                "name": item.get("name"),
                "content": visible,
                "possible_related_accounts": sorted(candidates),
            }
        )
    if not evidence:
        return UNCERTAIN, {}
    prompt = (
        "你是群内身份核验器，只依据提供的原消息核验问题，旧回答只是待检验假设。"
        "不要使用外部常识、旧摘要或提取记忆。提到某人不等于自己就是某人；"
        "incoming user 也可能是其他机器人。possible_related_accounts 只是出现过关系的候选，不是身份结论。"
        "recent_questions 用于理解本轮指代，身份依据只能来自 evidence。"
        "核对称呼指向的@账号、被回复者或本人对被称呼的回应，排除否定、转述、玩笑与歧义。"
        '证据足够时只输出JSON：{"person_id":"账号","evidence_ids":["原消息ID"],'
        '"relation":"direct_address或reply_address或self_identification","show_account":false}。'
        '用户要核对具体账号时 show_account=true。用户问依据或要原话时，另填 evidence_quote：'
        '{"id":"已选的原消息ID","text":"原文中直接体现对应关系的短句"}。'
        '证据不足或冲突无法消解输出{"person_id":null,"evidence_ids":[]}。不要生成用户可见答案。'
    )
    request = {k: v for k, v in kwargs.items() if k not in {
        "tools", "tool_choice", "messages", "response_format", "output_config", OUTPUT_SCHEMA_EXTRA_KEY,
    }}
    if extra := request.get("extra_body"):
        extra = {key: value for key, value in extra.items()
                 if key not in {"output_config", OUTPUT_SCHEMA_EXTRA_KEY}}
        if extra:
            request["extra_body"] = extra
        else:
            request.pop("extra_body")
    limit_key = "max_completion_tokens" if "max_completion_tokens" in request else "max_tokens"
    request[limit_key] = 500
    request["messages"] = [
        {"role": "system", "content": prompt},
        {
            "role": "user",
            "content": json.dumps(
                {
                    "question": run.user_question,
                    "recent_questions": run.context_questions,
                    "unverified_draft": draft[:500],
                    "accounts": accounts,
                    "evidence": evidence,
                },
                ensure_ascii=False,
            ),
        },
    ]
    response = await run.step(backend, client, request)
    usage = _extract_openai_usage(response)
    try:
        content = response.choices[0].message.content or ""
        content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip())
        verdict = json.loads(content)
        uid = str(verdict.get("person_id") or "")
        cited = verdict.get("evidence_ids")
        relation = verdict.get("relation")
        allowed = speakers if relation == "self_identification" else addressed
        if (
            uid not in accounts
            or not isinstance(cited, list)
            or not cited
            or any(not isinstance(ref, str) or uid not in allowed.get(ref, set()) for ref in cited)
            or relation not in {"direct_address", "reply_address", "self_identification"}
        ):
            return UNCERTAIN, usage
    except (ValueError, TypeError, AttributeError, IndexError):
        return UNCERTAIN, usage
    await run.validate_scope()
    run.evidence.update((item["id"], item) for item in originals if item["id"] in cited)
    run.identity_verdict = {
        "status": "verified",
        "person_id": uid,
        "evidence_ids": cited,
        "relation": verdict["relation"],
        "model": backend.model_name,
    }
    result = {**run.identity_verdict, "name": accounts[uid], "show_account": verdict.get("show_account") is True}
    quote = verdict.get("evidence_quote")
    if isinstance(quote, dict) and quote.get("id") in cited:
        original = run.evidence[quote["id"]]["content"]
        excerpt = quote.get("text")
        if isinstance(excerpt, str) and 0 < len(excerpt.strip()) <= 240 and excerpt in original:
            result["quote"] = excerpt.strip()
    return json.dumps(result, ensure_ascii=False), usage
