"""Small cross-turn research index. Revalidate evidence when a turn is opened."""
from __future__ import annotations

import asyncio
import json
import time
from itertools import zip_longest

from src.redaction import redact_fields

from .config import config
from .memory_index import connect, generation
from .research_context import compact_answer, knowledge_excerpt
from .retrieval import HistorySearch, read_cursor


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _targets(run):
    """A native quote takes priority over a planner-selected reply thread."""
    addressing = getattr(run.reply_policy, "addressing", None)
    quoted = tuple(dict.fromkeys(
        str(row.quoted_message_id) for row in addressing.candidates
        if row.origin == "current" and row.quoted_message_id is not None
    )) if addressing else ()
    if quoted:
        return quoted, "quoted_by_current_request"
    anchor = getattr(run.reply_policy, "followup_anchor", None)
    if anchor is not None and run.session_id.startswith("group_"):
        from .followups import windows
        group = run.session_id.removeprefix("group_")
        window = windows.get(int(group), {}).get(anchor) if group.isdecimal() else None
        if window and window.expires > time.monotonic():
            return tuple(map(str, window.message_ids)), "followup"
    return (), None


def _rows(run, cutoff, target_ids=(), run_id=None):
    from .memory_changes import correction_epoch
    with connect(run.memory_path) as db:
        db.execute("BEGIN")
        epoch = correction_epoch(db, run.session_id)
        if generation(db, run.session_id) != run.memory_generation or epoch != run.memory_correction_epoch:
            return []
        query = (
            "SELECT id,state_json,updated_at,status FROM agent_runs WHERE session_id=? AND generation=? "
            "AND status IN ('complete','interrupted') AND updated_at>? "
            "AND COALESCE(json_extract(state_json,'$.memory_correction_epoch'),'')=?"
        )
        scope = (run.session_id, run.memory_generation, cutoff, epoch)
        if run_id is not None:
            return db.execute(query + " AND id=?", (*scope, run_id)).fetchall()
        # A quoted reply may be outside the recent window.
        targets = []
        if target_ids:
            placeholders = ",".join("?" for _ in target_ids)
            targets = db.execute(
                query + f""" AND EXISTS (
                    SELECT 1 FROM json_each(agent_runs.state_json,'$.actions') AS action
                    WHERE action.type='object' AND json_extract(action.value,'$.status')='sent'
                    AND CAST(json_extract(action.value,'$.receipt.message_id') AS TEXT) IN ({placeholders})
                ) ORDER BY updated_at DESC LIMIT ?""",
                (*scope, *target_ids, len(target_ids)),
            ).fetchall()
        recent = db.execute(query + " ORDER BY updated_at DESC LIMIT 50", scope).fetchall()
        return [(row, True) for row in targets] + [(row, False) for row in recent]


def _platform(item):
    origin = item.get("provenance")
    return origin if origin in {"zhihu", "xhs"} else "web"


def _fresh_links(ref, item, available, cutoff):
    # Both old URL-keyed answers and per-call answers depend on all their URLs.
    refs = item.get("source_ids", [ref]) if item.get("read_state") == "native_search" else [ref]
    return refs if all(available.get(key, {}).get("created_at", 0) >= cutoff for key in refs) else []


def _interleave(groups):
    """Give each platform a turn before a long list from one fills the budget."""
    return [value for row in zip_longest(*groups.values()) for value in row if value is not None]


def _index(rid, state, updated, cutoff):
    """Do not turn passively inherited sources into a new piece of research."""
    note = {"run_id": rid, "at": time.strftime("%H:%M", time.localtime(updated))}
    question = state.get("user_question", "")
    if question:
        note["question"] = question[:120]
    elif plan := state.get("planning_result"):
        note["topic"] = plan[:100]
    # A topic is enough to find a prior investigation, without injecting the
    # answer, copying citations or extending their lifetime on every turn.
    available = state.get("sources") or {}
    kinds, queries = [], {}
    for ref, item in (state.get("evidence") or {}).items():
        if "context_origin_at" in item:
            continue
        if not ref.startswith("w:"):
            kinds.append(item.get("kind") or ref.partition(":")[0])
            continue
        if not _fresh_links(ref, item, available, cutoff):
            continue
        platform = _platform(item)
        kinds.append(platform)
        # Native answers store the query on the summary, community records on the URL.
        source = item if platform == "web" else available[ref]
        query = (source.get("query") or "").strip()[:80]
        if not query or query in note.get("question", ""):
            continue
        label = query if platform == "web" else f"{platform}:{query}"
        group = queries.setdefault(platform, [])
        if label not in group:
            group.append(label)
    if kinds:
        note["sources_available"] = list(dict.fromkeys(kinds))
    if queries:
        note["searched"] = _interleave(queries)[:max(2, len(queries))]
    titles = dict.fromkeys(
        item["title"][:60] for item in (state.get("evidence") or {}).values()
        if item.get("kind") == "knowledge" and item.get("read_state") == "original"
        and "context_origin_at" not in item and item.get("title")
    )
    if titles:
        note["documents_read"] = list(titles)[:2]
    if state.get("api_errors"):
        note["has_errors"] = True
    return note


def _read_attempts(state):
    return [
        {"tool": f["name"], "arguments": str(f.get("arguments", ""))[:350]}
        for msg in state.get("transcript", []) for call in msg.get("tool_calls", [])
        if (f := call.get("function", {})).get("name") in
        {"recall_history", "query_history", "search_web", "search_community", "search_knowledge"}
    ][-3:]


async def _history_sources(run, ref, old, checked, updated, limit):
    """Reopen only the scoped originals retained by the search, even after reindexing."""
    window = ref.startswith("i:")
    ids = old.get("source_ids") if window else [ref]
    if not ids or old.get("id", ref) != ref:
        return [], True
    ids = [key for key in ids if key not in checked]
    if not ids:
        return [], False
    # Reopen a paginated original where the previous reader actually stopped,
    # then verify the hash of the entire current message before using any text.
    start = 0 if window else (old.get("location") or {}).get("start", 0)
    cursor = read_cursor(run.session_id, run.memory_generation, ref, start, old.get("content_hash")) if start else None
    result = await HistorySearch(run.memory_path).read(run.session_id, ids=ids, cursor=cursor, limit=limit)
    sources = []
    for fresh in result.get("items", []):
        key = fresh["id"]
        expected = old.get("source_hashes", {}).get(key) if window else old.get("content_hash")
        if key not in ids or (expected and expected != fresh.get("content_hash")):
            continue
        excerpt = fresh["excerpt"][:900]
        item = {k: fresh[k] for k in ("id", "kind", "sender_id", "name", "role", "event_time",
                                      "supersedes", "superseded_by")
                if fresh.get(k) is not None}
        if fresh.get("kind") == "impressions":
            item.update(assertion="subjective", subjects=fresh["subjects"],
                        supporting_source_ids=fresh["supporting_source_ids"])
        end = start + len(excerpt)
        item.update(excerpt=excerpt, location={"start": start, "end": end},
                    truncated=fresh["truncated"] or len(fresh["excerpt"]) > len(excerpt),
                    relation="window_member" if window else old.get("relation", "hit"))
        if item["truncated"]:
            item["next_cursor"] = read_cursor(run.session_id, run.memory_generation, key, end, fresh["content_hash"])
        if window or old.get("window_id"):
            item["window_id"] = ref if window else old["window_id"]
        checked[key] = {**fresh, **item, "content": excerpt, "context_origin_at": old.get("context_origin_at", updated)}
        sources.append(item)
    return sources, len(sources) < len(ids) or bool(result.get("truncated"))


async def _details(run, rid, state, updated, status, cutoff, budget, target=None):
    from .agent_runner import confirmed_reply
    sources = []
    checked = {}
    verdict = state.get("identity_verdict") or {}
    evidence = state.get("evidence") or {}
    available = state.get("sources") or {}
    answers = [ref for ref, value in evidence.items() if value.get("read_state") == "native_search"]
    research = {"web": answers}
    for ref, value in evidence.items():
        platform = _platform(value)
        if ref.startswith("k:") and value.get("read_state") == "original":
            # A broad search can fill all eight slots before the one document actually read.
            research.setdefault("knowledge", []).append(ref)
        elif platform != "web" and value.get("read_state") in {"original", "community_summary"}:
            research.setdefault(platform, []).append(ref)
    # A direct hit takes precedence over the same message in a wider window.
    direct = [ref for ref in evidence if ref.startswith("h:")]
    # Checkpoint keys are sorted for storage, not by relevance. Native answers
    # have their own IDs, but the final reply cites the underlying page IDs.
    cited = (state.get("final_answer") or {}).get("evidence_ids", [])
    cited_answers = [ref for ref in answers if any(key in cited for key in evidence[ref].get("source_ids", []))]
    keys = dict.fromkeys([*verdict.get("evidence_ids", []), *cited_answers, *cited,
                          *_interleave(research), *direct, *evidence])
    linked = {key for ref in answers for key in evidence[ref].get("source_ids", [])}
    incomplete = False
    for ref in keys:
        old = evidence.get(ref)
        if not old or old.get("context_origin_at", updated) < cutoff:
            continue
        if ref in linked and old.get("read_state") == "search_snippet":
            continue
        if len(sources) >= 8:
            incomplete = True
            break
        if ref.startswith("w:"):
            native = old.get("read_state") == "native_search"
            refs = _fresh_links(ref, old, available, cutoff)
            if not refs:
                continue
            checked[ref] = dict(old)
            item = {"id": ref, "kind": "web", "excerpt": old.get("excerpt", "")[:4000 if native else 900],
                    "freshness": "previous_turn_not_refetched"}
            if native:
                item.update(provenance="native_search_answer", query=old.get("query"),
                            searched_at=old.get("searched_at"), truncated=bool(old.get("truncated")),
                            related_sources=[{"id": key, "url": available[key].get("url")} for key in refs])
            else:
                item["read_state"] = old.get("read_state", "recovered_lead")
                item["url"] = available[ref].get("url")
                item["retrieved_at"] = available[ref].get("fetched_at") or available[ref]["created_at"]
                if _platform(old) != "web":
                    item.update({k: old[k] for k in ("title", "author", "published_at", "provenance") if k in old})
                    item["query"] = available[ref].get("query") or old.get("title")
                    # Legacy notes joined a one-line body and its sampled comments with newlines.
                    if old["provenance"] == "xhs":
                        body, *comments = old.get("excerpt", "").split("\n")
                        item.update(excerpt=body[:900], truncated=bool(old.get("truncated")) or len(body) > 900)
                        if old.get("comments") or comments:
                            item["comments"] = old.get("comments") or comments
                            item["comments_truncated"] = old.get("comments_truncated", True)
                    checked[ref].pop("expand", None)
            sources.append(item)
        elif ref.startswith("k:"):
            from .knowledge import refresh_evidence
            fresh = await asyncio.to_thread(refresh_evidence, {**old, "id": ref})
            if fresh:
                checked[ref] = fresh
                sources.append(knowledge_excerpt(fresh, 900))
        elif ref.startswith("qq:") and old.get("kind") in {"group_facts", "group_notice"}:
            sources.append({**old, "id": ref, "freshness": "previous_turn_not_refetched"})
        elif ref.startswith(("h:", "i:")):
            items, missing = await _history_sources(run, ref, old, checked, updated, 8 - len(sources))
            sources.extend(items)
            incomplete |= missing

    note = {"run_id": rid, "question": state.get("user_question", "")[:600],
            "answer": confirmed_reply(state)[:800], "sources": sources}
    if target:
        note[target] = True
    if status == "interrupted":
        note["status"] = status
        note["previous_queries"] = _read_attempts(state)
        if timing := state.get("turn_timing"):
            note["turn_timing"] = timing
    if plan := state.get("planning_result"):
        note["planning_result"] = plan[:1200]
    if errors := state.get("api_errors"):
        note["api_errors"] = [
            {"operation": e.get("operation"), "code": e.get("code"), "message": str(e.get("message", ""))[:200]}
            for e in redact_fields(errors[-2:])
        ]
    if verdict:
        note["identity"] = verdict
    if incomplete:
        note["sources_truncated"] = True
    # Keep the conclusions and citations of several searches together when
    # their full text would crowd out a later query.
    if answers and len(_json(note)) > budget:
        for source in sources:
            if source["id"] in answers:
                compact_answer(source, "excerpt")
    # Keep references whole. Only inject evidence actually shown to the model.
    while sources and len(_json(note)) > budget:
        note["sources_truncated"] = True
        source = sources[-1]
        if source["id"] in cited_answers:
            # Keep URLs actually used in the reply ahead of supplementary links.
            source["related_sources"] = [s for s in source["related_sources"] if s["id"] in cited]
            source["citations_truncated"] = True
            if len(_json(note)) <= budget:
                break
        if source.get("kind") == "knowledge":
            sources[-1] = knowledge_excerpt(source, 0)
            checked.pop(source["id"], None)
            if len(_json(note)) <= budget:
                break
        elif source["id"] in cited_answers or (source["id"] in cited and source["id"].startswith("w:")):
            # A locator is still useful if the text won't fit.
            sources[-1] = {k: source[k] for k in ("id", "kind", "url", "related_sources", "freshness",
                                                   "provenance", "read_state")
                           if k in source}
            sources[-1]["truncated"] = True
            if len(_json(note)) <= budget:
                break
        sources.pop()
    if len(_json(note)) > budget:
        return None
    included = {item["id"] for item in sources}
    if verdict and not set(verdict.get("evidence_ids", ())).issubset(included):
        note["identity"] = None
    for ref in included:
        if ref not in checked:
            continue
        item = checked[ref]
        origin = item.get("context_origin_at", evidence.get(ref, {}).get("context_origin_at", updated))
        run.evidence.setdefault(ref, {**item, "context_origin_at": origin})
        if ref.startswith("w:"):
            refs = item.get("source_ids", [ref]) if item.get("read_state") == "native_search" else [ref]
            for key in refs:
                run.sources.setdefault(key, {k: v for k, v in available[key].items() if k != "body"})
    return note


def _bounds():
    return time.time() - max(0, config.agent_context_ttl_seconds), max(0, min(config.agent_context_carry_chars, 12000))


async def expand_context(run, run_id):
    """Open a listed record for inspect_memory, checking scope again after the planning call."""
    if not run.memory_path or run_id not in run.context_run_ids:
        return None
    cutoff, budget = _bounds()
    rows = await asyncio.to_thread(_rows, run, cutoff, run_id=run_id)
    if not rows:
        return None
    rid, payload, updated, status = rows[0]
    return await _details(run, rid, json.loads(payload), updated, status, cutoff, budget)


async def restore_context(run):
    from .agent_runner import confirmed_reply
    if not run.memory_path or run.memory_generation is None or not run.requester_id:
        return
    cutoff, remaining = _bounds()
    remaining -= 2  # JSON array brackets.
    target_ids, reason = _targets(run)
    rows = await asyncio.to_thread(_rows, run, cutoff, target_ids)
    run.unmatched_quote_ids = target_ids if reason == "quoted_by_current_request" else ()
    notes = []
    questions = []
    own_count = 0
    other_included = interrupted_included = False
    seen = set()
    for (rid, payload, updated, status), targeted in rows:
        if rid in seen:
            continue
        if not targeted and status != "interrupted" and own_count >= 3 and other_included:
            continue
        seen.add(rid)
        state = json.loads(payload)
        own = str(state.get("requester_id")) == str(run.requester_id)
        interrupted = status == "interrupted" and own
        if interrupted and not interrupted_included:
            interrupted_included = True
            # Keep uncertain delivery receipts even if the prompt has no more room.
            for key, action in (state.get("actions") or {}).items():
                if action.get("status") in {"started", "unknown"}:
                    run.actions.setdefault(key, {**action, "status": "unknown"})
        elif status == "interrupted" and not targeted:
            continue
        if not targeted:
            if own and own_count >= 3:
                continue
            if not own and (other_included or not run.session_id.startswith("group_") or not confirmed_reply(state)):
                continue
        if remaining <= 0:
            continue
        if targeted or interrupted:
            note = await _details(run, rid, state, updated, status, cutoff, remaining, reason if targeted else None)
        else:
            note = _index(rid, state, updated, cutoff)
        if not note or (size := len(_json(note))) > remaining:
            continue
        notes.append(note)
        if targeted:
            run.unmatched_quote_ids = ()
        remaining -= size + 1
        if question := state.get("user_question"):
            questions.append(question[:600])
        own_count += int(own)
        other_included |= not own

    if notes:
        run.context_run_ids = [note["run_id"] for note in notes]
        run.context_questions = questions
        retry_hint = (
            "前次中断若与当前请求相关，沿用已核实的材料。chat:render 超时说明正文未写完，"
            "再答时交接更精练的提纲，把必要信息与用户篇幅要求交给 chat 一次写完。"
            if any(error.get("operation") == "chat:render" and error.get("code") == "turn_timeout"
                   for note in notes if note.get("status") == "interrupted"
                   for error in note.get("api_errors", ())) else ""
        )
        run.working_context = (
            "近期工作索引（历史资料）。已查主题或文档相关时用 inspect_memory(run_id) 展开。"
            "已有 sources 直接用，只补缺口或更新时效。answer 是已发文本，planning_result 是当时意图。"
            + retry_hint + "\n"
            + _json(notes)
        )
