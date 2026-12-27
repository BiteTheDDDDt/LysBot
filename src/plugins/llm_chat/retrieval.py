"""Scoped hybrid discovery and original-source navigation for the chat agent."""

from __future__ import annotations

import asyncio
import base64
import hmac
import json
import re
import secrets
import sqlite3
import time
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone

from .logging_setup import memory_logger as log
from .memory_index import (
    CHUNK_VERSION,
    FTS_CURSOR,
    SOURCE_TABLES,
    connect,
    digest,
    embed,
    encode,
    generation,
    tokens,
    vector_backlog,
)
from .memory_queries import GENERATED_MEDIA_SQL

_CURSOR_SECRET = secrets.token_bytes(32)
# Subjective impressions are opt-in, even with an otherwise unrestricted query.
_DEFAULT_SOURCES = ("messages", "summaries", "important_info")
# Switch to the full scope for broad date ranges. This only selects a query plan.
_TIME_SHORTLIST_ROWS = 32_768
_QUERY_STOP_WORDS = frozenset(
    [
        "的",
        "了",
        "和",
        "是",
        "在",
        "我",
        "你",
        "他",
        "她",
        "它",
        "我们",
        "你们",
        "他们",
        "谁",
        "有人",
        "哪个",
        "哪些",
        "什么",
        "怎么",
        "怎么样",
        "是否",
        "吗",
        "呢",
        "吧",
        "啊",
        "都",
        "就",
        "也",
        "还",
        "又",
        "被",
        "把",
        "给",
        "让",
        "与",
        "及",
        "或",
        "而",
        "一个",
        "一些",
        "这个",
        "那个",
        "这",
        "那",
        "有",
        "没有",
        "过",
        "想",
        "想要",
        "需要",
        "请",
        "帮",
        "找",
        "查",
        "关于",
        "说",
        "聊",
        "聊过",
        "提到",
        "提到了",
    ]
)


@contextmanager
def _stage(metrics, name, warnings):
    """Only a budget interrupt is recoverable. Keep already checked rows."""
    start = time.monotonic()
    try:
        yield
    except sqlite3.OperationalError as error:
        if "interrupted" not in str(error):
            raise
        warnings.append(name + "_query_budget_exhausted")
    finally:
        key = name + "_ms"
        metrics[key] = metrics.get(key, 0) + round((time.monotonic() - start) * 1000)


def result(status="ok", items=None, **metadata):
    return {"status": status, "items": items or [], "truncated": False, "next_cursor": None, "warnings": [], **metadata}


def failure(code, *, retryable=False, invalid=False):
    return result("invalid_arguments" if invalid else "unavailable", error={"code": code, "retryable": retryable})


def parse_time(value):
    if not value:
        return None
    match = re.fullmatch(r"(\d{1,5})([mhd])", str(value).strip().lower())
    if match:
        return (
            datetime.now(timezone(timedelta(hours=8))).replace(tzinfo=None)
            - timedelta(seconds=int(match[1]) * {"m": 60, "h": 3600, "d": 86400}[match[2]])
        ).isoformat()
    parsed = datetime.fromisoformat(str(value))
    if parsed.tzinfo:
        parsed = parsed.astimezone(timezone(timedelta(hours=8))).replace(tzinfo=None)
    return parsed.isoformat()


def cursor_encode(key, offset, *, state=None):
    payload = encode({"key": key, "offset": offset, "state": state}).encode()
    signature = hmac.digest(_CURSOR_SECRET, payload, "sha256")
    return base64.urlsafe_b64encode(signature + payload).decode()


def cursor_data(cursor):
    if not isinstance(cursor, str) or len(cursor) > 2048:
        raise ValueError("invalid_cursor")
    try:
        raw = base64.urlsafe_b64decode(cursor)
        if not hmac.compare_digest(raw[:32], hmac.digest(_CURSOR_SECRET, raw[32:], "sha256")):
            raise ValueError("cursor_expired_or_modified")
        return json.loads(raw[32:].decode())
    except (ValueError, UnicodeError) as error:
        raise ValueError("invalid_cursor") from error


def cursor_offset(cursor, key):
    if not cursor:
        return 0
    data = cursor_data(cursor)
    if data.get("key") != key or type(data.get("offset")) is not int or not 0 <= data["offset"] <= 1048576:
        raise ValueError("expired_or_mismatched_cursor")
    return data["offset"]


def _read_key(sid, gen, ids, anchor, before, after):
    return digest(encode([sid, gen, ids, anchor, before, after]))


def read_cursor(sid, gen, source_id, char_offset, content_hash):
    """Continue one verified original using read_history's default bounds."""
    key = _read_key(sid, gen, [source_id], None, 3, 3)
    return cursor_encode(key, 0, state={"char_offset": char_offset, "content_hash": content_hash})


def _source_revisions(db, sid):
    revision_key = "memory_revision:" + sid
    mutation_key = "memory_mutation:" + sid
    rows = dict(db.execute("SELECT key,value FROM kv_meta WHERE key IN (?,?)", (revision_key, mutation_key)))
    return int(rows.get(revision_key, 0)), int(rows.get(mutation_key, 0))


def _link_replacements(db, sid, gen, items):
    """Annotate this page from live facts, even before the background index catches up."""
    from .memory_changes import supported_sql

    prefix = f"h:{gen}:important_info:"
    facts = {int(ref[len(prefix):]): item for item in items if item["kind"] == "important_info"
             for ref in item["source_ids"] if ref.startswith(prefix)}
    if not facts:
        return
    rows = db.execute(f"""
        WITH page AS (SELECT value FROM json_each(?))
        SELECT DISTINCT old.id, new.id FROM important_info new
        JOIN json_each(new.provenance_json,'$.supersedes') link
        JOIN important_info old ON old.id=link.value AND old.id<new.id
             AND old.session_id=new.session_id AND old.user_id=new.user_id
        WHERE new.session_id=? AND json_array_length(new.provenance_json,'$.supersedes')>0
          AND (new.id IN page OR old.id IN page)
          AND {supported_sql("new")} AND {supported_sql("old")}
        ORDER BY new.id DESC
    """, (encode(list(facts)), sid))
    for old, new in rows:
        if old in facts:
            facts[old]["memory_state"] = "superseded"
            facts[old].setdefault("superseded_by", []).append(prefix + str(new))
        if new in facts:
            facts[new].setdefault("supersedes", []).append(prefix + str(old))


class HistorySearch:
    lexical_sources = frozenset({"original", "fts"})

    def __init__(self, path):
        self.path = path

    def _connect(self, *, vectors=False, deadline=None):
        return connect(self.path, vectors=vectors, deadline=deadline or time.monotonic() + 8)

    def _support_live(self, db, row, kind, sid):
        if kind == "messages":
            return True
        from .memory_changes import supported_sql
        return db.execute(
            f"SELECT 1 FROM {kind} WHERE id=? AND session_id=? AND {supported_sql(kind)}",
            (row["id"], sid),
        ).fetchone() is not None

    def _snapshot(self, sid, *, include_impressions=False):
        with self._connect() as db:
            db.execute("BEGIN")
            gen = generation(db, sid)
            revision, mutation = _source_revisions(db, sid)
            active = db.execute("SELECT value FROM kv_meta WHERE key='memory_active_embedding'").fetchone()
            version = active[0] if active else ""
            settings = db.execute("SELECT value FROM kv_meta WHERE key=?", ("memory_embedding:" + version,)).fetchone()
            jobs = db.execute(
                "SELECT count(*),min(source_id) FROM memory_index_jobs WHERE session_id=? AND generation=?", (sid, gen)
            ).fetchone()
            chunk = db.execute("SELECT value FROM kv_meta WHERE key='memory_active_chunk'").fetchone()
            by_source = {}
            for kind, table in SOURCE_TABLES.items():
                if kind == "impressions" and not include_impressions:
                    continue
                pending = db.execute(
                    "SELECT count(*),min(source_id),sum(attempts>=8) FROM memory_index_jobs WHERE session_id=? AND generation=? AND kind=?",
                    (sid, gen, kind),
                ).fetchone()
                high = db.execute(f"SELECT max(id) FROM {table} WHERE session_id=?", (sid,)).fetchone()[0] or 0
                by_source[kind] = {
                    "source_high_watermark": high,
                    "continuous_projected_through": min(high, max(0, pending[1] - 1))
                    if pending[1] is not None
                    else high,
                    "pending": pending[0],
                    "failed": pending[2] or 0,
                }
            return (
                gen,
                version,
                json.loads(settings[0]) if settings else None,
                {
                    "source_revision": revision,
                    "source_mutation_revision": mutation,
                    "projection_jobs_pending": jobs[0],
                    "earliest_pending_source": jobs[1],
                    "embedding_version": version,
                    "chunk_version": chunk[0] if chunk else CHUNK_VERSION,
                    "by_source": by_source,
                },
            )

    async def search(
        self,
        sid,
        *,
        query="",
        mode="hybrid",
        sources=None,
        author_ids=None,
        subject_ids=None,
        sender_names=None,
        since=None,
        until=None,
        roles=None,
        exact_phrase="",
        match_mode="any",
        sort="relevance",
        limit=8,
        cursor=None,
        group_by=None,
        exclude_message_ids=None,
    ):
        started = time.monotonic()
        metrics = {"candidate_counts": {}, "overlap_removed": 0}
        if not sid or sid == "_unknown_":
            return failure("missing_session", invalid=True)
        try:
            if mode not in {"hybrid", "keyword", "semantic", "timeline", "aggregate"}:
                raise ValueError("invalid_mode")
            if not isinstance(query, str) or not isinstance(exact_phrase, str) or len(exact_phrase) > 1000:
                raise ValueError("query_and_exact_phrase_must_be_strings")
            if sort not in {"relevance", "oldest", "newest"} or match_mode not in {"any", "all"}:
                raise ValueError("invalid_sort_or_match_mode")
            for values in (sources, author_ids, subject_ids, sender_names, roles):
                if values is not None and (not isinstance(values, list) or len(values) > 10):
                    raise ValueError("filters_must_be_arrays_with_at_most_10_items")
            if any(not isinstance(v, str) or not v for values in (sources, sender_names, roles) for v in values or []):
                raise ValueError("filter_items_must_be_nonempty_strings")
            if any(
                type(v) not in (str, int) or not str(v).isdigit() or int(v) <= 0
                for values in (author_ids, subject_ids)
                for v in values or []
            ):
                raise ValueError("invalid_person_id")
            if type(limit) is not int or not 1 <= limit <= 30 or len(query) > 1000:
                raise ValueError("invalid_query_or_limit")
            requested_times = [since, until]
            since, until = parse_time(since), parse_time(until)
            cursor_state = {}
            if cursor:
                cursor_state = cursor_data(cursor).get("state") or {}
                if cursor_state.get("times"):
                    since, until = cursor_state["times"]
            if since and until and since > until:
                raise ValueError("invalid_time_range")
            sources = sources or list(_DEFAULT_SOURCES)
            if not set(sources) <= {*SOURCE_TABLES, "generated_media"}:
                raise ValueError("invalid_sources")
            if roles and not set(roles) <= {"user", "assistant", "system"}:
                raise ValueError("invalid_roles")
            author_ids = [str(int(v)) for v in author_ids or []]
            subject_ids = [str(int(v)) for v in subject_ids or []]
            if any(len(v) > 50 for v in sender_names or []):
                raise ValueError("invalid_name")
            gen, version, settings, coverage = await asyncio.to_thread(
                self._snapshot, sid, include_impressions="impressions" in sources
            )
            filters = {
                "sources": sources,
                "author_ids": author_ids,
                "subject_ids": subject_ids,
                "sender_names": sender_names or [],
                "since": since,
                "until": until,
                "roles": roles or [],
                "exact_phrase": exact_phrase,
                "match_mode": match_mode,
                "sort": sort,
            }
            filters["chunk_version"] = coverage["chunk_version"]
            filters["exclude_message_ids"] = sorted({i for i in (exclude_message_ids or []) if type(i) is int and i > 0})[:30]
            metrics["snapshot_ms"] = round((time.monotonic() - started) * 1000)
            snapshot = digest(encode(coverage))
            if cursor and cursor_state.get("snapshot") != snapshot:
                raise ValueError("cursor_expired_retry_search")
            key = digest(encode([sid, gen, version, query, mode, filters, group_by, requested_times, snapshot]))
            offset = cursor_offset(cursor, key)
            if mode == "aggregate":
                return await asyncio.to_thread(self._aggregate, sid, gen, query, filters, group_by)
            warnings, vector = [], None
            embedding_started = time.monotonic()
            if mode in {"hybrid", "semantic"} and query and not exact_phrase:
                if settings and not settings["model"].startswith("local:"):
                    # Selecting local inference must not incur remote query costs during a rebuild.
                    warnings.append("local_embedding_rebuild_pending")
                elif settings:
                    try:
                        vector = (await embed([query], settings, query=True))[0]
                    except Exception as error:  # noqa: BLE001 -- any provider failure must retain lexical results.
                        warnings.append("semantic_unavailable:" + type(error).__name__)
                else:
                    warnings.append("semantic_not_initialized")
            metrics["embedding_ms"] = round((time.monotonic() - embedding_started) * 1000)
            retrieval_started = time.monotonic()
            items, truncated, backend_warnings = await asyncio.to_thread(
                self._retrieve, sid, gen, version, query, mode, filters, vector, offset, limit, metrics
            )
            metrics["retrieval_ms"] = round((time.monotonic() - retrieval_started) * 1000)
            metrics["total_ms"] = round((time.monotonic() - started) * 1000)
            warnings.extend(backend_warnings)
            candidate_key = metrics.pop("_candidate_key", None)
            interrupted = any(w.endswith("_query_budget_exhausted") for w in warnings)
            if interrupted:
                log.warning(f"[recall] mode={mode} warnings={warnings} metrics={metrics}")
                if not items:
                    return {**failure("query_budget_exhausted_refine_filters"), "metrics": metrics,
                            "warnings": warnings, "truncated": True}
            # Even unchanged source/index counts can yield different ranks after
            # a backend recovers. Never apply an old offset to a different pool.
            if cursor and cursor_state.get("candidates") != candidate_key:
                raise ValueError("cursor_expired_retry_search")
            # Appends do not invalidate the evidence already found on a first page.
            # Edits, deletions and pagination still require a stable snapshot.
            with self._connect() as db:
                db.execute("BEGIN")
                if generation(db, sid) != gen:
                    return failure("scope_changed", retryable=True)
                revision, mutation = _source_revisions(db, sid)
                appended = revision != coverage["source_revision"]
                if mutation != coverage["source_mutation_revision"] or (cursor and appended):
                    return failure("scope_changed_retry_search", retryable=True)
            if appended and truncated:
                warnings.append("sources_appended_restart_for_more_results")
            if coverage["projection_jobs_pending"]:
                warnings.append("index_incomplete_original_search_included")
            effective = (
                mode
                if (
                    vector is not None
                    and not any(w in warnings for w in (
                        "vector_backend_unavailable", "vector_query_budget_exhausted", "vector_coverage_incomplete",
                    ))
                )
                or mode not in {"hybrid", "semantic"}
                else "keyword"
            )
            return result(
                "partial" if warnings else ("ok" if items else "empty"),
                items,
                effective_scope={"session_id": sid, "generation": gen},
                effective_filters=filters,
                requested_mode=mode,
                effective_mode=effective,
                coverage=coverage,
                metrics=metrics,
                evidence_hint="片段和 related_source_ids 是线索，按需 read_history 核对原话。候选满时用 query_history 收窄范围。",
                warnings=warnings,
                truncated=truncated,
                next_cursor=cursor_encode(key, offset + limit, state={
                    "times": [since, until], "snapshot": snapshot, "candidates": candidate_key,
                })
                if not interrupted and not appended and truncated and len(items) == limit and offset + limit < 300
                else None,
                hits=items,
                count=len(items),
            )
        except (ValueError, TypeError, KeyError) as error:
            return failure(str(error), invalid=True)
        except (sqlite3.Error, OSError) as error:
            metrics["total_ms"] = round((time.monotonic() - started) * 1000)
            metrics.pop("_candidate_key", None)
            log.warning(f"[recall] mode={mode} error={type(error).__name__} metrics={metrics}")
            return failure(
                "query_budget_exhausted_refine_filters" if "interrupted" in str(error) else type(error).__name__,
                retryable="interrupted" not in str(error),
            ) | {"metrics": metrics}

    def _canonical_where(self, sid, kind, query, filters, *, include_names=False):
        clauses, params = ["session_id=?"], [sid]
        from .memory_changes import active_sql
        column = "timestamp" if kind == "messages" else "json_extract(provenance_json,'$.event_start')"
        excluded = filters.get("exclude_message_ids", [])
        if kind == "messages":
            clauses.append("COALESCE(is_thinking,0)=0")
            if excluded:
                clauses.append("id NOT IN (" + ",".join("?" for _ in excluded) + ")")
                params.extend(excluded)
        for bound, operator in (("since", ">="), ("until", "<=")):
            if filters[bound]:
                clauses.append(f"{column}{operator}?")
                params.append(filters[bound])
        if kind == "summaries" and filters["until"]:
            # A summary spans a batch and cannot omit just the later messages.
            clauses.append("COALESCE(json_extract(provenance_json,'$.event_end'), '')<=?")
            params.append(filters["until"])
        if filters["author_ids"]:
            if kind != "messages":
                clauses.append("0")
            else:
                clauses.append("sender_id IN (" + ",".join("?" for _ in filters["author_ids"]) + ")")
                params.extend(filters["author_ids"])
        if filters["subject_ids"]:
            if kind not in {"important_info", "impressions"}:
                clauses.append("0")
            else:
                subject = "user_id" if kind == "important_info" else "impressions.subject_id"
                clauses.append(subject + " IN (" + ",".join("?" for _ in filters["subject_ids"]) + ")")
                params.extend(filters["subject_ids"])
        if filters["roles"]:
            if kind != "messages":
                clauses.append("0")
            else:
                clauses.append("role IN (" + ",".join("?" for _ in filters["roles"]) + ")")
                params.extend(filters["roles"])
        if filters["sender_names"]:
            if kind != "messages":
                clauses.append("0")
            else:
                clauses.append("(" + " OR ".join("instr(name,?)>0" for _ in filters["sender_names"]) + ")")
                params.extend(filters["sender_names"])
        terms = [filters["exact_phrase"]] if filters["exact_phrase"] else query.split()
        if terms:
            op = " AND " if filters["match_mode"] == "all" or filters["exact_phrase"] else " OR "
            expression = "instr(lower(content),?)>0"
            names = include_names and kind == "messages"
            if names:
                expression = "(" + expression + " OR instr(lower(name),?)>0)"
            clauses.append("(" + op.join(expression for _ in terms[:24]) + ")")
            for term in terms[:24]:
                params.extend([term.lower()] * (2 if names else 1))
        if kind == "messages" and "generated_media" in filters["sources"] and "messages" not in filters["sources"]:
            clauses.append(GENERATED_MEDIA_SQL)
        # A derived record cannot be redacted one sentence at a time. Exclude
        # it only when one of its own sources is excluded from this search.
        if kind != "messages" and excluded:
            clauses.append(
                f"NOT EXISTS (SELECT 1 FROM json_each({kind}.provenance_json,'$.source_ids')"
                " WHERE value IN (" + ",".join("?" for _ in excluded) + "))"
            )
            params.extend(excluded)
        clauses.append(active_sql(kind))
        return " AND ".join(clauses), params

    def _original_item(self, row, kind, gen, *, full=False):
        data = dict(row)
        metadata = json.loads(data.get("provenance_json") or "{}")
        content = data["content"]
        item = {
            "id": f"h:{gen}:{kind}:{data['id']}",
            "kind": kind,
            "source": kind,
            "excerpt": content if full else content[:500],
            "content": content if full else content[:500],
            "source_ids": [f"h:{gen}:{kind}:{data['id']}"],
            "sender_id": data.get("sender_id"),
            "model_spec": data.get("model_spec"),
            "authors": [str(data["sender_id"])] if data.get("sender_id") is not None else metadata.get("authors", []),
            "subjects": [str(data["user_id"])] if kind == "important_info" else [],
            "name": data.get("name"),
            "role": data.get("role"),
            "event_time": data.get("timestamp") or metadata.get("event_start"),
            "recorded_at": data.get("created_at") or data.get("timestamp"),
            "provenance": "original" if kind == "messages" else metadata.get("provenance", "legacy_unlinked"),
            "evidence_kind": ("user_message" if data.get("role") == "user" else "assistant_or_system_message")
            if kind == "messages" else "derived_assertion",
            "assertion": metadata.get("assertion"),
            "read_state": "original" if full else "excerpt",
            "content_hash": digest(content),
            "correction": metadata.get("correction"),
            "truncated": not full and len(content) > 500,
        }
        if kind != "messages":
            item["supporting_source_ids"] = [f"h:{gen}:messages:{i}" for i in metadata.get("source_ids", [])]
        if kind == "impressions":
            item.update(evidence_kind="persona_impression", assertion="subjective",
                        subject=data["subject"], scope=data["scope"],
                        subjects=[str(data["subject_id"])] if data["subject_id"] is not None else [])
        return item

    def _projection_where(self, sid, gen, filters, query=""):
        """Apply the same canonical scope before either backend chooses top K."""
        kinds = set(filters["sources"])
        if "generated_media" in kinds:
            kinds.add("messages")
        branches = []
        params = [sid, gen, filters.get("chunk_version", CHUNK_VERSION)]
        for kind in sorted(kinds & SOURCE_TABLES.keys()):
            where, args = self._canonical_where(sid, kind, query, filters, include_names=True)
            where = where.replace(kind + ".", "s.")
            where = re.sub(
                r"(?<![.\w])(id|session_id|timestamp|provenance_json|interaction_json|is_thinking|sender_id|user_id|role|name|content)\b",
                lambda m: "s." + m[0],
                where,
            )
            branches.append(f"""(m.kind=? AND EXISTS(SELECT 1 FROM memory_links l
                CROSS JOIN {SOURCE_TABLES[kind]} s ON s.id=l.source_id
                WHERE l.item_id=m.id AND l.source_kind=? AND l.relation='derived_from' AND {where}))""")
            params.extend([kind, kind, *args])
        return (
            "m.session_id=? AND m.generation=? AND m.chunk_version=? AND (" + " OR ".join(branches) + ")"
            " AND NOT EXISTS(SELECT 1 FROM memory_index_jobs j WHERE j.session_id=m.session_id AND j.kind=m.kind"
            " AND j.source_id=m.source_id AND j.generation=m.generation AND j.priority=0)"
        ), params

    @staticmethod
    def _message_candidates(db, sid, gen, filters, *, fts=False):
        """Shortlist by indexed timestamps, then verify the full scope before top K."""
        authors = filters["author_ids"]
        if not authors and not filters["since"]:
            return "", []
        kinds = set(filters["sources"])
        queries, args = [], []
        if not filters["subject_ids"] and kinds & {"messages", "generated_media"}:
            index = "idx_md_session_sender" if authors else "idx_md_session_ts"
            clauses = ["s.session_id=?"]
            args.append(sid)
            if authors:
                clauses.append("s.sender_id IN (" + ",".join("?" for _ in authors) + ")")
                args.extend(authors)
            for bound, operator in (("since", ">="), ("until", "<=")):
                if filters[bound]:
                    clauses.append(f"s.timestamp{operator}?")
                    args.append(filters[bound])
            source = f"messages_detail s INDEXED BY {index}"
            where = " AND ".join(clauses)
            # A covering-index probe avoids joining every message to its windows
            # for broad ranges. Fall back to the full scoped query, never truncate.
            if not authors and db.execute(
                f"SELECT 1 FROM {source} WHERE {where} LIMIT 1 OFFSET ?", [*args, _TIME_SHORTLIST_ROWS]
            ).fetchone():
                return "", []
            # A window can straddle either bound. Qualify its individual messages.
            queries.append(f"""SELECT l.item_id FROM {source}
                CROSS JOIN memory_links l ON l.source_kind='messages' AND l.source_id=s.id
                WHERE {where} AND l.relation='derived_from'""")
        derived = sorted((kinds & SOURCE_TABLES.keys()) - {"messages"})
        if derived and not (authors or filters["roles"] or filters["sender_names"]):
            # Derived items have their own event time and may lack message links.
            # The canonical checks still enforce summary end times and exclusions.
            marks = ",".join("?" for _ in derived)
            queries.append(f"""SELECT id FROM memory_items WHERE session_id=? AND generation=?
                AND kind IN ({marks}) AND event_start>=?""")
            args.extend([sid, gen, *derived, filters["since"]])
            if filters["until"]:
                queries[-1] += " AND event_start<=?"
                args.append(filters["until"])
        if not queries:
            return "", []
        # Unary + keeps FTS5 on its MATCH cursor instead of opening one per rowid.
        key = "(+f.rowid)" if fts else "m.id"
        return f"{key} IN ({' UNION ALL '.join(queries)}) AND ", args

    def _lexical(self, db, sid, gen, query, mode, filters, metrics, warnings, limit, deadline):
        """Search indexed terms first. Preserve substring lookup for exact/keyword,
        unindexed sources and queries without a usable lexical hit.
        """
        from .memory_changes import supported_sql

        counts = metrics["candidate_counts"]
        indexed = []
        # Leave a second inside the lexical budget for the independent original scan.
        db.set_progress_handler(lambda: time.monotonic() >= deadline - 1, 10000)
        if "fts" in self.lexical_sources and query and mode != "timeline" and not filters["exact_phrase"]:
            words = [t for t in tokens(query) if t not in _QUERY_STOP_WORDS][:24]
            op = " AND " if filters["match_mode"] == "all" else " OR "
            match = op.join('"' + t.replace('"', '""') + '"' for t in words)
            if match:
                scoped, args = self._projection_where(sid, gen, filters, " ".join(words))
                try:
                    with _stage(metrics, "fts", warnings):
                        prefix, candidates = self._message_candidates(db, sid, gen, filters, fts=True)
                        # FTS5 can stream BM25-ranked hits until enough pass scope
                        # checks. For a shortlist, score only the survivors.
                        ranking = ("ORDER BY bm25(memory_fts,1.0,0.4),m.id" if prefix else
                                   "AND f.rank MATCH 'bm25(1.0,0.4)' ORDER BY f.rank")
                        for (item_id,) in db.execute(
                            f"""SELECT m.id FROM memory_fts f CROSS JOIN memory_items m ON m.id=f.rowid
                            WHERE memory_fts MATCH ? AND {prefix}{scoped}
                            {ranking} LIMIT 301""", (match, *candidates, *args)):
                            indexed.append(item_id)
                    counts["fts"] = len(indexed)
                except sqlite3.OperationalError:
                    warnings.append("fts_backend_unavailable")
        db.set_progress_handler(lambda: time.monotonic() >= deadline, 10000)
        channels = []
        # When the hybrid keyword channel has enough candidates, verify substrings
        # directly against their sources. Keep explicit keyword search exhaustive.
        narrow = mode == "hybrid" and len(indexed) >= limit and filters["sort"] == "relevance" and not warnings
        if narrow and (
            db.execute("SELECT 1 FROM memory_index_jobs WHERE session_id=? AND generation=? LIMIT 1",
                       (sid, gen)).fetchone()
            or db.execute("SELECT 1 FROM kv_meta WHERE key=?", (FTS_CURSOR,)).fetchone()
        ):
            narrow = False
        allowed = set(filters["sources"])
        if "generated_media" in allowed:
            allowed.add("messages")
        for kind in SOURCE_TABLES:
            if "original" not in self.lexical_sources or kind not in allowed:
                continue
            where, args = self._canonical_where(sid, kind, query, filters)
            table = SOURCE_TABLES[kind]
            if kind != "messages":
                where += " AND " + supported_sql(kind)
            # Keep substring matches in derived sources even when their tokenized
            # forms differ from the query (e.g. a name inside a longer handle).
            if narrow and kind == "messages":
                marks = ",".join("?" for _ in indexed)
                where += (f" AND id IN (SELECT source_id FROM memory_links WHERE item_id IN ({marks})"
                          " AND source_kind=? AND relation='derived_from')")
                args.extend([*indexed, kind])
                table += " NOT INDEXED"
            elif kind == "messages" and filters["author_ids"]:
                table += " INDEXED BY idx_md_session_sender"
            elif kind == "messages" and filters["since"]:
                table += " INDEXED BY idx_md_session_ts"
            direction = "ASC" if filters["sort"] == "oldest" else "DESC"
            order = f"id {direction}"
            if kind == "messages" and (mode == "timeline" or filters["sort"] != "relevance"):
                order = f"timestamp {direction}, " + order
            rows = []
            with _stage(metrics, "original_" + kind, warnings):
                rows.extend(db.execute(f"SELECT * FROM {table} WHERE {where} ORDER BY {order} LIMIT 301", args))
            counts["original_" + kind] = len(rows)
            channels.append([self._original_item(row, kind, gen) for row in rows[:300]])
            if f"original_{kind}_query_budget_exhausted" in warnings:
                break
        if indexed:
            channels.append(indexed[:300])
        return channels

    def _nearest(self, db, sid, gen, version, vector, filters, metrics, warnings):
        scoped, args = self._projection_where(sid, gen, filters)
        # Unrestricted search already has a session partition. Do not enumerate
        # every item in a large group before doing kNN. Keep selective filters
        # BEFORE top-k so a rare author cannot disappear behind other speakers.
        broad = set(filters["sources"]) == set(_DEFAULT_SOURCES) and not any(
            filters[k] for k in ("author_ids", "subject_ids", "sender_names", "roles", "since", "until")
        )
        prefix, candidates = self._message_candidates(db, sid, gen, filters)
        # For a selective ID set, seek by rowid rather than scanning every item
        # in the session index. Ordinary full-group searches keep their plan.
        table = "memory_items m NOT INDEXED" if prefix else "memory_items m"
        # Use one statement so preselection and hash validation see the same
        # snapshot. Check scope exactly once, before kNN for selective queries
        # and only on the returned neighbours for whole-session searches.
        pre = "" if broad else f"AND v.item_id IN (SELECT m.id FROM {table} WHERE {prefix}{scoped})"
        # A healthy impression vector in the same partition is out of scope
        # for the default search, not evidence that its index is stale.
        post = f"({scoped}) AND " if broad else ""
        exclude = "AND m.kind IS NOT 'impressions'" if broad else ""
        cursor = db.execute(
            f"""SELECT v.item_id, {post}m.content_hash=v.content_hash AS valid
                FROM memory_vec_{version} v LEFT JOIN memory_items m ON m.id=v.item_id
                WHERE v.embedding MATCH ? AND v.k=301 AND v.session_id=? {pre} {exclude} ORDER BY v.distance""",
            (*args, vector, sid) if broad else (vector, sid, *candidates, *args),
        )
        matches = []
        try:
            matches.extend(cursor)
        except sqlite3.OperationalError as error:
            # Each fetched row includes the scope and hash check. A partial
            # ranking is usable for this page but must not issue a cursor.
            if "interrupted" not in str(error) or not any(r["valid"] for r in matches):
                raise
            warnings.append("vector_partial_query_budget_exhausted")
        metrics["candidate_counts"]["vector"] = len(matches)
        ids = [r["item_id"] for r in matches if r["valid"]]
        if len(ids) < len(matches):
            warnings.append("stale_vectors_skipped")
        return ids[:300]

    def _retrieve(self, sid, gen, version, query, mode, filters, vector, offset, limit, metrics=None):
        metrics = metrics if metrics is not None else {"candidate_counts": {}, "overlap_removed": 0}
        deadline = time.monotonic() + 8
        if offset >= 300:
            raise ValueError("candidate_budget_exhausted_refine_query")
        ranked, warnings = [], []
        lexical = mode != "semantic" or vector is None
        if lexical:
            # Reserve part of the existing eight seconds for vector search and verification.
            cutoff = deadline - (3 if vector is not None else 1)
            with self._connect(deadline=deadline) as db:
                if generation(db, sid) != gen:
                    return [], False, ["scope_changed"]
                ranked = self._lexical(db, sid, gen, query, mode, filters, metrics, warnings, limit, cutoff)
        if vector is not None and re.fullmatch(r"[a-f0-9]{16}", version):
            vector_started = time.monotonic()
            try:
                with self._connect(vectors=True, deadline=deadline - 1) as db:
                    db.execute("BEGIN")
                    nearest = self._nearest(db, sid, gen, version, vector, filters, metrics, warnings)
                    if not nearest and not any(ranked) and vector_backlog(
                        db, sid, gen, filters["chunk_version"], version
                    ):
                        warnings.append("vector_coverage_incomplete")
                    else:
                        ranked.append(nearest)
            except (ImportError, sqlite3.Error, OSError, RuntimeError) as error:
                warnings.append(
                    "vector_query_budget_exhausted" if "interrupted" in str(error) else "vector_backend_unavailable"
                )
            finally:
                metrics["vector_ms"] = round((time.monotonic() - vector_started) * 1000)
            if not lexical and not ranked:
                items, truncated, fallback_warnings = self._retrieve(
                    sid, gen, version, query, mode, filters, None, offset, limit, metrics
                )
                return items, truncated, warnings + fallback_warnings

        # Fuse window IDs before expanding them. A window found by both engines
        # is checked once, and a later page sees the same immutable ranking.
        scores, originals = {}, {}
        for channel in ranked:
            for rank, item in enumerate(channel, 1):
                key = item if isinstance(item, int) else item["id"]
                if isinstance(item, dict):
                    originals[key] = item
                scores[key] = scores.get(key, 0) + 1 / (60 + rank)
        order = sorted(scores, key=scores.get, reverse=True)
        metrics["_candidate_key"] = digest(encode(order))
        temporal = mode == "timeline" or filters["sort"] in {"oldest", "newest"}
        seen, unique = set(), []
        capped = any(count > 300 for count in metrics["candidate_counts"].values())
        metrics["windows_checked"] = 0
        with self._connect(deadline=deadline) as db:
            db.execute("BEGIN")
            if generation(db, sid) != gen:
                return [], False, ["scope_changed"]
            batch_size = max(16, limit * 2)
            for start in range(0, len(order), batch_size):
                batch = order[start:start + batch_size]
                ids = [key for key in batch if isinstance(key, int)]
                windows = {}
                if ids and "verification_query_budget_exhausted" not in warnings:
                    metrics["windows_checked"] += len(ids)
                    with _stage(metrics, "verification", warnings):
                        windows = self._projection_items(db, ids, sid, gen, filters)
                for key in batch:
                    for item in ([originals[key]] if key in originals else windows.get(key, ())):
                        if temporal:
                            unique.append(item)
                        else:
                            self._append_unique(item, seen, unique, metrics)
                if not temporal and len(unique) > offset + limit:
                    break
            if temporal:
                known = [item for item in unique if item.get("event_time")]
                unknown = [item for item in unique if not item.get("event_time")]
                known.sort(key=lambda item: item["event_time"], reverse=filters["sort"] != "oldest")
                unique = []
                for item in known + unknown:
                    self._append_unique(item, seen, unique, metrics)
            page = unique[offset : min(300, offset + limit)]
            with _stage(metrics, "verification", warnings):
                _link_replacements(db, sid, gen, page)
        incomplete = any(w.endswith("_query_budget_exhausted") for w in warnings)
        if capped or len(unique) > 300:
            warnings.append("candidate_budget_limited_refine_query_for_exhaustive_results")
        return page, incomplete or len(unique) > offset + limit or capped, warnings

    @staticmethod
    def _append_unique(item, seen, unique, metrics):
        refs = set(item["source_ids"])
        if refs and refs <= seen:
            metrics["overlap_removed"] += 1
            return
        if item["kind"] == "messages" and len(refs) > 1:
            for prior in unique:
                other = prior["source_ids"]
                if (prior["kind"] == "messages" and len(other) > 1
                        and len(refs.intersection(other)) >= 0.75 * max(len(refs), len(other))):
                    prior["related_source_ids"] = sorted(set(prior.get("related_source_ids", [])) | refs.difference(other))
                    metrics["overlap_removed"] += 1
                    seen.update(refs)
                    return
        seen.update(refs)
        unique.append(item)

    def _projection_items(self, db, ids, sid, gen, filters):
        """Fetch one batch of windows, links and scoped sources, not one query per row."""
        from .memory_changes import supported_sql

        marks = ",".join("?" for _ in ids)
        rows = db.execute(
            f"SELECT * FROM memory_items NOT INDEXED WHERE id IN ({marks}) AND session_id=? AND generation=?"
            " AND chunk_version=?", (*ids, sid, gen, filters["chunk_version"])
        ).fetchall()
        # Only message windows expand into multiple originals. A summary or a
        # fact represents its own canonical record, not every message behind it.
        linked, sources = {}, {}
        windows = []
        for row in rows:
            if row["kind"] == "messages":
                windows.append(row["id"])
            elif row["kind"] in SOURCE_TABLES:
                sources.setdefault(row["kind"], set()).add(row["source_id"])
        if windows:
            for window, source_id in db.execute(
                "SELECT item_id,source_id FROM memory_links WHERE item_id IN (SELECT value FROM json_each(?))"
                " AND source_kind='messages' AND relation='derived_from' ORDER BY item_id,source_id", (encode(windows),)
            ):
                linked.setdefault(window, []).append(source_id)
                sources.setdefault("messages", set()).add(source_id)
        live = {}
        for kind, keys in sources.items():
            where, args = self._canonical_where(sid, kind, "", filters, include_names=True)
            if kind != "messages":
                where += " AND " + supported_sql(kind)
            for source in db.execute(
                f"SELECT * FROM {SOURCE_TABLES[kind]} NOT INDEXED "
                f"WHERE id IN (SELECT value FROM json_each(?)) AND {where}", (encode(sorted(keys)), *args)
            ):
                live[kind, source["id"]] = source
        items = {}
        for row in rows:
            row = dict(row)
            if row["kind"] not in filters["sources"] and not (
                row["kind"] == "messages" and "generated_media" in filters["sources"]
            ):
                continue
            if row["kind"] != "messages":
                source = live.get((row["kind"], row["source_id"]))
                if source:
                    item = self._original_item(source, row["kind"], gen)
                    # A long record may have matched a later indexed chunk.
                    item["content"] = item["excerpt"] = row["content"][:500]
                    items[row["id"]] = [item]
                continue
            meta = json.loads(row["metadata_json"])
            links = linked.get(row["id"], ())
            source_hashes = meta.get("source_hashes", {})
            originals = []
            stale = False
            for source_id in links:
                source = live.get(("messages", source_id))
                if not source:
                    continue
                if str(source_id) in source_hashes and digest(source["content"]) != source_hashes[str(source_id)]:
                    stale = True
                    break
                originals.append(self._original_item(source, "messages", gen))
            if stale or not originals:
                continue
            if len(originals) < len(links) or set(source_hashes) != {str(mid) for mid in links}:
                # Partial matches and unversioned legacy windows can still
                # expose individually verified originals, never a wider window.
                items[row["id"]] = originals
                continue
            # Filtered author results expose only the selected speakers' text.
            content = (
                "\n".join(o["excerpt"] for o in originals)
                if any(filters[k] for k in ("author_ids", "roles", "sender_names", "since", "until"))
                or filters.get("exclude_message_ids")
                or ("generated_media" in filters["sources"] and "messages" not in filters["sources"])
                else row["content"]
            )
            items[row["id"]] = [
                {
                    # Projection IDs are reused when a new message extends the window.
                    "id": f"i:{gen}:{row['id']}:{row['content_hash'][:16]}",
                    "kind": row["kind"],
                    "source": row["kind"],
                    "excerpt": content[:500],
                    "content": content[:500],
                    "source_ids": [o["id"] for o in originals],
                    "source_hashes": {o["id"]: o["content_hash"] for o in originals},
                    "authors": list(dict.fromkeys(a for o in originals for a in o["authors"])),
                    "subjects": meta.get("subjects", []),
                    "event_time": row["event_start"],
                    "recorded_at": row["recorded_at"],
                    "provenance": meta.get("provenance"),
                    "evidence_kind": "message_window",
                    "assertion": meta.get("assertion"),
                    "read_state": "excerpt",
                    "truncated": len(content) > 500,
                }
            ]
        return items

    def _aggregate(self, sid, gen, query, filters, group_by):
        if filters["sources"] != ["messages"]:
            raise ValueError("aggregate_requires_messages_source")
        if group_by not in {None, "author", "day", "role"}:
            raise ValueError("invalid_group_by")
        where, args = self._canonical_where(sid, "messages", query, filters)
        field = {"author": "sender_id", "day": "substr(timestamp,1,10)", "role": "role"}.get(group_by)
        with self._connect() as db:
            if generation(db, sid) != gen:
                return failure("scope_changed", retryable=True)
            if field:
                values = [
                    {"key": r[0], "count": r[1]}
                    for r in db.execute(
                        f"SELECT {field},count(*) FROM messages_detail WHERE {where} GROUP BY {field}", args
                    )
                ]
            else:
                values = db.execute(f"SELECT count(*) FROM messages_detail WHERE {where}", args).fetchone()[0]
        return result(
            aggregation={
                "unit": "messages",
                "group_by": group_by,
                "values": values,
                "query_semantics": "exact substring tokens; not semantic topic counts",
            },
            effective_scope={"session_id": sid, "generation": gen},
            effective_filters=filters,
        )

    async def read(self, sid, *, ids=None, anchor_id=None, before=3, after=3, cursor=None, limit=20):
        try:
            if any(type(value) is not int for value in (before, after, limit)):
                raise ValueError("read_bounds_must_be_integers")
            if ids is not None and (not isinstance(ids, list) or any(not isinstance(ref, str) for ref in ids)):
                raise ValueError("ids_must_be_an_array_of_strings")
            if anchor_id is not None and not isinstance(anchor_id, str):
                raise ValueError("anchor_id_must_be_string")
            if not sid or sid == "_unknown_" or not 0 <= before <= 20 or not 0 <= after <= 20 or not 1 <= limit <= 30:
                raise ValueError("invalid_read_scope_or_bounds")
            return await asyncio.to_thread(self._read, sid, ids or [], anchor_id, before, after, cursor, limit)
        except (ValueError, TypeError, KeyError) as error:
            return failure(str(error), invalid=True)
        except (sqlite3.Error, OSError) as error:
            return failure(
                "query_budget_exhausted_refine_filters" if "interrupted" in str(error) else type(error).__name__,
                retryable="interrupted" not in str(error),
            )

    def _read(self, sid, ids, anchor, before, after, cursor, limit):
        with self._connect() as db:
            db.execute("BEGIN")
            gen = generation(db, sid)
            key = _read_key(sid, gen, ids, anchor, before, after)
            offset = cursor_offset(cursor, key)
            requested = list(ids) + ([anchor] if anchor else [])
            if not requested or len(requested) > 30:
                raise ValueError("source_ids_required_max_30")
            refs = []
            window_hashes = {}
            for ref in requested:
                parts = str(ref).split(":")
                if len(parts) < 3 or parts[0] not in {"h", "i"} or int(parts[1]) != gen:
                    raise ValueError("source_expired_or_invalid")
                if parts[0] == "i":
                    if len(parts) != 4:
                        raise ValueError("window_expired_retry_search")
                    row = db.execute(
                        "SELECT content_hash,metadata_json FROM memory_items "
                        "WHERE id=? AND session_id=? AND generation=? AND kind='messages'",
                        (int(parts[2]), sid, gen),
                    ).fetchone()
                    if not row or row["content_hash"][:16] != parts[3]:
                        raise ValueError("window_expired_retry_search")
                    # Check originals as well: an image can finish processing
                    # before the worker updates its projected window.
                    hashes = json.loads(row["metadata_json"]).get("source_hashes", {})
                    if not hashes:
                        raise ValueError("window_expired_retry_search")
                    for mid in sorted(hashes, key=int):
                        source = ("messages", int(mid))
                        if window_hashes.setdefault(source, hashes[mid]) != hashes[mid]:
                            raise ValueError("window_expired_retry_search")
                        refs.append(source)
                else:
                    if len(parts) != 4 or parts[2] not in SOURCE_TABLES:
                        raise ValueError("invalid_source_id")
                    refs.append((parts[2], int(parts[3])))
            if anchor:
                if len(refs) != 1 or refs[0][0] != "messages":
                    raise ValueError("anchor_must_be_original_message")
                mid = refs[0][1]
                if not db.execute(
                    "SELECT 1 FROM messages_detail WHERE id=? AND session_id=? AND COALESCE(is_thinking,0)=0",
                    (mid, sid),
                ).fetchone():
                    raise ValueError("source_not_available_in_scope")
                prev = [
                    r[0]
                    for r in db.execute(
                        "SELECT id FROM messages_detail WHERE session_id=? AND id<? AND COALESCE(is_thinking,0)=0 ORDER BY id DESC LIMIT ?",
                        (sid, mid, before),
                    )
                ]
                nxt = [
                    r[0]
                    for r in db.execute(
                        "SELECT id FROM messages_detail WHERE session_id=? AND id>? AND COALESCE(is_thinking,0)=0 ORDER BY id LIMIT ?",
                        (sid, mid, after),
                    )
                ]
                refs = [("messages", v) for v in [*reversed(prev), mid, *nxt]]
            refs = list(dict.fromkeys(refs))
            items = []
            state = (cursor_data(cursor).get("state") or {}) if cursor else {}
            if anchor and cursor and state.get("members") != digest(encode(refs)):
                raise ValueError("cursor_expired_retry_read")
            char_offset = int(state.get("char_offset", 0))
            used = 0
            next_offset = offset
            next_char = 0
            for index, (kind, source_id) in enumerate(refs[offset : offset + limit], start=offset):
                row = db.execute(
                    f"SELECT * FROM {SOURCE_TABLES[kind]} WHERE id=? AND session_id=?", (source_id, sid)
                ).fetchone()
                if not row or (kind == "messages" and row["is_thinking"]):
                    raise ValueError("source_deleted_or_outside_scope")
                if not self._support_live(db, row, kind, sid):
                    raise ValueError("supporting_source_deleted_or_changed")
                item = self._original_item(row, kind, gen, full=True)
                if (kind, source_id) in window_hashes and window_hashes[kind, source_id] != item["content_hash"]:
                    raise ValueError("window_expired_retry_search")
                if kind == "messages" and row["interaction_json"]:
                    item["interaction"] = json.loads(row["interaction_json"])
                if anchor:
                    item["relation"] = "anchor" if item["id"] == anchor else "context"
                start_char = char_offset if index == offset else 0
                if start_char and state.get("content_hash") != item["content_hash"]:
                    raise ValueError("cursor_expired_retry_read")
                if not 0 <= start_char <= len(item["content"]):
                    raise ValueError("invalid_source_offset")
                excerpt = item["content"][start_char : start_char + max(0, 12000 - used)]
                used += len(excerpt)
                item.update(
                    content=excerpt,
                    excerpt=excerpt,
                    location={"start": start_char, "end": start_char + len(excerpt)},
                    truncated=start_char + len(excerpt) < len(row["content"]),
                )
                items.append(item)
                next_offset = index if item["truncated"] else index + 1
                next_char = start_char + len(excerpt) if item["truncated"] else 0
                if used >= 12000:
                    break
            _link_replacements(db, sid, gen, items)
            more = next_offset < len(refs)
            next_state = {"char_offset": next_char}
            if next_char:
                next_state["content_hash"] = items[-1]["content_hash"]
            if anchor:
                next_state["members"] = digest(encode(refs))
            return result(
                "ok" if items else "empty",
                items,
                effective_scope={"session_id": sid, "generation": gen},
                truncated=more,
                next_cursor=cursor_encode(key, next_offset, state=next_state) if more else None,
            )
