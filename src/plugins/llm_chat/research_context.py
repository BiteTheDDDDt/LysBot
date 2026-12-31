"""Projections for the model only. Keep verified evidence and tool receipts intact."""
import json

_REPLAYABLE = {"query_history", "recall_history", "read_history", "search_web", "read_web",
               "search_knowledge", "read_knowledge", "search_community", "read_community"}


def research_hint(run, tools):
    """Guide the next step from observed channels, not from keywords in chat."""
    catalog = {t["function"]["name"]: t["function"].get("parameters", {}) for t in tools}
    from .config import config

    remaining = config.agent_max_tool_calls - run.tool_calls
    guide = [f"检索进度：已用 {run.tool_round}/{config.llm_max_tool_rounds} 轮，"
             f"{run.tool_calls}/{config.agent_max_tool_calls} 次调用，剩约 {int(run.remaining())} 秒。"]
    if not catalog or remaining <= 0:
        return guide[0] + "现在用已有结果完成交接。"
    if run.no_new_evidence_calls:
        guide.append(f"最近完成的 {run.no_new_evidence_calls} 次读取未见新来源或统计结果。")
    guide.append("对照用户要的结果，能交付就结束。只有具体缺口会改变答案或下一步行动时才沿新线索继续，跳过无关背景和重复查询。")
    used = {m["platform"] for m in run.tool_metrics if m.get("platform")}
    if used:
        from .community import SOURCE_FOCUS
        guide.append("已尝试 " + "、".join(sorted(used)) + "。")
        for name in ("search_web", "search_community"):
            platforms = catalog.get(name, {}).get("properties", {}).get("platform", {}).get("enum", [])
            missing = [SOURCE_FOCUS[p] for p in platforms if p not in used and p in SOURCE_FOCUS]
            if missing:
                guide.append("若还缺这类依据可换源：" + "，".join(missing) + "。")
    if "read_community" in catalog and run.community_refs:
        guide.append("优先展开最相关的代表性来源，按需再读。")
    if remaining > 1:
        guide.append(f"独立查询可并行，本轮最多再调用 {remaining} 次。")
    if remaining > 1 and "report_progress" in catalog:
        guide.append("还要继续查且有新发现或阻碍时，先用 report_progress 说一句具体进展，与后续查询同轮发起。")
    return "".join(guide)


def _encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _item(item):
    if not isinstance(item, dict):
        return item
    row = {k: v for k, v in item.items() if v is not None and v != [] and k not in ("content_hash", "source_hashes")}
    if row.get("content") == row.get("excerpt"):
        row.pop("content", None)
    if str(row.get("id", "")).startswith("w:") and row.get("title") == row.get("excerpt"):
        row.pop("excerpt", None)
    if row.get("source_ids") == [row.get("id")]:
        row.pop("source_ids")
    if row.get("source") == row.get("kind"):
        row.pop("source", None)
    if row.get("recorded_at") == row.get("event_time"):
        row.pop("recorded_at", None)
    if "sender_id" in row and row.get("authors") == [str(row["sender_id"])]:
        row.pop("authors")
    return row


def model_result(data):
    """One copy per field, with provenance, identity, filters and cursors preserved."""
    result = {k: v for k, v in data.items() if k not in ("hits", "metrics", "elapsed_ms") and v is not None}
    items = result["items"] = [_item(item) for item in data["items"]]
    if isinstance(summary := result.get("search_summary"), dict):
        result["search_summary"] = {
            k: v for k, v in summary.items()
            if k not in ("searched_at", "input_image_refs") or v != result.get(k)
        }
    # A SQL projection can contain the original text twice. Keep the row
    # untouched and point to it only when both ID and text match exactly.
    if rows := result.get("rows"):
        for item in items:
            if not isinstance(item, dict) or not item.get("id") or not item.get("excerpt"):
                continue
            for i, row in enumerate(rows):
                if item["id"] in row and item["excerpt"] in row:
                    item["row_index"] = i
                    del item["excerpt"]
                    break
    if len(items) > 1 and all(isinstance(i, dict) for i in items):
        for key in ("kind", "provenance", "read_state", "evidence_kind", "commit"):
            value = items[0].get(key)
            if value and all(i.get(key) == value for i in items):
                result.setdefault("item_defaults", {})[key] = value
                for item in items:
                    del item[key]
    if isinstance(result.get("coverage"), dict):
        result["coverage"] = {k: v for k, v in result["coverage"].items()
                              if k in ("projection_jobs_pending", "earliest_pending_source", "by_source") and v}
    if result.get("requested_filters") == result.get("effective_filters"):
        result.pop("requested_filters", None)
    for key in ("effective_filters", "requested_filters"):
        if isinstance(result.get(key), dict):
            result[key] = {k: v for k, v in result[key].items() if v not in (None, [], "") and k != "chunk_version"}
            if not result[key]:
                del result[key]
    if result.get("warnings") == []:
        result.pop("warnings")
    return _encode(result)


def compact_answer(summary, field):
    """Keep the beginning and conclusion of a native answer, with all citations."""
    text = summary.get(field)
    if isinstance(text, str) and len(text) > 1000:
        summary[field] = text[:750] + "…" + text[-250:]
        summary["truncated"] = True


def knowledge_excerpt(item, limit):
    """Keep a contiguous, rereadable range, even when only the locator fits."""
    note = {k: item[k] for k in ("id", "kind", "path", "document_id", "provenance", "read_state", "permalink") if k in item}
    location = dict(item["location"])
    if not limit:
        return dict(note, offset=location["start"], truncated=True)
    text = item["excerpt"][:limit]
    location["end"] = location["start"] + len(text)
    if "line_start" in location:
        location["line_end"] = location["line_start"] + text[:-1].count("\n")
    if item.get("title"):
        note["title"] = item["title"]
    return dict(note, excerpt=text, location=location,
                truncated=bool(item.get("truncated") or len(text) < len(item["excerpt"])))


def _deduplicate_pages(messages, newest):
    """Retain the newest copy of an identical hit, or the non-overlapping parts of a page."""
    seen = {}
    newest_sources = {}
    for i in reversed(range(len(messages))):
        message = messages[i]
        tool = message.get("name")
        if message.get("role") != "tool" or tool not in _REPLAYABLE or tool == "query_history":
            continue
        try:
            result = json.loads(message["content"])
            if result["status"] not in {"ok", "partial"} or result.get("error"):
                continue
            if tool != "read_web":
                # Only the newest batch is guaranteed to survive eviction. Keep
                # the answer, query, citation IDs and changed snippets on every hit.
                defaults = result.get("item_defaults", {})
                for item in result["items"]:
                    if not isinstance(item, dict) or not item.get("id"):
                        continue
                    source_id = item["id"]
                    key = (tool, source_id)
                    if i >= newest:
                        newest_sources[key] = (defaults, item)
                    elif newest_sources.get(key) == (defaults, item):
                        item.clear()
                        item.update(id=source_id, repeated_in_latest=True)
                if i < newest:
                    brief = _encode(result)
                    if len(brief) < len(message["content"]):
                        messages[i] = {**message, "content": brief}
                continue
            if result["status"] != "ok":
                continue
            item, = result["items"]
            start, end = item["location"]["start"], item["location"]["end"]
            text = item["excerpt"]
            if not item["id"] or type(start) is not int or type(end) is not int or start < 0:
                continue
            if not isinstance(text, str) or end - start != len(text):
                continue
            pages = seen.setdefault((item["id"], item.get("fetched_at")), [])
        except (KeyError, TypeError, ValueError):
            continue
        left, right = start, end
        if i < newest:
            for a, b, other in pages:
                lo, hi = max(a, left), min(b, right)
                if lo >= hi or text[lo - start:hi - start] != other[lo - a:hi - a]:
                    continue
                if lo == left:
                    left = hi
                elif hi == right:
                    right = lo
        pages.append((start, end, text))
        if (left, right) == (start, end):
            continue
        item["excerpt"] = text[left - start:right - start]
        item["excerpt_location"] = {"start": left, "end": right}
        result["preview"] = "与后续同来源阅读重合的部分已省略，原参数可回读"
        messages[i] = {**message, "content": _encode(result)}


def _earlier_result(message):
    # All entries here are replayable read tools. Never shorten a delivery,
    # error, aggregate, SQL row or the newest batch the model has yet to see.
    content = message.get("content")
    if not isinstance(content, str) or len(content) < 1000:
        return message
    try:
        result = json.loads(content)
    except ValueError:
        return message
    if not isinstance(result, dict) or result.get("status") not in ("ok", "partial") or result.get("error"):
        return message
    for item in result.get("items") or []:
        if not isinstance(item, dict) or not item.get("id"):
            continue
        excerpt = item.get("excerpt")
        if isinstance(excerpt, str) and len(excerpt) > 240:
            if item.get("document_id") and "start" in (item.get("location") or {}):
                item.update(knowledge_excerpt(item, 240))
                if message["name"] == "read_knowledge":
                    result["next_offset"] = item["location"]["end"]
            else:
                item.update(excerpt=excerpt[:180] + "…" + excerpt[-60:], truncated=True)
    summary = result.get("search_summary")
    if isinstance(summary, dict):
        compact_answer(summary, "content")
    result["preview"] = "旧轮摘录，复用原查询参数取完整结果"
    brief = _encode(result)
    return {**message, "content": brief} if len(brief) < len(content) else message


def bound_research(messages, evidence, *, measure, budget):
    """Retain tool call/result pairs. Repack older large reads before evicting a batch."""
    starts = [i for i, m in enumerate(messages) if m.get("role") == "assistant" and m.get("tool_calls")]
    if len(starts) < 2:
        return
    _deduplicate_pages(messages, starts[-1])
    size = measure(messages)
    # Repack only under pressure so normal small turns can reuse the original cached prefix.
    if size > budget or sum(len(m.get("content") or "") for m in messages if m["role"] == "tool") > budget // 4:
        for i in range(starts[0], starts[-1]):
            m = messages[i]
            if m.get("role") == "tool" and m.get("name") in _REPLAYABLE:
                messages[i] = _earlier_result(m)
                size -= len(m["content"]) - len(messages[i]["content"])
    if size <= budget:
        return
    # Drop whole old exchanges only as a last resort. Keep the stable prefix
    # in place and do not count encoded image bytes as conversational text.
    removed = set()
    dropped_ids = {}
    for start in starts[:-1]:
        if size <= budget:
            break
        end = start + 1
        while end < len(messages) and messages[end].get("role") == "tool":
            end += 1
        group = messages[start + 1:end]
        if not group or any(m.get("name") not in _REPLAYABLE for m in group):
            continue
        try:
            results = [json.loads(m["content"]) for m in group]
        except (ValueError, TypeError):
            continue
        if any(not isinstance(r, dict) or r.get("error") or r.get("status") not in ("ok", "partial", "empty")
               for r in results):
            continue
        for message, result in zip(group, results):
            summary = result.get("search_summary")
            items = result.get("items") or []
            if isinstance(summary, dict) and summary.get("id") in evidence:
                items = [summary]
            for item in items:
                if isinstance(item, dict) and item.get("id") in evidence:
                    key = item["id"]
                    # One URL has a single evidence record but many distinct pages.
                    if message["name"] == "read_web":
                        location = item.get("excerpt_location") or item.get("location") or {}
                        dropped_ids[key, location.get("start")] = {**item, "location": location}
                    else:
                        dropped_ids[key, None] = evidence[key]
        removed.update(range(start, end))
        size -= measure(messages[start:end])
    messages[:] = [m for i, m in enumerate(messages) if i not in removed]
    label = "已读来源摘记，仅作证据线索，可按 ID 回读："
    remaining = budget - size - len(label) - 2
    notes = []
    for (key, start), item in reversed(dropped_ids.items()):
        excerpt = item.get("excerpt")
        if not excerpt or remaining <= 0:
            continue
        if item.get("document_id") and "start" in (item.get("location") or {}):
            brief = knowledge_excerpt(item, 350)
            if len(_encode(brief)) + 1 > remaining:
                brief = knowledge_excerpt(item, 0)
        else:
            brief = {"id": key, "excerpt": excerpt[:350], "source_ids": item.get("source_ids", [])}
            if start is not None:
                brief["location"] = item["location"]
        cost = len(_encode(brief)) + 1
        if cost <= remaining:
            notes.append(brief)
            remaining -= cost
    if notes:
        messages.append({"role": "user", "content": label + _encode(notes)})
