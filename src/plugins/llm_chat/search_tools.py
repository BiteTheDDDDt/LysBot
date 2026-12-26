"""Read-only handlers for session history, static knowledge and web search.

The public handlers choose the configured search mode at call time. Basic mode
keeps keyword recall and text-only web search available without an agent run.
"""

import asyncio
import json
import logging
import re

from .config import agentic_enabled
from .diagnostics import api_failure
from .model_types import current_session_id
from .retrieval import HistorySearch, failure, parse_time

logger = logging.getLogger(__name__)


def _json(payload):
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


async def recall_history(query="", mode="hybrid", sources=None, author_ids=None, subject_ids=None,
                         sender_ids=None, sender_names=None, since="", until="", roles=None,
                         exact_phrase="", match_mode="any", sort="relevance", limit=8,
                         cursor=None, group_by=None, **legacy):
    from .memory import memory_manager

    # Accept names from previously planned calls without advertising them.
    allowed = {"keyword", "sender_name", "role", "keyword_mode", "context_before", "context_after"}
    if set(legacy) - allowed:
        return _json(failure("unknown_arguments", invalid=True))
    query = query or legacy.get("keyword", "")
    sender_name = (legacy.get("sender_name") or "").strip()
    if sender_name:
        sender_names = [*(sender_names or []), sender_name]
    role = (legacy.get("role") or "").strip().lower()
    if not roles and role in {"user", "assistant", "system"}:
        roles = [role]

    sid = current_session_id.get()
    if not agentic_enabled():
        return await _basic_recall_history(
            sid, query=query, sources=sources, sender_ids=sender_ids or author_ids,
            sender_names=sender_names, since=since, until=until, roles=roles,
            match_mode=match_mode or legacy.get("keyword_mode"), sort=sort, limit=limit,
            context_before=legacy.get("context_before", 0), context_after=legacy.get("context_after", 0),
        )
    if not sid or sid == "_unknown_":
        return _json(failure("missing_session", invalid=True))
    await memory_manager._get_db()
    if sender_ids and not author_ids and sources and "messages" not in sources and "generated_media" not in sources:
        subject_ids = subject_ids or sender_ids
        sender_ids = None
    from .agent_runner import current_run

    run = current_run.get()
    excluded = getattr(run, "request_source_ids", []) if run and run.session_id == sid else []
    payload = await HistorySearch(memory_manager._db_path).search(
        sid, query=query, mode=mode, sources=sources, author_ids=author_ids or sender_ids,
        subject_ids=subject_ids, sender_names=sender_names, since=since, until=until, roles=roles,
        exact_phrase=exact_phrase, match_mode=match_mode, sort=sort, limit=limit, cursor=cursor,
        group_by=group_by, exclude_message_ids=excluded,
    )
    payload["session_id"] = sid
    return _json(payload)


async def read_history(ids=None, anchor_id=None, before=3, after=3, cursor=None, limit=20):
    from .memory import memory_manager

    sid = current_session_id.get()
    if not sid or sid == "_unknown_":
        return _json(failure("missing_session", invalid=True))
    await memory_manager._get_db()
    payload = await HistorySearch(memory_manager._db_path).read(
        sid, ids=ids, anchor_id=anchor_id, before=before, after=after, cursor=cursor, limit=limit,
    )
    return _json(payload)


async def query_history(sql="", parameters=None, limit=30):
    from .history_sql import query_history_sql
    from .memory import memory_manager

    if not agentic_enabled():
        return _json(failure("agentic_search_disabled"))
    sid = current_session_id.get()
    if not sid or sid == "_unknown_":
        return _json(failure("missing_session", invalid=True))
    await memory_manager._get_db()
    payload = await query_history_sql(memory_manager._db_path, sid, sql, parameters, limit)
    # SQL expressions are arbitrary. Never promote their text to evidence:
    # independently reread only explicit original-message source handles.
    source_columns = [i for i, column in enumerate(payload.get("columns", []))
                      if column == "source_id" or column.endswith("_source_id")]
    refs = list(dict.fromkeys(
        value for row in payload.get("rows", []) for i in source_columns
        if i < len(row) and isinstance(value := row[i], str)
        and re.fullmatch(r"h:\d+:messages:\d+", value)
    ))[:8]
    if refs:
        verified = await HistorySearch(memory_manager._db_path).read(sid, ids=refs, limit=8)
        if verified.get("status") == "ok":
            items = verified.get("items", [])
            for item in items:
                content = item.get("content", "")
                item.update(content=content[:700], excerpt=content[:700],
                            truncated=item.get("truncated", False) or len(content) > 700)
                item["location"] = {"start": 0, "end": len(item["content"])}
            payload["items"] = items
            payload["read_hint"] = (
                "items 是按 source_id 独立回读核验的原消息，不是 SQL 计算文本；仅附前 8 个来源及每条前 700 字。"
                "具体断言以这些原文为依据。需要完整原文、更多来源或相邻对话时再调用 read_history。"
            )
        else:
            payload["warnings"].append("sql_source_verification_failed_read_history_required")
            payload["status"] = "partial"
    return _json(payload)


async def search_knowledge(query="", limit=8, offset=0, scope="docs"):
    from .config import config
    from .knowledge import KnowledgeStore

    result = await asyncio.to_thread(KnowledgeStore(config.knowledge_dir).search, query, limit, offset, scope)
    return _json(result)


async def read_knowledge(document_id, offset=0, max_chars=4000):
    from .config import config
    from .knowledge import KnowledgeStore

    result = await asyncio.to_thread(KnowledgeStore(config.knowledge_dir).read, document_id, offset, max_chars)
    return _json(result)


async def search_web(query, domains=None, freshness_days=None, limit=8, image_refs=None):
    from .roles import role_available

    if not role_available("search"):
        return _json({"status": "unavailable", "error": {"code": "search_unconfigured"}})
    if not agentic_enabled():
        if image_refs:
            return _json({"status": "invalid", "error": {"code": "image_search_requires_agentic_mode"}})
        return await _basic_search_web(query)
    from .web_search import search

    return _json(await search(
        query, domains=domains, freshness_days=freshness_days, limit=limit, image_refs=image_refs,
    ))


async def read_web(source_id, focus="", cursor=None):
    from .web_search import read

    return _json(await read(source_id, focus=focus, cursor=cursor))


async def _basic_recall_history(sid, *, query, sources, sender_ids, sender_names, since, until, roles,
                                match_mode, sort, limit, context_before, context_after):
    from .memory import memory_manager

    if not sid or sid == "_unknown_":
        return "召回失败：当前会话上下文未确定，无法检索历史。"

    times = {}
    for key, value in (("since", since), ("until", until)):
        try:
            times[key] = parse_time(value.strip() if isinstance(value, str) else value)
        except (ValueError, OverflowError):
            return f"召回失败：{key} 参数 '{value}' 无法解析。请用 '24h' / '7d' / '2025-01-01' 这类格式。"

    normalized_match_mode = (match_mode or "all").strip().lower()
    if normalized_match_mode not in {"all", "any"}:
        normalized_match_mode = "all"

    try:
        result = await memory_manager.recall_memory(
            session_id=sid,
            query=(query or "").strip(),
            sources=sources,
            sender_ids=sender_ids,
            sender_names=list(sender_names or []),
            since=times["since"],
            until=times["until"],
            roles=list(roles or []),
            match_mode=normalized_match_mode,
            sort=sort,
            limit=limit if isinstance(limit, int) else 20,
            context_before=context_before if isinstance(context_before, int) else 0,
            context_after=context_after if isinstance(context_after, int) else 0,
        )
    except Exception as e:  # noqa: BLE001 - preserve the basic tool text response on backend errors
        logger.warning("[recall_history] 检索失败 sid=%s: %s", sid, type(e).__name__)
        return f"召回失败：{type(e).__name__}"

    if not result.get("hits"):
        return "未在历史中找到匹配的消息。"

    # 保留结构化 ID / 来源 / 用户 / 时间，供模型按结果继续缩小检索；
    # 同时限制单条长度，避免一次工具结果挤爆后续对话上下文。
    for hit in result["hits"]:
        content = str(hit.get("content") or "").strip()
        if len(content) > 500:
            hit["content"] = content[:500] + "…"
        for context_item in hit.get("context") or []:
            context_content = str(context_item.get("content") or "").strip()
            if len(context_content) > 300:
                context_item["content"] = context_content[:300] + "…"
    return _json(result)


async def _basic_search_web(query: str) -> str:
    """
    网页搜索：优先走 MODEL_SEARCH 路由（GPT Responses 原生搜索或 DashScope enable_search），
    失败则回退到本地代理 + DuckDuckGo。
    """
    from .logging_setup import general_logger
    from .models import Message, model_manager

    log = general_logger.bind(category="llm")
    log.info("[search_web] role=search 联网")
    try:
        prompt = (
            f"请使用联网搜索功能，查找关于 '{query}' 的最新客观信息并总结。"
            "直接输出事实，包含具体数值，不要多余的寒暄。"
        )
        search_result = await model_manager.chat(
            messages=[Message(role="user", content=prompt)],
            role="search",
            caller="tools:search_web",
        )
        return f"搜索结果摘要如下:\n{search_result}"

    except Exception as exc:  # noqa: BLE001 - optional fallback across search providers
        code = api_failure(exc, operation="search_web")["code"]
        log.warning(f"[search_web] role=search 失败 -> DDG: {code}")

    try:
        from duckduckgo_search import DDGS
    except ImportError:
        # The fallback is optional; a missing package must not break the tool.
        log.warning("[search_web] duckduckgo-search 未安装，跳过 DDG 兜底")
        return f"搜索失败：模型路由不可用，且未安装 duckduckgo-search 兜底 ({code})"

    from .providers import get_provider_proxy
    proxy = get_provider_proxy("google")
    options = {"proxy": proxy} if proxy else {}

    def ddg_search():
        with DDGS(timeout=10, **options) as ddgs:
            return list(ddgs.text(query, max_results=8))

    try:
        results = await asyncio.to_thread(ddg_search)
    except Exception as e:  # noqa: BLE001 - normalize third-party provider errors
        code = api_failure(e, operation="search_web")["code"]
        log.error(f"[search_web] DDG 失败: {code}")
        return f"搜索失败：无法访问搜索引擎兜底 ({code})"

    if not results:
        return "未能找到相关的搜索结果摘要，请尝试更换搜索词。"

    summaries = "\n\n".join(
        f"{i}. 标题: {row.get('title', '')}\n摘要: {row.get('body', '')}"
        for i, row in enumerate(results, 1)
    )
    return f"搜索结果摘要如下:\n{summaries}"
