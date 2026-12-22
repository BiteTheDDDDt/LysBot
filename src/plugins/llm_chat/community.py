"""Public community search and follow-up reads scoped to one planner run."""

import json
import os
import shutil

from .retrieval import failure, result
from .web_search import register_url


SOURCE_FOCUS = {
    "xhs": "xhs 小红书查一线近况、生活体验、口碑、非官方传闻",
    "zhihu": "zhihu 知乎查技术学术、行业实践、时政评论和争议解读",
    "web": "web 查通用事实、公告、原文、数据或图片出处",
}


def search_target(name, args):
    """Resolve the public selector before caching, timing and dispatching a read."""
    if name == "search_web" and isinstance(args, dict) and "platform" in args:
        if args["platform"] == "web":
            return name, {k: v for k, v in args.items() if k != "platform"}
        return "search_community", args
    return name, args


def platforms():
    from .config import agentic_enabled

    available = []
    if agentic_enabled():
        if os.getenv("ZHIHU_ACCESS_SECRET", "").strip() and shutil.which("zhihu-cli"):
            available.append("zhihu")
        if os.getenv("XHS_MCP_URL", "").strip():
            available.append("xhs")
    return available


def _encode(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


async def _collect(run, platform, request, *, query=None):
    try:
        rows = await request
    except RuntimeError as exc:
        # Adapters report fixed codes only. Never relay HTTP bodies or CLI diagnostics.
        code = str(exc)
        if not code.startswith(platform + "_") or not code.isidentifier():
            code = "community_unavailable"
        return _encode(failure(code, retryable=code.endswith(("_timeout", "_unavailable"))))

    items = []
    for row in rows:
        ref = row.pop("_ref", None)
        key = register_url(run, row["url"], title=row["title"])
        if query:
            run.sources[key]["query"] = query
        if ref:
            run.community_refs[key] = (platform, ref)
            row["expand"] = "question_answers" if platform == "zhihu" else "note"
        if platform == "zhihu":
            state = "community_summary" if row["excerpt"] else "search_snippet"
        else:
            state = "original" if query is None else "search_snippet"
        items.append({**row, "id": key, "kind": "web", "read_state": state, "provenance": platform})
    return _encode(result("ok" if items else "empty", items))


async def search_community(platform: str, query: str, limit: int = 5):
    from . import community_xhs, community_zhihu
    from .agent_runner import current_run

    run = current_run.get()
    if run is None or platform not in platforms():
        return _encode(failure("community_unconfigured"))
    if not isinstance(query, str) or not 1 <= len(query.strip()) <= 200 or type(limit) is not int or not 1 <= limit <= 10:
        return _encode(failure("invalid_community_query", invalid=True))
    request = (community_zhihu.search(query.strip(), limit) if platform == "zhihu"
               else community_xhs.search(os.environ["XHS_MCP_URL"], query.strip(), limit))
    return await _collect(run, platform, request, query=query.strip())


async def read_community(source_id: str, include_comments: bool = False):
    from . import community_xhs, community_zhihu
    from .agent_runner import current_run

    run = current_run.get()
    if not isinstance(source_id, str) or not isinstance(include_comments, bool):
        return _encode(failure("invalid_community_arguments", invalid=True))
    if run is None or source_id not in run.community_refs:
        return _encode(failure("community_source_not_expandable", invalid=True))
    platform, ref = run.community_refs[source_id]
    if platform not in platforms():
        return _encode(failure("community_unconfigured"))
    if platform == "zhihu" and include_comments:
        return _encode(failure("zhihu_comments_not_supported", invalid=True))
    request = (community_zhihu.read(ref) if platform == "zhihu"
               else community_xhs.read(os.environ["XHS_MCP_URL"], ref, include_comments))
    return await _collect(run, platform, request)
