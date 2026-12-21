"""Read public notes through the two read-only HTTP routes of xiaohongshu-mcp."""

import asyncio
import os
import re
from datetime import UTC, datetime

import httpx

from .config import config
from .execution import operation_slot, timed_stage

# Each request opens a browser using the same Xiaohongshu session.
_browser = asyncio.Semaphore(1)
_feed_id = re.compile(r"[a-zA-Z0-9_-]{1,64}")


def _expect(value, kind):
    if isinstance(value, kind):
        return value
    raise RuntimeError("xhs_invalid_response")


async def _post(base_url, route, payload):
    token = os.getenv("XHS_MCP_TOKEN", "").strip()
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        async with operation_slot(_browser), httpx.AsyncClient(
            timeout=httpx.Timeout(config.agent_tool_timeout, connect=3), trust_env=False, follow_redirects=False,
        ) as client:
            with timed_stage("request_ms"):
                response = await client.post(f"{base_url.rstrip('/')}/api/v1/feeds/{route}", json=payload, headers=headers)
        if response.status_code in (401, 403):
            raise RuntimeError("xhs_auth_failed")
        body = _expect(response.json(), dict)
    except httpx.TimeoutException:
        raise RuntimeError("xhs_timeout") from None
    except (httpx.HTTPError, httpx.InvalidURL, ValueError):
        raise RuntimeError("xhs_unavailable") from None
    if not response.is_success or body.get("success") is not True:
        # The service wraps ErrLoginRequired and ErrVerificationRequired in a generic HTTP 500.
        details = str(body.get("details", ""))
        if "未登录或登录态已失效" in details:
            raise RuntimeError("xhs_login_required")
        if "小红书要求安全验证" in details:
            raise RuntimeError("xhs_verification_required")
        raise RuntimeError("xhs_unavailable")
    return _expect(body.get("data"), dict)


def _text(value, limit=160):
    text = " ".join(value.split()) if isinstance(value, str) else ""
    return text[:limit] + "…" if len(text) > limit else text


def _author(user):
    return _text(user.get("nickname") or user.get("nickName")) if isinstance(user, dict) else ""


def _item(feed_id, card):
    item = {
        "title": _text(card.get("displayTitle") or card.get("title")) or "无标题笔记",
        "url": f"https://www.xiaohongshu.com/explore/{feed_id}",
    }
    if author := _author(card.get("user")):
        item["author"] = author
    info = card.get("interactInfo")
    if isinstance(info, dict) and (likes := _text(info.get("likedCount"), 16)):
        item["likes"] = likes
    return item


async def search(base_url: str, query: str, limit: int) -> list[dict]:
    data = await _post(base_url, "search", {"keyword": query})
    items = {}
    for feed in _expect(data.get("feeds"), list):
        if not isinstance(feed, dict) or feed.get("modelType") != "note":
            continue
        feed_id, card = feed.get("id"), feed.get("noteCard")
        if not isinstance(card, dict) or not isinstance(feed_id, str) or not _feed_id.fullmatch(feed_id):
            continue
        item = _item(feed_id, card)
        item["excerpt"] = "仅标题，正文未读取"
        token = feed.get("xsecToken")
        if isinstance(token, str) and token:
            # Opaque to the planner. The caller removes _ref before recording any evidence.
            item["_ref"] = {"feed_id": feed_id, "xsec_token": token}
        items[feed_id] = item
        if len(items) >= limit:
            break
    return list(items.values())


async def read(base_url: str, ref: dict, include_comments: bool) -> list[dict]:
    feed_id, token = ref.get("feed_id"), ref.get("xsec_token")
    if not isinstance(feed_id, str) or not _feed_id.fullmatch(feed_id) or not isinstance(token, str) or not token:
        raise RuntimeError("xhs_invalid_ref")
    # The initial page includes comments. Never request an unbounded scroll.
    result = await _post(base_url, "detail", {"feed_id": feed_id, "xsec_token": token, "load_all_comments": False})
    detail = _expect(result.get("data"), dict)
    note = _expect(detail.get("note"), dict)
    if note.get("noteId") != feed_id:
        raise RuntimeError("xhs_invalid_response")
    item = _item(feed_id, note)
    timestamp = note.get("time")
    if isinstance(timestamp, int) and timestamp > 0:
        try:
            item["published_at"] = datetime.fromtimestamp(timestamp / 1000, UTC).isoformat(timespec="seconds")
        except (OverflowError, OSError, ValueError):
            pass
    body = _text(note.get("desc"), 1400)
    item["excerpt"] = body or "未提供文字正文"
    item["truncated"] = len(body) > 1400
    comments = detail.get("comments")
    if include_comments and isinstance(comments, dict) and isinstance(comments.get("list"), list):
        item["comments"] = []
        item["comments_truncated"] = len(comments["list"]) > 3 or bool(comments.get("hasMore"))
        for comment in comments["list"][:3]:
            if isinstance(comment, dict) and (text := _text(comment.get("content"))):
                name = _author(comment.get("userInfo")) or "匿名"
                item["comments"].append(f"评论（{name}） {text}")
                item["comments_truncated"] |= len(text) > 160
    return [item]
