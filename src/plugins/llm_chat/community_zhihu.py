"""Read public Zhihu search results and same-question answer summaries via the official CLI."""

import asyncio
import html
import json
import os
import re
from contextlib import suppress
from datetime import UTC, datetime

from .execution import timed_stage


async def _items(*args: str) -> list[dict]:
    # Only the CLI's credential and executable lookup environment may reach the child.
    env = {key: os.environ[key] for key in ("PATH", "SYSTEMROOT", "ZHIHU_ACCESS_SECRET") if key in os.environ}
    if not env.get("ZHIHU_ACCESS_SECRET"):
        raise RuntimeError("zhihu_auth_required")
    try:
        proc = await asyncio.create_subprocess_exec(
            "zhihu-cli", *args, "--timeout", "15s", env=env,
            stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
        )
    except (OSError, ValueError):
        raise RuntimeError("zhihu_cli_unavailable") from None
    try:
        with timed_stage("request_ms"):
            raw, _ = await proc.communicate()
    except OSError:
        raise RuntimeError("zhihu_unavailable") from None
    finally:
        if proc.returncode is None:
            with suppress(ProcessLookupError):
                proc.kill()
            await proc.communicate()  # Drain the pipe and reap the process on turn cancellation.

    try:
        payload = json.loads(raw)
    except ValueError:
        payload = None
    code = payload.get("Code") if isinstance(payload, dict) else None
    if proc.returncode in (3, 7):
        raise RuntimeError("zhihu_auth_required")
    if code == 30002:
        raise RuntimeError("zhihu_quota_exhausted")
    if proc.returncode == 4 or code == 30001:
        raise RuntimeError("zhihu_rate_limited")
    if proc.returncode == 5 and isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict) and error.get("code") == "TIMEOUT":
            raise RuntimeError("zhihu_timeout")
    if not proc.returncode and code is None:
        raise RuntimeError("zhihu_invalid_response")
    if proc.returncode or code != 0:
        raise RuntimeError("zhihu_unavailable")
    data = payload.get("Data")
    items = data.get("Items") if isinstance(data, dict) else None
    if isinstance(items, list):
        return items
    raise RuntimeError("zhihu_invalid_response")


def _text(value, limit=160) -> str:
    if not isinstance(value, str):
        return ""
    text = " ".join(html.unescape(re.sub(r"</?em>", "", value)).split())
    return text[:limit - 1] + "…" if len(text) > limit else text


def _results(items, question_title=None):
    results = []
    for item in items:
        if not isinstance(item, dict):
            continue
        url = item.get("Url")
        if not isinstance(url, str):
            continue
        url = re.split(r"[?#]", url, 1)[0]
        if not re.fullmatch(r"https://(?:(?:www|zhuanlan)\.)?zhihu\.com/[\w/-]{1,240}", url):
            continue
        title = question_title or _text(item.get("Title"))
        excerpt = _text(item.get("ContentText") or item.get("Summary"), 600)
        if not title and not excerpt:
            continue
        result = {"title": title or "知乎回答", "url": url, "excerpt": excerpt}
        if author := _text(item.get("AuthorName")):
            result["author"] = author
        if isinstance(item.get("VoteUpCount"), int):
            result["likes"] = item["VoteUpCount"]
        stamp = item.get("CreateTime")
        if isinstance(stamp, int) and stamp > 0:
            with suppress(ValueError, OSError, OverflowError):
                result["published_at"] = datetime.fromtimestamp(stamp, UTC).isoformat(timespec="seconds")
        match = re.search(r"/question/([0-9]+)(?:/answer/[0-9]+)?/?$", url)
        if match and question_title is None:
            result["_ref"] = {"question_url": f"https://www.zhihu.com/question/{match[1]}", "title": result["title"]}
        results.append(result)
    return results


async def search(query: str, limit: int) -> list[dict]:
    count = min(limit, 10)
    items = await _items("search", "zhihu", "--query", query, "--count", str(count))
    return _results(items)[:count]


async def read(ref: dict) -> list[dict]:
    url = ref.get("question_url", "")
    if not isinstance(url, str) or not re.fullmatch(r"https://www\.zhihu\.com/question/[0-9]+", url):
        raise RuntimeError("zhihu_invalid_reference")
    items = await _items("question", "answers", "--question-url", url, "--limit", "6")
    return _results(items, _text(ref.get("title")) or "知乎回答")[:6]
