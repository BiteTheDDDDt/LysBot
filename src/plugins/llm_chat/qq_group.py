"""Live OneBot group and member data scoped to the current conversation."""
from datetime import UTC, datetime
from hashlib import sha256
import json
import re

from nonebot import get_driver

from src.group_speech import all_muted, mute_until
from src.onebot_accounts import group_bot_ids
from src.qq_official import qq_official_channel_enabled


_MAX_ANNOUNCE_PAGES = 5
_QQ_PERMISSION_CODES = {11253, 40062003}


def _observed():
    return datetime.now().isoformat(timespec="seconds")


async def group_details(bot, group_id):
    try:
        row = await bot.get_group_info(group_id=group_id, no_cache=True)
    except Exception as error:
        if not qq_official_channel_enabled():
            raise
        return _unavailable("group_info_unavailable", "OneBot 未能取得群信息", _error_code(error))
    if not isinstance(row, dict) or str(row.get("group_id")) != str(group_id) or not row.get("group_name"):
        return {"status": "unavailable", "items": [], "error": {"code": "group_info_unavailable"}}
    fields = ("group_name", "member_count", "max_member_count", "group_description", "group_memo",
              "group_create_time", "group_level", "group_all_shut")
    item = {k: row[k][:1000] if isinstance(row[k], str) else row[k] for k in fields if row.get(k) is not None}
    observed = _observed()
    mode = {True: "开启", False: "关闭", None: "状态未知"}[all_muted(row)]
    item.update(id=f"qq:group:{group_id}", kind="group_facts", read_state="live", group_id=str(group_id),
                observed_at=observed, excerpt=f"{row['group_name']} · 全员禁言{mode}")
    return {"status": "ok", "items": [item], "observed_at": observed}


def member_item(row, scope, self_id, observed, *, cached=False):
    account = str(row["user_id"])
    card, nickname = row.get("card") or "", row.get("nickname") or ""
    item = {
        "id": f"qq:{scope}:{account}", "kind": "group_facts",
        "read_state": "cached" if cached else "live", "observed_at": observed,
        "user_id": account, "is_bot": account in group_bot_ids(self_id), "role": row.get("role"),
        "card": card, "nickname": nickname, "display_name": card or nickname,
        "excerpt": f"{card or nickname} ({account}) · {row.get('role') or '未知身份'}",
    }
    if cached:
        item["excerpt"] += " · 本地已见成员缓存（非全群实时名单）"
    if scope in {"member", "bot"}:
        for key in ("title", "level", "join_time", "last_sent_time"):
            if row.get(key):
                item[key] = row[key]
        until = mute_until(row)
        item["shut_up_timestamp"] = until
        if until is None:
            item["excerpt"] += " · 个人禁言状态未知"
        elif until > datetime.fromisoformat(observed).timestamp():
            local_end = datetime.fromtimestamp(until, UTC).astimezone()
            item["excerpt"] += f" · 个人禁言至 {local_end:%Y-%m-%d %H:%M:%S}"
        else:
            item["excerpt"] += " · 无个人禁言"
    return item


async def member_directory(bot, group_id, scope, query, role, offset, limit):
    try:
        rows = await bot.get_group_member_list(group_id=group_id, no_cache=True)
    except Exception as error:
        if not qq_official_channel_enabled():
            raise
        return _unavailable("member_list_unavailable", "OneBot 未能取得可用成员名单", _error_code(error))
    if isinstance(rows, dict):
        retcode = rows.get("retcode", 0)
        if rows.get("status") == "failed" or retcode not in (None, 0):
            return _unavailable("member_list_unavailable", "OneBot 成员名单接口返回失败", _error_code(rows))
        rows = rows.get("data", [])
    if not isinstance(rows, (list, tuple)):
        return _unavailable("member_list_unavailable", "OneBot 返回的成员名单格式无效")
    if not rows and qq_official_channel_enabled():
        return _unavailable("member_list_unavailable", "QQ 官方成员名单和本地已见成员缓存均为空")
    # Match the configured operator against the current roster only. Never send
    # private account IDs to the gateway as lookup arguments or to other groups.
    operators = {str(uid) for uid in get_driver().config.superusers} if scope == "bot_admin" else None
    needle = query.strip().casefold()
    matches = []
    for row in rows:
        if not isinstance(row, dict) or str(row.get("group_id", group_id)) != str(group_id):
            continue
        account = str(row.get("user_id", ""))
        if not (account.isascii() and account.isdecimal() and len(account) <= 20):
            continue
        if operators is not None and (account not in operators or row.get("source") == "local_seen_cache"):
            continue
        if scope == "leadership" and row.get("role") not in {"owner", "admin"}:
            continue
        if role and row.get("role") != role:
            continue
        if needle and not any(needle in str(row.get(k) or "").casefold() for k in ("card", "nickname", "user_id")):
            continue
        matches.append(row)
    matches.sort(key=lambda row: (scope == "leadership" and row.get("role") != "owner", int(row["user_id"])))
    if scope == "members":
        return _page(matches, offset, limit,
                     lambda row, at: member_item(row, scope, bot.self_id, at,
                                                 cached=row.get("source") == "local_seen_cache"))
    observed = _observed()
    items = [member_item(row, scope, bot.self_id, observed, cached=row.get("source") == "local_seen_cache") for row in matches]
    if scope == "bot_admin":
        items = [item for item in items if not item["is_bot"]]
        for item in items:
            item["excerpt"] += " · 当前 Bot 的管理者"
        if not items:
            return {"status": "empty", "items": [], "observed_at": observed, "total": 0,
                    "note": "本群成员列表里未确认到 Bot 管理者。"}
    return {"status": "ok", "items": items, "observed_at": observed, "total": len(items)}


def _page(rows, offset, limit, render):
    observed = _observed()
    result = {"status": "ok", "items": [render(row, observed) for row in rows[offset:offset + limit]],
              "observed_at": observed, "total": len(rows)}
    if offset + limit < len(rows):
        result["next_offset"] = offset + limit
    return result


async def group_notices(bot, group_id, offset, limit):
    if not qq_official_channel_enabled():
        rows = await bot.call_api("_get_group_notice", group_id=group_id)
        def notice(row, observed):
            message = row.get("message") or {}
            text = str(message.get("text") or "")
            return {"id": f"qq:notice:{group_id}:{row['notice_id']}", "kind": "group_notice", "read_state": "live",
                    "sender_id": str(row.get("sender_id") or ""), "publish_time": row.get("publish_time"),
                    "excerpt": text[:1000], "truncated": len(text) > 1000,
                    "image_count": len(message.get("images") or message.get("image") or []), "observed_at": observed}
        return _page(sorted(rows, key=lambda row: row.get("publish_time") or 0, reverse=True), offset, limit, notice)

    def official_notice(row, observed):
        content = row.get("content") or row.get("text") or row.get("title") or ""
        if isinstance(content, dict):
            content = content.get("text") or content.get("content") or ""
        text = str(content)
        sender_id = str(row.get("publisher_openid") or row.get("sender_id") or row.get("member_openid") or "")
        sender_name = str(row.get("publisher_name") or "")
        publish_time = row.get("publish_time") or row.get("publish_timestamp")
        images = row.get("images") or row.get("image") or []
        notice_id = row.get("id") or row.get("notice_id")
        if not notice_id:
            fields = (row.get("type"), publish_time, sender_id, text, images)
            notice_id = sha256(json.dumps(fields, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:20]
        return {"id": f"qq:notice:{group_id}:{notice_id}", "kind": "group_notice", "read_state": "live",
                "sender_id": sender_id, "sender_name": sender_name, "publish_time": publish_time,
                "excerpt": text[:1000], "truncated": len(text) > 1000,
                "image_count": len(images), "observed_at": observed}

    rows = []
    cursor = ""
    seen = set()
    for _ in range(_MAX_ANNOUNCE_PAGES):
        seen.add(cursor)
        try:
            response = await bot.call_api("get_group_announces", group_id=group_id, cursor=cursor, limit=50)
        except Exception as error:
            return _announcements_unavailable(_error_code(error))

        if isinstance(response, dict):
            retcode = response.get("retcode", 0)
            if response.get("status") == "failed" or retcode not in (None, 0):
                return _announcements_unavailable(_error_code(response))
            response = response.get("data", response)
        if isinstance(response, dict):
            batch = response.get("announces", response.get("data", []))
            cursor = str(response.get("next_cursor") or "")
        else:
            batch, cursor = response, ""
        if not isinstance(batch, (list, tuple)) or (cursor and cursor in seen):
            return _unavailable("group_announces_unavailable", "Gensokyo 群公告响应或分页游标无效")
        rows.extend(row for row in batch if isinstance(row, dict))
        if not cursor or len(rows) >= offset + limit:
            break

    if cursor and offset >= len(rows):
        return _unavailable("group_announces_offset_unavailable", "请求超出群公告查询的分页上限")
    page = _page(rows, offset, limit, official_notice)
    if cursor:
        page.pop("total")
        if offset + len(page["items"]) < _MAX_ANNOUNCE_PAGES * 50:
            page["next_offset"] = offset + len(page["items"])
    return page


def _announcements_unavailable(code):
    reason = "QQ 官方接口未提供群公告权限" if code in _QQ_PERMISSION_CODES else "Gensokyo 群公告接口不可用"
    return _unavailable("group_announces_unavailable", reason, code)


def _numeric_code(value):
    if type(value) is int:
        return value
    if isinstance(value, str) and re.fullmatch(r"[0-9]{1,8}", value):
        return int(value)
    return None


def _error_code(error):
    info = error if isinstance(error, dict) else getattr(error, "info", None)
    if isinstance(info, dict):
        for field in ("message", "wording"):
            detail = info.get(field)
            if isinstance(detail, str) and (match := re.search(r"\b(11253|40062003)\b", detail)):
                return int(match.group(1))
        code = _numeric_code(info.get("retcode", info.get("code")))
        if code is not None:
            return code
    match = re.search(r"\b(11253|1500|40062003)\b", str(error))
    return int(match.group(1)) if match else None


def _unavailable(code, reason, upstream_code=None):
    error = {"code": code, "reason": reason}
    if upstream_code is not None:
        error["upstream_code"] = upstream_code
    return {"status": "unavailable", "items": [], "error": error}
