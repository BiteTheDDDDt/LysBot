"""Live OneBot group and member data scoped to the current conversation."""
from datetime import UTC, datetime

from nonebot import get_driver

from src.group_speech import all_muted, mute_until
from src.onebot_accounts import group_bot_ids


def _observed():
    return datetime.now().isoformat(timespec="seconds")


async def group_details(bot, group_id):
    row = await bot.get_group_info(group_id=group_id, no_cache=True)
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


def member_item(row, scope, self_id, observed):
    account = str(row["user_id"])
    card, nickname = row.get("card") or "", row.get("nickname") or ""
    item = {
        "id": f"qq:{scope}:{account}", "kind": "group_facts", "read_state": "live", "observed_at": observed,
        "user_id": account, "is_bot": account in group_bot_ids(self_id), "role": row.get("role"),
        "card": card, "nickname": nickname, "display_name": card or nickname,
        "excerpt": f"{card or nickname} ({account}) · {row.get('role') or '未知身份'}",
    }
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
    rows = await bot.get_group_member_list(group_id=group_id, no_cache=True)
    # Match the configured operator against the current roster only. Never send
    # private account IDs to the gateway as lookup arguments or to other groups.
    operators = {str(uid) for uid in get_driver().config.superusers} if scope == "bot_admin" else None
    needle = query.strip().casefold()
    matches = []
    for row in rows:
        if not row.get("user_id") or str(row.get("group_id", group_id)) != str(group_id):
            continue
        if operators is not None and str(row["user_id"]) not in operators:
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
        return _page(matches, offset, limit, lambda row, at: member_item(row, scope, bot.self_id, at))
    observed = _observed()
    items = [member_item(row, scope, bot.self_id, observed) for row in matches]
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
    rows = await bot.call_api("_get_group_notice", group_id=group_id)
    def notice(row, observed):
        message = row.get("message") or {}
        text = str(message.get("text") or "")
        return {"id": f"qq:notice:{group_id}:{row['notice_id']}", "kind": "group_notice", "read_state": "live",
                "sender_id": str(row.get("sender_id") or ""), "publish_time": row.get("publish_time"),
                "excerpt": text[:1000], "truncated": len(text) > 1000,
                "image_count": len(message.get("images") or message.get("image") or []), "observed_at": observed}
    return _page(sorted(rows, key=lambda row: row.get("publish_time") or 0, reverse=True), offset, limit, notice)
